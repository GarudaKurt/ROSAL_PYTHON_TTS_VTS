"""Offline phrase detection, microphone capture and Faster-Whisper decoding."""
import sys
from functools import lru_cache
from queue import Full, Queue
from threading import Event, Thread

import numpy as np
import onnxruntime
from faster_whisper import WhisperModel
from faster_whisper.vad import get_speech_timestamps, get_vad_model
from scipy.signal import butter, sosfilt

from .audio import resample
from .settings import require_files

RATE = 16000
BLOCK_SECONDS = 0.05
MAX_PHRASE = 25 * RATE
PAD = RATE // 4


@lru_cache(maxsize=1)
def load_model(settings):
    folder = settings.whisper_path
    require_files(folder / name for name in settings.whisper_files)
    try:
        onnxruntime.disable_telemetry_events()
        get_vad_model()
        model = WhisperModel(
            str(folder), device=settings.device, local_files_only=True,
            compute_type="float16" if settings.device == "cuda" else "int8",
        )
        if settings.language != "auto" and settings.language not in model.supported_languages:
            raise ValueError(f"Unsupported language '{settings.language}'.")
        return model
    except Exception as exc:
        hint = " Try setting device to cpu." if settings.device == "cuda" else ""
        raise RuntimeError(f"Cannot load recognition model {folder}.{hint} {exc}") from exc


def quiet_cut(samples):
    """Prefer a low-energy 40 ms gap near the end of a long monologue."""
    start = MAX_PHRASE - 3 * RATE
    window = RATE // 25
    frames = samples[start:MAX_PHRASE].reshape(-1, window)
    return start + int(np.argmin(np.mean(frames ** 2, axis=1))) * window + window // 2


def phrases(blocks, input_rate, settings):
    """Yield speech at pauses and flush a final unfinished phrase when recording stops."""
    pending = np.empty(0, dtype=np.float32)
    highpass = butter(2, 75, btype="highpass", fs=RATE, output="sos")
    state = np.zeros((len(highpass), 2))
    for block in blocks:
        samples = resample(block, input_rate, RATE)
        filtered, state = sosfilt(highpass, samples, zi=state)
        pending = np.concatenate((pending, filtered.astype(np.float32)))
        spans = get_speech_timestamps(
            pending, threshold=settings.vad_threshold, min_speech_duration_ms=100,
            min_silence_duration_ms=settings.silence_ms, speech_pad_ms=0,
        )
        if not spans:
            # Retain enough lead-in to catch a word starting at a block boundary.
            pending = pending[-RATE // 2:]
            continue
        first = spans[0]
        start = max(0, first["start"] - PAD)
        if first["end"] < len(pending):
            end = min(len(pending), first["end"] + PAD)
            yield pending[start:end]
            pending = pending[end:]
        elif len(pending) >= MAX_PHRASE:
            end = quiet_cut(pending)
            yield pending[start:end]
            pending = pending[end:]
    if pending.size:
        spans = get_speech_timestamps(
            pending, threshold=settings.vad_threshold, min_speech_duration_ms=100,
            min_silence_duration_ms=settings.silence_ms, speech_pad_ms=250,
        )
        for span in spans:
            yield pending[span["start"]:span["end"]]


def transcribe(model, audio, settings):
    # Silero has already filtered this phrase, including its short lead-in and tail.
    segments, _ = model.transcribe(
        audio, language=None if settings.language == "auto" else settings.language,
        beam_size=settings.beam_size, temperature=0.0, condition_on_previous_text=False,
        vad_filter=False,
    )
    return "".join(segment.text for segment in segments).strip()


def audio_batches(queue):
    """Group short capture blocks for VAD. Preserve the last partial batch."""
    batch = []
    while True:
        block = queue.get()
        if block is None:
            if batch:
                yield np.concatenate(batch)
            return
        batch.append(block)
        if len(batch) == 8:
            yield np.concatenate(batch)
            batch.clear()


def wait_for_enter(stream, failed):
    """On a Windows console, also return when capture fails or the device disconnects."""
    if sys.platform != "win32" or not sys.stdin.isatty():
        input()
        return
    import msvcrt

    while stream.active and not failed.wait(0.05):
        if msvcrt.kbhit() and msvcrt.getwch() in ("\r", "\n"):
            break


def record(settings, wait_for_stop=wait_for_enter, *, on_final=None):
    """The callback copies only. A single worker processes audio in recording order."""
    import sounddevice as sd

    model = load_model(settings)
    blocks = Queue(maxsize=int(120 / BLOCK_SECONDS))
    failed = Event()
    overflow = Event()
    backlog = Event()
    lines = []

    def capture(data, frames, time_info, status):
        if failed.is_set():
            raise sd.CallbackAbort
        if status:
            overflow.set()
        try:
            blocks.put_nowait(data[:, 0].copy())
        except Full:
            backlog.set()
            failed.set()
            raise sd.CallbackAbort

    def process():
        try:
            for audio in phrases(audio_batches(blocks), rate, settings):
                text = transcribe(model, audio, settings)
                if text:
                    lines.append(text)
                    print(text, flush=True)
                    # Exactly one event per finalized phrase, including the stop-time flush.
                    if on_final is not None:
                        on_final(text)
        except Exception as exc:
            failed.set()
            print(f"\nRecognition failed. {exc}", flush=True)

    try:
        info = sd.query_devices(kind="input")
        rate = int(info["default_samplerate"])
        stream = sd.InputStream(
            samplerate=rate, channels=1, dtype="float32",
            blocksize=round(rate * BLOCK_SECONDS), callback=capture,
        )
    except (sd.PortAudioError, OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot open the default microphone. Check device and permissions. {exc}") from exc

    worker = Thread(target=process, name="recognition")
    worker.start()
    try:
        stream.start()
        print(f"Listening on {info['name']}. Press Enter to stop.", flush=True)
        try:
            wait_for_stop(stream, failed)
        except (KeyboardInterrupt, EOFError):
            print()
        if not stream.active and not failed.is_set():
            print("The microphone stream stopped unexpectedly.")
    except sd.PortAudioError as exc:
        print(f"Microphone error. Check Windows input permissions. {exc}")
    finally:
        try:
            stream.close()
        except (sd.PortAudioError, OSError) as exc:
            print(f"Could not close microphone cleanly. {exc}")
        if backlog.is_set():
            print("Recognition fell behind by two minutes. Capture stopped. Try a smaller model.")
        print("Microphone closed. Finishing transcription...", flush=True)
        # A full queue and a failed worker must never deadlock shutdown.
        while worker.is_alive():
            try:
                blocks.put(None, timeout=0.2)
                break
            except Full:
                continue
        worker.join()
    if overflow.is_set():
        print("Audio input overflowed. Some speech may be missing.")
    return "\n".join(lines)
