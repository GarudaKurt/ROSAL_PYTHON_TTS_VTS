"""Offline phrase detection, microphone capture and Faster-Whisper decoding."""
import sys
from queue import Full, Queue
from threading import Event, Thread

import numpy as np
import onnxruntime
from faster_whisper.vad import get_speech_timestamps, get_vad_model
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, istft, sosfilt, stft

from .audio import resample
from .languages import load_recognizer

RATE = 16000
BLOCK_SECONDS = 0.05
MAX_PHRASE = 25 * RATE
PAD = RATE // 4


def load_model(settings):
    try:
        onnxruntime.disable_telemetry_events()
        recognizer = load_recognizer(settings)
        get_vad_model()
        return recognizer
    except FileNotFoundError:
        raise
    except Exception as exc:
        hint = " Try setting device to cpu." if settings.device == "cuda" else ""
        raise RuntimeError(f"Cannot load {settings.language} recognition.{hint} {exc}") from exc


def reduce_noise(audio):
    """Attenuate steady background frequencies conservatively, preserving soft consonants."""
    if len(audio) < RATE // 2:
        return audio
    # Only engage on low-contrast audio. Filtering clean speech can increase word errors.
    frames = audio[:len(audio) // 320 * 320].reshape(-1, 320)
    low, high = np.percentile(np.mean(frames ** 2, axis=1), [10, 90])
    if low <= 1e-10 or high / low > 10 ** (15 / 10):
        return audio
    _, _, spectrum = stft(audio, fs=RATE, nperseg=512, noverlap=384)
    power = np.abs(spectrum) ** 2
    floor = np.percentile(power, 15, axis=1, keepdims=True)
    # At most 6 dB of attenuation. Smooth the mask to reduce musical noise.
    gain = np.clip(1 - 1.5 * floor / (power + 1e-12), 0.5, 1.0)
    gain = uniform_filter1d(gain, 5, axis=1)
    _, clean = istft(spectrum * gain, fs=RATE, nperseg=512, noverlap=384)
    return clean[:len(audio)].astype(np.float32)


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
    parts = []
    for samples, (decoder, language) in model.spans(audio, settings):
        if settings.noise_reduction:
            samples = reduce_noise(samples)
        segments, _ = decoder.transcribe(
            samples, language=language, task="transcribe", without_timestamps=True,
            beam_size=settings.beam_size, temperature=0.0, condition_on_previous_text=False,
            vad_filter=False, hotwords=settings.hotwords.strip() or None,
        )
        text = "".join(segment.text for segment in segments).strip()
        if text:
            parts.append(text)
    return " ".join(parts)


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
