"""Local round-trip smoke test. No microphone, playback, audio files or downloads."""
import io
import sys
import wave
from unittest.mock import patch


def main():
    # Fail on a Python network attempt even if the computer is connected.
    def forbid_network(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError(f"Unexpected network access ({event})")

    sys.addaudithook(forbid_network)
    from main import load_settings
    import numpy as np
    import serial
    import sounddevice as sd
    from speech.arduino import ArduinoLink, encode_line
    from speech.audio import resample, wav_bytes
    from speech.tts import synthesize
    from speech.stt import record, BLOCK_SECONDS

    settings = load_settings()
    if not settings.voice.startswith("en_") or settings.language not in ("en", "auto"):
        sys.exit("This English test requires an English voice and language en or auto.")
    prompt = "The quick brown fox jumps over the lazy dog."
    print(f"Testing Piper and Whisper {settings.whisper_model} with: {prompt}", flush=True)
    samples, rate = synthesize(prompt, settings.voice_path, 1.0, 0.85)
    with wave.open(io.BytesIO(wav_bytes(samples, rate)), "rb") as wav:
        if wav.getnframes() != len(samples) or wav.getframerate() != rate:
            sys.exit("WAV check failed.")

    # Exercise resampling, pause detection and final flush with two utterances.
    native = 44100
    speech = resample(samples, rate, native)
    silence = np.zeros(int(native * (settings.silence_ms / 1000 + 0.9)), dtype=np.float32)
    audio = np.concatenate((speech, silence, speech))
    size = round(native * BLOCK_SECONDS)
    device = {"name": "simulated microphone", "default_samplerate": native}

    with patch.object(sd, "query_devices", return_value=device), patch.object(sd, "InputStream") as stream:
        def send_audio(_stream, _failed):
            callback = stream.call_args.kwargs["callback"]
            for start in range(0, len(audio), size):
                block = audio[start:start + size, None]
                callback(block, len(block), None, None)

        print("Using a simulated pySerial loopback. No physical port will be opened.")
        with serial.serial_for_url("loop://", baudrate=settings.baud_rate) as port:
            link = ArduinoLink(port)
            with patch.object(port, "write", wraps=port.write) as write:
                result = record(settings, wait_for_stop=send_audio, on_final=link.send)
                sent = [call.args[0] for call in write.call_args_list]
            expected = [encode_line(line) for line in result.splitlines()]
            if link.failed or len(sent) != 2 or sent != expected or port.in_waiting:
                sys.exit("Serial loopback failed. Expected one message per phrase.")

    words = [word.strip(".,!?").lower() for word in result.split()]
    if any(words.count(word) < 2 for word in ("quick", "brown", "fox", "lazy", "dog")):
        sys.exit("Round trip did not recover the expected words twice. Review output above.")
    print("Offline speech and serial loopback passed.")


if __name__ == "__main__":
    main()
