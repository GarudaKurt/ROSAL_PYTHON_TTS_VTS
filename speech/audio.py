"""Device-independent audio conversion and WAV encoding."""
import io
import wave
from math import gcd

import numpy as np
from scipy.signal import resample_poly


def resample(samples, source_rate, target_rate):
    if source_rate == target_rate:
        return samples
    factor = gcd(source_rate, target_rate)
    return resample_poly(samples, target_rate // factor, source_rate // factor)


def wav_bytes(samples, rate):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return data.getvalue()


def play(samples, rate):
    import sounddevice as sd

    native = int(sd.query_devices(kind="output")["default_samplerate"])
    audio = np.clip(resample(samples, rate, native), -1, 1)
    try:
        sd.play(audio, native, blocking=True)
    finally:
        sd.stop()
