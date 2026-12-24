"""Piper speech synthesis with a single cached, local voice."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime
from piper import PhonemeType, PiperVoice, SynthesisConfig

from .settings import require_files


@lru_cache(maxsize=1)
def load_voice(path):
    require_files((path, Path(str(path) + ".json")))
    onnxruntime.disable_telemetry_events()
    try:
        voice = PiperVoice.load(path, use_cuda=False)
    except Exception as exc:
        raise RuntimeError(f"Cannot load Piper voice {path}. Check the ONNX/JSON pair. {exc}") from exc
    # Piper's Pinyin phonemizer can fetch data on first use.
    if voice.config.phoneme_type == PhonemeType.PINYIN:
        raise ValueError("Select an offline eSpeak or text-based Piper voice.")
    return voice


def synthesize(text, voice_path, speed, volume):
    voice = load_voice(voice_path)
    options = SynthesisConfig(length_scale=voice.config.length_scale / speed, volume=volume)
    rate = voice.config.sample_rate
    pause = np.zeros(round(rate * 0.18 / speed), dtype=np.float32)
    pieces = []
    for chunk in voice.synthesize(text, syn_config=options):
        if pieces:
            pieces.append(pause)
        pieces.append(chunk.audio_float_array)
    if not pieces:
        raise ValueError("Piper found no speakable text. Try a sentence with words.")
    return np.concatenate(pieces), rate
