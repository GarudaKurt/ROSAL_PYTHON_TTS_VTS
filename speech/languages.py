"""Phrase-level language selection and local model loading."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from faster_whisper import WhisperModel

from .settings import CEBUANO, CEBUANO_FILES, DETECTOR, DETECTOR_FILES, require_files

LABELS = {"eng": "en", "tgl": "tl", "ceb": "ceb"}


class Detector:
    """MMS labels include Cebuano even though Whisper has no Cebuano token."""

    def __init__(self):
        require_files(DETECTOR / name for name in DETECTOR_FILES)
        config = json.loads((DETECTOR / "config.json").read_text(encoding="utf-8"))
        self.index = {LABELS[v]: int(k) for k, v in config["id2label"].items() if v in LABELS}
        if set(self.index) != set(LABELS.values()):
            raise ValueError("MMS configuration must contain eng, tgl and ceb.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(
            str(DETECTOR / "model_quantized.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def choose(self, audio, candidates):
        # Bound CPU cost on long monologues. The model expects zero-mean unit-variance audio.
        clip = audio[:160000]
        values = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
        scores = self.session.run(None, {"input_values": values[None].astype(np.float32)})[0][0]
        return max(candidates, key=lambda code: scores[self.index[code]])


@lru_cache(maxsize=1)
def detector():
    return Detector()


@lru_cache(maxsize=2)
def whisper(folder: Path, device: str):
    return WhisperModel(
        str(folder), device=device, local_files_only=True,
        compute_type="float16" if device == "cuda" else "int8",
    )


@dataclass
class Recognizer:
    general: WhisperModel | None
    cebuano: WhisperModel | None
    detector: Detector | None

    def select(self, audio, languages):
        if len(languages) == 1:
            language = languages[0]
        else:
            language = self.detector.choose(audio, languages)
        if language == "ceb":
            # The tested Cebuano checkpoint works with Whisper's Tagalog decoder token.
            return self.cebuano, "tl"
        return self.general, language


def load_recognizer(settings):
    languages = settings.languages
    needs_general = any(code != "ceb" for code in languages)
    if needs_general:
        require_files(settings.whisper_path / name for name in settings.whisper_files)
    if "ceb" in languages:
        require_files(CEBUANO / name for name in CEBUANO_FILES)
    identify = detector() if len(languages) > 1 else None
    general = whisper(settings.whisper_path, settings.device) if needs_general else None
    if general and any(code != "ceb" and code not in general.supported_languages for code in languages):
        raise ValueError(f"Unsupported language '{settings.language}'.")
    cebuano = whisper(CEBUANO, settings.device) if "ceb" in languages else None
    return Recognizer(general, cebuano, identify)
