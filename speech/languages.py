"""Local models and language selection across or within phrases."""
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

    def scores(self, audio, candidates):
        # Bound CPU cost on long monologues. The model expects zero-mean unit-variance audio.
        clip = audio[:160000]
        values = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
        scores = self.session.run(None, {"input_values": values[None].astype(np.float32)})[0][0]
        return np.array([scores[self.index[code]] for code in candidates])

    def choose(self, audio, candidates):
        return candidates[int(np.argmax(self.scores(audio, candidates)))]


def boundaries(audio):
    """Place candidate switches at quiet syllable gaps, keeping at least 1.6 s of context."""
    step = 320  # 20 ms at 16 kHz
    frames = audio[:len(audio) // step * step].reshape(-1, step)
    power = np.mean(frames ** 2, axis=1)
    points = [0]
    start = 0
    while len(power) - start >= 180:
        # Search for 80 ms of low energy, favoring gaps near the three-second mark.
        candidates = np.arange(start + 80, min(start + 226, len(power) - 79))
        energy = np.convolve(power[start:], np.ones(4) / 4, mode="same")
        relative = candidates - start
        cost = (energy[relative] + 1e-10) * (1 + ((relative - 150) / 50) ** 2)
        start = int(candidates[cost.argmin()])
        points.append(start * step)
    return points + [len(audio)]


def language_path(scores, switch_cost=2.0):
    """Find the most likely sequence, penalizing switches on ambiguous short words."""
    total = scores[0]
    back = []
    penalty = switch_cost * (1 - np.eye(len(total)))
    for row in scores[1:]:
        transitions = total[:, None] - penalty
        back.append(transitions.argmax(axis=0))
        total = row + transitions.max(axis=0)
    path = [int(total.argmax())]
    for choices in reversed(back):
        path.append(int(choices[path[-1]]))
    return path[::-1]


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

    def spans(self, audio, settings):
        """Coalesce adjacent decisions before decoding. No samples are replayed."""
        languages = settings.languages
        if settings.language != "mixed":
            yield audio, self.select(audio, languages)
            return
        cuts = boundaries(audio)
        scores = [self.detector.scores(audio[a:b], languages) for a, b in zip(cuts, cuts[1:])]
        path = language_path(scores)
        # If short windows disagree weakly and no switch stands out, use longer context.
        if len(path) > 1 and len(set(path)) == 1:
            ranked = np.sort(np.mean(scores, axis=0))
            if ranked[-1] - ranked[-2] < 1.0:
                yield audio, self.select(audio, languages)
                return
        start = 0
        for i, label in enumerate(path, 1):
            if i == len(path) or label != path[i]:
                part = audio[start:cuts[i]]
                yield part, self.select(part, (languages[label],))
                start = cuts[i]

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
