"""Shared configuration and local model layout. No inference or network imports."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
CEBUANO = MODELS / "whisper-turbo-cebuano"
DETECTOR = MODELS / "mms-lid-126"
CEBUANO_FILES = ("config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json", "model.bin")
DETECTOR_FILES = ("config.json", "model_quantized.onnx")

# Each entry specifies which spoken languages the detector may choose for a phrase.
MODES = {
    "mixed": ("Mixed Language", ("en", "tl", "ceb")),
    "auto": ("Automatic", ("en", "tl", "ceb")),
    "en": ("English", ("en",)),
    "tl": ("Tagalog / Filipino", ("tl",)),
    "ceb": ("Bisaya / Cebuano", ("ceb",)),
    "taglish": ("Taglish", ("tl", "en")),
    "ceb-en": ("Bisaya + English", ("ceb", "en")),
    "ceb-tl": ("Bisaya + Tagalog", ("ceb", "tl")),
}


@dataclass(frozen=True)
class Settings:
    voice: str = "en_US-lessac-high"
    speed: float = 1.0
    volume: float = 0.85
    whisper_model: str = "medium"
    language: str = "mixed"
    noise_reduction: bool = True
    hotwords: str = ""
    device: str = "cpu"
    beam_size: int = 5
    vad_threshold: float = 0.5
    silence_ms: int = 800
    serial_port: str = "auto"
    baud_rate: int = 115200

    def __post_init__(self):
        if not isinstance(self.voice, str) or not re.fullmatch(
            r"[a-z]{2,3}_[A-Z]{2}-[a-zA-Z0-9_]+-(?:x_low|low|medium|high)", self.voice
        ):
            raise ValueError("Use a Piper voice ID such as en_US-lessac-high.")
        if self.whisper_model not in ("base", "small", "medium", "large-v3"):
            raise ValueError("Choose base, small, medium or large-v3 for whisper_model.")
        if not isinstance(self.language, str) or (
            self.language not in MODES and not re.fullmatch(r"[a-z]{2,3}", self.language)
        ):
            raise ValueError("Select a language mode such as auto, tl, ceb or ceb-en.")
        if type(self.noise_reduction) is not bool:
            raise ValueError("Set noise_reduction to true or false.")
        if not isinstance(self.hotwords, str) or len(self.hotwords) > 250:
            raise ValueError("Use up to 250 characters of vocabulary for hotwords.")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Set device to cpu or cuda.")
        if not isinstance(self.serial_port, str) or not re.fullmatch(
            r"auto|off|COM[1-9][0-9]*", self.serial_port, re.IGNORECASE
        ):
            raise ValueError("Set serial_port to auto, off or a Windows port such as COM5.")
        if type(self.baud_rate) is not int or not 1200 <= self.baud_rate <= 2000000:
            raise ValueError("baud_rate must be an integer from 1200 to 2000000.")
        for key, low, high in (
            ("speed", 0.5, 2.0), ("volume", 0, 1), ("beam_size", 1, 10),
            ("vad_threshold", 0.1, 0.95), ("silence_ms", 300, 3000),
        ):
            value = getattr(self, key)
            types = (int,) if key in ("beam_size", "silence_ms") else (int, float)
            if type(value) not in types or not low <= value <= high:
                raise ValueError(f"{key} must be a number from {low} to {high}.")

    @property
    def languages(self):
        if self.language == "fil":
            return ("tl",)
        return MODES.get(self.language, ("", (self.language,)))[1]

    @property
    def voice_path(self):
        return MODELS / "piper" / (self.voice + ".onnx")

    @property
    def whisper_path(self):
        return MODELS / ("faster-whisper-" + self.whisper_model)

    @property
    def whisper_files(self):
        common = ("config.json", "tokenizer.json", "model.bin")
        if self.whisper_model == "large-v3":
            return common + ("vocabulary.json", "preprocessor_config.json")
        return common + ("vocabulary.txt",)


def load_settings(path=ROOT / "config.json"):
    try:
        return Settings(**json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Check {path}: {exc}") from exc


def require_files(paths):
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing {path}. Run download_models.py during setup.")
