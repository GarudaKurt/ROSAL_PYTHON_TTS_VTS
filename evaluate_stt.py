"""Score local labeled speech clips without a microphone, serial port or network."""
import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from main import load_settings  # Set runtime offline flags before importing the engines.
from faster_whisper.audio import decode_audio
from scipy.signal import butter, sosfilt

from speech.settings import MODES
from speech.stt import RATE, load_model, transcribe


def word_errors(reference, hypothesis):
    """Return edit distance and reference size, ignoring case and punctuation."""
    def words(text):
        return re.findall(r"[^\W_]+", text.casefold())

    source, target = words(reference), words(hypothesis)
    if not source:
        raise ValueError("Each clip needs a nonempty reference.")
    previous = list(range(len(target) + 1))
    for i, token in enumerate(source, 1):
        current = [i]
        for j, other in enumerate(target, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (token != other)))
        previous = current
    return previous[-1], len(source)


def evaluate(manifest, mode):
    settings = load_settings()
    counts = defaultdict(lambda: [0, 0])
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        for row in rows:
            path = manifest.parent / row["file"]
            label = row["language"].strip()
            if label not in MODES:
                raise ValueError(f"Unsupported language mode in CSV: {label}")
            config = replace(settings, language=mode or label)
            samples = decode_audio(str(path), sampling_rate=RATE)
            if not RATE // 5 <= len(samples) <= 25 * RATE:
                raise ValueError(f"Provide one 0.2 to 25 second phrase per clip: {path}")
            audio = sosfilt(butter(2, 75, "highpass", fs=RATE, output="sos"), samples)
            result = transcribe(load_model(config), audio.astype("float32"), config)
            edits, length = word_errors(row["reference"], result)
            counts[label][0] += edits
            counts[label][1] += length
            print(f"{path.name} | {edits}/{length} | {result}", flush=True)
    if not counts:
        raise ValueError("No labeled clips in the CSV.")
    for label, (edits, length) in counts.items():
        print(f"{label} | Word error rate {edits / length:.1%} ({edits}/{length})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with file,language,reference columns")
    parser.add_argument("--mode", choices=MODES, help="Override the language choice for all clips")
    args = parser.parse_args()
    try:
        evaluate(args.manifest, args.mode)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        sys.exit(f"Evaluation failed. {exc}")
