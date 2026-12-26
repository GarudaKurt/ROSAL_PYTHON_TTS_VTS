"""Offline speech conversion console. Run download_models.py separately for setup."""
import os
from dataclasses import replace
from datetime import datetime

from speech.settings import ROOT, load_settings

# Set before importing either engine, even when the user has online Hub defaults.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MENU = """====================================
  OFFLINE SPEECH CONVERSION SYSTEM
====================================
[1] Text-to-Speech
[2] Speech-to-Text
[0] Exit
===================================="""


def number(label, default, low, high):
    while True:
        raw = input(f"{label} ({low} to {high}) [{default:g}]: ").strip()
        if not raw:
            return default
        try:
            value = float(raw)
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"Enter a number from {low} to {high}, or press Enter for the default.")


def offer_save(kind, suffix, data):
    while True:
        answer = input(f"Save as {suffix.upper()}? [y/N]: ").strip().lower()
        if answer in ("", "n", "no"):
            return
        if answer in ("y", "yes"):
            break
        print("Enter y or n.")
    folder = ROOT / "output"
    folder.mkdir(exist_ok=True)
    path = folder / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}.{suffix}"
    with path.open("xb") as file:
        file.write(data)
    print(f"Saved {path}")


def speak(settings):
    text = input("Enter text (blank to cancel): ").strip()
    if not text:
        return
    speed = number("Speed multiplier", settings.speed, 0.5, 2)
    volume = number("Volume %", round(settings.volume * 100, 4), 0, 100)
    print("Generating speech...", flush=True)
    from speech.audio import play, wav_bytes
    from speech.tts import synthesize

    samples, rate = synthesize(text, settings.voice_path, speed, volume / 100)
    try:
        play(samples, rate)
    except Exception as exc:
        print(f"Playback failed. Check the default output device and sounddevice. {exc}")
    offer_save("speech", "wav", wav_bytes(samples, rate))


LANGUAGE_MENU = """====================================
     SELECT RECOGNITION LANGUAGE
====================================
[1] English
[2] Tagalog (Filipino)
[3] Bisaya (Cebuano)
[4] Mixed Language (English, Tagalog, Bisaya)
[0] Back to Main Menu
===================================="""


def choose_language(settings):
    options = {"1": "en", "2": "tl", "3": "ceb", "4": "mixed"}
    while True:
        print(LANGUAGE_MENU)
        choice = input("Select an option: ").strip()
        if choice == "0":
            return None
        if not choice:
            return settings
        if choice in options:
            return replace(settings, language=options[choice])
        print("Choose 1, 2, 3, 4 or 0.")


def listen(settings):
    settings = choose_language(settings)
    if settings is None:
        return
    from speech.arduino import serial_session
    from speech.stt import record

    with serial_session(settings) as link:
        print(f"Preparing {settings.language} recognition on {settings.device}...", flush=True)
        transcript = record(settings, on_final=link.send if link else None)
    if transcript:
        offer_save("transcript", "txt", (transcript + "\n").encode("utf-8"))
    else:
        print("No speech was transcribed.")


def main():
    while True:
        print(MENU)
        try:
            choice = input("Select an option: ").strip()
            if choice == "0":
                return
            if choice not in ("1", "2"):
                print("Choose 1, 2 or 0.")
                continue
            settings = load_settings()
            if choice == "1":
                speak(settings)
            else:
                listen(settings)
        except EOFError:
            return
        except KeyboardInterrupt:
            print("\nCancelled.")
        except ImportError as exc:
            print(f"Dependency error. Run python -m pip install -r requirements.txt. {exc}")
        except Exception as exc:
            print(f"Operation failed. {exc}")


if __name__ == "__main__":
    main()
