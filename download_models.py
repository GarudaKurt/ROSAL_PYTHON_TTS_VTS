"""One-time installation only. Never imported by the console."""
import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from speech.settings import load_settings

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")


def files(settings, engine):
    if engine in ("both", "stt"):
        for name in settings.whisper_files:
            yield f"Systran/faster-whisper-{settings.whisper_model}", name, settings.whisper_path / name
    if engine in ("both", "tts"):
        locale, speaker, quality = settings.voice.split("-")
        folder = f"{locale.split('_')[0]}/{locale}/{speaker}/{quality}"
        for suffix in (".onnx.json", ".onnx"):
            name = settings.voice + suffix
            yield "rhasspy/piper-voices", f"{folder}/{name}", settings.voice_path.parent / name


def install(repo, name, dest, force):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    if not force and dest.is_file() and dest.stat().st_size:
        print(f"Already installed: {dest.name}")
        return
    print(f"Installing {name} ...", flush=True)
    cached = None if force else try_to_load_from_cache(repo, name)
    if not isinstance(cached, str):
        cached = hf_hub_download(repo, name, token=False, force_download=force)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Interrupted installs must never leave a truncated model at the final path.
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        shutil.copyfile(cached, staging)
        staging.replace(dest)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["tts", "stt", "both"], default="both")
    parser.add_argument("--force", action="store_true", help="Re-download and replace model files")
    args = parser.parse_args()
    try:
        for repo, name, dest in files(load_settings(), args.engine):
            install(repo, name, dest, args.force)
    except ImportError as exc:
        sys.exit(f"Install requirements.txt first. {exc}")
    except Exception as exc:
        sys.exit(f"Model setup failed. Check network, model names and free disk space.\n{exc}")
    print("Selected models installed. You can now use the app offline.")


if __name__ == "__main__":
    main()
