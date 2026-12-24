# Offline Speech Conversion System

Windows 11 · 64-bit Python 3.10 · Piper · Faster-Whisper · pySerial

If the project already contains `.venv` and the installed `models` folder, double-click **run.bat**. For a fresh copy, complete setup below. The default configuration uses English (US) Lessac high for speech and multilingual Whisper medium with English selected for dictation. Inference runs on the CPU by default.

## Use the console

**Arduino output is enabled by default for option 2.** With the [receiver sketch and setup guide](arduino/README.md), each finalized phrase goes to the selected serial device over USB. Python shows the board's reply with an `[Arduino]` prefix. Set `"serial_port": "off"` in `config.json` for local-only dictation. Option 1 never opens a serial port.

- **1 — Text-to-Speech**. Enter a line of text. Press Enter twice to accept the default speed and volume, or enter a multiplier and a percentage. The app plays the result through the default speakers. Enter `y` to save a mono 16-bit PCM WAV at the voice's native rate. Saving remains available if the output device fails. Blank text cancels.
- **2 — Speech-to-Text**. Wait for **Listening** before speaking. The first model load can take several seconds. Pause briefly between thoughts. Each completed phrase appears when recognition finishes. **Press Enter to stop.** The app closes the microphone, processes remaining audio, and offers to save a UTF-8 TXT file if it recognized speech. A pause ends a phrase and leaves the microphone running.
- **0 — Exit**. Each operation returns to the menu. Saved files have timestamped names in `output\` next to `main.py`. The console prints the full path. Choosing `n` or pressing Enter at the save prompt skips the save.

The app keeps microphone samples in memory and does not save recordings. Anyone with access to the console or saved files can read the text. The offline runtime uses local model paths, requires a local tokenizer, enables Hugging Face offline mode and disables ONNX Runtime telemetry. No API key, account or paid service is required.

## Install on Windows 11

1. Install 64-bit [CPython 3.10 for Windows](https://www.python.org/downloads/release/python-31011/) with pip and the Python launcher. The app targets the official Windows Python distribution. If a native DLL is missing, install the [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe).
2. Extract the source into a writable directory. Open PowerShell there. Keep about 5 GB free for the default environment, downloads and model copies. Create a virtual environment.

```powershell
py -3.10 -m venv .venv
```

If `py` cannot find the interpreter, use its actual path. For a per-user installation the command is usually

```powershell
& "$env:USERPROFILE\AppData\Local\Programs\Python\Python310\python.exe" -m venv .venv
```

3. While connected to the internet, install the packages and models. The commands use the environment's interpreter directly, so PowerShell script activation is unnecessary.

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe download_models.py
```

4. Disconnect if desired and run the English self-test. It synthesizes a sentence and passes it twice through a simulated microphone at 44.1 kHz. It checks WAV encoding, silence detection, transcription and one serial message per finalized phrase using pySerial loopback. It blocks Python socket connections and DNS lookups. It does not open a physical microphone, speaker or COM port.

```powershell
.\.venv\Scripts\python.exe check_offline.py
```

5. Start with `.\run.bat` or use the following command.

```powershell
.\.venv\Scripts\python.exe main.py
```

For a hardware check, select 1, enter a short sentence and check the playback. Then select 2, speak into the default microphone, pause, and press Enter. Check both file types in `output\` after answering `y`.

## Models and setup options

The downloader uses public model repositories and reuses matching files in the local Hugging Face cache. The default [Piper voice](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/high) is about 114 MB and [Faster-Whisper medium](https://huggingface.co/Systran/faster-whisper-medium/tree/main) is about 1.53 GB. A Windows cache warning about symlinks is harmless and may mean extra disk space is used. The inference folder is self-contained.

For manual installation, download the actual files from the links above or copy the entire `models` folder from a prepared machine. Preserve these names and directories.

```text
models/
  piper/
    en_US-lessac-high.onnx
    en_US-lessac-high.onnx.json
  faster-whisper-medium/
    config.json
    model.bin
    tokenizer.json
    vocabulary.txt
```

- To change a model, edit `config.json` first. Run `.\.venv\Scripts\python.exe download_models.py --engine tts` for a new voice or use `--engine stt` for a new recognizer. Restart the app. Existing files are skipped. Add `--force` to replace damaged files while online.
- For speech, choose a compatible voice ID from the [Piper voice catalog](https://huggingface.co/rhasspy/piper-voices/tree/main), for example `en_US-lessac-medium`. Use the file stem without `.onnx`. Match the voice language to the text. The app supports eSpeak and text phonemizers. It rejects Pinyin voices that may fetch extra resources. Review the model card and [Piper license](https://pypi.org/project/piper-tts/1.4.2/) before redistributing voices or software.
- For dictation, `base` and [small](https://huggingface.co/Systran/faster-whisper-small/tree/main) use less memory and generally respond faster. `medium` favors accuracy on CPU. [large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main) requires more memory and processing time. It uses `vocabulary.json` and `preprocessor_config.json` in place of `vocabulary.txt`. The installer handles these differences. Use CTranslate2-converted Faster-Whisper models.
- To prepare a fully disconnected second computer, use a matching Windows x64 Python 3.10 machine to download packages with `.\.venv\Scripts\python.exe -m pip download --only-binary=:all: -r requirements.txt -d wheels`. Copy the source, `models` and `wheels` to the target. Create a fresh virtual environment there and run `.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheels -r requirements.txt`. Skip the online installation and model download steps. Virtual environments contain machine-specific paths.

## Configure conversion

Edit `config.json` with a text editor. Use JSON numbers without quotes for numeric settings. The app reads the file each time you choose an operation. The prompts for speed and volume override defaults for one conversion.

| Setting | Default | Effect |
| --- | --- | --- |
| `voice` | `en_US-lessac-high` | Local Piper voice ID |
| `speed` | `1.0` | 0.5 to 2.0 times normal speed |
| `volume` | `0.85` | 0 to 1 in JSON, equivalent to 0 to 100% at the prompt. Affects playback and WAV |
| `whisper_model` | `medium` | `base`, `small`, `medium` or `large-v3` |
| `language` | `en` | Whisper language code or `auto` for per-phrase detection. A fixed language helps with short phrases |
| `device` | `cpu` | CPU INT8 or NVIDIA `cuda` FP16 for recognition. Piper uses CPU |
| `beam_size` | `5` | Integer from 1 to 10. Lower values reduce decoding work |
| `vad_threshold` | `0.5` | Speech probability cutoff from 0.1 to 0.95. Raise for false triggers or lower for quiet speech |
| `silence_ms` | `800` | Pause length from 300 to 3000 milliseconds. Increase to keep more words together |
| `serial_port` | `"auto"` | Detect Arduino, name a specific port such as `"COM5"`, or use `"off"` |
| `baud_rate` | `115200` | Match `BAUD_RATE` in the sketch and Serial Monitor |

The microphone stream uses the default input rate. The app resamples to 16 kHz mono, reduces low-frequency rumble with a 75 Hz high-pass filter and runs Faster-Whisper's bundled Silero voice activity detector. This filters silence and some nonspeech noise. Other voices and loud overlapping sounds can still affect recognition. Use a close microphone and reduce nearby speech. Accuracy depends on the speaker, language, recording quality and model. The self-test checks basic operation and cannot measure accuracy for a particular room.

The app looks for a quiet point between 22 and 25 seconds to split uninterrupted speech. A word can be split if there is no pause. Audio capture continues while previous phrases are processed. If recognition falls two minutes behind, the app stops capture, warns you and finishes queued audio. For sustained dictation on a slower CPU, try `small` and a beam size of 3. Longer sessions may take time to finish after you press Enter.

## Optional NVIDIA acceleration

1. Use an NVIDIA GPU with sufficient free VRAM and FP16 support. Install the NVIDIA driver, CUDA 12 with cuBLAS and cuDNN 9 for CUDA 12 as described in the [Faster-Whisper GPU instructions](https://github.com/SYSTRAN/faster-whisper#gpu). Make the DLL directories available on the Windows `PATH` and reopen PowerShell.
2. Check visibility with `.\.venv\Scripts\python.exe -c "import ctranslate2 as c; print(c.get_cuda_device_count())"`.
3. Set `"device": "cuda"` in `config.json` and run `check_offline.py` using the virtual environment. A nonzero device count alone cannot confirm DLL compatibility. If the GPU runs out of memory or fails to initialize, select a smaller model or switch back to `"cpu"`.

## Troubleshooting and tests

- **No microphone**. In Windows Settings under Privacy & security → Microphone, allow microphone access and desktop app access. In System → Sound select the intended default input. Close other apps using exclusive mode and restart the console.
- **No playback**. Check the default output, Windows volume mixer and console volume prompt. Try saving the WAV. List available devices with `.\.venv\Scripts\python.exe -m sounddevice`.
- **Import or DLL errors**. Verify 64-bit Python, install the x64 runtime and repeat the package installation with the environment's interpreter.
- **Model error**. Check the exact file names and the voice JSON pairing. Use the installer with `--force` to refresh the selected model. Stop the app first.
- **Unit tests**. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. These tests use simulated devices and require the packages, without model downloads.

The menu and saves live in `main.py`. The `speech` package separates configuration, audio conversion, synthesis, recognition and Arduino communication. `download_models.py` is the only model installer.
