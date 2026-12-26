# Offline Speech Conversion System

Windows 11 · 64-bit Python 3.10 · Piper · Faster-Whisper · pySerial

If the project already contains `.venv` and the installed `models` folder, double-click **run.bat**. In Git Bash use `./.venv/Scripts/python.exe main.py`. For a fresh copy, complete setup below. Piper uses the same English (US) Lessac high voice. Dictation defaults to automatic selection among English, Tagalog and Cebuano. Inference runs on the CPU by default.

## Multilingual dictation

Select **2** in the main menu, then **4** for mixed speech. Enter accepts the configured default. A language choice applies to one recording.

| Key | Mode | Config value | When to use it |
| --- | --- | --- | --- |
| 1 | English | `en` | English, including Filipino-accented English |
| 2 | Tagalog (Filipino) | `tl` | Mostly Tagalog |
| 3 | Bisaya (Cebuano) | `ceb` | Mostly Cebuano, especially short questions and commands |
| 4 | Mixed Language (English, Tagalog, Bisaya) | `mixed` | Taglish, Bisaya-English, Bisaya-Tagalog and three-language conversations |
| 0 | Back to Main Menu | | Return without opening a serial port or microphone |

**Mixed Language** uses a local MMS model to detect switches between phrases and within a phrase. For phrases at least 3.6 seconds long it looks for quieter places to divide speech into roughly three-second windows. It penalizes uncertain switches and merges neighboring windows assigned to the same language. English and Tagalog use multilingual Whisper. Cebuano uses its own fine-tuned checkpoint. Both run through Faster-Whisper with translation disabled. The app joins the results in spoken order before printing, saving and sending one finalized UTF-8 line to the Arduino. Internal fragments and language labels stay off the serial port.

Short phrases and isolated borrowed words rely on a single multilingual decode. Rapid switches, overlapping voices, names and dialect spellings can still be missed. On a CPU, the detector and multiple decoding passes can take longer than the spoken phrase. A fixed language avoids detection errors and uses less processing time. For mostly Cebuano speech, start with **3**. See the [recording comparison and local test instructions](EVALUATION.md).

For comparison, `"language": "auto"` in `config.json` selects one language per phrase when you press Enter. The configuration also accepts `taglish`, `ceb-en` and `ceb-tl` for phrase-level detection limited to a pair. Selecting **4** always activates all three languages and the within-phrase detector.

**Upgrading an existing installation** only requires the additional models. From the project directory, run `./.venv/Scripts/python.exe download_models.py --engine multilingual` once while online. The two additional downloads total about 2.6 GB. If these files are missing, manual English and Tagalog still work with the original model. Manual Cebuano needs only the Cebuano checkpoint. For a fresh install, the full setup below includes all models.

## Use the console

**Arduino output is enabled by default for option 2.** With the [receiver sketch and setup guide](arduino/README.md), each finalized phrase goes to the selected serial device over USB. Python shows the board's reply with an `[Arduino]` prefix. Set `"serial_port": "off"` in `config.json` for local-only dictation. Option 1 never opens a serial port.

- **1 — Text-to-Speech**. Enter a line of text. Press Enter twice to accept the default speed and volume, or enter a multiplier and a percentage. The app plays the result through the default speakers. Enter `y` to save a mono 16-bit PCM WAV at the voice's native rate. Saving remains available if the output device fails. Blank text cancels.
- **2 — Speech-to-Text**. Wait for **Listening** before speaking. The first model load can take several seconds. Pause briefly between thoughts. Each completed phrase appears when recognition finishes. **Press Enter to stop.** The app closes the microphone, processes remaining audio, and offers to save a UTF-8 TXT file if it recognized speech. A pause ends a phrase and leaves the microphone running.
- **0 — Exit**. Each operation returns to the menu. Saved files have timestamped names in `output\` next to `main.py`. The console prints the full path. Choosing `n` or pressing Enter at the save prompt skips the save.

The app keeps microphone samples in memory and does not save recordings. Anyone with access to the console or saved files can read the text. The offline runtime uses local model paths, requires a local tokenizer, enables Hugging Face offline mode and disables ONNX Runtime telemetry. No API key, account or paid service is required.

## Install on Windows 11

1. Install 64-bit [CPython 3.10 for Windows](https://www.python.org/downloads/release/python-31011/) with pip and the Python launcher. The app targets the official Windows Python distribution. If a native DLL is missing, install the [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe).
2. Extract the source into a writable directory. Open PowerShell there. Allow about 11 GB for the environment, downloads and model copies. Create a virtual environment.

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

The additional [Cebuano Turbo model](https://huggingface.co/arrow2026/whisper-turbo-cebuano-epoch1-ct2) and [quantized MMS language detector](https://huggingface.co/Xenova/mms-lid-126) are pinned to tested revisions in `download_models.py`. The [original MMS detector](https://huggingface.co/facebook/mms-lid-126) lists CC BY-NC 4.0. The Cebuano Turbo repository has no model card. Check terms before commercial use or redistribution. The source ZIP excludes all weights and recordings.

For manual installation, copy the four directories below from a prepared machine. For the detector, the upstream file `onnx/model_quantized.onnx` goes directly into `mms-lid-126`.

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
  whisper-turbo-cebuano/
    config.json
    model.bin
    tokenizer.json
    vocabulary.json
    preprocessor_config.json
  mms-lid-126/
    config.json
    model_quantized.onnx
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
| `whisper_model` | `medium` | General English and Tagalog model. Choose `base`, `small`, `medium` or `large-v3` |
| `language` | `mixed` | Default for the recording prompt. See the modes above |
| `hotwords` | `""` | Optional comma-separated names or terms such as `"Mandaue, Lapu-Lapu, Arduino"`, up to 250 characters. Hints may bias unrelated speech |
| `noise_reduction` | `true` | Attenuate persistent noise on low-contrast phrases. Set to `false` to skip the spectral filter |
| `device` | `cpu` | CPU INT8 or NVIDIA `cuda` FP16 for recognition. Piper uses CPU |
| `beam_size` | `5` | Integer from 1 to 10. Lower values reduce decoding work |
| `vad_threshold` | `0.5` | Speech probability cutoff from 0.1 to 0.95. Raise for false triggers or lower for quiet speech |
| `silence_ms` | `800` | Pause length from 300 to 3000 milliseconds. Increase to keep more words together |
| `serial_port` | `"auto"` | Detect Arduino, name a specific port such as `"COM5"`, or use `"off"` |
| `baud_rate` | `115200` | Match `BAUD_RATE` in the sketch and Serial Monitor |

The microphone stream uses the default input rate. The app resamples to 16 kHz mono, reduces low-frequency rumble with a 75 Hz high-pass filter and runs Faster-Whisper's bundled Silero voice activity detector. This filters silence and some nonspeech noise. Other voices and loud overlapping sounds can still affect recognition. Use a close microphone and reduce nearby speech. Accuracy depends on the speaker, language, recording quality and model. The self-test checks basic operation and cannot measure accuracy for a particular room.

The app looks for a quiet point between 22 and 25 seconds to split uninterrupted speech. A word can be split if there is no pause. Audio capture continues while previous phrases are processed. If recognition falls two minutes behind, the app stops capture, warns you and finishes queued audio. For sustained dictation on a slower CPU, choose a fixed language and try a beam size of 3. Changing `whisper_model` only affects the general decoder. Automatic mode holds two recognizers and the detector in memory. Restart the application after changing models to release previously cached weights.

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
