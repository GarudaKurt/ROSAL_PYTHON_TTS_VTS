# Offline speech recognition evaluation

For Cebuano dictation, select **2 → 3**. For speech with language switches, select **2 → 4**. The default detects languages within and across phrases. The decoder comparison below uses a fixed language to isolate the contribution of the model.

## Cebuano decoder comparison

I scored one excerpt per speaker from 11 speakers marked native in [Silencio's Cebuano spontaneous speech test split](https://huggingface.co/datasets/SilencioNetwork/cebuano-speech). The 93.65 seconds of speech and short margins contained 232 reference words. I used the same segments for each model. Results apply to these excerpts only.

| Decoder | Word edits | Word error rate |
| --- | ---: | ---: |
| [Cebuano Whisper Turbo, CTranslate2](https://huggingface.co/arrow2026/whisper-turbo-cebuano-epoch1-ct2) | 45 | **19.4%** |
| [PHCodeSwitch Davao Cebuano, Whisper Small](https://huggingface.co/eemberda/phcodeswitch-ceb-dvo) | 70 | 30.2% |
| [PLD Cebuano, Whisper Small](https://huggingface.co/sapinsapin/whisper-small-pld-ceb) | 71 | 30.6% |
| [Multilingual Whisper Medium](https://huggingface.co/Systran/faster-whisper-medium) | 106 | 45.7% |

**Choice.** Cebuano Turbo produced the fewest errors. The general Whisper Medium model remains available for English and Tagalog. The Cebuano checkpoint sometimes omits punctuation, changes spelling or joins adjacent words. Numbers and hardware commands should be checked before being used to control equipment.

**Scoring.** Word error rate is the number of word insertions, deletions and substitutions divided by the total number of reference words. Lower is better. Both texts were case-folded and tokenized into Unicode letters and digits, splitting at punctuation including apostrophes and hyphens. Differences in orthography such as `og` versus `ug` count as errors. WER does not measure punctuation or sentence meaning.

**Audio.** The clips come from human-validated transcripts with word timestamps. I selected the first available native-speaker entry per speaker in a subset of the dataset, started 250 ms before the first aligned word and cut near a word gap 6–11 seconds into speech. A short trailing margin was included. The [per-speaker results](examples/evaluation-results.csv) include zero-based test row numbers, times, word counts and edit counts. The rows are from the [Cebuano dataset](https://huggingface.co/datasets/SilencioNetwork/cebuano-speech/tree/3fad883d949f886ce47cab6f112290ddcb10ee42) and [Tagalog dataset](https://huggingface.co/datasets/SilencioNetwork/tagalog-filipino-speech). No source recordings or reference transcripts from those datasets are distributed here.

**Decoder settings.** Audio was averaged to mono, resampled from 48 kHz to 16 kHz and high-pass filtered at 75 Hz. All four decoders used Faster-Whisper 1.2.1, CTranslate2 4.9.4, CPU INT8, beam size 5, temperature 0, no timestamps, no previous-text context, and `task="transcribe"`. I used the same `tl` decoder token on all four checkpoints because Whisper has no native `ceb` token. The weights, rather than a made-up language token, provide Cebuano recognition. The two Small models were converted from safetensors for this comparison. The general and Turbo models were already in CTranslate2 format.

## Language selection and limitations

**Mode 4 including automatic switching.** I ran the installed system on 16 kHz PCM WAV excerpts using the local evaluator. The comparison below uses the same WAV files for both modes. The earlier decoder comparison was scored directly after resampling, before writing to PCM. Even small changes in sample values can affect decoding.

| Mode | Cebuano, 11 clips | Tagalog, 3 clips |
| --- | ---: | ---: |
| Mixed Language, within-phrase detection | **24.1%** (56/232) | **5.3%** (2/38) |
| Automatic, one choice per phrase | 24.6% (57/232) | 5.3% (2/38) |

These are word error rates on clips grouped by their main language. They do not measure accuracy on three-language sentences. The difference of one word edit is too small to draw a general conclusion. The local development copy includes the test manifest at `models/eval/samples.csv`. To repeat the run in Git Bash, use `./.venv/Scripts/python.exe evaluate_stt.py models/eval/samples.csv --mode mixed`. The source ZIP excludes the audio and its reference text.

**Phrase-level baseline.** I compared [MMS-LID-126](https://huggingface.co/Xenova/mms-lid-126) scores for `ceb`, `tgl` and `eng` using up to ten seconds of each excerpt. Cebuano won on 10 of 11 Cebuano recordings. One was identified as Tagalog. The three native Tagalog excerpts were all identified as Tagalog. The fixed Tagalog decoder made one edit across those 38 words. The English self-test uses a Piper sentence and pySerial loopback.

**Switching check.** I assembled an 8.66-second input from the beginning of CEB_011, the beginning of TGL_001 and an English question synthesized by Piper. I used it during tuning and passed it through the microphone callback with a simulated device. The silence detector kept one utterance. Mode 4 selected Cebuano, Tagalog and English in order, with boundaries near 2.92 and 6.26 seconds. The final text retained all three languages. It substituted “Would” for “Could” in English. A pySerial loopback received and echoed exactly one UTF-8 line. This checks the complete software path with a constructed input. It does not establish accuracy for one person switching languages naturally, or confirm a physical board connection.

Some clips contain English words within Cebuano or Tagalog speech. This is a small model-selection sample, with no independent held-out test for Cebu City, rapid three-language switching, or Cebuano–Tagalog switching within one sentence. Speaker metadata does not establish a Cebu City accent. I could not verify training set overlap for the Turbo checkpoint. These scores do not guarantee accuracy on another microphone, in noise, or for a particular speaker.

The microphone uses Silero to find phrase boundaries. The comparison above uses fixed boundaries to isolate decoder quality. Applying an extra spectral mask to every recording increased word errors for both Small models. The live filter therefore skips clear speech and limits extra attenuation to about 6 dB when the energy contrast between quiet and loud frames is 15 dB or less. Background voices remain a challenge.

## Score your own local recordings

The [sample CSV](examples/references.csv) contains the requested example sentences as a template. It does not contain test results. Place matching recordings next to it, or create a separate UTF-8 CSV with columns `file,language,reference`. Each clip should contain one utterance of 0.2–25 seconds. Quote text that contains commas. Use each row's language mode first, then force Mixed Language across all recordings for comparison.

```bash
./.venv/Scripts/python.exe evaluate_stt.py examples/references.csv
./.venv/Scripts/python.exe evaluate_stt.py examples/references.csv --mode mixed
```

The evaluator runs locally and never opens a COM port or a microphone. It applies the app's high-pass filter, optional noise reduction and transcription settings to each presegmented recording. Use speakers and locations representative of the actual application. Keep a separate set of clips for final testing after adjusting settings. Include short commands, local names, different distances from the microphone and natural code-switching.
