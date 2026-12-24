import io
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd

import main
import download_models
from speech import audio, stt, tts
from speech.settings import Settings, load_settings


class ConfigTests(unittest.TestCase):
    def test_rejects_bad_settings(self):
        for option in (dict(speed=0), dict(volume=float("nan")), dict(beam_size=2.5),
                       dict(language="English"), dict(voice="../outside"), dict(device="gpu")):
            with self.subTest(option=option), self.assertRaises(ValueError):
                Settings(**option)

    def test_setup_layout(self):
        settings = Settings(whisper_model="large-v3")
        files = list(download_models.files(settings, "both"))
        names = {dest.name for _, _, dest in files}
        self.assertIn("preprocessor_config.json", names)
        self.assertIn("vocabulary.json", names)
        self.assertIn("en_US-lessac-high.onnx.json", names)

    def test_missing_tokenizer_fails_locally(self):
        with tempfile.TemporaryDirectory() as tmp, patch("speech.settings.MODELS", Path(tmp)):
            settings = Settings(whisper_model="base")
            settings.whisper_path.mkdir()
            (settings.whisper_path / "config.json").write_text("{}")
            with patch("speech.languages.WhisperModel") as ctor:
                with self.assertRaisesRegex(FileNotFoundError, "tokenizer.json"):
                    stt.load_model(settings)
                ctor.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, "download_models.py"):
                tts.load_voice(settings.voice_path)

    def test_config_error_names_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "broken.json"
            file.write_text("{")
            with self.assertRaisesRegex(ValueError, "broken.json"):
                load_settings(file)


class AudioTests(unittest.TestCase):
    def test_silence_and_background_noise(self):
        rng = np.random.default_rng(17)
        noise = rng.normal(0, 0.01, 19200).astype(np.float32)
        blocks = [np.zeros_like(noise), noise] * 4
        self.assertEqual(list(stt.phrases(blocks, 48000, Settings())), [])

    def test_uninterrupted_speech_splits_without_dropping_samples(self):
        def always_speech(samples, **options):
            return [{"start": 0, "end": len(samples)}]
        blocks = [np.ones(6400, dtype=np.float32)] * 70
        with patch.object(stt, "get_speech_timestamps", side_effect=always_speech):
            parts = list(stt.phrases(blocks, 16000, Settings()))
        self.assertEqual(len(parts), 2)
        self.assertEqual(sum(map(len, parts)), 70 * 6400)

    def test_capture_flushes_short_batch_and_closes(self):
        with patch.object(stt, "load_model"), patch.object(stt, "phrases") as phrases, \
                patch.object(stt, "transcribe", return_value="Hello."), \
                patch.object(sd, "query_devices", return_value={"name": "test", "default_samplerate": 16000}), \
                patch.object(sd, "InputStream") as stream, redirect_stdout(io.StringIO()):
            phrases.side_effect = lambda batches, *_: batches
            def send(_stream, _failed):
                for _ in range(9):
                    stream.call_args.kwargs["callback"](np.zeros((800, 1)), 800, None, None)
            self.assertEqual(stt.record(Settings(), send), "Hello.\nHello.")
            stream.return_value.close.assert_called_once()

    def test_microphone_error(self):
        with patch.object(stt, "load_model"), \
                patch.object(sd, "query_devices", side_effect=sd.PortAudioError("No input")):
            with self.assertRaisesRegex(RuntimeError, "default microphone"):
                stt.record(Settings())

    def test_playback_resamples_to_device(self):
        with patch.object(sd, "query_devices", return_value={"default_samplerate": 44100}), \
                patch.object(sd, "play") as play, patch.object(sd, "stop"):
            audio.play(np.zeros(22050, dtype=np.float32), 22050)
            self.assertEqual(len(play.call_args.args[0]), 44100)
            self.assertTrue(play.call_args.kwargs["blocking"])

    def test_speed_and_volume_forwarded(self):
        voice = Mock()
        voice.config.sample_rate = 22050
        voice.config.length_scale = 1.0
        voice.synthesize.return_value = [Mock(audio_float_array=np.zeros(10))]
        with patch.object(tts, "load_voice", return_value=voice):
            tts.synthesize("Test", None, 2, 0.25)
        options = voice.synthesize.call_args.kwargs["syn_config"]
        self.assertEqual((options.length_scale, options.volume), (0.5, 0.25))


@patch("main.load_settings", new=lambda: Settings(serial_port="off"))
class MenuTests(unittest.TestCase):
    def test_menu_and_saves_even_when_playback_fails(self):
        answers = ["x", "1", "Hello", "bad", "1", "101", "65", "y", "2", "", "yes", "0"]
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, patch.object(main, "ROOT", Path(tmp)), \
                patch("builtins.input", side_effect=answers), redirect_stdout(log), \
                patch.object(tts, "synthesize", return_value=(np.zeros(50), 22050)), \
                patch.object(audio, "play", side_effect=OSError("speakers unavailable")), \
                patch.object(stt, "record", return_value="Café\nHello."):
            main.main()
            output = Path(tmp) / "output"
            self.assertEqual(next(output.glob("*.txt")).read_text(encoding="utf-8"), "Café\nHello.\n")
            with wave.open(str(next(output.glob("*.wav"))), "rb") as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, 22050, 50))
        self.assertIn("Playback failed", log.getvalue())
        self.assertEqual(log.getvalue().count(main.MENU), 4)

    def test_missing_dependency_and_empty_transcript_return_to_menu(self):
        with patch("builtins.input", side_effect=["2", "", "2", "", "0"]), \
                patch.object(stt, "record", side_effect=[ImportError("missing package"), ""]), \
                redirect_stdout(io.StringIO()) as log:
            main.main()
        self.assertIn("requirements.txt", log.getvalue())
        self.assertIn("No speech", log.getvalue())
        self.assertEqual(log.getvalue().count(main.MENU), 3)


if __name__ == "__main__":
    unittest.main()
