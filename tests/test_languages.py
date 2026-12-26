import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import serial
import sounddevice as sd

import main
import download_models
from evaluate_stt import word_errors
from speech import stt
from speech.arduino import ArduinoLink
from speech.languages import Detector, Recognizer, boundaries, language_path, load_recognizer
from speech.settings import CEBUANO, CEBUANO_FILES, DETECTOR, DETECTOR_FILES, Settings


class LanguageTests(unittest.TestCase):
    def test_select_language_for_one_recording(self):
        original = Settings(language="auto")
        with redirect_stdout(io.StringIO()):
            for answer, expected in [("1", "en"), ("2", "tl"), ("3", "ceb"), ("4", "mixed"), ("", "auto")]:
                with patch("builtins.input", return_value=answer):
                    self.assertEqual(main.choose_language(original).language, expected)
        self.assertEqual(original.language, "auto")

    def test_zero_goes_back_before_hardware_access(self):
        with patch("builtins.input", side_effect=["2", "5", "0", "0"]), \
                patch("speech.arduino.serial_session") as connect, \
                patch.object(stt, "record") as record, redirect_stdout(io.StringIO()) as output:
            main.main()
        connect.assert_not_called()
        record.assert_not_called()
        self.assertEqual(output.getvalue().count(main.MENU), 2)

    def test_switching_within_one_utterance(self):
        general, local, lid = Mock(), Mock(), Mock()
        model = Recognizer(general, local, lid)
        lid.scores.side_effect = [np.array(s) for s in [(1, 0, 12), (2, 12, 0), (15, 1, 0)]]
        audio = np.ones(9 * 16000, dtype=np.float32)
        general.transcribe.side_effect = [([SimpleNamespace(text=t)], None)
                                          for t in ("kasi hindi siya", "working properly.")]
        local.transcribe.return_value = ([SimpleNamespace(text="Palihog ko og check sa sensor")], None)
        text = stt.transcribe(model, audio, Settings(language="mixed", noise_reduction=False))
        self.assertEqual(text, "Palihog ko og check sa sensor kasi hindi siya working properly.")
        self.assertEqual([c.kwargs["language"] for c in general.transcribe.call_args_list], ["tl", "en"])
        self.assertEqual(local.transcribe.call_args.kwargs["task"], "transcribe")

    def test_weak_change_keeps_context_and_every_sample(self):
        scores = np.array([[0, 9, 1], [3, 2, 1], [1, 8, 2]])
        self.assertEqual(language_path(scores), [1, 1, 1])
        model = Recognizer(Mock(), Mock(), Mock())
        model.detector.scores.return_value = np.array([7, 2, 1])
        audio = np.ones(16000 * 25 + 21, dtype=np.float32)
        cuts = boundaries(audio)
        self.assertGreater(len(cuts), 2)
        self.assertGreaterEqual(min(np.diff(cuts)), 16000 * 1.6)
        spans = list(model.spans(audio, Settings()))
        self.assertEqual(len(spans), 1)
        np.testing.assert_array_equal(spans[0][0], audio)

    def test_ambiguous_windows_get_a_longer_language_check(self):
        model = Recognizer(Mock(), Mock(), Mock())
        model.detector.scores.return_value = np.array([1.0, 7.0, 7.1])
        model.detector.choose.return_value = "tl"
        audio = np.ones(6 * 16000, dtype=np.float32)
        spans = list(model.spans(audio, Settings(language="mixed")))
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0][1], (model.general, "tl"))
        model.detector.choose.assert_called_once()

    def test_mixed_recording_sends_only_the_complete_line(self):
        model = Recognizer(Mock(), Mock(), Mock())
        model.detector.scores.side_effect = [np.array([1, 0, 10]), np.array([1, 10, 0])]
        model.cebuano.transcribe.return_value = ([SimpleNamespace(text="Palihog ko og check")], None)
        model.general.transcribe.return_value = ([SimpleNamespace(text="kung okay ang sensor.")], None)
        samples = np.ones(6 * 16000, dtype=np.float32)
        info = {"name": "simulated", "default_samplerate": 16000}
        with patch.object(stt, "load_model", return_value=model), \
                patch.object(stt, "phrases", return_value=[samples]), \
                patch.object(sd, "query_devices", return_value=info), patch.object(sd, "InputStream"), \
                serial.serial_for_url("loop://", baudrate=115200) as port, \
                patch.object(port, "write", wraps=port.write) as send, redirect_stdout(io.StringIO()):
            link = ArduinoLink(port)
            result = stt.record(Settings(language="mixed"), lambda *_: None, on_final=link.send)
            self.assertEqual(result, "Palihog ko og check kung okay ang sensor.")
            send.assert_called_once_with((result + "\n").encode("utf-8"))
            self.assertFalse(link.failed)

    def test_language_filter_and_audio_normalization(self):
        lid = Detector.__new__(Detector)
        lid.index = {"en": 0, "tl": 1, "ceb": 2}
        lid.session = Mock()
        lid.session.run.return_value = [np.array([[8., 3., 7.]])]
        samples = np.linspace(0, 1, 220000, dtype=np.float32)
        self.assertEqual(lid.choose(samples, Settings(language="ceb-tl").languages), "ceb")
        self.assertEqual(lid.choose(samples, Settings().languages), "en")
        data = lid.session.run.call_args.args[1]["input_values"]
        self.assertEqual(data.shape, (1, 160000))
        self.assertAlmostEqual(float(data.mean()), 0, places=5)
        self.assertAlmostEqual(float(data.std()), 1, places=4)

    def test_manual_ceb_bypasses_detector_and_general_model(self):
        with patch("speech.languages.detector") as lid, patch("speech.languages.whisper") as load, \
                patch("speech.languages.require_files"):
            recognizer = load_recognizer(Settings(language="ceb"))
            load.assert_called_once_with(CEBUANO, "cpu")
            lid.assert_not_called()
            self.assertIsNone(recognizer.general)

    def test_auto_reroutes_each_phrase_and_keeps_words(self):
        general, local, lid = Mock(), Mock(), Mock()
        lid.choose.side_effect = ["tl", "ceb", "en"]
        recognizer = Recognizer(general, local, lid)
        config = Settings(language="auto", hotwords="Cebu, Arduino")
        for decoder, code, text in [(general, "tl", "Tagalog at English"),
                                     (local, "tl", "Bisaya ug English"),
                                     (general, "en", "English")]:
            decoder.transcribe.return_value = ([SimpleNamespace(text=text)], None)
            self.assertEqual(stt.transcribe(recognizer, np.zeros(3000), config), text)
            params = decoder.transcribe.call_args.kwargs
            self.assertEqual(params["task"], "transcribe")
            self.assertEqual(params["language"], code)
            self.assertEqual(params["hotwords"], config.hotwords)
        self.assertEqual(lid.choose.call_count, 3)

    def test_pairs(self):
        self.assertEqual(Settings(language="taglish").languages, ("tl", "en"))
        self.assertEqual(Settings(language="ceb-en").languages, ("ceb", "en"))
        self.assertEqual(Settings(language="ceb-tl").languages, ("ceb", "tl"))
        self.assertEqual(Settings(language="fil").languages, ("tl",))

    def test_noise_filter_preserves_length_and_skips_clean_audio(self):
        noise = np.random.default_rng(1).normal(0, 0.01, 32005).astype(np.float32)
        filtered = stt.reduce_noise(noise)
        self.assertEqual(noise.shape, filtered.shape)
        self.assertLess(np.std(filtered), np.std(noise))
        self.assertTrue(np.isfinite(filtered).all())
        noise[:8000] = 0
        self.assertIs(stt.reduce_noise(noise), noise)

    def test_config_validation(self):
        for config in ({"hotwords": "a" * 251}, {"noise_reduction": "false"}, {"language": "abc-xyz"}):
            with self.assertRaises(ValueError):
                Settings(**config)

    def test_reference_scoring(self):
        self.assertEqual(word_errors("Kumusta, ka?", "kumusta ka"), (0, 2))
        self.assertEqual(word_errors("usa duha tulo", "usa tulo"), (1, 3))
        self.assertEqual(word_errors("Pila?", ""), (1, 1))

    def test_multilingual_installer(self):
        destinations = {dest for _, _, dest in download_models.files(Settings(), "multilingual")}
        self.assertTrue(all(DETECTOR / name in destinations for name in DETECTOR_FILES))
        self.assertTrue(all(CEBUANO / name in destinations for name in CEBUANO_FILES))
