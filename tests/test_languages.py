import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import main
import download_models
from evaluate_stt import word_errors
from speech import stt
from speech.languages import Detector, Recognizer, load_recognizer
from speech.settings import CEBUANO, CEBUANO_FILES, DETECTOR, DETECTOR_FILES, Settings


class LanguageTests(unittest.TestCase):
    def test_select_language_for_one_recording(self):
        original = Settings(language="auto")
        with redirect_stdout(io.StringIO()):
            for answer, expected in [("4", "ceb"), ("fil", "tl"), ("7", "ceb-tl"), ("", "auto")]:
                with patch("builtins.input", return_value=answer):
                    self.assertEqual(main.choose_language(original).language, expected)
        self.assertEqual(original.language, "auto")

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
        config = Settings(hotwords="Cebu, Arduino")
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
