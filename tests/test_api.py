"""Run from the project folder with: python -m unittest discover tests -v"""
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app import main
from app.main import JobPosting

JOB = {
    "title": "Software Engineer",
    "description": "Build and test web applications with our engineering team.",
}


class JobPostingTests(unittest.TestCase):
    def test_blank_title_or_description_is_rejected(self):
        for field in ("title", "description"):
            with self.subTest(field=field), self.assertRaises(ValidationError):
                JobPosting(**{**JOB, field: "   "})

    def test_yes_no_fields_only_accept_0_or_1(self):
        with self.assertRaises(ValidationError):
            JobPosting(**JOB, telecommuting=2)


class PredictionTests(unittest.TestCase):
    def test_features_match_what_the_model_was_trained_on(self):
        X = main.build_features(JobPosting(**JOB))
        self.assertEqual(X.shape, (1, main.model.n_features_in_))

    def test_prediction_agrees_with_the_model(self):
        job = JobPosting(**JOB)
        result = main.predict_job(job)
        self.assertEqual(
            result.prediction_code,
            int(main.model.predict(main.build_features(job))[0])
        )
        self.assertEqual(result.prediction, ["REAL", "FAKE"][result.prediction_code])

    def test_signals_are_words_from_the_post(self):
        result = main.predict_job(JobPosting(**JOB))
        signals = result.fake_signals + result.real_signals
        self.assertTrue(signals)
        text = f"{JOB['title']} {JOB['description']}".lower()
        for word in signals:
            self.assertIn(word, text)

    def test_signal_directions_match_the_score(self):
        """Adding a word listed as a fake signal must raise the text part of the score."""
        X = main.build_features(JobPosting(**JOB))
        fake, real = main.word_signals(X)
        names = list(main.vocabulary)
        base = main.model.decision_function(X)[0]
        for words, direction in ((fake, 1), (real, -1)):
            for word in words:
                changed = X.copy().tolil()
                changed[0, names.index(word)] += 1
                change = main.model.decision_function(changed.tocsr())[0] - base
                self.assertGreater(change * direction, 0, word)

    def test_post_with_no_known_words_still_works(self):
        result = main.predict_job(JobPosting(title="zzqx", description="qqzzx"))
        self.assertEqual(result.fake_signals + result.real_signals, [])


if __name__ == "__main__":
    unittest.main()
