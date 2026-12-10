import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from size_study_metrics import MatchBootstrap
from study_training_size import frozen_partitions


class TrainingSizeTests(unittest.TestCase):
    def test_development_is_frozen_by_whole_match_and_aligned_by_shot(self):
        train = pd.DataFrame({"match_id": [1, 2, 2], "shot_id": ["a", "b", "c"], "goal": [0, 0, 1]})
        saved = train.iloc[[2, 1]].assign(predicted_probability=[0.4, 0.3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            saved.to_csv(path, index=False)
            fit, dev, probabilities = frozen_partitions(train, path)
            self.assertEqual(fit.match_id.tolist(), [1])
            self.assertEqual(dev.index.tolist(), ["c", "b"])
            np.testing.assert_array_equal(probabilities, [0.4, 0.3])
            saved.iloc[:1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "every shot"):
                frozen_partitions(train, path)

    def test_match_bootstrap_agrees_with_physically_duplicated_shots(self):
        # Ties and unequal match lengths exercise equal-count bin boundaries.
        matches = np.repeat([41, 52, 63], [10, 12, 16])
        goals = np.arange(len(matches)) % 2
        probs = (np.arange(len(matches)) % 5 + 1) / 7
        evaluator = MatchBootstrap(matches, goals, replicates=8, seed=42)
        _, samples = evaluator.score(probs)
        for i, weights in enumerate(evaluator.counts):
            shots = np.repeat(np.arange(len(matches)), weights[evaluator.match_index])
            p, y = probs[shots], goals[shots]
            bins = np.array_split(np.argsort(p, kind="stable"), 15)
            ece = sum(abs((p[group] - y[group]).sum()) for group in bins) / len(y)
            self.assertAlmostEqual(samples["ece"][i], ece)
            self.assertAlmostEqual(samples["brier"][i], np.mean((p - y) ** 2))
            self.assertAlmostEqual(samples["log_loss"][i], -np.log(np.where(y, p, 1 - p)).mean())
            logits = np.log(p / (1 - p)).reshape(-1, 1)
            line = LogisticRegression(C=np.inf, tol=1e-10).fit(logits, y)
            self.assertAlmostEqual(samples["intercept"][i], line.intercept_[0], places=6)
            self.assertAlmostEqual(samples["slope"][i], line.coef_[0, 0], places=6)


if __name__ == "__main__":
    unittest.main()
