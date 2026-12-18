import unittest

import numpy as np
import pandas as pd

from evaluate_heldout import POOLED, evaluate_group, groups


class HeldoutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 400
        p = rng.uniform(0.02, 0.5, n)
        self.rows = pd.DataFrame({
            "match_id": np.repeat(np.arange(20), n // 20),
            "competition": np.where(np.arange(n) < 200, "UEFA Euro", "UEFA Women's Euro"),
            "season": np.where(np.arange(n) < 200, "2020", "2022"),
            "goal": (rng.uniform(size=n) < p).astype(int),
            "raw": p, "calibrated": np.clip(p * 0.9, 0, 1), "provider": p,
        })

    def test_groups_are_competition_seasons_then_pooled(self):
        names = [name for name, _ in groups(self.rows)]
        self.assertEqual(names, ["UEFA Euro 2020", "UEFA Women's Euro 2022", POOLED])

    def test_identical_predictors_have_zero_paired_contrast(self):
        metrics, contrasts, bins = evaluate_group("g", self.rows)
        same = pd.DataFrame(contrasts).query("comparison == 'raw - provider'")
        np.testing.assert_allclose(same[["difference", "ci_low", "ci_high"]], 0, atol=1e-12)
        table = pd.DataFrame(metrics)
        self.assertEqual(set(table.predictor), {"raw", "calibrated", "provider"})
        self.assertEqual(table.shots.iloc[0], 400)
        self.assertFalse(table.unstable.any())
        self.assertEqual(len(bins), 3 * 15)
        shrink = pd.DataFrame(contrasts).query("comparison == 'calibrated - raw' and metric == 'intercept'")
        self.assertGreater(shrink.difference.iloc[0], 0)  # shrinking forecasts raises the intercept


if __name__ == "__main__":
    unittest.main()
