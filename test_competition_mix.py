import unittest

import numpy as np
import pandas as pd

from study_competition_mix import BINS, MIXES, mix_matches, reliability_bins, summarize
from size_study_metrics import METRICS, MatchBootstrap
from study_training_size import ordered_sample


class CompetitionMixTests(unittest.TestCase):
    def setUp(self):
        ids = [11] * 6 + [2] * 4 + [37] * 3
        names = {11: "La Liga", 2: "Premier League", 37: "FA Women's Super League"}
        self.matches = pd.DataFrame({"match_id": range(100, 113), "competition_id": ids,
                                     "competition": [names[i] for i in ids]})

    def test_mixes_restrict_competitions(self):
        self.assertEqual(set(mix_matches(self.matches, "la_liga").competition_id), {11})
        self.assertEqual(set(mix_matches(self.matches, "top5").competition_id), {11, 2})
        self.assertEqual(len(mix_matches(self.matches, "broad")), len(self.matches))
        self.assertIsNone(MIXES["broad"])

    def test_narrow_ranking_stays_within_mix_and_varies_by_seed(self):
        pool = mix_matches(self.matches, "top5")
        ranked = ordered_sample(pool, 4901)
        self.assertEqual(sorted(ranked), list(range(100, 110)))
        self.assertNotEqual(ranked, ordered_sample(pool, 4902))

    def test_reliability_bins_reproduce_bootstrap_ece_with_ties(self):
        p = (np.arange(38) % 7 + 1) / 12
        y = (np.arange(38) % 3 == 0).astype(float)
        bins = list(reliability_bins(p, y))
        self.assertEqual(len(bins), BINS)
        self.assertEqual(sum(b["shots"] for b in bins), len(p))
        ece = sum(b["shots"] * abs(b["mean_predicted"] - b["observed_rate"]) for b in bins) / len(p)
        point, _ = MatchBootstrap(np.arange(38) // 4, y, replicates=1).score(p)
        self.assertAlmostEqual(ece, point["ece"])

    def test_contrasts_pair_identical_draws_within_budget(self):
        rows, draws = [], {}
        for mix, offset in (("broad", 0.0), ("la_liga", 0.5)):
            for seed in (1, 2):
                rows.append(dict(mix=mix, seed=seed, fit_matches=10, stage="raw",
                                 **{m: offset + seed for m in METRICS}))
                draws[mix, seed, 10, "raw"] = {m: np.arange(4.0) + offset + seed for m in METRICS}
        _, contrasts = summarize(pd.DataFrame(rows), draws)
        self.assertEqual(set(contrasts.narrow), {"la_liga"})
        np.testing.assert_allclose(contrasts.narrow_minus_broad, 0.5)
        np.testing.assert_allclose(contrasts[["match_ci_low", "match_ci_high"]], 0.5)


if __name__ == "__main__":
    unittest.main()
