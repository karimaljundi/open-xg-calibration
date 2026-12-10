"""Run the geometry-only xG training-size experiment on a fixed development set."""

import argparse
from itertools import combinations
from pathlib import Path
import random

import numpy as np
import pandas as pd

from size_study_calibration import fit_calibrator
from size_study_metrics import METRICS, MatchBootstrap
from train_baseline import FEATURES, make_baseline


SEEDS = range(4900, 4910)
FRACTIONS = (0.10, 0.25, 0.50, 1.0)


def read_shots(path, split, manifest):
    shots = pd.read_csv(path)
    expected = manifest.loc[manifest.split == split, "match_id"]
    if set(shots.match_id) != set(expected) or not shots.split.eq(split).all():
        raise ValueError(f"{path} must cover the complete official {split} split")
    if (shots.shot_id.isna().any() or shots.shot_id.duplicated().any()
            or not shots.goal.isin([0, 1]).all() or not np.isfinite(shots[FEATURES]).all().all()):
        raise ValueError(f"Invalid shot IDs, goals or geometry in {path}")
    return shots


def frozen_partitions(train, predictions):
    saved = pd.read_csv(predictions)
    dev_mask = train.match_id.isin(saved.match_id)
    dev = train[dev_mask].set_index("shot_id")
    if (saved.shot_id.duplicated().any() or set(saved.shot_id) != set(dev.index)):
        raise ValueError("Saved baseline predictions must cover every shot in each development match")
    dev = dev.loc[saved.shot_id]
    if not np.array_equal(saved[["match_id", "goal"]], dev[["match_id", "goal"]]):
        raise ValueError("Saved development matches or outcomes differ from the current shot table")
    return train[~dev_mask], dev, saved.predicted_probability.to_numpy()


def ordered_sample(matches, seed):
    """Shuffle within each competition and interleave their ranked match lists proportionally."""
    rng = random.Random(seed)
    entries = []
    for _, group in matches.groupby("competition", sort=True):
        ids = sorted(group.match_id)
        rng.shuffle(ids)
        entries.extend(((i + 0.5) / len(ids), mid) for i, mid in enumerate(ids))
    return [mid for _, mid in sorted(entries)]


def percentile_bounds(values):
    return np.nanpercentile(values, [2.5, 97.5])


def summarize(results, bootstrap):
    """Average scores over seeds and use identical evaluation draws for all paired contrasts."""
    summaries, contrasts = [], []
    for stage, stage_rows in results.groupby("stage"):
        avg_scores, avg_draws = {}, {}
        for size, rows in stage_rows.groupby("fit_matches"):
            for metric in METRICS:
                values = rows[metric]
                draws = np.mean([bootstrap[(seed, size, stage)][metric] for seed in rows.seed], axis=0)
                avg_scores[size, metric] = values.mean()
                avg_draws[size, metric] = draws
                low, high = percentile_bounds(draws)
                summaries.append(dict(stage=stage, fit_matches=size, metric=metric, mean=values.mean(),
                                      seed_min=values.min(), seed_max=values.max(),
                                      match_ci_low=low, match_ci_high=high))
        for smaller, larger in combinations(sorted(stage_rows.fit_matches.unique()), 2):
            for metric in METRICS:
                delta = avg_scores[larger, metric] - avg_scores[smaller, metric]
                draws = avg_draws[larger, metric] - avg_draws[smaller, metric]
                low, high = percentile_bounds(draws)
                contrasts.append(dict(stage=stage, smaller=smaller, larger=larger, metric=metric,
                                      larger_minus_smaller=delta, match_ci_low=low, match_ci_high=high))
    return pd.DataFrame(summaries), pd.DataFrame(contrasts)


def run(args):
    manifest = pd.read_csv(args.manifest)
    if manifest.match_id.duplicated().any():
        raise ValueError("Duplicate match identifiers in manifest")
    train = read_shots(args.train, "train", manifest)
    fit, dev, reference = frozen_partitions(train, args.dev_predictions)
    calibration = read_shots(args.calibration, "calibration", manifest)
    if set(calibration.shot_id).intersection(train.shot_id):
        raise ValueError("Shot UUIDs overlap across official folds")
    matches = manifest[manifest.match_id.isin(fit.match_id)]
    evaluator = MatchBootstrap(dev.match_id, dev.goal)
    samples, rows, bootstrap = [], [], {}
    full_scores = None
    for seed in SEEDS:
        ranked = ordered_sample(matches, seed)
        samples.extend((seed, rank, mid) for rank, mid in enumerate(ranked, start=1))
        for fraction in FRACTIONS:
            size = round(fraction * len(ranked))
            fit_set = fit[fit.match_id.isin(ranked[:size])]
            if fraction == 1.0 and full_scores is not None:
                scores = full_scores
            else:
                model = make_baseline().fit(fit_set[FEATURES], fit_set.goal)
                p = model.predict_proba(dev[FEATURES])[:, 1]
                if fraction == 1.0 and not np.allclose(p, reference, rtol=0, atol=1e-12):
                    raise ValueError("Full-size geometry predictions differ from the saved baseline")
                scores = {"raw": (*evaluator.score(p), {})}
                cal_p = model.predict_proba(calibration[FEATURES])[:, 1]
                transform, details = fit_calibrator(cal_p, calibration.goal, calibration.match_id)
                scores["calibrated"] = (*evaluator.score(transform(p)), details)
                if fraction == 1.0:
                    full_scores = scores

            for stage, (point, draws, details) in scores.items():
                row = dict(seed=seed, fraction=fraction, fit_matches=size, fit_shots=len(fit_set),
                           fit_goals=fit_set.goal.sum(), dev_matches=dev.match_id.nunique(),
                           dev_shots=len(dev), dev_goals=dev.goal.sum(), stage=stage, **point, **details)
                for metric in METRICS:
                    row[metric + "_low"], row[metric + "_high"] = percentile_bounds(draws[metric])
                row["valid_calibration_line_draws"] = np.isfinite(draws["slope"]).sum()
                rows.append(row)
                bootstrap[seed, size, stage] = draws
        print(f"Completed seed {seed}", flush=True)

    results = pd.DataFrame(rows)
    summaries, contrasts = summarize(results, bootstrap)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "results.csv", index=False)
    summaries.to_csv(args.output_dir / "summary.csv", index=False)
    contrasts.to_csv(args.output_dir / "size_contrasts.csv", index=False)
    ranks = pd.DataFrame(samples, columns=["seed", "rank", "match_id"])
    ranks.merge(matches[["match_id", "competition_id"]], on="match_id", validate="many_to_one").to_csv(
        args.output_dir / "fitting_match_order.csv", index=False)
    dev[["match_id"]].drop_duplicates().sort_values("match_id").to_csv(
        args.output_dir / "development_matches.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("output/match_splits.csv"))
    parser.add_argument("--train", type=Path, default=Path("output/shots_train.csv"))
    parser.add_argument("--dev-predictions", type=Path, default=Path("output/dev_train/dev_predictions.csv"))
    parser.add_argument("--calibration", type=Path, default=Path("output/shots_calibration.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/training_size"))
    run(parser.parse_args())
