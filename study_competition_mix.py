"""Compare narrow and broad competition mixes at matched fitting-match budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from size_study_calibration import fit_calibrator
from size_study_metrics import METRICS, MatchBootstrap
from study_training_size import SEEDS, frozen_partitions, ordered_sample, percentile_bounds, read_shots
from train_baseline import FEATURES, make_baseline


# Competition IDs from output/match_splits.csv. "broad" uses every fitting competition.
MIXES = {
    "la_liga": (11,),
    "top5": (2, 7, 9, 11, 12),  # Premier League, Ligue 1, Bundesliga, La Liga, Serie A
    "broad": None,
}
NARROW = ("la_liga", "top5")
# Budgets shared with the training-size study, kept only where the mix can supply them.
BUDGETS = (224, 561, 1122)
BINS = 15


def mix_matches(matches, mix):
    ids = MIXES[mix]
    return matches if ids is None else matches[matches.competition_id.isin(ids)]


def reliability_bins(p, y):
    """Equal-count bins in the same stable order and sizes used by the ECE."""
    order = np.argsort(p, kind="stable")
    for index, group in enumerate(np.array_split(order, BINS)):
        yield dict(bin=index, shots=len(group), mean_predicted=p[group].mean(),
                   observed_rate=y[group].mean())


def run_mix_seed(mix, seed, pool, fit, dev, calibration, evaluator):
    """Fit every supported budget for one mix and seed. Returns rows, draws and ranks."""
    ranked = ordered_sample(pool, seed)
    rows, draws, bins = [], {}, []
    dev_y = dev.goal.to_numpy()
    for size in (b for b in BUDGETS if b <= len(ranked)):
        fit_set = fit[fit.match_id.isin(ranked[:size])]
        model = make_baseline().fit(fit_set[FEATURES], fit_set.goal)
        p = model.predict_proba(dev[FEATURES])[:, 1]
        cal_p = model.predict_proba(calibration[FEATURES])[:, 1]
        transform, details = fit_calibrator(cal_p, calibration.goal, calibration.match_id)
        for stage, probs, extra in (("raw", p, {}), ("calibrated", transform(p), details)):
            point, samples = evaluator.score(probs)
            competitions = fit_set.drop_duplicates("match_id").competition.nunique()
            row = dict(mix=mix, seed=seed, fit_matches=size, fit_competitions=competitions,
                       fit_shots=len(fit_set), fit_goals=int(fit_set.goal.sum()),
                       dev_matches=dev.match_id.nunique(), dev_shots=len(dev),
                       dev_goals=int(dev_y.sum()), stage=stage, **point, **extra)
            for metric in METRICS:
                row[metric + "_low"], row[metric + "_high"] = percentile_bounds(samples[metric])
            row["valid_calibration_line_draws"] = int(np.isfinite(samples["slope"]).sum())
            rows.append(row)
            draws[mix, seed, size, stage] = samples
            bins.extend(dict(mix=mix, seed=seed, fit_matches=size, stage=stage, **b)
                        for b in reliability_bins(probs, dev_y))
    ranks = [(mix, seed, rank, mid) for rank, mid in enumerate(ranked, start=1)]
    return rows, draws, bins, ranks


def summarize(results, draws):
    """Seed-averaged scores per mix, then narrow-minus-broad on identical bootstrap draws."""
    summaries, averaged = [], {}
    for (mix, stage, size), rows in results.groupby(["mix", "stage", "fit_matches"]):
        for metric in METRICS:
            values = rows[metric]
            avg = np.mean([draws[mix, seed, size, stage][metric] for seed in rows.seed], axis=0)
            averaged[mix, stage, size, metric] = (values.mean(), avg)
            low, high = percentile_bounds(avg)
            summaries.append(dict(mix=mix, stage=stage, fit_matches=size, metric=metric,
                                  mean=values.mean(), seed_min=values.min(), seed_max=values.max(),
                                  match_ci_low=low, match_ci_high=high))
    contrasts = []
    for (mix, stage, size, metric), (value, avg) in averaged.items():
        if mix not in NARROW:
            continue
        broad_value, broad_avg = averaged["broad", stage, size, metric]
        low, high = percentile_bounds(avg - broad_avg)
        contrasts.append(dict(narrow=mix, stage=stage, fit_matches=size, metric=metric,
                              narrow_minus_broad=value - broad_value,
                              match_ci_low=low, match_ci_high=high))
    return pd.DataFrame(summaries), pd.DataFrame(contrasts)


def check_against_size_study(results, path):
    """The broad mix reuses the size study's ranking, so its scores must reproduce it."""
    if not path.exists():
        raise FileNotFoundError(f"Run study_training_size.py first: {path} is needed to check budgets")
    reference = pd.read_csv(path)
    keys = ["seed", "fit_matches", "stage"]
    broad = results[results.mix == "broad"].merge(reference, on=keys, suffixes=("", "_ref"))
    if len(broad) != (results.mix == "broad").sum():
        raise ValueError("Broad-mix budgets are missing from the size-study results")
    for column in ["fit_shots", "fit_goals", *METRICS]:
        if not np.allclose(broad[column], broad[column + "_ref"], rtol=0, atol=1e-10):
            raise ValueError(f"Broad-mix {column} differs from the training-size study")
    print(f"Broad mix reproduced {len(broad)} size-study rows")


def run(args):
    manifest = pd.read_csv(args.manifest)
    if manifest.match_id.duplicated().any():
        raise ValueError("Duplicate match identifiers in manifest")
    train = read_shots(args.train, "train", manifest)
    fit, dev, _ = frozen_partitions(train, args.dev_predictions)
    calibration = read_shots(args.calibration, "calibration", manifest)
    if set(calibration.shot_id).intersection(train.shot_id):
        raise ValueError("Shot UUIDs overlap across official folds")
    matches = manifest[manifest.match_id.isin(fit.match_id)]
    evaluator = MatchBootstrap(dev.match_id, dev.goal)

    tasks = [(mix, seed) for mix in MIXES for seed in SEEDS]
    outputs = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_mix_seed)(mix, seed, mix_matches(matches, mix), fit, dev, calibration, evaluator)
        for mix, seed in tasks)
    rows, draws, bins, ranks = [], {}, [], []
    for r, d, b, k in outputs:
        rows.extend(r)
        draws.update(d)
        bins.extend(b)
        ranks.extend(k)

    results = pd.DataFrame(rows)
    check_against_size_study(results, args.size_results)
    summaries, contrasts = summarize(results, draws)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "results.csv", index=False)
    summaries.to_csv(args.output_dir / "summary.csv", index=False)
    contrasts.to_csv(args.output_dir / "mix_contrasts.csv", index=False)
    pd.DataFrame(bins).to_csv(args.output_dir / "reliability.csv", index=False)
    order = pd.DataFrame(ranks, columns=["mix", "seed", "rank", "match_id"])
    order.merge(matches[["match_id", "competition_id"]], on="match_id", validate="many_to_one").to_csv(
        args.output_dir / "fitting_match_order.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("output/match_splits.csv"))
    parser.add_argument("--train", type=Path, default=Path("output/shots_train.csv"))
    parser.add_argument("--dev-predictions", type=Path, default=Path("output/dev_train/dev_predictions.csv"))
    parser.add_argument("--calibration", type=Path, default=Path("output/shots_calibration.csv"))
    parser.add_argument("--size-results", type=Path, default=Path("output/training_size/results.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/competition_mix"))
    parser.add_argument("--jobs", type=int, default=-1)
    run(parser.parse_args())
