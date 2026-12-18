"""Run the frozen held-out evaluation in PROTOCOL.md on the Euro test matches, once."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from size_study_calibration import fit_calibrator
from size_study_metrics import METRICS, MatchBootstrap
from study_competition_mix import reliability_bins
from study_training_size import percentile_bounds, read_shots
from train_baseline import FEATURES, make_baseline


PREDICTORS = ("raw", "calibrated", "provider")
CONTRASTS = (("calibrated", "raw"), ("raw", "provider"), ("calibrated", "provider"))
UNSTABLE_SHARE = 0.01
POOLED = "All held-out matches"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def groups(test):
    """Each competition-season, then all held-out matches pooled."""
    for (competition, season), rows in test.groupby(["competition", "season"], sort=True):
        yield f"{competition} {season}", rows
    yield POOLED, test


def evaluate_group(name, rows):
    evaluator = MatchBootstrap(rows.match_id, rows.goal)
    counts = dict(group=name, matches=rows.match_id.nunique(), shots=len(rows),
                  goals=int(rows.goal.sum()))
    metrics, draws, bins = [], {}, []
    for predictor in PREDICTORS:
        p = rows[predictor].to_numpy()
        point, samples = evaluator.score(p)
        draws[predictor] = samples
        for metric in METRICS:
            valid = int(np.isfinite(samples[metric]).sum())
            low, high = percentile_bounds(samples[metric])
            metrics.append(dict(**counts, predictor=predictor, metric=metric, value=point[metric],
                                ci_low=low, ci_high=high, valid_draws=valid,
                                unstable=valid < (1 - UNSTABLE_SHARE) * len(samples[metric])))
        bins.extend(dict(group=name, predictor=predictor, **b)
                    for b in reliability_bins(p, rows.goal.to_numpy()))
    point = {(r["predictor"], r["metric"]): r["value"] for r in metrics}
    contrasts = []
    for left, right in CONTRASTS:
        for metric in METRICS:
            low, high = percentile_bounds(draws[left][metric] - draws[right][metric])
            contrasts.append(dict(group=name, comparison=f"{left} - {right}", metric=metric,
                                  difference=point[left, metric] - point[right, metric],
                                  ci_low=low, ci_high=high))
    return metrics, contrasts, bins


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.force:
        raise SystemExit(f"{args.output_dir} already holds a held-out run. The protocol allows one run; "
                         "pass --force only for a documented second run.")
    manifest = pd.read_csv(args.manifest)
    if manifest.match_id.duplicated().any():
        raise ValueError("Duplicate match identifiers in manifest")
    train = read_shots(args.train, "train", manifest)
    calibration = read_shots(args.calibration, "calibration", manifest)
    test = read_shots(args.test, "test", manifest)
    tables = (train, calibration, test)
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if set(a.match_id) & set(b.match_id) or set(a.shot_id) & set(b.shot_id):
                raise ValueError("A match or shot UUID appears in two official splits")
    xg = test.statsbomb_xg
    if xg.isna().any() or ((xg < 0) | (xg > 1)).any():
        raise ValueError("Every held-out shot needs a provider xG in [0, 1]")

    model = make_baseline().fit(train[FEATURES], train.goal)
    transform, calibrator = fit_calibrator(model.predict_proba(calibration[FEATURES])[:, 1],
                                           calibration.goal, calibration.match_id)
    test = test.assign(raw=model.predict_proba(test[FEATURES])[:, 1])
    test = test.assign(calibrated=transform(test.raw.to_numpy()), provider=xg)

    metrics, contrasts, bins = [], [], []
    for name, rows in groups(test):
        m, c, b = evaluate_group(name, rows)
        metrics.extend(m)
        contrasts.extend(c)
        bins.extend(b)
        print(f"Scored {name}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.output_dir / "contrasts.csv", index=False)
    pd.DataFrame(bins).to_csv(args.output_dir / "reliability.csv", index=False)
    test[["match_id", "shot_id", "competition", "season", "goal", *PREDICTORS]].to_csv(
        args.output_dir / "predictions.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout)
    scaler, logistic = model
    info = dict(
        run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_commit=commit, working_tree_dirty=dirty,
        protocol_sha256=sha256(args.protocol), script_sha256=sha256(__file__),
        train_matches=train.match_id.nunique(), train_shots=len(train), train_goals=int(train.goal.sum()),
        calibration_matches=calibration.match_id.nunique(), calibration_shots=len(calibration),
        scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
        coefficients=logistic.coef_[0].tolist(), intercept=float(logistic.intercept_[0]),
        **calibrator)
    (args.output_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("output/match_splits.csv"))
    parser.add_argument("--train", type=Path, default=Path("output/shots_train.csv"))
    parser.add_argument("--calibration", type=Path, default=Path("output/shots_calibration.csv"))
    parser.add_argument("--test", type=Path, default=Path("output/shots_test.csv"))
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/heldout"))
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
