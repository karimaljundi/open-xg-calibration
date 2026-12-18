"""Run the frozen E3 experiment in PROTOCOL_E3.md: geometry vs event context vs context + 360."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from size_study_calibration import fit_calibrator
from size_study_metrics import METRICS, MatchBootstrap
from study_competition_mix import reliability_bins
from study_training_size import percentile_bounds

GEOMETRY = ["distance_to_goal", "shot_angle"]
CONTEXT_NUMERIC = ["first_time", "under_pressure"]
CONTEXT_CATEGORIES = ["body_part", "shot_type", "technique", "play_pattern"]
FRAME = ["defenders_in_cone", "nearest_defender", "defender_missing",
         "keeper_depth", "keeper_off_line", "keeper_missing"]
ARMS = {
    "G": (GEOMETRY, []),
    "A": (GEOMETRY + CONTEXT_NUMERIC, CONTEXT_CATEGORIES),
    "B": (GEOMETRY + CONTEXT_NUMERIC + FRAME, CONTEXT_CATEGORIES),
}
CONTRASTS = [("B_cal", "A_cal"), ("B_raw", "A_raw"), ("A_cal", "G_cal"), ("B_cal", "provider"),
             ("A_cal", "provider")]
EXTRA = ("mean_forecast",)
POOLED = "All covered held-out matches"


def make_arm(numeric, categorical):
    columns = [("num", StandardScaler(), numeric)]
    if categorical:
        columns.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical))
    return make_pipeline(ColumnTransformer(columns),
                         LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_group(name, rows, predictors):
    evaluator = MatchBootstrap(rows.match_id, rows.goal)
    counts = dict(group=name, matches=rows.match_id.nunique(), shots=len(rows),
                  goals=int(rows.goal.sum()), observed_rate=rows.goal.mean())
    metrics, draws, bins = [], {}, []
    weights = evaluator.counts[:, evaluator.match_index]
    for predictor in predictors:
        p = rows[predictor].to_numpy()
        point, samples = evaluator.score(p)
        # Mean forecast minus observed rate on the same resampled shots.
        samples["mean_forecast"] = (weights @ (p - rows.goal.to_numpy())) / weights.sum(axis=1)
        point["mean_forecast"] = p.mean() - rows.goal.mean()
        draws[predictor] = samples
        for metric in (*METRICS, *EXTRA):
            low, high = percentile_bounds(samples[metric])
            valid = int(np.isfinite(samples[metric]).sum())
            metrics.append(dict(**counts, predictor=predictor, metric=metric, value=point[metric],
                                ci_low=low, ci_high=high, valid_draws=valid,
                                unstable=valid < 0.99 * len(samples[metric])))
        bins.extend(dict(group=name, predictor=predictor, **b)
                    for b in reliability_bins(p, rows.goal.to_numpy()))
    point = {(m["predictor"], m["metric"]): m["value"] for m in metrics}
    contrasts = []
    for left, right in CONTRASTS:
        for metric in (*METRICS, *EXTRA):
            low, high = percentile_bounds(draws[left][metric] - draws[right][metric])
            contrasts.append(dict(group=name, comparison=f"{left} - {right}", metric=metric,
                                  difference=point[left, metric] - point[right, metric],
                                  ci_low=low, ci_high=high))
    return metrics, contrasts, bins


def run(args):
    if (args.output_dir / "metrics.csv").exists() and not args.force:
        raise SystemExit(f"{args.output_dir} already holds an E3 run; the protocol allows one.")
    shots = pd.read_csv(args.shots)
    covered = shots[shots.usable_frame == 1].copy()
    if covered.shot_id.duplicated().any():
        raise ValueError("Duplicate shot UUID")
    if covered.groupby("match_id").split.nunique().gt(1).any():
        raise ValueError("A match has more than one split")
    train, calibration, test = (covered[covered.split == s].copy()
                                for s in ("train", "calibration", "test"))

    predictors, info = ["provider"], {}
    test["provider"] = test.statsbomb_xg
    for arm, (numeric, categorical) in ARMS.items():
        model = make_arm(numeric, categorical).fit(train[numeric + categorical], train.goal)
        columns = numeric + categorical
        transform, details = fit_calibrator(model.predict_proba(calibration[columns])[:, 1],
                                            calibration.goal, calibration.match_id)
        test[f"{arm}_raw"] = model.predict_proba(test[columns])[:, 1]
        test[f"{arm}_cal"] = transform(test[f"{arm}_raw"].to_numpy())
        predictors += [f"{arm}_raw", f"{arm}_cal"]
        names = model[0].get_feature_names_out()
        info[arm] = dict(details, coefficients=dict(zip(names, model[-1].coef_[0].round(6).tolist())),
                         intercept=float(model[-1].intercept_[0]))

    metrics, contrasts, bins = [], [], []
    groups = [(f"{c} {s}", rows) for (c, s), rows in test.groupby(["competition", "season"])]
    for name, rows in groups + [(POOLED, test)]:
        m, c, b = score_group(name, rows, predictors)
        metrics += m
        contrasts += c
        bins += b
        print(f"Scored {name}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.output_dir / "contrasts.csv", index=False)
    pd.DataFrame(bins).to_csv(args.output_dir / "reliability.csv", index=False)
    keep = ["match_id", "shot_id", "competition", "season", "goal", *predictors,
            *GEOMETRY, *CONTEXT_NUMERIC, *CONTEXT_CATEGORIES, *FRAME]
    test[keep].to_csv(args.output_dir / "predictions.csv", index=False)
    coverage = shots.groupby("split").agg(matches=("match_id", "nunique"), shots=("shot_id", "size"),
                                          covered_matches=("match_id", lambda s: s[shots.loc[s.index, "usable_frame"] == 1].nunique()),
                                          covered_shots=("usable_frame", "sum"))
    coverage.to_csv(args.output_dir / "coverage.csv")
    run_info = dict(run_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    protocol_sha256=sha256(args.protocol), script_sha256=sha256(__file__),
                    extractor_sha256=sha256("extract_360.py"),
                    train_shots=len(train), train_goals=int(train.goal.sum()),
                    calibration_shots=len(calibration), calibration_goals=int(calibration.goal.sum()),
                    arms=info)
    (args.output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, default=Path("output/e3/shots_360.csv"))
    parser.add_argument("--protocol", type=Path, default=Path("PROTOCOL_E3.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/e3"))
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())
