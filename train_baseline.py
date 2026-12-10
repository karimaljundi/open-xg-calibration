"""Fit a two-feature xG model and score whole development-validation matches."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["distance_to_goal", "shot_angle"]


def make_baseline():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", l1_ratio=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5118)
    args = parser.parse_args()

    shots = pd.read_csv(args.shots)
    if shots.groupby("match_id")["split"].nunique().gt(1).any():
        raise ValueError("A match has multiple official split assignments")
    train = shots.loc[shots["split"] == "train"]
    if train[["match_id", "shot_id"]].isna().any().any() or train["shot_id"].duplicated().any():
        raise ValueError("Missing identifiers or duplicate shot IDs in training data")
    if not np.isfinite(train[FEATURES]).all().all() or not train["goal"].isin([0, 1]).all():
        raise ValueError("Each training shot needs finite model inputs and a binary goal label")

    match_ids = sorted(train["match_id"].unique())
    if len(match_ids) < 2:
        raise ValueError("At least two training matches with eligible shots are required")
    fit_ids, dev_ids = train_test_split(match_ids, test_size=0.2, random_state=args.seed)
    fit = train.loc[train["match_id"].isin(fit_ids)]
    dev = train.loc[train["match_id"].isin(dev_ids)]
    if set(fit["match_id"]) & set(dev["match_id"]):
        raise ValueError("A match occurs in both fit and development validation")
    if fit["goal"].nunique() != 2:
        raise ValueError("Fitting needs both outcomes. Use a larger training sample.")

    # lbfgs with l1_ratio=0 and finite C is L2-regularized.
    model = make_baseline()
    model.fit(fit[FEATURES], fit["goal"])
    probabilities = model.predict_proba(dev[FEATURES])[:, 1]
    goal_rate = fit["goal"].mean()

    for name, group in [("Fit", fit), ("Development validation", dev)]:
        print(f"{name}: {group.match_id.nunique()} matches, {len(group)} shots, "
              f"{group.goal.sum()} goals")
    print(f"Fit goal rate: {goal_rate:.6f}")
    for name, forecast in [("Geometry", probabilities), ("Constant", np.full(len(dev), goal_rate))]:
        loss = log_loss(dev["goal"], forecast, labels=[0, 1])
        brier = brier_score_loss(dev["goal"], forecast, pos_label=1)
        print(f"Development {name}: log loss {loss:.6f}, Brier {brier:.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "baseline.joblib")
    predictions = dev[["match_id", "shot_id", "goal"]].assign(predicted_probability=probabilities)
    predictions.to_csv(args.output_dir / "dev_predictions.csv", index=False)


if __name__ == "__main__":
    main()
