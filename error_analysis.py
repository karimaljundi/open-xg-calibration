"""Post-hoc, descriptive error analysis of the held-out geometry model by shot attribute.

Decomposes the held-out excess (sum of forecasts minus goals) across shot subgroups for the
calibrated geometry model and StatsBomb xG on the same shots. Nothing here changes a model.
"""

import argparse
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd

from prepare_data import load_json
from study_training_size import percentile_bounds

REPLICATES, SEED = 1000, 5118
DISTANCE_BANDS = [0, 6, 12, 18, 24, 200]
PREDICTORS = {"calibrated": "Geometry + Platt", "provider": "StatsBomb xG"}


def attributes(predictions, shots_360):
    """Join held-out forecasts to event context and, where covered, 360 features."""
    context = shots_360[["shot_id", "body_part", "shot_type", "play_pattern", "under_pressure",
                         "first_time", "usable_frame", "defenders_in_cone", "distance_to_goal"]]
    table = predictions.merge(context, on="shot_id", how="left", validate="one_to_one")
    if table.body_part.isna().any():
        raise ValueError("Every held-out shot needs event context from the E3 table")
    bands = pd.cut(table.distance_to_goal, DISTANCE_BANDS, right=False,
                   labels=["<6", "6-12", "12-18", "18-24", "24+"])
    cone = table.defenders_in_cone.where(table.usable_frame == 1)
    return table.assign(
        distance_band=bands.astype(str),
        pressure=np.where(table.under_pressure == 1, "under pressure", "not under pressure"),
        cone_defenders=np.select([cone.isna(), cone == 0, cone == 1], ["no frame", "0", "1"], "2+"),
        tournament=np.where(table.competition == "UEFA Euro", "men's Euro", "women's Euro"))


def decompose(table, factors):
    """Excess goals and excess rate per subgroup with whole-match bootstrap intervals."""
    matches, index = np.unique(table.match_id, return_inverse=True)
    counts = np.random.default_rng(SEED).multinomial(
        len(matches), np.full(len(matches), 1 / len(matches)), size=REPLICATES)
    weights = counts[:, index]  # replicates x shots
    total_excess = {p: weights @ (table[p] - table.goal).to_numpy() for p in PREDICTORS}
    rows = []
    for factor in factors:
        for level, part in table.groupby(factor):
            mask = (table[factor] == level).to_numpy()
            w = weights[:, mask]
            shots, goals = w.sum(axis=1), w @ table.goal.to_numpy()[mask]
            for predictor in PREDICTORS:
                residual = (part[predictor] - part.goal).to_numpy()
                excess = w @ residual
                share = excess / total_excess[predictor]
                rate = np.divide(excess, shots, out=np.full(REPLICATES, np.nan), where=shots > 0)
                row = dict(factor=factor, level=level, predictor=predictor, shots=len(part),
                           goals=int(part.goal.sum()), observed_rate=part.goal.mean(),
                           mean_forecast=part[predictor].mean(), excess_goals=residual.sum(),
                           excess_rate=residual.mean(),
                           share_of_total_excess=residual.sum() / (table[predictor] - table.goal).sum())
                for name, draws in (("excess_goals", excess), ("excess_rate", rate),
                                    ("share_of_total_excess", share)):
                    row[name + "_low"], row[name + "_high"] = percentile_bounds(draws)
                rows.append(row)
            del shots, goals
    return pd.DataFrame(rows)


def header_flags(match_id):
    events = load_json(f"events/{match_id}.json")
    return [(e["id"], int(e["shot"]["body_part"]["name"] == "Head"))
            for e in events if e["type"]["name"] == "Shot"]


def header_comparison(train_path, dev_path, heldout):
    """Header share and conversion in training vs held-out, and the development residual."""
    train = pd.read_csv(train_path)
    flags = Parallel(n_jobs=-1)(delayed(header_flags)(m) for m in train.match_id.unique())
    flags = pd.DataFrame([f for match in flags for f in match], columns=["shot_id", "head"])
    train = train.merge(flags, on="shot_id", validate="one_to_one")
    dev = pd.read_csv(dev_path).merge(train[["shot_id", "head", "distance_to_goal"]],
                                      on="shot_id", validate="one_to_one")
    heldout = heldout.assign(head=(heldout.body_part == "head").astype(int))
    rows = []
    for name, table, forecast in (("train", train, None), ("development", dev, "predicted_probability"),
                                  ("held-out", heldout, "calibrated")):
        for head, part in table.groupby("head"):
            row = dict(sample=name, body_part="head" if head else "foot/other", shots=len(part),
                       share=len(part) / len(table), goal_rate=part.goal.mean(),
                       mean_distance=part.distance_to_goal.mean())
            if forecast:
                row.update(mean_forecast=part[forecast].mean(),
                           excess_goals=(part[forecast] - part.goal).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("output/heldout/predictions.csv"))
    parser.add_argument("--shots-360", type=Path, default=Path("output/e3/shots_360.csv"))
    parser.add_argument("--train", type=Path, default=Path("output/shots_train.csv"))
    parser.add_argument("--dev-predictions", type=Path, default=Path("output/dev_train/dev_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/error_analysis/excess_by_group.csv"))
    args = parser.parse_args()
    table = attributes(pd.read_csv(args.predictions), pd.read_csv(args.shots_360))
    factors = ["tournament", "distance_band", "body_part", "shot_type", "play_pattern", "pressure",
               "cone_defenders"]
    result = decompose(table, factors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    table.to_csv(args.output.with_name("heldout_shots_with_context.csv"), index=False)
    headers = header_comparison(args.train, args.dev_predictions, table)
    headers.to_csv(args.output.with_name("headers.csv"), index=False)
    print(headers.round(4).to_string(index=False))
    print(f"Total excess goals: " + ", ".join(
        f"{PREDICTORS[p]} {(table[p] - table.goal).sum():+.1f}" for p in PREDICTORS))


if __name__ == "__main__":
    main()
