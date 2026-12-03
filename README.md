# P2-a · An Open, Calibrated Expected-Goals Model

This milestone estimates the probability of a goal from a shot's distance and the angle between the posts. The outcome of the Shot event supplies the label. StatsBomb's per-shot xG is retained for the team's later comparison.

## Data and setup

The team proposal specifies statsbombpy for loading and kloppy for the canonical representation. This extractor reads nested StatsBomb JSON with Python's `json` module and preserves native coordinates and event UUIDs. It operates on already downloaded events. The starter README, pinned download/cache helper and split manifest were absent from the supplied workspace. Their integration and a real-data run are pending.

Use Python 3.11. These are the package versions used for the local pipeline checks.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The commands below assume the team's original manifest at `output/match_splits.csv` with columns `match_id,competition,season,split`, and the starter's pinned event files at `$EVENTS_DIR/<match_id>.json`. Set `EVENTS_DIR` to the actual cache directory. The extractor requires the selected files to exist and reports the path of any missing event file.

```sh
export EVENTS_DIR=data/events

# One reproducibly selected train match
python extract_shots.py --events-dir "$EVENTS_DIR" --sample 1 --seed 4900 --output output/one_match.csv

# Small development example using 20 whole train matches
python extract_shots.py --events-dir "$EVENTS_DIR" --sample 20 --seed 4900 --output output/shots_small.csv
python train_baseline.py --shots output/shots_small.csv --seed 5118 --output-dir output/dev_small

# Scale the same model to all official train matches
python extract_shots.py --events-dir "$EVENTS_DIR" --output output/shots_train.csv
python train_baseline.py --shots output/shots_train.csv --seed 5118 --output-dir output/dev_train

# Build the full shot table for later project stages
python extract_shots.py --events-dir "$EVENTS_DIR" --all-splits --output output/shots_all.csv
```

For a known match, replace `--sample 1 --seed 4900` with `--match-id ID`. Sample selection starts with numerically sorted training match IDs so reordering the manifest gives the same sample. A full extraction streams one match at a time. The final CSV is published after all selected matches succeed.

## Reading a shot

In `extract_shots.py`, `match_shots` keeps Shot events in periods 1–4, including extra time, and skips shots whose subtype is Penalty. Only a shot outcome of Goal receives label 1. Each row includes the original event UUID, match metadata, official split, start location and StatsBomb xG.

`shot_geometry` uses the provider's attacking frame on a 120 × 80 pitch. The distance to the goal centre at (120, 40) is measured in StatsBomb coordinate units. The angle is the difference in bearings from the shooter to the posts at (120, 36) and (120, 44), measured in radians. At a location exactly coincident with a post the code uses the limit from directly in front of it. See the [StatsBomb Open Data specification, pp. 34–35](https://raw.githubusercontent.com/statsbomb/open-data/master/doc/StatsBomb%20Open%20Data%20Specification%20v1.1.pdf#page=34).

For example, at (108, 40) the centre is 12 units away and the two post bearings are ±atan(4/12). The opening is 0.643501 radians (36.87°). Move sideways to (108, 4), still 12 units from the goal line, and the opening narrows to 0.067314 radians (3.86°).

## Fitting and validation

`train_baseline.py` selects rows marked `train`, sorts the distinct match IDs, and assigns 20% of those matches (rounded up) to development validation with seed 5118. All shots from a match stay together. Both the standard scaler and the L2 logistic regression (C = 1) are fitted on the remaining matches. The two input columns are `distance_to_goal` and `shot_angle`. The saved pipeline applies the fitting means and standard deviations before computing the logistic probability.

The script prints match, shot and goal counts, plus development log loss and Brier score for the model and a constant predictor. The constant probability is fitting goals divided by fitting shots. Lower is better for both metrics. Log loss penalizes high confidence in an incorrect outcome heavily. Brier score is mean squared probability error. Comparing both on the same validation shots measures whether location improves forecasts over the fitting goal rate. The official calibration and test folds are reserved for later work.

Each run produces `baseline.joblib` and `dev_predictions.csv` in its output directory. To re-score the first development shot after a small run:

```python
import joblib
import pandas as pd

shots = pd.read_csv("output/shots_small.csv").set_index("shot_id")
predictions = pd.read_csv("output/dev_small/dev_predictions.csv")
saved = predictions.iloc[0]
shot = shots.loc[[saved.shot_id]]
model = joblib.load("output/dev_small/baseline.joblib")
inputs = shot[["distance_to_goal", "shot_angle"]]
probability = model.predict_proba(inputs)[0, 1]
print(shot[["match_id", "x", "y", *inputs.columns, "goal"]])
print(saved.shot_id, probability, saved.predicted_probability)
```

## Verification status

The local synthetic check exercised extra time, penalties, shootouts, UUID uniqueness, finite features, disjoint fit/validation matches and both metrics. Reloading the saved pipeline reproduced its predictions. The angle values above were checked numerically. The official manifest and pinned real events are needed for the one-match reconciliation, development metrics and a real-shot walkthrough. No development result has been recorded yet.

Data courtesy of [Hudl StatsBomb Open Data](https://github.com/statsbomb/open-data). The final project calls for a provider comparison and calibration assessment on held-out competitions. This milestone uses a development split within training. [Course brief, page 9](https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/Sports_Analytics_Program.pdf#page=9)
