# Frozen held-out evaluation protocol

Frozen on 2026-12-15, before any held-out (test-split) prediction was scored. `evaluate_heldout.py` records the SHA-256 of this file and of itself in `output/heldout/run_info.json`, so any later edit is detectable. The evaluation is run once. A changed protocol needs a new version of this file and must be reported as a second run.

## Data

- Corpus: Hudl StatsBomb open data at revision `3bfbffe1de5750ebd47d770be0bb924a10cde54f`, with splits from `output/match_splits.csv`.
- Held-out set: every match in the official test split. That is 164 matches across the men's UEFA Euro 2020 and 2024 and the UEFA Women's Euro 2022 and 2025, with 4,270 eligible non-penalty shots.
- Eligibility, labels and geometry: as in `extract_shots.py`.
- The script fails unless each official split is complete and no match or shot UUID appears in two splits.

## Model

- Geometry model: `train_baseline.make_baseline()`, a standard scaler plus L2 logistic regression (C = 1) on `distance_to_goal` and `shot_angle`.
- Training data: all 2,805 official train matches. The 561 development matches were held back only for the Week 5–6 studies and are now included.
- Calibrator: `size_study_calibration.fit_calibrator` on the 495 official calibration matches. It compares Platt and isotonic using five match-grouped folds and takes isotonic only if its out-of-fold log-loss improvement exceeds one bootstrap standard error. The chosen method is then refitted on the whole calibration fold. Log-loss clipping is [10⁻⁶, 1 − 10⁻⁶].
- Nothing is tuned on test data.

## Predictors compared on identical shots

1. **Raw:** geometry-model probability.
2. **Calibrated:** the raw probability after the selected calibrator.
3. **Provider:** the StatsBomb xG stored with each shot (`statsbomb_xg`). It uses richer inputs, so it is a reference point, not a like-for-like competitor.

## Metrics and uncertainty

Metrics are computed per competition-season (4 groups) and for all 164 matches pooled, using `size_study_metrics.MatchBootstrap` (seed 5118, 1,000 replicates):

- ECE: shot-weighted mean absolute gap, 15 equal-frequency bins with stable tie order.
- Calibration intercept and slope, fitted jointly in `logit P(goal) = a + b × logit(predicted xG)`. Ideal values are 0 and 1.
- Log loss and Brier score.
- Counts: matches, shots and goals.

Intervals are 2.5th–97.5th percentiles over whole-match resamples within the group. Paired contrasts (calibrated − raw, raw − provider, calibrated − provider) use the same draws for every predictor.

A slope or intercept is flagged `unstable` when more than 1% of its bootstrap replicates are unestimable (separation or a singular fit). Its interval is then computed from the valid replicates only.

Reliability curves use the same 15 bins per group and predictor. The figure plots mean predicted xG against the observed goal rate.

## What this run does not change

The development findings (Questions 1 and 2) and the calibration-pool selection are reported as they are. Results from the held-out run must not feed back into model, feature or calibrator choices for this baseline. The planned 360 experiment (E3) is a separate protocol.
