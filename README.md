# P2-a · An Open, Calibrated Expected-Goals Model

This milestone estimates the probability that a non-penalty shot becomes a goal using only distance and goal-mouth angle. The observed shot outcome supplies the label. The table retains StatsBomb xG for a later provider comparison. [Course brief, page 9](https://people.scs.carleton.ca/~ahmedelroby/COMP5118_F26/Sports_Analytics_Program.pdf#page=9)

## Run the baseline

From the project root, set up Python 3.11 and build the match manifest. Preparation downloads competition and match metadata. Extraction downloads only the selected event files. Both scripts reuse a local cache under `data/<revision>/`. An interrupted download can be retried with the same command.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare_data.py

# First inspect one training match.
python extract_shots.py --sample 1 --seed 4900 --output output/one_match.csv
python verify_match.py output/one_match.csv

# Develop on 20 whole training matches.
python extract_shots.py --sample 20 --seed 4900 --output output/shots_small.csv
python train_baseline.py --shots output/shots_small.csv --seed 5118 --output-dir output/dev_small
```

To extract a particular match, replace `--sample 1 --seed 4900` with `--match-id` followed by its numeric ID from `output/match_splits.csv`. To scale up:

```sh
# All training matches, with 20% reserved internally for development validation.
python extract_shots.py --output output/shots_train.csv
python train_baseline.py --shots output/shots_train.csv --output-dir output/dev_train

# All splits for the eventual project-wide shot table.
python extract_shots.py --all-splits --output output/shots_all.csv
```

## Data and features

**Source and loader.** The proposal calls for statsbombpy to load events and kloppy to standardize them. For this single-provider baseline, `prepare_data.py` fetches the original nested JSON from a fixed StatsBomb commit and `extract_shots.py` reads it with Python's JSON loader. This keeps event UUIDs and the provider coordinate convention intact. The revision includes the 2025 Women's Euro. [Hudl StatsBomb Open Data, revision 3bfbffe](https://github.com/hudl/open-data/tree/3bfbffe1de5750ebd47d770be0bb924a10cde54f)

**One row per shot.** Keep event type Shot, periods 1 through 4 (including extra time), and shot subtype other than Penalty. Set `goal` to 1 when `shot.outcome.name` is Goal and 0 otherwise. Each row carries `match_id, shot_id, competition, season, split, x, y, distance_to_goal, shot_angle, goal, statsbomb_xg`. The start location describes where the kick or header was taken. `shot_id` is the event UUID used for a future 360 join.

**Geometry.** Both teams attack toward x = 120 in the native 120 × 80 frame. The goal centre is (120, 40) and the posts are (120, 36) and (120, 44). Distance uses StatsBomb pitch units. Angle uses radians. The extractor preserves finite raw coordinates, including rare records slightly beyond the goal line. Using the absolute separation from that line gives the unsigned opening on either side. With `dx = abs(120 − x)`, distance is `hypot(dx, 40 − y)` and angle is `atan2(44 − y, dx) − atan2(36 − y, dx)`. Exactly at a post we take the limit from directly in front of it. At (108, 40), the opening is 0.643501 rad (36.87°). At (108, 4), still 12 units from the goal line, the opening is only 0.067314 rad (3.86°). [StatsBomb coordinate diagrams, pp. 34–35](https://raw.githubusercontent.com/statsbomb/open-data/3bfbffe1de5750ebd47d770be0bb924a10cde54f/doc/StatsBomb%20Open%20Data%20Specification%20v1.1.pdf#page=34)

**Development split.** Within official train matches, the small example samples 20 matches with seed 4900. From their sorted match IDs, seed 5118 assigns 16 matches to fitting and four to development validation. The standard scaler and L2 logistic regression (C = 1) are fitted together on the fitting shots. The constant predictor uses the fitting goal fraction. The script reports match, shot and goal counts plus log loss and Brier score for each predictor on identical validation shots. Lower is better for both scores.

## Full training-pool development results

The full training pool contained 70,174 eligible shots and 7,119 goals across 2,805 matches. With seed 5118, the baseline fitted on 2,244 matches (56,104 shots, 5,746 goals) and scored 561 separate development matches (14,070 shots, 1,373 goals).

| Predictor on the 561 development matches | Log loss | Brier score |
|---|---:|---:|
| Distance and angle | 0.285801 | 0.081045 |
| Constant fitting goal rate (5,746/56,104 = 10.24%) | 0.319870 | 0.088084 |

Using shot location reduced log loss by 10.7% and Brier score by 8.0% relative to the constant predictor on the same shots. Calibration across competitions remains a separate evaluation.

All shot UUIDs were unique and both features were finite throughout the training pool. The model at `output/dev_train/baseline.joblib` reproduced every probability in `output/dev_train/dev_predictions.csv` to numerical precision. The distinct `match_id` values in that CSV are the fixed development group for the training-size study. Draw all training subsets from the other 2,244 matches so that every model is evaluated on the same shots.

## Small reproducible example

The pinned manifest has **3,464 matches** across the three official splits (2,805 train, 495 calibration, 164 test). For the small run, all 500 shot UUIDs were unique and all 500 pairs of geometric inputs were finite. Every fitting and validation shot came from the train split, with zero shared match IDs. The 20 matches contained 40 eligible goals.

| Partition | Matches | Eligible shots | Goals |
|---|---:|---:|---:|
| Fitting | 16 | 390 | 31 |
| Development validation | 4 | 110 | 9 |

| Predictor on development validation | Log loss | Brier score |
|---|---:|---:|
| Distance and angle | 0.243445 | 0.067524 |
| Constant fitting goal rate (31/390 = 7.95%) | 0.283225 | 0.075129 |

Location improved both scores on these four matches. The small and full examples use different validation matches, so comparing their raw scores cannot isolate the effect of training size.

**Raw-event check.** In training-pool match 3754294, all 40 raw Shot events were eligible, including four goals. The audit matched all UUIDs, locations, labels, provider xG values and independently computed geometric features. Its first three outcomes were Saved, Blocked and Off T, each with label 0.

**One shot through the model.** In that match (Premier League 2015/2016), Adam Lallana took shot `6f806dc2-1618-4145-90cf-8d9e62033687` from (107.9, 49.8). He was 12.1 units from the goal line and 9.8 units across from the centre, giving a distance of 15.570806. The bearings to the two posts differed by 0.403959 radians. The fitted scaler turned these into −0.438920 and −0.088988. Applying the fitted logistic coefficients gives log odds of −2.436959, or **0.080397 xG** after the sigmoid. The shot was saved (goal = 0). StatsBomb recorded 0.37282974 in the comparison column. Reloading the fitted pipeline reproduced all 110 saved validation probabilities.

The saved pipeline is `output/dev_small/baseline.joblib`. Its predictions are in `output/dev_small/dev_predictions.csv`. To see how a validation shot passes through the saved model, run the following in Python after the small example.

```python
import joblib
import pandas as pd

model = joblib.load("output/dev_small/baseline.joblib")
shots = pd.read_csv("output/shots_small.csv").set_index("shot_id")
predictions = pd.read_csv("output/dev_small/dev_predictions.csv")
saved = predictions.iloc[0]
shot = shots.loc[[saved.shot_id]]
inputs = shot[["distance_to_goal", "shot_angle"]]
print(shot.to_string())
print("Standardized inputs", model[0].transform(inputs)[0])
print("Log odds", model.decision_function(inputs)[0])
print("xG", model.predict_proba(inputs)[0, 1], "CSV prediction", saved.predicted_probability)
```

## Question 1 · How does training size affect xG calibration?

**Increasing the fitting set from 224 to 561 matches reduced the geometry model's average calibration error by 0.115 percentage points.** The paired 95% development-match bootstrap interval for that reduction was 0.066 to 0.158 points. Six of ten seeds improved at this step. Across the larger budgets, raw ECE stayed near 1.61%, although log loss and Brier continued to improve slightly. The smallest samples were the most sensitive to match selection, with raw ECE ranging from 1.50% to 2.19%.

| Fitting matches | Mean raw ECE | Mean recalibrated ECE | Raw log loss | Recalibrated log loss | Raw Brier | Recalibrated Brier |
|---:|---:|---:|---:|---:|---:|---:|
| 224 | 1.723% | 1.554% | 0.286129 | 0.285897 | 0.081139 | 0.081021 |
| 561 | 1.608% | 1.550% | 0.285874 | 0.285873 | 0.081067 | 0.081013 |
| 1,122 | 1.616% | 1.570% | 0.285830 | 0.285876 | 0.081057 | 0.081010 |
| 2,244 | 1.613% | 1.582% | 0.285801 | 0.285873 | 0.081045 | 0.081009 |

**With a fixed calibration pool, increasing training size had little measurable effect on ECE.** Platt was selected for all 31 distinct fits using 12,218 calibration shots and 1,275 goals. From 224 to 2,244 fitting matches, mean recalibrated ECE increased by 0.028 percentage points, with a paired 95% interval from −0.093 to +0.074 points. At full size, recalibration moved the intercept from −0.091 to −0.013 and the slope from 0.980 to 1.028. These findings apply to this two-feature model and the development competition mix. The held-out Euro tournaments remain a separate evaluation.

![Development calibration and prediction scores before and after recalibration, by fitting-match count. The left column shows training-seed variation and the right column shows evaluation-match uncertainty.](output/training_size/training_size.svg)

### Study design

Each of ten seeds (4900 through 4909) orders the same 2,244 fitting matches. Within each competition, shuffle its matches and assign evenly spaced ranks between zero and one. Merge the ranked lists across competitions and take the first 224, 561, 1,122 or 2,244 matches. This gives nested training sets with approximately constant competition proportions. Every fit uses the baseline's standardization and L2 logistic regression on distance and angle. All curves use the same 561 development matches, with 14,070 shots and 1,373 goals. The full-size fit is identical across seeds and must reproduce the saved baseline probabilities within 10⁻¹².

For each fitted model, select Platt or isotonic using the five-fold, match-grouped rule described below. Each recalibrated model uses the same 495 additional calibration matches, even when its underlying geometry model has only 224 fitting matches. Score the raw and recalibrated probabilities on the development shots. ECE is the shot-weighted mean absolute gap between predicted and observed goal rates in 15 equal-frequency bins. Shots with equal forecasts retain their original development-table order. The ideal calibration intercept is zero and slope is one. Lower values are better for ECE, log loss and Brier score.

The ten-seed means average the individual models' scores. To quantify evaluation uncertainty, draw 561 whole development matches with replacement 1,000 times, use the same draws for every model, and rebuild the bins and refit the calibration line in each draw. For a size comparison, compute the larger-size score minus the smaller-size score within each draw and take its 2.5th and 97.5th percentiles. These intervals condition on the chosen fitting samples and calibration pool. The separate seed ranges show sensitivity to the choice of training matches.

### Reproduce the experiment

After the full training-pool baseline run above, run the following from the project root.

```sh
python extract_shots.py --split calibration --output output/shots_calibration.csv
python study_training_size.py
python plot_training_size.py --results output/training_size/results.csv --output output/training_size/training_size.svg
```

The [per-run results](output/training_size/results.csv) include actual shot and goal counts, calibration selection scores, development metrics and per-model intervals. The [ten-seed summary](output/training_size/summary.csv) and [paired size comparisons](output/training_size/size_contrasts.csv) contain the aggregate results. To reconstruct any fit, take rows for its seed up to the stated fitting-match count in the [ranked match manifest](output/training_size/fitting_match_order.csv). The [development manifest](output/training_size/development_matches.csv) lists the common evaluation matches.

## Question 2 · Does competition diversity affect xG calibration?

**At equal fitting-match counts, a narrow competition mix calibrated worse before recalibration, and the fixed calibration pool removed most of that gap.** At 561 matches, La Liga alone raised mean raw ECE by 0.81 percentage points over the broad mix (paired 95% interval 0.59 to 1.00). The men's top five leagues raised it by 0.29 points (0.16 to 0.35). Every raw ECE, intercept and slope contrast excluded zero at every shared budget. After Platt recalibration, no ECE, intercept or slope contrast excluded zero. The largest was La Liga at 224 matches, +0.05 points (−0.04 to +0.09).

| Mix | Fitting matches | Raw ECE | Recalibrated ECE | Raw intercept | Raw slope | Raw log loss |
|---|---:|---:|---:|---:|---:|---:|
| La Liga only (1 competition) | 224 | 2.345% | 1.605% | −0.333 | 0.919 | 0.287599 |
| | 561 | 2.414% | 1.584% | −0.356 | 0.918 | 0.287854 |
| Top five leagues (5) | 224 | 1.924% | 1.585% | −0.220 | 0.941 | 0.286514 |
| | 561 | 1.900% | 1.561% | −0.225 | 0.937 | 0.286399 |
| | 1,122 | 1.864% | 1.553% | −0.218 | 0.937 | 0.286225 |
| All fitting competitions (17 in pool) | 224 | 1.723% | 1.554% | −0.123 | 0.977 | 0.286129 |
| | 561 | 1.608% | 1.550% | −0.096 | 0.980 | 0.285874 |
| | 1,122 | 1.616% | 1.570% | −0.097 | 0.978 | 0.285830 |

**Narrow mixes overpredicted on the development competitions and spread their forecasts too widely.** Negative intercepts and slopes below one mean predicted xG ran high overall and especially at the extremes. Base rate alone does not explain this. La Liga samples did score more often (11.6% of fitting shots vs 10.3% for the broad mix at 561 matches), but the top-five samples matched the broad goal rate (10.5%) and still had an intercept about 0.13 lower. The narrow fits also weighted distance relative to angle differently from the broad fit.

**Recalibration largely masks the mix because Platt is refitted on the shared, broad calibration pool.** For this model, Platt rescales each fit's log odds, a linear function of distance and angle, using the same 495 matches every time. That fixes the overall level and spread but keeps each fit's own balance between distance and angle. The recalibrated predictions therefore differ only slightly across mixes. Platt was selected in all 80 fits. All three mixes also share the same reliability pattern: underprediction around 0.05–0.1 xG and a plateau between 0.1 and 0.2. Recalibration does not remove it. This is a limitation of the two features, not of the competition mix. A narrow-mix penalty would matter more where no broad calibration data are available.

![Development calibration and prediction scores by fitting-match count for three competition mixes, before and after recalibration.](output/competition_mix/competition_mix.svg)

![Reliability of development forecasts at 561 fitting matches, before and after recalibration.](output/competition_mix/reliability_561.svg)

### Study design

The design follows decision 4 below. It keeps the size study's 561 development matches, model, ten seeds, 495-match calibration pool, selection rule, ECE definition and 1,000 paired match-bootstrap draws. Each mix ranks its eligible fitting matches with the size study's per-competition interleaving and takes nested prefixes of 224, 561 and 1,122 matches where the mix can supply them. La Liga contributes 592 fitting matches and the top five leagues (competition IDs 2, 7, 9, 11, 12) contribute 1,650. The broad mix uses all 2,244 with the size study's exact ranking, and the script fails unless it reproduces those 60 size-study results. Each narrow mix is compared with the broad mix only at budgets both can supply. The contrast is the seed-averaged narrow score minus the seed-averaged broad score within each bootstrap draw.

Seed ranges are not comparable across mixes. Ten 561-match samples from La Liga's 592 matches share about 95% of their matches, against 25% for the broad mix. Their narrow seed spread reflects that overlap, not greater stability. The paired intervals cover development-match resampling only.

### Reproduce the experiment

After the training-size study, run:

```sh
python study_competition_mix.py
python plot_competition_mix.py --input-dir output/competition_mix
```

The study takes about 20 seconds on a multi-core machine and is deterministic with any `--jobs` setting. Outputs in `output/competition_mix/` are [per-run results](output/competition_mix/results.csv), the [seed summary](output/competition_mix/summary.csv), [narrow-minus-broad contrasts](output/competition_mix/mix_contrasts.csv), [per-bin reliability](output/competition_mix/reliability.csv) and the [ranked match lists](output/competition_mix/fitting_match_order.csv) for every mix and seed.

## Study decisions in response to the proposal review

1. **Which tournaments and how many goals?** Hold out every season of the men's UEFA Euro (competition ID 55) and UEFA Women's Euro (ID 53) in the pinned corpus. The scoreline totals include in-match penalties and own goals. The model uses goals from eligible non-penalty Shot events. Across all 164 held-out matches, 4,270 eligible shots produced 398 goals. We checked their UUIDs and outcomes against the pinned event files. The command below reproduces the inventory.

   | Held-out competition-season | Matches | Eligible shots | Eligible goals | Tournament scoreline goals |
   |---|---:|---:|---:|---:|
   | Men's Euro 2020 | 51 | 1,234 | 122 | [142](https://www.uefa.com/uefaeuro/history/seasons/2020/statistics/) |
   | Men's Euro 2024 | 51 | 1,304 | 98 | [117](https://www.uefa.com/uefaeuro/history/seasons/2024/statistics/) |
   | Women's Euro 2022 | 31 | 871 | 83 | [95](https://www.uefa.com/womenseuro/history/seasons/2022/statistics/) |
   | Women's Euro 2025 | 31 | 861 | 95 | [106](https://www.uefa.com/womenseuro/history/seasons/2025/statistics/) |

2. **Which freeze frames and which arms?** For E3, join the separate StatsBomb 360 file's `event_uuid` to `shot_id`. Require an event-level frame with a usable visible-area polygon. Match-level coverage alone is insufficient. Arm A uses the fixed shot/context features. Arm B uses exactly those features plus visible defender count in the shooting cone, nearest visible defender distance, and observed keeper position, with indicators for missing observations. Exclude the embedded `shot.freeze_frame` from both arms. Use identical covered shots, splits, model family, tuning budget and calibration procedure. Report coverage and paired match-bootstrap differences. Frame-derived counts describe the visible area. [StatsBomb 360 data structure](https://github.com/hudl/open-data/tree/3bfbffe1de5750ebd47d770be0bb924a10cde54f/data/three-sixty)

3. **How large is calibration and what breaks a tie?** The frozen calibration fold contains 495 matches, exactly 15% of the 3,300 non-Euro matches, sampled without replacement using seed 4900. Match assignments are in `output/match_splits.csv`. For later calibrator selection, generate out-of-fold predictions for Platt and isotonic using the same five match-grouped folds within calibration. Compare pooled per-shot log loss. Estimate one standard error of their paired difference by resampling whole calibration matches 1,000 times. Choose isotonic only when its improvement exceeds one standard error; otherwise choose the simpler Platt fit. Refit the selected method on the whole calibration fold. Fix probability clipping to [10⁻⁶, 1 − 10⁻⁶] for both methods when taking logarithms.

4. **Random matches or whole competitions?** Use both as distinct experiments. For the size curve, draw nested random samples of whole fitting matches at 10%, 25%, 50% and 100%, in approximately fixed competition proportions. For the diversity curve, vary which whole competitions supply fitting matches and compare narrow and broad mixes at identical match counts. Repeat with ten fixed sampling seeds, publish the sampled IDs, report actual shots and goals, and show only budgets both mixes can supply. Keep evaluation matches, model settings and the calibration pool fixed.

5. **What is the headline result?** Plot calibration against the number of fitting matches. Use ECE with 15 equal-frequency bins on the vertical axis, separate curves for competition mixes and before/after calibration, and companion panels for calibration slope and intercept. Report log loss and Brier alongside them. Include match-bootstrap uncertainty and show variation across sampling seeds separately.

6. **When will it run?** Week 5 locks model settings, sample IDs and common development matches, then runs the size curve. Week 6 runs the matched-size diversity comparison and produces development calibration plots. Freeze the protocol before the final held-out evaluation. Week 8 can then focus on the paired 360 experiment and error analysis.

7. **What is reported per held-out competition?** For each of the four competition-seasons, report matches, shots, goals, ECE, calibration intercept and slope, with reliability curves and 95% match-bootstrap intervals. Estimate intercept and slope jointly from `logit P(goal) = a + b × logit(predicted xG)`; ideal values are 0 and 1. Report pre- and post-calibration, alongside the provider on the same shots. Flag unstable or unestimable slopes in sparse resamples.

To compute the eligible test goal inventory and exact calibration match count:

```sh
python extract_shots.py --split test --output output/shots_test.csv
python - <<'PY'
import pandas as pd
splits = pd.read_csv("output/match_splits.csv")
print(splits.groupby("split").match_id.nunique())
test = pd.read_csv("output/shots_test.csv")
print(test.groupby(["competition", "season"]).agg(
    matches=("match_id", "nunique"), eligible_shots=("shot_id", "size"), eligible_goals=("goal", "sum")))
PY
```
