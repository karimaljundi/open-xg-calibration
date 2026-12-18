# Frozen E3 protocol: do 360 freeze-frame features improve calibrated xG?

Frozen on 2026-12-18, after extracting features and checking their distributions on train shots only, and before any test-split E3 prediction was scored. `run_e3.py` records the SHA-256 of this file, of itself and of `extract_360.py`. It runs once and refuses to overwrite its output.

## Coverage

- Source: StatsBomb 360 files at the pinned revision `3bfbffe1…`. `competitions.json` flags La Liga 2020/21, Ligue 1 2021/22–2022/23 and MLS 2023 as having 360 data, but none of their files exist at this revision (HTTP 404). Those 98 matches are excluded.
- Three UEFA Women's Euro 2022 test files (matches 3835338, 3835342, 3845506) contain runs of null bytes in the upstream repository and cannot be parsed. They are treated as uncovered.
- A shot is covered if its event UUID has a frame whose `visible_area` polygon has at least three vertices. Event-level coverage is required, as decision 2 specifies.

| Split | Covered matches | Covered shots | Of eligible shots in matches with a 360 file |
|---|---:|---:|---:|
| Train | 134 (Bundesliga 2023/24, FIFA World Cup 2022, Women's World Cup 2023) | 3,207 | 3,207 / 3,307 |
| Calibration | 28 | 628 | 628 / 641 |
| Test | 161 (all four Euro competition-seasons) | 4,076 | 4,076 / 4,185 |

## Arms (identical shots, splits, model family, tuning and calibration)

All arms use a standard scaler on numeric inputs, one-hot categories (unknown categories ignored) and L2 logistic regression with C = 1. Nothing is tuned.

- **G (geometry):** distance and angle. This is the current baseline, refitted on covered train shots only.
- **A (event context):** G, plus body part (foot / head / other), shot type (open play / free kick / corner / other), technique (normal / volley / half volley / other), play pattern (regular / counter / from corner / from free kick / from throw-in / other), first-time flag and under-pressure flag.
- **B (A + 360):** A, plus the features below.
  - The number of visible outfield opponents inside the triangle formed by the shot location and the two posts.
  - The distance to the nearest visible outfield opponent. When none is visible it is set to 40 units, with an indicator.
  - The keeper's depth off the goal line and the keeper's perpendicular distance from the shot-to-goal-centre line. When no keeper is visible both are set to 0, with an indicator.

Features excluded from every arm:

- The embedded event `shot.freeze_frame`.
- The analyst flags `one_on_one` and `open_goal`, which judge the same defensive context that Arm B measures.
- Provider xG.

Calibration follows the existing rule (`fit_calibrator`) on covered calibration shots. Each arm gets its own calibrator.

## Evaluation

Scoring uses covered test shots per competition-season and pooled, with the `MatchBootstrap` design from `PROTOCOL.md` (seed 5118, 1,000 whole-match replicates, same draws for every predictor).

Metrics are ECE, calibration intercept and slope, log loss, Brier score and mean forecast vs. observed rate. Each arm is scored before and after calibration, alongside StatsBomb xG on the same shots.

**Primary contrast:** B − A pooled log loss after calibration. Secondary contrasts:
- B − A for the other metrics and per group.
- A − G, to show the gain from event context.
- B − provider.

Intervals are 2.5th–97.5th percentiles of paired differences. With about 310 training goals and 68 calibration goals, intervals will be wide. A null result is reported as such.
