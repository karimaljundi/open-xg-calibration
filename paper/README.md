# Paper figures and tables

Every figure and table in this directory is rebuilt from the saved CSV outputs under `output/`. The scripts never re-run an experiment. In particular they do not call `evaluate_heldout.py`.

```sh
source .venv/bin/activate
python paper/make_figures.py            # all figures -> paper/figures/*.pdf and *.png
python paper/make_figures.py fig_geometry fig_heldout_summary   # selected figures
python paper/make_figures.py --list     # registered figure names
python paper/make_tables.py             # all tables -> paper/tables/*.tex
```

Each figure is written twice: a vector PDF with fonts embedded as TrueType (`pdf.fonttype 42`) and a 300-dpi PNG. Single-column figures are 3.4 in wide and full-width figures are 7.0 in wide, so include them at natural size (`\includegraphics{paper/figures/fig_geometry.pdf}`) rather than scaling them. Text is 8 pt Arial (DejaVu Sans if Arial is missing). Colours are Okabe-Ito. Each series also has its own marker and line style, so the figures still read in greyscale. The same encoding is used throughout:

| Series | Colour | Marker / line |
|---|---|---|
| Geometry model, raw (before recalibration) | vermillion | open circle, dashed |
| Geometry model + Platt (after recalibration) | blue | filled square, solid |
| StatsBomb xG | bluish green | filled triangle, dash-dot |
| La Liga only / top five leagues / all fitting competitions | reddish purple / orange / black | diamond / down-triangle / circle |

In the competition-mix figures, colour identifies the mix. Open markers with dashed lines mean before recalibration, and filled markers with solid lines mean after.

Shared style lives in `paper/style.py`. To add a figure (for example the 360 freeze-frame experiment or the error analysis), write a function in `make_figures.py` that returns a matplotlib `Figure` and decorate it with `@figure("fig_name")`. Tables are registered the same way with `@table("tab_name")` in `make_tables.py`.

The tables are `tabular` fragments without a float wrapper and need `\usepackage{booktabs}`. Use them with, for example:

```latex
\begin{table*}
  \centering\small
  \caption{...}
  \input{paper/tables/tab_heldout.tex}
\end{table*}
```

## Figures

ECE throughout is the shot-weighted mean absolute gap between mean predicted xG and observed goal rate over 15 equal-count bins. Calibration intercept and slope come from the joint fit `logit P(goal) = a + b · logit(xG)`, where the ideal values are 0 and 1. All 95% intervals come from 1,000 bootstrap resamples of whole evaluation matches.

### `fig_geometry` (single column)

Source: the README worked example (geometry recomputed and checked in the script).

> **Shot geometry.** The penalty-area end of the StatsBomb 120 × 80 pitch, rotated so the attack runs upwards. Distance *d* is measured from the shot location to the goal centre (120, 40). The goal-mouth angle θ is the angle subtended by the posts at (120, 36) and (120, 44). For the example shot at (107.9, 49.8), *d* = 15.57 pitch units and θ = 0.404 rad (23.1°). These are the only two inputs to the model.

### `fig_data_splits` (full width)

Sources: `output/match_splits.csv`, `output/shots_train.csv`, `output/shots_calibration.csv`, `output/training_size/results.csv`, `output/heldout/metrics.csv`.

> **Data design.** The 3,464 matches in the pinned StatsBomb open-data corpus are split by whole match, and bar widths are proportional to match counts. The 2,805 official training matches are divided into 2,244 fitting matches (56,104 shots, 5,746 goals) and 561 development matches (14,070 shots, 1,373 goals). The development matches are the common evaluation set for the training-size and competition-mix studies. A separate set of 495 matches (12,218 shots, 1,275 goals) is used only to select and fit the recalibrator. The 164 matches of the men's Euro 2020 and 2024 and the Women's Euro 2022 and 2025 (4,270 shots, 398 goals) were held out and evaluated once.

### `fig_training_size` (full width)

Sources: `output/training_size/summary.csv` and `results.csv`.

> **Effect of training size on development calibration.** Panels show (a) ECE, (b) calibration intercept and (c) calibration slope on the same 561 development matches (14,070 shots) against the number of fitting matches, before (dashed) and after (solid) Platt recalibration. Points are means over ten nested sampling seeds. Shaded bands show the range across seeds, and the range collapses at 2,244 matches because every seed then uses the full pool. Error bars are 95% match-bootstrap intervals for the seed mean. Raw ECE fell from 1.723% to 1.608% between 224 and 561 matches (paired difference −0.115 points, 95% CI −0.158 to −0.066) and then stayed flat. Recalibrated ECE stayed between 1.550% and 1.582% at every size. Dotted lines mark the ideal intercept (0) and slope (1).

*Note for the text:* the level intervals are wide because every model is scored on the same development matches. Size comparisons should cite the paired intervals in `output/training_size/size_contrasts.csv`. Log loss is omitted from this figure because its differences across sizes (about 0.0003 or less) are invisible against its level interval (about 0.275–0.297). It is reported in `tab_training_size`.

### `fig_competition_mix` (full width)

Sources: `output/competition_mix/summary.csv` and `mix_contrasts.csv`.

> **Effect of competition mix on development calibration.** (a–c) Ten-seed mean ECE, calibration intercept and slope for models fitted on La Liga only, the top five men's leagues, or all fitting competitions, at equal fitting-match counts. Open markers with dashed lines show raw scores and filled markers with solid lines show scores after Platt recalibration. (d–f) Paired narrow-minus-broad differences at each shared budget, with 95% match-bootstrap intervals (1,000 draws of the 561 development matches). Before recalibration, the narrow mixes had higher ECE, lower intercepts and lower slopes, and all 15 of these intervals exclude zero. The largest ECE gap was La Liga at 561 matches, +0.81 points (0.59 to 1.00). After recalibration on the shared calibration pool, none of the 15 intervals exclude zero.

### `fig_dev_reliability` (single column)

Source: `output/competition_mix/reliability.csv` (561 fitting matches, averaged over ten seeds).

> **Development reliability at 561 fitting matches.** Mean predicted xG against observed goal rate in 15 equal-count bins of the 14,070 development shots (938 shots per bin), averaged over ten sampling seeds, for each competition mix (a) before and (b) after Platt recalibration. Both axes are logarithmic, and the dotted diagonal marks perfect calibration. Before recalibration, the La Liga curve sits right of the others, which means it overpredicts. After recalibration the three mixes are almost indistinguishable. They share the same residual pattern: overprediction between about 0.03 and 0.07 xG, underprediction between about 0.075 and 0.12, and a plateau between 0.1 and 0.2.

### `fig_heldout_reliability` (full width)

Sources: `output/heldout/reliability.csv` and `metrics.csv`.

> **Held-out reliability on the Euro tournaments.** Reliability of the geometry model before and after Platt recalibration, and of StatsBomb xG, (a) pooled over all 164 held-out matches and (b–e) for each competition-season. Each predictor's shots are placed in 15 equal-count bins (57–87 shots per bin per tournament, 284–285 pooled). The axes are logarithmic and the dotted diagonal marks perfect calibration. A log axis cannot show an observed rate of zero. Bins without a goal are therefore drawn with open markers on a separate line labelled 0. There are 13 such bins, all in the men's Euro 2024 and the two Women's Euros. Across the pooled matches the geometry model's mean forecast was 11.1% raw and 11.3% after recalibration, against an observed goal rate of 9.3%. StatsBomb xG averaged 9.4%.

### `fig_heldout_summary` (full width)

Source: `output/heldout/metrics.csv`.

> **Held-out calibration intercept and slope.** Point estimates and 95% match-bootstrap intervals for (a) calibration intercept and (b) calibration slope, per competition-season and pooled, for the geometry model before and after Platt recalibration and for StatsBomb xG. Dotted lines mark the ideal values. Pooled, the geometry model's intercept was below zero both before (−0.32, 95% CI −0.58 to −0.07) and after recalibration (−0.26, −0.53 to −0.01). StatsBomb xG's intercept (0.12, −0.11 to 0.33) and slope (1.07, 0.97 to 1.17) intervals include the ideal values. Among the individual tournaments, only the men's Euro 2024 gives geometry-model intercept intervals that exclude zero.

### `fig_error_analysis` (full width)

Sources: `output/error_analysis/excess_by_group.csv`, `output/error_analysis/headers.csv`.

> **Where the held-out overprediction comes from (post-hoc).** (a) Excess goals (forecast total minus goals) on the 4,270 held-out shots, by shot attribute, for the recalibrated geometry model and StatsBomb xG, with 95% whole-match bootstrap intervals. Shot counts are in parentheses. Headers account for +80.3 of the geometry model's +83.8 total excess (interval +63.2 to +98.2). Footed shots contribute −0.4, and StatsBomb xG shows no header excess (−2.6). (b) Mean forecast minus goal rate by body part for the same model family. The geometry model overpredicts headers by about 10 points in both samples. In development, footed shots were underpredicted (−1.5 points), which offset the header error. At the Euros they were not (+0.1 points).

### `fig_e3` (full width)

Sources: `output/e3/contrasts.csv`, `output/e3/metrics.csv`.

> **E3: event context and 360 freeze-frame features.** Arms G (distance, angle), A (G + event context) and B (A + visible defenders in the shooting cone, nearest visible defender distance and keeper position) were trained on 3,207 covered training shots and Platt-recalibrated on 628 covered calibration shots. They are scored on the 4,076 covered held-out shots. (a) Paired change in log loss with 95% match-bootstrap intervals. Pooled, event context reduced log loss by 0.0129 (0.0079 to 0.0181) and the 360 features by a further 0.0057 (0.0018 to 0.0101). (b) Mean forecast minus observed goal rate. Every arm still overpredicted the pooled goal rate by about 1 point, and the 360 features did not change this (B − A: −0.08 points, −0.23 to +0.09). StatsBomb xG matched the observed rate.

## Tables

### `tab_training_size`

Source: `output/training_size/summary.csv`. Same numbers as the README Question 1 table.

> **Development scores by training size.** Mean over ten sampling seeds of ECE, log loss and Brier score on the 561 development matches (14,070 shots, 1,373 goals), before (Raw) and after (Recal.) recalibration. Platt scaling was selected in every fit. At 2,244 matches all seeds use the same full fitting pool. Lower is better for all three scores.

### `tab_competition_mix`

Sources: `output/competition_mix/summary.csv`, `results.csv`, `fitting_match_order.csv`. Same numbers as the README Question 2 table.

> **Development scores by competition mix.** Ten-seed means on the 561 development matches for models fitted on one competition (La Liga), five (the top five men's leagues) or all 17 competitions in the fitting pool, at each fitting-match budget the mix can supply. Intercept, slope and log loss are for the raw model. After recalibration, every mix's intercept was −0.013 to −0.012 and its slope was 1.028.

The last sentence of that caption was checked against `summary.csv`: recalibrated intercepts range from −0.0135 to −0.0116 and slopes from 1.0279 to 1.0285 across all 8 mix-budget cells.

### `tab_heldout`

Source: `output/heldout/metrics.csv`. Contains the README held-out table plus the raw geometry model and Brier score.

> **Held-out calibration by competition-season.** ECE, calibration intercept and slope with 95% match-bootstrap intervals (1,000 resamples of whole matches), plus log loss and Brier score, for the geometry model before (raw) and after Platt recalibration and for StatsBomb xG on the same shots. ECE intervals tend to sit above the point estimate because resampling adds noise to every bin. The geometry model was refitted on all 2,805 training matches and recalibrated on the 495 calibration matches before this single evaluation.

### `tab_e3`

Sources: `output/e3/metrics.csv`, `output/e3/contrasts.csv`. Same numbers as the README E3 tables.

> **E3 results on covered held-out shots.** Top: each arm after Platt recalibration and StatsBomb xG, pooled over 161 covered Euro matches (4,076 shots, 386 goals), with 95% match-bootstrap intervals for intercept, slope and mean forecast minus observed rate. Bottom: paired differences on identical bootstrap draws. Negative log-loss, Brier and ECE differences favour the first-named arm.

### `tab_error_analysis`

Source: `output/error_analysis/headers.csv`. Same numbers as the README error-analysis table.

> **Headers in the training, development and held-out samples.** Shot counts, share, goal rate and mean distance (StatsBomb units) by body part, with the geometry model's excess goals: forecast total minus goals, from the development-split model for development and the recalibrated full model for held-out. Footed-shot underprediction offset header overprediction in development but not on the Euros, where footed shots converted at 8.90%.

## Number checks

All table values are formatted directly from the CSVs. The rounding slips flagged during preparation (two values in the README held-out table, the top-five ECE lower bound and the Question 2 reliability description) have been corrected in the main README, so the README and the paper tables now agree.
