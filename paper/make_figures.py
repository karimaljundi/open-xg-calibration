"""Regenerate every paper figure from the saved experiment outputs.

Reads only CSV files under output/; it never re-runs an experiment.
Each figure is written to paper/figures/<name>.pdf (vector, TrueType fonts) and <name>.png (300 dpi).

    python paper/make_figures.py                 # all figures
    python paper/make_figures.py fig_geometry    # selected figures
    python paper/make_figures.py --list

To add a figure, write a function that takes no arguments and returns a matplotlib Figure,
and decorate it with @figure("fig_name").
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyBboxPatch, Patch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
FIG_DIR = Path(__file__).resolve().parent / "figures"

FIGURES = {}  # name -> function returning a Figure; registration order is output order


def figure(name):
    def register(func):
        if name in FIGURES:
            raise ValueError(f"Duplicate figure name {name}")
        FIGURES[name] = func
        return func
    return register


# ---------------------------------------------------------------------------------------------
# Shared data helpers
# ---------------------------------------------------------------------------------------------

HELDOUT_GROUPS = {  # CSV group -> paper label (README naming)
    "UEFA Euro 2020": "Men's Euro 2020",
    "UEFA Euro 2024": "Men's Euro 2024",
    "UEFA Women's Euro 2022": "Women's Euro 2022",
    "UEFA Women's Euro 2025": "Women's Euro 2025",
    "All held-out matches": "All held-out",
}
POOLED = "All held-out matches"
BINS = 15
RELIABILITY_BUDGET = 561


def read(relative):
    path = OUTPUT / relative
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the corresponding study first")
    return pd.read_csv(path)


def heldout_metrics():
    metrics = read("heldout/metrics.csv")
    keys = ["group", "predictor", "metric"]
    if metrics.duplicated(keys).any() or set(metrics.group) != set(HELDOUT_GROUPS) \
            or set(metrics.predictor) != set(style.STAGES) or len(metrics) != 5 * 3 * 5:
        raise ValueError("Unexpected layout of output/heldout/metrics.csv")
    return metrics.set_index(keys).sort_index()


def stage_kwargs(stage, ms=style.MS, filled=None):
    s = style.STAGES[stage]
    mfc = s["mfc"] if filled is None else (None if filled else "white")
    return dict(color=s["color"], marker=s["marker"], ms=ms, mfc=mfc or s["color"], mec=s["color"],
                mew=.8)


def stage_handle(stage, label=None):
    s = style.STAGES[stage]
    return Line2D([], [], ls=s["ls"], lw=style.LW, label=label or s["label"], **stage_kwargs(stage))


def mix_handle(mix, label=None):
    m = style.MIXES[mix]
    return Line2D([], [], color=m["color"], marker=m["marker"], ms=style.MS * m["ms_scale"], lw=style.LW,
                  label=label or m["label"])


def fmt_int(n):
    return f"{int(n):,}"


# ---------------------------------------------------------------------------------------------
# Figure: shot geometry schematic
# ---------------------------------------------------------------------------------------------

@figure("fig_geometry")
def fig_geometry():
    # README worked example (Lallana, match 3754294).
    sx, sy = 107.9, 49.8
    dx = abs(120 - sx)
    distance = math.hypot(dx, 40 - sy)
    angle = math.atan2(44 - sy, dx) - math.atan2(36 - sy, dx)
    if abs(distance - 15.570806) > 1e-6 or abs(angle - 0.403959) > 1e-6:
        raise ValueError("Geometry does not reproduce the README worked example")

    # Rotated view: horizontal = StatsBomb y (increasing to the right), vertical = StatsBomb x,
    # so the team attacks upwards towards the goal line x = 120.
    def p(x, y):
        return (y, x)

    fig = plt.figure(figsize=(style.SINGLE, 2.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(13.5, 66.5)
    ax.set_ylim(96.3, 123.2)
    ax.set_aspect("equal")
    ax.axis("off")

    line = dict(color="#9a9a9a", lw=.6, zorder=1)
    ax.plot([13.5, 66.5], [120, 120], **line)                                   # goal line
    ax.add_patch(Rectangle(p(102, 18), 44, 18, fill=False, **line))            # penalty area
    ax.add_patch(Rectangle(p(114, 30), 20, 6, fill=False, **line))             # six-yard box
    ax.plot(*p(108, 40), marker="o", ms=1.4, color="#9a9a9a", zorder=1)          # penalty spot
    # The arc outside the penalty area: radius 10 about the spot, below x = 102.
    t = math.degrees(math.asin(6 / 10))
    ax.add_patch(Arc(p(108, 40), 20, 20, theta1=180 + t, theta2=360 - t, **line))
    ax.add_patch(Rectangle(p(120, 36), 8, 1.6, fill=False, color="black", lw=.6, zorder=2))  # net
    ax.plot([36, 44], [120, 120], color="black", lw=1.8, solid_capstyle="butt", zorder=3)

    shot, centre = p(sx, sy), p(120, 40)
    post_l, post_r = p(120, 36), p(120, 44)
    ax.add_patch(Polygon([shot, post_l, post_r], closed=True, fc=style.OI["sky"], alpha=.35, lw=0, zorder=2))
    for post in (post_l, post_r):
        ax.plot(*zip(shot, post), color=style.OI["blue"], lw=.7, zorder=3)
    ax.plot(*zip(shot, centre), color=style.OI["vermillion"], lw=.9, ls=(0, (3, 1.5)), zorder=4)

    # Angle arc at the shot, between the bearings to the two posts (plot coordinates).
    bearings = [math.degrees(math.atan2(q[1] - shot[1], q[0] - shot[0])) for q in (post_l, post_r)]
    ax.add_patch(Arc(shot, 9, 9, theta1=min(bearings), theta2=max(bearings), color=style.OI["blue"],
                     lw=.9, zorder=4))
    for q in (post_l, post_r, centre):
        ax.plot(*q, marker="o", ms=2.6, color="black", zorder=5)
    ax.plot(*shot, marker="o", ms=4.5, mfc="white", mec="black", mew=.9, zorder=6)

    # Labels.
    ax.text(36 - .6, 120.9, "(120, 36)", ha="right", va="bottom")
    ax.text(44 + .6, 120.9, "(120, 44)", ha="left", va="bottom")
    ax.annotate("Goal centre (120, 40)", xy=centre, xytext=(26.5, 117.3), ha="center", va="center",
                arrowprops=dict(arrowstyle="-", lw=.5, color="black", shrinkA=1, shrinkB=2))
    ax.text(shot[0] + 1.3, shot[1] - 1.4, "Shot (107.9, 49.8)", ha="left", va="top")
    dmid = ((shot[0] + centre[0]) / 2, (shot[1] + centre[1]) / 2)
    ax.text(dmid[0] - 1.9, dmid[1] - 1.9, f"$d$ = {distance:.2f}", color=style.OI["vermillion"],
            ha="right", va="center")
    ax.text(51.5, 111.6, f"$\\theta$ = {angle:.3f} rad\n({math.degrees(angle):.1f}°)",
            color=style.OI["blue"], ha="left", va="center", linespacing=1.15)
    ax.text(65.9, 120.6, "Goal line $x$ = 120", ha="right", va="bottom", color=GREY_TEXT)
    ax.annotate("", xy=(16.2, 103.5), xytext=(16.2, 98.0),
                arrowprops=dict(arrowstyle="-|>", lw=.6, color=GREY_TEXT, mutation_scale=6))
    ax.text(17.2, 100.7, "attack", color=GREY_TEXT, ha="left", va="center")
    ax.text(64.5, 97.2, "$y$ →", color=GREY_TEXT, ha="right", va="bottom")
    return fig


GREY_TEXT = "#4d4d4d"


# ---------------------------------------------------------------------------------------------
# Figure: data design
# ---------------------------------------------------------------------------------------------

@figure("fig_data_splits")
def fig_data_splits():
    splits = read("match_splits.csv")
    official = splits.split.value_counts()
    train = read("shots_train.csv")
    calibration = read("shots_calibration.csv")
    sizes = read("training_size/results.csv")
    full = sizes[sizes.fit_matches == sizes.fit_matches.max()].iloc[0]
    metrics = heldout_metrics().reset_index()
    test = metrics[metrics.group == POOLED].iloc[0]
    if (full.fit_matches + full.dev_matches != official["train"]
            or train.match_id.nunique() != official["train"]
            or calibration.match_id.nunique() != official["calibration"]
            or test.matches != official["test"]
            or full.fit_shots + full.dev_shots != len(train)
            or full.fit_goals + full.dev_goals != train.goal.sum()):
        raise ValueError("Split counts are inconsistent across output files")
    total = int(official.sum())

    segments = [
        ("Fitting", int(full.fit_matches), int(full.fit_shots), int(full.fit_goals),
         "Fit distance–angle\nlogistic regression", "#cfe5f3"),
        ("Development", int(full.dev_matches), int(full.dev_shots), int(full.dev_goals),
         "Common evaluation set\nfor training-size and mix studies", "#e6e6e6"),
        ("Calibration", int(official["calibration"]), len(calibration), int(calibration.goal.sum()),
         "Select Platt vs isotonic;\nfit the recalibrator", "#f6dcc8"),
        ("Held-out test", int(test.matches), int(test.shots), int(test.goals),
         "Euro 2020, 2024; Women's\nEuro 2022, 2025; run once", "#cdebe0"),
    ]

    width, height = style.DOUBLE, 2.1
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")

    left, right = .08, width - .08
    bar_y, bar_h = 1.30, .22
    box_w, box_h, by = 1.6, .93, .04
    gap = (right - left - 4 * box_w) / 3
    scale = (right - left) / total

    def bracket(x0, x1, y, text):
        ax.plot([x0, x0, x1, x1], [y - .05, y, y, y - .05], color="black", lw=.6)
        ax.text((x0 + x1) / 2, y + .03, text, ha="center", va="bottom")

    train_w = official["train"] * scale
    bracket(left, left + train_w, bar_y + bar_h + .08, f"Official train split, {fmt_int(official['train'])} matches")
    bracket(left, right, bar_y + bar_h + .38, f"Pinned StatsBomb open-data corpus, {fmt_int(total)} matches")

    x = left
    for i, (name, matches, shots, goals, role, fill) in enumerate(segments):
        w = matches * scale
        ax.add_patch(Rectangle((x, bar_y), w, bar_h, fc=fill, ec="black", lw=.6, zorder=2))
        ax.text(x + w / 2, bar_y + bar_h / 2, fmt_int(matches), ha="center", va="center", zorder=3)
        # Zoom wedge from the bar segment to its detail box.
        bx = left + i * (box_w + gap)
        top = by + box_h
        ax.add_patch(Polygon([(x, bar_y), (x + w, bar_y), (bx + box_w, top), (bx, top)], closed=True,
                             fc=fill, alpha=.45, ec="none", zorder=1))
        for x0, x1 in ((x, bx), (x + w, bx + box_w)):
            ax.plot([x0, x1], [bar_y, top], color=style.GREY, lw=.4, zorder=1)
        x += w

        ax.add_patch(FancyBboxPatch((bx, by), box_w, box_h, boxstyle="round,pad=0,rounding_size=.04",
                                    fc="white", ec="black", lw=.6, zorder=2))
        ax.add_patch(Rectangle((bx, top - .19), box_w, .19, fc=fill, ec="none", zorder=2))
        ax.plot([bx, bx + box_w], [top - .19] * 2, color="black", lw=.4, zorder=3)
        ax.text(bx + box_w / 2, top - .095, name, ha="center", va="center", fontweight="bold", zorder=3)
        ax.text(bx + box_w / 2, top - .25,
                f"{fmt_int(matches)} matches\n{fmt_int(shots)} shots, {fmt_int(goals)} goals",
                ha="center", va="top", linespacing=1.25, zorder=3)
        ax.text(bx + box_w / 2, by + .3, role, ha="center", va="top", color=GREY_TEXT,
                linespacing=1.15, zorder=3)
    return fig


# ---------------------------------------------------------------------------------------------
# Figure: training size
# ---------------------------------------------------------------------------------------------

CAL_METRICS = [("ece", "ECE (%)", 100), ("intercept", "Calibration intercept", 1),
               ("slope", "Calibration slope", 1)]


def budget_axis(ax, budgets):
    ax.set_xscale("log")
    ax.set_xlim(budgets[0] / 1.3, budgets[-1] * 1.3)
    style.log_ticks(ax.xaxis, budgets)
    ax.set_xticklabels([fmt_int(b) for b in budgets])


@figure("fig_training_size")
def fig_training_size():
    summary = read("training_size/summary.csv")
    results = read("training_size/results.csv")
    seeds = results.seed.nunique()
    budgets = sorted(summary.fit_matches.unique())
    summary = summary.set_index(["stage", "fit_matches", "metric"]).sort_index()

    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=.06, wspace=.04)
    for ax, (metric, label, scale), letter in zip(axes, CAL_METRICS, "abc"):
        for i, stage in enumerate(["raw", "calibrated"]):
            s = style.STAGES[stage]
            cell = summary.loc[[(stage, b, metric) for b in budgets]] * scale
            ax.fill_between(budgets, cell.seed_min, cell.seed_max, color=s["color"], alpha=.18, lw=0)
            tr = style.offset_transform(ax, (i - .5) * 5)
            ax.errorbar(budgets, cell["mean"], yerr=[cell["mean"] - cell.match_ci_low,
                                                    cell.match_ci_high - cell["mean"]],
                        ls=s["ls"], lw=style.LW, elinewidth=style.ELW, capsize=1.6, capthick=style.ELW,
                        transform=tr, zorder=3, **stage_kwargs(stage))
            # Offset artists do not update the data limits, so register the interval ends.
            ax.update_datalim(list(zip(budgets, cell.match_ci_low)) + list(zip(budgets, cell.match_ci_high)))
        ax.autoscale_view()
        if metric == "intercept":
            ax.axhline(0, **style.REF)
        if metric == "slope":
            ax.axhline(1, **style.REF)
        budget_axis(ax, budgets)
        ax.set_ylabel(label)
        ax.set_xlabel("Fitting matches (log scale)")
        style.light_grid(ax)
        style.panel_label(ax, letter, x=-22)
    handles = [stage_handle("raw", "Before recalibration"), stage_handle("calibrated", "After Platt recalibration"),
               Patch(color=style.GREY, alpha=.3, lw=0, label=f"Range over {seeds} seeds"),
               Line2D([], [], color="black", lw=style.ELW, marker="|", ms=4, mew=style.ELW,
                      label="Seed mean with 95% match-bootstrap CI")]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, columnspacing=1.0)
    return fig


# ---------------------------------------------------------------------------------------------
# Figure: competition mix
# ---------------------------------------------------------------------------------------------

MIX_ROWS = [("la_liga", 224), ("la_liga", 561), ("top5", 224), ("top5", 561), ("top5", 1122)]


@figure("fig_competition_mix")
def fig_competition_mix():
    summary = read("competition_mix/summary.csv").set_index(["mix", "stage", "fit_matches", "metric"]).sort_index()
    contrasts = read("competition_mix/mix_contrasts.csv").set_index(
        ["narrow", "stage", "fit_matches", "metric"]).sort_index()
    if sorted(contrasts.index.droplevel([1, 3]).unique()) != sorted(MIX_ROWS):
        raise ValueError("Unexpected narrow-mix budgets in mix_contrasts.csv")
    budgets = sorted(summary.index.get_level_values("fit_matches").unique())

    fig, axes = plt.subplots(2, 3, figsize=(style.DOUBLE, 3.9), layout="constrained",
                             height_ratios=[1, 1.05])
    fig.get_layout_engine().set(w_pad=.06, h_pad=.06, wspace=.05, hspace=.08)

    # (a-c) seed-mean metric by budget, every mix and stage.
    for ax, (metric, label, scale), letter in zip(axes[0], CAL_METRICS, "abc"):
        for j, (mix, m) in enumerate(style.MIXES.items()):
            counts = sorted(summary.loc[mix].index.get_level_values("fit_matches").unique())
            tr = style.offset_transform(ax, (j - 1) * 3.2)
            for stage in ["raw", "calibrated"]:
                values = [summary.loc[(mix, stage, n, metric), "mean"] * scale for n in counts]
                ax.plot(counts, values, color=m["color"], marker=m["marker"], ms=style.MS * m["ms_scale"],
                        ls=style.STAGES[stage]["ls"], lw=style.LW, mec=m["color"], mew=.8,
                        mfc="white" if stage == "raw" else m["color"], transform=tr, zorder=3)
                ax.update_datalim(list(zip(counts, values)))
        ax.autoscale_view()
        ax.margins(y=.08)
        if metric == "intercept":
            ax.axhline(0, **style.REF)
        if metric == "slope":
            ax.axhline(1, **style.REF)
        budget_axis(ax, budgets)
        ax.set_ylabel(label)
        ax.set_xlabel("Fitting matches (log scale)")
        style.light_grid(ax)
        style.panel_label(ax, letter, x=-22)

    # (d-f) narrow minus broad paired contrasts.
    ypos = np.arange(len(MIX_ROWS))[::-1].astype(float)
    labels = [f"{style.MIXES[mix]['label']}, {fmt_int(n)}" for mix, n in MIX_ROWS]
    for k, (ax, (metric, label, scale), letter) in enumerate(zip(axes[1], CAL_METRICS, "def")):
        ax.axvline(0, **style.REF)
        for (mix, n), y in zip(MIX_ROWS, ypos):
            m = style.MIXES[mix]
            for stage, dy in (("raw", .16), ("calibrated", -.16)):
                row = contrasts.loc[(mix, stage, n, metric)] * scale
                est = row.narrow_minus_broad
                ax.errorbar([est], [y + dy], xerr=[[est - row.match_ci_low], [row.match_ci_high - est]],
                            color=m["color"], marker=m["marker"], ms=style.MS * m["ms_scale"], mec=m["color"],
                            mew=.8, mfc="white" if stage == "raw" else m["color"], elinewidth=style.ELW,
                            capsize=1.4, capthick=style.ELW, ls="none",
                            zorder=3)
        ax.set_yticks(ypos, labels if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(ypos.min() - .6, ypos.max() + .6)
        unit = " (pp)" if metric == "ece" else ""
        name = {"ece": "ECE", "intercept": "intercept", "slope": "slope"}[metric]
        ax.set_xlabel(f"Narrow − broad {name}{unit}")
        style.light_grid(ax, "x")
        for y in ypos[:-1] - .5:
            ax.axhline(y, color=style.LIGHT_GREY, lw=.4, zorder=0)
        style.panel_label(ax, letter, x=-4 if k else -4)
        ax.spines["left"].set_visible(False)

    handles = [mix_handle(mix) for mix in style.MIXES] + [
        Line2D([], [], color="black", marker="o", mfc="white", ms=style.MS, ls=style.STAGES["raw"]["ls"],
               lw=style.LW, label="Before recalibration"),
        Line2D([], [], color="black", marker="o", ms=style.MS, ls="-", lw=style.LW,
               label="After Platt recalibration")]
    fig.legend(handles=handles, loc="outside upper center", ncols=5)
    return fig


# ---------------------------------------------------------------------------------------------
# Reliability helpers
# ---------------------------------------------------------------------------------------------

def reliability_axes(ax, low, high, ticks, diagonal_from=None):
    start = low if diagonal_from is None else diagonal_from
    ax.plot([start, high], [start, high], **style.REF)
    ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high), aspect="equal")
    style.log_ticks(ax.xaxis, ticks)
    style.log_ticks(ax.yaxis, ticks)
    ax.set_axisbelow(True)
    ax.grid(color=style.LIGHT_GREY, lw=.4)


# ---------------------------------------------------------------------------------------------
# Figure: development reliability by mix at 561 matches
# ---------------------------------------------------------------------------------------------

@figure("fig_dev_reliability")
def fig_dev_reliability():
    rel = read("competition_mix/reliability.csv")
    rel = rel[rel.fit_matches == RELIABILITY_BUDGET]
    seeds = rel.seed.nunique()
    expected = len(style.MIXES) * seeds * 2 * BINS
    if len(rel) != expected or rel.duplicated(["mix", "seed", "stage", "bin"]).any():
        raise ValueError(f"Expected {expected} reliability rows at {RELIABILITY_BUDGET} matches")
    if (rel.observed_rate <= 0).any():
        raise ValueError("Zero-goal development bin: log-axis handling needed")
    means = rel.groupby(["stage", "mix", "bin"])[["mean_predicted", "observed_rate"]].mean()

    low, high, ticks = .015, .45, [.02, .05, .1, .2]
    fig, axes = plt.subplots(1, 2, figsize=(style.SINGLE, 2.15), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=.03, wspace=.02)
    for ax, stage, title, letter in zip(axes, ["raw", "calibrated"],
                                        ["Before recalibration", "After Platt recalibration"], "ab"):
        reliability_axes(ax, low, high, ticks)
        # Broad mix underneath so the narrow mixes stay visible where curves coincide.
        for z, (mix, m) in enumerate(reversed(style.MIXES.items())):
            b = means.loc[(stage, mix)]
            ax.plot(b.mean_predicted, b.observed_rate, color=m["color"], marker=m["marker"],
                    ms=style.MS * m["ms_scale"] * .85, lw=.7, mew=.6, mec=m["color"],
                    mfc="white" if stage == "raw" else m["color"], zorder=3 + z)
        ax.set_title(title, pad=3)
        ax.set_xlabel("Mean predicted xG")
        style.panel_label(ax, letter, x=-2)
    axes[0].set_ylabel("Observed goal rate")
    fig.legend(handles=[mix_handle(mix, m["label"].replace("All fitting competitions", "All competitions"))
                        for mix, m in style.MIXES.items()],
               loc="outside upper center", ncols=3, handlelength=1.6, columnspacing=.8)
    return fig


# ---------------------------------------------------------------------------------------------
# Figure: held-out reliability
# ---------------------------------------------------------------------------------------------

@figure("fig_heldout_reliability")
def fig_heldout_reliability():
    rel = read("heldout/reliability.csv")
    metrics = heldout_metrics()
    if len(rel) != len(HELDOUT_GROUPS) * 3 * BINS or rel.duplicated(["group", "predictor", "bin"]).any():
        raise ValueError("Unexpected layout of output/heldout/reliability.csv")

    positive = rel.observed_rate[rel.observed_rate > 0]
    floor = positive.min() / 2          # bins with no goals are drawn on this line
    low, high = floor / 1.35, .65
    ticks = [.01, .03, .1, .3]

    fig = plt.figure(figsize=(style.DOUBLE, 4.55), layout="constrained")
    fig.get_layout_engine().set(w_pad=.04, h_pad=.04, wspace=.04, hspace=.06)
    grid = fig.add_gridspec(2, 3)
    order = [POOLED] + [g for g in HELDOUT_GROUPS if g != POOLED]
    cells = [grid[0, 0], grid[0, 1], grid[0, 2], grid[1, 0], grid[1, 1]]
    axes = []
    for k, (group, cell) in enumerate(zip(order, cells)):
        ax = fig.add_subplot(cell)
        axes.append(ax)
        reliability_axes(ax, low, high, ticks, diagonal_from=floor * 1.6)
        ax.axhline(floor, color=style.GREY, ls=(0, (1, 1.5)), lw=.5, zorder=1)
        # The floor stands for an observed rate of zero, which a log axis cannot show.
        ax.set_yticks(ticks + [floor], [f"{t:g}" for t in ticks] + ["0"])
        ax.set_ylim(low, high)
        for predictor in ["raw", "calibrated", "provider"]:
            s = style.STAGES[predictor]
            b = rel[(rel.group == group) & (rel.predictor == predictor)].sort_values("bin")
            empty = b.observed_rate <= 0
            y = b.observed_rate.where(~empty, floor)
            ax.plot(b.mean_predicted, y, color=s["color"], ls=s["ls"], lw=.75, zorder=3)
            ax.plot(b.mean_predicted[~empty], y[~empty], ls="none", zorder=4,
                    **stage_kwargs(predictor, ms=3.1))
            ax.plot(b.mean_predicted[empty], y[empty], ls="none", zorder=4,
                    **stage_kwargs(predictor, ms=3.1, filled=False))
        counts = metrics.loc[group].iloc[0]
        ax.set_title(HELDOUT_GROUPS[group], pad=3, fontweight="bold" if group == POOLED else "normal")
        ax.text(.04, .97, f"{fmt_int(counts.matches)} matches\n{fmt_int(counts.shots)} shots\n"
                f"{fmt_int(counts.goals)} goals", transform=ax.transAxes, ha="left", va="top",
                color=GREY_TEXT, linespacing=1.2)
        ax.set_xlabel("Mean predicted xG (log scale)")
        if k in (0, 3):
            ax.set_ylabel("Observed goal rate (log scale)")
        style.panel_label(ax, "abcde"[k], x=-2)

    key = fig.add_subplot(grid[1, 2])
    key.axis("off")
    per_group = rel.shots[rel.group != POOLED]
    pooled = rel.shots[rel.group == POOLED]
    key.legend(handles=[stage_handle(p) for p in ["raw", "calibrated", "provider"]], loc="upper left",
               bbox_to_anchor=(0, 1), handlelength=2.8, labelspacing=.6)
    key.text(0, .55, "\n".join([
        f"{BINS} equal-count bins of each predictor:",
        f"{per_group.min()}–{per_group.max()} shots per bin per tournament,",
        f"{pooled.min()}–{pooled.max()} pooled.",
        "Dotted diagonal: perfect calibration.",
        "Bins with no goals (observed rate 0)",
        "sit on the dotted line labelled 0, a",
        "nominal position off the log scale;",
        "their markers are drawn open.",
    ]), transform=key.transAxes, va="top", ha="left", color=GREY_TEXT, linespacing=1.3)
    return fig


# ---------------------------------------------------------------------------------------------
# Figure: held-out calibration intercept and slope (forest)
# ---------------------------------------------------------------------------------------------

@figure("fig_heldout_summary")
def fig_heldout_summary():
    metrics = heldout_metrics()
    order = [g for g in HELDOUT_GROUPS if g != POOLED] + [POOLED]
    ypos = np.array([5.4, 4.4, 3.4, 2.4, 1.0])[: len(order)]
    offsets = {"raw": .24, "calibrated": 0, "provider": -.24}

    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.45), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=.06, wspace=.06)
    for k, (ax, metric, ideal, label, letter) in enumerate(zip(
            axes, ["intercept", "slope"], [0, 1], ["Calibration intercept", "Calibration slope"], "ab")):
        ax.axvline(ideal, **style.REF)
        for group, y in zip(order, ypos):
            for predictor, dy in offsets.items():
                row = metrics.loc[(group, predictor, metric)]
                ax.errorbar([row.value], [y + dy], xerr=[[row.value - row.ci_low], [row.ci_high - row.value]],
                            ls="none", elinewidth=style.ELW, capsize=1.4, capthick=style.ELW, zorder=3,
                            **stage_kwargs(predictor, ms=3.4))
        ax.axhline(1.7, color=style.GREY, lw=.5)
        ax.set_xlabel(label + (" (ideal 0)" if ideal == 0 else " (ideal 1)"))
        style.light_grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        style.panel_label(ax, letter, x=-2)
    labels = []
    for group in order:
        c = metrics.loc[group].iloc[0]
        labels.append(f"{HELDOUT_GROUPS[group]}\n{fmt_int(c.shots)} shots, {fmt_int(c.goals)} goals")
    axes[0].set_yticks(ypos, labels)
    for tick, group in zip(axes[0].get_yticklabels(), order):
        if group == POOLED:
            tick.set_fontweight("bold")
    axes[0].set_ylim(.5, 5.85)
    fig.legend(handles=[stage_handle(p) for p in ["raw", "calibrated", "provider"]],
               loc="outside upper center", ncols=3)
    return fig


E3_GROUPS = {
    "UEFA Euro 2020": "Men's Euro 2020", "UEFA Euro 2024": "Men's Euro 2024",
    "UEFA Women's Euro 2022": "Women's Euro 2022", "UEFA Women's Euro 2025": "Women's Euro 2025",
    "All covered held-out matches": "All covered",
}
E3_ARMS = {  # predictor column -> style
    "G_cal": dict(label="G: distance, angle", color=style.OI["vermillion"], marker="o", mfc="white"),
    "A_cal": dict(label="A: + event context", color=style.OI["orange"], marker="D", mfc=None),
    "B_cal": dict(label="B: + 360 features", color=style.OI["blue"], marker="s", mfc=None),
    "provider": dict(label="StatsBomb xG", color=style.OI["green"], marker="^", mfc=None),
}


def forest_rows(ax, ypos, labels, pooled_index):
    ax.set_yticks(ypos, labels)
    ax.get_yticklabels()[pooled_index].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    style.light_grid(ax, "x")


@figure("fig_e3")
def fig_e3():
    contrasts = read("e3/contrasts.csv").set_index(["group", "comparison", "metric"])
    metrics = read("e3/metrics.csv").set_index(["group", "predictor", "metric"])
    order = list(E3_GROUPS)
    ypos = np.array([5.4, 4.4, 3.4, 2.4, 1.0])
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.9), layout="constrained", sharey=True)
    fig.get_layout_engine().set(w_pad=.06, wspace=.08)

    # (a) Paired log-loss gains after calibration.
    ax = axes[0]
    ax.axvline(0, **style.REF)
    pairs = {"B_cal - A_cal": ("B − A: 360 features", style.OI["blue"], "s", .16),
             "A_cal - G_cal": ("A − G: event context", style.OI["orange"], "D", -.16)}
    for comparison, (label, color, marker, dy) in pairs.items():
        for group, y in zip(order, ypos):
            row = contrasts.loc[(group, comparison, "log_loss")]
            ax.errorbar([row.difference], [y + dy], xerr=[[row.difference - row.ci_low], [row.ci_high - row.difference]],
                        color=color, marker=marker, ms=3.4, ls="none", elinewidth=style.ELW, capsize=1.4,
                        capthick=style.ELW, label=label if group == order[0] else None, zorder=3)
    ax.set_xlabel("Paired change in log loss after Platt (negative = better)")
    style.panel_label(ax, "a", x=-2)

    # (b) Mean forecast minus observed goal rate, per arm.
    ax = axes[1]
    ax.axvline(0, **style.REF)
    offsets = dict(zip(E3_ARMS, [.3, .1, -.1, -.3]))
    for predictor, spec in E3_ARMS.items():
        for group, y in zip(order, ypos):
            row = metrics.loc[(group, predictor, "mean_forecast")]
            mfc = spec["mfc"] or spec["color"]
            ax.errorbar([100 * row.value], [y + offsets[predictor]],
                        xerr=[[100 * (row.value - row.ci_low)], [100 * (row.ci_high - row.value)]],
                        color=spec["color"], marker=spec["marker"], mfc=mfc, ms=3.2, ls="none",
                        elinewidth=style.ELW, capsize=1.2, capthick=style.ELW, zorder=3,
                        label=spec["label"] if group == order[0] else None)
    ax.set_xlabel("Mean forecast − observed goal rate (percentage points)")
    style.panel_label(ax, "b", x=-2)

    labels = []
    for group in order:
        c = metrics.loc[(group, "B_cal", "log_loss")]
        labels.append(f"{E3_GROUPS[group]}\n{fmt_int(c.shots)} shots, {fmt_int(c.goals)} goals")
    forest_rows(axes[0], ypos, labels, -1)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        style.light_grid(ax, "x")
    for ax in axes:
        ax.axhline(1.7, color=style.GREY, lw=.5)
    axes[0].set_ylim(.5, 5.85)
    handles_a, labels_a = axes[0].get_legend_handles_labels()
    handles_b, labels_b = axes[1].get_legend_handles_labels()
    fig.legend(handles_a, labels_a, loc="outside upper left", ncols=2, handlelength=1)
    fig.legend(handles_b, labels_b, loc="outside upper right", ncols=2,
               handlelength=1, columnspacing=.8)
    return fig


ERROR_FACTORS = {  # factor -> (heading, level order)
    "body_part": ("Body part", ["foot", "head", "other"]),
    "play_pattern": ("Play pattern", ["regular", "counter", "throw_in", "free_kick", "corner", "other"]),
    "pressure": ("Pressure", ["not under pressure", "under pressure"]),
    "distance_band": ("Distance (units)", ["<6", "6-12", "12-18", "18-24", "24+"]),
}
LEVEL_LABELS = {"foot": "Foot", "head": "Head", "other": "Other", "regular": "Regular play",
                "counter": "Counter", "throw_in": "From throw-in", "free_kick": "From free kick",
                "corner": "From corner", "not under pressure": "Not under pressure",
                "under pressure": "Under pressure"}


@figure("fig_error_analysis")
def fig_error_analysis():
    excess = read("error_analysis/excess_by_group.csv").set_index(["factor", "level", "predictor"])
    headers = read("error_analysis/headers.csv")
    fig = plt.figure(figsize=(style.DOUBLE, 3.3), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.55, 1], wspace=.03)

    # (a) Excess goals (forecast total − goals) by subgroup, both predictors.
    ax = left.subplots()
    y, ticks, labels, headings = 0.0, [], [], []
    for factor, (heading, levels) in ERROR_FACTORS.items():
        headings.append((y, heading))
        y -= 1.05
        for level in levels:
            for predictor, dy in (("calibrated", .17), ("provider", -.17)):
                row = excess.loc[(factor, level, predictor)]
                ax.errorbar([row.excess_goals], [y + dy],
                            xerr=[[row.excess_goals - row.excess_goals_low], [row.excess_goals_high - row.excess_goals]],
                            ls="none", elinewidth=style.ELW, capsize=1.2, capthick=style.ELW, zorder=3,
                            **stage_kwargs(predictor, ms=3.0))
            n = int(excess.loc[(factor, level, "calibrated")].shots)
            ticks.append(y)
            labels.append(f"{LEVEL_LABELS.get(level, level)} ({fmt_int(n)})")
            y -= 1
        y -= .2
    ax.axvline(0, **style.REF)
    ax.set_yticks(ticks, labels)
    for y_head, heading in headings:
        ax.annotate(heading, (0, y_head), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", fontweight="bold")
    ax.set_ylim(y + .4, .6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    style.light_grid(ax, "x")
    ax.set_xlabel("Excess goals on held-out shots (forecast total − goals)")
    ax.legend(handles=[stage_handle("calibrated"), stage_handle("provider")], loc="lower right")
    style.panel_label(ax, "a", x=-2)

    # (b) Excess per shot by body part, development vs held-out (same geometry family).
    ax = right.subplots()
    samples = [("development", "Development\n(561 matches)"), ("held-out", "Held-out Euros\n(164 matches)")]
    width = .36
    for k, (body, color, hatch) in enumerate((("foot/other", style.OI["sky"], None),
                                              ("head", style.OI["vermillion"], "////"))):
        values = []
        for sample, _ in samples:
            row = headers[(headers["sample"] == sample) & (headers.body_part == body)].iloc[0]
            values.append(100 * (row.mean_forecast - row.goal_rate))
        x = np.arange(len(samples)) + (k - .5) * width
        bars = ax.bar(x, values, width, color=color, edgecolor="black", lw=.5, hatch=hatch,
                      label="Headers" if body == "head" else "Footed and other")
        for bar, v in zip(bars, values):
            ax.annotate(f"{v:+.1f}".replace("-", "−"), (bar.get_x() + bar.get_width() / 2, v),
                        xytext=(0, 2 if v >= 0 else -2), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(len(samples)), [s[1] for s in samples])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Mean forecast − goal rate (pts)")
    ax.set_ylim(-3.5, 13)
    style.light_grid(ax, "y")
    ax.legend(loc="lower right")
    style.panel_label(ax, "b")
    return fig


# ---------------------------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="Figures to build (default: all)")
    parser.add_argument("--list", action="store_true", help="List registered figures and exit")
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(FIGURES))
        return
    unknown = set(args.names) - set(FIGURES)
    if unknown:
        parser.error(f"Unknown figure(s): {', '.join(sorted(unknown))}. Known: {', '.join(FIGURES)}")
    style.apply()
    for name in args.names or FIGURES:
        fig = FIGURES[name]()
        for path in style.save(fig, name, args.out_dir):
            print(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


if __name__ == "__main__":
    sys.exit(main())
