"""Plot held-out reliability for each Euro competition-season and all held-out matches pooled."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

from plot_competition_mix import heading, save, style, tidy


POOLED = "All held-out matches"
GROUPS = ["UEFA Euro 2020", "UEFA Euro 2024", "UEFA Women's Euro 2022", "UEFA Women's Euro 2025"]
# Okabe-Ito hues (colour-blind safe), each with its own marker; raw and calibrated curves sit
# close together, so the raw model is also dashed.
PREDICTORS = {
    "raw": ("Geometry model", "#0072b2", "o", (0, (4, 2))),
    "calibrated": ("Geometry + Platt", "#d55e00", "s", "-"),
    "provider": ("StatsBomb xG", "#009e73", "^", "-"),
}
METRICS = ["ece", "intercept", "slope"]
BINS = 15


def load(input_dir):
    reliability = pd.read_csv(input_dir / "reliability.csv")
    metrics = pd.read_csv(input_dir / "metrics.csv")
    groups = pd.DataFrame({"group": GROUPS + [POOLED]})
    predictors = pd.DataFrame({"predictor": list(PREDICTORS)})
    wanted = groups.merge(predictors, how="cross").merge(pd.DataFrame({"bin": range(BINS)}), how="cross")
    keys = ["group", "predictor", "bin"]
    if (reliability.duplicated(keys).any() or len(reliability) != len(wanted)
            or len(reliability.merge(wanted, on=keys)) != len(wanted)):
        raise ValueError(f"Expected {BINS} reliability bins per group and predictor")
    metrics = metrics[metrics.metric.isin(METRICS)]
    wanted = groups.merge(predictors, how="cross").merge(pd.DataFrame({"metric": METRICS}), how="cross")
    keys = ["group", "predictor", "metric"]
    if (metrics.duplicated(keys).any() or len(metrics) != len(wanted)
            or len(metrics.merge(wanted, on=keys)) != len(wanted)):
        raise ValueError("Expected ECE, intercept and slope for every group and predictor")
    counts = metrics.groupby("group")[["matches", "shots", "goals"]].agg(["min", "max"])
    if (counts.xs("min", axis=1, level=1) != counts.xs("max", axis=1, level=1)).any(axis=None):
        raise ValueError("Match, shot and goal counts differ within a group")
    totals = reliability.groupby("group").shots.sum() / len(PREDICTORS)
    if (totals != counts[("shots", "min")].reindex(totals.index)).any():
        raise ValueError("Reliability bins do not cover every shot in the group")
    return reliability, metrics.set_index(keys).sort_index()


def number(value):
    return f"{value:.2f}".replace("-", "−")


def annotate(ax, metrics, group, size):
    """Per-predictor ECE, intercept and slope in the empty upper-left of the panel."""
    line = size * 1.45 / 72 / (ax.get_window_extent().height / ax.figure.dpi)  # one line, axes units
    y = 1 - .03
    for predictor, (label, color, marker, ls) in PREDICTORS.items():
        rows = metrics.loc[group, predictor]

        def text(metric):
            row = rows.loc[metric]
            star = "*" if row.unstable else ""
            if metric == "ece":
                return f"{100 * row.value:.1f}%{star}"
            return f"{number(row.value)} [{number(row.ci_low)}, {number(row.ci_high)}]{star}"

        ax.plot([.03, .085], [y - .5 * line] * 2, transform=ax.transAxes, color=color, ls=ls,
                lw=1.5, clip_on=False, zorder=5)
        ax.plot([.0575], [y - .5 * line], transform=ax.transAxes, color=color, marker=marker,
                ms=4, clip_on=False, zorder=5)
        ax.text(.1, y, f"{label}  ECE {text('ece')}", transform=ax.transAxes, va="top",
                fontsize=size, color="#172f40", fontweight="bold")
        ax.text(.1, y - 1.05 * line, f"intercept {text('intercept')}\nslope {text('slope')}",
                transform=ax.transAxes, va="top", fontsize=size, color="#293b48", linespacing=1.3)
        y -= 3.5 * line


def panel(ax, reliability, metrics, group, low, floor, high, emphasise):
    ax.plot([low, high], [low, high], color="#677783", ls=":", lw=1, zorder=1)
    ax.axhline(floor, color="#afbac1", ls=(0, (2, 2)), lw=.7, zorder=1)
    for predictor, (_, color, marker, ls) in PREDICTORS.items():
        bins = reliability[(reliability.group == group) & (reliability.predictor == predictor)].sort_values("bin")
        observed = bins.observed_rate.clip(lower=floor)
        empty = bins.observed_rate <= 0
        ms = 5 if emphasise else 4
        ax.plot(bins.mean_predicted, observed, color=color, ls=ls, lw=1.5 if emphasise else 1.2, zorder=3)
        ax.plot(bins.mean_predicted[~empty], observed[~empty], ls="none", marker=marker, ms=ms,
                color=color, zorder=4)
        ax.plot(bins.mean_predicted[empty], observed[empty], ls="none", marker=marker, ms=ms,
                mfc="white", mec=color, mew=1.1, zorder=4)
    counts = metrics.loc[group].iloc[0]
    ax.set_title(f"{group}\n", loc="left", fontsize=14 if emphasise else 11, fontweight="bold",
                 color="#172f40", pad=4)
    ax.text(0, 1.012, f"{counts.matches:,} matches · {counts.shots:,} shots · {counts.goals:,} goals",
            transform=ax.transAxes, color="#455362", fontsize=10 if emphasise else 8.5, va="bottom")
    ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high), aspect="equal")
    tidy(ax)
    ax.grid(axis="x", color="#d9e0e3", lw=.65)
    ticks = [t for t in (.005, .01, .02, .05, .1, .2, .5, 1) if low <= t <= high]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(StrMethodFormatter("{x:g}"))
    if emphasise:  # the pooled panel is the headline result
        ax.set_facecolor("#f1f5f7")
    annotate(ax, metrics, group, 7.8)


def plot(reliability, metrics, output):
    fig = plt.figure(figsize=(14, 11.4))
    grid = fig.add_gridspec(2, 3, left=.06, right=.985, top=.835, bottom=.075, wspace=.2, hspace=.3)
    pooled = fig.add_subplot(grid[0, 0])
    panels = [fig.add_subplot(grid[i // 2, 1 + i % 2]) for i in range(len(GROUPS))]
    handles = [Line2D([], [], color=color, marker=marker, ls=ls, lw=1.6, ms=5, label=label)
               for label, color, marker, ls in PREDICTORS.values()]
    heading(fig, "Held-out calibration on Euro tournaments",
            f"Shots from held-out matches in {BINS} equal-count bins of predicted xG, "
            "pooled (shaded) and per competition-season.", handles, y=.97)

    positive = reliability.observed_rate[reliability.observed_rate > 0]
    floor = positive.min() / 2  # zero-goal bins are drawn here, below every observed rate
    low = floor / 1.3
    high = 1  # headroom above the curves for the metric annotations
    panel(pooled, reliability, metrics, POOLED, low, floor, high, emphasise=True)
    for ax, group in zip(panels, GROUPS):
        panel(ax, reliability, metrics, group, low, floor, high, emphasise=False)
    for ax in (pooled, *panels[2:]):
        ax.set_xlabel("Mean predicted xG in bin (log scale)")
    for ax in (pooled, panels[0], panels[2]):
        ax.set_ylabel("Observed goal rate (log scale)")

    # The slot under the pooled panel holds the reading notes.
    notes = fig.add_subplot(grid[1, 0])
    notes.axis("off")
    unstable = metrics.unstable.any()
    per_group = reliability.shots[reliability.group != POOLED]
    pooled_bins = reliability.shots[reliability.group == POOLED]
    notes.text(0, .95, "Reading the panels", fontsize=11, fontweight="bold", color="#172f40", va="top",
               transform=notes.transAxes)
    notes.text(0, .86, "\n".join([
        "Dotted diagonal: perfect calibration.",
        "",
        "Open markers on the dashed floor line are bins",
        "with no goals (observed rate 0), which a log",
        f"axis cannot show. Bins hold {per_group.min():,} to {per_group.max():,} shots",
        f"per competition-season and {pooled_bins.min():,} to {pooled_bins.max():,} pooled.",
        "",
        "ECE: shot-weighted mean absolute gap between",
        "predicted xG and observed rate over the bins.",
        "",
        "Intercept and slope: joint logistic fit of goals",
        "on logit(xG); ideal values 0 and 1. Brackets are",
        "95% match-bootstrap intervals.",
    ] + (["", "* marks a metric with unstable bootstrap draws."] if unstable else [])),
        fontsize=9.5, color="#455362", va="top", linespacing=1.45, transform=notes.transAxes)
    save(fig, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("output/heldout"))
    parser.add_argument("--output", type=Path, help="Figure path (.svg, .pdf or .png)")
    args = parser.parse_args()
    reliability, metrics = load(args.input_dir)
    style()
    plot(reliability, metrics, args.output or args.input_dir / "heldout.svg")
