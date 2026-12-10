"""Plot development metrics against fitting-match count for the training-size study."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from matplotlib.transforms import ScaledTranslation


METRICS = [
    ("ece", "Calibration error (%)", 100),
    ("intercept", "Calibration intercept", 1),
    ("slope", "Calibration slope", 1),
    ("log_loss", "Log loss", 1),
    ("brier", "Brier score", 1),
]
STYLES = {
    "raw": ("Before recalibration", "#176183", "o", "-"),
    "calibrated": ("After recalibration", "#ad4b20", "s", "--"),
}


def plot(results, output):
    with results.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    budgets = sorted({(int(row["fit_matches"]), float(row["fraction"])) for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    stages = sorted({row["stage"] for row in rows}, key=list(STYLES).index)
    indexed = {(int(row["seed"]), int(row["fit_matches"]), row["stage"]): row for row in rows}
    if not rows or len(indexed) != len(rows) or len(rows) != len(budgets) * len(seeds) * len(stages):
        raise ValueError("Expected one result per seed, budget and stage")

    counts = [count for count, _ in budgets]
    reference = seeds[0]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#293b48",
        "xtick.color": "#455362", "ytick.color": "#455362", "svg.fonttype": "none",
    })
    fig, panels = plt.subplots(len(METRICS), 2, figsize=(11, 11.5),
                              sharex=True, sharey="row")
    fig.subplots_adjust(left=.12, right=.975, top=.827, bottom=.103, hspace=.36, wspace=.12)
    fig.suptitle("How does training size affect xG calibration?",
                 x=.045, y=.975, ha="left", color="#172f40", fontsize=22, fontweight="bold")
    fig.text(.045, .936, "Distance-and-angle model evaluated on the same development matches at every training size.",
             color="#455362", fontsize=11)
    handles = [
        Line2D([], [], color=STYLES[s][1], marker=STYLES[s][2], ls=STYLES[s][3],
               lw=1.8, ms=5, label=STYLES[s][0]) for s in stages
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.04, .921),
               ncols=len(handles), frameon=False, handlelength=2, fontsize=10)
    for ax, heading, detail in [
        (panels[0, 0], "Training sample variation", f"Mean and range across {len(seeds)} sampling seeds"),
        (panels[0, 1], "Evaluation uncertainty", f"Seed {reference} with 95% match-bootstrap intervals"),
    ]:
        ax.set_title(heading, loc="left", fontsize=12, fontweight="bold", color="#172f40", pad=20)
        ax.text(0, 1.045, detail, transform=ax.transAxes, fontsize=10, color="#455362")

    for (metric, label, scale), (left, right) in zip(METRICS, panels):
        for stage in stages:
            _, color, marker, line = STYLES[stage]
            samples = [[scale * float(indexed[seed, count, stage][metric]) for seed in seeds]
                       for count in counts]
            left.fill_between(counts, [min(group) for group in samples],
                              [max(group) for group in samples], color=color, alpha=.16, lw=0)
            left.plot(counts, [mean(group) for group in samples], ls=line,
                      marker=marker, color=color, lw=1.8, ms=4.5)

            chosen = [indexed[reference, count, stage] for count in counts]
            values = [scale * float(row[metric]) for row in chosen]
            lower = [scale * float(row[metric + "_low"]) for row in chosen]
            upper = [scale * float(row[metric + "_high"]) for row in chosen]
            # Offset the two stages by a few display points so both interval caps are visible.
            offset = (stages.index(stage) - (len(stages) - 1) / 2) * 7 / 72
            transform = right.transData + ScaledTranslation(offset, 0, fig.dpi_scale_trans)
            right.plot(counts, values, ls=line, marker=marker, color=color, lw=1.6,
                       ms=4.5, transform=transform)
            right.vlines(counts, lower, upper, color=color, lw=1.15, transform=transform)
            for ends in (lower, upper):
                right.plot(counts, ends, ls="none", marker="_", ms=6, color=color,
                           transform=transform)

        left.set_ylabel(label)
        for ax in (left, right):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d9e0e3", lw=.65)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#afbac1")
            ax.tick_params(length=0, pad=5, labelsize=9)
            ax.margins(x=.06, y=.15)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            if metric in ("intercept", "slope"):
                ax.axhline(0 if metric == "intercept" else 1, color="#677783",
                           ls=":", lw=1, zorder=1)
        if metric == "ece":
            left.set_ylim(bottom=0)

    for ax in panels[-1]:
        ax.set_xticks(counts, [f"{n:,}\n{fraction:.0%}" for n, fraction in budgets])
    fig.align_ylabels(panels[:, 0])
    fig.supxlabel("Fitting matches and share of fitting pool", x=.548, y=.045,
                  color="#293b48", fontsize=10)
    fig.text(.12, .019, "Dotted lines mark ideal calibration intercept (0) and slope (1).",
             color="#455362", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Figure path (.svg, .pdf or .png)")
    args = parser.parse_args()
    plot(args.results, args.output)
