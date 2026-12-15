"""Plot development calibration by competition mix and fitting-match count."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, StrMethodFormatter
from matplotlib.transforms import ScaledTranslation


METRICS = [
    ("ece", "Calibration error (%)", 100),
    ("intercept", "Calibration intercept", 1),
    ("slope", "Calibration slope", 1),
    ("log_loss", "Log loss", 1),
    ("brier", "Brier score", 1),
]
# Okabe-Ito hues (colour-blind safe), each paired with its own marker.
MIXES = {
    "la_liga": ("La Liga only", "#0072b2", "o"),
    "top5": ("Top five leagues", "#d55e00", "s"),
    "broad": ("All fitting competitions", "#009e73", "^"),
}
STAGES = {"raw": "Before recalibration", "calibrated": "After recalibration"}
RELIABILITY_BUDGET = 561
BINS = 15


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#293b48",
        "xtick.color": "#455362", "ytick.color": "#455362", "svg.fonttype": "none",
    })


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e0e3", lw=.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#afbac1")
    ax.tick_params(length=0, pad=5, labelsize=9)


def heading(fig, title, subtitle, handles, y=.975):
    inch = 1 / fig.get_figheight()  # keep title, subtitle and legend spacing fixed in inches
    fig.suptitle(title, x=.045, y=y, ha="left", color="#172f40", fontsize=22, fontweight="bold")
    fig.text(.045, y - .45 * inch, subtitle, color="#455362", fontsize=11)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.04, y - .62 * inch),
               ncols=len(handles), frameon=False, handlelength=2, fontsize=10)


def load(input_dir):
    results = pd.read_csv(input_dir / "results.csv")
    summary = pd.read_csv(input_dir / "summary.csv")
    reliability = pd.read_csv(input_dir / "reliability.csv")
    keys = ["mix", "seed", "fit_matches", "stage"]
    if results.empty or results.duplicated(keys).any():
        raise ValueError("Expected one result per mix, seed, budget and stage")
    if set(results.mix) - set(MIXES) or set(results.stage) - set(STAGES):
        raise ValueError("Unknown mix or stage in results")
    seeds = sorted(results.seed.unique())
    cells = results[["mix", "fit_matches"]].drop_duplicates()
    expected = cells.merge(pd.DataFrame({"seed": seeds}), how="cross").merge(
        pd.DataFrame({"stage": list(STAGES)}), how="cross")
    if len(results) != len(expected) or set(results.mix) != set(MIXES):
        raise ValueError("Every mix needs both stages for every seed at each of its budgets")

    summary_keys = ["mix", "stage", "fit_matches", "metric"]
    wanted = expected[summary_keys[:3]].drop_duplicates().merge(
        pd.DataFrame({"metric": [m for m, _, _ in METRICS]}), how="cross")
    if (summary.duplicated(summary_keys).any() or len(summary) != len(wanted)
            or len(summary.merge(wanted, on=summary_keys)) != len(wanted)):
        raise ValueError("Expected one summary row per mix, stage, budget and metric")

    reliability = reliability[reliability.fit_matches == RELIABILITY_BUDGET]
    wanted = expected[expected.fit_matches == RELIABILITY_BUDGET].merge(
        pd.DataFrame({"bin": range(BINS)}), how="cross")
    if (reliability.duplicated(keys + ["bin"]).any() or len(reliability) != len(wanted)
            or len(reliability.merge(wanted, on=keys + ["bin"])) != len(wanted)
            or set(wanted.mix) != set(MIXES)):
        raise ValueError(f"Expected {BINS} reliability bins per mix, seed and stage "
                         f"at {RELIABILITY_BUDGET} fitting matches")
    return results, summary.set_index(summary_keys), reliability, seeds


def mix_handles(results):
    competitions = results.groupby("mix").fit_competitions.max()
    return [Line2D([], [], color=color, marker=marker, lw=1.8, ms=5,
                   label=f"{label} ({competitions[mix]})")
            for mix, (label, color, marker) in MIXES.items()]


def plot_curves(results, summary, seeds, output):
    budgets = sorted(results.fit_matches.unique())
    fig, panels = plt.subplots(len(METRICS), 2, figsize=(11, 11.5), sharex=True, sharey="row")
    fig.subplots_adjust(left=.12, right=.975, top=.827, bottom=.103, hspace=.36, wspace=.12)
    heading(fig, "Does competition diversity affect xG calibration?",
            "Distance-and-angle model fitted on matches from narrow or broad competition mixes, "
            "scored on the same development matches.", mix_handles(results))
    for ax, stage in zip(panels[0], STAGES):
        ax.set_title(STAGES[stage], loc="left", fontsize=12, fontweight="bold", color="#172f40", pad=8)

    for (metric, label, scale), row in zip(METRICS, panels):
        for ax, stage in zip(row, STAGES):
            for index, (mix, (_, color, marker)) in enumerate(MIXES.items()):
                counts = sorted(results.fit_matches[results.mix == mix].unique())
                cell = summary.loc[[(mix, stage, n, metric) for n in counts]] * scale
                # Offset the mixes by a few display points so their intervals do not overlap.
                offset = (index - (len(MIXES) - 1) / 2) * 9 / 72
                transform = ax.transData + ScaledTranslation(offset, 0, fig.dpi_scale_trans)
                ax.vlines(counts, cell.seed_min, cell.seed_max, color=color, lw=6, alpha=.22,
                          transform=transform)
                ax.errorbar(counts, cell["mean"], yerr=[cell["mean"] - cell.match_ci_low,
                                                        cell.match_ci_high - cell["mean"]],
                            color=color, marker=marker, ms=4.5, lw=1.6, elinewidth=1.1,
                            capsize=2.5, transform=transform)
                # Offset artists do not update data limits, so register their extent directly.
                extent = cell[["seed_min", "seed_max", "match_ci_low", "match_ci_high"]]
                ax.update_datalim([*zip(counts, extent.min(axis=1)), *zip(counts, extent.max(axis=1))])
            ax.autoscale_view()
            tidy(ax)
            ax.set_xscale("log")
            ax.margins(y=.12)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            if metric in ("intercept", "slope"):
                ax.axhline(0 if metric == "intercept" else 1, color="#677783", ls=":", lw=1, zorder=1)
        row[0].set_ylabel(label)
        if metric == "ece":
            row[0].set_ylim(bottom=0)

    for ax in panels[-1]:
        ax.set_xlim(budgets[0] / 1.35, budgets[-1] * 1.35)
        ax.xaxis.set_major_locator(FixedLocator(budgets))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{n:,}" for n in budgets])
    fig.align_ylabels(panels[:, 0])
    fig.supxlabel("Fitting matches (log scale)", x=.548, y=.055, color="#293b48", fontsize=10)
    fig.text(.12, .019, f"Points: mean of {len(seeds)} sampling seeds with 95% development-match "
             "bootstrap intervals. Pale bars: seed range (min to max).\nLegend counts are fitting "
             "competitions. Dotted lines mark ideal intercept (0) and slope (1).",
             color="#455362", fontsize=9, linespacing=1.4)
    save(fig, output)


def plot_reliability(results, reliability, seeds, output):
    fig, panels = plt.subplots(1, 2, figsize=(11, 6.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.975, top=.74, bottom=.17, wspace=.1)
    heading(fig, f"Reliability at {RELIABILITY_BUDGET} fitting matches",
            f"Development shots in {BINS} equal-count bins, averaged over {len(seeds)} sampling seeds.",
            mix_handles(results), y=.965)
    grouped = reliability.groupby(["stage", "mix", "bin"])
    means = grouped[["mean_predicted", "observed_rate"]].mean()
    spread = grouped.observed_rate.agg(["min", "max"])
    values = pd.concat([means.mean_predicted, means.observed_rate, spread["min"]])
    # Log axes keep the many low-xG bins apart; the floor guards against an empty bin.
    low = max(values[values > 0].min() / 1.5, 1e-3)
    high = min(values.max() * 1.3, 1)
    for ax, stage in zip(panels, STAGES):
        ax.plot([low, high], [low, high], color="#677783", ls=":", lw=1, zorder=1)
        for index, (mix, (_, color, marker)) in enumerate(MIXES.items()):
            m, s = means.loc[(stage, mix)], spread.loc[(stage, mix)].clip(lower=low)
            offset = (index - (len(MIXES) - 1) / 2) * 3 / 72
            transform = ax.transData + ScaledTranslation(offset, 0, fig.dpi_scale_trans)
            ax.vlines(m.mean_predicted, s["min"], s["max"], color=color, lw=1, alpha=.45,
                      transform=transform)
            ax.plot(m.mean_predicted, m.observed_rate.clip(lower=low), color=color, marker=marker,
                    ms=4.5, lw=1.3, transform=transform)
        ax.set_title(STAGES[stage], loc="left", fontsize=12, fontweight="bold", color="#172f40", pad=8)
        ax.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high), aspect="equal")
        tidy(ax)
        ax.grid(axis="x", color="#d9e0e3", lw=.65)
        ticks = [t for t in (.002, .005, .01, .02, .05, .1, .2, .5, 1) if low <= t <= high]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlabel("Mean predicted xG in bin (log scale)")
    panels[0].set_ylabel("Observed goal rate (log scale)")
    fig.text(.09, .03, "Dotted line marks perfect calibration. Vertical lines show the range of "
             "observed rates across seeds.", color="#455362", fontsize=9)
    save(fig, output)


def save(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("output/competition_mix"))
    parser.add_argument("--curves", type=Path, help="Metric-curve figure (.svg, .pdf or .png)")
    parser.add_argument("--reliability", type=Path, help="Reliability figure (.svg, .pdf or .png)")
    args = parser.parse_args()
    results, summary, reliability, seeds = load(args.input_dir)
    style()
    plot_curves(results, summary, seeds, args.curves or args.input_dir / "competition_mix.svg")
    plot_reliability(results, reliability, seeds,
                     args.reliability or args.input_dir / f"reliability_{RELIABILITY_BUDGET}.svg")
