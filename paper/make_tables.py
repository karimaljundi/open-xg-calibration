"""Write the paper's LaTeX tables from the saved experiment outputs.

Reads only CSV files under output/ and writes booktabs `tabular` fragments (no float wrapper)
to paper/tables/. Requires \\usepackage{booktabs} in the paper preamble.

    python paper/make_tables.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
TABLE_DIR = Path(__file__).resolve().parent / "tables"

HELDOUT_GROUPS = {
    "UEFA Euro 2020": "Men's Euro 2020",
    "UEFA Euro 2024": "Men's Euro 2024",
    "UEFA Women's Euro 2022": "Women's Euro 2022",
    "UEFA Women's Euro 2025": "Women's Euro 2025",
    "All held-out matches": "All held-out",
}
PREDICTORS = {"raw": "Geometry, raw", "calibrated": "Geometry + Platt", "provider": "StatsBomb xG"}
MIXES = {"la_liga": "La Liga only", "top5": "Top five leagues", "broad": "All fitting competitions"}

TABLES = {}


def table(name):
    def register(func):
        TABLES[name] = func
        return func
    return register


def read(relative):
    return pd.read_csv(OUTPUT / relative)


def num(value, places):
    """Fixed-point number with a LaTeX minus sign; never prints a negative zero."""
    text = f"{value:.{places}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "$-$")


def pct(value, places):
    return num(100 * value, places)


def count(n):
    return f"{int(n):,}"


def ci(value, low, high, places, scale=1):
    return f"{num(scale * value, places)} [{num(scale * low, places)}, {num(scale * high, places)}]"


def tabular(spec, header, rows):
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *header, "\\midrule"]
    for row in rows:
        lines.append(row if row in (r"\addlinespace", r"\midrule") else row + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


@table("tab_training_size")
def tab_training_size():
    summary = read("training_size/summary.csv").set_index(["stage", "fit_matches", "metric"])["mean"]
    budgets = sorted(summary.index.get_level_values("fit_matches").unique())
    header = [
        r" & \multicolumn{2}{c}{ECE (\%)} & \multicolumn{2}{c}{Log loss} & \multicolumn{2}{c}{Brier score} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Fitting matches & Raw & Recal. & Raw & Recal. & Raw & Recal. \\",
    ]
    rows = []
    for b in budgets:
        cells = [count(b)]
        for metric, fmt in (("ece", lambda v: pct(v, 3)), ("log_loss", lambda v: num(v, 6)),
                            ("brier", lambda v: num(v, 6))):
            cells += [fmt(summary["raw", b, metric]), fmt(summary["calibrated", b, metric])]
        rows.append(" & ".join(cells))
    return tabular("rrrrrrr", header, rows)


@table("tab_competition_mix")
def tab_competition_mix():
    summary = read("competition_mix/summary.csv").set_index(["mix", "stage", "fit_matches", "metric"])["mean"]
    results = read("competition_mix/results.csv")
    order = read("competition_mix/fitting_match_order.csv")
    competitions = results.groupby("mix").fit_competitions.max()
    pool = order[order.mix == "broad"].competition_id.nunique()
    labels = {
        "la_liga": f"{MIXES['la_liga']} ({competitions['la_liga']} competition)",
        "top5": f"{MIXES['top5']} ({competitions['top5']})",
        "broad": f"{MIXES['broad']} ({pool} in pool)",
    }
    header = [r"Mix & Fitting matches & Raw ECE (\%) & Recal.\ ECE (\%) & Raw intercept & Raw slope & Raw log loss \\"]
    rows = []
    for i, mix in enumerate(MIXES):
        if i:
            rows.append(r"\addlinespace")
        budgets = sorted(summary.loc[mix].index.get_level_values("fit_matches").unique())
        for j, b in enumerate(budgets):
            rows.append(" & ".join([
                labels[mix] if j == 0 else "", count(b),
                pct(summary[mix, "raw", b, "ece"], 3), pct(summary[mix, "calibrated", b, "ece"], 3),
                num(summary[mix, "raw", b, "intercept"], 3), num(summary[mix, "raw", b, "slope"], 3),
                num(summary[mix, "raw", b, "log_loss"], 6)]))
    return tabular("lrrrrrr", header, rows)


@table("tab_heldout")
def tab_heldout():
    metrics = read("heldout/metrics.csv").set_index(["group", "predictor", "metric"]).sort_index()
    if metrics.unstable.any():
        raise ValueError("Unstable metrics present: add a marker to the table before using it")
    header = [r"Predictor & ECE (\%) & Intercept & Slope & Log loss & Brier \\"]
    rows = []
    for i, (group, label) in enumerate(HELDOUT_GROUPS.items()):
        c = metrics.loc[group].iloc[0]
        title = f"{label} ({count(c.matches)} matches, {count(c.shots)} shots, {count(c.goals)} goals)"
        if i:
            rows.append(r"\midrule" if group == "All held-out matches" else r"\addlinespace")
        rows.append(r"\multicolumn{6}{l}{\textit{" + title + "}}")
        for predictor, name in PREDICTORS.items():
            m = metrics.loc[(group, predictor)]
            rows.append(" & ".join([
                name,
                ci(m.loc["ece", "value"], m.loc["ece", "ci_low"], m.loc["ece", "ci_high"], 2, scale=100),
                ci(m.loc["intercept", "value"], m.loc["intercept", "ci_low"], m.loc["intercept", "ci_high"], 2),
                ci(m.loc["slope", "value"], m.loc["slope", "ci_low"], m.loc["slope", "ci_high"], 2),
                num(m.loc["log_loss", "value"], 3), num(m.loc["brier", "value"], 4)]))
    return tabular("lrrrrr", header, rows)


E3_ARMS = {"G_cal": "G: distance, angle", "A_cal": "A: + event context",
           "B_cal": "B: + 360 features", "provider": "StatsBomb xG"}
E3_CONTRASTS = {"B_cal - A_cal": "B $-$ A", "A_cal - G_cal": "A $-$ G", "B_cal - provider": "B $-$ StatsBomb"}
E3_POOLED = "All covered held-out matches"


@table("tab_e3")
def tab_e3():
    metrics = read("e3/metrics.csv").set_index(["group", "predictor", "metric"]).sort_index()
    contrasts = read("e3/contrasts.csv").set_index(["group", "comparison", "metric"]).sort_index()
    if metrics.unstable.any():
        raise ValueError("Unstable metrics present: add a marker to the table before using it")
    header = [r"& Log loss & Brier & ECE (\%) & Intercept & Slope & Forecast $-$ observed (pts) \\"]
    rows = [r"\multicolumn{7}{l}{\textit{Arms after Platt recalibration, pooled covered held-out shots}}"]
    for predictor, name in E3_ARMS.items():
        m = metrics.loc[(E3_POOLED, predictor)]
        rows.append(" & ".join([
            name, num(m.loc["log_loss", "value"], 4), num(m.loc["brier", "value"], 4),
            pct(m.loc["ece", "value"], 2),
            ci(m.loc["intercept", "value"], m.loc["intercept", "ci_low"], m.loc["intercept", "ci_high"], 2),
            ci(m.loc["slope", "value"], m.loc["slope", "ci_low"], m.loc["slope", "ci_high"], 2),
            ci(m.loc["mean_forecast", "value"], m.loc["mean_forecast", "ci_low"],
               m.loc["mean_forecast", "ci_high"], 2, scale=100)]))
    rows += [r"\midrule", r"\multicolumn{7}{l}{\textit{Paired differences (95\% match-bootstrap intervals)}}"]
    for comparison, name in E3_CONTRASTS.items():
        c = contrasts.loc[(E3_POOLED, comparison)]
        cell = lambda metric, places, scale=1: ci(c.loc[metric, "difference"], c.loc[metric, "ci_low"],
                                                   c.loc[metric, "ci_high"], places, scale)
        rows.append(" & ".join([name, cell("log_loss", 4), cell("brier", 4), cell("ece", 2, 100),
                                cell("intercept", 2), cell("slope", 2), cell("mean_forecast", 2, 100)]))
    return tabular("lrrrrrr", header, rows)


@table("tab_error_analysis")
def tab_error_analysis():
    headers = read("error_analysis/headers.csv")
    header = [r"Sample & Body part & Shots & Share (\%) & Goal rate (\%) & Mean distance & Excess goals \\"]
    names = {"train": "Training pool", "development": "Development", "held-out": "Held-out Euros"}
    rows = []
    for i, (sample, label) in enumerate(names.items()):
        if i:
            rows.append(r"\addlinespace")
        for j, row in enumerate(headers[headers["sample"] == sample].itertuples()):
            excess = "--" if pd.isna(row.excess_goals) else ("$+$" if row.excess_goals > 0 else "") + num(row.excess_goals, 1)
            rows.append(" & ".join([label if j == 0 else "", "Head" if row.body_part == "head" else "Foot / other",
                                    count(row.shots), pct(row.share, 1), pct(row.goal_rate, 2),
                                    num(row.mean_distance, 1), excess]))
    return tabular("llrrrrr", header, rows)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, func in TABLES.items():
        path = TABLE_DIR / f"{name}.tex"
        path.write_text(func(), encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
