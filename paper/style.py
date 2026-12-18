"""Shared matplotlib style for the paper figures (two-column layout, 8 pt text).

Colours are Okabe-Ito. Every series also has its own marker and line style so the
figures stay readable in greyscale and for colour-blind readers.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
from matplotlib.transforms import ScaledTranslation

# Widths for a two-column paper, in inches.
SINGLE = 3.4
DOUBLE = 7.0

FONT_SIZE = 8
LABEL_SIZE = 9  # panel labels

# Okabe-Ito palette.
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
GREY = "#6b6b6b"
LIGHT_GREY = "#d9d9d9"

# Predictor / recalibration stage. Same mapping in every figure.
# Raw = open circle, dashed; Platt = filled square, solid; provider = filled triangle, dash-dot.
STAGES = {
    "raw": dict(label="Geometry, raw", color=OI["vermillion"], marker="o", ls=(0, (3.5, 1.5)), mfc="white"),
    "calibrated": dict(label="Geometry + Platt", color=OI["blue"], marker="s", ls="-", mfc=None),
    "provider": dict(label="StatsBomb xG", color=OI["green"], marker="^", ls=(0, (5, 1.5, 1, 1.5)), mfc=None),
}

# Competition mixes (Question 2). Distinct hues from the stage colours.
MIXES = {
    "la_liga": dict(label="La Liga only", color=OI["purple"], marker="D", ms_scale=.85),
    "top5": dict(label="Top five leagues", color=OI["orange"], marker="v", ms_scale=1.0),
    "broad": dict(label="All fitting competitions", color=OI["black"], marker="o", ms_scale=.9),
}

LW = .9       # data lines
MS = 3.6      # marker size (points)
ELW = .7      # error-bar line width
REF = dict(color=GREY, ls=":", lw=.7, zorder=1)  # reference lines (ideal values, diagonal)


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "axes.linewidth": .6,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "xtick.minor.width": .4,
        "ytick.minor.width": .4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "axes.labelpad": 2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": LW,
        "lines.markersize": MS,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "legend.borderaxespad": .2,
        "legend.columnspacing": 1.2,
        "legend.handletextpad": .5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "figure.dpi": 100,
        "axes.unicode_minus": True,
        "mathtext.default": "regular",
    })


def panel_label(ax, letter, x=-4, y=2):
    """Bold '(a)' in the top-left corner just outside the axes; offsets in points."""
    offset = ScaledTranslation(x / 72, y / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, f"({letter})", transform=ax.transAxes + offset, ha="right", va="bottom",
            fontsize=LABEL_SIZE, fontweight="bold")


def offset_transform(ax, dx_points=0, dy_points=0):
    """Data transform shifted by a few points, to separate overlapping series."""
    return ax.transData + ScaledTranslation(dx_points / 72, dy_points / 72, ax.figure.dpi_scale_trans)


def log_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(StrMethodFormatter("{x:g}"))


def light_grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=LIGHT_GREY, lw=.4)


def minus(text):
    """Unicode minus for in-figure text."""
    return text.replace("-", "−")


def save(fig, name, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(path)
    plt.close(fig)
    return paths
