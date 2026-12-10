"""Shared figure style for Paper 4 (IEEE Access).

- Font: Times New Roman (the body font of the IEEE Access template); Liberation Serif, which has the same
  metrics, where Times New Roman is not installed. Math in STIX (Times-like). 10 pt text at print size.
- Only the left and bottom spines; ticks pointing inward; light horizontal grid.
- Okabe-Ito colorblind-safe palette (Okabe and Ito, 2008); every color is paired with its own marker shape.
- Vector output: PDF with embedded TrueType fonts (fonttype 42), PNG only for previews.
"""
import matplotlib
import matplotlib.pyplot as plt

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
GRAY = "#5f5f5f"
GRID = "#e3e3e3"
# Number of APs N -> (color, marker); fixed order, never cycled.
N_STYLE = {3: (OKABE_ITO["blue"], "o"), 4: (OKABE_ITO["orange"], "s"),
           5: (OKABE_ITO["green"], "^"), 6: (OKABE_ITO["purple"], "D")}


def apply():
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "axes.linewidth": 0.6, "axes.edgecolor": "#222222",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
