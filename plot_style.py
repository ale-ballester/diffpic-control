"""Shared matplotlib style: fixed categorical order, thin marks, recessive grid."""
import matplotlib as mpl

# Categorical slots in fixed order (validated reference palette, light mode)
C = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948",
}
SERIES = [C["blue"], C["orange"], C["aqua"], C["yellow"], C["magenta"], C["green"], C["violet"], C["red"]]
# Entity -> colour (colour follows the entity, never its rank)
ENTITY = {"MPPI": C["blue"], "LQR": C["orange"], "Uncontrolled": C["aqua"], "Energy+LQR": C["yellow"],
          "Computed torque": C["magenta"],
          "Reference": "#52514e"}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "axes.prop_cycle": mpl.cycler(color=SERIES),
        "legend.frameon": False, "font.size": 10, "axes.titlesize": 11,
        "savefig.dpi": 160, "savefig.bbox": "tight",
    })
