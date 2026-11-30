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
          "JAX solver": C["blue"], "Explorer solver": C["orange"],
          "Reference": "#52514e"}
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
# Berk-Breizman regimes (classifier labels): colour follows the regime
REGIME = {"damped": C["blue"], "steady": C["aqua"], "periodic": C["yellow"], "chaotic": C["magenta"],
          "runaway": C["red"]}
# Colour map for signed fields (perturbations): symmetric limits, white at zero
CMAP_DIVERGING = "RdBu_r"
# Colour map for magnitudes (spectrograms): white at zero
CMAP_SEQUENTIAL = "Greys"
# Named sizes for multi-panel diagnostics (apply() leaves the global defaults unchanged)
LEGEND_SMALL = 8          # legend font size in crowded panels
PANEL_TITLE = 10          # font size of panel labels "(a) ..."
REF_LW = 1.0              # reference, theory and threshold lines
DENSE_LW = 0.6            # long, rapidly oscillating time series


def image_panel(ax):
    """An axis showing an image (pcolormesh/imshow): no grid over the data."""
    ax.grid(False)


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
