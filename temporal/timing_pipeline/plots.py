"""Plot style for the temporal pipeline's figures."""
from types import ModuleType

import matplotlib.pyplot as plt


#========================================#
# CONFIG
#========================================#

#----------# COLOURS #----------#

TRACE = "#2563a8"       # main data colour
ACCENT = "#d9480f"      # highlight, e.g. the reference camera
MUTED = "#6b7280"       # labels and annotations
INK = "#111827"         # titles
GRID = "#e5e7eb"        # grid lines and axis edges


#----------# MATPLOTLIB SETTINGS #----------#

RC_PARAMS = {
    # Background
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",

    # Text (sizes in pt); titles left-aligned
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.labelsize": 10, "axes.labelcolor": MUTED,

    # Axes: no top or right spines, no tick marks
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,

    # Grid: vertical lines only, since x is time in our figures
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.7,

    # Lines (pt) and legend
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "legend.frameon": False,

    # Saving
    "savefig.dpi": 200, "savefig.bbox": "tight",
}






#========================================#
# STYLE
#========================================#

def style() -> ModuleType:
    """Apply the temporal figure style and return pyplot."""
    plt.rcParams.update(RC_PARAMS)
    return plt
