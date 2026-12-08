"""Plot style for the temporal pipeline's figures."""
from types import ModuleType

import matplotlib.pyplot as plt


#========================================#
# CONFIG
#========================================#

#----------# COLOURS #----------#

# NOTE: the series colours are the categorical slots of the dataviz skill's reference palette (checked for
# colour-vision deficiency), used in this order
TRACE = "#257de0"       # main data colour (blue)
ACCENT = "#f47230"      # highlight, e.g. the reference camera or the truth (orange)
MUTED = "#666666"       # secondary marks and labels
INK = "#191919"         # titles and text
PANEL = "#f0f0f0"       # plot background: every plot is its own gray box
GRID = "white"          # grid lines, drawn on the gray box
CAMERA_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CAMERA_DASHES = ("solid", (0, (4, 2)))  # once the colours run out, the next cameras repeat them dashed


#----------# MATPLOTLIB SETTINGS #----------#

RC_PARAMS = {
    # Background: white figure, gray plot boxes, no box edges
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": PANEL,
    "axes.spines.left": False, "axes.spines.right": False, "axes.spines.top": False, "axes.spines.bottom": False,

    # Layout: constrained, with padding (in) so neighbouring boxes never touch
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.w_pad": 0.08, "figure.constrained_layout.h_pad": 0.08,

    # Text (sizes in pt): a bold figure title, plain left-aligned panel titles
    "font.size": 10, "figure.titlesize": 13, "figure.titleweight": "bold",
    "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.labelsize": 10, "axes.labelcolor": MUTED, "text.color": INK,

    # Ticks: labels only
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,

    # Grid: white lines under the data
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1.0,

    # Lines (pt) and legend
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 9,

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


def camera_style(index: int) -> dict:
    """Colour and line style of the index-th camera series: the palette in order, then again dashed."""
    color = CAMERA_COLORS[index % len(CAMERA_COLORS)]
    linestyle = CAMERA_DASHES[(index // len(CAMERA_COLORS)) % len(CAMERA_DASHES)]
    return dict(color=color, linestyle=linestyle)
