"""Plot style for the temporal pipeline's figures."""
import matplotlib.pyplot as plt

TRACE = "#2563a8"    # main data colour
ACCENT = "#d9480f"   # highlight, e.g. the reference camera
MUTED = "#6b7280"    # labels and annotations
INK = "#111827"      # titles
GRID = "#e5e7eb"


def style():
    """Apply the style and return pyplot."""
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 10, "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.7,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False,
        "lines.linewidth": 1.4, "lines.solid_capstyle": "round",
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })
    return plt
