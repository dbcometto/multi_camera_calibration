"""Pipeline structure figure for the slides (based on the team whiteboard).

  results/pipeline_structure.png

Left:   what the data looks like (cameras x time, matches between cameras).
Middle: the pipeline, top to bottom, with the code folder for each box.
Right:  the assumptions, and the ones we want to relax.

Usage (from the repo folder):  python3 scripts/make_pipeline_figure.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from pipeline.evaluation.plots import CRITICAL, GRID, INK, INK2, SERIES, setup  # noqa: E402

RESULTS = os.path.join(HERE, "..", "results")
BLUE, ORANGE, GREEN, YELLOW = SERIES[:4]


def box(ax, x, y, w, h, title, sub=None, code=None, color=BLUE, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=color, lw=2))
    dy = 0.13 if sub else 0
    ax.text(x, y + dy + (0.07 if code else 0), title, ha="center", va="center",
            fontsize=13, fontweight="bold", color=INK)
    if sub:
        ax.text(x, y - 0.13 + (0.07 if code else 0), sub, ha="center", va="center",
                fontsize=9.5, color=INK2)
    if code:
        ax.text(x, y - h / 2 + 0.11, code, ha="center", va="center",
                fontsize=8.5, color=color, family="monospace")


def arrow(ax, p, q, color=INK2, rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14,
                                 color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    plt = setup()
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.grid(False)

    ax.text(8, 8.65, "Pipeline structure: pose calibration from normal video",
            ha="center", fontsize=18, fontweight="bold", color=INK)

    # ---------------------------------------------------------------- left: data
    ax.text(2.5, 7.95, "1. The data", ha="center", fontsize=14, fontweight="bold", color=INK)
    ax.text(2.5, 7.6, "12 cameras, 1 picture per second", ha="center", fontsize=10, color=INK2)
    cols = [0.95, 1.65, 2.35, 4.05]
    labels = ["cam 1", "cam 2", "cam 3", "cam 12"]
    rows = [(6.9, "0 s"), (6.0, "1 s"), (5.1, "2 s"), (3.6, "53 s")]
    for x, lab in zip(cols, labels):
        ax.text(x, 7.25, lab, ha="center", fontsize=9, color=INK2)
    ax.text(3.2, 7.25, "...", ha="center", fontsize=11, color=INK2)
    for y, lab in rows:
        ax.text(0.35, y, lab, ha="center", va="center", fontsize=9, color=INK2)
        for x in cols:
            ax.add_patch(FancyBboxPatch((x - 0.17, y - 0.17), 0.34, 0.34,
                                        boxstyle="round,pad=0,rounding_size=0.05",
                                        fc="#ffffff", ec=BLUE, lw=1.5))
        for x0, x1 in zip(cols[:-1], cols[1:]):
            ls = ":" if x1 == cols[-1] else "-"
            ax.plot([x0 + 0.19, x1 - 0.19], [y, y], color=ORANGE, lw=1.6, ls=ls)
    ax.text(2.5, 4.35, ":", ha="center", fontsize=16, color=INK2)
    ax.plot([0.7, 4.3], [2.95, 2.95], color=GRID, lw=1)
    ax.plot([0.8, 1.2], [2.6, 2.6], color=ORANGE, lw=1.6)
    ax.text(1.35, 2.6, "matches between cameras\nat the same moment",
            va="center", fontsize=9.5, color=INK2)
    ax.text(2.5, 1.85, "Matches from every second\nare added together,\nso each pair gets better over time.",
            ha="center", va="center", fontsize=9.5, color=INK2)

    # -------------------------------------------------------------- middle: steps
    X, W, H = 8.0, 4.2, 0.82
    ax.text(X, 7.95, "2. The pipeline", ha="center", fontsize=14, fontweight="bold", color=INK)
    ys = [7.05, 5.95, 4.85, 3.75, 2.65]
    box(ax, X, ys[0], W, H, "Cameras  →  Features",
        "find spots that stand out (SIFT)", "step1_features/")
    box(ax, X, ys[1], W, H, "Correspondences",
        "between cameras, all pairs, pooled over time", "step2_correspondences/")
    box(ax, X, ys[2], W, H, "Check camera pairs",
        "5 point + RANSAC, three camera rule", "step3_pair_check/", color=GREEN)
    box(ax, X, ys[3], W, H, "PnP",
        "best pair + 1 real distance, then add cameras", "step4_pnp_poses/")
    box(ax, X, ys[4], W, H, "Poses",
        "where each camera is, which way it points", "step4_pnp_poses/")
    for a, b in zip(ys[:-1], ys[1:]):
        arrow(ax, (X, a - H / 2 - 0.02), (X, b + H / 2 + 0.04))

    # BA loop
    box(ax, X, 1.2, 2.6, 0.7, "Bundle adjustment", None, "step5_bundle_adjustment/", color=YELLOW)
    arrow(ax, (X + 0.6, ys[4] - H / 2 - 0.02), (X + 0.6, 1.2 + 0.39), color=YELLOW, lw=2)
    arrow(ax, (X - 0.6, 1.2 + 0.37), (X - 0.6, ys[4] - H / 2 - 0.04), color=YELLOW, lw=2)
    ax.text(X + 0.75, 1.92, "after each\nnew camera", fontsize=8.5, color=INK2, va="center")
    ax.text(X - 0.75, 1.92, "final\npolish", fontsize=8.5, color=INK2, va="center", ha="right")

    # dropped ideas (crossed out on the board)
    nx = 10.55
    ax.text(nx, 5.95 + 0.28, "Not used:", fontsize=9.5, color=INK2, fontweight="bold")
    for i, t in enumerate(["within one camera", "time window", "loop closure", "landmarks"]):
        y = 5.95 - 0.02 - i * 0.24
        txt = ax.text(nx, y, t, fontsize=9.5, color=INK2, va="center")
        bb = txt.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        ax.plot([bb.x0, bb.x1], [y, y], color=INK2, lw=0.9)
    ax.text(nx, 4.75, "added (not on board):\nremoves wrong pairs",
            fontsize=8.5, color=GREEN, va="center")

    # -------------------------------------------------------- right: assumptions
    RX = 13.9
    ax.text(RX, 7.95, "3. Assumptions", ha="center", fontsize=14, fontweight="bold", color=INK)
    box(ax, RX, 6.15, 3.7, 2.1, "", None, None, color=BLUE)
    ax.text(RX, 6.95, "Now (this pipeline)", ha="center", fontsize=13, fontweight="bold", color=INK)
    for i, t in enumerate(["stationary, rigid rig", "cameras share some view",
                           "more than 2 cameras", "lens settings known"]):
        ax.text(RX - 1.65, 6.5 - i * 0.36, "✓  " + t, fontsize=10, color=INK, va="center")
    arrow(ax, (RX, 4.98), (RX, 4.45))
    box(ax, RX, 3.35, 3.7, 1.85, "", None, None, color=ORANGE)
    ax.text(RX, 4.0, "Next: relax them", ha="center", fontsize=13, fontweight="bold", color=INK)
    for i, t in enumerate(["nonstationary rig (cameras move)", "no overlap between cameras",
                           "assume at least some overlap"]):
        ax.text(RX - 1.65, 3.55 - i * 0.36, "→  " + t, fontsize=10, color=INK, va="center")
    ax.text(RX, 2.1, "(Hraday's part)", ha="center", fontsize=9.5, color=INK2)

    # separators
    for x in (5.2, 11.95):
        ax.plot([x, x], [0.7, 8.1], color=GRID, lw=1)

    out = os.path.join(RESULTS, "pipeline_structure.png")
    fig.savefig(out)
    print("saved", out)


if __name__ == "__main__":
    main()
