"""Figures and a summary table from results/experiments/*.json (made by run_experiments.py).

Usage (from the repo folder):
    python3 scripts/make_experiment_figures.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from pipeline.evaluation.metrics import gt_in_ref_frame  # noqa: E402
from pipeline.evaluation.plots import CRITICAL, GRID, INK, INK2, SERIES, setup  # noqa: E402
from pipeline.step0_data.loader import load_cameras  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "experiments")
STEP_NAMES = dict(two_view="Steps 2-3a: pooled two view poses", pair_check="Step 3b: pair check",
                  tracks="Step 4a: tracks", pnp_and_ba="Step 4b: PnP + BA per camera",
                  final_ba="Step 5: final bundle adjustment")


FAILED_CAM = "00_14"     # the one camera that fails on 171026_pose1 (sees only the repeated dome wall)


def load(name):
    path = os.path.join(OUT, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def ok(rows):
    return [r for r in rows if "failed" not in r]



#----------# Figures #----------#

def fig_timing(plt, rows):
    """Seconds per step (mean of the timing runs), plus one time cost of features/matching."""
    rows = ok(rows)
    steps = list(STEP_NAMES)
    mean = [np.mean([r["sec"][s] for r in rows]) for s in steps]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    y = np.arange(len(steps))[::-1]
    ax.barh(y, mean, color=SERIES[0], height=0.55)
    for yi, v in zip(y, mean):
        ax.annotate(f"{v:.1f} s", (v, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [STEP_NAMES[s] for s in steps])
    ax.set_xlabel("seconds (12 cameras, 53 frames, features cached)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Time per step, total {sum(mean):.0f} s", loc="left")
    fig.savefig(os.path.join(OUT, "timing.png"))
    plt.close(fig)


def fig_runs(plt, rows, name, title):
    """Mean and max error for several runs side by side (rotation and position)."""
    labels = [r["name"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(rows) + 1.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, key, unit in [(axes[0], "rot", "degrees"), (axes[1], "pos", "cm")]:
        for yi, r in zip(y, rows):
            if "failed" in r:
                ax.annotate("failed: no pair passes the inlier gate", (0.01, yi), xytext=(4, 0), textcoords="offset points",
                            va="center", color=CRITICAL, fontsize=10)
                continue
            ax.barh(yi, r[f"{key}_max"], color="#cfcfcf", height=0.6)
            ax.barh(yi, r[f"{key}_mean"], color=SERIES[0], height=0.6)
            ax.annotate(f"{r[f'{key}_mean']:.2f} (max {r[f'{key}_max']:.2f})", (r[f"{key}_max"], yi),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
        ax.set_xlabel(f"{unit} (log scale): mean (blue), max (gray)")
        ax.grid(axis="y", visible=False)
        ax.set_xscale("log")      # one broken run is 1000x the others; log keeps the good runs readable
        top = max([r[f"{key}_max"] for r in ok(rows)] or [1])
        ax.set_xlim(0.01, top * 30)
    axes[0].set_yticks(y, [f"{lab}  ({r.get('registered', 0)}/{r.get('cams', '?')})"
                           for lab, r in zip(labels, rows)])
    axes[0].set_title("Rotation error", loc="left")
    axes[1].set_title("Camera position error", loc="left")
    fig.suptitle(title, x=0.01, y=1.06, ha="left", fontweight="bold", fontsize=14)
    fig.savefig(os.path.join(OUT, f"{name}.png"))
    plt.close(fig)


def without(row, cam):
    """Same run, errors averaged without one camera (to show a single failure is the whole gap)."""
    errs = [v for c, v in row["per_camera"].items() if c not in (cam, row["ref"])]
    out = dict(row, name=f"{row['name']}, {cam} left out", cams=row["cams"] - 1,
               registered=row["registered"] - 1)
    for key, unit in [("rot", "rot_deg"), ("pos", "pos_cm")]:
        out[f"{key}_mean"] = float(np.mean([v[unit] for v in errs]))
        out[f"{key}_max"] = float(np.max([v[unit] for v in errs]))
    return out


def fig_live(plt, rows, seq="171026_pose1"):
    """Animated top view: estimated cameras (blue) appear and settle on ground truth (rings)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    C = load_cameras(seq)
    rows = [r for r in rows if "poses" in r]
    ref = rows[-1]["ref"]
    gt = gt_in_ref_frame(C, ref)
    names = sorted(rows[-1]["poses"])
    gtc = {c: -np.array(gt[c][0]).T @ np.array(gt[c][1]) for c in names}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw=dict(width_ratios=[1.1, 1]))

    def draw(i):
        r = rows[i]
        ax.clear()
        ax.scatter([gtc[c][0] for c in names], [gtc[c][2] for c in names], s=180,
                   facecolors="none", edgecolors=INK2, lw=1.5, label="ground truth")
        est = {c: -np.array(p["R"]).T @ np.array(p["t"]) for c, p in r["poses"].items()}
        ax.scatter([v[0] for v in est.values()], [v[2] for v in est.values()], s=40,
                   color=SERIES[0], zorder=3, label="estimate")
        for c in names:
            ax.annotate(c, (gtc[c][0], gtc[c][2]), xytext=(7, 7), textcoords="offset points",
                        fontsize=8, color=INK2)
        ax.set_aspect("equal")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("z (cm)")
        ax.set_title(f"After {r['k']} s: {r['registered']}/12 cameras placed", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        ax2.clear()
        k = [q["k"] for q in rows[:i + 1]]
        ax2.plot(k, [q["pos_mean"] for q in rows[:i + 1]], "o-", color=SERIES[0], ms=5)
        for q in rows[:i + 1]:      # cameras placed so far, above each point
            ax2.annotate(f"{q['registered']}", (q["k"], q["pos_mean"]), xytext=(0, 7),
                         textcoords="offset points", ha="center", fontsize=8, color=INK2)
        ax2.set_xlim(0, rows[-1]["k"] + 2)
        ax2.set_ylim(0, max(q["pos_mean"] for q in rows) * 1.15)
        ax2.set_xlabel("seconds of video seen (1 frame per second)")
        ax2.set_ylabel("cm")
        ax2.set_title(f"Mean position error {r['pos_mean']:.2f} cm (labels: cameras placed)", loc="left", fontsize=11)
        return []

    anim = FuncAnimation(fig, draw, frames=len(rows), blit=False)
    anim.save(os.path.join(OUT, "live.gif"), writer=PillowWriter(fps=1.5))
    draw(len(rows) - 1)
    fig.savefig(os.path.join(OUT, "live_last.png"))
    plt.close(fig)



def _cone(R, t, size):
    """Camera cone corners in world coords (apex = camera centre), plotted with y up."""
    R, t = np.array(R), np.array(t)
    centre = -R.T @ t
    corners = [centre + R.T @ (size * np.array([x, y, 1.0]))
               for x, y in [(-0.6, -0.4), (0.6, -0.4), (0.6, 0.4), (-0.6, 0.4)]]
    def to_plot(v):                    # plot axes (x, z, up); Panoptic world y points down
        return np.array([v[0], v[2], -v[1]])
    return to_plot(centre), [to_plot(c) for c in corners]


def _draw_cone(ax, R, t, size, color, lw, style="-"):
    """Four edges from the centre plus the image rectangle."""
    apex, corners = _cone(R, t, size)
    for c in corners:
        ax.plot(*zip(apex, c), color=color, lw=lw, ls=style)
    loop = corners + corners[:1]
    ax.plot(*zip(*loop), color=color, lw=lw, ls=style)


def fig_live_3d(plt, rows, seq="171026_pose1"):
    """3D view: estimated camera cones (blue) appear and settle onto ground truth (gray)."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    C = load_cameras(seq)
    rows = [r for r in rows if "poses" in r]
    ref = rows[-1]["ref"]
    gt = gt_in_ref_frame(C, ref)
    names = sorted(rows[-1]["poses"])
    size = 45.0     # cm, cone depth (drawing only)
    fig = plt.figure(figsize=(8, 6.4))
    ax = fig.add_subplot(projection="3d")
    turn = np.linspace(-60, 20, len(rows))     # slow turn of the view, degrees

    def draw(i):
        r = rows[i]
        ax.clear()
        for c in names:
            _draw_cone(ax, *gt[c], size, "#b0b0b0", 1.0, "--")
        for c, p in r["poses"].items():
            _draw_cone(ax, p["R"], p["t"], size, SERIES[0], 2.0)
            apex, _ = _cone(p["R"], p["t"], size)
            ax.text(*apex, f" {c}", fontsize=7, color=INK2)
        ax.set_xlabel("x (cm)", color=INK2)
        ax.set_ylabel("z (cm)", color=INK2)
        ax.set_zlabel("up (cm)", color=INK2)
        ax.set_box_aspect((1, 1, 0.45))
        ax.view_init(elev=28, azim=turn[i])
        ax.set_title(f"After {r['k']} s of video: {r['registered']}/12 cameras placed, "
                     f"mean error {r['pos_mean']:.2f} cm\nblue = estimate, gray dashed = ground truth (hidden under blue when they match)",
                     loc="left", fontsize=11)
        return []

    anim = FuncAnimation(fig, draw, frames=len(rows), blit=False)
    anim.save(os.path.join(OUT, "live_3d.gif"), writer=PillowWriter(fps=1.2))
    draw(len(rows) - 1)
    fig.savefig(os.path.join(OUT, "live_3d_last.png"))
    plt.close(fig)



#----------# Table #----------#

def table(groups):
    """One markdown table of every run, for the README and the slides."""
    lines = ["| group | run | cameras placed | frames | rot mean / max (deg) | pos mean / max (cm) "
             "| pairs kept (wrong) | pipeline time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for group, rows in groups:
        for r in rows or []:
            if "failed" in r:
                lines.append(f"| {group} | {r['name']} | failed: {r['failed']} | | | | | |")
                continue
            lines.append(f"| {group} | {r['name']} | {r['registered']}/{r['cams']} | {r['frames']} "
                         f"| {r['rot_mean']:.3f} / {r['rot_max']:.3f} | {r['pos_mean']:.2f} / {r['pos_max']:.2f} "
                         f"| {r['kept']} ({r['wrong_kept']}) | {r['sec_total']:.0f} |")
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    plt = setup()
    names = ["timing", "sets", "datasets", "ablation", "live"]
    data = {n: load(n) for n in names}
    if data["timing"]:
        fig_timing(plt, data["timing"])
    if data["sets"]:
        rows = data["sets"]
        rows += [without(r, FAILED_CAM) for r in ok(rows) if FAILED_CAM in r["per_camera"]]
        data["sets"] = rows
        fig_runs(plt, rows, "sets", f"Same recording, other cameras (only {FAILED_CAM} fails)")
    if data["datasets"]:
        fig_runs(plt, data["datasets"], "datasets", "Other recordings")
    if data["ablation"]:
        fig_runs(plt, data["ablation"], "ablation", "Ablation: change one part at a time")
    if data["live"]:
        fig_live(plt, data["live"])
        fig_live_3d(plt, data["live"])
    table([(n, data[n]) for n in names if n != "live"])


if __name__ == "__main__":
    main()
