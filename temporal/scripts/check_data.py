"""Check the temporal data loader and show the injected offsets.

1. Load camera parameters.
2. Probe every video and run the checks on load (fps, size, timestamps, counts).
3. Draw random offsets and decode each camera's time window.
4. Plot a per-camera motion signal on each camera's own clock, and again
   corrected by the injected offset. If the loader is right, the corrected
   traces line up.

Usage (from the repo folder):
    python temporal/scripts/check_data.py
    python temporal/scripts/check_data.py --std 0.3 --seed 1 --duration 20
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.timing_pipeline.plots import ACCENT, MUTED, TRACE, style  # noqa: E402
from temporal.timing_pipeline.step0_data.loader import (  # noqa: E402
    SEQ, check_videos, draw_offsets, frame_windows, iter_frames, load_calibration,
    is_blank, probe_video, undistort_points, video_path)

CAMS = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
        "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]
RESULTS = os.path.join(HERE, "..", "results")


def motion_energy(path, window, scale=0.25):
    """Mean absolute difference between consecutive frames (on a small copy).

    A rough "how much is moving" signal. It is similar for every camera
    watching the same scene, so it shows timing shifts by eye.
    Differences that touch a blank filler frame are NaN (a gap in the plot).
    Returns (times, energy, number of blank frames).
    """
    times, energy, prev, n_blank = [], [], None, 0
    frames = tqdm(iter_frames(path, **window), total=window["n"], desc=os.path.basename(path),
                  unit=" frames", leave=False)
    for _, t, gray in frames:
        blank = is_blank(gray)
        n_blank += blank
        small = None if blank else cv2.resize(gray, None, fx=scale, fy=scale,
                                              interpolation=cv2.INTER_AREA).astype(np.float32)
        times.append(t)
        energy.append(np.nan if small is None or prev is None else np.mean(np.abs(small - prev)))
        prev = small
    return np.array(times[1:]), np.array(energy[1:]), n_blank


def plot_alignment(signals, injected, out_path):
    plt = style()
    cams = list(signals)
    ref = injected["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(cams) + 1.6), sharey=True)

    # One vertical scale for every camera (gray levels), so heights compare
    # directly. The tallest peaks fill about 95% of a row.
    top = max(np.nanpercentile(signals[c][1], 99.5) for c in cams)
    per_level = 0.95 / top                    # row units per gray level

    for row, cam in enumerate(cams):
        t, e, _ = signals[cam]
        y = -row + per_level * np.minimum(e, 1.3 * top)
        s = injected["offset_s"][cam]
        color = ACCENT if cam == ref else TRACE
        for ax, x in ((axes[0], t), (axes[1], t - s)):
            ax.fill_between(x, -row, y, color=color, alpha=0.12, linewidth=0)
            ax.plot(x, y, color=color, linewidth=1.1)

    # Same-width labels (monospace) so the columns line up; the reference is marked by colour.
    labels = [f"{c}   {injected['offset_s'][c] * 1000:+5.0f} ms" for c in cams]
    axes[0].set_yticks([-r + 0.4 for r in range(len(cams))], labels, fontfamily="monospace")
    axes[0].get_yticklabels()[cams.index(ref)].set_color(ACCENT)
    axes[0].set_ylim(-len(cams) + 0.8, 1.1)
    axes[0].set_title("Each camera's own clock")
    axes[0].set_xlabel("local time  t  (s)")
    axes[1].set_title("Corrected by the injected offset")
    axes[1].set_xlabel("true time  t − s  (s)")
    for ax in axes:
        ax.spines["left"].set_visible(False)

    # Scale bar at the right of the corrected panel, on the top row.
    bar = 1.0 if top < 3 else 2.0             # gray levels
    x_bar = max((signals[c][0] - injected["offset_s"][c]).max() for c in cams) + 0.3
    axes[1].plot([x_bar, x_bar], [0, bar * per_level], color=MUTED, linewidth=2,
                 solid_capstyle="butt", clip_on=False)
    axes[1].text(x_bar + 0.15, bar * per_level / 2, f"{bar:g} gray\nlevel{'s' if bar != 1 else ''}",
                 color=MUTED, fontsize=9, va="center", ha="left", clip_on=False)

    fig.suptitle("Injected timing offsets: frame-to-frame motion per camera",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.01,
             "Height: mean |brightness change| between consecutive frames (¼-size gray image), "
             "same scale for every camera.  Gaps are blank filler frames (dropped by the recorder).\n"
             f"Orange: reference camera {ref} (s = 0).  "
             f"Convention: {injected['convention']}.  Offsets ~ N(0, {injected['std_s']} s), "
             f"|s| ≤ {injected['max_offset_s']} s, seed {injected['seed']}, "
             f"rounded to whole frames at {injected['fps']:.2f} fps.",
             color=MUTED, fontsize=9, ha="left", va="top")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default=SEQ)
    p.add_argument("--cams", nargs="+", default=CAMS, help="first camera is the reference")
    p.add_argument("--std", type=float, default=0.5, help="offset std (s)")
    p.add_argument("--seed", type=int, default=20250530)
    p.add_argument("--max-offset", type=float, default=1.0, help="largest |offset| (s)")
    p.add_argument("--start", type=float, default=None,
                   help="window start, local time (s); default = --max-offset so every camera fits")
    p.add_argument("--duration", type=float, default=10.0, help="window length (s)")
    args = p.parse_args()
    start_time = args.max_offset if args.start is None else args.start
    t0 = time.time()

    print("Cameras:")
    cams = load_calibration(args.seq, args.cams)
    for c in cams.values():
        x, y, z = c.center
        print(f"  {c.name}  pose={c.pose_source}  centre=({x:7.1f}, {y:7.1f}, {z:7.1f}) cm")

    print("\nVideos (frame counts are decoded once, then cached next to each video):")
    paths = {c: video_path(args.seq, c) for c in args.cams}
    infos = {c: probe_video(paths[c], progress=True)
             for c in tqdm(args.cams, desc="Probing videos", unit=" cam", leave=False)}
    for c, info in infos.items():
        print(f"  {c}  {info.fps:.3f} fps  {info.width}x{info.height}  "
              f"{info.n_decoded} frames ({info.n_decoded / info.fps:.1f} s)")
    n_common = check_videos(infos)
    fps = infos[args.cams[0]].fps
    print(f"  checks passed; common window = {n_common} frames ({n_common / fps:.1f} s)")

    injected = draw_offsets(args.cams, fps, args.std, args.seed, args.max_offset)
    windows = frame_windows(injected, n_common, start_time, args.duration)
    print(f"\nInjected offsets ({injected['convention']}), window "
          f"{start_time:.2f}-{start_time + args.duration:.2f} s local time:")
    for c in args.cams:
        w = windows[c]
        first = w["start"] + w["skip"]
        print(f"  {c}  s={injected['offset_s'][c] * 1000:+7.1f} ms  start={w['start']:+4d}  "
              f"file frames {first}-{first + w['n'] - 1}")

    print("\nDecoding windows for the motion signal...")
    signals = {c: motion_energy(paths[c], windows[c])
               for c in tqdm(args.cams, desc="Decoding windows", unit=" cam", leave=False)}
    blanks = {c: sig[2] for c, sig in signals.items() if sig[2]}
    print(f"  blank filler frames in the window: {blanks or 'none'}")
    out = os.path.join(RESULTS, "check_data.png")
    plot_alignment(signals, injected, out)
    print(f"  saved {os.path.normpath(out)}")

    print("\nUndistortion (points only):")
    for c in list(cams.values())[:3]:
        cx, cy = c.K[0, 2], c.K[1, 2]
        w, h = infos[c.name].width, infos[c.name].height
        pts = np.array([[cx, cy], [0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
        moved = np.linalg.norm(undistort_points(pts, c) - pts, axis=1)
        print(f"  {c.name}  principal point moves {moved[0]:.4f} px, "
              f"corners move {moved[1:].min():.1f}-{moved[1:].max():.1f} px")

    print(f"\nDone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
