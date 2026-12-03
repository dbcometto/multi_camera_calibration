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

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.timing_pipeline.plots import ACCENT, MUTED, TRACE, style  # noqa: E402
from temporal.timing_pipeline.step0_data.loader import (  # noqa: E402
    MS_PER_S, SEQ, Camera, VideoInfo, check_videos, draw_offsets, frame_windows, is_blank,
    iter_frames, load_calibration, probe_video, undistort_points, video_path)


#========================================#
# CONFIG
#========================================#

#===============# RUN #===============#

CAMS = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
        "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]   # the first is the reference (s = 0)
OFFSET_STD = 0.5            # s
SEED = 20250530
MAX_OFFSET = 1.0            # s; hard bound on |s|
WINDOW_START = None         # s of local time; None = MAX_OFFSET, so every camera fits
DURATION = 10.0             # s
MOTION_SCALE = 0.25         # image scale before frame differencing (speed, and less noise)
N_UNDISTORT_REPORT = 3      # cameras shown in the undistortion report
RESULTS_DIR = os.path.join(HERE, "..", "results")
FIGURE_NAME = "check_data.png"




#===============# PLOT LAYOUT #===============#

FIGURE_WIDTH = 13.0         # in
ROW_HEIGHT = 0.5            # in per camera
FIGURE_MARGIN = 1.6         # in of height for titles and axis labels
PEAK_PERCENTILE = 99.5      # %; sets the shared vertical scale, ignoring rare spikes
PEAK_FILL = 0.95            # fraction of a row that the peak level reaches
CLIP_FACTOR = 1.3           # values above this many peak levels are clipped
FILL_ALPHA = 0.12
TRACE_WIDTH = 1.1           # pt
LABEL_HEIGHT = 0.4          # row units above each baseline
ROW_PADDING_BELOW = 0.2     # row units below the last baseline
ROW_PADDING_ABOVE = 0.1     # row units above the first row's top
SCALE_BAR_SMALL = 1.0       # gray levels, used while the peak level is below SCALE_BAR_SWITCH
SCALE_BAR_LARGE = 2.0       # gray levels
SCALE_BAR_SWITCH = 3.0      # gray levels
SCALE_BAR_GAP = 0.3         # s right of the latest sample
SCALE_BAR_TEXT_GAP = 0.15   # s right of the scale bar
SCALE_BAR_WIDTH = 2.0       # pt
TITLE_FONT_SIZE = 14        # pt
NOTE_FONT_SIZE = 9          # pt
TEXT_LEFT = 0.01            # figure fraction; title and footnote start here
FOOTNOTE_TOP = -0.01        # figure fraction






#========================================#
# MOTION SIGNAL
#========================================#

def offset_ms(injected: dict, cam: str) -> float:
    """Injected offset of one camera, in ms."""
    return injected["offset_s"][cam] * MS_PER_S


def motion_energy(path: str, window: dict[str, int],
                  scale: float = MOTION_SCALE) -> tuple[np.ndarray, np.ndarray, int]:
    """Mean absolute difference between consecutive frames (on a small copy).

    A rough "how much is moving" signal. It is similar for every camera
    watching the same scene, so it shows timing shifts by eye.
    Differences that touch a blank filler frame are NaN (a gap in the plot).
    Returns (times, energy, number of blank frames).
    """
    times, energy, previous, n_blank = [], [], None, 0
    frames = tqdm(iter_frames(path, **window), total=window["n"], desc=os.path.basename(path),
                  unit=" frames", leave=False)
    for _, t, gray in frames:
        blank = is_blank(gray)
        n_blank += blank
        small = None if blank else cv2.resize(gray, None, fx=scale, fy=scale,
                                              interpolation=cv2.INTER_AREA).astype(np.float32)
        times.append(t)
        energy.append(np.nan if small is None or previous is None
                      else np.mean(np.abs(small - previous)))       # gray levels
        previous = small

    # The first frame has nothing to compare with
    return np.array(times[1:]), np.array(energy[1:]), n_blank






#========================================#
# FIGURE
#========================================#

def plot_alignment(signals: dict[str, tuple], injected: dict, figure_path: str) -> None:
    """Stacked motion traces on each camera's own clock (left) and corrected by s (right)."""
    plt = style()
    cams = list(signals)
    reference = injected["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, ROW_HEIGHT * len(cams) + FIGURE_MARGIN),
                             sharey=True)

    # One vertical scale for every camera (gray levels), so heights compare directly
    peak = max(np.nanpercentile(signals[cam][1], PEAK_PERCENTILE) for cam in cams)  # gray levels
    rows_per_level = PEAK_FILL / peak

    # Traces: one row per camera, baseline at -row
    for row, cam in enumerate(cams):
        times, energy, _ = signals[cam]
        heights = -row + rows_per_level * np.minimum(energy, CLIP_FACTOR * peak)
        color = ACCENT if cam == reference else TRACE
        for ax, x in ((axes[0], times), (axes[1], times - injected["offset_s"][cam])):
            ax.fill_between(x, -row, heights, color=color, alpha=FILL_ALPHA, linewidth=0)
            ax.plot(x, heights, color=color, linewidth=TRACE_WIDTH)

    # Labels: same width in monospace so the columns line up; the reference is marked by colour
    labels = [f"{cam}   {offset_ms(injected, cam):+5.0f} ms" for cam in cams]
    axes[0].set_yticks([-row + LABEL_HEIGHT for row in range(len(cams))], labels,
                       fontfamily="monospace")
    axes[0].get_yticklabels()[cams.index(reference)].set_color(ACCENT)
    axes[0].set_ylim(-(len(cams) - 1) - ROW_PADDING_BELOW, 1 + ROW_PADDING_ABOVE)
    axes[0].set_title("Each camera's own clock")
    axes[0].set_xlabel("local time  t  (s)")
    axes[1].set_title("Corrected by the injected offset")
    axes[1].set_xlabel("true time  t − s  (s)")
    for ax in axes:
        ax.spines["left"].set_visible(False)

    # Scale bar at the right of the corrected panel, on the top row
    bar_levels = SCALE_BAR_SMALL if peak < SCALE_BAR_SWITCH else SCALE_BAR_LARGE   # gray levels
    bar_x = max((signals[cam][0] - injected["offset_s"][cam]).max() for cam in cams) + SCALE_BAR_GAP
    bar_top = bar_levels * rows_per_level
    axes[1].plot([bar_x, bar_x], [0, bar_top], color=MUTED, linewidth=SCALE_BAR_WIDTH,
                 solid_capstyle="butt", clip_on=False)
    axes[1].text(bar_x + SCALE_BAR_TEXT_GAP, bar_top / 2,
                 f"{bar_levels:g} gray\nlevel{'s' if bar_levels != 1 else ''}",
                 color=MUTED, fontsize=NOTE_FONT_SIZE, va="center", ha="left", clip_on=False)

    # Title and footnote
    fig.suptitle("Injected timing offsets: frame-to-frame motion per camera",
                 x=TEXT_LEFT, ha="left", fontsize=TITLE_FONT_SIZE, fontweight="bold")
    fig.text(TEXT_LEFT, FOOTNOTE_TOP,
             f"Height: mean |brightness change| between consecutive frames (gray image at "
             f"{MOTION_SCALE:g}× size), same scale for every camera.  "
             "Gaps are blank filler frames (dropped by the recorder).\n"
             f"Orange: reference camera {reference} (s = 0).  "
             f"Convention: {injected['convention']}.  Offsets ~ N(0, {injected['std_s']} s), "
             f"|s| ≤ {injected['max_offset_s']} s, seed {injected['seed']}, "
             f"rounded to whole frames at {injected['fps']:.2f} fps.",
             color=MUTED, fontsize=NOTE_FONT_SIZE, ha="left", va="top")

    # Save
    fig.tight_layout()
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)






#========================================#
# REPORTS
#========================================#

def report_cameras(seq: str, cams: list[str]) -> dict[str, Camera]:
    """Load the calibration and print each camera's pose source and centre."""
    print("Cameras:")
    cameras = load_calibration(seq, cams)
    for camera in cameras.values():
        x, y, z = camera.center     # cm
        print(f"  {camera.name}  pose={camera.pose_source}  "
              f"centre=({x:7.1f}, {y:7.1f}, {z:7.1f}) cm")
    return cameras


def probe_videos(paths: dict[str, str]) -> dict[str, VideoInfo]:
    """Probe every video (decoded once, then cached) and print a table."""
    print("\nVideos (frame counts are decoded once, then cached next to each video):")
    infos = {cam: probe_video(path, progress=True)
             for cam, path in tqdm(paths.items(), desc="Probing videos", unit=" cam", leave=False)}
    for cam, info in infos.items():
        print(f"  {cam}  {info.fps:.3f} fps  {info.width}x{info.height}  "
              f"{info.n_decoded} frames ({info.n_decoded / info.fps:.1f} s)")
    return infos


def report_offsets(injected: dict, windows: dict[str, dict[str, int]], start_time: float,
                   duration: float) -> None:
    """Print each camera's injected offset, start frame and decoded file frames."""
    print(f"\nInjected offsets ({injected['convention']}), window "
          f"{start_time:.2f}-{start_time + duration:.2f} s local time:")
    for cam, window in windows.items():
        first = window["start"] + window["skip"]    # file frame
        print(f"  {cam}  s={offset_ms(injected, cam):+7.1f} ms  start={window['start']:+4d}  "
              f"file frames {first}-{first + window['n'] - 1}")


def report_undistortion(cameras: list[Camera], infos: dict[str, VideoInfo]) -> None:
    """Print how far undistortion moves the principal point (should be 0) and the corners."""
    print("\nUndistortion (points only):")
    for camera in cameras:
        width, height = infos[camera.name].width, infos[camera.name].height     # px
        principal_point = camera.K[:2, 2]
        corners = [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]]
        points = np.array([principal_point, *corners])
        moved = np.linalg.norm(undistort_points(points, camera) - points, axis=1)   # px
        print(f"  {camera.name}  principal point moves {moved[0]:.4f} px, "
              f"corners move {moved[1:].min():.1f}-{moved[1:].max():.1f} px")






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from CONFIG."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq", default=SEQ)
    parser.add_argument("--cams", nargs="+", default=CAMS, help="first camera is the reference")
    parser.add_argument("--std", type=float, default=OFFSET_STD, help="offset std (s)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-offset", type=float, default=MAX_OFFSET, help="largest |offset| (s)")
    parser.add_argument("--start", type=float, default=WINDOW_START,
                        help="window start, local time (s); default = --max-offset so every camera fits")
    parser.add_argument("--duration", type=float, default=DURATION, help="window length (s)")
    return parser.parse_args()


def main() -> None:
    """Run the load checks, inject offsets, and save the alignment figure."""
    args = parse_args()
    start_time = args.max_offset if args.start is None else args.start     # s
    run_start = time.time()

    # Cameras and videos
    cameras = report_cameras(args.seq, args.cams)
    paths = {cam: video_path(args.seq, cam) for cam in args.cams}
    infos = probe_videos(paths)
    n_common = check_videos(infos)
    fps = infos[args.cams[0]].fps
    print(f"  checks passed; common window = {n_common} frames ({n_common / fps:.1f} s)")

    # Offsets and the frames each camera reads
    injected = draw_offsets(args.cams, fps, args.std, args.seed, args.max_offset)
    windows = frame_windows(injected, n_common, start_time, args.duration)
    report_offsets(injected, windows, start_time, args.duration)

    # Motion signal and figure
    print("\nDecoding windows for the motion signal...")
    signals = {cam: motion_energy(paths[cam], windows[cam])
               for cam in tqdm(args.cams, desc="Decoding windows", unit=" cam", leave=False)}
    blanks = {cam: signal[2] for cam, signal in signals.items() if signal[2]}
    print(f"  blank filler frames in the window: {blanks or 'none'}")
    figure_path = os.path.join(RESULTS_DIR, FIGURE_NAME)
    plot_alignment(signals, injected, figure_path)
    print(f"  saved {os.path.normpath(figure_path)}")

    report_undistortion(list(cameras.values())[:N_UNDISTORT_REPORT], infos)
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
