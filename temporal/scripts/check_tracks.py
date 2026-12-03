"""Check Step 1: KLT tracks within each camera.

1. Load cameras and videos, run the checks on load, and inject offsets (as check_data.py).
2. Track every camera over the window, one process per camera (cached in temporal/cache).
3. Print per-camera track stats.
4. Figures: tracks drawn over one frame per camera; live tracks over time with
   blank frames marked, and the track-length distribution per camera.

Usage (from the repo folder):
    python temporal/scripts/check_tracks.py
    python temporal/scripts/check_tracks.py --downscale 2 --duration 10
    python temporal/scripts/check_tracks.py --no-cache
"""
import argparse
import os
import sys
import time

import numpy as np
from matplotlib.collections import LineCollection
from tqdm import tqdm

# Make the repo folder importable when this file is run as a script
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from temporal.scripts.check_data import probe_videos, report_cameras, report_offsets  # noqa: E402
from temporal.scripts.run_config import add_run_arguments, report_to_file, window_start  # noqa: E402
from temporal.timing_pipeline.plots import ACCENT, MUTED, TRACE, style  # noqa: E402
from temporal.timing_pipeline.step0_data.loader import (  # noqa: E402
    check_videos, draw_offsets, frame_windows, iter_frames, video_path)
from temporal.timing_pipeline.step1_tracks.tracker import (  # noqa: E402
    DOWNSCALE, Tracks, TrackSettings, track_cameras)


#========================================#
# CONFIG
#========================================#

#===============# RUN #===============#

# NOTE: cameras, offsets and the window start are shared with the other scripts (run_config.py)
DURATION = None             # s; None = the whole common window
RESULTS_DIR = os.path.join(HERE, "..", "results")
OVERLAY_FIGURE_NAME = "check_tracks_overlay.png"
STATS_FIGURE_NAME = "check_tracks_stats.png"
REPORT_NAME = "check_tracks.txt"    # copy of everything printed




#===============# OVERLAY FIGURE #===============#

OVERLAY_TIME = 5.0          # s after the window start; the frame shown for each camera
TRAIL_FRAMES = 30           # frames of history drawn behind each live track
OVERLAY_COLUMNS = 4
PANEL_WIDTH = 4.0           # in per camera
OVERLAY_MARGIN = 1.0        # in of height for the title and footnote
GRAY_MAX = 255              # gray levels; fixed display range
IMAGE_ALPHA = 0.55          # faded frame, so the trails stand out
TRAIL_WIDTH = 0.6           # pt
HEAD_SIZE = 1.5             # pt^2, scatter marker area
PANEL_TITLE_FONT_SIZE = 10  # pt




#===============# STATS FIGURE #===============#

FIGURE_WIDTH = 13.0         # in
WIDTH_RATIOS = (2, 1)       # live tracks panel : length panel
ROW_HEIGHT = 0.5            # in per camera
FIGURE_MARGIN = 1.6         # in of height for titles and axis labels
PEAK_FILL = 0.95            # fraction of a row that the largest value reaches
FILL_ALPHA = 0.12
TRACE_WIDTH = 1.1           # pt
LABEL_HEIGHT = 0.4          # row units above each baseline
ROW_PADDING_BELOW = 0.2     # row units below the last baseline
ROW_PADDING_ABOVE = 0.1     # row units above the first row's top
N_LENGTH_BINS = 30          # log-spaced bins
BLANK_MARKER_SIZE = 8       # pt




#===============# TEXT #===============#

TITLE_FONT_SIZE = 14        # pt
NOTE_FONT_SIZE = 9          # pt
TEXT_LEFT = 0.01            # figure fraction; title and footnote start here
FOOTNOTE_TOP = -0.01        # figure fraction






#========================================#
# TRACK SUMMARIES
#========================================#

def track_lengths(tracks: Tracks) -> np.ndarray:
    """Observations per track."""
    return np.unique(tracks.track_id, return_counts=True)[1]


def live_counts(tracks: Tracks, window: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Live tracks at every frame of the window -> (local times (s), counts; NaN on blank frames)."""
    k = window["skip"] + np.arange(window["n"])         # local frames
    counts = np.bincount(tracks.k - window["skip"], minlength=window["n"]).astype(float)
    counts[tracks.blank_k - window["skip"]] = np.nan    # bridged: no observations, not a drop
    return k / tracks.fps, counts


def overlay_frame(tracks: Tracks, window: dict[str, int]) -> int:
    """Local frame shown in the overlay: OVERLAY_TIME into the window (at most halfway), not blank."""
    k = window["skip"] + min(int(round(OVERLAY_TIME * tracks.fps)), window["n"] // 2)
    blank = set(tracks.blank_k.tolist())
    while k in blank:
        k += 1
    return k


def trails(tracks: Tracks, k_shown: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Recent paths ((m, 2) px each) and current points ((N, 2) px) of the tracks alive at k_shown."""
    alive = np.isin(tracks.track_id, tracks.track_id[tracks.k == k_shown])
    recent = np.flatnonzero(alive & (tracks.k <= k_shown) & (tracks.k >= k_shown - TRAIL_FRAMES))

    # Rows are sorted by track, so each track's recent rows are one run
    runs = np.split(recent, np.flatnonzero(np.diff(tracks.track_id[recent])) + 1)
    return [tracks.xy[rows] for rows in runs], tracks.xy[tracks.k == k_shown]


def read_frame(path: str, window: dict[str, int], k: int) -> np.ndarray:
    """One gray frame at local frame k (decodes from the start of the file)."""
    _, _, gray = next(iter_frames(path, start=window["start"], skip=k, n=1))
    return gray






#========================================#
# FIGURES
#========================================#

def plot_overlay(frames: dict[str, np.ndarray], shown_k: dict[str, int], tracks: dict[str, Tracks],
                 figure_path: str) -> None:
    """Grid of one frame per camera with the live tracks' recent trails drawn over it."""
    plt = style()
    cams = list(tracks)
    n_rows = -(-len(cams) // OVERLAY_COLUMNS)           # ceiling division
    height, width = frames[cams[0]].shape               # px
    panel_height = PANEL_WIDTH * height / width         # in
    fig, axes = plt.subplots(n_rows, OVERLAY_COLUMNS, squeeze=False,
                             figsize=(PANEL_WIDTH * OVERLAY_COLUMNS,
                                      panel_height * n_rows + OVERLAY_MARGIN))

    # One panel per camera; imshow first, so it sets the limits in pixel coordinates
    for ax, cam in zip(axes.flat, cams):
        segments, heads = trails(tracks[cam], shown_k[cam])
        ax.imshow(frames[cam], cmap="gray", vmin=0, vmax=GRAY_MAX, alpha=IMAGE_ALPHA)
        ax.add_collection(LineCollection(segments, colors=TRACE, linewidths=TRAIL_WIDTH))
        ax.scatter(heads[:, 0], heads[:, 1], s=HEAD_SIZE, color=ACCENT, linewidths=0)
        ax.set_title(f"{cam}   {len(heads)} live   t = {shown_k[cam] / tracks[cam].fps:.2f} s",
                     fontsize=PANEL_TITLE_FONT_SIZE)
    for ax in axes.flat:
        ax.set_axis_off()

    # Title and footnote
    fig.suptitle("KLT tracks per camera", x=TEXT_LEFT, ha="left",
                 fontsize=TITLE_FONT_SIZE, fontweight="bold")
    fig.text(TEXT_LEFT, FOOTNOTE_TOP,
             f"Blue: each live track's last {TRAIL_FRAMES} frames.  Orange: its current point.  "
             "Static points show as dots; every track is kept.  t is the camera's own clock.",
             color=MUTED, fontsize=NOTE_FONT_SIZE, ha="left", va="top")
    _save(fig, plt, figure_path)


def plot_stats(tracks: dict[str, Tracks], windows: dict[str, dict[str, int]],
               settings: TrackSettings, figure_path: str) -> None:
    """Live tracks over each camera's own clock (left) and track-length distributions (right)."""
    plt = style()
    cams = list(tracks)
    fig, (time_ax, length_ax) = plt.subplots(
        1, 2, sharey=True, gridspec_kw=dict(width_ratios=WIDTH_RATIOS),
        figsize=(FIGURE_WIDTH, ROW_HEIGHT * len(cams) + FIGURE_MARGIN))

    # Shared scales: a full row is the corner cap (left) or the largest bin fraction (right)
    rows_per_track = PEAK_FILL / settings.max_corners
    bins = np.geomspace(settings.min_track_length, windows[cams[0]]["n"], N_LENGTH_BINS + 1)
    lengths = {cam: track_lengths(tracks[cam]) for cam in cams}
    fractions = {cam: np.histogram(lengths[cam], bins)[0] / max(len(lengths[cam]), 1) for cam in cams}
    rows_per_fraction = PEAK_FILL / max(fraction.max() for fraction in fractions.values())

    # One row per camera, baseline at -row
    for row, cam in enumerate(cams):
        times, counts = live_counts(tracks[cam], windows[cam])
        heights = -row + rows_per_track * counts
        time_ax.fill_between(times, -row, heights, color=TRACE, alpha=FILL_ALPHA, linewidth=0)
        time_ax.plot(times, heights, color=TRACE, linewidth=TRACE_WIDTH)
        blank_times = tracks[cam].blank_k / tracks[cam].fps     # s
        time_ax.plot(blank_times, np.full(len(blank_times), -row), linestyle="none", marker="|",
                     markersize=BLANK_MARKER_SIZE, color=ACCENT)

        histogram = -row + rows_per_fraction * fractions[cam]
        length_ax.stairs(histogram, bins, baseline=-row, fill=True, color=TRACE, alpha=FILL_ALPHA)
        length_ax.stairs(histogram, bins, baseline=-row, color=TRACE, linewidth=TRACE_WIDTH)

    # Axes
    labels = [f"{cam}  {len(lengths[cam]):5d} tracks" for cam in cams]
    time_ax.set_yticks([-row + LABEL_HEIGHT for row in range(len(cams))], labels,
                       fontfamily="monospace")
    time_ax.set_ylim(-(len(cams) - 1) - ROW_PADDING_BELOW, 1 + ROW_PADDING_ABOVE)
    time_ax.set_title("Live tracks")
    time_ax.set_xlabel("local time  t  (s)")
    length_ax.set_xscale("log")
    length_ax.set_title("Track length")
    length_ax.set_xlabel("observations per track")
    for ax in (time_ax, length_ax):
        ax.spines["left"].set_visible(False)

    # Title and footnote
    fig.suptitle("KLT tracks per camera: coverage and lifetimes", x=TEXT_LEFT, ha="left",
                 fontsize=TITLE_FONT_SIZE, fontweight="bold")
    fig.text(TEXT_LEFT, FOOTNOTE_TOP,
             f"Left: tracks alive at each frame; a full row is the cap of {settings.max_corners}.  "
             "Orange ticks: blank filler frames, bridged by the tracker (gaps in the trace).\n"
             f"Right: fraction of each camera's tracks per length bin, same scale for every camera.  "
             f"Downscale {settings.downscale}, top-up every {settings.detect_every} frames, "
             f"FB error ≤ {settings.max_fb_error} px.",
             color=MUTED, fontsize=NOTE_FONT_SIZE, ha="left", va="top")
    _save(fig, plt, figure_path)


def _save(fig, plt, figure_path: str) -> None:
    """Lay out, save and close a figure."""
    fig.tight_layout()
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)
    print(f"  saved {os.path.normpath(figure_path)}")






#========================================#
# REPORTS
#========================================#

def report_tracks(tracks: dict[str, Tracks], from_cache: dict[str, bool]) -> None:
    """Print each camera's track counts, lengths, rejections and bridged blanks."""
    print("\nTracks per camera (length in observations):")
    for cam, camera_tracks in tracks.items():
        lengths = track_lengths(camera_tracks)
        source = "cached" if from_cache[cam] else "tracked"
        print(f"  {cam}  {len(lengths):6d} tracks  {len(camera_tracks.k):8d} obs  "
              f"length median {np.median(lengths):5.0f} max {lengths.max():5d}  "
              f"rejected {camera_tracks.n_rejected:6d}  "
              f"blanks bridged {len(camera_tracks.blank_k):3d}  ({source})")






#========================================#
# MAIN
#========================================#

def parse_args() -> argparse.Namespace:
    """Command-line options; every default comes from CONFIG, run_config or the tracker."""
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    parser.add_argument("--duration", type=float, default=DURATION,
                        help="window length (s); default = the whole common window")
    parser.add_argument("--downscale", type=int, default=DOWNSCALE,
                        help="integer factor frames shrink by before tracking")
    parser.add_argument("--no-cache", action="store_true", help="track again and overwrite the cache")
    return parser.parse_args()


def main() -> None:
    """Run the check, printing to the terminal and to the report file."""
    args = parse_args()
    report_path = os.path.join(RESULTS_DIR, REPORT_NAME)
    with report_to_file(report_path):
        run(args)
        print(f"  report saved to {os.path.normpath(report_path)}")


def run(args: argparse.Namespace) -> None:
    """Track every camera, report the tracks, and save both figures."""
    start_time = window_start(args)     # s
    run_start = time.time()

    # Cameras, videos, offsets and windows, as in check_data.py
    cameras = report_cameras(args.seq, args.cams)
    paths = {cam: video_path(args.seq, cam) for cam in args.cams}
    infos = probe_videos(paths)
    n_common = check_videos(infos)
    fps = infos[args.cams[0]].fps
    injected = draw_offsets(args.cams, fps, args.std, args.seed, args.max_offset)
    windows = frame_windows(injected, n_common, start_time, args.duration)
    report_offsets(injected, windows, start_time, windows[args.cams[0]]["n"] / fps)

    # Tracks
    print("\nTracking (one process per camera; cached in temporal/cache)...")
    settings = TrackSettings(downscale=args.downscale)
    tracks, from_cache = track_cameras(args.seq, paths, cameras, windows, fps, settings,
                                       use_cache=not args.no_cache)
    report_tracks(tracks, from_cache)

    # Figures
    print("\nFigures:")
    shown_k = {cam: overlay_frame(tracks[cam], windows[cam]) for cam in args.cams}
    frames = {cam: read_frame(paths[cam], windows[cam], shown_k[cam])
              for cam in tqdm(args.cams, desc="Reading overlay frames", unit=" cam", leave=False)}
    plot_overlay(frames, shown_k, tracks, os.path.join(RESULTS_DIR, OVERLAY_FIGURE_NAME))
    plot_stats(tracks, windows, settings, os.path.join(RESULTS_DIR, STATS_FIGURE_NAME))
    print(f"\nDone in {time.time() - run_start:.0f} s")


if __name__ == "__main__":
    main()
