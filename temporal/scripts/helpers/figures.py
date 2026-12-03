"""Figures of the check scripts, in the temporal figure style (plots.py)."""
import os
from types import ModuleType

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from temporal.scripts.helpers.analysis import (
    EPIPOLAR_TOLERANCE, EXAMPLE_DURATION, MOTION_SCALE, TRAIL_FRAMES, PairEvaluation, example_track,
    live_counts, offset_ms, track_lengths, trails)
from temporal.timing_pipeline.plots import ACCENT, MUTED, TRACE, style
from temporal.timing_pipeline.step0_data.loader import Camera
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines, evaluate_splines
from temporal.timing_pipeline.step3_association.association import viewing_angle


#========================================#
# CONFIG
#========================================#

#===============# SHARED #===============#

#----------# TEXT #----------#

TITLE_FONT_SIZE = 14        # pt
PANEL_TITLE_FONT_SIZE = 10  # pt
NOTE_FONT_SIZE = 9          # pt
TEXT_LEFT = 0.01            # figure fraction; title and footnote start here
FOOTNOTE_TOP = -0.01        # figure fraction


#----------# STACKED ROWS (one row per camera) #----------#

STACKED_WIDTH = 13.0        # in
ROW_HEIGHT = 0.5            # in per camera
STACKED_MARGIN = 1.6        # in of height for titles and axis labels
PEAK_FILL = 0.95            # fraction of a row that the largest value reaches
FILL_ALPHA = 0.12
TRACE_WIDTH = 1.1           # pt
LABEL_HEIGHT = 0.4          # row units above each baseline
ROW_PADDING_BELOW = 0.2     # row units below the last baseline
ROW_PADDING_ABOVE = 0.1     # row units above the first row's top


#----------# PANEL GRIDS (one panel per camera) #----------#

GRID_COLUMNS = 4
PANEL_WIDTH = 4.0           # in
GRID_MARGIN = 1.0           # in of height for the title and footnote




#===============# DATA: ALIGNMENT #===============#

PEAK_PERCENTILE = 99.5      # %; sets the shared vertical scale, ignoring rare spikes
CLIP_FACTOR = 1.3           # values above this many peak levels are clipped
SCALE_BAR_SMALL = 1.0       # gray levels, used while the peak level is below SCALE_BAR_SWITCH
SCALE_BAR_LARGE = 2.0       # gray levels
SCALE_BAR_SWITCH = 3.0      # gray levels
SCALE_BAR_GAP = 0.3         # s right of the latest sample
SCALE_BAR_TEXT_GAP = 0.15   # s right of the scale bar
SCALE_BAR_WIDTH = 2.0       # pt




#===============# TRACKS #===============#

GRAY_MAX = 255              # gray levels; fixed display range
IMAGE_ALPHA = 0.55          # faded frame, so the trails stand out
TRAIL_WIDTH = 0.6           # pt
HEAD_SIZE = 1.5             # pt^2, scatter marker area
STATS_WIDTH_RATIOS = (2, 1) # live tracks panel : length panel
N_LENGTH_BINS = 30          # log-spaced bins
BLANK_MARKER_SIZE = 8       # pt




#===============# SPLINES #===============#

EXAMPLE_PANEL_HEIGHT = 2.4  # in
CURVE_POINTS_PER_FRAME = 10 # spline evaluations per frame interval
SAMPLE_SIZE = 9             # pt^2, scatter marker area
CURVE_WIDTH = 1.1           # pt
KNOT_MARKER_SIZE = 6        # pt




#===============# ASSOCIATION #===============#

RECALL_FIGURE_SIZE = (8.0, 4.5)     # in
RECALL_MARKER_SIZE = 40             # pt^2, scatter marker area
RECALL_MARKERS = ("o", "^")         # one per transfer setting, so identity is not colour alone
MARKER_RING_WIDTH = 0.8             # pt; white ring around overlapping markers
MATCH_FIGURE_WIDTH = 16.0           # in; the two frames side by side
MATCH_LINE_WIDTH = 0.6              # pt
MATCH_LINE_ALPHA = 0.8
MATCH_DASH = (0, (3, 2))            # inconsistent candidates: dashed as well as orange
MATCH_POINT_SIZE = 4                # pt^2, scatter marker area






#========================================#
# SHARED
#========================================#

def _label_rows(ax: Axes, labels: list[str]) -> None:
    """Label a stacked-rows axis: one monospace label per row (baseline at -row), and its limits."""
    ax.set_yticks([-row + LABEL_HEIGHT for row in range(len(labels))], labels, fontfamily="monospace")
    ax.set_ylim(-(len(labels) - 1) - ROW_PADDING_BELOW, 1 + ROW_PADDING_ABOVE)


def _panel_grid(plt: ModuleType, n_panels: int, panel_height: float) -> tuple[Figure, np.ndarray]:
    """A grid of GRID_COLUMNS panels per row (panel_height in), with room for the title and footnote -> (fig, axes)."""
    n_rows = -(-n_panels // GRID_COLUMNS)               # ceiling division
    return plt.subplots(n_rows, GRID_COLUMNS, squeeze=False,
                        figsize=(PANEL_WIDTH * GRID_COLUMNS, panel_height * n_rows + GRID_MARGIN))


def _finish(fig: Figure, plt: ModuleType, title: str, footnote: str, figure_path: str) -> None:
    """Add the left-aligned title and footnote, lay out, save and close a figure."""
    fig.suptitle(title, x=TEXT_LEFT, ha="left", fontsize=TITLE_FONT_SIZE, fontweight="bold")
    fig.text(TEXT_LEFT, FOOTNOTE_TOP, footnote, color=MUTED, fontsize=NOTE_FONT_SIZE,
             ha="left", va="top")
    fig.tight_layout()
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)
    print(f"  saved {os.path.normpath(figure_path)}")






#========================================#
# DATA
#========================================#

def plot_alignment(signals: dict[str, tuple], injected: dict, figure_path: str) -> None:
    """Stacked motion traces on each camera's own clock (left) and corrected by s (right)."""
    plt = style()
    cams = list(signals)
    reference = injected["reference"]
    fig, axes = plt.subplots(1, 2, figsize=(STACKED_WIDTH, ROW_HEIGHT * len(cams) + STACKED_MARGIN),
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
    _label_rows(axes[0], [f"{cam}   {offset_ms(injected, cam):+5.0f} ms" for cam in cams])
    axes[0].get_yticklabels()[cams.index(reference)].set_color(ACCENT)
    axes[0].set_title("Each camera's own clock")
    axes[0].set_xlabel("local time  t  (s)")
    axes[1].set_title("Corrected by the injected offset")
    axes[1].set_xlabel("true time  t - s  (s)")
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

    _finish(fig, plt, "Injected timing offsets: frame-to-frame motion per camera",
            f"Height: mean |brightness change| between consecutive frames (gray image at "
            f"{MOTION_SCALE:g}x size), same scale for every camera.  "
            "Gaps are blank filler frames (dropped by the recorder).\n"
            f"Orange: reference camera {reference} (s = 0).  "
            f"Convention: {injected['convention']}.  Offsets ~ N(0, {injected['std_s']} s), "
            f"|s| <= {injected['max_offset_s']} s, seed {injected['seed']}, "
            f"rounded to whole frames at {injected['fps']:.2f} fps.",
            figure_path)






#========================================#
# TRACKS
#========================================#

def plot_overlay(frames: dict[str, np.ndarray], shown_k: dict[str, int], tracks: dict[str, Tracks],
                 figure_path: str) -> None:
    """Grid of one frame per camera with the live tracks' recent trails drawn over it."""
    plt = style()
    cams = list(tracks)
    height, width = frames[cams[0]].shape               # px
    fig, axes = _panel_grid(plt, len(cams), PANEL_WIDTH * height / width)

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

    _finish(fig, plt, "KLT tracks per camera",
            f"Blue: each live track's last {TRAIL_FRAMES} frames.  Orange: its current point.  "
            "Static points show as dots; every track is kept.  t is the camera's own clock.",
            figure_path)


def plot_stats(tracks: dict[str, Tracks], windows: dict[str, dict[str, int]],
               settings: TrackSettings, figure_path: str) -> None:
    """Live tracks over each camera's own clock (left) and track-length distributions (right)."""
    plt = style()
    cams = list(tracks)
    fig, (time_ax, length_ax) = plt.subplots(
        1, 2, sharey=True, gridspec_kw=dict(width_ratios=STATS_WIDTH_RATIOS),
        figsize=(STACKED_WIDTH, ROW_HEIGHT * len(cams) + STACKED_MARGIN))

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
    _label_rows(time_ax, [f"{cam}  {len(lengths[cam]):5d} tracks" for cam in cams])
    time_ax.set_title("Live tracks")
    time_ax.set_xlabel("local time  t  (s)")
    length_ax.set_xscale("log")
    length_ax.set_title("Track length")
    length_ax.set_xlabel("observations per track")
    for ax in (time_ax, length_ax):
        ax.spines["left"].set_visible(False)

    _finish(fig, plt, "KLT tracks per camera: coverage and lifetimes",
            f"Left: tracks alive at each frame; a full row is the cap of {settings.max_corners}.  "
            f"Orange ticks: blank filler frames (gaps in the trace); runs up to {settings.max_bridge} "
            "are bridged, longer ones end every track.\n"
            f"Right: fraction of each camera's tracks per length bin, same scale for every camera.  "
            f"Downscale {settings.downscale}, top-up every {settings.detect_every} frames, "
            f"FB error <= {settings.max_fb_error} px.",
            figure_path)






#========================================#
# SPLINES
#========================================#

def plot_examples(tracks: dict[str, Tracks], splines: dict[str, Splines], figure_path: str) -> None:
    """One fast track per camera: its samples and spline, x and y about their means, over EXAMPLE_DURATION."""
    plt = style()
    cams = list(splines)
    fig, axes = _panel_grid(plt, len(cams), EXAMPLE_PANEL_HEIGHT)

    for ax, cam in zip(axes.flat, cams):
        camera_tracks, camera_splines = tracks[cam], splines[cam]
        track_id = example_track(camera_tracks, camera_splines)
        index = int(np.searchsorted(camera_splines.track_id, track_id))

        # The middle EXAMPLE_DURATION of the track: samples, a dense curve, and the knots
        middle = (camera_splines.t_first[index] + camera_splines.t_last[index]) / 2     # s
        start, end = middle - EXAMPLE_DURATION / 2, middle + EXAMPLE_DURATION / 2      # s
        rows = np.flatnonzero(camera_tracks.track_id == track_id)
        shown = rows[(camera_tracks.times[rows] >= start) & (camera_tracks.times[rows] <= end)]
        n_curve = int(EXAMPLE_DURATION * camera_tracks.fps * CURVE_POINTS_PER_FRAME) + 1
        curve_times = np.linspace(start, end, n_curve)                                 # s
        curve = evaluate_splines(camera_splines, track_id, curve_times)                # px
        knots = camera_splines.t_first[index] + camera_splines.interval[index] * np.arange(
            camera_splines.n_intervals[index] + 1)                                     # s
        knots = knots[(knots >= start) & (knots <= end)]

        # x and y about the shown samples' mean, so both fit one axis
        mean = camera_tracks.xy_undistorted[shown].mean(axis=0)                        # px
        for axis, (label, color) in enumerate([("x", TRACE), ("y", ACCENT)]):
            ax.plot(curve_times, curve[:, axis] - mean[axis], color=color, linewidth=CURVE_WIDTH,
                    label=label)
            ax.scatter(camera_tracks.times[shown], camera_tracks.xy_undistorted[shown, axis] - mean[axis],
                       s=SAMPLE_SIZE, color=color, linewidths=0)
        ax.plot(knots, np.full(len(knots), ax.get_ylim()[0]), linestyle="none", marker="|",
                markersize=KNOT_MARKER_SIZE, color=MUTED)
        ax.set_title(f"{cam}  track {track_id}  fit RMS {camera_splines.fit_rms[index]:.2f} px",
                     fontsize=PANEL_TITLE_FONT_SIZE)
        ax.set_xlabel("local time  t  (s)")
        ax.set_ylabel("px about mean")
    axes.flat[0].legend(loc="upper right")
    for ax in axes.flat[len(cams):]:
        ax.set_axis_off()

    _finish(fig, plt, "Track splines: least-squares cubic B-splines",
            "Each panel: the camera's fastest track (median speed) of those at least "
            f"{EXAMPLE_DURATION:g} s long, its middle {EXAMPLE_DURATION:g} s.  "
            "Dots: undistorted samples.  Lines: the spline.  Gray ticks: knots.",
            figure_path)






#========================================#
# ASSOCIATION
#========================================#

def plot_recall(evaluations: dict[str, dict[tuple[str, str], PairEvaluation]], cameras: dict[str, Camera],
                figure_path: str) -> None:
    """Recall per camera pair against the pair's viewing angle, one series per transfer setting."""
    plt = style()
    fig, ax = plt.subplots(figsize=RECALL_FIGURE_SIZE)
    for (label, pair_evaluations), color, marker in zip(evaluations.items(), (TRACE, ACCENT), RECALL_MARKERS):
        angles = [viewing_angle(cameras[cam_i], cameras[cam_j]) for cam_i, cam_j in pair_evaluations]  # deg
        recalls = [evaluation.recall for evaluation in pair_evaluations.values()]
        ax.scatter(angles, recalls, s=RECALL_MARKER_SIZE, color=color, marker=marker, label=label,
                   edgecolors="white", linewidths=MARKER_RING_WIDTH)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("angle between viewing directions  (deg)")
    ax.set_ylabel("recall")
    ax.legend(loc="upper right")
    _finish(fig, plt, "Track association: recall per camera pair",
            "Recall: share of camera i's moving tracks with a candidate in camera j whose median "
            f"epipolar distance at the injected offset is < {EPIPOLAR_TOLERANCE:g} px.\n"
            "Relative, for tuning: it counts tracks camera j cannot see.  One marker per camera pair.",
            figure_path)


def _draw_matches(ax: Axes, composite: np.ndarray, width: int, points_i: np.ndarray, points_j: np.ndarray,
                  consistent: np.ndarray, title: str) -> None:
    """One panel: the side-by-side frames, each candidate a line between its tracks' points (raw px)."""
    ax.imshow(composite, cmap="gray", vmin=0, vmax=GRAY_MAX, alpha=IMAGE_ALPHA)

    # Camera j's points sit one frame width to the right
    shifted_j = points_j + np.array([width, 0.0])
    for fits, color, linestyle in ((False, ACCENT, MATCH_DASH), (True, TRACE, "solid")):
        chosen = consistent == fits
        segments = np.stack([points_i[chosen], shifted_j[chosen]], axis=1)
        ax.add_collection(LineCollection(segments, colors=color, linewidths=MATCH_LINE_WIDTH,
                                         linestyles=linestyle, alpha=MATCH_LINE_ALPHA))
        ends = np.concatenate([points_i[chosen], shifted_j[chosen]])
        ax.scatter(ends[:, 0], ends[:, 1], s=MATCH_POINT_SIZE, color=color, linewidths=0)
    ax.set_axis_off()

    # Legend from proxies, so it does not depend on which kinds are present
    n_consistent = int(np.count_nonzero(consistent))
    handles = [Line2D([], [], color=TRACE, label=f"consistent ({n_consistent})"),
               Line2D([], [], color=ACCENT, linestyle=MATCH_DASH,
                      label=f"inconsistent ({len(consistent) - n_consistent})")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2)
    ax.set_title(title, fontsize=PANEL_TITLE_FONT_SIZE)


def plot_matches(frame_i: np.ndarray, frame_j: np.ndarray, pair: tuple[str, str], times: tuple[float, float],
                 panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], n_alive: int,
                 figure_path: str) -> None:
    """Stacked panels of one camera pair's candidates over its two frames side by side.

    times: local times (s) of the two frames, the second at the injected offset from the first.
    panels: (name, raw px in i (n, 2), raw px in j (n, 2), consistent (n,)) per panel.
    n_alive: candidates alive at both frames, of which each panel shows a selection.
    """
    plt = style()
    height, width = frame_i.shape                       # px
    panel_height = MATCH_FIGURE_WIDTH * height / (2 * width)                        # in
    fig, axes = plt.subplots(len(panels), 1, squeeze=False,
                             figsize=(MATCH_FIGURE_WIDTH, panel_height * len(panels) + GRID_MARGIN))
    composite = np.hstack([frame_i, frame_j])
    cam_i, cam_j = pair
    for ax, (name, points_i, points_j, consistent) in zip(axes[:, 0], panels):
        _draw_matches(ax, composite, width, points_i, points_j, consistent,
                      f"{name}:  {cam_i}  t = {times[0]:.2f} s          {cam_j}  t = {times[1]:.2f} s")
    _finish(fig, plt, f"Track association: candidates between {cam_i} and {cam_j}",
            f"Each panel shows up to {len(panels[0][3])} of the {n_alive} candidates alive at both frames.  "
            "Each line joins a candidate's two tracks, at the frames the injected offset says are "
            f"simultaneous.\nConsistent: median epipolar distance < {EPIPOLAR_TOLERANCE:g} px at that "
            "offset.  The real check of precision: a consistent line can still join two different "
            "points on one epipolar line.",
            figure_path)
