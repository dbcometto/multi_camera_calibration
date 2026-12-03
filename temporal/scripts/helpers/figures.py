"""Figures of the check scripts, in the temporal figure style (plots.py)."""
import os
from types import ModuleType

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from temporal.scripts.helpers.analysis import (
    EXAMPLE_DURATION, MOTION_SCALE, TRAIL_FRAMES, example_track, live_counts, offset_ms, pair_offset_frames,
    track_lengths, trails, true_offsets_frames)
from temporal.timing_pipeline.plots import ACCENT, INK, MUTED, TRACE, style
from temporal.timing_pipeline.step0_data.loader import MS_PER_S, Camera
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines, evaluate_splines
from temporal.timing_pipeline.step3_association.association import AssociationSettings, PairOffset
from temporal.timing_pipeline.step3_association.geometry import viewing_angle
from temporal.timing_pipeline.step4_offsets.offsets import OffsetSettings, OffsetSolution, camera_scores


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

CURVE_COLUMNS = 6                   # panels per row in the vote-curve grids (Steps 3 and 4)
CURVE_PANEL_WIDTH = 3.0             # in
CURVE_PANEL_HEIGHT = 1.8            # in
TRUTH_DASH = (0, (3, 2))            # injected offset: dashed as well as orange
TRUTH_WIDTH = 1.0                   # pt
FLOOR_DASH = (0, (1, 2))            # the mean level (1 on normalized votes): dotted
CURVE_HEADROOM = 1.08               # shared y top, as a multiple of the highest curve
CURVE_TICK_STEP = 20                # frames between x ticks; the grid's ends get none, so neighbours do not collide
PEAK_MARKER_SIZE = 25               # pt^2, scatter marker area




#===============# OFFSETS #===============#

SCORE_COLUMNS = 4                   # panels per row in the score-slice grid
SCORE_PANEL_HEIGHT = 1.8            # in
ERROR_ROW_HEIGHT = 0.35             # in per camera
ERROR_MARGIN = 1.6                  # in of height for titles and axis labels
ERROR_PANEL_WIDTH = 6.0             # in
HALF_FRAME_ALPHA = 0.15             # shading of the +/- half-frame band (whole-frame resolution)
MATRIX_CELL = 0.6                   # in per camera
MATRIX_MARGIN = 2.0                 # in for labels, legend and colour bar
MATRIX_ERROR_RANGE = 10             # frames; the error colours clip beyond +/- this
MATRIX_COLORMAP = "RdBu_r"          # diverging: blue early, red late
MATRIX_TEXT_SIZE = 7                # pt
STATUS_ALPHA = 0.35                 # fill of the lower triangle's status cells
CAMERA_COLORMAP = "tab20"           # one colour per camera in the timeline
TIMELINE_ROW_HEIGHT = 0.45          # in per camera
TIMELINE_WIDTH = 13.0               # in
SPAN_WIDTH = 2.5                    # pt
ESTIMATE_DROP = 0.25                # row units the estimated span sits below the true one
ESTIMATE_DASH = (0, (4, 2))         # estimated span: dashed
TEXT_GAP = 0.15                     # s right of the latest span end, for the error text






#========================================#
# SHARED
#========================================#

def _label_rows(ax: Axes, labels: list[str]) -> None:
    """Label a stacked-rows axis: one monospace label per row (baseline at -row), and its limits."""
    ax.set_yticks([-row + LABEL_HEIGHT for row in range(len(labels))], labels, fontfamily="monospace")
    ax.set_ylim(-(len(labels) - 1) - ROW_PADDING_BELOW, 1 + ROW_PADDING_ABOVE)


def _panel_grid(plt: ModuleType, n_panels: int, panel_height: float, columns: int = GRID_COLUMNS,
                panel_width: float = PANEL_WIDTH, shared: bool = False) -> tuple[Figure, np.ndarray]:
    """A grid of `columns` panels per row (sizes in in), with room for the title and footnote -> (fig, axes).

    shared: one x and one y scale for every panel (label them with _label_outer).
    """
    n_rows = -(-n_panels // columns)                    # ceiling division
    return plt.subplots(n_rows, columns, squeeze=False, sharex=shared, sharey=shared,
                        figsize=(panel_width * columns, panel_height * n_rows + GRID_MARGIN))


def _label_outer(axes: np.ndarray, n_panels: int, xlabel: str, ylabel: str) -> None:
    """On a shared grid, put tick labels and axis labels only on the outer panels, and hide the unused ones.

    A panel is at the bottom if no used panel sits below it, so a short last row still gets x labels above it.
    """
    columns = axes.shape[1]
    for index, ax in enumerate(axes.flat):
        if index >= n_panels:
            ax.set_axis_off()
        else:
            bottom, left = index + columns >= n_panels, index % columns == 0
            ax.tick_params(labelbottom=bottom, labelleft=left)
            ax.set_xlabel(xlabel if bottom else "")
            ax.set_ylabel(ylabel if left else "")


def _draw_curve(ax: Axes, x: np.ndarray, y: np.ndarray, truth: float) -> None:
    """One vote curve: filled trace, the mean level (1, dotted) and the injected offset (dashed orange)."""
    ax.fill_between(x, 0, y, color=TRACE, alpha=FILL_ALPHA, linewidth=0)
    ax.plot(x, y, color=TRACE, linewidth=TRACE_WIDTH)
    ax.axhline(1.0, color=MUTED, linestyle=FLOOR_DASH, linewidth=TRUTH_WIDTH)
    ax.axvline(truth, color=ACCENT, linestyle=TRUTH_DASH, linewidth=TRUTH_WIDTH)


def _curve_limits(axes: np.ndarray, results: dict[tuple[str, str], PairOffset]) -> None:
    """Shared limits of a vote-curve grid: y from 0 over the highest curve, x over the grid, ticks clear of its ends."""
    reach = max(np.max(np.abs(result.offsets)) for result in results.values())     # frames
    top = max(np.nanmax(result.normalized_votes) for result in results.values())
    axes.flat[0].set_ylim(0, CURVE_HEADROOM * top)
    axes.flat[0].set_xlim(-reach, reach)
    axes.flat[0].set_xticks(np.arange(-reach + CURVE_TICK_STEP, reach, CURVE_TICK_STEP))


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

def plot_alignment(signals: dict[str, tuple], injected: dict, figure_path: str,
                   estimated: dict[str, float] | None = None) -> None:
    """Stacked motion traces on each camera's own clock, corrected by the injected s, and (if given) by an estimate.

    estimated: {cam: s (s)} relative to the reference, e.g. Step 4's OffsetSolution.offsets.
    """
    plt = style()
    cams = list(signals)
    reference = injected["reference"]

    # Columns: (title, x label, shift per camera in s)
    columns = [("Each camera's own clock", "local time  t  (s)", {cam: 0.0 for cam in cams}),
               ("Corrected by the injected offset", "true time  t - s  (s)", injected["offset_s"])]
    if estimated is not None:
        # NOTE: an estimate is relative to the reference, so with a nonzero reference offset this
        # column is shifted by a constant from the injected one
        columns.append(("Corrected by the Step 4 estimate", "t - estimated s  (s)", estimated))
    fig, axes = plt.subplots(1, len(columns), sharey=True,
                             figsize=(STACKED_WIDTH * len(columns) / 2, ROW_HEIGHT * len(cams) + STACKED_MARGIN))

    # One vertical scale for every camera (gray levels), so heights compare directly
    peak = max(np.nanpercentile(signals[cam][1], PEAK_PERCENTILE) for cam in cams)  # gray levels
    rows_per_level = PEAK_FILL / peak

    # Traces: one row per camera, baseline at -row
    for row, cam in enumerate(cams):
        times, energy, _ = signals[cam]
        heights = -row + rows_per_level * np.minimum(energy, CLIP_FACTOR * peak)
        color = ACCENT if cam == reference else TRACE
        for ax, (_, _, shifts) in zip(axes, columns):
            ax.fill_between(times - shifts[cam], -row, heights, color=color, alpha=FILL_ALPHA, linewidth=0)
            ax.plot(times - shifts[cam], heights, color=color, linewidth=TRACE_WIDTH)

    # Labels: same width in monospace so the columns line up; the reference is marked by colour
    labels = [f"{cam}   {offset_ms(injected, cam):+5.0f} ms" for cam in cams]
    if estimated is not None:
        labels = [f"{label}  est {estimated[cam] * MS_PER_S:+5.0f} ms" for label, cam in zip(labels, cams)]
    _label_rows(axes[0], labels)
    axes[0].get_yticklabels()[cams.index(reference)].set_color(ACCENT)
    for ax, (title, xlabel, _) in zip(axes, columns):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.spines["left"].set_visible(False)

    # Scale bar at the right of the last panel, on the top row
    last_shifts = columns[-1][2]
    bar_levels = SCALE_BAR_SMALL if peak < SCALE_BAR_SWITCH else SCALE_BAR_LARGE   # gray levels
    bar_x = max((signals[cam][0] - last_shifts[cam]).max() for cam in cams) + SCALE_BAR_GAP
    bar_top = bar_levels * rows_per_level
    axes[-1].plot([bar_x, bar_x], [0, bar_top], color=MUTED, linewidth=SCALE_BAR_WIDTH,
                  solid_capstyle="butt", clip_on=False)
    axes[-1].text(bar_x + SCALE_BAR_TEXT_GAP, bar_top / 2,
                  f"{bar_levels:g} gray\nlevel{'s' if bar_levels != 1 else ''}",
                  color=MUTED, fontsize=NOTE_FONT_SIZE, va="center", ha="left", clip_on=False)

    title = ("Injected timing offsets: frame-to-frame motion per camera" if estimated is None
             else "Step 4 estimate against the injected offsets: frame-to-frame motion per camera")
    _finish(fig, plt, title,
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

def plot_vote_curves(results: dict[tuple[str, str], PairOffset], injected: dict, cameras: dict[str, Camera],
                     settings: AssociationSettings, figure_path: str) -> None:
    """One panel per camera pair, on one shared scale: normalized votes against the tested pair offset."""
    plt = style()
    fig, axes = _panel_grid(plt, len(results), CURVE_PANEL_HEIGHT, CURVE_COLUMNS, CURVE_PANEL_WIDTH, shared=True)
    for ax, ((cam_i, cam_j), result) in zip(axes.flat, results.items()):
        _draw_curve(ax, result.offsets, result.normalized_votes, pair_offset_frames(injected, cam_i, cam_j))
        ax.scatter([result.peak_frames], [result.strength], s=PEAK_MARKER_SIZE, color=TRACE, zorder=3)
        ax.set_title(f"{cam_i}-{cam_j}  {viewing_angle(cameras[cam_i], cameras[cam_j]):.0f} deg  "
                     f"strength {result.strength:.1f}", fontsize=PANEL_TITLE_FONT_SIZE)
    _curve_limits(axes, results)
    _label_outer(axes, len(results), "pair offset  s_j - s_i  (frames)", "votes / mean")

    _finish(fig, plt, "Pairwise offsets: epipolar votes per camera pair",
            "Votes: each moving track of camera i spreads one vote over the offsets where some moving track "
            f"of j stays within {settings.epipolar_tolerance:g} px of its epipolar line"
            f"{' (+ speed allowance)' if settings.speed_allowance else ''} for most of their overlap; "
            "shown over their mean (dotted: 1), on one scale for every pair.\n"
            "Dashed orange: the injected offset.  Dot: the peak.  "
            "Strength: peak votes / mean votes.  Pairs in camera order.",
            figure_path)







#========================================#
# OFFSETS
#========================================#

def _status(rank: int, kept: bool) -> str:
    """A pair's part in the solution, in words."""
    return "rejected" if not kept else ("top" if rank == 0 else "lower peak")


def plot_offset_curves(results: dict[tuple[str, str], PairOffset], solution: OffsetSolution, injected: dict,
                       figure_path: str) -> None:
    """One panel per camera pair, on one shared scale: normalized votes against the offset from the solution."""
    plt = style()
    fig, axes = _panel_grid(plt, len(results), CURVE_PANEL_HEIGHT, CURVE_COLUMNS, CURVE_PANEL_WIDTH, shared=True)
    for ax, ((cam_i, cam_j), result) in zip(axes.flat, results.items()):
        fit = solution.pairs[(cam_i, cam_j)]
        solved = np.nan_to_num(solution.offsets_frames[cam_j] - solution.offsets_frames[cam_i])   # frames
        _draw_curve(ax, result.offsets - solved, result.normalized_votes,
                    pair_offset_frames(injected, cam_i, cam_j) - solved)
        ax.scatter([result.peak_frames - solved], [result.strength], s=PEAK_MARKER_SIZE, color=MUTED, zorder=3)
        if fit.kept:
            ax.scatter([fit.peak - solved], [fit.strength], s=PEAK_MARKER_SIZE, color=TRACE, zorder=4)
        ax.set_title(f"{cam_i}-{cam_j}  {_status(fit.rank, fit.kept)}", fontsize=PANEL_TITLE_FONT_SIZE,
                     color=INK if fit.kept else MUTED)
    _curve_limits(axes, results)
    _label_outer(axes, len(results), "pair offset - solved  (frames)", "votes / mean")

    _finish(fig, plt, "Step 4: every pair's votes, centred on the solved offsets",
            "x = tested pair offset minus the solved s_j - s_i, so a pair that agrees with the solution peaks at 0.  "
            "y = votes / mean votes (dotted: 1), one scale for every pair.\n"
            "Dashed orange: the injected offset.  Gray dot: the pair's top peak.  Blue dot: the candidate peak "
            "used in the refit (on the gray one when it is the top peak).  Pairs in camera order.",
            figure_path)


def plot_score_slices(results: dict[tuple[str, str], PairOffset], solution: OffsetSolution, injected: dict,
                      settings: OffsetSettings, figure_path: str) -> None:
    """One panel per camera (after the reference): the curve score as that camera alone moves over the grid."""
    plt = style()
    cams = solution.cams[1:]
    truth = true_offsets_frames(injected, solution.cams)
    trial_offsets = next(iter(results.values())).offsets.astype(float)            # frames, the pair grid
    fig, axes = _panel_grid(plt, len(cams), SCORE_PANEL_HEIGHT, SCORE_COLUMNS, shared=True)
    for ax, cam in zip(axes.flat, cams):
        solved = solution.offsets_frames[cam]                                       # frames
        at_solution = camera_scores(results, solution.offsets_frames, cam, np.array([solved]))[0]
        scores = camera_scores(results, solution.offsets_frames, cam, trial_offsets) - at_solution
        ax.plot(trial_offsets, scores, color=TRACE, linewidth=TRACE_WIDTH)
        ax.axvline(truth[cam], color=ACCENT, linestyle=TRUTH_DASH, linewidth=TRUTH_WIDTH)
        ax.scatter([solved], [0.0], s=PEAK_MARKER_SIZE, color=TRACE, zorder=3)

        # Where RANSAC left the camera, if the ascent moved it
        start = solution.ransac_offsets[cam]                                        # frames
        if abs(start - solved) > settings.agreement_tolerance:
            start_score = camera_scores(results, solution.offsets_frames, cam, np.array([start]))[0] - at_solution
            ax.scatter([start], [start_score], s=PEAK_MARKER_SIZE, facecolors="none", edgecolors=MUTED, zorder=3)
        ax.set_title(f"{cam}  error {solved - truth[cam]:+.2f} frames", fontsize=PANEL_TITLE_FONT_SIZE)
    _label_outer(axes, len(cams), f"camera offset  s - s_{solution.cams[0]}  (frames)", "score - score at solution")

    _finish(fig, plt, "Step 4: the curve score as one camera moves, the others held at the solution",
            "Score: the camera's pairs' votes / mean votes at the pair offsets it implies (what the coordinate "
            "ascent maximizes); 0 at the solution (blue dot), one scale for every camera.\n"
            "Dashed orange: the injected offset.  Hollow gray dot: where RANSAC's best tree put the camera, "
            "when the ascent moved it.  A second high ridge means a rival offset.",
            figure_path)


def plot_offset_errors(solution: OffsetSolution, baseline: dict[str, float], injected: dict,
                       figure_path: str) -> None:
    """One row per camera: solved and plain least-squares errors (frames), and the solved error zoomed (ms)."""
    plt = style()
    cams = solution.cams
    truth = true_offsets_frames(injected, cams)
    rows = -np.arange(len(cams))
    solved = np.array([solution.offsets_frames[cam] - truth[cam] for cam in cams])          # frames
    plain = np.array([baseline[cam] - truth[cam] for cam in cams])                          # frames
    fig, axes = plt.subplots(1, 2, sharey=True,
                             figsize=(2 * ERROR_PANEL_WIDTH, ERROR_ROW_HEIGHT * len(cams) + ERROR_MARGIN))

    # Left: both fits, in frames
    axes[0].axvline(0.0, color=MUTED, linewidth=TRUTH_WIDTH)
    axes[0].scatter(plain, rows, marker="x", color=MUTED, label="plain least squares (every top peak)", zorder=3)
    axes[0].scatter(solved, rows, s=PEAK_MARKER_SIZE, color=TRACE, label="solved", zorder=4)
    axes[0].set_xlabel("error  (frames)")
    axes[0].set_title("Solved and plain")
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=NOTE_FONT_SIZE)

    # Right: the solved error in ms, with the whole-frame resolution band
    half_frame = MS_PER_S / (2 * solution.fps)                                              # ms
    axes[1].axvspan(-half_frame, half_frame, color=MUTED, alpha=HALF_FRAME_ALPHA, linewidth=0)
    axes[1].axvline(0.0, color=MUTED, linewidth=TRUTH_WIDTH)
    axes[1].scatter(solved / solution.fps * MS_PER_S, rows, s=PEAK_MARKER_SIZE, color=TRACE, zorder=4)
    axes[1].set_xlabel("error  (ms)")
    axes[1].set_title("Solved, zoomed")

    axes[0].set_yticks(rows, cams, fontfamily="monospace")
    axes[0].get_yticklabels()[0].set_color(ACCENT)
    for ax in axes:
        ax.spines["left"].set_visible(False)
    _finish(fig, plt, "Step 4: camera offset errors against the injected offsets",
            f"Error = estimate - truth, both relative to the reference {cams[0]} (orange, exact by definition).  "
            f"Gray band: +/- half a frame ({half_frame:.1f} ms), the resolution of whole-frame pair peaks.",
            figure_path)


def plot_pair_matrix(results: dict[tuple[str, str], PairOffset], solution: OffsetSolution, injected: dict,
                     figure_path: str) -> None:
    """Camera x camera: Step 3's top-peak error above the diagonal, Step 4's status and residual below it."""
    plt = style()
    cams = solution.cams
    index = {cam: position for position, cam in enumerate(cams)}
    size = MATRIX_CELL * len(cams) + MATRIX_MARGIN
    fig, ax = plt.subplots(figsize=(size, size))
    status_colors = {"top": TRACE, "lower peak": ACCENT, "rejected": MUTED}

    # Upper triangle: top peak - truth (frames), clipped colours
    errors = np.full((len(cams), len(cams)), np.nan)
    for (cam_i, cam_j), result in results.items():
        row, column = sorted((index[cam_i], index[cam_j]))
        errors[row, column] = result.peak_frames - pair_offset_frames(injected, cam_i, cam_j)
    image = ax.imshow(errors, cmap=MATRIX_COLORMAP, vmin=-MATRIX_ERROR_RANGE, vmax=MATRIX_ERROR_RANGE)
    for row, column in zip(*np.nonzero(np.isfinite(errors))):
        dark = abs(errors[row, column]) > MATRIX_ERROR_RANGE / 2          # white text on the strong colours
        ax.text(column, row, f"{errors[row, column]:+.0f}", ha="center", va="center", fontsize=MATRIX_TEXT_SIZE,
                color="white" if dark else INK)

    # Lower triangle: status (colour) and residual at the solution (text)
    for (cam_i, cam_j), fit in solution.pairs.items():
        row, column = sorted((index[cam_i], index[cam_j]), reverse=True)
        ax.add_patch(plt.Rectangle((column - 0.5, row - 0.5), 1, 1, linewidth=0, alpha=STATUS_ALPHA,
                                   color=status_colors[_status(fit.rank, fit.kept)]))
        ax.text(column, row, f"{fit.residual:+.1f}", ha="center", va="center", fontsize=MATRIX_TEXT_SIZE)

    ax.xaxis.tick_top()                 # camera names above, the legend below
    ax.set_xticks(range(len(cams)), cams, rotation=90, fontfamily="monospace")
    ax.set_yticks(range(len(cams)), cams, fontfamily="monospace")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="top peak - truth  (frames)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color, alpha=STATUS_ALPHA, label=status)
                       for status, color in status_colors.items()],
              loc="upper left", bbox_to_anchor=(0.0, -0.02), ncol=len(status_colors), fontsize=NOTE_FONT_SIZE)
    _finish(fig, plt, "Step 4: every camera pair",
            "Above the diagonal (row i, column j): Step 3's top peak - the injected pair offset (frames); "
            f"colours clip at +/-{MATRIX_ERROR_RANGE}.\n"
            "Below it (row j, column i): the pair's part in the solution (colour) and its residual, "
            "used peak - solved offset (frames).  Blank: pair not scanned.",
            figure_path)


def plot_timeline(solution: OffsetSolution, injected: dict, frames: range, figure_path: str) -> None:
    """One row per camera: the scanned window placed in true time by the injected offset (solid) and the estimate (dashed)."""
    plt = style()
    cams = solution.cams
    colormap = plt.get_cmap(CAMERA_COLORMAP)
    fig, ax = plt.subplots(figsize=(TIMELINE_WIDTH, TIMELINE_ROW_HEIGHT * len(cams) + STACKED_MARGIN))
    local = np.array([frames.start, frames.stop - 1]) / solution.fps                       # s, local time
    # NOTE: estimates are relative to the reference; placed using the reference's injected offset
    reference_s = injected["offset_s"][cams[0]]                                               # s
    ends = []
    for row, cam in enumerate(cams):
        color = colormap(row % colormap.N)
        true_span = local - injected["offset_s"][cam]
        estimated_span = local - (solution.offsets[cam] + reference_s)
        ax.plot(true_span, [-row, -row], color=color, linewidth=SPAN_WIDTH, solid_capstyle="butt")
        ax.plot(estimated_span, [-row - ESTIMATE_DROP] * 2, color=color, linewidth=SPAN_WIDTH,
                linestyle=ESTIMATE_DASH, dash_capstyle="butt")
        ends.append(max(true_span[1], np.nan_to_num(estimated_span[1])))
    for row, cam in enumerate(cams):
        error = (solution.offsets[cam] + reference_s - injected["offset_s"][cam]) * MS_PER_S    # ms
        ax.text(max(ends) + TEXT_GAP, -row - ESTIMATE_DROP / 2, f"{error:+6.1f} ms", color=MUTED,
                fontsize=NOTE_FONT_SIZE, va="center", fontfamily="monospace")
    ax.set_yticks(-np.arange(len(cams)) - ESTIMATE_DROP / 2, cams, fontfamily="monospace")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("true time  (s)")
    _finish(fig, plt, "Step 4: each camera's scanned window in true time",
            "Solid: shifted by the injected offset (t - s).  Dashed, just below: shifted by the Step 4 estimate.  "
            "Right: estimate - truth (ms); the spans differ by that much.",
            figure_path)

