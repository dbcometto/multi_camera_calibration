"""Figures of the plot scripts, in the temporal figure style (plots.py)."""
import os
from types import ModuleType

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from temporal.scripts.helpers.analysis import (
    EXAMPLE_DURATION, TRAIL_FRAMES, ReplayHistory, example_track, live_counts, offset_ms, pair_offset_frames,
    replay_errors, track_lengths, trails, true_offsets_frames, worst_errors)
from temporal.timing_pipeline.plots import ACCENT, INK, MUTED, PANEL, TRACE, camera_style, style
from temporal.timing_pipeline.step0_data.loader import MS_PER_S
from temporal.timing_pipeline.step1_tracks.tracker import MAX_CORNERS, MIN_TRACK_LENGTH, Tracks
from temporal.timing_pipeline.step2_splines.splines import Splines, evaluate_splines
from temporal.timing_pipeline.step3_association.association import PairOffset
from temporal.timing_pipeline.step4_offsets.offsets import AGREEMENT_TOLERANCE, OffsetSolution, camera_scores
from temporal.timing_pipeline.step5_replay.replay import UPDATE_INTERVAL


#========================================#
# CONFIG
#========================================#

#===============# SHARED #===============#

#----------# TEXT #----------#

TEXT_LEFT = 0.01            # figure fraction; the title starts here
NOTE_FONT_SIZE = 9          # pt, for text inside a plot


#----------# STACKED ROWS (one row per camera) #----------#

STACKED_WIDTH = 13.0        # in
ROW_HEIGHT = 0.5            # in per camera
STACKED_MARGIN = 1.6        # in of height for titles, axis labels and the legend
BAND_TOP = 0.86             # row units above the baseline: the top of the row's gray band; traces clip here
BAND_BELOW = 0.04           # row units below the baseline: the bottom of the band (the rest is the white gap)
PEAK_FILL = 0.75            # row units the shared peak level reaches
FILL_ALPHA = 0.15
TRACE_WIDTH = 1.1           # pt


#----------# PANEL GRIDS (one panel per camera) #----------#

GRID_COLUMNS = 4
PANEL_WIDTH = 4.0           # in
GRID_MARGIN = 1.0           # in of height for the title and legend




#===============# DATA: ALIGNMENT #===============#

PEAK_PERCENTILE = 99.5      # %; sets the shared vertical scale, ignoring rare spikes
SCALE_BAR_SMALL = 1.0       # gray levels, used while the peak level is below SCALE_BAR_SWITCH
SCALE_BAR_LARGE = 2.0       # gray levels
SCALE_BAR_SWITCH = 3.0      # gray levels
SCALE_BAR_GAP = 0.3         # s right of the latest sample
SCALE_BAR_TEXT_GAP = 0.15   # s right of the scale bar
SCALE_BAR_WIDTH = 2.0       # pt
CORRECTED_DASH = 3.0        # dash and gap length (line widths) of the two corrected traces
INJECTED_DASHES = (0, (CORRECTED_DASH, CORRECTED_DASH))                 # injected-corrected trace
ESTIMATE_DASHES = (CORRECTED_DASH, (CORRECTED_DASH, CORRECTED_DASH))    # shifted one dash, so it fills the gaps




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

CURVE_COLUMNS = 6                   # panels per row in the vote-curve grids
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
ERROR_MARGIN = 1.6                  # in of height for titles, axis labels and the legend
ERROR_PANEL_WIDTH = 6.0             # in
RING_SIZE = 60                      # pt^2, the solved estimate's hollow ring (larger than the plain x inside it)
RING_WIDTH = 1.4                    # pt
HALF_FRAME_ALPHA = 0.15             # shading of the +/- half-frame band (whole-frame resolution)
MATRIX_CELL = 0.6                   # in per camera
MATRIX_MARGIN = 2.0                 # in for labels, legend and colour bar
MATRIX_ERROR_RANGE = 10             # frames; the error colours clip beyond +/- this
MATRIX_COLORMAP = "RdBu_r"          # diverging: blue early, red late
MATRIX_TEXT_SIZE = 7                # pt
STATUS_ALPHA = 0.35                 # fill of the lower triangle's status cells
TIMELINE_ROW_HEIGHT = 0.45          # in per camera
TIMELINE_WIDTH = 13.0               # in
SPAN_WIDTH = 2.5                    # pt
ESTIMATE_DROP = 0.25                # row units the estimated span sits below the true one
TEXT_GAP = 0.15                     # s right of the latest span end, for the error text
HEADER_RISE = 0.5                   # row units above the top row, for the error column's header




#===============# REPLAY #===============#

REPLAY_WIDTH = 11.0                 # in
REPLAY_HEIGHT = 7.0                 # in, both panels
REPLAY_ZOOM = 3.0                   # frames; the lower panel shows errors within +/- this
HALF_FRAME = 0.5                    # frames; the shaded band (whole-frame resolution)
REPLAY_MARKER_SIZE = 3.0            # pt, one dot per estimate
LIVE_PAUSE = 0.1                    # s; lets the live window draw after each update
RUNS_WIDTH = 11.0                   # in, the replay-runs figures
RUNS_HEIGHT = 4.5                   # in






#========================================#
# SHARED
#========================================#

#----------# LEGEND KEYS #----------#

def _key_line(label: str, color: str, linestyle="solid", marker: str | None = None,
              markersize: float | None = None) -> Line2D:
    """A legend entry for a line (or a marker alone, with linestyle "none")."""
    return Line2D([], [], color=color, linestyle=linestyle, marker=marker, markersize=markersize,
                  linewidth=TRACE_WIDTH, label=label)


def _key_dot(label: str, color: str, hollow: bool = False) -> Line2D:
    """A legend entry for a dot marker."""
    return Line2D([], [], linestyle="none", marker="o", color=color, label=label,
                  markerfacecolor="none" if hollow else color)


def _key_patch(label: str, color: str, alpha: float) -> Patch:
    """A legend entry for a shaded area."""
    return Patch(color=color, alpha=alpha, linewidth=0, label=label)


def _bottom_legend(fig: Figure, handles: list) -> None:
    """One row of legend entries, centred under the plots (constrained layout makes room for it)."""
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))




#----------# LAYOUT #----------#

def _stacked_rows(axes: list[Axes], labels: list[str]) -> None:
    """Stacked-rows axes (row r's baseline at -r): a gray band per row on white, one label per row on the first."""
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", visible=False)
        for row in range(len(labels)):
            ax.axhspan(-row - BAND_BELOW, -row + BAND_TOP, color=PANEL, linewidth=0, zorder=0)
    middle = (BAND_TOP - BAND_BELOW) / 2                        # row units above the baseline
    axes[0].set_yticks([-row + middle for row in range(len(labels))], labels, fontfamily="monospace")
    axes[0].set_ylim(-(len(labels) - 1) - BAND_BELOW, BAND_TOP)


def _panel_grid(plt: ModuleType, n_panels: int, panel_height: float, columns: int = GRID_COLUMNS,
                panel_width: float = PANEL_WIDTH, shared: bool = False) -> tuple[Figure, np.ndarray]:
    """A grid of `columns` panels per row (sizes in in), with room for the title and legend -> (fig, axes).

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


def _finish(fig: Figure, plt: ModuleType, title: str, figure_path: str, legend: list | None = None) -> None:
    """Add the left-aligned title and (if given) the bottom legend, save and close a figure."""
    fig.suptitle(title, x=TEXT_LEFT, ha="left")
    if legend:
        _bottom_legend(fig, legend)
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    fig.savefig(figure_path)
    plt.close(fig)
    print(f"  saved {os.path.normpath(figure_path)}")




#----------# VOTE CURVES #----------#

def _draw_curve(ax: Axes, x: np.ndarray, y: np.ndarray, truth: float) -> None:
    """One vote curve: filled trace, the mean level (1, dotted) and the injected offset (dashed orange)."""
    ax.fill_between(x, 0, y, color=TRACE, alpha=FILL_ALPHA, linewidth=0)
    ax.plot(x, y, color=TRACE, linewidth=TRACE_WIDTH)
    ax.axhline(1.0, color=MUTED, linestyle=FLOOR_DASH, linewidth=TRUTH_WIDTH)
    ax.axvline(truth, color=ACCENT, linestyle=TRUTH_DASH, linewidth=TRUTH_WIDTH)


def _curve_keys() -> list:
    """Legend entries shared by the vote-curve grids."""
    return [_key_line("Votes / Mean", TRACE), _key_line("Mean Level", MUTED, FLOOR_DASH),
            _key_line("True Offset", ACCENT, TRUTH_DASH)]


def _curve_limits(axes: np.ndarray, results: dict[tuple[str, str], PairOffset]) -> None:
    """Shared limits of a vote-curve grid: y from 0 over the highest curve, x over the grid, ticks clear of its ends."""
    reach = max(np.max(np.abs(result.offsets)) for result in results.values())     # frames
    top = max(np.nanmax(result.normalized_votes) for result in results.values())
    axes.flat[0].set_ylim(0, CURVE_HEADROOM * top)
    axes.flat[0].set_xlim(-reach, reach)
    axes.flat[0].set_xticks(np.arange(-reach + CURVE_TICK_STEP, reach, CURVE_TICK_STEP))






#========================================#
# DATA
#========================================#

def plot_alignment(signals: dict[str, tuple], injected: dict, figure_path: str,
                   estimated: dict[str, float] | None = None) -> None:
    """Stacked motion traces on each camera's own clock, and corrected by the injected s (and, if given, an estimate).

    estimated: {cam: s (s)} relative to the reference, e.g. Step 4's OffsetSolution.offsets. Both corrections
    then share the second column, both dashed, the estimate's gray dashes in the gaps of the injected ones, so a
    good estimate makes one solid two-tone line.
    """
    plt = style()
    cams = list(signals)
    reference = injected["reference"]

    # Columns: (title, x label, curves); a curve is (shift per camera in s, line style, colour), filled if alone.
    # Colour None = the camera's own (orange reference, blue others)
    own_clock = [({cam: 0.0 for cam in cams}, "solid", None)]
    if estimated is None:
        columns = [("Own Clock", "Local Time  t  (s)", own_clock),
                   ("Corrected by the Injected Offset", "True Time  t - s  (s)",
                    [(injected["offset_s"], "solid", None)])]
    else:
        # The estimate is relative to the reference, so it is placed using the reference's injected offset;
        # gray dashes in the gaps of the camera-coloured ones, so where the two agree they make one two-tone line
        reference_s = injected["offset_s"][reference]                                       # s
        placed = {cam: estimated[cam] + reference_s for cam in cams}                        # s
        columns = [("Own Clock", "Local Time  t  (s)", own_clock),
                   ("Corrected", "True Time  t - s  (s)", [(injected["offset_s"], INJECTED_DASHES, None),
                                                            (placed, ESTIMATE_DASHES, MUTED)])]
    fig, axes = plt.subplots(1, len(columns), sharey=True,
                             figsize=(STACKED_WIDTH, ROW_HEIGHT * len(cams) + STACKED_MARGIN))

    # One vertical scale for every camera (gray levels), so heights compare directly
    peak = max(np.nanpercentile(signals[cam][1], PEAK_PERCENTILE) for cam in cams)  # gray levels
    rows_per_level = PEAK_FILL / peak

    # Traces: one row per camera, baseline at -row, clipped at the band's top
    for row, cam in enumerate(cams):
        times, energy, _ = signals[cam]
        heights = -row + np.minimum(rows_per_level * energy, BAND_TOP)
        camera_color = ACCENT if cam == reference else TRACE
        for ax, (_, _, curves) in zip(axes, columns):
            for shifts, linestyle, curve_color in curves:
                color = camera_color if curve_color is None else curve_color
                if len(curves) == 1:
                    ax.fill_between(times - shifts[cam], -row, heights, color=color, alpha=FILL_ALPHA, linewidth=0)
                ax.plot(times - shifts[cam], heights, color=color, linewidth=TRACE_WIDTH, linestyle=linestyle)

    # Labels: same width in monospace so the columns line up
    labels = [f"{cam}  {offset_ms(injected, cam):+5.0f} ms" for cam in cams]
    if estimated is not None:
        labels = [f"{label}  Est {estimated[cam] * MS_PER_S:+5.0f} ms" for label, cam in zip(labels, cams)]
    _stacked_rows(axes, labels)
    for ax, (title, xlabel, _) in zip(axes, columns):
        ax.set_title(title)
        ax.set_xlabel(xlabel)

    # Scale bar at the right of the last panel, on the top row
    bar_levels = SCALE_BAR_SMALL if peak < SCALE_BAR_SWITCH else SCALE_BAR_LARGE   # gray levels
    bar_x = max((signals[cam][0] - shifts[cam]).max() for shifts, _, _ in columns[-1][2] for cam in cams) + SCALE_BAR_GAP
    bar_top = bar_levels * rows_per_level
    axes[-1].plot([bar_x, bar_x], [0, bar_top], color=MUTED, linewidth=SCALE_BAR_WIDTH,
                  solid_capstyle="butt", clip_on=False)
    axes[-1].text(bar_x + SCALE_BAR_TEXT_GAP, bar_top / 2,
                  f"{bar_levels:g} Gray\nLevel{'s' if bar_levels != 1 else ''}",
                  color=MUTED, fontsize=NOTE_FONT_SIZE, va="center", ha="left", clip_on=False)

    keys = [_key_line(f"Reference Camera ({reference})", ACCENT), _key_line("Other Cameras", TRACE)]
    if estimated is not None:
        keys += [_key_line("True", TRACE, INJECTED_DASHES), _key_line("Estimate", MUTED, ESTIMATE_DASHES)]
    _finish(fig, plt, "Frame-to-Frame Motion per Camera", figure_path, keys)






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
        ax.set_title(f"{cam}  {len(heads)} Live Tracks")
    for ax in axes.flat:
        ax.set_axis_off()

    _finish(fig, plt, "Tracked Points per Camera", figure_path,
            [_key_line(f"Last {TRAIL_FRAMES} Frames of a Track", TRACE), _key_dot("Current Point", ACCENT)])


def plot_stats(tracks: dict[str, Tracks], windows: dict[str, dict[str, int]], figure_path: str) -> None:
    """Live tracks over each camera's own clock (left) and track-length distributions (right)."""
    plt = style()
    cams = list(tracks)
    fig, (time_ax, length_ax) = plt.subplots(
        1, 2, sharey=True, gridspec_kw=dict(width_ratios=STATS_WIDTH_RATIOS),
        figsize=(STACKED_WIDTH, ROW_HEIGHT * len(cams) + STACKED_MARGIN))

    # Shared scales: PEAK_FILL is the corner cap (left) or the largest bin fraction (right)
    rows_per_track = PEAK_FILL / MAX_CORNERS
    bins = np.geomspace(MIN_TRACK_LENGTH, windows[cams[0]]["n"], N_LENGTH_BINS + 1)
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
    _stacked_rows([time_ax, length_ax], [f"{cam}  {len(lengths[cam]):5d} Tracks" for cam in cams])
    time_ax.set_title(f"Live Tracks (Cap {MAX_CORNERS})")
    time_ax.set_xlabel("Local Time  t  (s)")
    length_ax.set_xscale("log")
    length_ax.set_title("Share of Tracks by Length")
    length_ax.set_xlabel("Observations per Track")

    _finish(fig, plt, "Track Coverage and Length per Camera", figure_path,
            [_key_line("Blank Frame", ACCENT, "none", "|", BLANK_MARKER_SIZE)])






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
        for axis, color in enumerate([TRACE, ACCENT]):
            ax.plot(curve_times, curve[:, axis] - mean[axis], color=color, linewidth=CURVE_WIDTH)
            ax.scatter(camera_tracks.times[shown], camera_tracks.xy_undistorted[shown, axis] - mean[axis],
                       s=SAMPLE_SIZE, color=color, linewidths=0)
        ax.plot(knots, np.full(len(knots), ax.get_ylim()[0]), linestyle="none", marker="|",
                markersize=KNOT_MARKER_SIZE, color=MUTED)
        ax.set_title(f"{cam}  Track {track_id}  RMS {camera_splines.fit_rms[index]:.2f} px")
        ax.set_xlabel("Local Time  t  (s)")
        ax.set_ylabel("Position About Mean  (px)")
    for ax in axes.flat[len(cams):]:
        ax.set_axis_off()

    _finish(fig, plt, "Spline Fits to Example Tracks", figure_path,
            [_key_line("X", TRACE), _key_line("Y", ACCENT), _key_dot("Samples", MUTED),
             _key_line("Knots", MUTED, "none", "|", KNOT_MARKER_SIZE)])






#========================================#
# ASSOCIATION
#========================================#

def plot_vote_curves(results: dict[tuple[str, str], PairOffset], injected: dict, figure_path: str) -> None:
    """One panel per camera pair, on one shared scale: normalized votes against the tested pair offset."""
    plt = style()
    fig, axes = _panel_grid(plt, len(results), CURVE_PANEL_HEIGHT, CURVE_COLUMNS, CURVE_PANEL_WIDTH, shared=True)
    for ax, ((cam_i, cam_j), result) in zip(axes.flat, results.items()):
        _draw_curve(ax, result.offsets, result.normalized_votes, pair_offset_frames(injected, cam_i, cam_j))
        ax.scatter([result.peak_frames], [result.strength], s=PEAK_MARKER_SIZE, color=TRACE, zorder=3)
        ax.set_title(f"{cam_i}-{cam_j}")
    _curve_limits(axes, results)
    _label_outer(axes, len(results), "Pair Offset  s_j - s_i  (Frames)", "Votes / Mean")

    _finish(fig, plt, "Epipolar Inlier Count by Offset", figure_path, _curve_keys() + [_key_dot("Peak", TRACE)])






#========================================#
# OFFSETS
#========================================#

def _status(rank: int, kept: bool) -> str:
    """A pair's part in the solution, in words."""
    return "Rejected" if not kept else ("Top Peak" if rank == 0 else "Lower Peak")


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

        # The status only when it is not the usual one
        status = _status(fit.rank, fit.kept)
        ax.set_title(f"{cam_i}-{cam_j}" + ("" if fit.kept and fit.rank == 0 else f"  ({status})"),
                     color=INK if fit.kept else MUTED)
    _curve_limits(axes, results)
    _label_outer(axes, len(results), "Pair Offset - Solved  (Frames)", "Votes / Mean")

    _finish(fig, plt, "Epipolar Inlier Count Around the Solved Offset", figure_path,
            _curve_keys() + [_key_dot("Top Peak", MUTED), _key_dot("Peak Used", TRACE)])


def plot_score_slices(results: dict[tuple[str, str], PairOffset], solution: OffsetSolution, injected: dict,
                      figure_path: str) -> None:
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
        if abs(start - solved) > AGREEMENT_TOLERANCE:
            start_score = camera_scores(results, solution.offsets_frames, cam, np.array([start]))[0] - at_solution
            ax.scatter([start], [start_score], s=PEAK_MARKER_SIZE, facecolors="none", edgecolors=MUTED, zorder=3)
        ax.set_title(f"{cam}  Error {solved - truth[cam]:+.2f} Frames")
    _label_outer(axes, len(cams), f"Camera Offset  s - s_{solution.cams[0]}  (Frames)", "Score - Score at Solution")

    _finish(fig, plt, "Score by Camera Offset", figure_path,
            [_key_line("Score", TRACE), _key_line("True Offset", ACCENT, TRUTH_DASH), _key_dot("Solution", TRACE),
             _key_dot("RANSAC Start", MUTED, hollow=True)])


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
    # Solved as a hollow ring, so the plain x stays visible where the two agree
    axes[0].scatter(plain, rows, marker="x", color=MUTED, zorder=3)
    axes[0].scatter(solved, rows, s=RING_SIZE, facecolors="none", edgecolors=TRACE, linewidths=RING_WIDTH, zorder=4)
    axes[0].set_xlabel("Error  (Frames)")
    axes[0].set_title("Solved and Plain Least Squares")

    # Right: the solved error in ms, with the whole-frame resolution band
    half_frame = MS_PER_S / (2 * solution.fps)                                              # ms
    axes[1].axvspan(-half_frame, half_frame, color=MUTED, alpha=HALF_FRAME_ALPHA, linewidth=0)
    axes[1].axvline(0.0, color=MUTED, linewidth=TRUTH_WIDTH)
    axes[1].scatter(solved / solution.fps * MS_PER_S, rows, s=RING_SIZE, facecolors="none", edgecolors=TRACE,
                    linewidths=RING_WIDTH, zorder=4)
    axes[1].set_xlabel("Error  (ms)")
    axes[1].set_title("Solved")

    axes[0].set_yticks(rows, cams, fontfamily="monospace")
    _finish(fig, plt, "Camera Offset Error", figure_path,
            [_key_dot("Solved", TRACE, hollow=True), _key_line("Plain Least Squares", MUTED, "none", "x"),
             _key_patch(f"+/- Half a Frame ({half_frame:.1f} ms)", MUTED, HALF_FRAME_ALPHA)])


def plot_pair_matrix(results: dict[tuple[str, str], PairOffset], solution: OffsetSolution, injected: dict,
                     figure_path: str) -> None:
    """Camera x camera: Step 3's top-peak error above the diagonal, Step 4's status and residual below it."""
    plt = style()
    cams = solution.cams
    index = {cam: position for position, cam in enumerate(cams)}
    size = MATRIX_CELL * len(cams) + MATRIX_MARGIN
    fig, ax = plt.subplots(figsize=(size, size))
    status_colors = {"Top Peak": TRACE, "Lower Peak": ACCENT, "Rejected": MUTED}     # keys as _status gives them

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

    ax.xaxis.tick_top()                 # camera names above, the caption and legend below
    ax.set_xticks(range(len(cams)), cams, rotation=90, fontfamily="monospace")
    ax.set_yticks(range(len(cams)), cams, fontfamily="monospace")
    ax.set_xlabel("Above the Diagonal: Top Peak - Truth;  Below: Status and Residual  (Frames)")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="Top Peak - Truth  (Frames)").outline.set_visible(False)
    _finish(fig, plt, "Pair Offset Error and Solution Status", figure_path,
            [_key_patch(status, color, STATUS_ALPHA) for status, color in status_colors.items()])


def plot_timeline(solution: OffsetSolution, injected: dict, frames: range, figure_path: str) -> None:
    """One row per camera: the scanned window placed in true time by the injected offset and by the estimate."""
    plt = style()
    cams = solution.cams
    fig, ax = plt.subplots(figsize=(TIMELINE_WIDTH, TIMELINE_ROW_HEIGHT * len(cams) + STACKED_MARGIN))
    local = np.array([frames.start, frames.stop - 1]) / solution.fps                       # s, local time
    # NOTE: estimates are relative to the reference; placed using the reference's injected offset
    reference_s = injected["offset_s"][cams[0]]                                               # s
    ends = []
    for row, cam in enumerate(cams):
        true_span = local - injected["offset_s"][cam]
        estimated_span = local - (solution.offsets[cam] + reference_s)
        ax.plot(true_span, [-row, -row], color=MUTED, linewidth=SPAN_WIDTH, solid_capstyle="butt")
        ax.plot(estimated_span, [-row - ESTIMATE_DROP] * 2, color=TRACE, linewidth=SPAN_WIDTH,
                solid_capstyle="butt")
        ends.append(max(true_span[1], np.nan_to_num(estimated_span[1])))

    # Error column at the right, with a header
    text_x = max(ends) + TEXT_GAP                                                             # s
    for row, cam in enumerate(cams):
        error = (solution.offsets[cam] + reference_s - injected["offset_s"][cam]) * MS_PER_S    # ms
        ax.text(text_x, -row - ESTIMATE_DROP / 2, f"{error:+6.1f} ms", color=MUTED,
                fontsize=NOTE_FONT_SIZE, va="center", fontfamily="monospace")
    ax.text(text_x, HEADER_RISE, "Error", color=MUTED, fontsize=NOTE_FONT_SIZE, va="center")
    ax.set_yticks(-np.arange(len(cams)) - ESTIMATE_DROP / 2, cams, fontfamily="monospace")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("True Time  (s)")
    _finish(fig, plt, "Scanned Window per Camera in True Time", figure_path,
            [_key_line("True Placement", MUTED), _key_line("Estimated Placement", TRACE)])






#========================================#
# REPLAY
#========================================#

def _draw_replay(axes: np.ndarray, history: ReplayHistory, injected: dict) -> list:
    """Each camera's error (frames) at every estimate, full range above, within +/- REPLAY_ZOOM below -> legend keys."""
    errors = replay_errors(history, injected)                                       # (E, C) frames
    axes[1].axhspan(-HALF_FRAME, HALF_FRAME, color=MUTED, alpha=HALF_FRAME_ALPHA, linewidth=0)
    for ax in axes:
        ax.axhline(0.0, color=MUTED, linewidth=TRUTH_WIDTH)

    # The reference is exact by definition, so only the others are drawn, each in its own colour
    keys = []
    for column, cam in list(enumerate(history.cams))[1:]:
        line_style = camera_style(column - 1)
        for ax in axes:
            ax.plot(history.times, errors[:, column], linewidth=TRACE_WIDTH, marker="o",
                    markersize=REPLAY_MARKER_SIZE, **line_style)
        keys.append(_key_line(cam, line_style["color"], line_style["linestyle"], "o"))
    axes[1].set_ylim(-REPLAY_ZOOM, REPLAY_ZOOM)
    axes[0].set_title("Full Range")
    axes[1].set_title(f"Within +/- {REPLAY_ZOOM:g} Frames")
    for ax in axes:
        ax.set_ylabel("Error  (Frames)")
    axes[1].set_xlabel("Replay Time  (s Since the Window Start)")
    return keys + [_key_patch("+/- Half a Frame", MUTED, HALF_FRAME_ALPHA)]


class LiveReplayFigure:
    """A window that redraws the replay's camera errors after every estimate (interactive matplotlib).

    NOTE: it only draws in update, so between estimates (the replay's work) it does not respond.
    """

    def __init__(self):
        """Open the window, empty until the first update."""
        self._plt = style()
        self._plt.ion()
        self._fig, self._axes = self._plt.subplots(2, 1, sharex=True, figsize=(REPLAY_WIDTH, REPLAY_HEIGHT))
        self._plt.pause(LIVE_PAUSE)

    def update(self, history: ReplayHistory, injected: dict) -> None:
        """Redraw with every estimate so far, and let the window draw."""
        for ax in self._axes:
            ax.clear()
        for legend in list(self._fig.legends):
            legend.remove()
        _bottom_legend(self._fig, _draw_replay(self._axes, history, injected))
        self._fig.suptitle(f"Offset Error Over Replay Time, {history.times[-1]:.0f} s of Video",
                           x=TEXT_LEFT, ha="left")
        self._plt.pause(LIVE_PAUSE)

    def keep_open(self) -> None:
        """Leave interactive mode and block until the window is closed."""
        self._plt.ioff()
        self._plt.show()


def plot_replay(history: ReplayHistory, injected: dict, figure_path: str) -> None:
    """The convergence figure: each camera's error (frames) at every estimate, full and zoomed."""
    plt = style()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(REPLAY_WIDTH, REPLAY_HEIGHT))
    _finish(fig, plt, "Offset Error Over Replay Time", figure_path, _draw_replay(axes, history, injected))




#----------# REPEATED RUNS #----------#

def _draw_runs(ax: Axes, histories: list[ReplayHistory], seeds: list[int], values: list[np.ndarray]) -> list:
    """One line per run (values per estimate against replay time), each in its own colour -> legend keys."""
    keys = []
    for run, (history, seed, run_values) in enumerate(zip(histories, seeds, values)):
        line_style = camera_style(run)
        ax.plot(history.times, run_values, linewidth=TRACE_WIDTH, marker="o", markersize=REPLAY_MARKER_SIZE,
                **line_style)
        keys.append(_key_line(f"Seed {seed}", line_style["color"], line_style["linestyle"], "o"))
    ax.set_xlabel("Replay Time  (s Since the Window Start)")
    return keys


def plot_run_errors(histories: list[ReplayHistory], injected: list[dict], seeds: list[int], figure_path: str) -> None:
    """Each run's worst camera error (frames, log scale) at every estimate, against replay time."""
    plt = style()
    fig, ax = plt.subplots(figsize=(RUNS_WIDTH, RUNS_HEIGHT))
    worst = [np.where(np.isfinite(errors), errors, np.nan)                          # unsolved: not drawn
             for errors in (worst_errors(history, run_injected) for history, run_injected in zip(histories, injected))]
    keys = _draw_runs(ax, histories, seeds, worst)
    ax.axhline(HALF_FRAME, color=MUTED, linestyle=TRUTH_DASH, linewidth=TRUTH_WIDTH)
    ax.set_yscale("log")
    ax.set_ylabel("Worst Error  (Frames)")
    _finish(fig, plt, "Worst Offset Error Over Replay Time", figure_path,
            keys + [_key_line("Half a Frame", MUTED, TRUTH_DASH)])


def plot_run_compute(histories: list[ReplayHistory], seeds: list[int], figure_path: str) -> None:
    """Each run's compute per estimate (s) against replay time, with the real-time budget (one chunk per update)."""
    plt = style()
    fig, ax = plt.subplots(figsize=(RUNS_WIDTH, RUNS_HEIGHT))
    keys = _draw_runs(ax, histories, seeds, [history.work_seconds for history in histories])
    ax.axhline(UPDATE_INTERVAL, color=MUTED, linestyle=TRUTH_DASH, linewidth=TRUTH_WIDTH)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Compute per Estimate  (s)")
    _finish(fig, plt, "Compute per Estimate", figure_path, keys + [_key_line("Real Time", MUTED, TRUTH_DASH)])
