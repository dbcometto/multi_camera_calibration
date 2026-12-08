"""Printed reports of the plot scripts (every report also goes to the script's results/<name>/report.txt)."""
import numpy as np

from temporal.scripts.helpers.analysis import (
    SETTLE_TOLERANCE, ReplayHistory, ReplaySummary, blank_runs, holdout_rms, offset_ms, pair_offset_frames,
    replay_errors, runner_up, track_lengths, true_offsets_frames)
from temporal.timing_pipeline.step0_data.loader import MS_PER_S, Camera, VideoInfo, undistort_points
from temporal.timing_pipeline.step1_tracks.tracker import MAX_BRIDGE, Tracks
from temporal.timing_pipeline.step2_splines.splines import Splines
from temporal.timing_pipeline.step3_association.association import (
    EPIPOLAR_TOLERANCE, FRAME_STRIDE, GRID_STEP, MIN_OVERLAP, PEAK_EXCLUSION, SPEED_ALLOWANCE, PairOffset)
from temporal.timing_pipeline.step3_association.geometry import MIN_MOTION, moving_track_ids, viewing_angle
from temporal.timing_pipeline.step4_offsets.offsets import AGREEMENT_TOLERANCE, OffsetSolution, score_offsets
from temporal.timing_pipeline.step5_replay.replay import NARROW_REACH, UPDATE_INTERVAL


#========================================#
# CONFIG
#========================================#

N_UNDISTORT_REPORT = 3      # cameras shown in the undistortion report
HIGH_PERCENTILE = 95        # %; the upper statistic reported next to medians
NEAR_FRAMES = 1             # frames; a peak this close to the truth counts as near
LABEL_WIDTH = 9             # characters of the replay-runs table's first column (seed or statistic)
WIDE_COLUMN = 7             # characters; the narrowest number column of the replay-runs table
STD_MIN_VALUES = 2          # runs with a finite value the sample std over the runs needs






#========================================#
# DATA
#========================================#

def report_cameras(cameras: dict[str, Camera]) -> None:
    """Print each camera's pose source and centre."""
    print("Cameras:")
    for camera in cameras.values():
        x, y, z = camera.center     # cm
        print(f"  {camera.name}  pose={camera.pose_source}  "
              f"centre=({x:7.1f}, {y:7.1f}, {z:7.1f}) cm")


def report_videos(infos: dict[str, VideoInfo]) -> None:
    """Print every video's fps, size and decoded frame count."""
    print("\nVideos (frame counts by decoding):")
    for cam, info in infos.items():
        print(f"  {cam}  {info.fps:.3f} fps  {info.width}x{info.height}  "
              f"{info.n_decoded} frames ({info.n_decoded / info.fps:.1f} s)")


def report_checks(n_common: int, fps: float) -> None:
    """Print that the load checks passed, and the common window."""
    print(f"  checks passed; common window = {n_common} frames ({n_common / fps:.1f} s)")


def report_offsets(injected: dict, windows: dict[str, dict[str, int]], start_time: float, fps: float) -> None:
    """Print each camera's injected offset, start frame and decoded file frames."""
    duration = next(iter(windows.values()))["n"] / fps     # s; every window has the same length
    print(f"\nInjected offsets ({injected['convention']}), window "
          f"{start_time:.2f}-{start_time + duration:.2f} s local time:")
    for cam, window in windows.items():
        first = window["start"] + window["skip"]    # file frame
        print(f"  {cam}  s={offset_ms(injected, cam):+7.1f} ms  start={window['start']:+4d}  "
              f"file frames {first}-{first + window['n'] - 1}")


def report_blanks(signals: dict[str, tuple]) -> None:
    """Print the blank filler frames each camera had in its window (from motion_energy)."""
    blanks = {cam: signal[2] for cam, signal in signals.items() if signal[2]}
    print(f"  blank filler frames in the window: {blanks or 'none'}")


def report_undistortion(cameras: list[Camera], infos: dict[str, VideoInfo]) -> None:
    """Print how far undistortion moves the principal point (should be 0) and the corners.

    Only the first N_UNDISTORT_REPORT cameras, to keep the report short.
    """
    print("\nUndistortion (points only):")
    for camera in cameras[:N_UNDISTORT_REPORT]:
        width, height = infos[camera.name].width, infos[camera.name].height     # px
        principal_point = camera.K[:2, 2]
        corners = [[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]]
        points = np.array([principal_point, *corners])
        moved = np.linalg.norm(undistort_points(points, camera) - points, axis=1)   # px
        print(f"  {camera.name}  principal point moves {moved[0]:.4f} px, "
              f"corners move {moved[1:].min():.1f}-{moved[1:].max():.1f} px")






#========================================#
# TRACKS
#========================================#

def report_tracks(tracks: dict[str, Tracks]) -> None:
    """Print each camera's track counts, lengths, rejections, blanks and the blank runs that cut tracks."""
    print(f"\nTracks per camera (length in observations; blank runs over {MAX_BRIDGE} frames cut every track):")
    for cam, camera_tracks in tracks.items():
        lengths = track_lengths(camera_tracks)
        n_cut = int(np.count_nonzero(blank_runs(camera_tracks) > MAX_BRIDGE))
        print(f"  {cam}  {len(lengths):6d} tracks  {len(camera_tracks.k):8d} obs  "
              f"length median {np.median(lengths):5.0f} max {lengths.max():5d}  "
              f"rejected {camera_tracks.n_rejected:6d}  "
              f"blanks {len(camera_tracks.blank_k):3d}  runs cut {n_cut:2d}")






#========================================#
# SPLINES
#========================================#

def report_splines(tracks: dict[str, Tracks], splines: dict[str, Splines], knot_spacing: int) -> None:
    """Print per-camera spline counts, and the fit and held-out errors of moving tracks."""
    # NOTE: ASCII only (">=", not the symbol): the Windows console cannot print every character
    print(f"\nSplines per camera (knots at least {knot_spacing} frames apart; errors over tracks "
          f"moving >= {MIN_MOTION:.0f} px, median / p{HIGH_PERCENTILE}, px):")
    for cam, camera_splines in splines.items():
        n_tracks = len(np.unique(tracks[cam].track_id))
        moving = np.intersect1d(moving_track_ids(tracks[cam]), camera_splines.track_id)
        fit_rms = camera_splines.fit_rms[np.isin(camera_splines.track_id, moving)]
        held_out = holdout_rms(tracks[cam], moving, knot_spacing)
        print(f"  {cam}  {len(camera_splines.track_id):6d} fitted  "
              f"{n_tracks - len(camera_splines.track_id):5d} short  "
              f"{len(camera_splines.coefficients):7d} intervals  {len(moving):5d} moving  "
              f"fit RMS {np.median(fit_rms):5.2f} / {np.percentile(fit_rms, HIGH_PERCENTILE):5.2f}  "
              f"held-out {np.median(held_out):5.2f} / {np.percentile(held_out, HIGH_PERCENTILE):5.2f}")







#========================================#
# ASSOCIATION
#========================================#

def report_scan(results: dict[tuple[str, str], PairOffset], n_associations: dict[tuple[str, str], int],
                injected: dict, cameras: dict[str, Camera]) -> None:
    """Print per pair: moving tracks, the true and found offset, the peak's strength and runner-up, associations.

    n_associations: consistent track pairs at each pair's peak (from associations_at).
    """
    allowance = f" + j's speed x {GRID_STEP / 2:g} frame" if SPEED_ALLOWANCE else ""
    print(f"\nPairwise offsets (every moving track of i against every moving track of j at each offset; "
          f"passes under {EPIPOLAR_TOLERANCE:g} px{allowance};\n"
          f"  consistent = passes at >= {MIN_OVERLAP} frames and at half the frames both span; "
          f"every {FRAME_STRIDE} frame(s) of i evaluated; offsets in frames, s_j - s_i).\n"
          "  strength = peak votes / mean votes (1 = flat).  runner-up = the second local peak (none within "
          f"{PEAK_EXCLUSION} frames of a stronger one), and its votes as a share of the peak's.\n"
          "  moving = tracks moving >= "
          f"{MIN_MOTION:g} px in the scanned frames: a busier pair has more accidental passes, so a higher floor.")
    print(f"  {'pair':11s}  angle  moving i  moving j   true   peak  error  strength   runner-up  associations")
    errors = []
    for (cam_i, cam_j), result in results.items():
        true_frames = pair_offset_frames(injected, cam_i, cam_j)
        errors.append(result.peak_frames - true_frames)
        second, ratio = runner_up(result)
        print(f"  {cam_i}-{cam_j}  {viewing_angle(cameras[cam_i], cameras[cam_j]):4.0f}d  {result.n_moving_i:8d}  "
              f"{result.n_moving_j:8d}  {true_frames:+5d}  {result.peak_frames:+5d}  {errors[-1]:+5d}  "
              f"{result.strength:8.1f}  {second:+4d} {ratio:4.0%}  {n_associations[(cam_i, cam_j)]:12d}")
    errors = np.abs(np.array(errors))
    print(f"  {np.count_nonzero(errors == 0)} of {len(errors)} pairs exact, "
          f"{np.count_nonzero(errors <= NEAR_FRAMES)} within {NEAR_FRAMES} frame")


def report_grid_test(runs: dict[str, dict[tuple[str, str], PairOffset]], injected: dict) -> None:
    """Print per pair and per run (label -> results over the same pairs): the peak, its error and strength."""
    labels = list(runs)
    print("\nGrid mismatch test (pairs with an odd true offset; on even offsets only, the truth sits a full "
          "frame from the nearest grid point,\n  harsher than the half-frame worst case of a real 1-frame grid; "
          "with even offsets, an error of +/-1 frame is the best possible):")
    label_width = max(len(label) for label in labels)
    print(f"  {'pair':11s}   true  {'grid':{label_width}s}   peak  error  strength")
    for pair in runs[labels[0]]:
        true_frames = pair_offset_frames(injected, *pair)
        for index, label in enumerate(labels):
            result = runs[label][pair]
            pair_column = f"{pair[0]}-{pair[1]}  {true_frames:+5d}" if index == 0 else " " * 18
            print(f"  {pair_column}  {label:{label_width}s}  {result.peak_frames:+5d}  "
                  f"{result.peak_frames - true_frames:+5d}  {result.strength:8.1f}")







#========================================#
# OFFSETS
#========================================#

def _report_errors(label: str, errors: np.ndarray, fps: float) -> None:
    """Print the largest and RMS camera error (frames and ms), and how many cameras were left unsolved."""
    solved = errors[np.isfinite(errors)]
    unsolved = f", {len(errors) - len(solved)} unsolved" if len(solved) < len(errors) else ""
    if len(solved) == 0:
        print(f"  {label}: no camera solved")
    else:
        largest, rms = np.max(np.abs(solved)), np.sqrt(np.mean(solved ** 2))   # frames
        print(f"  {label}: largest error {largest:.2f} frames ({largest / fps * MS_PER_S:.1f} ms), "
              f"RMS {rms:.2f} frames ({rms / fps * MS_PER_S:.1f} ms) over {len(solved)} cameras{unsolved}")


def report_camera_offsets(solution: OffsetSolution, baseline: dict[str, float], injected: dict) -> None:
    """Print each camera's true, plain and solved offset (frames), the solved error, and its kept pairs.

    baseline: plain least squares on every pair's top peak (fit_offsets), for comparison.
    """
    cams = solution.cams
    truth = true_offsets_frames(injected, cams)
    print(f"\nCamera offsets (frames, relative to {cams[0]}; plain = least squares on every top peak, weighted by "
          "strength;\n  solved = RANSAC over spanning trees, scored on the vote curves, then the weighted refit):")
    print("  camera   true    plain   solved   error  error ms  pairs kept")
    for cam in cams:
        touching = [fit for pair, fit in solution.pairs.items() if cam in pair]
        error = solution.offsets_frames[cam] - truth[cam]                       # frames
        print(f"  {cam}  {truth[cam]:+5.0f}  {baseline[cam]:+7.2f}  {solution.offsets_frames[cam]:+7.2f}  "
              f"{error:+6.2f}  {error / solution.fps * MS_PER_S:+8.1f}  "
              f"{sum(fit.kept for fit in touching):4d} of {len(touching)}")
    others = cams[1:]               # the reference is exact by definition
    _report_errors("solved", np.array([solution.offsets_frames[cam] - truth[cam] for cam in others]), solution.fps)
    _report_errors("plain ", np.array([baseline[cam] - truth[cam] for cam in others]), solution.fps)


def report_pair_fits(solution: OffsetSolution, results: dict[tuple[str, str], PairOffset], injected: dict,
                     closures: dict[tuple[str, str, str], int]) -> None:
    """Print how each pair fits the solution, against the truth, with its triangle closures, then a summary.

    closures: from triangle_closures (a diagnostic; the solve does not use them).
    """
    tolerance = AGREEMENT_TOLERANCE                                             # frames
    print(f"\nPairs in the solution (frames, s_j - s_i; used = the candidate peak nearest the best hypothesis, "
          f"kept if within {tolerance:g} frames;\n  strength = the used peak's votes / mean votes (its weight); "
          "score = votes / mean votes at the solution; residual = used - solved;\n"
          f"  near truth = used peak within {tolerance:g} frames of the true offset; triangles = top-peak loops "
          f"closing within {tolerance:g} frames, of those the pair is in):")
    print("  pair          true    top   used  status    strength  score  residual  near truth  triangles")
    rejected_bad, rejected_good, lower_right, lower_wrong = 0, 0, 0, 0
    for pair, fit in solution.pairs.items():
        true_frames = pair_offset_frames(injected, *pair)
        near_truth = abs(fit.peak - true_frames) <= tolerance
        triangles = [closure for triangle, closure in closures.items() if set(pair) <= set(triangle)]
        n_closed = sum(abs(closure) <= tolerance for closure in triangles)
        status = "rejected" if not fit.kept else ("top" if fit.rank == 0 else f"rank {fit.rank}")
        print(f"  {pair[0]}-{pair[1]}  {true_frames:+5d}  {results[pair].peak_frames:+5d}  {fit.peak:+5d}  "
              f"{status:8s}  {fit.strength:8.1f}  {fit.curve_score:5.1f}  {fit.residual:+8.2f}  "
              f"{'yes' if near_truth else 'no':>10s}  {n_closed:4d} of {len(triangles)}")
        if not fit.kept:
            rejected_bad += not near_truth
            rejected_good += near_truth
        elif fit.rank > 0:
            lower_right += near_truth
            lower_wrong += not near_truth

    # Summary
    n_kept = sum(fit.kept for fit in solution.pairs.values())
    truth_score = score_offsets(results, true_offsets_frames(injected, solution.cams))
    n_closing = sum(abs(closure) <= tolerance for closure in closures.values())
    print(f"  kept {n_kept} of {len(solution.pairs)} pairs; rejected {rejected_bad} with the top peak off the truth, "
          f"{rejected_good} near it; kept at a lower peak {lower_right} near the truth, {lower_wrong} off it")
    moved = [f"{cam} {solution.ransac_offsets[cam]:+.0f} -> {round(solution.offsets_frames[cam]):+d}"
             for cam in solution.cams if np.isfinite(solution.ransac_offsets[cam])
             and abs(solution.offsets_frames[cam] - solution.ransac_offsets[cam]) > tolerance]
    print(f"  curve score: best tree {solution.ransac_score:.1f}, after the ascent {solution.score:.1f}, "
          f"at the true offsets {truth_score:.1f} (about 1 per pair is the chance floor)")
    print(f"  moved by the ascent (more than {tolerance:g} frames from the best tree): {', '.join(moved) or 'none'}")
    print(f"  triangles: {n_closing} of {len(closures)} close within {tolerance:g} frames on the top peaks")







#========================================#
# REPLAY
#========================================#

def report_replay_table(history: ReplayHistory, injected: dict) -> None:
    """Print one row per replay estimate: time, compute, scan, each camera's error (frames), worst, RMS, pairs kept."""
    errors = replay_errors(history, injected)[:, 1:]                                # frames, the reference left out
    print(f"\nEstimates, one per {UPDATE_INTERVAL:g} s of video, from the frames seen so far (time: s since the window "
          "start;\n  work: s of compute since the previous estimate; scan: every offset, or narrowed near the "
          f"estimate (+/-{NARROW_REACH} frames);\n  each camera's error = estimate - truth, frames):")
    print("   time  chunks  work s    scan  " + "  ".join(f"{cam:>6s}" for cam in history.cams[1:])
          + "   worst    RMS  pairs kept")
    for index, row in enumerate(errors):
        solved = np.abs(row[np.isfinite(row)])
        worst, rms = (np.max(solved), np.sqrt(np.mean(solved ** 2))) if len(solved) > 0 else (np.nan, np.nan)
        scan = "narrow" if history.narrowed[index] else "all"
        print(f"  {history.times[index]:5.1f}  {index + 1:6d}  {history.work_seconds[index]:6.1f}  {scan:>6s}  "
              + "  ".join(f"{error:+6.2f}" for error in row)
              + f"  {worst:6.2f}  {rms:5.2f}  {history.n_kept[index]:4d} of {len(history.pairs)}")


def _finite_statistic(statistic, values: np.ndarray, min_values: int) -> float:
    """A statistic over the finite values only (NaN if there are fewer than min_values)."""
    finite = values[np.isfinite(values)]
    return float(statistic(finite)) if len(finite) >= min_values else np.nan


def report_replay_runs(seeds: list[int], summaries: list[ReplaySummary], fps: float) -> None:
    """Print one row per replay run (accuracy at the last estimate, settle and lock times, compute), then the
    mean, standard deviation, minimum and maximum of each column over the runs (NaN entries left out)."""
    columns = [  # (header, decimals, value of a summary)
        ("estimates", 0, lambda summary: summary.n_estimates),
        ("worst", 2, lambda summary: summary.worst_error),
        ("worst ms", 1, lambda summary: summary.worst_error / fps * MS_PER_S),
        ("RMS", 2, lambda summary: summary.rms_error),
        ("settled s", 1, lambda summary: summary.settle_time),
        ("locked s", 1, lambda summary: summary.lock_time),
        ("kept", 0, lambda summary: summary.n_kept),
        ("first s", 1, lambda summary: summary.first_compute),
        ("mean s", 1, lambda summary: summary.mean_compute),
        ("max s", 1, lambda summary: summary.max_compute),
        ("total s", 0, lambda summary: summary.total_compute),
        ("x real", 1, lambda summary: summary.real_time_factor)]
    values = np.array([[value(summary) for _, _, value in columns] for summary in summaries], dtype=float)
    statistics = [  # (label, statistic, finite values it needs); the sample std needs two
        ("mean", np.mean, 1), ("std", lambda finite: np.std(finite, ddof=1), STD_MIN_VALUES),
        ("min", np.min, 1), ("max", np.max, 1)]

    print(f"\n{len(summaries)} replay runs, one injected-offset draw (seed) each, the same video window:\n"
          "  worst / RMS: the last estimate's errors over the cameras after the reference (frames; worst also in ms);\n"
          f"  settled: s since the window start from which every error stays within {SETTLE_TOLERANCE:g} frame;"
          " locked: the first narrowed estimate (- = never);\n"
          f"  kept: pairs kept by the last estimate (of {summaries[0].n_pairs}); compute: the first estimate "
          "(with the tracking warm-up), the mean and max of the later ones, the total,\n"
          "  and x real = total compute / s of video replayed (1 = real time)")
    widths = [max(len(header), WIDE_COLUMN) for header, _, _ in columns]
    print("  " + f"{'seed':>{LABEL_WIDTH}s}" + "".join(f"  {header:>{width}s}" for (header, _, _), width in
                                                       zip(columns, widths)))

    def print_row(label: str, row: np.ndarray) -> None:
        """One table row; NaN prints as -."""
        cells = [f"{value:{width}.{decimals}f}" if np.isfinite(value) else f"{'-':>{width}s}"
                 for value, (_, decimals, _), width in zip(row, columns, widths)]
        print("  " + f"{label:>{LABEL_WIDTH}s}" + "".join(f"  {cell}" for cell in cells))

    for seed, row in zip(seeds, values):
        print_row(str(seed), row)
    print()
    for label, statistic, min_values in statistics:
        print_row(label, np.array([_finite_statistic(statistic, column, min_values) for column in values.T]))






