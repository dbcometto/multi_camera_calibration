"""Printed reports of the check scripts (every report also goes to the script's results/*.txt)."""
import numpy as np
from tqdm import tqdm

from temporal.scripts.helpers.analysis import (
    blank_runs, holdout_rms, offset_ms, pair_offset_frames, runner_up, track_lengths, true_offsets_frames)
from temporal.timing_pipeline.step0_data.loader import (
    MS_PER_S, Camera, VideoInfo, load_calibration, probe_video, undistort_points)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines
from temporal.timing_pipeline.step3_association.association import PEAK_EXCLUSION, AssociationSettings, PairOffset
from temporal.timing_pipeline.step3_association.geometry import MIN_MOTION, moving_track_ids, viewing_angle
from temporal.timing_pipeline.step4_offsets.offsets import OffsetSettings, OffsetSolution, score_offsets


#========================================#
# CONFIG
#========================================#

N_UNDISTORT_REPORT = 3      # cameras shown in the undistortion report
HIGH_PERCENTILE = 95        # %; the upper statistic reported next to medians
NEAR_FRAMES = 1             # frames; a peak this close to the truth counts as near






#========================================#
# DATA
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
    print("\nVideos (frame counts are decoded once, then cached in temporal/cache):")
    infos = {cam: probe_video(path, progress=True)
             for cam, path in tqdm(paths.items(), desc="Probing videos", unit=" cam", leave=False)}
    for cam, info in infos.items():
        print(f"  {cam}  {info.fps:.3f} fps  {info.width}x{info.height}  "
              f"{info.n_decoded} frames ({info.n_decoded / info.fps:.1f} s)")
    return infos


def report_checks(n_common: int, fps: float) -> None:
    """Print that the load checks passed, and the common window."""
    print(f"  checks passed; common window = {n_common} frames ({n_common / fps:.1f} s)")


def report_offsets(injected: dict, windows: dict[str, dict[str, int]], start_time: float,
                   duration: float) -> None:
    """Print each camera's injected offset, start frame and decoded file frames."""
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

def report_tracks(tracks: dict[str, Tracks], from_cache: dict[str, bool],
                  settings: TrackSettings) -> None:
    """Print each camera's track counts, lengths, rejections, blanks and the blank runs that cut tracks."""
    print(f"\nTracks per camera (length in observations; blank runs over {settings.max_bridge} "
          "frames cut every track):")
    for cam, camera_tracks in tracks.items():
        lengths = track_lengths(camera_tracks)
        n_cut = int(np.count_nonzero(blank_runs(camera_tracks) > settings.max_bridge))
        source = "cached" if from_cache[cam] else "tracked"
        print(f"  {cam}  {len(lengths):6d} tracks  {len(camera_tracks.k):8d} obs  "
              f"length median {np.median(lengths):5.0f} max {lengths.max():5d}  "
              f"rejected {camera_tracks.n_rejected:6d}  "
              f"blanks {len(camera_tracks.blank_k):3d}  runs cut {n_cut:2d}  ({source})")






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

def report_scan(results: dict[tuple[str, str], PairOffset], from_cache: dict[tuple[str, str], bool],
                n_associations: dict[tuple[str, str], int], injected: dict, cameras: dict[str, Camera],
                settings: AssociationSettings) -> None:
    """Print per pair: moving tracks, the true and found offset, the peak's strength and runner-up, associations.

    n_associations: consistent track pairs at each pair's peak (from associations_at).
    """
    allowance = (f" + j's speed x {settings.grid_step / 2:g} frame" if settings.speed_allowance else "")
    print(f"\nPairwise offsets (every moving track of i against every moving track of j at each offset; "
          f"passes under {settings.epipolar_tolerance:g} px{allowance};\n"
          f"  consistent = passes at >= {settings.min_overlap} frames and at half the frames both span; "
          f"every {settings.frame_stride} frame(s) of i evaluated; offsets in frames, s_j - s_i).\n"
          "  strength = peak votes / mean votes (1 = flat).  runner-up = the second local peak (none within "
          f"{PEAK_EXCLUSION} frames of a stronger one), and its votes as a share of the peak's.\n"
          "  moving = tracks moving >= "
          f"{settings.min_motion:g} px in the scanned frames: a busier pair has more accidental passes, so a higher floor.")
    print(f"  {'pair':11s}  angle  moving i  moving j   true   peak  error  strength   runner-up  associations")
    errors = []
    for (cam_i, cam_j), result in results.items():
        true_frames = pair_offset_frames(injected, cam_i, cam_j)
        errors.append(result.peak_frames - true_frames)
        second, ratio = runner_up(result)
        source = "  (cached)" if from_cache[(cam_i, cam_j)] else ""
        print(f"  {cam_i}-{cam_j}  {viewing_angle(cameras[cam_i], cameras[cam_j]):4.0f}d  {result.n_moving_i:8d}  "
              f"{result.n_moving_j:8d}  {true_frames:+5d}  {result.peak_frames:+5d}  {errors[-1]:+5d}  "
              f"{result.strength:8.1f}  {second:+4d} {ratio:4.0%}  {n_associations[(cam_i, cam_j)]:12d}{source}")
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
                     closures: dict[tuple[str, str, str], int], settings: OffsetSettings) -> None:
    """Print how each pair fits the solution, against the truth, with its triangle closures, then a summary.

    closures: from triangle_closures (a diagnostic; the solve does not use them).
    """
    tolerance = settings.agreement_tolerance                                    # frames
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






