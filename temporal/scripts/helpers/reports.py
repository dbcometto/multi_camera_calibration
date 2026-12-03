"""Printed reports of the check scripts (every report also goes to the script's results/*.txt)."""
import numpy as np
from tqdm import tqdm

from temporal.scripts.helpers.analysis import (
    EPIPOLAR_TOLERANCE, MIN_MOTION, TRACK_COUNT_PERCENTILE, PairEvaluation, RunSummary, blank_runs,
    described_share, holdout_rms, moving_track_ids, offset_ms, pareto_front, track_lengths)
from temporal.timing_pipeline.step0_data.loader import (
    Camera, VideoInfo, load_calibration, probe_video, undistort_points)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines
from temporal.timing_pipeline.step3_association.association import viewing_angle
from temporal.timing_pipeline.step3_association.descriptors import Descriptors, DescriptorSettings


#========================================#
# CONFIG
#========================================#

N_UNDISTORT_REPORT = 3      # cameras shown in the undistortion report
HIGH_PERCENTILE = 95        # %; the upper statistic reported next to medians
VOTE_BUCKETS = (1, 2, 3, 4) # votes per candidate reported apart; the last bucket holds this many or more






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

def report_descriptors(tracks: dict[str, Tracks], descriptors: dict[str, Descriptors],
                       from_cache: dict[str, bool], settings: DescriptorSettings) -> None:
    """Print each camera's keypoints, attachments, and how many tracks got a descriptor."""
    print(f"\nDescriptors per camera (SIFT every {settings.detect_stride} frames at downscale "
          f"{settings.downscale}; a track asks at its "
          f"start, after moving {settings.describe_distance:g} px, or after {settings.max_describe_gap} "
          f"frames; attached within {settings.attach_radius:g} keypoint sizes):")
    for cam, camera_descriptors in descriptors.items():
        track_share, observation_share = described_share(tracks[cam], camera_descriptors)
        n_keypoints, n_attachments = len(camera_descriptors.k), len(camera_descriptors.track_id)
        source = "cached" if from_cache[cam] else "made"
        print(f"  {cam}  {n_keypoints:7d} keypoints  {n_attachments:7d} attachments "
              f"({n_attachments / max(n_keypoints, 1):.2f} per keypoint)  "
              f"tracks described {track_share:6.1%}  holding {observation_share:6.1%} of obs  ({source})")


def _vote_bucket(votes: np.ndarray) -> np.ndarray:
    """Index into VOTE_BUCKETS of each candidate's votes (the last bucket is open-ended)."""
    return np.searchsorted(VOTE_BUCKETS, np.minimum(votes, VOTE_BUCKETS[-1]))


def report_candidates(evaluations: dict[str, dict[tuple[str, str], PairEvaluation]],
                      cameras: dict[str, Camera]) -> None:
    """Print per pair, for each transfer setting: candidates, recall and consistent share; then by votes.

    evaluations: {setting label: {(cam_i, cam_j): PairEvaluation}}, every setting over the same pairs.
    """
    labels = list(evaluations)
    pairs = list(evaluations[labels[0]])
    print(f"\nCandidates per camera pair (judged at the injected offset: consistent = median epipolar "
          f"distance < {EPIPOLAR_TOLERANCE:g} px).\n"
          "  recall = share of camera i's moving tracks with a consistent candidate (relative: "
          "includes tracks j cannot see)\n"
          "  consistent = share of candidates that are consistent (an UPPER BOUND on precision: "
          "wrong matches along the epipolar line pass)")
    header = "".join(f" | {label:>10s}: candidates  recall  consistent" for label in labels)
    print(f"  {'pair':11s}  angle  kp matches{header}")
    for pair in pairs:
        cam_i, cam_j = pair
        columns = ""
        for label in labels:
            evaluation = evaluations[label][pair]
            consistent_share = np.mean(evaluation.consistent) if len(evaluation.consistent) > 0 else np.nan
            columns += (f" | {'':10s}  {len(evaluation.consistent):10d}  {evaluation.recall:6.1%}  "
                        f"{consistent_share:10.1%}")
        angle = viewing_angle(cameras[cam_i], cameras[cam_j])          # deg
        n_matches = evaluations[labels[0]][pair].candidates.n_keypoint_matches
        print(f"  {cam_i}-{cam_j}  {angle:4.0f}d  {n_matches:10d}{columns}")

    # Consistent share by votes, over all pairs
    print("\nConsistent share by votes (all pairs; upper bound on precision):")
    for label in labels:
        votes = np.concatenate([evaluation.candidates.votes for evaluation in evaluations[label].values()])
        consistent = np.concatenate([evaluation.consistent for evaluation in evaluations[label].values()])
        buckets = _vote_bucket(votes)
        columns = ""
        for index, bucket_votes in enumerate(VOTE_BUCKETS):
            name = f"{bucket_votes}+" if index == len(VOTE_BUCKETS) - 1 else f"{bucket_votes}"
            in_bucket = buckets == index
            share = np.mean(consistent[in_bucket]) if in_bucket.any() else np.nan
            columns += f"  votes {name:2s}: {np.count_nonzero(in_bucket):8d} at {share:6.1%}"
        print(f"  {label:>10s}{columns}")






#========================================#
# TUNING
#========================================#

def report_ceiling(oracle: dict[tuple[str, str], PairEvaluation], baseline: dict[tuple[str, str], PairEvaluation],
                   per_track: dict[tuple[str, str], tuple[float, float]], cameras: dict[str, Camera]) -> None:
    """Print per pair the baseline's recall against the geometry-only oracle's (the ceiling), with inflation checks.

    per_track: (median, upper percentile) of the oracle's consistent candidates per moving track.
    """
    print(f"\nRecall ceiling: geometry-only oracle at the injected offset (appearance ignored; < "
          f"{EPIPOLAR_TOLERANCE:g} px).\n"
          "  recall = share of camera i's moving tracks with a consistent candidate; 'moving' counts only "
          "candidates to camera j's moving tracks\n"
          "  per track = the oracle's consistent candidates per moving track (median / "
          f"p{TRACK_COUNT_PERCENTILE}): dozens mean accidental passes inflate the ceiling")
    print(f"  {'pair':11s}  angle | baseline: recall  moving | oracle: recall  moving  candidates  per track")
    for pair, oracle_evaluation in oracle.items():
        cam_i, cam_j = pair
        median, upper = per_track[pair]
        print(f"  {cam_i}-{cam_j}  {viewing_angle(cameras[cam_i], cameras[cam_j]):4.0f}d |"
              f"           {baseline[pair].recall:6.1%}  {baseline[pair].recall_moving:6.1%} |"
              f"         {oracle_evaluation.recall:6.1%}  {oracle_evaluation.recall_moving:6.1%}"
              f"  {np.count_nonzero(oracle_evaluation.consistent):10d}  {median:4.0f} / {upper:4.0f}")
    print(f"  {'mean':11s}       |"
          f"           {np.nanmean([evaluation.recall for evaluation in baseline.values()]):6.1%}"
          f"  {np.nanmean([evaluation.recall_moving for evaluation in baseline.values()]):6.1%} |"
          f"         {np.nanmean([evaluation.recall for evaluation in oracle.values()]):6.1%}"
          f"  {np.nanmean([evaluation.recall_moving for evaluation in oracle.values()]):6.1%}")


def report_sweep(summaries: list[RunSummary]) -> None:
    """Print one row per sweep run, marking the Pareto front of recall against candidate count."""
    recall = np.array([summary.recall for summary in summaries])
    recall_moving = np.array([summary.recall_moving for summary in summaries])
    candidates = np.array([summary.n_candidates for summary in summaries])
    front = pareto_front(recall, candidates)
    front_moving = pareto_front(recall_moving, candidates)
    print("\nSweep (one lever at a time; recall is the mean over pairs; P = Pareto front: no other run has "
          "both higher recall and fewer candidates,\n  first for recall, then for recall counting only "
          "candidates to camera j's moving tracks):")
    print(f"  {'run':20s}  keypoints  described  candidates  recall  moving  consistent  P  P")
    for summary, on_front, on_front_moving in zip(summaries, front, front_moving):
        print(f"  {summary.name:20s}  {summary.n_keypoints:9d}  {summary.described:9.1%}  "
              f"{summary.n_candidates:10d}  {summary.recall:6.1%}  {summary.recall_moving:6.1%}  "
              f"{summary.consistent:10.1%}  {'*' if on_front else ' '}  {'*' if on_front_moving else ' '}")
