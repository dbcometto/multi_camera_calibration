"""Printed reports of the check scripts (every report also goes to the script's results/*.txt)."""
import numpy as np
from tqdm import tqdm

from temporal.scripts.helpers.analysis import (
    MIN_MOTION, blank_runs, holdout_rms, moving_track_ids, offset_ms, track_lengths)
from temporal.timing_pipeline.step0_data.loader import (
    Camera, VideoInfo, load_calibration, probe_video, undistort_points)
from temporal.timing_pipeline.step1_tracks.tracker import Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines


#========================================#
# CONFIG
#========================================#

N_UNDISTORT_REPORT = 3      # cameras shown in the undistortion report
HIGH_PERCENTILE = 95        # %; the upper statistic reported next to medians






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
