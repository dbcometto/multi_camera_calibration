"""Computations behind the check scripts' reports and figures (no printing, no plotting)."""
import os

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import MS_PER_S, is_blank, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import Tracks
from temporal.timing_pipeline.step2_splines.splines import MIN_SPLINE_SAMPLES, Splines, fit_track, spline_rms
from temporal.timing_pipeline.step3_association.association import PairOffset


#========================================#
# CONFIG
#========================================#

#----------# DATA #----------#

MOTION_SCALE = 0.25         # image scale before frame differencing (speed, and less noise)


#----------# TRACKS #----------#

OVERLAY_TIME = 5.0          # s after the window start; the frame shown in the track overlay
TRAIL_FRAMES = 30           # frames of history drawn behind each live track


#----------# SPLINES #----------#

HOLDOUT_EVERY = 4           # hide one sample in this many for the held-out test
HOLDOUT_PHASE = HOLDOUT_EVERY // 2  # which one, so the first sample always stays
EXAMPLE_DURATION = 1.0      # s of each example track shown


#----------# ASSOCIATION #----------#

PEAK_EXCLUSION = 3          # frames each side of the peak left out when looking for the runner-up






#========================================#
# DATA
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
# TRACKS
#========================================#

def track_lengths(tracks: Tracks) -> np.ndarray:
    """Observations per track."""
    return np.unique(tracks.track_id, return_counts=True)[1]


def blank_runs(tracks: Tracks) -> np.ndarray:
    """Length of every run of consecutive blank frames."""
    breaks = np.flatnonzero(np.diff(tracks.blank_k) != 1) + 1
    return np.array([len(run) for run in np.split(tracks.blank_k, breaks) if len(run) > 0], dtype=int)


def live_counts(tracks: Tracks, window: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Live tracks at every frame of the window -> (local times (s), counts; NaN on blank frames)."""
    k = window["skip"] + np.arange(window["n"])         # local frames
    counts = np.bincount(tracks.k - window["skip"], minlength=window["n"]).astype(float)
    counts[tracks.blank_k - window["skip"]] = np.nan    # blank: no observations, not a drop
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
# SPLINES
#========================================#

def holdout_rms(tracks: Tracks, track_ids: np.ndarray, knot_spacing: int) -> np.ndarray:
    """Per track: RMS error (px) at hidden samples of a spline refitted without them.

    Every HOLDOUT_EVERY-th sample strictly inside the track is hidden, so the refit
    never extrapolates. Tracks left with too few samples to fit are skipped.
    """
    wanted = set(track_ids.tolist())
    errors = []
    for rows in tracks.track_rows():
        index = np.arange(len(rows))
        hidden = (index % HOLDOUT_EVERY == HOLDOUT_PHASE) & (index < len(rows) - 1)
        if tracks.track_id[rows[0]] in wanted and len(rows) - hidden.sum() >= MIN_SPLINE_SAMPLES:
            k, points = tracks.k[rows], tracks.xy_undistorted[rows].astype(np.float64)
            spline = fit_track(k[~hidden], points[~hidden], tracks.fps, knot_spacing)
            errors.append(spline_rms(spline, k[hidden], points[hidden], tracks.fps))
    return np.array(errors)


def example_track(tracks: Tracks, splines: Splines) -> int:
    """Id of the fitted track, at least EXAMPLE_DURATION long, with the fastest median motion."""
    long_enough = splines.track_id[splines.t_last - splines.t_first >= EXAMPLE_DURATION]
    candidates = set(long_enough.tolist())
    best_id, best_speed = int(long_enough[0]), -np.inf      # px/frame
    for rows in tracks.track_rows():
        track_id = int(tracks.track_id[rows[0]])
        if track_id in candidates:
            steps = np.linalg.norm(np.diff(tracks.xy_undistorted[rows], axis=0), axis=1)
            speed = float(np.median(steps / np.diff(tracks.k[rows])))       # px/frame
            if speed > best_speed:
                best_id, best_speed = track_id, speed
    return best_id







#========================================#
# ASSOCIATION
#========================================#

def pair_offset(injected: dict, cam_i: str, cam_j: str) -> float:
    """Injected pair offset s_j - s_i (s): a point seen at local time t in i is at t + this in j."""
    return injected["offset_s"][cam_j] - injected["offset_s"][cam_i]


def pair_offset_frames(injected: dict, cam_i: str, cam_j: str) -> int:
    """Injected pair offset s_j - s_i in frames (whole: the loader injects whole frames)."""
    return int(round(pair_offset(injected, cam_i, cam_j) * injected["fps"]))


def runner_up(result: PairOffset, exclusion: int = PEAK_EXCLUSION) -> tuple[int, float]:
    """Strongest offset more than `exclusion` frames from the peak -> (offset in frames, its votes / the peak's).

    A ratio near 1 means a second peak: periodic motion (a walking stride) or accidental passes.
    """
    far = np.flatnonzero(np.abs(result.offsets - result.peak_frames) > exclusion)
    peak_votes = float(np.max(result.votes))
    if len(far) == 0 or peak_votes == 0:
        return 0, np.nan
    best = far[np.argmax(result.votes[far])]
    return int(result.offsets[best]), float(result.votes[best]) / peak_votes


def grid_test_pairs(pairs: list[tuple[str, str]], injected: dict, n_pairs: int) -> list[tuple[str, str]]:
    """The first n_pairs pairs whose injected offset is an odd number of frames (so between even grid points)."""
    odd = [(cam_i, cam_j) for cam_i, cam_j in pairs if pair_offset_frames(injected, cam_i, cam_j) % 2 == 1]
    return odd[:n_pairs]






