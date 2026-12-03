"""Computations behind the check scripts' reports and figures (no printing, no plotting)."""
import hashlib
import itertools
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import CACHE_DIR, MS_PER_S, is_blank, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import Tracks
from temporal.timing_pipeline.step2_splines.splines import MIN_SPLINE_SAMPLES, Splines, fit_track, spline_rms
from temporal.timing_pipeline.step3_association.association import PairOffset


#========================================#
# CONFIG
#========================================#

#----------# DATA #----------#

MOTION_SCALE = 0.25         # image scale before frame differencing (speed, and less noise)
MOTION_CACHE_DIR = os.path.join(CACHE_DIR, "motion")
MOTION_CACHE_NAME = "{seq}_{cam}_{key_hash}.npz"    # in MOTION_CACHE_DIR
KEY_HASH_LENGTH = 10        # hex characters of the key's hash in the file name


#----------# TRACKS #----------#

OVERLAY_TIME = 5.0          # s after the window start; the frame shown in the track overlay
TRAIL_FRAMES = 30           # frames of history drawn behind each live track


#----------# SPLINES #----------#

HOLDOUT_EVERY = 4           # hide one sample in this many for the held-out test
HOLDOUT_PHASE = HOLDOUT_EVERY // 2  # which one, so the first sample always stays
EXAMPLE_DURATION = 1.0      # s of each example track shown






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


def cached_motion_energy(seq: str, cam: str, path: str, window: dict[str, int],
                         scale: float = MOTION_SCALE) -> tuple[np.ndarray, np.ndarray, int]:
    """motion_energy, reused from MOTION_CACHE_DIR when the window and scale match (decoding takes ~3 s per camera)."""
    # NOTE: the code itself is not in the key: clear the cache after changing motion_energy
    key = json.dumps(dict(video=os.path.basename(path), window=window, scale=scale), sort_keys=True)
    key_hash = hashlib.sha1(key.encode()).hexdigest()[:KEY_HASH_LENGTH]
    cache_path = os.path.join(MOTION_CACHE_DIR, MOTION_CACHE_NAME.format(seq=seq, cam=cam, key_hash=key_hash))
    if os.path.exists(cache_path):
        with np.load(cache_path) as stored:
            if str(stored["key"]) == key:
                return stored["times"], stored["energy"], int(stored["n_blank"])
    times, energy, n_blank = motion_energy(path, window, scale)
    os.makedirs(MOTION_CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path, key=key, times=times, energy=energy, n_blank=n_blank)
    return times, energy, n_blank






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


def runner_up(result: PairOffset) -> tuple[int, float]:
    """Second candidate peak -> (offset in frames, its votes / the peak's); (0, NaN) if there is none.

    A ratio near 1 means a second peak: periodic motion (a walking stride), accidental passes,
    or the true offset narrowly beaten.
    """
    offsets, strengths = result.candidate_peaks()
    if len(offsets) < 2 or not strengths[0] > 0:
        return 0, np.nan
    return int(offsets[1]), float(strengths[1] / strengths[0])


def grid_test_pairs(pairs: list[tuple[str, str]], injected: dict, n_pairs: int) -> list[tuple[str, str]]:
    """The first n_pairs pairs whose injected offset is an odd number of frames (so between even grid points)."""
    odd = [(cam_i, cam_j) for cam_i, cam_j in pairs if pair_offset_frames(injected, cam_i, cam_j) % 2 == 1]
    return odd[:n_pairs]







#========================================#
# OFFSETS
#========================================#

def true_offsets_frames(injected: dict, cams: list[str]) -> dict[str, float]:
    """Injected offset of each camera relative to the first (frames), as Step 4 solves it."""
    return {cam: float(pair_offset_frames(injected, cams[0], cam)) for cam in cams}


def triangle_closures(results: dict[tuple[str, str], PairOffset]) -> dict[tuple[str, str, str], int]:
    """Top-peak loop error d_ab + d_bc - d_ac (frames) of every camera triangle with all three pairs scanned.

    0 = the three peaks agree. A diagnostic only: Step 4 does not use it.
    """
    cams = list(dict.fromkeys(cam for pair in results for cam in pair))     # the run's order
    peaks = {pair: result.peak_frames for pair, result in results.items()}
    peaks.update({(cam_j, cam_i): -peak for (cam_i, cam_j), peak in list(peaks.items())})
    closures = {}
    for cam_a, cam_b, cam_c in itertools.combinations(cams, 3):
        if all(pair in peaks for pair in ((cam_a, cam_b), (cam_b, cam_c), (cam_a, cam_c))):
            closures[(cam_a, cam_b, cam_c)] = peaks[(cam_a, cam_b)] + peaks[(cam_b, cam_c)] - peaks[(cam_a, cam_c)]
    return closures






