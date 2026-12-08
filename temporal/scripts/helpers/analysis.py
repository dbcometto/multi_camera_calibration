"""Computations behind the scripts' reports and figures (no printing, no plotting)."""
import itertools
import os
from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import MS_PER_S, is_blank, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import Tracks
from temporal.timing_pipeline.step2_splines.splines import MIN_SPLINE_SAMPLES, Splines, fit_track, spline_rms
from temporal.timing_pipeline.step3_association.association import PairOffset
from temporal.timing_pipeline.step4_offsets.offsets import fit_offsets
from temporal.timing_pipeline.step5_replay.replay import ReplayEstimate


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

N_GRID_TEST_PAIRS = 3       # pairs with an odd true offset, scanned again on even offsets only
GRID_TEST_STEP = 2          # frames; puts an odd truth a full frame from the nearest grid point


#----------# REPLAY #----------#

SETTLE_TOLERANCE = 1.0      # frames; a replay has settled once every camera stays within this of the truth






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


def plain_offsets(results: dict[tuple[str, str], PairOffset], cams: list[str]) -> dict[str, float]:
    """The plain baseline (frames): least squares on every voted pair's top peak, weighted by its strength."""
    voted = {pair: result for pair, result in results.items() if result.strength > 0}   # as in solve_offsets
    return fit_offsets(cams, {pair: float(result.peak_frames) for pair, result in voted.items()},
                       {pair: result.strength for pair, result in voted.items()})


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







#========================================#
# REPLAY
#========================================#

@dataclass
class ReplayHistory:
    """A replay's estimates so far as plain arrays (one npz checkpoint, saved by run_replay after each estimate)."""
    cams: np.ndarray                    # (C,) the replayed cameras, the first is the reference
    fps: float                          # frames/s
    times: np.ndarray                   # (E,) s since the window start, when each estimate was available
    offsets_frames: np.ndarray          # (E, C) frames, each estimate's camera offsets (NaN = unsolved)
    n_kept: np.ndarray                  # (E,) pairs kept by each estimate's solve
    narrowed: np.ndarray                # (E,) bool, the estimate's chunk was scanned near the predicted offsets only
    work_seconds: np.ndarray            # (E,) s of compute since the previous estimate
    pairs: np.ndarray                   # (P, 2) each pair's camera names
    grid: np.ndarray                    # (D,) frames, the tested pair offsets
    votes: np.ndarray                   # (P, D) the latest summed votes
    n_moving: np.ndarray                # (P, 2) the latest summed moving-track counts (i, j)

    @property
    def results(self) -> dict[tuple[str, str], PairOffset]:
        """The latest summed votes as Step 3's pair results."""
        return {(str(cam_i), str(cam_j)): PairOffset(cam_i=str(cam_i), cam_j=str(cam_j), fps=self.fps,
                                                     offsets=self.grid, votes=votes, n_moving_i=int(n_moving[0]),
                                                     n_moving_j=int(n_moving[1]))
                for (cam_i, cam_j), votes, n_moving in zip(self.pairs, self.votes, self.n_moving)}


def replay_history(cams: list[str], fps: float, estimates: list[ReplayEstimate],
                   work_seconds: list[float]) -> ReplayHistory:
    """The replay's estimates so far (at least one) as a ReplayHistory."""
    latest = estimates[-1].results
    return ReplayHistory(
        cams=np.array(cams), fps=fps, times=np.array([estimate.time for estimate in estimates]),
        offsets_frames=np.array([[estimate.solution.offsets_frames[cam] for cam in cams] for estimate in estimates]),
        n_kept=np.array([sum(fit.kept for fit in estimate.solution.pairs.values()) for estimate in estimates]),
        narrowed=np.array([estimate.narrowed for estimate in estimates]), work_seconds=np.array(work_seconds), pairs=np.array(list(latest)),
        grid=next(iter(latest.values())).offsets, votes=np.array([result.votes for result in latest.values()]),
        n_moving=np.array([[result.n_moving_i, result.n_moving_j] for result in latest.values()]))


def replay_errors(history: ReplayHistory, injected: dict) -> np.ndarray:
    """(E, C) each camera's error (frames, estimate - truth) at every estimate; NaN while it is unsolved."""
    truth = true_offsets_frames(injected, list(history.cams))
    return history.offsets_frames - np.array([truth[cam] for cam in history.cams])


def worst_errors(history: ReplayHistory, injected: dict) -> np.ndarray:
    """(E,) the largest |error| (frames) over the cameras after the reference at every estimate; inf if one is unsolved."""
    errors = np.abs(replay_errors(history, injected)[:, 1:])
    return np.max(np.nan_to_num(errors, nan=np.inf), axis=1)


@dataclass
class ReplaySummary:
    """One replay run's accuracy (against the injected truth) and compute."""
    n_estimates: int
    worst_error: float          # frames, the last estimate's largest |error| (the reference left out)
    rms_error: float            # frames, the last estimate's RMS error over the same cameras
    settle_time: float          # s since the window start, from which every error stays within SETTLE_TOLERANCE (NaN = never)
    lock_time: float            # s since the window start, the first narrowed estimate (NaN = never locked)
    n_kept: int                 # pairs kept by the last estimate
    n_pairs: int
    first_compute: float        # s, the first estimate's work (it includes the tracking warm-up)
    mean_compute: float         # s per later estimate (NaN if there is none)
    max_compute: float          # s, the slowest later estimate (NaN if there is none)
    total_compute: float        # s
    real_time_factor: float     # total compute / s of video replayed (1 = real time)


def replay_summary(history: ReplayHistory, injected: dict) -> ReplaySummary:
    """A replay run's summary: final errors, when it settled and locked, and its compute."""
    last = replay_errors(history, injected)[-1, 1:]                                 # frames
    worst = worst_errors(history, injected)                                         # (E,) frames

    # Settled from the estimate after the last one that was off by more than the tolerance
    unsettled = np.flatnonzero(worst > SETTLE_TOLERANCE)
    first_settled = 0 if len(unsettled) == 0 else unsettled[-1] + 1
    settle_time = history.times[first_settled] if first_settled < len(history.times) else np.nan
    narrowed = np.flatnonzero(history.narrowed)
    later = history.work_seconds[1:]                                                # s
    return ReplaySummary(
        n_estimates=len(history.times), worst_error=float(np.nanmax(np.abs(last))),
        rms_error=float(np.sqrt(np.nanmean(last ** 2))), settle_time=float(settle_time),
        lock_time=float(history.times[narrowed[0]]) if len(narrowed) > 0 else np.nan,
        n_kept=int(history.n_kept[-1]), n_pairs=len(history.pairs),
        first_compute=float(history.work_seconds[0]),
        mean_compute=float(np.mean(later)) if len(later) > 0 else np.nan,
        max_compute=float(np.max(later)) if len(later) > 0 else np.nan,
        total_compute=float(np.sum(history.work_seconds)),
        real_time_factor=float(np.sum(history.work_seconds) / history.times[-1]))






