"""Computations behind the check scripts' reports and figures (no printing, no plotting)."""
import json
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import CACHE_DIR, MS_PER_S, Camera, is_blank, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE, Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import (
    MIN_SPLINE_SAMPLES, Splines, evaluate_splines, fit_track, spline_rms)
from temporal.timing_pipeline.step3_association.association import (
    PairCandidates, epipolar_distance, epipolar_distance_table, expand_runs, fundamental_matrix)
from temporal.timing_pipeline.step3_association.descriptors import Descriptors, DescriptorSettings


#========================================#
# CONFIG
#========================================#

#----------# DATA #----------#

MOTION_SCALE = 0.25         # image scale before frame differencing (speed, and less noise)


#----------# TRACKS #----------#

OVERLAY_TIME = 5.0          # s after the window start; the frame shown in the track overlay
TRAIL_FRAMES = 30           # frames of history drawn behind each live track


#----------# SPLINES #----------#

MIN_MOTION = 10.0           # px; a track moves if its bounding box diagonal is at least this
HOLDOUT_EVERY = 4           # hide one sample in this many for the held-out test
HOLDOUT_PHASE = HOLDOUT_EVERY // 2  # which one, so the first sample always stays
EXAMPLE_DURATION = 1.0      # s of each example track shown


#----------# ASSOCIATION #----------#

EPIPOLAR_TOLERANCE = 4.0    # px; median epipolar distance at the injected offset of a consistent candidate
                            # (correct static SIFT matches sit at a median 1.9 px: calibration noise)
MIN_EVALUATION_OVERLAP = 4  # samples of track i that must fall inside track j's spline at the injected offset
EVALUATION_CHUNK = 5000     # candidates evaluated at once (bounds memory)
MATCH_SAMPLE = 150          # candidates drawn per panel of the matches figure
MATCH_SEED = 0              # random sample of the matches figure, fixed so reruns compare


#----------# TUNING #----------#

TUNING_CACHE_DIR = os.path.join(CACHE_DIR, "tuning")                # sweep descriptors and the oracle
ORACLE_CACHE_NAME = "oracle_{seq}_{cam_i}_{cam_j}.npz"              # in TUNING_CACHE_DIR
TRACK_COUNT_PERCENTILE = 90 # %; upper statistic of candidates per moving track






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

def moving_track_ids(tracks: Tracks) -> np.ndarray:
    """Ids of the tracks whose undistorted positions span at least MIN_MOTION px."""
    rows_per_track = tracks.track_rows()
    extents = np.array([np.linalg.norm(np.ptp(tracks.xy_undistorted[rows], axis=0))
                        for rows in rows_per_track])                                  # px
    first_rows = np.array([rows[0] for rows in rows_per_track], dtype=int)
    return tracks.track_id[first_rows[extents >= MIN_MOTION]]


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

#----------# COVERAGE #----------#

def described_share(tracks: Tracks, descriptors: Descriptors) -> tuple[float, float]:
    """Share of tracks with at least one descriptor, and the share of observations those tracks hold."""
    described = np.isin(tracks.track_id, descriptors.track_id)
    n_tracks = len(np.unique(tracks.track_id))
    return len(np.unique(descriptors.track_id)) / max(n_tracks, 1), float(np.mean(described))


#----------# AGAINST THE TRUTH #----------#

def pair_offset(injected: dict, cam_i: str, cam_j: str) -> float:
    """Injected pair offset s_j - s_i (s): a point seen at local time t in i is at t + this in j."""
    return injected["offset_s"][cam_j] - injected["offset_s"][cam_i]


def _group_medians(groups: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    """Median of the values in each group 0..n_groups-1 (NaN for an empty group)."""
    medians = np.full(n_groups, np.nan)
    if len(values) > 0:
        # Sorted by group, then value: each group is one run, its median in the middle
        sorted_values = values[np.lexsort((values, groups))]
        counts = np.bincount(groups, minlength=n_groups)
        starts = np.cumsum(counts) - counts
        filled = counts > 0
        lower = starts[filled] + (counts[filled] - 1) // 2
        upper = starts[filled] + counts[filled] // 2
        medians[filled] = (sorted_values[lower] + sorted_values[upper]) / 2
    return medians


def consistent_candidates(candidates: PairCandidates, tracks_i: Tracks, splines_j: Splines,
                          fundamental: np.ndarray, offset: float) -> np.ndarray:
    """Per candidate: does it fit the injected pair offset (s)? -> (C,) bool.

    Track i's undistorted samples against track j's spline at t + offset: the median
    epipolar distance must be under EPIPOLAR_TOLERANCE, over at least
    MIN_EVALUATION_OVERLAP samples. Only an upper bound on correctness: a wrong match
    lying along the epipolar line passes too.
    """
    ids, starts, counts = np.unique(tracks_i.track_id, return_index=True, return_counts=True)
    consistent = np.zeros(len(candidates.track_i), dtype=bool)

    # In chunks of candidates, since each one expands to all of its track's samples
    for first in range(0, len(consistent), EVALUATION_CHUNK):
        chunk = slice(first, first + EVALUATION_CHUNK)
        position = np.searchsorted(ids, candidates.track_i[chunk])
        candidate, rows = expand_runs(starts[position], counts[position])
        points_j = evaluate_splines(splines_j, candidates.track_j[chunk][candidate],
                                    tracks_i.times[rows] + offset)                      # px, NaN outside
        distance = epipolar_distance(fundamental, tracks_i.xy_undistorted[rows].astype(np.float64),
                                     points_j)                                          # px
        inside = ~np.isnan(distance)
        n_candidates = len(position)
        overlap = np.bincount(candidate[inside], minlength=n_candidates)
        median = _group_medians(candidate[inside], distance[inside], n_candidates)      # px
        consistent[chunk] = (overlap >= MIN_EVALUATION_OVERLAP) & (median < EPIPOLAR_TOLERANCE)
    return consistent


def pair_recall(candidates: PairCandidates, consistent: np.ndarray, moving_ids: np.ndarray,
                moving_ids_j: np.ndarray | None = None) -> float:
    """Share of camera i's moving tracks with at least one consistent candidate.

    Relative, for tuning: the moving tracks include ones camera j cannot see.
    moving_ids_j: if given, only candidates to these (camera j's moving) tracks count. With a
    fixed rig a moving point should match a moving track; static partners are mostly accidental.
    """
    counted = consistent
    if moving_ids_j is not None:
        counted = consistent & np.isin(candidates.track_j, moving_ids_j)
    found = np.isin(moving_ids, candidates.track_i[counted])
    return float(np.mean(found)) if len(found) > 0 else np.nan


@dataclass
class PairEvaluation:
    """One camera pair's candidates, judged against the injected offsets."""
    candidates: PairCandidates
    consistent: np.ndarray              # (C,) bool, fits the injected pair offset
    recall: float                       # share of camera i's moving tracks with a consistent candidate
    recall_moving: float                # the same, counting only candidates to camera j's moving tracks


def evaluate_pairs(candidates: dict[tuple[str, str], PairCandidates], tracks: dict[str, Tracks],
                   splines: dict[str, Splines], cameras: dict[str, Camera], injected: dict,
                   description: str) -> dict[tuple[str, str], PairEvaluation]:
    """Judge every pair's candidates against the injected offsets -> {(cam_i, cam_j): PairEvaluation}."""
    moving = {}                         # camera -> moving track ids, computed once each
    evaluations = {}
    for (cam_i, cam_j), pair_candidates in tqdm(candidates.items(), desc=description, unit=" pair",
                                                leave=False):
        for cam in (cam_i, cam_j):
            if cam not in moving:
                moving[cam] = moving_track_ids(tracks[cam])
        consistent = consistent_candidates(pair_candidates, tracks[cam_i], splines[cam_j],
                                           fundamental_matrix(cameras[cam_i], cameras[cam_j]),
                                           pair_offset(injected, cam_i, cam_j))
        evaluations[(cam_i, cam_j)] = PairEvaluation(
            pair_candidates, consistent, pair_recall(pair_candidates, consistent, moving[cam_i]),
            pair_recall(pair_candidates, consistent, moving[cam_i], moving[cam_j]))
    return evaluations


#----------# MATCH FIGURE #----------#

def busiest_frame(candidates: PairCandidates, tracks_i: Tracks) -> int:
    """Local frame of camera i where the most candidate tracks are alive."""
    rows = np.isin(tracks_i.track_id, candidates.track_i)
    return int(np.argmax(np.bincount(tracks_i.k[rows])))


def match_segments(candidates: PairCandidates, consistent: np.ndarray, tracks_i: Tracks, tracks_j: Tracks,
                   k_i: int, k_j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Candidates alive at frame k_i in i and k_j in j.

    Returns (raw px in i (n, 2), raw px in j (n, 2), consistent (n,), votes (n,)).
    """
    at_i, at_j = tracks_i.k == k_i, tracks_j.k == k_j
    ids_i, points_i = tracks_i.track_id[at_i], tracks_i.xy[at_i]
    ids_j, points_j = tracks_j.track_id[at_j], tracks_j.xy[at_j]
    alive = np.isin(candidates.track_i, ids_i) & np.isin(candidates.track_j, ids_j)

    # Track ids are unique within a frame, so a sorted lookup finds each one's point
    order_i, order_j = np.argsort(ids_i), np.argsort(ids_j)
    row_i = order_i[np.searchsorted(ids_i[order_i], candidates.track_i[alive])]
    row_j = order_j[np.searchsorted(ids_j[order_j], candidates.track_j[alive])]
    return points_i[row_i], points_j[row_j], consistent[alive], candidates.votes[alive]


def shown_matches(votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows drawn in the matches figure -> (a seeded random sample, the most-voted), MATCH_SAMPLE each."""
    n_shown = min(MATCH_SAMPLE, len(votes))
    sample = np.random.default_rng(MATCH_SEED).choice(len(votes), n_shown, replace=False)
    most_voted = np.argsort(-votes, kind="stable")[:n_shown]
    return sample, most_voted






#========================================#
# TUNING
#========================================#

#----------# SUBSET #----------#

def tuning_descriptor_dir(settings: DescriptorSettings) -> str:
    """Cache folder of one description setting in the sweep (one file per camera, so one folder per setting)."""
    return os.path.join(TUNING_CACHE_DIR, "descriptors",
                        "_".join(f"{name}-{value}" for name, value in asdict(settings).items()))


def tracks_in_frames(tracks: Tracks, first: int, last: int) -> Tracks:
    """One camera's observations at local frames first..last (inclusive), as a new Tracks."""
    rows = (tracks.k >= first) & (tracks.k <= last)
    blanks = (tracks.blank_k >= first) & (tracks.blank_k <= last)
    return Tracks(cam=tracks.cam, fps=tracks.fps, track_id=tracks.track_id[rows], k=tracks.k[rows],
                  xy=tracks.xy[rows], xy_undistorted=tracks.xy_undistorted[rows],
                  blank_k=tracks.blank_k[blanks], n_rejected=tracks.n_rejected)


#----------# GEOMETRY-ONLY ORACLE #----------#

def oracle_candidates(tracks_i: Tracks, tracks_j: Tracks, moving_ids_i: np.ndarray, fundamental: np.ndarray,
                      offset_frames: int, frames: range) -> PairCandidates:
    """Geometry-only candidates: camera i's moving tracks against every track of j, ignoring appearance.

    At each local frame k of camera i, a pair passes if its symmetric epipolar distance at
    the simultaneous frame k + offset_frames of camera j is under EPIPOLAR_TOLERANCE. Pairs
    passing at MIN_EVALUATION_OVERLAP frames or more are kept; votes = passing frames.
    This bounds what an appearance matcher can find, and is an upper bound itself: tracks
    lying along an epipolar line pass by accident.
    """
    # TODO: whole-frame offsets only; sub-frame truth needs camera j's splines, not its samples
    moving_rows = np.flatnonzero(np.isin(tracks_i.track_id, moving_ids_i))
    order_i = moving_rows[np.argsort(tracks_i.k[moving_rows], kind="stable")]
    order_j = np.argsort(tracks_j.k, kind="stable")
    sorted_k_i, sorted_k_j = tracks_i.k[order_i], tracks_j.k[order_j]
    passing_i, passing_j = [np.empty(0, INDEX_DTYPE)], [np.empty(0, INDEX_DTYPE)]

    for k in frames:
        rows_i = order_i[np.searchsorted(sorted_k_i, k):np.searchsorted(sorted_k_i, k, side="right")]
        k_j = k + offset_frames
        rows_j = order_j[np.searchsorted(sorted_k_j, k_j):np.searchsorted(sorted_k_j, k_j, side="right")]
        if len(rows_i) > 0 and len(rows_j) > 0:
            distance = epipolar_distance_table(fundamental, tracks_i.xy_undistorted[rows_i].astype(np.float64),
                                               tracks_j.xy_undistorted[rows_j].astype(np.float64))    # px
            row_a, row_b = np.nonzero(distance < EPIPOLAR_TOLERANCE)
            passing_i.append(tracks_i.track_id[rows_i[row_a]])
            passing_j.append(tracks_j.track_id[rows_j[row_b]])

    pairs, votes = np.unique(np.stack([np.concatenate(passing_i), np.concatenate(passing_j)], axis=1),
                             axis=0, return_counts=True)
    enough = votes >= MIN_EVALUATION_OVERLAP
    return PairCandidates(cam_i=tracks_i.cam, cam_j=tracks_j.cam,
                          track_i=pairs[enough, 0].astype(INDEX_DTYPE),
                          track_j=pairs[enough, 1].astype(INDEX_DTYPE),
                          votes=votes[enough], n_keypoint_matches=0)


def cached_oracle(seq: str, tracks_i: Tracks, tracks_j: Tracks, moving_ids_i: np.ndarray, fundamental: np.ndarray,
                  offset_frames: int, frames: range, track_settings: TrackSettings) -> PairCandidates:
    """oracle_candidates, reused from TUNING_CACHE_DIR when the frames, offset, tolerance and tracks match."""
    # NOTE: the code is not in the key: clear the cache after changing oracle_candidates
    key = json.dumps(dict(frames=[frames.start, frames.stop], offset_frames=offset_frames,
                          tolerance=EPIPOLAR_TOLERANCE, min_overlap=MIN_EVALUATION_OVERLAP,
                          min_motion=MIN_MOTION, track_settings=asdict(track_settings)), sort_keys=True)
    path = os.path.join(TUNING_CACHE_DIR, ORACLE_CACHE_NAME.format(seq=seq, cam_i=tracks_i.cam,
                                                                   cam_j=tracks_j.cam))
    candidates = None
    if os.path.exists(path):
        with np.load(path) as stored:
            if str(stored["key"]) == key:
                candidates = PairCandidates(cam_i=tracks_i.cam, cam_j=tracks_j.cam, track_i=stored["track_i"],
                                            track_j=stored["track_j"], votes=stored["votes"],
                                            n_keypoint_matches=0)
    if candidates is None:
        candidates = oracle_candidates(tracks_i, tracks_j, moving_ids_i, fundamental, offset_frames, frames)
        os.makedirs(TUNING_CACHE_DIR, exist_ok=True)
        np.savez_compressed(path, key=key, track_i=candidates.track_i, track_j=candidates.track_j,
                            votes=candidates.votes)
    return candidates


def candidates_per_track(evaluation: PairEvaluation, moving_ids: np.ndarray) -> tuple[float, float]:
    """Consistent candidates per moving track of camera i that has any -> (median, TRACK_COUNT_PERCENTILE).

    One or two means real counterparts; dozens means accidental epipolar passes dominate.
    """
    counted = evaluation.candidates.track_i[evaluation.consistent]
    counts = np.unique(counted[np.isin(counted, moving_ids)], return_counts=True)[1]
    if len(counts) == 0:
        return np.nan, np.nan
    return float(np.median(counts)), float(np.percentile(counts, TRACK_COUNT_PERCENTILE))


#----------# RUN SUMMARIES #----------#

@dataclass
class RunSummary:
    """One sweep run, summed or averaged over its cameras and pairs."""
    name: str
    n_keypoints: int                    # over all cameras
    described: float                    # mean over cameras of the share of tracks with a descriptor
    n_candidates: int                   # over all pairs
    recall: float                       # mean over pairs
    recall_moving: float                # mean over pairs, counting only candidates to j's moving tracks
    consistent: float                   # share of all candidates that are consistent


def summarise_run(name: str, tracks: dict[str, Tracks], descriptors: dict[str, Descriptors],
                  evaluations: dict[tuple[str, str], PairEvaluation]) -> RunSummary:
    """Totals and means of one sweep run."""
    consistent = np.concatenate([evaluation.consistent for evaluation in evaluations.values()])
    return RunSummary(
        name=name,
        n_keypoints=sum(len(camera_descriptors.k) for camera_descriptors in descriptors.values()),
        described=float(np.mean([described_share(tracks[cam], descriptors[cam])[0] for cam in descriptors])),
        n_candidates=len(consistent),
        recall=float(np.nanmean([evaluation.recall for evaluation in evaluations.values()])),
        recall_moving=float(np.nanmean([evaluation.recall_moving for evaluation in evaluations.values()])),
        consistent=float(np.mean(consistent)) if len(consistent) > 0 else np.nan)


def pareto_front(gain: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Mask of the runs no other run beats on both counts: higher gain and lower cost."""
    beaten = (gain[None, :] > gain[:, None]) & (cost[None, :] < cost[:, None])     # [a, b]: b beats a
    return ~beaten.any(axis=1)
