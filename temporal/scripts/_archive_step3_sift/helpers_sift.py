"""ARCHIVED (frozen, not maintained): helpers of the appearance-only Step 3 scripts, moved out of scripts/helpers/.

Computations, printouts and figures of check_associations.py and tune_associations.py here.
"""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from tqdm import tqdm

from temporal.scripts.helpers.analysis import pair_offset
from temporal.scripts.helpers.figures import GRAY_MAX, GRID_MARGIN, IMAGE_ALPHA, PANEL_TITLE_FONT_SIZE, _finish
from temporal.timing_pipeline._archive_step3_sift.association import PairCandidates, expand_runs
from temporal.timing_pipeline._archive_step3_sift.descriptors import Descriptors, DescriptorSettings
from temporal.timing_pipeline.plots import ACCENT, TRACE, style
from temporal.timing_pipeline.step0_data.loader import CACHE_DIR, Camera
from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE, Tracks, TrackSettings
from temporal.timing_pipeline.step2_splines.splines import Splines, evaluate_splines
from temporal.timing_pipeline.step3_association.geometry import (
    MIN_MOTION, epipolar_distance, epipolar_distance_table, fundamental_matrix, moving_track_ids, viewing_angle)


#========================================#
# CONFIG
#========================================#

#----------# ASSOCIATION #----------#

EPIPOLAR_TOLERANCE = 4.0    # px; median epipolar distance at the injected offset of a consistent candidate
                            # (correct static SIFT matches sit at a median 1.9 px: calibration noise)
MIN_EVALUATION_OVERLAP = 4  # samples of track i that must fall inside track j's spline at the injected offset
EVALUATION_CHUNK = 5000     # candidates evaluated at once (bounds memory)
MATCH_SAMPLE = 150          # candidates drawn per panel of the matches figure
MATCH_SEED = 0              # random sample of the matches figure, fixed so reruns compare
VOTE_BUCKETS = (1, 2, 3, 4) # votes per candidate reported apart; the last bucket holds this many or more


#----------# TUNING #----------#

TUNING_CACHE_DIR = os.path.join(CACHE_DIR, "tuning")                # sweep descriptors and the oracle
ORACLE_CACHE_NAME = "oracle_{seq}_{cam_i}_{cam_j}.npz"              # in TUNING_CACHE_DIR
TRACK_COUNT_PERCENTILE = 90 # %; upper statistic of candidates per moving track


#----------# FIGURES #----------#

RECALL_FIGURE_SIZE = (8.0, 4.5)     # in
RECALL_MARKER_SIZE = 40             # pt^2, scatter marker area
RECALL_MARKERS = ("o", "^")         # one per transfer setting, so identity is not colour alone
MARKER_RING_WIDTH = 0.8             # pt; white ring around overlapping markers
MATCH_FIGURE_WIDTH = 16.0           # in; the two frames side by side
MATCH_LINE_WIDTH = 0.6              # pt
MATCH_LINE_ALPHA = 0.8
MATCH_DASH = (0, (3, 2))            # inconsistent candidates: dashed as well as orange
MATCH_POINT_SIZE = 4                # pt^2, scatter marker area







#========================================#
# ANALYSIS
#========================================#

#----------# COVERAGE #----------#

def described_share(tracks: Tracks, descriptors: Descriptors) -> tuple[float, float]:
    """Share of tracks with at least one descriptor, and the share of observations those tracks hold."""
    described = np.isin(tracks.track_id, descriptors.track_id)
    n_tracks = len(np.unique(tracks.track_id))
    return len(np.unique(descriptors.track_id)) / max(n_tracks, 1), float(np.mean(described))


#----------# AGAINST THE TRUTH #----------#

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


#----------# TUNING SUBSET #----------#

def tuning_descriptor_dir(settings: DescriptorSettings) -> str:
    """Cache folder of one description setting in the sweep (one file per camera, so one folder per setting)."""
    return os.path.join(TUNING_CACHE_DIR, "descriptors",
                        "_".join(f"{name}-{value}" for name, value in asdict(settings).items()))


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







#========================================#
# REPORTS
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







#========================================#
# FIGURES
#========================================#

def plot_recall(evaluations: dict[str, dict[tuple[str, str], PairEvaluation]], cameras: dict[str, Camera],
                figure_path: str) -> None:
    """Recall per camera pair against the pair's viewing angle, one series per transfer setting."""
    plt = style()
    fig, ax = plt.subplots(figsize=RECALL_FIGURE_SIZE)
    for (label, pair_evaluations), color, marker in zip(evaluations.items(), (TRACE, ACCENT), RECALL_MARKERS):
        angles = [viewing_angle(cameras[cam_i], cameras[cam_j]) for cam_i, cam_j in pair_evaluations]  # deg
        recalls = [evaluation.recall for evaluation in pair_evaluations.values()]
        ax.scatter(angles, recalls, s=RECALL_MARKER_SIZE, color=color, marker=marker, label=label,
                   edgecolors="white", linewidths=MARKER_RING_WIDTH)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("angle between viewing directions  (deg)")
    ax.set_ylabel("recall")
    ax.legend(loc="upper right")
    _finish(fig, plt, "Track association: recall per camera pair",
            "Recall: share of camera i's moving tracks with a candidate in camera j whose median "
            f"epipolar distance at the injected offset is < {EPIPOLAR_TOLERANCE:g} px.\n"
            "Relative, for tuning: it counts tracks camera j cannot see.  One marker per camera pair.",
            figure_path)


def _draw_matches(ax: Axes, composite: np.ndarray, width: int, points_i: np.ndarray, points_j: np.ndarray,
                  consistent: np.ndarray, title: str) -> None:
    """One panel: the side-by-side frames, each candidate a line between its tracks' points (raw px)."""
    ax.imshow(composite, cmap="gray", vmin=0, vmax=GRAY_MAX, alpha=IMAGE_ALPHA)

    # Camera j's points sit one frame width to the right
    shifted_j = points_j + np.array([width, 0.0])
    for fits, color, linestyle in ((False, ACCENT, MATCH_DASH), (True, TRACE, "solid")):
        chosen = consistent == fits
        segments = np.stack([points_i[chosen], shifted_j[chosen]], axis=1)
        ax.add_collection(LineCollection(segments, colors=color, linewidths=MATCH_LINE_WIDTH,
                                         linestyles=linestyle, alpha=MATCH_LINE_ALPHA))
        ends = np.concatenate([points_i[chosen], shifted_j[chosen]])
        ax.scatter(ends[:, 0], ends[:, 1], s=MATCH_POINT_SIZE, color=color, linewidths=0)
    ax.set_axis_off()

    # Legend from proxies, so it does not depend on which kinds are present
    n_consistent = int(np.count_nonzero(consistent))
    handles = [Line2D([], [], color=TRACE, label=f"consistent ({n_consistent})"),
               Line2D([], [], color=ACCENT, linestyle=MATCH_DASH,
                      label=f"inconsistent ({len(consistent) - n_consistent})")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.01), ncol=2)
    ax.set_title(title, fontsize=PANEL_TITLE_FONT_SIZE)


def plot_matches(frame_i: np.ndarray, frame_j: np.ndarray, pair: tuple[str, str], times: tuple[float, float],
                 panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], n_alive: int,
                 figure_path: str) -> None:
    """Stacked panels of one camera pair's candidates over its two frames side by side.

    times: local times (s) of the two frames, the second at the injected offset from the first.
    panels: (name, raw px in i (n, 2), raw px in j (n, 2), consistent (n,)) per panel.
    n_alive: candidates alive at both frames, of which each panel shows a selection.
    """
    plt = style()
    height, width = frame_i.shape                       # px
    panel_height = MATCH_FIGURE_WIDTH * height / (2 * width)                        # in
    fig, axes = plt.subplots(len(panels), 1, squeeze=False,
                             figsize=(MATCH_FIGURE_WIDTH, panel_height * len(panels) + GRID_MARGIN))
    composite = np.hstack([frame_i, frame_j])
    cam_i, cam_j = pair
    for ax, (name, points_i, points_j, consistent) in zip(axes[:, 0], panels):
        _draw_matches(ax, composite, width, points_i, points_j, consistent,
                      f"{name}:  {cam_i}  t = {times[0]:.2f} s          {cam_j}  t = {times[1]:.2f} s")
    _finish(fig, plt, f"Track association: candidates between {cam_i} and {cam_j}",
            f"Each panel shows up to {len(panels[0][3])} of the {n_alive} candidates alive at both frames.  "
            "Each line joins a candidate's two tracks, at the frames the injected offset says are "
            f"simultaneous.\nConsistent: median epipolar distance < {EPIPOLAR_TOLERANCE:g} px at that "
            "offset.  The real check of precision: a consistent line can still join two different "
            "points on one epipolar line.",
            figure_path)
