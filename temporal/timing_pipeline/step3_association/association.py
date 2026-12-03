"""Step 3b: Association. Candidate track pairs across cameras, from appearance only.

For each pair of cameras viewing within MAX_PAIR_ANGLE of each other:

1. Each frame's keypoints in camera i are matched against camera j's keypoints
   within max_time_gap of local time: the pair offset s_j - s_i is unknown but at
   most 2 * max_offset, and a track may go MAX_DESCRIBE_GAP frames between descriptors.
2. Lowe's ratio test, against the runner-up from the same frame of camera j as the
   best match: the same point described again in other frames of j is no rival.
3. A keypoint match pairs the tracks attached to its two keypoints whose offsets,
   in keypoint units, agree within TRANSFER_TOLERANCE (None: every pair of them).
4. A candidate track pair's votes are the keypoint matches behind it.

The candidates are many-to-many and permissive on purpose: Step 4 filters them by
geometry and time, so a wrong candidate only costs it compute, while a missed one
is lost for good.

The epipolar helpers (fundamental_matrix, epipolar_distance) are here for the
check script and for Step 4.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import Camera
from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE
from temporal.timing_pipeline.step3_association.descriptors import Descriptors


#========================================#
# CONFIG
#========================================#

MAX_PAIR_ANGLE = 90.0           # deg between viewing directions; wider pairs see other surfaces (None = all)
PAIR_OFFSET_SPAN = 2            # |s_j - s_i| is at most this many times the bound on each |s|
RATIO = 0.9                     # Lowe's ratio test; permissive, as Step 4 filters
TRANSFER_TOLERANCE = None       # keypoint sizes between the carried and the found offset (None = no check)
                                # NOTE: off by default: at 1.0 it cut candidates ~2.7x but cost ~35% recall (notes #7)
MIN_VOTES = 1                   # keypoint matches behind a candidate track pair






#========================================#
# DATA
#========================================#

@dataclass
class PairCandidates:
    """Candidate track pairs between two cameras, sorted by (track_i, track_j); many-to-many."""
    cam_i: str
    cam_j: str
    track_i: np.ndarray                 # (C,) INDEX_DTYPE, track ids in camera i
    track_j: np.ndarray                 # (C,) INDEX_DTYPE, track ids in camera j
    votes: np.ndarray                   # (C,) keypoint matches behind each pair
    n_keypoint_matches: int             # keypoint matches that passed the ratio test






#========================================#
# GEOMETRY
#========================================#

def viewing_angle(camera_i: Camera, camera_j: Camera) -> float:
    """Angle between two cameras' optical axes (deg)."""
    cosine = np.clip(camera_i.R[2] @ camera_j.R[2], -1.0, 1.0)     # R's last row is the optical axis
    return float(np.degrees(np.arccos(cosine)))


def camera_pairs(cameras: dict[str, Camera], max_angle: float | None = MAX_PAIR_ANGLE) -> list[tuple[str, str]]:
    """Camera pairs (i before j, in the order of `cameras`) viewing within max_angle (None = all)."""
    return [(cam_i, cam_j) for cam_i, cam_j in combinations(cameras, 2)
            if max_angle is None or viewing_angle(cameras[cam_i], cameras[cam_j]) <= max_angle]


def _skew(vector: np.ndarray) -> np.ndarray:
    """Cross-product matrix: _skew(a) @ b == np.cross(a, b)."""
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def fundamental_matrix(camera_i: Camera, camera_j: Camera) -> np.ndarray:
    """F with x_j^T F x_i = 0, for undistorted px (homogeneous) in cameras i and j."""
    rotation = camera_j.R @ camera_i.R.T                            # camera i -> camera j
    translation = camera_j.t - rotation @ camera_i.t                # cm, in camera j
    essential = _skew(translation) @ rotation
    return np.linalg.inv(camera_j.K).T @ essential @ np.linalg.inv(camera_i.K)


def epipolar_distance(fundamental: np.ndarray, points_i: np.ndarray, points_j: np.ndarray) -> np.ndarray:
    """Symmetric epipolar distance (px) of undistorted points (..., 2): mean of both point-to-line distances."""
    homogeneous_i = np.concatenate([points_i, np.ones_like(points_i[..., :1])], axis=-1)
    homogeneous_j = np.concatenate([points_j, np.ones_like(points_j[..., :1])], axis=-1)
    lines_j = homogeneous_i @ fundamental.T                         # epipolar lines in camera j
    lines_i = homogeneous_j @ fundamental                           # epipolar lines in camera i
    algebraic = np.abs(np.sum(homogeneous_j * lines_j, axis=-1))    # same for both cameras
    distance_j = algebraic / np.linalg.norm(lines_j[..., :2], axis=-1)
    distance_i = algebraic / np.linalg.norm(lines_i[..., :2], axis=-1)
    return (distance_i + distance_j) / 2


def epipolar_distance_table(fundamental: np.ndarray, points_i: np.ndarray, points_j: np.ndarray) -> np.ndarray:
    """Symmetric epipolar distance (px) of every point i (n_i, 2) against every point j (n_j, 2) -> (n_i, n_j).

    Same distance as epipolar_distance, as a matrix product (no (n_i, n_j, 3) intermediates).
    """
    homogeneous_i = np.concatenate([points_i, np.ones((len(points_i), 1))], axis=1)
    homogeneous_j = np.concatenate([points_j, np.ones((len(points_j), 1))], axis=1)
    lines_j = homogeneous_i @ fundamental.T                         # (n_i, 3), epipolar lines in camera j
    lines_i = homogeneous_j @ fundamental                           # (n_j, 3), epipolar lines in camera i
    algebraic = np.abs(lines_j @ homogeneous_j.T)                   # (n_i, n_j)
    distance_j = algebraic / np.linalg.norm(lines_j[:, :2], axis=1)[:, None]
    distance_i = algebraic / np.linalg.norm(lines_i[:, :2], axis=1)[None, :]
    return (distance_i + distance_j) / 2






#========================================#
# MATCHING
#========================================#

def _match_frame(query: np.ndarray, candidates: np.ndarray, candidate_frames: np.ndarray,
                 ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Ratio-tested nearest neighbours of one frame's descriptors -> (query rows, candidate rows)."""
    squared = (np.einsum("ij,ij->i", query, query)[:, None]
               + np.einsum("ij,ij->i", candidates, candidates)[None, :] - 2 * query @ candidates.T)
    distance = np.sqrt(np.maximum(squared, 0.0))
    query_rows = np.arange(len(query))
    best = np.argmin(distance, axis=1)

    # The runner-up must come from the best match's frame; with none there, the match stands
    same_frame = candidate_frames[None, :] == candidate_frames[best][:, None]
    rivals = np.where(same_frame, distance, np.inf)
    rivals[query_rows, best] = np.inf
    accepted = distance[query_rows, best] < ratio * rivals.min(axis=1)
    return query_rows[accepted], best[accepted]


def match_keypoints(descriptors_i: Descriptors, descriptors_j: Descriptors, max_time_gap: float,
                    ratio: float = RATIO) -> tuple[np.ndarray, np.ndarray]:
    """Keypoint matches from camera i to camera j within max_time_gap (s) -> (rows in i, rows in j)."""
    features_i = descriptors_i.descriptor.astype(np.float32)
    features_j = descriptors_j.descriptor.astype(np.float32)
    times_i, times_j = descriptors_i.times, descriptors_j.times     # s, both sorted
    _, first_rows = np.unique(descriptors_i.k, return_index=True)
    bounds = np.append(first_rows, len(descriptors_i.k))
    rows_i, rows_j = [np.empty(0, dtype=int)], [np.empty(0, dtype=int)]

    # One frame of camera i at a time, against camera j's keypoints near it in time
    for start, end in zip(bounds[:-1], bounds[1:]):
        window_start = np.searchsorted(times_j, times_i[start] - max_time_gap, side="left")
        window_end = np.searchsorted(times_j, times_i[start] + max_time_gap, side="right")
        if window_end > window_start:
            query_rows, candidate_rows = _match_frame(
                features_i[start:end], features_j[window_start:window_end],
                descriptors_j.k[window_start:window_end], ratio)
            rows_i.append(start + query_rows)
            rows_j.append(window_start + candidate_rows)
    return np.concatenate(rows_i), np.concatenate(rows_j)


def expand_runs(starts: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every row of several runs (starts, counts) -> (which run each row is in, the row)."""
    owner = np.repeat(np.arange(len(starts)), counts)
    within = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
    return owner, starts[owner] + within


def _attachment_runs(descriptors: Descriptors, keypoint_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First attachment row and attachment count of each keypoint (attachments are sorted by keypoint)."""
    starts = np.searchsorted(descriptors.keypoint_row, keypoint_rows, side="left")
    ends = np.searchsorted(descriptors.keypoint_row, keypoint_rows, side="right")
    return starts, ends - starts


def transfer_tracks(descriptors_i: Descriptors, descriptors_j: Descriptors, rows_i: np.ndarray,
                    rows_j: np.ndarray, transfer_tolerance: float | None = TRANSFER_TOLERANCE
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Track pairs behind keypoint matches (rows_i, rows_j) -> (track ids in i, track ids in j), one per vote.

    Offsets are in each keypoint's own frame, so for a true match they agree directly,
    whatever the scale and rotation between the views. Each attachment in camera i
    keeps the attachment in camera j with the nearest offset, if within
    transfer_tolerance; with None, every pair of attachments is kept.
    """
    # TODO: the transfer assumes the patch around the keypoint is similar (scale and rotation
    # only) in both views. Strong perspective change, curved or non-rigid surfaces (people)
    # break that; try an affine-adapted frame or a local homography if it costs recall
    start_i, count_i = _attachment_runs(descriptors_i, rows_i)
    start_j, count_j = _attachment_runs(descriptors_j, rows_j)

    # Every attachment of each i keypoint, against every attachment of its matched j keypoint
    match, attachment_i = expand_runs(start_i, count_i)
    pairing, attachment_j = expand_runs(start_j[match], count_j[match])
    attachment_i = attachment_i[pairing]
    keep = np.arange(len(pairing))

    # Each i attachment keeps its nearest j attachment in offset, if close enough
    if transfer_tolerance is not None:
        mismatch = np.linalg.norm(descriptors_i.offset[attachment_i].astype(np.float64)
                                  - descriptors_j.offset[attachment_j], axis=1)    # keypoint sizes
        by_pairing = np.lexsort((mismatch, pairing))
        nearest = by_pairing[np.unique(pairing[by_pairing], return_index=True)[1]]
        keep = nearest[mismatch[nearest] <= transfer_tolerance]
    return descriptors_i.track_id[attachment_i[keep]], descriptors_j.track_id[attachment_j[keep]]






#========================================#
# PAIRS
#========================================#

def default_time_gap(descriptors_i: Descriptors, descriptors_j: Descriptors, max_offset: float) -> float:
    """Matching window (s): the largest pair offset, plus the longest a track goes between descriptors."""
    largest_gap = max(descriptors_i.max_describe_gap, descriptors_j.max_describe_gap)   # frames
    return PAIR_OFFSET_SPAN * max_offset + largest_gap / descriptors_i.fps


def associate_pair(descriptors_i: Descriptors, descriptors_j: Descriptors, max_offset: float,
                   transfer_tolerance: float | None = TRANSFER_TOLERANCE, ratio: float = RATIO,
                   max_time_gap: float | None = None) -> PairCandidates:
    """Candidate track pairs between two cameras, from their descriptors; max_offset bounds each |s| (s).

    max_time_gap: matching window (s); None = default_time_gap.
    """
    if max_time_gap is None:
        max_time_gap = default_time_gap(descriptors_i, descriptors_j, max_offset)
    rows_i, rows_j = match_keypoints(descriptors_i, descriptors_j, max_time_gap, ratio)
    track_i, track_j = transfer_tracks(descriptors_i, descriptors_j, rows_i, rows_j, transfer_tolerance)

    # One vote per keypoint match: a track attaches to at most one keypoint per frame
    pairs, votes = np.unique(np.stack([track_i, track_j], axis=1).reshape(-1, 2), axis=0,
                             return_counts=True)
    enough = votes >= MIN_VOTES
    return PairCandidates(cam_i=descriptors_i.cam, cam_j=descriptors_j.cam,
                          track_i=pairs[enough, 0].astype(INDEX_DTYPE),
                          track_j=pairs[enough, 1].astype(INDEX_DTYPE),
                          votes=votes[enough], n_keypoint_matches=len(rows_i))


def associate_cameras(cameras: dict[str, Camera], descriptors: dict[str, Descriptors], max_offset: float,
                      max_pair_angle: float | None = MAX_PAIR_ANGLE,
                      transfer_tolerance: float | None = TRANSFER_TOLERANCE, ratio: float = RATIO,
                      max_time_gap: float | None = None) -> dict[tuple[str, str], PairCandidates]:
    """Candidate track pairs for every camera pair within max_pair_angle -> {(cam_i, cam_j): PairCandidates}.

    Only cameras in `descriptors` are paired; max_time_gap None = default_time_gap.
    """
    pairs = camera_pairs({cam: cameras[cam] for cam in descriptors}, max_pair_angle)
    return {(cam_i, cam_j): associate_pair(descriptors[cam_i], descriptors[cam_j], max_offset,
                                           transfer_tolerance, ratio, max_time_gap)
            for cam_i, cam_j in tqdm(pairs, desc="Associating pairs", unit=" pair", leave=False)}
