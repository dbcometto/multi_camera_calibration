"""Step 3a: Geometry. Camera pairs, the fundamental matrix, epipolar distances, and moving tracks.

Everything here uses the known calibration only (no time): Step 3b tests it at each offset.
"""
from itertools import combinations

import numpy as np

from temporal.timing_pipeline.step0_data.loader import Camera
from temporal.timing_pipeline.step1_tracks.tracker import Tracks


#========================================#
# CONFIG
#========================================#

MAX_PAIR_ANGLE = 90.0           # deg between viewing directions; wider pairs see other surfaces (None = all)
MIN_MOTION = 10.0               # px; a track moves if its bounding box diagonal is at least this







#========================================#
# CAMERA PAIRS
#========================================#

def viewing_angle(camera_i: Camera, camera_j: Camera) -> float:
    """Angle between two cameras' optical axes (deg)."""
    cosine = np.clip(camera_i.R[2] @ camera_j.R[2], -1.0, 1.0)     # R's last row is the optical axis
    return float(np.degrees(np.arccos(cosine)))


def camera_pairs(cameras: dict[str, Camera], max_angle: float | None = MAX_PAIR_ANGLE) -> list[tuple[str, str]]:
    """Camera pairs (i before j, in the order of `cameras`) viewing within max_angle (None = all)."""
    return [(cam_i, cam_j) for cam_i, cam_j in combinations(cameras, 2)
            if max_angle is None or viewing_angle(cameras[cam_i], cameras[cam_j]) <= max_angle]







#========================================#
# EPIPOLAR
#========================================#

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


def epipole(fundamental: np.ndarray) -> np.ndarray:
    """Camera j's epipole (3,), homogeneous, unit norm: every epipolar line F x_i in j passes through it (e^T F = 0)."""
    left_vectors, _, _ = np.linalg.svd(fundamental)
    return left_vectors[:, -1]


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
# MOTION
#========================================#

def moving_track_ids(tracks: Tracks, min_motion: float = MIN_MOTION) -> np.ndarray:
    """Ids of the tracks whose undistorted positions span at least min_motion px."""
    rows_per_track = tracks.track_rows()
    extents = np.array([np.linalg.norm(np.ptp(tracks.xy_undistorted[rows], axis=0))
                        for rows in rows_per_track])                                  # px
    first_rows = np.array([rows[0] for rows in rows_per_track], dtype=int)
    return tracks.track_id[first_rows[extents >= min_motion]]
