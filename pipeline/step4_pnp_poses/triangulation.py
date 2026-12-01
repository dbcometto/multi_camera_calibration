"""Step 4b: Triangulation. Find the 3D position of a track from >= 2 placed cameras.

Linear (DLT) triangulation, then checks: positive depth in every camera,
reprojection error under 4 px, and a viewing ray angle of at least 1 degree.

Pose convention: x_cam = R X + t.
"""
import numpy as np


# ---------------------------------------------------------- triangulation
def triangulate(obs, poses):
    """Linear (DLT) triangulation from >=2 views. obs: {cam: xn}."""
    A = []
    for c, x in obs.items():
        R, t = poses[c]
        P = np.hstack([R, t[:, None]])
        A.append(x[0] * P[2] - P[0])
        A.append(x[1] * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.array(A))
    X = Vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def check_point(X, obs, poses, f_px, max_px=4.0, min_angle_deg=1.0):
    centers = []
    for c, x in obs.items():
        R, t = poses[c]
        Xc = R @ X + t
        if Xc[2] <= 0:
            return False
        if np.linalg.norm(Xc[:2] / Xc[2] - x) * f_px[c] > max_px:
            return False
        centers.append(-R.T @ t)
    # largest angle between viewing rays (small angle = unstable depth)
    rays = [(X - C) / np.linalg.norm(X - C) for C in centers]
    best = max(np.degrees(np.arccos(np.clip(r1 @ r2, -1, 1)))
               for i, r1 in enumerate(rays) for r2 in rays[i + 1:])
    return best >= min_angle_deg


def triangulate_all(tracks, poses, f_px):
    points = {}
    for tid, tr in enumerate(tracks):
        obs = {c: v[0] for c, v in tr.items() if c in poses}
        if len(obs) < 2:
            continue
        X = triangulate(obs, poses)
        if X is not None and check_point(X, obs, poses, f_px):
            points[tid] = X
    return points
