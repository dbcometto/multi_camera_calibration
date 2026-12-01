"""Step 4c: PnP. Place every camera into one frame (incremental, SfM style).

1. Seed: the best kept graph edge (most inliers). Camera A = world origin,
   camera B = two view pose with |t| set to ONE known baseline (the only
   metric information used, fixes the global scale).
2. Triangulate tracks seen by placed cameras.
3. Repeat: place the camera with the most 2D to 3D matches by PnP + RANSAC
   (scale comes from the 3D points), triangulate more, bundle adjust.

Pose convention: x_cam = R X + t (world = seed camera A frame).
"""
import cv2
import numpy as np

from ..step5_bundle_adjustment.bundle_adjustment import bundle_adjust
from .triangulation import triangulate_all


# ---------------------------------------------------------- registration
def register_pnp(cam, tracks, points, f_px, min_inliers=30):
    obj, img = [], []
    for tid, X in points.items():
        if cam in tracks[tid]:
            obj.append(X)
            img.append(tracks[tid][cam][0])
    if len(obj) < max(min_inliers, 6):
        return None, len(obj)
    obj = np.array(obj, np.float64)
    img = np.array(img, np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        obj, img, np.eye(3), None, reprojectionError=4.0 / f_px[cam],
        iterationsCount=2000, confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < min_inliers:
        return None, len(obj)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], np.eye(3), None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    return (R, tvec.ravel()), len(inl)


def incremental_sfm(graph, pairs, tracks, cams_obj, baseline_cm, ba_every=True, log=print):
    f_px = {c: cams_obj[c].K[0, 0] for c in cams_obj}
    a, b = max(graph["kept"], key=lambda e: pairs[e].n_inliers)
    p = pairs[(a, b)]
    poses = {a: (np.eye(3), np.zeros(3)),
             b: (p.R, p.t / np.linalg.norm(p.t) * baseline_cm)}
    log(f"  seed pair {a}-{b} ({p.n_inliers} inliers), scale from baseline {baseline_cm:.1f} cm")
    points = triangulate_all(tracks, poses, f_px)
    log(f"  triangulated {len(points)} points")
    order = [a, b]
    connected = {c for e in graph["kept"] for c in e}
    while True:
        todo = [c for c in connected if c not in poses]
        if not todo:
            break
        counts = {c: sum(1 for t in points if c in tracks[t]) for c in todo}
        c = max(counts, key=counts.get)
        pose, n = register_pnp(c, tracks, points, f_px)
        if pose is None:
            log(f"  could not register {c} ({counts[c]} 2D-3D matches); stopping")
            break
        poses[c] = pose
        order.append(c)
        points = triangulate_all(tracks, poses, f_px)
        log(f"  + {c}: PnP inliers {n}, points now {len(points)}")
        if ba_every and len(poses) >= 3:
            poses, points, _ = bundle_adjust(poses, points, tracks, f_px, fixed=a,
                                             max_points=8000, verbose=0)
    return poses, points, order, (a, b)


def rescale(poses, ref, other, baseline_cm):
    """BA leaves the overall scale free; re-apply the one known baseline."""
    Ca = -poses[ref][0].T @ poses[ref][1]
    Cb = -poses[other][0].T @ poses[other][1]
    s = baseline_cm / np.linalg.norm(Cb - Ca)
    return {c: (R, t * s) for c, (R, t) in poses.items()}, s
