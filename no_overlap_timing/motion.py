from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def pose_from_essential(n1, n2, thr):
    # R and unit t with points in frame 2 = R @ points in frame 1 + t, plus RANSAC and cheirality inlier counts
    if len(n1) < 8:
        return None
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=thr)
    if E is None or E.shape[0] < 3:
        return None
    E = E[:3]
    n_ransac = int(mask.sum())
    # of the two rotations in E, the true one is the smaller turn for motions under 90 degrees
    R1, R2, _ = cv2.decomposeEssentialMat(E)
    R = min((R1, R2), key=lambda M: np.linalg.norm(Rotation.from_matrix(M).as_rotvec()))
    n_cheiral, Rc, t, _ = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask.copy())
    t_ok = np.allclose(Rc, R, atol=1e-6)
    return {"R": R, "t": t.ravel(), "n_ransac": n_ransac, "n_cheiral": int(n_cheiral), "t_ok": t_ok}


class RateTracker:
    # angular velocity of one camera, measured only from its own view of the static background
    def __init__(self, cam, stride=3, max_corners=500, pixel_thr=1.0, min_inliers=40, max_rate=8.0):
        self.cam = cam
        self.stride = stride
        self.max_corners = max_corners
        self.thr = pixel_thr / cam.focal
        self.min_inliers = min_inliers
        self.max_rate = max_rate
        self.history = deque(maxlen=stride + 1)
        self.samples = []

    def update(self, t, gray):
        self.history.append((t, gray))
        if len(self.history) <= self.stride:
            return
        t0, g0 = self.history[0]
        dt = t - t0
        if dt <= 0 or dt > 2.0 * self.stride / 30.0:
            return
        # track corners from the frame `stride` steps back, with a forward-backward check
        pts = cv2.goodFeaturesToTrack(g0, self.max_corners, 0.01, 10)
        if pts is None:
            return
        pts = pts.astype(np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(g0, gray, pts, None, **LK_PARAMS)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, g0, nxt, None, **LK_PARAMS)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.0)
        n1, ok1 = self.cam.normalize(pts[good].reshape(-1, 2))
        n2, ok2 = self.cam.normalize(nxt[good].reshape(-1, 2))
        ok = ok1 & ok2
        result = pose_from_essential(n1[ok], n2[ok], self.thr)
        if result is None or result["n_ransac"] < self.min_inliers:
            return
        omega = -Rotation.from_matrix(result["R"]).as_rotvec() / dt
        if np.linalg.norm(omega) < self.max_rate:
            self.samples.append((0.5 * (t + t0), *omega, result["n_ransac"]))

    def rates(self):
        arr = np.array(self.samples, dtype=np.float64).reshape(-1, 5)
        order = np.argsort(arr[:, 0])
        return arr[order, 0], arr[order, 1:4], arr[order, 4]


class Features:
    def __init__(self, pts, desc):
        self.pts = pts
        self.desc = desc


_sift = None


def describe(cam, gray, n_features=3000):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=0.01)
    kps, desc = _sift.detectAndCompute(gray, None)
    if desc is None:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    px = np.array([k.pt for k in kps])
    norm, ok = cam.normalize(px)
    return Features(norm[ok], desc[ok])


def match(desc1, desc2, ratio=0.75):
    if len(desc1) < 2 or len(desc2) < 2:
        return np.zeros((0, 2), int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = bf.knnMatch(desc1, desc2, k=2)
    bwd = bf.knnMatch(desc2, desc1, k=2)
    best_back = {m[0].queryIdx: m[0].trainIdx for m in bwd if len(m) == 2 and m[0].distance < ratio * m[1].distance}
    pairs = [(m[0].queryIdx, m[0].trainIdx) for m in fwd
             if len(m) == 2 and m[0].distance < ratio * m[1].distance and best_back.get(m[0].trainIdx) == m[0].queryIdx]
    return np.array(pairs, int).reshape(-1, 2)


def mono_motion(f1, f2, thr, min_inliers=40):
    # up-to-scale motion of one camera between two keyframes, as T_2_1 with a unit translation
    m = match(f1.desc, f2.desc)
    result = pose_from_essential(f1.pts[m[:, 0]], f2.pts[m[:, 1]], thr) if len(m) else None
    if result is None or not result["t_ok"] or result["n_cheiral"] < min_inliers:
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = result["R"], result["t"]
    return T, result["n_cheiral"]


def stereo_points(ref_f, partner_f, T_partner_ref, thr, max_depth=20.0):
    # triangulate matches between the calibrated front pair, in the reference camera frame
    m = match(ref_f.desc, partner_f.desc)
    if len(m) < 10:
        return np.zeros((0, 3)), np.zeros((0, 128), np.float32)
    x1, x2 = ref_f.pts[m[:, 0]], partner_f.pts[m[:, 1]]
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = T_partner_ref[:3]
    Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
    X = (Xh[:3] / Xh[3]).T
    X2 = X @ T_partner_ref[:3, :3].T + T_partner_ref[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = np.linalg.norm(X[:, :2] / X[:, 2:] - x1, axis=1)
        e2 = np.linalg.norm(X2[:, :2] / X2[:, 2:] - x2, axis=1)
    ok = (X[:, 2] > 0.3) & (X2[:, 2] > 0.3) & (X[:, 2] < max_depth) & (e1 < thr) & (e2 < thr)
    return X[ok], ref_f.desc[m[ok, 0]]


def metric_motion(points_i, desc_i, f_j, thr, min_inliers=30):
    # metric T_j_i of the reference camera from stereo points at keyframe i seen again at keyframe j
    m = match(desc_i, f_j.desc)
    if len(m) < min_inliers:
        return None
    obj = points_i[m[:, 0]].astype(np.float64)
    img = f_j.pts[m[:, 1]].astype(np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, np.eye(3), None, reprojectionError=thr,
                                             iterationsCount=300, confidence=0.999)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], np.eye(3), None, rvec, tvec)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    return T, len(inl)
