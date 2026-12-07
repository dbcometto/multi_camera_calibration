import numpy as np
from scipy.spatial.transform import Rotation


def kabsch(src, dst, weights=None):
    # rotation R that best maps src vectors onto dst vectors (dst ~ R @ src)
    w = np.ones(len(src)) if weights is None else weights
    H = (src * w[:, None]).T @ dst
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def rotation_angle_deg(R):
    return np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))


def axis_spread(vectors):
    # how many independent rotation axes the data excites, as normalized singular values
    if len(vectors) < 3:
        return [0.0, 0.0, 0.0]
    u = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    s = np.linalg.svd(u, compute_uv=False)
    return (s / s[0]).tolist()


def solve_hand_eye(motions_ref, motions_side, min_angle_deg=2.0):
    # inputs are T_j_i per keyframe pair (side translations are unit length); solves A X = X B for X = T_ref_side
    A_list, B_list = [], []
    for Tr, Ts in zip(motions_ref, motions_side):
        A, B = np.linalg.inv(Tr), np.linalg.inv(Ts)
        if min(rotation_angle_deg(A[:3, :3]), rotation_angle_deg(B[:3, :3])) >= min_angle_deg:
            A_list.append(A)
            B_list.append(B)
    if len(A_list) < 3:
        return None

    a = np.array([Rotation.from_matrix(A[:3, :3]).as_rotvec() for A in A_list])
    b = np.array([Rotation.from_matrix(B[:3, :3]).as_rotvec() for B in B_list])
    keep = np.ones(len(a), bool)
    for _ in range(3):
        R_X = kabsch(b[keep], a[keep])
        err = np.linalg.norm(a - b @ R_X.T, axis=1)
        keep = err < max(3.0 * np.median(err[keep]), np.radians(0.5))

    # (R_A - I) t_X - lambda_i R_X b_hat_i = -t_A, one unknown scale per side motion
    idx = np.flatnonzero(keep)
    n = len(idx)
    M = np.zeros((3 * n, 3 + n))
    rhs = np.zeros(3 * n)
    for row, k in enumerate(idx):
        A, B = A_list[k], B_list[k]
        b_hat = B[:3, 3] / max(np.linalg.norm(B[:3, 3]), 1e-12)
        M[3 * row:3 * row + 3, :3] = A[:3, :3] - np.eye(3)
        M[3 * row:3 * row + 3, 3 + row] = -R_X @ b_hat
        rhs[3 * row:3 * row + 3] = -A[:3, 3]
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)

    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R_X, sol[:3]
    return {"T_ref_side": X, "n_motions": int(n), "n_rejected": int(len(a) - n),
            "axis_spread": axis_spread(a[keep])}


def extrinsic_errors(T_est, T_gt):
    rot_err = rotation_angle_deg(T_est[:3, :3].T @ T_gt[:3, :3])
    trans_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    return {"rotation_error_deg": float(rot_err), "translation_error_m": trans_err}
