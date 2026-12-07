import argparse

import numpy as np
from scipy.spatial.transform import Rotation

from background_spline import estimate_offset
from hand_eye import extrinsic_errors, solve_hand_eye


def rig_path(t, rotation_scale):
    # smooth handheld-like motion: mostly yaw, some pitch and roll, walking forward around a loop
    yaw = 0.08 * t + 0.35 * np.sin(1.8 * t)
    # slow look-around plus the ~2 Hz bob and ~1 Hz sway of a handheld rig while walking
    pitch = rotation_scale * (0.15 * np.sin(0.9 * t + 1.0) + 0.05 * np.sin(3.1 * t)) + 0.02 * np.sin(11.3 * t)
    roll = rotation_scale * (0.12 * np.sin(1.7 * t + 0.4) + 0.04 * np.sin(4.3 * t)) + 0.025 * np.sin(5.65 * t + 0.3)
    R = Rotation.from_euler("zyx", np.c_[yaw, pitch, roll]).as_matrix()
    p = np.c_[8 * np.cos(0.08 * t), 8 * np.sin(0.08 * t), 0.03 * np.sin(2 * np.pi * 1.8 * t)]
    return R, p


def poses(t, rotation_scale):
    R, p = rig_path(t, rotation_scale)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p
    return T


def body_rates(t, rotation_scale, h=1e-4):
    R0, _ = rig_path(t - h, rotation_scale)
    R1, _ = rig_path(t + h, rotation_scale)
    rel = np.einsum("nji,njk->nik", R0, R1)
    return Rotation.from_matrix(rel).as_rotvec() / (2 * h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta_ms", type=float, default=37.0)
    ap.add_argument("--rate_noise", type=float, default=0.05)
    ap.add_argument("--rotation_scale", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=120.0)
    args = ap.parse_args()
    rng = np.random.default_rng(1)

    X_gt = np.eye(4)
    X_gt[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    X_gt[:3, 3] = [0.08, -0.02, -0.06]
    delta = args.delta_ms / 1000.0

    t = np.arange(0, args.duration, 1 / 30) + 1 / 60
    w_ref = body_rates(t, args.rotation_scale)
    w_side = w_ref @ X_gt[:3, :3]
    w_ref = w_ref + rng.normal(0, args.rate_noise, w_ref.shape)
    w_side = w_side + rng.normal(0, args.rate_noise, w_side.shape)
    timing = estimate_offset(t, w_ref, t + delta, w_side)

    kf = np.arange(1, args.duration - 1, 0.5)
    T_ref = poses(kf, args.rotation_scale)
    T_side = T_ref @ X_gt
    A, B = [], []
    for i in range(len(kf)):
        for gap in (1, 2):
            j = i + gap
            if j >= len(kf):
                continue
            Tj_i_ref = np.linalg.inv(T_ref[j]) @ T_ref[i]
            Tj_i_side = np.linalg.inv(T_side[j]) @ T_side[i]
            noise = np.eye(4)
            noise[:3, :3] = Rotation.from_rotvec(rng.normal(0, np.radians(0.1), 3)).as_matrix()
            noise[:3, 3] = rng.normal(0, 0.005, 3)
            Tj_i_ref = noise @ Tj_i_ref
            Tj_i_side[:3, :3] = Rotation.from_rotvec(rng.normal(0, np.radians(0.1), 3)).as_matrix() @ Tj_i_side[:3, :3]
            d = Tj_i_side[:3, 3] + rng.normal(0, 0.01 * np.linalg.norm(Tj_i_side[:3, 3]), 3)
            Tj_i_side[:3, 3] = d / np.linalg.norm(d)
            A.append(Tj_i_ref)
            B.append(Tj_i_side)
    he = solve_hand_eye(A, B)

    rate_rot_err = extrinsic_errors(np.block([[timing["R_ref_side"], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]), X_gt)
    he_err = extrinsic_errors(he["T_ref_side"], X_gt)
    print(f"true offset {args.delta_ms:.1f} ms | coarse {1000 * timing['delta_coarse']:.2f} ms | "
          f"spline {1000 * timing['delta']:.2f} ms")
    print(f"rotation from rates: {rate_rot_err['rotation_error_deg']:.3f} deg")
    print(f"hand-eye: rotation {he_err['rotation_error_deg']:.3f} deg, translation {100 * he_err['translation_error_m']:.2f} cm "
          f"({he['n_motions']} motions)")


if __name__ == "__main__":
    main()
