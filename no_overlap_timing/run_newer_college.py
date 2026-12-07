import argparse
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from background_spline import estimate_offset
from calib import load_kalibr, relative_extrinsic
from frames import bag_frames, folder_frames
from hand_eye import extrinsic_errors, solve_hand_eye
from motion import RateTracker, describe, metric_motion, mono_motion, stereo_points


def parse_args():
    ap = argparse.ArgumentParser(description="Moving rig, no overlap: time offset and extrinsics of the side cameras")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bag", nargs="+", help="rosbag file(s) of one sequence")
    src.add_argument("--images", help="folder with one subfolder of timestamped images per camera")
    ap.add_argument("--calib", nargs="+", required=True, help="Kalibr camchain yaml file(s)")
    ap.add_argument("--sequence", default="quad_easy")
    ap.add_argument("--ref", default="cam1", help="reference camera (left front)")
    ap.add_argument("--partner", default="cam0", help="stereo partner of the reference camera (right front)")
    ap.add_argument("--sides", nargs="+", default=["cam3", "cam4"])
    ap.add_argument("--inject_ms", nargs="+", type=float, default=[37.0, -23.0],
                    help="known offset added to each side camera's timestamps, same order as --sides")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--kf_spacing", type=float, default=0.5)
    ap.add_argument("--kf_gaps", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--max_offset", type=float, default=0.5)
    ap.add_argument("--knot_spacing", type=float, default=0.1)
    ap.add_argument("--max_depth", type=float, default=20.0, help="farthest stereo point (m) used for the metric rig motion")
    ap.add_argument("--min_angle", type=float, default=2.0, help="smallest rotation (deg) a motion needs to be used in hand-eye")
    ap.add_argument("--online_step", type=float, default=15.0)
    ap.add_argument("--topic_fmt", default="/alphasense_driver_ros/{cam}/compressed")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def expand(patterns):
    # Windows terminals do not expand *.bag, so do it here
    paths = []
    for p in patterns:
        paths.extend(sorted(glob.glob(p)) or [p])
    return paths


def frame_stream(args, cams):
    if args.bag:
        return bag_frames(args.bag, cams, args.start, args.duration, args.topic_fmt)
    return folder_frames(args.images, cams, args.start, args.duration)


def key(t):
    return int(round(t * 1e6))


def nearest(times, target, max_dist):
    i = int(np.argmin(np.abs(times - target)))
    return times[i] if abs(times[i] - target) <= max_dist else None


def chunk_spread(t_ref, w_ref, t_side, w_side, args, n_chunks=4):
    # repeatability: estimate the offset separately on equal slices of the sequence
    edges = np.linspace(t_ref[0], t_ref[-1], n_chunks + 1)
    values = []
    for a, b in zip(edges[:-1], edges[1:]):
        mr = (t_ref >= a) & (t_ref <= b)
        ms = (t_side >= a) & (t_side <= b)
        res = estimate_offset(t_ref[mr], w_ref[mr], t_side[ms], w_side[ms], args.max_offset, args.knot_spacing)
        if res is not None:
            values.append(res["delta"])
    return values


def homogeneous(R):
    T = np.eye(4)
    T[:3, :3] = R
    return T


def plot_alignment(path, side, t_ref, w_ref, t_side, w_side, delta, inject):
    mid = 0.5 * (t_ref[0] + t_ref[-1])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, shift, title in [(axes[0], 0.0, f"raw timestamps ({inject * 1000:+.0f} ms injected)"),
                             (axes[1], delta, f"after correction ({delta * 1000:+.1f} ms estimated)")]:
        mr = (t_ref > mid) & (t_ref < mid + 6)
        ms = (t_side - shift > mid) & (t_side - shift < mid + 6)
        ax.plot(t_ref[mr] - mid, np.linalg.norm(w_ref[mr], axis=1), label="reference camera")
        ax.plot(t_side[ms] - shift - mid, np.linalg.norm(w_side[ms], axis=1), label=side, alpha=0.8)
        ax.set_ylabel("|omega| (rad/s)")
        ax.set_title(title)
        ax.legend(loc="upper right")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_xcorr(path, side, lags, corr, delta, inject):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(lags * 1000, corr)
    ax.axvline(inject * 1000, color="k", linestyle="--", label="injected")
    ax.axvline(delta * 1000, color="r", linestyle=":", label="estimated")
    ax.set_xlabel("offset (ms)")
    ax.set_ylabel("correlation of |omega|")
    ax.set_title(f"{side}: turning-speed correlation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_online(path, side, rows):
    rows = [r for r in rows if r["offset_error_ms"] is not None]
    if not rows:
        return
    secs = [r["seconds"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].plot(secs, [abs(r["offset_error_ms"]) for r in rows], "o-")
    axes[0].set_ylabel("|offset error| (ms)")
    for name, style in [("rot_err_deg", "o-"), ("rot_err_deg_uncorrected", "x--")]:
        axes[1].plot(secs, [r[name] if r[name] is not None else np.nan for r in rows], style,
                     label="timing corrected" if "unc" not in name else "not corrected")
    axes[1].set_ylabel("rotation error (deg)")
    axes[1].legend()
    for name, style in [("trans_err_cm", "o-"), ("trans_err_cm_uncorrected", "x--")]:
        axes[2].plot(secs, [r[name] if r[name] is not None else np.nan for r in rows], style,
                     label="timing corrected" if "unc" not in name else "not corrected")
    axes[2].set_ylabel("translation error (cm)")
    axes[2].legend()
    for ax in axes:
        ax.set_xlabel("seconds of video used")
    fig.suptitle(f"{side}: estimates as frames arrive")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    if len(args.inject_ms) != len(args.sides):
        raise SystemExit("--inject_ms needs one value per side camera")
    out = Path(args.out or f"results/experiments/no_overlap_newer_college/{args.sequence}")
    out.mkdir(parents=True, exist_ok=True)

    if args.bag:
        args.bag = expand(args.bag)
    cams = load_kalibr(expand(args.calib))
    all_cams = [args.ref, args.partner] + args.sides
    inject = {side: ms / 1000.0 for side, ms in zip(args.sides, args.inject_ms)}
    T_partner_ref = relative_extrinsic(cams, args.partner, args.ref)
    gt = {side: relative_extrinsic(cams, args.ref, side) for side in args.sides}

    # pass 1: every camera's own angular rate from its view of the static background
    trackers = {c: RateTracker(cams[c]) for c in [args.ref] + args.sides}
    frame_times = {c: [] for c in all_cams}
    for cam, t, img in frame_stream(args, all_cams):
        t += inject.get(cam, 0.0)
        frame_times[cam].append(t)
        if cam in trackers:
            trackers[cam].update(t, img)
    frame_times = {c: np.array(v) for c, v in frame_times.items()}
    t_ref, w_ref, _ = trackers[args.ref].rates()
    t_first = t_ref[0]

    # background-spline time offset for each side camera, on all data and as data arrives
    timing = {}
    for side in args.sides:
        t_side, w_side, _ = trackers[side].rates()
        full = estimate_offset(t_ref, w_ref, t_side, w_side, args.max_offset, args.knot_spacing)
        if full is None:
            raise SystemExit(f"not enough rate samples to time {side}")
        chunks = chunk_spread(t_ref, w_ref, t_side, w_side, args)
        online = []
        for secs in np.arange(args.online_step, t_ref[-1] - t_first + args.online_step, args.online_step):
            mr, ms = t_ref <= t_first + secs, t_side <= t_first + secs
            res = estimate_offset(t_ref[mr], w_ref[mr], t_side[ms], w_side[ms], args.max_offset, args.knot_spacing)
            online.append((float(min(secs, t_ref[-1] - t_first)), res))
        timing[side] = {"full": full, "chunks": chunks, "online": online, "t": t_side, "w": w_side}
        plot_alignment(out / f"fig_rate_alignment_{side}.png", side, t_ref, w_ref, t_side, w_side,
                       full["delta"], inject[side])
        plot_xcorr(out / f"fig_xcorr_{side}.png", side, full["lags"], full["corr"], full["delta_coarse"], inject[side])

    # choose keyframes on the reference clock and the matching frames of every other camera
    kf_times = []
    for t in frame_times[args.ref]:
        if not kf_times or t >= kf_times[-1] + args.kf_spacing - 1e-6:
            kf_times.append(t)
    period = np.median(np.diff(frame_times[args.ref]))
    needed = {c: set() for c in all_cams}
    pick = {c: {} for c in all_cams}
    for t in kf_times:
        needed[args.ref].add(key(t))
        pick[args.ref][key(t)] = t
        tp = nearest(frame_times[args.partner], t, 0.005)
        if tp is not None:
            needed[args.partner].add(key(tp))
            pick[args.partner][key(t)] = tp
        for side in args.sides:
            delta = timing[side]["full"]["delta"]
            for label, shift in [("corrected", delta), ("uncorrected", 0.0)]:
                ts = nearest(frame_times[side] - shift, t, 0.6 * period)
                if ts is not None:
                    needed[side].add(key(ts + shift))
                    pick[side][(label, key(t))] = ts + shift

    # pass 2: SIFT features on the chosen frames only
    feats = {c: {} for c in all_cams}
    for cam, t, img in frame_stream(args, all_cams):
        t += inject.get(cam, 0.0)
        if key(t) in needed[cam]:
            feats[cam][key(t)] = describe(cams[cam], img)

    thr_e = {c: 1.0 / cams[c].focal for c in all_cams}
    thr_s = 2.0 / cams[args.ref].focal
    stereo = {}
    for t in kf_times:
        tp = pick[args.partner].get(key(t))
        if tp is not None and key(t) in feats[args.ref] and key(tp) in feats[args.partner]:
            stereo[key(t)] = stereo_points(feats[args.ref][key(t)], feats[args.partner][key(tp)], T_partner_ref, thr_s,
                                           max_depth=args.max_depth)

    # metric reference motions from the front pair, matched with up-to-scale side motions
    ref_motions = []
    for i, ti in enumerate(kf_times):
        for gap in args.kf_gaps:
            if i + gap >= len(kf_times) or key(ti) not in stereo:
                continue
            tj = kf_times[i + gap]
            pts, desc = stereo[key(ti)]
            if len(pts) < 30 or key(tj) not in feats[args.ref]:
                continue
            A = metric_motion(pts, desc, feats[args.ref][key(tj)], thr_s)
            if A is not None:
                ref_motions.append((ti, tj, A[0]))

    results = {"sequence": args.sequence, "reference": args.ref, "partner": args.partner,
               "n_keyframes": len(kf_times), "n_reference_motions": len(ref_motions), "sides": {}}
    print(f"\n{args.sequence}: {len(kf_times)} keyframes, {len(ref_motions)} metric reference motions")
    for side in args.sides:
        side_motions = {}
        for label in ("corrected", "uncorrected"):
            pairs = []
            for ti, tj, A in ref_motions:
                si, sj = pick[side].get((label, key(ti))), pick[side].get((label, key(tj)))
                if si is None or sj is None or key(si) not in feats[side] or key(sj) not in feats[side]:
                    continue
                B = mono_motion(feats[side][key(si)], feats[side][key(sj)], thr_e[side])
                if B is not None:
                    pairs.append((tj, A, B[0]))
            side_motions[label] = pairs

        def hand_eye_until(label, t_limit):
            pairs = [p for p in side_motions[label] if p[0] <= t_limit]
            return solve_hand_eye([p[1] for p in pairs], [p[2] for p in pairs], min_angle_deg=args.min_angle)

        full = timing[side]["full"]
        he = {label: hand_eye_until(label, np.inf) for label in ("corrected", "uncorrected")}
        rate_rot_err = extrinsic_errors(homogeneous(full["R_ref_side"]), gt[side])["rotation_error_deg"]
        he_err = {label: extrinsic_errors(he[label]["T_ref_side"], gt[side]) if he[label] else None for label in he}

        online_rows = []
        for secs, res in timing[side]["online"]:
            row = {"seconds": secs,
                   "offset_ms": None if res is None else 1000 * res["delta"],
                   "offset_error_ms": None if res is None else 1000 * (res["delta"] - inject[side])}
            for label, suffix in [("corrected", ""), ("uncorrected", "_uncorrected")]:
                h = hand_eye_until(label, t_first + secs)
                e = extrinsic_errors(h["T_ref_side"], gt[side]) if h else None
                row["rot_err_deg" + suffix] = None if e is None else e["rotation_error_deg"]
                row["trans_err_cm" + suffix] = None if e is None else 100 * e["translation_error_m"]
            online_rows.append(row)
        with open(out / f"online_{side}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(online_rows[0].keys()))
            writer.writeheader()
            writer.writerows(online_rows)
        plot_online(out / f"fig_online_{side}.png", side, online_rows)

        chunks_ms = [1000 * c for c in timing[side]["chunks"]]
        results["sides"][side] = {
            "injected_offset_ms": 1000 * inject[side],
            "offset_coarse_ms": 1000 * full["delta_coarse"],
            "offset_spline_ms": 1000 * full["delta"],
            "offset_error_ms": 1000 * (full["delta"] - inject[side]),
            "offset_chunks_ms": chunks_ms,
            "offset_chunk_std_ms": float(np.std(chunks_ms)) if len(chunks_ms) > 1 else None,
            "rate_samples": full["n_samples"],
            "rate_rms_residual_before_after": [full["rms_rate_residual_coarse"], full["rms_rate_residual"]],
            "rate_axis_spread": full["axis_spread"],
            "rotation_from_rates_error_deg": rate_rot_err,
            "hand_eye": {label: None if he[label] is None else {
                "T_ref_side": he[label]["T_ref_side"].tolist(),
                "n_motions": he[label]["n_motions"], "n_rejected": he[label]["n_rejected"],
                "axis_spread": he[label]["axis_spread"], **he_err[label]} for label in he},
            "T_ref_side_kalibr": gt[side].tolist(),
        }

        r = results["sides"][side]
        print(f"{side}: offset injected {r['injected_offset_ms']:+.1f} ms, estimated {r['offset_spline_ms']:+.2f} ms "
              f"(error {r['offset_error_ms']:+.2f} ms, spread over quarters {r['offset_chunk_std_ms'] or float('nan'):.2f} ms)")
        print(f"{side}: rotation from rates {rate_rot_err:.2f} deg")
        for label in ("corrected", "uncorrected"):
            e = he_err[label]
            if e is None:
                print(f"{side}: hand-eye ({label} timing) failed, too few rotating motions")
            else:
                print(f"{side}: hand-eye ({label} timing) rotation {e['rotation_error_deg']:.2f} deg, "
                      f"translation {100 * e['translation_error_m']:.1f} cm, {he[label]['n_motions']} motions")

    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
