"""Final experiments for Project 3: timing, camera sets, datasets, ablation, live view.

Each experiment runs the same pipeline as run_pipeline.py with one thing changed,
and writes one JSON row to results/experiments/<name>.json.

Usage (from the repo folder):
    python3 scripts/run_experiments.py                  # everything
    python3 scripts/run_experiments.py --only timing ablation
    python3 scripts/run_experiments.py --only plots     # redraw figures from saved JSON
Parts: timing, sets, datasets, ablation, live, plots
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from pipeline.step0_data.loader import DATA_DIR, frame_ids, load_cameras  # noqa: E402
from pipeline.step1_features.cache import load_features, load_matches  # noqa: E402
from pipeline.step1_features.features import match  # noqa: E402
from pipeline.step2_correspondences.online import OnlinePair  # noqa: E402
from pipeline.step3_pair_check.pose_graph import build_graph  # noqa: E402
from pipeline.step3_pair_check.two_view import gt_relative_pose  # noqa: E402
from pipeline.step4_pnp_poses.tracks import build_tracks  # noqa: E402
from pipeline.step4_pnp_poses.pnp import incremental_sfm, rescale  # noqa: E402
from pipeline.step5_bundle_adjustment.bundle_adjustment import bundle_adjust  # noqa: E402
from pipeline.evaluation.metrics import evaluate_poses, rotation_error_deg, translation_dir_error_deg  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "experiments")
SEQ = "171026_pose1"
SET_A = ["00_00", "00_01", "00_02", "00_03", "00_04", "00_07",
         "00_13", "00_18", "00_21", "00_24", "00_28", "00_29"]          # the main set
SET_B = ["00_17", "00_25", "00_11", "00_06", "00_08", "00_27",
         "00_10", "00_14", "00_16", "00_19", "00_23", "00_30"]          # other side of the dome, no camera shared
ALL_31 = [f"00_{i:02d}" for i in range(31)]
OTHER_SEQS = ["171204_pose1", "161029_sports1"]
WRONG_PAIR_DEG = 5.0          # a pair is "truly wrong" above this error (evaluation only)
LIVE_FRAMES = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30, 40, 53]



#----------# Data #----------#

def load_points(seq, cams, ids):
    """Keypoint positions only (descriptors are not needed after matching; saves RAM at 31 cameras)."""
    load_features(seq, cams, ids)            # builds the cache if missing
    pts = {}
    for c in cams:
        z = np.load(os.path.join(DATA_DIR, seq, "cache", f"feat_{c}.npz"))
        for f in ids:
            pts[(c, f)] = z[f"p{f}"].astype(np.float64)
    return pts


def _match_ratio(args):
    """Match one camera pair with a non-default ratio test, cached in its own folder."""
    seq, a, b, ids, ratio = args
    folder = os.path.join(DATA_DIR, seq, f"cache_ratio_{ratio:.2f}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"match_{a}_{b}.npz")
    if not os.path.exists(path):
        za = np.load(os.path.join(DATA_DIR, seq, "cache", f"feat_{a}.npz"))
        zb = np.load(os.path.join(DATA_DIR, seq, "cache", f"feat_{b}.npz"))
        np.savez(path, **{f"m{f}": match(za[f"d{f}"].astype(np.float32),
                                         zb[f"d{f}"].astype(np.float32), ratio=ratio) for f in ids})
    z = np.load(path)
    return {f: z[f"m{f}"] for f in ids}


def load_matches_ratio(seq, cams, ids, ratio):
    """Like load_matches, but with another Lowe ratio."""
    pairs = list(itertools.combinations(sorted(cams), 2))
    with Pool(12) as pool:
        res = pool.map(_match_ratio, [(seq, a, b, ids, ratio) for a, b in pairs])
    return dict(zip(pairs, res))



#----------# One run #----------#

def calibrate(seq, cams, ids, pts, matches, window=None, max_deg=5.0, keep_poses=False):
    """The full pipeline with switches; returns errors, graph check and time per step (s)."""
    C = {c: cam for c, cam in load_cameras(seq).items() if c in cams}
    sec = {}

    t = time.perf_counter()
    pairs = {}
    for (a, b), per_frame in matches.items():
        p = OnlinePair(C[a], C[b], window=window)
        for f in ids:
            m = per_frame[f]
            if len(m):
                p.add_frame(f, pts[(a, f)][m[:, 0]], pts[(b, f)][m[:, 1]], m[:, 0], m[:, 1])
            if window is not None:      # no pooling: re-estimate from each new frame alone
                p.update()
        if window is None:
            p.update()
        pairs[(a, b)] = p
    sec["two_view"] = time.perf_counter() - t

    t = time.perf_counter()
    g = build_graph(pairs, max_deg=max_deg)
    sec["pair_check"] = time.perf_counter() - t

    t = time.perf_counter()
    verified = {e: pairs[e].verified_matches() for e in g["kept"]}
    tracks = build_tracks({k: (v, None) for k, v in pts.items()}, verified, C, ids)
    sec["tracks"] = time.perf_counter() - t

    t = time.perf_counter()
    a, b = max(g["kept"], key=lambda e: pairs[e].n_inliers)
    baseline = float(np.linalg.norm(C[a].center_gt - C[b].center_gt))
    f_px = {c: C[c].K[0, 0] for c in C}
    poses, points, order, (ref, other) = incremental_sfm(g, pairs, tracks, C, baseline,
                                                         log=lambda *_: None)
    sec["pnp_and_ba"] = time.perf_counter() - t

    t = time.perf_counter()
    poses, points, ba = bundle_adjust(poses, points, tracks, f_px, fixed=ref, verbose=0)
    poses, _ = rescale(poses, ref, other, baseline)
    sec["final_ba"] = time.perf_counter() - t

    post = evaluate_poses(poses, C, ref)
    errs = {c: v for c, v in post.items() if c != ref}   # the reference camera is 0 by definition

    def pair_err(e):
        Rg, tg = gt_relative_pose(C[e[0]], C[e[1]])
        return max(rotation_error_deg(pairs[e].R, Rg), translation_dir_error_deg(pairs[e].t, tg))
    bad = {e for e, p in pairs.items() if p.R is not None and pair_err(e) > WRONG_PAIR_DEG}
    kept = set(g["kept"])
    row = dict(seq=seq, cams=len(cams), frames=len(ids), registered=len(poses),
               ref=ref, baseline_cm=baseline,
               rot_mean=float(np.mean([v["rot_deg"] for v in errs.values()])),
               rot_max=float(np.max([v["rot_deg"] for v in errs.values()])),
               pos_mean=float(np.mean([v["pos_cm"] for v in errs.values()])),
               pos_max=float(np.max([v["pos_cm"] for v in errs.values()])),
               reproj_median_px=float(ba["med_after"]),   # BA median, before rescaling (points and poses in the same scale)
               pairs=len(pairs), truly_wrong=len(bad), kept=len(kept), wrong_kept=len(kept & bad),
               sec=sec, sec_total=sum(sec.values()), per_camera=post)
    if keep_poses:
        row["poses"] = {c: dict(R=R.tolist(), t=t.tolist()) for c, (R, t) in poses.items()}
    return row


def safe(name, fn):
    """Run one experiment; a failure (e.g. too few matches) is recorded, not fatal."""
    t = time.perf_counter()
    try:
        row = fn()
    except Exception as e:  # noqa: BLE001
        row = dict(failed=f"{type(e).__name__}: {e}")
    row["name"] = name
    row["wall_s"] = time.perf_counter() - t
    if "failed" in row:
        print(f"  {name:28s} FAILED {row['failed']}", flush=True)
    else:
        print(f"  {name:28s} {row['registered']:2d}/{row['cams']} cams  "
              f"rot {row['rot_mean']:.3f} (max {row['rot_max']:.3f}) deg  "
              f"pos {row['pos_mean']:.2f} (max {row['pos_max']:.2f}) cm  "
              f"kept {row['kept']} ({row['wrong_kept']} wrong)  {row['wall_s']:.0f} s", flush=True)
    return row


def run_on(seq, cams, n_frames=None, **kw):
    """Load (building caches if needed, timed) and calibrate."""
    ids = frame_ids(seq, cams)[:n_frames]
    cold = not all(os.path.exists(os.path.join(DATA_DIR, seq, "cache", f"feat_{c}.npz")) for c in cams)
    t = time.perf_counter()
    pts = load_points(seq, cams, ids)
    t_feat = time.perf_counter() - t
    t = time.perf_counter()
    matches = load_matches(seq, cams, ids)
    t_match = time.perf_counter() - t
    row = calibrate(seq, cams, ids, pts, matches, **kw)
    row["load_s"] = dict(features=t_feat, matching=t_match, cold_cache=cold)
    return row


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(rows, f, indent=1)



#----------# Experiments #----------#

def exp_timing():
    """Time per step, main set, warm cache; plus cold cost from a fresh dataset run."""
    rows = [safe(f"timing run {i + 1}", lambda: run_on(SEQ, SET_A)) for i in range(3)]
    save("timing", rows)


def exp_sets():
    """Same recording, other cameras."""
    rows = [safe("set A (12 cams, main)", lambda: run_on(SEQ, SET_A)),
            safe("set B (12 other cams)", lambda: run_on(SEQ, SET_B)),
            safe("all 31 cams", lambda: run_on(SEQ, ALL_31))]
    save("sets", rows)


def exp_datasets():
    """Other recordings, same 12 camera positions."""
    rows = [safe(f"{s} set A", lambda s=s: run_on(s, SET_A)) for s in [SEQ] + OTHER_SEQS]
    rows += [safe(f"{s} set B", lambda s=s: run_on(s, SET_B)) for s in OTHER_SEQS]
    save("datasets", rows)


def exp_ablation():
    """Remove or change one part at a time, main set."""
    ids = frame_ids(SEQ, SET_A)
    pts = load_points(SEQ, SET_A, ids)
    base = load_matches(SEQ, SET_A, ids)
    rows = [safe("full method", lambda: calibrate(SEQ, SET_A, ids, pts, base)),
            safe("no pooling (1 frame at a time)", lambda: calibrate(SEQ, SET_A, ids, pts, base, window=1)),
            safe("no pair check", lambda: calibrate(SEQ, SET_A, ids, pts, base, max_deg=180.0))]
    for deg in [2.0, 10.0]:
        rows.append(safe(f"pair check {deg:g} deg", lambda d=deg: calibrate(SEQ, SET_A, ids, pts, base, max_deg=d)))
    for ratio in [0.6, 0.7, 0.8]:
        rows.append(safe(f"ratio test {ratio}", lambda r=ratio: calibrate(
            SEQ, SET_A, ids, pts, load_matches_ratio(SEQ, SET_A, ids, r))))
    for k in [5, 10, 20]:
        sub = {e: {f: m[f] for f in ids[:k]} for e, m in base.items()}
        rows.append(safe(f"first {k} frames", lambda k=k, sub=sub: calibrate(SEQ, SET_A, ids[:k], pts, sub)))
    save("ablation", rows)


def exp_live():
    """Poses after each new frame, for the 'calibration on the fly' animation."""
    ids = frame_ids(SEQ, SET_A)
    pts = load_points(SEQ, SET_A, ids)
    base = load_matches(SEQ, SET_A, ids)
    rows = []
    for k in [k for k in LIVE_FRAMES if k <= len(ids)]:
        sub = {e: {f: m[f] for f in ids[:k]} for e, m in base.items()}
        rows.append(safe(f"live {k} frames", lambda k=k, sub=sub: calibrate(
            SEQ, SET_A, ids[:k], pts, sub, keep_poses=True)))
        rows[-1]["k"] = k
    save("live", rows)



#----------# Main #----------#

PARTS = dict(timing=exp_timing, sets=exp_sets, datasets=exp_datasets,
             ablation=exp_ablation, live=exp_live)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(PARTS) + ["plots"])
    args = ap.parse_args()
    for name in args.only:
        if name == "plots":
            from make_experiment_figures import main as plots
            plots()
            continue
        print(f"\n== {name} ==", flush=True)
        PARTS[name]()


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
