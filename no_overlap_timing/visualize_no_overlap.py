import argparse
import csv
import glob
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from background_spline import estimate_offset
from calib import load_kalibr, relative_extrinsic
from frames import bag_frames, folder_frames
from motion import LK_PARAMS, RateTracker, match, metric_motion, Features, stereo_points

BLUE, ORANGE, GREEN, YELLOW, RED, GREY = "#2b7bdf", "#f26b2a", "#00b388", "#f2a900", "#e05555", "#555555"
CAM_COLORS = {"cam1": BLUE, "cam0": GREEN, "cam3": ORANGE, "cam4": YELLOW}
CAM_NAMES = {"cam1": "cam1 (left front)", "cam0": "cam0 (right front)", "cam3": "cam3 (right side)",
             "cam4": "cam4 (left side)"}

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
})


def parse_args():
    ap = argparse.ArgumentParser(description="Step-by-step figures for the moving-rig, no-overlap pipeline")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--bag", nargs="+")
    src.add_argument("--images")
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--sequence", default="quad_easy")
    ap.add_argument("--ref", default="cam1")
    ap.add_argument("--partner", default="cam0")
    ap.add_argument("--sides", nargs="+", default=["cam3", "cam4"])
    ap.add_argument("--inject_ms", nargs="+", type=float, default=[37.0, -23.0])
    ap.add_argument("--start", type=float, default=60.0, help="seconds into the sequence where the window starts")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--kf_spacing", type=float, default=0.5)
    ap.add_argument("--topic_fmt", default="/alphasense_driver_ros/{cam}/compressed")
    ap.add_argument("--results", default=None, help="folder written by run_newer_college.py for this sequence")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def expand(patterns):
    paths = []
    for p in patterns:
        paths.extend(sorted(glob.glob(p)) or [p])
    return paths


_sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.01)


def detect(cam, gray):
    # SIFT keeping both pixel and normalized coordinates, so matches can be drawn on the raw image
    kps, desc = _sift.detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2)), Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    px = np.array([k.pt for k in kps])
    norm, ok = cam.normalize(px)
    return px[ok], Features(norm[ok], desc[ok])


def to_color(gray):
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def label(img, text):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(img, (0, 0), (w + 12, 30), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def draw_matches(img1, img2, p1, p2, names, max_lines=60, seed=0):
    # side-by-side images with one colored line per match, like the overlap pipeline's figure
    rng = np.random.default_rng(seed)
    canvas = np.hstack([img1, img2])
    w = img1.shape[1]
    idx = rng.permutation(len(p1))[:max_lines]
    for i in idx:
        color = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[rng.integers(0, 180), 160, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        a = tuple(int(v) for v in p1[i])
        b = (int(p2[i][0]) + w, int(p2[i][1]))
        cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 4, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, b, 4, color, 1, cv2.LINE_AA)
    label(canvas, names[0])
    right = canvas[:, w:]
    label(right, names[1])
    return canvas


def fig_rig_views(path, views, order):
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 3.6))
    for ax, cam in zip(axes, order):
        ax.imshow(views[cam], cmap="gray")
        ax.set_title(CAM_NAMES.get(cam, cam), color=CAM_COLORS.get(cam, GREY), fontsize=11)
        ax.axis("off")
    fig.suptitle("What the rig sees at one instant: the side cameras share no view with the front pair",
                 fontweight="bold", x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_own_motion(path, flows, order):
    # each camera tracks its own background between two nearby frames
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 3.6))
    for ax, cam in zip(axes, order):
        img, p1, p2, inl, omega = flows[cam]
        canvas = to_color(img)
        for a, b, ok in zip(p1, p2, inl):
            tip = a + 3.0 * (b - a)
            color = (40, 230, 40) if ok else (60, 60, 240)
            cv2.arrowedLine(canvas, tuple(int(v) for v in a), tuple(int(v) for v in tip), color, 2, cv2.LINE_AA, tipLength=0.3)
        ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{CAM_NAMES.get(cam, cam)}\nturning {np.degrees(np.linalg.norm(omega)):.0f} deg/s",
                     color=CAM_COLORS.get(cam, GREY), fontsize=10)
        ax.axis("off")
    fig.suptitle("Each camera measures its own turning from the static background "
                 "(arrows = feature motion x3, green = kept, red = rejected)", fontweight="bold", x=0.01, ha="left", y=1.06)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_background_spline(path, t_ref, w_ref, t_side, w_side, res, inject, side):
    spline = res["spline"]
    side_in_ref = w_side @ res["R_ref_side"].T
    axis = int(np.argmax(w_ref.std(axis=0)))
    t0 = t_ref[0] + 0.5 * (t_ref[-1] - t_ref[0])
    grid = np.linspace(t0, t0 + 2.5, 400)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for ax, shift, title in [(axes[0], 0.0, f"Raw timestamps: {side} is {inject * 1000:+.0f} ms off"),
                             (axes[1], res["delta"], f"Shifted by the estimated {res['delta'] * 1000:+.1f} ms: lined up")]:
        mr = (t_ref >= t0) & (t_ref <= t0 + 2.5)
        ms = (t_side - shift >= t0) & (t_side - shift <= t0 + 2.5)
        ax.plot(grid - t0, spline(grid)[:, axis], color=BLUE, lw=2, label="background spline (front camera)")
        ax.plot(t_ref[mr] - t0, w_ref[mr, axis], "o", ms=3, color=BLUE, alpha=0.5, label="front camera samples")
        ax.plot(t_side[ms] - shift - t0, side_in_ref[ms, axis], "o", ms=4, color=ORANGE, label=f"{side} samples (rotated into front frame)")
        ax.set_title(title)
        ax.set_ylabel("turning rate (rad/s)")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    axes[1].set_xlabel("time (s)")
    fig.suptitle("Background spline: matching the side camera's turning to the front camera's",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_rig_path(path, poses, points, extrinsics, seconds):
    fig = plt.figure(figsize=(8, 7.5))
    ax = fig.add_subplot(projection="3d")
    # plot with x right, z forward on the ground and -y as height
    centers = np.array([T[:3, 3] for T in poses])
    span = np.ptp(centers, axis=0).max() if len(centers) > 1 else 1.0
    mid = centers.mean(axis=0)
    lim = max(span, 4.0) * 0.75
    if len(points):
        inside = (np.abs(points[:, 0] - mid[0]) < lim) & (np.abs(points[:, 2] - mid[2]) < lim) & (np.abs(points[:, 1] - mid[1]) < lim / 2)
        points = points[inside]
        ax.scatter(points[:, 0], points[:, 2], -points[:, 1], s=1, c="#444444", alpha=0.35, depthshade=False)
    ax.plot(centers[:, 0], centers[:, 2], -centers[:, 1], color=GREY, lw=2, label="rig path")
    length = 0.6
    for k, T in enumerate(poses):
        if k % 4:
            continue
        for cam, T_ref_c in extrinsics.items():
            T_w_c = T @ T_ref_c
            c = T_w_c[:3, 3]
            d = T_w_c[:3, :3] @ np.array([0, 0, length])
            ax.plot([c[0], c[0] + d[0]], [c[2], c[2] + d[2]], [-c[1], -c[1] - d[1]], color=CAM_COLORS.get(cam, GREY), lw=1.5)
    for cam in extrinsics:
        ax.plot([], [], color=CAM_COLORS.get(cam, GREY), label=f"{CAM_NAMES.get(cam, cam)} viewing direction")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_zlabel("height (m)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_xlim(mid[0] - lim, mid[0] + lim)
    ax.set_ylim(mid[2] - lim, mid[2] + lim)
    ax.set_zlim(-mid[1] - lim / 2, -mid[1] + lim / 2)
    ax.set_title(f"Rig path over {seconds:.0f} s + {len(points)} stereo points from the front pair", loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_rig_top_view(path, kalibr, estimates):
    # rig seen from above in the front camera's frame: Kalibr rings vs our estimate dots
    fig, ax = plt.subplots(figsize=(7, 6))
    xy = np.array([[100 * T[0, 3], 100 * T[2, 3]] for T in list(kalibr.values()) + list(estimates.values())])
    arrow = 0.18 * max(np.ptp(xy, axis=0).max(), 10.0)
    lo, hi = xy.min(axis=0) - 1.4 * arrow, xy.max(axis=0) + 1.4 * arrow
    for cam, T in kalibr.items():
        x, z = 100 * T[0, 3], 100 * T[2, 3]
        d = T[:3, :3] @ np.array([0, 0, 1.0])
        ax.scatter(x, z, s=260, facecolors="none", edgecolors=ORANGE, linewidths=2.5, zorder=3)
        ax.annotate("", (x + arrow * d[0], z + arrow * d[2]), (x, z),
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.5))
        ax.annotate(cam, (x, z), xytext=(8, 8), textcoords="offset points", fontweight="bold")
    for cam, T in estimates.items():
        x, z = 100 * T[0, 3], 100 * T[2, 3]
        d = T[:3, :3] @ np.array([0, 0, 1.0])
        kx, kz = 100 * kalibr[cam][0, 3], 100 * kalibr[cam][2, 3]
        ax.plot([kx, x], [kz, z], color=BLUE, lw=1, ls=":")
        ax.scatter(x, z, s=60, color=BLUE, zorder=4)
        ax.annotate("", (x + arrow * d[0], z + arrow * d[2]), (x, z),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))
    ax.scatter([], [], s=200, facecolors="none", edgecolors=ORANGE, linewidths=2.5, label="Kalibr (ground truth)")
    ax.scatter([], [], s=60, color=BLUE, label="our estimate (hand-eye, timing corrected)")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x, right of cam1 (cm)")
    ax.set_ylabel("z, forward of cam1 (cm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("Rig from above (arrows = viewing direction)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_as_frames_arrive(path, results_dir, sides):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = [ORANGE, YELLOW, GREEN, RED]
    for side, color in zip(sides, colors):
        csv_path = Path(results_dir) / f"online_{side}.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))

        def column(name):
            return np.array([float(r[name]) if r[name] not in ("", "None") else np.nan for r in rows])

        secs = column("seconds")
        axes[0].plot(secs, np.abs(column("offset_error_ms")), color=color, lw=2, label=side)
        axes[1].plot(secs, column("rot_err_deg"), color=color, lw=2, label=f"{side}, timing corrected")
        axes[1].plot(secs, column("rot_err_deg_uncorrected"), color=color, lw=1.5, ls="--", label=f"{side}, not corrected")
        axes[2].plot(secs, column("trans_err_cm"), color=color, lw=2, label=f"{side}, timing corrected")
        axes[2].plot(secs, column("trans_err_cm_uncorrected"), color=color, lw=1.5, ls="--", label=f"{side}, not corrected")
    titles = ["Time offset error", "Rotation error", "Translation error"]
    ylabels = ["|error| (ms)", "error vs Kalibr (degrees, log)", "error vs Kalibr (cm, log)"]
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("seconds of video seen")
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[1].axhline(1.0, color=GREY, lw=1, ls=":")
    axes[0].legend(frameon=False, title="camera")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Side-camera calibration as frames arrive (no overlap)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


FLOWCHART = """```mermaid
flowchart TD
    A["🎥 Videos from the 4 rig cameras<br/>while the rig is carried around"] --> B["Fix lens bend<br/>using the known lens settings"]

    subgraph S1 ["Step 1: How is the rig moving? (front pair)"]
        B --> C["Front pair cam1 + cam0 is already calibrated<br/>and sees the same spots"]
        C --> D["Find the 3D position of shared spots<br/>(stereo triangulation)"]
        D --> E["Follow those spots to the next keyframe<br/>(PnP): rig motion in metres"]
    end

    subgraph S2 ["Step 2: How is each camera turning? (every camera alone)"]
        B --> F["Track spots on the still background<br/>in each camera's own video"]
        F --> G["Turning between nearby frames<br/>(5 point method + RANSAC)"]
        G --> H["Turning rate over time<br/>for every camera"]
    end

    subgraph S3 ["Step 3: Line up the clocks (background spline)"]
        H --> I["Fit a smooth curve (B-spline)<br/>to the front camera's turning rate"]
        I --> J["Slide the side camera's rates along it<br/>until they match"]
        J --> K["Result: time offset<br/>+ which way the side camera is turned"]
    end

    subgraph S4 ["Step 4: Place the side camera (hand-eye)"]
        E --> L["Rig motions A (metres)"]
        K --> M["Pick side camera frames<br/>at the corrected times"]
        M --> N["Side camera motions B<br/>(direction only, no distance)"]
        L --> O["Solve A X = X B<br/>rotation first, then position"]
        N --> O
    end

    O --> P["✅ Output: time offset, rotation and position<br/>of each side camera on the rig"]
    P --> Q["Compare with the dataset's Kalibr calibration<br/>and with timing left uncorrected"]
```
"""


def main():
    args = parse_args()
    results_dir = Path(args.results or f"results/experiments/no_overlap_newer_college/{args.sequence}")
    out = Path(args.out or results_dir / "figures")
    out.mkdir(parents=True, exist_ok=True)
    cams = load_kalibr(expand(args.calib))
    all_cams = [args.ref, args.partner] + args.sides
    order = [c for c in ["cam4", "cam1", "cam0", "cam3"] if c in all_cams]
    inject = {side: ms / 1000.0 for side, ms in zip(args.sides, args.inject_ms)}
    T_partner_ref = relative_extrinsic(cams, args.partner, args.ref)
    kalibr = {c: relative_extrinsic(cams, args.ref, c) for c in all_cams}

    if args.bag:
        stream = bag_frames(expand(args.bag), all_cams, args.start, args.duration, args.topic_fmt)
    else:
        stream = folder_frames(args.images, all_cams, args.start, args.duration)

    # one pass over the window: rates, keyframes, and a few raw frames for the pictures
    trackers = {c: RateTracker(cams[c]) for c in [args.ref] + args.sides}
    keyframes = {c: {} for c in all_cams}
    snapshot, flow_frames = {}, {c: [] for c in all_cams}
    t_first, t_mid = None, None
    for cam, t, img in stream:
        true_t = t
        t = t + inject.get(cam, 0.0)
        if t_first is None:
            t_first = true_t
            t_mid = true_t + 0.5 * args.duration
        if cam in trackers:
            trackers[cam].update(t, img)
        kf_index = int(round((true_t - t_first) / args.kf_spacing))
        if abs(true_t - (t_first + kf_index * args.kf_spacing)) < 0.017:
            keyframes[cam][kf_index] = (true_t, img)
        if cam not in snapshot and true_t >= t_mid:
            snapshot[cam] = img
        if true_t >= t_mid and len(flow_frames[cam]) < 4:
            flow_frames[cam].append(img)

    if t_first is None:
        raise SystemExit("no frames found in the requested window")

    fig_rig_views(out / "fig1_rig_views.png", snapshot, order)

    flows = {}
    for cam in order:
        frames = flow_frames[cam]
        if len(frames) < 4:
            continue
        a, b = frames[0], frames[3]
        pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 10).astype(np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **LK_PARAMS)
        good = st.ravel() == 1
        p1, p2 = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        n1, ok1 = cams[cam].normalize(p1)
        n2, ok2 = cams[cam].normalize(p2)
        ok = ok1 & ok2
        inl = np.zeros(len(p1), bool)
        omega = np.zeros(3)
        if ok.sum() >= 8:
            E, mask = cv2.findEssentialMat(n1[ok], n2[ok], np.eye(3), method=cv2.RANSAC, threshold=1.0 / cams[cam].focal)
            if E is not None:
                inl[np.flatnonzero(ok)] = mask.ravel().astype(bool)
                R1, R2, _ = cv2.decomposeEssentialMat(E[:3])
                R = min((R1, R2), key=lambda M: np.linalg.norm(cv2.Rodrigues(M)[0]))
                omega = cv2.Rodrigues(R)[0].ravel() / (3 / 30.0)
        flows[cam] = (a, p1, p2, inl, omega)
    if flows:
        fig_own_motion(out / "fig2_own_motion_tracks.png", flows, [c for c in order if c in flows])

    common = sorted(set(keyframes[args.ref]) & set(keyframes[args.partner]))
    feats = {}
    for k in common:
        feats[k] = {c: detect(cams[c], keyframes[c][k][1]) for c in (args.ref, args.partner)}

    # front pair matches that agree with the known stereo geometry
    if common:
        k = common[len(common) // 2]
        (px1, f1), (px2, f2) = feats[k][args.ref], feats[k][args.partner]
        m = match(f1.desc, f2.desc)
        R, t = T_partner_ref[:3, :3], T_partner_ref[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        E = tx @ R
        x1 = np.c_[f1.pts[m[:, 0]], np.ones(len(m))]
        x2 = np.c_[f2.pts[m[:, 1]], np.ones(len(m))]
        epi = np.abs(np.sum(x2 * (x1 @ E.T), axis=1)) / np.linalg.norm((x1 @ E.T)[:, :2], axis=1)
        keep = epi < 2.0 / cams[args.ref].focal
        img = draw_matches(to_color(keyframes[args.ref][k][1]), to_color(keyframes[args.partner][k][1]),
                           px1[m[keep, 0]], px2[m[keep, 1]], (CAM_NAMES[args.ref], CAM_NAMES[args.partner]))
        cv2.imwrite(str(out / "fig3_front_stereo_matches.png"), img)

    # one side camera matched against itself one second later
    side = args.sides[0]
    side_k = sorted(keyframes[side])
    if len(side_k) > 3:
        k1 = side_k[len(side_k) // 2]
        k2 = k1 + 2 if k1 + 2 in keyframes[side] else side_k[-1]
        pa, fa = detect(cams[side], keyframes[side][k1][1])
        pb, fb = detect(cams[side], keyframes[side][k2][1])
        m = match(fa.desc, fb.desc)
        if len(m) >= 8:
            E, mask = cv2.findEssentialMat(fa.pts[m[:, 0]], fb.pts[m[:, 1]], np.eye(3), method=cv2.RANSAC,
                                           threshold=1.0 / cams[side].focal)
            keep = mask.ravel().astype(bool)
            dt = keyframes[side][k2][0] - keyframes[side][k1][0]
            img = draw_matches(to_color(keyframes[side][k1][1]), to_color(keyframes[side][k2][1]),
                               pa[m[keep, 0]], pb[m[keep, 1]], (f"{CAM_NAMES[side]}  t", f"{CAM_NAMES[side]}  t + {dt:.1f} s"), seed=1)
            cv2.imwrite(str(out / "fig4_side_camera_own_matches.png"), img)

    t_ref, w_ref, _ = trackers[args.ref].rates()
    t_side, w_side, _ = trackers[side].rates()
    res = estimate_offset(t_ref, w_ref, t_side, w_side)
    if res is not None:
        fig_background_spline(out / "fig5_background_spline.png", t_ref, w_ref, t_side, w_side, res, inject[side], side)

    # chain metric motions of the front pair into a rig path, carrying stereo points along
    thr = 2.0 / cams[args.ref].focal
    poses, points = [np.eye(4)], []
    for a, b in zip(common[:-1], common[1:]):
        X, desc = stereo_points(feats[a][args.ref][1], feats[a][args.partner][1], T_partner_ref, thr)
        T_w = poses[-1]
        if len(X):
            pick = np.random.default_rng(a).permutation(len(X))[:200]
            points.append(X[pick] @ T_w[:3, :3].T + T_w[:3, 3])
        mot = metric_motion(X, desc, feats[b][args.ref][1], thr) if len(X) >= 30 else None
        if mot is None:
            break
        poses.append(T_w @ np.linalg.inv(mot[0]))
    points = np.vstack(points) if points else np.zeros((0, 3))

    estimates = {}
    summary_path = results_dir / "summary.json"
    if summary_path.exists():
        summary = json.load(open(summary_path))
        for s, v in summary["sides"].items():
            he = v["hand_eye"].get("corrected")
            if he:
                estimates[s] = np.array(he["T_ref_side"])
    shown = {c: estimates.get(c, kalibr[c]) for c in order}
    seconds = (common[len(poses) - 1] - common[0]) * args.kf_spacing if common else 0.0
    fig_rig_path(out / "fig6_rig_path_and_points.png", poses, points, shown, seconds)
    if estimates:
        fig_rig_top_view(out / "fig7_rig_top_view.png", kalibr, estimates)
    fig_as_frames_arrive(out / "fig8_error_as_frames_arrive.png", results_dir, args.sides)

    with open(out / "flowchart.md", "w", encoding="utf-8") as f:
        f.write(FLOWCHART)


if __name__ == "__main__":
    main()
