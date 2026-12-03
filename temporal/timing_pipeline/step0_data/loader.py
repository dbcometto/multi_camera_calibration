"""Step 0: Data. Camera parameters, frames with their times, and offset injection.

Timing convention (used everywhere in the temporal pipeline):

    local_time = true_time + s_c

s_c is camera c's clock offset in seconds, and the reference camera has s = 0.

The Panoptic HD videos are already synchronized, so we *inject* offsets: we
choose which file frame becomes each camera's local frame 0 (its "start").
Local frame k is then file frame start + k. It was captured at true time
(start + k) / f but is stamped with local time k / f, so

    s_c = -start / f

A camera whose clock runs ahead (s_c > 0) has a negative start, meaning its
local frame 0 lies before the recording began. That is fine as long as we only
read local frames k >= -start (see `frame_windows`, which checks this).

Everything else (tracking, splines, offset estimation) belongs in later steps.
"""
import json
import os
import warnings
from collections import deque
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from tqdm import tqdm

SEQ = "171026_pose1"
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data"))


# ---------------------------------------------------------------- cameras

@dataclass
class Camera:
    """One camera's parameters. x_cam = R @ X_world + t."""
    name: str                       # e.g. "00_03"
    K: np.ndarray                   # 3x3 intrinsics, pixels
    dist: np.ndarray                # distortion (k1, k2, p1, p2, k3)
    R: np.ndarray                   # 3x3 rotation, world -> camera
    t: np.ndarray                   # (3,) translation, centimetres
    pose_source: str = "ground_truth"   # where R, t came from

    @property
    def center(self):
        """Camera centre in world coordinates (cm)."""
        return -self.R.T @ self.t


def load_calibration(seq=SEQ, cams=None):
    """Read calibration_<seq>.json -> {name: Camera} for the HD cameras.

    `cams` is an optional list of names ("00_01", ...). The result keeps that order.

    K and dist are the given intrinsics. R and t are the dataset's ground truth,
    labelled pose_source="ground_truth". To run on estimated poses instead,
    overwrite R and t from results/pipeline_result.json (poses there are relative
    to camera 00_02) and set pose_source="pipeline".
    """
    path = os.path.join(DATA_DIR, seq, f"calibration_{seq}.json")
    with open(path) as f:
        entries = json.load(f)["cameras"]

    hd = {}
    for e in entries:
        if e["type"] != "hd":
            continue
        hd[e["name"]] = Camera(
            name=e["name"],
            K=np.array(e["K"], dtype=np.float64),
            dist=np.array(e["distCoef"], dtype=np.float64).ravel(),
            R=np.array(e["R"], dtype=np.float64),
            t=np.array(e["t"], dtype=np.float64).reshape(3),
        )

    if cams is None:
        return hd
    missing = [c for c in cams if c not in hd]
    if missing:
        raise KeyError(f"cameras not in {path}: {missing}")
    return {c: hd[c] for c in cams}


def undistort_points(xy, cam):
    """Pixel points (N, 2) -> undistorted pixel points (N, 2).

    Passing P=K keeps the output in pixels (without it you get normalized
    coordinates). Use this on track points only, never on whole frames:
    undistorting points is exact and much cheaper.
    """
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, cam.K, cam.dist, P=cam.K).reshape(-1, 2)


# ---------------------------------------------------------------- videos

def video_path(seq, cam):
    return os.path.join(DATA_DIR, seq, "videos", f"hd_{cam}.mp4")


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    n_decoded: int      # frames that actually decode (not CAP_PROP_FRAME_COUNT)
    pos_msec: list      # [(k, CAP_PROP_POS_MSEC)] samples, used by check_videos


def _open(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    return cap


def probe_video(path, msec_every=300, use_cache=True, progress=False):
    """Read fps and size, and count the frames by decoding the whole file.

    CAP_PROP_FRAME_COUNT comes from the MP4 header. For our partial downloads
    it gives the full video's count (24220) while only about 1639 frames exist,
    so we count with grab(), which decodes but skips the colour conversion.

    Counting takes ~5 s per video and the files never change, so the result is
    cached next to the video (<video>.probe.json). The cache is ignored if the
    video's size or modification time changes, or with use_cache=False.
    progress=True shows a frame counter while decoding.
    """
    cache_path = path + ".probe.json"
    stat = os.stat(path)
    file_id = dict(size=stat.st_size, mtime=stat.st_mtime)
    if use_cache and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        if cached["file"] == file_id:
            info = cached["info"]
            info["pos_msec"] = [tuple(s) for s in info["pos_msec"]]
            return VideoInfo(**info)

    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pos_msec = []
    k = 0
    bar = tqdm(desc=os.path.basename(path), unit=" frames", leave=False, disable=not progress)
    while cap.grab():
        if k < 2 or k % msec_every == 0:
            pos_msec.append((k, cap.get(cv2.CAP_PROP_POS_MSEC)))
        k += 1
        bar.update()
    bar.close()
    cap.release()
    info = VideoInfo(fps, width, height, k, pos_msec)

    if use_cache:
        with open(cache_path, "w") as f:
            json.dump(dict(file=file_id, info=asdict(info)), f, indent=1)
    return info


def check_videos(infos, drop_tail=2, max_count_gap_s=1.0, max_msec_err=0.5):
    """Checks on load. infos = {cam: VideoInfo}. Returns n_common.

    - fps and image size must be the same for every camera (raises otherwise).
    - Sampled container timestamps (POS_MSEC) must match k / fps (raises otherwise).
    - Decoded counts should be close (warns if they differ by more than max_count_gap_s).

    n_common = min(n_decoded) - drop_tail is the number of frames every camera
    can safely provide (the last frames of a truncated file can be corrupt).
    """
    cams = list(infos)
    ref = infos[cams[0]]
    for cam, info in infos.items():
        if abs(info.fps - ref.fps) > 1e-6:
            raise ValueError(f"fps differs: {cams[0]} {ref.fps}, {cam} {info.fps}")
        if (info.width, info.height) != (ref.width, ref.height):
            raise ValueError(f"size differs: {cams[0]} {ref.width}x{ref.height}, "
                             f"{cam} {info.width}x{info.height}")
        for k, msec in info.pos_msec:
            expected = 1000.0 * k / info.fps
            if abs(msec - expected) > max_msec_err:
                raise ValueError(f"{cam}: frame {k} has POS_MSEC {msec:.3f}, "
                                 f"expected k/f = {expected:.3f} ms")

    counts = [info.n_decoded for info in infos.values()]
    if max(counts) - min(counts) > max_count_gap_s * ref.fps:
        # Expected for our downloads: every file is cut at the same number of bytes,
        # and bitrates differ per camera. Harmless, since we only use the common window.
        warnings.warn(f"decoded frame counts differ by more than {max_count_gap_s} s "
                      f"({min(counts)} to {max(counts)}); using the minimum")
    return min(counts) - drop_tail


# ---------------------------------------------------------------- offset injection

def injection_from_frames(start_frame, fps, **notes):
    """Build the one dict that records the injected offsets.

    start_frame = {cam: file frame that becomes local frame 0}. The first camera
    is the reference and should have start 0. Extra keyword arguments (seed,
    std, ...) are stored as-is. The dict is JSON-friendly, so save it next to
    the results and the evaluation never has to recompute it.
    """
    cams = list(start_frame)
    return dict(
        convention="local_time = true_time + s",
        reference=cams[0],
        fps=fps,
        **notes,
        start_frame=dict(start_frame),
        offset_s={c: -k / fps for c, k in start_frame.items()},
    )


def draw_offsets(cams, fps, std, seed=0, max_offset=1.0):
    """Random offsets: s ~ Normal(0, std) seconds, with |s| <= max_offset.

    cams[0] is the reference (s = 0). Samples beyond max_offset are drawn again,
    so max_offset is a hard bound (use it as the start_time pad).
    """
    rng = np.random.default_rng(seed)
    start_frame = {cams[0]: 0}
    for cam in cams[1:]:
        while True:
            s = rng.normal(0.0, std)
            # TODO: offsets are rounded to whole frames because we inject them by
            # skipping frames. Sub-frame offsets would need interpolation between frames.
            k = -int(round(s * fps))
            if abs(k) <= max_offset * fps:
                break
        start_frame[cam] = k
    return injection_from_frames(start_frame, fps, seed=seed, std_s=std, max_offset_s=max_offset)


def frame_windows(injected, n_common, start_time=0.0, duration=None):
    """Which frames each camera should read -> {cam: dict(start, skip, n)}.

    Every camera reads the same local time window [start_time, start_time + duration),
    which is local frames skip .. skip + n - 1 = file frames start + skip .. start + skip + n - 1.
    The result unpacks straight into iter_frames(path, **window).

    duration=None takes as much as every camera can provide.
    """
    fps = injected["fps"]
    starts = injected["start_frame"]
    skip = int(round(start_time * fps))

    earliest = min(starts.values())         # most negative start
    if skip + earliest < 0:
        cam = min(starts, key=starts.get)
        raise ValueError(f"start_time={start_time:.3f} s is too early: camera {cam} would need "
                         f"frames before its video begins. Use start_time >= {-earliest / fps:.3f} s.")

    n_fit = n_common - (skip + max(starts.values()))
    n = n_fit if duration is None else int(round(duration * fps))
    if n <= 0 or n > n_fit:
        raise ValueError(f"duration={duration} s does not fit: from start_time={start_time:.3f} s "
                         f"every camera has at most {max(n_fit, 0) / fps:.2f} s.")

    return {cam: dict(start=k, skip=skip, n=n) for cam, k in starts.items()}


def is_blank(gray, max_std=1.0):
    """True for Panoptic's filler frames (one flat gray value, e.g. all 79).

    The recorder inserts these where it dropped a frame, so the frame index
    (and so the clock) stays correct. Never remove them from the sequence;
    later steps should just skip them (e.g. stop or bridge a KLT track).

    Only every 16th pixel in each direction is checked: a filler frame is flat
    everywhere, and std over the full 1080p frame costs more than decoding it.
    """
    return float(gray[::16, ::16].std()) < max_std


def iter_frames(path, start=0, n=None, drop_tail=2, skip=0):
    """Yield (k, t, gray) on this camera's own clock: t = k / fps.

    start: file frame that becomes local frame 0 (this is the injected offset).
    skip:  first local frame to yield (the start of the time window).
    n:     number of frames to yield (None = until the end of the file).
    Local frame k is file frame start + k.

    The file is decoded sequentially from frame 0, with no seeking (seeking in
    H.264 can land on the wrong frame). Each frame is held back until drop_tail
    more frames have decoded, so the corrupt last frames of a truncated file are
    never returned. Fewer than n frames are yielded if the file runs out.
    Blank filler frames are yielded like any other frame (see is_blank).
    """
    first = start + skip                      # file index of the first yielded frame
    if first < 0:
        raise ValueError(f"start + skip = {first} is before the video begins")

    cap = _open(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        for _ in range(first):                # decode-and-discard up to the window
            if not cap.grab():
                return

        held = deque()                        # decoded frames not yet known to be safe
        k = skip
        while n is None or k < skip + n:
            ok, frame = cap.read()
            if not ok:                        # end of file: what is held is the dropped tail
                return
            held.append(frame)
            if len(held) > drop_tail:
                gray = cv2.cvtColor(held.popleft(), cv2.COLOR_BGR2GRAY)
                yield k, k / fps, gray
                k += 1
    finally:
        cap.release()
