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
from collections.abc import Iterator
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from tqdm import tqdm


#========================================#
# CONFIG
#========================================#

#----------# DATA #----------#

SEQ = "171026_pose1"
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data"))
CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "cache"))  # temporal/cache, gitignored
PROBE_CACHE_FILE = "probes.json"        # one frame-count cache for every video, in CACHE_DIR


#----------# CHECKS #----------#

DROP_TAIL = 2                   # frames; the last frames of a truncated file can be corrupt
N_FIRST_MSEC_SAMPLES = 2        # frames; frames 0 and 1 check the frame spacing
MSEC_SAMPLE_EVERY = 300         # frames between later POS_MSEC samples
MAX_FPS_DIFFERENCE = 1e-6       # frames/s
MAX_MSEC_ERROR = 0.5            # ms
MAX_COUNT_GAP = 1.0             # s of video; a larger spread in decoded counts gives a warning


#----------# BLANK FRAMES #----------#

BLANK_MAX_STD = 1.0             # gray levels; filler frames are one flat value
BLANK_PIXEL_STRIDE = 16         # px; checking a sparse grid is enough for a flat frame


#----------# CONVENTIONS #----------#

MS_PER_S = 1000.0
OFFSET_CONVENTION = "local_time = true_time + s"






#========================================#
# CAMERAS
#========================================#

@dataclass
class Camera:
    """One camera's parameters. x_cam = R @ X_world + t."""
    name: str                           # e.g. "00_03"
    K: np.ndarray                       # 3x3 intrinsics, px
    dist: np.ndarray                    # distortion (k1, k2, p1, p2, k3)
    R: np.ndarray                       # 3x3 rotation, world -> camera
    t: np.ndarray                       # (3,) translation, cm
    pose_source: str = "ground_truth"   # where R, t came from

    @property
    def center(self) -> np.ndarray:
        """Camera centre in world coordinates (cm)."""
        return -self.R.T @ self.t


def _camera_from_entry(entry: dict) -> Camera:
    """One entry of the calibration JSON -> Camera with the ground-truth pose."""
    return Camera(
        name=entry["name"],
        K=np.array(entry["K"], dtype=np.float64),
        dist=np.array(entry["distCoef"], dtype=np.float64).ravel(),
        R=np.array(entry["R"], dtype=np.float64),
        t=np.array(entry["t"], dtype=np.float64).reshape(3),
    )


def load_calibration(seq: str = SEQ, cams: list[str] | None = None) -> dict[str, Camera]:
    """Read calibration_<seq>.json -> {name: Camera} for the HD cameras.

    `cams` is an optional list of names ("00_01", ...). The result keeps that order.

    K and dist are the given intrinsics. R and t are the dataset's ground truth,
    labelled pose_source="ground_truth". To run on estimated poses instead,
    overwrite R and t from results/pipeline_result.json (poses there are relative
    to camera 00_02) and set pose_source="pipeline".
    """
    path = os.path.join(DATA_DIR, seq, f"calibration_{seq}.json")
    with open(path) as file:
        entries = json.load(file)["cameras"]
    hd_cameras = {entry["name"]: _camera_from_entry(entry)
                  for entry in entries if entry["type"] == "hd"}

    # Keep only the requested cameras, in the requested order
    if cams is None:
        return hd_cameras
    missing = [cam for cam in cams if cam not in hd_cameras]
    if missing:
        raise KeyError(f"cameras not in {path}: {missing}")
    return {cam: hd_cameras[cam] for cam in cams}


def undistort_points(xy: np.ndarray, cam: Camera) -> np.ndarray:
    """Pixel points (N, 2) -> undistorted pixel points (N, 2).

    Passing P=K keeps the output in pixels (without it you get normalized
    coordinates). Use this on track points only, never on whole frames:
    undistorting points is exact and much cheaper.
    """
    points = np.asarray(xy, dtype=np.float64).reshape(-1, 1, 2)     # OpenCV wants (N, 1, 2)
    return cv2.undistortPoints(points, cam.K, cam.dist, P=cam.K).reshape(-1, 2)






#========================================#
# VIDEOS
#========================================#

@dataclass
class VideoInfo:
    """What probe_video learns about one video."""
    fps: float                          # frames/s
    width: int                          # px
    height: int                         # px
    n_decoded: int                      # frames that actually decode (not CAP_PROP_FRAME_COUNT)
    pos_msec: list[tuple[int, float]]   # (frame k, CAP_PROP_POS_MSEC in ms) samples for check_videos


def video_path(seq: str, cam: str) -> str:
    """Path of one camera's HD video."""
    return os.path.join(DATA_DIR, seq, "videos", f"hd_{cam}.mp4")


def _open(path: str) -> cv2.VideoCapture:
    """Open a video, raising if OpenCV cannot read it."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(path)
    return capture


def _decode_and_count(path: str, progress: bool) -> VideoInfo:
    """Count the frames by decoding them all; grab() skips the colour conversion."""
    capture = _open(path)
    fps = capture.get(cv2.CAP_PROP_FPS)                     # frames/s
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))      # px
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))    # px

    # Decode every frame, sampling the container timestamp for check_videos
    pos_msec = []
    k = 0
    progress_bar = tqdm(desc=os.path.basename(path), unit=" frames", leave=False,
                        disable=not progress)
    while capture.grab():
        if k < N_FIRST_MSEC_SAMPLES or k % MSEC_SAMPLE_EVERY == 0:
            pos_msec.append((k, capture.get(cv2.CAP_PROP_POS_MSEC)))
        k += 1
        progress_bar.update()
    progress_bar.close()
    capture.release()
    return VideoInfo(fps, width, height, k, pos_msec)


def _probe_key(path: str) -> str:
    """A video's entry name in the probe cache: its path relative to DATA_DIR."""
    return os.path.relpath(path, DATA_DIR).replace(os.sep, "/")


def _load_probe_cache() -> dict:
    """The whole probe cache {video key: dict(file, info)}, or {} if there is none yet."""
    cache_path = os.path.join(CACHE_DIR, PROBE_CACHE_FILE)
    entries = {}
    if os.path.exists(cache_path):
        with open(cache_path) as file:
            entries = json.load(file)
    return entries


def _read_probe_cache(key: str, file_id: dict) -> VideoInfo | None:
    """Cached VideoInfo, or None if the video has no entry or has changed."""
    entry = _load_probe_cache().get(key)
    info = None
    if entry is not None and entry["file"] == file_id:
        fields = entry["info"]
        fields["pos_msec"] = [tuple(sample) for sample in fields["pos_msec"]]  # JSON gives lists
        info = VideoInfo(**fields)
    return info


def _write_probe_cache(key: str, file_id: dict, info: VideoInfo) -> None:
    """Add or replace one video's entry, keeping every other entry."""
    # NOTE: read-modify-write of one file, so probe videos one at a time (never in parallel)
    entries = _load_probe_cache()
    entries[key] = dict(file=file_id, info=asdict(info))
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(os.path.join(CACHE_DIR, PROBE_CACHE_FILE), "w") as file:
        json.dump(entries, file, indent=1)


def probe_video(path: str, use_cache: bool = True, progress: bool = False) -> VideoInfo:
    """Read fps and size, and count the frames by decoding the whole file.

    CAP_PROP_FRAME_COUNT comes from the MP4 header. For our partial downloads
    it gives the full video's count (24220) while only about 1639 frames exist,
    so the frames are counted by decoding them.

    Counting takes ~5 s per video and the files never change, so the result is
    cached in one file for every video (CACHE_DIR/probes.json). An entry is
    ignored if the video's size or modification time changes, or with
    use_cache=False. progress=True shows a frame counter while decoding.
    """
    key = _probe_key(path)
    file_stat = os.stat(path)
    file_id = dict(size=file_stat.st_size, mtime=file_stat.st_mtime)   # changes whenever the file does

    info = _read_probe_cache(key, file_id) if use_cache else None
    if info is None:
        info = _decode_and_count(path, progress)
        if use_cache:
            _write_probe_cache(key, file_id, info)
    return info


def check_videos(infos: dict[str, VideoInfo], drop_tail: int = DROP_TAIL) -> int:
    """Checks on load. infos = {cam: VideoInfo}. Returns n_common.

    - fps and image size must be the same for every camera (raises otherwise).
    - Sampled container timestamps (POS_MSEC) must match k / fps (raises otherwise).
    - Decoded counts should be close (warns if they differ by more than MAX_COUNT_GAP).

    n_common = min(n_decoded) - drop_tail is the number of frames every camera
    can safely provide (the last frames of a truncated file can be corrupt).
    """
    cams = list(infos)
    reference = infos[cams[0]]

    # Same fps, same size, and timestamps on the k / fps grid
    for cam, info in infos.items():
        if abs(info.fps - reference.fps) > MAX_FPS_DIFFERENCE:
            raise ValueError(f"fps differs: {cams[0]} {reference.fps}, {cam} {info.fps}")
        if (info.width, info.height) != (reference.width, reference.height):
            raise ValueError(f"size differs: {cams[0]} {reference.width}x{reference.height}, "
                             f"{cam} {info.width}x{info.height}")
        for k, msec in info.pos_msec:
            expected = MS_PER_S * k / info.fps      # ms
            if abs(msec - expected) > MAX_MSEC_ERROR:
                raise ValueError(f"{cam}: frame {k} has POS_MSEC {msec:.3f}, "
                                 f"expected k/f = {expected:.3f} ms")

    # NOTE: a spread is expected for our downloads: every file is cut at the same
    # number of bytes and bitrates differ per camera. Only the common window is used.
    counts = [info.n_decoded for info in infos.values()]
    if max(counts) - min(counts) > MAX_COUNT_GAP * reference.fps:
        warnings.warn(f"decoded frame counts differ by more than {MAX_COUNT_GAP} s "
                      f"({min(counts)} to {max(counts)}); using the minimum")
    return min(counts) - drop_tail






#========================================#
# OFFSET INJECTION
#========================================#

def injection_from_frames(start_frame: dict[str, int], fps: float, **notes) -> dict:
    """Build the one dict that records the injected offsets.

    start_frame = {cam: file frame that becomes local frame 0}. The first camera
    is the reference and should have start 0. Extra keyword arguments (seed,
    std, ...) are stored as-is. The dict is JSON-friendly, so save it next to
    the results and the evaluation never has to recompute it.
    """
    cams = list(start_frame)
    return dict(
        convention=OFFSET_CONVENTION,
        reference=cams[0],
        fps=fps,
        **notes,
        start_frame=dict(start_frame),
        offset_s={cam: -k / fps for cam, k in start_frame.items()},    # s = -start / f
    )


def _draw_start_frame(rng: np.random.Generator, std: float, fps: float, max_offset: float) -> int:
    """One random start frame: s ~ Normal(0, std) s, drawn again until |s| <= max_offset."""
    # TODO: offsets are rounded to whole frames because we inject them by
    # skipping frames. Sub-frame offsets would need interpolation between frames.
    # NOTE: CONFLICTS with docs/roadmap.md (open items), which plans a fractional clock label
    # (t = k / fps + phase) instead of interpolation; settle before implementing sub-frame offsets
    k = None
    while k is None or abs(k) > max_offset * fps:
        s = rng.normal(0.0, std)        # s
        k = -int(round(s * fps))        # frames; start = -s * f
    return k


def draw_offsets(cams: list[str], fps: float, std: float, seed: int, max_offset: float) -> dict:
    """Random offsets: s ~ Normal(0, std) seconds, with |s| <= max_offset.

    cams[0] is the reference (s = 0). Samples beyond max_offset are drawn again,
    so max_offset is a hard bound (use it as the start_time pad).
    """
    rng = np.random.default_rng(seed)
    start_frame = {cams[0]: 0}
    for cam in cams[1:]:
        start_frame[cam] = _draw_start_frame(rng, std, fps, max_offset)
    return injection_from_frames(start_frame, fps, seed=seed, std_s=std, max_offset_s=max_offset)


def frame_windows(injected: dict, n_common: int, start_time: float = 0.0,
                  duration: float | None = None) -> dict[str, dict[str, int]]:
    """Which frames each camera should read -> {cam: dict(start, skip, n)}.

    Every camera reads the same local time window [start_time, start_time + duration),
    which is local frames skip .. skip + n - 1 = file frames start + skip .. start + skip + n - 1.
    The result unpacks straight into iter_frames(path, **window).

    duration=None takes as much as every camera can provide.
    """
    fps = injected["fps"]
    starts = injected["start_frame"]
    skip = int(round(start_time * fps))     # frames

    # The earliest camera must not need frames before its video begins
    earliest = min(starts.values())         # most negative start, frames
    if skip + earliest < 0:
        cam = min(starts, key=starts.get)
        raise ValueError(f"start_time={start_time:.3f} s is too early: camera {cam} would need "
                         f"frames before its video begins. Use start_time >= {-earliest / fps:.3f} s.")

    # The latest camera must not run past the common window
    n_available = n_common - (skip + max(starts.values()))     # frames
    n = n_available if duration is None else int(round(duration * fps))
    if n <= 0 or n > n_available:
        raise ValueError(f"duration={duration} s does not fit: from start_time={start_time:.3f} s "
                         f"every camera has at most {max(n_available, 0) / fps:.2f} s.")

    return {cam: dict(start=k, skip=skip, n=n) for cam, k in starts.items()}






#========================================#
# FRAMES
#========================================#

def is_blank(gray: np.ndarray) -> bool:
    """True for Panoptic's filler frames (one flat gray value, e.g. all 79).

    The recorder inserts these where it dropped a frame, so the frame index
    (and so the clock) stays correct. Never remove them from the sequence;
    later steps should just skip them (e.g. stop or bridge a KLT track).

    Only a sparse grid of pixels is checked: a filler frame is flat everywhere,
    and std over the full 1080p frame costs more than decoding it.
    """
    return float(gray[::BLANK_PIXEL_STRIDE, ::BLANK_PIXEL_STRIDE].std()) < BLANK_MAX_STD


def iter_frames(path: str, start: int = 0, skip: int = 0, n: int | None = None,
                drop_tail: int = DROP_TAIL) -> Iterator[tuple[int, float, np.ndarray]]:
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
    first = start + skip                    # file frame of the first yielded frame
    if first < 0:
        raise ValueError(f"start + skip = {first} is before the video begins")

    capture = _open(path)
    fps = capture.get(cv2.CAP_PROP_FPS)     # frames/s
    try:
        # Decode and discard up to the window
        skipped = 0
        while skipped < first and capture.grab():
            skipped += 1

        # Hold frames back; at the end of the file, what is still held is the dropped tail
        held = deque()
        k = skip                            # local frame index of the next yielded frame
        reading = skipped == first          # False if the file ended before the window
        while reading and (n is None or k < skip + n):
            reading, frame = capture.read()
            if reading:
                held.append(frame)
                if len(held) > drop_tail:
                    yield k, k / fps, cv2.cvtColor(held.popleft(), cv2.COLOR_BGR2GRAY)
                    k += 1
    finally:
        capture.release()
