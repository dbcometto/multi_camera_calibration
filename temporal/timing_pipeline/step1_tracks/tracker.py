"""Step 1: Tracks. KLT point tracks within each camera, on that camera's own clock.

Each camera is tracked on its own, with no knowledge of the others:

1. Shi-Tomasi corners are detected on the first good frame, then topped up
   every few good frames wherever no live track is close.
2. Pyramidal Lucas-Kanade moves every live point to the next good frame, then
   back again. A point whose round trip misses by more than MAX_FB_ERROR ends
   its track (forward-backward check).
3. Short runs of blank filler frames (up to MAX_BRIDGE) are bridged: they are
   skipped, and the next good frame is tracked straight from the last good one,
   so tracks keep their id. A longer run is not trusted to bridge: it ends every
   live track, and detection starts afresh on the next good frame.

Every track is kept, static ones included: they anchor later steps (bundle
adjustment, matching non-overlapping views on a moving rig). Positions are
always full-resolution pixels, whatever DOWNSCALE is.

Tracking is slow, so each camera's tracks are cached (compressed) in
TRACK_CACHE_DIR and reused only when the frame window and every tracking
setting match.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import (
    CACHE_DIR, Camera, is_blank, iter_frames, undistort_points)


#========================================#
# CONFIG
#========================================#

#----------# RESOLUTION #----------#

DOWNSCALE = 2                   # integer; frames shrink by this before tracking (1 = full res)


#----------# DETECTION #----------#

MAX_CORNERS = 2000              # live tracks per camera
QUALITY_LEVEL = 0.01            # fraction of the strongest corner response
MIN_DISTANCE = 10.0             # px (full res) between a new corner and any live track
BLOCK_SIZE = 7                  # px (tracking res); corner response window
DETECT_EVERY = 5                # good frames between top-ups
MASK_KEEP = 255                 # detection mask value where new corners are allowed
MASK_BLOCK = 0                  # detection mask value around live tracks


#----------# TRACKING #----------#

LK_WINDOW = 21                  # px (tracking res); side of the LK search window
PYRAMID_LEVELS = 3              # levels above the base image
LK_MAX_ITERATIONS = 30
LK_EPSILON = 0.01               # px (tracking res); stop when an update is smaller
MAX_FB_ERROR = 0.5              # px (full res); forward-backward round-trip error
MIN_TRACK_LENGTH = 2            # observations; shorter tracks are dropped
MAX_BRIDGE = 2                  # blank frames; a longer run of blanks ends every live track


#----------# STORAGE #----------#

TRACK_CACHE_DIR = os.path.join(CACHE_DIR, "tracks")
TRACK_CACHE_NAME = "{seq}_{cam}.npz"            # in TRACK_CACHE_DIR
INDEX_DTYPE = np.int32                          # track ids and frame indices
POSITION_DTYPE = np.float32                     # px; LK works in float32, ~1e-4 px at 1920


#----------# PARALLEL #----------#

WORKER_CV_THREADS = 1           # OpenCV threads per worker; the pool already fills every core






#========================================#
# DATA
#========================================#

@dataclass(frozen=True)
class TrackSettings:
    """Every setting that changes the tracks, so also the cache key. Defaults are CONFIG."""
    downscale: int = DOWNSCALE
    max_corners: int = MAX_CORNERS
    quality_level: float = QUALITY_LEVEL
    min_distance: float = MIN_DISTANCE          # px (full res)
    block_size: int = BLOCK_SIZE                # px (tracking res)
    detect_every: int = DETECT_EVERY            # good frames
    lk_window: int = LK_WINDOW                  # px (tracking res)
    pyramid_levels: int = PYRAMID_LEVELS
    lk_max_iterations: int = LK_MAX_ITERATIONS
    lk_epsilon: float = LK_EPSILON              # px (tracking res)
    max_fb_error: float = MAX_FB_ERROR          # px (full res)
    min_track_length: int = MIN_TRACK_LENGTH    # observations
    max_bridge: int = MAX_BRIDGE                # blank frames


@dataclass
class Tracks:
    """One camera's tracks as flat columns: one row per observation, sorted by (track_id, k)."""
    cam: str
    fps: float                          # frames/s
    track_id: np.ndarray                # (N,) INDEX_DTYPE
    k: np.ndarray                       # (N,) INDEX_DTYPE, local frame index (time t = k / fps)
    xy: np.ndarray                      # (N, 2) POSITION_DTYPE, raw px, full res
    xy_undistorted: np.ndarray          # (N, 2) POSITION_DTYPE, undistorted px (P = K)
    blank_k: np.ndarray                 # (M,) INDEX_DTYPE, local frames that were blank
    n_rejected: int                     # points dropped by LK status, bounds, or the FB check

    @property
    def times(self) -> np.ndarray:
        """Local time of every row (s)."""
        return self.k / self.fps

    def track_rows(self) -> list[np.ndarray]:
        """Row indices of each track, in track_id order (rows are sorted, so each is one run)."""
        _, first_rows = np.unique(self.track_id, return_index=True)
        return np.split(np.arange(len(self.track_id)), first_rows[1:])


def tracks_in_frames(tracks: Tracks, first: int, last: int) -> Tracks:
    """One camera's observations at local frames first..last (inclusive), as a new Tracks."""
    rows = (tracks.k >= first) & (tracks.k <= last)
    blanks = (tracks.blank_k >= first) & (tracks.blank_k <= last)
    return Tracks(cam=tracks.cam, fps=tracks.fps, track_id=tracks.track_id[rows], k=tracks.k[rows],
                  xy=tracks.xy[rows], xy_undistorted=tracks.xy_undistorted[rows],
                  blank_k=tracks.blank_k[blanks], n_rejected=tracks.n_rejected)






#========================================#
# TRACKING
#========================================#

#----------# RESOLUTION #----------#

def shrink_frame(gray: np.ndarray, downscale: int) -> np.ndarray:
    """Shrink a frame by the integer downscale (INTER_AREA averages whole pixel blocks); also used by Step 3."""
    if downscale == 1:
        return gray
    return cv2.resize(gray, None, fx=1.0 / downscale, fy=1.0 / downscale,
                      interpolation=cv2.INTER_AREA)


def to_full_res(points: np.ndarray, downscale: int) -> np.ndarray:
    """Shrunk-frame px (N, 2) -> full-res px (N, 2), aligning pixel centres; also used by Step 3."""
    # NOTE: small pixel i covers full pixels i*D .. i*D + D - 1, whose centre is (i + 0.5)*D - 0.5
    return (points + 0.5) * downscale - 0.5


#----------# STEPS #----------#

def _lucas_kanade(previous: np.ndarray, current: np.ndarray, points: np.ndarray,
                  settings: TrackSettings) -> tuple[np.ndarray, np.ndarray]:
    """Pyramidal LK from previous to current -> (moved points (N, 1, 2), ok (N,))."""
    # NOTE: this rebuilds both pyramids on every call. Prebuilt pyramids would save ~30%
    # of LK time, but OpenCV's Python bindings only accept plain images here.
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                settings.lk_max_iterations, settings.lk_epsilon)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, points, None, winSize=(settings.lk_window, settings.lk_window),
        maxLevel=settings.pyramid_levels, criteria=criteria)
    return moved, status.ravel() == 1


def _track_step(previous: np.ndarray, current: np.ndarray, points: np.ndarray,
                settings: TrackSettings) -> tuple[np.ndarray, np.ndarray]:
    """Move points to the current frame -> (moved points, ok), with the forward-backward check."""
    forward, forward_ok = _lucas_kanade(previous, current, points, settings)
    backward, backward_ok = _lucas_kanade(current, previous, forward, settings)
    fb_error = np.linalg.norm((backward - points).reshape(-1, 2), axis=1) * settings.downscale  # px (full res)

    # Points that drift out of the image have no pixels to track
    height, width = current.shape                       # px (tracking res)
    x, y = forward.reshape(-1, 2).T
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)

    ok = forward_ok & backward_ok & inside & (fb_error <= settings.max_fb_error)
    return forward, ok


def _detect(gray: np.ndarray, live_points: np.ndarray, settings: TrackSettings) -> np.ndarray:
    """New corners (N, 1, 2) away from the live tracks, up to max_corners live in total."""
    n_wanted = settings.max_corners - len(live_points)
    min_distance = settings.min_distance / settings.downscale      # px (tracking res)
    corners = None
    if n_wanted > 0:
        # Block a disc around every live track, so new corners only fill the gaps
        mask = np.full(gray.shape, MASK_KEEP, dtype=np.uint8)
        radius = int(round(min_distance))
        for x, y in live_points.reshape(-1, 2):
            cv2.circle(mask, (int(round(x)), int(round(y))), radius, MASK_BLOCK, thickness=-1)
        corners = cv2.goodFeaturesToTrack(gray, n_wanted, settings.quality_level, min_distance,
                                          mask=mask, blockSize=settings.block_size)
    return np.empty((0, 1, 2), np.float32) if corners is None else corners.astype(np.float32)


#----------# ONE CAMERA #----------#

def _no_live_tracks() -> tuple[np.ndarray, np.ndarray]:
    """Empty (live ids, live points (0, 1, 2)), for the start and after a cut."""
    return np.empty(0, dtype=INDEX_DTYPE), np.empty((0, 1, 2), np.float32)


def _keep_long_tracks(track_id: np.ndarray, min_length: int) -> np.ndarray:
    """Mask of the rows whose track has at least min_length observations."""
    ids, counts = np.unique(track_id, return_counts=True)
    return np.isin(track_id, ids[counts >= min_length])


def track_camera(path: str, camera: Camera, window: dict[str, int], fps: float,
                 settings: TrackSettings = TrackSettings(),
                 progress_position: int | None = None) -> Tracks:
    """Track one camera over its frame window (dict(start, skip, n), see frame_windows).

    progress_position: terminal line for this camera's frame bar (None = no bar).
    """
    previous = None                                     # last good frame (tracking res)
    live_ids, live_points = _no_live_tracks()           # points: px (tracking res), OpenCV's (N, 1, 2)
    next_id = 0
    good_since_detect = settings.detect_every           # so the first good frame detects
    n_rejected = 0
    rows_id, rows_k, rows_xy = [live_ids], [live_ids], [live_points.reshape(-1, 2)]
    blank_k = []
    blank_run = 0                                       # consecutive blank frames so far

    frames = tqdm(iter_frames(path, **window), total=window["n"], desc=camera.name,
                  unit=" frames", position=progress_position, leave=False,
                  disable=progress_position is None)
    for k, _, gray in frames:
        if is_blank(gray):
            # Short run, bridge: keep `previous`, so the next good frame is tracked straight from it
            blank_k.append(k)
            blank_run += 1

            # Too long to trust a bridge: end every live track and detect afresh after the run
            if blank_run > settings.max_bridge:
                live_ids, live_points = _no_live_tracks()
                previous = None
                good_since_detect = settings.detect_every
        else:
            blank_run = 0
            current = shrink_frame(gray, settings.downscale)

            # Move the live tracks, ending the ones that fail
            if previous is not None and len(live_ids) > 0:
                moved, ok = _track_step(previous, current, live_points, settings)
                n_rejected += int(np.count_nonzero(~ok))
                live_ids, live_points = live_ids[ok], moved[ok]

            # Top up with new corners
            if good_since_detect >= settings.detect_every:
                new_points = _detect(current, live_points, settings)
                new_ids = next_id + np.arange(len(new_points), dtype=INDEX_DTYPE)
                live_ids = np.concatenate([live_ids, new_ids])
                live_points = np.concatenate([live_points, new_points])
                next_id += len(new_points)
                good_since_detect = 0
            good_since_detect += 1

            # Record this frame's observations
            rows_id.append(live_ids)
            rows_k.append(np.full(len(live_ids), k, dtype=INDEX_DTYPE))
            rows_xy.append(live_points.reshape(-1, 2))
            previous = current

    # Flat columns sorted by (track_id, k), without the too-short tracks
    track_id, k = np.concatenate(rows_id), np.concatenate(rows_k)
    xy = to_full_res(np.concatenate(rows_xy).astype(np.float64), settings.downscale)  # px (full res)
    order = np.lexsort((k, track_id))
    track_id, k, xy = track_id[order], k[order], xy[order]
    keep = _keep_long_tracks(track_id, settings.min_track_length)
    track_id, k, xy = track_id[keep], k[keep], xy[keep]

    return Tracks(cam=camera.name, fps=fps, track_id=track_id, k=k,
                  xy=xy.astype(POSITION_DTYPE),
                  xy_undistorted=undistort_points(xy, camera).astype(POSITION_DTYPE),
                  blank_k=np.array(blank_k, dtype=INDEX_DTYPE), n_rejected=n_rejected)






#========================================#
# CACHE
#========================================#

def track_cache_path(seq: str, cam: str) -> str:
    """Where one camera's tracks are cached."""
    return os.path.join(TRACK_CACHE_DIR, TRACK_CACHE_NAME.format(seq=seq, cam=cam))


def _cache_key(window: dict[str, int], fps: float, settings: TrackSettings) -> str:
    """Everything the cached tracks depend on, as one comparable string."""
    # NOTE: the tracking code itself is not in the key: clear the cache after changing it
    return json.dumps(dict(window=window, fps=fps, settings=asdict(settings)), sort_keys=True)


def save_tracks(path: str, tracks: Tracks, window: dict[str, int], settings: TrackSettings) -> None:
    """Save one camera's tracks, compressed, with the key they were made with."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, key=_cache_key(window, tracks.fps, settings), **asdict(tracks))


def load_tracks(path: str, window: dict[str, int], fps: float,
                settings: TrackSettings) -> Tracks | None:
    """Cached tracks, or None if there are none or they were made with other settings."""
    tracks = None
    if os.path.exists(path):
        with np.load(path) as stored:
            if str(stored["key"]) == _cache_key(window, fps, settings):
                tracks = Tracks(cam=str(stored["cam"]), fps=float(stored["fps"]),
                                track_id=stored["track_id"], k=stored["k"], xy=stored["xy"],
                                xy_undistorted=stored["xy_undistorted"],
                                blank_k=stored["blank_k"], n_rejected=int(stored["n_rejected"]))
    return tracks


def cached_tracks(seq: str, path: str, camera: Camera, window: dict[str, int], fps: float,
                  settings: TrackSettings = TrackSettings(), use_cache: bool = True,
                  progress_position: int | None = None) -> tuple[Tracks, bool]:
    """One camera's tracks from the cache, or tracked and cached -> (tracks, from_cache)."""
    cache_path = track_cache_path(seq, camera.name)
    tracks = load_tracks(cache_path, window, fps, settings) if use_cache else None
    from_cache = tracks is not None
    if not from_cache:
        tracks = track_camera(path, camera, window, fps, settings, progress_position)
        save_tracks(cache_path, tracks, window, settings)
    return tracks, from_cache






#========================================#
# ALL CAMERAS
#========================================#

def init_worker() -> None:
    """Limit OpenCV's own threads in each worker process (also used by Step 3's pool)."""
    # NOTE: with OpenCV's default (one thread per core) in every worker, 8 workers ran
    # ~4x slower than one OpenCV thread each (measured)
    cv2.setNumThreads(WORKER_CV_THREADS)


def track_cameras(seq: str, paths: dict[str, str], cameras: dict[str, Camera],
                  windows: dict[str, dict[str, int]], fps: float,
                  settings: TrackSettings = TrackSettings(),
                  use_cache: bool = True) -> tuple[dict[str, Tracks], dict[str, bool]]:
    """Track every camera, one process each -> ({cam: Tracks}, {cam: from_cache}).

    Cameras are independent, so they run in a process pool. Results keep the
    order of `paths`. Scripts calling this need an `if __name__ == "__main__"`
    guard, since worker processes re-import the main module on Windows.

    Each camera being tracked shows a frame bar on its own line, below the
    overall bar (line 0).
    """
    cams = list(paths)
    n_workers = min(len(cams), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = [pool.submit(cached_tracks, seq, paths[cam], cameras[cam], windows[cam], fps,
                               settings, use_cache, progress_position=index + 1)
                   for index, cam in enumerate(cams)]
        results = [future.result() for future in tqdm(futures, desc="Tracking cameras",
                                                       unit=" cam", position=0, leave=False)]
    tracks = {cam: result[0] for cam, result in zip(cams, results)}
    from_cache = {cam: result[1] for cam, result in zip(cams, results)}
    return tracks, from_cache
