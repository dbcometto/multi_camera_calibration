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

OnlineTracker does these steps one frame at a time. track_camera runs it over a
whole window; Step 5's replay keeps only its last few seconds.
"""
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import Camera, is_blank, iter_frames, undistort_points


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

INDEX_DTYPE = np.int32                          # track ids and frame indices
POSITION_DTYPE = np.float32                     # px; LK works in float32, ~1e-4 px at 1920


#----------# PARALLEL #----------#

WORKER_CV_THREADS = 1           # OpenCV threads per worker; the pool already fills every core






#========================================#
# DATA
#========================================#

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

def shrink_frame(gray: np.ndarray, downscale: int = DOWNSCALE) -> np.ndarray:
    """Shrink a frame by the integer downscale (INTER_AREA averages whole pixel blocks)."""
    if downscale == 1:
        return gray
    return cv2.resize(gray, None, fx=1.0 / downscale, fy=1.0 / downscale,
                      interpolation=cv2.INTER_AREA)


def to_full_res(points: np.ndarray, downscale: int = DOWNSCALE) -> np.ndarray:
    """Shrunk-frame px (N, 2) -> full-res px (N, 2), aligning pixel centres."""
    # NOTE: small pixel i covers full pixels i*D .. i*D + D - 1, whose centre is (i + 0.5)*D - 0.5
    return (points + 0.5) * downscale - 0.5


#----------# STEPS #----------#

def _lucas_kanade(previous: np.ndarray, current: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pyramidal LK from previous to current -> (moved points (N, 1, 2), ok (N,))."""
    # NOTE: this rebuilds both pyramids on every call. Prebuilt pyramids would save ~30%
    # of LK time, but OpenCV's Python bindings only accept plain images here.
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, LK_MAX_ITERATIONS, LK_EPSILON)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(LK_WINDOW, LK_WINDOW),
                                                maxLevel=PYRAMID_LEVELS, criteria=criteria)
    return moved, status.ravel() == 1


def _track_step(previous: np.ndarray, current: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move points to the current frame -> (moved points, ok), with the forward-backward check."""
    forward, forward_ok = _lucas_kanade(previous, current, points)
    backward, backward_ok = _lucas_kanade(current, previous, forward)
    fb_error = np.linalg.norm((backward - points).reshape(-1, 2), axis=1) * DOWNSCALE    # px (full res)

    # Points that drift out of the image have no pixels to track
    height, width = current.shape                       # px (tracking res)
    x, y = forward.reshape(-1, 2).T
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)

    ok = forward_ok & backward_ok & inside & (fb_error <= MAX_FB_ERROR)
    return forward, ok


def _detect(gray: np.ndarray, live_points: np.ndarray) -> np.ndarray:
    """New corners (N, 1, 2) away from the live tracks, up to MAX_CORNERS live in total."""
    n_wanted = MAX_CORNERS - len(live_points)
    min_distance = MIN_DISTANCE / DOWNSCALE             # px (tracking res)
    corners = None
    if n_wanted > 0:
        # Block a disc around every live track, so new corners only fill the gaps
        mask = np.full(gray.shape, MASK_KEEP, dtype=np.uint8)
        radius = int(round(min_distance))
        for x, y in live_points.reshape(-1, 2):
            cv2.circle(mask, (int(round(x)), int(round(y))), radius, MASK_BLOCK, thickness=-1)
        corners = cv2.goodFeaturesToTrack(gray, n_wanted, QUALITY_LEVEL, min_distance,
                                          mask=mask, blockSize=BLOCK_SIZE)
    return np.empty((0, 1, 2), np.float32) if corners is None else corners.astype(np.float32)


def _no_live_tracks() -> tuple[np.ndarray, np.ndarray]:
    """Empty (live ids, live points (0, 1, 2)), for the start and after a cut."""
    return np.empty(0, dtype=INDEX_DTYPE), np.empty((0, 1, 2), np.float32)


def _keep_long_tracks(track_id: np.ndarray) -> np.ndarray:
    """Mask of the rows whose track has at least MIN_TRACK_LENGTH observations."""
    ids, counts = np.unique(track_id, return_counts=True)
    return np.isin(track_id, ids[counts >= MIN_TRACK_LENGTH])


#----------# ONE FRAME AT A TIME #----------#

@dataclass
class _FrameRows:
    """One local frame's observations in OnlineTracker's buffer (none for a blank frame)."""
    k: int                              # local frame index
    blank: bool
    track_id: np.ndarray                # (N,) INDEX_DTYPE
    xy: np.ndarray                      # (N, 2) POSITION_DTYPE, raw px, full res
    xy_undistorted: np.ndarray          # (N, 2) POSITION_DTYPE, undistorted px (P = K)


class OnlineTracker:
    """One camera tracked one frame at a time; keeps the last keep_frames frames of observations (None = all)."""

    def __init__(self, camera: Camera, fps: float, keep_frames: int | None = None):
        """Start with no tracks."""
        self.camera = camera
        self.fps = fps                                      # frames/s
        self.n_rejected = 0                                 # points dropped by LK status, bounds, or the FB check
        self._previous = None                               # last good frame (tracking res)
        self._live_ids, self._live_points = _no_live_tracks()  # points: px (tracking res), OpenCV's (N, 1, 2)
        self._next_id = 0
        self._good_since_detect = DETECT_EVERY              # so the first good frame detects
        self._blank_run = 0                                 # consecutive blank frames so far
        self._frames = deque(maxlen=keep_frames)            # _FrameRows, one per local frame

    def add_frame(self, k: int, gray: np.ndarray) -> None:
        """Track local frame k (full-res gray)."""
        if is_blank(gray):
            # Short run, bridge: keep `previous`, so the next good frame is tracked straight from it
            self._blank_run += 1

            # Too long to trust a bridge: end every live track and detect afresh after the run
            if self._blank_run > MAX_BRIDGE:
                self._live_ids, self._live_points = _no_live_tracks()
                self._previous = None
                self._good_since_detect = DETECT_EVERY
            no_points = np.empty((0, 2), POSITION_DTYPE)
            self._frames.append(_FrameRows(k=k, blank=True, track_id=np.empty(0, INDEX_DTYPE),
                                           xy=no_points, xy_undistorted=no_points))
        else:
            self._blank_run = 0
            current = shrink_frame(gray)

            # Move the live tracks, ending the ones that fail
            if self._previous is not None and len(self._live_ids) > 0:
                moved, ok = _track_step(self._previous, current, self._live_points)
                self.n_rejected += int(np.count_nonzero(~ok))
                self._live_ids, self._live_points = self._live_ids[ok], moved[ok]

            # Top up with new corners
            if self._good_since_detect >= DETECT_EVERY:
                new_points = _detect(current, self._live_points)
                new_ids = self._next_id + np.arange(len(new_points), dtype=INDEX_DTYPE)
                self._live_ids = np.concatenate([self._live_ids, new_ids])
                self._live_points = np.concatenate([self._live_points, new_points])
                self._next_id += len(new_points)
                self._good_since_detect = 0
            self._good_since_detect += 1

            # Record this frame's observations (OpenCV refuses to undistort no points)
            xy = to_full_res(self._live_points.reshape(-1, 2).astype(np.float64))      # px (full res)
            undistorted = undistort_points(xy, self.camera) if len(xy) > 0 else xy
            self._frames.append(_FrameRows(k=k, blank=False, track_id=self._live_ids,
                                           xy=xy.astype(POSITION_DTYPE),
                                           xy_undistorted=undistorted.astype(POSITION_DTYPE)))
            self._previous = current

    def recent_tracks(self) -> Tracks:
        """The kept frames as a Tracks, sorted by (track_id, k), without the too-short tracks.

        Call it after at least one add_frame. A track that began before the kept frames keeps its
        id, so only its kept part is here.
        """
        frames = list(self._frames)
        track_id = np.concatenate([frame.track_id for frame in frames])
        k = np.concatenate([np.full(len(frame.track_id), frame.k, dtype=INDEX_DTYPE) for frame in frames])
        order = np.lexsort((k, track_id))
        rows = order[_keep_long_tracks(track_id[order])]
        return Tracks(cam=self.camera.name, fps=self.fps, track_id=track_id[rows], k=k[rows],
                      xy=np.concatenate([frame.xy for frame in frames])[rows],
                      xy_undistorted=np.concatenate([frame.xy_undistorted for frame in frames])[rows],
                      blank_k=np.array([frame.k for frame in frames if frame.blank], dtype=INDEX_DTYPE),
                      n_rejected=self.n_rejected)


#----------# ONE CAMERA #----------#

def track_camera(path: str, camera: Camera, window: dict[str, int], fps: float,
                 progress_position: int | None = None) -> Tracks:
    """Track one camera over its frame window (dict(start, skip, n), see frame_windows).

    progress_position: terminal line for this camera's frame bar (None = no bar).
    """
    tracker = OnlineTracker(camera, fps)
    frames = tqdm(iter_frames(path, **window), total=window["n"], desc=camera.name, unit=" frames",
                  position=progress_position, leave=False, disable=progress_position is None)
    for k, _, gray in frames:
        tracker.add_frame(k, gray)
    return tracker.recent_tracks()






#========================================#
# ALL CAMERAS
#========================================#

def init_worker() -> None:
    """Limit OpenCV's own threads in each worker process."""
    # NOTE: with OpenCV's default (one thread per core) in every worker, 8 workers ran
    # ~4x slower than one OpenCV thread each (measured)
    cv2.setNumThreads(WORKER_CV_THREADS)


def track_cameras(paths: dict[str, str], cameras: dict[str, Camera], windows: dict[str, dict[str, int]],
                  fps: float) -> dict[str, Tracks]:
    """Track every camera in paths, one process each -> {cam: Tracks}, in the order of paths.

    Scripts calling this need an `if __name__ == "__main__"` guard, since worker processes
    re-import the main module on Windows. Each camera shows a frame bar on its own line, below
    the overall bar (line 0).
    """
    cams = list(paths)
    n_workers = min(len(cams), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = [pool.submit(track_camera, paths[cam], cameras[cam], windows[cam], fps, progress_position=index + 1)
                   for index, cam in enumerate(cams)]
        results = [future.result() for future in tqdm(futures, desc="Tracking cameras", unit=" cam", position=0,
                                                       leave=False)]
    return dict(zip(cams, results))
