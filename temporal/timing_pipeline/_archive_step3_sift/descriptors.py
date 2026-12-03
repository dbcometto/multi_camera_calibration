"""ARCHIVED (frozen, not maintained): the appearance-only Step 3, replaced by step3_association (notes #9).

Step 3a: Descriptors. SIFT keypoints attached to each camera's tracks, for matching across cameras.

Each camera is described on its own, in one pass over its frame window:

1. A track asks for a descriptor at its first sample, after moving more than
   DESCRIBE_DISTANCE since its last one (its look has probably changed), or after
   MAX_DESCRIBE_GAP frames (so long, static tracks keep descriptors all through
   their life, for the time-windowed matching).
2. SIFT runs only on every DETECT_STRIDE-th frame of the window, shrunk by
   DOWNSCALE (~0.08 s a frame at 2), and only if some track asks. A request is
   served at the next such frame. Keypoint positions and sizes are full-res px.
3. Each asking track attaches to the detected keypoint nearest to it, measured in
   keypoint sizes, if that is within ATTACH_RADIUS. A track left without one asks
   again at the next stride frame. One keypoint can serve several tracks.
4. Each attachment stores the track's offset in the keypoint's own frame (rotated
   by -angle, divided by size). A keypoint match across cameras carries the offset
   over, which tells which of the other keypoint's tracks is the same point.

Keypoints are real SIFT detections, so they are scale and rotation invariant: the
HD cameras' roll differs by up to ~33 deg, and their scale by up to ~1.5x.
Positions are raw (distorted) px, as SIFT sees the image.

Description is slow, so each camera's descriptors are cached (compressed) in
DESCRIPTOR_CACHE_DIR and reused only when the window, the tracking settings and
the description settings all match.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import CACHE_DIR, is_blank, iter_frames
from temporal.timing_pipeline.step1_tracks.tracker import (
    INDEX_DTYPE, POSITION_DTYPE, Tracks, TrackSettings, init_worker, shrink_frame, to_full_res)


#========================================#
# CONFIG
#========================================#

#----------# DESCRIPTION #----------#

DETECT_STRIDE = 5               # frames between SIFT frames (the tracker's top-up rate)
DOWNSCALE = 2                   # integer; frames shrink by this before SIFT (1 = full res). Full res costs
                                # ~4x (SIFT upsamples 2x first) for 4% more tracks with a correct candidate
DESCRIBE_DISTANCE = 20.0        # px (full res); movement since the last descriptor that asks for a new one
MAX_DESCRIBE_GAP = 30           # frames; longest a live track goes without a new descriptor
ATTACH_RADIUS = 1.0             # keypoint sizes; farthest a track can be from its keypoint
ATTACH_CANDIDATES = 8           # nearest keypoints (px) checked per track; sizes differ, so the
                                # nearest in px is not always the nearest in keypoint sizes
NOT_DESCRIBED = -1              # last described frame of a track that has no descriptor yet


#----------# SIFT INPUT #----------#

CONTRAST_THRESHOLD = 0.04       # SIFT keeps keypoints above this DoG contrast (OpenCV's default); lower = more
CLAHE_CLIP = None               # CLAHE clip limit before SIFT (None = off); descriptors only, tracking is unchanged
CLAHE_TILES = 8                 # CLAHE tiles per side


#----------# STORAGE #----------#

DESCRIPTOR_CACHE_DIR = os.path.join(CACHE_DIR, "descriptors")
DESCRIPTOR_CACHE_NAME = "{seq}_{cam}.npz"       # in DESCRIPTOR_CACHE_DIR
DESCRIPTOR_LENGTH = 128                         # SIFT
DESCRIPTOR_DTYPE = np.uint8                     # SIFT values are whole numbers in 0..255 (checked)






#========================================#
# DATA
#========================================#

@dataclass(frozen=True)
class DescriptorSettings:
    """Every setting that changes the descriptors, so also part of the cache key. Defaults are CONFIG."""
    detect_stride: int = DETECT_STRIDE              # frames
    downscale: int = DOWNSCALE
    describe_distance: float = DESCRIBE_DISTANCE    # px (full res)
    max_describe_gap: int = MAX_DESCRIBE_GAP        # frames
    attach_radius: float = ATTACH_RADIUS            # keypoint sizes
    contrast_threshold: float = CONTRAST_THRESHOLD
    clahe_clip: float | None = CLAHE_CLIP


@dataclass
class Descriptors:
    """One camera's SIFT keypoints (sorted by k) and the track attachments (sorted by keypoint_row)."""
    cam: str
    fps: float                          # frames/s
    max_describe_gap: int               # frames; the setting the descriptors were made with
    # Keypoints (P,)
    k: np.ndarray                       # (P,) INDEX_DTYPE, local frame index
    xy: np.ndarray                      # (P, 2) POSITION_DTYPE, raw px, full res
    size: np.ndarray                    # (P,) POSITION_DTYPE, px; OpenCV's keypoint size (a diameter)
    angle: np.ndarray                   # (P,) POSITION_DTYPE, deg; OpenCV's keypoint orientation
    descriptor: np.ndarray              # (P, DESCRIPTOR_LENGTH) DESCRIPTOR_DTYPE
    # Attachments (A,)
    keypoint_row: np.ndarray            # (A,) INDEX_DTYPE, row of the keypoint in the columns above
    track_id: np.ndarray                # (A,) INDEX_DTYPE
    offset: np.ndarray                  # (A, 2) POSITION_DTYPE, keypoint sizes, in the keypoint's frame

    @property
    def times(self) -> np.ndarray:
        """Local time of every keypoint (s)."""
        return self.k / self.fps


def keypoint_rotation(angle: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 2, 2) from a keypoint's frame to the image, for OpenCV angles (deg).

    Image px: x right, y down. Checked on a rotated frame: with this sign, an
    offset carried across a keypoint match lands within ~0.1 keypoint sizes.
    """
    radians = np.radians(angle)
    cos, sin = np.cos(radians), np.sin(radians)
    return np.stack([np.stack([cos, -sin], axis=-1), np.stack([sin, cos], axis=-1)], axis=-2)


def _empty_descriptors(cam: str, fps: float, max_describe_gap: int) -> Descriptors:
    """Descriptors with no keypoints, to start a camera's list of frame pieces."""
    return Descriptors(cam=cam, fps=fps, max_describe_gap=max_describe_gap,
                       k=np.empty(0, INDEX_DTYPE), xy=np.empty((0, 2), POSITION_DTYPE),
                       size=np.empty(0, POSITION_DTYPE), angle=np.empty(0, POSITION_DTYPE),
                       descriptor=np.empty((0, DESCRIPTOR_LENGTH), DESCRIPTOR_DTYPE),
                       keypoint_row=np.empty(0, INDEX_DTYPE), track_id=np.empty(0, INDEX_DTYPE),
                       offset=np.empty((0, 2), POSITION_DTYPE))


def _concatenate(pieces: list[Descriptors]) -> Descriptors:
    """Join per-frame pieces in order, shifting each piece's keypoint rows past the earlier keypoints."""
    first_rows = np.cumsum([0] + [len(piece.k) for piece in pieces[:-1]])
    columns = {name: np.concatenate([getattr(piece, name) for piece in pieces])
               for name in ("k", "xy", "size", "angle", "descriptor", "track_id", "offset")}
    keypoint_row = np.concatenate([piece.keypoint_row + first_row
                                   for piece, first_row in zip(pieces, first_rows)])
    return Descriptors(cam=pieces[0].cam, fps=pieces[0].fps,
                       max_describe_gap=pieces[0].max_describe_gap,
                       keypoint_row=keypoint_row.astype(INDEX_DTYPE), **columns)






#========================================#
# DESCRIPTION
#========================================#

def _asking(ids: np.ndarray, xy: np.ndarray, k: int, last_k: np.ndarray, last_xy: np.ndarray,
            settings: DescriptorSettings) -> np.ndarray:
    """Mask of the live tracks (ids, xy px) that want a descriptor at frame k."""
    never = last_k[ids] == NOT_DESCRIBED
    moved = np.linalg.norm(xy - last_xy[ids], axis=1) > settings.describe_distance   # NaN (never) is False
    stale = k - last_k[ids] >= settings.max_describe_gap
    return never | moved | stale


def _attach(points: np.ndarray, positions: np.ndarray, sizes: np.ndarray, radius: float) -> np.ndarray:
    """Per point (N, 2) px: index of the keypoint nearest in keypoint sizes, or -1 if none is within radius."""
    chosen = np.full(len(points), -1)
    if len(points) > 0 and len(positions) > 0:
        # A few nearest in px, then the nearest of those in keypoint sizes
        # NOTE: missing neighbours come back with distance inf and index len(positions)
        n_nearest = min(ATTACH_CANDIDATES, len(positions))
        distance, index = cKDTree(positions).query(points, k=list(range(1, n_nearest + 1)),
                                                   distance_upper_bound=radius * sizes.max())
        found = index < len(positions)
        in_sizes = np.where(found, distance / sizes[np.minimum(index, len(positions) - 1)], np.inf)
        best = np.argmin(in_sizes, axis=1)
        point_rows = np.arange(len(points))
        chosen = np.where(in_sizes[point_rows, best] <= radius, index[point_rows, best], -1)
    return chosen


def _describe_frame(sift: cv2.SIFT, clahe: cv2.CLAHE | None, gray: np.ndarray, k: int, ids: np.ndarray,
                    xy: np.ndarray, tracks: Tracks, settings: DescriptorSettings) -> tuple[Descriptors, np.ndarray]:
    """Detect SIFT on one (shrunk, optionally CLAHE) frame and attach the asking tracks (ids, xy px).

    Returns (frame piece, attached mask).
    """
    small = shrink_frame(gray, settings.downscale)
    keypoints, descriptor = sift.detectAndCompute(small if clahe is None else clahe.apply(small), None)
    positions = to_full_res(np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64).reshape(-1, 2),
                            settings.downscale)                                                       # px (full res)
    sizes = settings.downscale * np.array([keypoint.size for keypoint in keypoints], dtype=np.float64)  # px (full res)
    angles = np.array([keypoint.angle for keypoint in keypoints], dtype=np.float64)                  # deg
    chosen = _attach(xy, positions, sizes, settings.attach_radius)
    attached = chosen >= 0

    # Keep only the keypoints that serve a track; offsets in each keypoint's frame (R^T d / size)
    used, keypoint_row = np.unique(chosen[attached], return_inverse=True)
    keypoint = chosen[attached]
    rotation = keypoint_rotation(angles[keypoint])
    difference = xy[attached] - positions[keypoint]                                                  # px
    offset = np.einsum("nji,nj->ni", rotation, difference) / sizes[keypoint][:, None]               # keypoint sizes

    # Attachments sorted by keypoint, so each keypoint's attachments are one run (association relies on it)
    by_keypoint = np.argsort(keypoint_row, kind="stable")

    # NOTE: OpenCV returns no descriptor array (None) when it finds no keypoints
    used_descriptors = descriptor[used] if len(used) > 0 else np.empty((0, DESCRIPTOR_LENGTH))
    piece = Descriptors(cam=tracks.cam, fps=tracks.fps, max_describe_gap=settings.max_describe_gap,
                        k=np.full(len(used), k, dtype=INDEX_DTYPE),
                        xy=positions[used].astype(POSITION_DTYPE),
                        size=sizes[used].astype(POSITION_DTYPE),
                        angle=angles[used].astype(POSITION_DTYPE),
                        descriptor=used_descriptors.astype(DESCRIPTOR_DTYPE),
                        keypoint_row=keypoint_row[by_keypoint].astype(INDEX_DTYPE),
                        track_id=ids[attached][by_keypoint].astype(INDEX_DTYPE),
                        offset=offset[by_keypoint].astype(POSITION_DTYPE))
    return piece, attached


def describe_camera(path: str, tracks: Tracks, window: dict[str, int],
                    settings: DescriptorSettings = DescriptorSettings(),
                    progress_position: int | None = None) -> Descriptors:
    """Attach SIFT keypoints to one camera's tracks over its frame window (dict(start, skip, n)).

    progress_position: terminal line for this camera's frame bar (None = no bar).
    """
    sift = cv2.SIFT_create(contrastThreshold=settings.contrast_threshold)
    clahe = (None if settings.clahe_clip is None
             else cv2.createCLAHE(clipLimit=settings.clahe_clip, tileGridSize=(CLAHE_TILES, CLAHE_TILES)))
    pieces =[_empty_descriptors(tracks.cam, tracks.fps, settings.max_describe_gap)]

    # Rows of each frame: the tracks are sorted by track, so sort a copy of the frame indices once
    by_frame = np.argsort(tracks.k, kind="stable")
    sorted_k = tracks.k[by_frame]

    # Per-track state, indexed by track id
    n_ids = int(tracks.track_id.max()) + 1 if len(tracks.track_id) > 0 else 0
    last_k = np.full(n_ids, NOT_DESCRIBED, dtype=np.int64)      # frame of the last descriptor
    last_xy = np.full((n_ids, 2), np.nan)                       # px, where the track was then

    frames = tqdm(iter_frames(path, **window), total=window["n"], desc=tracks.cam,
                  unit=" frames", position=progress_position, leave=False,
                  disable=progress_position is None)
    for k, _, gray in frames:
        if (k - window["skip"]) % settings.detect_stride == 0 and not is_blank(gray):
            # The live tracks that ask for a descriptor
            rows = by_frame[np.searchsorted(sorted_k, k):np.searchsorted(sorted_k, k, side="right")]
            ids, xy = tracks.track_id[rows], tracks.xy[rows].astype(np.float64)
            asking = _asking(ids, xy, k, last_k, last_xy, settings)

            # Detect only if some track asks; tracks left unattached ask again next time
            if asking.any():
                piece, attached = _describe_frame(sift, clahe, gray, k, ids[asking], xy[asking], tracks,
                                                  settings)
                pieces.append(piece)
                last_k[ids[asking][attached]] = k
                last_xy[ids[asking][attached]] = xy[asking][attached]

    return _concatenate(pieces)






#========================================#
# CACHE
#========================================#

def descriptor_cache_path(seq: str, cam: str, cache_dir: str = DESCRIPTOR_CACHE_DIR) -> str:
    """Where one camera's descriptors are cached."""
    return os.path.join(cache_dir, DESCRIPTOR_CACHE_NAME.format(seq=seq, cam=cam))


def _cache_key(window: dict[str, int], fps: float, track_settings: TrackSettings,
               settings: DescriptorSettings) -> str:
    """Everything the cached descriptors depend on (the tracks too), as one comparable string."""
    # NOTE: the code itself is not in the key: clear the cache after changing it
    return json.dumps(dict(window=window, fps=fps, track_settings=asdict(track_settings),
                           settings=asdict(settings)), sort_keys=True)


def save_descriptors(path: str, descriptors: Descriptors, key: str) -> None:
    """Save one camera's descriptors, compressed, with the key they were made with."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, key=key, **asdict(descriptors))


def load_descriptors(path: str, key: str) -> Descriptors | None:
    """Cached descriptors, or None if there are none or they were made with another key."""
    descriptors = None
    if os.path.exists(path):
        with np.load(path) as stored:
            if str(stored["key"]) == key:
                descriptors = Descriptors(
                    cam=str(stored["cam"]), fps=float(stored["fps"]),
                    max_describe_gap=int(stored["max_describe_gap"]), k=stored["k"],
                    xy=stored["xy"], size=stored["size"], angle=stored["angle"],
                    descriptor=stored["descriptor"], keypoint_row=stored["keypoint_row"],
                    track_id=stored["track_id"], offset=stored["offset"])
    return descriptors


def cached_descriptors(seq: str, path: str, tracks: Tracks, window: dict[str, int],
                       track_settings: TrackSettings,
                       settings: DescriptorSettings = DescriptorSettings(), use_cache: bool = True,
                       progress_position: int | None = None,
                       cache_dir: str = DESCRIPTOR_CACHE_DIR) -> tuple[Descriptors, bool]:
    """One camera's descriptors from the cache, or made and cached -> (descriptors, from_cache)."""
    cache_path = descriptor_cache_path(seq, tracks.cam, cache_dir)
    key = _cache_key(window, tracks.fps, track_settings, settings)
    descriptors = load_descriptors(cache_path, key) if use_cache else None
    from_cache = descriptors is not None
    if not from_cache:
        descriptors = describe_camera(path, tracks, window, settings, progress_position)
        save_descriptors(cache_path, descriptors, key)
    return descriptors, from_cache






#========================================#
# ALL CAMERAS
#========================================#

def describe_cameras(seq: str, paths: dict[str, str], tracks: dict[str, Tracks],
                     windows: dict[str, dict[str, int]], track_settings: TrackSettings,
                     settings: DescriptorSettings = DescriptorSettings(),
                     use_cache: bool = True,
                     cache_dir: str = DESCRIPTOR_CACHE_DIR) -> tuple[dict[str, Descriptors], dict[str, bool]]:
    """Describe every camera, one process each -> ({cam: Descriptors}, {cam: from_cache}).

    Same pool as track_cameras (one OpenCV thread per worker); results keep the order
    of `paths`, and scripts calling this need an `if __name__ == "__main__"` guard.
    cache_dir: where the per-camera files go (one file per camera, so one folder per setting).
    """
    cams = list(paths)
    n_workers = min(len(cams), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_worker) as pool:
        futures = [pool.submit(cached_descriptors, seq, paths[cam], tracks[cam], windows[cam],
                               track_settings, settings, use_cache, progress_position=index + 1,
                               cache_dir=cache_dir)
                   for index, cam in enumerate(cams)]
        results = [future.result() for future in tqdm(futures, desc="Describing cameras",
                                                       unit=" cam", position=0, leave=False)]
    descriptors = {cam: result[0] for cam, result in zip(cams, results)}
    from_cache = {cam: result[1] for cam, result in zip(cams, results)}
    return descriptors, from_cache
