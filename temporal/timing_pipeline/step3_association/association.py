"""Step 3b: Association. Each camera pair's time offset, and track pairs at any offset, from epipolar geometry alone.

For each pair of cameras viewing within MAX_PAIR_ANGLE of each other, the pair offset
delta = s_j - s_i is the one unknown: a point seen at local frame k in i is seen at k + delta
in j. Every offset on a grid is tried (an exhaustive 1-D RANSAC):

1. Only moving tracks, on both sides: a static point agrees with every offset.
2. At each tested delta and each evaluated frame k of i, every moving point of i is
   tested against every moving point of j at k + delta: a pair passes if its symmetric
   epipolar distance is under EPIPOLAR_TOLERANCE, plus j's speed x half the grid step
   (a real offset falls between grid points, so a fast point can be that far off its line).
3. A track pair is consistent at delta if it passes at MIN_OVERLAP frames or more, and at
   least at half of the frames both tracks span (its median distance is under the tolerance).
4. A track of i passes at delta if it has any consistent partner. Each track spreads one
   vote evenly over the offsets where it passes: one that moves across the epipolar lines
   votes sharply, one that moves along them passes almost everywhere and votes thinly.
5. The peak of the votes is the pair's rough offset (a first guess: weak pairs can be wrong).
   associations_at gives the consistent pairs at any offset, e.g. the one Step 4 solves for
   (many-to-many: several tracks on one body part can pass).

Each pair's scan (the votes) is cached in ASSOCIATION_CACHE_DIR.
"""
import hashlib
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step0_data.loader import CACHE_DIR, Camera
from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE, Tracks, TrackSettings, tracks_in_frames
from temporal.timing_pipeline.step3_association.geometry import (
    MAX_PAIR_ANGLE, MIN_MOTION, camera_pairs, epipolar_distance_table, fundamental_matrix, moving_track_ids)


#========================================#
# CONFIG
#========================================#

#----------# OFFSET GRID #----------#

PAIR_OFFSET_SPAN = 2            # |s_j - s_i| is at most this many times the bound on each |s|
GRID_STEP = 1                   # frames between tested pair offsets


#----------# CONSISTENCY #----------#

EPIPOLAR_TOLERANCE = 4.0        # px; correct static matches sit at a median 1.9 px (calibration noise)
SPEED_ALLOWANCE = True          # add j's speed x GRID_STEP / 2 to the tolerance
MIN_OVERLAP = 10                # frames of i a consistent pair must pass at (1/3 s)
FRAME_STRIDE = 1                # frames of i between evaluated frames


#----------# PEAKS #----------#

PEAK_EXCLUSION = 3              # frames; a local peak this close to a stronger one is not a candidate


#----------# STORAGE #----------#

ASSOCIATION_CACHE_DIR = os.path.join(CACHE_DIR, "associations")
ASSOCIATION_CACHE_NAME = "{seq}_{cam_i}_{cam_j}_{key_hash}.npz"    # in ASSOCIATION_CACHE_DIR
KEY_HASH_LENGTH = 10            # hex characters of the key's hash in the file name







#========================================#
# DATA
#========================================#

@dataclass(frozen=True)
class AssociationSettings:
    """Every setting that changes a pair's scan, so also (with the tracks' key) the cache key. Defaults are CONFIG."""
    offset_span: float = PAIR_OFFSET_SPAN
    grid_step: int = GRID_STEP                          # frames
    epipolar_tolerance: float = EPIPOLAR_TOLERANCE      # px
    speed_allowance: bool = SPEED_ALLOWANCE
    min_overlap: int = MIN_OVERLAP                      # frames
    frame_stride: int = FRAME_STRIDE                    # frames
    min_motion: float = MIN_MOTION                      # px


@dataclass
class PairOffset:
    """One camera pair's scan: the votes at every tested offset."""
    cam_i: str
    cam_j: str
    fps: float                          # frames/s
    offsets: np.ndarray                 # (D,) frames, tested pair offsets s_j - s_i
    votes: np.ndarray                   # (D,) weighted votes (each voting track of i sums to 1)
    n_moving_i: int                     # moving tracks of i in the scanned frames
    n_moving_j: int                     # moving tracks of j in the scanned frames (with the offset margin)

    @property
    def peak_frames(self) -> int:
        """Pair offset with the most votes (frames)."""
        return int(self.offsets[np.argmax(self.votes)])

    @property
    def peak(self) -> float:
        """Pair offset with the most votes (s)."""
        return self.peak_frames / self.fps

    @property
    def normalized_votes(self) -> np.ndarray:
        """(D,) votes over their mean (1 = the pair's average level); NaN if no track voted."""
        mean = float(np.mean(self.votes))
        return self.votes / mean if mean > 0 else np.full(len(self.votes), np.nan)

    @property
    def strength(self) -> float:
        """Peak votes over the mean votes: 1 is flat, large is a clear peak."""
        return float(np.max(self.normalized_votes))

    def candidate_peaks(self, exclusion: int = PEAK_EXCLUSION) -> tuple[np.ndarray, np.ndarray]:
        """Local maxima of the votes, strongest first -> (offsets in frames, strengths as for `strength`).

        A local maximum within `exclusion` frames of a stronger one is dropped (the peak's own
        bumps). Rank 0 is peak_frames.
        """
        # NOTE: > on the left and >= on the right, so a flat top counts once, at its first offset (as argmax)
        padded = np.concatenate(([-np.inf], self.votes, [-np.inf]))
        is_peak = (padded[1:-1] > padded[:-2]) & (padded[1:-1] >= padded[2:])
        peaks = np.flatnonzero(is_peak)
        kept = []
        for index in peaks[np.argsort(-self.votes[peaks], kind="stable")]:
            if all(abs(self.offsets[index] - self.offsets[other]) > exclusion for other in kept):
                kept.append(index)
        kept = np.array(kept, dtype=int)
        return self.offsets[kept].astype(int), self.normalized_votes[kept]


@dataclass
class PairAssociations:
    """Track pairs of two cameras that are consistent at one pair offset; many-to-many."""
    cam_i: str
    cam_j: str
    delta: int                          # frames, the pair offset s_j - s_i they were found at
    track_i: np.ndarray                 # (A,) INDEX_DTYPE, track ids in i
    track_j: np.ndarray                 # (A,) INDEX_DTYPE, track ids in j
    passes: np.ndarray                  # (A,) evaluated frames under the tolerance
    overlap: np.ndarray                 # (A,) evaluated frames both tracks span


@dataclass
class _PairData:
    """One camera pair's tracks prepared for testing offsets (shared by the scan and associations_at)."""
    tracks_i: Tracks                    # cut to the scanned frames
    tracks_j: Tracks                    # cut to the scanned frames +/- offset_reach
    evaluated: np.ndarray               # local frames of i evaluated
    rows_i: np.ndarray                  # moving rows by frame, from _moving_rows_by_frame
    starts_i: np.ndarray
    first_i: int
    rows_j: np.ndarray
    starts_j: np.ndarray
    first_j: int
    points_i: np.ndarray                # (N_i, 2) float64 undistorted px
    points_j: np.ndarray                # (N_j, 2) float64 undistorted px
    tolerance_j: np.ndarray             # (N_j,) px, per row of j
    spans_i: tuple                      # from _spans
    spans_j: tuple
    id_base: int                        # packs a track pair into one int: track_i * id_base + track_j







#========================================#
# SCAN
#========================================#

#----------# PIECES #----------#

def offset_reach(max_offset: float, fps: float, settings: AssociationSettings) -> int:
    """Largest |pair offset| tested (frames, before rounding to the grid): offset_span * max_offset."""
    return int(np.ceil(settings.offset_span * max_offset * fps))


def offset_grid(max_offset: float, fps: float, settings: AssociationSettings) -> np.ndarray:
    """Tested pair offsets (frames): multiples of the grid step within offset_reach."""
    reach = offset_reach(max_offset, fps, settings) // settings.grid_step         # grid steps
    return settings.grid_step * np.arange(-reach, reach + 1)


def scan_frames(window: dict[str, int], max_offset: float, fps: float, settings: AssociationSettings,
                n_frames: int | None = None) -> range:
    """Local frames of camera i to scan, so that camera j has frames at every tested offset.

    The range starts and ends offset_reach inside the track window. Starting at the window
    start, negative offsets would compare i with frames before j's tracks begin, and positive
    ones with frames where j has built up more tracks, so chance votes would grow with the
    offset (notes #10). n_frames: how many from the start (None = all that fit).
    """
    reach = offset_reach(max_offset, fps, settings)                               # frames
    first = window["skip"] + reach
    end = window["skip"] + window["n"] - reach                                    # exclusive
    return range(first, end if n_frames is None else min(first + n_frames, end))


def sample_speeds(tracks: Tracks) -> np.ndarray:
    """Speed (px/frame, undistorted) at every row: central difference within its track, one-sided at the ends."""
    same_track = tracks.track_id[1:] == tracks.track_id[:-1]
    index = np.arange(len(tracks.track_id))
    after = np.where(np.append(same_track, False), index + 1, index)
    before = np.where(np.insert(same_track, 0, False), index - 1, index)
    points = tracks.xy_undistorted.astype(np.float64)
    steps = np.maximum(tracks.k[after] - tracks.k[before], 1)                     # frames
    return np.linalg.norm(points[after] - points[before], axis=1) / steps


def _moving_rows_by_frame(tracks: Tracks, min_motion: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Moving rows sorted by frame, and where each frame's run starts -> (rows, run starts, first frame).

    The rows of local frame k are rows[starts[k - first] : starts[k - first + 1]].
    """
    moving = np.flatnonzero(np.isin(tracks.track_id, moving_track_ids(tracks, min_motion)))
    rows = moving[np.argsort(tracks.k[moving], kind="stable")]
    first = int(tracks.k.min()) if len(tracks.k) > 0 else 0
    frames = np.arange(first, int(tracks.k.max()) + 2 if len(tracks.k) > 0 else 1)
    starts = np.searchsorted(tracks.k[rows], frames)
    return rows, starts, first


def _rows_at(rows: np.ndarray, starts: np.ndarray, first: int, k: int) -> np.ndarray:
    """The rows (from _moving_rows_by_frame) at local frame k; none outside the tracks' frames."""
    index = k - first
    inside = 0 <= index < len(starts) - 1
    return rows[starts[index]:starts[index + 1]] if inside else rows[:0]


def _spans(tracks: Tracks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each track's id, first and last local frame (rows are sorted by track, then frame)."""
    ids, first_rows, counts = np.unique(tracks.track_id, return_index=True, return_counts=True)
    return ids, tracks.k[first_rows], tracks.k[first_rows + counts - 1]


def _overlap(evaluated: np.ndarray, spans_i: tuple, spans_j: tuple, track_i: np.ndarray, track_j: np.ndarray,
             delta: int) -> np.ndarray:
    """Evaluated frames of i at which both tracks of each pair have samples, at offset delta (frames).

    NOTE: from the track spans, so holes of up to MAX_BRIDGE bridged blank frames count as overlap.
    """
    ids_i, first_i, last_i = spans_i
    ids_j, first_j, last_j = spans_j
    index_i, index_j = np.searchsorted(ids_i, track_i), np.searchsorted(ids_j, track_j)
    low = np.maximum(first_i[index_i], first_j[index_j] - delta)                  # local frames of i
    high = np.minimum(last_i[index_i], last_j[index_j] - delta)
    counts = np.searchsorted(evaluated, high, side="right") - np.searchsorted(evaluated, low, side="left")
    return np.maximum(counts, 0)


def _prepare_pair(tracks_i: Tracks, tracks_j: Tracks, frames: range, max_offset: float,
                  settings: AssociationSettings) -> _PairData:
    """Cut both cameras' tracks to what the offsets can reach, and index their moving rows by frame."""
    reach = offset_reach(max_offset, tracks_i.fps, settings)                       # frames
    tracks_i = tracks_in_frames(tracks_i, frames.start, frames.stop - 1)
    tracks_j = tracks_in_frames(tracks_j, frames.start - reach, frames.stop - 1 + reach)
    rows_i, starts_i, first_i = _moving_rows_by_frame(tracks_i, settings.min_motion)
    rows_j, starts_j, first_j = _moving_rows_by_frame(tracks_j, settings.min_motion)

    # j's tolerance per row: a real offset falls between grid points, so allow for j's motion
    tolerance_j = np.full(len(tracks_j.k), settings.epipolar_tolerance)            # px
    if settings.speed_allowance:
        tolerance_j += sample_speeds(tracks_j) * settings.grid_step / 2

    return _PairData(tracks_i=tracks_i, tracks_j=tracks_j,
                     evaluated=np.arange(frames.start, frames.stop, settings.frame_stride),
                     rows_i=rows_i, starts_i=starts_i, first_i=first_i,
                     rows_j=rows_j, starts_j=starts_j, first_j=first_j,
                     points_i=tracks_i.xy_undistorted.astype(np.float64),
                     points_j=tracks_j.xy_undistorted.astype(np.float64),
                     tolerance_j=tolerance_j, spans_i=_spans(tracks_i), spans_j=_spans(tracks_j),
                     id_base=int(tracks_j.track_id.max()) + 1 if len(tracks_j.k) > 0 else 1)


def _consistent_pairs(data: _PairData, fundamental: np.ndarray, delta: int, settings: AssociationSettings
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track pairs consistent at pair offset delta (frames) -> (track_i, track_j, passes, overlap)."""
    passing = [np.empty(0, np.int64)]
    for k in data.evaluated:
        frame_i = _rows_at(data.rows_i, data.starts_i, data.first_i, k)
        frame_j = _rows_at(data.rows_j, data.starts_j, data.first_j, k + delta)
        if len(frame_i) > 0 and len(frame_j) > 0:
            distance = epipolar_distance_table(fundamental, data.points_i[frame_i], data.points_j[frame_j])  # px
            row_a, row_b = np.nonzero(distance < data.tolerance_j[frame_j][None, :])
            passing.append(data.tracks_i.track_id[frame_i[row_a]].astype(np.int64) * data.id_base
                           + data.tracks_j.track_id[frame_j[row_b]])

    # Consistent: passes at enough frames, and at half the frames both span (median under tolerance)
    packed, passes = np.unique(np.concatenate(passing), return_counts=True)
    track_i, track_j = packed // data.id_base, packed % data.id_base
    overlap = _overlap(data.evaluated, data.spans_i, data.spans_j, track_i, track_j, delta)
    keep = (passes * settings.frame_stride >= settings.min_overlap) & (2 * passes >= overlap)
    return track_i[keep], track_j[keep], passes[keep], overlap[keep]


#----------# ONE PAIR #----------#

def scan_pair(tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray, frames: range, max_offset: float,
              settings: AssociationSettings = AssociationSettings()) -> PairOffset:
    """Votes over the tested pair offsets for one camera pair.

    frames: local frames of camera i to scan (see scan_frames); camera j is used within
    offset_reach of them.
    max_offset: bound on each camera's |s| (s).
    """
    offsets = offset_grid(max_offset, tracks_i.fps, settings)                      # frames
    data = _prepare_pair(tracks_i, tracks_j, frames, max_offset, settings)

    # One offset at a time, keeping only the tracks of i with a consistent partner there
    voters = []
    for delta in tqdm(offsets, desc=f"Scanning {tracks_i.cam}-{tracks_j.cam}", unit=" offset", leave=False):
        voters.append(np.unique(_consistent_pairs(data, fundamental, int(delta), settings)[0]))

    # Each track of i spreads one vote over the offsets where it has a consistent partner
    voter_offset = np.repeat(np.arange(len(offsets)), [len(ids) for ids in voters])
    _, voter_index, n_passed = np.unique(np.concatenate(voters), return_inverse=True, return_counts=True)
    votes = np.bincount(voter_offset, weights=1.0 / n_passed[voter_index], minlength=len(offsets))

    # TODO: whole-frame peak only; refine to sub-frame with j's splines (evaluate at t + delta)
    return PairOffset(cam_i=tracks_i.cam, cam_j=tracks_j.cam, fps=tracks_i.fps, offsets=offsets, votes=votes,
                      n_moving_i=len(np.unique(data.tracks_i.track_id[data.rows_i])),
                      n_moving_j=len(np.unique(data.tracks_j.track_id[data.rows_j])))


def associations_at(tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray, frames: range,
                    max_offset: float, delta: int, settings: AssociationSettings = AssociationSettings()
                    ) -> PairAssociations:
    """Track pairs consistent at one pair offset delta = s_j - s_i (frames), by the scan's rule.

    Use it at a solved offset (Step 4) rather than at each pair's own peak, which weak pairs get wrong.
    frames, max_offset and settings as for scan_pair; |delta| must be within offset_reach.
    """
    # TODO: whole frames only; round a solved offset (sub-frame needs j's splines)
    # TODO: many-to-many; choose one-to-one here or in the multi-view step
    reach = offset_reach(max_offset, tracks_i.fps, settings)                       # frames
    if abs(delta) > reach:
        raise ValueError(f"pair offset {delta} frames is beyond the reach of {reach} frames")
    data = _prepare_pair(tracks_i, tracks_j, frames, max_offset, settings)
    track_i, track_j, passes, overlap = _consistent_pairs(data, fundamental, int(delta), settings)
    return PairAssociations(cam_i=tracks_i.cam, cam_j=tracks_j.cam, delta=int(delta),
                            track_i=track_i.astype(INDEX_DTYPE), track_j=track_j.astype(INDEX_DTYPE),
                            passes=passes, overlap=overlap)







#========================================#
# CACHE
#========================================#

def _cache_key(windows: tuple[dict[str, int], dict[str, int]], frames: range, max_offset: float,
               track_settings: TrackSettings, settings: AssociationSettings) -> str:
    """Everything a cached scan depends on, as one comparable string."""
    # NOTE: the scan code itself is not in the key: clear the cache after changing it
    return json.dumps(dict(windows=windows, frames=[frames.start, frames.stop], max_offset=max_offset,
                           track_settings=asdict(track_settings), settings=asdict(settings)), sort_keys=True)


def cached_scan_pair(seq: str, tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray,
                     windows: tuple[dict[str, int], dict[str, int]], frames: range, max_offset: float,
                     track_settings: TrackSettings, settings: AssociationSettings = AssociationSettings(),
                     use_cache: bool = True) -> tuple[PairOffset, bool]:
    """scan_pair, reused from ASSOCIATION_CACHE_DIR when the key matches -> (PairOffset, from_cache).

    windows: the two cameras' track windows (part of the key). One file per key (its hash is in
    the name), so scans with other settings, such as the check script's grid test, do not
    overwrite each other.
    """
    key = _cache_key(windows, frames, max_offset, track_settings, settings)
    key_hash = hashlib.sha1(key.encode()).hexdigest()[:KEY_HASH_LENGTH]
    path = os.path.join(ASSOCIATION_CACHE_DIR, ASSOCIATION_CACHE_NAME.format(
        seq=seq, cam_i=tracks_i.cam, cam_j=tracks_j.cam, key_hash=key_hash))
    pair_offset = None
    if use_cache and os.path.exists(path):
        with np.load(path) as stored:
            if str(stored["key"]) == key:
                pair_offset = PairOffset(
                    cam_i=str(stored["cam_i"]), cam_j=str(stored["cam_j"]), fps=float(stored["fps"]),
                    offsets=stored["offsets"], votes=stored["votes"], n_moving_i=int(stored["n_moving_i"]),
                    n_moving_j=int(stored["n_moving_j"]))
    from_cache = pair_offset is not None
    if not from_cache:
        pair_offset = scan_pair(tracks_i, tracks_j, fundamental, frames, max_offset, settings)
        os.makedirs(ASSOCIATION_CACHE_DIR, exist_ok=True)
        np.savez_compressed(path, key=key, **asdict(pair_offset))
    return pair_offset, from_cache







#========================================#
# ALL PAIRS
#========================================#

def associate_cameras(seq: str, cameras: dict[str, Camera], tracks: dict[str, Tracks],
                      windows: dict[str, dict[str, int]], frames: range, max_offset: float,
                      track_settings: TrackSettings, max_pair_angle: float | None = MAX_PAIR_ANGLE,
                      settings: AssociationSettings = AssociationSettings(), use_cache: bool = True
                      ) -> tuple[dict[tuple[str, str], PairOffset], dict[tuple[str, str], bool]]:
    """Scan every camera pair within max_pair_angle -> ({(cam_i, cam_j): PairOffset}, {pair: from_cache}).

    Only cameras in `tracks` are paired. frames: local frames of each camera i to scan, from
    scan_frames (the window start is the same local time for every camera, so the same frame numbers).
    """
    pairs = camera_pairs({cam: cameras[cam] for cam in tracks}, max_pair_angle)
    results, from_cache = {}, {}
    for cam_i, cam_j in tqdm(pairs, desc="Scanning pairs", unit=" pair", leave=False):
        results[(cam_i, cam_j)], from_cache[(cam_i, cam_j)] = cached_scan_pair(
            seq, tracks[cam_i], tracks[cam_j], fundamental_matrix(cameras[cam_i], cameras[cam_j]),
            (windows[cam_i], windows[cam_j]), frames, max_offset, track_settings, settings, use_cache)
    return results, from_cache
