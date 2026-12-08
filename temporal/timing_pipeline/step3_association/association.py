"""Step 3b: Association. Each camera pair's time offset, and track pairs at any offset, from epipolar geometry alone.

For each pair of cameras viewing within MAX_PAIR_ANGLE of each other, the pair offset
delta = s_j - s_i is the one unknown: a point seen at local frame k in i is seen at k + delta
in j. Every offset on a grid is tried (an exhaustive 1-D RANSAC):

1. Only moving tracks, on both sides: a static point agrees with every offset.
2. At each tested delta and each evaluated frame k of i, every moving point of i is
   tested against every moving point of j at k + delta: a pair passes if its symmetric
   epipolar distance is under EPIPOLAR_TOLERANCE, plus j's speed x half the grid step
   (a real offset falls between grid points, so a fast point can be that far off its line).
   With EPIPOLAR_BANDS, only the points of j in a narrow angle band around each line are
   measured (every line passes through j's epipole); the passes are the same.
3. A track pair is consistent at delta if it passes at MIN_OVERLAP frames or more, and at
   least at half of the frames both tracks span (its median distance is under the tolerance).
4. A track of i passes at delta if it has any consistent partner. Each track spreads one
   vote evenly over the offsets where it passes: one that moves across the epipolar lines
   votes sharply, one that moves along them passes almost everywhere and votes thinly.
5. The peak of the votes is the pair's rough offset (a first guess: weak pairs can be wrong).
   associations_at gives the consistent pairs at any offset, e.g. the one Step 4 solves for
   (many-to-many: several tracks on one body part can pass).
"""
from dataclasses import dataclass, replace

import numpy as np
from tqdm import tqdm

from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE, Tracks, tracks_in_frames
from temporal.timing_pipeline.step3_association.geometry import (
    MIN_MOTION, epipolar_distance, epipolar_distance_table, epipole, moving_track_ids)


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
FRAME_STRIDE = 2                # frames of i between evaluated frames; ~17 s per pair per 10 s (30 s at 1)
                                # NOTE: on 00_00-00_24, stride 1 found the true offset and stride 2 was 1 frame off


#----------# EPIPOLAR BANDS #----------#

EPIPOLAR_BANDS = True           # measure only j's points in an angle band around each line (same passes); False = all
BAND_MARGIN = 1.0               # px added to the band's distance bound, so float rounding cannot drop a pass
MIN_EPIPOLE_WEIGHT = 1e-9       # |e[2]| of the unit epipole below this = at infinity (parallel lines): no bands
_FRAME_KEY_SPACING = 10.0       # rad between frames in the (frame, angle) search key: a band reaches at most
                                # 3 pi / 2 below a frame and 5 pi / 2 above, so it never meets the next frame


#----------# PEAKS #----------#

PEAK_EXCLUSION = 3              # frames; a local peak this close to a stronger one is not a candidate







#========================================#
# DATA
#========================================#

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
    use_bands: bool                     # EPIPOLAR_BANDS, and j's epipole is finite (else the band fields are empty)
    band_rows_i: np.ndarray             # (B,) moving rows of i at the evaluated frames
    band_angles_i: np.ndarray           # (B,) rad in [0, pi): their epipolar lines' directions in j
    band_keys_j: np.ndarray             # (M_j,) per entry of rows_j: frame x _FRAME_KEY_SPACING + angle (sorted)
    half_width_j: np.ndarray            # (F_j,) rad per frame of j from first_j; NaN = no narrow band
    spans_i: tuple                      # from _spans
    spans_j: tuple
    id_base: int                        # packs a track pair into one int: track_i * id_base + track_j







#========================================#
# SCAN
#========================================#

#----------# PIECES #----------#

def offset_reach(max_offset: float, fps: float) -> int:
    """Largest |pair offset| tested (frames, before rounding to the grid): PAIR_OFFSET_SPAN * max_offset."""
    return int(np.ceil(PAIR_OFFSET_SPAN * max_offset * fps))


def offset_grid(max_offset: float, fps: float, grid_step: int = GRID_STEP) -> np.ndarray:
    """Tested pair offsets (frames): multiples of the grid step within offset_reach."""
    reach = offset_reach(max_offset, fps) // grid_step                            # grid steps
    return grid_step * np.arange(-reach, reach + 1)


def scan_frames(window: dict[str, int], max_offset: float, fps: float, n_frames: int | None = None) -> range:
    """Local frames of camera i to scan, so that camera j has frames at every tested offset.

    The range starts and ends offset_reach inside the track window. Starting at the window
    start, negative offsets would compare i with frames before j's tracks begin, and positive
    ones with frames where j has built up more tracks, so chance votes would grow with the
    offset (notes #10). n_frames: how many from the start (None = all that fit).
    """
    reach = offset_reach(max_offset, fps)                                         # frames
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


def _moving_rows_by_frame(tracks: Tracks) -> tuple[np.ndarray, np.ndarray, int]:
    """Moving rows sorted by frame, and where each frame's run starts -> (rows, run starts, first frame).

    The rows of local frame k are rows[starts[k - first] : starts[k - first + 1]].
    """
    moving = np.flatnonzero(np.isin(tracks.track_id, moving_track_ids(tracks, MIN_MOTION)))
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


def _prepare_pair(tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray, frames: range, max_offset: float,
                  grid_step: int, speed_allowance: bool) -> _PairData:
    """Cut both cameras' tracks to what the offsets can reach, and index their moving rows by frame."""
    reach = offset_reach(max_offset, tracks_i.fps)                                 # frames
    tracks_i = tracks_in_frames(tracks_i, frames.start, frames.stop - 1)
    tracks_j = tracks_in_frames(tracks_j, frames.start - reach, frames.stop - 1 + reach)
    rows_i, starts_i, first_i = _moving_rows_by_frame(tracks_i)
    rows_j, starts_j, first_j = _moving_rows_by_frame(tracks_j)

    # j's tolerance per row: a real offset falls between grid points, so allow for j's motion
    tolerance_j = np.full(len(tracks_j.k), EPIPOLAR_TOLERANCE)                     # px
    if speed_allowance:
        tolerance_j += sample_speeds(tracks_j) * grid_step / 2

    no_rows, no_values = np.empty(0, np.int64), np.empty(0)
    data = _PairData(tracks_i=tracks_i, tracks_j=tracks_j,
                     evaluated=np.arange(frames.start, frames.stop, FRAME_STRIDE),
                     rows_i=rows_i, starts_i=starts_i, first_i=first_i,
                     rows_j=rows_j, starts_j=starts_j, first_j=first_j,
                     points_i=tracks_i.xy_undistorted.astype(np.float64),
                     points_j=tracks_j.xy_undistorted.astype(np.float64), tolerance_j=tolerance_j,
                     use_bands=False, band_rows_i=no_rows, band_angles_i=no_values, band_keys_j=no_values,
                     half_width_j=no_values, spans_i=_spans(tracks_i), spans_j=_spans(tracks_j),
                     id_base=int(tracks_j.track_id.max()) + 1 if len(tracks_j.k) > 0 else 1)
    return _with_bands(data, fundamental) if EPIPOLAR_BANDS else data


#----------# EPIPOLAR BANDS #----------#

def _with_bands(data: _PairData, fundamental: np.ndarray) -> _PairData:
    """The pair data with its epipolar band index; unchanged if a side has no rows or j's epipole is at infinity.

    Every epipolar line in j passes through j's epipole, so the distance from a point of j to the line
    of a point of i is d_j = radius_j |sin(angle_j - angle_i)| (angles mod pi: lines have no direction).
    A pass needs (d_i + d_j) / 2 < tolerance, and d_i = d_j |l_j| / |l_i| (the lines' normals), so
    d_j < 2 tolerance / (1 + normal_ratio), normal_ratio = min |l_j| / max |l_i| over the pair. That
    bounds |sin| per frame of j, so every pass lies within a half-width of its line's angle.
    """
    epipole_j = epipole(fundamental)
    if len(data.points_i) == 0 or len(data.points_j) == 0 or abs(epipole_j[2]) < MIN_EPIPOLE_WEIGHT:
        return data

    # Line angles of i's points in j, and j's points around the epipole
    lines_j = np.concatenate([data.points_i, np.ones((len(data.points_i), 1))], axis=1) @ fundamental.T
    lines_i = np.concatenate([data.points_j, np.ones((len(data.points_j), 1))], axis=1) @ fundamental
    angles_i = np.mod(np.arctan2(-lines_j[:, 0], lines_j[:, 1]), np.pi)         # direction (b, -a) of the line
    from_epipole = data.points_j - epipole_j[:2] / epipole_j[2]                  # px
    angles_j = np.mod(np.arctan2(from_epipole[:, 1], from_epipole[:, 0]), np.pi)
    radius_j = np.linalg.norm(from_epipole, axis=1)                              # px
    normal_ratio = np.linalg.norm(lines_j[:, :2], axis=1).min() / np.linalg.norm(lines_i[:, :2], axis=1).max()

    # j's rows sorted by angle within each frame (same frame runs), so one key search finds a band
    rows_j = data.rows_j[np.lexsort((angles_j[data.rows_j], data.tracks_j.k[data.rows_j]))]
    keys_j = data.tracks_j.k[rows_j] * _FRAME_KEY_SPACING + angles_j[rows_j]

    # Half-width per frame of j, from its widest bound; none narrower than every angle -> NaN
    sine_bound = (2 * data.tolerance_j[rows_j] / (1 + normal_ratio) + BAND_MARGIN) / radius_j[rows_j]
    frame_bound = np.zeros(len(data.starts_j) - 1)
    np.maximum.at(frame_bound, data.tracks_j.k[rows_j] - data.first_j, sine_bound)
    half_width = np.full(len(frame_bound), np.nan)                                # rad
    narrow = frame_bound < 1
    half_width[narrow] = np.arcsin(frame_bound[narrow])

    band_rows_i = np.concatenate([data.rows_i[:0]] + [_rows_at(data.rows_i, data.starts_i, data.first_i, k)
                                                      for k in data.evaluated])
    return replace(data, rows_j=rows_j, use_bands=True, band_rows_i=band_rows_i, band_angles_i=angles_i[band_rows_i],
                   band_keys_j=keys_j, half_width_j=half_width)


def _banded_rows(data: _PairData, fundamental: np.ndarray, delta: int) -> tuple[np.ndarray, np.ndarray]:
    """Row pairs (i, j) under the tolerance at offset delta (frames), every evaluated frame at once, within the bands."""
    frame_j = data.tracks_i.k[data.band_rows_i] + delta - data.first_j           # frame index of j per row of i
    inside = (frame_j >= 0) & (frame_j < len(data.half_width_j))
    owners, frame_j = np.flatnonzero(inside), frame_j[inside]
    half_width = data.half_width_j[frame_j]                                      # rad
    narrow = ~np.isnan(half_width)

    # Narrow bands: three intervals per line, for the wrap at 0 / pi (disjoint, as half_width < pi / 2)
    centres = (frame_j[narrow] + data.first_j) * _FRAME_KEY_SPACING + data.band_angles_i[owners[narrow]]
    shifted = np.concatenate([centres, centres + np.pi, centres - np.pi])
    widths = np.tile(half_width[narrow], 3)
    starts = np.searchsorted(data.band_keys_j, shifted - widths, side="left")
    ends = np.searchsorted(data.band_keys_j, shifted + widths, side="right")

    # No narrow band (a point of j near the epipole): the whole frame
    wide = frame_j[~narrow]
    owner = np.concatenate([np.tile(owners[narrow], 3), owners[~narrow]])
    starts = np.concatenate([starts, data.starts_j[wide]])
    ends = np.concatenate([ends, data.starts_j[wide + 1]])

    # Expand each interval into its entries of rows_j, then measure those pairs exactly
    counts = ends - starts
    entry = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(starts, counts)
    rows_i, rows_j = data.band_rows_i[np.repeat(owner, counts)], data.rows_j[entry]
    passed = epipolar_distance(fundamental, data.points_i[rows_i], data.points_j[rows_j]) < data.tolerance_j[rows_j]
    return rows_i[passed], rows_j[passed]


def _table_rows(data: _PairData, fundamental: np.ndarray, delta: int) -> tuple[np.ndarray, np.ndarray]:
    """Row pairs (i, j) under the tolerance at offset delta (frames), from a full distance table per evaluated frame."""
    rows_i, rows_j = [data.rows_i[:0]], [data.rows_j[:0]]
    for k in data.evaluated:
        frame_i = _rows_at(data.rows_i, data.starts_i, data.first_i, k)
        frame_j = _rows_at(data.rows_j, data.starts_j, data.first_j, k + delta)
        if len(frame_i) > 0 and len(frame_j) > 0:
            distance = epipolar_distance_table(fundamental, data.points_i[frame_i], data.points_j[frame_j])  # px
            position_i, position_j = np.nonzero(distance < data.tolerance_j[frame_j][None, :])
            rows_i.append(frame_i[position_i])
            rows_j.append(frame_j[position_j])
    return np.concatenate(rows_i), np.concatenate(rows_j)


#----------# CONSISTENCY #----------#

def _consistent_pairs(data: _PairData, fundamental: np.ndarray, delta: int
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track pairs consistent at pair offset delta (frames) -> (track_i, track_j, passes, overlap)."""
    rows_i, rows_j = (_banded_rows if data.use_bands else _table_rows)(data, fundamental, delta)

    # Consistent: passes at enough frames, and at half the frames both span (median under tolerance)
    packed, passes = np.unique(data.tracks_i.track_id[rows_i].astype(np.int64) * data.id_base
                               + data.tracks_j.track_id[rows_j], return_counts=True)
    track_i, track_j = packed // data.id_base, packed % data.id_base
    overlap = _overlap(data.evaluated, data.spans_i, data.spans_j, track_i, track_j, delta)
    keep = (passes * FRAME_STRIDE >= MIN_OVERLAP) & (2 * passes >= overlap)
    return track_i[keep], track_j[keep], passes[keep], overlap[keep]


#----------# ONE PAIR #----------#

def scan_pair(tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray, frames: range, max_offset: float,
              grid_step: int = GRID_STEP, speed_allowance: bool = SPEED_ALLOWANCE,
              offsets: np.ndarray | None = None) -> PairOffset:
    """Votes over the tested pair offsets for one camera pair.

    frames: local frames of camera i to scan (see scan_frames); camera j is used within
    offset_reach of them.
    max_offset: bound on each camera's |s| (s).
    grid_step, speed_allowance: CONFIG by default; the grid mismatch test varies them.
    offsets: the grid points to test (frames, part of offset_grid; None = all of it). The replay
    narrows them once its estimate has settled.
    """
    if offsets is None:
        offsets = offset_grid(max_offset, tracks_i.fps, grid_step)                 # frames
    data = _prepare_pair(tracks_i, tracks_j, fundamental, frames, max_offset, grid_step, speed_allowance)

    # One offset at a time, keeping only the tracks of i with a consistent partner there
    voters = []
    for delta in tqdm(offsets, desc=f"Scanning {tracks_i.cam}-{tracks_j.cam}", unit=" offset", leave=False):
        voters.append(np.unique(_consistent_pairs(data, fundamental, int(delta))[0]))

    # Each track of i spreads one vote over the offsets where it has a consistent partner
    voter_offset = np.repeat(np.arange(len(offsets)), [len(ids) for ids in voters])
    _, voter_index, n_passed = np.unique(np.concatenate(voters), return_inverse=True, return_counts=True)
    votes = np.bincount(voter_offset, weights=1.0 / n_passed[voter_index], minlength=len(offsets))

    # TODO: whole-frame peak only; refine to sub-frame with j's splines (evaluate at t + delta)
    return PairOffset(cam_i=tracks_i.cam, cam_j=tracks_j.cam, fps=tracks_i.fps, offsets=offsets, votes=votes,
                      n_moving_i=len(np.unique(data.tracks_i.track_id[data.rows_i])),
                      n_moving_j=len(np.unique(data.tracks_j.track_id[data.rows_j])))


def associations_at(tracks_i: Tracks, tracks_j: Tracks, fundamental: np.ndarray, frames: range,
                    max_offset: float, delta: int) -> PairAssociations:
    """Track pairs consistent at one pair offset delta = s_j - s_i (frames), by the scan's rule.

    Use it at a solved offset (Step 4) rather than at each pair's own peak, which weak pairs get wrong.
    frames and max_offset as for scan_pair; |delta| must be within offset_reach.
    """
    # TODO: whole frames only; round a solved offset (sub-frame needs j's splines)
    # TODO: many-to-many; choose one-to-one here or in the multi-view step
    reach = offset_reach(max_offset, tracks_i.fps)                                 # frames
    if abs(delta) > reach:
        raise ValueError(f"pair offset {delta} frames is beyond the reach of {reach} frames")
    data = _prepare_pair(tracks_i, tracks_j, fundamental, frames, max_offset, GRID_STEP, SPEED_ALLOWANCE)
    track_i, track_j, passes, overlap = _consistent_pairs(data, fundamental, int(delta))
    return PairAssociations(cam_i=tracks_i.cam, cam_j=tracks_j.cam, delta=int(delta),
                            track_i=track_i.astype(INDEX_DTYPE), track_j=track_j.astype(INDEX_DTYPE),
                            passes=passes, overlap=overlap)
