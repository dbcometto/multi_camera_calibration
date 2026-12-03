"""Step 2: Splines. One least-squares cubic B-spline per track, so a track can be sampled at any time.

Each track's undistorted positions are fitted against its camera's local time:

1. Knots are uniform over the track, clamped at its first and last sample, and
   at least KNOT_SPACING frames apart. The knot spacing is the one smoothing
   setting: about two samples per coefficient average out LK noise, and motion
   faster than the knots can follow is smoothed away.
2. The spline is fitted by least squares (scipy's make_lsq_spline, x and y together).
3. It is stored as one cubic polynomial per knot interval (power basis), so many
   tracks at many times evaluate in one vectorised step, with no search: the
   intervals of a track are uniform, so the interval holding t is a division.

A spline is never evaluated outside its track's first and last sample (NaN there).
Tracks with fewer than MIN_SPLINE_SAMPLES are dropped; static tracks are kept.
"""
from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.interpolate import BSpline, make_lsq_spline
from tqdm import tqdm

from temporal.timing_pipeline.step1_tracks.tracker import INDEX_DTYPE, Tracks


#========================================#
# CONFIG
#========================================#

KNOT_SPACING = 2                # frames; the smallest gap between knots
SPLINE_DEGREE = 3               # cubic
MIN_SPLINE_SAMPLES = SPLINE_DEGREE + 1      # observations; the fewest that determine a cubic
N_AXES = 2                      # x, y






#========================================#
# DATA
#========================================#

@dataclass
class Splines:
    """One camera's track splines: per-track columns, plus one polynomial row per knot interval.

    Tracks are sorted by track_id, and each track's intervals are consecutive
    rows of `coefficients`, starting at first_row.
    """
    cam: str
    fps: float                          # frames/s
    knot_spacing: int                   # frames; the setting the splines were fitted with
    track_id: np.ndarray                # (T,) INDEX_DTYPE, sorted
    t_first: np.ndarray                 # (T,) s, local time of the track's first sample
    t_last: np.ndarray                  # (T,) s, local time of the track's last sample
    interval: np.ndarray                # (T,) s, the track's knot interval length
    first_row: np.ndarray               # (T,) INDEX_DTYPE, row of the track's first interval in coefficients
    fit_rms: np.ndarray                 # (T,) px, RMS distance of the samples from the spline
    coefficients: np.ndarray            # (P, SPLINE_DEGREE + 1, N_AXES) px; power basis in
                                        # tau = t - interval start (s), highest power first

    @property
    def n_intervals(self) -> np.ndarray:
        """Knot intervals per track (T,)."""
        return np.diff(np.append(self.first_row, len(self.coefficients)))






#========================================#
# FITTING
#========================================#

def fit_track(k: np.ndarray, points: np.ndarray, fps: float,
              knot_spacing: int = KNOT_SPACING) -> BSpline:
    """Least-squares cubic B-spline through one track's samples (local frames k, points (n, 2) px).

    The spline's parameter is local time (s), and its domain is [k[0], k[-1]] / fps.
    """
    # Uniform intervals at least knot_spacing frames long, and never more coefficients
    # (n_intervals + degree) than samples, so short tracks are still determined
    # NOTE: when the cap applies (short or gappy tracks) the fit interpolates, without smoothing
    # NOTE: every basis function needs samples under it, or the fit is singular (NaN). Holes in a
    # track are at most MAX_BRIDGE + 1 frames (the tracker cuts longer blank runs), well under a
    # basis function's span of 4 intervals; bridging long runs again would break this
    span = int(k[-1] - k[0])                                        # frames
    n_intervals = max(1, min(span // knot_spacing, len(k) - SPLINE_DEGREE))

    # Clamped knot vector: the end knots repeat so the curve starts and ends at the track's ends
    times = k / fps                                                 # s
    breakpoints = np.linspace(times[0], times[-1], n_intervals + 1)
    knots = np.concatenate([np.repeat(times[0], SPLINE_DEGREE), breakpoints,
                            np.repeat(times[-1], SPLINE_DEGREE)])
    return make_lsq_spline(times, points, knots, k=SPLINE_DEGREE)


def spline_rms(spline: BSpline, k: np.ndarray, points: np.ndarray, fps: float) -> float:
    """RMS distance (px) between samples (local frames k, points (n, 2) px) and the spline."""
    residuals = np.linalg.norm(points - spline(k / fps), axis=1)                   # px
    return float(np.sqrt(np.mean(residuals ** 2)))


def _power_coefficients(spline: BSpline, starts: np.ndarray) -> np.ndarray:
    """Each interval's polynomial in tau = t - start -> (n, SPLINE_DEGREE + 1, N_AXES), highest power first.

    Taylor expansion at the interval start: the coefficient of tau^d is p^(d)(start) / d!.
    """
    # NOTE: BSpline evaluates a knot from the interval on its right, which is the one we want
    powers = range(SPLINE_DEGREE, -1, -1)
    return np.stack([spline(starts, nu=power) / factorial(power) for power in powers], axis=1)


def fit_splines(tracks: Tracks, knot_spacing: int = KNOT_SPACING,
                min_samples: int = MIN_SPLINE_SAMPLES, progress: bool = False) -> Splines:
    """Fit every track of one camera with at least min_samples samples (undistorted px)."""
    columns = dict(track_id=[], t_first=[], t_last=[], interval=[], first_row=[], fit_rms=[])
    coefficients = []
    n_rows = 0

    for rows in tqdm(tracks.track_rows(), desc=f"Fitting {tracks.cam}", unit=" tracks",
                     leave=False, disable=not progress):
        if len(rows) >= min_samples:
            k, points = tracks.k[rows], tracks.xy_undistorted[rows].astype(np.float64)
            spline = fit_track(k, points, tracks.fps, knot_spacing)

            # The distinct knots are the breakpoints; every one but the last starts an interval
            breakpoints = np.unique(spline.t)                               # s

            columns["track_id"].append(tracks.track_id[rows[0]])
            columns["t_first"].append(breakpoints[0])
            columns["t_last"].append(breakpoints[-1])
            columns["interval"].append(breakpoints[1] - breakpoints[0])
            columns["first_row"].append(n_rows)
            columns["fit_rms"].append(spline_rms(spline, k, points, tracks.fps))
            coefficients.append(_power_coefficients(spline, breakpoints[:-1]))
            n_rows += len(breakpoints) - 1

    return Splines(cam=tracks.cam, fps=tracks.fps, knot_spacing=knot_spacing,
                   track_id=np.array(columns["track_id"], dtype=INDEX_DTYPE),
                   t_first=np.array(columns["t_first"]), t_last=np.array(columns["t_last"]),
                   interval=np.array(columns["interval"]),
                   first_row=np.array(columns["first_row"], dtype=INDEX_DTYPE),
                   fit_rms=np.array(columns["fit_rms"]),
                   coefficients=np.concatenate(coefficients) if coefficients
                   else np.empty((0, SPLINE_DEGREE + 1, N_AXES)))


def fit_cameras(tracks: dict[str, Tracks], knot_spacing: int = KNOT_SPACING,
                min_samples: int = MIN_SPLINE_SAMPLES) -> dict[str, Splines]:
    """Fit every camera's tracks -> {cam: Splines}, in the order of `tracks`."""
    return {cam: fit_splines(camera_tracks, knot_spacing, min_samples, progress=True)
            for cam, camera_tracks in tqdm(tracks.items(), desc="Fitting splines", unit=" cam",
                                           leave=False)}






#========================================#
# EVALUATION
#========================================#

def evaluate_splines(splines: Splines, track_ids: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Positions of tracks at local times (s) -> (..., 2) undistorted px.

    track_ids and times broadcast together (e.g. a column of tracks against a row
    of times). NaN where a track is unknown or the time is outside its samples.
    """
    track_ids, times = np.broadcast_arrays(np.asarray(track_ids), np.asarray(times, dtype=np.float64))
    shape = track_ids.shape
    track_ids, times = track_ids.ravel(), times.ravel()
    points = np.full((len(times), N_AXES), np.nan)

    # Which track each query is, and whether it can be answered
    track = np.minimum(np.searchsorted(splines.track_id, track_ids), len(splines.track_id) - 1)
    valid = ((splines.track_id[track] == track_ids)
             & (times >= splines.t_first[track]) & (times <= splines.t_last[track]))
    query, track = np.flatnonzero(valid), track[valid]

    # Uniform intervals: the one holding t is a division (t_last belongs to the last interval)
    since_first = times[query] - splines.t_first[track]                             # s
    interval_index = np.minimum((since_first // splines.interval[track]).astype(np.int64),
                                splines.n_intervals[track] - 1)
    tau = since_first - interval_index * splines.interval[track]                    # s
    coefficients = splines.coefficients[splines.first_row[track] + interval_index]  # (R, 4, 2)

    # Horner's rule, highest power first
    values = coefficients[:, 0]
    for power_index in range(1, SPLINE_DEGREE + 1):
        values = values * tau[:, None] + coefficients[:, power_index]
    points[query] = values

    return points.reshape(*shape, N_AXES)
