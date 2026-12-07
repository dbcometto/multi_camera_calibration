# Rigid rig: omega_side(t) = R_X^T omega_ref(t - delta), with omega measured from each camera's own background
import numpy as np
from scipy.interpolate import interp1d, make_lsq_spline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hand_eye import axis_spread, kabsch


class RateSpline:
    def __init__(self, t, w, knot_spacing=0.1, k=3):
        self.t0, self.t1 = t[0], t[-1]
        try:
            knots = self._knots(t, knot_spacing, k)
            self.f = make_lsq_spline(t, w, knots, k=k)
        except (ValueError, np.linalg.LinAlgError):
            self.f = interp1d(t, w, axis=0, assume_sorted=True)

    @staticmethod
    def _knots(t, spacing, k):
        # keep only interior knots that have at least two samples since the previous kept knot
        candidates = np.arange(t[0] + spacing, t[-1] - 0.5 * spacing, spacing)
        inner, last = [], t[0]
        for c in candidates:
            if np.count_nonzero((t > last) & (t < c)) >= 2:
                inner.append(c)
                last = c
        while inner and np.count_nonzero(t > inner[-1]) < 2:
            inner.pop()
        return np.r_[[t[0]] * (k + 1), inner, [t[-1]] * (k + 1)]

    def __call__(self, t):
        return self.f(np.clip(t, self.t0, self.t1))


def coarse_offset(t_ref, w_ref, t_side, w_side, max_offset=0.5, grid_dt=0.01, lag_step=0.002):
    # cross-correlate the turning speed |omega|, which does not depend on how the cameras are mounted
    a_ref, a_side = np.linalg.norm(w_ref, axis=1), np.linalg.norm(w_side, axis=1)
    lo = max(t_ref[0], t_side[0]) + max_offset
    hi = min(t_ref[-1], t_side[-1]) - max_offset
    if hi - lo < 2.0:
        return None
    grid = np.arange(lo, hi, grid_dt)
    s = np.interp(grid, t_side, a_side)
    s = (s - s.mean()) / (s.std() + 1e-12)
    lags = np.arange(-max_offset, max_offset + 0.5 * lag_step, lag_step)
    corr = np.empty(len(lags))
    for i, lag in enumerate(lags):
        r = np.interp(grid - lag, t_ref, a_ref)
        r = (r - r.mean()) / (r.std() + 1e-12)
        corr[i] = np.mean(r * s)
    i = int(np.argmax(corr))
    delta = lags[i]
    if 0 < i < len(lags) - 1:
        y0, y1, y2 = corr[i - 1], corr[i], corr[i + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            delta += 0.5 * lag_step * (y0 - y2) / denom
    return float(delta), lags, corr


def refine_offset_rotation(spline, t_side, w_side, delta0, max_shift=0.05, robust_scale=0.2):
    keep = (t_side - delta0 - max_shift > spline.t0) & (t_side - delta0 + max_shift < spline.t1)
    ts, ws = t_side[keep], w_side[keep]
    if len(ts) < 50:
        return None
    R0 = kabsch(ws, spline(ts - delta0))

    def residuals(p):
        R = Rotation.from_rotvec(p[1:]).as_matrix()
        return (ws - spline(ts - p[0]) @ R).ravel()

    x0 = np.r_[delta0, Rotation.from_matrix(R0).as_rotvec()]
    lb = np.r_[delta0 - max_shift, -np.inf, -np.inf, -np.inf]
    ub = np.r_[delta0 + max_shift, np.inf, np.inf, np.inf]
    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=robust_scale,
                        x_scale=[0.005, 0.01, 0.01, 0.01])

    before = np.sqrt(np.mean(residuals(x0) ** 2))
    return {"delta": float(sol.x[0]),
            "R_ref_side": Rotation.from_rotvec(sol.x[1:]).as_matrix(),
            "rms_rate_residual": float(np.sqrt(np.mean(sol.fun ** 2))),
            "rms_rate_residual_coarse": float(before),
            "n_samples": int(len(ts)),
            "axis_spread": axis_spread(spline(ts - sol.x[0]))}


def estimate_offset(t_ref, w_ref, t_side, w_side, max_offset=0.5, knot_spacing=0.1):
    coarse = coarse_offset(t_ref, w_ref, t_side, w_side, max_offset=max_offset)
    if coarse is None:
        return None
    spline = RateSpline(t_ref, w_ref, knot_spacing=knot_spacing)
    fine = refine_offset_rotation(spline, t_side, w_side, coarse[0])
    if fine is None:
        return None
    fine["delta_coarse"] = coarse[0]
    fine["lags"], fine["corr"] = coarse[1], coarse[2]
    fine["spline"] = spline
    return fine
