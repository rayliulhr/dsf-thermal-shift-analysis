"""Tm estimation from a DSF melt curve: Boltzmann sigmoid fit and first-derivative maximum."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter


@dataclass
class TmResult:
    tm: float
    se: float
    ok: bool
    reason: str
    r2: float = float("nan")
    slope: float = float("nan")   # Boltzmann slope factor (deg C); small = cooperative transition
    amplitude: float = float("nan")


def boltzmann(T, tm, s, a_n, b_n, a_u, b_u):
    """Sigmoid between sloping native baseline (a_n + b_n T) and unfolded baseline (a_u + b_u T)."""
    native = a_n + b_n * T
    unfolded = a_u + b_u * T
    return native + (unfolded - native) / (1.0 + np.exp((tm - T) / s))


def fit_window(T, F, smooth_points: int = 7):
    """Index range from the curve start to the fluorescence peak: the post-peak quench is not part of the sigmoid."""
    sm = savgol_filter(F, smooth_points, 2) if len(F) > smooth_points else F
    return slice(0, int(np.argmax(sm)) + 1)


def tm_derivative(T, F, window_deg: float = 6.0, polyorder: int = 3, refine_deg: float = 2.0):
    """Tm = temperature of the maximum of dF/dT.

    dF/dT comes from a Savitzky-Golay filter (window_deg wide); the maximum is located by a parabola fitted to the
    derivative within +/- refine_deg of the highest point, which is much less noise-sensitive than the raw argmax.
    """
    T, F = np.asarray(T, float), np.asarray(F, float)
    dT = float(np.median(np.diff(T)))
    w = int(round(window_deg / dT)) | 1
    w = max(w, polyorder + 2 + (polyorder + 2) % 2 + 1)
    d = savgol_filter(F, w, polyorder, deriv=1, delta=dT)
    n_pk = int(np.argmax(savgol_filter(F, 7, 2))) + 1
    t_sel, d_sel = T[:n_pk], d[:n_pk]
    i = int(np.argmax(d_sel))
    near = np.abs(t_sel - t_sel[i]) <= refine_deg
    if near.sum() >= 4:
        c = np.polyfit(t_sel[near] - t_sel[i], d_sel[near], 2)
        if c[0] < 0:
            return float(t_sel[i] - c[1] / (2 * c[0])), float(np.polyval(c, -c[1] / (2 * c[0])))
    return float(t_sel[i]), float(d_sel[i])


def fit_boltzmann(T, F, min_amplitude: float = 0.2, min_r2: float = 0.98, sloped_baselines: bool = False) -> TmResult:
    """Fit the Boltzmann model to the pre-peak part of the curve and return Tm with a standard error and QC flag.

    Default is the 4-parameter form (flat baselines): only a few points lie on the unfolded side before the
    fluorescence peak, so a free unfolded-baseline slope is poorly determined and biases Tm.
    sloped_baselines=True fits all six parameters (use with wide pre- and post-transition baselines).
    """
    T, F = np.asarray(T, float), np.asarray(F, float)
    sl = fit_window(T, F)
    t, f = T[sl], F[sl]
    amp = float(f.max() - f[: max(3, len(f) // 10)].mean())
    if amp < min_amplitude or len(t) < 15:
        return TmResult(float("nan"), float("nan"), False, "no transition", amplitude=amp)
    tm0, _ = tm_derivative(T, F)
    tm0 = float(np.clip(tm0, t[0] + 1.0, t[-1] - 0.5))   # the starting point must lie inside the bounds
    n0 = f[: max(3, len(f) // 10)].mean()
    free = [0, 1, 2, 4] + ([3, 5] if sloped_baselines else [])
    full0 = np.array([tm0, 1.5, n0, 0.0, f.max(), 0.0])
    lo_all = np.array([t[0], 0.2, -np.inf, -np.inf, -np.inf, -np.inf])
    hi_all = np.array([t[-1], 10.0, np.inf, np.inf, np.inf, np.inf])
    scale = np.array([1, 1, 0.1, 0.01, 0.1, 0.01])

    def expand(p):
        full = full0.copy()
        full[free] = p
        return full

    try:
        r = least_squares(lambda p: boltzmann(t, *expand(p)) - f, full0[free], bounds=(lo_all[free], hi_all[free]),
                          x_scale=scale[free])
    except Exception as exc:  # pragma: no cover
        return TmResult(float("nan"), float("nan"), False, f"fit error: {exc}", amplitude=amp)
    ss_res, ss_tot = float((r.fun ** 2).sum()), float(((f - f.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    dof = max(1, len(t) - len(free))
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac) * ss_res / dof
        se = float(np.sqrt(cov[0, 0]))
    except np.linalg.LinAlgError:
        se = float("nan")
    full = expand(r.x)
    tm = float(full[0])
    reason, ok = "ok", True
    if r2 < min_r2:
        ok, reason = False, f"poor fit (R2={r2:.3f})"
    elif tm - t[0] < 3 or t[-1] - tm < 1.0:
        ok, reason = False, "Tm at edge of window"
    elif not np.isfinite(se):
        ok, reason = False, "undetermined Tm"
    return TmResult(tm, se, ok, reason, r2, float(full[1]), amp)
