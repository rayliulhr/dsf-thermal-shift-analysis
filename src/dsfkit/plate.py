"""Plate-level analysis: dTm against vehicle controls, robust z-scores, Z' factor, hit calling, dose-response."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .fit import fit_boltzmann, tm_derivative


def analyse_plate(T, curves, wells, roles, method: str = "boltzmann") -> pd.DataFrame:
    """Tm per well (method: 'boltzmann' or 'derivative'), with QC flag. roles: 'neg', 'pos' or 'lib'."""
    rows = []
    for w, role, y in zip(wells, roles, curves):
        if method == "boltzmann":
            r = fit_boltzmann(T, y)
            rows.append({"well": w, "role": role, "tm": r.tm, "se": r.se, "ok": r.ok, "reason": r.reason,
                         "r2": r.r2, "amplitude": r.amplitude})
        else:
            amp = float(y.max() - y[:10].mean())
            tm, peak = tm_derivative(T, y)
            ok = amp > 0.2
            rows.append({"well": w, "role": role, "tm": tm if ok else float("nan"), "se": float("nan"), "ok": ok,
                         "reason": "ok" if ok else "no transition", "r2": float("nan"), "amplitude": amp})
    return pd.DataFrame(rows)


def mad_sd(x) -> float:
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def add_shifts(df: pd.DataFrame) -> pd.DataFrame:
    """Add dTm (vs median of passing vehicle wells) and robust z (dTm / MAD-SD of vehicle wells)."""
    ref = df[(df.role == "neg") & df.ok]["tm"]
    out = df.copy()
    ref_tm, ref_sd = float(ref.median()), mad_sd(ref)
    out["ref_tm"], out["ref_sd"] = ref_tm, ref_sd
    out["dtm"] = out.tm - ref_tm
    out["z"] = out.dtm / max(ref_sd, 1e-6)
    return out


def z_prime(pos, neg) -> float:
    """Z' = 1 - 3 (sd_pos + sd_neg) / |mean_pos - mean_neg| (Zhang, Chung, Oldenburg 1999) on dTm of the controls."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return float(1 - 3 * (pos.std(ddof=1) + neg.std(ddof=1)) / abs(pos.mean() - neg.mean()))


def call_hits(df: pd.DataFrame, z_cut: float = 3.0, min_shift: float = 1.0) -> pd.DataFrame:
    """Stabilisers: passing fit, z >= z_cut and dTm >= min_shift. Destabilisers: z <= -z_cut and dTm <= -min_shift."""
    out = df.copy()
    lib = (out.role == "lib") & out.ok
    out["call"] = "none"
    out.loc[lib & (out.z >= z_cut) & (out.dtm >= min_shift), "call"] = "stabiliser"
    out.loc[lib & (out.z <= -z_cut) & (out.dtm <= -min_shift), "call"] = "destabiliser"
    out.loc[(out.role == "lib") & ~out.ok, "call"] = "fit failed"
    return out


def hyperbolic(c, dmax, ec50):
    return dmax * c / (c + ec50)


def dose_response(conc, dtm, weights=None):
    """Apparent EC50 and dTm_max from ligand titration: dTm = dTm_max * C / (C + EC50).

    An empirical descriptor of stabilisation. It is NOT a K_d: the relation between dTm and K_d depends on the
    unfolding enthalpy, the ligand affinity for the unfolded state and the free ligand at Tm.
    """
    conc, dtm = np.asarray(conc, float), np.asarray(dtm, float)
    ok = np.isfinite(dtm)
    p0 = [max(dtm[ok].max(), 0.1), np.median(conc[ok])]
    popt, pcov = curve_fit(hyperbolic, conc[ok], dtm[ok], p0=p0, bounds=([0, 1e-12], [np.inf, np.inf]),
                           sigma=None if weights is None else np.asarray(weights)[ok], maxfev=20000)
    return {"dtm_max": float(popt[0]), "ec50": float(popt[1]), "se": np.sqrt(np.diag(pcov)).tolist()}
