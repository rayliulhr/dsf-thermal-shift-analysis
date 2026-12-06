"""Simulation of differential scanning fluorimetry (DSF / thermal shift, SYPRO Orange) melts with known Tm.

Two-state unfolding with van't Hoff enthalpy; dye fluorescence rises on unfolding, then decays at higher
temperature as unfolded protein aggregates and dye is lost (the usual post-peak quench); linear baselines;
well-to-well amplitude variation; optional failed wells. Ground truth is returned with every curve.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

R = 8.314462618e-3  # kJ / mol / K


def fraction_unfolded(T, tm, dh=300.0):
    """Two-state fraction unfolded at temperature T (deg C) given Tm (deg C) and van't Hoff dH (kJ/mol)."""
    tk, tmk = np.asarray(T, float) + 273.15, tm + 273.15
    x = np.clip(-dh / R * (1.0 / tk - 1.0 / tmk), -50, 50)
    k = np.exp(x)
    return k / (1.0 + k)


def melt_curve(T, tm, dh=300.0, f_n=0.15, f_u=1.0, slope_n=0.0006, slope_u=-0.002, quench=0.05, quench_onset=5.0):
    """Noise-free normalised fluorescence (arbitrary units)."""
    T = np.asarray(T, float)
    fu = fraction_unfolded(T, tm, dh)
    native = f_n + slope_n * (T - T[0])
    unfolded = f_u + slope_u * (T - T[0])
    decay = np.exp(-quench * np.clip(T - tm - quench_onset, 0, None))
    return native * (1 - fu) + unfolded * fu * decay


@dataclass
class Ramp:
    t_start: float = 25.0
    t_end: float = 95.0
    step: float = 0.5

    @property
    def T(self):
        return np.arange(self.t_start, self.t_end + 1e-9, self.step)


def add_noise(y, rng, sd=0.01, rel=0.0):
    """Gaussian additive (sd, in units of the unfolded plateau) plus proportional noise (rel * signal)."""
    return y + rng.normal(0, sd, len(y)) + rel * y * rng.normal(0, 1, len(y))


@dataclass
class PlateSpec:
    n_wells: int = 96
    n_neg: int = 16               # vehicle controls
    n_pos: int = 8                # positive control ligand
    pos_shift: float = 5.0        # true dTm of the positive control (deg C)
    hit_fraction: float = 0.10    # fraction of library wells that truly stabilise
    hit_shift_range: tuple = (0.5, 8.0)
    tm_ref: float = 52.0
    well_tm_sd: float = 0.30      # true well-to-well Tm scatter of the unperturbed protein (pipetting, edge effects)
    amp_cv: float = 0.10          # well-to-well amplitude variation
    noise_sd: float = 0.01
    fail_fraction: float = 0.02   # wells with no protein / no transition
    destabiliser_fraction: float = 0.03
    ramp: Ramp = field(default_factory=Ramp)


def simulate_plate(spec: PlateSpec, seed: int = 0):
    """Return (T, curves[n_wells, n_T], truth DataFrame-like dict). Order: negatives, positives, library."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    T = spec.ramp.T
    n_lib = spec.n_wells - spec.n_neg - spec.n_pos
    role = np.array(["neg"] * spec.n_neg + ["pos"] * spec.n_pos + ["lib"] * n_lib)
    shift = np.zeros(spec.n_wells)
    shift[role == "pos"] = spec.pos_shift
    lib_idx = np.where(role == "lib")[0]
    n_hit = int(round(spec.hit_fraction * n_lib))
    n_dest = int(round(spec.destabiliser_fraction * n_lib))
    perm = rng.permutation(lib_idx)
    shift[perm[:n_hit]] = rng.uniform(*spec.hit_shift_range, n_hit)
    shift[perm[n_hit:n_hit + n_dest]] = -rng.uniform(2.0, 5.0, n_dest)
    truth_tm = spec.tm_ref + shift + rng.normal(0, spec.well_tm_sd, spec.n_wells)
    failed = np.zeros(spec.n_wells, bool)
    failed[rng.choice(spec.n_wells, int(round(spec.fail_fraction * spec.n_wells)), replace=False)] = True
    curves = np.zeros((spec.n_wells, len(T)))
    for i in range(spec.n_wells):
        amp = max(0.3, rng.normal(1.0, spec.amp_cv))
        y = amp * melt_curve(T, truth_tm[i], dh=rng.normal(300, 30), quench=rng.uniform(0.03, 0.08))
        if failed[i]:
            y = amp * np.full_like(T, 0.15) + 0.0006 * (T - T[0])
        curves[i] = add_noise(y, rng, sd=spec.noise_sd)
    truth = pd.DataFrame({"well": [f"W{i + 1:03d}" for i in range(spec.n_wells)], "role": role,
                          "true_shift": shift, "true_tm": truth_tm, "failed": failed})
    truth["true_hit"] = truth.true_shift >= 1.0   # a stabilisation of at least 1 C is the reference positive
    return T, curves, truth
