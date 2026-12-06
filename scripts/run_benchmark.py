"""Monte Carlo benchmark of Tm estimation and plate-level hit calling on simulated DSF data with known truth.

Usage: python scripts/run_benchmark.py [--curves 200] [--plates 24] [--plot-only]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dsfkit import fit, plate, simulate  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
NOISE = [0.005, 0.01, 0.02, 0.03]    # additive noise SD relative to the unfolded plateau (SNR 200, 100, 50, 33)
GROSS = 3.0                          # |Tm error| above this (deg C) counts as a wrong answer


def tm_task(args):
    noise, seed, n = args
    rng = np.random.default_rng(seed)
    T = simulate.Ramp().T
    rows = []
    for k in range(n):
        tm = rng.uniform(40, 65)
        y = simulate.add_noise(simulate.melt_curve(T, tm, dh=rng.normal(300, 30), quench=rng.uniform(0.03, 0.08)),
                               rng, sd=noise)
        b = fit.fit_boltzmann(T, y)
        d, _ = fit.tm_derivative(T, y)
        rows.append({"noise": noise, "true_tm": tm, "boltz_tm": b.tm if b.ok else np.nan, "boltz_ok": b.ok,
                     "boltz_se": b.se, "deriv_tm": d})
    return pd.DataFrame(rows)


def plate_task(args):
    noise, seed = args
    spec = simulate.PlateSpec(noise_sd=noise)
    T, curves, truth = simulate.simulate_plate(spec, seed=seed)
    df = plate.call_hits(plate.add_shifts(plate.analyse_plate(T, curves, truth.well, truth.role)))
    m = truth.merge(df[["well", "tm", "ok", "dtm", "z", "call"]], on="well")
    m["noise"], m["plate"] = noise, seed
    zp = plate.z_prime(m[m.role == "pos"].dtm, m[m.role == "neg"].dtm)
    m["z_prime"] = zp
    return m


def run(n_curves, n_plates):
    RES.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as ex:
        tm_df = pd.concat(ex.map(tm_task, [(nz, 1000 + i * 7 + j, n_curves // 4)
                                           for i, nz in enumerate(NOISE) for j in range(4)]), ignore_index=True)
        pl_df = pd.concat(ex.map(plate_task, [(nz, 10_000 + 100 * i + p) for i, nz in enumerate(NOISE)
                                              for p in range(n_plates)]), ignore_index=True)
    tm_df.to_csv(RES / "tm_replicates.csv", index=False)
    pl_df.to_csv(RES / "plate_wells.csv", index=False)


def summarise():
    tm = pd.read_csv(RES / "tm_replicates.csv")
    tm["boltz_err"] = tm.boltz_tm - tm.true_tm
    tm["deriv_err"] = tm.deriv_tm - tm.true_tm
    s = tm.groupby("noise").apply(lambda g: pd.Series({
        "n_curves": len(g),
        "boltz_qc_fail_rate": 1 - g.boltz_ok.mean(),
        "boltz_bias": g.boltz_err.mean(), "boltz_sd": g.boltz_err.std(),
        "deriv_bias": g.deriv_err.median(), "deriv_sd_robust": 1.4826 * (g.deriv_err - g.deriv_err.median()).abs().median(),
        "deriv_gross_error_rate": (g.deriv_err.abs() > GROSS).mean(),
        "boltz_gross_error_rate_among_passed": (g.boltz_err.abs() > GROSS).sum() / max(1, g.boltz_ok.sum())}), include_groups=False)
    s.round(3).to_csv(RES / "tm_accuracy_summary.csv")

    pl = pd.read_csv(RES / "plate_wells.csv")
    lib = pl[pl.role == "lib"].copy()
    lib["is_stab"] = lib.call == "stabiliser"
    lib["bin"] = pd.cut(lib.true_shift, [0.99, 2.0, 3.0, 4.0, 10.0], labels=["1-2", "2-3", "3-4", ">4"])
    sens = lib[lib.true_hit].groupby("noise").agg(sensitivity=("is_stab", "mean"), n_true_hits=("is_stab", "size"))
    by_bin = lib[lib.true_hit].groupby(["noise", "bin"], observed=True).is_stab.mean().unstack().round(3)
    by_bin.to_csv(RES / "hit_sensitivity_by_shift.csv")
    unshifted = lib[(lib.true_shift == 0)]
    fp = unshifted.groupby("noise").agg(false_positive_rate=("is_stab", "mean"), n_null=("is_stab", "size"))
    fail = lib.groupby("noise").apply(lambda g: pd.Series({"fit_failed_rate": (g.call == "fit failed").mean()}), include_groups=False)
    zp = pl.drop_duplicates(["noise", "plate"]).groupby("noise").z_prime.agg(["median", "min"]).rename(
        columns={"median": "z_prime_median", "min": "z_prime_min"})
    plates = pd.concat([sens, fp, fail, zp], axis=1).round(3)
    plates.to_csv(RES / "plate_screen_summary.csv")
    print(s.round(3).to_string()); print(plates.to_string()); print(by_bin.to_string())
    return tm, pl


def figures(tm, pl):
    FIG.mkdir(exist_ok=True)
    # 1. example curves and fits
    T = simulate.Ramp().T
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, (tm_true, nz, title) in zip(axs, [(52, 0.01, "Tm 52, SNR 100"), (46, 0.02, "Tm 46, SNR 50"), (58, 0.03, "Tm 58, SNR 33")]):
        y = simulate.add_noise(simulate.melt_curve(T, tm_true, quench=0.06), rng, sd=nz)
        b = fit.fit_boltzmann(T, y); d, _ = fit.tm_derivative(T, y)
        sl = fit.fit_window(T, y)
        ax.plot(T, y, ".", ms=3, color="0.6")
        ax.plot(T[sl], fit.boltzmann(T[sl], b.tm, b.slope, *_baselines(T, y, sl, b)), color="tab:blue", label=f"Boltzmann {b.tm:.1f}")
        ax.axvline(tm_true, color="k", ls=":", label=f"truth {tm_true}")
        ax.axvline(d, color="tab:red", lw=0.8, label=f"dF/dT max {d:.1f}")
        ax.set_title(title, fontsize=9); ax.set_xlabel("temperature (C)"); ax.legend(fontsize=7)
    axs[0].set_ylabel("fluorescence (a.u.)")
    fig.tight_layout(); fig.savefig(FIG / "01_example_fits.png", dpi=150); plt.close(fig)

    # 2. Tm accuracy vs noise
    s = pd.read_csv(RES / "tm_accuracy_summary.csv", index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
    axs[0].plot(s.index, s.boltz_sd, "o-", label="Boltzmann fit (SD of passed fits)")
    axs[0].plot(s.index, s.deriv_sd_robust, "s-", label="dF/dT maximum (robust SD)")
    axs[0].set_xlabel("noise SD (fraction of plateau)"); axs[0].set_ylabel("Tm error SD (C)"); axs[0].legend(fontsize=7)
    axs[1].plot(s.index, 100 * s.boltz_qc_fail_rate, "o-", label="Boltzmann: rejected by QC")
    axs[1].plot(s.index, 100 * s.deriv_gross_error_rate, "s-", label="dF/dT: |error| > 3 C (no QC)")
    axs[1].set_xlabel("noise SD (fraction of plateau)"); axs[1].set_ylabel("% of curves"); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "02_tm_accuracy_vs_noise.png", dpi=150); plt.close(fig)

    # 3. hit sensitivity by true shift
    lib = pl[(pl.role == "lib") & pl.true_hit].copy()
    lib["stab"] = lib.call == "stabiliser"
    lib["shift_bin"] = pd.cut(lib.true_shift, np.arange(1, 8.5, 1.0), include_lowest=True)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for nz, g in lib.groupby("noise"):
        r = g.groupby("shift_bin", observed=True).stab.mean()
        ax.plot([iv.mid for iv in r.index], r.values, "o-", label=f"noise SD {nz}")
    ax.set_xlabel("true dTm (C)"); ax.set_ylabel("fraction called stabiliser"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "03_hit_sensitivity.png", dpi=150); plt.close(fig)

    # 4. example plate
    p0 = pl[(pl.noise == 0.01) & (pl.plate == pl[pl.noise == 0.01].plate.min())].reset_index(drop=True)
    grid = p0.dtm.to_numpy().reshape(8, 12)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    im = ax.imshow(grid, cmap="RdBu_r", vmin=-8, vmax=8)
    for i in range(8):
        for j in range(12):
            c = p0.call[i * 12 + j]
            ax.text(j, i, {"stabiliser": "S", "destabiliser": "D", "fit failed": "x", "none": ""}[c], ha="center", va="center", fontsize=7)
    ax.set_xticks(range(12), range(1, 13)); ax.set_yticks(range(8), list("ABCDEFGH"))
    fig.colorbar(im, label="dTm vs vehicle (C)"); ax.set_title("Simulated 96-well plate: S stabiliser, D destabiliser, x failed fit\n(wells 1-16 vehicle, 17-24 positive control)", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "04_plate_example.png", dpi=150); plt.close(fig)


def _baselines(T, y, sl, b):
    """Re-derive baseline parameters for plotting the fitted curve."""
    from scipy.optimize import least_squares
    t, f = T[sl], y[sl]
    r = least_squares(lambda p: fit.boltzmann(t, b.tm, b.slope, p[0], 0.0, p[1], 0.0) - f, [f[:10].mean(), f.max()])
    return r.x[0], 0.0, r.x[1], 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", type=int, default=1000)
    ap.add_argument("--plates", type=int, default=40)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if not a.plot_only:
        run(a.curves, a.plates)
    tm_df, pl_df = summarise()
    figures(tm_df, pl_df)
