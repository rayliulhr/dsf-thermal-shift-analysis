import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dsfkit import fit, plate, simulate  # noqa: E402

T = simulate.Ramp().T


def test_fraction_unfolded_is_half_at_tm_and_monotonic():
    assert simulate.fraction_unfolded(52.0, 52.0) == pytest.approx(0.5)
    f = simulate.fraction_unfolded(T, 52.0)
    assert np.all(np.diff(f) >= 0) and f[0] < 1e-3 and f[-1] > 0.999


def test_melt_curve_shape_rises_then_quenches():
    y = simulate.melt_curve(T, 50.0)
    peak = T[np.argmax(y)]
    assert 50.0 < peak < 70.0 and y[0] < 0.3 and y[-1] < y.max() * 0.5


def test_ramp_grid():
    r = simulate.Ramp(25, 95, 1.0)
    assert len(r.T) == 71 and r.T[0] == 25 and r.T[-1] == 95


def test_boltzmann_limits():
    assert fit.boltzmann(np.array([0.0]), 50, 2, 1, 0, 5, 0)[0] == pytest.approx(1.0, abs=1e-6)
    assert fit.boltzmann(np.array([100.0]), 50, 2, 1, 0, 5, 0)[0] == pytest.approx(5.0, abs=1e-6)
    assert fit.boltzmann(np.array([50.0]), 50, 2, 1, 0, 5, 0)[0] == pytest.approx(3.0)


def test_noise_free_tm_close_to_truth_for_both_methods():
    for tm in (42.0, 52.0, 63.0):
        y = simulate.melt_curve(T, tm)
        r = fit.fit_boltzmann(T, y)
        d, _ = fit.tm_derivative(T, y)
        assert r.ok and abs(r.tm - tm) < 0.5
        assert abs(d - tm) < 0.5


def test_fit_window_stops_at_fluorescence_peak():
    y = simulate.melt_curve(T, 50.0)
    sl = fit.fit_window(T, y)
    assert abs(T[sl][-1] - T[np.argmax(y)]) <= 1.0


def test_noisy_fit_is_accurate_and_se_is_calibrated():
    rng = np.random.default_rng(0)
    errs, ses = [], []
    for _ in range(150):
        tm = rng.uniform(42, 62)
        y = simulate.add_noise(simulate.melt_curve(T, tm), rng, sd=0.01)
        r = fit.fit_boltzmann(T, y)
        assert r.ok
        errs.append(r.tm - tm); ses.append(r.se)
    errs = np.array(errs)
    assert abs(np.median(errs)) < 0.4                       # small systematic offset allowed (model mismatch)
    assert np.std(errs) < 0.35
    assert 0.5 < np.median(ses) / np.std(errs) < 2.0         # reported SE is the right order of magnitude


def test_flat_trace_is_rejected():
    rng = np.random.default_rng(1)
    y = 0.15 + 0.0006 * (T - T[0]) + rng.normal(0, 0.01, len(T))
    r = fit.fit_boltzmann(T, y)
    assert not r.ok and r.reason == "no transition"


def test_very_noisy_trace_is_flagged_not_wrong():
    rng = np.random.default_rng(2)
    y = simulate.add_noise(simulate.melt_curve(T, 55.0), rng, sd=0.15)
    r = fit.fit_boltzmann(T, y)
    assert (not r.ok) or abs(r.tm - 55.0) < 3.0


def test_ligand_shift_is_measured():
    rng = np.random.default_rng(4)
    ref = [fit.fit_boltzmann(T, simulate.add_noise(simulate.melt_curve(T, 50.0), rng, sd=0.01)).tm for _ in range(20)]
    lig = [fit.fit_boltzmann(T, simulate.add_noise(simulate.melt_curve(T, 55.0), rng, sd=0.01)).tm for _ in range(20)]
    assert np.mean(lig) - np.mean(ref) == pytest.approx(5.0, abs=0.3)


def test_simulate_plate_layout_and_truth():
    spec = simulate.PlateSpec()
    T_, curves, truth = simulate.simulate_plate(spec, seed=0)
    assert curves.shape == (96, len(T_))
    assert (truth.role == "neg").sum() == 16 and (truth.role == "pos").sum() == 8
    assert truth[truth.role == "pos"].true_shift.eq(5.0).all()
    assert truth.failed.sum() == 2
    assert truth[truth.role == "lib"].true_hit.sum() == round(0.10 * 72)


def test_mad_sd_matches_normal_sd_and_resists_outliers():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 5000)
    assert plate.mad_sd(x) == pytest.approx(2.0, rel=0.05)
    assert plate.mad_sd(np.r_[x, [1e6] * 20]) == pytest.approx(2.0, rel=0.06)


def test_z_prime_known_value():
    pos = np.array([4.9, 5.0, 5.1, 5.0]); neg = np.array([-0.1, 0.0, 0.1, 0.0])
    expected = 1 - 3 * (pos.std(ddof=1) + neg.std(ddof=1)) / 5.0
    assert plate.z_prime(pos, neg) == pytest.approx(expected)
    assert plate.z_prime(pos, neg) > 0.9


def test_plate_screen_recovers_true_hits_without_false_positives():
    T_, curves, truth = simulate.simulate_plate(simulate.PlateSpec(noise_sd=0.01), seed=5)
    df = plate.call_hits(plate.add_shifts(plate.analyse_plate(T_, curves, truth.well, truth.role)))
    m = truth.merge(df[["well", "call", "dtm"]], on="well")
    lib = m[m.role == "lib"]
    strong = lib[(lib.true_shift >= 2.5) & ~lib.failed]
    assert (strong.call == "stabiliser").mean() > 0.9
    assert ((lib.true_shift == 0) & (lib.call == "stabiliser")).sum() <= 1
    assert (lib[lib.failed].call == "fit failed").all()
    assert np.corrcoef(m.dtm.fillna(0)[~m.failed], m.true_shift[~m.failed])[0, 1] > 0.98


def test_derivative_and_boltzmann_plate_methods_agree():
    T_, curves, truth = simulate.simulate_plate(simulate.PlateSpec(noise_sd=0.005), seed=6)
    a = plate.analyse_plate(T_, curves, truth.well, truth.role, "boltzmann")
    b = plate.analyse_plate(T_, curves, truth.well, truth.role, "derivative")
    both = a.ok & b.ok
    assert both.sum() > 85
    assert np.nanmedian(np.abs(a.tm[both] - b.tm[both])) < 0.8


def test_dose_response_recovers_ec50():
    conc = 100e-6 / 2.0 ** np.arange(11)
    rng = np.random.default_rng(0)
    d = plate.hyperbolic(conc, 8.0, 20e-6) + rng.normal(0, 0.15, len(conc))
    r = plate.dose_response(conc, d)
    assert r["dtm_max"] == pytest.approx(8.0, rel=0.15)
    assert r["ec50"] == pytest.approx(20e-6, rel=0.3)


def test_benchmark_summary_files_are_consistent():
    tm = pd.read_csv(ROOT / "results" / "tm_accuracy_summary.csv", index_col=0)
    assert tm.boltz_sd.is_monotonic_increasing and tm.boltz_sd.iloc[0] < 0.2
    assert (tm.boltz_sd < tm.deriv_sd_robust).all()
