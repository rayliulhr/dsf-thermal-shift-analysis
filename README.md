# dsfkit: thermal shift (DSF) analysis for protein stability and ligand screening, benchmarked on simulated melts with known Tm

Differential scanning fluorimetry (DSF, thermal shift assay, SYPRO Orange) measures protein stability and ligand-induced stabilisation in a qPCR instrument. The raw output is hundreds of melt curves per plate; the decisions that matter (Tm, dTm, which compounds or buffers stabilise) depend on how the curves are fitted and how hits are called. `dsfkit` is a small tested Python library for that workflow:

1. **Simulate** realistic melts with known Tm (two-state unfolding, sloping baselines, post-peak dye quench, well-to-well amplitude and Tm scatter, failed wells).
2. **Fit Tm** with a Boltzmann sigmoid (standard errors, R-squared and edge/no-transition QC flags) or the first-derivative maximum.
3. **Analyse a plate**: dTm against vehicle wells, robust z-scores (MAD), Z' factor from controls, stabiliser/destabiliser calls, dose-response of dTm.
4. **Benchmark** the estimators and the hit-calling rule against ground truth.

![Example fits](figures/01_example_fits.png)

## Question

How accurate are Boltzmann and derivative Tm estimates as noise increases, when does QC need to reject curves, and what dTm can a plate screen reliably call?

## Data

Simulated, deliberately: only with a known truth can Tm bias, hit sensitivity and false-positive rate be measured. No laboratory data are included.

| Setting | Value |
|---|---|
| Ramp | 25-95 C, 0.5 C steps (141 points) |
| Model | two-state unfolding with van't Hoff enthalpy 300 +/- 30 kJ/mol; native and unfolded baselines with slopes; post-peak quench rate 0.03-0.08 /C |
| Noise | additive Gaussian, SD 0.005, 0.01, 0.02, 0.03 of the unfolded plateau (SNR 200, 100, 50, 33) |
| Tm benchmark | 1,000 curves per noise level, true Tm uniform in 40-65 C |
| Plate | 96 wells: 16 vehicle, 8 positive control (dTm +5 C), 72 library (10% truly stabilise, 0.5-8 C; 3% destabilise; 2% of wells fail); true well-to-well Tm SD 0.3 C; amplitude CV 10% |
| Plate benchmark | 40 simulated plates per noise level |

## Methods

- **Boltzmann fit** (`fit.py`): sigmoid with flat native and unfolded baselines, fitted from the start of the ramp to the fluorescence peak (the decay after the peak is aggregation and dye loss, not part of the transition). Bounded trust-region least squares, standard error from the Jacobian, QC flags for R-squared < 0.98, amplitude < 0.2, Tm within 3 C of the window start or 1 C of its end. A 6-parameter form with sloping baselines is available (`sloped_baselines=True`) but was less stable here because only a few points lie on the unfolded side before the peak.
- **Derivative Tm** (`fit.py`): Savitzky-Golay dF/dT over a 6 C window, maximum located by a local parabola.
- **Plate analysis** (`plate.py`): dTm = Tm - median Tm of passing vehicle wells; robust z = dTm / (1.4826 x MAD of vehicle Tm); Z' = 1 - 3(SD_pos + SD_neg)/|mean_pos - mean_neg| (Zhang et al. 1999). A stabiliser needs a passing fit, z >= 3 and dTm >= 1 C.
- **Dose-response**: dTm = dTm_max x C / (C + EC50). This is an empirical descriptor of stabilisation, not a K_d: the dTm-K_d relation depends on unfolding enthalpy, ligand binding to the unfolded state and free ligand at Tm.

## Results

![Accuracy vs noise](figures/02_tm_accuracy_vs_noise.png)

**Tm estimation** (1,000 curves per row; [results/tm_accuracy_summary.csv](results/tm_accuracy_summary.csv))

| Noise SD | Boltzmann SD (C) | Boltzmann QC-rejected | Derivative robust SD (C) | Derivative error > 3 C |
|---:|---:|---:|---:|---:|
| 0.005 | 0.14 | 0% | 0.31 | 0% |
| 0.01 | 0.23 | 0% | 0.62 | 0.1% |
| 0.02 | 0.42 | 0% | 1.00 | 1.1% |
| 0.03 | 0.53 | 40% | 1.36 | 4.8% |

**Plate screening** ([results/plate_screen_summary.csv](results/plate_screen_summary.csv); true stabilisers are wells with a true shift of at least 1 C)

| Noise SD | Z' (median; worst plate) | Sensitivity | False-positive rate (unshifted wells) | Failed fits |
|---:|---:|---:|---:|---:|
| 0.005 | 0.62; 0.47 | 0.95 | 0.1% | 2.1% |
| 0.01 | 0.56; 0.42 | 0.95 | 0.4% | 1.9% |
| 0.02 | 0.39; 0.11 | 0.86 | 1.5% | 2.1% |
| 0.03 | 0.21; -0.36 | 0.38 | 1.2% | 41% |

Sensitivity by true shift ([results/hit_sensitivity_by_shift.csv](results/hit_sensitivity_by_shift.csv)): at noise 0.01, shifts of 1-2 C are called 83% of the time, 2-3 C 97% and 3 C or more 97%; the ceiling below 100% is the 2% of wells that fail outright.

![Hit sensitivity](figures/03_hit_sensitivity.png)
![Plate](figures/04_plate_example.png)

**Findings**

1. **The Boltzmann fit is 2-3 times more precise than the derivative maximum at every noise level**, because it uses the whole transition rather than the position of one noisy peak.
2. **Its main protection is QC, not accuracy.** At SNR 33 the R-squared gate rejects 40% of curves, and among the curves that pass, none has an error above 3 C; the derivative estimate has no such gate and gives gross errors for 4.8% of curves.
3. **Absolute Tm carries a small method bias (-0.2 to -0.3 C for both estimators) that cancels in dTm.** Compare dTm values between wells analysed the same way; do not compare absolute Tm across methods or instruments at the 0.3 C level.
4. **Plate quality is set by vehicle-well scatter and noise.** The median Z' drops from 0.62 to 0.39 as SNR falls from 200 to 50; below SNR 50 the plate stops being screenable (worst-plate Z' < 0).
5. **A shift of 1-2 C is at the edge of detectability** with 0.3 C true scatter and 16 vehicle wells; 3 C or more is reliable up to SNR 50. Hit lists should be confirmed in dose-response (`plate.dose_response`).

**Limitations.** Simulation uses an idealised two-state model; real melts add multi-domain transitions, initial fluorescence from partly unfolded protein, ligand fluorescence and aggregation at low temperature, none of which are simulated here. QC thresholds were set for this simulated noise and would need tuning on a real instrument. The tool has not been validated on experimental data.

## Repository layout

```
src/dsfkit/simulate.py   two-state melt model, noise, plate simulator with ground truth
src/dsfkit/fit.py        Boltzmann and derivative Tm, QC flags
src/dsfkit/plate.py      dTm, robust z, Z', hit calls, dose-response
scripts/run_benchmark.py Monte Carlo benchmark -> results/, figures/   (about 10 s)
notebooks/DSF_walkthrough.ipynb   executed walkthrough
tests/test_dsfkit.py     17 tests
```

## Reproduce

```bash
git clone https://github.com/rayliulhr/dsf-thermal-shift-analysis && cd dsf-thermal-shift-analysis
pip install -r requirements.txt        # or: conda env create -f environment.yml
pytest -q
python scripts/run_benchmark.py        # --curves 1000 --plates 40 by default
jupyter nbconvert --to notebook --execute --inplace notebooks/DSF_walkthrough.ipynb
```

## References

- Niesen FH, Berglund H, Vedadi M. The use of differential scanning fluorimetry to detect ligand interactions that promote protein stability. *Nat Protoc* 2007;2:2212-2221.
- Zhang JH, Chung TDY, Oldenburg KR. A simple statistical parameter for use in evaluation and validation of high throughput screening assays. *J Biomol Screen* 1999;4:67-73.
- Huynh K, Partch CL. Analysis of protein stability and ligand interactions by thermal shift assay. *Curr Protoc Protein Sci* 2015;79:28.9.1-28.9.14.
- Savitzky A, Golay MJE. *Anal Chem* 1964;36:1627-1639.

License: MIT. Author: Hongrui Liu ([LinkedIn](https://www.linkedin.com/in/hiddenstoriesatthebench/))
