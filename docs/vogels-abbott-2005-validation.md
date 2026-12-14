# Validation and scientific status

Prepared on 14 December 2026 for CNT. All notebook Markdown is in English.

See the [example guide](vogels-abbott-2005.md). The records below are preserved in
[reference_results](../notebooks/intro/utils/va2005/reference_results/); new runs
write to `notebooks/outputs/vogels_abbott_2005/`.

## Execution checks

- Notebook format validated with nbformat; 43 cells, 21 code cells after adding
  the shared repository-path setup.
- The original 20 code cells were executed in the recorded walkthrough; their
  saved outputs are preserved and contain no Python error output. The new path
  setup was checked from both the repository root and the notebook folder.
  Scientific simulations were not rerun for the folder relocation.
- Brian2 2.10.1, Python 3.12.16,
  NumPy 2.5.5; portable NumPy backend.
- Full graph: 10,000 neurons, 1,997,050 existing directed edges. Pathway sizes
  33/33/33/33/33/27; preceding-layer degree at least 3 and zero forward shortcuts.
- Optional experiment wrappers were also smoke-tested on the full graph with
  short recordings: input calibration, rate/factor scan,
  similarity scan, primary/secondary spike assay, frequency scan, and multipath
  scan. The parameter-map plot was checked as well. See
  `notebooks/intro/utils/va2005/reference_results/wrapper_smoke_report.json` for actual durations and outcomes.
- Synthetic checks covered the 5 ms refractory renewal reference, constant-rate
  NaN correlations, a known 20 ms positive lag, and plotting silent networks.
- Exported plots were visually inspected for readable labels and clipping.

Short wrapper tests establish runtime correctness, not quantitative reproduction.


## Figure 1: full-grid computation completed

Figure 1 is no longer a disabled or smoke-only protocol. All **441 points**
were simulated with N = 10,000, dt = 0.1 ms and 1,000 ms post-startup observation.
The excitatory axis covers 0–10 nS in 0.5 nS steps; the inhibitory axis covers
0–100 nS in 5 nS steps. One fixed graph and initialization seed are used.

- Right-censored/sustained points: 152.
- Transient points: 178.
- Silent points: 108.
- Detected numerical-failure points: 3.
- Core source SHA-256: `7e85eafde751bdc0c33c4eccdb306fdccd2d54e8631c87b6bd36af270e08ebe5`.
- Graph SHA-256: `96a70ac90e92eaf9c5f486d9863851e30e10872b7db122e6326bae938c7e1838`.
- Scan signature: `504ca87efdc51d8c70f020f13d67c9022ab2ea0f6b8553ab4425a8aec3a9cd63`.

The operational censor rule is a spike in the final 5 ms. Censored rates use
the full observation duration; transient rates use last-spike time plus one
time step. Per-neuron CVs require two complete intervals, with the eligible
neuron count preserved. Finite/bounded checks cover sampled state traces and
all-cell time averages; they do not exhaustively bound every substep trajectory.

At 3/50 nS, the result is **transient**, with lifetime
22.8 ms, active-period rate 1.197 Hz,
and CV undefined. At 5/60 nS, the result is
**right-censored at 1,000 ms**, rate 8.790 Hz and CV
1.279. These observations are not replaced with the paper's
desired operating-point values.

Files are preserved in [reference_results](../notebooks/intro/utils/va2005/reference_results/):
`figure1_scan.npz`, `figure1_metadata.json`, `selected_points.json`, and
`figure1_computed.png`/`.svg`. The walkthrough loads these numerical results
and always displays the map. `RECOMPUTE_FIGURE1 = True` requests a new sweep.

## Background calibration

The approximate paper readout (3 nS excitatory, 50 nS inhibitory) extinguished in
this reconstruction. The walkthrough uses an explicitly distinct working preset,
5 nS and 60 nS, after a documented startup and warm-up. It sustained activity for
the tested 3 seconds. Neither this test nor the paper guarantees indefinite activity.

| Metric | Delivered COBA walkthrough | Paper reference |
|---|---:|---:|
| Mean rate | 8.945 Hz | approximately 9 Hz |
| Mean ISI CV | 1.375 | approximately 1.2 |
| Mean voltage | -66.876 mV | approximately -70 mV |
| Rate-variance ratio to refractory Poisson, 0.1 ms bins | 5.769 | approximately 1.5 |

The CUBA preset uses weights derived from the paper's stated PSP amplitudes and
the required +11 mV equivalent tonic drive. It produced
3.174 Hz, CV 0.653, and mean voltage
-57.218 mV. Its operating point also differs from the paper.

See `notebooks/intro/utils/va2005/reference_results/background_calibration.json` and
`notebooks/intro/utils/va2005/reference_results/background_calibration_alternatives.json` for retained measurements.

## Input and propagation

The one-independent-source-per-target implementation is a reconstruction choice:
the article does not specify enough input fan-in details to recover it uniquely.
Two-rate calibration selected conductance increments 32 (COBA) and 5 (CUBA) from
the tested grids. These are imperfect compromises: at targets 50/170 Hz, COBA L1
was 73.58/157.82 Hz and CUBA L1 was 75.58/152.48 Hz. These weights are not reported
paper parameters. Full grids are in `notebooks/intro/utils/va2005/reference_results/input_calibration.json`.

For the delivered filtered-noise experiment with x=12, L6 similarity is
0.497, lag 10.0 ms, and mean rate
108.099 Hz. The paper's landmarks are approximately 0.6
similarity and 20 ms lag. Signal statistics, layer sizes and calibration differ,
so these measurements are retained rather than labelled exact reproduction.

## Logic circuits

Scores below refer to the tested stimulus sequence and declared decoding thresholds.
They are not generalization guarantees.

| Circuit | Actual cells | Passed evaluation windows |
|---|---:|---:|
| NOT | 78 | 4/4 |
| SWITCH | 130 | 5/5 |
| XOR | 221 | 4/5 |
| FLIPFLOP | 355 | 0/3 |

All circuits use existing graph edges. The reconstructed flip-flop has a larger
population than the approximately 200 cells described in the article. Its memory
retention remains unresolved. The XOR E-multiplier-11 and flip-flop input-100/300
follow-up trials did not fix all conditions; see `notebooks/intro/utils/va2005/reference_results/gate_followup.json`.

## What remains unvalidated

All eight figures have executable protocols and English explanations, but the
complete published curves have **not** been quantitatively reproduced. The
delivered walkthrough now includes the fully computed Figure 1 conductance grid.
The remaining rate/factor grids, 5,000-trial assays, full frequency and multipath
scans, and independent-seed ensemble remain unexecuted at full scale. Those
implementations were smoke-tested; their full scientific results still need checking.

Other disabled sweep/test switches in the delivered walkthrough (Figure 1 is loaded and displayed):

`RUN_INPUT_CALIBRATION, RUN_RATE_SWEEPS, RUN_PROBES, RUN_SIMILARITY_SWEEPS, RUN_FREQUENCIES, RUN_MULTIPATH, RUN_ENSEMBLE, RUN_GATE_TUNING`

Select `PROFILE = 'paper'` to request the full protocols, or enable individual
switches. Independent-seed and held-out-stimulus checks remain necessary before
making stronger scientific claims. No output was fabricated to match the paper.
