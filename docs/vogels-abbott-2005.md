# Vogels & Abbott (2005): a Brian2 reconstruction

Open the [notebook](../notebooks/intro/Balance%20Network%20Theory/CNT_Vogels_Abbott_2005_Brian2.ipynb) for an
English, figure-by-figure reconstruction of *Signal Propagation and Logic Gating
in Networks of Integrate-and-Fire Neurons*
([article DOI](https://doi.org/10.1523/JNEUROSCI.3508-05.2005)).

The example implements the 10,000-neuron, 4:1 excitatory/inhibitory random network
with 2% connection probability and a 0.1 ms integration step. All propagation
pathways and logic motifs are selected from existing connections. It is an
executable teaching reconstruction, with documented implementation choices and
calibration, rather than a claim that every published curve has been reproduced.

## Run the notebook

Install the repository's root [requirements](../requirements.txt) following the
[course quick start](quickstart.md), then start JupyterLab from the repository root:

```bash
python -m jupyterlab "notebooks/intro/Balance Network Theory/CNT_Vogels_Abbott_2005_Brian2.ipynb"
```

On Windows, with the root virtual environment already installed:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab "notebooks/intro/Balance Network Theory/CNT_Vogels_Abbott_2005_Brian2.ipynb"
```

Select the course Python kernel and run cells from the top. The notebook resolves
its module directory from the repository root or from its
`notebooks/intro/Balance Network Theory` folder, so no
absolute machine-specific import path is required. The NumPy backend does not
require a C++ compiler. The original preparation used Python 3.12 and Brian2 2.10.1;
the tested versions are recorded in the saved validation data.

For unattended execution with the selected environment:

```bash
python notebooks/intro/utils/va2005/run_notebook.py
```

This command saves real outputs back into the notebook; `--timeout` sets the
maximum seconds per code cell. It uses the profile and switches saved in the notebook.

## Files and outputs

| Location | Purpose |
| --- | --- |
| [Notebook](../notebooks/intro/Balance%20Network%20Theory/CNT_Vogels_Abbott_2005_Brian2.ipynb) | Equations, English explanations, protocols, and saved plots |
| [Figure 1 sweep](../notebooks/intro/utils/va2005/va2005_fig1.py) | Completed grid loading, resumable parallel recomputation, and three-panel plotting |
| [Core](../notebooks/intro/utils/va2005/va2005_core.py) | Brian2 neurons/synapses, graph generation, pathway auditing, and metrics |
| [Analysis](../notebooks/intro/utils/va2005/va2005_analysis.py) | Background diagnostics and pathway figures |
| [Experiments](../notebooks/intro/utils/va2005/va2005_experiments.py) | Sweeps, stimulation assays, cache, and exports |
| [Logic circuits](../notebooks/intro/utils/va2005/va2005_logic.py) | Existing-edge motif selection and measured Boolean/memory scores |
| [Reference results](../notebooks/intro/utils/va2005/reference_results/) | Preparation measurements, calibration grids, and validation records |
| `notebooks/outputs/vogels_abbott_2005/` | Generated figures, JSON/NPZ results, cache, and execution runtime files |

The output directory is already covered by the repository's `notebooks/outputs/`
ignore rule. Saved notebook plots remain visible without rerunning simulations.
The legacy `notebooks/intro/utils/VA/VAbenchmarks.py` example remains available separately.

## Figure-by-figure coverage

| Paper figure | Notebook experiment |
| --- | --- |
| 1 | **Computed:** all 441 conductance pairs; lifetime, rate, and ISI CV |
| 2 | COBA activity, refractory-Poisson comparison, currents, voltage, and distributions |
| 3 | CUBA versus COBA backgrounds |
| 4 | Unchanged, depolarized, gain-modulated, and selectively strengthened pathways |
| 5 | Rate/factor sweeps, optimal enhancement, and primary-spike probability |
| 6 | Synfire propagation, secondary spikes, packet broadening, and onset/offset delays |
| 7 | Filtered-noise signals, similarity, frequency response, and multiple pathways |
| 8 | NOT, switch, XOR, and flip-flop candidate circuits with measured scoring |

`PROFILE = 'walkthrough'` displays the computed Figure 1 map and runs the central
protocols at the original network size. `RECOMPUTE_FIGURE1 = False` loads the
saved arrays; setting it to `True` reruns all 441 pairs. `PROFILE = 'paper'`
requests the remaining parameter grids and 5,000-trial assays, which can take
hours. Individual `RUN_*` flags, independent-seed tests and gate tuning remain
separate. A skipped protocol does not count as a successful replication.


## Completed Figure 1 calculation

The full 21 × 21 grid was actually simulated: excitatory increments 0–10 nS
in 0.5 nS steps and inhibitory increments 0–100 nS in 5 nS steps, including
both zero axes. Each of the 441 pairs uses the same 10,000-neuron graph and
initialization seed, Euler dt = 0.1 ms, 50 ms startup, and 1,000 ms observation
without external signal input or pathway enhancement. Conductance increments
in nS are divided by gL = 10 nS in the normalized model.

The computed map contains **152 right-censored**, **178 transient**,
**108 silent**, and **3 detected numerical-failure** points.
Rate uses the exact 1,000 ms denominator for right-censored activity and the
measured active duration otherwise. CV is averaged across neurons with at least
two complete ISIs; eligibility counts are saved. The final-5-ms censor rule,
initial conditions, startup, grid resolution, and display colors are declared
reconstruction choices, not fully specified parameters recovered from the paper.
Zero explicit synaptic delay and excluded autapses are also reconstruction choices
because the paper does not specify these details.

| Point (E / I) | Observed state | Lifetime (ms) | Rate while active (Hz) | Mean CV | Eligible neurons |
| --- | --- | ---: | ---: | ---: | ---: |
| Paper readout: 3 / 50 nS | transient | 22.8 | 1.197 | undefined | 0.0 |
| Working preset: 5 / 60 nS | right-censored at 1,000 ms | 1000.0 | 8.790 | 1.279 | 7145.0 |

The notebook displays [all three panels](../notebooks/intro/utils/va2005/reference_results/figure1_computed.png)
from the [computed arrays](../notebooks/intro/utils/va2005/reference_results/figure1_scan.npz).
[Metadata](../notebooks/intro/utils/va2005/reference_results/figure1_metadata.json) preserve graph/core hashes,
versions, seeds and the full axes. The original operating-point discrepancy is
retained: completing this scan does not make the reconstruction quantitatively
identical to the published figure.

## Current scientific status

The approximate conductance readout from Fig.1 did not sustain activity in this
implementation. The walkthrough therefore labels a calibrated COBA preset
(5/60 nS) separately from the approximate paper preset (3/50 nS). Input weights
are also imperfect two-rate calibration compromises, not reported paper values.

The executed walkthrough has no Python error outputs. It provides rate propagation
and functioning NOT and switch examples for the tested stimulus sequence. XOR
passes four of five tested epochs; the flip-flop fails the retention tests.
Background statistics, signal fidelity, and circuit sizes still differ from the
paper. Read the [detailed validation](vogels-abbott-2005-validation.md) before
interpreting these outputs as a quantitative replication. Longer recordings,
held-out stimuli, independent seeds, and further circuit calibration remain necessary.
