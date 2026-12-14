# STDP pathway learning in the Vogels–Abbott reconstruction

Open the [English notebook](../notebooks/intro/Balance%20Network%20Theory/STDP_Pathway_Learning_Brian2.ipynb). It includes a brief STDP recap, the complete
executed pilot and its plots. This is a new experiment inspired by Vogels and
Abbott (2005), not a plasticity result reported in that paper.

## Question and protocol

Can activity-dependent E→E weight changes reinforce a selected existing pathway
and improve transmission while preserving the irregular background?

1. Measure the untrained COBA background: persistence, population rates, per-neuron
   ISI CV, sampled synchrony and per-neuron excitatory/inhibitory currents.
2. Find six groups in the existing random graph, using the original no-forward-shortcut
   criterion. No recurrent edges are added. The selected groups contain
   33/33/33/33/33/27 neurons; a second disjoint pathway supplies a control readout.
3. Apply bounded additive, all-to-all pair STDP to all existing E→E edges. E→I,
   I→E and I→I weights remain fixed. Train through sequential external conductance
   arrivals; actual neuronal spikes retain the model's threshold and refractoriness.
4. Disable plasticity for a teacher-free washout. Transfer only the retained
   weights to independently initialized, otherwise matched frozen-weight trials.
   New Poisson input targets L1 alone. An independent calibration signal selects
   response delays; a separate held-out signal measures transmission at those delays.

Training supplies the group order, so this is learned reinforcement of a selected
route, not spontaneous discovery of a pathway. Weight growth alone does not
establish functional propagation or useful memory.

## Executed settings

| Setting | Value |
| --- | --- |
| Network | 10,000 COBA cells, 8,000 E / 2,000 I, p = 0.02, graph seed 2005 |
| Reconstructed working increments | E = 5 nS, I = 60 nS |
| Numerical integration | Euler, dt = 0.1 ms; 1 ms state samples |
| Startup / warm-up | 50 ms startup inside 300 ms warm-up |
| Baseline observation | 3,000 ms for both 5/60 nS and the approximate 3/50 nS paper readout |
| STDP | tau+ = tau− = 20 ms, eta = 0.003, depression area ratio = 1.05 |
| Weight bounds | 0–65 nS on E→E; no pruning or inhibitory plasticity |
| Teacher | 24 sequences, 250 ms period, 10 ms group gap, onset 20 ms |
| Teacher packets | Three conductance arrivals at 0/5/10 ms, ±1 ms jitter, 320 nS each |
| Learning / frozen washout | 6,020 ms / 1,000 ms |
| Calibration / held-out test / quiet check | 1,000 / 2,000 / 1,000 ms per condition |
| Frozen L1 input | Independent rectified filtered-noise rate commands, seeds 4300/4301 |
| Controls | Same graph: fixed weights, ordered STDP, shuffled order, manual 13× forward weights |

The conductances are normalized by gL = 10 nS in the implementation. All-to-all
means all spike pairs contribute, not that graph connectivity is all-to-all.
Positive pre-before-post timing potentiates, reversed timing depresses; coincident
events use the explicitly specified pre-before-post update order.

The 5/60 nS baseline sustained activity during the measured 3 s, with mean rate
**8.762 Hz** and mean ISI CV
**1.441**. Its mean cellwise current-cancellation
ratio across the 88 sampled background cells was **0.0744**.
The approximate 3/50 nS readout extinguishes in this reconstruction. These working
parameters and initialization choices remain distinct from a quantitative
reproduction of the published operating point.

## Actual pilot results

| Condition | Mean forward weight (nS) | Held-out L0→L6 correlation | Calibration delay (ms) | Regression gain | Normalized MSE | Quiet network rate (Hz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| static | 5.000 | 0.174 | 90 | 0.024 | 4.817 | 8.814 |
| ordered | 28.500 | 0.092 | 0 | 0.017 | 3.127 | 9.845 |
| shuffled | 4.527 | -0.001 | 0 | -0.000 | 4.455 | 9.970 |
| manual | 65.000 | 0.703 | 25 | 0.528 | 3.752 | 9.637 |

Ordered training produced clear forward weight growth. In this 24-sequence,
single-graph pilot, however, its held-out correlation is lower than the static
control. The experiment therefore **does not demonstrate improved functional
transmission from STDP under these settings**. The manually enhanced reference
has the largest correlation but still has gain and amplitude distortion; it is
not a perfect transmission benchmark.

All three training conditions passed sampled numerical diagnostics, preserved
non-E→E weights, and froze weights exactly during washout. All four frozen-weight
quiet checks retained activity throughout their measured final second. These
finite observations do not establish indefinite stability or generalization.

The primary correlation uses 5 ms rate bins and Gaussian smoothing with sigma
20 ms; 60 ms is trimmed at each boundary. A lag in 0–100 ms is selected on
calibration data and kept fixed for the held-out score. Test-optimized correlations
are labeled exploratory. Gain is centered regression slope; normalized MSE is
mean squared output-minus-input rate divided by input variance, without fitting
an offset or gain. Undefined scores remain missing.

E/I cancellation is computed separately for each recorded neuron as
mean(|IE + II|) / mean(|IE| + |II|), then averaged over neurons. Leak current is
reported separately. A low ratio describes current cancellation on the sampled
traces; it does not by itself establish dynamical stability. Synchrony uses
10 ms spike-count correlations among up to 128 fixed outside-path neurons,
excluding constant trains and recording the number of eligible pairs.

## Run and extend

Install the root requirements and select the course kernel. From the root:

```bash
python -m jupyterlab "notebooks/intro/Balance Network Theory/STDP_Pathway_Learning_Brian2.ipynb"
python notebooks/intro/utils/va2005/run_notebook.py --stdp
```

`RECOMPUTE = False` loads the verified, complete numerical pilot. Figures are also
embedded in the saved notebook. Set `RECOMPUTE = True` and choose a new `RUN_ID`
to recompute; configuration or source mismatches reject old caches rather than
silently reusing them. Increase repetitions by editing `LEARNING`, for example
to 200, with the longer simulated duration and computational cost made explicit.

The three support modules are in `notebooks/intro/utils/va2005/`:
`va2005_stdp.py`, `va2005_stdp_analysis.py`, and `va2005_stdp_experiment.py`.
Full arrays, graph, weights, teacher schedules, spike/state recordings, metadata
and plots are retained in
[reference_results/stdp_pathway_learning](../notebooks/intro/utils/va2005/reference_results/stdp_pathway_learning/).
New runs and notebook figure exports go to `notebooks/outputs/stdp_pathway_learning/`.
The caches are compressed array archives loaded with `allow_pickle=False`.

To check the learning rule and bookkeeping independently:

```bash
python notebooks/intro/utils/va2005/validate_stdp.py
python -m unittest discover -s tests -v
```

Eight small numerical/protocol tests check the actual Brian2 pair update,
exact freezing, E→E-only modification, existing connectivity, matched teacher
events, L1-only testing, cache invalidation, currents and calibration-lag selection.
Those tests establish implementation behavior, not a successful biological claim.

Further experiments should use multiple graph/stimulus seeds and select learning
settings on training/calibration data before evaluating a new held-out signal.
Longer training, alternative learning windows or inhibitory homeostasis are
separate hypotheses; their benefits have not been established by this pilot.

## References

- [Vogels & Abbott (2005)](https://doi.org/10.1523/JNEUROSCI.3508-05.2005): original network and manually strengthened pathways.
- [Song, Miller & Abbott (2000)](https://doi.org/10.1038/78829): competitive learning with pair STDP.
- [Brian2 STDP example](https://brian2.readthedocs.io/en/2.10.1/examples/synapses.STDP.html): event-driven trace implementation.
