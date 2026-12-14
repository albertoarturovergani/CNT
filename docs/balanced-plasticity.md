# Balanced networks with synaptic dynamics

The CNT dashboard contains two new teaching experiments under **Spiking → Network**:

- **Vogels–Abbott · short-term dynamics** (`?section=spiking&lesson=balance-stp`).
- **Vogels–Abbott · long-term STDP** (`?section=spiking&lesson=balance-stdp`).

Both run the Brian2 engine in
[`balanced_plasticity.py`](../dashboard/cnt_dashboard/balanced_plasticity.py).
Start the dashboard with `python launch.py` from `dashboard/`. The workflow is local execution:
the browser controls the Python process running on your own computer. See the
[dashboard setup instructions](../dashboard/README.md).

## Common network and input

These are educational extensions of the conductance-based CNT Vogels–Abbott
benchmark. They share its LIF membrane parameters and an E:I ratio of 4:1.
The default 400-cell graph, independent Poisson background and synaptic rules are
explicit adaptations; the experiments do not reproduce a published plasticity
result from Vogels and Abbott (2005). The original 4000-cell benchmark remains a
separate dashboard lesson.

Recurrent edges are independent Bernoulli draws without autapses. Seeded streams
control graph generation, initial voltages and background events. A single
independent Poisson source drives each neuron. The form provides three input modes:

| Mode | Interpretation |
| --- | --- |
| Stationary unstructured background | Input continues throughout the run. Network activity occurs without a task-specific stimulus, while ongoing external drive is present. |
| Initial kick, then no input | Input ends at the selected kick time. Examine whether recurrent activity persists or decays afterward. |
| No external input | Only the specified initial conditions and recurrence can produce activity. Silence is a valid result. |

Changing neuron count or connection probability changes in-degree. The word
“balanced” identifies the benchmark family; excitation/inhibition balance and
stationarity must be assessed from the resulting activity.

## Short-term dynamics

The Tsodyks–Markram-style rule acts on recurrent excitatory E→E and E→I synapses.
Inhibitory synapses remain static. Available resource `x` recovers toward 1 with
time constant `tau_rec`. Utilization `u` decays toward 0 with `tau_facil` and increases
by `U(1-u)` at a presynaptic arrival. The arrival releases `r = u_after × x_before`;
conductance increases by `w × r`, and resources decrease by `r`.

Setting `tau_facil=0` disables facilitation and keeps `u=U`. Structural weight `w`
stays fixed. With facilitation enabled the resting state is `x=1` and `u=0`; with
facilitation disabled it is `x=1` and `u=U`. Both give a first release of `U × w`.
There is no implicit normalization by `U`.

The dashboard distinguishes resource recovery, utilization, predicted next-arrival
conductance and the most recent actual release. Event-driven state is analytically
reconstructed at each recording checkpoint, so recovery between events is visible.
The next-arrival curve includes the hypothetical utilization increase for a new
arrival; it does not inject an extra spike. The most recent release is held until
the next arrival and is zero before the first event.

## Long-term pair STDP

The additive all-to-all spike-pair rule changes E→E weights. E→I and inhibitory
weights remain fixed. The presynaptic trace follows delayed spike arrivals; the
postsynaptic trace follows somatic spikes. At an isolated causal pre-before-post
pair the weight increases, and at an anti-causal pair it decreases. Simultaneous
events use Brian2's explicit pre-before-post ordering.

Trace time constants are `tau_plus` and `tau_minus`. The positive increment is
`eta × w_max`; the negative increment is
`eta × w_max × depression_ratio × tau_plus/tau_minus`. Weights are clipped into
`[0, w_max]`. `depression_ratio` therefore controls the ratio of integrated learning
window areas. `eta=0` provides a no-learning check. Existing weights are required
to lie within the requested bounds.

The display shows sample synapse trajectories, the mean and median across all E→E
weights, the 5th–95th percentile band, initial/final distributions, and the fraction
of synapses at either bound. The percentile band describes variation across
synapses, not uncertainty in the estimated mean. Weight changes under ongoing
activity can include drift and saturation; this model has no additional homeostatic
rule or guaranteed memory performance.

“Long-term” identifies persistent weight modification. The time axis reports
actual simulated seconds, and increasing a learning rate does not establish an
equivalent longer biological history.

## Explicit activity-dependent pruning

The long-term page has an **Activity-dependent pruning** section. Enable
**Prune persistently weak E→E synapses** to add a separate structural rule to STDP.
Pruning is off by default, so the same page also supports weight plasticity with
fixed connectivity.

For each E→E connection, define the weak-weight threshold as a configurable
fraction of its initial conductance. After the warm-up period, the engine examines
weights at a fixed pruning interval. An active edge at or below its threshold at
consecutive checks for the persistence period is deactivated. A weight above its
threshold resets that edge's weak-weight timer. This is **sampled persistence**:
brief recoveries between checks are not observed. The pruning schedule is
independent of history checkpoints and live display updates.
The initial graph at time zero is intact. Checks begin at one pruning interval;
the warm-up gate then determines which checks can start a weak-weight timer.
A due check exactly at the final simulation time is included in the exported state.

Deactivated edges contribute no conductance and cannot strengthen again during
that run. The simulator retains their allocated records so the initial graph,
edge identifiers and pruning times can be inspected and exported. They are
excluded from the simulated active connectivity. A new run starts from its seeded
initial graph; there is no regrowth rule within a run.

STDP without this option can reduce a weight to zero and later increase it again.
That is different from pruning. The dashboard therefore reports **retained
zero-weight edges** separately from **pruned edges**. Other projections are never
pruned by this rule.

This criterion is an explicit teaching extension for exploring the user's
hypothesis about activity and connectivity. It is not a published mechanism of
structural plasticity from Vogels–Abbott or a validated model of biological
synapse elimination. A weight threshold and persistence time are modeling
assumptions, and the scientific conclusion must be conditional on those choices.

### A first exploratory protocol

1. Run the default 400-neuron network for 5 simulated seconds using stationary
   unstructured background. Enable pruning with threshold fraction **0.25**,
   warm-up **1000 ms**, persistence **500 ms**, and check interval **100 ms**.
2. Examine firing rates alongside weight changes and retained connection counts.
   Weakening, pruning, silence or saturation are possible outcomes; removal is
   not guaranteed for every seed or activity regime.
3. Rerun with the same seed and pruning disabled to distinguish the effect of
   removing weak edges from weight changes under STDP alone. The optional static
   control provides a third comparison with both learning and pruning disabled.
4. Change to **Initial kick, then no input** to examine whether activity persists
   after external input ends. Do not equate continuously driven activity with a
   network that sustains activity in isolation. Raster and rate plots mark the
   end of the kick, and the dashboard reports firing rates over the remaining
   interval. Inspect the trace as well as that average to distinguish persistence
   from a short transient followed by silence.
5. Repeat with several seeds and inspect sensitivity to the threshold, persistence
   and learning rate before interpreting connectivity changes as a robust effect.

Five seconds is an interactive example, not a surrogate for days of biological
development. Longer runs remain subject to the computational limits below.

A verification run with the default 400 neurons, connection probability 0.1,
seed 98765, 5-second duration and the pruning settings above started with 10,277
E→E connections. Stationary background produced 294 pruned connections. With
the default 50-ms initial kick instead, 275 connections were pruned; both E and
I populations continued to spike in the final simulated second. This is an
example of continued recurrent activity after a brief drive under this particular
configuration. It does not establish stability beyond the 5-second observation
or the selection of a functional pathway.

## Connectivity and candidate paths

The **Connectivity and paths** tab in the STDP experiment compares the initial
and final E→E graphs. It reports edge counts and directed density using
`N_E × (N_E − 1)` possible pairs. Retained edges contribute to structural degree
even when their weight is zero. In/out strength is the sum of retained synaptic
conductance at each neuron.

Initial and final adjacency heatmaps use the same neuron ordering and color
scale. At more than 160 excitatory neurons, contiguous neuron IDs are grouped into
at most 160 bins. Each square shows total conductance divided by the number of
possible directed pairs in that bin, with absent edges contributing zero and
autapses excluded. This bounds display memory while retaining every edge in the
numerator. It does not discover communities or rearrange neurons to suggest a
pattern. Exact per-edge data remain available in the CSV and NPZ.

For a selected source and target excitatory neuron, the dashboard computes a
directed route minimizing `sum(1 / conductance_nS)` along positive active edges.
This favors routes with fewer and/or stronger edges. A path is computed separately
for the initial and final graph; pruned and zero-weight final edges are excluded.
There may be no route. The display reports the edge identifiers, conductances,
weakest edge and summed axonal delays. The delays do not include membrane
integration or refractory effects and are not an estimated propagation time.

These are **weight-derived candidate routes**. They do not establish that spikes
propagated along the route, that information was transmitted, or that a memory was
learned. Recurrent inhibition, timing and the neurons' states all affect actual
transmission. A lower route cost is a property of the specified graph metric;
testing functional propagation would require a separately defined perturbation
and a spike-based response analysis.

## Controlled comparisons

The optional **Also run a static control** checkbox repeats the same graph,
initial voltages and background random stream with fixed synapses. This adds one
simulation. Compare E/I population firing rates and export both runs.
The control always retains the initial graph: pruning is disabled even if it is
enabled in the STDP run.

Static excitatory synapses release their full structural weight `w` per arrival;
the STP experiment starts with resting efficacy `U × w`. That comparison includes
the initial release scaling and its subsequent dynamics. For a manually matched
first-response control through the Python API, set the static excitatory weight
to `U × w` and retain the other parameters. Report this choice explicitly.

## Time, recordings and limits

Progress updates contain computed activity from the same advancing simulator.
They do not restart the network, play prerecorded data or guarantee a particular
wall-clock speed. A completed-run caption identifies the displayed configuration;
form edits apply when a new run is submitted. Errors remove that page's previous result to avoid
mistaking it for the attempted run.

The engine accepts 20–4000 neurons, 10–60000 simulated milliseconds and a
0.02–0.2 ms integration step. The interactive form provides 0.05, 0.1 and 0.2 ms.
Duration and delay must be whole numbers of time steps. Limits bound expected
recurrent synapses to 500000, neuron updates to 120 million, and the refractory-based
worst-case spike recording to 3 million events. Long runs may need a smaller graph.
Background rate times integration step, in seconds, must be at most 0.1 to limit
the discrete Poisson generator's per-step event probability.

Two neurons per E/I population provide analog voltage and conductance recordings,
at a sample interval exported in the configuration. Synaptic history includes time
zero and the exact final state. The default is 101 checkpoints and 12 identified
sample synapses; statistics use the entire relevant projection. Preview rasters
and rendered charts may be sampled for display. Population rate calculations use
all recorded spikes, including a correctly normalized shorter final time bin.

Downloads include configuration JSON, complete E/I spike events, per-edge initial
and final weights with indices and delays, and compressed NPZ histories and analog
recordings. The edge CSV also includes `initial_active`, `final_active`, and
`pruned_at_ms`; a blank pruning time means the edge was retained. The original
five-column NPZ connectivity arrays are preserved, with separate pruning arrays
using the same E→E edge indices. A `NaN` pruning time in the NPZ means retained.
The NPZ also includes initial voltages, background event counts, sample
projection names and edge indices, enabling an explicit mapping back to exported
connectivity. STDP exports include per-neuron degree/strength arrays. Configuration
JSON and the embedded NPZ JSON record the selected source/target and candidate
routes, with their cost definition. Conductances in exports are `uS`; displayed
weight plots use `nS`.

## Separate pathway-learning notebook

The [STDP pathway-learning notebook](stdp-pathway-learning.md) uses the separate
10,000-neuron reconstruction, sequential training and frozen-weight tests of
novel L1-only signals. Its measured pilot distinguishes weight strengthening
from improved transmission. It does not reuse this dashboard's smaller, driven
network as evidence for the original self-sustained model.

## Sources

- Vogels T.P., Abbott L.F. (2005). [Signal propagation and logic gating in networks of integrate-and-fire neurons](https://doi.org/10.1523/JNEUROSCI.3508-05.2005).
- Tsodyks M.V., Markram H. (1997). [The neural code between neocortical pyramidal neurons depends on neurotransmitter release probability](https://doi.org/10.1073/pnas.94.2.719).
- Tsodyks M., Pawelzik K., Markram H. (1998). [Neural networks with dynamic synapses](https://doi.org/10.1162/089976698300017502).
- Song S., Miller K.D., Abbott L.F. (2000). [Competitive Hebbian learning through spike-timing-dependent synaptic plasticity](https://doi.org/10.1038/78829).
- Brian2 2.10.1 [event-driven short-term release implementation](https://brian2.readthedocs.io/en/2.10.1/examples/frompapers.Stimberg_et_al_2018.example_1_COBA.html) and [additive STDP example](https://brian2.readthedocs.io/en/2.10.1/examples/synapses.STDP.html).
