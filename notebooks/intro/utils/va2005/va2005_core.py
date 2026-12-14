"""Brian2 experiments for Vogels & Abbott (2005).

Conductances are normalized by g_L = 10 nS. This module never inserts
recurrent edges when selecting a pathway or a logic circuit. Protocol choices
not specified by the paper (initialization, input fan-in and integration
method) are explicit here and in the accompanying notebook.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import warnings

import numpy as np
from scipy import sparse
import brian2 as b2


@dataclass(frozen=True)
class Config:
    n: int = 10000
    p: float = 0.02
    dt_ms: float = 0.1
    seed: int = 2005
    model: str = "COBA"
    we: Optional[float] = None
    wi: Optional[float] = None
    bias_mV: Optional[float] = None
    warmup_ms: float = 300.0
    backend: str = "numpy"
    startup_ms: float = 50.0
    startup_mV: float = 20.0
    state_dt_ms: float = 1.0

    def __post_init__(self):
        if self.model not in ("COBA", "CUBA"):
            raise ValueError("model must be COBA or CUBA")
        if self.n < 2 or not (0 < self.p < 1):
            raise ValueError("n >= 2 and 0 < p < 1 are required")
        if self.dt_ms <= 0 or self.warmup_ms < self.startup_ms:
            raise ValueError("Use dt_ms > 0 and warmup_ms >= startup_ms")
        defaults = ((0.3, 5.0, 0.0) if self.model == "COBA"
                    else (0.25 / (60 * 4 ** (-4 / 3)), 0.45, 11.0))
        for field, value in zip(("we", "wi", "bias_mV"), defaults):
            if getattr(self, field) is None:
                object.__setattr__(self, field, value)


@dataclass
class Graph:
    """Directed Bernoulli graph; rows of csr are presynaptic neurons."""
    src: np.ndarray
    dst: np.ndarray
    n: int
    ne: int
    csr: sparse.csr_matrix


def make_graph(cfg: Config) -> Graph:
    """Draw independent directed edges with probability p; exclude autapses.

    Binomial out-degree plus uniform sampling without replacement is exactly
    equivalent to independent Bernoulli edges within each row. This avoids
    allocating an N by N dense random matrix.
    """
    rng = np.random.default_rng(cfg.seed)
    degree = rng.binomial(cfg.n - 1, cfg.p, cfg.n)
    src = np.repeat(np.arange(cfg.n, dtype=np.int32), degree)
    targets = []
    for pre, k in enumerate(degree):
        chosen = rng.choice(cfg.n - 1, int(k), replace=False)
        chosen += chosen >= pre
        targets.append(chosen.astype(np.int32))
    dst = np.concatenate(targets)
    matrix = sparse.csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)),
                               shape=(cfg.n, cfg.n))
    return Graph(src, dst, cfg.n, int(round(0.8 * cfg.n)), matrix)


def find_pathway(graph: Graph, seed=2006, width=33, depth=6,
                 excluded=None, attempts=64):
    """Find an excitatory pathway in existing edges, with no short circuits.

    Every neuron after L1 receives >=3 edges from its preceding layer and
    zero from earlier layers. The final layer may be smaller than width,
    as permitted in the paper. Earlier layers must be full. Independent L1
    candidates are tried and the largest final layer is retained. The graph
    is never changed. Raise ValueError rather than invent missing edges.
    """
    rng = np.random.default_rng(seed)
    excluded = np.asarray([] if excluded is None else excluded, dtype=int)
    pool = np.setdiff1d(np.arange(graph.ne), excluded)
    if len(pool) < width:
        raise ValueError("Not enough unused excitatory neurons for L1")
    best = None
    for _ in range(attempts):
        layers = [rng.choice(pool, width, replace=False).astype(np.int32)]
        used = np.zeros(graph.n, dtype=bool)
        used[excluded] = True
        used[layers[0]] = True
        forbidden = np.zeros(graph.n, dtype=bool)
        for layer_idx in range(1, depth):
            counts = np.asarray(graph.csr[layers[-1]].sum(axis=0)).ravel()
            allowed = (counts >= 3) & ~used & ~forbidden
            allowed[graph.ne:] = False
            candidates = np.flatnonzero(allowed)
            if len(candidates) < width and layer_idx < depth - 1:
                break
            if not len(candidates):
                break
            chosen = rng.choice(candidates, min(width, len(candidates)), replace=False)
            layers.append(chosen.astype(np.int32))
            used[chosen] = True
            # At the next step all targets of this step's source are forbidden.
            forbidden |= counts > 0
        if len(layers) == depth:
            if best is None or len(layers[-1]) > len(best[-1]):
                best = layers
            if len(layers[-1]) == width:
                return layers
    if best is None:
        raise ValueError("No valid pathway found. Try another seed or more attempts; "
                         "do not insert connections or relax the no-short-circuit rule.")
    return best


def pathway_edges(graph: Graph, layers):
    """Boolean mask of all existing edges from L_k to L_(k+1)."""
    mask = np.zeros(len(graph.src), dtype=bool)
    labels = np.full(graph.n, -100, dtype=np.int32)
    for k, ids in enumerate(layers):
        labels[np.asarray(ids, dtype=int)] = k
    a, z = labels[graph.src], labels[graph.dst]
    mask[:] = (a >= 0) & (z == a + 1)
    return mask


def audit_pathway(graph: Graph, layers):
    """Return structural diagnostics; invalid connections raise AssertionError."""
    flat = np.concatenate(layers)
    assert len(np.unique(flat)) == len(flat), "Pathway layers overlap"
    assert np.all(flat < graph.ne), "Rate pathways must be excitatory"
    rows = []
    for k, layer in enumerate(layers):
        if k == 0:
            rows.append({"layer": 1, "size": len(layer), "min_inputs": None,
                         "short_circuit_edges": 0})
            continue
        counts = np.asarray(graph.csr[layers[k-1]][:, layer].sum(axis=0)).ravel()
        shortcuts = (int(graph.csr[np.concatenate(layers[:k-1])][:, layer].sum())
                     if k > 1 else 0)
        assert np.min(counts) >= 3
        assert shortcuts == 0
        rows.append({"layer": k+1, "size": len(layer),
                     "min_inputs": int(np.min(counts)),
                     "mean_inputs": float(np.mean(counts)),
                     "short_circuit_edges": shortcuts})
    return rows


def run_network(cfg: Config, graph=None, layers=None, duration_ms=1000.0,
                input_rates=None, input_targets=None, input_weight=None,
                factor=12.0, gain=1.0, depolarize_mV=0.0,
                edge_multipliers=None, sync_times_ms=None, record_ids=None,
                record_all_v=False, probes=None, state_dt_ms=None):
    """Run one independently initialized trial and return plain NumPy arrays.

    input_rates is a nonnegative (milliseconds, populations) array sampled
    at 1 ms. Each target has its own independent Poisson source (one-to-one).
    input_weight is the normalized conductance jump, scalar or per population.
    Synapse factor x means pathway weight = (1+x)*background weight.
    gain multiplies ALL synaptic input onto pathway neurons, including L0.
    A constant depolarize_mV affects pathway neurons only.

    Initialization uses uniform voltages in [-60,-50] mV and, for COBA,
    clipped Gaussian conductances ge~N(4,1.5^2), gi~N(20,12^2), plus a
    50 ms deterministic startup pulse removed before measurement. These
    initial conductances are a reconstruction choice, not reported paper
    values. No external background noise is used during measurement.
    sync_times_ms forces exactly one spike in each L1 neuron at each listed
    measurement-relative time, overriding refractory status at that instant.
    This is an explicit direct-activation protocol, not an extra graph edge.

    State traces are sampled at cfg.state_dt_ms. By default three cells are
    recorded; record_all_v also calculates mean voltage per neuron online.
    All returned times exclude warm-up. No Brian objects are retained.
    probes is a sequence of (target_id, time_ms, ge_amplitude) interventions;
    each causes one conductance jump onto that neuron in the active network.
    """
    graph = make_graph(cfg) if graph is None else graph
    if graph.n != cfg.n:
        raise ValueError("Graph and Config have different sizes")
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    layers = [] if layers is None else [np.asarray(x, dtype=int) for x in layers]
    path_ids = np.concatenate(layers) if layers else np.array([], dtype=int)
    if gain <= 0 or factor < -1:
        raise ValueError("gain must be positive and factor >= -1")
    b2.start_scope()
    b2.prefs.codegen.target = cfg.backend
    b2.defaultclock.dt = cfg.dt_ms * b2.ms
    b2.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + 17)
    ns = {"tau_m": 20*b2.ms, "tau_e": 5*b2.ms, "tau_i": 10*b2.ms,
          "v_rest": -60*b2.mV, "e_ex": 0*b2.mV, "e_in": -80*b2.mV,
          "startup_end": cfg.startup_ms*b2.ms,
          "startup_amp": cfg.startup_mV*b2.mV}
    drive = ("ge*(e_ex-v) + gi*(e_in-v)" if cfg.model == "COBA"
             else "ge*(e_ex-v_rest) + gi*(e_in-v_rest)")
    equations = f"""
    dv/dt = (v_rest-v + {drive} + bias + startup_amp*int(t<startup_end))/tau_m : volt (unless refractory)
    dge/dt = -ge/tau_e : 1
    dgi/dt = -gi/tau_i : 1
    bias : volt
    input_gain : 1
    sync_target : 1
    """
    if sync_times_ms is not None:
        if not layers:
            raise ValueError("sync_times_ms requires layers with an L1")
        length = int(np.ceil((cfg.warmup_ms + duration_ms) / cfg.dt_ms)) + 2
        sync_values = np.zeros(length)
        sync_times = np.asarray(sync_times_ms, dtype=float)
        if np.any(sync_times < 0) or np.any(sync_times >= duration_ms):
            raise ValueError("Synchronous event times must lie inside measurement")
        sync_values[np.rint((cfg.warmup_ms + sync_times)/cfg.dt_ms).astype(int)] = 1
        ns["sync_pulse"] = b2.TimedArray(sync_values, dt=cfg.dt_ms*b2.ms)
        threshold = "v > -50*mV or sync_pulse(t)*sync_target > 0"
        refractory = "(t-lastspike < 5*ms) and (sync_pulse(t)*sync_target == 0)"
    else:
        threshold, refractory = "v > -50*mV", 5*b2.ms
    neurons = b2.NeuronGroup(cfg.n, equations, threshold=threshold,
                            reset="v = v_rest", refractory=refractory,
                            method="euler", namespace=ns)
    neurons.v = rng.uniform(-60, -50, cfg.n)*b2.mV
    # Broad initial conductances prevent a fully synchronous startup volley.
    # They are a transient initial condition, never a continuing noise source.
    neurons.ge = np.maximum(0, rng.normal(4.0, 1.5, cfg.n)) if cfg.model == "COBA" else 0
    neurons.gi = np.maximum(0, rng.normal(20.0, 12.0, cfg.n)) if cfg.model == "COBA" else 0
    neurons.bias = cfg.bias_mV*b2.mV
    neurons.input_gain = 1
    if len(path_ids):
        neurons.input_gain[path_ids] = gain
        neurons.bias[path_ids] = (cfg.bias_mV + depolarize_mV)*b2.mV
    if sync_times_ms is not None:
        neurons.sync_target[layers[0]] = 1
    multipliers = np.ones(len(graph.src), dtype=float)
    if layers:
        multipliers[pathway_edges(graph, layers)] *= 1 + factor
    if edge_multipliers is not None:
        extra = np.asarray(edge_multipliers, dtype=float)
        if extra.shape != multipliers.shape or np.any(extra < 0):
            raise ValueError("edge_multipliers must be nonnegative and match graph edges")
        multipliers *= extra
    ex = graph.src < graph.ne
    synapses = b2.Synapses(neurons, neurons, "we_syn : 1\nwi_syn : 1",
                          on_pre="ge_post += we_syn*input_gain_post\n"
                                 "gi_post += wi_syn*input_gain_post")
    synapses.connect(i=graph.src, j=graph.dst)
    synapses.we_syn = np.where(ex, cfg.we*multipliers, 0)
    synapses.wi_syn = np.where(ex, 0, cfg.wi*multipliers)
    objects = [neurons, synapses]
    if probes is not None and len(probes):
        probe_array = np.asarray(probes, dtype=float)
        if probe_array.ndim != 2 or probe_array.shape[1] != 3:
            raise ValueError("probes must have columns target_id, time_ms, amplitude")
        if (np.any(probe_array[:,0] < 0) or np.any(probe_array[:,0] >= cfg.n)
                or np.any(probe_array[:,1] < 0)
                or np.any(probe_array[:,1] >= duration_ms)
                or np.any(probe_array[:,2] < 0)):
            raise ValueError("Probe targets, times or amplitudes are out of range")
        probe_sources = b2.SpikeGeneratorGroup(len(probe_array),
                            np.arange(len(probe_array)),
                            (cfg.warmup_ms+probe_array[:,1])*b2.ms)
        probe_synapses = b2.Synapses(probe_sources, neurons, "w : 1",
                                     on_pre="ge_post += w*input_gain_post")
        probe_synapses.connect(i=np.arange(len(probe_array)),
                                j=probe_array[:,0].astype(int))
        probe_synapses.w = probe_array[:,2]
        objects.extend([probe_sources, probe_synapses])
    input_monitor, input_pop, input_sizes = None, np.array([], dtype=int), []
    if input_rates is not None:
        rates = np.asarray(input_rates, dtype=float)
        if rates.ndim == 1:
            rates = rates[:, None]
        if rates.ndim != 2 or len(rates) < int(np.ceil(duration_ms)):
            raise ValueError("input_rates needs at least ceil(duration_ms) rows at 1 ms")
        if np.any(~np.isfinite(rates)) or np.any(rates < 0):
            raise ValueError("Input rates must be finite and nonnegative")
        if np.max(rates)*cfg.dt_ms/1000 > 0.2:
            warnings.warn("Poisson rate*dt > 0.2: discretization error can be substantial")
        if input_targets is None:
            if not layers:
                raise ValueError("Provide input_targets or layers")
            input_targets = [layers[0]]
        if rates.shape[1] != len(input_targets):
            raise ValueError("One rate column is required per input target population")
        input_sizes = [len(x) for x in input_targets]
        if not all(input_sizes):
            raise ValueError("Input populations cannot be empty")
        input_pop = np.repeat(np.arange(len(input_sizes)), input_sizes)
        input_dest = np.concatenate(input_targets).astype(int)
        if input_weight is None:
            input_weight = 13*cfg.we
        input_weights = np.broadcast_to(np.asarray(input_weight, dtype=float),
                                        (len(input_sizes),))
        rate_table = b2.TimedArray(rates*b2.Hz, dt=1*b2.ms)
        sources = b2.PoissonGroup(len(input_dest),
                    rates="input_table(t-input_start, population)*int(t >= input_start)",
                    namespace={"input_table": rate_table,
                               "input_start": cfg.warmup_ms*b2.ms})
        # PoissonGroup supports variables through its underlying Variables object.
        sources.variables.add_array("population", size=len(input_dest), dtype=np.int32,
                                    constant=True)
        sources.population = input_pop
        feed = b2.Synapses(sources, neurons, "w : 1",
                           on_pre="ge_post += w*input_gain_post")
        feed.connect(i=np.arange(len(input_dest)), j=input_dest)
        feed.w = input_weights[input_pop]
        input_monitor = b2.SpikeMonitor(sources)
        objects.extend([sources, feed, input_monitor])
    network = b2.Network(objects)
    # Warm-up runs without storing neural spikes or state traces.
    network.run(cfg.warmup_ms*b2.ms, namespace={})
    spikes = b2.SpikeMonitor(neurons)
    if record_ids is None:
        record_ids = [0, cfg.n//2, cfg.n-1]
    record_ids = np.unique(np.asarray(record_ids, dtype=int))
    if np.any(record_ids < 0) or np.any(record_ids >= cfg.n):
        raise ValueError("record_ids outside network")
    state_step_ms = cfg.state_dt_ms if state_dt_ms is None else float(state_dt_ms)
    state = b2.StateMonitor(neurons, ("v", "ge", "gi"), record=record_ids,
                            dt=state_step_ms*b2.ms)
    network.add(spikes, state)
    mean_v_sum = np.zeros(cfg.n) if record_all_v else None
    n_mean_samples = [0]
    if record_all_v:
        @b2.network_operation(dt=cfg.state_dt_ms*b2.ms, when="end")
        def accumulate_voltage():
            mean_v_sum[:] += np.asarray(neurons.v/b2.mV)
            n_mean_samples[0] += 1
        network.add(accumulate_voltage)
    network.run(duration_ms*b2.ms, namespace={})
    result = {
        "spike_i": np.asarray(spikes.i, dtype=np.int32).copy(),
        "spike_t_ms": np.asarray(spikes.t/b2.ms).copy()-cfg.warmup_ms,
        "duration_ms": float(duration_ms), "n": cfg.n,
        "layers": layers, "config": asdict(cfg), "model": cfg.model,
        "t_state_ms": np.asarray(state.t/b2.ms).copy()-cfg.warmup_ms,
        "record_ids": record_ids,
        "v_mV": np.asarray(state.v/b2.mV).copy(),
        "ge": np.asarray(state.ge).copy(), "gi": np.asarray(state.gi).copy(),
        "input_pop": input_pop, "input_sizes": np.asarray(input_sizes),
    }
    if input_monitor is not None:
        times = np.asarray(input_monitor.t/b2.ms)-cfg.warmup_ms
        valid = times >= -cfg.dt_ms/2
        result["input_spike_i"] = np.asarray(input_monitor.i, dtype=np.int32)[valid].copy()
        result["input_spike_t_ms"] = times[valid].copy()
    else:
        result["input_spike_i"] = np.array([], dtype=np.int32)
        result["input_spike_t_ms"] = np.array([], dtype=float)
    if record_all_v:
        result["mean_v_mV"] = mean_v_sum/max(n_mean_samples[0], 1)
    return result


def binned_rates(result, ids=None, bin_ms=5.0):
    """Population rate in Hz per neuron; return bin centers and rates."""
    ids = np.arange(result["n"]) if ids is None else np.asarray(ids, dtype=int)
    if bin_ms <= 0 or not len(ids):
        raise ValueError("Use a positive bin width and a nonempty population")
    edges = np.arange(0, result["duration_ms"]+bin_ms*0.5, bin_ms)
    if len(edges) < 2 or edges[-1] < result["duration_ms"]-1e-8:
        edges = np.append(edges, result["duration_ms"])
    edges[-1] = result["duration_ms"]
    chosen = np.isin(result["spike_i"], ids)
    counts = np.histogram(result["spike_t_ms"][chosen], edges)[0]
    return (edges[:-1]+edges[1:])/2, counts/(len(ids)*np.diff(edges)/1000)


def input_binned_rates(result, population=0, bin_ms=5.0):
    """Rate of actual L0 Poisson spikes, not the commanded rate function."""
    ids = np.flatnonzero(result["input_pop"] == population)
    source = {"n": len(result["input_pop"]),
              "spike_i": result["input_spike_i"],
              "spike_t_ms": result["input_spike_t_ms"],
              "duration_ms": result["duration_ms"]}
    return binned_rates(source, ids, bin_ms)


def spike_statistics(result):
    """Per-neuron rates, ISIs and CVs; CV requires at least three spikes."""
    indices = result["spike_i"]
    times = result["spike_t_ms"]
    counts = np.bincount(indices, minlength=result["n"])
    rate = counts/(result["duration_ms"]/1000)
    cvs = np.full(result["n"], np.nan)
    isi_parts = []
    order = np.argsort(indices, kind="stable")
    sorted_t = times[order]
    offsets = np.r_[0, np.cumsum(counts)]
    for neuron in np.flatnonzero(counts >= 2):
        interval = np.diff(sorted_t[offsets[neuron]:offsets[neuron+1]])
        isi_parts.append(interval)
        if len(interval) >= 2 and interval.mean() > 0:
            cvs[neuron] = interval.std(ddof=0)/interval.mean()
    all_isi = np.concatenate(isi_parts) if isi_parts else np.array([])
    finite = np.isfinite(cvs)
    return {"rate_hz": rate, "cv": cvs, "isi_ms": all_isi,
            "mean_rate_hz": float(rate.mean()),
            "mean_cv": float(np.mean(cvs[finite])) if finite.any() else np.nan,
            "cv_valid_neurons": int(finite.sum()),
            "active_fraction": float(np.mean(counts > 0))}


def similarity(rate0, ratei, max_lag_ms=100.0, bin_ms=5.0):
    """Eq. 5 on overlapping samples, with positive lag meaning output delay.

    No circular wraparound or zero padding is used. Constant/too-short
    signals return NaN; these are not silently counted as zero correlation.
    The maximization range is nonnegative, appropriate for causal pathways.
    """
    a, z = np.asarray(rate0, dtype=float), np.asarray(ratei, dtype=float)
    if a.ndim != 1 or a.shape != z.shape:
        raise ValueError("Rate series must be one-dimensional with equal lengths")
    lag_steps = np.arange(min(int(round(max_lag_ms/bin_ms)), max(0,len(a)-3))+1)
    correlations = np.full(len(lag_steps), np.nan)
    for q, lag in enumerate(lag_steps):
        x = a[:len(a)-lag] if lag else a
        y = z[lag:]
        if len(x) < 3 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            continue
        x = x-x.mean()
        y = y-y.mean()
        norm = np.sqrt(np.dot(x, x)*np.dot(y, y))
        if norm > 0:
            correlations[q] = np.dot(x,y)/norm
    finite = np.isfinite(correlations)
    best = int(np.nanargmax(correlations)) if finite.any() else None
    return {"lags_ms": lag_steps*bin_ms, "correlation": correlations,
            "similarity": float(correlations[best]) if best is not None else np.nan,
            "delay_ms": float(lag_steps[best]*bin_ms) if best is not None else np.nan}


def filtered_noise_rate(duration_ms, seed=1, tau_ms=50.0, mean_hz=50.0,
                        std_hz=70.0):
    """Stationary OU-like low-pass Gaussian noise, half-wave rectified.

    mean_hz and std_hz parameterize the Gaussian process BEFORE rectification;
    they are explicit reconstruction choices, not reported paper values.
    The returned array is sampled at 1 ms.
    """
    rng = np.random.default_rng(seed)
    decay = np.exp(-1/tau_ms)
    state = rng.normal()
    values = np.empty(int(np.ceil(duration_ms)))
    for k in range(len(values)):
        state = decay*state + np.sqrt(1-decay**2)*rng.normal()
        values[k] = max(0, mean_hz+std_hz*state)
    return values
