"""Vogels–Abbott-derived COBA teaching networks with explicit synaptic plasticity.

These are new CNT experiments, not reproductions of a plasticity experiment in
Vogels & Abbott (2005). Cell parameters are shared with CNT's existing benchmark;
the smaller graph and independent Poisson background are explicit adaptations.
Short-term release follows the event-driven Tsodyks–Markram formulation in the
Brian2 neuron/glia example. Long-term plasticity is the bounded additive,
all-to-all spike-pair rule in Brian2's Song–Miller–Abbott STDP example.
Optional structural pruning is a separate, explicitly specified teaching rule:
E→E edges weak at consecutive fixed checks are irreversibly deactivated.
"""

from dataclasses import asdict, dataclass
from importlib.metadata import version
import math
import numpy as np

from .cells import BRIAN_LOCK, numpy_codegen
from .progressive import preview_indices, spike_preview
from .pynn_experiments import NETWORK_PARAMETERS
from .timebase import integer_step_count


REFERENCES = [
    {"title": "Signal propagation and logic gating in networks of integrate-and-fire neurons",
     "authors": "Vogels and Abbott", "year": 2005, "url": "https://doi.org/10.1523/JNEUROSCI.3508-05.2005"},
    {"title": "Brian2 event-driven short-term release example",
     "url": "https://brian2.readthedocs.io/en/2.10.1/examples/frompapers.Stimberg_et_al_2018.example_1_COBA.html"},
    {"title": "Brian2 additive spike-pair STDP example (Song, Miller and Abbott)",
     "url": "https://brian2.readthedocs.io/en/2.10.1/examples/synapses.STDP.html"},
]


@dataclass(frozen=True)
class BalancedPlasticityConfig:
    mode: str = "stp"
    n_cells: int = 400
    duration_ms: float = 5000.
    dt_ms: float = .1
    probability: float = .1
    exc_weight_uS: float = .004
    inh_weight_uS: float = .051
    delay_ms: float = .2
    seed: int = 98765
    background_mode: str = "stationary"
    background_rate_hz: float = 800.
    background_weight_uS: float = .001
    kick_duration_ms: float = 50.
    stp_U: float = .2
    stp_tau_rec_ms: float = 200.
    stp_tau_facil_ms: float = 100.
    stdp_tau_plus_ms: float = 20.
    stdp_tau_minus_ms: float = 20.
    stdp_eta: float = .005
    stdp_depression_ratio: float = 1.05
    stdp_w_max_uS: float = .012
    pruning_enabled: bool = False
    pruning_threshold_fraction: float = .25
    pruning_start_ms: float = 1000.
    pruning_grace_ms: float = 500.
    pruning_interval_ms: float = 100.
    history_points: int = 101
    sample_synapses: int = 12


def _validate(config):
    if not isinstance(config, BalancedPlasticityConfig):
        raise ValueError("Use a BalancedPlasticityConfig.")
    if config.mode not in {"stp", "stdp", "static"}:
        raise ValueError("Plasticity mode must be stp, stdp or static.")
    if not isinstance(config.pruning_enabled, (bool, np.bool_)):
        raise ValueError("pruning_enabled must be a boolean.")
    if config.pruning_enabled and config.mode != "stdp":
        raise ValueError("Structural pruning is available only in the long-term STDP experiment.")
    if config.background_mode not in {"stationary", "kick", "none"}:
        raise ValueError("Background mode must be stationary, kick or none.")
    numeric = {k: v for k, v in asdict(config).items() if k not in {"mode", "background_mode", "pruning_enabled"}}
    if any(isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))
           for v in numeric.values()) or not np.isfinite(list(numeric.values())).all():
        raise ValueError("All numerical parameters must be finite numbers, not booleans.")
    for field in ("n_cells", "seed", "history_points", "sample_synapses"):
        if not isinstance(getattr(config, field), (int, np.integer)):
            raise ValueError(f"{field} must be an integer.")
    if not 20 <= config.n_cells <= 4000 or not 0 <= config.seed < 2**32:
        raise ValueError("Use 20–4000 neurons and an unsigned 32-bit seed.")
    if not 10 <= config.duration_ms <= 60000 or not .02 <= config.dt_ms <= .2:
        raise ValueError("Use duration 10–60000 ms and dt 0.02–0.2 ms.")
    steps = integer_step_count(config.duration_ms, config.dt_ms)
    if not config.dt_ms <= config.delay_ms <= 20:
        raise ValueError("Delay must be between dt and 20 ms.")
    integer_step_count(config.delay_ms, config.dt_ms)
    if not 0 <= config.probability <= 1:
        raise ValueError("Connection probability must lie in [0, 1].")
    if min(config.exc_weight_uS, config.inh_weight_uS, config.background_weight_uS,
           config.background_rate_hz, config.stdp_eta, config.stdp_depression_ratio,
           config.stp_tau_facil_ms) < 0:
        raise ValueError("Weights, rates, facilitation time and learning increments must be nonnegative.")
    if max(config.exc_weight_uS, config.inh_weight_uS, config.background_weight_uS) > 1:
        raise ValueError("Each conductance weight must be at most 1 uS.")
    if not 0 <= config.stp_U <= 1 or config.stp_tau_rec_ms <= 0:
        raise ValueError("Use U in [0, 1] and a positive recovery time.")
    if min(config.stdp_tau_plus_ms, config.stdp_tau_minus_ms, config.stdp_w_max_uS) <= 0:
        raise ValueError("STDP trace times and maximum weight must be positive.")
    if config.stdp_eta > .1 or config.stdp_depression_ratio > 5 or config.stdp_w_max_uS > 1:
        raise ValueError("Use eta <= 0.1, depression ratio <= 5 and maximum weight <= 1 uS.")
    if config.mode == "stdp" and config.exc_weight_uS > config.stdp_w_max_uS:
        raise ValueError("The initial excitatory weight must lie within the STDP bounds.")
    if config.background_rate_hz * config.dt_ms / 1000 > .1 + 1e-12:
        raise ValueError("Reduce background rate or dt so rate × dt <= 0.1 (discrete Poisson source).")
    if config.kick_duration_ms <= 0:
        raise ValueError("Kick duration must be positive.")
    if config.background_mode == "kick":
        if config.kick_duration_ms > config.duration_ms:
            raise ValueError("The kick must end within the simulation.")
        integer_step_count(config.kick_duration_ms, config.dt_ms)
    if not 0 <= config.pruning_threshold_fraction <= 1:
        raise ValueError("Pruning threshold must be a fraction in [0, 1] of each initial weight.")
    if min(config.pruning_start_ms, config.pruning_grace_ms) < 0 or config.pruning_interval_ms <= 0:
        raise ValueError("Pruning warmup/grace must be nonnegative and its check interval positive.")
    if max(config.pruning_start_ms, config.pruning_grace_ms, config.pruning_interval_ms) > 60000:
        raise ValueError("Pruning times must not exceed the 60000 ms simulation limit.")
    if config.pruning_enabled:
        interval_steps = integer_step_count(config.pruning_interval_ms, config.dt_ms)
        for time_ms in (config.pruning_start_ms, config.pruning_grace_ms):
            if time_ms:
                integer_step_count(time_ms, config.dt_ms)
        if interval_steps < 1:
            raise ValueError("Pruning interval must be at least one integration step.")
        checks = steps // interval_steps
        n_exc = int(round(config.n_cells*.8))
        if checks > 10000 or checks*n_exc*(n_exc-1)*config.probability > 200_000_000:
            raise ValueError("Increase the pruning interval: limit is 10000 checks or 200 million expected edge checks.")
    if not 2 <= config.history_points <= 201 or not 1 <= config.sample_synapses <= 32:
        raise ValueError("Use 2–201 history points and 1–32 sampled synapses.")
    if config.n_cells**2 * config.probability > 500000:
        raise ValueError("Reduce size/probability to at most 500000 expected recurrent synapses.")
    if config.n_cells * steps > 120_000_000:
        raise ValueError("Reduce size/duration or increase dt: limit is 120 million neuron steps.")
    if config.n_cells**2 * config.probability * config.duration_ms / 5. > 200_000_000:
        raise ValueError("Reduce size/duration/probability: refractory-limited expected synaptic traffic exceeds 200 million events.")
    # A 5 ms absolute refractory period bounds spikes; include one initial event.
    if config.n_cells * (math.ceil(config.duration_ms / 5.) + 1) > 3_000_000:
        raise ValueError("Reduce size/duration: worst-case spike recording exceeds 3 million events.")
    return steps


def _edges(n_pre, n_post, probability, rng, same_population):
    """Independent Bernoulli pairs, excluding autapses without dense NxN storage."""
    pres, posts = [], []
    for pre in range(n_pre):
        selected = np.flatnonzero(rng.random(n_post) < probability)
        if same_population:
            selected = selected[selected != pre]
        if len(selected):
            pres.append(np.full(len(selected), pre, dtype=np.int32))
            posts.append(selected.astype(np.int32))
    return (np.concatenate(pres), np.concatenate(posts)) if pres else (np.empty(0, np.int32), np.empty(0, np.int32))


def _synapse_definition(config, plasticity):
    """Brian equations and event code; also exercised by isolated-synapse tests."""
    model = "w : siemens"
    pre = "ge_post += w"; post = None
    if plasticity == "stp":
        model += "\ndx/dt = (1-x)/tau_rec : 1 (event-driven)\nrelease : 1"
        if config.stp_tau_facil_ms > 0:
            model += "\ndu/dt = -u/tau_facil : 1 (event-driven)"
            usage = "u += U*(1-u)"
        else:
            model += "\nu : 1"
            usage = "u = U"
        pre = usage + "\nrelease = u*x\nx -= release\nge_post += w*release"
    elif plasticity == "stdp":
        model += "\ndApre/dt = -Apre/tau_plus : siemens (event-driven)\ndApost/dt = -Apost/tau_minus : siemens (event-driven)"
        pre += "\nApre += delta_plus\nw = clip(w+Apost, 0*siemens, w_max)"
        post = "Apost -= delta_minus\nw = clip(w+Apre, 0*siemens, w_max)"
        if config.pruning_enabled:
            # Keep stable edge IDs in Brian's allocated table, but remove their
            # effective topology: neither delivery nor plasticity can revive them.
            model += "\nedge_active : 1"
            pre = "ge_post += edge_active*w\nApre += edge_active*delta_plus\nw = edge_active*clip(w+edge_active*Apost, 0*siemens, w_max)"
            post = "Apost -= edge_active*delta_minus\nw = edge_active*clip(w+edge_active*Apre, 0*siemens, w_max)"
    elif plasticity == "inhibitory":
        pre = "gi_post += w"
    return model, pre, post


def _synapse_namespace(b, config):
    return {"tau_rec": config.stp_tau_rec_ms*b.ms,
            "tau_facil": max(config.stp_tau_facil_ms, config.dt_ms)*b.ms,
            "U": config.stp_U, "tau_plus": config.stdp_tau_plus_ms*b.ms,
            "tau_minus": config.stdp_tau_minus_ms*b.ms,
            "delta_plus": config.stdp_eta*config.stdp_w_max_uS*b.uS,
            "delta_minus": config.stdp_eta*config.stdp_w_max_uS*config.stdp_depression_ratio
                *config.stdp_tau_plus_ms/config.stdp_tau_minus_ms*b.uS,
            "w_max": config.stdp_w_max_uS*b.uS}


class _PruningState:
    """Fixed-check persistence rule; it does not observe between-check rebounds.

    All times are integer integration steps. A weight is weak at <= threshold;
    any non-weak check resets its timer. The first eligible check starts the
    timer, and a later check deactivates the edge once grace has elapsed. The
    check at t=0 is intentionally skipped so the initial graph is intact.
    """

    def __init__(self, config, initial_weights):
        self.config = config
        self.threshold_uS = np.asarray(initial_weights)*config.pruning_threshold_fraction
        self.active = np.ones(len(initial_weights), dtype=bool)
        self.weak_since = np.full(len(initial_weights), -1, dtype=np.int64)
        self.pruned_at_ms = np.full(len(initial_weights), np.nan)
        self.start_step = int(round(config.pruning_start_ms/config.dt_ms))
        self.grace_steps = int(round(config.pruning_grace_ms/config.dt_ms))
        self.interval_steps = max(1, int(round(config.pruning_interval_ms/config.dt_ms)))
        self.last_checked = 0
        self.times = [0.]
        self.counts = [len(initial_weights)]

    def check(self, step, weights):
        if (not self.config.pruning_enabled or step <= self.last_checked
                or step % self.interval_steps):
            return np.empty(0, dtype=int)
        self.last_checked = step
        removed = np.empty(0, dtype=int)
        if step >= self.start_step:
            weak = self.active & (np.asarray(weights) <= self.threshold_uS)
            self.weak_since[~weak] = -1
            self.weak_since[weak & (self.weak_since < 0)] = step
            removed = np.flatnonzero(weak & (step-self.weak_since >= self.grace_steps))
            self.active[removed] = False
            self.pruned_at_ms[removed] = step*self.config.dt_ms
        self.record(step)
        return removed

    def record(self, step):
        time_ms = step*self.config.dt_ms
        count = int(np.count_nonzero(self.active))
        if self.times[-1] == time_ms:
            self.counts[-1] = count
        else:
            self.times.append(time_ms)
            self.counts.append(count)

    def arrays(self, full=True):
        counts = np.asarray(self.counts, dtype=int)
        result = {"enabled": bool(self.config.pruning_enabled), "scope": "exc2exc",
                  "time_ms": np.asarray(self.times), "active_count": counts,
                  "pruned_count": len(self.active)-counts}
        if full:
            result.update(initial_active=np.ones(len(self.active), dtype=bool),
                          final_active=self.active.copy(), pruned_at_ms=self.pruned_at_ms.copy(),
                          threshold_uS=self.threshold_uS.copy())
        return result


def _deactivate_synapses(synapse, removed, b):
    """Disable a set of allocated edges permanently, including pending events."""
    if len(removed):
        synapse.edge_active[removed] = 0
        synapse.w[removed] = 0*b.siemens
        synapse.Apre[removed] = 0*b.siemens
        synapse.Apost[removed] = 0*b.siemens


def _stp_state(synapse, elapsed_ms, config, b):
    """Reconstruct event-driven states at the observation time, without mutation."""
    age = np.maximum(0., elapsed_ms - np.asarray(synapse.lastupdate[:] / b.ms))
    resource = 1 + (np.asarray(synapse.x[:])-1)*np.exp(-age/config.stp_tau_rec_ms)
    if config.stp_tau_facil_ms > 0:
        utilization = np.asarray(synapse.u[:])*np.exp(-age/config.stp_tau_facil_ms)
        next_usage = utilization + config.stp_U*(1-utilization)
    else:
        utilization = np.full(len(synapse), config.stp_U)
        next_usage = utilization
    weight = np.asarray(synapse.w[:] / b.uS)
    return resource, utilization, weight*resource*next_usage, weight*np.asarray(synapse.release[:])


def simulate_balanced_plasticity(config=BalancedPlasticityConfig(), on_update=None):
    """Run one seeded network, sampling actual synaptic state throughout integration.

    History times are identical with or without a callback. Connectivity columns
    are pre, post, initial weight [uS], final weight [uS], delay [ms]. Sample edge
    indices address rows of those tables. STP's effective value is the predicted
    conductance of a spike arriving *at the observation time*, not a recorded
    delivery; last_release_sample_uS contains the latest actual delivery.
    """
    total_steps = _validate(config)
    if on_update is not None and not callable(on_update):
        raise ValueError("Progress callback must be callable.")
    import brian2 as b

    with BRIAN_LOCK, numpy_codegen(b):
        random_state = np.random.get_state()
        try:
            seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(config.seed).spawn(6)]
            n_exc = int(round(config.n_cells*.8)); n_inh = config.n_cells-n_exc
            clock = b.Clock(dt=config.dt_ms*b.ms)
            params = NETWORK_PARAMETERS.copy()
            ns = {"C": params["cm"]*b.nF, "gL": params["cm"]/params["tau_m"]*b.uS,
                  "EL": params["v_rest"]*b.mV, "Ee": params["e_rev_E"]*b.mV,
                  "Ei": params["e_rev_I"]*b.mV, "Vth": params["v_thresh"]*b.mV,
                  "Vr": params["v_reset"]*b.mV, "tauE": params["tau_syn_E"]*b.ms,
                  "tauI": params["tau_syn_I"]*b.ms}
            cells = b.NeuronGroup(config.n_cells, """
                dv/dt = (gL*(EL-v)+ge*(Ee-v)+gi*(Ei-v))/C : volt (unless refractory)
                dge/dt = -ge/tauE : siemens
                dgi/dt = -gi/tauI : siemens
                """, threshold="v > Vth", reset="v = Vr", refractory=params["tau_refrac"]*b.ms,
                method="exponential_euler", namespace=ns, clock=clock, name="cnt_plastic_cells*")
            cells.v = np.random.default_rng(seeds[0]).uniform(params["v_reset"], params["v_thresh"], config.n_cells)*b.mV
            initial_v_mV = np.asarray(cells.v[:]/b.mV).copy()
            pops = {"exc": cells[:n_exc], "inh": cells[n_exc:]}
            synapses, edge_indices, initial_weights, descriptions = {}, {}, {}, {}
            objects = [cells]
            for idx, (pre_name, post_name) in enumerate((("exc", "exc"), ("exc", "inh"), ("inh", "exc"), ("inh", "inh"))):
                name = pre_name+"2"+post_name
                kind = ("inhibitory" if pre_name == "inh" else
                        "stp" if config.mode == "stp" else
                        "stdp" if config.mode == "stdp" and post_name == "exc" else "static")
                model, pre, post = _synapse_definition(config, kind)
                syn = b.Synapses(pops[pre_name], pops[post_name], model=model, on_pre=pre, on_post=post,
                    namespace=_synapse_namespace(b, config), clock=clock, name="cnt_plastic_"+name+"*")
                source, target = _edges(len(pops[pre_name]), len(pops[post_name]), config.probability,
                                        np.random.default_rng(seeds[idx+1]), pre_name == post_name)
                if len(source):
                    syn.connect(i=source, j=target)
                    syn.w = (config.exc_weight_uS if pre_name == "exc" else config.inh_weight_uS)*b.uS
                    syn.delay = config.delay_ms*b.ms
                    if kind == "stp":
                        syn.x = 1
                        syn.u = 0 if config.stp_tau_facil_ms > 0 else config.stp_U
                    if kind == "stdp":
                        # Explicit order for exactly coincident pre-arrival/post events.
                        syn.pre.order = -1; syn.post.order = 1
                        if config.pruning_enabled:
                            syn.edge_active = 1
                else:
                    syn.active = False
                synapses[name] = syn
                edge_indices[name] = (source, target)
                initial_weights[name] = np.full(len(source), config.exc_weight_uS if pre_name == "exc" else config.inh_weight_uS)
                descriptions[name] = {"pre": pre_name, "post": post_name, "weight_unit": "uS", "plasticity": kind}
                objects.append(syn)

            stop_ms = config.kick_duration_ms if config.background_mode == "kick" else config.duration_ms
            bg_rate = 0 if config.background_mode == "none" else config.background_rate_hz
            bg = b.PoissonGroup(config.n_cells, rates="rate*int(t < stop)",
                namespace={"rate": bg_rate*b.Hz, "stop": stop_ms*b.ms}, clock=clock, name="cnt_plastic_background*")
            bg_syn = b.Synapses(bg, cells, on_pre="ge_post += background_weight",
                namespace={"background_weight": config.background_weight_uS*b.uS}, clock=clock, name="cnt_plastic_background_syn*")
            bg_syn.connect(j="i"); bg_syn.delay = config.delay_ms*b.ms
            bg_count = b.SpikeMonitor(bg, record=False, name="cnt_plastic_background_count*")
            monitors = {name: b.SpikeMonitor(pop, name="cnt_plastic_spikes_"+name+"*") for name, pop in pops.items()}
            analog_step = max(1, math.ceil(total_steps/6000))
            analog = {name: b.StateMonitor(pop, ["v", "ge", "gi"], record=np.arange(min(2, len(pop))),
                          dt=analog_step*config.dt_ms*b.ms, when="start", name="cnt_plastic_state_"+name+"*")
                      for name, pop in pops.items()}
            objects += [bg, bg_syn, bg_count, *monitors.values(), *analog.values()]
            # Derive thresholds from the initialized native weights, avoiding
            # a different unit-rounding path at an exactly equal threshold.
            pruning = _PruningState(config, np.asarray(synapses["exc2exc"].w[:]/b.uS)
                                    if len(synapses["exc2exc"]) else np.empty(0))

            def apply_pruning(step):
                synapse = synapses["exc2exc"]
                weights = np.asarray(synapse.w[:]/b.uS) if len(synapse) else np.empty(0)
                _deactivate_synapses(synapse, pruning.check(step, weights), b)

            if config.pruning_enabled:
                def prune_at_clock_time(t):
                    apply_pruning(int(round(float(t/b.ms)/config.dt_ms)))
                objects.append(b.NetworkOperation(prune_at_clock_time,
                    dt=config.pruning_interval_ms*b.ms, when="start", order=-1,
                    name="cnt_plastic_pruning*"))
            network = b.Network(*objects)
            b.seed(seeds[5])

            tracked_names = ["exc2exc", "exc2inh"] if config.mode == "stp" else ["exc2exc"]
            tracked_count = sum(len(edge_indices[n][0]) for n in tracked_names)
            offsets = np.cumsum([0]+[len(edge_indices[n][0]) for n in tracked_names])
            sample_indices = preview_indices(tracked_count, config.sample_synapses)
            sample_names, sample_rows, sample_pre, sample_post = [], [], [], []
            for index in sample_indices:
                projection = int(np.searchsorted(offsets, index, side="right")-1)
                name = tracked_names[projection]; row = int(index-offsets[projection])
                sample_names.append(name); sample_rows.append(row)
                sample_pre.append(int(edge_indices[name][0][row])); sample_post.append(int(edge_indices[name][1][row]))
            constants = {"scope": "E→E and E→I" if config.mode == "stp" else "E→E", "pruning_scope": "exc2exc",
                "synapse_count": tracked_count, "sample_projection": np.asarray(sample_names, dtype=str),
                "sample_edge_index": np.asarray(sample_rows, dtype=int),
                "sample_pre_cell": np.asarray(sample_pre, dtype=int), "sample_post_cell": np.asarray(sample_post, dtype=int)}
            keys = ["time_ms", "weight_mean_uS", "weight_std_uS", "weight_p05_uS", "weight_p50_uS", "weight_p95_uS",
                    "fraction_at_min", "fraction_at_max", "weight_sample_uS", "active_count", "pruned_count"]
            if config.mode == "stp":
                keys += ["effective_mean_uS", "resource_sample", "utilization_sample", "effective_sample_uS", "last_release_sample_uS"]
            history = {key: [] for key in keys}

            def read_weights():
                return np.concatenate([np.asarray(synapses[name].w[:]/b.uS) if len(synapses[name]) else np.empty(0)
                                       for name in tracked_names])

            def snapshot(elapsed_ms):
                weights = read_weights()
                if not np.isfinite(weights).all():
                    raise ValueError("Synaptic state diverged; revise the parameters.")
                history["time_ms"].append(elapsed_ms)
                history["active_count"].append(int(np.count_nonzero(pruning.active)))
                history["pruned_count"].append(int(np.count_nonzero(~pruning.active)))
                history["weight_mean_uS"].append(float(weights.mean()) if len(weights) else 0.)
                history["weight_std_uS"].append(float(weights.std()) if len(weights) else 0.)
                percentiles = np.quantile(weights, [.05, .5, .95]) if len(weights) else np.zeros(3)
                for key, value in zip(("weight_p05_uS", "weight_p50_uS", "weight_p95_uS"), percentiles):
                    history[key].append(float(value))
                history["fraction_at_min"].append(float(np.mean(weights == 0)) if len(weights) else 0.)
                # Compare the native conductance with the exact clipping bound.
                # Dividing by uS first can round a saturated decimal away from
                # the user's configured value and falsely report no saturation.
                at_max = sum(np.count_nonzero(synapses[name].w[:] == config.stdp_w_max_uS*b.uS)
                             for name in tracked_names if len(synapses[name])) if config.mode == "stdp" else 0
                history["fraction_at_max"].append(at_max/len(weights) if len(weights) else 0.)
                history["weight_sample_uS"].append(weights[sample_indices].copy())
                if config.mode == "stp":
                    states = [_stp_state(synapses[name], elapsed_ms, config, b) for name in tracked_names if len(synapses[name])]
                    resource, usage, effective, last_release = [np.concatenate([state[i] for state in states])
                        if states else np.empty(0) for i in range(4)]
                    history["effective_mean_uS"].append(float(effective.mean()) if len(effective) else 0.)
                    for key, values in (("resource_sample", resource), ("utilization_sample", usage),
                                        ("effective_sample_uS", effective), ("last_release_sample_uS", last_release)):
                        history[key].append(values[sample_indices].copy())

            def history_arrays():
                return {**constants, **{key: np.asarray(values).copy() for key, values in history.items()}}

            def populations(final=False):
                output = {}
                for name, pop in pops.items():
                    monitor = monitors[name]; trace = analog[name]
                    spikes = monitor.spike_trains()
                    trains = [np.asarray(spikes[i]/b.ms).copy() for i in range(len(pop))]
                    times = np.asarray(trace.t/b.ms).copy()
                    if final:
                        signals = {key: np.asarray(getattr(trace, native)/unit).T.copy()
                            for key, native, unit in (("v", "v", b.mV), ("gsyn_exc", "ge", b.uS), ("gsyn_inh", "gi", b.uS))}
                        if not all(np.isfinite(values).all() for values in signals.values()):
                            raise ValueError("Neuron integration diverged; reduce dt or weights.")
                        output[name] = {"cell_count": len(pop), "time_ms": times, "signals": signals,
                            "recorded_indices": list(range(min(2, len(pop)))), "spikes_ms": trains}
                    else:
                        selected = preview_indices(len(times))
                        output[name] = {"cell_count": len(pop), "raster": spike_preview(trains),
                            "time_ms": times[selected], "voltage_mV": np.asarray(trace.v[0]/b.mV)[selected].copy()}
                return output

            snapshot(0.)
            endpoints = np.unique(np.linspace(0, total_steps, min(config.history_points, total_steps+1), dtype=int))
            callback_stride = max(1, math.ceil((len(endpoints)-1)/20))
            for index, (start, end) in enumerate(zip(endpoints[:-1], endpoints[1:]), 1):
                network.run((int(end)-int(start))*config.dt_ms*b.ms, namespace={})
                elapsed = int(end)*config.dt_ms
                # The operation at t=end belongs to the next Brian run. Apply
                # a due check now so exported boundary state includes it. Its
                # last_checked guard prevents a second application on resume.
                if config.pruning_enabled:
                    apply_pruning(int(end))
                if end == total_steps:
                    pruning.record(int(end))
                snapshot(elapsed)
                if not np.isfinite(np.asarray(cells.v[:]/b.mV)).all():
                    raise ValueError("Neuron integration diverged; reduce dt or weights.")
                if on_update is not None and (index % callback_stride == 0 or end == total_steps):
                    on_update({"fraction": int(end)/total_steps, "elapsed_ms": elapsed,
                        "duration_ms": total_steps*config.dt_ms, "populations": populations(),
                        "plasticity": history_arrays(), "pruning": pruning.arrays(full=False)})

            connectivity = {}
            for name, syn in synapses.items():
                pre, post = edge_indices[name]
                final = np.asarray(syn.w[:]/b.uS).copy() if len(pre) else np.empty(0)
                connectivity[name] = np.column_stack([pre, post, initial_weights[name], final,
                                                     np.full(len(pre), config.delay_ms)])
            plasticity = history_arrays()
            plasticity["initial_weight_uS"] = np.concatenate([initial_weights[name] for name in tracked_names])
            plasticity["final_weight_uS"] = read_weights().copy()
            config_dict = asdict(config)
            config_dict = {key: value.item() if isinstance(value, np.generic) else value for key, value in config_dict.items()}
            return {"configuration": {"experiment": config_dict, "backend": "Brian2", "brian2_version": version("brian2"),
                        "cell_parameters": params, "random_stream_seeds": seeds,
                        "plasticity_scope": constants["scope"], "references": REFERENCES,
                        "source_benchmark": "notebooks/intro/Balance Network Theory/paper_balance-network_brian2.ipynb",
                        "source_implementation": "dashboard/cnt_dashboard/balanced_plasticity.py",
                        "analog_sample_interval_ms": analog_step*config.dt_ms,
                        "history_times_ms": plasticity["time_ms"].tolist(),
                        "pruning_rule": "Optional irreversible E→E deactivation when weight <= fraction of its initial weight at consecutive fixed checks spanning the grace period, after warmup. Between-check rebounds are not observed. Initial check at t=0 is skipped; a check exactly at the final time is included. Allocated edge rows remain for stable identifiers, but delivery and plasticity are disabled for removed edges.",
                        "adaptations": ["New teaching extension of CNT's COBA cell parameters; not a reproduction of a plasticity result from Vogels–Abbott.",
                            "E:I=4:1; independent Bernoulli recurrent edges exclude autapses; smaller networks do not preserve the original in-degree or balance.",
                            "One independent Poisson source per cell; background mode, rate, weight and stop time are explicit. Stationary background is unstructured drive, not an isolated network.",
                            "Brian2 Poisson sources allow at most one event per source per dt; rate*dt is limited to 0.1.",
                            "STP w is maximum amplitude, with first resting release U*w; static control delivers w on every event.",
                            "STDP is additive all-to-all pair plasticity on E→E; pre traces follow delayed arrivals, postsynaptic traces follow somatic spikes. Coincident pre events precede post events.",
                            "Long-term denotes the plasticity rule, not guaranteed homeostasis or a validated biological long-time trajectory.",
                            "Pruning is a separate phenomenological teaching rule, not a consequence built into STDP or a validated structural-plasticity model. An active zero-weight edge can regrow; a pruned edge cannot.",
                            "Synaptic history samples include time zero and final state. Analog signals are recorded from two cells per population, at the exported interval."]},
                    "populations": populations(final=True), "connectivity": connectivity, "projections": descriptions,
                    "connection_counts": {name: len(values) for name, values in connectivity.items()},
                    "active_connection_counts": {name: int(np.count_nonzero(pruning.active)) if name == "exc2exc" else len(values)
                                                 for name, values in connectivity.items()},
                    "plasticity": plasticity, "pruning": pruning.arrays(), "initial_voltage_mV": initial_v_mV,
                    "background_event_counts": np.asarray(bg_count.count[:]).copy()}
        finally:
            np.random.set_state(random_state)
