"""Candidate logic circuits inside the unmodified Vogels--Abbott random graph.

This is a documented reconstruction of the circuit-search step, not the authors'
unpublished search code. A candidate is a topology, not a claim that the resulting
network implements its truth table. ``run_circuit`` measures that separately.

All conductance changes multiply EXISTING graph edges. Population sizes are
adaptive because forcing the published approximate totals would often make the
three-input constraint infeasible in a particular random graph.
"""

from dataclasses import dataclass
import numpy as np


class CircuitSearchError(RuntimeError):
    """The random graph did not yield a candidate under the stated constraints."""


@dataclass
class Circuit:
    kind: str
    groups: dict
    links: list
    edge_multipliers: np.ndarray
    input_names: list
    output_names: list
    diagnostics: dict

    @property
    def input_targets(self):
        return [self.groups[k] for k in self.input_names]

    @property
    def output_targets(self):
        return [self.groups[k] for k in self.output_names]


def _incoming(graph, source):
    return np.asarray(graph.csr[np.asarray(source, dtype=int)].sum(axis=0)).ravel()


def _available(graph, excitatory, used):
    pool = np.arange(graph.ne) if excitatory else np.arange(graph.ne, graph.n)
    return pool[~np.isin(pool, np.asarray(list(used), dtype=int))]


def _cover(graph, targets, pool, rng, width, max_width, minimum=3):
    """Greedy randomized set multicover, with an explicit size ceiling.

Every selected source is a real neuron; every contribution is an existing edge.
The final exact degree check is authoritative. Extra sources never create edges.
"""
    targets = np.unique(np.asarray(targets, dtype=int))
    pool = np.unique(np.asarray(pool, dtype=int))
    if not len(targets) or len(pool) < width:
        raise CircuitSearchError("Insufficient candidate neurons for a source group.")
    adjacency = graph.csr[pool][:, targets].toarray().astype(np.int16)
    if np.any(adjacency.sum(axis=0) < minimum):
        raise CircuitSearchError("Some target cells have too few eligible presynaptic cells.")
    coverage = np.zeros(len(targets), dtype=np.int16)
    selected = []
    available = np.ones(len(pool), dtype=bool)
    for _ in range(min(max_width, len(pool))):
        deficit = np.maximum(minimum - coverage, 0)
        if not deficit.any() and len(selected) >= width:
            break
        # Scarce targets receive extra weight. Tiny noise randomizes ties only.
        scarcity = adjacency[available].sum(axis=0)
        weights = (deficit > 0) * (1.0 + 1.0 / np.maximum(scarcity, 1))
        scores = adjacency @ weights
        if not deficit.any():
            scores = adjacency.sum(axis=1).astype(float)
        scores += rng.uniform(0, 0.01, len(pool))
        scores[~available] = -np.inf
        chosen = int(np.argmax(scores))
        if not np.isfinite(scores[chosen]):
            break
        selected.append(chosen)
        available[chosen] = False
        coverage += adjacency[chosen]
    if np.any(coverage < minimum):
        raise CircuitSearchError(
            f"Could not supply {minimum} inputs per target with at most {max_width} cells "
            f"(minimum obtained: {int(coverage.min())})."
        )
    return pool[selected]


def _construct(graph, kind, rates, rng, width, max_width, minimum):
    groups, links, used = {}, [], set()

    def add(name, cells):
        cells = np.unique(np.asarray(cells, dtype=int))
        if used.intersection(cells.tolist()):
            raise CircuitSearchError("A circuit population overlaps another population.")
        groups[name] = cells
        used.update(cells.tolist())
        return cells

    def source(name, targets, excitatory=True, allowed=None, forbidden_targets=None,
               source_width=None):
        target_names = [targets] if isinstance(targets, str) else list(targets)
        target_cells = np.concatenate([groups[k] for k in target_names])
        pool = _available(graph, excitatory, used)
        if allowed is not None:
            pool = np.intersect1d(pool, allowed)
        if forbidden_targets is not None:
            forbidden = np.asarray(forbidden_targets, dtype=int)
            direct = np.asarray(graph.csr[pool][:, forbidden].sum(axis=1)).ravel()
            pool = pool[direct == 0]
        try:
            cells = _cover(graph, target_cells, pool, rng,
                           width if source_width is None else source_width, max_width, minimum)
        except CircuitSearchError as error:
            raise CircuitSearchError(f"{name}: {error}") from error
        add(name, cells)
        links.extend((name, k) for k in target_names)
        return cells

    if kind == "NOT":
        if rates is None:
            raise CircuitSearchError("NOT search requires measured per-neuron baseline rates.")
        candidates = np.flatnonzero((rates >= 30.0) & (rates <= 40.0))
        candidates = candidates[candidates < graph.ne]
        if len(candidates) < width:
            raise CircuitSearchError(
                f"NOT requires {width} excitatory output neurons at 30--40 Hz; "
                f"only {len(candidates)} were measured. Record a longer baseline, "
                "try a different graph seed, or explicitly reduce width."
            )
        add("output", rng.choice(candidates, width, replace=False))
        source("inhibitory", "output", excitatory=False)
        source("input", "inhibitory")
        inputs, outputs = ["input"], ["output"]
        efactor, ifactor = 6.0, 2.0
    elif kind == "SWITCH":
        add("output", rng.choice(graph.ne, width, replace=False))
        source("relay", "output")
        # The three-stage excitatory path obeys the no-shortcut requirement.
        source("signal", "relay", forbidden_targets=groups["output"])
        source("inhibitory", "output", excitatory=False)
        source("control", "inhibitory")
        inputs, outputs = ["signal", "control"], ["output"]
        efactor, ifactor = 10.0, 2.0
    elif kind == "XOR":
        add("output", rng.choice(graph.ne, width, replace=False))
        source("relay_A", "output")
        source("relay_B", "output")
        source("inhibitory_A", "relay_B", excitatory=False)
        source("inhibitory_B", "relay_A", excitatory=False)
        source("input_A", ["relay_A", "inhibitory_A"],
               forbidden_targets=groups["output"])
        source("input_B", ["relay_B", "inhibitory_B"],
               forbidden_targets=groups["output"])
        inputs, outputs = ["input_A", "input_B"], ["output"]
        efactor, ifactor = 10.0, 2.0
    elif kind == "FLIPFLOP":
        # Each excitatory loop is reconstructed as two reciprocally linked groups.
        # The paper does not publish its precise loop subdivision/search algorithm.
        for side in ("A", "B"):
            anchor = add(f"loop_{side}1", rng.choice(_available(graph, True, used),
                                                    width, replace=False))
            allowed = np.flatnonzero(_incoming(graph, anchor) >= minimum)
            source(f"loop_{side}2", f"loop_{side}1", allowed=allowed,
                   source_width=max_width)
            links.append((f"loop_{side}1", f"loop_{side}2"))
        # Inhibition targets one stage of the opposite recurrent loop.
        for active, suppressed in (("A", "B"), ("B", "A")):
            allowed = np.flatnonzero(
                _incoming(graph, groups[f"loop_{active}2"]) >= minimum
            )
            source(f"inhibitory_{active}", f"loop_{suppressed}1",
                   excitatory=False, allowed=allowed)
            links.append((f"loop_{active}2", f"inhibitory_{active}"))
        inputs = ["loop_A1", "loop_B1"]
        outputs = ["loop_A1", "loop_B1"]
        efactor, ifactor = 10.0, 8.0
    else:
        raise ValueError("kind must be NOT, SWITCH, XOR, or FLIPFLOP")
    multipliers = np.ones(len(graph.src), dtype=float)
    degrees, changed = {}, 0
    for pre, post in links:
        counts = _incoming(graph, groups[pre])[groups[post]]
        if np.any(counts < minimum):
            raise CircuitSearchError(f"Incomplete motif: {pre} -> {post}.")
        mask = np.isin(graph.src, groups[pre]) & np.isin(graph.dst, groups[post])
        excitatory = np.all(groups[pre] < graph.ne)
        multipliers[mask] = efactor if excitatory else ifactor
        degrees[f"{pre}->{post}"] = {
            "minimum": int(counts.min()), "mean": float(counts.mean()),
            "maximum": int(counts.max()), "edges": int(mask.sum()),
        }
        changed += int(mask.sum())
    diagnostics = {
        "sizes": {k: len(v) for k, v in groups.items()},
        "total_neurons": len(used), "degree_checks": degrees,
        "modified_existing_edges": changed, "added_edges": 0,
        "excitatory_multiplier": efactor, "inhibitory_multiplier": ifactor,
        "functional_validation": "not yet simulated",
        "search_method": "adaptive greedy set multicover on existing graph edges",
        "size_note": "Population sizes are reconstructed, not fixed to the approximate paper totals.",
        "paper_total_neurons_approx": {"NOT": 60, "SWITCH": None, "XOR": 220,
                                       "FLIPFLOP": 200}[kind],
    }
    return Circuit(kind, groups, links, multipliers, inputs, outputs, diagnostics)


def search_circuit(graph, kind, baseline_rates=None, seed=2005, width=None,
                   max_width=None, max_attempts=40, min_links=3):
    """Find and validate one candidate, or raise an informative search failure.

    NOT defaults to 20 cells per initial group; SWITCH/XOR to 25; FLIPFLOP
    starts with 40-cell loop anchors because closing a random loop is harder.
    Source groups may grow up to ``max_width`` (default 80 for FLIPFLOP,
    otherwise 66). This can produce larger circuits than Fig. 8: notably the
    default flip-flop is typically about 350 cells instead of about 200.
    It never silently relaxes the degree threshold.
    """
    kind = kind.upper().replace("-", "").replace("_", "")
    if kind not in {"NOT", "SWITCH", "XOR", "FLIPFLOP"}:
        raise ValueError("kind must be NOT, SWITCH, XOR, or FLIPFLOP")
    if width is None:
        width = 20 if kind == "NOT" else (40 if kind == "FLIPFLOP" else 25)
    if max_width is None:
        max_width = 80 if kind == "FLIPFLOP" else 66
    if width <= 0 or max_width < width or min_links < 1:
        raise ValueError("Require 0 < width <= max_width and min_links >= 1.")
    rates = None if baseline_rates is None else np.asarray(baseline_rates, dtype=float)
    if rates is not None and rates.shape != (graph.n,):
        raise ValueError("baseline_rates must have one measured rate per network neuron.")
    if kind == "NOT" and rates is None:
        raise CircuitSearchError("Supply measured baseline_rates for the NOT gate search.")
    rng = np.random.default_rng(seed)
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            circuit = _construct(graph, kind, rates, rng, width, max_width, min_links)
            circuit.diagnostics.update(seed=int(seed), attempts=attempt,
                                       min_links=int(min_links), width=int(width),
                                       max_width=int(max_width))
            return circuit
        except CircuitSearchError as error:
            last_error = error
            if kind == "NOT" and "NOT requires" in str(error):
                break
    raise CircuitSearchError(
        f"{kind} candidate search failed on the existing graph. Last reason: {last_error} "
        "No connections were added. Try a new search seed, a larger maximum source "
        "population, or another independently generated graph and report that choice."
    )


def circuit_protocol(circuit, high_hz=100.0, epoch_ms=300):
    """Return 1-ms sampled independent Poisson rates and evaluation epochs.

    Stimulus timing/amplitude is a declared reconstruction; Fig. 8 does not
    specify every timing and input parameter. Truth values are expectations,
    separate from the measured neural output.
    """
    epoch_ms = int(epoch_ms)
    if circuit.kind == "FLIPFLOP":
        rates = np.zeros((1800, 2))
        pulses = [(100, 200, 0), (650, 750, 1), (1200, 1300, 0)]
        for start, stop, channel in pulses:
            rates[start:stop, channel] = high_hz
        epochs = [
            {"start_ms": 300, "stop_ms": 600, "expected": 0, "label": "hold A"},
            {"start_ms": 850, "stop_ms": 1150, "expected": 1, "label": "hold B"},
            {"start_ms": 1400, "stop_ms": 1750, "expected": 0, "label": "hold A again"},
        ]
        return rates, epochs
    if circuit.kind == "NOT":
        states = [(0,), (1,), (0,), (1,)]
        truth = [1, 0, 1, 0]
    else:
        states = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]
        truth = ([0, 1, 0, 0, 0] if circuit.kind == "SWITCH"
                 else [0, 1, 0, 1, 0])
    rates = np.repeat(np.asarray(states, dtype=float) * high_hz, epoch_ms, axis=0)
    epochs = [
        {"start_ms": k * epoch_ms + epoch_ms // 2, "stop_ms": (k + 1) * epoch_ms,
         "inputs": list(state), "expected": truth[k], "label": str(state)}
        for k, state in enumerate(states)
    ]
    return rates, epochs


def evaluate_circuit(circuit, result, epochs, low_hz=None, high_hz=None):
    """Decode settled measured rates; intermediate rates remain unresolved.

    XOR's 40/60 Hz limits follow the description of Fig. 8. NOT uses declared
    10/20 Hz limits because its unstimulated selected output is only 30--40 Hz.
    A memory test requires the intended loop above ``high_hz`` and its opponent
    below ``low_hz`` throughout each 50-ms bin, not merely a correct average.
    """
    if low_hz is None:
        low_hz = 10.0 if circuit.kind == "NOT" else 40.0
    if high_hz is None:
        high_hz = 20.0 if circuit.kind == "NOT" else 60.0
    if high_hz <= low_hz:
        raise ValueError("high_hz must exceed low_hz")
    spike_i = np.asarray(result["spike_i"])
    spike_t = np.asarray(result["spike_t_ms"])
    output_masks = [np.isin(spike_i, ids) for ids in circuit.output_targets]
    rows = []
    for epoch in epochs:
        a, b = epoch["start_ms"], epoch["stop_ms"]
        duration_s = (b - a) / 1000.0
        means = [float(np.count_nonzero(mask & (spike_t >= a) & (spike_t < b)) /
                       (len(ids) * duration_s))
                 for ids, mask in zip(circuit.output_targets, output_masks)]
        row = dict(epoch, output_rates_hz=means)
        if circuit.kind == "FLIPFLOP":
            intended = int(epoch["expected"])
            edges = np.arange(a, b + 1e-9, 50.0)
            if edges[-1] < b:
                edges = np.append(edges, b)
            rates = np.array([
                np.histogram(spike_t[mask], bins=edges)[0] /
                (len(ids) * np.diff(edges) / 1000.0)
                for ids, mask in zip(circuit.output_targets, output_masks)
            ])
            correct = (rates[intended] >= high_hz) & (rates[1 - intended] <= low_hz)
            row.update(observed=int(np.argmax(means)),
                       hold_fraction=float(np.mean(correct)), passed=bool(np.all(correct)))
        else:
            observed = 0 if means[0] <= low_hz else (1 if means[0] >= high_hz else None)
            row.update(observed=observed, passed=bool(observed == epoch["expected"]))
        rows.append(row)
    return {"rows": rows, "all_passed": all(row["passed"] for row in rows),
            "low_hz": float(low_hz), "high_hz": float(high_hz),
            "interpretation": "Measured candidate behavior; no tuning or success is assumed."}


def run_circuit(cfg, graph, circuit, high_hz=100.0, epoch_ms=300,
                input_weight=None, low_hz=None, high_output_hz=None,
                make_figure=True, **run_kwargs):
    """Simulate a candidate and return raw output, protocol, and measured score."""
    from va2005_core import run_network
    rates, epochs = circuit_protocol(circuit, high_hz=high_hz, epoch_ms=epoch_ms)
    result = run_network(
        cfg, graph=graph, duration_ms=len(rates), input_rates=rates,
        input_targets=circuit.input_targets, input_weight=input_weight,
        edge_multipliers=circuit.edge_multipliers, **run_kwargs,
    )
    score = evaluate_circuit(circuit, result, epochs, low_hz, high_output_hz)
    circuit.diagnostics["functional_validation"] = (
        "passed the tested training protocol" if score["all_passed"]
        else "did not pass the tested training protocol")
    figure = plot_circuit_run(circuit, result, rates, score) if make_figure else None
    return {"result": result, "input_rates": rates, "epochs": epochs, "score": score,
            "evaluation": score, "figure": figure}


def plot_circuit_run(circuit, result, input_rates, evaluation):
    """Plot the commanded input rates and measured output populations."""
    import matplotlib.pyplot as plt
    from va2005_core import binned_rates
    figure, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                constrained_layout=True)
    times = np.arange(len(input_rates)) / 1000.0
    for channel, name in enumerate(circuit.input_names):
        axes[0].plot(times, input_rates[:, channel], label=name.replace("_", " "))
    axes[0].set_ylabel("Commanded L0 rate (Hz)")
    axes[0].legend(loc="upper right", ncol=2)
    for name in circuit.output_names:
        t, rate = binned_rates(result, circuit.groups[name], bin_ms=5)
        axes[1].plot(t / 1000.0, rate, lw=1.1, label=name.replace("_", " "))
    for threshold in (evaluation["low_hz"], evaluation["high_hz"]):
        axes[1].axhline(threshold, color="0.45", ls="--", lw=0.8)
    for row in evaluation["rows"]:
        axes[1].axvspan(row["start_ms"] / 1000.0, row["stop_ms"] / 1000.0,
                       color="tab:green" if row["passed"] else "tab:red", alpha=0.07)
    axes[1].set(xlabel="Time after warm-up (s)", ylabel="Measured output rate (Hz)")
    axes[1].legend(loc="upper right", ncol=2)
    figure.suptitle(
        f"{circuit.kind}: {circuit.diagnostics['total_neurons']} existing network cells; "
        f"protocol {'passed' if evaluation['all_passed'] else 'not passed'}"
    )
    return figure


def retune_circuit(graph, circuit, excitatory_multiplier=None, inhibitory_multiplier=None):
    """Return a new candidate with explicit uniform tuning of its selected edges.

    Use a separate validation stimulus/seed after tuning; a passed training
    protocol alone is not evidence that the gate generalizes.
    """
    efactor = (circuit.diagnostics["excitatory_multiplier"] if excitatory_multiplier is None
               else float(excitatory_multiplier))
    ifactor = (circuit.diagnostics["inhibitory_multiplier"] if inhibitory_multiplier is None
               else float(inhibitory_multiplier))
    if min(efactor, ifactor) <= 0:
        raise ValueError("Multipliers must be positive; do not remove graph edges.")
    values = np.ones(len(graph.src), dtype=float)
    for pre, post in circuit.links:
        mask = np.isin(graph.src, circuit.groups[pre]) & np.isin(graph.dst, circuit.groups[post])
        values[mask] = efactor if np.all(circuit.groups[pre] < graph.ne) else ifactor
    diagnostics = dict(circuit.diagnostics, excitatory_multiplier=efactor,
                       inhibitory_multiplier=ifactor, functional_validation="not yet simulated")
    return Circuit(circuit.kind, circuit.groups, circuit.links, values,
                   circuit.input_names, circuit.output_names, diagnostics)


def tune_circuit(cfg, graph, circuit, input_weight=None,
                 excitatory_scales=(0.8, 1.0, 1.2),
                 inhibitory_scales=(0.8, 1.0, 1.2), **run_kwargs):
    """Evaluate every requested weight combination; return JSON-compatible rows.

    Scales multiply the candidate's existing E and I multipliers, so E scale
    1.2 applied to a 10-fold candidate means 12-fold selected synapses. This is
    a training grid, not a held-out validation. All cases share the simulation
    seed; test selected parameters with new seeds and different input timing.
    The function neither changes the graph nor silently picks a winner.
    """
    rows = []
    base_e = circuit.diagnostics["excitatory_multiplier"]
    base_i = circuit.diagnostics["inhibitory_multiplier"]
    for e_scale in excitatory_scales:
        for i_scale in inhibitory_scales:
            tuned = retune_circuit(graph, circuit, base_e * e_scale, base_i * i_scale)
            trial = run_circuit(cfg, graph, tuned, input_weight=input_weight,
                                make_figure=False, **run_kwargs)
            score = trial["score"]
            rows.append({
                "excitatory_scale": float(e_scale), "inhibitory_scale": float(i_scale),
                "excitatory_multiplier": float(base_e * e_scale),
                "inhibitory_multiplier": float(base_i * i_scale),
                "all_passed": bool(score["all_passed"]),
                "passed_epochs": int(sum(row["passed"] for row in score["rows"])),
                "total_epochs": len(score["rows"]), "evaluation": score,
                "status": "training grid; requires independent validation",
            })
    return rows
