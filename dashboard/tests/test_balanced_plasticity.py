"""Numerical contracts for the new COBA plasticity experiments."""

from dataclasses import replace
import json
import brian2 as b
import numpy as np
import pytest
from cnt_dashboard.cells import BRIAN_LOCK, numpy_codegen
from cnt_dashboard.balanced_plasticity import (
    BalancedPlasticityConfig, simulate_balanced_plasticity,
    _synapse_definition, _synapse_namespace, _stp_state,
)


def _isolated_stp(config, times, duration=601.):
    with BRIAN_LOCK, numpy_codegen(b):
        clock = b.Clock(dt=config.dt_ms*b.ms)
        source = b.SpikeGeneratorGroup(1, np.zeros(len(times), dtype=int), np.asarray(times)*b.ms, clock=clock)
        target = b.NeuronGroup(1, "ge : siemens", clock=clock)
        model, pre, post = _synapse_definition(config, "stp")
        synapse = b.Synapses(source, target, model=model, on_pre=pre, on_post=post,
                            namespace=_synapse_namespace(b, config), clock=clock)
        synapse.connect(); synapse.w = config.exc_weight_uS*b.uS; synapse.x = 1
        synapse.u = 0 if config.stp_tau_facil_ms > 0 else config.stp_U
        monitor = b.StateMonitor(synapse, ["x", "u", "release"], record=True, when="end", clock=clock)
        network = b.Network(source, target, synapse, monitor)
        network.run(duration*b.ms, namespace={})
        return {name: np.asarray(getattr(monitor, name)[0]).copy() for name in ("x", "u", "release")}, _stp_state(synapse, duration, config, b)


def _isolated_stdp(config, pre_ms, post_ms, initial_weight=None):
    with BRIAN_LOCK, numpy_codegen(b):
        clock = b.Clock(dt=config.dt_ms*b.ms)
        source = b.SpikeGeneratorGroup(1, [0], [pre_ms]*b.ms, clock=clock)
        target = b.NeuronGroup(1, "ge : siemens", threshold="timestep(t, dt) == post_step", reset="",
                              namespace={"post_step": int(round(post_ms/config.dt_ms))}, clock=clock)
        model, pre, post = _synapse_definition(config, "stdp")
        synapse = b.Synapses(source, target, model=model, on_pre=pre, on_post=post,
                            namespace=_synapse_namespace(b, config), clock=clock)
        synapse.connect(); synapse.w = (config.exc_weight_uS if initial_weight is None else initial_weight)*b.uS
        synapse.delay = config.delay_ms*b.ms
        synapse.pre.order = -1; synapse.post.order = 1
        network = b.Network(source, target, synapse)
        network.run((max(pre_ms, post_ms)+5)*b.ms, namespace={})
        return float(synapse.w[0]/b.uS)


def test_short_term_depression_depletes_then_recovers_and_snapshots_reconstruct_state():
    config = BalancedPlasticityConfig(stp_U=.5, stp_tau_rec_ms=200., stp_tau_facil_ms=0.)
    monitor, state = _isolated_stp(config, [10., 20., 600.])
    first, second, recovered = [monitor["release"][round(t/config.dt_ms)] for t in (10., 20., 600.)]
    assert first == pytest.approx(.5)
    expected_second = .5*(1-.5*np.exp(-10./200.))
    assert second == pytest.approx(expected_second)
    assert second < recovered < first
    # Event-driven x stays at the last event internally; exported x is recovered
    # analytically to the actual observation time, not merely held constant.
    x_at_last = monitor["x"][round(600/config.dt_ms)]
    assert state[0][0] == pytest.approx(1+(x_at_last-1)*np.exp(-1/200))
    assert state[0][0] > x_at_last
    assert state[2][0] == pytest.approx(config.exc_weight_uS*state[0][0]*config.stp_U)
    assert state[3][0] == pytest.approx(config.exc_weight_uS*recovered)


def test_short_term_facilitation_increases_usage_and_first_resting_release_is_U():
    config = BalancedPlasticityConfig(stp_U=.1, stp_tau_rec_ms=1000., stp_tau_facil_ms=500.)
    monitor, state = _isolated_stp(config, [10., 20.], duration=25.)
    first, second = [round(t/config.dt_ms) for t in (10., 20.)]
    assert monitor["release"][first] == pytest.approx(config.stp_U)
    expected_u = .1*np.exp(-10/500)+.1*(1-.1*np.exp(-10/500))
    assert monitor["u"][second] == pytest.approx(expected_u)
    assert monitor["u"][second] > monitor["u"][first]
    assert monitor["release"][second] > monitor["release"][first]
    assert state[1][0] == pytest.approx(expected_u*np.exp(-5/500))
    assert np.all((monitor["x"] >= 0) & (monitor["x"] <= 1))
    assert np.all((monitor["u"] >= 0) & (monitor["u"] <= 1))


def test_stdp_causal_and_anticausal_pairs_match_analytical_arrival_time_rule():
    config = BalancedPlasticityConfig(mode="stdp")
    causal = _isolated_stdp(config, 10., 30.)
    anticausal = _isolated_stdp(config, 30., 10.)
    delta_plus = config.stdp_eta*config.stdp_w_max_uS
    delta_minus = delta_plus*config.stdp_depression_ratio*config.stdp_tau_plus_ms/config.stdp_tau_minus_ms
    assert causal == pytest.approx(config.exc_weight_uS + delta_plus*np.exp(-(30-10-config.delay_ms)/config.stdp_tau_plus_ms))
    assert anticausal == pytest.approx(config.exc_weight_uS - delta_minus*np.exp(-(30+config.delay_ms-10)/config.stdp_tau_minus_ms))
    assert anticausal < config.exc_weight_uS < causal


def test_stdp_bounds_zero_learning_and_coincident_pre_before_post():
    config = BalancedPlasticityConfig(mode="stdp", stdp_eta=.1)
    assert _isolated_stdp(config, 10., 10.2, initial_weight=.01199) == pytest.approx(config.stdp_w_max_uS)
    assert _isolated_stdp(config, 30., 10., initial_weight=.000001) == 0.
    no_learning = replace(config, stdp_eta=0.)
    assert _isolated_stdp(no_learning, 10., 30.) == config.exc_weight_uS
    equal_time = _isolated_stdp(config, 10., 10.2)
    assert equal_time == pytest.approx(config.exc_weight_uS+config.stdp_eta*config.stdp_w_max_uS)


def _small_config(mode="stdp", **changes):
    return replace(BalancedPlasticityConfig(mode=mode, n_cells=40, duration_ms=100., history_points=5), **changes)


def _assert_same_network(a, b_result):
    for name in a["connectivity"]:
        np.testing.assert_array_equal(a["connectivity"][name], b_result["connectivity"][name])
    for name, pop in a["populations"].items():
        other = b_result["populations"][name]
        np.testing.assert_array_equal(pop["time_ms"], other["time_ms"])
        for key in pop["signals"]:
            np.testing.assert_array_equal(pop["signals"][key], other["signals"][key])
        for train, other_train in zip(pop["spikes_ms"], other["spikes_ms"]):
            np.testing.assert_array_equal(train, other_train)
    np.testing.assert_array_equal(a["initial_voltage_mV"], b_result["initial_voltage_mV"])
    np.testing.assert_array_equal(a["background_event_counts"], b_result["background_event_counts"])


@pytest.mark.parametrize("mode", ["stp", "stdp"])
def test_progressive_and_batch_preserve_network_history_and_all_exports(mode):
    config = _small_config(mode)
    plain = simulate_balanced_plasticity(config)
    frames = []
    live = simulate_balanced_plasticity(config, on_update=frames.append)
    assert 0 < frames[0]["elapsed_ms"] < config.duration_ms
    assert frames[-1]["fraction"] == 1
    assert frames[-1]["plasticity"]["time_ms"][-1] == config.duration_ms
    assert [f["fraction"] for f in frames] == sorted(f["fraction"] for f in frames)
    for frame in frames:
        for pop in frame["populations"].values():
            assert np.all(pop["raster"]["time_ms"] < frame["elapsed_ms"])
            assert pop["time_ms"][-1] < frame["elapsed_ms"]
            assert len(pop["raster"]["time_ms"]) <= 5000
            assert len(pop["time_ms"]) <= 2000
    _assert_same_network(plain, live)
    for key in plain["plasticity"]:
        np.testing.assert_array_equal(plain["plasticity"][key], live["plasticity"][key])
    assert plain["configuration"] == live["configuration"]
    json.dumps(live["configuration"], allow_nan=False)


def test_zero_learning_matches_static_and_synaptic_history_maps_to_exported_edges():
    config = _small_config(stdp_eta=0.)
    stdp = simulate_balanced_plasticity(config)
    static = simulate_balanced_plasticity(replace(config, mode="static"))
    _assert_same_network(stdp, static)
    changed = simulate_balanced_plasticity(replace(config, stdp_eta=.005))
    history = changed["plasticity"]
    assert history["time_ms"][0] == 0 and history["time_ms"][-1] == config.duration_ms
    assert history["weight_sample_uS"].shape == (5, config.sample_synapses)
    for column, (projection, index) in enumerate(zip(history["sample_projection"], history["sample_edge_index"])):
        edge = changed["connectivity"][projection][index]
        assert history["sample_pre_cell"][column] == edge[0]
        assert history["sample_post_cell"][column] == edge[1]
        assert history["weight_sample_uS"][0, column] == edge[2]
        assert history["weight_sample_uS"][-1, column] == edge[3]
    np.testing.assert_array_equal(history["initial_weight_uS"], changed["connectivity"]["exc2exc"][:, 2])
    np.testing.assert_array_equal(history["final_weight_uS"], changed["connectivity"]["exc2exc"][:, 3])
    assert np.any(history["final_weight_uS"] != history["initial_weight_uS"])
    assert history["weight_mean_uS"][-1] == pytest.approx(history["final_weight_uS"].mean())
    assert np.all((history["final_weight_uS"] >= 0) & (history["final_weight_uS"] <= config.stdp_w_max_uS))
    for name in ("exc2inh", "inh2exc", "inh2inh"):
        np.testing.assert_array_equal(changed["connectivity"][name][:, 2], changed["connectivity"][name][:, 3])


def test_stp_fixed_weights_and_dynamic_efficacy_with_identical_graph_and_background():
    config = _small_config("stp")
    stp = simulate_balanced_plasticity(config)
    static = simulate_balanced_plasticity(replace(config, mode="static"))
    history = stp["plasticity"]
    np.testing.assert_array_equal(stp["background_event_counts"], static["background_event_counts"])
    np.testing.assert_array_equal(stp["initial_voltage_mV"], static["initial_voltage_mV"])
    for name in stp["connectivity"]:
        np.testing.assert_array_equal(stp["connectivity"][name], static["connectivity"][name])
    np.testing.assert_array_equal(history["initial_weight_uS"], history["final_weight_uS"])
    assert np.all(history["effective_sample_uS"][0] == pytest.approx(config.stp_U*config.exc_weight_uS))
    assert np.any(np.abs(history["effective_sample_uS"][-1] - history["effective_sample_uS"][0]) > 1e-10)
    assert np.all((history["resource_sample"] >= 0) & (history["resource_sample"] <= 1))
    assert np.all((history["utilization_sample"] >= 0) & (history["utilization_sample"] <= 1))


@pytest.mark.parametrize("maximum", [.0007, .0001])
def test_saturation_fraction_uses_native_clipping_bound_without_unit_roundoff(maximum):
    result = simulate_balanced_plasticity(_small_config("stdp", n_cells=20, duration_ms=10.,
        history_points=2, exc_weight_uS=maximum, stdp_w_max_uS=maximum, stdp_eta=0., background_mode="none"))
    assert result["plasticity"]["synapse_count"] > 0
    np.testing.assert_array_equal(result["plasticity"]["fraction_at_max"], [1., 1.])


def test_empty_graph_and_background_off_are_valid_without_invented_activity():
    result = simulate_balanced_plasticity(_small_config("stp", probability=0., background_mode="none"))
    assert result["plasticity"]["synapse_count"] == 0
    assert result["plasticity"]["weight_sample_uS"].shape == (5, 0)
    assert all(value.shape == (0, 5) for value in result["connectivity"].values())
    assert not result["background_event_counts"].any()
    assert all(not len(spikes) for pop in result["populations"].values() for spikes in pop["spikes_ms"])


def test_kick_background_stops_and_longer_run_cannot_add_external_events():
    config = _small_config("static", background_mode="kick", kick_duration_ms=20.)
    short = simulate_balanced_plasticity(config)
    long = simulate_balanced_plasticity(replace(config, duration_ms=150.))
    np.testing.assert_array_equal(short["background_event_counts"], long["background_event_counts"])
    assert short["background_event_counts"].sum() > 0


@pytest.mark.parametrize("changes", [
    {"duration_ms": 100.001}, {"delay_ms": .20001}, {"seed": 2.5}, {"seed": True},
    {"n_cells": 40.5}, {"mode": "unknown"}, {"stp_U": 1.1}, {"stp_tau_rec_ms": 0},
    {"stp_tau_facil_ms": -1}, {"stdp_w_max_uS": .003}, {"stdp_eta": float("nan")},
    {"background_mode": "kick", "kick_duration_ms": 200.}, {"background_rate_hz": 1001.},
    {"n_cells": 4000, "duration_ms": 60000.}, {"n_cells": 4000, "probability": 1.},
])
def test_invalid_or_excessive_runs_are_rejected_before_callbacks(changes):
    frames = []
    with pytest.raises(ValueError):
        simulate_balanced_plasticity(_small_config(**changes), on_update=frames.append)
    assert not frames
