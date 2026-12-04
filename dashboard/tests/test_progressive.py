"""Progressive views must preserve scientific results and represent partial runs."""

import brian2 as b  # Match launch.py's main-thread initialization.
import numpy as np
import pytest
from cnt_dashboard.cells import CELLS, simulate_cell
from cnt_dashboard.protocols import Protocol
from cnt_dashboard.pynn_experiments import NetworkConfig, simulate_network
from cnt_dashboard.navigation import parse_route, apply_route
from cnt_dashboard.timebase import integer_step_count


@pytest.mark.parametrize("model", list(CELLS))
def test_progressive_cell_has_partial_frames_and_preserves_every_recorded_state(model):
    spec = CELLS[model]
    protocol = Protocol(30., spec.dt_ms, 2., 28., spec.amplitude)
    batch = simulate_cell(model, protocol)
    frames = []
    progressive = simulate_cell(model, protocol, on_update=frames.append, max_updates=4)
    assert 0 < frames[0]["elapsed_ms"] < protocol.duration_ms
    assert [frame["fraction"] for frame in frames] == sorted(frame["fraction"] for frame in frames)
    assert frames[-1]["fraction"] == 1
    assert len(frames) == 4
    for frame in frames:
        assert frame["time_ms"][-1] < frame["elapsed_ms"]
        assert np.all(frame["spikes_ms"] < frame["elapsed_ms"])
        assert len(frame["time_ms"]) <= 2000
    np.testing.assert_array_equal(batch["time_ms"], progressive["time_ms"])
    np.testing.assert_array_equal(batch["spikes_ms"], progressive["spikes_ms"])
    for variable in batch["states"]:
        np.testing.assert_array_equal(batch["states"][variable], progressive["states"][variable])
    assert batch["configuration"] == progressive["configuration"]


def test_progressive_network_preserves_seeded_spikes_connectivity_and_analog_recordings():
    import pyNN.brian2 as sim
    cfg = NetworkConfig(n_cells=20, duration_ms=60., dt_ms=.5, probability=.15,
                        n_external=4, external_probability=.6, external_duration_ms=40., seed=73)
    batch = simulate_network(cfg)
    frames = []

    def observe(frame):
        # This is queried while the simulator is actually at this partial time.
        assert sim.get_current_time() == pytest.approx(frame["elapsed_ms"])
        frames.append(frame)

    progressive = simulate_network(cfg, on_update=observe, max_updates=4)
    assert len(frames) == 4 and frames[0]["elapsed_ms"] < cfg.duration_ms
    assert frames[-1]["fraction"] == 1
    for frame in frames:
        for population in frame["populations"].values():
            assert np.all(population["raster"]["time_ms"] < frame["elapsed_ms"])
            if "time_ms" in population:
                assert population["time_ms"][-1] <= frame["elapsed_ms"]
    for projection, connections in batch["connectivity"].items():
        np.testing.assert_array_equal(connections, progressive["connectivity"][projection])
    for name, population in batch["populations"].items():
        other = progressive["populations"][name]
        np.testing.assert_array_equal(population["time_ms"], other["time_ms"])
        for variable, trace in population["signals"].items():
            np.testing.assert_array_equal(trace, other["signals"][variable])
        for spikes, other_spikes in zip(population["spikes_ms"], other["spikes_ms"]):
            np.testing.assert_array_equal(spikes, other_spikes)
    assert batch["configuration"] == progressive["configuration"]


def test_route_choices_are_allowlisted_and_do_not_reset_normal_widget_changes():
    route = parse_route({"section": "spiking", "lesson": "cell", "model": "hh"})
    state = {}
    assert apply_route(route, state)
    assert state["cell-model"] == "hh"
    state["cell-model"] = "lif"
    assert not apply_route(route, state)
    assert state["cell-model"] == "lif"
    assert parse_route({"section": "invalid", "lesson": "../app.py", "model": "hh"})["lesson"] == "cell"
    assert parse_route({"section": "spiking", "lesson": "cell", "model": "os.system"})["model"] == ""
    network = parse_route({"section": "spiking", "lesson": "pynn-network"})
    assert apply_route(network, state)
    assert state["spiking-network-page"] == "PyNN E/I benchmark"


def test_dashboard_deep_links_select_models_and_keep_subsequent_user_edits():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
    app.query_params.update({"section": "spiking", "lesson": "cell", "model": "hh"})
    app.run(timeout=60)
    assert not app.exception and not app.error
    assert app.selectbox(key="cell-model").value == "hh"
    app.selectbox(key="cell-model").select("adex").run(timeout=60)
    assert app.selectbox(key="cell-model").value == "adex"
    app.query_params.update({"section": "large-scale", "lesson": "node", "model": "Linear"})
    app.run(timeout=60)
    assert not app.exception and not app.error
    assert app.selectbox(key="population-model").value == "Linear"
    app.query_params.update({"section": "spiking", "lesson": "pynn-network", "model": ""})
    app.run(timeout=60)
    assert not app.exception and not app.error
    assert app.selectbox(key="spiking-network-page").value == "PyNN E/I benchmark"


@pytest.mark.parametrize("live", [False, True])
def test_fractional_steps_are_rejected_in_both_execution_modes(live):
    frames = []
    callback = frames.append if live else None
    # Default np.isclose formerly accepted 600.001 steps. Brian2 batch then
    # recorded 601 samples while the chunked path rounded down to 600.
    with pytest.raises(ValueError, match="multiple of dt"):
        simulate_cell("lif", Protocol(30.00005, .05, 2., 28., 300.), on_update=callback)
    # At longer durations, relative tolerance accepted an even larger fraction.
    with pytest.raises(ValueError, match="multiple of dt"):
        simulate_network(NetworkConfig(n_cells=10, duration_ms=1000.001, dt_ms=.1), on_update=callback)
    assert not frames


def test_floating_point_multiples_share_the_same_integer_clock():
    assert integer_step_count(.1 + .2, .1) == 3
    duration = 20.1 + .2
    assert integer_step_count(duration, .05) == 406
    protocol = Protocol(duration, .05, 2., 18., 300.)
    batch = simulate_cell("lif", protocol)
    frames = []
    live = simulate_cell("lif", protocol, on_update=frames.append, max_updates=3)
    assert len(batch["time_ms"]) == len(live["time_ms"]) == 406
    np.testing.assert_array_equal(batch["time_ms"], live["time_ms"])
    np.testing.assert_array_equal(batch["states"]["v"], live["states"]["v"])
