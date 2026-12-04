"""Exercise the runnable plasticity pages, saved-run semantics and direct routes."""

from pathlib import Path
from unittest.mock import patch
import csv
import io
import json

import brian2  # Same main-thread initialization as the production launcher.
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from cnt_dashboard.balanced_plasticity import simulate_balanced_plasticity
from cnt_dashboard import plasticity_pages
from cnt_dashboard.navigation import PLASTICITY_ROUTES, parse_route, apply_route


def _page(mode):
    return AppTest.from_string(
        f"from cnt_dashboard.plasticity_pages import render_plasticity\nrender_plasticity({mode!r})"
    ).run(timeout=60)


def _small_run(app, mode):
    app.number_input(key=f"plasticity-{mode}-n_cells").set_value(20)
    app.number_input(key=f"plasticity-{mode}-duration_s").set_value(.1)
    app.number_input(key=f"plasticity-{mode}-probability").set_value(.3)
    app.number_input(key=f"plasticity-{mode}-history_points").set_value(5)
    app.number_input(key=f"plasticity-{mode}-sample_synapses").set_value(3)


@pytest.mark.parametrize("mode", ["stp", "stdp"])
def test_real_run_renders_history_and_downloads_without_autorun(mode):
    with patch("cnt_dashboard.plasticity_pages.simulate_balanced_plasticity",
               wraps=simulate_balanced_plasticity) as simulator:
        app = _page(mode)
        assert not app.exception
        assert simulator.call_count == 0
        _small_run(app, mode)
        if mode == "stp":
            app.selectbox(key="plasticity-stp-background_mode").set_value("kick")
        app.button(key=f"FormSubmitter:plasticity-{mode}-form-Run network").click().run(timeout=90)
        assert not app.exception, app.exception
        assert not app.error, [item.value for item in app.error]
        saved = app.session_state[f"plasticity-result-{mode}"]
        result = saved["result"]
        assert result["configuration"]["experiment"]["mode"] == mode
        assert result["plasticity"]["time_ms"][-1] == 100.
        assert result["plasticity"]["synapse_count"] > 0
        assert len(app.get("download_button")) == 4
        assert len(app.get("plotly_chart")) >= 6
        if mode == "stp":
            assert any(item.label == "EXC firing rate after input ends" for item in app.metric)
        weights = result["plasticity"]["final_weight_uS"].copy()
        # Displaying a changed form must preserve provenance of the completed run.
        app.number_input(key=f"plasticity-{mode}-seed").set_value(42).run(timeout=60)
        assert any("Completed run:" in item.value and "seed 98765" in item.value for item in app.caption)
        assert app.session_state[f"plasticity-result-{mode}"]["requested_config"]["seed"] == 98765
        np.testing.assert_array_equal(weights,
            app.session_state[f"plasticity-result-{mode}"]["result"]["plasticity"]["final_weight_uS"])
        assert simulator.call_count == 1
        assert not app.exception


def test_static_comparison_and_rejected_run_do_not_leave_stale_results():
    app = _page("stdp")
    _small_run(app, "stdp")
    app.checkbox(key="plasticity-stdp-live").uncheck()
    app.checkbox(key="plasticity-stdp-compare").check()
    app.checkbox(key="plasticity-stdp-pruning_enabled").check()
    app.number_input(key="plasticity-stdp-pruning_threshold_fraction").set_value(1.)
    app.number_input(key="plasticity-stdp-pruning_start_ms").set_value(0.)
    app.number_input(key="plasticity-stdp-pruning_grace_ms").set_value(0.)
    app.number_input(key="plasticity-stdp-pruning_interval_ms").set_value(10.)
    app.number_input(key="plasticity-stdp-stdp_eta").set_value(0.)
    with patch.object(plasticity_pages.st, "download_button", wraps=plasticity_pages.st.download_button) as downloads:
        app.button(key="FormSubmitter:plasticity-stdp-form-Run network").click().run(timeout=90)
    assert not app.exception
    assert not app.error, [item.value for item in app.error]
    saved = app.session_state["plasticity-result-stdp"]
    assert saved["control"]["configuration"]["experiment"]["mode"] == "static"
    assert not saved["control"]["configuration"]["experiment"]["pruning_enabled"]
    assert not saved["result"]["pruning"]["final_active"].any()
    assert saved["control"]["pruning"]["final_active"].all()
    assert any("Connectivity and paths" == item.label for item in app.tabs)
    # Exported edge flags distinguish actual pruning from merely zero weights.
    payloads = {call.args[0]: call.args[1] for call in downloads.call_args_list}
    rows = list(csv.DictReader(io.StringIO(payloads["Download connectivity and weight changes · CSV"])))
    ee_rows = [row for row in rows if row["run"] == "plastic" and row["projection"] == "exc2exc"]
    assert ee_rows and all(row["final_active"] == "False" and row["pruned_at_ms"] != "" for row in ee_rows)
    config = json.loads(payloads["Download run configuration · JSON"])
    assert config["connectivity_analysis"]["final_path"] is None
    recordings = np.load(io.BytesIO(payloads["Download histories, traces and weights · NPZ"]), allow_pickle=False)
    assert not recordings["plastic_pruning_final_active"].any()
    assert np.isfinite(recordings["plastic_pruning_pruned_at_ms"]).all()
    assert recordings["plastic_graph_final_out_degree"].sum() == 0
    for name in recordings.files:
        assert recordings[name].dtype != object
    for projection, edges in saved["result"]["connectivity"].items():
        np.testing.assert_array_equal(edges[:, :3], saved["control"]["connectivity"][projection][:, :3])
    # Invalid initial STDP weight is surfaced and the previous result is removed.
    app.number_input(key="plasticity-stdp-stdp_w_max_uS").set_value(.001)
    app.button(key="FormSubmitter:plasticity-stdp-form-Run network").click().run(timeout=60)
    assert not app.exception
    assert any("within the STDP bounds" in item.value for item in app.error)
    assert "plasticity-result-stdp" not in app.session_state


def test_new_routes_select_each_page_without_starting_simulations():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    for lesson, label in PLASTICITY_ROUTES.items():
        route = parse_route({"section": "spiking", "lesson": lesson})
        assert route["tab"] == "Network"
        session = {}
        apply_route(route, session)
        assert session["spiking-network-page"] == label
        with patch("cnt_dashboard.plasticity_pages.simulate_balanced_plasticity") as simulator:
            app = AppTest.from_file(str(app_path))
            app.query_params["section"] = "spiking"
            app.query_params["lesson"] = lesson
            app.run(timeout=90)
            assert not app.exception, app.exception
            assert not app.error, [item.value for item in app.error]
            assert app.selectbox(key="spiking-network-page").value == label
            assert any(item.value == label for item in app.subheader)
            assert simulator.call_count == 0
