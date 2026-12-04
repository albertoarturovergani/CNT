"""Teaching interface for the explicit balanced-network plasticity experiments."""

from dataclasses import asdict, replace
import csv
import io
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .balanced_plasticity import BalancedPlasticityConfig, simulate_balanced_plasticity
from .connectivity_analysis import adjacency_blocks, candidate_path, connectivity_summary
from .navigation import PLASTICITY_ROUTES

COLOURS = {"exc": "#ffb064", "inh": "#c5a3ff"}
SAMPLE_COLOURS = ["#ffb064", "#e78336", "#ffd19d", "#dba3ff", "#f2ce67", "#f48b82"]
GUIDE = "https://github.com/albertoarturovergani/CNT/blob/main/docs/balanced-plasticity.md"


def _style(figure, height=380):
    figure.update_layout(template="plotly_dark", height=height, paper_bgcolor="#21160f",
        plot_bgcolor="#2b1d15", font={"color": "#fff4ea", "size": 14},
        margin={"l": 30, "r": 20, "t": 35, "b": 35}, legend={"orientation": "h"})
    figure.update_xaxes(gridcolor="#513a28")
    figure.update_yaxes(gridcolor="#513a28")
    return figure


def _raster(populations, *, preview=False):
    figure = go.Figure()
    offset = 0
    for name in ("exc", "inh"):
        pop = populations[name]
        if preview:
            times = np.asarray(pop["raster"]["time_ms"])
            cells = np.asarray(pop["raster"]["cell_index"])
        else:
            trains = pop["spikes_ms"]
            times = np.concatenate(trains) if trains else np.array([])
            cells = np.repeat(np.arange(len(trains)), [len(train) for train in trains])
            # Display sampling never changes rate estimates or exported events.
            if len(times) > 12000:
                keep = np.linspace(0, len(times)-1, 12000, dtype=int)
                times, cells = times[keep], cells[keep]
        figure.add_trace(go.Scattergl(x=times/1000., y=cells+offset, mode="markers",
            marker={"size": 3, "color": COLOURS[name]}, name=name.upper()))
        offset += pop["cell_count"]
    figure.update_layout(xaxis_title="Simulated time [s]", yaxis_title="Neuron index (E then I)")
    return _style(figure, 320)


def _rate_data(population, duration_ms):
    # Fixed 20-ms bins except a shorter final bin; all recorded events contribute.
    edges = np.arange(0., duration_ms, 20.)
    edges = np.append(edges, duration_ms)
    trains = population["spikes_ms"]
    events = np.concatenate(trains) if trains else np.array([])
    count = np.histogram(events, bins=edges)[0]
    return (edges[1:]+edges[:-1])/2000., count/population["cell_count"]/(np.diff(edges)/1000.)


def _rate_figure(result, control=None):
    fig = go.Figure()
    for run, label, dash in ((result, "plastic", "solid"), (control, "static", "dot")):
        if run is None:
            continue
        duration = run["configuration"]["experiment"]["duration_ms"]
        for name in ("exc", "inh"):
            times, rate = _rate_data(run["populations"][name], duration)
            fig.add_trace(go.Scatter(x=times, y=rate, mode="lines", name=f"{name.upper()} · {label}",
                line={"color": COLOURS[name], "dash": dash}))
    fig.update_layout(xaxis_title="Simulated time [s]", yaxis_title="Population firing rate [Hz]")
    experiment = result["configuration"]["experiment"]
    if experiment["background_mode"] == "kick":
        fig.add_vline(x=experiment["kick_duration_ms"]/1000., line_dash="dash", line_color="#ffd19d",
                      annotation_text="Background input ends", annotation_position="top right")
    return _style(fig, 320)


def _history_figure(history, mode):
    t = np.asarray(history["time_ms"])/1000.
    fig = go.Figure()
    if mode == "stp":
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["effective_mean_uS"])*1000,
            mode="lines", name="Mean predicted next-arrival amplitude", line={"color": "#ffb064"}))
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["weight_mean_uS"])*1000,
            mode="lines", name="Mean structural weight", line={"color": "#ffd19d", "dash": "dot"}))
    else:
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["weight_p95_uS"])*1000,
            name="95th percentile", line={"width": 0}, showlegend=False))
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["weight_p05_uS"])*1000,
            name="5–95% of synapses", line={"width": 0}, fill="tonexty", fillcolor="rgba(255,176,100,.18)"))
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["weight_mean_uS"])*1000,
            name="Mean", line={"color": "#ffb064"}))
        fig.add_trace(go.Scatter(x=t, y=np.asarray(history["weight_p50_uS"])*1000,
            name="Median", line={"color": "#ffd19d", "dash": "dot"}))
    fig.update_layout(xaxis_title="Simulated time [s]", yaxis_title="Conductance [nS]")
    return _style(fig, 330)


def _sample_label(history, column):
    return (f"{history['sample_projection'][column]} "
            f"{int(history['sample_pre_cell'][column])}→{int(history['sample_post_cell'][column])} "
            f"(edge {int(history['sample_edge_index'][column])})")


def _sample_figure(history, key, ylabel, *, nS=False):
    fig = go.Figure()
    values = np.asarray(history[key]) * (1000. if nS else 1.)
    for i in range(values.shape[1]):
        fig.add_trace(go.Scatter(x=np.asarray(history["time_ms"])/1000., y=values[:, i],
            mode="lines", name=_sample_label(history, i),
            line={"color": SAMPLE_COLOURS[i % len(SAMPLE_COLOURS)], "width": 1.5}))
    fig.update_layout(xaxis_title="Simulated time [s]", yaxis_title=ylabel,
        legend={"orientation": "h", "font": {"size": 12}})
    return _style(fig, 390)


def _live_callback(placeholder, mode, label):
    counter = 0

    def update(frame):
        nonlocal counter
        counter += 1
        with placeholder.container():
            st.progress(float(np.clip(frame["fraction"], 0, 1)), text=
                f"{label}: {frame['elapsed_ms']/1000:g} / {frame['duration_ms']/1000:g} simulated seconds")
            st.plotly_chart(_raster(frame["populations"], preview=True), width="stretch",
                           key=f"plasticity-{mode}-{label}-live-raster-{counter}")
            if frame["plasticity"]["synapse_count"]:
                st.plotly_chart(_history_figure(frame["plasticity"], mode), width="stretch",
                               key=f"plasticity-{mode}-{label}-live-weights-{counter}")
                if mode == "stdp" and "pruned_count" in frame["plasticity"]:
                    st.caption(f"E→E connections retained: {int(frame['plasticity']['active_count'][-1]):,}; "
                               f"pruned: {int(frame['plasticity']['pruned_count'][-1]):,}.")
            else:
                st.caption("No synapses in the tracked projection for this graph.")
            st.caption("Samples computed so far. The same simulation continues between updates; "
                       "display speed depends on computation and is independent of biological time.")
    return update


def _explanation(mode):
    st.write("A conductance-based recurrent E/I network derived from the CNT Vogels–Abbott benchmark. "
             "These are new teaching extensions with a smaller default network and explicit background input.")
    if mode == "stp":
        st.info("Short-term dynamics act on recurrent E→E and E→I synapses. "
                "Resources recover between spikes; release probability can facilitate. Structural weights stay fixed.")
    else:
        st.info("Long-term pair STDP changes recurrent E→E weights as the network fires. "
                "E→I and inhibitory synapses stay fixed. Optional pruning deactivates persistently weak E→E connections. "
                "Compare weight changes, retained connectivity and candidate routes before and after the run.")
    with st.expander("Equations, assumptions and sources"):
        st.latex(r"C_m\dot V=g_L(E_L-V)+g_E(E_E-V)+g_I(E_I-V),\quad \dot g_{E/I}=-g_{E/I}/\tau_{E/I}")
        if mode == "stp":
            st.latex(r"\dot x=(1-x)/\tau_{rec},\quad\dot u=-u/\tau_{facil}")
            st.latex(r"u^+=u^-+U(1-u^-),\quad r=u^+x^-,\quad g_E\leftarrow g_E+wr,\quad x^+=x^--r")
            st.caption("With facilitation enabled, the resting state x=1 and u=0 gives a first release of U·w. "
                       "With facilitation disabled, u=U throughout and the first release is also U·w. A static synapse releases its full w. "
                       "The predicted next-arrival amplitude includes the hypothetical facilitation update; "
                       "it describes the synapse's current state, not an extra simulated spike.")
            st.markdown("Tsodyks M.V., Markram H. (1997). *The neural code between neocortical pyramidal neurons depends "
                        "on neurotransmitter release probability*. [Publication](https://doi.org/10.1073/pnas.94.2.719).\n\n"
                        "Tsodyks M., Pawelzik K., Markram H. (1998). *Neural networks with dynamic synapses*. "
                        "[Publication](https://doi.org/10.1162/089976698300017502).")
        else:
            st.latex(r"\dot a_{pre}=-a_{pre}/\tau_+,\qquad\dot a_{post}=-a_{post}/\tau_-")
            st.latex(r"\text{pre arrival: }a_{pre}\leftarrow a_{pre}+\eta w_{max},\quad w\leftarrow\mathrm{clip}(w+a_{post},0,w_{max})")
            st.latex(r"\text{post spike: }a_{post}\leftarrow a_{post}-\eta\rho(\tau_+/\tau_-)w_{max},\quad w\leftarrow\mathrm{clip}(w+a_{pre},0,w_{max})")
            st.caption("Additive all-to-all spike-pair learning with axonal presynaptic arrival timing. "
                       "η controls update size; ρ controls relative depression area. Weights can reach their bounds. "
                       "There is no homeostatic rule guaranteeing a balanced, stable or memory-forming network. "
                       "Long-term describes the persistent weight change; seconds on the time axis remain simulated seconds.")
            st.caption("Pruning is a separate teaching rule: after warm-up, an edge at or below a fraction of its initial "
                       "weight at consecutive pruning checks for the selected persistence period is deactivated. "
                       "It cannot transmit or strengthen again in this run. A zero STDP weight alone is still a retained edge "
                       "and can grow again when pruning is disabled. This rule is not a validated model of biological elimination.")
            st.markdown("Song S., Miller K.D., Abbott L.F. (2000). *Competitive Hebbian learning through "
                        "spike-timing-dependent synaptic plasticity*. [Publication](https://doi.org/10.1038/78829).\n\n"
                        "[Brian2 implementation reference](https://brian2.readthedocs.io/en/2.10.1/examples/synapses.STDP.html).")
        st.markdown("Vogels T.P., Abbott L.F. (2005). *Signal propagation and logic gating in networks of "
                    "integrate-and-fire neurons*. [Publication](https://doi.org/10.1523/JNEUROSCI.3508-05.2005).")
        st.markdown(f"[Protocol, numerical limits and export definitions]({GUIDE})")
        st.caption("The stationary setting provides unstructured Poisson background throughout the run. "
                   "Use an initial kick to test whether recurrent activity persists after input ends; it may decay. "
                   "Changing neuron count or connectivity probability changes in-degree and can change the regime.")


def _controls(mode):
    defaults = asdict(BalancedPlasticityConfig(mode=mode))
    values = dict(defaults)
    key = f"plasticity-{mode}"
    with st.form(f"{key}-form"):
        values["n_cells"] = st.number_input("Neurons", min_value=20, max_value=4000,
            value=defaults["n_cells"], step=10, key=f"{key}-n_cells")
        duration = st.number_input("Simulated duration [s]", min_value=.1, max_value=60.,
            value=defaults["duration_ms"]/1000., step=1., format="%.2f", key=f"{key}-duration_s")
        values["duration_ms"] = duration*1000.
        values["dt_ms"] = st.selectbox("Integration step [ms]", [.1, .05, .2], key=f"{key}-dt_ms",
            help="The background rate × dt must be at most 0.1. At dt=0.2 ms, use a background rate no higher than 500 Hz.")
        values["probability"] = st.number_input("Connection probability", min_value=0., max_value=.5,
            value=defaults["probability"], step=.01, format="%.3f", key=f"{key}-probability")
        background_labels = {"stationary": "Stationary unstructured background", "kick": "Initial kick, then no input", "none": "No external input"}
        values["background_mode"] = st.selectbox("Background input", list(background_labels),
            format_func=background_labels.get, key=f"{key}-background_mode")
        with st.expander("Background and fixed synaptic weights"):
            for name, label, maximum in [
                ("background_rate_hz", "Poisson background per neuron [Hz]", 5000.),
                ("background_weight_uS", "External synaptic weight [uS]", .2),
                ("kick_duration_ms", "Kick duration [ms]", 1000.),
                ("exc_weight_uS", "Excitatory structural weight [uS]", .2),
                ("inh_weight_uS", "Inhibitory weight [uS]", .2),
            ]:
                values[name] = st.number_input(label, min_value=0., max_value=maximum,
                    value=float(defaults[name]), format="%.5f", key=f"{key}-{name}")
            values["seed"] = st.number_input("Random seed", min_value=0, max_value=2**32-1,
                value=defaults["seed"], step=1, key=f"{key}-seed")
            values["delay_ms"] = st.number_input("Synaptic delay [ms]", min_value=.05, max_value=20.,
                value=float(defaults["delay_ms"]), step=.1, format="%.2f", key=f"{key}-delay_ms",
                help="Choose a delay at least as large as dt, and an exact multiple of dt.")
        if mode == "stp":
            st.markdown("**Short-term synaptic dynamics**")
            values["stp_U"] = st.number_input("Release increment U", min_value=.001, max_value=1.,
                value=defaults["stp_U"], step=.05, format="%.3f", key=f"{key}-stp_U")
            values["stp_tau_rec_ms"] = st.number_input("Resource recovery τrec [ms]", min_value=.1,
                max_value=5000., value=float(defaults["stp_tau_rec_ms"]), key=f"{key}-stp_tau_rec_ms")
            values["stp_tau_facil_ms"] = st.number_input("Facilitation τfacil [ms] · 0 disables", min_value=0.,
                max_value=5000., value=float(defaults["stp_tau_facil_ms"]), key=f"{key}-stp_tau_facil_ms")
        else:
            st.markdown("**Persistent synaptic weight changes**")
            for name, label, lo, hi, step in [
                ("stdp_eta", "Learning rate η", 0., .1, .001),
                ("stdp_depression_ratio", "Depression / potentiation area ρ", 0., 5., .05),
                ("stdp_tau_plus_ms", "Potentiation trace τ+ [ms]", .1, 200., 1.),
                ("stdp_tau_minus_ms", "Depression trace τ− [ms]", .1, 200., 1.),
                ("stdp_w_max_uS", "Maximum E→E weight [uS]", .00001, .2, .001),
            ]:
                values[name] = st.number_input(label, min_value=lo, max_value=hi,
                    value=float(defaults[name]), step=step, format="%.5f", key=f"{key}-{name}")
            with st.expander("Activity-dependent pruning", expanded=True):
                values["pruning_enabled"] = st.checkbox("Prune persistently weak E→E synapses", value=False,
                    key=f"{key}-pruning_enabled", help="Enable explicit removal from the simulated active graph. "
                    "Removed connections stay inactive for the rest of this run.")
                values["pruning_threshold_fraction"] = st.number_input("Weak-weight threshold / initial weight",
                    min_value=0., max_value=1., value=float(defaults["pruning_threshold_fraction"]), step=.05,
                    format="%.2f", key=f"{key}-pruning_threshold_fraction")
                values["pruning_start_ms"] = st.number_input("Pruning warm-up [ms]", min_value=0., max_value=60000.,
                    value=float(defaults["pruning_start_ms"]), step=100., key=f"{key}-pruning_start_ms")
                values["pruning_grace_ms"] = st.number_input("Weak-weight persistence [ms]", min_value=0., max_value=60000.,
                    value=float(defaults["pruning_grace_ms"]), step=100., key=f"{key}-pruning_grace_ms")
                values["pruning_interval_ms"] = st.number_input("Pruning check interval [ms]", min_value=.2,
                    max_value=60000., value=float(defaults["pruning_interval_ms"]), step=10.,
                    key=f"{key}-pruning_interval_ms")
                st.caption("For a first 5-second experiment, enable pruning with threshold 0.25, warm-up 1000 ms, "
                           "persistence 500 ms and checks every 100 ms. These are exploratory settings; pruning may "
                           "be absent for some seeds or activity regimes. Checks observe sampled persistence; "
                           "a recovery between checks is not observed. Recording checkpoints do not change this schedule.")
        with st.expander("Synaptic recording"):
            values["history_points"] = st.number_input("History checkpoints", min_value=2, max_value=201,
                value=defaults["history_points"], step=1, key=f"{key}-history_points",
                help="Includes initial and final states. Fewer checkpoints reduce recording overhead.")
            values["sample_synapses"] = st.number_input("Individual synapses to display", min_value=1, max_value=32,
                value=defaults["sample_synapses"], step=1, key=f"{key}-sample_synapses")
        live = st.checkbox("Show dynamics during integration", value=True, key=f"{key}-live")
        compare = st.checkbox("Also run a static control", value=False, key=f"{key}-compare",
            help="Repeats the same graph, initial voltages and background random stream with fixed synapses. "
                 "This adds a second simulation. Static excitatory synapses release the full structural weight.")
        submitted = st.form_submit_button("Run network", type="primary")
    st.caption("The backend checks connectivity, duration and recording budgets before starting. "
               "Longer runs may require fewer neurons or connections.")
    return BalancedPlasticityConfig(**values), live, compare, submitted


def _downloads(result, control, mode, analysis=None):
    config = {"experiment": result["configuration"]}
    if control is not None:
        config["static_control"] = control["configuration"]
    if analysis is not None:
        config["connectivity_analysis"] = {key: value for key, value in analysis.items() if key != "per_neuron"}
    st.download_button("Download run configuration · JSON", json.dumps(config, indent=2),
        f"cnt_balance_{mode}_configuration.json", "application/json", key=f"{mode}-plasticity-json")
    edge_buffer = io.StringIO(); writer = csv.writer(edge_buffer)
    writer.writerow(["run", "projection", "edge_index", "pre_cell", "post_cell", "initial_weight_uS", "final_weight_uS", "delay_ms",
                     "initial_active", "final_active", "pruned_at_ms"])
    data = {}
    spikes_buffer = io.StringIO(); spikes_writer = csv.writer(spikes_buffer)
    spikes_writer.writerow(["run", "population", "cell_index", "time_ms"])
    for run, name in ((result, "plastic"), (control, "static")):
        if run is None:
            continue
        for projection, edges in run["connectivity"].items():
            pruning = run.get("pruning", {}) if projection == "exc2exc" else {}
            before_active = np.asarray(pruning.get("initial_active", np.ones(len(edges), bool)))
            after_active = np.asarray(pruning.get("final_active", np.ones(len(edges), bool)))
            removed_at = np.asarray(pruning.get("pruned_at_ms", np.full(len(edges), np.nan)))
            writer.writerows((name, projection, i, int(pre), int(post), before, after, delay,
                              bool(before_active[i]), bool(after_active[i]),
                              float(removed_at[i]) if np.isfinite(removed_at[i]) else "")
                for i, (pre, post, before, after, delay) in enumerate(edges))
            data[f"{name}_connections_{projection}"] = edges
        for pop_name, pop in run["populations"].items():
            data[f"{name}_{pop_name}_time_ms"] = pop["time_ms"]
            data[f"{name}_{pop_name}_recorded_indices"] = pop["recorded_indices"]
            for variable, values in pop["signals"].items():
                data[f"{name}_{pop_name}_{variable}"] = values
            for cell, times in enumerate(pop["spikes_ms"]):
                spikes_writer.writerows((name, pop_name, cell, time) for time in times)
        for key, values in run["plasticity"].items():
            data[f"{name}_history_{key}"] = np.asarray(values)
        for key, values in run.get("pruning", {}).items():
            data[f"{name}_pruning_{key}"] = np.asarray(values)
        data[f"{name}_initial_voltage_mV"] = run["initial_voltage_mV"]
        data[f"{name}_background_event_counts"] = run["background_event_counts"]
    data["configuration_json"] = np.asarray(json.dumps(config))
    if analysis is not None:
        for key, values in analysis["per_neuron"].items():
            data[f"plastic_graph_{key}"] = np.asarray(values)
    data["connection_columns"] = np.asarray(["pre_cell", "post_cell", "initial_weight_uS", "final_weight_uS", "delay_ms"])
    buf = io.BytesIO(); np.savez_compressed(buf, **data)
    st.download_button("Download connectivity and weight changes · CSV", edge_buffer.getvalue(),
        f"cnt_balance_{mode}_weights.csv", "text/csv", key=f"{mode}-plasticity-edges")
    st.download_button("Download spike events · CSV", spikes_buffer.getvalue(),
        f"cnt_balance_{mode}_spikes.csv", "text/csv", key=f"{mode}-plasticity-spikes")
    st.download_button("Download histories, traces and weights · NPZ", buf.getvalue(),
        f"cnt_balance_{mode}_recordings.npz", "application/octet-stream", key=f"{mode}-plasticity-npz")
    st.caption("The NPZ contains the sampled synapse identifiers and histories, statistics across the full plastic "
               "projection, every initial/final edge weight, active-edge masks, pruning times, and the recorded analog traces. "
               "A blank pruning time in the edge CSV means the connection was retained. Spike CSV includes every recorded network event.")
    st.json(config, expanded=False)


def _synaptic_results(result, mode):
    history = result["plasticity"]
    st.write(f"Scope: {history['scope']}. Synapses included: {history['synapse_count']:,}.")
    if not history["synapse_count"]:
        st.info("This graph contains no synapses in the selected plastic projection. Increase size or connection probability.")
        return
    st.plotly_chart(_history_figure(history, mode), width="stretch", key=f"{mode}-weight-summary")
    if mode == "stp":
        st.caption("Structural w is fixed. The next-arrival conductance is reconstructed at each checkpoint "
                   "from resource recovery and facilitation, including the release update that a new spike would trigger.")
        st.plotly_chart(_sample_figure(history, "resource_sample", "Available resources x"),
            width="stretch", key="stp-resources")
        st.plotly_chart(_sample_figure(history, "utilization_sample", "Utilization u before a new arrival"),
            width="stretch", key="stp-utilization")
        st.plotly_chart(_sample_figure(history, "effective_sample_uS", "Predicted next-arrival conductance [nS]", nS=True),
            width="stretch", key="stp-effective")
        with st.expander("Most recent actual release of each sampled synapse"):
            st.plotly_chart(_sample_figure(history, "last_release_sample_uS", "Last actual release [nS]", nS=True),
                width="stretch", key="stp-last-release")
            st.caption("Each value is held until that synapse receives its next presynaptic spike. "
                       "Before its first arrival the recorded release is zero.")
    else:
        st.caption("The shaded band is the 5th–95th percentile across all E→E synapses at each checkpoint. "
                   "It describes the weight distribution, not uncertainty in the mean. "
                   "Statistics retain the initial edge set; a pruned edge contributes zero weight.")
        st.plotly_chart(_sample_figure(history, "weight_sample_uS", "Synaptic weight [nS]", nS=True),
            width="stretch", key="stdp-sample-weights")
        initial = np.asarray(history["initial_weight_uS"])*1000.
        final = np.asarray(history["final_weight_uS"])*1000.
        wmax = result["configuration"]["experiment"]["stdp_w_max_uS"]*1000.
        bins = np.linspace(0, wmax, 41)
        hist = go.Figure()
        for values, label, colour in ((initial, "Initial", "#ffd19d"), (final, "Final", "#e78336")):
            counts = np.histogram(values, bins=bins)[0]
            hist.add_trace(go.Bar(x=(bins[1:]+bins[:-1])/2, y=counts, name=label, opacity=.65, marker_color=colour))
        hist.update_layout(barmode="overlay", xaxis_title="E→E weight [nS]", yaxis_title="Synapse count")
        st.plotly_chart(_style(hist, 300), width="stretch", key="stdp-weight-histogram")
        selection = np.linspace(0, len(initial)-1, min(len(initial), 3000), dtype=int)
        scatter = go.Figure(go.Scattergl(x=initial[selection], y=final[selection], mode="markers",
            marker={"size": 4, "color": "#ffb064", "opacity": .5}, name="Synapses"))
        scatter.add_trace(go.Scatter(x=[0, wmax], y=[0, wmax], mode="lines", line={"dash": "dot", "color": "#c5a3ff"}, name="Unchanged"))
        scatter.update_layout(xaxis_title="Initial weight [nS]", yaxis_title="Final weight [nS]")
        st.plotly_chart(_style(scatter, 300), width="stretch", key="stdp-initial-final")
        saturation = go.Figure()
        for field, label in (("fraction_at_min", "At zero"), ("fraction_at_max", "At maximum")):
            saturation.add_trace(go.Scatter(x=np.asarray(history["time_ms"])/1000., y=100*np.asarray(history[field]), name=label))
        saturation.update_layout(xaxis_title="Simulated time [s]", yaxis_title="Synapses at bound [%]")
        st.plotly_chart(_style(saturation, 280), width="stretch", key="stdp-saturation")
        st.caption("The histogram uses every plastic synapse; the initial/final scatter shows at most 3,000 edges. "
                   "All initial/final weights are available in the downloads.")


def _connectivity_results(result):
    edges = np.asarray(result["connectivity"]["exc2exc"])
    n_cells = int(result["populations"]["exc"]["cell_count"])
    pruning = result.get("pruning", {})
    active = np.asarray(pruning.get("final_active", np.ones(len(edges), bool)))
    summary = connectivity_summary(edges, n_cells, active)
    metrics = st.columns(3)
    metrics[0].metric("Initial E→E connections", f"{summary['initial_edge_count']:,}")
    metrics[1].metric("Retained E→E connections", f"{summary['final_edge_count']:,}")
    metrics[2].metric("Pruned E→E connections", f"{summary['pruned_edge_count']:,}")
    st.caption(f"Directed E→E density: {100*summary['initial_density']:.2f}% → {100*summary['final_density']:.2f}%. "
               f"Retained edges with a zero final weight: {summary['retained_zero_weight_count']:,}. "
               "Only explicitly deactivated connections count as pruned; a zero weight alone does not remove an edge.")
    if pruning.get("enabled", False):
        retention = go.Figure()
        for field, label, colour in (("active_count", "Retained", "#ffb064"), ("pruned_count", "Pruned", "#c5a3ff")):
            retention.add_trace(go.Scatter(x=np.asarray(pruning["time_ms"])/1000., y=pruning[field],
                name=label, mode="lines", line={"color": colour, "shape": "hv"}))
        retention.update_layout(xaxis_title="Simulated time [s]", yaxis_title="E→E connection count")
        st.plotly_chart(_style(retention, 270), width="stretch", key="stdp-pruning-history")
    else:
        st.info("Pruning was disabled for this run. STDP may change weights, while the initial set of connections is retained.")

    matrices = adjacency_blocks(edges, n_cells, active)
    adjacency = make_subplots(rows=1, cols=2, subplot_titles=["Initial", "Final"])
    ceiling = max(float(matrices["initial"].max()), float(matrices["final"].max()))*1000.
    for column, stage in enumerate(("initial", "final"), 1):
        adjacency.add_trace(go.Heatmap(z=matrices[stage]*1000., x=matrices["labels"], y=matrices["labels"],
            coloraxis="coloraxis", hovertemplate="Pre %{y} → post %{x}<br>Mean weight: %{z:.5f} nS<extra></extra>"),
            row=1, col=column)
        shown = np.arange(0, len(matrices["labels"]), max(1, len(matrices["labels"])//5))
        ticks = [matrices["labels"][index] for index in shown]
        adjacency.update_xaxes(title_text="Postsynaptic neuron / group", tickmode="array", tickvals=ticks,
                              row=1, col=column)
        adjacency.update_yaxes(title_text="Presynaptic neuron / group", tickmode="array", tickvals=ticks,
                              autorange="reversed", row=1, col=column)
    adjacency.update_layout(coloraxis={"cmin": 0., "cmax": ceiling or 1.,
        "colorscale": [[0., "#2b1d15"], [.3, "#9b4b17"], [.7, "#f59b4e"], [1., "#ffe2b7"]],
        "colorbar": {"title": {"text": "nS"}, "thickness": 12}})
    st.plotly_chart(_style(adjacency, 410), width="stretch", key="stdp-adjacency")
    st.caption("Same neuron ordering and colour scale before and after the run. "
               + ("Each bin contains a contiguous group of neuron IDs; colour is mean conductance per possible directed pair "
                  "in that bin, including absent edges as zero and excluding autapses. " if matrices["binned"] else
                  "Each square is one directed neuron pair; absent and pruned edges have zero conductance. ")
               + "Grouping is only a display operation; all connections enter the metrics and downloads.")

    direction = st.selectbox("Per-neuron connectivity", ["out", "in"],
        format_func=lambda value: "Outgoing connections" if value == "out" else "Incoming connections", key="stdp-graph-direction")
    degrees = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=["Number of retained connections", "Sum of synaptic conductance"])
    for stage, colour, dash in (("initial", "#ffd19d", "dot"), ("final", "#e78336", "solid")):
        for row, quantity in ((1, "degree"), (2, "strength_uS")):
            y = summary[f"{stage}_{direction}_{quantity}"] * (1000. if row == 2 else 1.)
            degrees.add_trace(go.Scattergl(x=summary["cell_index"], y=y, mode="lines", name=stage.title(),
                legendgroup=stage, showlegend=row == 1, line={"color": colour, "dash": dash}), row=row, col=1)
    degrees.update_yaxes(title_text="Degree", row=1, col=1)
    degrees.update_yaxes(title_text="Strength [nS]", row=2, col=1)
    degrees.update_xaxes(title_text="Excitatory neuron index", row=2, col=1)
    st.plotly_chart(_style(degrees, 420), width="stretch", key="stdp-degree-strength")
    st.caption("Degree counts retained edges, including zero-weight edges. Strength sums their conductances. "
               "The full per-neuron table is included in the NPZ export.")

    st.markdown("**Weight-derived candidate route**")
    st.write("Choose a source and target excitatory neuron to compare a directed route before and after plasticity. "
             "The calculation minimizes the sum of inverse conductances along the route, favoring fewer or stronger connections.")
    selectors = st.columns(2)
    source = int(selectors[0].number_input("Source E neuron", min_value=0, max_value=n_cells-1,
        value=0, step=1, key="stdp-path-source"))
    target = int(selectors[1].number_input("Target E neuron", min_value=0, max_value=n_cells-1,
        value=n_cells-1, step=1, key="stdp-path-target"))
    routes = {stage: candidate_path(edges, n_cells, source, target, active, initial=stage == "initial")
              for stage in ("initial", "final")}
    for column, stage in zip(st.columns(2), ("initial", "final")):
        with column:
            st.markdown(f"**{stage.title()} graph**")
            route = routes[stage]
            if route is None:
                st.info("No directed route with positive weights connects these neurons.")
            elif not route["edge_indices"]:
                st.caption("Source equals target: a zero-edge route with cost zero.")
            else:
                st.write(" → ".join(map(str, route["nodes"])))
                st.caption(f"{len(route['edge_indices'])} synapses · cost {route['cost_inverse_nS']:.4g} nS⁻¹ · "
                           f"weakest edge {1000*route['bottleneck_uS']:.3g} nS · "
                           f"sum of axonal delays {route['total_delay_ms']:.3g} ms")
                st.dataframe({"Edge index": route["edge_indices"], "Pre E neuron": route["nodes"][:-1],
                    "Post E neuron": route["nodes"][1:], "Weight [nS]": np.asarray(route["weights_uS"])*1000.},
                    hide_index=True, width="stretch")
    st.caption("This is a graph analysis of positive, active E→E weights. It does not show measured spike propagation, "
               "information flow or learned memory. Inhibition, firing state and coincidence can prevent transmission "
               "even along a strong route. The summed axonal delay excludes integration and refractory delays.")
    return {"scope": "exc2exc", "source_cell": source, "target_cell": target,
            "path_cost": "sum(1 / edge_conductance_nS)", "initial_path": routes["initial"], "final_path": routes["final"],
            "heatmap_max_bins": 160,
            "summary": {key: value for key, value in summary.items() if not isinstance(value, np.ndarray)},
            "per_neuron": {key: value for key, value in summary.items() if isinstance(value, np.ndarray)}}


def _results(result, control, mode):
    experiment = result["configuration"]["experiment"]
    history = result["plasticity"]
    columns = st.columns(3)
    for column, name in zip(columns[:2], ("exc", "inh")):
        pop = result["populations"][name]
        rate = sum(map(len, pop["spikes_ms"]))/pop["cell_count"]/(experiment["duration_ms"]/1000.)
        column.metric(f"{name.upper()} average firing rate", f"{rate:.2f} Hz")
    if mode == "stdp":
        change = np.asarray(history["final_weight_uS"])-np.asarray(history["initial_weight_uS"])
        columns[2].metric("Mean E→E weight change", f"{change.mean()*1000:+.4f} nS" if len(change) else "No synapses")
    else:
        columns[2].metric("Dynamic excitatory synapses", f"{history['synapse_count']:,}")
    names = ["Network activity", "Synaptic dynamics"]
    if mode == "stdp":
        names.append("Connectivity and paths")
    names.extend(["Static comparison", "Downloads and run configuration"])
    tabs = dict(zip(names, st.tabs(names)))
    activity, synapses = tabs["Network activity"], tabs["Synaptic dynamics"]
    comparison, exports = tabs["Static comparison"], tabs["Downloads and run configuration"]
    with activity:
        raster = _raster(result["populations"])
        if experiment["background_mode"] == "kick":
            raster.add_vline(x=experiment["kick_duration_ms"]/1000., line_dash="dash", line_color="#ffd19d",
                            annotation_text="Background input ends", annotation_position="top right")
            remaining_ms = experiment["duration_ms"] - experiment["kick_duration_ms"]
            if remaining_ms > 0:
                for column, name in zip(st.columns(2), ("exc", "inh")):
                    pop = result["populations"][name]
                    spikes_after = sum(np.count_nonzero(train >= experiment["kick_duration_ms"]) for train in pop["spikes_ms"])
                    column.metric(f"{name.upper()} firing rate after input ends",
                                  f"{spikes_after/pop['cell_count']/(remaining_ms/1000.):.2f} Hz")
                st.caption("Post-kick averages include the entire interval after input ends. Check the raster and rate trace "
                           "to distinguish persistent activity from a transient followed by silence.")
            else:
                st.caption("The kick ends at the simulation boundary; this run has no interval without background input.")
        elif experiment["background_mode"] == "stationary":
            st.caption("Unstructured Poisson background remains active throughout this run. "
                       "The network receives ongoing external drive without a task-specific stimulus.")
        else:
            st.caption("There is no external input. Initial voltages are below threshold and synaptic conductances start at zero; "
                       "this protocol may remain silent.")
        st.plotly_chart(raster, width="stretch", key=f"{mode}-raster")
        st.caption("The raster displays up to 12,000 events per population. Population rates and downloads use every event.")
        st.plotly_chart(_rate_figure(result), width="stretch", key=f"{mode}-rates")
        traces = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["E neuron 0", "I neuron 0"])
        for row, name in enumerate(("exc", "inh"), 1):
            pop = result["populations"][name]
            traces.add_trace(go.Scatter(x=pop["time_ms"]/1000., y=pop["signals"]["v"][:, 0],
                name=name.upper(), line={"color": COLOURS[name]}), row=row, col=1)
            traces.update_yaxes(title_text="V [mV]", row=row, col=1)
        traces.update_xaxes(title_text="Simulated time [s]", row=2, col=1)
        st.plotly_chart(_style(traces, 370), width="stretch", key=f"{mode}-voltage")
    with synapses:
        _synaptic_results(result, mode)
    analysis = None
    if mode == "stdp":
        with tabs["Connectivity and paths"]:
            analysis = _connectivity_results(result)
    with comparison:
        if control is None:
            st.info("Select ‘Also run a static control’ and run the experiment to compare activity on the same initial graph.")
        else:
            st.plotly_chart(_rate_figure(result, control), width="stretch", key=f"{mode}-control-rates")
            st.caption("Same graph, initial voltages and background random stream. The control keeps all structural weights "
                       "fixed, retains every initial connection and uses its full conductance on each arrival. "
                       "E/I trajectories may diverge once transmission changes.")
            if mode == "stp":
                st.caption("STP begins with resting efficacy U·w, whereas this static control begins with w. "
                           "The comparison therefore includes both that initial release scaling and its subsequent dynamics.")
    with exports:
        _downloads(result, control, mode, analysis)


def render_plasticity(mode):
    if mode not in {"stp", "stdp"}:
        raise ValueError("Unknown balanced-network plasticity page.")
    st.subheader(PLASTICITY_ROUTES[f"balance-{mode}"])
    _explanation(mode)
    controls, output = st.columns([1, 2.5], gap="large")
    with controls:
        config, live, compare, submitted = _controls(mode)
    key = f"plasticity-result-{mode}"
    with output:
        preview = st.empty()
        if submitted:
            st.session_state.pop(key, None)
            try:
                with st.spinner("Integrating the recurrent network…"):
                    result = simulate_balanced_plasticity(config,
                        on_update=_live_callback(preview, mode, "Plastic network") if live else None)
                    control = simulate_balanced_plasticity(replace(config, mode="static", pruning_enabled=False),
                        on_update=_live_callback(preview, "static", "Static control") if live and compare else None) if compare else None
                st.session_state[key] = {"result": result, "control": control, "requested_config": asdict(config)}
            except Exception as error:
                st.error(f"Simulation could not complete: {error}")
            finally:
                preview.empty()
        if key in st.session_state:
            saved = st.session_state[key]
            if saved["requested_config"] != asdict(config):
                st.info("The controls have changed. The displayed result still belongs to the saved run; submit a new run to apply changes.")
            exp = saved["result"]["configuration"]["experiment"]
            st.caption(f"Completed run: {exp['n_cells']} neurons · {exp['duration_ms']/1000:g} simulated seconds · "
                       f"background {exp['background_mode']} · seed {exp['seed']}. "
                       "Form changes apply when Run network is submitted.")
            _results(saved["result"], saved["control"], mode)
        elif not submitted:
            st.info("Choose a protocol and press Run network. The plots will show computed network activity and synaptic evolution.")
