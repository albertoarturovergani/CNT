"""Diagnostics for the Brian2 reconstruction of Vogels & Abbott (2005).

All public functions consume plain arrays returned by ``va2005_core``. Times
are in milliseconds, voltages in millivolts, and conductances are normalized
by the resting membrane conductance (10 nS). No simulation is run on import.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


LAYER_COLORS = ["#cf4446", "#31965a", "#d2ac28", "#3958a5", "#e88832", "#42a7bf"]
INPUT_COLOR = "#7868b4"


def binned_population_rate(spike_i, spike_t_ms, neuron_ids, duration_ms, bin_ms=5.0):
    """Return bin centres and spikes/(neurons * actual bin duration), in Hz.

    A partial final bin is normalized by its actual width. Events at the
    right endpoint of the recording are excluded, as in Brian recordings.
    """
    if duration_ms <= 0 or bin_ms <= 0:
        raise ValueError("duration_ms and bin_ms must be positive")
    ids = np.asarray(neuron_ids, dtype=int).ravel()
    edges = np.arange(0.0, float(duration_ms), float(bin_ms))
    edges = np.r_[edges, float(duration_ms)]
    centres = (edges[:-1] + edges[1:]) / 2.0
    if len(ids) == 0:
        return centres, np.full(len(centres), np.nan)
    spike_i = np.asarray(spike_i, dtype=int)
    spike_t_ms = np.asarray(spike_t_ms, dtype=float)
    use = np.isin(spike_i, ids) & (spike_t_ms >= 0) & (spike_t_ms < duration_ms)
    counts = np.histogram(spike_t_ms[use], bins=edges)[0]
    rate = counts / (len(ids) * np.diff(edges) / 1000.0)
    return centres, rate


def spike_statistics(result, min_isis=2):
    """Compute rates, within-neuron ISIs and CVs from the observation window.

    Silent neurons contribute zero to population mean rate. CVs require at
    least ``min_isis`` intervals; others are NaN, rather than zero. CV uses
    population standard deviation, matching the paper's stated SD/mean.
    """
    n = int(result["n"])
    duration = float(result["duration_ms"])
    si = np.asarray(result["spike_i"], dtype=int)
    st = np.asarray(result["spike_t_ms"], dtype=float)
    valid = (st >= 0) & (st < duration) & (si >= 0) & (si < n)
    si, st = si[valid], st[valid]
    counts = np.bincount(si, minlength=n)
    rate = counts / (duration / 1000.0)
    order = np.lexsort((st, si))
    sorted_i, sorted_t = si[order], st[order]
    same = sorted_i[1:] == sorted_i[:-1]
    isi = np.diff(sorted_t)[same]
    isi_ids = sorted_i[1:][same]
    number = np.bincount(isi_ids, minlength=n)
    total = np.bincount(isi_ids, weights=isi, minlength=n)
    total_sq = np.bincount(isi_ids, weights=isi**2, minlength=n)
    cv = np.full(n, np.nan)
    eligible = (number >= min_isis) & (total > 0)
    mean = total[eligible] / number[eligible]
    variance = np.maximum(0.0, total_sq[eligible] / number[eligible] - mean**2)
    cv[eligible] = np.sqrt(variance) / mean
    finite = np.isfinite(cv)
    return {
        "rate_hz": rate,
        "cv": cv,
        "isi_ms": isi,
        "mean_rate_hz": float(rate.mean()),
        "mean_cv": float(cv[finite].mean()) if finite.any() else np.nan,
        "cv_neurons": int(finite.sum()),
        "spike_counts": counts,
    }


def refractory_poisson(n, rate_hz, duration_ms, refractory_ms=5.0, seed=405):
    """Generate independent stationary shifted-exponential renewal processes.

    The exponential waiting time is adjusted so the *output* mean rate,
    after the absolute refractory period, equals ``rate_hz``. Initial forward
    waiting times use the equilibrium residual-life distribution, avoiding
    an artificial population burst at the start of the reference trace.
    """
    n = int(n)
    rate_hz = float(rate_hz)
    if rate_hz < 0 or refractory_ms < 0 or duration_ms <= 0:
        raise ValueError("Rates and refractoriness must be nonnegative; duration positive")
    if n <= 0 or rate_hz == 0:
        return np.empty(0, dtype=int), np.empty(0)
    mean_isi = 1000.0 / rate_hz
    if mean_isi < refractory_ms - 1e-10:
        raise ValueError("Requested rate exceeds the refractory-limited maximum")
    rng = np.random.default_rng(seed)
    exponential_mean = max(0.0, mean_isi - refractory_ms)
    short = rng.random(n) < refractory_ms / mean_isi
    next_t = np.empty(n)
    next_t[short] = rng.uniform(0, refractory_ms, size=short.sum())
    next_t[~short] = refractory_ms + rng.exponential(exponential_mean, size=(~short).sum())
    ids, times = [], []
    active = np.arange(n)
    while len(active):
        active = active[next_t[active] < duration_ms]
        if not len(active):
            break
        ids.append(active.copy())
        times.append(next_t[active].copy())
        next_t[active] += refractory_ms + rng.exponential(exponential_mean, size=len(active))
    if not ids:
        return np.empty(0, dtype=int), np.empty(0)
    spike_i, spike_t = np.concatenate(ids), np.concatenate(times)
    order = np.argsort(spike_t, kind="stable")
    return spike_i[order], spike_t[order]


def _state_array(result, key):
    values = np.asarray(result.get(key, []), dtype=float)
    if values.ndim == 1 and values.size:
        values = values[None, :]
    return values


def _model_name(result):
    name = result.get("model", result.get("model_type", result.get("config", {}).get("model", "COBA")))
    return str(name).upper()


def _histogram(ax, data, xlabel, bins=25, color="#626a73", log_x=False):
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if log_x:
        data = data[data > 0]
    if data.size:
        if log_x:
            lo, hi = max(0.1, data.min()), data.max()
            bins = np.geomspace(lo * 0.95, max(hi * 1.05, lo * 1.2), 30)
        ax.hist(data, bins=bins, weights=np.full(len(data), 100.0 / len(data)),
                histtype="step", color=color, linewidth=1.5)
        ax.axvline(data.mean(), color="#a52c32", linestyle="--", linewidth=1,
                   label=f"mean {data.mean():.2g}")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "Insufficient observations", transform=ax.transAxes,
                ha="center", va="center")
    if log_x:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel="Neurons (%)" if "ISI (" not in xlabel else "Intervals (%)")


def summarize_baseline(result):
    """Return measured baseline diagnostics; paper values are not hard-coded tests."""
    stats = spike_statistics(result)
    duration = float(result["duration_ms"])
    n = int(result["n"])
    ids = np.arange(n)
    _, fine = binned_population_rate(result["spike_i"], result["spike_t_ms"], ids, duration, 0.1)
    _, coarse = binned_population_rate(result["spike_i"], result["spike_t_ms"], ids, duration, 5)
    vi = np.asarray(result.get("mean_v_mV", []), dtype=float)
    if not vi.size:
        v = _state_array(result, "v_mV")
        vi = v.mean(axis=1) if v.size else np.empty(0)
    finite_v = vi[np.isfinite(vi)]
    p_i, p_t = refractory_poisson(n, stats["mean_rate_hz"], duration)
    _, poisson = binned_population_rate(p_i, p_t, ids, duration, 0.1)
    pvar = poisson.var()
    return {
        "model": _model_name(result),
        "n": n,
        "duration_ms": duration,
        "mean_rate_hz": stats["mean_rate_hz"],
        "mean_cv": stats["mean_cv"],
        "cv_neurons": stats["cv_neurons"],
        "silent_fraction": float(np.mean(stats["spike_counts"] == 0)),
        "mean_v_mV": float(finite_v.mean()) if finite_v.size else np.nan,
        "voltage_sample_size": int(finite_v.size),
        "rate_sd_5ms_hz": float(coarse.std()),
        "rate_variance_ratio_to_refractory_poisson_0p1ms": float(fine.var() / pvar) if pvar > 0 else np.nan,
        "last_spike_ms": float(np.max(result["spike_t_ms"])) if len(result["spike_t_ms"]) else np.nan,
    }


def plot_background(result, record_index=0, display_ms=400.0, poisson_seed=405):
    """Create all eight Fig. 2 diagnostics from a COBA or CUBA recording.

    Histograms use the complete observation window. Traces display only the
    initial ``display_ms``. Voltage histograms explicitly identify a sample
    when all-neuron time-averaged voltages are unavailable.
    """
    stats = spike_statistics(result)
    duration = float(result["duration_ms"])
    n = int(result["n"])
    stop = min(float(display_ms), duration)
    ids = np.arange(n)
    si, st = np.asarray(result["spike_i"], dtype=int), np.asarray(result["spike_t_ms"], dtype=float)
    fig = plt.figure(figsize=(13, 12), layout="constrained")
    grid = fig.add_gridspec(4, 2, width_ratios=(1.65, 1))
    raster = fig.add_subplot(grid[0, 0])
    # Sampling by index is deterministic and is not conditioned on firing rate.
    sample = np.linspace(0, n - 1, min(250, n), dtype=int)
    reverse = np.full(n, -1, dtype=int)
    reverse[sample] = np.arange(len(sample))
    use = (reverse[si] >= 0) & (st < stop)
    raster.scatter(st[use], reverse[si[use]], s=2, marker=".", color="black", rasterized=True)
    raster.set(title="a  Sample raster", ylabel="Sample neuron", xlim=(0, stop))

    rate_grid = grid[1, 0].subgridspec(2, 1, hspace=0.15)
    net_ax = fig.add_subplot(rate_grid[0])
    ref_ax = fig.add_subplot(rate_grid[1], sharex=net_ax)
    pi, pt = refractory_poisson(n, stats["mean_rate_hz"], duration, seed=poisson_seed)
    for ax, source_i, source_t, label in ((net_ax, si, st, "b  Network"),
                                         (ref_ax, pi, pt, "Matched renewal reference; refractory 5 ms")):
        tf, rf = binned_population_rate(source_i, source_t, ids, duration, 0.1)
        tc, rc = binned_population_rate(source_i, source_t, ids, duration, 5.0)
        ax.plot(tf, rf, color="#7b838c", linewidth=0.5, label="0.1 ms bins")
        ax.plot(tc, rc, color="#bc3c38", linewidth=1.3, label="5 ms bins")
        ax.set(title=label, ylabel="Rate (Hz)", xlim=(0, stop))
    net_ax.legend(frameon=False, ncol=2, fontsize=8)

    current_ax = fig.add_subplot(grid[2, 0])
    voltage_ax = fig.add_subplot(grid[3, 0])
    times = np.asarray(result.get("t_state_ms", []), dtype=float)
    v, ge, gi = (_state_array(result, key) for key in ("v_mV", "ge", "gi"))
    if v.size and times.size:
        if not 0 <= record_index < v.shape[0]:
            raise IndexError("record_index is outside the recorded neuron sample")
        vn = v[record_index]
        record_ids = np.asarray(result.get("record_ids", np.arange(v.shape[0])))
        neuron_id = int(record_ids[record_index])
        if ge.size and gi.size:
            driving_v = vn if _model_name(result) == "COBA" else -60.0
            # 10 nS * 1 mV = 0.01 nA. These are signed inward-positive currents.
            ie = 0.01 * ge[record_index] * (0.0 - driving_v)
            ii = 0.01 * gi[record_index] * (-80.0 - driving_v)
            current_ax.plot(times, ie, color="#db8e35", linewidth=0.8, label="Excitatory")
            current_ax.plot(times, ii, color="#3d73a1", linewidth=0.8, label="Inhibitory")
            current_ax.plot(times, ie + ii, color="black", linewidth=0.7, label="E + I")
            current_ax.legend(frameon=False, ncol=3, fontsize=8)
        else:
            current_ax.text(0.5, 0.5, "Conductances were not recorded", transform=current_ax.transAxes, ha="center")
        voltage_ax.plot(times, vn, color="black", linewidth=0.9)
        spike_times = st[(si == neuron_id) & (st < stop)]
        voltage_ax.scatter(spike_times, np.full(len(spike_times), -50), s=10,
                           marker="|", color="#b73f3d", label="Spike times")
        voltage_ax.axhline(-50, color="#b73f3d", linestyle=":", linewidth=0.7)
        voltage_ax.set_title(f"d  Membrane potential, neuron {neuron_id}")
    else:
        for ax in (current_ax, voltage_ax):
            ax.text(0.5, 0.5, "State variables were not recorded", transform=ax.transAxes, ha="center")
    current_ax.set(title="c  Synaptic currents", ylabel="Current (nA)", xlim=(0, stop))
    voltage_ax.set(xlabel="Time (ms)", ylabel="Voltage (mV)", xlim=(0, stop))

    rate_hist, isi_hist, cv_hist, vm_hist = [fig.add_subplot(grid[row, 1]) for row in range(4)]
    _histogram(rate_hist, stats["rate_hz"], "Mean rate (Hz)")
    _histogram(isi_hist, stats["isi_ms"], "ISI (ms)", log_x=True)
    _histogram(cv_hist, stats["cv"], "ISI CV")
    mean_v = np.asarray(result.get("mean_v_mV", []), dtype=float)
    sample_note = ""
    if not mean_v.size and v.size:
        mean_v = v.mean(axis=1)
        sample_note = f" ({len(mean_v)} recorded cells)"
    elif mean_v.size != n:
        sample_note = f" ({mean_v.size} cells)"
    _histogram(vm_hist, mean_v, "Mean membrane potential (mV)")
    for ax, title in zip((rate_hist, isi_hist, cv_hist, vm_hist),
                         ("e  Firing-rate distribution", "f  Interspike intervals",
                          "g  Coefficients of variation", "h  Mean voltages" + sample_note)):
        ax.set_title(title)
    fig.suptitle(f"Background activity — {_model_name(result)} | "
                 f"mean {stats['mean_rate_hz']:.2f} Hz, mean CV {stats['mean_cv']:.2f}")
    return fig


def plot_model_comparison(coba, cuba, record_index=0, display_ms=3000):
    """Plot the Fig. 3 comparison without implying identical network regimes."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    for row, (res, label) in enumerate(((cuba, "CUBA"), (coba, "COBA"))):
        stats = spike_statistics(res)
        _histogram(axes[row, 0], stats["isi_ms"], "ISI (ms)", log_x=True)
        axes[row, 0].set_title(f"{label}: mean rate {stats['mean_rate_hz']:.2f} Hz")
        v = _state_array(res, "v_mV")
        ts = np.asarray(res.get("t_state_ms", []))
        if v.size and ts.size:
            axes[row, 1].plot(ts, v[record_index], color="black", linewidth=0.8)
        else:
            axes[row, 1].text(0.5, 0.5, "Voltage not recorded", transform=axes[row, 1].transAxes, ha="center")
        axes[row, 1].set(xlabel="Time (ms)", ylabel="Voltage (mV)",
                         xlim=(0, min(display_ms, float(res["duration_ms"]))),
                         title=f"{label}: sample membrane potential")
    fig.suptitle("CUBA and COBA background activity (Fig. 3 protocol)")
    return fig


def _input_ids(result, input_population=0):
    """Resolve source-neuron membership without assuming fixed population size."""
    mapping = result.get("input_pop", [])
    if isinstance(mapping, dict):
        return np.asarray([int(k) for k, v in mapping.items() if int(v) == input_population], dtype=int)
    mapping = np.asarray(mapping)
    if mapping.size:
        return np.flatnonzero(mapping == input_population)
    sizes = np.asarray(result.get("input_sizes", []), dtype=int)
    if len(sizes) > input_population:
        start = int(sizes[:input_population].sum())
        return np.arange(start, start + int(sizes[input_population]))
    return np.empty(0, dtype=int)


def layer_rates(result, layers=None, bin_ms=5.0, input_population=0):
    """Return times, measured L0 rate, and one rate vector per network layer."""
    if layers is None:
        layers = result["layers"]
    duration = float(result["duration_ms"])
    t, r0 = binned_population_rate(result.get("input_spike_i", []),
                                   result.get("input_spike_t_ms", []),
                                   _input_ids(result, input_population), duration, bin_ms)
    rates = []
    for ids in layers:
        _, ri = binned_population_rate(result["spike_i"], result["spike_t_ms"], ids, duration, bin_ms)
        rates.append(ri)
    return t, r0, np.asarray(rates)


def lagged_correlation(reference, response, bin_ms=5.0, max_lag_ms=100.0, min_lag_ms=-100.0):
    """Pearson correlation of r0(t) and ri(t+lag), using only overlapping bins.

    Positive lag means the response follows the input. Every overlap is
    independently centred; undefined correlations remain NaN. No circular
    shift, zero padding, or interpolation is used.
    """
    a, b = np.asarray(reference, dtype=float), np.asarray(response, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("reference and response must be one-dimensional and equally sized")
    lo = int(np.ceil(min_lag_ms / bin_ms))
    hi = int(np.floor(max_lag_ms / bin_ms))
    shifts = np.arange(lo, hi + 1)
    correlations = np.full(len(shifts), np.nan)
    for k, shift in enumerate(shifts):
        if abs(shift) >= len(a):
            continue
        if shift > 0:
            x, y = a[:-shift], b[shift:]
        elif shift < 0:
            x, y = a[-shift:], b[:shift]
        else:
            x, y = a, b
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() < max(3, int(0.25 * len(a))):
            continue
        x, y = x[finite], y[finite]
        x, y = x - x.mean(), y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        if norm > 0:
            correlations[k] = np.dot(x, y) / norm
    return shifts * bin_ms, correlations


def layer_metrics(result, layers=None, bin_ms=5.0, input_population=0,
                  min_lag_ms=-100.0, max_lag_ms=100.0):
    """Report Fig. 7 measured-L0 similarities and propagation delays by layer."""
    if layers is None:
        layers = result["layers"]
    t, r0, rates = layer_rates(result, layers, bin_ms, input_population)
    correlations, similarity, delays = [], [], []
    lags = np.arange(int(np.ceil(min_lag_ms / bin_ms)), int(np.floor(max_lag_ms / bin_ms)) + 1) * bin_ms
    for ri in rates:
        lags, cc = lagged_correlation(r0, ri, bin_ms, max_lag_ms, min_lag_ms)
        correlations.append(cc)
        if np.isfinite(cc).any():
            best = int(np.nanargmax(cc))
            similarity.append(float(cc[best]))
            delays.append(float(lags[best]))
        else:
            similarity.append(np.nan)
            delays.append(np.nan)
    return {
        "time_ms": t, "input_rate_hz": r0, "rates_hz": rates,
        "lags_ms": lags, "correlations": np.asarray(correlations),
        "similarity": np.asarray(similarity), "delay_ms": np.asarray(delays),
        "mean_rate_hz": np.asarray([
            np.sum(np.isin(result["spike_i"], ids)) / (len(ids) * float(result["duration_ms"]) / 1000.0)
            if len(ids) else np.nan for ids in layers
        ]),
        "layer_sizes": np.asarray([len(layer) for layer in layers]),
        "input_population": int(input_population),
    }


def plot_pathway_raster(result, layers=None, input_population=0, title=None):
    """Stack L0 and existing network layers; respect unequal layer sizes."""
    if layers is None:
        layers = result["layers"]
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    groups = [(_input_ids(result, input_population), np.asarray(result.get("input_spike_i", [])),
               np.asarray(result.get("input_spike_t_ms", [])), INPUT_COLOR, "L0")]
    groups += [(np.asarray(ids), np.asarray(result["spike_i"]), np.asarray(result["spike_t_ms"]),
                LAYER_COLORS[k % len(LAYER_COLORS)], f"L{k + 1}") for k, ids in enumerate(layers)]
    offset, ticks, labels = 0, [], []
    for ids, si, st, color, label in groups:
        ids = np.asarray(ids, dtype=int)
        if not len(ids):
            continue
        lookup = {int(neuron): idx for idx, neuron in enumerate(ids)}
        use = np.isin(si, ids)
        positions = np.fromiter((lookup[int(neuron)] for neuron in si[use]), dtype=int)
        ax.scatter(st[use], positions + offset, s=4, marker=".", color=color, rasterized=True)
        ticks.append(offset + (len(ids) - 1) / 2)
        labels.append(f"{label} (n={len(ids)})")
        offset += len(ids) + 3
        ax.axhline(offset - 2, color="#dddddd", linewidth=0.5)
    ax.set(yticks=ticks, yticklabels=labels, xlim=(0, result["duration_ms"]),
           xlabel="Time (ms)", ylabel="Layer", title=title or "Signal propagation in an existing pathway")
    return fig


def plot_rate_tracking(result, layers=None, command_rate=None, input_population=0, bin_ms=5.0):
    """Plot measured input/output rates and their lagged correlations.

    ``command_rate`` may be a function of time in ms, a (time_ms, rate_hz)
    pair, or an array sampled at the returned rate-bin centres. Metrics always
    use the measured L0 spike rate, never this optional command signal.
    """
    metrics = layer_metrics(result, layers, bin_ms=bin_ms, input_population=input_population)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    t = metrics["time_ms"]
    axes[0].plot(t, metrics["input_rate_hz"], color=INPUT_COLOR, alpha=0.55, linewidth=1, label="L0 measured")
    if command_rate is not None:
        if callable(command_rate):
            ct, cr = t, command_rate(t)
        elif isinstance(command_rate, (tuple, list)) and len(command_rate) == 2 and np.ndim(command_rate[0]) > 0:
            ct, cr = command_rate
        else:
            ct, cr = t, np.asarray(command_rate)
        axes[0].plot(ct, cr, color="black", linestyle="--", linewidth=1, label="Command rate")
    for k, rate in enumerate(metrics["rates_hz"]):
        color = LAYER_COLORS[k % len(LAYER_COLORS)]
        axes[0].plot(t, rate, color=color, linewidth=1, label=f"L{k + 1}")
        axes[1].plot(metrics["lags_ms"], metrics["correlations"][k], color=color,
                     label=f"L{k + 1}: Cmax={metrics['similarity'][k]:.2f}, delay={metrics['delay_ms'][k]:.0f} ms")
    axes[0].set(xlabel="Time (ms)", ylabel="Rate (Hz)", title=f"Rate tracking ({bin_ms:g} ms bins)")
    axes[1].set(xlabel="Response delay (ms)", ylabel="Pearson correlation", ylim=(-1, 1),
                title="Measured L0 versus each layer; overlapping bins only")
    axes[1].axvline(0, color="#aaaaaa", linewidth=0.7)
    axes[0].legend(frameon=False, ncol=4, fontsize=9)
    axes[1].legend(frameon=False, ncol=2, fontsize=9)
    return fig


def plot_parameter_sweep(excitatory_nS, inhibitory_nS, lifetime_ms, rate_hz, mean_cv,
                         chosen_nS=(3.0, 50.0)):
    """Plot Fig. 1 maps; arrays must have shape (n_excitatory, n_inhibitory).

    Activity lifetime and averaging conventions are determined by the sweep
    caller. NaNs are displayed as missing data, not as measured zero activity.
    """
    exc, inh = np.asarray(excitatory_nS), np.asarray(inhibitory_nS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    values = (lifetime_ms, rate_hz, mean_cv)
    titles = ("Activity duration (ms)", "Mean rate while active (Hz)", "Mean ISI CV")
    for ax, data, title in zip(axes, values, titles):
        data = np.asarray(data, dtype=float)
        if data.shape != (len(exc), len(inh)):
            raise ValueError("Sweep arrays must be indexed [excitatory, inhibitory]")
        mesh = ax.pcolormesh(inh, exc, np.ma.masked_invalid(data), shading="nearest", cmap="viridis")
        ax.scatter([chosen_nS[1]], [chosen_nS[0]], marker="s", s=70,
                   facecolors="none", edgecolors="black", linewidths=1.5)
        ax.set(xlabel="Inhibitory increment (nS)", ylabel="Excitatory increment (nS)", title=title)
        fig.colorbar(mesh, ax=ax)
    fig.suptitle("COBA parameter search (Fig. 1 protocol)")
    return fig
