"""Measurements and plots for activity-guided STDP pathway learning.

This module reads plain arrays from ``va2005_core`` and ``va2005_stdp``.
It never changes synapses or runs a simulation. Missing statistics remain NaN.
All conductances in stored recordings are normalized by g_L = 10 nS.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from va2005_analysis import binned_population_rate, spike_statistics, lagged_correlation

LAYER_COLORS = ['#d84a46', '#45a66a', '#c4a622', '#39588f', '#e89138', '#52b7cb']


def _finite_mean(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def _path_ids(layers):
    return np.unique(np.concatenate(layers)).astype(int) if layers else np.array([], dtype=int)


def current_balance(result, neuron_ids=None):
    """Measure currents per recorded cell before averaging their diagnostics.

    Currents are inward-positive pA: IE=10*ge*(0-V), II=10*gi*(-80-V),
    and leak=10*(-60-V). The cancellation ratio of each cell is
    mean_t(abs(IE+II))/mean_t(abs(IE)+abs(II)). It lies between 0 and 1
    for finite traces; zero means exact synaptic-current cancellation.
    This ratio is descriptive, not a threshold defining a balanced network.
    Leak and reset/refractory effects are not hidden in the synaptic sum.
    """
    ids = np.asarray(result.get('record_ids', []), dtype=int)
    voltage = np.asarray(result.get('v_mV', []), dtype=float)
    ge = np.asarray(result.get('ge', []), dtype=float)
    gi = np.asarray(result.get('gi', []), dtype=float)
    if voltage.ndim != 2 or not voltage.size:
        return {'recorded_neurons': 0, 'finite_neurons': 0,
                'mean_cancellation_ratio': np.nan, 'median_cancellation_ratio': np.nan,
                'mean_exc_current_pA': np.nan, 'mean_inh_current_pA': np.nan,
                'mean_net_synaptic_current_pA': np.nan, 'mean_leak_current_pA': np.nan,
                'per_neuron_ratio': np.array([]), 'neuron_ids': np.array([], dtype=int)}
    if voltage.shape != ge.shape or voltage.shape != gi.shape or len(ids) != len(voltage):
        raise ValueError('Recorded voltage, conductances and neuron IDs must align.')
    use = np.ones(len(ids), dtype=bool) if neuron_ids is None else np.isin(ids, neuron_ids)
    voltage, ge, gi, ids = voltage[use], ge[use], gi[use], ids[use]
    ie = 10. * ge * (0. - voltage)
    ii = 10. * gi * (-80. - voltage)
    leak = 10. * (-60. - voltage)
    finite = np.all(np.isfinite(ie) & np.isfinite(ii) & np.isfinite(leak), axis=1)
    ratios = np.full(len(ids), np.nan)
    denominator = np.mean(np.abs(ie) + np.abs(ii), axis=1)
    eligible = finite & (denominator > 0)
    ratios[eligible] = np.mean(np.abs(ie[eligible] + ii[eligible]), axis=1) / denominator[eligible]
    finite_ratios = ratios[np.isfinite(ratios)]
    return {
        'recorded_neurons': int(len(ids)), 'finite_neurons': int(finite.sum()),
        'mean_cancellation_ratio': _finite_mean(ratios),
        'median_cancellation_ratio': float(np.median(finite_ratios)) if len(finite_ratios) else np.nan,
        'mean_exc_current_pA': _finite_mean(np.mean(ie[finite], axis=1)) if finite.any() else np.nan,
        'mean_inh_current_pA': _finite_mean(np.mean(ii[finite], axis=1)) if finite.any() else np.nan,
        'mean_net_synaptic_current_pA': _finite_mean(np.mean((ie + ii)[finite], axis=1)) if finite.any() else np.nan,
        'mean_leak_current_pA': _finite_mean(np.mean(leak[finite], axis=1)) if finite.any() else np.nan,
        'per_neuron_ratio': ratios, 'neuron_ids': ids,
    }


def sampled_synchrony(result, ids=None, bin_ms=10., max_neurons=128):
    """Mean pairwise Pearson correlation of spike counts in fixed bins.

    Cells are sampled evenly by ID, never by firing rate. Constant-count cells
    are excluded because their correlations are undefined. This is a sampled
    pairwise synchrony diagnostic, not a population-wide synchrony estimate.
    """
    n = int(result['n'])
    ids = np.arange(n) if ids is None else np.unique(np.asarray(ids, dtype=int))
    if bin_ms <= 0 or max_neurons < 2:
        raise ValueError('Use positive bins and at least two sampled neurons.')
    if len(ids) > max_neurons:
        ids = ids[np.linspace(0, len(ids)-1, max_neurons, dtype=int)]
    duration = float(result['duration_ms'])
    edges = np.r_[np.arange(0., duration, bin_ms), duration]
    counts = np.zeros((len(ids), len(edges)-1), dtype=float)
    lookup = np.full(n, -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    si, st = np.asarray(result['spike_i'], dtype=int), np.asarray(result['spike_t_ms'], dtype=float)
    keep = (st >= 0) & (st < duration) & (lookup[si] >= 0)
    columns = np.searchsorted(edges, st[keep], side='right') - 1
    np.add.at(counts, (lookup[si[keep]], columns), 1.)
    # Drop a partial final bin so unequal exposure cannot create common variation.
    complete = np.isclose(np.diff(edges), bin_ms)
    counts = counts[:, complete]
    variable = np.var(counts, axis=1) > 0 if counts.shape[1] else np.zeros(len(ids), bool)
    eligible = counts[variable]
    if len(eligible) >= 2 and counts.shape[1] >= 3:
        correlations = np.corrcoef(eligible)
        values = correlations[np.triu_indices(len(eligible), 1)]
        values = values[np.isfinite(values)]
    else:
        values = np.array([])
    return {'bin_ms': float(bin_ms), 'sampled_neurons': int(len(ids)),
            'variable_neurons': int(variable.sum()), 'valid_pairs': int(len(values)),
            'complete_bins': int(counts.shape[1]),
            'mean_pairwise_correlation': _finite_mean(values),
            'sd_pairwise_correlation': float(values.std()) if len(values) else np.nan}


def background_summary(result, layers=None):
    """Rates, CV, sampled currents, synchrony and operational persistence checks."""
    layers = result.get('layers', []) if layers is None else layers
    n = int(result['n']); ne = int(round(.8*n))
    path = _path_ids(layers)
    background = np.setdiff1d(np.arange(n), path)
    stats = spike_statistics(result)
    groups = {'all': np.arange(n), 'excitatory': np.arange(ne),
              'inhibitory': np.arange(ne, n), 'background': background, 'pathway': path}
    populations = {}
    for label, ids in groups.items():
        rates, cvs = stats['rate_hz'][ids], stats['cv'][ids]
        populations[label] = {'neurons': int(len(ids)), 'mean_rate_hz': _finite_mean(rates),
                              'mean_cv': _finite_mean(cvs), 'cv_eligible_neurons': int(np.isfinite(cvs).sum()),
                              'active_fraction': float(np.mean(rates > 0)) if len(ids) else np.nan}
    duration = float(result['duration_ms'])
    st = np.asarray(result['spike_t_ms'], dtype=float)
    tail_start = max(0., duration-1000.)
    tail = st[(st >= tail_start) & (st < duration)]
    tail_edges = np.r_[np.arange(tail_start, duration, 100.), duration]
    tail_counts = np.histogram(tail, tail_edges)[0]
    last = float(st.max()) if len(st) else np.nan
    voltage = np.asarray(result.get('v_mV', []), dtype=float)
    finite = bool(voltage.size and np.all(np.isfinite(voltage))
                  and np.all(np.isfinite(result.get('ge', [])))
                  and np.all(np.isfinite(result.get('gi', []))))
    bounded = bool(finite and np.min(voltage) >= -80.-1e-6 and np.max(voltage) <= 0.+1e-6)
    return {
        'duration_ms': duration, 'populations': populations,
        'persistence': {'last_spike_ms': last, 'tail_duration_ms': duration-tail_start,
                        'last_1s_mean_rate_hz': float(len(tail)/(n*(duration-tail_start)/1000.)),
                        'tail_100ms_bins': int(len(tail_counts)),
                        'occupied_tail_100ms_bins': int(np.count_nonzero(tail_counts)),
                        'activity_in_every_tail_bin': bool(len(tail_counts) and np.all(tail_counts > 0)),
                        'spike_in_final_5ms': bool(np.isfinite(last) and last >= duration-5.)},
        'sampled_current_balance': current_balance(result),
        'background_current_balance': current_balance(result, background),
        'background_synchrony': sampled_synchrony(result, background),
        'sampled_states_finite': finite, 'sampled_voltages_bounded': bounded,
        'sample_v_min_mV': float(np.min(voltage)) if voltage.size else np.nan,
        'sample_v_max_mV': float(np.max(voltage)) if voltage.size else np.nan,
        'note': 'Finite recording-window diagnostics; continued activity does not prove indefinite stability.',
    }


def fixed_lag_metrics(reference, response, lag_ms=50., bin_ms=5.):
    """Compare r_reference(t) with r_response(t+lag), without fitting the lag.

    gain is covariance(x,y)/variance(x), after centering. normalized_mse is
    mean((y-x)^2)/variance(x), with no fitted gain or intercept: amplitude and
    offset errors remain visible. Constant signals have undefined correlation;
    a constant reference also has undefined gain and normalized MSE.
    """
    x, y = np.asarray(reference, float), np.asarray(response, float)
    if x.ndim != 1 or x.shape != y.shape or bin_ms <= 0 or lag_ms < 0:
        raise ValueError('Use equal 1D series, a positive bin width and nonnegative lag.')
    shift = int(round(lag_ms/bin_ms))
    if not np.isclose(shift*bin_ms, lag_ms):
        raise ValueError('The fixed lag must be a whole number of bins.')
    if shift:
        x, y = x[:-shift], y[shift:]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    out = {'fixed_lag_ms': float(lag_ms), 'overlap_bins': int(len(x)),
           'correlation': np.nan, 'gain': np.nan, 'std_gain': np.nan, 'normalized_mse': np.nan}
    if len(x) < 3:
        return out
    xc, yc = x-x.mean(), y-y.mean()
    varx, vary = np.mean(xc**2), np.mean(yc**2)
    if varx > 0:
        out['gain'] = float(np.mean(xc*yc)/varx)
        out['std_gain'] = float(np.sqrt(vary/varx))
        out['normalized_mse'] = float(np.mean((y-x)**2)/varx)
        if vary > 0:
            out['correlation'] = float(np.mean(xc*yc)/np.sqrt(varx*vary))
    return out


def propagation_series(result, layers=None, bin_ms=5., smooth_ms=20.):
    """Measured rates; Gaussian smoothing is for offline analysis, not a causal filter."""
    layers = result.get('layers', []) if layers is None else layers
    duration = float(result['duration_ms'])
    times, rates = None, []
    for ids in layers:
        times, rate = binned_population_rate(result['spike_i'], result['spike_t_ms'], ids, duration, bin_ms)
        rates.append(rate)
    if not rates:
        raise ValueError('Provide nonempty pathway layers.')
    layer_rates = np.asarray(rates)
    input_ids = np.flatnonzero(np.asarray(result.get('input_pop', [])) == 0)
    _, input_rate = binned_population_rate(result.get('input_spike_i', []),
                    result.get('input_spike_t_ms', []), input_ids, duration, bin_ms)
    if smooth_ms > 0:
        layer_rates = gaussian_filter1d(layer_rates, smooth_ms/bin_ms, axis=1, mode='nearest')
        if np.all(np.isfinite(input_rate)):
            input_rate = gaussian_filter1d(input_rate, smooth_ms/bin_ms, mode='nearest')
    return {'time_ms': times, 'layer_rate_hz': layer_rates, 'input_rate_hz': input_rate,
            'bin_ms': float(bin_ms), 'smoothing_sigma_ms': float(smooth_ms)}


def propagation_summary(result, layers=None, bin_ms=5., smooth_ms=20.,
                        fixed_lag_ms=50., max_lag_ms=100., calibration_result=None):
    """Score actual-L0 transmission at a lag chosen on independent calibration.

    Boundary samples within three smoothing SDs are discarded before scoring.
    The primary lag is selected independently per layer from calibration data,
    then frozen for the held-out test. Without calibration, 50 ms is an explicit
    prespecified comparison, not an estimate of biological transmission delay.
    L1-to-layer scores provide a secondary diagnostic separating input recruitment
    from recurrent propagation. A test-set-optimized lag is exploratory only.
    """
    layers = result.get('layers', []) if layers is None else layers
    series = propagation_series(result, layers, bin_ms, smooth_ms)
    rates, inp = series['layer_rate_hz'], series['input_rate_hz']
    trim = int(np.ceil(3*smooth_ms/bin_ms))
    if trim and rates.shape[1] > 2*trim:
        scored_rates, scored_input = rates[:, trim:-trim], inp[trim:-trim]
    elif trim:
        scored_rates, scored_input = rates[:, :0], inp[:0]
    else:
        scored_rates, scored_input = rates, inp
    calibration_rates = calibration_input = None
    if calibration_result is not None:
        calibration = propagation_series(calibration_result, layers, bin_ms, smooth_ms)
        calibration_rates, calibration_input = calibration['layer_rate_hz'], calibration['input_rate_hz']
        if trim and calibration_rates.shape[1] > 2*trim:
            calibration_rates, calibration_input = calibration_rates[:, trim:-trim], calibration_input[trim:-trim]
        elif trim:
            calibration_rates, calibration_input = calibration_rates[:, :0], calibration_input[:0]
    counts = np.bincount(np.asarray(result['spike_i'], int), minlength=int(result['n']))
    metrics = []
    for layer, rate in enumerate(scored_rates):
        nominal_lag = fixed_lag_ms*layer/max(1, len(rates)-1)
        # Report nominal intermediate delays on the same measurement clock.
        nominal_lag = round(nominal_lag/bin_ms)*bin_ms
        fixed = fixed_lag_metrics(scored_rates[0], rate, nominal_lag, bin_ms)
        lags, corr = lagged_correlation(scored_rates[0], rate, bin_ms=bin_ms,
                                       min_lag_ms=0., max_lag_ms=max_lag_ms)
        best = int(np.nanargmax(corr)) if np.isfinite(corr).any() else None
        from_input = fixed_lag_metrics(scored_input, rate, nominal_lag, bin_ms)
        lags_input, corr_input = lagged_correlation(scored_input, rate, bin_ms=bin_ms,
                                                  min_lag_ms=0., max_lag_ms=max_lag_ms)
        best_input = int(np.nanargmax(corr_input)) if np.isfinite(corr_input).any() else None
        heldout = None
        calibration_delay = np.nan
        calibration_correlation = np.nan
        if calibration_result is not None:
            calibration_lags, calibration_corr = lagged_correlation(
                calibration_input, calibration_rates[layer], bin_ms=bin_ms,
                min_lag_ms=0., max_lag_ms=max_lag_ms)
            if np.isfinite(calibration_corr).any():
                selected = int(np.nanargmax(calibration_corr))
                calibration_delay = float(calibration_lags[selected])
                calibration_correlation = float(calibration_corr[selected])
                heldout = fixed_lag_metrics(scored_input, rate, calibration_delay, bin_ms)
            else:
                heldout = {'fixed_lag_ms': np.nan, 'overlap_bins': 0, 'correlation': np.nan,
                           'gain': np.nan, 'std_gain': np.nan, 'normalized_mse': np.nan}
        measured_rate = counts[np.asarray(layers[layer], int)].sum() / (len(layers[layer])*float(result['duration_ms'])/1000.)
        metrics.append({'layer': layer+1, 'mean_rate_hz': float(measured_rate),
                        'active_fraction': float(np.mean(counts[np.asarray(layers[layer], int)] > 0)),
                        'from_L1_fixed_lag': fixed,
                        'from_L0_nominal_lag': from_input,
                        'calibration_delay_ms': calibration_delay,
                        'calibration_correlation': calibration_correlation,
                        'heldout_from_L0': heldout,
                        'heldout_correlation': heldout['correlation'] if heldout is not None else np.nan,
                        'exploratory_L0_best_correlation': float(corr_input[best_input]) if best_input is not None else np.nan,
                        'exploratory_L0_delay_ms': float(lags_input[best_input]) if best_input is not None else np.nan,
                        'exploratory_best_correlation': float(corr[best]) if best is not None else np.nan,
                        'exploratory_delay_ms': float(lags[best]) if best is not None else np.nan})
    return {'bin_ms': float(bin_ms), 'smoothing_sigma_ms': float(smooth_ms),
            'trim_each_end_ms': float(trim*bin_ms), 'fixed_final_lag_ms': float(fixed_lag_ms),
            'primary_L0_to_L6': (metrics[-1]['heldout_from_L0'] if calibration_result is not None
                                else metrics[-1]['from_L0_nominal_lag']),
            'primary_protocol': 'calibration-lag held-out test' if calibration_result is not None else 'prespecified lag; no calibration',
            'primary_L1_to_L6': metrics[-1]['from_L1_fixed_lag'], 'layer_metrics': metrics,
            'interpretation': 'Single-trial descriptive scores; positive delay means output follows input. '
                              'Lag-optimized values are exploratory and can overestimate held-out fidelity.'}


def weight_groups(graph, layers):
    labels = np.full(graph.n, -1, dtype=int)
    for layer, ids in enumerate(layers):
        labels[np.asarray(ids, int)] = layer
    pre, post = labels[graph.src], labels[graph.dst]
    ee = (graph.src < graph.ne) & (graph.dst < graph.ne)
    forward = ee & (pre >= 0) & (post == pre+1)
    reverse = ee & (post >= 0) & (pre == post+1)
    return {'labels': labels, 'pre_layer': pre, 'post_layer': post,
            'ee': ee, 'forward': forward, 'reverse': reverse, 'other_ee': ee & ~forward}


def plot_background(result, layers=None, display_ms=500.):
    """Baseline raster, sampled currents, E/I/background rates and cellwise balance."""
    layers = result.get('layers', []) if layers is None else layers
    summary = background_summary(result, layers)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout='constrained')
    n = int(result['n']); ne = int(round(.8*n)); duration = float(result['duration_ms'])
    stop = min(duration, display_ms)
    sample = np.linspace(0, n-1, min(n, 200), dtype=int)
    lookup = np.full(n, -1, dtype=int); lookup[sample] = np.arange(len(sample))
    si, st = np.asarray(result['spike_i'], int), np.asarray(result['spike_t_ms'], float)
    keep = (lookup[si] >= 0) & (st < stop)
    axes[0, 0].scatter(st[keep], lookup[si[keep]], s=2, c=np.where(si[keep] < ne, '#c84848', '#3575ad'), rasterized=True)
    axes[0, 0].set(title=f'Unconditioned sample of {len(sample)} neurons', xlabel='Time (ms)', ylabel='Sample neuron', xlim=(0, stop))
    background = np.setdiff1d(np.arange(n), _path_ids(layers))
    for ids, color, label in [(np.arange(ne), '#c84848', 'Excitatory'),
                              (np.arange(ne, n), '#3575ad', 'Inhibitory'),
                              (background, '#333333', 'Outside pathway')]:
        t, rate = binned_population_rate(si, st, ids, duration, 10.)
        axes[1, 0].plot(t, rate, color=color, lw=1, label=label)
    axes[1, 0].set(title='Population rates across the complete recording', xlabel='Time (ms)', ylabel='Rate (Hz)')
    axes[1, 0].legend(frameon=False, fontsize=8)
    v = np.asarray(result.get('v_mV', []))
    if v.ndim == 2 and v.size:
        record_ids = np.asarray(result['record_ids'], int)
        outside = np.flatnonzero(np.isin(record_ids, background))
        q = int(outside[0]) if len(outside) else 0
        ts = np.asarray(result['t_state_ms'])
        ie = 10*np.asarray(result['ge'])[q]*(0-v[q])
        ii = 10*np.asarray(result['gi'])[q]*(-80-v[q])
        for current, color, label in [(ie, '#c84848', 'E'), (ii, '#3575ad', 'I'), (ie+ii, '#222222', 'E + I')]:
            axes[0, 1].plot(ts, current, color=color, lw=.8, label=label)
        axes[0, 1].set(title=f'Inward-positive currents, neuron {record_ids[q]}',
                       xlabel='Time (ms)', ylabel='Current (pA)', xlim=(0, stop))
        axes[0, 1].legend(frameon=False, ncol=3, fontsize=8)
    balance = summary['background_current_balance']
    values = balance['per_neuron_ratio']; values = values[np.isfinite(values)]
    if len(values):
        axes[1, 1].hist(values, bins=np.linspace(0, 1, 21), color='#708893', edgecolor='white')
    axes[1, 1].set(title=f"Cellwise current cancellation: {balance['recorded_neurons']} background cells",
                   xlabel='Mean |E + I| / mean (|E| + |I|)', ylabel='Recorded neurons', xlim=(0, 1))
    stat = summary['populations']['background']
    sync = summary['background_synchrony']['mean_pairwise_correlation']
    fig.suptitle(f"Baseline: outside-path rate {stat['mean_rate_hz']:.2f} Hz, CV {stat['mean_cv']:.2f}, "
                 f'sampled 10 ms count correlation {sync:.3f}')
    return fig


def plot_training(training, graph, layers, initial_we=None, display_ms=800.):
    """Teacher/spike timing and actual weight history; no inferred learning success."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), layout='constrained')
    end = float(training.get('training_end_ms', training['duration_ms']))
    stop = min(end, display_ms)
    teacher_i = np.asarray(training.get('teacher_spike_i', []), int)
    teacher_t = np.asarray(training.get('teacher_spike_t_ms', []), float)
    teacher_layer = np.asarray(training.get('teacher_layer', []), int)
    if len(teacher_i) and len(teacher_layer):
        use = (teacher_t >= 0) & (teacher_t < stop)
        axes[0].scatter(teacher_t[use], teacher_layer[teacher_i[use]]+1, s=5, alpha=.5)
    axes[0].set(title=f"External teacher arrivals — {training.get('mode', 'training')}",
                ylabel='Target layer', xlim=(0, stop), yticks=np.arange(1, len(layers)+1))
    si, st = np.asarray(training['spike_i'], int), np.asarray(training['spike_t_ms'], float)
    offset = 0
    for index, ids in enumerate(layers):
        lookup = np.full(graph.n, -1, dtype=int); lookup[ids] = np.arange(len(ids))
        use = (lookup[si] >= 0) & (st < stop)
        axes[1].scatter(st[use], offset+lookup[si[use]], s=2, color=LAYER_COLORS[index % len(LAYER_COLORS)], rasterized=True)
        offset += len(ids)
    axes[1].set(title='Actual pathway spikes', ylabel='Pathway neuron', xlabel='Time (ms)', xlim=(0, stop))
    history = training.get('weight_history', {})
    ht = np.asarray(history.get('time_ms', []), float)
    for key, label, color in [('mean_forward', 'Forward pathway edges', '#b23b40'),
                              ('mean_nonpath', 'Other E→E edges', '#527b9b'),
                              ('mean_ee', 'All E→E edges', '#777777')]:
        values = np.asarray(history.get(key, []), float)
        if len(values) == len(ht) and len(ht):
            axes[2].plot(ht, values*10, label=label, color=color)
    axes[2].axvline(end, color='black', ls=':', label='Learning disabled')
    axes[2].set(title='Measured synaptic-weight history', ylabel='Mean increment (nS)', xlabel='Time since training starts (ms)')
    axes[2].legend(frameon=False, ncol=2, fontsize=8)
    return fig


def plot_weight_changes(graph, layers, weights, initial_we):
    """Existing-edge means, distributions and transition means; no new edges implied."""
    weights = np.asarray(weights, float)
    if weights.shape != np.asarray(graph.src).shape or initial_we <= 0:
        raise ValueError('Weights must align with all graph edges; initial_we must be positive.')
    groups = weight_groups(graph, layers)
    depth = len(layers)
    matrix = np.full((depth, depth), np.nan)
    for pre in range(depth):
        for post in range(depth):
            mask = (groups['pre_layer'] == pre) & (groups['post_layer'] == post)
            if mask.any():
                matrix[pre, post] = weights[mask].mean()/initial_we
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    cmap = plt.colormaps['viridis'].copy(); cmap.set_bad('#eeeeee')
    image = axes[0].imshow(matrix, origin='upper', cmap=cmap, vmin=0,
                           vmax=max(1., float(np.nanmax(matrix))) if np.isfinite(matrix).any() else 1.)
    axes[0].set(title='Mean weight / initial weight on existing edges', xlabel='Postsynaptic layer', ylabel='Presynaptic layer',
                xticks=np.arange(depth), yticks=np.arange(depth),
                xticklabels=np.arange(1, depth+1), yticklabels=np.arange(1, depth+1))
    fig.colorbar(image, ax=axes[0], shrink=.8, label='Weight ratio; gray = no edge')
    all_values = weights[groups['ee']]*10
    lo = min(float(all_values.min()), initial_we*10) if len(all_values) else initial_we*10
    hi = max(float(all_values.max()), initial_we*10) if len(all_values) else initial_we*10
    span = max(hi-lo, initial_we*10*.05)
    histogram_edges = np.linspace(max(0., lo-.05*span), hi+.05*span, 41)
    for key, label, color in [('forward', 'Forward pathway', '#b23b40'), ('other_ee', 'Other E→E', '#527b9b')]:
        values = weights[groups[key]]*10
        if len(values):
            axes[1].hist(values, bins=histogram_edges, weights=np.full(len(values), 1./len(values)), histtype='step', label=label, color=color)
    axes[1].axvline(initial_we*10, color='#333333', ls=':', label='Initial weight')
    axes[1].set(title='Weight distributions', xlabel='Conductance increment (nS)', ylabel='Fraction per bin')
    axes[1].legend(frameon=False, fontsize=8)
    transitions = []
    for layer in range(depth-1):
        mask = (groups['pre_layer'] == layer) & (groups['post_layer'] == layer+1)
        transitions.append(_finite_mean(weights[mask])/initial_we)
    axes[2].bar(np.arange(depth-1), transitions, color=LAYER_COLORS[:depth-1])
    axes[2].axhline(1, color='black', ls=':')
    axes[2].set(title='Forward transitions', ylabel='Mean weight / initial weight',
                xticks=np.arange(depth-1), xticklabels=[f'L{k+1}→L{k+2}' for k in range(depth-1)])
    return fig


def plot_test_conditions(results, layers, bin_ms=5., smooth_ms=20., fixed_lag_ms=50., calibration_results=None):
    """L1/L6/input traces and all-layer rate maps for frozen-weight conditions."""
    names = list(results)
    fig, axes = plt.subplots(len(names), 2, figsize=(14, max(3, 2.8*len(names))), squeeze=False, layout='constrained')
    prepared = {name: propagation_series(results[name], layers, bin_ms, smooth_ms) for name in names}
    vmax = max(1., max(np.nanmax(x['layer_rate_hz']) for x in prepared.values()))
    mesh = None
    for row, name in enumerate(names):
        series = prepared[name]; t = series['time_ms']; rates = series['layer_rate_hz']
        if np.isfinite(series['input_rate_hz']).any():
            axes[row, 0].plot(t, series['input_rate_hz'], color='#999999', lw=.8, label='Measured L0')
        axes[row, 0].plot(t, rates[0], color=LAYER_COLORS[0], lw=1, label='L1')
        axes[row, 0].plot(t, rates[-1], color=LAYER_COLORS[-1], lw=1, label=f'L{len(layers)}')
        calibration = calibration_results.get(name) if calibration_results is not None else None
        summary = propagation_summary(results[name], layers, bin_ms, smooth_ms, fixed_lag_ms,
                                      calibration_result=calibration)
        score = summary['primary_L0_to_L6']
        axes[row, 0].set(title=f"{name}: L0→L{len(layers)} correlation {score['correlation']:.3f}", ylabel='Rate (Hz)', xlabel='Time (ms)')
        axes[row, 0].legend(frameon=False, ncol=3, fontsize=8)
        mesh = axes[row, 1].pcolormesh(t, np.arange(1, len(layers)+1), rates, shading='nearest',
                                      cmap='magma', vmin=0, vmax=vmax, rasterized=True)
        axes[row, 1].set(title='Frozen weights; external input reaches L1 only', ylabel='Layer', xlabel='Time (ms)',
                        yticks=np.arange(1, len(layers)+1))
    if mesh is not None:
        fig.colorbar(mesh, ax=list(axes[:, 1]), shrink=.8, label='Smoothed rate (Hz)')
    return fig


def plot_test_metrics(results, layers, fixed_lag_ms=50., calibration_results=None):
    """Single-seed descriptive comparisons; no uncertainty bars are invented."""
    names = list(results)
    propagation = [propagation_summary(results[name], layers, fixed_lag_ms=fixed_lag_ms,
                    calibration_result=calibration_results.get(name) if calibration_results is not None else None) for name in names]
    background = [background_summary(results[name], layers) for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    quantities = [([p['primary_L0_to_L6']['correlation'] for p in propagation], 'Held-out L0→L6 correlation' if calibration_results is not None else 'Prespecified-lag L0→L6 correlation'),
                  ([p['populations']['background']['mean_rate_hz'] for p in background], 'Outside-path rate (Hz)'),
                  ([p['background_current_balance']['mean_cancellation_ratio'] for p in background], 'Outside-path current ratio')]
    for ax, (values, title) in zip(axes, quantities):
        ax.bar(np.arange(len(names)), values, color=['#777777', '#b44b45', '#b28a38', '#527b9b'][:len(names)])
        ax.set(title=title, xticks=np.arange(len(names)), xticklabels=names)
        ax.tick_params(axis='x', labelrotation=25)
        for i, value in enumerate(values):
            if not np.isfinite(value):
                ax.text(i, .05, 'undefined', rotation=90, ha='center', transform=ax.get_xaxis_transform())
    axes[0].set_ylim(-1, 1)
    axes[2].set_ylim(0, 1)
    return fig
