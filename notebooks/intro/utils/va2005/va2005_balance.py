"""Per-neuron conductance fractions for the unchanged Vogels--Abbott core.

The requested statistic is B_i(t) = gE_i(t)/(gE_i(t)+gI_i(t)), followed by
an instantaneous mean and population SD across neurons. It is not the ratio
of population-averaged conductances and is not an E/I current-balance measure.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import hashlib
import json

import brian2
import numpy as np
import matplotlib.pyplot as plt
import va2005_core
from va2005_core import run_network


PROTOCOL_VERSION = 1
GL_NS = 10.


def _array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def compute_conductance_balance(ge, gi, t_ms, record_ids,
                                sample_ids=(0, 100, 1000)):
    """Reduce all recorded cells using bounded-memory time blocks.

    ge/gi have shape (cells, times) and use the core's units of g_L = 10 nS.
    Zero total conductance gives an undefined B, excluded from both means and
    SDs. Counts are returned for every time and every cell. All SDs use ddof=0.
    No large per-cell/time ratio matrix is retained in the returned report.
    """
    ge = np.asarray(ge, dtype=float)
    gi = np.asarray(gi, dtype=float)
    times = np.asarray(t_ms, dtype=float)
    ids = np.asarray(record_ids)
    if ge.ndim != 2 or gi.shape != ge.shape or min(ge.shape) == 0:
        raise ValueError('ge and gi must share a nonempty (cells, times) shape.')
    n_cells, n_times = ge.shape
    if times.shape != (n_times,) or np.any(~np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError('t_ms must contain one finite, increasing time per column.')
    if ids.shape != (n_cells,) or np.any(~np.isfinite(ids)) or np.any(ids < 0) or np.any(ids != np.floor(ids)):
        raise ValueError('record_ids must contain a nonnegative integer for every row.')
    ids = ids.astype(np.int64)
    if len(np.unique(ids)) != n_cells:
        raise ValueError('record_ids cannot contain duplicates.')
    if np.any(~np.isfinite(ge)) or np.any(~np.isfinite(gi)) or np.any(ge < 0) or np.any(gi < 0):
        raise ValueError('Conductances must be finite and nonnegative.')
    requested = np.asarray(sample_ids, dtype=int).reshape(-1)
    if len(np.unique(requested)) != len(requested):
        raise ValueError('sample_ids cannot contain duplicates.')
    positions = {int(neuron): row for row, neuron in enumerate(ids)}
    chosen = np.asarray([neuron for neuron in requested if int(neuron) in positions], dtype=np.int64)
    sample_rows = np.asarray([positions[int(neuron)] for neuron in chosen], dtype=int)
    report = {
        'time_ms': times.copy(), 'record_ids': ids.copy(), 'sample_ids': chosen,
        'balance_mean': np.full(n_times, np.nan), 'balance_std': np.full(n_times, np.nan),
        'balance_valid_count': np.zeros(n_times, dtype=np.int64),
        'ge_mean_nS': np.empty(n_times), 'ge_std_nS': np.empty(n_times),
        'gi_mean_nS': np.empty(n_times), 'gi_std_nS': np.empty(n_times),
        'sample_balance': np.full((len(chosen), n_times), np.nan),
        'sample_ge_nS': ge[sample_rows].copy()*GL_NS,
        'sample_gi_nS': gi[sample_rows].copy()*GL_NS,
    }
    cell_count = np.zeros(n_cells, dtype=np.int64)
    cell_mean = np.zeros(n_cells)
    cell_m2 = np.zeros(n_cells)
    # Combining centered block moments avoids cancellation in nearly constant
    # cell traces, while preventing another full N by T matrix allocation.
    for first in range(0, n_times, 256):
        last = min(first+256, n_times)
        e, i = ge[:,first:last], gi[:,first:last]
        total = e+i
        valid = total > 0
        ratio = np.divide(e, total, out=np.zeros_like(total), where=valid)
        count_t = valid.sum(axis=0)
        mean_t = np.divide(ratio.sum(axis=0), count_t,
                           out=np.zeros(last-first), where=count_t > 0)
        centered = np.where(valid, ratio-mean_t[None,:], 0.)
        variance_t = np.divide(np.einsum('ij,ij->j', centered, centered), count_t,
                               out=np.zeros(last-first), where=count_t > 0)
        report['balance_mean'][first:last] = np.where(count_t > 0, mean_t, np.nan)
        report['balance_std'][first:last] = np.where(count_t > 0, np.sqrt(variance_t), np.nan)
        report['balance_valid_count'][first:last] = count_t
        report['ge_mean_nS'][first:last] = e.mean(axis=0)*GL_NS
        report['ge_std_nS'][first:last] = e.std(axis=0, ddof=0)*GL_NS
        report['gi_mean_nS'][first:last] = i.mean(axis=0)*GL_NS
        report['gi_std_nS'][first:last] = i.std(axis=0, ddof=0)*GL_NS
        report['sample_balance'][:,first:last] = np.where(valid[sample_rows], ratio[sample_rows], np.nan)
        count_n = valid.sum(axis=1)
        mean_n = np.divide(ratio.sum(axis=1), count_n,
                           out=np.zeros(n_cells), where=count_n > 0)
        centered = np.where(valid, ratio-mean_n[:,None], 0.)
        m2_n = np.einsum('ij,ij->i', centered, centered)
        combined = cell_count+count_n
        delta = mean_n-cell_mean
        fraction = np.divide(count_n, combined, out=np.zeros(n_cells), where=combined > 0)
        cross = np.divide(cell_count.astype(float)*count_n, combined,
                          out=np.zeros(n_cells), where=combined > 0)
        cell_mean += delta*fraction
        cell_m2 += m2_n + delta*delta*cross
        cell_count = combined
    cell_variance = np.divide(cell_m2, cell_count,
                              out=np.zeros(n_cells), where=cell_count > 0)
    report['cell_balance_mean'] = np.where(cell_count > 0, cell_mean, np.nan)
    report['cell_balance_std'] = np.where(cell_count > 0, np.sqrt(cell_variance), np.nan)
    report['cell_balance_valid_count'] = cell_count
    report['metadata'] = {
        'definition': 'B_i(t) = ge_i(t) / (ge_i(t) + gi_i(t))',
        'aggregation': 'Per-cell fractions first; instantaneous population mean and SD second.',
        'n_cells': n_cells, 'n_time_samples': n_times, 'standard_deviation_ddof': 0,
        'zero_total_conductance': 'undefined; excluded and reported in valid counts',
        'conductance_scale_nS': GL_NS, 'requested_sample_ids': requested.tolist(),
        'missing_sample_ids': [int(x) for x in requested if int(x) not in positions],
        'raw_population_traces_retained': False,
    }
    return report


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _save_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Keep names short for deeply nested Windows/OneDrive checkouts. The full
    # signature remains in the metadata and is checked when loading.
    stem = 'b_' + report['metadata']['signature'][:16]
    archive_path = directory/(stem+'.npz')
    temporary = directory/(stem+'.tmp.npz')
    arrays = {key:value for key,value in report.items() if isinstance(value, np.ndarray)}
    np.savez_compressed(temporary, **arrays,
                        metadata_json=json.dumps(report['metadata'], sort_keys=True, allow_nan=False))
    temporary.replace(archive_path)
    sidecar = dict(report['metadata'], archive_sha256=hashlib.sha256(archive_path.read_bytes()).hexdigest())
    _write_json(directory/(stem+'.json'), sidecar)


def _load_report(directory, expected_signature):
    stem = 'b_' + expected_signature[:16]
    archive_path = directory/(stem+'.npz')
    sidecar_path = directory/(stem+'.json')
    if not sidecar_path.is_file():
        raise ValueError('The conductance-balance cache is incomplete: its metadata JSON is missing.')
    metadata = json.loads(sidecar_path.read_text(encoding='utf-8'))
    digest = metadata.pop('archive_sha256')
    if digest != hashlib.sha256(archive_path.read_bytes()).hexdigest():
        raise ValueError('The conductance-balance archive does not match its saved checksum.')
    if metadata.get('signature') != expected_signature:
        raise ValueError('The saved conductance-balance parameters or sources differ; use a new cache directory.')
    with np.load(archive_path, allow_pickle=False) as archive:
        embedded = json.loads(str(archive['metadata_json']))
        if embedded != metadata:
            raise ValueError('The embedded and external conductance-balance metadata differ.')
        report = {key:archive[key].copy() for key in archive.files if key != 'metadata_json'}
    if not np.array_equal(report['record_ids'], np.arange(metadata['config']['n'])):
        raise ValueError('The conductance-balance archive does not contain every neuron.')
    report['metadata'] = metadata
    report['from_cache'] = True
    return report


def measure_background_balance(cfg, graph, background, cache_dir,
                               sample_ids=(0, 100, 1000)):
    """Rerun the same background with every cell recorded, then keep only moments.

    The unchanged core produces the exact same seeded trajectory. The helper
    verifies both spike IDs and spike times against the supplied background;
    it refuses to combine moments from a different trajectory. At N=10,000,
    1,500 ms and 0.5 ms sampling, temporary state arrays are about 720 MB plus
    Brian's recording/copy overhead. Only compact summaries are cached.
    """
    if background['n'] != cfg.n or graph.n != cfg.n:
        raise ValueError('The configuration, graph and background must have the same cell count.')
    if background['config'] != asdict(cfg):
        raise ValueError('The supplied background uses a different configuration.')
    duration = float(background['duration_ms'])
    if duration <= 0:
        raise ValueError('The background observation duration must be positive.')
    original_times = np.asarray(background['t_state_ms'], dtype=float)
    state_step = cfg.state_dt_ms
    if len(original_times) > 1:
        steps = np.diff(original_times)
        if not np.allclose(steps, steps[0], rtol=0, atol=1e-8):
            raise ValueError('The original background state samples are not uniformly spaced.')
        # Prefer the exact configuration value when it matches the actual grid.
        state_step = cfg.state_dt_ms if np.isclose(steps[0], cfg.state_dt_ms) else float(steps[0])
    protocol = {
        'protocol_version': PROTOCOL_VERSION, 'config': asdict(cfg),
        'duration_ms': duration, 'state_dt_ms': float(state_step),
        'graph_sha256': _array_digest(graph.src, graph.dst), 'graph_edges': len(graph.src),
        'original_spikes_sha256': _array_digest(background['spike_i'], background['spike_t_ms']),
        'original_state_times_sha256': _array_digest(original_times),
        'sample_ids': np.asarray(sample_ids, dtype=int).reshape(-1).tolist(),
        'core_sha256': hashlib.sha256(Path(va2005_core.__file__).read_bytes()).hexdigest(),
        'module_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'brian2_version': brian2.__version__, 'numpy_version': np.__version__,
    }
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir)
    if (directory/('b_'+signature[:16]+'.npz')).is_file():
        return _load_report(directory, signature)
    recording = run_network(cfg, graph=graph, duration_ms=duration,
                             record_ids=np.arange(cfg.n), record_all_v=False,
                             state_dt_ms=state_step)
    if (not np.array_equal(recording['spike_i'], background['spike_i'])
            or not np.array_equal(recording['spike_t_ms'], background['spike_t_ms'])):
        raise ValueError('The all-cell rerun does not match the original background spike trajectory.')
    if not np.array_equal(recording['t_state_ms'], original_times):
        raise ValueError('The all-cell rerun does not match the original state sampling times.')
    if not np.array_equal(recording['record_ids'], np.arange(cfg.n)):
        raise AssertionError('The rerun failed to record all neurons.')
    report = compute_conductance_balance(recording['ge'], recording['gi'],
                                         recording['t_state_ms'], recording['record_ids'], sample_ids)
    del recording
    report['metadata'].update(protocol)
    report['metadata'].update(signature=signature, all_cells_recorded=True,
                              rerun_spikes_identical=True, rerun_state_times_identical=True)
    _save_report(report, directory)
    report['from_cache'] = False
    return report


def plot_conductance_balance(report):
    """Plot instantaneous population moments, sample traces and per-cell means."""
    times = report['time_ms']
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    ax = axes[0,0]
    for variable, label, color in [('ge','Excitatory','#c74c45'), ('gi','Inhibitory','#426b9b')]:
        mean, sd = report[f'{variable}_mean_nS'], report[f'{variable}_std_nS']
        ax.plot(times, mean, color=color, label=label)
        ax.fill_between(times, mean-sd, mean+sd, color=color, alpha=.18)
    ax.set(title='Conductances: population mean ± SD', xlabel='Time after warm-up (ms)',
           ylabel='Conductance (nS)', ylim=(0,None))
    ax.legend(frameon=False)
    ax = axes[0,1]
    mean, sd = report['balance_mean'], report['balance_std']
    ax.plot(times, mean, color='#643b8a', label='Mean across cells')
    ax.fill_between(times, mean-sd, mean+sd, color='#643b8a', alpha=.2, label='±1 population SD')
    ax.set(title='Compute B per cell, then average', xlabel='Time after warm-up (ms)',
           ylabel='B = gE / (gE + gI)', ylim=(0,1))
    ax.legend(frameon=False)
    ax = axes[1,0]
    for cell, values in zip(report['sample_ids'], report['sample_balance']):
        ax.plot(times, values, linewidth=.9, label=f'Cell {cell}')
    ax.set(title='Example single-cell conductance fractions', xlabel='Time after warm-up (ms)',
           ylabel='B = gE / (gE + gI)', ylim=(0,1))
    if len(report['sample_ids']): ax.legend(frameon=False)
    ax = axes[1,1]
    values = report['cell_balance_mean']
    finite = np.isfinite(values)
    ax.hist(values[finite], bins=np.linspace(0,1,31), color='#779c73', edgecolor='white')
    ax.set(title='Time-averaged fraction for each neuron', xlabel='Mean B over the recorded interval',
           ylabel='Number of cells', xlim=(0,1))
    qualifier = 'all' if report['metadata'].get('all_cells_recorded') else 'recorded'
    fig.suptitle(f"Conductance fractions · {report['metadata']['n_cells']:,} {qualifier} cells")
    return fig
