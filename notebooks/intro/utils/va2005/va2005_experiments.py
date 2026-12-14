"""Experiment protocols for Vogels & Abbott (2005), using Brian2.

All rates are Hz, time arguments are ms, conductances are normalized to 10 nS.
Protocol choices not fully specified in the paper are documented in the notebook.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import pickle
import time
import numpy as np
import matplotlib.pyplot as plt
from va2005_core import (Config, run_network, binned_rates, spike_statistics,
                         similarity, find_pathway, pathway_edges, input_binned_rates)


OUTPUT_DIRECTORY = Path("results")


def set_output_directory(path):
    """Set one absolute output root for direct calls and all sweep helpers."""
    global OUTPUT_DIRECTORY
    OUTPUT_DIRECTORY = Path(path).expanduser().resolve()
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIRECTORY


def cached_run(cfg, graph, *, cache_dir=None, **kwargs):
    """Cache our own local simulation results, invalidated by code and arguments.

    The cache consists of Python pickle files created by this function. Do not
    replace them with files from untrusted sources. Delete the configured output cache to rerun.
    """
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(Path(__file__).with_name("va2005_core.py").read_bytes())
    h.update(pickle.dumps((cfg, kwargs), protocol=5))
    h.update(np.asarray(graph.src, dtype=np.int32).tobytes())
    h.update(np.asarray(graph.dst, dtype=np.int32).tobytes())
    cache_root = OUTPUT_DIRECTORY / "cache" if cache_dir is None else Path(cache_dir)
    path = cache_root / (h.hexdigest() + ".pkl")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    tic = time.perf_counter()
    result = run_network(cfg, graph=graph, **kwargs)
    result["wall_seconds"] = time.perf_counter() - tic
    with path.open("wb") as f:
        pickle.dump(result, f, protocol=5)
    return result


def filtered_noise(duration_ms, seed=500, mean_hz=70., sd_hz=65., tau_ms=50.):
    """Stationary Gaussian low-pass process at 1 ms, then half-wave rectified.

    Mean/SD are reconstruction choices, not values reported in the paper.
    Exact AR(1) discretization gives stationary SD independent of the time step.
    """
    rng = np.random.default_rng(seed)
    alpha = np.exp(-1. / tau_ms)
    z = np.empty(int(duration_ms))
    z[0] = rng.normal()
    eps = rng.normal(size=len(z))
    for k in range(1, len(z)):
        z[k] = alpha * z[k-1] + np.sqrt(1-alpha**2) * eps[k]
    return np.maximum(0., mean_hz + sd_hz*z)


def input_rate(result, population=0, bin_ms=5.):
    """Measured L0 rate, not its deterministic rate command."""
    return input_binned_rates(result,population=population,bin_ms=bin_ms)


def propagation_metrics(result, layers, population=0):
    t, r0 = input_rate(result, population)
    rows = []
    for k, ids in enumerate(layers):
        _, r = binned_rates(result, ids, bin_ms=5.)
        metric = similarity(r0, r, max_lag_ms=100., bin_ms=5.)
        rows.append(dict(layer=k+1, n=len(ids), rate_hz=float(np.mean(r)),
                         similarity=float(metric["similarity"]),
                         delay_ms=float(metric["delay_ms"])))
    return rows


def parameter_scan(cfg, graph, e_ns, i_ns, duration_ms=1000.):
    """Fig.1: observation starts after the startup pulse, without a long burn-in."""
    out = np.full((len(e_ns), len(i_ns), 3), np.nan)
    for a, e in enumerate(e_ns):
        for b, i in enumerate(i_ns):
            c = replace(cfg, model="COBA", we=float(e)/10, wi=float(i)/10,
                        bias_mV=0., warmup_ms=cfg.startup_ms)
            r = cached_run(c, graph, duration_ms=duration_ms, record_ids=[0])
            st = np.asarray(r["spike_t_ms"])
            last = float(st.max()) if len(st) else 0.
            # Duration is right-censored at the observation boundary.
            duration = duration_ms if last >= duration_ms-5 else last
            active_result = dict(r, duration_ms=(duration_ms if duration == duration_ms
                                                    else max(last+cfg.dt_ms, cfg.dt_ms)))
            stats = spike_statistics(active_result)
            out[a,b] = [duration, stats["mean_rate_hz"], stats["mean_cv"]]
        print(f"Fig.1: completed E = {e:g} nS", flush=True)
    return out


def plot_parameter_scan(e_ns, i_ns, values):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for k, title in enumerate(["Activity lifetime (ms)", "Rate while active (Hz)", "Mean ISI CV"]):
        im = axes[k].pcolormesh(i_ns, e_ns, values[:,:,k], shading="nearest")
        axes[k].plot(50, 3, "ks", mfc="none", ms=8)
        axes[k].set(xlabel="Inhibitory increment (nS)", ylabel="Excitatory increment (nS)", title=title)
        fig.colorbar(im, ax=axes[k])
    return fig


def calibrate_input(cfg, graph, layers, weights, rates=(50.,170.), duration_ms=600.):
    """Fit L0 -> L1 only; pathway weights are untouched. Validate on new seeds."""
    measured = np.zeros((len(weights), len(rates)))
    for a, w in enumerate(weights):
        for b, rate in enumerate(rates):
            r = cached_run(cfg, graph, layers=layers, factor=0,
                           input_rates=np.full((int(duration_ms),1), rate),
                           input_weight=float(w), duration_ms=duration_ms,
                           record_ids=[int(layers[0][0])])
            t, rr = binned_rates(r, layers[0])
            measured[a,b] = rr[t>=100].mean()
    error = np.mean((measured-np.asarray(rates)[None,:])**2, axis=1)
    return float(weights[np.argmin(error)]), measured, error


def rate_factor_scan(cfg, graph, layers, rates, factors, input_weight,
                     duration_ms=800.):
    """Fig.5a-c: rates after a 100 ms response transient, background included."""
    out = np.empty((len(rates),len(factors),len(layers)+1))
    bg = np.setdiff1d(np.arange(graph.n), np.concatenate(layers))
    for a, rate in enumerate(rates):
        for b, x in enumerate(factors):
            r = cached_run(cfg, graph, layers=layers, factor=float(x),
                           duration_ms=duration_ms, input_weight=input_weight,
                           input_rates=np.full((int(duration_ms),1),rate), record_ids=[0])
            for k, ids in enumerate(list(layers)+[bg]):
                t, rr = binned_rates(r,ids)
                out[a,b,k] = rr[t>=100].mean()
        print(f"Fig.5: {cfg.model}, L0 = {rate:g} Hz", flush=True)
    # Explicit numerical reconstruction of the visual crossing criterion.
    loss = np.mean((out[:,:,1:-1]-out[:,:,:1])**2, axis=2)
    best = np.asarray(factors)[np.argmin(loss,axis=1)]
    return out, best, loss


def similarity_factor_scan(cfg, graph, layers, factors, input_weight, command):
    out = np.empty((len(factors),len(layers)))
    for a, x in enumerate(factors):
        r = cached_run(cfg, graph, layers=layers, factor=float(x),
                       duration_ms=len(command), input_rates=command[:,None],
                       input_weight=input_weight, record_ids=[0])
        out[a] = [row["similarity"] for row in propagation_metrics(r,layers)]
    return out


def probe_scan(cfg, graph, factors, n_trials=5000, volley_sizes=(1,3), seed=987):
    """Figs.5d/6f: equivalent synaptic impulses delivered in the active network.

    20 random targets per 40ms block limit extra global drive. Repeated targets
    are separated by at least 40ms. A target gets m*(1+x)*we conductance.
    No recurrent edge is created. This reconstructs the local postsynaptic
    assay, not the presynaptic stimulation protocol (unspecified in detail).
    P(second) is UNCONDITIONAL over all trials: first in [0,5), then a
    second in [first+5,first+10). Sham impulses estimate spontaneous responses.
    """
    rng = np.random.default_rng(seed)
    batch = min(20, graph.n)
    ids, ts = [], []
    for b in range(int(np.ceil(n_trials/batch))):
        targets = rng.choice(graph.n, size=min(batch,n_trials-len(ids)),replace=False)
        ids.extend(targets.tolist()); ts.extend([100.+40*b]*len(targets))
    ids, ts = np.array(ids), np.array(ts)
    duration = float(ts.max()+60)
    out = np.empty((len(factors),len(volley_sizes),3))
    example = None
    for a,x in enumerate(factors):
        for b,m in enumerate(volley_sizes):
            impulses = [(int(i),float(t),float(m*(1+x)*cfg.we)) for i,t in zip(ids,ts)]
            r = cached_run(cfg,graph,duration_ms=duration,probes=impulses,
                           record_ids=[int(ids[0])],state_dt_ms=.1)
            first, second = 0,0
            trains = {}
            for i in np.unique(ids):
                trains[i] = r["spike_t_ms"][r["spike_i"]==i]
            for i,t in zip(ids,ts):
                train = trains[i]
                a0 = np.searchsorted(train,t)
                if a0<len(train) and train[a0]<t+5:
                    first+=1; t1=train[a0]
                    later = train[(train>=t1+5-cfg.dt_ms/2)&(train<t1+10)]
                    second += bool(len(later))
            out[a,b] = [first/n_trials,second/n_trials,n_trials]
            example = r if x==max(factors) and m==max(volley_sizes) else example
        print(f"Probe assay: {cfg.model}, factor = {x:g}",flush=True)
    return out,example


def first_wave_metrics(result,layers,onset_ms=100.,window_ms=5.):
    """Operational leading-wave measure; inspect raster as well.

    Search each layer's first 5ms peak after the previous layer's onset,
    within the following 15ms. Counts unique cells, not total spikes.
    """
    rows=[]; previous=onset_ms
    for k,ids in enumerate(layers):
        mask=np.isin(result["spike_i"],ids)
        t=result["spike_t_ms"][mask]; cells=result["spike_i"][mask]
        starts=np.arange(previous,previous+15,.5)
        counts=[len(np.unique(cells[(t>=s)&(t<s+window_ms)])) for s in starts]
        j=int(np.argmax(counts)); onset=float(starts[j]); previous=onset
        packet=t[(t>=onset)&(t<onset+40)]
        width=float(np.quantile(packet,.9)-np.quantile(packet,.1)) if len(packet)>1 else np.nan
        rows.append(dict(layer=k+1,fraction=counts[j]/len(ids),onset_ms=onset,width_ms=width))
    return rows


def step_delays(result,layers,on_ms=150.,off_ms=550.):
    """Fig.6h reconstruction: first half-height crossing of a 15ms-smoothed rate."""
    out=[]
    for ids in layers:
        t,r=binned_rates(result,ids)
        r=np.convolve(r,np.ones(3)/3,mode="same")
        baseline=np.mean(r[(t>=30)&(t<on_ms-20)])
        plateau=np.mean(r[(t>=on_ms+150)&(t<off_ms-30)])
        level=(baseline+plateau)/2
        on=np.flatnonzero((t>=on_ms)&(t<off_ms)&(r>=level))
        off=np.flatnonzero((t>=off_ms)&(r<=level))
        out.append([t[on[0]]-on_ms if len(on) and plateau>baseline else np.nan,
                    t[off[0]]-off_ms if len(off) and plateau>baseline else np.nan])
    return np.array(out)


def frequency_scan(cfg,graph,layers,frequencies,input_weight,factor=12.,min_duration_ms=2000.):
    out=[]
    for f in frequencies:
        duration=int(max(min_duration_ms, 5000/f)) # at least five periods
        t=np.arange(duration)/1000.
        command=80.+70.*np.sin(2*np.pi*f*t)
        r=cached_run(cfg,graph,layers=layers,factor=factor,input_weight=input_weight,
                     duration_ms=duration,input_rates=command[:,None],record_ids=[0])
        # Restrict lag to half a period to avoid periodic alias peaks.
        _,r0=input_rate(r)
        out.append([similarity(r0,binned_rates(r,ids)[1],
                     max_lag_ms=min(100.,500/f),bin_ms=5.)["similarity"] for ids in layers])
    return np.asarray(out)


def multiple_pathway_scan(cfg,graph,counts,input_weight,factor=12.,duration_ms=2000.):
    paths=[]; used=set(); diagnostics=[]
    for k in range(max(counts)):
        try:
            p=find_pathway(graph,seed=cfg.seed+1000+k,excluded=np.array(sorted(used),dtype=int))
        except ValueError as exc:
            diagnostics.append(str(exc)); break
        paths.append(p); used.update(np.concatenate(p).tolist())
    out=np.full((len(counts),6),np.nan)
    for row,k in enumerate(counts):
        if k>len(paths):
            continue
        multipliers=np.ones(len(graph.src))
        for p in paths[:k]:
            multipliers[pathway_edges(graph,p)]=1+factor
        command=np.column_stack([filtered_noise(duration_ms,seed=700+j) for j in range(k)])
        r=cached_run(cfg,graph,duration_ms=duration_ms,edge_multipliers=multipliers,
                     input_targets=[p[0] for p in paths[:k]],input_rates=command,
                     input_weight=input_weight,record_ids=[0])
        per_path=[[v["similarity"] for v in propagation_metrics(r,p,j)] for j,p in enumerate(paths[:k])]
        out[row]=np.nanmean(per_path,axis=0)
    return out,paths,diagnostics


def save_table(name, rows, out_dir=None):
    """Keep machine-readable measurements, including failed/NaN results."""
    path=OUTPUT_DIRECTORY if out_dir is None else Path(out_dir)
    path.mkdir(exist_ok=True,parents=True)
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    (path/(name+".json")).write_text(json.dumps(rows,indent=2,default=convert),encoding="utf-8")


def save_figure(fig,name,out_dir=None):
    path=OUTPUT_DIRECTORY/"figures" if out_dir is None else Path(out_dir)
    path.mkdir(exist_ok=True,parents=True)
    fig.savefig(path/(name+".png"),dpi=150,bbox_inches="tight")
    fig.savefig(path/(name+".svg"),bbox_inches="tight")
