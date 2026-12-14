"""Computed Figure 1 parameter map for Vogels & Abbott (2005).

This module uses the same Brian2 COBA implementation as the notebook. It stores
one compact record per independently initialized parameter pair and can resume
an interrupted sweep. It does not digitize or fabricate the paper's heat maps.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Patch
import brian2
import va2005_core
from va2005_core import Config, Graph, make_graph, run_network, spike_statistics
from scipy import sparse

PROTOCOL_VERSION = 1
_WORKER_GRAPH = None
_WORKER_CONFIG = None
_WORKER_DURATION = None


def figure1_config(cfg):
    """The observation starts at the end of startup, without a long burn-in."""
    return replace(cfg, model='COBA', we=.3, wi=5., bias_mV=0.,
                   warmup_ms=cfg.startup_ms, state_dt_ms=1.)


def _json_safe(value):
    if isinstance(value, dict):
        return {k:_json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(_json_safe(value),indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def _initialize_worker(graph_path, config, duration_ms):
    global _WORKER_GRAPH, _WORKER_CONFIG, _WORKER_DURATION
    with np.load(graph_path,allow_pickle=False) as data:
        src=data['src']; dst=data['dst']; n=int(data['n']); ne=int(data['ne'])
    matrix=sparse.csr_matrix((np.ones(len(src),dtype=np.int8),(src,dst)),shape=(n,n))
    _WORKER_GRAPH=Graph(src,dst,n,ne,matrix)
    _WORKER_CONFIG=Config(**config)
    _WORKER_DURATION=float(duration_ms)


def summarize_trial(result, dt_ms, terminal_window_ms=5.):
    """Population rate uses full T for censored trials, active duration otherwise.

    A trial is right-censored if its last spike lies in the final 5 ms (the
    model's refractory period). This operational rule is explicitly reconstructed.
    CV is the mean of per-cell CVs with >=2 complete ISIs. Nonfinite values are
    not turned into biological silence.
    """
    duration=float(result['duration_ms'])
    times=np.maximum(np.asarray(result['spike_t_ms'],dtype=float),0.)
    count=len(times)
    last=float(times.max()) if count else None
    censored=bool(count and last >= duration-terminal_window_ms-dt_ms*1e-6)
    active_duration=duration if censored else (min(duration,last+dt_ms) if count else 0.)
    stats=spike_statistics(result)
    rate=count/(result['n']*active_duration/1000.) if active_duration else 0.
    voltages=np.asarray(result['v_mV'])
    mean_v=np.asarray(result['mean_v_mV'])
    sample_min=float(np.min(voltages)); sample_max=float(np.max(voltages))
    finite=bool(np.all(np.isfinite(voltages)) and np.all(np.isfinite(mean_v))
                and np.all(np.isfinite(result['ge'])) and np.all(np.isfinite(result['gi'])))
    # In the post-startup COBA model V cannot physically be below E_I=-80mV.
    bounded=bool(sample_min >= -80.-1e-6 and sample_max <= 0.+1e-6
                 and np.min(mean_v) >= -80.-1e-6 and np.max(mean_v) <= 0.+1e-6)
    valid=finite and bounded
    return {
        'lifetime_ms':active_duration,'last_spike_ms':last,
        'right_censored':censored,'silent':count==0,
        'status':('sustained' if censored else ('silent' if count==0 else 'transient')) if valid else 'numerical_failure',
        'spike_count':count,'mean_rate_hz':float(rate),'mean_cv':stats['mean_cv'],
        'cv_valid_neurons':stats['cv_valid_neurons'],'numerically_valid':valid,
        'sample_v_min_mV':sample_min,'sample_v_max_mV':sample_max,
        'all_cell_mean_v_min_mV':float(np.min(mean_v)),
        'all_cell_mean_v_max_mV':float(np.max(mean_v)),
        'diagnostic_note':'64 sampled voltage/conductance traces at 1ms; finite/bounded time averages for every cell',
    }


def _simulate_point(task):
    a,b,e_ns,i_ns=task
    cfg=replace(_WORKER_CONFIG,we=float(e_ns)/10.,wi=float(i_ns)/10.)
    started=time.perf_counter()
    result=run_network(cfg,graph=_WORKER_GRAPH,duration_ms=_WORKER_DURATION,
                       record_ids=np.linspace(0,cfg.n-1,min(64,cfg.n),dtype=int),
                       record_all_v=True)
    row=summarize_trial(result,cfg.dt_ms)
    row.update(row=int(a),column=int(b),excitatory_nS=float(e_ns),inhibitory_nS=float(i_ns),
               wall_seconds=time.perf_counter()-started)
    return row


def run_figure1_scan(cfg, graph=None, excitatory_nS=None, inhibitory_nS=None,
                     duration_ms=1000., workers=4, output_dir='figure1'):
    """Run/resume all pairs and return arrays with full provenance.

    Default grid has 21x21 points, including both zero axes. Each worker uses
    identical connectivity and initial-condition seeds; only synaptic increments
    change. No pathway enhancement or external input is present.
    """
    cfg=figure1_config(cfg)
    if duration_ms <= 0 or int(workers)<1:
        raise ValueError('duration_ms and workers must be positive')
    e=np.arange(0.,10.01,.5) if excitatory_nS is None else np.asarray(excitatory_nS,dtype=float)
    i=np.arange(0.,100.01,5.) if inhibitory_nS is None else np.asarray(inhibitory_nS,dtype=float)
    if e.ndim!=1 or i.ndim!=1 or len(e)==0 or len(i)==0 or np.any(e<0) or np.any(i<0):
        raise ValueError('Conductance axes must be nonempty nonnegative vectors')
    graph=make_graph(cfg) if graph is None else graph
    if graph.n!=cfg.n:
        raise ValueError('Graph size differs from Config')
    output=Path(output_dir).resolve(); output.mkdir(parents=True,exist_ok=True)
    point_dir=output/'points'; point_dir.mkdir(exist_ok=True)
    h=hashlib.sha256(); h.update(graph.src.tobytes()); h.update(graph.dst.tobytes())
    protocol={
        'protocol_version':PROTOCOL_VERSION,'config':asdict(cfg),
        'excitatory_nS':e.tolist(),'inhibitory_nS':i.tolist(),
        'duration_ms':float(duration_ms),'terminal_window_ms':5.,'solver':'euler',
        'graph_sha256':h.hexdigest(),'graph_edges':len(graph.src),
        'core_sha256':hashlib.sha256(Path(va2005_core.__file__).read_bytes()).hexdigest(),
        'brian2_version':brian2.__version__,'numpy_version':np.__version__,
        'grid_note':'0.5/5 nS resolution reconstructed from the displayed figure; not specified in the text',
    }
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    protocol_path=output/'protocol.json'
    if protocol_path.exists():
        previous=json.loads(protocol_path.read_text(encoding='utf-8'))
        if previous.get('signature')!=signature:
            raise ValueError('This output directory contains a different scan. Choose a new directory.')
    else:
        _write_json(protocol_path,dict(protocol,signature=signature))
    graph_path=output/'graph.npz'
    if not graph_path.exists():
        np.savez_compressed(graph_path,src=graph.src,dst=graph.dst,n=graph.n,ne=graph.ne)
    tasks=[]; rows={}
    for a,ev in enumerate(e):
        for b,iv in enumerate(i):
            path=point_dir/f'{a:02d}_{b:02d}.json'
            if path.exists():
                row=json.loads(path.read_text(encoding='utf-8'))
                if row.get('signature')!=signature:
                    raise ValueError(f'Checkpoint signature mismatch: {path.name}')
                rows[(a,b)]=row
            else:
                tasks.append((a,b,float(ev),float(iv)))
    total=len(e)*len(i); started=time.perf_counter()
    print(f'Figure 1: {len(rows)}/{total} points already complete; {workers} worker(s).',flush=True)
    def retain(row):
        row['signature']=signature
        rows[(row['row'],row['column'])]=row
        _write_json(point_dir/f"{row['row']:02d}_{row['column']:02d}.json",row)
        if len(rows)%10==0 or len(rows)==total:
            elapsed=time.perf_counter()-started
            print(f'Figure 1: {len(rows)}/{total} points; {elapsed/60:.1f} min in this invocation.',flush=True)
            _write_json(output/'progress.json',{'complete':len(rows),'total':total,
                         'elapsed_seconds':elapsed,'updated_utc':datetime.now(timezone.utc).isoformat()})
    if int(workers)==1:
        _initialize_worker(graph_path,asdict(cfg),duration_ms)
        for task in tasks:
            retain(_simulate_point(task))
    elif tasks:
        # Keep each worker's numerical libraries single-threaded; parallelism is by trial.
        old={key:os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')}
        for key in old: os.environ[key]='1'
        try:
            with ProcessPoolExecutor(max_workers=int(workers),mp_context=multiprocessing.get_context('spawn'),
                     initializer=_initialize_worker,initargs=(graph_path,asdict(cfg),duration_ms)) as pool:
                futures=[pool.submit(_simulate_point,task) for task in tasks]
                for future in as_completed(futures):
                    retain(future.result())
        finally:
            for key,value in old.items():
                if value is None: os.environ.pop(key,None)
                else: os.environ[key]=value
    arrays={name:np.full((len(e),len(i)),np.nan) for name in
            ['lifetime_ms','mean_rate_hz','mean_cv','last_spike_ms','cv_valid_neurons',
             'spike_count','wall_seconds','sample_v_min_mV','sample_v_max_mV']}
    sustained=np.zeros((len(e),len(i)),dtype=bool)
    valid=np.zeros_like(sustained); silent=np.zeros_like(sustained)
    for (a,b),row in rows.items():
        for name in arrays:
            arrays[name][a,b]=np.nan if row[name] is None else row[name]
        sustained[a,b]=row['right_censored']; valid[a,b]=row['numerically_valid']; silent[a,b]=row['silent']
    metadata=dict(protocol,signature=signature,completed_points=len(rows),workers=int(workers),
                  completed_utc=datetime.now(timezone.utc).isoformat(),
                  sustained_points=int((sustained & valid).sum()),silent_points=int((silent & valid).sum()),
                  transient_points=int((~sustained & ~silent & valid).sum()),
                  numerical_failure_points=int((~valid).sum()),
                  phase_boundary_note='One fixed graph and one initialization; lifetime is right-censored at 1000ms.')
    data=dict(e_nS=e,i_nS=i,**arrays,sustained=sustained,silent=silent,numerically_valid=valid,metadata=metadata)
    save_figure1_data(data,output/'figure1_scan.npz')
    _write_json(output/'figure1_metadata.json',metadata)
    print(f'Figure 1 complete: {int(valid.sum())}/{total} numerically valid; {int((sustained & valid).sum())} sustained.',flush=True)
    return data


def save_figure1_data(data,path):
    arrays={k:v for k,v in data.items() if k!='metadata'}
    np.savez_compressed(path,**arrays,metadata_json=json.dumps(_json_safe(data['metadata']),sort_keys=True))


def load_figure1_data(path,expected_cfg=None):
    """Load numerical results, never a placeholder or digitized image."""
    with np.load(path,allow_pickle=False) as archive:
        data={name:archive[name].copy() for name in archive.files if name!='metadata_json'}
        data['metadata']=json.loads(str(archive['metadata_json']))
    shape=(len(data['e_nS']),len(data['i_nS']))
    if data['mean_rate_hz'].shape!=shape or data['metadata']['completed_points']!=int(np.prod(shape)):
        raise ValueError('Incomplete Figure 1 scan')
    if expected_cfg is not None:
        expected=asdict(figure1_config(expected_cfg))
        recorded=data['metadata']['config']
        if any(recorded[key]!=value for key,value in expected.items()):
            raise ValueError('Saved Figure 1 parameters differ from the current Config; recompute explicitly.')
        core_hash=hashlib.sha256(Path(va2005_core.__file__).read_bytes()).hexdigest()
        if data['metadata']['core_sha256']!=core_hash:
            raise ValueError('The Brian2 core changed since the saved Figure 1 scan; recompute explicitly.')
    return data


def figure1_point(data,e_ns=3.,i_ns=50.):
    a=np.flatnonzero(np.isclose(data['e_nS'],e_ns)); b=np.flatnonzero(np.isclose(data['i_nS'],i_ns))
    if len(a)!=1 or len(b)!=1:
        raise ValueError('Requested point is absent from the saved grid')
    row,column=int(a[0]),int(b[0])
    return _json_safe({name:data[name][row,column] for name in
        ['lifetime_ms','mean_rate_hz','mean_cv','cv_valid_neurons','sustained','silent','numerically_valid']})


def plot_figure1(data):
    """Three panels with the paper's domains, fixed scales and silence hatching."""
    e,i=data['e_nS'],data['i_nS']
    valid=data['numerically_valid']; sustained=data['sustained']
    fig,axes=plt.subplots(1,3,figsize=(15,5.3),sharey=True,layout='constrained')
    lifetime_map=LinearSegmentedColormap.from_list('va_lifetime',['#fff21b','#ffb415','#ff651a'])
    rate_map=plt.colormaps['turbo'].copy(); rate_map.set_under('#263899'); rate_map.set_bad('#f3f3f3')
    cv_map=LinearSegmentedColormap.from_list('va_cv',['#68c58b','#f4e976','#fd8b52','#e02b36'])
    cv_map.set_over('#505050'); cv_map.set_bad('#f3f3f3')
    specifications=[
        ('lifetime_ms','a  Activity lifetime',lifetime_map,Normalize(0,data['metadata']['duration_ms']),
         [0,250,500,750,1000],'Time after startup (ms)'),
        ('mean_rate_hz','b  Mean firing rate',rate_map,LogNorm(10,200),[10,25,50,100,200],'Rate while active (Hz)'),
        ('mean_cv','c  Mean ISI CV',cv_map,Normalize(0,3),[0,1,2,3],'Mean per-neuron CV'),
    ]
    for k,(name,title,cmap,norm,ticks,label) in enumerate(specifications):
        values=np.ma.masked_where(~valid,data[name])
        if name=='mean_rate_hz': values=np.ma.masked_where(values<=0,values)
        mesh=axes[k].pcolormesh(i,e,values,cmap=cmap,norm=norm,shading='nearest',rasterized=True)
        cb=fig.colorbar(mesh,ax=axes[k],location='top',pad=.03,shrink=.94,
                       extend='min' if k==1 else ('max' if k==2 else 'neither'))
        cb.set_ticks(ticks); cb.set_label(label)
        if k==1: cb.set_ticklabels(['10','25','50','100','200'])
        if k>0 and np.any(~sustained & valid):
            hatch=axes[k].contourf(i,e,(~sustained & valid).astype(float),levels=[.5,1.5],
                                   colors='none',hatches=['xxxx'])
            hatch.set_edgecolor('white'); hatch.set_linewidth(.0)
        if np.any(~valid):
            axes[k].contourf(i,e,(~valid).astype(float),levels=[.5,1.5],colors=['#777777'],alpha=.9)
        axes[k].plot(50,3,'s',ms=8,mfc='none',mec='black',mew=1.5)
        axes[k].plot(60,5,'D',ms=7,mfc='none',mec='#7245b4',mew=1.5)
        axes[k].set(title=title,xlabel='Inhibitory increment (nS)',xlim=(0,100),ylim=(0,10),
                    xticks=np.arange(0,101,20),yticks=np.arange(0,11,2))
    axes[0].set_ylabel('Excitatory increment (nS)')
    handles=[plt.Line2D([],[],marker='s',mfc='none',mec='black',ls='none',label='Paper readout: 3 / 50 nS'),
             plt.Line2D([],[],marker='D',mfc='none',mec='#7245b4',ls='none',label='Working preset: 5 / 60 nS'),
             Patch(facecolor='#999999',edgecolor='white',hatch='xxxx',label='Not sustained for 1 s')]
    if np.any(~valid):
        handles.append(Patch(facecolor='#777777',label='Numerical bound violation'))
    fig.legend(handles=handles,loc='outside lower center',ncol=len(handles),frameon=False,fontsize=9)
    fig.suptitle(f"Figure 1 reconstruction · {data['metadata']['completed_points']} computed points · "
                 f"N={data['metadata']['config']['n']:,}, dt={data['metadata']['config']['dt_ms']:g} ms")
    return fig


def main():
    # CLI exports do not need a GUI toolkit; notebook imports retain their backend.
    plt.switch_backend('Agg')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    data=run_figure1_scan(Config(),workers=args.workers,output_dir=args.output_dir)
    fig=plot_figure1(data)
    fig.savefig(args.output_dir/'figure1_computed.png',dpi=180,bbox_inches='tight')
    fig.savefig(args.output_dir/'figure1_computed.svg',bbox_inches='tight')
    _write_json(args.output_dir/'selected_points.json',
                {'paper_readout':figure1_point(data,3,50),'working_preset':figure1_point(data,5,60)})
    print(json.dumps(_json_safe({'paper_readout':figure1_point(data,3,50),
                               'working_preset':figure1_point(data,5,60)}),indent=2))


if __name__=='__main__':
    main()
