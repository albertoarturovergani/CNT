"""Reproducible orchestration and array-only caches for the CNT STDP experiment."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
from scipy import sparse
import va2005_core
from va2005_core import (Config, Graph, make_graph, find_pathway, audit_pathway,
                         pathway_edges, run_network, filtered_noise_rate)


def working_config():
    return Config(we=.5, wi=6., bias_mV=0., warmup_ms=300., state_dt_ms=1.)


def array_hash(*values):
    digest=hashlib.sha256()
    for value in values:
        value=np.ascontiguousarray(value)
        digest.update(str(value.dtype).encode()); digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def source_hash(module):
    return hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()


def save_bundle(path, value):
    """Store nested scientific results without pickle or Python object arrays."""
    arrays={}
    def pack(item):
        if isinstance(item,np.ndarray):
            key=f'array_{len(arrays)}'; arrays[key]=item
            if item.dtype.hasobject:
                raise TypeError('Object arrays are not supported')
            return {'__array__':key}
        if isinstance(item,np.generic):
            return pack(item.item())
        if isinstance(item,dict):
            return {str(k):pack(v) for k,v in item.items()}
        if isinstance(item,(list,tuple)):
            return [pack(v) for v in item]
        if isinstance(item,float) and not np.isfinite(item):
            return {'__nonfinite__':str(item)}
        if isinstance(item,Path):
            return str(item)
        return item
    tree=pack(value)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,tree_json=json.dumps(tree,allow_nan=False),**arrays)
    temporary.replace(path)


def load_bundle(path):
    with np.load(path,allow_pickle=False) as archive:
        tree=json.loads(str(archive['tree_json']))
        def unpack(item):
            if isinstance(item,dict):
                if set(item)=={'__array__'}:
                    return archive[item['__array__']].copy()
                if set(item)=={'__nonfinite__'}:
                    return float(item['__nonfinite__'])
                return {k:unpack(v) for k,v in item.items()}
            if isinstance(item,list):
                return [unpack(v) for v in item]
            return item
        return unpack(tree)


def json_safe(value):
    if isinstance(value,dict): return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [json_safe(v) for v in value]
    if isinstance(value,np.ndarray): return json_safe(value.tolist())
    if isinstance(value,np.generic): return json_safe(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(json_safe(value),indent=2,allow_nan=False),encoding='utf-8')


def prepare_experiment(output_dir,cfg=None,baseline_ms=3000.,calibration_ms=1000.,
                       test_ms=2000.,n_sequences=24,input_weight=32.,manual_multiplier=13.,
                       calibration_signal_seed=4300,test_signal_seed=4301,
                       pathway_seed=2006,control_pathway_seed=2016):
    """Generate the fixed graph and measure both reconstructed operating points."""
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    cfg=working_config() if cfg is None else cfg
    graph=make_graph(cfg)
    layers=find_pathway(graph,seed=pathway_seed,width=33,depth=6)
    control=find_pathway(graph,seed=control_pathway_seed,width=33,depth=6,excluded=np.concatenate(layers))
    audit=audit_pathway(graph,layers); control_audit=audit_pathway(graph,control)
    outside=np.setdiff1d(np.arange(graph.ne),np.concatenate(layers))
    rng=np.random.default_rng(5011)
    record_ids=np.unique(np.r_[rng.choice(outside,64,replace=False),
                               rng.choice(np.arange(graph.ne,graph.n),24,replace=False),
                               np.concatenate([ids[:3] for ids in layers])])
    descriptor={'config':asdict(cfg),'graph_sha256':array_hash(graph.src,graph.dst),
                'core_sha256':source_hash(va2005_core),'graph_edges':len(graph.src),
                'layers':layers,'control_layers':control,'audit':audit,
                'control_audit':control_audit,'record_ids':record_ids,
                'baseline_ms':float(baseline_ms),'calibration_ms':float(calibration_ms),'test_ms':float(test_ms),
                'calibration_signal_seed':int(calibration_signal_seed),'test_signal_seed':int(test_signal_seed),
                'input_weight':float(input_weight),'manual_multiplier':float(manual_multiplier),'training_repetitions':int(n_sequences),
                'signal_note':'Independent half-wave-rectified OU rate commands; tau50ms, mean50Hz, SD35Hz before rectification.'}
    previous=output/'preparation.npz'
    if previous.exists():
        old=load_bundle(previous)
        for key in ['config','graph_sha256','core_sha256','baseline_ms','calibration_ms','test_ms',
                    'calibration_signal_seed','test_signal_seed','input_weight','manual_multiplier',
                    'training_repetitions']:
            if old[key]!=descriptor[key]:
                raise ValueError(f'Preparation cache changed at {key}; select a new output directory.')
        for key in ['layers','control_layers']:
            if array_hash(*old[key])!=array_hash(*descriptor[key]):
                raise ValueError(f'Cached {key} differ; select a new output directory.')
    else:
        save_bundle(previous,descriptor)
        np.savez_compressed(output/'graph.npz',src=graph.src,dst=graph.dst,n=graph.n,ne=graph.ne)
    for label,point in [('working',cfg),('paper_readout',replace(cfg,we=.3,wi=5.))]:
        cache=output/f'baseline_{label}.npz'
        if not cache.exists():
            print(f'Baseline: {label}, N={cfg.n}, {baseline_ms:g}ms observation',flush=True)
            result=run_network(point,graph=graph,duration_ms=baseline_ms,record_ids=record_ids)
            save_bundle(cache,result)
    return descriptor


def load_preparation(output_dir):
    output=Path(output_dir)
    description=load_bundle(output/'preparation.npz')
    if description['core_sha256']!=source_hash(va2005_core):
        raise ValueError('The baseline core changed; use a new experiment directory.')
    with np.load(output/'graph.npz',allow_pickle=False) as archive:
        src=archive['src'].copy(); dst=archive['dst'].copy(); n=int(archive['n']); ne=int(archive['ne'])
    if array_hash(src,dst)!=description['graph_sha256']:
        raise ValueError('The cached graph failed its integrity check.')
    matrix=sparse.csr_matrix((np.ones(len(src),dtype=np.int8),(src,dst)),shape=(n,n))
    return description,Graph(src,dst,n,ne,matrix)


def run_training(output_dir,mode,learning=None):
    from va2005_stdp import LearningConfig,train_pathway
    description,graph=load_preparation(output_dir)
    learning=(replace(LearningConfig(),n_sequences=description['training_repetitions'])
              if learning is None else learning)
    if learning.n_sequences!=description['training_repetitions']:
        raise ValueError('Learning repetitions differ from preparation; choose a fresh run directory.')
    return train_pathway(Config(**description['config']),graph,description['layers'],
                         learning=learning,mode=mode,record_ids=description['record_ids'],
                         cache_path=Path(output_dir)/f'training_{mode}.npz')


def load_training(output_dir,mode):
    import va2005_stdp
    result=va2005_stdp.load_result(Path(output_dir)/f'training_{mode}.npz')
    description,_=load_preparation(output_dir)
    provenance=result['provenance']
    if (provenance['core_sha256']!=source_hash(va2005_core)
            or provenance['engine_sha256']!=source_hash(va2005_stdp)
            or provenance['graph_sha256']!=description['graph_sha256']
            or provenance['config']!=description['config']
            or provenance['settings']['mode']!=mode
            or provenance['settings']['learning']['n_sequences']!=description['training_repetitions']):
        raise ValueError('The saved learning run does not match the current graph or simulation source.')
    return result


def condition_weights(output_dir,condition,description,graph):
    from va2005_stdp import manual_weights
    if condition=='manual':
        return manual_weights(Config(**description['config']),graph,description['layers'],
                              factor=description['manual_multiplier']-1.)
    return load_training(output_dir,condition)['weights_final']


def run_evaluation(output_dir,condition):
    from va2005_stdp import evaluate_frozen
    output=Path(output_dir)
    description,graph=load_preparation(output)
    weights=condition_weights(output,condition,description,graph)
    cfg=Config(**description['config']); results={}
    for phase in ['calibration','test','quiet']:
        duration=1000. if phase=='quiet' else description[f'{phase}_ms']
        rates=(None if phase=='quiet' else filtered_noise_rate(
            duration,seed=description[f'{phase}_signal_seed'],tau_ms=50.,mean_hz=50.,std_hz=35.))
        print(f'Evaluation: {condition}/{phase}, {duration:g}ms, frozen weights',flush=True)
        results[phase]=evaluate_frozen(cfg,graph,description['layers'],weights,
            input_rates=rates,duration_ms=duration,input_weight=description['input_weight'],
            cache_path=output/f'{phase}_{condition}.npz',record_ids=description['record_ids'])
    return results


def load_evaluation(output_dir,condition,phase='test'):
    import va2005_stdp
    result=va2005_stdp.load_result(Path(output_dir)/f'{phase}_{condition}.npz')
    if (result['provenance']['core_sha256']!=source_hash(va2005_core)
            or result['provenance']['engine_sha256']!=source_hash(va2005_stdp)):
        raise ValueError('Saved evaluation source differs from the current simulator.')
    return result


def verify_experiment_cache(output_dir):
    """Verify the complete saved numerical dataset before displaying reference runs."""
    import va2005_stdp
    output=Path(output_dir)
    manifest=json.loads((output/'experiment_manifest.json').read_text(encoding='utf-8'))
    if (manifest['core_sha256']!=source_hash(va2005_core)
            or manifest['engine_sha256']!=source_hash(va2005_stdp)):
        raise ValueError('Saved data were generated by a different simulation source.')
    for relative,expected in manifest['files'].items():
        path=output/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Saved experimental data changed or are missing: {relative}')
    return manifest


def summarize_experiment(output_dir,export_figures=True):
    from va2005_stdp_analysis import background_summary,propagation_summary
    output=Path(output_dir); description,graph=load_preparation(output)
    layers=description['layers']; control=description['control_layers']
    baseline=load_bundle(output/'baseline_working.npz')
    paper=load_bundle(output/'baseline_paper_readout.npz')
    conditions=['static','ordered','shuffled','manual']
    tests={name:load_evaluation(output,name,'test') for name in conditions}
    calibrations={name:load_evaluation(output,name,'calibration') for name in conditions}
    quiet={name:load_evaluation(output,name,'quiet') for name in conditions}
    training={name:load_training(output,name) for name in conditions if name!='manual'}
    for phase,collection in [('test',tests),('calibration',calibrations)]:
        reference=collection['static']
        for name,result in collection.items():
            for key in ['input_spike_i','input_spike_t_ms']:
                if not np.array_equal(reference[key],result[key]):
                    raise AssertionError(f'Exogenous input streams differ: {phase}/{name}/{key}')
            if result['plasticity_enabled'] or result['teacher_enabled']:
                raise AssertionError('Learning or teacher present in frozen evaluation.')
    metrics={name:propagation_summary(tests[name],layers,calibration_result=calibrations[name])
             for name in conditions}
    control_metrics={name:propagation_summary(tests[name],control,calibration_result=calibrations[name])
                     for name in conditions}
    summary={'preparation':description,'baseline_working':background_summary(baseline,layers),
             'baseline_paper_readout':background_summary(paper,layers),'propagation':metrics,
             'untrained_pathway':control_metrics,
             'quiet_background':{name:background_summary(quiet[name],layers) for name in conditions},
             'training':{name:{'freeze_verified':r['freeze_verified'],
                               'non_ee_unchanged':r['non_ee_unchanged'],
                               'numerically_valid':r['numerically_valid'],
                               'wall_seconds':r['wall_seconds'],
                               'washout':background_summary(r['washout'],layers),
                               'final_mean_forward':r['weight_history']['mean_forward'][-1],
                               'final_mean_ee':r['weight_history']['mean_ee'][-1],
                               'upper_fraction':r['weight_history']['upper_fraction'][-1]}
                         for name,r in training.items()},
             'matched_input_streams':True,'independent_calibration_and_test':True,
             'scope':f"One graph/seed; executed {description['training_repetitions']}-sequence pilot, not a population-level learning claim."}
    write_json(output/'summary.json',summary)
    if export_figures:
        import matplotlib.pyplot as plt
        from va2005_stdp_analysis import (plot_background,plot_training,plot_weight_changes,
                                         plot_test_conditions,plot_test_metrics)
        folder=output/'figures'; folder.mkdir(exist_ok=True)
        initial_we=description['config']['we']
        figures={'baseline':plot_background(baseline,layers),
                 'training_ordered':plot_training(training['ordered'],graph,layers,initial_we=initial_we),
                 'training_shuffled':plot_training(training['shuffled'],graph,layers,initial_we=initial_we),
                 'weights_ordered':plot_weight_changes(graph,layers,training['ordered']['weights_final'],initial_we),
                 'test_rates':plot_test_conditions(tests,layers,calibration_results=calibrations),
                 'test_metrics':plot_test_metrics(tests,layers,calibration_results=calibrations)}
        for name,figure in figures.items():
            figure.savefig(folder/f'{name}.png',dpi=150,bbox_inches='tight')
            plt.close(figure)
    import va2005_stdp
    manifest={'config':description['config'],'training_repetitions':description['training_repetitions'],
              'core_sha256':source_hash(va2005_core),'engine_sha256':source_hash(va2005_stdp),
              'graph_sha256':description['graph_sha256'],
              'files':{path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(output.glob('*.npz'))}}
    write_json(output/'experiment_manifest.json',manifest)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['prepare','train','evaluate','summarize','all'],default='all')
    parser.add_argument('--condition',choices=['static','ordered','shuffled','manual'],default='ordered')
    args=parser.parse_args()
    started=time.perf_counter()
    if args.phase in ['prepare','all']: prepare_experiment(args.output_dir)
    if args.phase=='train': run_training(args.output_dir,args.condition)
    if args.phase=='evaluate': run_evaluation(args.output_dir,args.condition)
    if args.phase=='all':
        for mode in ['static','ordered','shuffled']: run_training(args.output_dir,mode)
        for mode in ['static','ordered','shuffled','manual']: run_evaluation(args.output_dir,mode)
    if args.phase in ['summarize','all']:
        import matplotlib.pyplot as plt
        plt.switch_backend('Agg')
        summarize_experiment(args.output_dir)
    print(f'Completed {args.phase} in {time.perf_counter()-started:.1f}s',flush=True)


if __name__=='__main__':
    main()
