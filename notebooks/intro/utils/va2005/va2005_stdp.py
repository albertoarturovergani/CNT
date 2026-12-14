"""Activity-guided pathway strengthening in the CNT Vogels--Abbott network.

This is a new experiment, not a plasticity result reported in the 2005 article.
Only existing E->E edges learn. Conductances are normalized by g_L = 10 nS.
All simulations are explicit calls; importing this module does not run Brian2.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import time

import brian2 as b2
import numpy as np
import va2005_core
from va2005_core import audit_pathway, pathway_edges, run_network


PROTOCOL_VERSION = 1
STDP_MODEL = '''
w : 1
dapre/dt = -apre/tau_plus : 1 (event-driven)
dapost/dt = -apost/tau_minus : 1 (event-driven)
plastic : 1 (shared)
'''
STDP_PRE = '''
ge_post += w
apre += plastic * delta_plus
w = clip(w + plastic * apost, 0, w_max)
'''
STDP_POST = '''
apost -= plastic * delta_minus
w = clip(w + plastic * apre, 0, w_max)
'''


@dataclass(frozen=True)
class LearningConfig:
    tau_plus_ms: float = 20.
    tau_minus_ms: float = 20.
    eta: float = .003
    depression_ratio: float = 1.05
    w_max_factor: float = 13.
    n_sequences: int = 12
    period_ms: float = 250.
    layer_gap_ms: float = 10.
    packet_offsets_ms: tuple = (0., 5., 10.)
    teacher_weight: float = 32.
    jitter_ms: float = 1.
    sequence_start_ms: float = 20.
    washout_ms: float = 1000.
    teacher_seed: int = 4201

    def __post_init__(self):
        numeric = [self.tau_plus_ms, self.tau_minus_ms, self.eta, self.depression_ratio,
                   self.w_max_factor, self.n_sequences, self.period_ms, self.layer_gap_ms,
                   self.teacher_weight, self.jitter_ms, self.sequence_start_ms, self.washout_ms]
        if not np.all(np.isfinite(numeric)):
            raise ValueError('Learning parameters must be finite.')
        if self.tau_plus_ms <= 0 or self.tau_minus_ms <= 0:
            raise ValueError('STDP time constants must be positive.')
        if self.eta < 0 or self.depression_ratio < 0 or self.w_max_factor < 1:
            raise ValueError('Use eta >= 0, depression_ratio >= 0, w_max_factor >= 1.')
        if int(self.n_sequences) != self.n_sequences or self.n_sequences < 1:
            raise ValueError('n_sequences must be a positive integer.')
        if self.period_ms <= 0 or self.layer_gap_ms <= 0 or self.washout_ms <= 0:
            raise ValueError('Sequence period, layer gap and washout must be positive.')
        offsets = np.asarray(self.packet_offsets_ms, dtype=float)
        if offsets.ndim != 1 or len(offsets) == 0 or np.any(~np.isfinite(offsets)) or np.any(offsets < 0):
            raise ValueError('packet_offsets_ms must be a nonempty nonnegative sequence.')
        if np.any(np.diff(offsets) <= 0) or self.teacher_weight < 0 or self.jitter_ms < 0:
            raise ValueError('Packet offsets must increase; teacher weight and jitter cannot be negative.')
        if self.sequence_start_ms < self.jitter_ms:
            raise ValueError('sequence_start_ms must be at least jitter_ms.')


def _digest_arrays(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _provenance(kind, cfg, graph, layers, settings):
    protocol = {
        'protocol_version': PROTOCOL_VERSION, 'kind': kind,
        'config': asdict(cfg), 'settings': settings,
        'graph_sha256': _digest_arrays(graph.src, graph.dst),
        'graph_edges': len(graph.src), 'layers': [np.asarray(x).tolist() for x in layers],
        'core_sha256': hashlib.sha256(Path(va2005_core.__file__).read_bytes()).hexdigest(),
        'engine_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'brian2_version': b2.__version__, 'numpy_version': np.__version__,
    }
    protocol['signature'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return protocol


def save_result(result, path):
    """Store nested plain-array results in NPZ without Python pickles."""
    arrays = {}
    array_ids = {}
    def pack(value):
        if isinstance(value, np.ndarray):
            if id(value) in array_ids:
                return {'__array__': array_ids[id(value)]}
            key = f'array_{len(arrays)}'; arrays[key] = value
            array_ids[id(value)] = key
            return {'__array__': key}
        if isinstance(value, np.generic):
            return pack(value.item())
        if isinstance(value, dict):
            return {k: pack(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [pack(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return {'__float__': str(value)}
        return value
    tree = pack(result)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp.npz')
    np.savez_compressed(temporary, **arrays, tree_json=json.dumps(tree, allow_nan=False))
    temporary.replace(path)


def load_result(path, expected_signature=None):
    """Load a result and optionally reject a different simulation protocol."""
    with np.load(path, allow_pickle=False) as archive:
        def unpack(value):
            if isinstance(value, dict):
                if set(value) == {'__array__'}:
                    return archive[value['__array__']].copy()
                if set(value) == {'__float__'}:
                    return float(value['__float__'])
                return {k: unpack(v) for k, v in value.items()}
            if isinstance(value, list):
                return [unpack(v) for v in value]
            return value
        result = unpack(json.loads(str(archive['tree_json'])))
    if expected_signature is not None and result['provenance']['signature'] != expected_signature:
        raise ValueError('Saved results use different parameters, inputs or source code; choose a fresh cache file.')
    return result


def initial_weights(cfg, graph):
    """Conductance jump for every existing edge in the original graph order."""
    return np.where(graph.src < graph.ne, cfg.we, cfg.wi).astype(float)


def manual_weights(cfg, graph, layers, factor=12.):
    """Positive control: pathway weights are (1 + factor) times their baseline."""
    if factor < 0:
        raise ValueError('Manual enhancement factor cannot be negative.')
    weights = initial_weights(cfg, graph)
    weights[pathway_edges(graph, layers)] *= 1 + factor
    return weights


def weights_to_multipliers(cfg, graph, weights):
    weights = np.asarray(weights, dtype=float)
    reference = initial_weights(cfg, graph)
    if weights.shape != reference.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Weights must be finite, nonnegative and follow the full graph edge order.')
    if np.any(reference <= 0):
        raise ValueError('The frozen-weight wrapper requires positive baseline E and I increments.')
    return weights / reference


def make_teacher_schedule(cfg, layers, learning=LearningConfig(), mode='ordered'):
    """One external source per pathway cell, with matched packet counts and jitter.

    Shuffling changes the assignment of layers to sequence slots. The random
    jitter for a given trial/layer/cell/packet is identical in all conditions.
    Returned times exclude warm-up; these are excitatory conductance arrivals,
    not forced somatic spikes. Static controls receive the ordered schedule.
    """
    if mode not in {'ordered', 'shuffled', 'static'}:
        raise ValueError('mode must be ordered, shuffled or static.')
    if len(layers) != 6:
        raise ValueError('This protocol requires six pathway groups.')
    for label, value in [('period_ms', learning.period_ms),
                         ('sequence_start_ms', learning.sequence_start_ms),
                         ('washout_ms', learning.washout_ms), ('warmup_ms', cfg.warmup_ms)]:
        if not np.isclose(value/cfg.dt_ms, round(value/cfg.dt_ms), rtol=0, atol=1e-8):
            raise ValueError(f'{label} must be a whole number of integration steps.')
    if learning.period_ms <= 5*learning.layer_gap_ms + max(learning.packet_offsets_ms) + 2*learning.jitter_ms:
        raise ValueError('Sequence packets must finish before the next repetition.')
    targets = np.concatenate(layers).astype(np.int32)
    if len(np.unique(targets)) != len(targets):
        raise ValueError('Pathway groups cannot overlap.')
    source_layer = np.repeat(np.arange(len(layers)), [len(x) for x in layers]).astype(np.int32)
    rng = np.random.default_rng(learning.teacher_seed)
    order_rng = np.random.default_rng(learning.teacher_seed + 1)
    orders = np.tile(np.arange(6), (learning.n_sequences, 1))
    if mode == 'shuffled':
        orders = np.vstack([order_rng.permutation(6) for _ in range(learning.n_sequences)])
    ids, times = [], []
    for trial in range(learning.n_sequences):
        positions = np.argsort(orders[trial])
        for source, layer in enumerate(source_layer):
            jitter = rng.uniform(-learning.jitter_ms, learning.jitter_ms, len(learning.packet_offsets_ms))
            events = (learning.sequence_start_ms + trial*learning.period_ms
                      + positions[layer]*learning.layer_gap_ms
                      + np.asarray(learning.packet_offsets_ms) + jitter)
            events = np.rint(events/cfg.dt_ms)*cfg.dt_ms
            if len(np.unique(events)) != len(events):
                raise ValueError('A source has two packet events in one time step; increase packet spacing.')
            ids.extend([source]*len(events)); times.extend(events)
    ids = np.asarray(ids, dtype=np.int32); times = np.asarray(times, dtype=float)
    order = np.lexsort((ids, times)); ids, times = ids[order], times[order]
    duration = learning.sequence_start_ms + learning.n_sequences*learning.period_ms
    return {'source_i': ids, 'times_ms': times, 'targets': targets,
            'source_layer': source_layer, 'orders': orders,
            'training_end_ms': float(duration),
            'sha256': _digest_arrays(ids, times, targets, source_layer, orders)}


def _stdp_namespace(learning, initial_weight):
    maximum = initial_weight*learning.w_max_factor
    return {'tau_plus': learning.tau_plus_ms*b2.ms,
            'tau_minus': learning.tau_minus_ms*b2.ms,
            'delta_plus': learning.eta*maximum,
            'delta_minus': (learning.eta*maximum*learning.depression_ratio
                            *learning.tau_plus_ms/learning.tau_minus_ms),
            'w_max': maximum}


def isolated_pair_change(delta_t_ms, learning=LearningConfig(), initial_weight=.5,
                         dt_ms=.1, plastic=True):
    """Run the actual event code on one isolated pair (post minus pre timing).

    Simultaneous events use explicit pre-before-post pathway ordering. The
    return value is the final weight minus its initial weight.
    """
    b2.start_scope(); b2.prefs.codegen.target = 'numpy'; b2.defaultclock.dt = dt_ms*b2.ms
    pre_time = 30. + max(0., -float(delta_t_ms))
    post_time = pre_time + float(delta_t_ms)
    pre = b2.SpikeGeneratorGroup(1, [0], [pre_time]*b2.ms)
    # A target with a prescribed spike event and a ge variable uses the same
    # transmission/update code as the recurrent model without membrane dynamics.
    post = b2.NeuronGroup(1, 'ge : 1', threshold='t >= target_time and t < target_time + dt',
                         reset='', namespace={'target_time': post_time*b2.ms})
    syn = b2.Synapses(pre, post, STDP_MODEL, on_pre=STDP_PRE, on_post=STDP_POST,
                      namespace=_stdp_namespace(learning, initial_weight))
    syn.connect(); syn.w = initial_weight; syn.plastic = float(plastic)
    syn.pre.order = -1; syn.post.order = 1
    b2.Network(pre, post, syn).run((max(pre_time,post_time)+10.)*b2.ms, namespace={})
    return float(syn.w[0] - initial_weight)


def _recording_slice(result, start, stop):
    spikes = (result['spike_t_ms'] >= start-1e-8) & (result['spike_t_ms'] < stop-1e-8)
    state = (result['t_state_ms'] >= start-1e-8) & (result['t_state_ms'] < stop-1e-8)
    inputs = (result['input_spike_t_ms'] >= start-1e-8) & (result['input_spike_t_ms'] < stop-1e-8)
    sliced = {k: result[k] for k in ('n','layers','config','model','record_ids','input_pop','input_sizes')}
    sliced.update(duration_ms=float(stop-start),
                  spike_i=result['spike_i'][spikes], spike_t_ms=result['spike_t_ms'][spikes]-start,
                  t_state_ms=result['t_state_ms'][state]-start,
                  v_mV=result['v_mV'][:,state], ge=result['ge'][:,state], gi=result['gi'][:,state],
                  input_spike_i=result['input_spike_i'][inputs],
                  input_spike_t_ms=result['input_spike_t_ms'][inputs]-start)
    return sliced


def train_pathway(cfg, graph, layers, learning=LearningConfig(), mode='ordered',
                  cache_path=None, record_ids=None):
    """Train existing E->E edges, then freeze weights during a teacher-free washout.

    Every condition starts from the same connectivity and core initial state.
    There is no continuing external background drive. Only the declared teacher
    supplies extra conductance during training. Synaptic bounds are not assumed
    to guarantee a stable network; numerical/state diagnostics remain explicit.
    """
    if cfg.model != 'COBA' or cfg.we <= 0 or cfg.wi <= 0:
        raise ValueError('Use a COBA configuration with positive E and I weights.')
    if graph.n != cfg.n or graph.ne != int(round(.8*cfg.n)):
        raise ValueError('Graph and Config differ in neuron count or E/I composition.')
    audit = audit_pathway(graph, layers)
    schedule = make_teacher_schedule(cfg, layers, learning, mode)
    provenance = _provenance('pathway_training', cfg, graph, layers,
                            {'learning': asdict(learning), 'mode': mode,
                             'teacher_sha256': schedule['sha256'],
                             'record_ids': None if record_ids is None else np.asarray(record_ids).tolist()})
    if cache_path is not None and Path(cache_path).is_file():
        return load_result(cache_path, expected_signature=provenance['signature'])
    started = time.perf_counter()
    b2.start_scope(); b2.prefs.codegen.target = cfg.backend; b2.defaultclock.dt = cfg.dt_ms*b2.ms
    b2.seed(cfg.seed); rng = np.random.default_rng(cfg.seed+17)
    ns = {'tau_m':20*b2.ms, 'tau_e':5*b2.ms, 'tau_i':10*b2.ms,
          'v_rest':-60*b2.mV, 'e_ex':0*b2.mV, 'e_in':-80*b2.mV,
          'startup_end':cfg.startup_ms*b2.ms, 'startup_amp':cfg.startup_mV*b2.mV,
          'bias':cfg.bias_mV*b2.mV}
    neurons = b2.NeuronGroup(cfg.n, '''
    dv/dt = (v_rest-v + ge*(e_ex-v) + gi*(e_in-v) + bias + startup_amp*int(t<startup_end))/tau_m : volt (unless refractory)
    dge/dt = -ge/tau_e : 1
    dgi/dt = -gi/tau_i : 1
    ''', threshold='v > -50*mV', reset='v = v_rest', refractory=5*b2.ms,
                            method='euler', namespace=ns)
    neurons.v = rng.uniform(-60,-50,cfg.n)*b2.mV
    neurons.ge = np.maximum(0,rng.normal(4.,1.5,cfg.n))
    neurons.gi = np.maximum(0,rng.normal(20.,12.,cfg.n))
    ee = (graph.src < graph.ne) & (graph.dst < graph.ne)
    ee_ids = np.flatnonzero(ee)
    weights0 = initial_weights(cfg,graph)
    plastic = b2.Synapses(neurons,neurons,STDP_MODEL,on_pre=STDP_PRE,on_post=STDP_POST,
                         namespace=_stdp_namespace(learning,cfg.we))
    plastic.connect(i=graph.src[ee],j=graph.dst[ee]); plastic.w=cfg.we; plastic.plastic=0
    plastic.pre.order=-1; plastic.post.order=1
    static = b2.Synapses(neurons,neurons,'we_syn : 1\nwi_syn : 1',
                        on_pre='ge_post += we_syn\ngi_post += wi_syn')
    static.connect(i=graph.src[~ee],j=graph.dst[~ee])
    static.we_syn=np.where(graph.src[~ee] < graph.ne,cfg.we,0.)
    static.wi_syn=np.where(graph.src[~ee] >= graph.ne,cfg.wi,0.)
    teacher = b2.SpikeGeneratorGroup(len(schedule['targets']), schedule['source_i'],
                                   (cfg.warmup_ms+schedule['times_ms'])*b2.ms)
    teacher_syn = b2.Synapses(teacher,neurons,on_pre='ge_post += teacher_weight',
                             namespace={'teacher_weight':learning.teacher_weight})
    teacher_syn.connect(i=np.arange(len(schedule['targets'])),j=schedule['targets'])
    network=b2.Network(neurons,plastic,static,teacher,teacher_syn)
    network.run(cfg.warmup_ms*b2.ms,namespace={})
    # No spikes, teacher or initial traces from the warm-up enter learning.
    plastic.apre=0; plastic.apost=0
    spikes=b2.SpikeMonitor(neurons)
    if record_ids is None:
        record_ids=np.unique(np.r_[np.linspace(0,cfg.n-1,min(48,cfg.n),dtype=int),
                                  [x[0] for x in layers]])
    record_ids=np.asarray(record_ids,dtype=int)
    state=b2.StateMonitor(neurons,('v','ge','gi'),record=record_ids,dt=cfg.state_dt_ms*b2.ms)
    network.add(spikes,state)
    forward_full=pathway_edges(graph,layers)
    forward=forward_full[ee]
    labels=np.full(cfg.n,-100,dtype=int)
    for k,ids in enumerate(layers): labels[np.asarray(ids,dtype=int)]=k
    transition_masks=[(labels[graph.src[ee]]==k)&(labels[graph.dst[ee]]==k+1) for k in range(5)]
    sample_local=np.unique(np.r_[np.flatnonzero(forward)[:12],
                                 np.flatnonzero(~forward)[:12]])
    history={name:[] for name in ('time_ms','mean_ee','mean_forward','mean_nonpath',
                                 'mean_by_transition','lower_fraction','upper_fraction','sample_weights')}
    maximum=cfg.we*learning.w_max_factor
    def checkpoint(t):
        w=np.asarray(plastic.w[:])
        history['time_ms'].append(float(t))
        history['mean_ee'].append(float(w.mean()))
        history['mean_forward'].append(float(w[forward].mean()))
        history['mean_nonpath'].append(float(w[~forward].mean()) if np.any(~forward) else np.nan)
        history['mean_by_transition'].append([float(w[m].mean()) for m in transition_masks])
        history['lower_fraction'].append(float(np.mean(w<=1e-12)))
        history['upper_fraction'].append(float(np.mean(w>=maximum-1e-12)))
        history['sample_weights'].append(w[sample_local].copy())
    checkpoint(0.)
    plastic.plastic=0. if mode=='static' else 1.
    for trial in range(learning.n_sequences):
        step=learning.period_ms+(learning.sequence_start_ms if trial==0 else 0.)
        network.run(step*b2.ms,namespace={})
        checkpoint(learning.sequence_start_ms+(trial+1)*learning.period_ms)
        if (trial+1)%4 == 0 or trial+1 == learning.n_sequences:
            print(f'{mode}: {trial+1}/{learning.n_sequences} training sequences; '
                  f'mean forward weight {history["mean_forward"][-1]:.4f} g_L', flush=True)
    trained_ee=np.asarray(plastic.w[:]).copy()
    plastic.plastic=0.
    network.run(learning.washout_ms*b2.ms,namespace={})
    frozen_ee=np.asarray(plastic.w[:]).copy()
    freeze_verified=bool(np.array_equal(trained_ee,frozen_ee))
    if not freeze_verified:
        raise AssertionError('Weights changed after plasticity was disabled.')
    weights=weights0.copy(); weights[ee]=frozen_ee
    if not np.array_equal(weights[~ee],weights0[~ee]):
        raise AssertionError('A non-E->E edge changed.')
    history={k:np.asarray(v) for k,v in history.items()}
    history['sample_edge_indices']=ee_ids[sample_local]
    duration=schedule['training_end_ms']+learning.washout_ms
    result={'spike_i':np.asarray(spikes.i,dtype=np.int32).copy(),
            'spike_t_ms':np.asarray(spikes.t/b2.ms).copy()-cfg.warmup_ms,
            'duration_ms':float(duration),'n':cfg.n,'layers':[np.asarray(x) for x in layers],
            'config':asdict(cfg),'model':'COBA',
            't_state_ms':np.asarray(state.t/b2.ms).copy()-cfg.warmup_ms,
            'record_ids':record_ids,'v_mV':np.asarray(state.v/b2.mV).copy(),
            'ge':np.asarray(state.ge).copy(),'gi':np.asarray(state.gi).copy(),
            'input_pop':schedule['source_layer'],'input_sizes':np.asarray([len(x) for x in layers]),
            'input_spike_i':schedule['source_i'],'input_spike_t_ms':schedule['times_ms'],
            'weights_initial':weights0,'weights_final':weights,'weights':weights,
            'edge_multipliers':weights_to_multipliers(cfg,graph,weights),'ee_edge_indices':ee_ids,
            'teacher_spike_i':schedule['source_i'],'teacher_spike_t_ms':schedule['times_ms'],
            'teacher_targets':schedule['targets'],'teacher_layer':schedule['source_layer'],
            'teacher_orders':schedule['orders'],'training_end_ms':schedule['training_end_ms'],
            'learning_config':asdict(learning),'mode':mode,'weight_history':history,
            'freeze_verified':freeze_verified,'non_ee_unchanged':True,
            'pathway_audit':audit,'provenance':provenance,'wall_seconds':time.perf_counter()-started}
    finite=all(np.all(np.isfinite(result[k])) for k in ('v_mV','ge','gi','weights_final'))
    result['numerically_valid']=bool(finite and np.min(result['v_mV']) >= -80.-1e-6
                                   and np.max(result['v_mV']) <= 0.+1e-6)
    result['training']=_recording_slice(result,0.,schedule['training_end_ms'])
    result['washout']=_recording_slice(result,schedule['training_end_ms'],duration)
    if cache_path is not None: save_result(result,cache_path)
    return result


def evaluate_frozen(cfg,graph,layers,weights,input_rates=None,duration_ms=2000.,
                    input_weight=32.,cache_path=None,record_ids=None):
    """Test fixed weights from the same core initial state with input only to L1.

    This independent trial washes out training-state differences: only the
    learned weights transfer. No teacher sources or plastic synapses are created.
    """
    multipliers=weights_to_multipliers(cfg,graph,weights)
    settings={'duration_ms':float(duration_ms),'input_weight':float(input_weight),
              'weights_sha256':_digest_arrays(weights),
              'input_sha256':None if input_rates is None else _digest_arrays(input_rates),
              'record_ids':None if record_ids is None else np.asarray(record_ids).tolist()}
    provenance=_provenance('frozen_evaluation',cfg,graph,layers,settings)
    if cache_path is not None and Path(cache_path).is_file():
        return load_result(cache_path,expected_signature=provenance['signature'])
    result=run_network(cfg,graph=graph,layers=layers,duration_ms=duration_ms,
                       input_rates=input_rates,input_targets=None if input_rates is None else [layers[0]],
                       input_weight=input_weight,factor=0.,edge_multipliers=multipliers,
                       record_ids=record_ids,record_all_v=True)
    result['provenance']=provenance
    result['plasticity_enabled']=False
    result['teacher_enabled']=False
    result['weights_sha256']=settings['weights_sha256']
    if cache_path is not None: save_result(result,cache_path)
    return result
