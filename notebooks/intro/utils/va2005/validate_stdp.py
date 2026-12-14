"""Independent numerical/protocol checks for the STDP pathway extension.

Only small synthetic examples are simulated. No scientific result is inferred
from these runtime and bookkeeping tests.
"""
from __future__ import annotations

from dataclasses import replace
import argparse
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from va2005_core import Config, Graph, audit_pathway
from va2005_stdp_analysis import current_balance, sampled_synchrony, fixed_lag_metrics
import va2005_stdp_analysis as analysis
from va2005_stdp import (LearningConfig, make_teacher_schedule, isolated_pair_change,
                        train_pathway, evaluate_frozen, load_result)


def tiny_pathway():
    """Six valid existing three-cell layers, with static E→I/I→E edges."""
    cfg=Config(n=40,p=.1,we=.5,wi=6.,warmup_ms=50.,startup_ms=50.,seed=82)
    layers=[np.arange(3*k,3*k+3,dtype=np.int32) for k in range(6)]
    edges=set()
    for left,right in zip(layers[:-1],layers[1:]):
        edges.update((int(a),int(b)) for a in left for b in right)
        edges.update((int(b),int(a)) for a in left for b in right)
    edges.update((a,35) for a in range(32))
    edges.update((35,a) for a in range(32))
    edges.add((35,36)); edges.add((36,35))
    src,dst=np.asarray(sorted(edges),dtype=np.int32).T
    csr=sparse.csr_matrix((np.ones(len(src)),(src,dst)),shape=(cfg.n,cfg.n))
    graph=Graph(src,dst,cfg.n,32,csr)
    audit_pathway(graph,layers)
    return cfg,graph,layers


class ProtocolTests(unittest.TestCase):
    def test_selected_path_has_no_added_edges_or_shortcuts(self):
        _,graph,layers=tiny_pathway()
        before_src=graph.src.copy(); before_dst=graph.dst.copy()
        report=audit_pathway(graph,layers)
        self.assertEqual(len(report),6)
        self.assertTrue(all(row['min_inputs']==3 for row in report[1:]))
        self.assertTrue(all(row['short_circuit_edges']==0 for row in report))
        np.testing.assert_array_equal(before_src,graph.src)
        np.testing.assert_array_equal(before_dst,graph.dst)

    def test_teacher_counts_jitter_and_static_schedule_are_matched(self):
        cfg,_,layers=tiny_pathway()
        learning=LearningConfig(n_sequences=2,period_ms=120.,washout_ms=30.)
        ordered=make_teacher_schedule(cfg,layers,learning,'ordered')
        shuffled=make_teacher_schedule(cfg,layers,learning,'shuffled')
        static=make_teacher_schedule(cfg,layers,learning,'static')
        np.testing.assert_array_equal(ordered['times_ms'],static['times_ms'])
        np.testing.assert_array_equal(ordered['source_i'],static['source_i'])
        expected=len(np.concatenate(layers))*learning.n_sequences*len(learning.packet_offsets_ms)
        self.assertEqual(len(ordered['times_ms']),expected)
        self.assertEqual(len(shuffled['times_ms']),expected)
        for schedule in [ordered,shuffled]:
            np.testing.assert_array_equal(schedule['targets'],np.concatenate(layers))
            self.assertTrue(np.all(schedule['times_ms']>=0))
            self.assertTrue(np.all(schedule['times_ms']<schedule['training_end_ms']))
            np.testing.assert_array_equal(np.sort(schedule['orders'],axis=1),np.tile(np.arange(6),(2,1)))
        np.testing.assert_array_equal(np.bincount(ordered['source_i']),np.bincount(shuffled['source_i']))
        for sequence in range(learning.n_sequences):
            base=learning.sequence_start_ms+sequence*learning.period_ms
            for source,layer in enumerate(ordered['source_layer']):
                residuals=[]
                for schedule in [ordered,shuffled]:
                    slot=int(np.flatnonzero(schedule['orders'][sequence]==layer)[0])
                    select=(schedule['source_i']==source)&(schedule['times_ms']>=base-learning.jitter_ms-.01)
                    select &= schedule['times_ms']<base+learning.period_ms-learning.jitter_ms-.01
                    times=np.sort(schedule['times_ms'][select])
                    self.assertEqual(len(times),len(learning.packet_offsets_ms))
                    residuals.append(times-base-slot*learning.layer_gap_ms)
                np.testing.assert_allclose(*residuals,atol=1e-10)


class BrianPlasticityTests(unittest.TestCase):
    def test_isolated_pair_matches_exponential_learning_window_and_freeze(self):
        learning=LearningConfig()
        maximum=.5*learning.w_max_factor
        causal=isolated_pair_change(10.,learning)
        anticausal=isolated_pair_change(-10.,learning)
        self.assertAlmostEqual(causal,learning.eta*maximum*np.exp(-10./learning.tau_plus_ms),places=9)
        self.assertAlmostEqual(anticausal,-learning.eta*maximum*learning.depression_ratio
                               *learning.tau_plus_ms/learning.tau_minus_ms*np.exp(-10./learning.tau_minus_ms),places=9)
        self.assertEqual(isolated_pair_change(10.,learning,plastic=False),0.)
        self.assertEqual(isolated_pair_change(-10.,learning,plastic=False),0.)
        self.assertAlmostEqual(isolated_pair_change(0.,learning),learning.eta*maximum,places=9)

    def test_training_freeze_nonplastic_edges_and_cache_provenance(self):
        cfg,graph,layers=tiny_pathway()
        learning=LearningConfig(n_sequences=2,period_ms=120.,washout_ms=30.)
        before_src=graph.src.copy(); before_dst=graph.dst.copy()
        with tempfile.TemporaryDirectory(prefix='cnt_stdp_validation_') as folder:
            cached=Path(folder)/'training.npz'
            ordered=train_pathway(cfg,graph,layers,learning,'ordered',cache_path=cached)
            ee=(graph.src<graph.ne)&(graph.dst<graph.ne)
            np.testing.assert_array_equal(ordered['weights_final'][~ee],ordered['weights_initial'][~ee])
            np.testing.assert_array_equal(ordered['edge_multipliers'][~ee],np.ones(np.count_nonzero(~ee)))
            self.assertTrue(np.any(ordered['weights_final'][ee]!=ordered['weights_initial'][ee]))
            self.assertTrue(ordered['freeze_verified'])
            self.assertTrue(ordered['non_ee_unchanged'])
            self.assertEqual(len(ordered['washout']['input_spike_t_ms']),0)
            self.assertTrue(np.all(ordered['weights_final'][ee]>=0))
            self.assertTrue(np.all(ordered['weights_final'][ee]<=cfg.we*learning.w_max_factor))
            restored=load_result(cached,expected_signature=ordered['provenance']['signature'])
            np.testing.assert_array_equal(restored['weights_final'],ordered['weights_final'])
            with self.assertRaises(ValueError):
                train_pathway(cfg,graph,layers,replace(learning,eta=learning.eta*2),'ordered',cache_path=cached)
            with self.assertRaises(ValueError):
                train_pathway(cfg,graph,layers,learning,'ordered',cache_path=cached,record_ids=[0,1])
            static=train_pathway(cfg,graph,layers,learning,'static')
            np.testing.assert_array_equal(static['weights_final'],static['weights_initial'])
            np.testing.assert_array_equal(static['teacher_spike_i'],ordered['teacher_spike_i'])
            np.testing.assert_array_equal(static['teacher_spike_t_ms'],ordered['teacher_spike_t_ms'])
            frozen=evaluate_frozen(cfg,graph,layers,ordered['weights_final'],
                                   input_rates=np.full(80,100.),duration_ms=80.)
            self.assertFalse(frozen['plasticity_enabled'])
            self.assertFalse(frozen['teacher_enabled'])
            np.testing.assert_array_equal(frozen['input_sizes'],[len(layers[0])])
            np.testing.assert_array_equal(frozen['input_pop'],np.zeros(len(layers[0]),dtype=int))
            self.assertTrue(len(frozen['input_spike_i'])>0)
        np.testing.assert_array_equal(graph.src,before_src)
        np.testing.assert_array_equal(graph.dst,before_dst)


class AnalysisTests(unittest.TestCase):
    def test_balance_is_computed_per_cell_not_after_population_cancellation(self):
        result={'record_ids':np.array([0,1]),'v_mV':np.full((2,4),-60.),
                'ge':np.array([[1.]*4,[0.]*4]),'gi':np.array([[0.]*4,[3.]*4])}
        summary=current_balance(result)
        self.assertAlmostEqual(summary['mean_net_synaptic_current_pA'],0.)
        self.assertAlmostEqual(summary['mean_cancellation_ratio'],1.)
        np.testing.assert_array_equal(summary['per_neuron_ratio'],[1.,1.])
        exact={'record_ids':np.array([7]),'v_mV':np.full((1,4),-70.),
               'ge':np.ones((1,4)),'gi':np.full((1,4),7.)}
        balanced=current_balance(exact)
        self.assertAlmostEqual(balanced['mean_exc_current_pA'],700.)
        self.assertAlmostEqual(balanced['mean_inh_current_pA'],-700.)
        self.assertAlmostEqual(balanced['mean_leak_current_pA'],100.)
        self.assertAlmostEqual(balanced['mean_cancellation_ratio'],0.)
        exact['ge'][:]=0; exact['gi'][:]=0
        self.assertTrue(np.isnan(current_balance(exact)['mean_cancellation_ratio']))

    def test_sampled_synchrony_excludes_constant_cells(self):
        result={'n':3,'duration_ms':40.,'spike_i':np.array([0,1,0,1]),
                'spike_t_ms':np.array([5.,5.,25.,25.])}
        summary=sampled_synchrony(result,bin_ms=10.)
        self.assertEqual(summary['sampled_neurons'],3)
        self.assertEqual(summary['variable_neurons'],2)
        self.assertEqual(summary['valid_pairs'],1)
        self.assertAlmostEqual(summary['mean_pairwise_correlation'],1.)
        result['spike_i']=np.array([],dtype=int); result['spike_t_ms']=np.array([])
        summary=sampled_synchrony(result,bin_ms=10.)
        self.assertEqual(summary['valid_pairs'],0)
        self.assertTrue(np.isnan(summary['mean_pairwise_correlation']))

    def test_fixed_lag_scores_preserve_gain_and_offset_errors(self):
        reference=np.random.default_rng(42).uniform(10.,100.,60)
        delayed=np.r_[np.zeros(5),reference[:-5]]
        metrics=fixed_lag_metrics(reference,delayed,lag_ms=25.,bin_ms=5.)
        self.assertEqual(metrics['overlap_bins'],55)
        self.assertAlmostEqual(metrics['correlation'],1.)
        self.assertAlmostEqual(metrics['gain'],1.)
        self.assertAlmostEqual(metrics['normalized_mse'],0.)
        scaled=fixed_lag_metrics(reference,2*delayed,lag_ms=25.,bin_ms=5.)
        self.assertAlmostEqual(scaled['correlation'],1.)
        self.assertAlmostEqual(scaled['gain'],2.)
        self.assertGreater(scaled['normalized_mse'],0.)
        silent=fixed_lag_metrics(reference,np.zeros_like(reference),lag_ms=25.,bin_ms=5.)
        self.assertTrue(np.isnan(silent['correlation']))
        self.assertAlmostEqual(silent['gain'],0.)
        self.assertGreater(silent['normalized_mse'],0.)

    def test_lag_is_selected_from_calibration_and_not_refit_to_test(self):
        layers=[np.array([i]) for i in range(6)]
        rng=np.random.default_rng(815)
        calibration_input=rng.uniform(10.,100.,200)
        test_input=rng.uniform(10.,100.,200)
        calibration_rates=np.tile(calibration_input,(6,1))
        test_rates=np.tile(test_input,(6,1))
        calibration_rates[-1]=np.r_[np.zeros(4),calibration_input[:-4]]
        test_rates[-1]=np.r_[np.zeros(12),test_input[:-12]]
        calibration={'name':'calibration','n':6,'spike_i':np.arange(6),'layers':layers,'duration_ms':1000.}
        test={'name':'test','n':6,'spike_i':np.arange(6),'layers':layers,'duration_ms':1000.}
        def series(result,*args,**kwargs):
            is_calibration=result['name']=='calibration'
            return {'input_rate_hz':calibration_input if is_calibration else test_input,
                    'layer_rate_hz':calibration_rates if is_calibration else test_rates,
                    'time_ms':np.arange(200)*5.}
        with patch.object(analysis,'propagation_series',side_effect=series):
            result=analysis.propagation_summary(test,layers,smooth_ms=0.,calibration_result=calibration)
        self.assertEqual(result['primary_L0_to_L6']['fixed_lag_ms'],20.)
        self.assertLess(result['primary_L0_to_L6']['correlation'],.7)
        self.assertEqual(result['layer_metrics'][-1]['exploratory_L0_delay_ms'],60.)
        self.assertAlmostEqual(result['layer_metrics'][-1]['exploratory_L0_best_correlation'],1.)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,help='Optional destination for a JSON validation report')
    args=parser.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    report={'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'passed':result.wasSuccessful(),'test_network_neurons':40,
            'scope':'Synthetic metric checks, actual Brian2 pair updates and short valid-pathway simulations; not evidence of full-scale learning success.',
            'checks':['causal and anti-causal exponential pair windows','zero-lag pre-before-post ordering',
                      'bitwise frozen weights','E→E-only plasticity','immutable graph and valid existing pathway',
                      'matched teacher counts and packet jitter','static-control identity','L1-only frozen input',
                      'parameter and recording-selection cache rejection','per-neuron current cancellation',
                      'undefined silent correlations','fixed-lag gain and raw error','independent calibration lag']}
    if args.report is not None:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    sys.exit(0 if result.wasSuccessful() else 1)
