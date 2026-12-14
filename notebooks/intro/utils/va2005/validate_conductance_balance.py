"""Independent checks of conductance fractions and the all-neuron recorder.

Only a tiny Brian network is simulated. These checks do not establish current
balance or persistent activity in the scientific 10,000-neuron experiment.
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import va2005_balance as balance
from va2005_core import Config, make_graph, run_network


class ConductanceFractionTests(unittest.TestCase):
    def test_per_cell_ratio_precedes_population_average(self):
        ge = np.array([[9.], [1.]])
        gi = np.array([[1.], [99.]])
        report = balance.compute_conductance_balance(
            ge, gi, np.array([0.]), np.array([11, 42]), sample_ids=(11, 42))
        np.testing.assert_allclose(report['sample_balance'][:, 0], [.9, .01])
        np.testing.assert_allclose(report['balance_mean'], [.455])
        np.testing.assert_allclose(report['balance_std'], [.445])
        self.assertNotAlmostEqual(float(report['balance_mean'][0]), 10 / 110)
        np.testing.assert_array_equal(report['balance_valid_count'], [2])

    def test_endpoints_and_absent_conductances(self):
        ge = np.array([[3., 0.], [0., 0.], [0., 0.]])
        gi = np.array([[0., 0.], [2., 0.], [0., 0.]])
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            report = balance.compute_conductance_balance(
                ge, gi, np.array([0., .5]), np.arange(3), sample_ids=(0, 1, 2))
        np.testing.assert_allclose(report['sample_balance'][:, 0], [1., 0., np.nan], equal_nan=True)
        self.assertTrue(np.all(np.isnan(report['sample_balance'][:, 1])))
        np.testing.assert_allclose(report['balance_mean'], [.5, np.nan], equal_nan=True)
        np.testing.assert_allclose(report['balance_std'], [.5, np.nan], equal_nan=True)
        np.testing.assert_array_equal(report['balance_valid_count'], [2, 0])
        np.testing.assert_array_equal(report['cell_balance_valid_count'], [1, 1, 0])
        np.testing.assert_allclose(report['cell_balance_mean'], [1., 0., np.nan], equal_nan=True)

    def test_positive_rescaling_and_conductance_units(self):
        ge = np.array([[1., 2., 4.], [8., 1., 3.]])
        gi = np.array([[2., 3., 1.], [1., 4., 7.]])
        scale = np.array([[.2, 7., 1e4], [11., 1e-4, 2.]])
        args = (np.array([0., .5, 1.]), np.array([4, 7]))
        original = balance.compute_conductance_balance(ge, gi, *args, sample_ids=(4, 7))
        rescaled = balance.compute_conductance_balance(ge * scale, gi * scale, *args,
                                                      sample_ids=(4, 7))
        for key in ('sample_balance', 'balance_mean', 'balance_std',
                    'cell_balance_mean', 'cell_balance_std'):
            np.testing.assert_allclose(original[key], rescaled[key], atol=1e-14)
        np.testing.assert_allclose(original['ge_mean_nS'], 10 * ge.mean(axis=0))
        np.testing.assert_allclose(original['gi_mean_nS'], 10 * gi.mean(axis=0))
        np.testing.assert_allclose(original['sample_ge_nS'], 10 * ge)
        np.testing.assert_allclose(original['sample_gi_nS'], 10 * gi)

    def test_invalid_conductances_are_rejected(self):
        for invalid in (-1., np.nan, np.inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                balance.compute_conductance_balance(
                    np.array([[invalid]]), np.array([[1.]]), np.array([0.]), np.array([0]))


class AllNeuronRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config(n=40, p=.15, seed=82, model='COBA', we=.5, wi=6.,
                         warmup_ms=50., startup_ms=50., state_dt_ms=.5,
                         bias_mV=11.)
        cls.graph = make_graph(cls.cfg)
        cls.sample_ids = (0, 7, 39)
        cls.background = run_network(cls.cfg, cls.graph, duration_ms=40.,
                                     record_ids=list(cls.sample_ids))
        cls.direct = run_network(cls.cfg, cls.graph, duration_ms=40.,
                                 record_ids=np.arange(cls.cfg.n))
        cls.temp = tempfile.TemporaryDirectory(prefix='cnt_conductance_validation_')
        cls.cache_dir = Path(cls.temp.name)
        cls.report = balance.measure_background_balance(
            cls.cfg, cls.graph, cls.background, cls.cache_dir, sample_ids=cls.sample_ids)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_real_brian_all_cell_coverage_and_time_resolved_statistics(self):
        ge, gi = self.direct['ge'], self.direct['gi']
        total = ge + gi
        expected = np.full_like(total, np.nan)
        np.divide(ge, total, out=expected, where=total > 0)
        report = self.report
        np.testing.assert_array_equal(report['record_ids'], np.arange(self.cfg.n))
        np.testing.assert_array_equal(report['time_ms'], self.direct['t_state_ms'])
        np.testing.assert_allclose(report['balance_mean'], np.nanmean(expected, axis=0), atol=1e-13)
        np.testing.assert_allclose(report['balance_std'], np.nanstd(expected, axis=0, ddof=0), atol=1e-13)
        np.testing.assert_array_equal(report['balance_valid_count'], np.isfinite(expected).sum(axis=0))
        np.testing.assert_allclose(report['cell_balance_mean'], np.nanmean(expected, axis=1), atol=1e-13)
        np.testing.assert_allclose(report['cell_balance_std'], np.nanstd(expected, axis=1), atol=1e-13)
        np.testing.assert_allclose(report['sample_balance'], expected[list(self.sample_ids)], atol=1e-13)
        np.testing.assert_allclose(report['ge_mean_nS'], ge.mean(axis=0) * 10, atol=1e-12)
        np.testing.assert_allclose(report['gi_mean_nS'], gi.mean(axis=0) * 10, atol=1e-12)
        np.testing.assert_array_equal(self.direct['spike_i'], self.background['spike_i'])
        np.testing.assert_array_equal(self.direct['spike_t_ms'], self.background['spike_t_ms'])

    def test_cache_reload_is_identical_without_a_new_simulation(self):
        with patch.object(balance, 'run_network', side_effect=AssertionError('Cache reran network')):
            loaded = balance.measure_background_balance(
                self.cfg, self.graph, self.background, self.cache_dir, sample_ids=self.sample_ids)
        for key, value in self.report.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(loaded[key], value)
        self.assertTrue(list(self.cache_dir.glob('*.npz')))
        self.assertTrue(list(self.cache_dir.glob('*.json')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
