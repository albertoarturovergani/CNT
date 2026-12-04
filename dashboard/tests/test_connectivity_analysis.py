"""Known sparse graphs verify retained topology, averaging and route meaning."""

import numpy as np
import pytest

from cnt_dashboard.connectivity_analysis import adjacency_blocks, candidate_path, connectivity_summary


def _edges():
    # Two competing 0→3 routes; final weights favor the route via neuron 2.
    return np.array([[0, 1, .004, .001, .2], [1, 3, .004, .001, .2],
                     [0, 2, .002, .008, .2], [2, 3, .002, .008, .2],
                     [3, 0, .001, 0., .2]])


def test_zero_weight_does_not_count_as_pruning_and_inactive_edges_do():
    edges = _edges()
    summary = connectivity_summary(edges, 4, [True, False, True, True, True])
    assert summary["initial_edge_count"] == 5
    assert summary["final_edge_count"] == 4
    assert summary["pruned_edge_count"] == 1
    assert summary["retained_zero_weight_count"] == 1
    np.testing.assert_array_equal(summary["final_out_degree"], [2, 0, 1, 1])
    np.testing.assert_allclose(summary["final_in_strength_uS"], [0., .001, .008, .008])
    assert summary["final_density"] == 4/12


def test_candidate_route_changes_with_weights_and_excludes_pruned_or_zero_edges():
    edges = _edges()
    before = candidate_path(edges, 4, 0, 3, initial=True)
    after = candidate_path(edges, 4, 0, 3)
    assert before["nodes"] == [0, 1, 3]
    assert before["edge_indices"] == [0, 1]
    assert before["cost_inverse_nS"] == .5
    assert after["nodes"] == [0, 2, 3]
    assert after["cost_inverse_nS"] == .25
    assert after["total_delay_ms"] == .4
    assert candidate_path(edges, 4, 3, 0) is None
    assert candidate_path(edges, 4, 0, 3, [True, True, False, True, True])["nodes"] == [0, 1, 3]
    assert candidate_path(edges, 4, 0, 3, [True, False, False, True, True]) is None
    assert candidate_path(edges, 4, 2, 2)["nodes"] == [2]
    retained = np.ones(len(edges), dtype=bool)
    candidate_path(edges, 4, 0, 3, retained)
    np.testing.assert_array_equal(retained, np.ones(len(edges), dtype=bool))


def test_exact_and_binned_adjacency_preserve_total_conductance_and_ignore_autapses():
    edges = _edges()
    active = np.array([True, False, True, True, True])
    exact = adjacency_blocks(edges, 4, active)
    assert not exact["binned"]
    assert exact["initial"][0, 1] == .004
    assert exact["final"][1, 3] == 0.
    assert np.trace(exact["possible_pairs"]) == 0
    binned = adjacency_blocks(edges, 4, active, max_bins=2)
    assert binned["binned"]
    assert binned["labels"] == ["0–1", "2–3"]
    assert np.sum(binned["initial"]*binned["possible_pairs"]) == pytest.approx(edges[:, 2].sum())
    assert np.sum(binned["final"]*binned["possible_pairs"]) == pytest.approx(edges[active, 3].sum())
    large = adjacency_blocks(np.empty((0, 5)), 3200)
    assert large["initial"].shape == (160, 160)


def test_empty_graph_and_invalid_indices():
    edges = np.empty((0, 5))
    assert connectivity_summary(edges, 4)["final_density"] == 0.
    assert candidate_path(edges, 4, 0, 3) is None
    with pytest.raises(ValueError, match="Source and target"):
        candidate_path(edges, 4, -1, 3)
    with pytest.raises(ValueError, match="active mask"):
        connectivity_summary(_edges(), 4, [True])
    with pytest.raises(ValueError, match="without autapses"):
        connectivity_summary(np.array([[0, 0, .001, .001, .2]]), 4)
