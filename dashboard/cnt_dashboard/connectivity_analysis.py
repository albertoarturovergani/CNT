"""Sparse, descriptive E→E graph analyses for the plasticity teaching pages.

A weight-derived path is a graph descriptor. It is not evidence that a spike
sequence propagated along that path or that the network learned a task.
"""

import heapq

import numpy as np


def _graph(edges, n_cells, active=None):
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 2 or edges.shape[1] != 5:
        raise ValueError("Connections must have five columns: pre, post, initial weight, final weight, delay.")
    if not isinstance(n_cells, (int, np.integer)) or n_cells < 1:
        raise ValueError("The population size must be a positive integer.")
    if not np.isfinite(edges).all() or np.any(edges[:, 2:] < 0):
        raise ValueError("Connection values must be finite and weights/delays nonnegative.")
    indices = edges[:, :2]
    if np.any(indices != np.floor(indices)) or np.any(indices < 0) or np.any(indices >= n_cells):
        raise ValueError("Connection indices must identify neurons in this population.")
    if np.any(indices[:, 0] == indices[:, 1]):
        raise ValueError("These analyses assume a graph without autapses.")
    if active is None:
        active = np.ones(len(edges), dtype=bool)
    active = np.asarray(active, dtype=bool)
    if active.shape != (len(edges),):
        raise ValueError("The active mask must match the connection rows.")
    return edges, indices.astype(int), active


def connectivity_summary(edges, n_cells, final_active=None):
    """Structural degree and conductance strength, preserving zero-weight edges.

    A retained edge of weight zero contributes to degree, but not strength.
    Only the explicit active mask removes an edge from the structural graph.
    """
    edges, indices, active = _graph(edges, n_cells, final_active)
    result = {"cell_index": np.arange(n_cells)}
    for label, weight_column, mask in (("initial", 2, np.ones(len(edges), bool)),
                                       ("final", 3, active)):
        weights = edges[mask, weight_column]
        for direction, endpoint in (("out", 0), ("in", 1)):
            result[f"{label}_{direction}_degree"] = np.bincount(indices[mask, endpoint], minlength=n_cells)
            result[f"{label}_{direction}_strength_uS"] = np.bincount(
                indices[mask, endpoint], weights=weights, minlength=n_cells)
    possible = n_cells * (n_cells - 1)
    result.update(initial_edge_count=len(edges), final_edge_count=int(active.sum()),
                  pruned_edge_count=int((~active).sum()),
                  retained_zero_weight_count=int(np.sum(active & (edges[:, 3] == 0))),
                  initial_density=len(edges)/possible if possible else 0.,
                  final_density=float(active.sum())/possible if possible else 0.)
    return result


def adjacency_blocks(edges, n_cells, final_active=None, max_bins=160):
    """Bounded heatmaps of mean conductance per possible ordered neuron pair.

    Contiguous neuron IDs share bins when the population exceeds max_bins.
    The denominator includes absent edges and excludes autapses. No dense
    n_cells-by-n_cells adjacency is allocated for a large population.
    """
    edges, indices, active = _graph(edges, n_cells, final_active)
    if not isinstance(max_bins, int) or max_bins < 1:
        raise ValueError("max_bins must be a positive integer.")
    count = min(n_cells, max_bins)
    boundaries = np.arange(count + 1) * n_cells // count
    sizes = np.diff(boundaries)
    possible = sizes[:, None] * sizes[None, :]
    possible[np.diag_indices(count)] -= sizes
    bins = np.searchsorted(boundaries[1:], indices, side="right")
    matrices = {}
    for label, weight_column, mask in (("initial", 2, np.ones(len(edges), bool)), ("final", 3, active)):
        matrix = np.zeros((count, count), dtype=float)
        np.add.at(matrix, (bins[mask, 0], bins[mask, 1]), edges[mask, weight_column])
        matrices[label] = np.divide(matrix, possible, out=np.zeros_like(matrix), where=possible > 0)
    labels = [str(lo) if hi-lo == 1 else f"{lo}–{hi-1}" for lo, hi in zip(boundaries[:-1], boundaries[1:])]
    return {**matrices, "labels": labels, "boundaries": boundaries, "possible_pairs": possible,
            "binned": n_cells > count}


def candidate_path(edges, n_cells, source, target, final_active=None, *, initial=False):
    """Minimize sum(1 / conductance in nS) along positive, active directed edges.

    This cost favors fewer and/or stronger synapses. Delay is reported, not
    optimized. A missing directed route returns None. Equal-cost ties use
    neuron order, making the result deterministic for a fixed graph.
    """
    edges, indices, active = _graph(edges, n_cells, final_active)
    for cell in (source, target):
        if not isinstance(cell, (int, np.integer)) or not 0 <= cell < n_cells:
            raise ValueError("Source and target must be valid neuron indices.")
    column = 2 if initial else 3
    selected = np.ones(len(edges), bool) if initial else active.copy()
    selected &= edges[:, column] > 0
    neighbors = [[] for _ in range(n_cells)]
    for edge_index in np.flatnonzero(selected):
        pre, post = indices[edge_index]
        neighbors[pre].append((int(post), int(edge_index), 1./(1000.*edges[edge_index, column])))
    distances = np.full(n_cells, np.inf)
    distances[source] = 0.
    parent_cell = np.full(n_cells, -1, dtype=int)
    parent_edge = np.full(n_cells, -1, dtype=int)
    queue = [(0., int(source))]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances[node]:
            continue
        if node == target:
            break
        for following, edge_index, cost in neighbors[node]:
            new_distance = distance + cost
            if new_distance < distances[following]:
                distances[following] = new_distance
                parent_cell[following], parent_edge[following] = node, edge_index
                heapq.heappush(queue, (new_distance, following))
    if not np.isfinite(distances[target]):
        return None
    nodes, edge_ids = [int(target)], []
    while nodes[-1] != source:
        edge_ids.append(int(parent_edge[nodes[-1]]))
        nodes.append(int(parent_cell[nodes[-1]]))
    nodes.reverse(); edge_ids.reverse()
    weights = edges[edge_ids, column]
    return {"nodes": nodes, "edge_indices": edge_ids, "weights_uS": weights.tolist(),
            "cost_inverse_nS": float(distances[target]),
            "bottleneck_uS": float(weights.min()) if len(weights) else None,
            "total_delay_ms": float(edges[edge_ids, 4].sum())}
