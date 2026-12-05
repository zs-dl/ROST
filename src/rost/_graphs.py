"""Sparse full-view graphs, shared role panels, and feasible fixed-degree moves."""

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors


@dataclass
class LocalView:
    coordinates: np.ndarray
    neighbors: np.ndarray
    distances: np.ndarray
    weights: np.ndarray
    graph: sparse.csr_array
    symmetric: sparse.csr_array


@dataclass
class Panel:
    graph: sparse.csr_array
    degree: np.ndarray
    volume: float
    row: np.ndarray
    column: np.ndarray

    def cross(self, high, low):
        weighted = self.graph @ low / self.volume
        centered = weighted - self.degree[:, None] * (self.degree @ low)[None, :] / self.volume ** 2
        return high.T @ centered

    def objective(self, labels):
        selected = labels[self.row] == labels[self.column]
        observed = self.graph.data[selected].sum() / self.volume
        expected = np.bincount(labels, weights=self.degree) / self.volume
        return float(observed - expected @ expected)


@dataclass
class Candidates:
    edges: np.ndarray
    donors: np.ndarray
    receivers: np.ndarray
    scoring: np.ndarray
    witnesses: np.ndarray
    scale: np.ndarray


def full_coordinates(values, order, maximum_dim, seed):
    if values.shape[1] > maximum_dim:
        projection = np.random.default_rng(seed).standard_normal((values.shape[1], maximum_dim))
        projected = values @ (projection / np.sqrt(maximum_dim))
        coordinates = projected[order]
    else:
        coordinates = values[order]
    if not np.isfinite(coordinates).all():
        raise FloatingPointError('Non-finite full-view coordinates')
    return np.ascontiguousarray(coordinates, dtype=np.float64)


def local_weights(distances, neighbors):
    floor = max(np.finfo(float).tiny, np.sqrt(np.finfo(float).eps) * distances.max())
    radius = np.maximum(distances[:, -1], floor)
    exponent = -(distances / radius[:, None]) * (distances / radius[neighbors])
    exponent -= exponent.max(axis=1, keepdims=True)
    weights = np.exp(np.maximum(exponent, -600.0))
    return weights / weights.sum(axis=1, keepdims=True)


def from_neighbors(neighbors, weights):
    n, k = neighbors.shape
    graph = sparse.csr_array((weights.ravel(), (np.repeat(np.arange(n), k), neighbors.ravel())), shape=(n, n))
    if (graph.nnz != n * k or np.any(graph.diagonal() != 0) or np.any(graph.data <= 0)
            or not np.allclose(graph.sum(axis=1), 1, atol=1e-12, rtol=0)):
        raise ArithmeticError('Expected positive row-stochastic local edges without self loops')
    return graph


def nearest_graph(coords, neighbors, n_jobs):
    """Exact brute force, resolving distance boundary ties by stable internal row rank."""
    n, k = len(coords), min(neighbors, len(coords) - 1)
    width = min(k + 1, n - 1)
    estimator = NearestNeighbors(n_neighbors=width, algorithm='brute', metric='euclidean', n_jobs=n_jobs)
    distance, index = estimator.fit(coords).kneighbors()
    order = np.lexsort((index, distance), axis=1)
    distance = np.take_along_axis(distance, order, axis=1)
    index = np.take_along_axis(index, order, axis=1)
    if width > k:
        margin = distance[:, k] - distance[:, k - 1]
        cutoff_floor = 64 * np.finfo(float).eps * np.maximum(1.0, distance[:, k])
        tied = np.flatnonzero(margin <= cutoff_floor)
        for start in range(0, len(tied), 64):
            rows = tied[start:start + 64]
            direct = cdist(coords[rows], coords, metric='euclidean')
            direct[np.arange(len(rows)), rows] = np.inf
            cut = np.partition(direct, k - 1, axis=1)[:, k - 1]
            for i, row in enumerate(rows):
                nearer = np.flatnonzero(direct[i] < cut[i])
                next_ids = np.flatnonzero(direct[i] == cut[i])[:k - len(nearer)]
                chosen = np.concatenate((nearer, next_ids))
                chosen = chosen[np.lexsort((chosen, direct[i, chosen]))]
                index[row, :k], distance[row, :k] = chosen, direct[i, chosen]
    index, distance = index[:, :k].astype(np.int32), distance[:, :k]
    if not np.isfinite(distance).all() or np.any(index == np.arange(n)[:, None]):
        raise FloatingPointError('Non-finite distance or self loop in nearest graph')
    weights = local_weights(distance, index)
    matrix = from_neighbors(index, weights)
    return LocalView(coords, index, distance, weights, matrix, ((matrix + matrix.T) * 0.5).tocsr())


def base_graph(views):
    total = sparse.csr_array(views[0].graph.shape, dtype=np.float64)
    for view in views:
        total += view.symmetric
    return (total / len(views)).tocsr()


def edge_codes(first, second, n):
    return np.minimum(first, second).astype(np.int64) * n + np.maximum(first, second)


def pair_roles(graph, ids, salt):
    if list(ids) != sorted(set(ids)):
        raise ValueError('Pair hashing requires unique, internally sorted sample IDs')
    upper = sparse.triu(graph, k=1, format='coo')
    n = graph.shape[0]
    order = np.argsort(edge_codes(upper.row, upper.col, n))
    edges = np.column_stack((upper.row[order], upper.col[order])).astype(np.int32)
    encoded = [blake2b(s.encode('utf-8'), digest_size=16, person=b'rost-sample-v1').digest() for s in ids]
    key = int(salt).to_bytes(8, 'little', signed=False)
    roles = np.fromiter((blake2b(encoded[i] + encoded[j], key=key, person=b'rost-pair-v1',
                                digest_size=8).digest()[0] % 4 for i, j in edges), dtype=np.uint8, count=len(edges))
    return edges, edge_codes(edges[:, 0], edges[:, 1], n), roles


def look_up_roles(i, j, n, keys, roles):
    pair = edge_codes(i, j, n)
    index = np.searchsorted(keys, pair)
    if np.any(index >= len(keys)) or not np.array_equal(keys[index], pair):
        raise ArithmeticError('A local edge is absent from the original union')
    return roles[index]


def make_panel(graph, keys, roles, wanted):
    edge = graph.tocoo()
    keep = look_up_roles(edge.row, edge.col, graph.shape[0], keys, roles) == wanted
    if not keep.any():
        return None
    matrix = sparse.csr_array((edge.data[keep], (edge.row[keep], edge.col[keep])), shape=graph.shape)
    degree = np.asarray(matrix.sum(axis=1))
    row = np.repeat(np.arange(graph.shape[0]), np.diff(matrix.indptr)).astype(np.int32)
    return Panel(matrix, degree, float(degree.sum()), row, matrix.indices)


def evaluate_pool(views, union_edges, keys, roles, direction_panels):
    count = len(views)
    n = views[0].graph.shape[0]
    witnesses = np.zeros((len(keys), count), dtype=np.int16)
    costs = np.zeros(len(keys))
    receivers = np.ones(witnesses.shape, dtype=bool)
    edge_first, edge_second = union_edges.T
    for view_index, view in enumerate(views):
        edge_weight = np.asarray(view.symmetric[edge_first, edge_second])
        receivers[:, view_index] = edge_weight == 0
        upper = sparse.triu(view.graph.minimum(view.graph.T), k=1, format='coo')
        positions = np.searchsorted(keys, edge_codes(upper.row, upper.col, n))
        keep = roles[positions] < 2
        i, j, positions = upper.row[keep], upper.col[keep], positions[keep]
        for start in range(0, len(positions), 2048):
            rows = slice(start, start + 2048)
            neighbor_i, neighbor_j = view.neighbors[i[rows]], view.neighbors[j[rows]]
            common_count = (neighbor_i[:, :, None] == neighbor_j[:, None, :]).sum(axis=(1, 2))
            witnesses[positions[rows], view_index] = common_count
        valid = positions[witnesses[positions, view_index] > 0]
        costs[valid] = np.maximum(costs[valid], edge_weight[valid] / count)
    scoring = receivers & np.array([panel is not None for panel in direction_panels])[None, :]
    donors = witnesses > 0
    keep = donors.any(axis=1) & scoring.any(axis=1)
    return Candidates(union_edges[keep], donors[keep], receivers[keep], scoring[keep], witnesses[keep], costs[keep])


def add_reserve(original, beta):
    original = sparse.csr_array(original)
    degree = np.asarray(original.sum(axis=1))
    if np.any(degree <= 0):
        raise ArithmeticError('Fixed-degree normalization requires positive original degree')
    reserve = beta * degree
    return (original + sparse.diags_array(reserve)).tocsr(), (1 + beta) * degree, reserve


def allocate(edges, scale, score, used, remaining, batch_cap, *, reliable_order=None):
    if reliable_order is None:
        eligible = np.flatnonzero(~used & (score > 0))
        ranked = eligible[np.lexsort((eligible, -(scale[eligible] * score[eligible])))]
    else:
        ranked = reliable_order[~used[reliable_order]]
    available = np.minimum(remaining, batch_cap).copy()
    chosen, masses = [], []
    for index in ranked:
        i, j = edges[index]
        value = min(scale[index], available[i], available[j])
        if value > 0:
            chosen.append(index)
            masses.append(value)
            available[i] -= value
            available[j] -= value
    return np.array(chosen, dtype=np.int64), np.array(masses, dtype=np.float64)


def move_edges(graph, edges, masses, fixed_degree):
    n = graph.shape[0]
    i, j = edges.T
    if np.any(i >= j) or np.any(masses <= 0) or np.any(np.asarray(graph[i, j]) <= 0):
        raise ArithmeticError('A move must increment an existing undirected edge once')
    spending = np.bincount(np.r_[i, j], weights=np.r_[masses, masses], minlength=n)
    reserve = graph.diagonal() - spending
    if np.any(reserve < -1e-12 * fixed_degree):
        raise ArithmeticError('Insufficient reserve for the proposed edge increments')
    added = sparse.csr_array((np.r_[masses, masses], (np.r_[i, j], np.r_[j, i])), shape=graph.shape)
    changed = (graph + added).tocsr()
    changed.setdiag(np.maximum(reserve, 0))
    changed.eliminate_zeros()
    if not np.allclose(changed.sum(axis=1), fixed_degree, rtol=1e-12, atol=1e-14):
        raise ArithmeticError('Edge move changed the fixed normalization degree')
    return changed
