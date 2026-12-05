"""Full sparse spectrum, complete Ritz blocks, and shared discrete readout."""

from dataclasses import dataclass
from math import fsum

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh
from sklearn.cluster import KMeans, kmeans_plusplus


_DENSE_LIMIT = 256
_DENSE_RETRY_LIMIT = 1024
_ADJACENCY_SHIFT = 2.0
_LOCKED_SHIFT = 3.0


@dataclass
class Spectrum:
    eigenvalues: np.ndarray
    vectors: np.ndarray
    residuals: np.ndarray
    component_count: int
    requested_band: int
    usable_band: int
    threshold: float | None
    k_gap: float | None
    high_gap: float | None
    trace_completed: bool
    accept_k: bool
    stop_reason: str | None

    def diagnostic(self):
        return {'eigenvalues': self.eigenvalues.tolist(), 'residuals': self.residuals.tolist(),
                'component_count': self.component_count, 'requested_band': self.requested_band,
                'usable_band': self.usable_band, 'threshold': self.threshold, 'k_gap': self.k_gap,
                'high_gap': self.high_gap, 'trace_completed': self.trace_completed,
                'accept_k': self.accept_k, 'stop_reason': self.stop_reason,
                'max_residual': float(np.max(self.residuals, initial=0.0))}


def _normalized_affinity(graph, degree):
    if not np.allclose(graph.sum(axis=1), degree, rtol=1e-12, atol=1e-14) or np.any(degree <= 0):
        raise ArithmeticError('Normalization degree differs from matrix row sum')
    inverse = 1 / np.sqrt(degree)
    edge = graph.tocoo()
    normalized = sparse.csr_array((edge.data * (inverse[edge.row] * inverse[edge.col]), (edge.row, edge.col)),
                                  shape=graph.shape)
    normalized.eliminate_zeros()
    return normalized


def normalized_laplacian(graph, degree):
    return (sparse.eye_array(len(degree), format='csr') - _normalized_affinity(graph, degree)).tocsr()


def spectral_gaps(values, residuals, k, t, tolerance):
    """Use the K boundary and keep only complete high-frequency eigenblocks."""
    limit = tolerance * max(1.0, abs(values[t - 1]))
    gap = float(values[k] - values[k - 1])
    if gap <= limit:
        return k, limit, gap, None, False, 'k_gap_degenerate'

    def boundary_error(boundary):
        right = residuals[boundary] if boundary < len(residuals) else residuals.sum()
        return residuals[boundary - 1] + right

    if gap <= 4 * boundary_error(k):
        return k, limit, gap, None, False, 'k_gap_unresolved'
    cutoff = t
    while cutoff > k:
        high_gap = float(values[cutoff] - values[cutoff - 1])
        if high_gap > max(limit, 4 * boundary_error(cutoff)):
            return cutoff, limit, gap, high_gap, True, None
        cutoff -= 1
    return k, limit, gap, None, True, 'no_complete_high_frequency_band'


def component_basis(labels, degree, k):
    groups = np.minimum(labels, k - 1)
    mass = np.bincount(groups, weights=degree, minlength=k)
    vectors = np.zeros((len(labels), k))
    vectors[np.arange(len(labels)), groups] = np.sqrt(degree / mass[groups])
    return vectors


def _leading_unlocked(affinity, locked, count, start, rng, tolerance):
    """Place the unlocked roots in [1, 3] and the locked roots below them."""
    n = affinity.shape[0]
    locked = np.asfortranarray(locked)

    def multiply(vector):
        return (affinity @ vector + _ADJACENCY_SHIFT * vector
                - _LOCKED_SHIFT * (locked @ (locked.T @ vector)))

    projected = start - locked @ (locked.T @ start)
    if np.linalg.norm(projected) <= tolerance:
        start = rng.standard_normal(n)
        projected = start - locked @ (locked.T @ start)
    operator = LinearOperator(affinity.shape, matvec=multiply, dtype=np.float64)
    relative_tolerance = tolerance / (1.0 + _ADJACENCY_SHIFT)
    dimensions = (min(n, max(2 * count + 1, 32)),
                  min(n, max(4 * count + 8, 80)),
                  min(n, max(8 * count + 8, 132)))
    for attempt, ncv in enumerate(dict.fromkeys(dimensions)):
        try:
            values, vectors = eigsh(operator, k=count, which='LA', tol=relative_tolerance,
                                     v0=projected, ncv=ncv, maxiter=(20 if attempt else 10) * n)
            return values - _ADJACENCY_SHIFT, vectors
        except ArpackError as error:
            failure = error
    if n > _DENSE_RETRY_LIMIT:
        raise failure
    # A highly repeated spectrum can leave ARPACK without restart shifts.
    # For moderate arrays, compute the same deflated spectrum with LAPACK.
    shifted = affinity.toarray() - _LOCKED_SHIFT * (locked @ locked.T)
    return linalg.eigh(shifted, subset_by_index=(n - count, n - 1))


def _nonzero_modes(affinity, kernel, count, v0, tolerance):
    """Return the highest adjacency modes orthogonal to all component roots."""
    n = affinity.shape[0]
    if n <= _DENSE_LIMIT:
        shifted = affinity.toarray() - _LOCKED_SHIFT * (kernel @ kernel.T)
        return linalg.eigh(shifted, subset_by_index=(n - count, n - 1))[1]

    # The existing per-fit start drives the first solve. The extra independent
    # directions are deterministic functions of that start and used only here.
    bits = np.asarray(v0[:8], dtype='<f8').tobytes()
    rng = np.random.default_rng(np.frombuffer(bits, dtype='<u4'))
    values, vectors = _leading_unlocked(affinity, kernel, count, v0, rng, tolerance)
    for step in range(count + 1):
        locked = np.column_stack((kernel, vectors))
        extra_value, extra_vector = _leading_unlocked(affinity, locked, 1, rng.standard_normal(n), rng, tolerance)
        weakest = int(np.argmin(values))
        if extra_value[0] <= values[weakest] + tolerance:
            return vectors
        if step == count:
            raise FloatingPointError('ROST spectral complement still contains an omitted low mode')
        values[weakest] = extra_value[0]
        vectors[:, weakest] = extra_vector[:, 0]


def spectrum(graph, degree, k, v0, gap_tolerance, eigen_tolerance):
    n = len(degree)
    affinity = _normalized_affinity(graph, degree)
    laplacian = (sparse.eye_array(n, format='csr') - affinity).tocsr()
    components, members = connected_components(affinity, directed=False, return_labels=True)
    t = min(n - 1, k + max(8, min(24, k)))
    if n == k:
        return Spectrum(np.empty(0), np.empty((n, 0)), np.empty(0), int(components), t, 0,
                        None, None, None, False, False, 'each_sample_is_a_cluster')
    if components >= k:
        vectors = component_basis(members, degree, k)
        residual = np.linalg.norm(laplacian @ vectors, axis=0)
        reason = 'components_equal_k' if components == k else 'components_exceed_k'
        return Spectrum(np.zeros(k), vectors, residual, int(components), t, k, None,
                        0.0 if components > k else None, None, False, components == k, reason)
    count = min(n - 1, t + 1)
    kernel = component_basis(members, degree, components)
    nonzero = _nonzero_modes(affinity, kernel, count - components, v0, eigen_tolerance)
    vectors = np.column_stack((kernel, nonzero))
    applied = laplacian @ vectors
    values = np.maximum(np.einsum('ij,ij->j', vectors, applied), 0.0)
    values[:components] = 0.0
    order = np.argsort(values, kind='stable')
    values, vectors, applied = values[order], vectors[:, order], applied[:, order]
    residual = np.linalg.norm(applied - vectors * values[None, :], axis=0)
    orthogonality = np.max(np.abs(vectors.T @ vectors - np.eye(count)))
    if np.max(residual) > eigen_tolerance or orthogonality > eigen_tolerance:
        raise FloatingPointError('ROST eigenpairs failed residual or orthogonality checks')
    max_row = np.argmax(np.abs(vectors), axis=0)
    sign = np.sign(vectors[max_row, np.arange(count)])
    vectors *= np.where(sign == 0, 1, sign)
    trace_completed = count == t == n - 1
    if trace_completed:
        last = fsum(laplacian.diagonal()) - fsum(values)
        values = np.r_[values, last]
    if not np.isfinite(values).all() or not np.isfinite(residual).all():
        raise FloatingPointError('Non-finite eigenpair data')
    width, limit, k_gap, high_gap, valid_k, reason = spectral_gaps(values, residual, k, t, gap_tolerance)
    return Spectrum(values, vectors, residual, int(components), t, width, limit, k_gap, high_gap,
                    trace_completed, valid_k, reason)


def embed(spec, k):
    lower = spec.vectors[:, :k]
    lengths = np.linalg.norm(lower, axis=1, keepdims=True)
    return lower / np.where(lengths == 0, 1, lengths)


def shared_starts(embedding, k, streams):
    if k == len(embedding):
        return np.tile(np.arange(k), (len(streams), 1))
    return np.array([kmeans_plusplus(embedding, k, random_state=seed)[1] for seed in streams], dtype=np.int32)


@dataclass
class Partition:
    labels: np.ndarray
    embedding: np.ndarray
    inertias: np.ndarray
    iterations: np.ndarray
    selected_start: int


def readout(spec, k, starts, max_iter):
    embedding = embed(spec, k)
    if k == len(embedding):
        return Partition(np.arange(k), embedding, np.zeros(len(starts)), np.zeros(len(starts), dtype=int), 0)
    fits = {}
    runs = []
    for indices in starts:
        key = tuple(indices)
        if key not in fits:
            model = KMeans(n_clusters=k, init=embedding[indices].copy(), n_init=1, algorithm='lloyd',
                           random_state=0, max_iter=max_iter, tol=0)
            fits[key] = model.fit(embedding)
        runs.append(fits[key])
    inertias = np.array([model.inertia_ for model in runs])
    selected = int(np.argmin(inertias))
    return Partition(runs[selected].labels_, embedding, inertias,
                     np.array([model.n_iter_ for model in runs]), selected)


def direction_scores(spec, degree, k, candidates, panels, chunk_size):
    t = spec.usable_band
    if t <= k or not spec.accept_k:
        raise ValueError('Scoring requires a separated, complete high-frequency band')
    encoded = spec.vectors[:, :t] / np.sqrt(degree)[:, None]
    denominator = spec.eigenvalues[k:t, None] - spec.eigenvalues[None, :k]
    inverse_gap = 1.0 / denominator
    by_panel = [(r, panel.cross(encoded[:, k:], encoded[:, :k]) * inverse_gap)
                for r, panel in enumerate(panels) if panel is not None]
    n = len(candidates.edges)
    raw = np.zeros((n, len(panels)))
    unsigned = np.empty(n)
    inverse_squared = inverse_gap ** 2
    for start in range(0, n, chunk_size):
        rows = slice(start, start + chunk_size)
        i, j = candidates.edges[rows].T
        difference = encoded[i] - encoded[j]
        low, high = difference[:, :k], difference[:, k:]
        for r, matrix in by_panel:
            raw[rows, r] = -2.0 * np.einsum('ij,ij->i', high @ matrix, low)
        unsigned[rows] = np.sqrt(2.0 * np.einsum('ij,ij->i', np.square(high) @ inverse_squared, np.square(low)))
    signed = np.sum(raw * candidates.scoring, axis=1) / candidates.scoring.sum(axis=1)
    pooled = raw.sum(axis=1) / len(by_panel)
    if not np.isfinite(raw).all() or not np.isfinite(unsigned).all():
        raise FloatingPointError('Non-finite spectral perturbation score')
    return {'signed': signed, 'unsigned': unsigned, 'pooled_signed': pooled}, raw
