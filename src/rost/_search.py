"""Shared graph update, spectral search, and model settings."""

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence
from sklearn.base import BaseEstimator

from ._inputs import AlgorithmInput, Task

from ._graphs import allocate, move_edges
from ._spectrum import direction_scores, normalized_laplacian, readout, spectrum


DEFAULTS = {'neighbors': 15, 'projection_dim': 128, 'reserve_fraction': 0.30, 'batch_cap_fraction': 0.5,
            'accepted_batches': 3, 'objective_tolerance': 1e-10, 'gap_tolerance': 1e-7,
            'eigen_tolerance': 1e-10, 'starts': 20, 'lloyd_max_iter': 300, 'score_chunk': 8192,
            'correlation_mix': 0.5, 'correlation_chunk': 512}


def append_graph(state, prefix, graph):
    state[f'{prefix}_shape'] = np.asarray(graph.shape, dtype=np.int64)
    for name in ('indptr', 'indices', 'data'):
        state[f'{prefix}_{name}'] = getattr(graph, name)


def scale_check(original, reserved, fixed, fraction):
    source = normalized_laplacian(original, np.asarray(original.sum(axis=1)))
    shifted = normalized_laplacian(reserved, fixed)
    error = (shifted - source / (1 + fraction)).data
    err = float(np.max(np.abs(error), initial=0.0))
    if err > 1e-12:
        raise ArithmeticError('Unused self-loop reserve must only scale the original Laplacian')
    return err


def arm_objective(labels, panels):
    present = [panel.objective(labels) for panel in panels if panel is not None]
    return float(np.mean(present)) if present else None


@dataclass
class State:
    name: str
    graph: sparse.csr_array
    spectrum: object
    partition: object | None
    objective: float | None
    failure: str | None = None


class Search:
    def __init__(self, model, candidates, panels, objective_panels, fixed_degree, reserves, starts, v0,
                 base, evidence, reliable_order):
        self.model, self.candidates, self.direction_panels = model, candidates, panels
        self.objective_panels, self.degree, self.reserves = objective_panels, fixed_degree, reserves
        self.starts, self.v0, self.base, self.evidence = starts, v0, base, evidence
        self.reliable_order = reliable_order
        self.trials = OrderedDict()
        self.scores = OrderedDict()
        self.trials_computed = 0
        self.signed_first_full = None

    def make_trial(self, parent, chosen, mass, multiplier):
        effective = multiplier * mass
        valid = effective > 0
        if not valid.all():
            raise ArithmeticError('Requested nonzero trial mass rounded to zero')
        order = np.argsort(chosen)
        key = sha256(parent.name.encode('ascii') + chosen[order].tobytes() + effective[order].tobytes()).hexdigest()
        if key in self.trials:
            self.trials.move_to_end(key)
            return self.trials[key]
        if len(self.trials) >= 6:
            self.trials.popitem(last=False)
        self.trials_computed += 1
        graph = move_edges(parent.graph, self.candidates.edges[chosen], effective, self.degree)
        try:
            spec = spectrum(graph, self.degree, self.model.n_clusters, self.v0, self.model.gap_tolerance,
                            self.model.eigen_tolerance)
        except ArpackNoConvergence:
            self.trials[key] = State(key, graph, None, None, None, 'eigensolver_nonconvergence')
            return self.trials[key]
        if not spec.accept_k:
            self.trials[key] = State(key, graph, spec, None, None, spec.stop_reason)
            return self.trials[key]
        part = readout(spec, self.model.n_clusters, self.starts, self.model.lloyd_max_iter)
        self.trials[key] = State(key, graph, spec, part, arm_objective(part.labels, self.objective_panels))
        return self.trials[key]

    def transfer_scores(self, current):
        if current.name not in self.scores:
            if len(self.scores) >= 3:
                key = next(name for name in self.scores if name != self.base.name)
                self.scores.pop(key)
            self.scores[current.name] = direction_scores(current.spectrum, self.degree, self.model.n_clusters,
                                                         self.candidates, self.direction_panels, self.model.score_chunk)
        return self.scores[current.name]

    def search_arm(self, name):
        current = self.base
        blocked = np.zeros(len(self.candidates.edges), dtype=bool)
        rounds = []
        stop = None
        for index in range(self.model.accepted_batches):
            if current.spectrum.stop_reason is not None:
                stop = current.spectrum.stop_reason
                break
            if current.objective is None:
                stop = 'no_objective_panel'
                break
            if not len(blocked) or blocked.all():
                stop = 'no_available_candidates'
                break
            scores, by_view = self.transfer_scores(current)
            score = scores[name] if name != 'reliable' else np.ones(len(blocked))
            chosen, masses = allocate(self.candidates.edges, self.candidates.scale, score, blocked,
                                     current.graph.diagonal(), self.reserves * self.model.batch_cap_fraction,
                                     reliable_order=self.reliable_order if name == 'reliable' else None)
            if name == 'signed' and index == 0:
                for variant, values in scores.items():
                    self.evidence[f'first_score_{variant}'] = values
                self.evidence['first_score_by_view'] = by_view
                self.evidence['first_reliable_order'] = self.reliable_order
            if not len(chosen):
                stop = 'no_positive_feasible_proposal' if name != 'reliable' else 'no_feasible_proposal'
                break
            prefix = f'{name}_round{index}'
            self.evidence[f'{prefix}_before_labels'] = current.partition.labels
            self.evidence[f'{prefix}_before_reserve'] = current.graph.diagonal()
            self.evidence[f'{prefix}_candidate_index'] = chosen
            self.evidence[f'{prefix}_mass'] = masses
            self.evidence[f'{prefix}_score'] = score[chosen]
            self.evidence[f'{prefix}_score_by_view'] = by_view[chosen]
            entry = {'round': index, 'candidate_edges': int(len(chosen)), 'full_mass': float(masses.sum()),
                     'before_objective': current.objective, 'before_spectrum': current.spectrum.diagnostic(),
                     'trials': [], 'accepted_step': None}
            accepted = None
            for multiplier, variant in ((1.0, 'full'), (0.5, 'half')):
                diagnostic_only = accepted is not None
                if diagnostic_only and not (name == 'signed' and index == 0):
                    break
                trial = self.make_trial(current, chosen, masses, multiplier)
                if name == 'signed' and index == 0 and variant == 'full':
                    self.signed_first_full = trial
                trial_record = {'step': multiplier, 'diagnostic_only': diagnostic_only,
                                'objective': trial.objective, 'failure': trial.failure,
                                'spectrum': trial.spectrum.diagnostic() if trial.spectrum is not None else None}
                if trial.partition is not None:
                    field = f'{prefix}_{variant}_labels'
                    self.evidence[field] = trial.partition.labels
                    self.evidence[f'{prefix}_{variant}_inertias'] = trial.partition.inertias
                    self.evidence[f'{prefix}_{variant}_reserve'] = trial.graph.diagonal()
                    trial_record['labels_key'] = field
                    trial_record['selected_start'] = trial.partition.selected_start
                    if not diagnostic_only and trial.objective > current.objective + self.model.objective_tolerance:
                        accepted = trial
                        entry['accepted_step'] = multiplier
                entry['trials'].append(trial_record)
            rounds.append(entry)
            if accepted is None:
                stop = 'both_steps_rejected'
                break
            blocked[chosen] = True
            current = accepted
            self.evidence[f'{prefix}_accepted_labels'] = current.partition.labels
        if stop is None:
            stop = 'accepted_batch_limit'
        return current, {'stop': stop, 'rounds': rounds, 'accepted_batches': sum(r['accepted_step'] is not None for r in rounds),
                         'objective': current.objective, 'selected_start': current.partition.selected_start}


class ROSTPaired(BaseEstimator):
    def __init__(self, n_clusters=2, random_state=123, n_jobs=1, neighbors=15, projection_dim=128,
                 reserve_fraction=.30, batch_cap_fraction=.5, accepted_batches=3, objective_tolerance=1e-10,
                 gap_tolerance=1e-7, eigen_tolerance=1e-10, starts=20, lloyd_max_iter=300, score_chunk=8192,
                 correlation_mix=.5, correlation_chunk=512):
        self.n_clusters, self.random_state, self.n_jobs = n_clusters, random_state, n_jobs
        self.neighbors, self.projection_dim = neighbors, projection_dim
        self.reserve_fraction, self.batch_cap_fraction = reserve_fraction, batch_cap_fraction
        self.accepted_batches, self.objective_tolerance = accepted_batches, objective_tolerance
        self.gap_tolerance, self.eigen_tolerance = gap_tolerance, eigen_tolerance
        self.starts, self.lloyd_max_iter, self.score_chunk = starts, lloyd_max_iter, score_chunk
        self.correlation_mix, self.correlation_chunk = correlation_mix, correlation_chunk

    def _validate(self, inputs, y):
        if y is not None or not isinstance(inputs, AlgorithmInput) or inputs.task != Task.MULTIVIEW:
            raise ValueError('ROST accepts only unlabeled complete multiview AlgorithmInput')
        if not 2 <= self.n_clusters <= len(inputs.sample_ids) or any(sparse.issparse(v.values) for v in inputs.views):
            raise ValueError('ROST requires dense views and 2 ≤ K ≤ N')
        for name in ('neighbors', 'projection_dim', 'accepted_batches', 'starts', 'lloyd_max_iter',
                     'score_chunk', 'n_jobs', 'correlation_chunk'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('reserve_fraction', 'gap_tolerance', 'eigen_tolerance', 'objective_tolerance'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < self.batch_cap_fraction <= 1 or not 0 <= self.correlation_mix <= 1:
            raise ValueError('Invalid batch cap or correlation mixing proportion')
