"""ROST with partition-based acceptance removed."""

from time import perf_counter

import numpy as np

from ._inputs import AlgorithmInput

from ._graphs import add_reserve, allocate, base_graph, evaluate_pool, full_coordinates, make_panel, nearest_graph, pair_roles
from ._search import ROSTPaired, Search, State, append_graph, arm_objective, scale_check
from ._spectrum import embed, readout, shared_starts, spectrum


class FullBatchSearch(Search):
    """Use the signed proposal rule and retain every valid full-step partition."""

    def run(self):
        current = self.base
        blocked = np.zeros(len(self.candidates.edges), dtype=bool)
        rounds = []
        stop = 'accepted_batch_limit'
        for index in range(self.model.accepted_batches):
            if current.spectrum.stop_reason is not None:
                stop = current.spectrum.stop_reason
                break
            if not len(blocked) or blocked.all():
                stop = 'no_available_candidates'
                break
            scores, _ = self.transfer_scores(current)
            remaining = current.graph.diagonal()
            chosen, masses = allocate(self.candidates.edges, self.candidates.scale, scores['signed'], blocked,
                                      remaining, self.reserves * self.model.batch_cap_fraction)
            if not len(chosen):
                stop = 'no_positive_feasible_proposal'
                break

            prefix = f'round{index}'
            self.evidence[f'{prefix}_before_reserve'] = remaining
            self.evidence[f'{prefix}_candidate_index'] = chosen
            self.evidence[f'{prefix}_mass'] = masses
            self.evidence[f'{prefix}_signed_score'] = scores['signed'][chosen]
            trial = self.make_trial(current, chosen, masses, 1.0)
            detail = {'round': index, 'candidate_edges': len(chosen), 'full_mass': float(masses.sum()),
                      'before_objective': current.objective, 'trial_objective': trial.objective, 'step': 1.0,
                      'before_spectrum': current.spectrum.diagnostic(), 'failure': trial.failure,
                      'trial_spectrum': trial.spectrum.diagnostic() if trial.spectrum is not None else None,
                      'applied': trial.partition is not None}
            rounds.append(detail)
            if trial.partition is None:
                stop = trial.failure
                break
            blocked[chosen] = True
            current = trial
            self.evidence[f'{prefix}_labels'] = current.partition.labels
            detail['selected_start'] = current.partition.selected_start
        return current, {'stop': stop, 'rounds': rounds, 'applied_batches': sum(row['applied'] for row in rounds),
                         'objective': current.objective, 'selected_start': current.partition.selected_start}


class ROSTWithoutPartitionAcceptance(ROSTPaired):
    """Fit the ablation and return a flat partition in input sample order."""

    def fit_predict(self, inputs: AlgorithmInput, y=None) -> np.ndarray:
        self._validate(inputs, y)
        start = perf_counter()
        order = np.argsort(np.asarray(inputs.sample_ids), kind='stable')
        ids = [inputs.sample_ids[i] for i in order]
        streams = np.random.SeedSequence(self.random_state)
        projection_seed, role_seed, v0_seed, starts_seed, _ = streams.spawn(5)
        projection_seeds = projection_seed.spawn(len(inputs.views))
        v0 = np.random.default_rng(v0_seed).standard_normal(len(ids))
        start_seeds = [int(seed.generate_state(1)[0]) for seed in starts_seed.spawn(self.starts)]
        role_salt = int(role_seed.generate_state(1, dtype=np.uint64)[0])
        views = [nearest_graph(full_coordinates(view.values, order, self.projection_dim, seed),
                               self.neighbors, self.n_jobs)
                 for view, seed in zip(inputs.views, projection_seeds, strict=True)]
        original = base_graph(views)
        reserved, degree, reserves = add_reserve(original, self.reserve_fraction)
        reserve_error = scale_check(original, reserved, degree, self.reserve_fraction)
        edges, keys, roles = pair_roles(original, ids, role_salt)
        direction_panels = [make_panel(view.symmetric, keys, roles, 2) for view in views]
        objective_panels = [make_panel(view.symmetric, keys, roles, 3) for view in views]
        candidates = evaluate_pool(views, edges, keys, roles, direction_panels)
        base_spec = spectrum(reserved, degree, self.n_clusters, v0, self.gap_tolerance, self.eigen_tolerance)
        starts = shared_starts(embed(base_spec, self.n_clusters), self.n_clusters, start_seeds)
        part = readout(base_spec, self.n_clusters, starts, self.lloyd_max_iter)
        base = State('base', reserved, base_spec, part, arm_objective(part.labels, objective_panels))
        evidence = {'stable_to_input': order, 'role_edges': edges, 'role': roles, 'fixed_degree': degree,
                    'initial_reserve': reserves, 'readout_sample_indices': starts, 'spectrum_initial_vector': v0,
                    'candidate_edges': candidates.edges, 'candidate_scoring_receivers': candidates.scoring,
                    'candidate_full_increment': candidates.scale, 'base_labels': part.labels}
        append_graph(evidence, 'graph_base', reserved)
        base_seconds = perf_counter() - start
        search = FullBatchSearch(self, candidates, direction_panels, objective_panels, degree, reserves, starts,
                                 v0, base, evidence, reliable_order=None)
        start = perf_counter()
        final, trace = search.run()
        self.fit_timing_ = {'base_graph_and_readout_seconds': base_seconds, 'full_batch_search_seconds': perf_counter() - start}
        append_graph(evidence, 'graph_final', final.graph)
        self.mechanism_ = evidence
        self.diagnostics_ = {'base_spectrum': base_spec.diagnostic(), 'base_objective': base.objective,
                             'base_reserve_identity_max_error': reserve_error, 'role_salt': role_salt,
                             'final_spectrum': final.spectrum.diagnostic(), 'search': trace,
                             'trial_computations': search.trials_computed}
        self.labels_ = final.partition.labels[np.argsort(order)]
        return self.labels_
