"""ROST and the receiver and sign ablations using the shared readout."""

from time import perf_counter

import numpy as np

from ._graphs import (add_reserve, base_graph, evaluate_pool, full_coordinates, make_panel, nearest_graph,
                      pair_roles)
from ._inputs import AlgorithmInput
from ._search import ROSTPaired, Search, State, append_graph, arm_objective, scale_check
from ._spectrum import embed, readout, shared_starts, spectrum


class ROSTSingle(ROSTPaired):
    """Return one partition, aligned with the incoming sample order."""

    arm = "signed"
    search_type = Search

    def fit_predict(self, inputs: AlgorithmInput, y=None) -> np.ndarray:
        self._validate(inputs, y)
        start = perf_counter()
        order = np.argsort(np.asarray(inputs.sample_ids), kind='stable')
        inverse_order = np.argsort(order)
        ids = [inputs.sample_ids[i] for i in order]
        streams = np.random.SeedSequence(self.random_state)
        projection_seed, role_seed, v0_seed, starts_seed, reliable_seed = streams.spawn(5)
        projection_seeds = projection_seed.spawn(len(inputs.views))
        initial_vector = np.random.default_rng(v0_seed).standard_normal(len(ids))
        start_seeds = [int(seed.generate_state(1)[0]) for seed in starts_seed.spawn(self.starts)]
        role_salt = int(role_seed.generate_state(1, dtype=np.uint64)[0])

        views = [nearest_graph(full_coordinates(view.values, order, self.projection_dim, seed),
                               self.neighbors, self.n_jobs)
                 for view, seed in zip(inputs.views, projection_seeds, strict=True)]
        original = base_graph(views)
        reserved, degree, reserves = add_reserve(original, self.reserve_fraction)
        equations_error = scale_check(original, reserved, degree, self.reserve_fraction)
        edges, keys, roles = pair_roles(original, ids, role_salt)
        direction_panels = [make_panel(view.symmetric, keys, roles, 2) for view in views]
        objective_panels = [make_panel(view.symmetric, keys, roles, 3) for view in views]
        candidates = evaluate_pool(views, edges, keys, roles, direction_panels)
        # The frozen signed search records the shared reliable order with its
        # first proposal. Its scores and allocation use the signed direction.
        reliable_order = np.random.default_rng(reliable_seed).permutation(len(candidates.edges))
        base_spectrum = spectrum(reserved, degree, self.n_clusters, initial_vector, self.gap_tolerance,
                                 self.eigen_tolerance)
        starts = shared_starts(embed(base_spectrum, self.n_clusters), self.n_clusters, start_seeds)
        base_partition = readout(base_spectrum, self.n_clusters, starts, self.lloyd_max_iter)
        base = State('base', reserved, base_spectrum, base_partition,
                     arm_objective(base_partition.labels, objective_panels))

        evidence = {
            'stable_to_input': order, 'role_edges': edges, 'role': roles, 'fixed_degree': degree,
            'initial_reserve': reserves, 'readout_sample_indices': starts,
            'readout_start_seeds': np.asarray(start_seeds, dtype=np.uint32), 'spectrum_initial_vector': initial_vector,
            'candidate_edges': candidates.edges, 'candidate_donors': candidates.donors,
            'candidate_receivers': candidates.receivers, 'candidate_scoring_receivers': candidates.scoring,
            'candidate_witness_count': candidates.witnesses, 'candidate_full_increment': candidates.scale,
        }
        for index, view in enumerate(views):
            evidence[f'v{index}_neighbors'] = view.neighbors
            evidence[f'v{index}_weights'] = view.weights
        append_graph(evidence, 'graph_unreserved', original)
        base_seconds = perf_counter() - start

        search = self.search_type(self, candidates, direction_panels, objective_panels, degree, reserves, starts,
                                  initial_vector, base, evidence, reliable_order)
        tick = perf_counter()
        final, arm_diagnostics = search.search_arm(self.arm) if self.arm != 'base' else (base, None)
        arm_seconds = perf_counter() - tick
        for name, state in (('base', base), (self.arm, final)):
            append_graph(evidence, f'graph_{name}', state.graph)
            evidence[f'embedding_{name}'] = state.partition.embedding
            evidence[f'{name}_start_inertias'] = state.partition.inertias
            evidence[f'{name}_start_iterations'] = state.partition.iterations
        self.diagnostics_ = {
            'view_names': [view.name for view in inputs.views], 'candidate_edges': len(candidates.edges),
            'role_counts': np.bincount(roles, minlength=4).tolist(),
            'direction_views': [index for index, panel in enumerate(direction_panels) if panel is not None],
            'objective_views': [index for index, panel in enumerate(objective_panels) if panel is not None],
            'base_reserve_identity_max_error': equations_error, 'base_spectrum': base_spectrum.diagnostic(),
            'randomness': {'role_salt': role_salt, 'projection_keys': [list(seed.spawn_key) for seed in projection_seeds],
                           'spectral_key': list(v0_seed.spawn_key), 'reliable_key': list(reliable_seed.spawn_key)},
            'arms': {'base': {'objective': base.objective, 'selected_start': base_partition.selected_start},
                     **({self.arm: arm_diagnostics} if arm_diagnostics is not None else {})},
            'unique_trial_computations': search.trials_computed,
        }
        self.mechanism_ = evidence
        self.fit_timing_ = {'base_graph_and_readout_seconds': base_seconds, 'arms_seconds': {self.arm: arm_seconds}}
        self.labels_ = final.partition.labels[inverse_order]
        return self.labels_


class AbsoluteSearch(Search):
    def transfer_scores(self, current):
        signed, by_view = super().transfer_scores(current)
        self.evidence[f'raw_g_{current.name}'] = signed['signed']
        return {**signed, 'signed': np.abs(signed['signed'])}, by_view


class ROSTWithoutReceiver(ROSTSingle):
    arm = "pooled_signed"


class ROSTWithoutSign(ROSTSingle):
    search_type = AbsoluteSearch


class ROSTInitial(ROSTSingle):
    arm = "base"
