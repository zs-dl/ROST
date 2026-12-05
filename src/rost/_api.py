"""NumPy interface for the paper's clustering method and ablations."""

import numpy as np
from threadpoolctl import threadpool_limits

from ._inputs import make_input
from ._single import ROSTInitial, ROSTSingle, ROSTWithoutReceiver, ROSTWithoutSign
from ._without_feedback import ROSTWithoutPartitionAcceptance


VARIANTS = {
    "full": ROSTSingle,
    "initial": ROSTInitial,
    "without_receiver": ROSTWithoutReceiver,
    "without_sign": ROSTWithoutSign,
    "without_feedback": ROSTWithoutPartitionAcceptance,
}


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class ROST:
    """Fit Recipient-Oriented Spectral Transfer on fully aligned dense views.

    Pass the desired cluster count and keep the same sample IDs and view order
    across repeated fits. The default settings match the paper.
    """

    def __init__(
        self,
        n_clusters,
        *,
        random_state=123,
        n_jobs=1,
        variant="full",
        neighbors=15,
        projection_dim=128,
        reserve_fraction=0.30,
        batch_cap_fraction=0.5,
        accepted_batches=3,
        objective_tolerance=1e-10,
        gap_tolerance=1e-7,
        eigen_tolerance=1e-10,
        starts=20,
        lloyd_max_iter=300,
        score_chunk=8192,
    ):
        if not isinstance(variant, str) or variant not in VARIANTS:
            raise ValueError(f"variant must be one of {', '.join(VARIANTS)}")
        self._estimator_type = VARIANTS[variant]
        self._parameters = {
            "n_clusters": _integer(n_clusters, "n_clusters", 2),
            "random_state": _integer(random_state, "random_state", 0),
            "n_jobs": _integer(n_jobs, "n_jobs", 1),
            "neighbors": _integer(neighbors, "neighbors", 1),
            "projection_dim": _integer(projection_dim, "projection_dim", 1),
            "reserve_fraction": reserve_fraction,
            "batch_cap_fraction": batch_cap_fraction,
            "accepted_batches": _integer(accepted_batches, "accepted_batches", 1),
            "objective_tolerance": objective_tolerance,
            "gap_tolerance": gap_tolerance,
            "eigen_tolerance": eigen_tolerance,
            "starts": _integer(starts, "starts", 1),
            "lloyd_max_iter": _integer(lloyd_max_iter, "lloyd_max_iter", 1),
            "score_chunk": _integer(score_chunk, "score_chunk", 1),
        }

    def fit_predict(self, views, *, sample_ids, view_names=None):
        """Return a one-dimensional integer label array in input row order.

        Each view has shape (n_samples, n_features_in_this_view). Sample IDs
        are unique nonempty strings in the same row order as every view.
        """
        inputs = make_input(views, sample_ids, view_names)
        estimator = self._estimator_type(**self._parameters)
        with threadpool_limits(limits=estimator.n_jobs):
            labels = estimator.fit_predict(inputs)
        self.labels_ = labels
        self.diagnostics_ = {"view_names": [view.name for view in inputs.views], **estimator.diagnostics_}
        return labels
