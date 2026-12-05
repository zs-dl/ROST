# Recipient-Oriented Spectral Transfer for Multi-view Clustering

ROST clusters samples observed in several complete, row-aligned views. It builds a nearest-neighbor graph per view and fuses the graphs. A candidate relation must have local support in a donor view and be absent from a receiver view. ROST uses the receiver's other relations to score how increasing the candidate edge weight would change the clustering eigenspace. A self-loop reserve pays for feasible edge increments and keeps node degrees fixed. ROST tries a full step and, if needed, a half step. It retains a batch only when the recomputed partition improves a separate, degree-corrected relation objective.

The default `full` mode runs the signed ROST method from the paper. The implementation runs on a CPU and takes a user-supplied cluster count. It uses features and sample IDs during fitting.

## Install

From the repository root, with Python 3.12 or newer.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The runtime versions verified with CPython 3.13.16 on Linux x86_64 are pinned in [requirements.txt](requirements.txt). To install using those versions in a fresh environment, run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pip install --no-deps .
```

## Run the example

The example generates 96 samples and two views with different feature counts. It exercises the input and output format on generated features.

```sh
python examples/make_demo.py --output demo-views.npz
rost --input demo-views.npz --k 3 --output demo-labels.npz
```

Use `python -m rost` in place of `rost` for the same CLI. The output archive contains `sample_ids` and integer `labels` in input row order. Label numbers are arbitrary identifiers. Use a fresh output path for each run.

## Python API

```python
import numpy as np
from rost import ROST

with np.load("demo-views.npz", allow_pickle=False) as data:
    ids = data["sample_ids"]
    views = [data["view_0"], data["view_1"]]

model = ROST(n_clusters=3, random_state=123, n_jobs=1)
labels = model.fit_predict(views, sample_ids=ids)
print(list(zip(ids[:5].tolist(), labels[:5].tolist())))
```

After a successful fit, `model.labels_` holds the returned labels and `model.diagnostics_` contains optimization details, including the stopping reason for a transfer search. To cluster a different aligned sample set, call `fit_predict` with its own views and IDs. This is a batch clustering estimator for a supplied sample set.

## Input for your own data

- Supply at least two dense, nonempty, real numerical matrices with finite values. Each has shape `(n_samples, n_features_for_this_view)`. Feature counts may differ.
- Align every view to the same sample order before fitting. Each matrix must contain every sample. Give the estimator a single sequence of unique, nonempty string IDs in that row order. The estimator checks dimensions and rejects missing or non-finite feature values.
- Use persistent IDs for repeated fits. They determine sample-pair roles and the internal row order used for distance ties. Changing the IDs or the seed can change the transfer. For repeatability, also preserve the view order, feature values, numerical environment and thread count.
- Provide an integer cluster count `K` with `2 <= K <= n_samples`. Reference labels are unnecessary. Optional unique `view_names` annotate diagnostics.
- ROST uses Euclidean distances. The estimator performs its own high-dimensional projection where needed. Apply any additional feature preprocessing before calling it.

The CLI accepts an NPZ archive with consecutive fields `view_0`, `view_1`, and so on, one field `sample_ids` with a one-dimensional NumPy Unicode array, and an optional one-dimensional Unicode field `view_names` in view order. It reads regular NumPy arrays with pickle disabled. For example, from separate aligned arrays and an existing sequence of stable IDs called `ids`.

```python
import numpy as np

x1 = np.load("features_view_1.npy", allow_pickle=False)
x2 = np.load("features_view_2.npy", allow_pickle=False)
np.savez_compressed(
    "aligned-views.npz",
    sample_ids=np.asarray(ids, dtype=str),
    view_0=x1,
    view_1=x2,
)
```

```sh
rost --input aligned-views.npz --k 4 --output labels.npz
```

## Parameters

The CLI and Python API use the same defaults. Use `rost --help` for the argument list.

| Python parameter | CLI flag | Default | Meaning |
| --- | --- | --- | --- |
| `n_clusters` | `--k` | Required | Number of clusters |
| `random_state` | `--seed` | `123` | Nonnegative random seed for projection, pair roles and spectral readout |
| `n_jobs` | `--threads` | `1` | CPU thread limit |
| `variant` | `--variant` | `full` | Signed ROST, initial graph, or one of the paper ablations |
| `neighbors` | `--neighbors` | `15` | Neighbors per view, capped at `n_samples - 1` |
| `projection_dim` | `--projection-dim` | `128` | Gaussian projection dimension for views above this width |
| `reserve_fraction` | `--reserve-fraction` | `0.30` | Initial self-loop reserve as a fraction of each node's original degree |
| `batch_cap_fraction` | `--batch-cap-fraction` | `0.5` | Fraction of each node's initial reserve available to one full-step proposal |
| `accepted_batches` | `--accepted-batches` | `3` | Maximum number of accepted batches |
| `objective_tolerance` | `--objective-tolerance` | `1e-10` | Objective increase a trial must exceed |
| `gap_tolerance` | `--gap-tolerance` | `1e-7` | Relative eigenvalue-gap tolerance |
| `eigen_tolerance` | `--eigen-tolerance` | `1e-10` | Residual and orthogonality tolerance in the spectral solver |
| `starts` | `--starts` | `20` | Shared k-means starts for spectral readout |
| `lloyd_max_iter` | `--lloyd-max-iter` | `300` | Maximum Lloyd iterations per start |
| `score_chunk` | `--score-chunk` | `8192` | Candidate scoring chunk size |

ROST can return the current partition without a further transfer if a usable spectral band, sufficient candidate relations, or an objective-improving trial is unavailable.

## Paper ablations

The same Python and CLI entry points accept the modes below.

| `variant` | Paper result | Change |
| --- | --- | --- |
| `full` | ROST | Receiver-conditioned signed scores and partition feedback |
| `initial` | Initial graph | Spectral readout before relation transfer |
| `without_receiver` | w/o Receiver | Average each candidate's signed score over all nonempty direction panels |
| `without_sign` | w/o Sign | Rank by the absolute value of the receiver-conditioned signed score |
| `without_feedback` | w/o Feedback | Apply each feasible full-step proposal with a valid spectral readout, without requiring an objective increase |

```sh
rost --input demo-views.npz --k 3 --variant without_feedback --output demo-without-feedback.npz
```

For a paper-level run, supply the same aligned feature matrices and IDs, view order, cluster count, seed and settings used for the corresponding experiment. The repository provides the ROST implementation and ablations. The benchmark datasets, competing methods, archived outputs, and manuscript tables are separate research materials. To cite the method, cite the accompanying manuscript *Recipient-Oriented Spectral Transfer for Multi-view Clustering*.

## Tests and notices

Run the tests after installing the package.

```sh
python -m unittest discover -s tests -v
```

See [NOTICE](NOTICE) for the ROST source and dependency notices.
