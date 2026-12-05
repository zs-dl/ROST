"""Cluster fully aligned dense NumPy views stored in an NPZ archive."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ._api import ROST, VARIANTS
from ._search import DEFAULTS


def _strings(array, name):
    if array.ndim != 1 or array.dtype.kind != "U":
        raise ValueError(f"{name} must be a one-dimensional Unicode array")
    return array.tolist()


def _load(input_path):
    if input_path.suffix != ".npz":
        raise ValueError("--input must be a .npz file")
    with np.load(input_path, allow_pickle=False) as data:
        if len(set(data.files)) != len(data.files) or "sample_ids" not in data.files:
            raise ValueError("Input must contain sample_ids and each field only once")
        names = []
        while f"view_{len(names)}" in data.files:
            names.append(f"view_{len(names)}")
        if set(data.files).difference(names, {"sample_ids", "view_names"}):
            raise ValueError("Use consecutively numbered view_0, view_1, … arrays with sample_ids and optional view_names")
        ids = _strings(data["sample_ids"], "sample_ids")
        view_names = _strings(data["view_names"], "view_names") if "view_names" in data.files else None
        return [data[name] for name in names], ids, view_names


def _save(path, sample_ids, labels):
    with path.open("xb") as stream:
        try:
            np.savez_compressed(stream, sample_ids=np.asarray(sample_ids, dtype=str), labels=labels)
        except BaseException:
            stream.close()
            path.unlink(missing_ok=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="NPZ with sample_ids and consecutive view_0, view_1, …")
    parser.add_argument("--output", type=Path, required=True, help="new .npz file for sample_ids and labels")
    parser.add_argument("--k", dest="n_clusters", type=int, required=True, help="number of clusters")
    parser.add_argument("--seed", dest="random_state", type=int, default=123, help="random seed")
    parser.add_argument("--threads", dest="n_jobs", type=int, default=1, help="CPU thread limit")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="full", help="ROST method or paper ablation")
    for name, default in DEFAULTS.items():
        if name.startswith("correlation_"):
            continue
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default,
                            help=name.replace("_", " "))
    args = parser.parse_args(argv)
    options = vars(args)
    input_path, output_path = options.pop("input"), options.pop("output")
    if output_path.suffix != ".npz" or output_path.exists():
        parser.error("--output must be a new .npz file")
    try:
        views, ids, names = _load(input_path)
        labels = ROST(**options).fit_predict(views, sample_ids=ids, view_names=names)
        _save(output_path, ids, labels)
    except (EOFError, OSError, TypeError, ValueError, BadZipFile) as error:
        parser.error(str(error))
    return 0
