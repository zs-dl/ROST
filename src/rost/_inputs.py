"""Data contract for complete, row-aligned views."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.sparse import issparse


class Task(StrEnum):
    MULTIVIEW = "multiview"


@dataclass(frozen=True)
class View:
    name: str
    values: np.ndarray


@dataclass(frozen=True)
class AlgorithmInput:
    sample_ids: tuple[str, ...]
    views: tuple[View, ...]
    task: Task = Task.MULTIVIEW


def _strings(values, label):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of strings")
    try:
        strings = tuple(values)
    except TypeError as error:
        raise ValueError(f"{label} must be a sequence of strings") from error
    if any(not isinstance(value, str) or not value for value in strings):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(set(strings)) != len(strings):
        raise ValueError(f"{label} must be unique")
    return strings


def _matrix(values, name, rows):
    if issparse(values):
        raise ValueError(f"View {name!r} must be dense")
    raw = np.asarray(values)
    if raw.ndim != 2 or raw.shape[1] == 0 or raw.shape[0] != rows:
        raise ValueError(f"View {name!r} must have shape ({rows}, d) with d >= 1")
    if raw.dtype.kind not in "biuf":
        raise ValueError(f"View {name!r} must contain real numeric features")
    if raw.dtype.kind in "iu" and (raw.max() > 2**53 or (raw.dtype.kind == "i" and raw.min() < -(2**53))):
        raise ValueError(f"View {name!r} contains integers outside the exact float64 range")
    with np.errstate(over="ignore"):
        matrix = np.array(raw, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(matrix).all():
        raise ValueError(f"View {name!r} must contain finite float64 features")
    matrix.flags.writeable = False
    return matrix


def make_input(views, sample_ids, view_names=None):
    ids = _strings(sample_ids, "Sample IDs")
    if len(ids) < 2:
        raise ValueError("Provide at least two sample IDs")
    if isinstance(views, np.ndarray):
        raise ValueError("Pass a sequence of view matrices, such as [x1, x2]")
    try:
        matrices = tuple(views)
    except TypeError as error:
        raise ValueError("Pass a sequence of view matrices, such as [x1, x2]") from error
    if len(matrices) < 2:
        raise ValueError("Provide at least two complete views")
    names = tuple(f"view_{index}" for index in range(len(matrices))) if view_names is None else _strings(
        view_names, "View names"
    )
    if len(names) != len(matrices):
        raise ValueError("Provide one name per view")
    return AlgorithmInput(ids, tuple(
        View(name, _matrix(matrix, name, len(ids))) for name, matrix in zip(names, matrices, strict=True)
    ))
