"""Zero-copy NumPy pass-throughs replacing .NET array marshaling."""

from __future__ import annotations

from typing import Any
import numpy as np


def to_net_doubles(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


def to_numpy_doubles(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def to_net_matrix(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


def to_numpy_matrix(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def to_net_ints(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.int32)


def to_numpy_ints(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.int32)
