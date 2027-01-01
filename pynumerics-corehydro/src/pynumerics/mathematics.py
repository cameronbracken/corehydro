"""Mathematics utilities backed 100% by corehydropy C++ core."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics._util import is_scalar_input


def expm1(x: Any) -> Any:
    record_corehydro("mathematics.expm1")
    scalar = is_scalar_input(x)
    out = ch.expm1_accurate(np.atleast_1d(np.asarray(x, dtype=np.float64)))
    return float(out[0]) if scalar else np.asarray(out, dtype=np.float64).reshape(np.shape(x))


def log1p(x: Any) -> Any:
    record_corehydro("mathematics.log1p")
    scalar = is_scalar_input(x)
    out = ch.log1p_accurate(np.atleast_1d(np.asarray(x, dtype=np.float64)))
    return float(out[0]) if scalar else np.asarray(out, dtype=np.float64).reshape(np.shape(x))


def log_sum_exp(values: Any, v: Any = None, *, axis: int | None = None) -> Any:
    record_corehydro("mathematics.log_sum_exp")
    if v is not None:
        return float(ch.log_sum_exp([float(values), float(v)]))
    arr = np.asarray(values, dtype=np.float64)
    if axis is None:
        return float(ch.log_sum_exp(arr.ravel()))
    ax = int(axis)
    if ax < 0:
        ax += arr.ndim
    return np.asarray(ch.log_sum_exp(arr, axis=ax), dtype=np.float64)


def compensated_sum(values: Any, *, kahan: bool = False) -> float:
    record_corehydro("mathematics.compensated_sum")
    return float(ch.compensated_sum(np.asarray(values, dtype=np.float64).ravel(), kahan=kahan))


def compensated_cumulative_sum(values: Any, kahan: bool = False) -> np.ndarray:
    record_corehydro("mathematics.compensated_cumulative_sum")
    return np.asarray(ch.compensated_cumulative_sum(np.asarray(values, dtype=np.float64).ravel(), kahan=kahan), dtype=np.float64)
