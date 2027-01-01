"""Goodness-of-fit measures backed by corehydropy.gof_test."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro


def kolmogorov_smirnov(sample: Any, distribution: Any, data_is_sorted: bool = False) -> float:
    record_corehydro("goodness_of_fit.kolmogorov_smirnov")
    x = np.asarray(sample, dtype=np.float64).ravel()
    return float(ch.gof_test(x, distribution._ch, test="ks", data_is_sorted=bool(data_is_sorted)))
