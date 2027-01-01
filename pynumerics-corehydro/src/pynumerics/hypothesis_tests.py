"""Hypothesis tests backed by corehydropy.hypothesis_test."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro


def _pvalue(res: Any) -> float:
    if isinstance(res, dict):
        if "p_value" in res:
            return float(res["p_value"])
        if "statistic" in res:
            return float(res["statistic"])
    return float(res)


def ljung_box_test(sample: Any, lag_max: int | None = None) -> float:
    record_corehydro("hypothesis_tests.ljung_box_test")
    kw = {"lag_max": int(lag_max)} if lag_max is not None else {}
    return _pvalue(ch.hypothesis_test(np.asarray(sample, dtype=np.float64).ravel(), method="ljung_box", **kw))


def mann_kendall_test(sample: Any) -> float:
    record_corehydro("hypothesis_tests.mann_kendall_test")
    return _pvalue(ch.hypothesis_test(np.asarray(sample, dtype=np.float64).ravel(), method="mann_kendall"))


def mann_whitney_test(sample1: Any, sample2: Any) -> float:
    record_corehydro("hypothesis_tests.mann_whitney_test")
    return _pvalue(
        ch.hypothesis_test(
            np.asarray(sample1, dtype=np.float64).ravel(),
            np.asarray(sample2, dtype=np.float64).ravel(),
            method="mann_whitney",
        )
    )


def wald_wolfowitz_test(sample: Any) -> float:
    record_corehydro("hypothesis_tests.wald_wolfowitz_test")
    return _pvalue(ch.hypothesis_test(np.asarray(sample, dtype=np.float64).ravel(), method="wald_wolfowitz"))


def two_sample_kolmogorov_smirnov(sample1: Any, sample2: Any, data_is_sorted: bool = False) -> float:
    record_corehydro("hypothesis_tests.two_sample_kolmogorov_smirnov")
    x1 = np.asarray(sample1, dtype=np.float64).ravel()
    x2 = np.asarray(sample2, dtype=np.float64).ravel()
    res = ch.hypothesis_test(x1, x2, method="two_sample_ks")
    return float(res["statistic"] if isinstance(res, dict) else res)
