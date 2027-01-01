"""Statistics wrappers backed by corehydropy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
import numpy as np
import corehydropy as ch
from corehydropy.toolbox import _toolbox_run

from pynumerics._tracker import record_corehydro, record_fallback
from pynumerics._util import is_scalar_input
from pynumerics.enums import AutocorrelationType, PlottingPosition, WeightType


def _pp_name(kind: PlottingPosition | str) -> str:
    p = PlottingPosition(kind)
    return {
        PlottingPosition.WEIBULL: "weibull",
        PlottingPosition.MEDIAN: "median",
        PlottingPosition.BLOM: "blom",
        PlottingPosition.CUNNANE: "cunnane",
        PlottingPosition.GRINGORTEN: "gringorten",
        PlottingPosition.HAZEN: "hazen",
        PlottingPosition.KAPLAN_MEIER: "kaplan_meier",
    }[p]


def mean(data: Any, weights: Any = None) -> float:
    x = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        return math.nan
    if weights is None:
        record_corehydro("statistics.mean")
        if np.all(np.isfinite(x)):
            return float(ch.column_statistics(x.reshape(-1, 1), stat="mean")[0])
        return float(ch.summary_statistics(x)["mean"])
    record_corehydro("statistics.mean_weighted")
    return float(ch.weighted_mean(x, np.asarray(weights, dtype=np.float64).ravel()))


def variance(data: Any, weights: Any = None, weight_type: WeightType | str = WeightType.RELIABILITY) -> float:
    x = np.asarray(data, dtype=np.float64).ravel()
    if x.size < 2:
        return math.nan
    if weights is None:
        record_corehydro("statistics.variance")
        if np.all(np.isfinite(x)):
            return float(ch.column_statistics(x.reshape(-1, 1), stat="variance")[0])
        return float(ch.summary_statistics(x)["variance"])
    record_corehydro("statistics.variance_weighted")
    wt = WeightType(weight_type).value.lower()
    return float(ch.weighted_variance(x, np.asarray(weights, dtype=np.float64).ravel(), weight_type=wt))


def standard_deviation(
    data: Any,
    weights: Any = None,
    weight_type: WeightType | str = WeightType.RELIABILITY,
) -> float:
    if weights is None:
        record_corehydro("statistics.standard_deviation")
        x = np.asarray(data, dtype=np.float64).ravel()
        if x.size < 2:
            return math.nan
        if np.all(np.isfinite(x)):
            return float(ch.column_statistics(x.reshape(-1, 1), stat="sd")[0])
        return float(ch.summary_statistics(x)["sd"])
    record_corehydro("statistics.standard_deviation_weighted")
    wt = WeightType(weight_type).value.lower()
    return float(ch.weighted_sd(np.asarray(data, dtype=np.float64).ravel(), np.asarray(weights, dtype=np.float64).ravel(), weight_type=wt))


def skewness(
    data: Any,
    weights: Any = None,
    weight_type: WeightType | str = WeightType.RELIABILITY,
) -> float:
    x = np.asarray(data, dtype=np.float64).ravel()
    if weights is None:
        record_corehydro("statistics.skewness")
        if x.size < 3:
            return math.nan
        return float(ch.summary_statistics(x)["skewness"])
    record_corehydro("statistics.skewness_weighted")
    wt = WeightType(weight_type).value.lower()
    return float(ch.weighted_skewness(x, np.asarray(weights, dtype=np.float64).ravel(), weight_type=wt))


def kurtosis(
    data: Any,
    weights: Any = None,
    weight_type: WeightType | str = WeightType.RELIABILITY,
) -> float:
    x = np.asarray(data, dtype=np.float64).ravel()
    if weights is None:
        record_corehydro("statistics.kurtosis")
        if x.size < 4:
            return math.nan
        return float(ch.summary_statistics(x)["kurtosis"])
    record_corehydro("statistics.kurtosis_weighted")
    wt = WeightType(weight_type).value.lower()
    return float(ch.weighted_kurtosis(x, np.asarray(weights, dtype=np.float64).ravel(), weight_type=wt))


def linear_moments(data: Any, nmom: int | None = None) -> np.ndarray:
    record_corehydro("statistics.linear_moments")
    x = np.asarray(data, dtype=np.float64).ravel()
    res = ch.l_moments(x, nmom=nmom)
    if isinstance(res, dict):
        return np.array(list(res.values()), dtype=np.float64)
    return np.asarray(res, dtype=np.float64)


def ranks(data: Any) -> np.ndarray:
    record_corehydro("statistics.ranks")
    return np.asarray(ch.ranks(np.asarray(data, dtype=np.float64).ravel()), dtype=np.float64)


def percentile(data: Any, p: Any, weights: Any = None, data_is_sorted: bool = False) -> Any:
    x = np.asarray(data, dtype=np.float64).ravel()
    scalar = is_scalar_input(p)
    probs = np.atleast_1d(np.asarray(p, dtype=np.float64))
    if isinstance(weights, (bool, np.bool_)):
        data_is_sorted = bool(weights)
        weights = None
    record_corehydro("statistics.percentile" if weights is None else "statistics.percentile_weighted")
    w_arg = None if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    out = ch.percentile(x, probs.ravel(), sorted=bool(data_is_sorted), weights=w_arg)
    arr = np.asarray(out, dtype=np.float64)
    return float(arr[0]) if scalar else arr.reshape(probs.shape)


def plotting_position_percentile(
    data: Any,
    p: Any,
    kind: PlottingPosition | str = PlottingPosition.WEIBULL,
    weights: Any = None,
    data_is_sorted: bool = False,
) -> Any:
    record_corehydro("statistics.plotting_position_percentile")
    x = np.asarray(data, dtype=np.float64).ravel()
    scalar = is_scalar_input(p)
    probs = np.atleast_1d(np.asarray(p, dtype=np.float64))
    pp = _pp_name(kind)
    data_args = [x, probs.ravel()] if weights is None else [x, probs.ravel(), np.asarray(weights, dtype=np.float64).ravel()]
    r = _toolbox_run(
        "statistics",
        "plotting_position_percentile",
        data_args,
        {"plotting_position": pp, "sorted": bool(data_is_sorted)},
    )
    arr = np.asarray(r["values"], dtype=np.float64)
    return float(arr[0]) if scalar else arr.reshape(probs.shape)


def plotting_positions(n: int, kind: PlottingPosition | str | float = PlottingPosition.WEIBULL) -> np.ndarray:
    record_corehydro("statistics.plotting_positions")
    if isinstance(kind, (int, float)) and not isinstance(kind, bool):
        return np.asarray(ch.plotting_positions(int(n), alpha=float(kind)), dtype=np.float64)
    return np.asarray(ch.plotting_positions(int(n), method=_pp_name(kind)), dtype=np.float64)


def weighted_plotting_positions(
    weights: Any,
    kind: PlottingPosition | str | float = PlottingPosition.WEIBULL,
) -> np.ndarray:
    record_corehydro("statistics.weighted_plotting_positions")
    w = np.asarray(weights, dtype=np.float64).ravel()
    if isinstance(kind, (int, float)) and not isinstance(kind, bool):
        return np.asarray(ch.weighted_plotting_positions(w, alpha=float(kind)), dtype=np.float64)
    return np.asarray(ch.weighted_plotting_positions(w, method=_pp_name(kind)), dtype=np.float64)


def effective_sample_size(weights: Any) -> float:
    record_corehydro("statistics.effective_sample_size")
    return float(ch.effective_sample_size(np.asarray(weights, dtype=np.float64).ravel()))


def wilson_score_interval(successes: float, trials: float, confidence_level: float = 0.95) -> tuple[float, float]:
    record_corehydro("statistics.wilson_score_interval")
    try:
        res = ch.wilson_score_interval(float(successes), float(trials), confidence_level=float(confidence_level))
    except IndexError as exc:
        raise ValueError(str(exc)) from exc
    if isinstance(res, dict):
        return float(res["lower"]), float(res["upper"])
    return float(res[0]), float(res[1])


def kendalls_tau(x: Any, y: Any) -> float:
    record_corehydro("statistics.kendalls_tau")
    return float(ch.correlation(np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel(), method="kendall"))


def pearson(x: Any, y: Any = None) -> Any:
    record_corehydro("statistics.pearson")
    if y is not None:
        return float(ch.correlation(np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel(), method="pearson"))
    arr = np.asarray(x, dtype=np.float64)
    # pynumerics.statistics.pearson(matrix) returns correlation matrix across columns
    cols = [arr[:, j] for j in range(arr.shape[1])]
    r = _toolbox_run("correlation", "pearson_matrix", cols, {})
    return np.asarray(r["values"], dtype=np.float64).reshape(arr.shape[1], arr.shape[1])


def autocorrelation(
    data: Any,
    max_lag: int | None = None,
    kind: AutocorrelationType | str = AutocorrelationType.CORRELATION,
    centered: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    record_corehydro("statistics.autocorrelation")
    x = np.asarray(data, dtype=np.float64).ravel()
    k = AutocorrelationType(kind).value.lower()
    if max_lag is not None:
        if isinstance(max_lag, bool):
            raise ValueError("max_lag must be an integer, not bool.")
        ml = int(max_lag)
        if ml < 1 or ml >= x.size:
            raise ValueError(f"max_lag must be between 1 and {x.size - 1}; got {ml}.")
    else:
        ml = None
    res = ch.autocorrelation(x, max_lag=ml, type=k, centered=bool(centered))
    return np.asarray(res["lag"], dtype=np.float64), np.asarray(res["value"], dtype=np.float64)


def _unpack_col_stat(res: Any) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(res, dict):
        return np.asarray(res["values"], dtype=np.float64), np.asarray(res["excluded"], dtype=np.int64)
    arr = np.asarray(res, dtype=np.float64)
    return arr, np.zeros(arr.shape[-1], dtype=np.int64)


def column_means(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    record_corehydro("statistics.column_means")
    return _unpack_col_stat(ch.column_statistics(np.asarray(matrix, dtype=np.float64), stat="mean", include_excluded=True))


def column_standard_deviations(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    record_corehydro("statistics.column_standard_deviations")
    return _unpack_col_stat(ch.column_statistics(np.asarray(matrix, dtype=np.float64), stat="sd", include_excluded=True))


def column_percentiles(
    matrix: Any,
    p: Any,
    kind: PlottingPosition | str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    record_corehydro("statistics.column_percentiles")
    pp = None if kind is None else _pp_name(kind)
    scalar_p = is_scalar_input(p)
    vals, excl = _unpack_col_stat(
        ch.column_statistics(
            np.asarray(matrix, dtype=np.float64),
            stat="percentile",
            p=p,
            plotting_position=pp,
            include_excluded=True,
        )
    )
    if scalar_p and vals.ndim == 2 and vals.shape[0] == 1:
        vals = vals[0]
    return vals, excl


def column_linear_moments(matrix: Any, nmom: int = 4) -> tuple[np.ndarray, np.ndarray]:
    record_corehydro("statistics.column_linear_moments")
    return _unpack_col_stat(
        ch.column_statistics(
            np.asarray(matrix, dtype=np.float64),
            stat="l_moments",
            nmom=int(nmom),
            include_excluded=True,
        )
    )


@dataclass
class HistogramBin:
    lower_bound: float
    upper_bound: float
    frequency: int


class Histogram:
    def __init__(self, data: Any, bins: int | None = None) -> None:
        record_corehydro("statistics.Histogram")
        x = np.asarray(data, dtype=np.float64).ravel()
        res = ch.histogram(x, bins=bins)
        self._res = res
        self._lower = np.asarray(res["lower"], dtype=np.float64)
        self._upper = np.asarray(res["upper"], dtype=np.float64)
        self._freq = np.asarray(res["frequency"], dtype=np.int64)

    def bins(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._lower.copy(), self._upper.copy(), self._freq.copy()

    @property
    def lower_bounds(self) -> np.ndarray:
        return self._lower.copy()

    @property
    def upper_bounds(self) -> np.ndarray:
        return self._upper.copy()

    @property
    def frequencies(self) -> np.ndarray:
        return self._freq.copy()

    @property
    def bin_width(self) -> float:
        return float(self._upper[0] - self._lower[0]) if self._lower.size else math.nan
