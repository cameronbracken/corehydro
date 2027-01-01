"""BootstrapAnalysis and UncertaintyAnalysisResults backed 100% by native corehydropy C++ handles."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
from corehydropy import _core

from pynumerics._tracker import record_corehydro
from pynumerics.distributions import UnivariateDistribution, create_distribution, _est_method_token
from pynumerics.enums import EstimationMethod


def _to_handle(d: UnivariateDistribution | None) -> _core.DistributionHandle | None:
    if d is None:
        return None
    if hasattr(d, "_handle") and d._handle is not None:
        return d._handle
    return _core.DistributionHandle.from_spec(d._ch.to_json())


class UncertaintyAnalysisResults:
    def __init__(self) -> None:
        self._res = _core.UncertaintyAnalysisResultsHandle()
        self._mode_curve: np.ndarray | None = None
        self._confidence_intervals: np.ndarray | None = None
        self._mean_curve: np.ndarray | None = None
        self._parent: UnivariateDistribution | None = None
        self._parameter_sets: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def mode_curve(self) -> np.ndarray | None:
        return self._mode_curve

    @property
    def confidence_intervals(self) -> np.ndarray | None:
        return self._confidence_intervals

    @property
    def mean_curve(self) -> np.ndarray | None:
        return self._mean_curve

    @property
    def parent_distribution(self) -> UnivariateDistribution | None:
        return self._parent

    @property
    def parameter_sets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        return self._parameter_sets

    def process_mode_curve(self, parent: UnivariateDistribution, probabilities: Any) -> np.ndarray:
        record_corehydro("bootstrap.UAR.process_mode_curve")
        probs = [float(p) for p in np.asarray(probabilities, dtype=np.float64).ravel()]
        self._parent = parent
        self._res.process_mode_curve(_to_handle(parent), probs)
        self._mode_curve = np.asarray(self._res.mode_curve, dtype=np.float64)
        return self._mode_curve

    def process_confidence_intervals(
        self,
        sampled: Sequence[UnivariateDistribution | None],
        probabilities: Any,
        alpha: float = 0.1,
    ) -> np.ndarray:
        record_corehydro("bootstrap.UAR.process_confidence_intervals")
        probs = [float(p) for p in np.asarray(probabilities, dtype=np.float64).ravel()]
        handles = [_to_handle(d) for d in sampled]
        self._res.process_confidence_intervals(handles, probs, float(alpha))
        self._confidence_intervals = np.asarray(self._res.confidence_intervals, dtype=np.float64)
        return self._confidence_intervals

    def process_mean_curve(
        self,
        sampled: Sequence[UnivariateDistribution | None],
        probabilities: Any,
        min_probability: float = 0.001,
        max_probability: float = 1.0 - 1e-9,
        *,
        weights: Any = None,
    ) -> np.ndarray:
        record_corehydro("bootstrap.UAR.process_mean_curve")
        probs = [float(p) for p in np.asarray(probabilities, dtype=np.float64).ravel()]
        handles = [_to_handle(d) for d in sampled]
        if weights is not None:
            w = [float(v) for v in np.asarray(weights, dtype=np.float64).ravel()]
            self._res.process_mean_curve_weighted(handles, probs, w, float(min_probability), float(max_probability))
        else:
            self._res.process_mean_curve(handles, probs, float(min_probability), float(max_probability))
        self._mean_curve = np.asarray(self._res.mean_curve, dtype=np.float64)
        return self._mean_curve

    @classmethod
    def from_ensemble(
        cls,
        parent: UnivariateDistribution,
        sampled: Sequence[UnivariateDistribution | None],
        probabilities: Any,
        alpha: float = 0.1,
        min_probability: float = 0.001,
        max_probability: float = 1.0 - 1e-9,
    ) -> UncertaintyAnalysisResults:
        obj = cls()
        obj._parent = parent
        obj.process_mode_curve(parent, probabilities)
        obj.process_confidence_intervals(sampled, probabilities, alpha)
        obj.process_mean_curve(sampled, probabilities, min_probability, max_probability)
        return obj


class BootstrapAnalysis:
    def __init__(
        self,
        distribution: UnivariateDistribution,
        method: EstimationMethod | str,
        sample_size: int,
        replications: int = 1000,
        prng_seed: int = 12345,
    ) -> None:
        record_corehydro("bootstrap.BootstrapAnalysis")
        self._dist = distribution.clone()
        self._method = EstimationMethod(method)
        self._ba = _core.BootstrapAnalysisHandle(
            _to_handle(self._dist),
            _est_method_token(self._method),
            int(sample_size),
            int(replications),
            int(prng_seed),
        )
        self._cached_handles: list[_core.DistributionHandle | None] | None = None
        self._cached_members: list[UnivariateDistribution | None] | None = None

    @property
    def failed_replications(self) -> int:
        return int(self._ba.failed_replications)

    def _handles(self) -> list[_core.DistributionHandle | None]:
        if self._cached_handles is None:
            self._cached_handles = self._ba.distributions()
        return self._cached_handles

    def members(self) -> list[UnivariateDistribution | None]:
        if self._cached_members is not None:
            return self._cached_members
        record_corehydro("bootstrap.BootstrapAnalysis.members")
        out: list[UnivariateDistribution | None] = []
        for h in self._handles():
            if h is None:
                out.append(None)
            else:
                out.append(create_distribution(h.family, h.parameters))
        self._cached_members = out
        return out

    def distributions(self) -> list[UnivariateDistribution | None]:
        return self.members()

    def parameters(self) -> np.ndarray:
        record_corehydro("bootstrap.BootstrapAnalysis.parameters")
        return np.asarray(self._ba.parameters(self._handles()), dtype=np.float64)

    def quantiles(self, probabilities: Any) -> np.ndarray:
        record_corehydro("bootstrap.BootstrapAnalysis.quantiles")
        probs = [float(p) for p in np.asarray(probabilities, dtype=np.float64).ravel()]
        return np.asarray(self._ba.quantiles(probs, self._handles()), dtype=np.float64)

    def estimate(self, probabilities: Any, alpha: float = 0.1) -> UncertaintyAnalysisResults:
        record_corehydro("bootstrap.BootstrapAnalysis.estimate")
        probs = [float(p) for p in np.asarray(probabilities, dtype=np.float64).ravel()]
        res_h = self._ba.estimate(probs, float(alpha), True, self._handles())
        obj = UncertaintyAnalysisResults()
        obj._res = res_h
        obj._parent = self._dist
        obj._mode_curve = np.asarray(res_h.mode_curve, dtype=np.float64)
        obj._mean_curve = np.asarray(res_h.mean_curve, dtype=np.float64)
        obj._confidence_intervals = np.asarray(res_h.confidence_intervals, dtype=np.float64)
        return obj
