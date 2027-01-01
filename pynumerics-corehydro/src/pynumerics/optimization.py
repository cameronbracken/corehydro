"""Optimization wrappers backed by corehydropy.optim_minimize / optim_maximize."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics.enums import NetEnum


class OptimizationStatus(NetEnum):
    NONE = "None"
    SUCCESS = "Success"
    CONVERGED = "Converged"
    MAXIMUM_ITERATIONS_REACHED = "MaximumIterationsReached"
    MAXIMUM_FUNCTION_EVALUATIONS_REACHED = "MaximumFunctionEvaluationsReached"
    FAILURE = "Failure"


@dataclass
class OptimizationResult:
    parameters: np.ndarray
    value: float
    iterations: int
    function_evaluations: int
    status: Any
    maximized: bool = False
    hessian: np.ndarray | None = None

    @property
    def best_value(self) -> float:
        return self.value

    @property
    def best_parameters(self) -> np.ndarray:
        return self.parameters


def _to_result(res: ch.OptimResult, maximized: bool) -> OptimizationResult:
    try:
        status = OptimizationStatus(res.status)
    except Exception:
        status = res.status
    return OptimizationResult(
        parameters=np.asarray(res.parameters, dtype=np.float64),
        value=float(res.value),
        iterations=int(res.iterations),
        function_evaluations=int(res.function_evaluations),
        status=status,
        maximized=maximized,
        hessian=res.hessian,
    )


class BrentSearch:
    def __init__(self, objective: Any, lower_bound: float, upper_bound: float, **settings: Any) -> None:
        self._objective = objective
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        self._settings = dict(settings)
        self._last: OptimizationResult | None = None

    def _control(self) -> dict[str, Any]:
        allowed = {
            "max_iterations", "absolute_tolerance", "relative_tolerance",
            "max_function_evaluations", "report_failure", "compute_hessian",
        }
        return {k: v for k, v in self._settings.items() if k in allowed and v is not None}

    def _fn(self, params: np.ndarray) -> float:
        return float(self._objective(float(np.ravel(params)[0])))

    def minimize(self) -> OptimizationResult:
        record_corehydro("optimization.BrentSearch.minimize")
        res = ch.optim_minimize(
            self._fn,
            lower=[self.lower_bound],
            upper=[self.upper_bound],
            method="brent",
            control=self._control(),
        )
        self._last = _to_result(res, False)
        return self._last

    def maximize(self) -> OptimizationResult:
        record_corehydro("optimization.BrentSearch.maximize")
        res = ch.optim_maximize(
            self._fn,
            lower=[self.lower_bound],
            upper=[self.upper_bound],
            method="brent",
            control=self._control(),
        )
        self._last = _to_result(res, True)
        return self._last


class NelderMead:
    def __init__(
        self,
        objective: Any,
        initial_values: Any,
        lower_bounds: Any,
        upper_bounds: Any,
        **settings: Any,
    ) -> None:
        self._objective = objective
        self.initial_values = np.asarray(initial_values, dtype=np.float64).ravel()
        self.lower_bounds = np.asarray(lower_bounds, dtype=np.float64).ravel()
        self.upper_bounds = np.asarray(upper_bounds, dtype=np.float64).ravel()
        self._settings = dict(settings)
        self._last: OptimizationResult | None = None

    def _control(self) -> dict[str, Any]:
        allowed = {"max_iterations", "absolute_tolerance", "relative_tolerance"}
        return {k: v for k, v in self._settings.items() if k in allowed and v is not None}

    def _fn(self, params: np.ndarray) -> float:
        return float(self._objective(np.asarray(params, dtype=np.float64)))

    def minimize(self) -> OptimizationResult:
        record_corehydro("optimization.NelderMead.minimize")
        res = ch.optim_minimize(
            self._fn,
            initial=self.initial_values,
            lower=self.lower_bounds,
            upper=self.upper_bounds,
            method="nelder_mead",
            control=self._control(),
        )
        self._last = _to_result(res, False)
        return self._last

    def maximize(self) -> OptimizationResult:
        record_corehydro("optimization.NelderMead.maximize")
        res = ch.optim_maximize(
            self._fn,
            initial=self.initial_values,
            lower=self.lower_bounds,
            upper=self.upper_bounds,
            method="nelder_mead",
            control=self._control(),
        )
        self._last = _to_result(res, True)
        return self._last
