"""Numerical integration wrappers backed by corehydropy.quadrature."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics.enums import NetEnum


class IntegrationStatus(NetEnum):
    NONE = "None"
    SUCCESS = "Success"
    MAXIMUM_ITERATIONS_REACHED = "MaximumIterationsReached"
    MAXIMUM_FUNCTION_EVALUATIONS_REACHED = "MaximumFunctionEvaluationsReached"
    FAILURE = "Failure"


class AdaptiveGaussKronrodMethod(NetEnum):
    GAUSS_KRONROD_15 = "GaussKronrod15"
    GAUSS_KRONROD_21 = "GaussKronrod21"
    GAUSS_KRONROD_31 = "GaussKronrod31"
    GAUSS_KRONROD_41 = "GaussKronrod41"
    GAUSS_KRONROD_51 = "GaussKronrod51"
    GAUSS_KRONROD_61 = "GaussKronrod61"


@dataclass(frozen=True, slots=True)
class IntegrationResult:
    value: float
    standard_error: float
    iterations: int
    function_evaluations: int
    status: IntegrationStatus


def integrate_adaptive_gauss_kronrod(
    f: Any,
    a: float,
    b: float,
    *,
    absolute_tolerance: float = 1e-8,
    relative_tolerance: float = 1e-8,
    max_function_evaluations: int = 10000,
    method: Any = None,
    **kwargs: Any,
) -> IntegrationResult:
    record_corehydro("integration.integrate_adaptive_gauss_kronrod")
    abs_tol = float(absolute_tolerance)
    if abs_tol <= 0.0:
        abs_tol = 1e-15
    rel_tol = float(relative_tolerance)
    if rel_tol <= 0.0:
        rel_tol = 1e-15
    kw: dict[str, Any] = {
        "method": "gauss_kronrod",
        "absolute_tolerance": abs_tol,
        "relative_tolerance": rel_tol,
        "max_function_evaluations": int(max_function_evaluations),
    }
    res = ch.quadrature(f, float(a), float(b), **kw)
    status = IntegrationStatus(res.status) if res.status else IntegrationStatus.SUCCESS
    return IntegrationResult(
        value=float(res),
        standard_error=float(res.standard_error) if res.standard_error is not None else float("nan"),
        iterations=0,
        function_evaluations=int(res.function_evaluations) if res.function_evaluations is not None else 0,
        status=status,
    )
