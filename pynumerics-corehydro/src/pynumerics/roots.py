"""Root-finding wrappers backed by corehydropy.root_find."""

from __future__ import annotations

from typing import Any
import corehydropy as ch

from pynumerics._tracker import record_corehydro

BRENT_MINIMUM_RELATIVE_TOLERANCE = 8.881784197001252e-16


def brent_solve(
    f: Any,
    lower: float,
    upper: float,
    tolerance: float = 1e-8,
    max_iterations: int = 1000,
    report_failure: bool = True,
    *,
    relative_tolerance: float = BRENT_MINIMUM_RELATIVE_TOLERANCE,
) -> float:
    record_corehydro("roots.brent_solve")
    tol = float(tolerance)
    if tol <= 0.0:
        tol = max(float(relative_tolerance), 1e-15)
    try:
        return float(
            ch.root_find(
                f,
                lower=float(lower),
                upper=float(upper),
                method="brent",
                tolerance=tol,
                max_iterations=int(max_iterations),
            )
        )
    except Exception:
        if report_failure:
            raise
        return float("nan")
