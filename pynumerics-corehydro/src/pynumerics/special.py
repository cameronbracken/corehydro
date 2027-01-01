"""Special functions backed 100% by corehydropy C++ core (zero SciPy)."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch
from corehydropy import _core

from pynumerics._tracker import record_corehydro
from pynumerics._util import is_scalar_input


def gamma_max() -> float:
    record_corehydro("special.gamma_max")
    return float(_core.gamma_max())


def log_beta(a: Any, b: Any) -> Any:
    record_corehydro("special.log_beta")
    scalar = is_scalar_input(a) and is_scalar_input(b)
    aa, bb = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    out = np.asarray(ch.beta_log(aa.ravel(), bb.ravel()), dtype=np.float64).reshape(aa.shape)
    return float(out.item()) if scalar else out


def gamma_function(x: Any) -> Any:
    record_corehydro("special.gamma_function")
    scalar = is_scalar_input(x)
    xa = np.atleast_1d(np.asarray(x, dtype=np.float64))
    out = np.asarray(ch.gamma_func(xa.ravel()), dtype=np.float64).reshape(xa.shape)
    return float(out.item()) if scalar else out


def log_gamma(x: Any) -> Any:
    record_corehydro("special.log_gamma")
    scalar = is_scalar_input(x)
    xa = np.atleast_1d(np.asarray(x, dtype=np.float64))
    out = np.asarray(ch.log_gamma(xa.ravel()), dtype=np.float64).reshape(xa.shape)
    return float(out.item()) if scalar else out


def inverse_lower_incomplete_gamma(a: Any, p: Any) -> Any:
    record_corehydro("special.inverse_lower_incomplete_gamma")
    scalar = is_scalar_input(a) and is_scalar_input(p)
    aa, pp = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(p, dtype=np.float64))
    out = np.asarray(ch.inverse_lower_incomplete_gamma(aa.ravel(), pp.ravel()), dtype=np.float64).reshape(aa.shape)
    return float(out.item()) if scalar else out


def beta_incomplete(a: Any, b: Any, x: Any) -> Any:
    record_corehydro("special.beta_incomplete")
    scalar = is_scalar_input(a) and is_scalar_input(b) and is_scalar_input(x)
    aa, bb, xx = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(x, dtype=np.float64),
    )
    out = np.asarray(ch.beta_incomplete(aa.ravel(), bb.ravel(), xx.ravel()), dtype=np.float64).reshape(aa.shape)
    return float(out.item()) if scalar else out


def beta_incomplete_inverse(a: Any, b: Any, p: Any) -> Any:
    record_corehydro("special.beta_incomplete_inverse")
    scalar = is_scalar_input(a) and is_scalar_input(b) and is_scalar_input(p)
    aa, bb, pp = np.broadcast_arrays(
        np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64),
        np.asarray(p, dtype=np.float64),
    )
    out = np.asarray(ch.beta_incomplete_inverse(aa.ravel(), bb.ravel(), pp.ravel()), dtype=np.float64).reshape(aa.shape)
    return float(out.item()) if scalar else out
