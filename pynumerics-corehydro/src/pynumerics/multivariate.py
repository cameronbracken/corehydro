"""Multivariate distributions backed 100% by native corehydropy C++ handles."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch
from corehydropy import _core

from pynumerics._tracker import record_corehydro
from pynumerics._util import is_scalar_input


class MultivariateDistribution:
    def __init__(self, dist: ch.MultivariateDistribution) -> None:
        self._ch = dist

    @property
    def dimension(self) -> int:
        return int(self._ch.dimension())

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self._ch.mean(), dtype=np.float64)

    @property
    def variance(self) -> np.ndarray:
        return np.asarray(self._ch.variance(), dtype=np.float64)

    def covariance_matrix(self) -> np.ndarray:
        return np.asarray(self._ch.covariance(), dtype=np.float64)

    def pdf(self, x: Any) -> float:
        record_corehydro("multivariate.pdf")
        return float(self._ch.pdf(x))

    def log_pdf(self, x: Any) -> float:
        record_corehydro("multivariate.log_pdf")
        return float(self._ch.log_pdf(x))

    def cdf(self, x: Any) -> float:
        record_corehydro("multivariate.cdf")
        return float(self._ch.cdf(x))

    def inverse_cdf(self, p: Any) -> np.ndarray:
        record_corehydro("multivariate.inverse_cdf")
        arr = np.asarray(p, dtype=np.float64)
        if arr.ndim == 2:
            return np.vstack([self._ch.inverse_cdf(row) for row in arr])
        return np.asarray(self._ch.inverse_cdf(arr), dtype=np.float64)

    def generate_random_values(self, sample_size: int, seed: int = -1) -> np.ndarray:
        record_corehydro("multivariate.random")
        s = None if seed is None or int(seed) < 0 else int(seed)
        return np.asarray(self._ch.random(int(sample_size), seed=s), dtype=np.float64)

    def latin_hypercube_random_values(self, sample_size: int, seed: int) -> np.ndarray:
        record_corehydro("multivariate.random_lhs")
        res = self._ch._run("random_lhs", [int(sample_size), int(seed)])
        d = self.dimension
        return np.asarray(res["values"], dtype=np.float64).reshape(int(sample_size), d)


class MultivariateNormal(MultivariateDistribution):
    def __init__(self, mean: Any, covariance: Any) -> None:
        record_corehydro("multivariate.MultivariateNormal")
        m = np.asarray(mean, dtype=np.float64).ravel().tolist()
        c = np.asarray(covariance, dtype=np.float64).tolist()
        self._handle = _core.MultivariateNormalHandle(m, c)
        self._ch = ch.mvdist_normal(np.asarray(mean, dtype=np.float64), np.asarray(covariance, dtype=np.float64))

    @property
    def dimension(self) -> int:
        return int(self._handle.dimension)

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self._handle.mean, dtype=np.float64)

    def covariance_matrix(self) -> np.ndarray:
        return np.asarray(self._handle.covariance, dtype=np.float64)

    def pdf(self, x: Any) -> float:
        return float(self._handle.pdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def log_pdf(self, x: Any) -> float:
        return float(self._handle.log_pdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def cdf(self, x: Any) -> float:
        return float(self._handle.cdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def generate_random_values(self, sample_size: int, seed: int = -1) -> np.ndarray:
        s = -1 if seed is None else int(seed)
        return np.asarray(self._handle.generate_random_values(int(sample_size), s), dtype=np.float64)

    def latin_hypercube_random_values(self, sample_size: int, seed: int) -> np.ndarray:
        return np.asarray(self._handle.latin_hypercube_random_values(int(sample_size), int(seed)), dtype=np.float64)


class MultivariateStudentT(MultivariateDistribution):
    def __init__(self, location: Any, scale: Any, degrees_of_freedom: float) -> None:
        record_corehydro("multivariate.MultivariateStudentT")
        # Accept either (df, loc, scale) or (loc, scale, df) depending on caller
        if is_scalar_input(location) and not is_scalar_input(degrees_of_freedom):
            df_val, loc_arr, scale_arr = float(location), np.asarray(scale, dtype=np.float64), np.asarray(degrees_of_freedom, dtype=np.float64)
        else:
            loc_arr, scale_arr, df_val = np.asarray(location, dtype=np.float64), np.asarray(scale, dtype=np.float64), float(degrees_of_freedom)
        self._handle = _core.MultivariateStudentTHandle(df_val, loc_arr.ravel().tolist(), scale_arr.tolist())
        self._ch = ch.mvdist_student_t(df_val, loc_arr, scale_arr)

    @property
    def dimension(self) -> int:
        return int(self._handle.dimension)

    def pdf(self, x: Any) -> float:
        return float(self._handle.pdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def log_pdf(self, x: Any) -> float:
        return float(self._handle.log_pdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def cdf(self, x: Any) -> float:
        return float(self._handle.cdf(np.asarray(x, dtype=np.float64).ravel().tolist()))

    def generate_random_values(self, sample_size: int, seed: int = -1) -> np.ndarray:
        s = -1 if seed is None else int(seed)
        return np.asarray(self._handle.generate_random_values(int(sample_size), s), dtype=np.float64)

    def latin_hypercube_random_values(self, sample_size: int, seed: int) -> np.ndarray:
        return np.asarray(self._handle.latin_hypercube_random_values(int(sample_size), int(seed)), dtype=np.float64)


class Dirichlet(MultivariateDistribution):
    def __init__(self, alpha: Any) -> None:
        record_corehydro("multivariate.Dirichlet")
        self._alpha = np.asarray(alpha, dtype=np.float64).ravel()
        super().__init__(ch.mvdist_dirichlet(self._alpha))

    @property
    def alpha(self) -> np.ndarray:
        return self._alpha.copy()


class Multinomial(MultivariateDistribution):
    def __init__(self, number_of_trials: int, probabilities: Any) -> None:
        record_corehydro("multivariate.Multinomial")
        probs = np.asarray(probabilities, dtype=np.float64).ravel()
        super().__init__(ch.mvdist_multinomial(int(number_of_trials), probs))

    @staticmethod
    def categorical_indices(cumulative_weights: Any, uniforms: Any, inclusive: bool = False) -> Any:
        record_corehydro("multivariate.Multinomial.categorical_indices")
        cw = np.asarray(cumulative_weights, dtype=np.float64).ravel()
        scalar = is_scalar_input(uniforms)
        u = np.atleast_1d(np.asarray(uniforms, dtype=np.float64))
        m = ch.mvdist_multinomial(1, [0.5, 0.5])
        res = np.asarray(m.categorical_indices(u.ravel(), cumulative_weights=cw, inclusive=bool(inclusive)), dtype=np.int64)
        return int(res[0]) if scalar else res.reshape(u.shape)
