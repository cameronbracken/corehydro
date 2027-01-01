"""Bivariate copulas backed by corehydropy.Copula."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics.enums import NetEnum


class CopulaType(NetEnum):
    INDEPENDENCE = "Independence"
    NORMAL = "Normal"
    STUDENT_T = "StudentT"
    CLAYTON = "Clayton"
    GUMBEL = "Gumbel"
    FRANK = "Frank"
    JOE = "Joe"
    AMH = "AliMikhailHaq"


class BivariateCopula:
    def __init__(self, copula: ch.Copula) -> None:
        self._ch = copula

    @property
    def type(self) -> CopulaType:
        return CopulaType(self._ch.family)

    @property
    def theta(self) -> float:
        return 0.0 if self._ch.theta is None else float(self._ch.theta)

    @theta.setter
    def theta(self, value: float) -> None:
        self._ch = ch.Copula(self._ch.family, theta=float(value), df=self._ch.df)

    @property
    def degrees_of_freedom(self) -> float:
        return float("nan") if self._ch.df is None else float(self._ch.df)

    @degrees_of_freedom.setter
    def degrees_of_freedom(self, value: float) -> None:
        self._ch = ch.Copula(self._ch.family, theta=self._ch.theta, df=float(value))

    @property
    def copula_parameters(self) -> np.ndarray:
        if self._ch.df is not None:
            return np.array([self.theta, self.degrees_of_freedom], dtype=np.float64)
        return np.array([self.theta], dtype=np.float64)

    @property
    def theta_minimum(self) -> float:
        record_corehydro("copulas.bounds")
        b = self._ch.bounds()
        return float(b["minimum"] if isinstance(b, dict) else b[0])

    @property
    def theta_maximum(self) -> float:
        record_corehydro("copulas.bounds")
        b = self._ch.bounds()
        return float(b["maximum"] if isinstance(b, dict) else b[1])

    @property
    def parameters_valid(self) -> bool:
        return bool(self._ch.is_valid)

    def pdf(self, u: Any, v: Any) -> Any:
        record_corehydro("copulas.pdf")
        return self._ch.pdf(u, v)

    def cdf(self, u: Any, v: Any) -> Any:
        record_corehydro("copulas.cdf")
        return self._ch.cdf(u, v)

    def conditional_cdf(self, u: Any, v: Any) -> Any:
        record_corehydro("copulas.conditional_cdf")
        return self._ch.conditional_cdf(u, v)

    def inverse_conditional_cdf(self, u: Any, t: Any) -> Any:
        record_corehydro("copulas.inverse_conditional_cdf")
        return self._ch.inverse_conditional_cdf(u, t)

    def inverse_cdf(self, u: float, v: float) -> np.ndarray:
        record_corehydro("copulas.inverse_cdf")
        return np.asarray(self._ch.inverse_cdf(float(u), float(v)), dtype=np.float64)

    def clone(self) -> BivariateCopula:
        cls = type(self)
        obj = cls.__new__(cls)
        obj._ch = ch.Copula(self._ch.family, theta=self._ch.theta, df=self._ch.df)
        return obj


class NormalCopula(BivariateCopula):
    def __init__(self, rho: float = 0.0) -> None:
        super().__init__(ch.Copula("Normal", theta=float(rho)))


class StudentTCopula(BivariateCopula):
    def __init__(self, rho: float = 0.0, degrees_of_freedom: float = 5.0) -> None:
        super().__init__(ch.Copula("StudentT", theta=float(rho), df=float(degrees_of_freedom)))


class ClaytonCopula(BivariateCopula):
    def __init__(self, theta: float = 1.0) -> None:
        super().__init__(ch.Copula("Clayton", theta=float(theta)))


class GumbelCopula(BivariateCopula):
    def __init__(self, theta: float = 2.0) -> None:
        super().__init__(ch.Copula("Gumbel", theta=float(theta)))


class FrankCopula(BivariateCopula):
    def __init__(self, theta: float = 1.0) -> None:
        super().__init__(ch.Copula("Frank", theta=float(theta)))


class JoeCopula(BivariateCopula):
    def __init__(self, theta: float = 2.0) -> None:
        super().__init__(ch.Copula("Joe", theta=float(theta)))


class AMHCopula(BivariateCopula):
    def __init__(self, theta: float = 0.0) -> None:
        super().__init__(ch.Copula("AliMikhailHaq", theta=float(theta)))


class IndependenceCopula(BivariateCopula):
    def __init__(self) -> None:
        super().__init__(ch.Copula("Independence"))


def create_copula(copula_type: CopulaType | str, theta: float = 0.0, df: float | None = None) -> BivariateCopula:
    ct = CopulaType(copula_type)
    if ct == CopulaType.INDEPENDENCE:
        return IndependenceCopula()
    if ct == CopulaType.STUDENT_T:
        return StudentTCopula(theta, 5.0 if df is None else df)
    return BivariateCopula(ch.Copula(ct.value, theta=float(theta)))
