"""Univariate distributions backed by corehydropy."""

from __future__ import annotations

import copy
import json
import math
import types
from typing import Any, Mapping, Sequence
from xml.etree import ElementTree

import numpy as np
import corehydropy as ch
from corehydropy import _core
from corehydropy._json import dumps_spec

from pynumerics._tracker import record_corehydro, record_fallback
from pynumerics._util import fold_name, is_scalar_input
from pynumerics.enums import EstimationMethod, Extrapolation, KernelType, PlottingPosition, SortOrder, Transform


class _GevFastNet:
    """Fast native C++ handle for GeneralizedExtremeValue._UnitBasis hot path."""

    def __init__(self, loc: float, scale: float, shape: float) -> None:
        self._g = _core.GeneralizedExtremeValue(float(loc), float(scale), float(shape))

    def SetParameters(self, loc: float, scale: float, shape: float) -> None:
        self._g = _core.GeneralizedExtremeValue(float(loc), float(scale), float(shape))

    def InverseCDF(self, p: Any) -> np.ndarray:
        record_corehydro("distributions.GEV._net.InverseCDF")
        arr = np.asarray(p, dtype=np.float64).ravel()
        return np.array([self._g.quantile(float(v)) for v in arr], dtype=np.float64)


def _est_method_token(method: EstimationMethod | str) -> str:
    m = EstimationMethod(method)
    return {
        EstimationMethod.MAXIMUM_LIKELIHOOD: "mle",
        EstimationMethod.METHOD_OF_MOMENTS: "mom",
        EstimationMethod.METHOD_OF_LINEAR_MOMENTS: "lmom",
        EstimationMethod.METHOD_OF_PERCENTILES: "percentiles",
    }[m]


def _format_double_xml(v: float) -> str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Infinity" if v > 0 else "-Infinity"
    return format(float(v), ".17g").replace("e", "E")


# Default parameters matching pynumerics constructors
_DEFAULTS: dict[str, tuple[float, ...]] = {
    "Bernoulli": (0.5,),
    "Beta": (2.0, 2.0),
    "Binomial": (0.5, 10.0),
    "Cauchy": (0.0, 1.0),
    "ChiSquared": (10.0,),
    "Deterministic": (0.5,),
    "Exponential": (100.0, 10.0),
    "GammaDistribution": (10.0, 2.0),
    "GeneralizedBeta": (2.0, 2.0, 0.0, 1.0),
    "GeneralizedExtremeValue": (100.0, 10.0, 0.0),
    "GeneralizedLogistic": (100.0, 10.0, 0.0),
    "GeneralizedNormal": (100.0, 10.0, 0.0),
    "GeneralizedPareto": (100.0, 10.0, 0.0),
    "Geometric": (0.5,),
    "Gumbel": (100.0, 10.0),
    "InverseChiSquared": (10.0, 1.0),
    "InverseGamma": (0.5, 2.0),
    "KappaFour": (100.0, 10.0, 0.0, 0.0),
    "LnNormal": (10.0, 10.0),
    "LogNormal": (3.0, 0.5),
    "LogPearsonTypeIII": (3.0, 0.5, 0.0),
    "Logistic": (0.0, 0.1),
    "NoncentralT": (10.0, 0.0),
    "Normal": (0.0, 1.0),
    "Pareto": (1.0, 10.0),
    "PearsonTypeIII": (100.0, 10.0, 0.0),
    "Pert": (0.0, 0.5, 1.0),
    "PertPercentile": (0.05, 0.5, 0.95),
    "PertPercentileZ": (0.05, 0.5, 0.95),
    "Poisson": (1.0,),
    "Rayleigh": (10.0,),
    "StudentT": (0.0, 1.0, 10.0),
    "Triangular": (0.0, 0.5, 1.0),
    "TruncatedNormal": (0.5, 0.2, 0.0, 1.0),
    "Uniform": (0.0, 1.0),
    "UniformDiscrete": (0.0, 1.0),
    "VonMises": (0.0, 1.0),
    "Weibull": (10.0, 2.0),
}

# XML parameter attribute names matching Numerics ToXElement
_XML_PARAM_NAMES: dict[str, tuple[str, ...]] = {
    "Bernoulli": ("Probability",),
    "Beta": ("Alpha", "Beta"),
    "Binomial": ("ProbabilityOfSuccess", "NumberOfTrials"),
    "Cauchy": ("X0", "Gamma"),
    "ChiSquared": ("DegreesOfFreedom",),
    "CompetingRisks": ("Distributions",),
    "Deterministic": ("Value",),
    "Empirical": ("XValues", "ProbabilityValues"),
    "Exponential": ("Xi", "Alpha"),
    "GammaDistribution": ("Theta", "Kappa"),
    "GeneralizedBeta": ("Alpha", "Beta", "Min", "Max"),
    "GeneralizedExtremeValue": ("Xi", "Alpha", "Kappa"),
    "GeneralizedLogistic": ("Xi", "Alpha", "Kappa"),
    "GeneralizedNormal": ("Xi", "Alpha", "Kappa"),
    "GeneralizedPareto": ("Xi", "Alpha", "Kappa"),
    "Geometric": ("ProbabilityOfSuccess",),
    "Gumbel": ("Xi", "Alpha"),
    "InverseChiSquared": ("DegreesOfFreedom", "Sigma"),
    "InverseGamma": ("Beta", "Alpha"),
    "KappaFour": ("Xi", "Alpha", "Kappa", "Hondo"),
    "KernelDensity": ("SampleData", "KernelDistribution", "Bandwidth"),
    "LnNormal": ("Mean", "StandardDeviation"),
    "LogNormal": ("Mu", "Sigma"),
    "LogPearsonTypeIII": ("Mu", "Sigma", "Gamma"),
    "Logistic": ("Xi", "Alpha"),
    "Mixture": ("Weights", "Distributions"),
    "NoncentralT": ("DegreesOfFreedom", "Noncentrality"),
    "Normal": ("Mu", "Sigma"),
    "Pareto": ("Xm", "Alpha"),
    "PearsonTypeIII": ("Mu", "Sigma", "Gamma"),
    "Pert": ("Min", "MostLikely", "Max"),
    "PertPercentile": ("Percentile5th", "Percentile50th", "Percentile95th"),
    "PertPercentileZ": ("Percentile5th", "Percentile50th", "Percentile95th"),
    "Poisson": ("Lambda",),
    "Rayleigh": ("Sigma",),
    "StudentT": ("Mu", "Sigma", "DegreesOfFreedom"),
    "Triangular": ("Min", "MostLikely", "Max"),
    "TruncatedNormal": ("Mu", "Sigma", "Min", "Max"),
    "Uniform": ("Min", "Max"),
    "UniformDiscrete": ("Min", "Max"),
    "VonMises": ("Mu", "Kappa"),
    "Weibull": ("Lambda", "Kappa"),
}


_STD_ERROR_FAMILIES = frozenset({
    "Exponential", "GammaDistribution", "GeneralizedExtremeValue", "GeneralizedLogistic",
    "GeneralizedNormal", "GeneralizedPareto", "Gumbel", "KappaFour", "LnNormal",
    "Logistic", "LogNormal", "LogPearsonTypeIII", "Normal", "PearsonTypeIII", "Weibull",
})


class UnivariateDistribution:
    _type_name: str = ""
    type_name: str = ""
    parameter_names: tuple[str, ...] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        tn = getattr(cls, "_type_name", "") or cls.__name__
        cls.type_name = tn
        if tn in _XML_PARAM_NAMES:
            cls.parameter_names = _XML_PARAM_NAMES[tn]

    def __init__(self, ch_dist: ch.Distribution) -> None:
        self._ch = ch_dist
        self._frozen = False

    def _ensure_mutable(self) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"{type(self).__name__} is frozen and cannot be modified.")

    @property
    def display_name(self) -> str:
        return self.type_name

    @property
    def parameters(self) -> np.ndarray:
        return np.asarray(self._ch.params, dtype=np.float64)

    @property
    def number_of_parameters(self) -> int:
        return int(len(self._ch.params))

    @property
    def parameters_valid(self) -> bool:
        record_corehydro("distributions.is_valid")
        return bool(self._ch.is_valid)

    @property
    def parameter_display_names(self) -> tuple[str, ...]:
        return tuple(self._ch.parameter_names["full"])

    @property
    def parameter_names_short_form(self) -> tuple[str, ...]:
        return tuple(self._ch.parameter_names["short"])

    def set_parameters(self, parameters: Any) -> None:
        self._ensure_mutable()
        vals = [float(v) for v in np.asarray(parameters, dtype=np.float64).ravel()]
        self._ch = ch.Distribution(self._ch.family, vals)

    @property
    def has_parameter_covariance(self) -> bool:
        return self.type_name in _STD_ERROR_FAMILIES

    def _eval_vec(self, fn_name: str, x: Any) -> Any:
        record_corehydro(f"distributions.{fn_name}")
        scalar = is_scalar_input(x)
        arr = np.asarray(x, dtype=np.float64)
        fn = getattr(self._ch, fn_name)
        try:
            if scalar:
                return float(fn(float(arr)))
            return np.asarray(fn(arr), dtype=np.float64)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "underflow" in msg or "overflow" in msg:
                raise ArithmeticError(str(exc)) from exc
            raise
        except IndexError as exc:
            raise ValueError(str(exc)) from exc

    def pdf(self, x: Any) -> Any:
        return self._eval_vec("pdf", x)

    def log_pdf(self, x: Any) -> Any:
        return self._eval_vec("log_pdf", x)

    def cdf(self, x: Any) -> Any:
        return self._eval_vec("cdf", x)

    def ccdf(self, x: Any) -> Any:
        record_corehydro("distributions.ccdf")
        scalar = is_scalar_input(x)
        vals = self.cdf(x)
        return float(1.0 - vals) if scalar else (1.0 - np.asarray(vals, dtype=np.float64))

    def log_cdf(self, x: Any) -> Any:
        c = self.cdf(x)
        if is_scalar_input(x):
            return math.log(c) if c > 0.0 else (-math.inf if c == 0.0 else math.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.asarray(c, dtype=np.float64))

    def log_ccdf(self, x: Any) -> Any:
        c = self.ccdf(x)
        if is_scalar_input(x):
            return math.log(c) if c > 0.0 else (-math.inf if c == 0.0 else math.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(np.asarray(c, dtype=np.float64))

    def inverse_cdf(self, probability: Any) -> Any:
        return self._eval_vec("quantile", probability)

    def inverse_ccdf(self, probability: Any) -> Any:
        return self._eval_vec("inverse_ccdf", probability)

    @property
    def mean(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["mean"])

    @property
    def median(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["median"])

    @property
    def mode(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["mode"])

    @property
    def standard_deviation(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["sd"])

    @property
    def variance(self) -> float:
        sd = self.standard_deviation
        return sd * sd if math.isfinite(sd) else sd

    @property
    def skewness(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["skewness"])

    @property
    def kurtosis(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["kurtosis"])

    @property
    def minimum(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["minimum"])

    @property
    def maximum(self) -> float:
        record_corehydro("distributions.moments")
        return float(self._ch.moments()["maximum"])

    def log_likelihood(self, sample: Any) -> float:
        record_corehydro("distributions.log_likelihood")
        return float(self._ch.log_likelihood(np.asarray(sample, dtype=np.float64).ravel()))

    def generate_random_values(self, sample_size: int, seed: int = -1) -> np.ndarray:
        record_corehydro("distributions.random")
        s = None if seed is None or int(seed) < 0 else int(seed)
        return np.asarray(self._ch.random(int(sample_size), seed=s), dtype=np.float64)

    def estimate(
        self,
        sample: Any,
        method: EstimationMethod | str = EstimationMethod.MAXIMUM_LIKELIHOOD,
    ) -> UnivariateDistribution:
        self._ensure_mutable()
        record_corehydro("distributions.estimate")
        tok = _est_method_token(method)
        x = [float(v) for v in np.asarray(sample, dtype=np.float64).ravel()]
        fitted = _core.dist_fit(self._ch.family, x, tok)
        self.set_parameters(fitted)
        return self

    def mle(self, sample: Any) -> np.ndarray:
        record_corehydro("distributions.mle")
        x = [float(v) for v in np.asarray(sample, dtype=np.float64).ravel()]
        return np.asarray(_core.dist_fit(self._ch.family, x, "mle"), dtype=np.float64)

    def parameter_covariance(self, sample_size: int) -> np.ndarray:
        record_corehydro("distributions.parameter_covariance")
        try:
            res = _core.dist_spec_run(self._ch.to_json(), "parameter_covariance", dumps_spec([int(sample_size)]))
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        n = self.number_of_parameters
        return np.asarray(res["values"], dtype=np.float64).reshape(n, n)

    def parameters_from_linear_moments(self, moments: Any) -> np.ndarray:
        record_corehydro(f"distributions.{self.type_name}.parameters_from_linear_moments")
        m = np.asarray(moments, dtype=np.float64).ravel()
        l1, l2 = float(m[0]), float(m[1])
        t3 = float(m[2]) if m.size > 2 else 0.0
        t4 = float(m[3]) if m.size > 3 else None
        fam_map = {
            "GeneralizedLogistic": "glo",
            "GeneralizedExtremeValue": "gev",
            "GeneralizedNormal": "gno",
            "PearsonTypeIII": "pe3",
            "GeneralizedPareto": "gpa",
            "KappaFour": "kappa_four",
        }
        fam = fam_map.get(self.type_name)
        if fam is None:
            raise NotImplementedError(f"parameters_from_linear_moments not wired for {self.type_name}")
        kw = {"tau4": t4} if (fam == "kappa_four" and t4 is not None) else {}
        res = ch.regional_growth_curve(family=fam, l_cv=1.0, tau3=t3, probabilities=[0.5], **kw)
        vals = [float(v) for v in res["parameters"].values()]
        # Unit-scale L-moments (l1=1, l2=1) -> general (l1, l2) via X = l1 + l2 * (X_u - 1)
        if fam == "pe3":
            # PearsonTypeIII parameters are (mean, sd, skew)
            return np.array([l1, l2 * vals[1], vals[2]], dtype=np.float64)
        vals[0] = l1 + l2 * (vals[0] - 1.0)
        vals[1] = l2 * vals[1]
        return np.array(vals, dtype=np.float64)

    def quantile_variance(self, probability: float, sample_size: int) -> float:
        record_corehydro("distributions.quantile_variance")
        res = _core.dist_spec_run(
            self._ch.to_json(), "quantile_variance", dumps_spec([float(probability), int(sample_size)])
        )
        return float(res["values"][0])

    def linear_moments_from_parameters(self, parameters: Any | None = None) -> np.ndarray:
        record_corehydro("distributions.linear_moments")
        p = self.parameters.tolist() if parameters is None else [float(v) for v in np.asarray(parameters, dtype=np.float64).ravel()]
        return np.asarray(_core.dist_linear_moments(self._ch.family, p), dtype=np.float64)

    def parameter_set_distributions(
        self,
        parameter_sets: Any,
        valid: Any = None,
    ) -> list[UnivariateDistribution | None]:
        record_corehydro("distributions.parameter_set_distributions")
        ps = np.asarray(parameter_sets, dtype=np.float64)
        if ps.ndim == 1:
            ps = ps.reshape(1, -1)
        mask = self.parameter_set_validity(ps) if valid is None else np.asarray(valid, dtype=bool).ravel()
        base = getattr(self, "_base", None)
        out: list[UnivariateDistribution | None] = []
        for row, ok in zip(ps.tolist(), mask.tolist()):
            if not ok:
                out.append(None)
                continue
            if base is not None and self.type_name in ("LogNormal", "LogPearsonTypeIII"):
                d = type(self)(*row, base=base)
            else:
                d = create_distribution(self.type_name, row)
            out.append(d)
        return out

    def parameter_set_validity(self, parameter_sets: Any) -> np.ndarray:
        record_corehydro("distributions.parameter_set_validity")
        ps = np.asarray(parameter_sets, dtype=np.float64)
        if ps.ndim == 1:
            ps = ps.reshape(1, -1)
        out = self._ch.parameter_set_quantiles(ps, [0.5])
        return np.asarray(out["valid"], dtype=bool)

    def parameter_set_quantiles(self, parameter_sets: Any, probability: float, *, validate: bool = False) -> np.ndarray:
        record_corehydro("distributions.parameter_set_quantiles")
        ps = np.asarray(parameter_sets, dtype=np.float64)
        if ps.ndim == 1:
            ps = ps.reshape(1, -1)
        out = self._ch.parameter_set_quantiles(ps, [float(probability)])
        q = np.asarray(out["quantiles"], dtype=np.float64).ravel()
        if validate:
            q = np.where(out["valid"], q, np.nan)
        return q

    def parameter_set_quantile_table(
        self,
        parameter_sets: Any,
        probabilities: Any,
        *,
        validate: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        record_corehydro("distributions.parameter_set_quantile_table")
        ps = np.asarray(parameter_sets, dtype=np.float64)
        if ps.ndim == 1:
            ps = ps.reshape(1, -1)
        probs = np.atleast_1d(np.asarray(probabilities, dtype=np.float64)).ravel()
        # Handle LogNormal / LogPearsonTypeIII non-base-10 scaling
        base = getattr(self, "_base", 10.0)
        if base != 10.0 and self.type_name in ("LogNormal", "LogPearsonTypeIII"):
            scale = math.log10(base)
            ps = ps.copy()
            ps[:, 0] *= scale
            ps[:, 1] *= scale
        out = self._ch.parameter_set_quantiles(ps, probs)
        valid = np.asarray(out["valid"], dtype=bool)
        q = np.asarray(out["quantiles"], dtype=np.float64)
        if validate:
            q = np.where(valid[:, None], q, np.nan)
        return q, valid

    def clone(self) -> UnivariateDistribution:
        obj = copy.deepcopy(self)
        obj._frozen = False
        return obj

    def frozen(self) -> UnivariateDistribution:
        obj = self.clone()
        obj._frozen = True
        return obj

    def to_xml(self) -> str:
        attrs = [f'Type="{self.type_name}"']
        for name, val in zip(self.parameter_names, self.parameters.tolist()):
            attrs.append(f'{name}="{_format_double_xml(val)}"')
        return f"<Distribution {' '.join(attrs)} />"

    def _value_key(self) -> tuple:
        return (self.type_name, self.parameters.tobytes())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnivariateDistribution):
            return NotImplemented
        return self is other or self._value_key() == other._value_key()

    def __hash__(self) -> int:
        if not getattr(self, "_frozen", False):
            raise TypeError(f"unhashable type: '{type(self).__name__}'")
        return hash(self._value_key())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{v:g}' for v in self.parameters)})"


def _make_flat_class(family: str, default_params: tuple[float, ...], prop_names: tuple[str, ...] = ()) -> type[UnivariateDistribution]:
    def __init__(self, *args: float) -> None:
        if len(args) == 0:
            params = list(default_params)
        elif len(args) == 1 and isinstance(args[0], (list, tuple, np.ndarray)):
            params = [float(v) for v in np.asarray(args[0], dtype=np.float64).ravel()]
        else:
            params = [float(a) for a in args] + list(default_params[len(args):])
        UnivariateDistribution.__init__(self, ch.Distribution(family, params))

    ns: dict[str, Any] = {"_type_name": family, "__init__": __init__}
    for idx, pname in enumerate(prop_names):
        def _getter(self, _i: int = idx) -> float:
            return float(self.parameters[_i])
        ns[pname] = property(_getter)
    return type(family, (UnivariateDistribution,), ns)


# --- Concrete classes with extra Numerics methods/properties ---

class Normal(UnivariateDistribution):
    _type_name = "Normal"

    def __init__(self, mean: float = 0.0, standard_deviation: float = 1.0) -> None:
        super().__init__(ch.Distribution("Normal", [float(mean), float(standard_deviation)]))

    @property
    def mean(self) -> float:
        return float(self.parameters[0])

    @mean.setter
    def mean(self, value: float) -> None:
        self._ensure_mutable()
        p = self.parameters
        self.set_parameters([float(value), float(p[1])])

    @property
    def standard_deviation(self) -> float:
        return float(self.parameters[1])

    @standard_deviation.setter
    def standard_deviation(self, value: float) -> None:
        self._ensure_mutable()
        p = self.parameters
        self.set_parameters([float(p[0]), float(value)])


class LogNormal(UnivariateDistribution):
    _type_name = "LogNormal"

    def __init__(self, mean_of_log: float = 3.0, standard_deviation_of_log: float = 0.5, base: float = 10.0) -> None:
        self._base = float(base)
        self._raw_mu = float(mean_of_log)
        self._raw_sigma = float(standard_deviation_of_log)
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        super().__init__(ch.Distribution("LogNormal", [self._raw_mu * scale, self._raw_sigma * scale]))

    @property
    def base(self) -> float:
        return self._base

    @base.setter
    def base(self, value: float) -> None:
        self._ensure_mutable()
        self._base = float(value)
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        self._ch = ch.Distribution("LogNormal", [self._raw_mu * scale, self._raw_sigma * scale])

    @property
    def parameters(self) -> np.ndarray:
        return np.array([self._raw_mu, self._raw_sigma], dtype=np.float64)

    def set_parameters(self, parameters: Any) -> None:
        self._ensure_mutable()
        vals = [float(v) for v in np.asarray(parameters, dtype=np.float64).ravel()]
        self._raw_mu, self._raw_sigma = vals[0], vals[1]
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        self._ch = ch.Distribution("LogNormal", [self._raw_mu * scale, self._raw_sigma * scale])

    def _value_key(self) -> tuple:
        return (self.type_name, self.parameters.tobytes(), np.float64(self._base).tobytes())


class LogPearsonTypeIII(UnivariateDistribution):
    _type_name = "LogPearsonTypeIII"

    def __init__(
        self,
        mean_of_log: float = 3.0,
        standard_deviation_of_log: float = 0.5,
        skew_of_log: float = 0.0,
        base: float = 10.0,
    ) -> None:
        self._base = float(base)
        self._raw_params = [float(mean_of_log), float(standard_deviation_of_log), float(skew_of_log)]
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        super().__init__(
            ch.Distribution("LogPearsonTypeIII", [self._raw_params[0] * scale, self._raw_params[1] * scale, self._raw_params[2]])
        )

    @property
    def base(self) -> float:
        return self._base

    @base.setter
    def base(self, value: float) -> None:
        self._ensure_mutable()
        self._base = float(value)
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        self._ch = ch.Distribution(
            "LogPearsonTypeIII", [self._raw_params[0] * scale, self._raw_params[1] * scale, self._raw_params[2]]
        )

    @property
    def parameters(self) -> np.ndarray:
        return np.array(self._raw_params, dtype=np.float64)

    def set_parameters(self, parameters: Any) -> None:
        self._ensure_mutable()
        vals = [float(v) for v in np.asarray(parameters, dtype=np.float64).ravel()]
        self._raw_params = vals[:3]
        scale = math.log10(self._base) if self._base != 10.0 else 1.0
        self._ch = ch.Distribution(
            "LogPearsonTypeIII", [self._raw_params[0] * scale, self._raw_params[1] * scale, self._raw_params[2]]
        )

    def _value_key(self) -> tuple:
        return (self.type_name, self.parameters.tobytes(), np.float64(self._base).tobytes())


class GeneralizedExtremeValue(UnivariateDistribution):
    _type_name = "GeneralizedExtremeValue"

    def __init__(self, location: float = 100.0, scale: float = 10.0, shape: float = 0.0) -> None:
        super().__init__(ch.Distribution("GeneralizedExtremeValue", [float(location), float(scale), float(shape)]))

    @property
    def location(self) -> float:
        return float(self.parameters[0])

    @property
    def scale(self) -> float:
        return float(self.parameters[1])

    @property
    def shape(self) -> float:
        return float(self.parameters[2])

    @property
    def net(self) -> _GevFastNet:
        p = self.parameters
        return _GevFastNet(float(p[0]), float(p[1]), float(p[2]))

    @classmethod
    def from_poisson_generalized_pareto(
        cls,
        rate: float,
        location: float,
        scale: float,
        shape: float,
    ) -> GeneralizedExtremeValue:
        record_corehydro("distributions.GEV.from_poisson_generalized_pareto")
        try:
            d = ch.gev_from_poisson_gpd(float(rate), float(location), float(scale), float(shape))
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        p = d.params
        return cls(float(p[0]), float(p[1]), float(p[2]))

    @classmethod
    def validate_parameters(
        cls,
        location: Any,
        scale: float | None = None,
        shape: float | None = None,
    ) -> str | None:
        if scale is None and shape is None:
            p = np.asarray(location, dtype=np.float64).ravel()
            if p.size != 3:
                return f"GeneralizedExtremeValue requires 3 parameters; got {p.size}."
            location, scale, shape = float(p[0]), float(p[1]), float(p[2])
        else:
            location, scale, shape = float(location), float(scale), float(shape)
        if not math.isfinite(location):
            return "Location parameter must be finite."
        if not math.isfinite(scale) or scale <= 0.0:
            return "Scale parameter must be finite and positive."
        if not math.isfinite(shape):
            return "Shape parameter must be finite."
        return None

    @classmethod
    def parameters_from_linear_moments(cls, moments: Any) -> np.ndarray:
        record_corehydro("distributions.GEV.parameters_from_linear_moments")
        m = np.asarray(moments, dtype=np.float64).ravel()
        l1, l2, t3 = float(m[0]), float(m[1]), float(m[2])
        # Use corehydro's exact C++ regional_growth_curve(l_cv=1, tau3=t3) for unit-scale GEV, then rescale by l2 and shift by l1!
        res = ch.regional_growth_curve(family="gev", l_cv=1.0, tau3=t3, probabilities=[0.5])
        p = res["parameters"]
        vals = list(p.values())
        xi_u, alpha_u, k = float(vals[0]), float(vals[1]), float(vals[2])
        # regional_growth_curve solves with l1=1, l2=1; linear transformation: X = l1 + l2 * (X_u - 1)
        return np.array([l1 + l2 * (xi_u - 1.0), l2 * alpha_u, k], dtype=np.float64)


class GeneralizedPareto(UnivariateDistribution):
    _type_name = "GeneralizedPareto"

    def __init__(self, location: float = 100.0, scale: float = 10.0, shape: float = 0.0) -> None:
        super().__init__(ch.Distribution("GeneralizedPareto", [float(location), float(scale), float(shape)]))

    @property
    def location(self) -> float:
        return float(self.parameters[0])

    @property
    def scale(self) -> float:
        return float(self.parameters[1])

    @property
    def shape(self) -> float:
        return float(self.parameters[2])

    @classmethod
    def from_poisson_generalized_extreme_value(
        cls,
        rate: float,
        location: float,
        scale: float,
        shape: float,
    ) -> GeneralizedPareto:
        record_corehydro("distributions.GPD.from_poisson_generalized_extreme_value")
        try:
            d = ch.gpd_from_poisson_gev(float(rate), float(location), float(scale), float(shape))
        except IndexError as exc:
            raise ValueError(str(exc)) from exc
        p = d.params
        return cls(float(p[0]), float(p[1]), float(p[2]))

    @classmethod
    def fit_known_location(cls, sample: Any, location: float) -> GeneralizedPareto:
        record_corehydro("distributions.GPD.fit_known_location")
        data = [float(v) for v in np.asarray(sample, dtype=np.float64).ravel()]
        spec = {
            "family": "GeneralizedPareto",
            "fit": {"data": data, "method": "mle", "fixed_location": float(location)},
        }
        res = _core.dist_spec_run(dumps_spec(spec), "parameters", "[]")
        p = res["values"]
        return cls(float(p[0]), float(p[1]), float(p[2]))


class KappaFour(UnivariateDistribution):
    _type_name = "KappaFour"

    def __init__(self, location: float = 100.0, scale: float = 10.0, shape: float = 0.0, shape2: float = 0.0) -> None:
        if isinstance(location, (list, tuple, np.ndarray)):
            p = [float(v) for v in np.asarray(location, dtype=np.float64).ravel()]
            super().__init__(ch.Distribution("KappaFour", p))
        else:
            super().__init__(ch.Distribution("KappaFour", [float(location), float(scale), float(shape), float(shape2)]))

    @classmethod
    def parameters_from_linear_moments(cls, moments: Any) -> np.ndarray:
        record_corehydro("distributions.KappaFour.parameters_from_linear_moments")
        m = np.asarray(moments, dtype=np.float64).ravel()
        l1, l2, t3, t4 = float(m[0]), float(m[1]), float(m[2]), float(m[3])
        res = ch.regional_growth_curve(family="kappa_four", l_cv=1.0, tau3=t3, tau4=t4, probabilities=[0.5])
        vals = list(res["parameters"].values())
        xi_u, alpha_u, k, h = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        return np.array([l1 + l2 * (xi_u - 1.0), l2 * alpha_u, k, h], dtype=np.float64)


class CompetingRisks(UnivariateDistribution):
    _type_name = "CompetingRisks"

    def __init__(self, distributions: Sequence[UnivariateDistribution]) -> None:
        self._components = [d.clone() for d in distributions]
        self._minimum_of = True
        self._dependency = "Independent"
        self._x_transform = Transform.NONE
        self._prob_transform = Transform.NORMAL_Z
        self._prng_seed = 12345
        self._corr = None
        self._rebuild()

    def _rebuild(self) -> None:
        self._ch = ch.dist_competing_risks(
            [c._ch for c in self._components],
            minimum_of=self._minimum_of,
            dependency=self._dependency,
            correlation=self._corr,
        )

    @property
    def distributions(self) -> tuple[UnivariateDistribution, ...]:
        return tuple(self._components)

    @property
    def minimum_of_random_variables(self) -> bool:
        return self._minimum_of

    @minimum_of_random_variables.setter
    def minimum_of_random_variables(self, value: bool) -> None:
        self._ensure_mutable()
        self._minimum_of = bool(value)
        self._rebuild()

    @property
    def dependency(self) -> str:
        return self._dependency

    @dependency.setter
    def dependency(self, value: str) -> None:
        self._ensure_mutable()
        self._dependency = str(value)
        self._rebuild()

    @property
    def correlation_matrix(self) -> np.ndarray | None:
        return self._corr

    @property
    def x_transform(self) -> str:
        return self._x_transform.value

    @x_transform.setter
    def x_transform(self, value: Any) -> None:
        self._ensure_mutable()
        self._x_transform = Transform(value)

    @property
    def probability_transform(self) -> str:
        return self._prob_transform.value

    @probability_transform.setter
    def probability_transform(self, value: Any) -> None:
        self._ensure_mutable()
        self._prob_transform = Transform(value)

    @property
    def prng_seed(self) -> int:
        return self._prng_seed

    @prng_seed.setter
    def prng_seed(self, value: int) -> None:
        self._ensure_mutable()
        self._prng_seed = int(value)

    def to_xml(self) -> str:
        dist_types = "|".join(c.type_name for c in self._components)
        flat_params: list[float] = []
        for c in self._components:
            flat_params.extend(c.parameters.tolist())
        param_str = "|".join(f"{v:.17g}" for v in flat_params)
        attrs = (
            f'Type="CompetingRisks" '
            f'XTransform="{self._x_transform.value}" '
            f'ProbabilityTransform="{self._prob_transform.value}" '
            f'MinimumOfRandomVariables="{self._minimum_of}" '
            f'Dependency="{self._dependency}" '
            f'PRNGSeed="{self._prng_seed}" '
            f'Distributions="{dist_types}" '
            f'Parameters="{param_str}"'
        )
        lines = [f"<Distribution {attrs}>"]
        if self._corr is not None and self._corr.shape == (len(self._components), len(self._components)):
            lines.append("  <CorrelationMatrix>")
            for row in self._corr:
                row_str = "|".join(f"{float(v):.17g}" for v in row)
                lines.append(f"    <Correlation_Row>{row_str}</Correlation_Row>")
            lines.append("  </CorrelationMatrix>")
        else:
            lines.append("  <CorrelationMatrix />")

        def _needs_component_elem(d: UnivariateDistribution) -> bool:
            if isinstance(d, (CompetingRisks, Mixture, Empirical, KernelDensity)):
                return True
            base = getattr(d, "_base", None)
            if base is not None and base != 10.0:
                return True
            return False

        if any(_needs_component_elem(c) for c in self._components):
            lines.append("  <Components>")
            for c in self._components:
                for cline in c.to_xml().splitlines():
                    lines.append("    " + cline)
            lines.append("  </Components>")
        lines.append("</Distribution>")
        return "\n".join(lines)


class Mixture(UnivariateDistribution):
    _type_name = "Mixture"

    def __init__(self, weights: Any, distributions: Sequence[UnivariateDistribution], *args: Any, **kwargs: Any) -> None:
        self._weights = np.asarray(weights, dtype=np.float64).ravel()
        self._components = [d.clone() for d in distributions]
        super().__init__(ch.dist_mixture([c._ch for c in self._components], self._weights))


class Empirical(UnivariateDistribution):
    _type_name = "Empirical"

    def __init__(
        self,
        values: Any,
        probabilities: Any,
        x_order: SortOrder | str = SortOrder.ASCENDING,
        probability_order: SortOrder | str = SortOrder.ASCENDING,
        *,
        strict_x: bool = False,
        strict_p: bool = True,
    ) -> None:
        self._x = np.asarray(values, dtype=np.float64).ravel().copy()
        self._p = np.asarray(probabilities, dtype=np.float64).ravel().copy()
        self._x_order = SortOrder(x_order)
        self._p_order = SortOrder(probability_order)
        self._strict_x = bool(strict_x)
        self._strict_p = bool(strict_p)
        self._x_transform = Transform.NONE
        self._p_transform = Transform.NORMAL_Z
        self._extrapolation = Extrapolation.NONE
        self._rebuild()

    @property
    def probability_order(self) -> str:
        return self._p_order.value

    @property
    def x_order(self) -> str:
        return self._x_order.value

    def _rebuild(self) -> None:
        self._ch = None
        if self._validation_error() is not None:
            return
        pt = "NormalZ" if self._p_transform == Transform.NORMAL_Z else "None"
        p_desc = self._p_order == SortOrder.DESCENDING
        self._ch = ch.dist_empirical(
            self._x,
            self._p,
            p_transform=pt,
            p_descending=p_desc,
            extrapolation=self._extrapolation.value.lower(),
            strict_x=self._strict_x,
            strict_p=self._strict_p,
        )

    def _validation_error(self) -> str | None:
        x, p = self._x, self._p
        if x.size != p.size:
            return "X and Y arrays must have the same length."
        if x.size < 2:
            return "Empirical distribution requires at least two points."
        for v in x:
            if math.isnan(v):
                return "X value can not be NaN."
            if math.isinf(v):
                return "X value can not be infinity. X values must increase."
        for v in p:
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                return "Empirical probabilities must be finite and between zero and one."
        x_asc = self._x_order == SortOrder.ASCENDING
        for i in range(1, x.size):
            if x_asc:
                if self._strict_x and x[i] <= x[i - 1]:
                    return "X values must be strictly increasing."
                if not self._strict_x and x[i] < x[i - 1]:
                    return "X values must increase."
            else:
                if self._strict_x and x[i] >= x[i - 1]:
                    return "X values must be strictly decreasing."
                if not self._strict_x and x[i] > x[i - 1]:
                    return "X values must decrease."
        p_asc = self._p_order == SortOrder.ASCENDING
        for i in range(1, p.size):
            if p_asc:
                if p[i] < p[i - 1]:
                    return "Y values must increase."
                if self._strict_p and p[i] == p[i - 1]:
                    return "Y values must be strictly increasing."
            else:
                if p[i] > p[i - 1]:
                    return "Y values must decrease."
                if self._strict_p and p[i] == p[i - 1]:
                    return "Y values must be strictly decreasing."
        return None

    @property
    def parameters_valid(self) -> bool:
        if self._validation_error() is not None:
            return False
        if self._ch is None:
            return False
        return bool(self._ch.is_valid)

    @classmethod
    def from_paired_data(cls, paired_data: Any) -> Empirical:
        return cls(
            paired_data.x,
            paired_data.y,
            x_order=paired_data.x_order,
            probability_order=paired_data.y_order,
            strict_x=bool(getattr(paired_data, "strict_x", False)),
            strict_p=bool(getattr(paired_data, "strict_y", False)),
        )

    @classmethod
    def from_sample(
        cls,
        sample: Any,
        plotting_position: PlottingPosition | str = PlottingPosition.WEIBULL,
    ) -> Empirical:
        x = np.sort(np.asarray(sample, dtype=np.float64).ravel())
        pp_map = {
            PlottingPosition.WEIBULL: "weibull",
            PlottingPosition.MEDIAN: "median",
            PlottingPosition.BLOM: "blom",
            PlottingPosition.CUNNANE: "cunnane",
            PlottingPosition.GRINGORTEN: "gringorten",
            PlottingPosition.HAZEN: "hazen",
        }
        p = np.asarray(ch.plotting_positions(x.size, method=pp_map[PlottingPosition(plotting_position)]), dtype=np.float64)
        return cls(x, p)

    @property
    def x_transform(self) -> Transform:
        return self._x_transform

    @x_transform.setter
    def x_transform(self, value: Transform | str) -> None:
        self._ensure_mutable()
        self._x_transform = Transform(value)

    @property
    def probability_transform(self) -> Transform:
        return self._p_transform

    @probability_transform.setter
    def probability_transform(self, value: Transform | str) -> None:
        self._ensure_mutable()
        self._p_transform = Transform(value)
        self._rebuild()

    @property
    def extrapolation(self) -> Extrapolation:
        return self._extrapolation

    @extrapolation.setter
    def extrapolation(self, value: Extrapolation | str) -> None:
        self._ensure_mutable()
        self._extrapolation = Extrapolation(value)
        self._rebuild()

    @property
    def minimum(self) -> float:
        return float(np.min(self._x)) if self._x.size else math.nan

    @property
    def maximum(self) -> float:
        return float(np.max(self._x)) if self._x.size else math.nan

    @property
    def net(self) -> Any:
        return self

    def _opd(self):
        from pynumerics.data import OrderedPairedData
        return OrderedPairedData(
            self._x, self._p,
            strict_x=False, x_order=self._x_order,
            strict_y=False, y_order=self._p_order,
        )

    def cdf(self, x: Any) -> Any:
        err = self._validation_error()
        if err is not None:
            raise ValueError(err)
        if self._x_transform == Transform.LOGARITHMIC or self._ch is None or not self._ch.is_valid:
            opd = self._opd()
            y = opd.get_y_from_x(x, x_transform=self._x_transform, y_transform=self._p_transform, extrapolation=self._extrapolation)
            if self._p_order == SortOrder.DESCENDING:
                return float(1.0 - y) if is_scalar_input(x) else (1.0 - np.asarray(y, dtype=np.float64))
            return y
        return super().cdf(x)

    def inverse_cdf(self, probability: Any) -> Any:
        err = self._validation_error()
        if err is not None:
            raise ValueError(err)
        p_arr = np.atleast_1d(np.asarray(probability, dtype=np.float64))
        if np.any(np.isnan(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
            raise ValueError("Probability must be between 0 and 1.")
        if self._x_transform == Transform.LOGARITHMIC or self._ch is None or not self._ch.is_valid:
            opd = self._opd()
            p_query = (1.0 - np.asarray(probability, dtype=np.float64)) if self._p_order == SortOrder.DESCENDING else probability
            if is_scalar_input(probability):
                p_query = float(p_query)
            return opd.get_x_from_y(p_query, x_transform=self._x_transform, y_transform=self._p_transform, extrapolation=self._extrapolation)
        return super().inverse_cdf(probability)


class KernelDensity(UnivariateDistribution):
    _type_name = "KernelDensity"

    def __init__(
        self,
        sample: Any,
        kernel: KernelType | str = KernelType.GAUSSIAN,
        bandwidth: float | None = None,
        weights: Any = None,
        *,
        bounded_by_data: bool = True,
    ) -> None:
        self._sample = np.asarray(sample, dtype=np.float64).ravel().copy()
        self._kernel = KernelType(kernel)
        self._bandwidth = None if bandwidth is None else float(bandwidth)
        self._bounded_by_data = bool(bounded_by_data)
        self._rebuild()

    def _rebuild(self) -> None:
        self._ch = ch.dist_kde(
            self._sample,
            kernel=self._kernel.value,
            bandwidth=self._bandwidth,
            bounded_by_data=self._bounded_by_data,
        )

    @property
    def bounded_by_data(self) -> bool:
        return self._bounded_by_data

    @bounded_by_data.setter
    def bounded_by_data(self, value: bool) -> None:
        self._ensure_mutable()
        self._bounded_by_data = bool(value)
        self._rebuild()


# Generate remaining flat classes dynamically
Gumbel = _make_flat_class("Gumbel", _DEFAULTS["Gumbel"], ("location", "scale"))
class LnNormal(UnivariateDistribution):
    _type_name = "LnNormal"

    def __init__(self, mean: float = 10.0, standard_deviation: float = 10.0) -> None:
        super().__init__(ch.Distribution("LnNormal", [float(mean), float(standard_deviation)]))

    @classmethod
    def from_log_parameters(cls, mu: float, sigma: float) -> LnNormal:
        m = math.exp(float(mu) + 0.5 * float(sigma) ** 2)
        sd = m * math.sqrt(math.expm1(float(sigma) ** 2))
        return cls(m, sd)
PearsonTypeIII = _make_flat_class("PearsonTypeIII", _DEFAULTS["PearsonTypeIII"])
Uniform = _make_flat_class("Uniform", _DEFAULTS["Uniform"])
Beta = _make_flat_class("Beta", _DEFAULTS["Beta"], ("alpha", "beta"))
Poisson = _make_flat_class("Poisson", _DEFAULTS["Poisson"], ("rate",))
Bernoulli = _make_flat_class("Bernoulli", _DEFAULTS["Bernoulli"])
Binomial = _make_flat_class("Binomial", _DEFAULTS["Binomial"])
Cauchy = _make_flat_class("Cauchy", _DEFAULTS["Cauchy"])
ChiSquared = _make_flat_class("ChiSquared", _DEFAULTS["ChiSquared"], ("degrees_of_freedom",))
Deterministic = _make_flat_class("Deterministic", _DEFAULTS["Deterministic"], ("value",))
Exponential = _make_flat_class("Exponential", _DEFAULTS["Exponential"])
GammaDistribution = _make_flat_class("GammaDistribution", _DEFAULTS["GammaDistribution"], ("scale", "shape"))
GeneralizedBeta = _make_flat_class("GeneralizedBeta", _DEFAULTS["GeneralizedBeta"])
GeneralizedLogistic = _make_flat_class("GeneralizedLogistic", _DEFAULTS["GeneralizedLogistic"], ("location", "scale", "shape"))
GeneralizedNormal = _make_flat_class("GeneralizedNormal", _DEFAULTS["GeneralizedNormal"], ("location", "scale", "shape"))
Geometric = _make_flat_class("Geometric", _DEFAULTS["Geometric"])
InverseChiSquared = _make_flat_class("InverseChiSquared", _DEFAULTS["InverseChiSquared"])
InverseGamma = _make_flat_class("InverseGamma", _DEFAULTS["InverseGamma"])
Logistic = _make_flat_class("Logistic", _DEFAULTS["Logistic"])
NoncentralT = _make_flat_class("NoncentralT", _DEFAULTS["NoncentralT"])
Pareto = _make_flat_class("Pareto", _DEFAULTS["Pareto"])
Pert = _make_flat_class("Pert", _DEFAULTS["Pert"])
PertPercentile = _make_flat_class("PertPercentile", _DEFAULTS["PertPercentile"])
PertPercentileZ = _make_flat_class("PertPercentileZ", _DEFAULTS["PertPercentileZ"])
Rayleigh = _make_flat_class("Rayleigh", _DEFAULTS["Rayleigh"])
StudentT = _make_flat_class("StudentT", _DEFAULTS["StudentT"], ("location", "scale", "degrees_of_freedom"))
Triangular = _make_flat_class("Triangular", _DEFAULTS["Triangular"])
TruncatedNormal = _make_flat_class("TruncatedNormal", _DEFAULTS["TruncatedNormal"])
UniformDiscrete = _make_flat_class("UniformDiscrete", _DEFAULTS["UniformDiscrete"])
VonMises = _make_flat_class("VonMises", _DEFAULTS["VonMises"])
Weibull = _make_flat_class("Weibull", _DEFAULTS["Weibull"], ("scale", "shape"))


_FAMILIES_MUT: dict[str, type[UnivariateDistribution]] = {
    cls._type_name: cls
    for cls in [
        Bernoulli, Beta, Binomial, Cauchy, ChiSquared, CompetingRisks, Deterministic, Empirical,
        Exponential, GammaDistribution, GeneralizedBeta, GeneralizedExtremeValue, GeneralizedLogistic,
        GeneralizedNormal, GeneralizedPareto, Geometric, Gumbel, InverseChiSquared, InverseGamma,
        KappaFour, KernelDensity, LnNormal, LogNormal, LogPearsonTypeIII, Logistic, Mixture,
        NoncentralT, Normal, Pareto, PearsonTypeIII, Pert, PertPercentile, PertPercentileZ,
        Poisson, Rayleigh, StudentT, Triangular, TruncatedNormal, Uniform, UniformDiscrete,
        VonMises, Weibull,
    ]
}
_FOLDED_FAMILIES = {fold_name(k): k for k in _FAMILIES_MUT}
FAMILIES: Mapping[str, type[UnivariateDistribution]] = types.MappingProxyType(_FAMILIES_MUT)


def create_distribution(family: str, parameters: Any | None = None) -> UnivariateDistribution:
    key = family if family in _FAMILIES_MUT else _FOLDED_FAMILIES.get(fold_name(family))
    if key is None:
        raise ValueError(f"Unknown distribution family: {family!r}")
    cls = _FAMILIES_MUT[key]
    if key in ("CompetingRisks", "Mixture", "Empirical", "KernelDensity"):
        raise ValueError(f"{key} cannot be constructed from a flat parameter list.")
    if parameters is None:
        return cls()
    params = [float(v) for v in np.asarray(parameters, dtype=np.float64).ravel()]
    return cls(*params)


def from_xml(xml: str) -> UnivariateDistribution:
    node = ElementTree.fromstring(xml)
    fam = node.attrib.get("Type")
    if fam == "CompetingRisks":
        comp_elem = node.find("Components")
        if comp_elem is not None:
            comps = [from_xml(ElementTree.tostring(child, encoding="unicode")) for child in comp_elem]
        else:
            dist_attr = node.attrib.get("Distributions", "")
            param_attr = node.attrib.get("Parameters", "")
            types = [t for t in dist_attr.split("|") if t]
            raw_params = [float(v) for v in param_attr.split("|") if v != ""]
            comps = []
            offset = 0
            for t in types:
                d_default = create_distribution(t)
                n_p = d_default.number_of_parameters
                comps.append(create_distribution(t, raw_params[offset : offset + n_p]))
                offset += n_p
        cr = CompetingRisks(comps)
        if "MinimumOfRandomVariables" in node.attrib:
            cr.minimum_of_random_variables = node.attrib["MinimumOfRandomVariables"].lower() == "true"
        if "Dependency" in node.attrib:
            cr.dependency = node.attrib["Dependency"]
        if "XTransform" in node.attrib:
            cr.x_transform = node.attrib["XTransform"]
        if "ProbabilityTransform" in node.attrib:
            cr.probability_transform = node.attrib["ProbabilityTransform"]
        if "PRNGSeed" in node.attrib:
            cr.prng_seed = int(node.attrib["PRNGSeed"])
        return cr
    if fam not in _FAMILIES_MUT:
        raise ValueError(f"Unknown XML distribution Type: {fam!r}")
    names = _XML_PARAM_NAMES.get(fam, ())
    vals = [float(node.attrib[n]) for n in names if n in node.attrib]
    return create_distribution(fam, vals if vals else None)


_STD_NORMAL = ch.Distribution("Normal", [0.0, 1.0])


def standard_pdf(z: Any) -> Any:
    record_corehydro("distributions.standard_pdf")
    scalar = is_scalar_input(z)
    arr = np.asarray(z, dtype=np.float64)
    if scalar:
        return float(_STD_NORMAL.pdf(float(arr)))
    return np.asarray(_STD_NORMAL.pdf(arr), dtype=np.float64)


def standard_cdf(z: Any) -> Any:
    record_corehydro("distributions.standard_cdf")
    scalar = is_scalar_input(z)
    arr = np.asarray(z, dtype=np.float64)
    if scalar:
        return float(_STD_NORMAL.cdf(float(arr)))
    return np.asarray(_STD_NORMAL.cdf(arr), dtype=np.float64)


def standard_z(p: Any) -> Any:
    record_corehydro("distributions.standard_z")
    scalar = is_scalar_input(p)
    arr = np.asarray(p, dtype=np.float64)
    if scalar:
        return float(_STD_NORMAL.quantile(float(arr)))
    return np.asarray(_STD_NORMAL.quantile(arr), dtype=np.float64)


def poisson_inverse_cdf(rates: Any, probabilities: Any) -> Any:
    record_corehydro("distributions.poisson_inverse_cdf")
    scalar = is_scalar_input(rates) and is_scalar_input(probabilities)
    r_arr, p_arr = np.broadcast_arrays(np.asarray(rates, dtype=np.float64), np.asarray(probabilities, dtype=np.float64))
    out = np.empty(r_arr.size, dtype=np.float64)
    for i, (lam, p) in enumerate(zip(r_arr.ravel(), p_arr.ravel())):
        out[i] = float(ch.Distribution("Poisson", [float(lam)]).quantile(float(p)))
    return float(out[0]) if scalar else out.reshape(r_arr.shape)
