"""Python enums mirroring the Numerics enums."""

from __future__ import annotations

import enum
from typing import Any

from pynumerics._util import fold_name


class NetEnum(enum.Enum):
    @classmethod
    def _missing_(cls, value: Any) -> NetEnum | None:
        if not isinstance(value, str):
            return None
        key = fold_name(value)
        for member in cls:
            if fold_name(str(member.value)) == key or fold_name(member.name) == key:
                return member
        return None


class EstimationMethod(NetEnum):
    MAXIMUM_LIKELIHOOD = "MaximumLikelihood"
    METHOD_OF_MOMENTS = "MethodOfMoments"
    METHOD_OF_LINEAR_MOMENTS = "MethodOfLinearMoments"
    METHOD_OF_PERCENTILES = "MethodOfPercentiles"


class SortOrder(NetEnum):
    ASCENDING = "Ascending"
    DESCENDING = "Descending"
    NONE = "None"


class Transform(NetEnum):
    NONE = "None"
    LOGARITHMIC = "Logarithmic"
    NORMAL_Z = "NormalZ"


class Extrapolation(NetEnum):
    NONE = "None"
    BELOW = "Below"
    ABOVE = "Above"
    BOTH = "Both"


class PlottingPosition(NetEnum):
    WEIBULL = "Weibull"
    MEDIAN = "Median"
    BLOM = "Blom"
    CUNNANE = "Cunnane"
    GRINGORTEN = "Gringorten"
    HAZEN = "Hazen"
    KAPLAN_MEIER = "KaplanMeier"


class ImportanceDistribution(NetEnum):
    GUMBEL = "Gumbel"
    NORMAL = "Normal"
    UNIFORM = "Uniform"
    LOG10_UNIFORM = "Log10Uniform"


class WeightType(NetEnum):
    FREQUENCY = "Frequency"
    RELIABILITY = "Reliability"


class KernelType(NetEnum):
    EPANECHNIKOV = "Epanechnikov"
    GAUSSIAN = "Gaussian"
    TRIANGULAR = "Triangular"
    UNIFORM = "Uniform"


class AutocorrelationType(NetEnum):
    CORRELATION = "Correlation"
    COVARIANCE = "Covariance"
    PARTIAL = "Partial"


__all__ = [
    "AutocorrelationType", "EstimationMethod", "Extrapolation", "ImportanceDistribution", "KernelType", "NetEnum",
    "PlottingPosition", "SortOrder", "Transform", "WeightType",
]
