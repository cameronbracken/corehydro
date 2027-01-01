"""Sampling designs backed 100% by corehydropy C++ core (stratification, LHS, Mersenne Twister)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator
import numpy as np
import corehydropy as ch
from corehydropy import _core

from pynumerics._tracker import record_corehydro
from pynumerics.enums import ImportanceDistribution


@dataclass(frozen=True)
class StratificationBin:
    lower_bound: float
    upper_bound: float
    weight: float
    midpoint: float

    def contains(self, x: float) -> bool:
        return self.lower_bound <= x < self.upper_bound

    def compare_to(self, other: StratificationBin) -> int:
        if self.lower_bound >= other.upper_bound:
            return 1
        if self.upper_bound <= other.lower_bound:
            return -1
        raise ValueError("Stratification bins overlap.")


class StratificationBins:
    def __init__(self, bins: list[StratificationBin]) -> None:
        self._bins = tuple(bins)
        self.lower = np.array([b.lower_bound for b in self._bins], dtype=np.float64)
        self.upper = np.array([b.upper_bound for b in self._bins], dtype=np.float64)
        self.weight = np.array([b.weight for b in self._bins], dtype=np.float64)

    @property
    def lower_bound(self) -> np.ndarray:
        return self.lower

    @property
    def upper_bound(self) -> np.ndarray:
        return self.upper

    @property
    def midpoint(self) -> np.ndarray:
        return np.array([b.midpoint for b in self._bins], dtype=np.float64)

    @property
    def bins(self) -> tuple[StratificationBin, ...]:
        return self._bins

    def __len__(self) -> int:
        return len(self._bins)

    def __getitem__(self, idx: int) -> StratificationBin:
        return self._bins[idx]

    def __iter__(self) -> Iterator[StratificationBin]:
        return iter(self._bins)


def stratify_x_values(
    lower: float,
    upper: float,
    number_of_bins: int,
    is_logarithmic: bool = False,
) -> StratificationBins:
    record_corehydro("sampling.stratify_x_values")
    res = ch.stratify(
        float(lower),
        float(upper),
        int(number_of_bins),
        logarithmic=bool(is_logarithmic),
        probability=False,
    )
    bins = [
        StratificationBin(float(lo), float(hi), float(w), float(mid))
        for lo, hi, mid, w in zip(res["lower"], res["upper"], res["midpoint"], res["weight"])
    ]
    return StratificationBins(bins)


_IMP_MAP = {
    ImportanceDistribution.UNIFORM: "uniform",
    ImportanceDistribution.NORMAL: "normal",
    ImportanceDistribution.GUMBEL: "gumbel",
    ImportanceDistribution.LOG10_UNIFORM: "log10_uniform",
}


def stratify_probabilities(
    lower: float,
    upper: float,
    number_of_bins: int,
    importance: ImportanceDistribution | str = ImportanceDistribution.UNIFORM,
    is_exhaustive: bool = True,
) -> StratificationBins:
    record_corehydro("sampling.stratify_probabilities")
    imp = _IMP_MAP[ImportanceDistribution(importance)]
    res = ch.stratify_probabilities(
        float(lower),
        float(upper),
        int(number_of_bins),
        importance=imp,
        exhaustive=bool(is_exhaustive),
    )
    bins = [
        StratificationBin(float(lo), float(hi), float(w), float(mid))
        for lo, hi, mid, w in zip(res["lower"], res["upper"], res["midpoint"], res["weight"])
    ]
    return StratificationBins(bins)


def latin_hypercube(
    sample_size: int,
    dimension: int = 1,
    seed: int | None = None,
    *,
    median: bool = False,
) -> np.ndarray:
    record_corehydro("sampling.latin_hypercube")
    out = ch.latin_hypercube(int(sample_size), int(dimension), seed=seed, median=median)
    return np.asarray(out, dtype=np.float64).reshape(int(sample_size), int(dimension))


class MersenneTwister:
    """Native C++ MersenneTwister handle matching RMC.Numerics bit-for-bit."""

    def __init__(self, seed: int | None = None) -> None:
        record_corehydro("sampling.MersenneTwister")
        self._rng = _core.MersenneTwisterHandle(None if seed is None else int(seed))

    def next_double(self) -> float:
        return float(self._rng.next_double())

    def next_doubles(self, n: int) -> np.ndarray:
        return np.asarray(self._rng.next_doubles(int(n)), dtype=np.float64)

    def next_int(self) -> int:
        return int(self._rng.next_int())

    def gen_rand_int32(self) -> int:
        return int(self._rng.gen_rand_int32())

    def gen_rand_int32s(self, n: int) -> np.ndarray:
        return np.asarray(self._rng.gen_rand_int32s(int(n)), dtype=np.uint32)

    def next_ints(self, n: int) -> np.ndarray:
        return np.asarray(self._rng.next_ints(int(n)), dtype=np.int64)

    def next_integers(self, n: int) -> np.ndarray:
        return self.next_ints(n)
