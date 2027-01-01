"""Self-contained tests for the corehydropy-backed pynumerics drop-in package."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import corehydropy as ch
import pynumerics
from pynumerics import (
    bootstrap,
    copulas,
    data,
    distributions as dist,
    goodness_of_fit,
    hypothesis_tests,
    integration,
    linalg,
    mathematics,
    multivariate,
    regional,
    roots,
    sampling,
    special,
    statistics,
)
from pynumerics.enums import ImportanceDistribution, KernelType, SortOrder, WeightType


def test_zero_dotnet_loaded_and_identity() -> None:
    info = pynumerics.get_runtime_info()
    assert info["backend"] == "corehydropy"
    ident = pynumerics.numerics_identity()
    assert ident.version == pynumerics.NUMERICS_ASSEMBLY_VERSION
    assert ident.is_packaged
    assert pynumerics.__version__ == "2.3.0"
    dotnet_mods = [
        m for m in sys.modules if any(tok in m.lower() for tok in ("clr", "pythonnet", "dotnet"))
    ]
    assert dotnet_mods == []


def test_distributions_and_standard_error_parity() -> None:
    gev = dist.GeneralizedExtremeValue(100.0, 10.0, -0.05)
    assert math.isclose(gev.inverse_cdf(0.99), ch.qgev(0.99, 100.0, 10.0, -0.05), rel_tol=0.0, abs_tol=0.0)
    assert dist.GeneralizedExtremeValue.validate_parameters([1.0, 1.0, 0.0]) is None
    assert dist.GeneralizedExtremeValue.validate_parameters([1.0, -1.0, 0.0]) is not None

    # All newly wired IStandardError families produce finite SPD covariance matrices
    for d in (
        dist.Gumbel(10.0, 2.0),
        dist.Normal(10.0, 2.0),
        dist.LnNormal(10.0, 3.0),
        dist.Exponential(2.0),
        dist.Logistic(5.0, 1.5),
        dist.GammaDistribution(2.0, 3.0),
        dist.Weibull(2.0, 3.0),
    ):
        cov = d.parameter_covariance(50)
        assert cov.shape == (d.number_of_parameters, d.number_of_parameters)
        assert np.all(np.isfinite(cov))
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)
        assert d.quantile_variance(0.9, 50) > 0.0

    # Poisson GEV <-> GPD round-trip including tiny shape
    gpd = dist.GeneralizedPareto.from_poisson_generalized_extreme_value(2.0, 100.0, 10.0, -1e-12)
    gev2 = dist.GeneralizedExtremeValue.from_poisson_generalized_pareto(2.0, gpd.location, gpd.scale, gpd.shape)
    np.testing.assert_allclose(gev2.parameters, [100.0, 10.0, -1e-12], rtol=1e-11)


def test_composites_empirical_kde_and_xml() -> None:
    # Empirical plateau (strict_p=False via OrderedPairedData) vs strict default
    opd = data.OrderedPairedData([1.0, 2.0, 3.0], [0.5, 0.5, 0.9], strict_y=False)
    emp = dist.Empirical.from_paired_data(opd)
    assert emp.parameters_valid
    assert emp.inverse_cdf(0.75) > 2.0

    bad = dist.Empirical([1.0, math.inf, 3.0], [0.1, 0.5, 0.9])
    assert not bad.parameters_valid
    with pytest.raises(ValueError, match="infinity"):
        bad.inverse_cdf(0.5)

    # KernelDensity bounded_by_data toggle
    kde = dist.KernelDensity([0.0], KernelType.EPANECHNIKOV, 20.0)
    assert math.isnan(kde.inverse_cdf(0.3))
    kde.bounded_by_data = False
    assert math.isfinite(kde.cdf(0.0))

    # CompetingRisks XML round-trip (including nested)
    inner = dist.CompetingRisks(
        [dist.GeneralizedExtremeValue(10.0, 2.0, -0.1), dist.GeneralizedExtremeValue(12.0, 3.0, 0.05)]
    )
    inner.minimum_of_random_variables = False
    outer = dist.CompetingRisks([inner, dist.GeneralizedExtremeValue(11.0, 1.0, 0.0)])
    xml = outer.to_xml()
    assert "<Components>" in xml
    restored = dist.from_xml(xml)
    assert isinstance(restored, dist.CompetingRisks)
    assert math.isclose(restored.cdf(15.0), outer.cdf(15.0), rel_tol=1e-14)


def test_sampling_mersenne_twister_and_stratification() -> None:
    rng1 = sampling.MersenneTwister(12345)
    rng2 = sampling.MersenneTwister(12345)
    u = rng1.next_doubles(5)
    assert np.array_equal(u, ch.mersenne_twister(5, seed=12345))
    raw = [rng2.gen_rand_int32() for _ in range(5)]
    assert len(raw) == 5 and all(isinstance(v, int) and 0 <= v < 2**32 for v in raw)

    bins = sampling.stratify_probabilities(0.01, 0.99, 10, ImportanceDistribution.GUMBEL, True)
    assert len(bins) == 10
    assert math.isclose(float(np.sum(bins.weight)), 1.0, rel_tol=1e-12)


def test_statistics_and_column_bitwise_parity() -> None:
    rng = np.random.default_rng(7)
    mat = rng.gamma(2.0, 3.0, size=(80, 4))
    col_m, excl = statistics.column_means(mat)
    assert np.all(excl == 0)
    assert col_m.tolist() == [statistics.mean(mat[:, j]) for j in range(4)]

    col_p, _ = statistics.column_percentiles(mat, 0.5)
    assert col_p.shape == (4,)
    assert col_p.tolist() == [statistics.percentile(mat[:, j], 0.5) for j in range(4)]

    w = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.array([10.0, 20.0, 30.0, 40.0])
    assert math.isclose(statistics.mean(x, w), 30.0, rel_tol=1e-14)
    assert statistics.variance(x, w, WeightType.FREQUENCY) > 0.0
    assert statistics.variance(x, w, WeightType.RELIABILITY) > 0.0


def test_multivariate_copulas_bootstrap_and_regional() -> None:
    mvn = multivariate.MultivariateNormal([0.0, 1.0], [[1.0, 0.3], [0.3, 2.0]])
    draws = mvn.generate_random_values(20, seed=42)
    assert draws.shape == (20, 2)

    mvt = multivariate.MultivariateStudentT(5.0, [0.0, 0.0], [[1.0, 0.2], [0.2, 1.0]])
    assert mvt.generate_random_values(10, seed=42).shape == (10, 2)

    cop = copulas.GumbelCopula(2.0)
    cop.theta = 2.5
    assert math.isclose(cop.theta, 2.5)
    assert cop.cdf(0.5, 0.5) > 0.25

    ba = bootstrap.BootstrapAnalysis(dist.Gumbel(10.0, 2.0), "MaximumLikelihood", 40, replications=100, prng_seed=9)
    res = ba.estimate([0.5, 0.9], 0.1)
    assert res.mean_curve.shape == (2,)
    assert res.confidence_intervals.shape == (2, 2)
    assert np.all(res.confidence_intervals[:, 0] <= res.confidence_intervals[:, 1])

    # Regional L-moments
    sites = [dist.GeneralizedExtremeValue(10.0, 2.0, -0.05).generate_random_values(30, seed=100 + i) for i in range(6)]
    rd = regional.RegionalData.from_samples(sites, [f"S{i}" for i in range(6)])
    ht = regional.RegionalHomogeneityTest(rd, 50, seed=11)
    assert math.isfinite(ht.h1)
    assert set(ht.z.keys()) == {"GLO", "GEV", "GNO", "PE3", "GPA"}
    assert regional.RegionalData.discordancy_critical_value(10) == 2.4906
    assert regional.RegionalData.discordancy_critical_value(3) == 3.0


def test_linalg_special_roots_integration_and_tests() -> None:
    a = np.array([[2.0, 0.5], [0.5, 1.5]])
    svd = linalg.SingularValueDecomposition(a)
    np.testing.assert_allclose(svd.u @ np.diag(svd.w) @ svd.v.T, a, atol=1e-12)

    bad = np.array([[1.0, 1.2], [1.2, 1.0]])
    spd = linalg.make_symmetric_positive_definite(bad)
    assert np.all(np.linalg.eigvalsh(spd) > 0.0)

    assert math.isclose(special.gamma_function(5.0), 24.0, rel_tol=1e-12)
    assert math.isclose(mathematics.compensated_sum([1e16, 1.0, -1e16]), 1.0, rel_tol=1e-14)

    r = roots.brent_solve(lambda x: x * x - 2.0, 0.0, 2.0, tolerance=0.0)
    assert math.isclose(r, math.sqrt(2.0), rel_tol=1e-12)

    q = integration.integrate_adaptive_gauss_kronrod(math.sin, 0.0, math.pi, absolute_tolerance=0.0)
    assert math.isclose(q.value, 2.0, rel_tol=1e-10)

    x = dist.Normal(0.0, 1.0).generate_random_values(30, seed=5)
    assert goodness_of_fit.kolmogorov_smirnov(x, dist.Normal(0.0, 1.0)) >= 0.0
    assert 0.0 <= hypothesis_tests.mann_kendall_test(x) <= 1.0
