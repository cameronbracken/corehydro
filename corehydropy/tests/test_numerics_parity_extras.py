"""Tests for newly added Numerics parity verbs and stateful C++ handles."""

import math

import numpy as np
import pytest

import corehydropy as ch
from corehydropy import _core


def test_standard_error_newly_wired():
    for fam, params in [
        ("Gumbel", [100.0, 10.0]),
        ("LnNormal", [100.0, 20.0]),
        ("Normal", [10.0, 2.0]),
        ("Exponential", [5.0, 10.0]),
        ("Logistic", [10.0, 2.0]),
        ("GammaDistribution", [10.0, 2.0]),
        ("Weibull", [10.0, 2.0]),
    ]:
        d = ch.Distribution(fam, params)
        cov = d.parameter_covariance(50, method="mle")
        assert cov.shape == (2, 2)
        assert np.all(np.isfinite(cov))
        assert cov[0, 0] > 0.0 and cov[1, 1] > 0.0
        qv = d.quantile_variance(0.9, 50, method="mle")
        assert math.isfinite(qv) and qv > 0.0
        grad = d.quantile_gradient(0.9)
        assert grad.shape == (2,)
        assert np.all(np.isfinite(grad))


def test_poisson_gev_gpd_roundtrip():
    gev = ch.gev_from_poisson_gpd(2.0, 100.0, 10.0, -1e-12)
    gpd = ch.gpd_from_poisson_gev(2.0, *gev.params)
    assert np.allclose(gpd.params, [100.0, 10.0, -1e-12], rtol=1e-12, atol=1e-12)


def test_toolbox_linalg_special_weighted_sampling():
    a = np.array([[3.0, 1.0], [1.0, 3.0]])
    svd = ch.svd_decomposition(a)
    assert svd["rank"] == 2
    assert np.allclose(svd["w"], [4.0, 2.0], atol=1e-12)
    x = ch.svd_solve(a, [4.0, 4.0])
    assert np.allclose(x, [1.0, 1.0], atol=1e-12)
    assert np.allclose(ch.matrix_multiply(a, a), a @ a, atol=1e-12)

    bad = np.array([[1.0, 1.1], [1.1, 1.0]])
    spd = ch.make_symmetric_positive_definite(bad)
    assert np.all(np.linalg.eigvalsh(spd) > 0.0)
    reg = ch.regularize_matrix(bad)
    assert np.all(np.linalg.eigvalsh(reg) > 0.0)

    assert np.allclose(ch.gamma_func([5.0]), [24.0], atol=1e-12)
    assert np.allclose(ch.log_gamma([5.0]), [math.log(24.0)], atol=1e-12)
    bi = ch.beta_incomplete(2.0, 3.0, 0.5)
    assert np.allclose(ch.beta_incomplete_inverse(2.0, 3.0, bi), [0.5], atol=1e-12)
    ig = ch.lower_incomplete_gamma(2.0, 1.5)
    assert np.allclose(ch.inverse_lower_incomplete_gamma(2.0, ig), [1.5], atol=1e-12)
    assert np.allclose(ch.compensated_cumulative_sum([1.0, 2.0, 3.0]), [1.0, 3.0, 6.0])

    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ws = [1.0, 2.0, 3.0, 2.0, 1.0]
    assert ch.weighted_mean(xs, ws) == pytest.approx(3.0)
    assert ch.weighted_variance(xs, ws, "reliability") > 0.0
    assert ch.weighted_sd(xs, ws, "frequency") > 0.0
    assert ch.weighted_skewness(xs, ws) == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(ch.weighted_kurtosis(xs, ws))
    assert ch.percentile(xs, [0.5], weights=ws)[0] == pytest.approx(3.0)

    sp = ch.stratify_probabilities(0.1, 0.9, 4, importance="uniform", exhaustive=True)
    assert np.isclose(np.sum(sp["weight"]), 1.0)
    assert sp["weight"][0] == pytest.approx(0.3)
    sep = ch.stratify_exceedance_probabilities(0.001, 0.99, 10, importance="normal", exhaustive=True)
    assert np.isclose(np.sum(sep["weight"]), 1.0)

    mt1 = ch.mersenne_twister(5, seed=12345)
    mt2 = ch.mersenne_twister(5, seed=12345)
    assert np.array_equal(mt1, mt2)

    rng_h = _core.MersenneTwisterHandle(12345)
    raw = rng_h.gen_rand_int32s(5)
    assert len(raw) == 5
    rng_h2 = _core.MersenneTwisterHandle(12345)
    assert [rng_h2.gen_rand_int32() for _ in range(5)] == raw


def test_uncertainty_curves_and_handles():
    parent = ch.Distribution("Gumbel", [100.0, 10.0])
    sampled = [
        ch.Distribution("Gumbel", [98.0, 9.5]),
        ch.Distribution("Gumbel", [100.0, 10.0]),
        ch.Distribution("Gumbel", [102.0, 10.5]),
    ]
    probs = [0.5, 0.9, 0.99]
    res = ch.uncertainty_curves(parent, sampled, probs, weights=[1.0, 2.0, 1.0])
    assert res["mean_curve"].shape == (3,)
    assert np.all(res["upper"] >= res["lower"])

    # Stateful handles: non-finite inputs + BootstrapAnalysis
    dh = _core.DistributionHandle.from_family("Normal", [0.0, 1.0])
    assert dh.cdf(math.inf) == 1.0
    assert dh.cdf(-math.inf) == 0.0
    assert dh.pdf(math.inf) == 0.0

    gh = _core.DistributionHandle.from_family("GeneralizedExtremeValue", [100.0, 10.0, -0.1])
    ba = _core.BootstrapAnalysisHandle(gh, "lmom", 30, 100, 42)
    members = ba.distributions()
    assert len(members) == 100
    est = ba.estimate([0.5, 0.9])
    assert len(est.mean_curve) == 2

    mt = _core.MersenneTwisterHandle(12345)
    assert np.array_equal(mt.next_doubles(5), ch.mersenne_twister(5, seed=12345))
