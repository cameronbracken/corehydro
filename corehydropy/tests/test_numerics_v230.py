"""Comprehensive unit tests for Numerics v2.3.0 Python bindings."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import corehydropy as ch
from corehydropy import (
    Distribution,
    TimeSeries,
    autocorrelation,
    bessel_i0e,
    bessel_i1e,
    beta_log,
    bluestein_fft,
    bootstrap_custom,
    chebyshev_eval,
    column_gof_uniform,
    column_statistics,
    compensated_sum,
    convolve_fft,
    dist_truncated,
    effective_sample_size,
    eigen_symmetric,
    expm1_accurate,
    gof_test,
    hypot_vec,
    hypothesis_test,
    knapsack,
    l_moments,
    log1p_accurate,
    log_sum_exp,
    ml_elastic_net,
    ml_gpr,
    ml_kriging,
    ml_pca,
    ml_pca_inverse_transform,
    mvdist_multinomial,
    mvdist_student_t,
    optim_minimize,
    pareto_crowding_distance,
    pareto_dominates,
    pareto_front,
    pareto_gd,
    pareto_hypervolume,
    pareto_igd,
    pareto_non_dominated_sort,
    percentile,
    quadrature,
    regional_data,
    regional_growth_curve,
    regional_homogeneity_test,
    shortest_distances,
    transpose_multiply,
    try_cholesky,
    ts_anchored_dates,
    variogram_covariance,
    variogram_semivariance,
    weighted_plotting_positions,
    wilson_score_interval,
)

# ---------------------------------------------------------------------------
# 1. Regional frequency analysis
# ---------------------------------------------------------------------------


def _regional_samples():
    rng = np.random.default_rng(2026)
    return [
        (100.0 + 25.0 * rng.gumbel(size=25)).clip(min=5.0),
        (150.0 + 35.0 * rng.gumbel(size=30)).clip(min=5.0),
        (80.0 + 20.0 * rng.gumbel(size=20)).clip(min=5.0),
        (120.0 + 30.0 * rng.gumbel(size=28)).clip(min=5.0),
        (200.0 + 45.0 * rng.gumbel(size=35)).clip(min=5.0),
    ]


def test_regional_data_samples_and_from_moments_agree():
    sites = _regional_samples()
    sites_with_nan = [np.append(sites[0], np.nan), *sites[1:]]
    names = ["S1", "S2", "S3", "S4", "S5"]

    rd = regional_data(sites_with_nan, names=names, significance=0.10)
    assert rd["n_sites"] == 5
    assert rd["total_n"] == sum(len(s) for s in sites)
    assert rd["site_names"] == names
    assert set(rd["sites"].keys()) == {"n", "l1", "l2", "t", "t3", "t4", "discordancy"}
    assert rd["sites"]["n"].tolist() == [len(s) for s in sites]
    assert rd["discordancy_critical_value"] > 0

    rd05 = regional_data(dict(zip(names, sites)), significance=0.05)
    assert rd05["discordancy_critical_value"] >= rd["discordancy_critical_value"]

    # Round-trip through precomputed site L-moments (both canonical and alias keys)
    moments_input = {
        "n": rd["sites"]["n"],
        "mean": rd["sites"]["l1"],
        "l_cv": rd["sites"]["t"],
        "tau3": rd["sites"]["t3"],
        "tau4": rd["sites"]["t4"],
    }
    rd_m = regional_data(moments_input, names=names, from_moments=True)
    assert rd_m["regional_t"] == pytest.approx(rd["regional_t"], rel=1e-12)
    assert rd_m["regional_t3"] == pytest.approx(rd["regional_t3"], rel=1e-12)
    assert rd_m["regional_t4"] == pytest.approx(rd["regional_t4"], rel=1e-12)
    np.testing.assert_allclose(rd_m["sites"]["discordancy"], rd["sites"]["discordancy"], rtol=1e-12)

    # Custom weights change regional averages cleanly
    rd_w = regional_data(sites, weights=[1, 1, 1, 1, 1])
    assert np.isfinite(rd_w["regional_t"])


def test_regional_growth_curve_all_modes():
    sites = _regional_samples()
    probs = [0.5, 0.9, 0.99]

    for fam in ("glo", "gev", "gno", "pe3", "gpa"):
        gc = regional_growth_curve(sites=sites, family=fam, probabilities=probs)
        assert gc["family"] == fam
        assert len(gc["parameters"]) == 3
        assert gc["growth_factors"].shape == (3,)
        assert np.all(np.diff(gc["growth_factors"]) > 0)
        assert gc["site_quantiles"].shape == (5, 3)

    # Single-site scaling via site_mean
    gc_one = regional_growth_curve(sites=sites, family="gev", probabilities=probs, site_mean=250.0)
    assert gc_one["site_quantiles"].shape == (3,)
    np.testing.assert_allclose(gc_one["site_quantiles"], 250.0 * gc_one["growth_factors"])

    # Direct L-moment ratios (without sites)
    gc_dir = regional_growth_curve(
        family="gev", probabilities=probs, l_cv=0.22, tau3=0.17, site_mean=100.0
    )
    assert gc_dir["site_quantiles"].shape == (3,)
    gc_dir_no_mean = regional_growth_curve(family="gev", probabilities=probs, l_cv=0.22, tau3=0.17)
    assert gc_dir_no_mean["site_quantiles"] is None

    # Direct KappaFour using tau4
    gc_kap = regional_growth_curve(
        family="kappa_four", probabilities=probs, l_cv=0.20, tau3=0.15, tau4=0.12
    )
    assert len(gc_kap["parameters"]) == 4

    with pytest.raises(ValueError, match="not both"):
        regional_growth_curve(sites=sites, l_cv=0.2, tau3=0.1)


def test_regional_homogeneity_test():
    sites = _regional_samples()
    res = regional_homogeneity_test(sites, simulations=100, seed=12345, critical_value=1.64)
    res2 = regional_homogeneity_test(sites, simulations=100, seed=12345, critical_value=1.64)
    assert res["h1"] == res2["h1"]
    assert res["observed_v"].shape == (3,)
    assert res["sim_mean_v"].shape == (3,)
    assert res["sim_sd_v"].shape == (3,)
    assert set(res["kappa_parameters"].keys()) == {"xi", "alpha", "k", "h"}
    assert isinstance(res["is_glo_parent"], bool)
    assert isinstance(res["nonpositive_mean_simulations"], int)
    assert np.isfinite(res["tau4_bias"]) and np.isfinite(res["tau4_sd"])
    assert set(res["z"].keys()) == {"glo", "gev", "gno", "pe3", "gpa"}
    assert set(res["tau4"].keys()) == {"glo", "gev", "gno", "pe3", "gpa"}
    assert isinstance(res["acceptable"], list)
    for fam in res["acceptable"]:
        assert abs(res["z"][fam]) <= 1.64 + 1e-12


# ---------------------------------------------------------------------------
# 2. Machine Learning extensions (GPR, Kriging, Variogram, ElasticNet, PCA)
# ---------------------------------------------------------------------------


def test_ml_gpr_fit_predict_loo_and_fixed_hyperparams():
    x = np.linspace(0.0, 2.0 * math.pi, 14)
    y = np.sin(x)
    x_new = np.array([0.5, 1.5, 3.0])

    fit = ml_gpr(x, y, newdata=x_new, kernel="matern52", mean="constant", loo=True, seed=42)
    assert np.isfinite(fit["log_marginal_likelihood"])
    assert fit["signal_variance"] > 0
    assert fit["length_scales"].shape == (1,)
    assert fit["prediction"].shape == (3,)
    assert fit["variance"].shape == (3,)
    assert fit["prediction_intervals"].shape == (3, 3)
    np.testing.assert_allclose(fit["prediction"], np.sin(x_new), atol=0.1)
    assert np.all(fit["prediction_intervals"][:, 0] <= fit["prediction_intervals"][:, 1])
    assert np.all(fit["prediction_intervals"][:, 1] <= fit["prediction_intervals"][:, 2])
    assert fit["loo"]["mean"].shape == (14,)
    assert fit["loo"]["variance"].shape == (14,)

    # Fixed hyperparameters + include_noise + linear mean + squared_exponential
    fixed = ml_gpr(
        x,
        y,
        newdata=x_new,
        kernel="squared_exponential",
        mean="linear",
        use_ard=False,
        signal_variance=1.0,
        length_scales=[1.2],
        noise_variance=0.05,
        include_noise=True,
    )
    assert fixed["signal_variance"] == pytest.approx(1.0)
    assert fixed["noise_variance"] == pytest.approx(0.05)
    assert np.all(fixed["variance"] >= 0.05 - 1e-12)

    with pytest.raises(ValueError, match="both"):
        ml_gpr(x, y, signal_variance=1.0)


def test_variograms_and_ml_kriging():
    lags = [0.0, 0.25, 0.5, 1.0, 2.0]
    for model in ("spherical", "exponential", "gaussian"):
        sv = variogram_semivariance(lags, model=model, nugget=0.1, partial_sill=0.9, range=1.0)
        cv = variogram_covariance(lags, model=model, nugget=0.1, partial_sill=0.9, range=1.0)
        assert sv[0] == pytest.approx(0.0)
        assert cv[0] == pytest.approx(1.0)
        np.testing.assert_allclose(sv[1:] + cv[1:], 1.0, atol=1e-12)

    coords = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]]
    y = [10.0, 12.0, 11.0, 13.0, 11.5]
    nd = [[0.5, 0.5], [0.25, 0.75]]
    ok = ml_kriging(
        coords, y, newdata=nd, model="spherical", nugget=0.0, partial_sill=2.0, range=2.0,
        type="ordinary", cross_validate=True,
    )
    assert ok["sill"] == pytest.approx(2.0)
    assert ok["prediction"][0] == pytest.approx(11.5, abs=1e-9)
    assert ok["variance"][0] == pytest.approx(0.0, abs=1e-9)
    assert ok["variance"][1] > 0
    assert ok["cross_validation"]["mean"].shape == (5,)

    sk = ml_kriging(coords, y, newdata=nd, type="simple", mean=11.5, partial_sill=2.0, range=2.0)
    assert sk["known_mean"] == pytest.approx(11.5)
    uk = ml_kriging(coords, y, newdata=nd, type="universal", partial_sill=2.0, range=2.0)
    assert len(uk["trend_coefficients"]) == 3


def test_ml_elastic_net_path_cv_and_predict():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 4))
    y = 3.0 + 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.1 * rng.normal(size=40)
    x_new = x[:5]

    fit = ml_elastic_net(x, y, newdata=x_new, alpha=0.5, n_lambdas=25, cv=True, folds=5, seed=123)
    m = len(fit["lambdas"])
    assert 1 <= m <= 25
    assert fit["coefficients"].shape == (m, 4)
    assert fit["cvm"].shape == (m,)
    assert fit["cvsd"].shape == (m,)
    assert fit["coef_min"].shape == (4,)
    assert fit["prediction"].shape == (5,)
    np.testing.assert_allclose(fit["prediction"], y[:5], atol=0.5)

    # Single lambda_ and penalty_factors
    single = ml_elastic_net(
        x, y, newdata=x_new, alpha=1.0, lambda_=0.05, penalty_factors=[1.0, 1.0, 2.0, 2.0]
    )
    assert single["lambdas"].shape == (1,)
    assert single["prediction"].shape == (5,)

    # Explicit s="lambda_1se"
    pred_1se = ml_elastic_net(x, y, newdata=x_new, n_lambdas=20, folds=5, seed=123, s="lambda_1se")
    assert pred_1se["prediction"].shape == (5,)

    with pytest.raises(ValueError, match="not both"):
        ml_elastic_net(x, y, lambda_=0.1, lambdas=[0.2, 0.1])


def test_ml_pca_and_inverse_transform():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(30, 2))
    x = np.column_stack([z[:, 0], 2.0 * z[:, 0] + 0.1 * z[:, 1], -z[:, 1] + 5.0])

    pca = ml_pca(x, newdata=x[:4], basis="covariance")
    assert pca["n_samples"] == 30
    assert pca["n_features"] == 3
    assert pca["n_components"] == 3
    assert pca["components"].shape == (3, 3)
    assert pca["loadings"].shape == (3, 3)
    assert pca["scores"].shape == (30, 3)
    assert pca["transformed"].shape == (4, 3)
    np.testing.assert_allclose(pca["transformed"], pca["scores"][:4], atol=1e-10)
    assert pca["cumulative_variance_ratio"][-1] == pytest.approx(1.0, abs=1e-10)

    recon = ml_pca_inverse_transform(x, pca["scores"], basis="covariance")
    np.testing.assert_allclose(recon, x, atol=1e-10)

    pca_corr = ml_pca(x, basis="correlation", n_components=2)
    assert pca_corr["n_components"] == 2
    assert pca_corr["scores"].shape == (30, 2)
    recon2 = ml_pca_inverse_transform(x, pca_corr["scores"], basis="correlation", n_components=2)
    assert recon2.shape == x.shape


# ---------------------------------------------------------------------------
# 3. Dynamic / Pareto, Linalg, Network, Spectra, Hypothesis, Statistics, Special
# ---------------------------------------------------------------------------


def test_knapsack_01_and_multi():
    res = knapsack([2, 3, 4, 5], [3.0, 4.0, 5.0, 6.0], capacity=5)
    assert res["max_value"] == pytest.approx(7.0)
    assert res["selected"].tolist() == [0, 1]

    mres = knapsack([[2, 1], [3, 2], [4, 3]], [10.0, 15.0, 22.0], capacity=[5, 3])
    assert mres["max_value"] == pytest.approx(25.0)
    assert mres["selected"].tolist() == [0, 1]


def test_pareto_suite():
    assert pareto_dominates([1.0, 2.0], [2.0, 3.0], minimize=True) is True
    assert pareto_dominates([2.0, 3.0], [1.0, 2.0], minimize=False) is True
    assert pareto_dominates([1.0, 5.0], [2.0, 3.0], minimize=[True, False]) is True

    pts = np.array([
        [1.0, 4.0],
        [2.0, 2.0],
        [4.0, 1.0],
        [3.0, 3.0],
        [5.0, 5.0],
    ])
    front = pareto_front(pts, minimize=True)
    assert front.tolist() == [0, 1, 2]

    ranks = pareto_non_dominated_sort(pts, minimize=True)
    assert ranks.tolist() == [0, 0, 0, 1, 2]

    cd = pareto_crowding_distance(pts, front_indices=front)
    assert math.isinf(cd[0]) and math.isinf(cd[2]) and math.isfinite(cd[1])
    cd_all = pareto_crowding_distance(pts[:3])
    np.testing.assert_allclose(cd_all, cd)

    hv = pareto_hypervolume(pts[:3], reference_point=[5.0, 5.0], minimize=True)
    # Union of [1,5]x[4,5], [2,5]x[2,5], [4,5]x[1,5] = 4*1 + 3*2 + 1*1 = 11.0
    assert hv == pytest.approx(11.0)

    assert pareto_gd(pts[:3], pts[:3]) == pytest.approx(0.0)
    assert pareto_igd(pts[:3], pts[:3]) == pytest.approx(0.0)
    assert pareto_gd(pts[3:], pts[:3]) > 0.0
    assert pareto_igd(pts[:2], pts[:3]) > 0.0


def test_linalg_and_network_extensions():
    a = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
    for method in ("jacobi", "ql"):
        eig = eigen_symmetric(a, method=method)
        assert eig["converged"] is True
        assert eig["effective_sample_size"] > 0
        np.testing.assert_allclose(
            a @ eig["vectors"], eig["vectors"] @ np.diag(eig["values"]), atol=1e-10
        )

    chol = try_cholesky(a)
    assert chol["succeeded"] is True
    assert chol["jitter"] == 0.0
    np.testing.assert_allclose(chol["l"] @ chol["l"].T, a, atol=1e-12)

    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    chol_j = try_cholesky(singular, min_relative_jitter=1e-8, max_relative_jitter=1e-2)
    assert chol_j["succeeded"] is True
    assert chol_j["jitter"] > 0.0

    indef = np.array([[1.0, 0.0], [0.0, -5.0]])
    chol_fail = try_cholesky(indef, min_relative_jitter=1e-10, max_relative_jitter=1e-4)
    assert chol_fail["succeeded"] is False
    assert chol_fail["l"] is None

    m = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    b = np.array([[1.0], [0.0], [2.0]])
    np.testing.assert_allclose(transpose_multiply(m), m.T @ m)
    np.testing.assert_allclose(transpose_multiply(m, b), m.T @ b)

    # CSR graph: 0->1 (2.5), 0->2 (10.0), 1->2 (1.5), 2->3 (4.0)
    row_start = [0, 2, 3, 4, 4]
    to_node = [1, 2, 2, 3]
    weight = [2.5, 10.0, 1.5, 4.0]
    dists = shortest_distances(row_start, to_node, weight, node_count=4, sources=[0])
    np.testing.assert_allclose(dists, [0.0, 2.5, 4.0, 8.0])

    limited = shortest_distances(
        row_start, to_node, weight, node_count=4, sources=0, limit=5.0, include_details=True
    )
    assert limited["distance"][2] == pytest.approx(4.0)
    assert math.isinf(limited["distance"][3])
    assert limited["predecessor"][2] == 1
    assert limited["nearest_source"][2] == 0


def test_spectra_extensions():
    # Length-5 complex vector (non-power-of-two)
    x = [1.0, 0.0, 2.0, -1.0, 0.5, 0.5, -1.0, 2.0, 3.0, 0.0]
    fwd = bluestein_fft(x, inverse=False)
    inv = bluestein_fft(fwd, inverse=True) / 5.0
    np.testing.assert_allclose(inv, x, atol=1e-10)

    a = [1.0, 2.0, 3.0]
    b = [4.0, 5.0, 6.0, 7.0]
    np.testing.assert_allclose(convolve_fft(a, b), np.convolve(a, b, mode="full"), atol=1e-10)

    series = [10.0, 11.0, 10.5, 11.5, 10.2, 11.8, 10.7, 11.1]
    ac_c = autocorrelation(series, max_lag=3, centered=True)
    ac_u = autocorrelation(series, max_lag=3, centered=False)
    assert ac_c["value"][1] != pytest.approx(ac_u["value"][1])


def test_hypothesis_extensions():
    x1 = [1.0, 2.0, 3.0, 4.0]
    x2 = [2.5, 3.5, 4.5, 5.5]
    ks = hypothesis_test(x1, x2, method="two_sample_ks")
    assert 0.0 <= ks["statistic"] <= 1.0
    assert ks["statistic"] == pytest.approx(0.5)

    unimodal = np.linspace(-2.0, 2.0, 40)
    bimodal = np.concatenate([np.linspace(-5.0, -4.0, 20), np.linspace(4.0, 5.0, 20)])
    dip_u = hypothesis_test(unimodal, method="hartigan_dip")["statistic"]
    dip_b = hypothesis_test(bimodal, method="hartigan_dip")["statistic"]
    assert dip_b > dip_u

    p_b1 = hypothesis_test(bimodal, method="hartigan_dip_test", realizations=200, seed=42)
    p_b2 = hypothesis_test(bimodal, method="hartigan_dip_test", realizations=200, seed=42)
    assert p_b1["p_value"] == p_b2["p_value"]
    assert p_b1["p_value"] < 0.05

    u_boot = hypothesis_test(bimodal, method="unimodality", realizations=30, seed=42)
    assert 0.0 <= u_boot["p_value"] <= 1.0


def test_statistics_extensions():
    ci = wilson_score_interval(15, 20, confidence_level=0.95)
    assert 0.0 < ci["lower"] < 0.75 < ci["upper"] < 1.0

    assert effective_sample_size([1.0, 1.0, 1.0, 1.0]) == pytest.approx(4.0)
    assert effective_sample_size([10.0, 1.0, 1.0, 1.0]) < 4.0

    wpp = weighted_plotting_positions([1.0, 2.0, 1.0], method="weibull")
    assert wpp.shape == (3,)
    assert np.all((wpp > 0) & (wpp < 1))
    wpp_a = weighted_plotting_positions([1.0, 2.0, 1.0], alpha=0.5)
    assert wpp_a.shape == (3,)
    with pytest.raises(ValueError, match="not both"):
        weighted_plotting_positions([1.0, 2.0], method="weibull", alpha=0.0)

    mat = np.array([
        [1.0, 10.0],
        [2.0, np.nan],
        [3.0, 20.0],
        [4.0, 30.0],
        [5.0, 40.0],
    ])
    cm = column_statistics(mat, stat="mean", include_excluded=True)
    np.testing.assert_allclose(cm["values"], [3.0, 25.0])
    assert cm["excluded"].tolist() == [0, 1]
    assert column_statistics(mat, stat="variance").shape == (2,)
    assert column_statistics(mat, stat="sd").shape == (2,)
    cp = column_statistics(mat, stat="percentile", p=[0.25, 0.75], plotting_position="weibull")
    assert cp.shape == (2, 2)
    clm = column_statistics(mat, stat="l_moments", nmom=4, include_excluded=True)
    assert clm["values"].shape == (4, 2)
    assert clm["excluded"].tolist() == [0, 1]

    lm5 = l_moments([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], nmom=5)
    assert list(lm5.keys()) == ["l1", "l2", "t3", "t4", "t5"]

    p_pp = percentile([1.0, 2.0, 3.0, 4.0, 5.0], p=[0.25, 0.5, 0.75], plotting_position="weibull")
    assert p_pp.shape == (3,)
    p_w = percentile(
        [1.0, 2.0, 3.0, 4.0],
        probs=[0.5],
        plotting_position="hazen",
        weights=[1.0, 1.0, 1.0, 5.0],
    )
    assert p_w[0] > 2.5


def test_special_functions_and_stability_primitives():
    assert bessel_i0e(0.0)[0] == pytest.approx(1.0)
    assert bessel_i0e(100.0)[0] > 0.0 and math.isfinite(bessel_i0e(100.0)[0])
    assert bessel_i1e(0.0)[0] == pytest.approx(0.0)
    assert bessel_i1e(100.0)[0] > 0.0 and math.isfinite(bessel_i1e(100.0)[0])

    np.testing.assert_allclose(
        beta_log([2.0, 3.0], 4.0),
        [math.lgamma(2) + math.lgamma(4) - math.lgamma(6),
         math.lgamma(3) + math.lgamma(4) - math.lgamma(7)],
        rtol=1e-12,
    )

    # Chebyshev: T_0(x)=1, T_1(x)=x, T_2(x)=2x^2-1 -> Evaluate.Chebyshev convention
    c_val = chebyshev_eval([2.0, 1.0, 0.5], [0.0, 0.5, 1.0])
    c_trunc = chebyshev_eval([2.0, 1.0, 0.5], [0.0, 0.5, 1.0], terms=2)
    assert c_val.shape == (3,)
    assert not np.allclose(c_val, c_trunc)

    terms = [1.0, 1e16, -1e16, 1.0]
    assert compensated_sum(terms, kahan=False) == pytest.approx(2.0)
    assert math.isfinite(compensated_sum(terms, kahan=True))

    assert log_sum_exp([1000.0, 1000.0]) == pytest.approx(1000.0 + math.log(2.0))
    m = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    np.testing.assert_allclose(log_sum_exp(m, axis=1), [math.log(2), 1 + math.log(2), 2 + math.log(2)])
    np.testing.assert_allclose(
        log_sum_exp(m, axis=0),
        [math.log(1 + math.e + math.e**2)] * 2,
    )

    np.testing.assert_allclose(hypot_vec([3.0, 1e200], [4.0, 1e200]), [5.0, math.sqrt(2.0) * 1e200])
    np.testing.assert_allclose(log1p_accurate([1e-15, 0.0]), [1e-15, 0.0], rtol=1e-12)
    np.testing.assert_allclose(expm1_accurate([1e-15, 0.0]), [1e-15, 0.0], rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. GOF & TimeSeries extensions
# ---------------------------------------------------------------------------


def test_gof_extensions():
    u = np.array([
        [0.1, 0.05],
        [0.3, 0.20],
        [0.5, 0.45],
        [0.7, 0.80],
        [0.9, 0.95],
    ])
    ks = column_gof_uniform(u, test="ks")
    ad = column_gof_uniform(u, test="ad")
    assert ks.shape == (2,) and np.all(ks > 0)
    assert ad.shape == (2,) and np.all(ad > 0)

    d = Distribution("Normal", [0.0, 1.0])
    xs = [-1.5, -0.4, 0.1, 0.8, 1.7]
    assert gof_test(xs, d, test="ks", data_is_sorted=True) == pytest.approx(
        gof_test(list(reversed(xs)), d, test="ks", data_is_sorted=False)
    )
    assert gof_test(xs, d, test="ad", data_is_sorted=True) == pytest.approx(
        gof_test(list(reversed(xs)), d, test="ad", data_is_sorted=False)
    )


def test_timeseries_extensions():
    dates = ts_anchored_dates("2020-01-31", 4, time_interval="one_month")
    dates2 = TimeSeries.anchored_dates("2020-01-31", 4, time_interval="one_month")
    np.testing.assert_array_equal(dates, dates2)
    assert [str(d)[:10] for d in dates] == ["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"]

    daily_dates = ts_anchored_dates("2020-01-01", 60, time_interval="one_day")
    ts = TimeSeries(daily_dates, np.arange(1.0, 61.0), interval="one_day")
    monthly = ts.aggregate_by_interval("one_month", block_function="average", min_valid_count=1)
    assert monthly.interval == "one_month"
    assert len(monthly) == 2
    assert monthly.values[0] == pytest.approx(16.0)

    d_early = ts.difference(lag=1, differences=1, label_at_later_date=False)
    d_late = ts.difference(lag=1, differences=1, label_at_later_date=True)
    assert d_early.dates[0] == daily_dates[0]
    assert d_late.dates[0] == daily_dates[1]


# ---------------------------------------------------------------------------
# 5. Optimizer extensions
# ---------------------------------------------------------------------------


def _quad(p):
    return float((p[0] - 2.0) ** 2 + (p[1] + 1.0) ** 2)


def _quad_grad(p):
    return [2.0 * (p[0] - 2.0), 2.0 * (p[1] + 1.0)]


def test_optim_lbfgsb_cmaes_dds_and_new_controls():
    # L-BFGS-B with infinite bounds + analytic gradient + controls
    fit_lb = optim_minimize(
        _quad,
        lower=[-math.inf, -math.inf],
        upper=[math.inf, math.inf],
        initial=[0.0, 0.0],
        method="lbfgsb",
        gradient=_quad_grad,
        control={"memory_size": 7, "max_line_search_steps": 25},
    )
    np.testing.assert_allclose(fit_lb.parameters, [2.0, -1.0], atol=1e-6)

    # L-BFGS-B as local_method in multi_start and mlsl
    for m in ("multi_start", "mlsl"):
        res = optim_minimize(
            _quad,
            lower=[-5, -5],
            upper=[5, 5],
            initial=[0, 0],
            method=m,
            seed=12345,
            control={"local_method": "lbfgsb", "max_iterations": 20},
        )
        np.testing.assert_allclose(res.parameters, [2.0, -1.0], atol=1e-3)

    # CMA-ES without and with initial + controls + polish
    fit_cma = optim_minimize(
        _quad,
        lower=[-5, -5],
        upper=[5, 5],
        method="cmaes",
        seed=12345,
        control={
            "population_size": 12,
            "initial_step_size": 0.3,
            "restarts": 0,
            "polish": True,
            "polish_method": "powell",
        },
    )
    np.testing.assert_allclose(fit_cma.parameters, [2.0, -1.0], atol=1e-4)

    fit_cma_init = optim_minimize(
        _quad, lower=[-5, -5], upper=[5, 5], initial=[0.0, 0.0], method="cmaes", seed=12345
    )
    np.testing.assert_allclose(fit_cma_init.parameters, [2.0, -1.0], atol=1e-3)

    # DDS without and with initial + controls + polish
    fit_dds = optim_minimize(
        _quad,
        lower=[-5, -5],
        upper=[5, 5],
        method="dds",
        seed=12345,
        control={
            "evaluation_budget": 400,
            "perturbation_size": 0.2,
            "polish": True,
            "polish_method": "nelder_mead",
        },
    )
    np.testing.assert_allclose(fit_dds.parameters, [2.0, -1.0], atol=1e-2)

    fit_dds_init = optim_minimize(
        _quad,
        lower=[-5, -5],
        upper=[5, 5],
        initial=[1.5, -0.5],
        method="dds",
        seed=12345,
        control={"evaluation_budget": 200},
    )
    assert fit_dds_init.value < 0.25

    # BFGS scale_initial_inverse_hessian
    fit_bfgs = optim_minimize(
        _quad,
        lower=[-5, -5],
        upper=[5, 5],
        initial=[0.0, 0.0],
        method="bfgs",
        control={"scale_initial_inverse_hessian": True},
    )
    np.testing.assert_allclose(fit_bfgs.parameters, [2.0, -1.0], atol=1e-5)

    # DE integer_parameters + initial_population + polish/polish_method
    fit_de = optim_minimize(
        lambda p: float((p[0] - 2.3) ** 2 + (p[1] + 1.0) ** 2),
        lower=[-5, -5],
        upper=[5, 5],
        method="de",
        seed=42,
        control={
            "population_size": 10,
            "integer_parameters": [0],
            "initial_population": [[2.0, -1.0], [1.0, 0.0]],
            "polish": False,
            "polish_method": "bfgs",
        },
    )
    assert fit_de.parameters[0] == pytest.approx(2.0)

    # Brent with Optimizer-base controls (default still omits Hessian; explicit True returns one)
    b_default = optim_minimize(lambda p: (p[0] - 2.0) ** 2, lower=[-5], upper=[5], method="brent")
    assert b_default.hessian is None
    b_hess = optim_minimize(
        lambda p: (p[0] - 2.0) ** 2,
        lower=[-5],
        upper=[5],
        method="brent",
        control={"compute_hessian": True, "max_function_evaluations": 100, "report_failure": True},
    )
    assert b_hess.hessian is not None and b_hess.hessian.shape == (1, 1)
    assert b_hess.hessian[0, 0] == pytest.approx(2.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 6. Callback extensions (quadrature agk_method/depth, bootstrap failed_attempts)
# ---------------------------------------------------------------------------


def test_callback_extensions():
    q_qags = quadrature(
        lambda x: 1.0 / math.sqrt(x), 1e-12, 1.0, agk_method="qags", min_depth=1, max_depth=30
    )
    assert float(q_qags) == pytest.approx(2.0, abs=1e-4)
    q_lb = quadrature(
        lambda x: x**2, 0.0, 3.0, agk_method="local_bisection", min_depth=1, max_depth=20
    )
    assert float(q_lb) == pytest.approx(9.0, abs=1e-8)

    with pytest.raises(ValueError, match="agk_method"):
        quadrature(lambda x: x, 0.0, 1.0, method="simpsons", agk_method="qags")

    data = [4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7]
    calls = {"n": 0}

    def resample(d, p, rng):
        return [d[k] for k in rng.integers(len(d), 0, len(d))]

    def fit_mean(d):
        return [sum(d) / len(d)]

    def flaky_stat(p):
        calls["n"] += 1
        # Returning NaN triggers validate_statistics() to throw, counting as a failed attempt
        # and retrying cleanly without aborting the bootstrap run.
        if calls["n"] > 1 and calls["n"] % 5 == 0:
            return [math.nan]
        return p

    res = bootstrap_custom(data, resample, fit_mean, flaky_stat, replicates=20, seed=123)
    assert "failed_attempts" in res
    assert res["failed_attempts"] > 0
    assert res["failed_replicates"] == 0


# ---------------------------------------------------------------------------
# 7. Distribution & MultivariateDistribution extensions
# ---------------------------------------------------------------------------


def test_distribution_and_mvdist_extensions():
    d = Distribution("Normal", [10.0, 2.0])
    assert d.inverse_ccdf(0.5) == pytest.approx(10.0)
    assert d.inverse_ccdf(1e-10) > d.inverse_ccdf(1e-5)
    np.testing.assert_allclose(d.inverse_ccdf([0.1, 0.5, 0.9]), d.quantile([0.9, 0.5, 0.1]), atol=1e-10)

    trunc = dist_truncated(d, min=5.0, max=15.0)
    assert trunc.inverse_ccdf(0.5) == pytest.approx(10.0, abs=1e-9)

    psq = d.parameter_set_quantiles(
        [[0.0, 1.0], [10.0, 2.0], [0.0, -1.0], [math.nan, 1.0]], [0.5, 0.9]
    )
    assert psq["quantiles"].shape == (4, 2)
    assert psq["valid"].tolist() == [True, True, False, False]
    assert psq["quantiles"][0, 0] == pytest.approx(0.0)
    assert psq["quantiles"][1, 0] == pytest.approx(10.0)

    # Fixed-location and fixed-parameters fit on GeneralizedPareto
    gpa_true = Distribution("GeneralizedPareto", [100.0, 20.0, -0.1])
    sample = gpa_true.random(200, seed=42)
    f_loc = Distribution.fit("GeneralizedPareto", sample, method="mle", fixed_location=100.0)
    assert f_loc.params[0] == pytest.approx(100.0)
    f_fp = Distribution.fit(
        "GeneralizedPareto", sample, method="mle", fixed_parameters=[100.0, None, None]
    )
    np.testing.assert_allclose(f_fp.params, f_loc.params, rtol=1e-12)
    with pytest.raises(ValueError, match="not both"):
        Distribution.fit(
            "GeneralizedPareto", sample, fixed_location=100.0, fixed_parameters=[100.0, None, None]
        )

    # MultivariateStudentT with Genz-Bretz settings
    mvt1 = mvdist_student_t(
        5.0, [0.0, 0.0, 0.0], np.eye(3), seed=12345, max_evaluations=5000, abs_error=1e-4, rel_error=1e-4
    )
    mvt2 = mvdist_student_t(
        5.0, [0.0, 0.0, 0.0], np.eye(3), seed=12345, max_evaluations=5000, abs_error=1e-4, rel_error=1e-4
    )
    assert mvt1.cdf([0.5, 0.5, 0.5]) == mvt2.cdf([0.5, 0.5, 0.5])

    # Multinomial categorical_indices
    mn = mvdist_multinomial(10, [0.2, 0.3, 0.5])
    idx = mn.categorical_indices([0.05, 0.25, 0.75])
    assert idx.tolist() == [0, 1, 2]
    idx_exc = mn.categorical_indices([0.2], cumulative_weights=[0.2, 0.5, 1.0], inclusive=False)
    idx_inc = mn.categorical_indices([0.2], cumulative_weights=[0.2, 0.5, 1.0], inclusive=True)
    assert idx_exc.tolist() == [1]
    assert idx_inc.tolist() == [0]


# ---------------------------------------------------------------------------
# 8. Exports, docstring, and Quarto registration parity
# ---------------------------------------------------------------------------


def test_exports_docstring_and_quarto_registration():
    assert "Numerics 2.3.0" in (ch.__doc__ or "")
    new_symbols = [
        "regional_data",
        "regional_growth_curve",
        "regional_homogeneity_test",
        "ml_gpr",
        "ml_kriging",
        "variogram_semivariance",
        "variogram_covariance",
        "ml_elastic_net",
        "ml_pca",
        "ml_pca_inverse_transform",
        "knapsack",
        "pareto_dominates",
        "pareto_front",
        "pareto_non_dominated_sort",
        "pareto_crowding_distance",
        "pareto_hypervolume",
        "pareto_gd",
        "pareto_igd",
        "eigen_symmetric",
        "try_cholesky",
        "transpose_multiply",
        "shortest_distances",
        "bluestein_fft",
        "convolve_fft",
        "wilson_score_interval",
        "effective_sample_size",
        "weighted_plotting_positions",
        "column_statistics",
        "bessel_i0e",
        "bessel_i1e",
        "beta_log",
        "chebyshev_eval",
        "compensated_sum",
        "log_sum_exp",
        "hypot_vec",
        "log1p_accurate",
        "expm1_accurate",
        "column_gof_uniform",
        "ts_anchored_dates",
    ]
    for sym in new_symbols:
        assert sym in ch.__all__, f"{sym} missing from __all__"
        assert hasattr(ch, sym), f"{sym} missing from corehydropy"

    quarto_path = Path(__file__).resolve().parents[2] / "site" / "_quarto.yml"
    if quarto_path.is_file():
        quarto_text = quarto_path.read_text(encoding="utf-8")
        for sym in new_symbols:
            assert f"- {sym}" in quarto_text, f"{sym} missing from site/_quarto.yml"


def test_quadrature_nd_monte_carlo_sobol_dim_gt_1():
    res = ch.quadrature_nd(
        lambda x: 1.0 if (x[0] * x[0] + x[1] * x[1] < 1.0) else 0.0,
        min=[-1.0, -1.0],
        max=[1.0, 1.0],
        method="monte_carlo",
        use_sobol=True,
        seed=12345,
        min_iterations=500,
        max_iterations=2000,
        relative_tolerance=0.01,
    )
    assert np.isfinite(float(res)) and abs(float(res) - np.pi) < 0.1
