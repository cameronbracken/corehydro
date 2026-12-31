"""Regression tests for PR 3 (post-v0.16.0): Python binding & surface bug fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

import corehydropy as ch


# ---------------------------------------------------------------------------
# 1. ml_gpr() and ml_elastic_net() keep deterministic seed=0
# ---------------------------------------------------------------------------


def test_ml_gpr_and_elastic_net_seed_zero_is_deterministic():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 3))
    y = 2.0 + 1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.1 * rng.normal(size=30)

    # Elastic net CV with seed=0 must reproduce bit-for-bit across repeated calls.
    en1 = ch.ml_elastic_net(x, y, alpha=0.5, n_lambdas=20, cv=True, folds=5, seed=0)
    en2 = ch.ml_elastic_net(x, y, alpha=0.5, n_lambdas=20, cv=True, folds=5, seed=0)
    np.testing.assert_array_equal(en1["cvm"], en2["cvm"])
    np.testing.assert_array_equal(en1["cvsd"], en2["cvsd"])
    assert en1["lambda_min"] == en2["lambda_min"]
    assert en1["lambda_1se"] == en2["lambda_1se"]

    # seed=None is still supported and produces valid CV output.
    en_none = ch.ml_elastic_net(x, y, alpha=0.5, n_lambdas=20, cv=True, folds=5, seed=None)
    assert np.all(np.isfinite(en_none["cvm"]))

    # GPR with restarts > 0 and seed=0 must reproduce bit-for-bit across repeated calls.
    xg = np.linspace(0.0, 2.0 * math.pi, 14)
    yg = np.sin(xg) + 0.05 * np.cos(3.0 * xg)
    g1 = ch.ml_gpr(xg, yg, newdata=[0.5, 2.0], restarts=3, seed=0)
    g2 = ch.ml_gpr(xg, yg, newdata=[0.5, 2.0], restarts=3, seed=0)
    assert g1["log_marginal_likelihood"] == g2["log_marginal_likelihood"]
    np.testing.assert_array_equal(g1["length_scales"], g2["length_scales"])
    np.testing.assert_array_equal(g1["prediction"], g2["prediction"])

    # seed=None still works cleanly on ml_gpr.
    g_none = ch.ml_gpr(xg, yg, restarts=1, seed=None)
    assert math.isfinite(g_none["log_marginal_likelihood"])

    # ml_kmeans / ml_gaussian_mixture still keep seed<=0 self-consistent across multi-call runner.
    xk = np.vstack([rng.normal(0.0, 0.2, (15, 2)), rng.normal(8.0, 0.2, (15, 2))])
    km = ch.ml_kmeans(xk, k=2, seed=0)
    dists = np.sum((xk[:, None, :] - km["means"][None, :, :]) ** 2, axis=2)
    np.testing.assert_array_equal(km["labels"], np.argmin(dists, axis=1))
    gmm = ch.ml_gaussian_mixture(xk, k=2, seed=0)
    assert len(gmm["weights"]) == 2


# ---------------------------------------------------------------------------
# 2. shortest_distances() rejects fractional sources
# ---------------------------------------------------------------------------


def test_shortest_distances_rejects_fractional_sources():
    row_start = [0, 2, 3, 4, 4]
    to_node = [1, 2, 2, 3]
    weight = [2.5, 10.0, 1.5, 4.0]

    with pytest.raises(ValueError, match="sources"):
        ch.shortest_distances(row_start, to_node, weight, node_count=4, sources=[1.5])
    with pytest.raises(ValueError, match="sources"):
        ch.shortest_distances(row_start, to_node, weight, node_count=4, sources=0.5)
    with pytest.raises(ValueError, match="sources"):
        ch.shortest_distances(row_start, to_node, weight, node_count=4, sources=[float("nan")])

    # Whole-number floats and ints continue to work identically.
    d_int = ch.shortest_distances(row_start, to_node, weight, node_count=4, sources=[0])
    d_flt = ch.shortest_distances(row_start, to_node, weight, node_count=4, sources=[0.0])
    np.testing.assert_array_equal(d_int, d_flt)


# ---------------------------------------------------------------------------
# 3. optim_minimize() validates inner["control"] keys
# ---------------------------------------------------------------------------


def test_optim_minimize_validates_inner_control_keys():
    def obj(p):
        return float((p[0] - 2.0) ** 2 + (p[1] - 4.0) ** 2)

    con = [ch.Constraint(lambda p: float(p[0] + p[1]), value=4.0, type="eq")]

    # Unknown / misspelled control key inside inner["control"] must raise ValueError.
    with pytest.raises(ValueError, match="unknown control"):
        ch.optim_minimize(
            obj,
            initial=[1.0, 3.0],
            lower=[-10.0, -10.0],
            upper=[10.0, 10.0],
            method="augmented_lagrange",
            constraints=con,
            inner={"method": "bfgs", "control": {"max_itterations": 50}},
        )

    # Control belonging to a different method must raise ValueError.
    with pytest.raises(ValueError, match="only apply to method"):
        ch.optim_minimize(
            obj,
            initial=[1.0, 3.0],
            lower=[-10.0, -10.0],
            upper=[10.0, 10.0],
            method="augmented_lagrange",
            constraints=con,
            inner={"method": "bfgs", "control": {"cooling_rate": 0.9}},
        )

    # Invalid local_method inside inner["control"] must raise ValueError.
    with pytest.raises(ValueError, match="local_method"):
        ch.optim_minimize(
            obj,
            initial=[1.0, 3.0],
            lower=[-10.0, -10.0],
            upper=[10.0, 10.0],
            method="augmented_lagrange",
            constraints=con,
            inner={"method": "mlsl", "seed": 1, "control": {"local_method": "bogus"}},
        )

    # Valid inner["control"] succeeds cleanly.
    res = ch.optim_minimize(
        obj,
        initial=[1.0, 3.0],
        lower=[-10.0, -10.0],
        upper=[10.0, 10.0],
        method="augmented_lagrange",
        constraints=con,
        inner={"method": "bfgs", "control": {"max_iterations": 100}},
    )
    assert res.parameters == pytest.approx([1.0, 3.0], abs=1e-1)


# ---------------------------------------------------------------------------
# 4. hypothesis_test(), column_statistics(), ml_elastic_net() validation & parity
# ---------------------------------------------------------------------------


def test_hypothesis_test_rejects_unused_realizations_and_seed():
    x = [4, 5, 5, 6, 9, 12, 13, 14, 14, 19, 22, 24, 25]

    with pytest.raises(ValueError, match="realizations"):
        ch.hypothesis_test(x, method="jarque_bera", realizations=100)
    with pytest.raises(ValueError, match="seed"):
        ch.hypothesis_test(x, method="jarque_bera", seed=42)
    with pytest.raises(ValueError, match="realizations"):
        ch.hypothesis_test(x, method="hartigan_dip", realizations=100)
    with pytest.raises(ValueError, match="seed"):
        ch.hypothesis_test(x, method="hartigan_dip", seed=42)

    # Unimodality ignores seed when realizations is omitted, so reject seed alone.
    with pytest.raises(ValueError, match="realizations"):
        ch.hypothesis_test(x, method="unimodality", seed=42)

    # Unimodality with both realizations and seed succeeds.
    u = ch.hypothesis_test(x, method="unimodality", realizations=20, seed=42)
    assert 0.0 <= u["p_value"] <= 1.0


def test_column_statistics_rejects_plotting_position_for_non_percentile():
    mat = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    for stat in ("mean", "variance", "sd", "l_moments"):
        with pytest.raises(ValueError, match="plotting_position"):
            ch.column_statistics(mat, stat=stat, plotting_position="weibull")

    # Percentile accepts plotting_position cleanly.
    cp = ch.column_statistics(mat, stat="percentile", p=[0.25, 0.75], plotting_position="weibull")
    assert cp.shape == (2, 2)


def test_ml_elastic_net_s_validation_and_cv_field_parity():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(40, 4))
    y = 1.0 + 2.0 * x[:, 0] - 1.2 * x[:, 1] + 0.1 * rng.normal(size=40)
    x_new = x[:5]

    # Bogus s rejected even when newdata is None.
    with pytest.raises(ValueError, match="bogus"):
        ch.ml_elastic_net(x, y, s="bogus")
    with pytest.raises(ValueError, match="non-negative"):
        ch.ml_elastic_net(x, y, s=-1)
    with pytest.raises(ValueError, match="integer"):
        ch.ml_elastic_net(x, y, s=True)
    with pytest.raises(ValueError, match="integer"):
        ch.ml_elastic_net(x, y, s=1.5)
    with pytest.raises(ValueError, match="out of range"):
        ch.ml_elastic_net(x, y, n_lambdas=10, s=50)

    # cv=False with s in {"lambda_min", "lambda_1se"} and newdata attaches full CV fields!
    cv_keys = {
        "lambda_min",
        "lambda_1se",
        "lambda_min_index",
        "lambda_1se_index",
        "cvm",
        "cvsd",
        "intercept_min",
        "coef_min",
        "intercept_1se",
        "coef_1se",
    }
    for sel in ("lambda_min", "lambda_1se"):
        res = ch.ml_elastic_net(x, y, newdata=x_new, n_lambdas=20, cv=False, folds=5, seed=99, s=sel)
        assert cv_keys <= set(res.keys())
        assert res["prediction"].shape == (5,)
        ref = ch.ml_elastic_net(x, y, newdata=x_new, n_lambdas=20, cv=True, folds=5, seed=99, s=sel)
        np.testing.assert_array_equal(res["cvm"], ref["cvm"])
        np.testing.assert_array_equal(res["prediction"], ref["prediction"])

    # Integer path index s=0 with cv=False predicts without running CV.
    idx_res = ch.ml_elastic_net(x, y, newdata=x_new, n_lambdas=15, cv=False, s=0)
    assert idx_res["prediction"].shape == (5,)
    assert "lambda_min" not in idx_res


# ---------------------------------------------------------------------------
# 5. fit_mle() / fit_map() default optimizer on model_bivariate() Archimedean copulas
# ---------------------------------------------------------------------------


def _bivariate_archimedean_model(copula_name: str, theta_true: float) -> ch.Model:
    # Draw strongly dependent pairs from the target copula with Normal(10, 2) / Normal(20, 3)
    # marginals, then construct a model_bivariate() with those fixed marginals.
    mx = ch.Distribution("Normal", [10.0, 2.0])
    my = ch.Distribution("Normal", [20.0, 3.0])
    cop = ch.Copula(copula_name, theta_true, margin_x=mx, margin_y=my)
    draws = cop.random(80, seed=12345)
    return ch.model_bivariate(
        {"family": "Normal", "data": draws[:, 0], "parameter_values": [10.0, 2.0]},
        {"family": "Normal", "data": draws[:, 1], "parameter_values": [20.0, 3.0]},
        copula=copula_name,
    )


@pytest.mark.parametrize("copula_name,theta_true", [("Gumbel", 2.8), ("Clayton", 2.2)])
def test_fit_mle_and_fit_map_default_to_de_on_archimedean_bivariate_models(copula_name, theta_true):
    m = _bivariate_archimedean_model(copula_name, theta_true)

    mle_default = ch.fit_mle(m)
    mle_de = ch.fit_mle(m, optimizer="DifferentialEvolution")
    assert mle_default.optimizer == "DifferentialEvolution"
    assert mle_default.converged
    assert math.isfinite(mle_default.log_likelihood)
    assert mle_default.log_likelihood > 10.0
    assert mle_default.parameters == mle_de.parameters
    assert mle_default.log_likelihood == pytest.approx(mle_de.log_likelihood, rel=1e-12)

    map_default = ch.fit_map(m)
    map_de = ch.fit_map(m, optimizer="DifferentialEvolution")
    assert map_default.optimizer == "DifferentialEvolution"
    assert map_default.converged
    assert math.isfinite(map_default.log_likelihood)
    assert map_default.log_likelihood > 10.0
    assert map_default.parameters == map_de.parameters

    # Confirm explicit NelderMead override is still honored, and default DE is at least as good
    # (strictly beating NelderMead's boundary collapse on Gumbel).
    mle_nm = ch.fit_mle(m, optimizer="NelderMead")
    assert mle_nm.optimizer == "NelderMead"
    assert mle_default.log_likelihood >= mle_nm.log_likelihood - 1e-6
    if copula_name == "Gumbel":
        assert mle_default.log_likelihood > mle_nm.log_likelihood + 5.0


def test_fit_mle_and_fit_map_keep_nelder_mead_default_for_elliptical_and_univariate():
    mx = ch.Distribution("Normal", [10.0, 2.0])
    my = ch.Distribution("Normal", [20.0, 3.0])
    draws = ch.Copula("Normal", 0.7, margin_x=mx, margin_y=my).random(60, seed=7)
    m_norm = ch.model_bivariate(
        {"family": "Normal", "data": draws[:, 0], "parameter_values": [10.0, 2.0]},
        {"family": "Normal", "data": draws[:, 1], "parameter_values": [20.0, 3.0]},
        copula="Normal",
    )
    assert ch.fit_mle(m_norm).optimizer == "NelderMead"
    assert ch.fit_map(m_norm).optimizer == "NelderMead"

    peaks = [12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600]
    assert ch.fit_mle(ch.model_univariate("Normal", peaks)).optimizer == "NelderMead"
    assert ch.fit_map(ch.model_univariate("Normal", peaks)).optimizer == "NelderMead"


# ---------------------------------------------------------------------------
# 6. Fit.parameters duplicate-name disambiguation & Fit.parameter_values
# ---------------------------------------------------------------------------


def test_fit_disambiguates_duplicate_parameter_names_helper_and_mixture():
    from corehydropy.fit import _unique_parameter_names

    assert _unique_parameter_names(["Weight (w1)", "Weight (w2)", "D1", "D1", "D2", "D2"]) == [
        "Weight (w1)",
        "Weight (w2)",
        "D1 [1]",
        "D1 [2]",
        "D2 [1]",
        "D2 [2]",
    ]
    assert _unique_parameter_names(["mean", "sd"]) == ["mean", "sd"]

    rng = np.random.default_rng(123)
    data = np.concatenate([rng.normal(10.0, 1.5, 40), rng.normal(25.0, 2.0, 40)])
    m = ch.model_mixture(["Normal", "Normal"], data)

    # MLE with profile=True on a 2-component mixture
    f_mle = ch.fit_mle(m, profile=True, profile_bins=10)
    expected_keys = _unique_parameter_names(f_mle.parameter_names)
    assert len(f_mle.parameter_names) == 6
    assert list(f_mle.parameters.keys()) == expected_keys
    assert isinstance(f_mle.parameter_values, np.ndarray)
    assert f_mle.parameter_values.dtype == np.float64
    assert f_mle.parameter_values.shape == (6,)
    np.testing.assert_array_equal(f_mle.parameter_values, list(f_mle.parameters.values()))
    np.testing.assert_allclose(f_mle.parameter_values, f_mle.model.spec["parameter_values"])
    assert list(f_mle.standard_errors.keys()) == expected_keys
    assert list(f_mle.profile.keys()) == expected_keys
    ci_mle = f_mle.confint(level=0.9)
    assert list(ci_mle["lower"].keys()) == expected_keys
    assert list(ci_mle["upper"].keys()) == expected_keys
    assert "6 parameters" in repr(f_mle)
    summary_txt = f_mle.summary()
    for key in expected_keys:
        assert f"  {key}:" in summary_txt

    # Bayesian fit on the same mixture (samples 5 parameters: derived final weight dropped).
    f_bayes = ch.fit_bayesian(m, sampler="DEMCz", iterations=120, output_length=200, seed=42)
    expected_bayes_keys = _unique_parameter_names(f_bayes.parameter_names)
    assert len(f_bayes.parameter_names) == 5
    assert list(f_bayes.parameters.keys()) == expected_bayes_keys
    assert list(f_bayes.map.keys()) == expected_bayes_keys
    assert list(f_bayes.posterior_mean.keys()) == expected_bayes_keys
    assert f_bayes.parameter_values.shape == (5,)
    np.testing.assert_array_equal(f_bayes.parameter_values, list(f_bayes.parameters.values()))
    ci_bayes = f_bayes.confint(level=0.9)
    assert list(ci_bayes["lower"].keys()) == expected_bayes_keys
    assert list(ci_bayes["upper"].keys()) == expected_bayes_keys
    bayes_summary = f_bayes.summary()
    for key in expected_bayes_keys:
        assert f"  {key}:" in bayes_summary


def test_fit_disambiguates_duplicate_parameter_names_on_competing_risks():
    # CompetingRisksModel emits repeated raw names ['D1', 'D1', 'D2', 'D2'], directly exercising
    # disambiguation across every Fit dict accessor (MLE, MAP, profile, confint, Bayesian).
    rng = np.random.default_rng(77)
    data = np.maximum(rng.gumbel(10.0, 2.0, 60), rng.gumbel(15.0, 3.0, 60))
    m = ch.model_competing_risks(["Gumbel", "Gumbel"], data)
    expected_keys = ["D1 [1]", "D1 [2]", "D2 [1]", "D2 [2]"]

    f_mle = ch.fit_mle(m, profile=True, profile_bins=10)
    assert f_mle.parameter_names == ["D1", "D1", "D2", "D2"]
    assert list(f_mle.parameters.keys()) == expected_keys
    assert f_mle.parameter_values.shape == (4,)
    assert f_mle.parameter_values.dtype == np.float64
    np.testing.assert_array_equal(f_mle.parameter_values, list(f_mle.parameters.values()))
    assert list(f_mle.standard_errors.keys()) == expected_keys
    assert list(f_mle.profile.keys()) == expected_keys
    ci_mle = f_mle.confint(level=0.9)
    assert list(ci_mle["lower"].keys()) == expected_keys
    assert list(ci_mle["upper"].keys()) == expected_keys
    assert "4 parameters" in repr(f_mle)
    summary_mle = f_mle.summary()
    for key in expected_keys:
        assert f"  {key}:" in summary_mle

    f_map = ch.fit_map(m)
    assert list(f_map.parameters.keys()) == expected_keys
    assert list(f_map.standard_errors.keys()) == expected_keys

    f_bayes = ch.fit_bayesian(m, sampler="DEMCz", iterations=120, output_length=200, seed=42)
    assert f_bayes.parameter_names == ["D1", "D1", "D2", "D2"]
    assert list(f_bayes.parameters.keys()) == expected_keys
    assert list(f_bayes.map.keys()) == expected_keys
    assert list(f_bayes.posterior_mean.keys()) == expected_keys
    assert f_bayes.parameter_values.shape == (4,)
    np.testing.assert_array_equal(f_bayes.parameter_values, list(f_bayes.parameters.values()))
    ci_bayes = f_bayes.confint(level=0.9)
    assert list(ci_bayes["lower"].keys()) == expected_keys
    assert list(ci_bayes["upper"].keys()) == expected_keys
    summary_bayes = f_bayes.summary()
    for key in expected_keys:
        assert f"  {key}:" in summary_bayes


def test_fit_unique_names_stay_unchanged_and_gmm_moments_has_parameter_values():
    peaks = [12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600]
    f = ch.fit_mle(ch.model_univariate("Normal", peaks))
    assert list(f.parameters.keys()) == f.parameter_names
    assert not any("[" in k for k in f.parameters)
    assert isinstance(f.parameter_values, np.ndarray)
    assert f.parameter_values.dtype == np.float64
    np.testing.assert_array_equal(f.parameter_values, list(f.parameters.values()))

    # fit_gmm_moments() also carries parameter_values aligned with parameter_names.
    xs = [4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7]

    def moments(p):
        n = len(xs)
        a = [xi - p[0] for xi in xs]
        b = [ai * ai - p[1] for ai in a]
        saa = sum(ai * ai for ai in a) / n
        sab = sum(ai * bi for ai, bi in zip(a, b)) / n
        sbb = sum(bi * bi for bi in b) / n
        return ([sum(a) / n, sum(b) / n], [[saa, sab], [sab, sbb]])

    gmm_f = ch.fit_gmm_moments(
        moments,
        initial=[5.0, 0.5],
        lower=[0.0, 0.001],
        upper=[10.0, 10.0],
        sample_size=len(xs),
    )
    assert isinstance(gmm_f.parameter_values, np.ndarray)
    assert gmm_f.parameter_values.dtype == np.float64
    assert gmm_f.parameter_values.shape == (2,)
    np.testing.assert_array_equal(gmm_f.parameter_values, list(gmm_f.parameters.values()))
