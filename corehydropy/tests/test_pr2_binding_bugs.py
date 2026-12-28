"""Regression tests for PR 2: Python binding, runner, and serialization bug fixes."""

from __future__ import annotations

import numpy as np
import pytest

import corehydropy as ch


def test_ml_kmeans_and_gmm_self_consistent_without_seed():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0.0, 0.3, (20, 2)), rng.normal(10.0, 0.3, (20, 2))])
    for _ in range(5):
        km = ch.ml_kmeans(x, k=2)
        dists = np.sum((x[:, None, :] - km["means"][None, :, :]) ** 2, axis=2)
        nearest = np.argmin(dists, axis=1)
        np.testing.assert_array_equal(km["labels"], nearest)

        gmm = ch.ml_gaussian_mixture(x, k=2)
        assert len(gmm["weights"]) == 2
        assert len(gmm["sigmas"]) == 2
        c0 = x[gmm["labels"] == 0, 0].mean()
        c1 = x[gmm["labels"] == 1, 0].mean()
        assert abs(gmm["means"][0, 0] - c0) < 0.25
        assert abs(gmm["means"][1, 0] - c1) < 0.25


def test_analysis_data_statistics_and_hypothesis_preserve_metadata():
    peaks = [12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 13400, 16200]
    d = ch.AnalysisData(
        exact={"index": list(range(1990, 2002)), "value": peaks},
        threshold={"start_index": [1950], "end_index": [1989], "value": [30000], "number_above": [0]},
    )
    st = ch.analysis_data_statistics(d, all_data=True)
    assert st["value"]["Record Length"] == 52.0

    ht = ch.analysis_data_hypothesis_test(d, "equal_variance_t", split_index=1996)
    assert np.isfinite(ht["equal_variance_t"])

    dates = np.array([f"{2000 + i}-06-15" for i in range(12)], dtype="datetime64[D]")
    flags = [False, False, True] + [False] * 9
    d_dates = ch.AnalysisData(exact={"date": dates, "value": peaks, "is_low_outlier": flags})
    assert ch.analysis_data_summary(d_dates)["is_low_outlier"] == flags


def test_gof_rmse_cosorts_plotting_positions_and_rejects_model():
    d = ch.Distribution("Normal", [10.0, 2.0])
    pp = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    q = d.quantile(pp)
    perm = [3, 0, 4, 1, 2]
    assert ch.gof_rmse(q[perm], d, plotting_positions=pp[perm]) == pytest.approx(0.0, abs=1e-10)

    m = ch.model_univariate("Normal", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    with pytest.raises(TypeError):
        ch.gof_test([1, 2, 3, 4, 5], m, "ks")
    with pytest.raises(TypeError):
        ch.gof_rmse([1, 2, 3, 4, 5], m)


def test_composite_distributions_and_json_hardening():
    d_trunc = ch.dist_truncated(ch.Distribution("Normal", [10.0, 2.0]), min=0.0, max=30.0)
    # parameter_names works on composite distributions
    assert isinstance(d_trunc.parameter_names["short"], list)
    # non-finite eval points work on composites
    np.testing.assert_allclose(d_trunc.cdf([-np.inf, np.inf]), [0.0, 1.0])
    np.testing.assert_allclose(d_trunc.pdf([-np.inf, np.inf]), [0.0, 0.0])

    # Non-finite truncation bounds rejected cleanly
    with pytest.raises(ValueError):
        ch.dist_truncated(ch.Distribution("Normal", [0, 1]), min=-np.inf, max=1.0)

    # Composite priors in ModelParameter and AnalysisData.uncertain preserve composite spec
    m = ch.model_univariate(
        "Normal", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        parameters=[ch.model_parameter("mean", prior=d_trunc)],
    )
    assert m.spec["parameters"][0]["prior"]["family"] == "TruncatedDistribution"
    ad = ch.AnalysisData(uncertain=[d_trunc])
    assert ad.spec["uncertain"][0]["distribution"]["family"] == "TruncatedDistribution"

    # Composite marginal in copula_fit(method="ifm") works
    cx = [8.1, 9.2, 10.5, 11.3, 12.1, 9.8, 10.2, 11.7]
    cy = [8.5, 9.0, 10.8, 11.0, 12.4, 9.9, 10.1, 11.9]
    cf = ch.copula_fit("Clayton", cx, cy, method="ifm", margin_x=d_trunc, margin_y=d_trunc)
    assert np.isfinite(cf.theta)

    # NumPy scalar serialization works in optim control and univariate_function
    res = ch.optim_minimize(
        lambda x: float((x[0] - 1.0) ** 2), lower=[-2.0], upper=[2.0], initial=[0.0],
        method="bfgs", gradient=lambda x: 2.0 * (x[0] - 1.0),
        control={"max_iterations": np.int64(50), "report_failure": np.bool_(False)},
    )
    assert abs(res.parameters[0] - 1.0) < 1e-4

    # Wrong-length gradient fails even with report_failure=False
    with pytest.raises(RuntimeError, match="length"):
        ch.optim_minimize(
            lambda x: float(np.sum(x ** 2)), lower=[-2, -2], upper=[2, 2], initial=[1, 1],
            method="bfgs", gradient=lambda x: [2.0 * x[0]],
            control={"report_failure": False},
        )


def test_0d_numpy_arrays_in_callbacks_and_float32_whole_number():
    res = ch.bootstrap_custom(
        data=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        parameters=[5.5],
        resample=lambda d, p, rng: [d[i] for i in rng.integers(np.float32(len(d)), 0, len(d))],
        fit=lambda d: np.array(np.mean(d)),  # 0-D NumPy array!
        statistic=lambda p: np.array(p[0]),  # 0-D NumPy array!
        replicates=20,
        seed=42,
    )
    assert len(res["parameter_estimate"]) == 1


def test_timeseries_validation_copy_and_indexing():
    with pytest.raises(ValueError):
        ch.TimeSeries([np.datetime64("2000-01-01"), np.datetime64("NaT", "D")], [1.0, 2.0])
    with pytest.raises(ValueError):
        ch.TimeSeries([0.0, np.nan], [1.0, 2.0])

    vals = np.array([1.0, 2.0, 3.0], dtype=float)
    ts = ch.TimeSeries(np.array(["2000-01-01", "2000-01-02", "2000-01-03"], dtype="datetime64[D]"), vals)
    vals[0] = 999.0
    assert ts.values[0] == 1.0
    assert len(ts[0][0]) == 1


def test_misc_python_binding_guards_and_parity():
    peaks = [12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 19200, 13800]

    # SNIS default warmup == 0
    snis = ch.mcmc_sample(peaks, "Normal", sampler="SNIS", iterations=100, output_length=100, seed=42)
    assert len(snis["posterior_mean"]) == 2

    # Invalid analysis knobs rejected instead of silently ignored
    with pytest.raises(ValueError):
        ch.univariate_analysis(peaks, "Normal", credible_level=95, iterations=100, output_length=100)
    with pytest.raises(ValueError):
        ch.univariate_analysis(peaks, "Normal", seed=-5, iterations=100, output_length=100)
    with pytest.raises(ValueError):
        ch.bulletin17c_analysis(peaks, confidence_level=2.0, output_length=100)

    # Scalar exceedance_probabilities / probabilities work
    ba = ch.bootstrap_analysis(peaks, "Normal", probabilities=0.5, replications=100, seed=42)
    assert len(ba["mode_curve"]) == 1

    # composite_analysis rejects Model cleanly
    with pytest.raises(TypeError):
        ch.composite_analysis(ch.model_univariate("Normal", peaks), ["Normal", "Gumbel"])

    # coincident_frequency_analysis rejects 1-D response
    with pytest.raises(ValueError, match="2D"):
        ch.coincident_frequency_analysis(
            "Normal", peaks, [15000, 5000],
            "Normal", peaks, [15000, 5000],
            [10000, 20000], [10000, 20000], [1, 2, 3, 4],
            iterations=100, output_length=100, seed=42,
        )

    # Bulletin 17C model_* verbs work
    b17 = ch.model_bulletin17c(peaks)
    assert "is_valid" in ch.model_validate(b17)
    assert len(ch.model_simulate(b17, 5, seed=42)) == 5
    assert len(ch.model_parameters(b17)["values"]) == 3
    with pytest.raises(ValueError, match="no log-likelihood"):
        ch.model_log_likelihood(b17)

    # quadrature steps rejected for gauss_legendre
    with pytest.raises(ValueError, match="steps"):
        ch.quadrature(lambda x: x, 0, 1, method="gauss_legendre", steps=10)

    # LinearRegressionResult.predict rejects ambiguous 1-D array when ncol > 1
    lm = ch.linear_regression([[1, 2], [2, 1], [3, 4], [4, 3], [5, 5]], [3, 4, 8, 9, 13])
    with pytest.raises(ValueError, match="2D"):
        lm.predict([1, 2])

    # univariate_function and hypothesis_test reject x=None
    with pytest.raises(ValueError):
        ch.univariate_function("linear", [0, 1, 0])
    with pytest.raises(ValueError):
        ch.hypothesis_test(method="jarque_bera")

    # trend_predict rejects inf
    with pytest.raises(ValueError):
        ch.trend_predict(ch.trend("mean", "Linear", values=[1.0, 2.0]), [np.inf])

    # model_arimax treats 1-D array as one covariate
    arimax = ch.model_arimax(peaks, covariates=np.arange(12, dtype=float))
    assert len(arimax.spec["covariates"]) == 1
    assert len(arimax.spec["covariates"][0]) == 12

    # mvdist 1-D scalar eval and bool index guard
    mv1 = ch.mvdist_normal([0.0], [[1.0]])
    assert np.isfinite(mv1.pdf(0.5))
    mv2 = ch.mvdist_normal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        mv2.marginal([True])

    # latin_hypercube(0, 2) shape is (0, 2)
    assert ch.latin_hypercube(0, 2, seed=1).shape == (0, 2)

    # running_statistics resume from empty state
    s0 = ch.running_statistics([])
    s1 = ch.running_statistics([1.0, 2.0, 3.0], state=s0)
    assert s1.n == 3.0 and s1.mean == 2.0
