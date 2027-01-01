"""corehydropy: Bayesian flood-frequency and extreme-value analysis.

Python bindings to a shared C++ port of the USACE-RMC Numerics / RMC.BestFit
libraries, validated value-by-value against Numerics 2.3.0 and RMC.BestFit 2.0.1.

For downstream Python packages that expect ``pynumerics`` (such as
``USACE-RMC/Stochastics``), install the companion ``pynumerics-corehydro`` package
from this repository alongside ``corehydropy`` to run with zero ``.NET`` dependency.
"""

from __future__ import annotations

import numpy as np

from ._core import GeneralizedExtremeValue, gev_fit as _gev_fit
from .distributions import (
    Distribution,
    dist_competing_risks,
    dist_empirical,
    dist_kde,
    dist_mixture,
    dist_truncated,
    distribution_names,
    gev_from_poisson_gpd,
    gpd_from_poisson_gev,
    uncertainty_curves,
)
from .toolbox import (
    Link,
    LinearRegressionResult,
    RunningCovariance,
    RunningStatistics,
    autocorrelation,
    bessel_i0e,
    bessel_i1e,
    beta_incomplete,
    beta_incomplete_inverse,
    beta_log,
    bluestein_fft,
    borgonovo_delta,
    chebyshev_eval,
    column_statistics,
    compensated_cumulative_sum,
    compensated_sum,
    convolve_fft,
    correlation,
    cross_correlation,
    curve_area,
    curve_interpolate,
    curve_simplify,
    debye,
    dft,
    dft_real,
    digamma,
    effective_sample_size,
    eigen_symmetric,
    expm1_accurate,
    first_order_sobol,
    gamma_func,
    gauss_jordan,
    histogram,
    hypot_vec,
    hypothesis_test,
    interpolate,
    interpolate_2d,
    inverse_lower_incomplete_gamma,
    inverse_upper_incomplete_gamma,
    joint_probability,
    knapsack,
    l_moments,
    linear_regression,
    link,
    link_derivative,
    link_function,
    link_inverse,
    link_names,
    log1p_accurate,
    log_gamma,
    log_sum_exp,
    lower_incomplete_gamma,
    make_symmetric_positive_definite,
    matrix_multiply,
    mersenne_twister,
    pareto_crowding_distance,
    pareto_dominates,
    pareto_front,
    pareto_gd,
    pareto_hypervolume,
    pareto_igd,
    pareto_non_dominated_sort,
    pawn,
    pawn_median,
    percentile,
    polynomial_eval,
    product_moments,
    qr_decomposition,
    qr_solve,
    ranks,
    regularize_matrix,
    running_covariance,
    running_statistics,
    shortest_distances,
    shortest_path,
    single_factor_conditional_probabilities,
    sobol_sequence,
    stratify,
    stratify_exceedance_probabilities,
    stratify_probabilities,
    summary_statistics,
    svd_decomposition,
    svd_solve,
    tabular_function,
    transpose_multiply,
    trend_names,
    trend_parameters,
    trend_predict,
    trigamma,
    try_cholesky,
    uncertain_curve_sample,
    union_single_factor,
    univariate_function,
    upper_incomplete_gamma,
    weighted_kurtosis,
    weighted_mean,
    weighted_plotting_positions,
    weighted_sd,
    weighted_skewness,
    weighted_variance,
    wilson_score_interval,
)
from .optim import Constraint, OptimResult, optim_maximize, optim_minimize
from .callback import (
    QuadratureResult,
    Rng,
    bootstrap_custom,
    derivative,
    fit_gmm_moments,
    gradient,
    hessian,
    mcmc_posterior,
    ode_solve,
    quadrature,
    quadrature_2d,
    quadrature_nd,
    root_find,
    root_find_system,
)
from .gof import (
    aic,
    aic_weights,
    aicc,
    bic,
    classification_metrics,
    column_gof_uniform,
    gof_rmse,
    gof_test,
    goodness_of_fit,
    rmse_weights,
)
from .regional import (
    regional_data,
    regional_growth_curve,
    regional_homogeneity_test,
)
from .copula import Copula, copula_fit, copula_names
from .mvdist import (
    MultivariateDistribution,
    mvdist_bivariate_empirical,
    mvdist_dirichlet,
    mvdist_multinomial,
    mvdist_names,
    mvdist_normal,
    mvdist_student_t,
)
from .data import (
    AnalysisData,
    analysis_data,
    analysis_data_hypothesis_test,
    analysis_data_statistics,
    analysis_data_summary,
    threshold_diagnostics,
)
from .ml import (
    ml_decision_tree,
    ml_elastic_net,
    ml_gaussian_mixture,
    ml_glm,
    ml_gpr,
    ml_jenks_breaks,
    ml_kmeans,
    ml_knn,
    ml_kriging,
    ml_naive_bayes,
    ml_pca,
    ml_pca_inverse_transform,
    ml_random_forest,
    variogram_covariance,
    variogram_semivariance,
)
from .models import (
    Model,
    ModelParameter,
    Trend,
    model_ar,
    model_arima,
    model_arimax,
    model_bivariate,
    model_bulletin17c,
    model_competing_risks,
    model_log_likelihood,
    model_ma,
    model_mixture,
    model_parameter,
    model_parameters,
    model_point_process,
    model_rating_curve,
    model_simulate,
    model_spatial_gev,
    model_univariate,
    model_validate,
    trend,
)
from .fit import (
    Fit,
    fit_bayesian,
    fit_diagnostics,
    fit_gmm,
    fit_map,
    fit_mle,
    quantile_variance,
)
from .mcmc import mcmc_sample
from .timeseries import TimeSeries, ts_anchored_dates, ts_interval_names
from .stats import (
    box_cox,
    box_cox_inverse,
    box_cox_lambda,
    latin_hypercube,
    mgbt_test,
    plotting_positions,
    yeo_johnson,
    yeo_johnson_inverse,
    yeo_johnson_lambda,
)
from .analysis import (
    ar_analysis,
    arima_analysis,
    arimax_analysis,
    bivariate_analysis,
    bootstrap_analysis,
    bulletin17c_analysis,
    coincident_frequency_analysis,
    competing_risk_analysis,
    composite_analysis,
    estimation_diagnostics,
    fit_distributions,
    ma_analysis,
    mixture_analysis,
    point_process_analysis,
    posterior_predictive_check,
    prior_predictive_check,
    rating_curve_analysis,
    spatial_gev_analysis,
    univariate_analysis,
)

__all__ = [
    "GeneralizedExtremeValue",
    "correlation",
    "summary_statistics",
    "product_moments",
    "l_moments",
    "ranks",
    "percentile",
    "weighted_mean",
    "weighted_variance",
    "weighted_sd",
    "weighted_skewness",
    "weighted_kurtosis",
    "wilson_score_interval",
    "effective_sample_size",
    "weighted_plotting_positions",
    "column_statistics",
    "first_order_sobol",
    "pawn",
    "pawn_median",
    "borgonovo_delta",
    "RunningStatistics",
    "running_statistics",
    "RunningCovariance",
    "running_covariance",
    "autocorrelation",
    "cross_correlation",
    "dft",
    "dft_real",
    "bluestein_fft",
    "convolve_fft",
    "histogram",
    "interpolate",
    "interpolate_2d",
    "LinearRegressionResult",
    "linear_regression",
    "sobol_sequence",
    "mersenne_twister",
    "stratify",
    "stratify_probabilities",
    "stratify_exceedance_probabilities",
    "joint_probability",
    "union_single_factor",
    "single_factor_conditional_probabilities",
    "Link",
    "link_function",
    "link",
    "link_inverse",
    "link_derivative",
    "link_names",
    "trend_predict",
    "trend_parameters",
    "trend_names",
    "qr_decomposition",
    "qr_solve",
    "gauss_jordan",
    "eigen_symmetric",
    "try_cholesky",
    "transpose_multiply",
    "matrix_multiply",
    "make_symmetric_positive_definite",
    "regularize_matrix",
    "svd_decomposition",
    "svd_solve",
    "debye",
    "polynomial_eval",
    "bessel_i0e",
    "bessel_i1e",
    "beta_log",
    "beta_incomplete",
    "beta_incomplete_inverse",
    "gamma_func",
    "log_gamma",
    "digamma",
    "trigamma",
    "lower_incomplete_gamma",
    "upper_incomplete_gamma",
    "inverse_lower_incomplete_gamma",
    "inverse_upper_incomplete_gamma",
    "chebyshev_eval",
    "compensated_sum",
    "compensated_cumulative_sum",
    "log_sum_exp",
    "hypot_vec",
    "log1p_accurate",
    "expm1_accurate",
    "univariate_function",
    "shortest_path",
    "shortest_distances",
    "hypothesis_test",
    "curve_interpolate",
    "curve_area",
    "curve_simplify",
    "uncertain_curve_sample",
    "tabular_function",
    "knapsack",
    "pareto_dominates",
    "pareto_front",
    "pareto_non_dominated_sort",
    "pareto_crowding_distance",
    "pareto_hypervolume",
    "pareto_gd",
    "pareto_igd",
    "OptimResult",
    "optim_minimize",
    "optim_maximize",
    "Constraint",
    "root_find",
    "root_find_system",
    "quadrature",
    "quadrature_2d",
    "quadrature_nd",
    "QuadratureResult",
    "ode_solve",
    "derivative",
    "gradient",
    "hessian",
    "Rng",
    "goodness_of_fit",
    "classification_metrics",
    "gof_test",
    "column_gof_uniform",
    "gof_rmse",
    "aic",
    "aicc",
    "bic",
    "aic_weights",
    "rmse_weights",
    "Distribution",
    "distribution_names",
    "dist_truncated",
    "dist_mixture",
    "dist_competing_risks",
    "dist_empirical",
    "dist_kde",
    "gev_from_poisson_gpd",
    "gpd_from_poisson_gev",
    "uncertainty_curves",
    "Copula",
    "copula_fit",
    "copula_names",
    "MultivariateDistribution",
    "mvdist_normal",
    "mvdist_student_t",
    "mvdist_dirichlet",
    "mvdist_multinomial",
    "mvdist_bivariate_empirical",
    "mvdist_names",
    "dgev",
    "pgev",
    "qgev",
    "gev_moments",
    "gev_fit",
    "Fit",
    "fit_mle",
    "fit_map",
    "fit_bayesian",
    "fit_gmm",
    "fit_gmm_moments",
    "fit_diagnostics",
    "quantile_variance",
    "univariate_analysis",
    "fit_distributions",
    "bulletin17c_analysis",
    "mixture_analysis",
    "competing_risk_analysis",
    "point_process_analysis",
    "ar_analysis",
    "ma_analysis",
    "arima_analysis",
    "arimax_analysis",
    "estimation_diagnostics",
    "composite_analysis",
    "regional_data",
    "regional_growth_curve",
    "regional_homogeneity_test",
    "spatial_gev_analysis",
    "bivariate_analysis",
    "coincident_frequency_analysis",
    "rating_curve_analysis",
    "bootstrap_analysis",
    "prior_predictive_check",
    "posterior_predictive_check",
    "mgbt_test",
    "box_cox_lambda",
    "box_cox",
    "box_cox_inverse",
    "yeo_johnson_lambda",
    "yeo_johnson",
    "yeo_johnson_inverse",
    "plotting_positions",
    "latin_hypercube",
    "mcmc_sample",
    "mcmc_posterior",
    "bootstrap_custom",
    "AnalysisData",
    "analysis_data",
    "analysis_data_hypothesis_test",
    "analysis_data_statistics",
    "analysis_data_summary",
    "threshold_diagnostics",
    # machine learning
    "ml_decision_tree",
    "ml_elastic_net",
    "ml_gaussian_mixture",
    "ml_glm",
    "ml_gpr",
    "TimeSeries",
    "ts_interval_names",
    "ts_anchored_dates",
    "ml_jenks_breaks",
    "ml_kmeans",
    "ml_knn",
    "ml_kriging",
    "ml_naive_bayes",
    "ml_pca",
    "ml_pca_inverse_transform",
    "ml_random_forest",
    "variogram_semivariance",
    "variogram_covariance",
    "Model",
    "Trend",
    "ModelParameter",
    "trend",
    "model_parameter",
    "model_univariate",
    "model_mixture",
    "model_competing_risks",
    "model_point_process",
    "model_bulletin17c",
    "model_ar",
    "model_ma",
    "model_arima",
    "model_arimax",
    "model_spatial_gev",
    "model_rating_curve",
    "model_bivariate",
    "model_validate",
    "model_simulate",
    "model_log_likelihood",
    "model_parameters",
]


def dgev(x, location=0.0, scale=1.0, shape=0.0):
    """GEV probability density at ``x``.

    Parameters
    ----------
    x : float or array_like
        Evaluation points.
    location : float, default 0.0
        Location parameter.
    scale : float, default 1.0
        Scale parameter.
    shape : float, default 0.0
        Shape parameter.

    Returns
    -------
    float or numpy.ndarray
        Density at each point, matching the shape of ``x``.
    """
    g = GeneralizedExtremeValue(location, scale, shape)
    return _apply(g.pdf, x)


def pgev(q, location=0.0, scale=1.0, shape=0.0):
    """GEV cumulative distribution at ``q``.

    Parameters
    ----------
    q : float or array_like
        Evaluation points.
    location : float, default 0.0
        Location parameter.
    scale : float, default 1.0
        Scale parameter.
    shape : float, default 0.0
        Shape parameter.

    Returns
    -------
    float or numpy.ndarray
        Cumulative probability at each point, matching the shape of ``q``.
    """
    g = GeneralizedExtremeValue(location, scale, shape)
    return _apply(g.cdf, q)


def qgev(p, location=0.0, scale=1.0, shape=0.0):
    """GEV quantile (inverse CDF) at probability ``p``.

    Parameters
    ----------
    p : float or array_like
        Non-exceedance probabilities.
    location : float, default 0.0
        Location parameter.
    scale : float, default 1.0
        Scale parameter.
    shape : float, default 0.0
        Shape parameter.

    Returns
    -------
    float or numpy.ndarray
        Quantile at each probability, matching the shape of ``p``.
    """
    g = GeneralizedExtremeValue(location, scale, shape)
    return _apply(g.quantile, p)


def gev_moments(location, scale, shape):
    """GEV distribution moments and support.

    Parameters
    ----------
    location : float
        Location parameter.
    scale : float
        Scale parameter.
    shape : float
        Shape parameter.

    Returns
    -------
    dict
        Keys ``mean``, ``median``, ``sd``, ``skewness``, ``kurtosis``, ``minimum``,
        ``maximum``. Undefined moments are ``nan``.
    """
    g = GeneralizedExtremeValue(location, scale, shape)
    return {
        "mean": g.mean(),
        "median": g.median(),
        "sd": g.standard_deviation(),
        "skewness": g.skewness(),
        "kurtosis": g.kurtosis(),
        "minimum": g.minimum(),
        "maximum": g.maximum(),
    }


def gev_fit(x, method="mle"):
    """Fit a GEV distribution to sample ``x``.

    Parameters
    ----------
    x : array_like
        Sample observations.
    method : {"mle", "lmom", "mom"}, default "mle"
        Estimation method: maximum likelihood, L-moments, or method of moments.

    Returns
    -------
    dict
        Keys ``location``, ``scale``, ``shape``.
    """
    loc, scale, shape = _gev_fit([float(v) for v in np.asarray(x).ravel()], method)
    return {"location": loc, "scale": scale, "shape": shape}


def _apply(fn, values):
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        return fn(float(arr))
    return np.array([fn(float(v)) for v in arr.ravel()]).reshape(arr.shape)
