# Regression tests for PR 2: R binding, runner, and serialization bug fixes.

test_that("ml_kmeans and ml_gaussian_mixture produce self-consistent fits without a seed", {
  x <- rbind(
    cbind(rnorm(20, 0, 0.3), rnorm(20, 0, 0.3)),
    cbind(rnorm(20, 10, 0.3), rnorm(20, 10, 0.3))
  )
  for (trial in 1:5) {
    km <- ml_kmeans(x, k = 2)
    dists <- sapply(1:2, function(c) rowSums((x - matrix(km$means[c, ], nrow(x), 2, byrow = TRUE))^2))
    nearest <- max.col(-dists) - 1L
    expect_identical(km$labels, nearest)

    gmm <- ml_gaussian_mixture(x, k = 2)
    expect_equal(length(gmm$weights), 2L)
    expect_equal(length(gmm$sigmas), 2L)
    # Cluster means must correspond to the labels assigned to the two well-separated blobs.
    c0 <- mean(x[gmm$labels == 0L, 1])
    c1 <- mean(x[gmm$labels == 1L, 1])
    expect_equal(gmm$means[1, 1], c0, tolerance = 0.25)
    expect_equal(gmm$means[2, 1], c1, tolerance = 0.25)
  }
})

test_that("analysis_data_statistics and analysis_data_hypothesis_test preserve AnalysisData metadata", {
  peaks <- c(12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 13400, 16200)
  d <- analysis_data(
    exact = data.frame(index = 1990:2001, value = peaks),
    threshold = data.frame(start_index = 1950, end_index = 1989, value = 30000, number_above = 0)
  )
  st <- analysis_data_statistics(d, all_data = TRUE)
  expect_equal(unname(st$value[["Record Length"]]), 52)

  # Split at an actual year index (1996), not 0-based positional index.
  ht <- analysis_data_hypothesis_test(d, "equal_variance_t", split_index = 1996)
  expect_true(is.finite(ht[["equal_variance_t"]]))

  # Exact data with dates preserves explicit is_low_outlier flags.
  flags <- c(FALSE, FALSE, TRUE, rep(FALSE, 9))
  d_dates <- analysis_data(exact = list(
    date = as.Date("2000-06-15") + (0:11) * 365,
    value = peaks,
    is_low_outlier = flags
  ))
  expect_identical(analysis_data_summary(d_dates)$is_low_outlier, flags)
})

test_that("gof_rmse co-sorts paired plotting_positions with unsorted observations", {
  d <- distribution("Normal", c(10, 2))
  pp <- c(0.1, 0.3, 0.5, 0.7, 0.9)
  q <- dist_quantile(d, pp)
  perm <- c(4, 1, 5, 2, 3)
  expect_equal(gof_rmse(q[perm], d, plotting_positions = pp[perm]), 0.0, tolerance = 1e-10)
})

test_that("copula_inverse_conditional_cdf and copula_exceedance vectorize cleanly", {
  cop <- copula("Clayton", theta = 2)
  u <- c(0.3, 0.5, 0.8)
  t_val <- c(0.7, 0.2, 0.9)
  ic <- copula_inverse_conditional_cdf(cop, u, t_val)
  expect_length(ic, 3L)
  expect_equal(ic, vapply(seq_along(u), function(i) copula_inverse_conditional_cdf(cop, u[i], t_val[i]), numeric(1)))

  ex_and <- copula_exceedance(cop, u, t_val, type = "and")
  expect_length(ex_and, 3L)
  expect_equal(ex_and, vapply(seq_along(u), function(i) copula_exceedance(cop, u[i], t_val[i], type = "and"), numeric(1)))

  expect_error(copula_inverse_cdf(cop, c(0.3, 0.5), c(0.7, 0.9)), "single finite number")
})

test_that("fit_bayesian handles duplicate parameter names and rejects unnamed ...", {
  x <- c(520, 580, 610, 700, 760, 850, 950, 5000, 5400, 5800, 6300, 6800)
  f <- fit_bayesian(model_mixture(c("Normal", "Normal"), x),
                    iterations = 100, output_length = 100, seed = 42, thinning_interval = 1)
  expect_equal(nrow(f$summary), length(f$parameters))
  expect_error(
    fit_bayesian(model_univariate("Normal", x), distribution = NULL, sampler = "DEMCz",
                 chains = 4L, iterations = 100L, warmup = 50L, output_length = 100L,
                 thinning_interval = 1L, seed = 12345L, point_estimator = NULL,
                 credible_level = 0.9, 123),
    "must be named"
  )
})

test_that("model_* verbs handle model_bulletin17c cleanly", {
  peaks <- c(12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 19200, 13800)
  m <- model_bulletin17c(peaks)
  v <- model_validate(m)
  expect_true(is.logical(v$is_valid))
  sim <- model_simulate(m, 5, seed = 42)
  expect_length(sim, 5L)
  mp <- model_parameters(m)
  expect_length(mp$values, 3L)
  expect_error(model_log_likelihood(m), "no log-likelihood")
})

test_that("1-D quadrature_nd, length-1 arrays, named lists, and composite eval points work", {
  q1 <- quadrature_nd(function(x) x[1]^2, min = 0, max = 1, method = "monte_carlo", seed = 42,
                      max_function_evaluations = 500)
  expect_true(is.finite(as.numeric(q1)))

  peaks <- c(12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 19200, 13800)
  ba <- bootstrap_analysis(peaks, "Normal", probabilities = 0.5, replications = 100, seed = 42)
  expect_length(ba$mode_curve, 1L)

  # Named lists in dist_mixture / dist_competing_risks / uncertain_curve_sample / tabular_function.
  dm <- dist_mixture(list(a = distribution("Normal", c(0, 1)), b = distribution("Normal", c(5, 1))),
                     weights = c(0.5, 0.5))
  expect_true(is.finite(dist_pdf(dm, 2.5)))
  # Non-finite eval points on composite distributions match flat distributions.
  expect_equal(dist_cdf(dm, c(-Inf, Inf)), c(0.0, 1.0))
  expect_equal(dist_pdf(dm, c(-Inf, Inf)), c(0.0, 0.0))

  # Composite marginal in copula_fit(method = "ifm") works without false IEstimation throw.
  d_trunc <- dist_truncated(distribution("Normal", c(10, 2)), min = 0, max = 30)
  cx <- c(8.1, 9.2, 10.5, 11.3, 12.1, 9.8, 10.2, 11.7)
  cy <- c(8.5, 9.0, 10.8, 11.0, 12.4, 9.9, 10.1, 11.9)
  cf <- copula_fit("Clayton", cx, cy, method = "ifm", margin_x = d_trunc, margin_y = d_trunc)
  expect_true(is.finite(cf$theta))

  # List-spec univariate_function works without unexported spec_array().
  expect_equal(univariate_function(list(type = "linear", parameters = c(1, 2, 0)), c(3, 4)),
               c(7, 9))
  # Invalid segmented_power throws instead of silently returning default curve.
  expect_error(univariate_function("segmented_power", c(1, 0, -1, 0), c(2)))
  # confidence_level with sigma == 0 throws.
  expect_error(univariate_function(list(type = "linear", parameters = c(1, 2, 0)), c(3),
                                   confidence_level = 0.9))

  # Resuming running_statistics / running_covariance from empty state works.
  s0 <- running_statistics(numeric(0))
  s1 <- running_statistics(c(1, 2, 3), state = s0)
  expect_equal(s1$n, 3)
  expect_equal(s1$mean, 2)
})

test_that("TimeSeries date parsing, NA guards, and input validators reject bad inputs cleanly", {
  expect_error(time_series(as.Date(c("2000-01-01", NA)), c(1, 2)), "NA")
  expect_error(time_series(c(0, NaN), c(1, 2)), "NA")
  ts_hm <- time_series("2000-01-01T12:00", 1.0)
  expect_equal(format(ts_hm$dates, "%H:%M", tz = "UTC"), "12:00")
  ts_tz <- time_series("2000-01-01T12:00:00+05:00", 1.0)
  expect_equal(format(ts_tz$dates, "%H:%M", tz = "UTC"), "07:00")
  expect_equal(length(ts_hm[]), 1L)

  # Validation on analysis knobs, mcmc SNIS & NA seed, quadrature steps, link_function, optim, mvdist.
  peaks <- c(12500, 15300, 8900, 22100, 18700, 14200, 9800, 28500, 17400, 11600, 19200, 13800)
  expect_error(univariate_analysis(peaks, "Normal", credible_level = 95, iterations = 100, output_length = 100))
  expect_error(univariate_analysis(peaks, "Normal", seed = -5, iterations = 100, output_length = 100))
  expect_error(mcmc_sample(peaks, "Normal", seed = NA))
  snis_fit <- mcmc_sample(peaks, "Normal", sampler = "SNIS", iterations = 100, output_length = 100, seed = 42)
  expect_length(snis_fit$posterior_mean, 2L)
  expect_error(quadrature(function(x) x, 0, 1, method = "gauss_legendre", steps = 10), "steps")
  expect_error(link_function("YeoJohnson", 0.5), "must be named")
  expect_error(link_function("YeoJohnson", lam = 0.5), "unknown parameter")
  expect_error(optim_minimize(function(x) sum(x^2), lower = -1, upper = 1, control = list(100)), "must be named")
  expect_error(
    optim_minimize(function(x) sum(x^2), lower = c(-2, -2), upper = c(2, 2), initial = c(1, 1),
                   method = "bfgs", gradient = function(x) c(2 * x[1]),
                   control = list(report_failure = FALSE)),
    "length"
  )
  expect_equal(dim(mvdist_random(mvdist_normal(c(0, 0), diag(2)), 0, seed = 1)), c(0L, 2L))
  expect_error(qr_solve(diag(2), matrix(c("a", "b", "c", "d"), 2, 2)), "numeric")
})
