test_that("newly wired IStandardError distributions work via dist_parameter_covariance", {
  cases <- list(
    list("Gumbel", c(100, 10)),
    list("LnNormal", c(100, 20)),
    list("Normal", c(10, 2)),
    list("Exponential", c(5, 10)),
    list("Logistic", c(10, 2)),
    list("GammaDistribution", c(10, 2)),
    list("Weibull", c(10, 2))
  )
  for (cs in cases) {
    d <- distribution(cs[[1]], cs[[2]])
    cov <- dist_parameter_covariance(d, 50, method = "mle")
    expect_equal(dim(cov), c(2L, 2L))
    expect_true(all(is.finite(cov)))
    expect_gt(cov[1, 1], 0)
    expect_gt(cov[2, 2], 0)
    qv <- dist_quantile_variance(d, 0.9, 50, method = "mle")
    expect_true(is.finite(qv) && qv > 0)
    grad <- dist_quantile_gradient(d, 0.9)
    expect_length(grad, 2L)
    expect_true(all(is.finite(grad)))
  }
})

test_that("Poisson GEV <-> GPD conversions round-trip", {
  gev <- gev_from_poisson_gpd(2.0, 100.0, 10.0, -1e-12)
  gpd <- gpd_from_poisson_gev(2.0, gev$params[[1]], gev$params[[2]], gev$params[[3]])
  expect_equal(unname(gpd$params), c(100.0, 10.0, -1e-12), tolerance = 1e-12)
})

test_that("new toolbox linalg, special, weighted stats, and sampling verbs work", {
  a <- matrix(c(3, 1, 1, 3), nrow = 2)
  svd <- svd_decomposition(a)
  expect_equal(svd$rank, 2L)
  expect_equal(svd$w, c(4, 2), tolerance = 1e-12)
  expect_equal(svd_solve(a, c(4, 4)), c(1, 1), tolerance = 1e-12)
  expect_equal(matrix_multiply(a, a), a %*% a, tolerance = 1e-12)

  bad <- matrix(c(1, 1.1, 1.1, 1), nrow = 2)
  spd <- make_symmetric_positive_definite(bad)
  expect_true(all(eigen(spd, symmetric = TRUE)$values > 0))
  reg <- regularize_matrix(bad)
  expect_true(all(eigen(reg, symmetric = TRUE)$values > 0))

  expect_equal(gamma_func(5), 24, tolerance = 1e-12)
  expect_equal(log_gamma(5), log(24), tolerance = 1e-12)
  bi <- beta_incomplete(2, 3, 0.5)
  expect_equal(beta_incomplete_inverse(2, 3, bi), 0.5, tolerance = 1e-12)
  ig <- lower_incomplete_gamma(2, 1.5)
  expect_equal(inverse_lower_incomplete_gamma(2, ig), 1.5, tolerance = 1e-12)
  expect_equal(compensated_cumulative_sum(c(1, 2, 3)), c(1, 3, 6))

  xs <- c(1, 2, 3, 4, 5)
  ws <- c(1, 2, 3, 2, 1)
  expect_equal(weighted_mean(xs, ws), 3.0)
  expect_gt(weighted_variance(xs, ws, "reliability"), 0)
  expect_gt(weighted_sd(xs, ws, "frequency"), 0)
  expect_equal(weighted_skewness(xs, ws), 0, tolerance = 1e-12)
  expect_true(is.finite(weighted_kurtosis(xs, ws)))
  expect_equal(percentile(xs, 0.5, weights = ws), 3.0, tolerance = 1e-12)

  sp <- stratify_probabilities(0.1, 0.9, 4, importance = "uniform", exhaustive = TRUE)
  expect_equal(sum(sp$weight), 1.0, tolerance = 1e-12)
  expect_equal(sp$weight[[1]], 0.3, tolerance = 1e-12)
  sep <- stratify_exceedance_probabilities(0.001, 0.99, 10, importance = "normal", exhaustive = TRUE)
  expect_equal(sum(sep$weight), 1.0, tolerance = 1e-12)

  mt1 <- mersenne_twister(5, seed = 12345)
  mt2 <- mersenne_twister(5, seed = 12345)
  expect_identical(mt1, mt2)
})

test_that("uncertainty_curves computes mode, weighted mean, and CI bands", {
  parent <- distribution("Gumbel", c(100, 10))
  sampled <- list(
    distribution("Gumbel", c(98, 9.5)),
    distribution("Gumbel", c(100, 10)),
    distribution("Gumbel", c(102, 10.5))
  )
  res <- uncertainty_curves(parent, sampled, c(0.5, 0.9, 0.99), weights = c(1, 2, 1))
  expect_length(res$mean_curve, 3L)
  expect_true(all(res$upper >= res$lower))
})
