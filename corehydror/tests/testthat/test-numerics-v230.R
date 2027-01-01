# Unit tests for Numerics v2.3.0 R bindings across regional, ML, dynamic/Pareto, linalg,
# network, spectra, hypothesis, statistics, special primitives, GOF, timeseries, optim,
# callback, distribution, and multivariate distribution surfaces.

# --- Regional frequency analysis -----------------------------------------------------------

test_that("regional_data works from raw samples and from precomputed moments", {
  sites <- list(
    A = c(100, 120, 135, 110, 150, 125, 140, 115, 130, 145),
    B = c(200, 230, 260, 210, 290, 240, 275, 225, 255, 280),
    C = c(50, 58, 66, 54, 72, 61, 68, 56, 63, 70),
    D = c(300, 345, 390, 320, 430, 360, 410, 335, 380, 420)
  )
  rd <- regional_data(sites)
  expect_identical(rd$n_sites, 4L)
  expect_identical(rd$total_n, 40L)
  expect_true(is.finite(rd$regional_t) && rd$regional_t > 0)
  expect_equal(rd$regional_l1, 1)
  expect_s3_class(rd$sites, "data.frame")
  expect_identical(names(rd$sites), c("n", "l1", "l2", "t", "t3", "t4", "discordancy"))
  expect_identical(rownames(rd$sites), c("A", "B", "C", "D"))
  expect_identical(rd$sites$n, rep(10L, 4L))
  expect_equal(rd$sites$l2, rd$sites$l1 * rd$sites$t, tolerance = 1e-12)

  # Round-trip through from_moments = TRUE (data.frame and alias list).
  rd_df <- regional_data(rd$sites, from_moments = TRUE)
  expect_equal(rd_df$regional_t, rd$regional_t, tolerance = 1e-12)
  expect_equal(rd_df$regional_t3, rd$regional_t3, tolerance = 1e-12)
  expect_equal(rd_df$regional_t4, rd$regional_t4, tolerance = 1e-12)
  expect_equal(rd_df$sites$discordancy, rd$sites$discordancy, tolerance = 1e-12)

  alias_list <- list(
    n = rd$sites$n,
    mean = rd$sites$l1,
    l_cv = rd$sites$t,
    tau3 = rd$sites$t3,
    tau4 = rd$sites$t4,
    tau5 = rep(0.05, 4)
  )
  rd_alias <- regional_data(alias_list, names = c("S1", "S2", "S3", "S4"),
                            weights = c(1, 2, 1, 2), significance = 0.05,
                            from_moments = TRUE)
  expect_identical(rownames(rd_alias$sites), c("S1", "S2", "S3", "S4"))
  expect_equal(rd_alias$regional_t5, 0.05, tolerance = 1e-12)
  expect_true(rd_alias$discordancy_critical_value >= rd$discordancy_critical_value)

  # Missing years (NA) are omitted from raw site samples.
  sites_na <- sites
  sites_na$A <- c(sites_na$A, NA_real_)
  rd_na <- regional_data(sites_na)
  expect_identical(rd_na$sites$n[[1]], 10L)
})

test_that("regional_growth_curve evaluates parameters, growth factors, and site quantiles", {
  moments <- data.frame(
    n = c(30, 25, 40, 35, 28),
    l1 = c(100, 150, 200, 120, 180),
    l_cv = c(0.20, 0.21, 0.19, 0.22, 0.20),
    t3 = c(0.15, 0.17, 0.14, 0.16, 0.15),
    t4 = c(0.14, 0.15, 0.13, 0.16, 0.14)
  )
  probs <- c(0.5, 0.9, 0.99)
  gc_sites <- regional_growth_curve(moments, family = "gev", probabilities = probs,
                                    from_moments = TRUE)
  expect_identical(names(gc_sites$parameters), c("location", "scale", "shape"))
  expect_length(gc_sites$growth_factors, 3L)
  expect_true(all(diff(gc_sites$growth_factors) > 0))
  expect_equal(dim(gc_sites$site_quantiles), c(5L, 3L))
  expect_equal(gc_sites$site_quantiles, outer(moments$l1, gc_sites$growth_factors),
               tolerance = 1e-12)

  # Direct regional moments mode (with and without site_mean, plus kappa_four).
  gc_direct <- regional_growth_curve(family = "pe3", l_cv = 0.2, tau3 = 0.15,
                                     probabilities = 0.99, site_mean = 500)
  expect_identical(names(gc_direct$parameters), c("mean", "sd", "skew"))
  expect_length(gc_direct$growth_factors, 1L)
  expect_equal(gc_direct$site_quantiles, 500 * gc_direct$growth_factors, tolerance = 1e-12)

  gc_no_q <- regional_growth_curve(family = "kappa_four", l_cv = 0.2, tau3 = 0.15, tau4 = 0.14,
                                   probabilities = probs)
  expect_identical(names(gc_no_q$parameters), c("location", "scale", "shape_k", "shape_h"))
  expect_null(gc_no_q$site_quantiles)

  expect_error(regional_growth_curve(family = "gev"), "supply either")
  expect_error(regional_growth_curve(moments, l_cv = 0.2, tau3 = 0.15, from_moments = TRUE),
               "not both")
})

test_that("regional_homogeneity_test returns the full structured Hosking-Wallis summary", {
  moments <- data.frame(
    n = c(30, 25, 40, 35, 28),
    l1 = c(100, 150, 200, 120, 180),
    l_cv = c(0.20, 0.21, 0.19, 0.22, 0.20),
    t3 = c(0.15, 0.17, 0.14, 0.16, 0.15),
    t4 = c(0.14, 0.15, 0.13, 0.16, 0.14)
  )
  h1 <- regional_homogeneity_test(moments, simulations = 100L, seed = 12345L,
                                  critical_value = 1.64, from_moments = TRUE)
  h2 <- regional_homogeneity_test(moments, simulations = 100L, seed = 12345L,
                                  critical_value = 1.64, from_moments = TRUE)
  expect_identical(h1, h2)
  expect_true(is.finite(h1$h1) && is.finite(h1$h2) && is.finite(h1$h3))
  expect_length(h1$observed_v, 3L)
  expect_length(h1$sim_mean_v, 3L)
  expect_length(h1$sim_sd_v, 3L)
  expect_identical(names(h1$kappa_parameters), c("xi", "alpha", "k", "h"))
  expect_true(is.logical(h1$is_glo_parent) && length(h1$is_glo_parent) == 1L)
  expect_true(is.integer(h1$nonpositive_mean_simulations))
  expect_true(is.finite(h1$tau4_bias) && is.finite(h1$tau4_sd))
  expect_identical(names(h1$z), c("glo", "gev", "gno", "pe3", "gpa"))
  expect_identical(names(h1$tau4), c("glo", "gev", "gno", "pe3", "gpa"))
  expect_true(is.character(h1$acceptable))
  expect_true(all(h1$acceptable %in% c("glo", "gev", "gno", "pe3", "gpa")))
  expect_identical(h1$acceptable, names(h1$z)[abs(h1$z) <= 1.64])
})

# --- Machine learning additions ------------------------------------------------------------

test_that("ml_gpr fits, predicts with variance/intervals, supports fixed hyperparameters and LOO", {
  x <- seq(0, 1, length.out = 12)
  y <- sin(2 * pi * x)
  nd <- c(0.125, 0.5, 0.875)
  fit <- ml_gpr(x, y, newdata = nd, kernel = "matern52", mean = "constant",
                restarts = 1L, seed = 12345L, loo = TRUE)
  expect_true(is.finite(fit$log_marginal_likelihood))
  expect_true(fit$signal_variance > 0)
  expect_length(fit$length_scales, 1L)
  expect_length(fit$mean_coefficients, 1L)
  expect_length(fit$prediction, 3L)
  expect_length(fit$variance, 3L)
  expect_equal(fit$prediction, sin(2 * pi * nd), tolerance = 0.05)
  expect_equal(colnames(fit$prediction_intervals), c("lower", "mean", "upper"))
  expect_true(all(fit$prediction_intervals[, "lower"] <= fit$prediction_intervals[, "mean"]))
  expect_true(all(fit$prediction_intervals[, "mean"] <= fit$prediction_intervals[, "upper"]))
  expect_equal(dim(fit$loo), c(12L, 2L))
  expect_equal(colnames(fit$loo), c("mean", "variance"))

  # Fixed hyperparameters and include_noise = TRUE.
  fixed_no_noise <- ml_gpr(x, y, newdata = nd, kernel = "squared_exponential", mean = "zero",
                           signal_variance = 1.0, length_scales = 0.3, noise_variance = 0.05,
                           include_noise = FALSE)
  fixed_noise <- ml_gpr(x, y, newdata = nd, kernel = "squared_exponential", mean = "zero",
                        signal_variance = 1.0, length_scales = 0.3, noise_variance = 0.05,
                        include_noise = TRUE)
  expect_equal(fixed_noise$variance - fixed_no_noise$variance, rep(0.05, 3L), tolerance = 1e-12)
  expect_length(fixed_no_noise$mean_coefficients, 0L)
})

test_that("ml_kriging and variogram functions work across models and kriging types", {
  lags <- c(0, 0.25, 0.5, 1.0, 2.0)
  for (m in c("spherical", "exponential", "gaussian")) {
    sv <- variogram_semivariance(lags, model = m, nugget = 0.1, partial_sill = 2.0, range = 1.0)
    cv <- variogram_covariance(lags, model = m, nugget = 0.1, partial_sill = 2.0, range = 1.0)
    expect_equal(sv[1], 0, tolerance = 1e-12, info = m)
    expect_equal(cv[1], 2.1, tolerance = 1e-12, info = m)
    expect_equal(sv[-1] + cv[-1], rep(2.1, length(lags) - 1L), tolerance = 1e-12, info = m)
  }

  coords <- cbind(c(0, 1, 0, 1, 0.5), c(0, 0, 1, 1, 0.25))
  y <- c(1.0, 2.0, 2.0, 3.0, 1.75)
  ord <- ml_kriging(coords, y, newdata = rbind(c(0, 0), c(0.5, 0.5)),
                    model = "spherical", nugget = 0.0, partial_sill = 1.0, range = 2.0,
                    type = "ordinary", cross_validate = TRUE)
  expect_equal(ord$sill, 1.0)
  expect_identical(ord$n, 5L)
  expect_identical(ord$dimensions, 2L)
  expect_equal(ord$prediction[1], y[1], tolerance = 1e-10)
  expect_equal(ord$variance[1], 0, tolerance = 1e-10)
  expect_equal(ord$prediction[2], 2.0, tolerance = 0.1)
  expect_equal(dim(ord$cross_validation), c(5L, 2L))
  expect_equal(colnames(ord$cross_validation), c("mean", "variance"))

  simp <- ml_kriging(coords, y, newdata = cbind(0.5, 0.5), type = "simple", mean = 2.0, range = 2.0)
  expect_equal(simp$known_mean, 2.0)
  univ <- ml_kriging(coords, y, newdata = cbind(0.5, 0.5), type = "universal", range = 2.0)
  expect_length(univ$trend_coefficients, 3L)
})

test_that("ml_elastic_net fits regularization paths, CV, and predictions", {
  set.seed(101)
  n <- 40L
  x <- cbind(rnorm(n), rnorm(n), rnorm(n))
  y <- 2.0 + 3.0 * x[, 1] - 1.5 * x[, 2] + rnorm(n, sd = 0.1)

  single <- ml_elastic_net(x, y, newdata = x[1:4, ], alpha = 1.0, lambda = 0.01)
  expect_length(single$lambdas, 1L)
  expect_equal(dim(single$coefficients), c(1L, 3L))
  expect_length(single$prediction, 4L)
  expect_equal(single$coefficients[1, 1], 3.0, tolerance = 0.25)
  expect_equal(single$coefficients[1, 2], -1.5, tolerance = 0.25)

  cv_fit <- ml_elastic_net(x, y, newdata = x[1:3, ], alpha = 0.5, n_lambdas = 25L,
                           cv = TRUE, folds = 5L, seed = 42L)
  n_path <- length(cv_fit$lambdas)
  expect_true(n_path >= 1L && n_path <= 25L)
  expect_equal(dim(cv_fit$coefficients), c(n_path, 3L))
  expect_equal(dim(cv_fit$cv_curve), c(n_path, 6L))
  expect_equal(colnames(cv_fit$cv_curve),
               c("lambda", "cvm", "cvsd", "intercept", "deviance_ratio", "nonzero_count"))
  expect_true(cv_fit$lambda_min > 0 && cv_fit$lambda_1se >= cv_fit$lambda_min)
  expect_length(cv_fit$coef_min, 3L)
  expect_length(cv_fit$coef_1se, 3L)
  expect_length(cv_fit$prediction, 3L)

  cv_1se <- ml_elastic_net(x, y, newdata = x[1:3, ], alpha = 0.5, n_lambdas = 25L,
                           folds = 5L, seed = 42L, s = "lambda_1se")
  expect_identical(cv_1se$lambda_1se, cv_fit$lambda_1se)
  expect_length(cv_1se$prediction, 3L)
})

test_that("ml_pca and ml_pca_inverse_transform round-trip accurately", {
  x <- cbind(
    c(2.5, 0.5, 2.2, 1.9, 3.1, 2.3, 2.0, 1.0, 1.5, 1.1),
    c(2.4, 0.7, 2.9, 2.2, 3.0, 2.7, 1.6, 1.1, 1.6, 0.9),
    c(1.1, 0.3, 1.5, 1.0, 1.7, 1.3, 0.9, 0.4, 0.8, 0.5)
  )
  fit <- ml_pca(x, newdata = x[1:3, ], basis = "covariance")
  expect_identical(fit$n_samples, 10L)
  expect_identical(fit$n_features, 3L)
  expect_identical(fit$n_components, 3L)
  expect_equal(sum(fit$explained_variance_ratio), 1, tolerance = 1e-12)
  expect_equal(dim(fit$components), c(3L, 3L))
  expect_equal(dim(fit$loadings), c(3L, 3L))
  expect_equal(dim(fit$scores), c(10L, 3L))
  expect_equal(fit$transformed, fit$scores[1:3, ], tolerance = 1e-12)

  recon <- ml_pca_inverse_transform(x, fit$scores, basis = "covariance")
  expect_equal(recon, x, tolerance = 1e-10)

  fit_cor <- ml_pca(x, basis = "correlation", n_components = 2L)
  expect_identical(fit_cor$n_components, 2L)
  expect_equal(dim(fit_cor$scores), c(10L, 2L))
  expect_equal(dim(fit_cor$loadings), c(3L, 2L))
  recon_cor <- ml_pca_inverse_transform(x, fit_cor$scores, basis = "correlation", n_components = 2L)
  expect_equal(dim(recon_cor), c(10L, 3L))
})

# --- Dynamic / Pareto ----------------------------------------------------------------------

test_that("knapsack solves 1D and multidimensional 0/1 instances", {
  k1 <- knapsack(weights = c(2, 3, 4, 5), values = c(3, 4, 5, 6), capacity = 5)
  expect_equal(k1$max_value, 7)
  expect_identical(k1$selected, c(0L, 1L))

  w2 <- matrix(c(2, 1, 3, 2, 4, 3), nrow = 3, byrow = TRUE)
  k2 <- knapsack(weights = w2, values = c(3, 4, 5), capacity = c(5, 3))
  expect_equal(k2$max_value, 7)
  expect_identical(k2$selected, c(0L, 1L))
})

test_that("pareto_* utilities handle minimization, maximization, sorting, crowding, HV, GD, IGD", {
  expect_true(pareto_dominates(c(1, 2), c(2, 3)))
  expect_false(pareto_dominates(c(1, 3), c(2, 2)))
  expect_true(pareto_dominates(c(3, 2), c(2, 1), minimize = FALSE))
  expect_true(pareto_dominates(c(1, 5), c(2, 4), minimize = c(TRUE, FALSE)))

  pts <- matrix(c(1, 5, 2, 3, 4, 2, 3, 4, 5, 5), ncol = 2, byrow = TRUE)
  pf <- pareto_front(pts)
  expect_identical(pf, c(0L, 1L, 2L))

  ranks <- pareto_non_dominated_sort(pts)
  expect_identical(ranks[1:3], c(0L, 0L, 0L))
  expect_true(ranks[4] > 0L && ranks[5] > ranks[4])

  cd_all <- pareto_crowding_distance(pts)
  expect_length(cd_all, 5L)
  cd_front <- pareto_crowding_distance(pts, front_indices = pf)
  expect_length(cd_front, 3L)
  expect_true(is.infinite(cd_front[1]) && is.infinite(cd_front[3]))
  expect_true(is.finite(cd_front[2]) && cd_front[2] > 0)

  hv <- pareto_hypervolume(pts[1:3, ], reference_point = c(6, 6))
  expect_equal(hv, (6 - 1) * (6 - 5) + (6 - 2) * (5 - 3) + (6 - 4) * (3 - 2), tolerance = 1e-12)

  ref <- pts[1:3, ]
  expect_equal(pareto_gd(ref, ref), 0, tolerance = 1e-12)
  expect_equal(pareto_igd(ref, ref), 0, tolerance = 1e-12)
  expect_gt(pareto_gd(pts[4:5, ], ref), 0)
  expect_gt(pareto_igd(pts[4:5, ], ref), 0)
})

# --- Linalg & Network ----------------------------------------------------------------------

test_that("eigen_symmetric, try_cholesky, and transpose_multiply work accurately", {
  a <- matrix(c(4, 1, 0.5, 1, 3, 0.2, 0.5, 0.2, 2), nrow = 3, byrow = TRUE)
  for (m in c("jacobi", "ql")) {
    e <- eigen_symmetric(a, method = m)
    expect_true(e$converged)
    expect_length(e$values, 3L)
    expect_equal(dim(e$vectors), c(3L, 3L))
    expect_equal(e$vectors %*% diag(e$values) %*% t(e$vectors), a, tolerance = 1e-10, info = m)
    expect_true(is.finite(e$effective_sample_size) && e$effective_sample_size > 0)
  }

  ch_spd <- try_cholesky(a)
  expect_true(ch_spd$succeeded)
  expect_equal(ch_spd$jitter, 0)
  expect_equal(ch_spd$l %*% t(ch_spd$l), a, tolerance = 1e-12)

  psd <- matrix(c(1, 1, 1, 1), nrow = 2)
  ch_psd <- try_cholesky(psd)
  expect_true(ch_psd$succeeded)
  expect_gt(ch_psd$jitter, 0)

  bad <- matrix(c(-5, 0, 0, -5), nrow = 2)
  ch_bad <- try_cholesky(bad)
  expect_false(ch_bad$succeeded)
  expect_null(ch_bad$l)

  m1 <- matrix(1:6, nrow = 3, ncol = 2)
  m2 <- matrix(c(2, 0, 1, 3, 1, 4, 0, 2, 1), nrow = 3, ncol = 3)
  expect_equal(transpose_multiply(m1), crossprod(m1), tolerance = 1e-12)
  expect_equal(transpose_multiply(m1, m2), crossprod(m1, m2), tolerance = 1e-12)
})

test_that("shortest_distances solves CSR shortest distances with optional details and limit", {
  # 0 -> 1 (2.5), 0 -> 2 (10.0), 1 -> 2 (3.0), node 3 disconnected
  row_start <- c(0, 2, 3, 3, 3)
  to_node <- c(1, 2, 2)
  weight <- c(2.5, 10.0, 3.0)

  d <- shortest_distances(row_start, to_node, weight, node_count = 4, sources = 0)
  expect_equal(d, c(0, 2.5, 5.5, Inf))

  det <- shortest_distances(row_start, to_node, weight, node_count = 4, sources = 0,
                            include_details = TRUE)
  expect_s3_class(det, "data.frame")
  expect_identical(names(det), c("distance", "predecessor", "nearest_source"))
  expect_equal(det$distance, c(0, 2.5, 5.5, Inf))
  expect_identical(det$predecessor, c(-1L, 0L, 1L, -1L))
  expect_identical(det$nearest_source, c(0L, 0L, 0L, -1L))

  d_lim <- shortest_distances(row_start, to_node, weight, node_count = 4, sources = 0, limit = 4.0)
  expect_equal(d_lim, c(0, 2.5, Inf, Inf))
})

# --- Spectra -------------------------------------------------------------------------------

test_that("bluestein_fft, convolve_fft, and autocorrelation(centered = FALSE) work", {
  # Prime length n = 5 complex signal packed as 10 doubles.
  x <- c(1, 0, 2, -1, 0.5, 0.5, -1, 2, 3, 0)
  spec <- bluestein_fft(x)
  back <- bluestein_fft(spec, inverse = TRUE) / 5
  expect_equal(back, x, tolerance = 1e-11)

  expect_equal(convolve_fft(c(1, 2, 3), c(4, 5)), c(4, 13, 22, 15), tolerance = 1e-12)

  s <- c(10, 11, 10, 11, 10, 11, 10, 11)
  ac_c <- autocorrelation(s, max_lag = 2, centered = TRUE)
  ac_u <- autocorrelation(s, max_lag = 2, centered = FALSE)
  expect_lt(ac_c$value[2], 0)
  expect_gt(ac_u$value[2], 0.85)
})

# --- Hypothesis tests ----------------------------------------------------------------------

test_that("hypothesis_test supports two_sample_ks, hartigan_dip, hartigan_dip_test, and bootstrap unimodality", {
  x <- sort(c(1.0, 2.0, 3.0, 4.0, 5.0))
  y <- sort(c(1.5, 2.5, 3.5, 4.5, 5.5))
  ks <- hypothesis_test(x, y, method = "two_sample_ks")
  expect_named(ks, "statistic")
  expect_equal(unname(ks), 0.2, tolerance = 1e-12)

  bimodal <- c(0.1, 0.2, 0.15, 0.18, 0.22, 0.19, 0.21, 0.17, 0.16, 0.23,
               5.1, 5.2, 5.15, 5.18, 5.22, 5.19, 5.21, 5.17, 5.16, 5.23)
  dip <- hypothesis_test(bimodal, method = "hartigan_dip")
  expect_named(dip, "statistic")
  expect_gt(unname(dip), 0.05)

  dt1 <- hypothesis_test(bimodal, method = "hartigan_dip_test", realizations = 200L, seed = 42L)
  dt2 <- hypothesis_test(bimodal, method = "hartigan_dip_test", realizations = 200L, seed = 42L)
  expect_identical(dt1, dt2)
  expect_named(dt1, "p_value")
  expect_lt(unname(dt1), 0.05)

  u1 <- hypothesis_test(bimodal, method = "unimodality", realizations = 20L, seed = 42L)
  u2 <- hypothesis_test(bimodal, method = "unimodality", realizations = 20L, seed = 42L)
  expect_identical(u1, u2)
  expect_named(u1, "p_value")
  expect_true(unname(u1) >= 0 && unname(u1) <= 1)
})

# --- Statistics & Special primitives -------------------------------------------------------

test_that("statistics additions and extensions behave accurately", {
  w <- wilson_score_interval(25, 100, confidence_level = 0.95)
  expect_named(w, c("lower", "upper"))
  expect_true(w[["lower"]] < 0.25 && w[["upper"]] > 0.25)

  expect_equal(effective_sample_size(c(1, 1, 1, 1)), 4)
  expect_lt(effective_sample_size(c(0.95, 0.025, 0.025)), 1.2)

  wpp <- weighted_plotting_positions(c(1, 2, 3, 2, 1), method = "hazen")
  expect_length(wpp, 5L)
  expect_true(all(diff(wpp) > 0) && all(wpp > 0 & wpp < 1))
  expect_equal(weighted_plotting_positions(c(1, 1, 1, 1), alpha = 0),
               plotting_positions(4, method = "weibull"), tolerance = 1e-12)
  expect_error(weighted_plotting_positions(c(1, 2), method = "weibull", alpha = 0), "not both")

  lm5 <- l_moments(c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9), nmom = 5L)
  expect_named(lm5, c("l1", "l2", "t3", "t4", "t5"))

  p_pp <- percentile(c(10, 20, 30, 40, 50), probs = c(0.25, 0.5, 0.75),
                     plotting_position = "weibull")
  expect_equal(p_pp[2], 30, tolerance = 1e-12)
  p_w <- percentile(c(10, 20, 30, 40, 50), probs = 0.5, plotting_position = "hazen",
                    weights = c(1, 1, 1, 1, 10))
  expect_gt(p_w, 30)
  expect_equal(percentile(1:5, 0.5, weights = rep(1, 5)), 3.0, tolerance = 1e-12)

  mat <- cbind(a = c(1, 2, 3, 4, 5), b = c(10, NA, 30, 40, Inf))
  cm <- column_statistics(mat, stat = "mean", include_excluded = TRUE)
  expect_equal(unname(cm$values), c(3, 80 / 3), tolerance = 1e-12)
  expect_identical(unname(cm$excluded), c(0L, 2L))
  expect_equal(unname(column_statistics(mat, stat = "variance")[["a"]]), stats::var(1:5),
               tolerance = 1e-12)
  expect_equal(unname(column_statistics(mat, stat = "sd")[["a"]]), stats::sd(1:5),
               tolerance = 1e-12)
  cp <- column_statistics(mat, stat = "percentile", p = c(0.25, 0.5, 0.75),
                          plotting_position = "weibull", include_excluded = TRUE)
  expect_equal(dim(cp$values), c(3L, 2L))
  expect_identical(unname(cp$excluded), c(0L, 2L))
  clm <- column_statistics(mat, stat = "l_moments", nmom = 5L)
  expect_equal(dim(clm), c(5L, 2L))
  expect_equal(clm[, "a"], unname(l_moments(1:5, nmom = 5L)), tolerance = 1e-12)
})

test_that("special functions and numerical stability primitives work accurately", {
  expect_equal(bessel_i0e(c(0, 1, 1000))[1], 1, tolerance = 1e-12)
  expect_true(all(is.finite(bessel_i0e(c(0, 1, 1000)))))
  expect_equal(bessel_i1e(c(0, 1, 1000))[1], 0, tolerance = 1e-12)
  expect_true(all(is.finite(bessel_i1e(c(0, 1, 1000)))))

  expect_equal(beta_log(c(2, 10), c(3, 20)), lbeta(c(2, 10), c(3, 20)), tolerance = 1e-12)

  # T_0(x) = 1, T_1(x) = x, T_2(x) = 2x^2 - 1; C# Evaluate.Chebyshev uses standard Clenshaw
  # convention (first term halved: 0.5 * c[0] + c[1]*T_1 + c[2]*T_2).
  ch_full <- chebyshev_eval(c(2, 3, 4), c(0, 0.5))
  ch_two <- chebyshev_eval(c(2, 3, 4), c(0, 0.5), terms = 2L)
  expect_length(ch_full, 2L)
  expect_length(ch_two, 2L)
  expect_false(isTRUE(all.equal(ch_full, ch_two)))

  expect_equal(compensated_sum(c(1e16, 1, -1e16)), 1, tolerance = 1e-12)
  expect_equal(compensated_sum(c(1, 2, 3, 4), kahan = TRUE), 10, tolerance = 1e-12)

  expect_equal(log_sum_exp(c(-1000, -1000)), -1000 + log(2), tolerance = 1e-12)
  m <- matrix(c(0, 0, log(2), log(2)), nrow = 2, byrow = TRUE)
  expect_equal(log_sum_exp(m, axis = 1L), c(log(2), log(4)), tolerance = 1e-12)
  expect_equal(log_sum_exp(m, axis = 0L), c(log(3), log(3)), tolerance = 1e-12)

  expect_equal(hypot_vec(c(3, 5, 1e300), c(4, 12, 1e300)), c(5, 13, sqrt(2) * 1e300),
               tolerance = 1e-12)
  expect_equal(log1p_accurate(c(0, 1e-14)), log1p(c(0, 1e-14)), tolerance = 1e-15)
  expect_equal(expm1_accurate(c(0, 1e-14)), expm1(c(0, 1e-14)), tolerance = 1e-15)
})

# --- GOF & TimeSeries ----------------------------------------------------------------------

test_that("column_gof_uniform and gof_test(data_is_sorted) match expected values", {
  u <- cbind(a = c(0.1, 0.3, 0.5, 0.7, 0.9), b = c(0.05, 0.1, 0.2, 0.8, 0.95))
  ks_cols <- column_gof_uniform(u, test = "ks")
  ad_cols <- column_gof_uniform(u, test = "ad")
  expect_named(ks_cols, c("a", "b"))
  expect_named(ad_cols, c("a", "b"))
  unif <- distribution("Uniform", c(0, 1))
  expect_equal(unname(ks_cols[["a"]]), gof_test(u[, "a"], unif, "ks", data_is_sorted = TRUE),
               tolerance = 1e-12)
  expect_equal(unname(ad_cols[["b"]]), gof_test(u[, "b"], unif, "ad", data_is_sorted = TRUE),
               tolerance = 1e-12)

  x <- c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9)
  d <- distribution("Normal", c(3.4, 1.1))
  expect_identical(gof_test(sort(x), d, "ks", data_is_sorted = TRUE), gof_test(x, d, "ks"))
  expect_identical(gof_test(sort(x), d, "ad", data_is_sorted = TRUE), gof_test(x, d, "ad"))
})

test_that("ts_anchored_dates, ts_aggregate_by_interval, and ts_difference(label_at_later_date) work", {
  d <- ts_anchored_dates(as.Date("2024-01-31"), count = 4L, time_interval = "one_month")
  expect_s3_class(d, "POSIXct")
  expect_identical(format(d, "%Y-%m-%d", tz = "UTC"),
                   c("2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30"))

  daily <- time_series(as.Date("2024-01-01") + 0:59, seq_len(60), "one_day")
  monthly_avg <- ts_aggregate_by_interval(daily, "one_month", block_function = "average")
  expect_identical(monthly_avg$interval, "one_month")
  expect_equal(length(monthly_avg), 2L)
  expect_equal(monthly_avg$values[1], mean(1:31), tolerance = 1e-12)
  expect_equal(monthly_avg$values[2], mean(32:60), tolerance = 1e-12)

  monthly_sum <- ts_aggregate_by_interval(daily, "one_month", block_function = "sum")
  expect_equal(monthly_sum$values, c(sum(1:31), sum(32:60)), tolerance = 1e-12)

  ts <- time_series(as.Date("2024-01-01") + 0:4, c(1, 3, 6, 10, 15), "one_day")
  d_early <- ts_difference(ts, lag = 1, differences = 1, label_at_later_date = FALSE)
  d_late <- ts_difference(ts, lag = 1, differences = 1, label_at_later_date = TRUE)
  expect_identical(d_early$values, d_late$values)
  expect_identical(as.Date(d_early$dates[1]), as.Date("2024-01-01"))
  expect_identical(as.Date(d_late$dates[1]), as.Date("2024-01-02"))
})

# --- Optimizers ----------------------------------------------------------------------------

test_that("lbfgsb, cmaes, and dds optimize with new v2.3.0 controls", {
  quad <- function(p) (p[1] - 3)^2 + (p[2] + 1)^2
  quad_grad <- function(p) c(2 * (p[1] - 3), 2 * (p[2] + 1))

  # L-BFGS-B with unbounded coordinates (-Inf/Inf) and analytic gradient.
  lb <- optim_minimize(quad, initial = c(0, 0), lower = c(-Inf, -Inf), upper = c(Inf, Inf),
                       method = "lbfgsb", gradient = quad_grad,
                       control = list(memory_size = 7L, max_line_search_steps = 25L))
  expect_equal(lb$parameters, c(3, -1), tolerance = 1e-6)
  expect_true(is.matrix(lb$hessian))

  # One-sided bound on L-BFGS-B: p[1] >= 4 clamps optimum to (4, -1).
  lb_bound <- optim_minimize(quad, initial = c(5, 0), lower = c(4, -Inf), upper = c(Inf, Inf),
                             method = "lbfgsb", gradient = quad_grad)
  expect_equal(lb_bound$parameters, c(4, -1), tolerance = 1e-6)

  # Non-lbfgsb still rejects infinite bounds.
  expect_error(optim_minimize(quad, initial = c(0, 0), lower = c(-Inf, -10), upper = c(10, 10),
                              method = "bfgs"), "finite")

  # CMA-ES with and without initial, plus restarts / polish.
  cm1 <- optim_minimize(quad, lower = c(-10, -10), upper = c(10, 10), method = "cmaes",
                        seed = 42L,
                        control = list(population_size = 12L, initial_step_size = 0.25,
                                       restarts = 1L, polish = TRUE, polish_method = "powell"))
  expect_equal(cm1$parameters, c(3, -1), tolerance = 1e-4)
  cm2 <- optim_minimize(quad, initial = c(0, 0), lower = c(-10, -10), upper = c(10, 10),
                        method = "cmaes", seed = 42L)
  expect_equal(cm2$parameters, c(3, -1), tolerance = 1e-4)

  # DDS with and without initial, plus evaluation_budget / perturbation_size / polish.
  dd1 <- optim_minimize(quad, lower = c(-10, -10), upper = c(10, 10), method = "dds",
                        seed = 42L,
                        control = list(evaluation_budget = 200L, perturbation_size = 0.2,
                                       polish = TRUE, polish_method = "bfgs"))
  expect_equal(dd1$parameters, c(3, -1), tolerance = 1e-3)
  dd2 <- optim_minimize(quad, initial = c(0, 0), lower = c(-10, -10), upper = c(10, 10),
                        method = "dds", seed = 42L, control = list(evaluation_budget = 150L))
  expect_equal(dd2$parameters, c(3, -1), tolerance = 0.2)

  # Multi-start and MLSL with local_method = "lbfgsb".
  ms <- optim_minimize(quad, initial = c(0, 0), lower = c(-10, -10), upper = c(10, 10),
                       method = "multi_start", seed = 42L,
                       control = list(local_method = "lbfgsb", max_iterations = 15L))
  expect_equal(ms$parameters, c(3, -1), tolerance = 1e-4)
  ml <- optim_minimize(quad, initial = c(0, 0), lower = c(-10, -10), upper = c(10, 10),
                       method = "mlsl", seed = 42L,
                       control = list(local_method = "lbfgsb", max_iterations = 15L))
  expect_equal(ml$parameters, c(3, -1), tolerance = 1e-4)
})

test_that("v2.3.0 controls reach de, bfgs, brent, particle_swarm, sce, and simulated_annealing", {
  quad <- function(p) (p[1] - 2.3)^2 + (p[2] - 1.7)^2

  # DE integer_parameters (index and logical) and initial_population (matrix).
  init_pop <- rbind(c(0, 0), c(1, 1), c(2, 2), c(3, 3), c(4, 2), c(2, 4), c(1, 3), c(3, 1))
  de_int <- optim_minimize(quad, lower = c(-5, -5), upper = c(5, 5), method = "de", seed = 7L,
                           control = list(population_size = 8L, integer_parameters = c(0L),
                                          initial_population = init_pop,
                                          polish = TRUE, polish_method = "nelder_mead"))
  expect_equal(de_int$parameters[1], round(de_int$parameters[1]), tolerance = 1e-12)
  expect_equal(de_int$parameters[1], 2, tolerance = 1e-6)

  # BFGS scale_initial_inverse_hessian.
  bf <- optim_minimize(quad, initial = c(0, 0), lower = c(-10, -10), upper = c(10, 10),
                       method = "bfgs", control = list(scale_initial_inverse_hessian = TRUE))
  expect_equal(bf$parameters, c(2.3, 1.7), tolerance = 1e-5)

  # Global polish controls on particle_swarm, sce, simulated_annealing.
  for (m in c("particle_swarm", "sce", "simulated_annealing")) {
    fit <- optim_minimize(quad, lower = c(-5, -5), upper = c(5, 5), method = m, seed = 7L,
                          control = list(max_iterations = 15L, polish = TRUE,
                                         polish_method = "bfgs"))
    expect_equal(fit$parameters, c(2.3, 1.7), tolerance = 1e-3, info = m)
  }

  # Brent with new Optimizer-base controls: default omits Hessian, explicit compute_hessian = TRUE computes 1x1 Hessian.
  b_default <- optim_minimize(function(p) (p[1] - 3)^2, lower = -5, upper = 5, method = "brent")
  expect_null(b_default$hessian)
  b_hess <- optim_minimize(function(p) (p[1] - 3)^2, lower = -5, upper = 5, method = "brent",
                           control = list(max_function_evaluations = 500L, report_failure = TRUE,
                                          compute_hessian = TRUE))
  expect_equal(b_hess$parameters, 3, tolerance = 1e-5)
  expect_equal(dim(b_hess$hessian), c(1L, 1L))
  expect_equal(b_hess$hessian[1, 1], 2, tolerance = 1e-2)
})

# --- Callback additions --------------------------------------------------------------------

test_that("quadrature supports agk_method and min_depth/max_depth on gauss_kronrod", {
  f <- function(x) 1 / (1 + 100 * x * x)
  exact <- 2 * atan(10) / 10
  for (am in c("local_bisection", "recursive", "qags")) {
    q <- quadrature(f, lower = -1, upper = 1, agk_method = am, min_depth = 1L, max_depth = 30L)
    expect_equal(as.numeric(q), exact, tolerance = 1e-6, info = am)
    expect_identical(attr(q, "status"), "Success")
  }
  expect_error(quadrature(f, -1, 1, method = "simpsons", agk_method = "qags"), "gauss_kronrod")
})

test_that("bootstrap_custom reports failed_attempts for regular and pivotal runs", {
  x <- c(4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7)
  resamp <- function(data, parameters, rng) {
    data[rng_integers(rng, length(data), 0, length(data)) + 1L]
  }
  calls <- 0L
  flaky_stat <- function(p) {
    calls <<- calls + 1L
    # First call is the up-front probe on original parameters; fail every 7th replicate call.
    if (calls > 1L && calls %% 7L == 0L) return(NaN)
    p
  }
  b <- bootstrap_custom(data = x, resample = resamp, fit = function(data) mean(data),
                        statistic = flaky_stat, replicates = 30L, seed = 12345L)
  expect_true("failed_attempts" %in% names(b))
  expect_true(is.integer(b$failed_attempts))
  expect_gt(b$failed_attempts, 0L)

  fit_cov <- function(data) {
    n <- length(data)
    mu <- mean(data)
    s2 <- mean((data - mu)^2)
    list(parameters = c(mu, sqrt(s2)),
         covariance = matrix(c(s2 / n, 0, 0, s2 / (2 * n)), 2L, 2L))
  }
  bp <- bootstrap_custom(data = x, resample = resamp, statistic = function(p) p,
                         fit_with_covariance = fit_cov, run_type = "pivotal",
                         replicates = 25L, seed = 12345L)
  expect_true("failed_attempts" %in% names(bp))
  expect_true(is.integer(bp$failed_attempts))
  expect_gte(bp$failed_attempts, 0L)
})

# --- Distribution & MVDist additions -------------------------------------------------------

test_that("dist_inverse_ccdf, dist_parameter_set_quantiles, and fixed dist_fit work", {
  d <- distribution("Normal", c(100, 15))
  p <- c(0.01, 0.1, 0.5)
  expect_equal(dist_inverse_ccdf(d, p), dist_quantile(d, 1 - p), tolerance = 1e-12)
  # Extreme upper tail on GPD (closed-form survival-space inverse_ccdf where 1 - p loses precision).
  q_ext <- dist_inverse_ccdf(distribution("GeneralizedPareto", c(0, 0.5, 0)), 1e-12)
  expect_equal(q_ext, -0.5 * log(1e-12), tolerance = 1e-12)

  # Composite distribution also supports dist_inverse_ccdf.
  tr <- dist_truncated(d, min = 80, max = 130)
  expect_equal(dist_inverse_ccdf(tr, 0.25), dist_quantile(tr, 0.75), tolerance = 1e-10)

  # Batch parameter_set_quantiles with valid and invalid rows.
  ps <- rbind(c(0, 1), c(10, 2), c(0, -1), c(NaN, 1))
  pq <- dist_parameter_set_quantiles(d, ps, c(0.5, 0.9))
  expect_equal(dim(pq$quantiles), c(4L, 2L))
  expect_identical(pq$valid, c(TRUE, TRUE, FALSE, FALSE))
  expect_equal(pq$quantiles[1, ], dist_quantile(distribution("Normal", c(0, 1)), c(0.5, 0.9)),
               tolerance = 1e-12)
  expect_equal(pq$quantiles[2, ], dist_quantile(distribution("Normal", c(10, 2)), c(0.5, 0.9)),
               tolerance = 1e-12)
  expect_true(all(is.nan(pq$quantiles[3, ])))

  # List input to dist_parameter_set_quantiles.
  pq_list <- dist_parameter_set_quantiles(d, list(c(0, 1), c(10, 2)), 0.5)
  expect_equal(dim(pq_list$quantiles), c(2L, 1L))
  expect_equal(pq_list$quantiles[, 1], c(0, 10), tolerance = 1e-12)

  # Fixed-location and fixed-parameters fitting on GeneralizedPareto.
  gpd_true <- distribution("GeneralizedPareto", c(100, 25, 0.1))
  sample_gpd <- dist_random(gpd_true, 200, seed = 42L)
  fit_fl <- dist_fit("GeneralizedPareto", sample_gpd, method = "mle", fixed_location = 100)
  expect_s3_class(fit_fl, "corehydro_dist")
  expect_equal(fit_fl$params[[1]], 100)

  fit_fp_vec <- dist_fit("GeneralizedPareto", sample_gpd, method = "mle",
                         fixed_parameters = c(100, NA, NA))
  fit_fp_list <- dist_fit("GeneralizedPareto", sample_gpd, method = "mle",
                          fixed_parameters = list(100, NULL, NULL))
  expect_equal(fit_fp_vec$params, fit_fl$params, tolerance = 1e-12)
  expect_equal(fit_fp_list$params, fit_fl$params, tolerance = 1e-12)

  expect_error(dist_fit("GeneralizedPareto", sample_gpd, fixed_location = 100,
                        fixed_parameters = c(100, NA, NA)), "not both")
})

test_that("mvdist_student_t integrator settings and mvdist_categorical_indices work", {
  S <- matrix(c(1, 0.3, 0.2, 0.3, 1, 0.4, 0.2, 0.4, 1), nrow = 3, byrow = TRUE)
  t1 <- mvdist_student_t(df = 5, location = c(0, 0, 0), scale = S, seed = 12345L,
                         max_evaluations = 5000L, abs_error = 1e-4, rel_error = 1e-4)
  t2 <- mvdist_student_t(df = 5, location = c(0, 0, 0), scale = S, seed = 12345L,
                         max_evaluations = 5000L, abs_error = 1e-4, rel_error = 1e-4)
  c1 <- mvdist_cdf(t1, c(1, 1, 1))
  c2 <- mvdist_cdf(t2, c(1, 1, 1))
  expect_identical(c1, c2)
  expect_true(c1 > 0.5 && c1 < 1)

  mn <- mvdist_multinomial(10, c(0.2, 0.3, 0.5))
  expect_identical(mvdist_categorical_indices(mn, c(0.0, 0.19, 0.2, 0.49, 0.5, 0.99)),
                   c(0L, 0L, 1L, 1L, 2L, 2L))
  expect_identical(mvdist_categorical_indices(mn, c(0.2, 0.5), inclusive = TRUE), c(0L, 1L))
  expect_identical(mvdist_categorical_indices(mn, c(0.5, 1.5, 2.5),
                                              cumulative_weights = c(1.0, 2.0, 4.0)),
                   c(0L, 1L, 2L))
})

test_that("quadrature_nd monte_carlo with use_sobol resolves direction numbers for dim > 1", {
  res <- quadrature_nd(
    function(x) if (x[1]^2 + x[2]^2 < 1) 1 else 0,
    min = c(-1, -1), max = c(1, 1),
    method = "monte_carlo", use_sobol = TRUE,
    seed = 12345L, min_iterations = 500L, max_iterations = 2000L, relative_tolerance = 0.01
  )
  expect_true(is.finite(as.numeric(res)) && abs(as.numeric(res) - pi) < 0.1)
})
