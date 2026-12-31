# Regression tests for PR 3 (v0.16): R binding and surface bug fixes.

test_that("fit_bayesian on K >= 2 model_mixture produces a valid full-K fitted $model", {
  peaks <- c(520, 580, 610, 700, 760, 850, 950, 5000, 5400, 5800, 6300, 6800)
  f <- fit_bayesian(
    model_mixture(c("Normal", "Normal"), peaks),
    iterations = 100, warmup = 50, output_length = 100, seed = 12345
  )

  # MCMC samples K - 1 weights (5 coordinates), while $model carries full K weights (6 params).
  expect_length(f$parameters, 5L)
  expect_length(f$model$spec$parameter_values, 6L)
  expect_equal(sum(f$model$spec$parameter_values[1:2]), 1.0, tolerance = 1e-12)

  ll <- model_log_likelihood(f$model)
  expect_true(is.finite(ll$data_log_likelihood))
  expect_true(model_validate(f$model)$is_valid)
  expect_length(model_simulate(f$model, n = 5, seed = 42), 5L)

  # AIC / BIC also agree on the K >= 2 Bayesian mixture (df == n_sampled == 5).
  expect_equal(AIC(f), f$aic, tolerance = 1e-12)
  expect_equal(BIC(f), f$bic, tolerance = 1e-12)
})

test_that("AIC() and BIC() match $aic and $bic on fit_mle, fit_map, and fit_bayesian", {
  peaks <- c(12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600)
  m <- model_univariate(
    "Normal", peaks,
    parameters = list(
      model_parameter("mean", prior = distribution("Normal", c(16000, 4000))),
      model_parameter("sd", prior = distribution("Normal", c(5000, 2000)))
    ),
    use_default_flat_priors = FALSE
  )

  f_mle <- fit_mle(m)
  expect_equal(AIC(f_mle), f_mle$aic, tolerance = 1e-12)
  expect_equal(BIC(f_mle), f_mle$bic, tolerance = 1e-12)

  f_map <- fit_map(m)
  expect_false(isTRUE(all.equal(f_map$log_likelihood, f_map$data_log_likelihood)))
  expect_equal(as.numeric(logLik(f_map)), f_map$data_log_likelihood, tolerance = 1e-12)
  expect_equal(AIC(f_map), f_map$aic, tolerance = 1e-12)
  expect_equal(BIC(f_map), f_map$bic, tolerance = 1e-12)

  f_bayes <- fit_bayesian(m, iterations = 100, warmup = 50, output_length = 100, seed = 12345)
  expect_false(isTRUE(all.equal(f_bayes$log_likelihood, f_bayes$data_log_likelihood)))
  expect_equal(as.numeric(logLik(f_bayes)), f_bayes$data_log_likelihood, tolerance = 1e-12)
  expect_equal(AIC(f_bayes), f_bayes$aic, tolerance = 1e-12)
  expect_equal(BIC(f_bayes), f_bayes$bic, tolerance = 1e-12)

  # GMM remains NA_real_ (never NaN).
  f_gmm <- fit_gmm(model_bulletin17c(peaks))
  expect_identical(f_gmm$data_log_likelihood, NA_real_)
  expect_identical(as.numeric(logLik(f_gmm)), NA_real_)
  expect_identical(AIC(f_gmm), NA_real_)
  expect_identical(BIC(f_gmm), NA_real_)
})

test_that("dist_fit fixed_parameters accepts plain R NA and rejects non-NA logicals", {
  gpd_true <- distribution("GeneralizedPareto", c(100, 25, 0.1))
  x <- dist_random(gpd_true, 200, seed = 42L)
  fit_fl <- dist_fit("GeneralizedPareto", x, method = "mle", fixed_location = 100)
  full <- dist_fit("GeneralizedPareto", x, method = "mle")

  # List branch: length-1 logical NA treated identically to NA_real_ / NULL.
  d_list_mix <- dist_fit("GeneralizedPareto", x, method = "mle",
                         fixed_parameters = list(100, NA, NA))
  expect_equal(d_list_mix$params, fit_fl$params, tolerance = 1e-12)

  d_list_na <- dist_fit("GeneralizedPareto", x, method = "mle",
                        fixed_parameters = list(NA, NA, NA))
  expect_equal(d_list_na$params, full$params, tolerance = 1e-10)

  # Vector branch: all-NA logical vector treated as all-unfixed.
  d_vec_na <- dist_fit("GeneralizedPareto", x, method = "mle",
                       fixed_parameters = c(NA, NA, NA))
  expect_equal(d_vec_na$params, full$params, tolerance = 1e-10)

  # Non-NA logicals still rejected cleanly in both branches.
  expect_error(
    dist_fit("GeneralizedPareto", x, fixed_parameters = list(TRUE, NA, NA)),
    "fixed_parameters"
  )
  expect_error(
    dist_fit("GeneralizedPareto", x, fixed_parameters = list(100, FALSE, NA)),
    "fixed_parameters"
  )
  expect_error(
    dist_fit("GeneralizedPareto", x, fixed_parameters = c(TRUE, NA, NA)),
    "fixed_parameters"
  )
  expect_error(
    dist_fit("GeneralizedPareto", x, fixed_parameters = c(NA, FALSE, NA)),
    "fixed_parameters"
  )
})

test_that("ml_gpr and ml_elastic_net treat seed = 0 deterministically and reject out-of-range seeds", {
  set.seed(7)
  x <- seq(0, 1, length.out = 12)
  y <- sin(2 * pi * x) + rnorm(12, sd = 0.05)

  g1 <- ml_gpr(x, y, restarts = 2L, seed = 0L)
  g2 <- ml_gpr(x, y, restarts = 2L, seed = 0L)
  expect_identical(g1$log_marginal_likelihood, g2$log_marginal_likelihood)
  expect_identical(g1$length_scales, g2$length_scales)

  xm <- matrix(rnorm(90), ncol = 3)
  ym <- 1 + 2 * xm[, 1] - xm[, 2] + rnorm(30, sd = 0.1)
  e1 <- ml_elastic_net(xm, ym, n_lambdas = 15L, cv = TRUE, folds = 5L, seed = 0L)
  e2 <- ml_elastic_net(xm, ym, n_lambdas = 15L, cv = TRUE, folds = 5L, seed = 0L)
  expect_identical(e1$cvm, e2$cvm)
  expect_identical(e1$lambda_min, e2$lambda_min)

  # ml_resolve_seed rejects > INT_MAX, < -INT_MAX, NA, Inf, and non-whole cleanly.
  bad_seeds <- list(1e12, -1e12, as.double(.Machine$integer.max) + 1, NA_real_, Inf, 1.5)
  for (bs in bad_seeds) {
    err <- tryCatch(
      {
        ml_gpr(x, y, seed = bs)
        NULL
      },
      error = conditionMessage
    )
    expect_false(is.null(err))
    expect_false(grepl("missing value where TRUE/FALSE needed", err, fixed = TRUE))
    expect_true(grepl("seed", err, fixed = TRUE))
  }

  # KMeans / GMM still resolve seed <= 0 to a positive integer (clock-seeded behavior).
  expect_true(corehydror:::ml_resolve_seed(0L) > 0L)
  expect_identical(corehydror:::ml_resolve_seed(0L, allow_zero_deterministic = TRUE), 0L)
})

test_that("optim_minimize validates integer_parameters, inner$control, and inner bounds", {
  quad <- function(p) sum((p - 1)^2)
  con <- optim_constraint(function(p) p[1] + p[2], value = 1.5, type = "le")

  # Fractional / non-finite integer_parameters rejected.
  expect_error(
    optim_minimize(quad, lower = c(-2, -2), upper = c(2, 2), method = "de", seed = 1,
                   control = list(integer_parameters = c(0.5))),
    "whole numbers"
  )
  expect_error(
    optim_minimize(quad, lower = c(-2, -2), upper = c(2, 2), method = "de", seed = 1,
                   control = list(integer_parameters = c(NA_real_))),
    "whole numbers"
  )

  # inner$control unknown key and wrong-method key rejected.
  expect_error(
    optim_minimize(quad, initial = c(0, 0), lower = c(-2, -2), upper = c(2, 2),
                   method = "augmented_lagrange", constraints = list(con),
                   inner = list(method = "bfgs", control = list(bogus_key = 1))),
    "unknown inner\\$control"
  )
  expect_error(
    optim_minimize(quad, initial = c(0, 0), lower = c(-2, -2), upper = c(2, 2),
                   method = "augmented_lagrange", constraints = list(con),
                   inner = list(method = "powell", control = list(population_size = 10))),
    "only apply to method"
  )

  # inner -Inf/Inf bounds rejected for non-lbfgsb, allowed for lbfgsb.
  expect_error(
    optim_minimize(quad, initial = c(0, 0), lower = c(-2, -2), upper = c(2, 2),
                   method = "augmented_lagrange", constraints = list(con),
                   inner = list(method = "bfgs", lower = c(-Inf, -Inf), upper = c(Inf, Inf))),
    "finite"
  )
  fit_lbfgsb <- optim_minimize(
    quad, initial = c(0, 0), lower = c(-2, -2), upper = c(2, 2),
    method = "augmented_lagrange", constraints = list(con),
    inner = list(method = "lbfgsb", lower = c(-Inf, -Inf), upper = c(Inf, Inf))
  )
  expect_s3_class(fit_lbfgsb, "corehydro_optim")
  expect_equal(sum(fit_lbfgsb$parameters), 1.5, tolerance = 1e-2)
})

test_that("hypothesis_test unimodality rejects ignored seed and ml_elastic_net parity holds", {
  bimodal <- c(0.1, 0.2, 0.15, 0.18, 0.22, 0.19, 0.21, 0.17, 0.16, 0.23,
               5.1, 5.2, 5.15, 5.18, 5.22, 5.19, 5.21, 5.17, 5.16, 5.23)
  expect_error(
    hypothesis_test(bimodal, method = "unimodality", seed = 42),
    "realizations"
  )
  u <- hypothesis_test(bimodal, method = "unimodality", realizations = 10L, seed = 42)
  expect_true(is.finite(u[["p_value"]]))

  set.seed(11)
  x <- matrix(rnorm(90), ncol = 3)
  y <- 2 + 3 * x[, 1] - 1.5 * x[, 2] + rnorm(30, sd = 0.1)

  # Invalid `s` rejected even when newdata is NULL.
  expect_error(ml_elastic_net(x, y, s = "bogus"), "unknown `s`")
  expect_error(ml_elastic_net(x, y, s = -1L), "`s`")
  expect_error(ml_elastic_net(x, y, lambdas = c(1.0, 0.1), s = 5L), "out of range")

  # Integer 0-based path index `s` works without triggering CV and matches manual prediction.
  fit_idx <- ml_elastic_net(x, y, newdata = x[1:4, ], lambdas = c(1.0, 0.1, 0.01), s = 1L)
  expect_null(fit_idx$lambda_min)
  expected_pred <- fit_idx$intercepts[2] + as.numeric(x[1:4, ] %*% fit_idx$coefficients[2, ])
  expect_equal(fit_idx$prediction, expected_pred, tolerance = 1e-10)

  # cv = FALSE includes alpha, iterations, converged, n, p matching Python.
  fit_plain <- ml_elastic_net(x, y, alpha = 0.5, lambda = 0.05, cv = FALSE)
  expect_equal(fit_plain$alpha, 0.5)
  expect_true(is.integer(fit_plain$iterations) && fit_plain$iterations >= 1L)
  expect_true(is.logical(fit_plain$converged) && isTRUE(fit_plain$converged))
  expect_identical(fit_plain$n, 30L)
  expect_identical(fit_plain$p, 3L)
})

test_that("NA numeric inputs raise clean validation errors rather than TRUE/FALSE crashes", {
  expect_clean_error <- function(expr) {
    err <- tryCatch(
      {
        force(expr)
        NULL
      },
      error = conditionMessage
    )
    expect_false(is.null(err))
    expect_false(grepl("missing value where TRUE/FALSE needed", err, fixed = TRUE))
  }

  f1 <- function(x) x^2 - 2
  f2 <- function(v) c(v[1] - 1, v[2] - 2)
  j2 <- function(v) diag(2)
  fxy <- function(x, y) x + y
  fit_mean <- function(d) mean(d)

  # callback.R guards
  expect_clean_error(root_find(f1, lower = 0, upper = 2, tolerance = NA_real_))
  expect_clean_error(root_find(f1, lower = 0, upper = 2, max_iterations = NA_integer_))
  expect_clean_error(root_find_system(f2, j2, first_guess = c(0, 0), tolerance = NA_real_))
  expect_clean_error(root_find_system(f2, j2, first_guess = c(0, 0), max_iterations = NA_integer_))
  expect_clean_error(quadrature(f1, 0, 1, absolute_tolerance = NA_real_))
  expect_clean_error(quadrature(f1, 0, 1, relative_tolerance = NA_real_))
  expect_clean_error(quadrature(f1, 0, 1, max_function_evaluations = NA_integer_))
  expect_clean_error(quadrature(f1, 0, 1, min_depth = NA_integer_))
  expect_clean_error(quadrature(f1, 0, 1, max_depth = NA_integer_))
  expect_clean_error(quadrature_2d(fxy, 0, 1, 0, 1, absolute_tolerance = NA_real_))
  expect_clean_error(quadrature_2d(fxy, 0, 1, 0, 1, relative_tolerance = NA_real_))
  expect_clean_error(quadrature_2d(fxy, 0, 1, 0, 1, min_depth = NA_integer_))
  expect_clean_error(quadrature_2d(fxy, 0, 1, 0, 1, max_depth = NA_integer_))
  expect_clean_error(quadrature_2d(fxy, 0, 1, 0, 1, max_function_evaluations = NA_integer_))
  expect_clean_error(ode_solve(fxy, 1, 0, end_time = 1, time_steps = NA_integer_))
  expect_clean_error(ode_solve(fxy, 1, 0, dt = 0.1, dt_min = 1e-4, method = "rkf",
                               tolerance = NA_real_))
  expect_clean_error(bootstrap(c(1, 2, 3, 4), fit_mean, replicates = NA_integer_))
  expect_clean_error(bootstrap(c(1, 2, 3, 4), fit_mean, replicates = 10, alpha = NA_real_))
  expect_clean_error(bootstrap(c(1, 2, 3, 4), fit_mean, replicates = 10,
                               inner_replicates = NA_integer_))
  expect_clean_error(bootstrap(c(1, 2, 3, 4), fit_mean, replicates = 10,
                               max_retries = NA_integer_))

  # toolbox.R guards
  expect_clean_error(sobol_sequence(NA_integer_))
  expect_clean_error(sobol_sequence(5, dimension = NA_integer_))
  expect_clean_error(stratify(NA_real_, 1, bins = 4))
  expect_clean_error(stratify(0, 1, bins = NA_integer_))
  expect_clean_error(shortest_path(c(0, 1), c(1, 2), c(1, 1), destinations = 2,
                                   node_count = NA_integer_))
  expect_clean_error(curve_simplify(c(0, 1, 2, 3), c(0, 1, 2, 3), method = "visvalingam",
                                    num_to_keep = NA_integer_))
  expect_clean_error(uncertain_curve_sample(c(1, 2), distribution("Normal", c(0, 1)),
                                            probability = NA_real_))
})

test_that("fit_mle and fit_map default to DifferentialEvolution on Archimedean model_bivariate", {
  # Correlated 40-pair sample generated from a Gumbel copula (theta = 2.5) with Normal marginals.
  uv <- copula_random(copula("Gumbel", theta = 2.5), n = 40, seed = 123)
  x <- dist_quantile(distribution("Normal", c(100, 15)), uv[, 1])
  y <- dist_quantile(distribution("Normal", c(500, 80)), uv[, 2])
  mx <- list(family = "Normal", data = x)
  my <- list(family = "Normal", data = y)

  # Gumbel: default optimizer is DifferentialEvolution and finds true interior optimum (not 1.0).
  m_gumbel <- model_bivariate(mx, my, copula = "Gumbel")
  fg_mle <- fit_mle(m_gumbel)
  fg_mle_de <- fit_mle(m_gumbel, optimizer = "DifferentialEvolution")
  expect_identical(fg_mle$optimizer, "DifferentialEvolution")
  expect_identical(fg_mle$parameters, fg_mle_de$parameters)
  expect_gt(unname(fg_mle$parameters[[1]]), 1.5)
  expect_true(is.finite(fg_mle$log_likelihood) && fg_mle$log_likelihood > 1)

  fg_map <- fit_map(m_gumbel)
  fg_map_de <- fit_map(m_gumbel, optimizer = "DifferentialEvolution")
  expect_identical(fg_map$optimizer, "DifferentialEvolution")
  expect_identical(fg_map$parameters, fg_map_de$parameters)
  expect_gt(unname(fg_map$parameters[[1]]), 1.5)
  expect_true(is.finite(fg_map$data_log_likelihood))

  # Clayton: default optimizer is DifferentialEvolution and finds finite interior optimum (not -Inf).
  m_clayton <- model_bivariate(mx, my, copula = "Clayton")
  fc_mle <- fit_mle(m_clayton)
  fc_mle_de <- fit_mle(m_clayton, optimizer = "DifferentialEvolution")
  expect_identical(fc_mle$optimizer, "DifferentialEvolution")
  expect_identical(fc_mle$parameters, fc_mle_de$parameters)
  expect_gt(unname(fc_mle$parameters[[1]]), 0.5)
  expect_true(is.finite(fc_mle$log_likelihood) && fc_mle$log_likelihood > 1)

  fc_map <- fit_map(m_clayton)
  fc_map_de <- fit_map(m_clayton, optimizer = "DifferentialEvolution")
  expect_identical(fc_map$optimizer, "DifferentialEvolution")
  expect_identical(fc_map$parameters, fc_map_de$parameters)
  expect_gt(unname(fc_map$parameters[[1]]), 0.5)
  expect_true(is.finite(fc_map$data_log_likelihood))

  # Non-Archimedean bivariate (Normal) and univariate still default to NelderMead.
  fn_biv <- fit_mle(model_bivariate(mx, my, copula = "Normal"))
  expect_identical(fn_biv$optimizer, "NelderMead")
  fn_uni <- fit_mle(model_univariate("Normal", x))
  expect_identical(fn_uni$optimizer, "NelderMead")

  # Explicit optimizer override is respected.
  fg_powell <- fit_mle(m_gumbel, optimizer = "Powell")
  expect_identical(fg_powell$optimizer, "Powell")
})
