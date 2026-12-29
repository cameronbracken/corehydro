# The goodness-of-fit surface. Every verb runs one method of the "gof" group through the shared
# toolbox runner; nothing holds C++ state.

kGofMetrics <- c("rmse", "mse", "mae", "mape", "smape", "nse", "log_nse", "kge", "kge_mod",
                 "pbias", "rsr", "pearson", "r_squared", "d", "d_mod", "d_ref", "ve")

#' Goodness-of-fit metrics for a modeled series
#'
#' Mirrors the continuous metrics of the C# `GoodnessOfFit` class of the Numerics library.
#'
#' @param observed,modeled numeric vectors of equal length.
#' @param metrics `"all"` (the default) for every metric as a named vector, or a character vector
#'   of metric names drawn from `rmse`, `mse`, `mae`, `mape`, `smape`, `nse`, `log_nse`, `kge`,
#'   `kge_mod`, `pbias`, `rsr`, `pearson`, `r_squared`, `d`, `d_mod`, `d_ref`, `ve`. `"all"`
#'   evaluates every metric eagerly, including `mape`, which errors if `observed` contains a
#'   zero; ask for just the metrics you want to avoid that.
#' @param k degrees-of-freedom correction subtracted from the sample size in the RMSE
#'   denominator. Default 0.
#' @return a named numeric vector.
#' @examples
#' obs <- c(2, 4, 6, 8, 10)
#' mod <- c(2.2, 3.9, 6.4, 7.5, 10.1)
#' goodness_of_fit(obs, mod)
#' goodness_of_fit(obs, mod, metrics = c("nse", "kge"))
#' @export
goodness_of_fit <- function(observed, modeled, metrics = "all", k = 0) {
  check_pair(observed, modeled, "observed", "modeled")
  if (identical(metrics, "all")) {
    r <- toolbox_run("gof", "metrics", list(observed, modeled), list(k = k))
    return(stats::setNames(r$values, r$names))
  }
  unknown <- setdiff(metrics, kGofMetrics)
  if (length(unknown) > 0L) {
    stop(sprintf("unknown metric(s): %s. Available: %s",
                 paste(unknown, collapse = ", "), paste(kGofMetrics, collapse = ", ")),
         call. = FALSE)
  }
  # Dispatched one metric at a time so a caller asking for e.g. "mse" never pays MAPE's
  # zero-observed-value precondition; only metrics = "all" evaluates the eager combined arm.
  values <- vapply(metrics, function(m) {
    toolbox_run("gof", m, list(observed, modeled), list(k = k))$values[[1]]
  }, numeric(1))
  stats::setNames(values, metrics)
}

#' Classification metrics for two binary label vectors
#'
#' Mirrors the C# `GoodnessOfFit` classification statics (`Accuracy`/`Precision`/`Recall`/
#' `F1Score`/`Specificity`/`BalancedAccuracy`): both `observed` and `modeled` are already-binary
#' label vectors, compared elementwise -- a value equal to its counterpart counts as a match.
#' There is no threshold argument, in R or in C#; threshold your own series into 0/1 labels
#' before calling this.
#'
#' @param observed,modeled numeric vectors of equal length holding binary (0/1) labels.
#' @return a named numeric vector of accuracy, precision, recall, f1, specificity, and
#'   balanced_accuracy.
#' @examples
#' obs <- c(1, 0, 1, 1, 0)
#' mod <- c(1, 0, 0, 1, 0)
#' classification_metrics(obs, mod)
#' @export
classification_metrics <- function(observed, modeled) {
  check_pair(observed, modeled, "observed", "modeled")
  r <- toolbox_run("gof", "classification", list(observed, modeled), list())
  stats::setNames(r$values, r$names)
}

#' Goodness-of-fit test statistic for a fitted distribution
#'
#' @param x numeric vector of observations. Sorted internally unless `data_is_sorted = TRUE`.
#' @param d a `corehydro_dist` object.
#' @param test one of `"ks"` (Kolmogorov-Smirnov D), `"ad"` (Anderson-Darling A squared), or
#'   `"chi_squared"`.
#' @param data_is_sorted logical; set `TRUE` when `x` is already sorted ascending to skip the
#'   internal sort for `"ks"` and `"ad"`. Default `FALSE`.
#' @return a single numeric test statistic.
#' @examples
#' x <- c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9)
#' gof_test(x, distribution("Normal", c(3.4, 1.1)))
#' @export
gof_test <- function(x, d, test = c("ks", "ad", "chi_squared"), data_is_sorted = FALSE) {
  test <- match.arg(test)
  if (!inherits(d, "corehydro_dist")) {
    stop("`d` must be a corehydro_dist object; create one with distribution()", call. = FALSE)
  }
  opts <- list(model = d)
  if (test %in% c("ks", "ad")) {
    opts$data_is_sorted <- isTRUE(data_is_sorted)
  }
  toolbox_run("gof", test, list(x), opts)$values[[1]]
}

#' Column-wise Uniform(0, 1) goodness-of-fit statistics
#'
#' Mirrors the C# `GoodnessOfFit.ColumnKolmogorovSmirnovUniform` and
#' `GoodnessOfFit.ColumnAndersonDarlingUniform`: computes KS (\eqn{D}) or Anderson-Darling
#' (\eqn{A^2}) test statistics against \eqn{\mathrm{Uniform}(0, 1)} for each column of a numeric
#' matrix whose columns are already sorted ascending in `[0, 1]`.
#'
#' @param x numeric matrix or data frame with ascending columns in `[0, 1]`.
#' @param test `"ks"` (default) or `"ad"`.
#' @return a numeric vector of length `ncol(x)`, one test statistic per column (named from
#'   `colnames(x)` when present).
#' @examples
#' u <- cbind(a = c(0.1, 0.3, 0.5, 0.7, 0.9), b = c(0.05, 0.2, 0.4, 0.8, 0.95))
#' column_gof_uniform(u, test = "ks")
#' column_gof_uniform(u, test = "ad")
#' @export
column_gof_uniform <- function(x, test = c("ks", "ad")) {
  test <- match.arg(test)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.numeric(x)) {
    stop("`x` must be a numeric matrix or data frame", call. = FALSE)
  }
  if (!is.matrix(x)) x <- matrix(as.double(x), ncol = 1L)
  storage.mode(x) <- "double"
  method <- if (identical(test, "ks")) "column_ks_uniform" else "column_ad_uniform"
  r <- toolbox_run(
    "gof", method,
    list(as.double(t(x))),
    list(rows = as.integer(nrow(x)), cols = as.integer(ncol(x)))
  )
  out <- r$values
  if (!is.null(colnames(x))) names(out) <- colnames(x)
  out
}

#' Root mean squared error of a fitted distribution
#'
#' @param x numeric vector of observations. Sorted internally, as the C# methods require.
#' @param d a `corehydro_dist` object.
#' @param plotting_positions optional numeric vector of exceedance probabilities. `NULL` (the
#'   default) uses Weibull positions, matching the C# overload.
#' @return a single numeric RMSE.
#' @examples
#' x <- c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9)
#' gof_rmse(x, distribution("Normal", c(3.4, 1.1)))
#' @export
gof_rmse <- function(x, d, plotting_positions = NULL) {
  if (!inherits(d, "corehydro_dist")) {
    stop("`d` must be a corehydro_dist object; create one with distribution()", call. = FALSE)
  }
  data <- if (is.null(plotting_positions)) list(x) else list(x, plotting_positions)
  toolbox_run("gof", "rmse_dist", data, list(model = d))$values[[1]]
}

#' Information criteria
#'
#' @param n sample size.
#' @param k number of estimated parameters.
#' @param log_likelihood the maximized log-likelihood.
#' @return a single numeric criterion value.
#' @examples
#' aic(k = 2, log_likelihood = -121.01131220612)
#' aicc(n = 30, k = 2, log_likelihood = -121.01131220612)
#' bic(n = 30, k = 2, log_likelihood = -121.01131220612)
#' @export
aic <- function(k, log_likelihood) {
  toolbox_run("gof", "aic", list(), list(k = k, log_likelihood = log_likelihood))$values[[1]]
}

#' @rdname aic
#' @export
aicc <- function(n, k, log_likelihood) {
  toolbox_run("gof", "aicc", list(),
              list(n = n, k = k, log_likelihood = log_likelihood))$values[[1]]
}

#' @rdname aic
#' @export
bic <- function(n, k, log_likelihood) {
  toolbox_run("gof", "bic", list(),
              list(n = n, k = k, log_likelihood = log_likelihood))$values[[1]]
}

#' Model weights from a vector of criteria
#'
#' @param aic numeric vector of AIC values, one per candidate model.
#' @param rmse numeric vector of RMSE values, one per candidate model.
#' @return a numeric vector of weights summing to one.
#' @examples
#' aic_weights(c(246.0, 248.8, 251.2))
#' rmse_weights(c(1.2, 1.5, 2.0))
#' @export
aic_weights <- function(aic) {
  toolbox_run("gof", "aic_weights", list(aic))$values
}

#' @rdname aic_weights
#' @export
rmse_weights <- function(rmse) {
  toolbox_run("gof", "rmse_weights", list(rmse))$values
}
