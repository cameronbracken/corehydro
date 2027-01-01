# The Numerics toolbox surface. Every verb serializes its options to the toolbox_runner.hpp
# grammar and runs one method through ch_toolbox_run_; bulk data goes across as numeric vectors,
# not JSON. Nothing holds C++ state.

# Internal: one call into the shared runner. `data` is a list of numeric vectors, `options` a
# named list serialized with the same emitter every other spec uses.
toolbox_run <- function(group, method, data = list(), options = list()) {
  opts <- if (length(options) == 0L) "{}" else to_spec_json(options)
  ch_toolbox_run_(group, method, lapply(data, as.double), opts)
}

# Internal: reject the two mistakes every paired-series verb can make, naming the argument.
check_pair <- function(x, y, x_name = "x", y_name = "y") {
  if (!is.numeric(x) || !is.numeric(y)) {
    stop(sprintf("`%s` and `%s` must be numeric vectors", x_name, y_name), call. = FALSE)
  }
  if (length(x) != length(y)) {
    stop(sprintf("`%s` and `%s` must have the same length; got %d and %d",
                 x_name, y_name, length(x), length(y)), call. = FALSE)
  }
  if (length(x) < 2L) {
    stop(sprintf("`%s` and `%s` must have at least two elements", x_name, y_name), call. = FALSE)
  }
  invisible(NULL)
}

#' Correlation between two samples, or a correlation matrix
#'
#' Mirrors the C# `Correlation` class of the Numerics library: the paired-vector forms
#' (`Correlation.Pearson`/`Spearman`/`KendallsTau`, both `IList<double>` overloads) and the
#' Pearson/Spearman column-pairwise matrix overloads (`Pearson(double[,])`/`Spearman(double[,])`).
#'
#' @param x a numeric vector (paired-vector form, `y` required), or a numeric matrix or data
#'   frame (matrix form, `y` omitted) with one column per variable.
#' @param y a numeric vector of the same length as `x`, or `NULL` (the default) to compute the
#'   correlation matrix of `x`'s columns instead.
#' @param method one of `"pearson"` (the default), `"spearman"`, or `"kendall"`. `"kendall"` is
#'   rejected when `y` is `NULL`: upstream has no `KendallsTau(double[,])` overload, so there is
#'   no Kendall matrix form to compute.
#' @return with `y` given, a single numeric correlation coefficient; with `y` `NULL`, a numeric
#'   `ncol(x)`-by-`ncol(x)` matrix, dimnamed from `x`'s columns when `x` has column names.
#' @examples
#' x <- c(14, 8, 32, 7, 3, 15)
#' y <- c(10, 5, 7, 4, 3, 8)
#' correlation(x, y)
#' correlation(x, y, method = "kendall")
#' correlation(cbind(x, y))
#' @export
correlation <- function(x, y = NULL, method = c("pearson", "spearman", "kendall")) {
  method <- match.arg(method)
  if (is.null(y)) {
    if (method == "kendall") {
      stop("`method = \"kendall\"` has no matrix form; upstream Correlation has no ",
           "KendallsTau(double[,]) overload", call. = FALSE)
    }
    x <- as.matrix(x)
    if (!is.numeric(x)) {
      stop("`x` must be a numeric matrix or data frame when `y` is NULL", call. = FALSE)
    }
    # C4 (P4 whole-branch review): as.matrix() on a plain vector silently produces an n x 1
    # matrix rather than erroring, so `correlation(x)` on a bare vector used to return a 1x1
    # matrix of 1 (a vector's trivial self-correlation) instead of raising the way corehydropy
    # does for the same 1D input.
    if (ncol(x) < 2L) {
      stop("`x` must be a 2D array (observations in rows, variables in columns)", call. = FALSE)
    }
    p <- ncol(x)
    data <- lapply(seq_len(p), function(j) x[, j])
    r <- toolbox_run("correlation", paste0(method, "_matrix"), data)
    m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
    dimnames(m) <- list(colnames(x), colnames(x))
    return(m)
  }
  check_pair(x, y)
  toolbox_run("correlation", method, list(x, y))$values[[1]]
}

# The "statistics" and "spectra" toolbox groups (Task 3). "statistics" is descriptive/streaming
# summary statistics (mirroring C# Statistics/RunningStatistics/RunningCovarianceMatrix);
# "spectra" is the FFT and autocorrelation surface (mirroring C# Fourier and the newly-ported
# Autocorrelation).

#' Summary statistics for a sample
#'
#' A one-shot description of `x`: count, extremes, mean, variance, and the standard shape
#' statistics, computed via the C# `RunningStatistics` class (Welford's algorithm) with no prior
#' state. For a chunked, resumable version see [running_statistics()].
#'
#' @param x numeric vector.
#' @return a named numeric vector with entries `n`, `minimum`, `maximum`, `mean`, `variance`,
#'   `sd`, `cv`, `skewness`, `kurtosis`, and the four raw moments `m1` to `m4`.
#' @examples
#' summary_statistics(c(2, 4, 4, 4, 5, 5, 7, 9))
#' @export
summary_statistics <- function(x) {
  r <- toolbox_run("statistics", "summary", list(x))
  stats::setNames(r$values, r$names)
}

#' Product moments of a sample
#'
#' Mirrors the C# `Statistics.ProductMoments`: the mean, sample standard deviation, and the
#' bias-corrected skewness and excess kurtosis. Requires at least 4 observations (returns `NaN`
#' otherwise, matching the C# behavior).
#'
#' @param x numeric vector.
#' @return a named numeric vector with entries `mean`, `sd`, `skewness`, `kurtosis`.
#' @examples
#' product_moments(c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9))
#' @export
product_moments <- function(x) {
  r <- toolbox_run("statistics", "product_moments", list(x))
  stats::setNames(r$values, r$names)
}

#' L-moments of a sample
#'
#' Mirrors the C# `Statistics.LinearMoments`. Requires at least 4 observations for the default
#' 4-moment form (returns `NaN` otherwise, matching the C# behavior); pass `nmom` to request an
#' arbitrary number of L-moments (`l1`, `l2`, and L-moment ratios `t3`, `t4`, `t5`, ...).
#'
#' @param x numeric vector.
#' @param nmom optional positive integer number of L-moments to compute. `NULL` (the default)
#'   computes the first four (`l1`, `l2`, `t3`, `t4`).
#' @return a named numeric vector with entries `l1` (L-mean), `l2` (L-scale), and L-moment
#'   ratios `t3`, `t4`, ... up to `nmom`.
#' @examples
#' l_moments(c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9))
#' l_moments(c(2.1, 3.4, 1.8, 4.9, 3.3, 2.7, 5.1, 3.9), nmom = 5L)
#' @export
l_moments <- function(x, nmom = NULL) {
  opts <- if (is.null(nmom)) list() else list(nmom = as.integer(nmom))
  r <- toolbox_run("statistics", "l_moments", list(x), opts)
  stats::setNames(r$values, r$names)
}

#' Ranks of a sample
#'
#' Mirrors the C# `Statistics.RanksInPlace(double[])`: tied values (exact equality) receive the
#' average rank of their run.
#'
#' @param x numeric vector.
#' @return a numeric vector of ranks, same length and order as `x`.
#' @examples
#' ranks(c(3, 1, 2, 1))
#' @export
ranks <- function(x) {
  toolbox_run("statistics", "ranks", list(x))$values
}

#' Percentiles of a sample
#'
#' Mirrors the C# `Statistics.Percentile`: zero-based linear interpolation (R `quantile()`
#' Type 7) by default, or linear interpolation between order statistics placed at named
#' plotting positions (optionally weighted) when `plotting_position` is supplied.
#'
#' @param x numeric vector.
#' @param probs numeric vector of probabilities in `[0, 1]`.
#' @param sorted set `TRUE` when `x` is already sorted ascending, to skip re-sorting it.
#' @param plotting_position optional plotting-position formula name (`"weibull"`, `"median"`,
#'   `"blom"`, `"cunnane"`, `"gringorten"`, `"hazen"`, or `"kaplan_meier"`). `NULL` (default)
#'   uses Type 7 percentiles.
#' @param weights optional non-negative observation weights (same length as `x`). Requires
#'   `plotting_position` to be specified.
#' @return a numeric vector, one percentile per entry of `probs`.
#' @examples
#' percentile(c(1, 2, 3, 4, 5), probs = c(0.25, 0.5, 0.75))
#' percentile(c(1, 2, 3, 4, 5), probs = c(0.25, 0.5, 0.75), plotting_position = "weibull")
#' @export
percentile <- function(x, probs, sorted = FALSE, plotting_position = NULL, weights = NULL) {
  if (!is.numeric(probs)) {
    stop("`probs` must be numeric", call. = FALSE)
  }
  if (!is.null(weights) && !is.numeric(weights)) {
    stop("`weights` must be numeric", call. = FALSE)
  }
  if (!is.null(plotting_position)) {
    data <- if (is.null(weights)) list(x, probs) else list(x, probs, weights)
    opts <- list(
      sorted = isTRUE(sorted),
      plotting_position = as.character(plotting_position)[1]
    )
    return(toolbox_run("statistics", "plotting_position_percentile", data, opts)$values)
  }
  data <- if (is.null(weights)) list(x, probs) else list(x, probs, weights)
  toolbox_run("statistics", "percentile", data, list(sorted = isTRUE(sorted)))$values
}

#' Weighted descriptive statistics
#'
#' Mirrors the C# `Statistics` weighted overloads: weighted arithmetic mean, variance,
#' standard deviation, skewness, and excess kurtosis.
#'
#' @param x numeric vector of observations.
#' @param weights numeric vector of non-negative weights (same length as `x`).
#' @param weight_type `"frequency"` (default) or `"reliability"` (Kish effective sample size).
#' @return a single numeric value.
#' @name weighted_statistics
#' @examples
#' weighted_mean(c(1, 2, 3, 4, 5), c(1, 2, 3, 2, 1))
#' weighted_sd(c(1, 2, 3, 4, 5), c(1, 2, 3, 2, 1), weight_type = "reliability")
NULL

#' @rdname weighted_statistics
#' @export
weighted_mean <- function(x, weights) {
  toolbox_run("statistics", "weighted_mean", list(as.double(x), as.double(weights)))$values[[1]]
}

#' @rdname weighted_statistics
#' @export
weighted_variance <- function(x, weights, weight_type = c("frequency", "reliability")) {
  weight_type <- match.arg(weight_type)
  toolbox_run("statistics", "weighted_variance", list(as.double(x), as.double(weights)),
              list(weight_type = weight_type))$values[[1]]
}

#' @rdname weighted_statistics
#' @export
weighted_sd <- function(x, weights, weight_type = c("frequency", "reliability")) {
  weight_type <- match.arg(weight_type)
  toolbox_run("statistics", "weighted_sd", list(as.double(x), as.double(weights)),
              list(weight_type = weight_type))$values[[1]]
}

#' @rdname weighted_statistics
#' @export
weighted_skewness <- function(x, weights, weight_type = c("frequency", "reliability")) {
  weight_type <- match.arg(weight_type)
  toolbox_run("statistics", "weighted_skewness", list(as.double(x), as.double(weights)),
              list(weight_type = weight_type))$values[[1]]
}

#' @rdname weighted_statistics
#' @export
weighted_kurtosis <- function(x, weights, weight_type = c("frequency", "reliability")) {
  weight_type <- match.arg(weight_type)
  toolbox_run("statistics", "weighted_kurtosis", list(as.double(x), as.double(weights)),
              list(weight_type = weight_type))$values[[1]]
}

#' Wilson score confidence interval for a binomial proportion
#'
#' Mirrors the C# `Statistics.WilsonScoreInterval`.
#'
#' @param successes number of observed successes (between `0` and `trials`).
#' @param trials total number of trials (positive).
#' @param confidence_level confidence level in `(0, 1)`. Default `0.95`.
#' @return a named numeric vector `c(lower = ..., upper = ...)`.
#' @examples
#' wilson_score_interval(25, 100)
#' @export
wilson_score_interval <- function(successes, trials, confidence_level = 0.95) {
  opts <- list(
    successes = as.double(successes),
    trials = as.double(trials),
    confidence_level = as.double(confidence_level)
  )
  r <- toolbox_run("statistics", "wilson_score_interval", list(), opts)
  stats::setNames(r$values, r$names)
}

#' Kish effective sample size from importance or observation weights
#'
#' Mirrors the C# `Statistics.EffectiveSampleSize`: computes
#' \eqn{(\sum w_i)^2 / \sum w_i^2} for non-negative weights.
#'
#' @param weights numeric vector of non-negative weights.
#' @return a single numeric effective sample size.
#' @examples
#' effective_sample_size(c(1, 1, 1, 1))
#' effective_sample_size(c(0.7, 0.2, 0.1))
#' @export
effective_sample_size <- function(weights) {
  if (!is.numeric(weights)) {
    stop("`weights` must be numeric", call. = FALSE)
  }
  toolbox_run("statistics", "effective_sample_size", list(as.double(weights)))$values[[1]]
}

#' Weighted empirical plotting positions
#'
#' Mirrors the C# `PlottingPositions.Function(double[] weights, ...)` overloads: computes
#' non-exceedance probabilities for a sample with non-negative weights in sorted order, using
#' either a named plotting-position formula or an explicit `alpha`.
#'
#' @param weights numeric vector of non-negative weights, ordered to match the sorted sample.
#' @param method optional plotting-position formula name (`"weibull"`, `"median"`, `"blom"`,
#'   `"cunnane"`, `"gringorten"`, `"hazen"`, or `"kaplan_meier"`). Mutually exclusive with
#'   `alpha`. When both are `NULL`, defaults to `"weibull"`.
#' @param alpha optional explicit plotting-position parameter. Mutually exclusive with `method`.
#' @return a numeric vector of plotting positions the same length as `weights`.
#' @seealso [plotting_positions()].
#' @examples
#' weighted_plotting_positions(c(1, 2, 3, 2, 1))
#' weighted_plotting_positions(c(1, 2, 3, 2, 1), method = "hazen")
#' @export
weighted_plotting_positions <- function(weights, method = NULL, alpha = NULL) {
  if (!is.numeric(weights)) {
    stop("`weights` must be numeric", call. = FALSE)
  }
  if (!is.null(method) && !is.null(alpha)) {
    stop("specify either `method` or `alpha`, not both", call. = FALSE)
  }
  opts <- list()
  if (!is.null(method)) opts$plotting_position <- as.character(method)[1]
  if (!is.null(alpha)) opts$alpha <- as.double(alpha)
  toolbox_run("statistics", "weighted_plotting_positions", list(as.double(weights)), opts)$values
}

#' Column-wise finite matrix statistics
#'
#' Mirrors the C# `Statistics.ColumnMeans`, `ColumnVariances`, `ColumnStandardDeviations`,
#' `ColumnPercentiles`, and `ColumnLinearMoments`: computes summary statistics independently
#' down each column of a numeric matrix, excluding non-finite entries (`NA`, `NaN`, `Inf`,
#' `-Inf`).
#'
#' @param x numeric matrix or data frame.
#' @param stat which statistic to compute per column: `"mean"` (default), `"variance"`, `"sd"`,
#'   `"percentile"`, or `"l_moments"`.
#' @param p numeric vector of probabilities in `[0, 1]`, required when `stat = "percentile"`.
#' @param plotting_position optional plotting-position formula name when `stat = "percentile"`.
#'   `NULL` (default) uses Type 7 percentiles.
#' @param nmom integer number of L-moments when `stat = "l_moments"`. Default `4L`.
#' @param include_excluded logical; when `TRUE`, returns `list(values = ..., excluded = ...)`
#'   including the integer count of non-finite entries excluded from each column. Default
#'   `FALSE`.
#' @return when `include_excluded = FALSE`, a numeric vector of length `ncol(x)` (for `"mean"`,
#'   `"variance"`, `"sd"`) or a matrix with `ncol(x)` columns (for `"percentile"`,
#'   `"l_moments"`). When `include_excluded = TRUE`, a list with `values` and `excluded`.
#' @examples
#' m <- matrix(c(1, 2, 3, 4, 10, NA, 30, 40), ncol = 2)
#' column_statistics(m, stat = "mean", include_excluded = TRUE)
#' column_statistics(m, stat = "percentile", p = c(0.25, 0.5, 0.75))
#' @export
column_statistics <- function(x, stat = c("mean", "variance", "sd", "percentile", "l_moments"),
                              p = NULL, plotting_position = NULL, nmom = 4L,
                              include_excluded = FALSE) {
  stat <- match.arg(stat)
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.numeric(x)) {
    stop("`x` must be a numeric matrix or data frame", call. = FALSE)
  }
  if (!is.matrix(x)) x <- matrix(as.double(x), ncol = 1L)
  storage.mode(x) <- "double"
  rows <- nrow(x)
  cols <- ncol(x)
  cn <- colnames(x)

  if (stat != "percentile" && !is.null(plotting_position)) {
    stop("`plotting_position` only applies when `stat = \"percentile\"`", call. = FALSE)
  }

  opts <- list(rows = rows, cols = cols, include_excluded = isTRUE(include_excluded))
  data <- list(as.double(t(x)))
  method <- switch(stat,
    mean = "column_means",
    variance = "column_variances",
    sd = "column_standard_deviations",
    percentile = {
      if (is.null(p) || !is.numeric(p)) {
        stop("`p` must be a numeric vector when `stat = \"percentile\"`", call. = FALSE)
      }
      data[[2L]] <- as.double(p)
      if (!is.null(plotting_position)) {
        opts$plotting_position <- as.character(plotting_position)[1]
      }
      "column_percentiles"
    },
    l_moments = {
      opts$nmom <- as.integer(nmom)
      "column_linear_moments"
    }
  )

  r <- toolbox_run("statistics", method, data, opts)
  scalar_stat <- stat %in% c("mean", "variance", "sd")
  if (!isTRUE(include_excluded)) {
    if (scalar_stat) {
      out <- r$values
      if (!is.null(cn)) names(out) <- cn
      return(out)
    }
    out <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
    if (!is.null(cn)) colnames(out) <- cn
    return(out)
  }

  m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
  if (scalar_stat) {
    vals <- m[1, ]
    excl <- as.integer(m[2, ])
    if (!is.null(cn)) {
      names(vals) <- cn
      names(excl) <- cn
    }
    return(list(values = vals, excluded = excl))
  }
  n_out <- nrow(m) - 1L
  vals <- m[seq_len(n_out), , drop = FALSE]
  excl <- as.integer(m[nrow(m), ])
  if (!is.null(cn)) {
    colnames(vals) <- cn
    names(excl) <- cn
  }
  list(values = vals, excluded = excl)
}

#' Given data global sensitivity estimates
#'
#' Deterministic estimators over paired input and output samples. Input bins use rank order with
#' original sample order breaking ties.
#'
#' @param x,y aligned numeric input and output samples.
#' @param bins number of equal frequency input bins.
#' @param x_bins,y_bins numbers of input bins and output classes for Borgonovo delta.
#' @return `first_order_sobol()`, `pawn_median()`, and `borgonovo_delta()` return one number.
#'   `pawn()` returns one Kolmogorov-Smirnov statistic per input bin.
#' @export
first_order_sobol <- function(x, y, bins = 20L) {
  toolbox_run("statistics", "first_order_sobol", list(x, y), list(bins = as.integer(bins)))$values[[1]]
}

#' @rdname first_order_sobol
#' @export
pawn <- function(x, y, bins = 20L) {
  toolbox_run("statistics", "pawn", list(x, y), list(bins = as.integer(bins)))$values
}

#' @rdname first_order_sobol
#' @export
pawn_median <- function(x, y, bins = 20L) {
  toolbox_run("statistics", "pawn_median", list(x, y), list(bins = as.integer(bins)))$values[[1]]
}

#' @rdname first_order_sobol
#' @export
borgonovo_delta <- function(x, y, x_bins = 20L, y_bins = 20L) {
  opts <- list(x_bins = as.integer(x_bins), y_bins = as.integer(y_bins))
  toolbox_run("statistics", "borgonovo_delta", list(x, y), opts)$values[[1]]
}

#' Streaming summary statistics
#'
#' Accumulates count, extremes, and the first four moments over one or more chunks of data,
#' mirroring the C# `RunningStatistics` class. The accumulator state travels in the return value,
#' so a chunked run holds no C++ state and the result serializes with `save()`.
#'
#' @param x numeric vector, the next chunk of data.
#' @param state a `corehydro_running` object from a previous call, or `NULL` (the default) to
#'   start a fresh accumulator.
#' @return a `corehydro_running` list with `n`, `minimum`, `maximum`, `mean`, `variance`, `sd`,
#'   `cv`, `skewness`, `kurtosis`, and the four raw moments `m1` to `m4`.
#' @examples
#' s <- running_statistics(c(1, 2, 3))
#' s <- running_statistics(c(4, 5, 6), state = s)
#' s$n
#' s$mean
#' @export
running_statistics <- function(x, state = NULL) {
  if (!is.null(state) && !inherits(state, "corehydro_running")) {
    stop("`state` must be a corehydro_running object from a previous call", call. = FALSE)
  }
  use_state <- !is.null(state) && is.numeric(state$n) && length(state$n) == 1L &&
    is.finite(state$n) && state$n > 0
  opts <- if (!use_state) {
    list()
  } else {
    list(state = list(n = state$n, m1 = state$m1, m2 = state$m2, m3 = state$m3, m4 = state$m4,
                      minimum = state$minimum, maximum = state$maximum))
  }
  r <- toolbox_run("statistics", if (!use_state) "summary" else "running", list(x), opts)
  structure(as.list(stats::setNames(r$values, r$names)), class = "corehydro_running")
}

#' @export
print.corehydro_running <- function(x, ...) {
  cat(sprintf("<corehydro_running> n = %d, mean = %.6g, sd = %.6g\n", x$n, x$mean, x$sd))
  invisible(x)
}

#' Streaming covariance and correlation matrix
#'
#' Accumulates a running mean vector and covariance matrix over one or more chunks of
#' multivariate data, mirroring the C# `RunningCovarianceMatrix` class. The accumulator state
#' travels in the return value, so a chunked run holds no C++ state.
#'
#' @param x a numeric matrix (or an object coercible to one via [as.matrix()]), observations in
#'   rows and variables in columns.
#' @param state a `corehydro_running_covariance` object from a previous call, or `NULL` (the
#'   default) to start a fresh accumulator.
#' @return a `corehydro_running_covariance` list with `n`, `mean` (length-`ncol(x)`), and the
#'   `covariance`, `sample_covariance`, `sample_correlation`, `population_covariance`, and
#'   `population_correlation` matrices (each `ncol(x)` by `ncol(x)`). `covariance` is unadjusted
#'   by sample size; `sample_*`/`population_*` are the N-1- and N-normalized variants. The C#
#'   accumulator seeds `covariance` at the identity matrix before the first push (a stability
#'   prior for its other consumer, adaptive MCMC), so every derived matrix carries a small
#'   diagonal-only bias that only fades as `n` grows -- do not expect an exact match to
#'   `stats::cov()`/`stats::cor()` on the same data at small `n`.
#' @examples
#' x <- matrix(c(1, 2, 3, 4, 5, 2, 4, 5, 4, 5), ncol = 2)
#' running_covariance(x)
#' @export
running_covariance <- function(x, state = NULL) {
  if (!is.null(state) && !inherits(state, "corehydro_running_covariance")) {
    stop("`state` must be a corehydro_running_covariance object from a previous call", call. = FALSE)
  }
  x <- as.matrix(x)
  if (!is.numeric(x)) {
    stop("`x` must be a numeric matrix", call. = FALSE)
  }
  size <- ncol(x)
  data <- lapply(seq_len(size), function(j) x[, j])
  use_state <- !is.null(state) && is.numeric(state$n) && length(state$n) == 1L &&
    is.finite(state$n) && state$n > 0
  opts <- if (!use_state) {
    list()
  } else {
    # spec_array() forces an array even at size == 1 (a one-variable accumulator): a bare
    # length-1 numeric vector would otherwise serialize as a JSON scalar (to_spec_json's
    # length-1 rule), which toolbox_runner.hpp's as_double_vector() rejects.
    list(state = list(n = state$n, mean = spec_array(as.double(state$mean)),
                      covariance = spec_array(as.double(t(state$covariance)))))
  }
  r <- toolbox_run("statistics", "running_covariance", data, opts)
  block <- size * size
  unflatten <- function(v) matrix(v, nrow = size, ncol = size, byrow = TRUE)
  structure(list(
    n = r$values[[1]],
    mean = r$values[2:(1 + size)],
    covariance = unflatten(r$values[(2 + size):(1 + size + block)]),
    sample_covariance = unflatten(r$values[(2 + size + block):(1 + size + 2 * block)]),
    sample_correlation = unflatten(r$values[(2 + size + 2 * block):(1 + size + 3 * block)]),
    population_covariance = unflatten(r$values[(2 + size + 3 * block):(1 + size + 4 * block)]),
    population_correlation = unflatten(r$values[(2 + size + 4 * block):(1 + size + 5 * block)])
  ), class = "corehydro_running_covariance")
}

#' @export
print.corehydro_running_covariance <- function(x, ...) {
  cat(sprintf("<corehydro_running_covariance> n = %d, %d variable(s)\n", x$n, length(x$mean)))
  invisible(x)
}

#' Autocorrelation, autocovariance, or partial autocorrelation function
#'
#' Mirrors the C# `Autocorrelation` class. Computes the requested function out to `max_lag`
#' (default `floor(min(10*log10(N), N-1))`, matching the C# default) and attaches the asymptotic
#' confidence band for ACF/PACF rho values at `confidence_level`.
#'
#' @param x numeric vector, at least two elements.
#' @param max_lag maximum lag. `NULL` (the default) uses the C# default rule.
#' @param type one of `"correlation"` (the default), `"covariance"`, or `"partial"`.
#' @param confidence_level confidence level for the band. Default 0.95.
#' @param centered logical; subtract the sample mean before computing autocovariances/
#'   autocorrelations (`TRUE`, the default) or compute uncentered second-moment products
#'   (`FALSE`).
#' @return a `corehydro_autocorrelation` list with `lag`, `value`, `type`, and the two-element
#'   `ci` (`lower`, `upper`).
#' @examples
#' x <- c(5, 6, 4, 7, 3, 8, 2, 9, 1, 10, 5, 6, 4, 7, 3, 8, 2, 9, 1, 10)
#' autocorrelation(x, max_lag = 5)
#' @export
autocorrelation <- function(x, max_lag = NULL,
                            type = c("correlation", "covariance", "partial"),
                            confidence_level = 0.95, centered = TRUE) {
  type <- match.arg(type)
  # A time series is accepted for convenience and reduced to its values. That is exactly what the
  # library's own TimeSeries overloads compute: they differ only in using a missing-value-skipping
  # mean, which is not observable because the lag-0 autocovariance sums over every observation
  # (see autocorrelation.hpp's header for the measurement).
  if (inherits(x, "corehydro_ts")) x <- x$values
  if (!is.numeric(x) || length(x) < 2L) {
    stop("`x` must be a numeric vector with at least two elements", call. = FALSE)
  }
  opts <- list(type = type, centered = isTRUE(centered))
  if (!is.null(max_lag)) opts$lag_max <- as.integer(max_lag)
  r <- toolbox_run("spectra", "autocorrelation", list(x), opts)
  n <- r$dims[[1]]
  ci <- toolbox_run("spectra", "autocorrelation_ci", list(),
                    list(sample_size = length(x), confidence_level = confidence_level))
  structure(list(lag = r$values[seq(1L, 2L * n, by = 2L)],
                value = r$values[seq(2L, 2L * n, by = 2L)],
                type = type, ci = stats::setNames(ci$values, ci$names)),
            class = "corehydro_autocorrelation")
}

#' @export
print.corehydro_autocorrelation <- function(x, ...) {
  cat(sprintf("<corehydro_autocorrelation> type = %s, %d lag(s)\n", x$type, length(x$lag)))
  invisible(x)
}

#' Cross-correlation of two series
#'
#' Mirrors the C# `Fourier.Correlation`: an FFT-based correlation, NOT a normalized correlation
#' coefficient (see [correlation()] for that). Both series must have the same power-of-two
#' length.
#'
#' @param x,y numeric vectors of equal, power-of-two length.
#' @return a numeric vector in wraparound order: increasing positive lags in `[1]` up to
#'   `[n/2]`, increasing negative lags in `[n]` down to `[n/2 + 1]`.
#' @examples
#' cross_correlation(c(1, 2, 3, 4), c(4, 3, 2, 1))
#' @export
cross_correlation <- function(x, y) {
  check_pair(x, y)
  toolbox_run("spectra", "cross_correlation", list(x, y))$values
}

#' Discrete Fourier transform
#'
#' Mirrors the C# `Fourier.FFT`: an in-place complex FFT on data packed as
#' `[re0, im0, re1, im1, ...]`; `length(x) / 2` must be a power of two.
#'
#' @param x numeric vector, complex data packed as `[re0, im0, re1, im1, ...]`.
#' @param inverse if `TRUE`, computes `n` times the inverse transform (matching the C# doc
#'   comment -- divide by `n` for the true inverse).
#' @return the transformed vector, same length as `x`.
#' @examples
#' dft(c(1, 0, 2, 0, 3, 0, 4, 0))
#' @export
dft <- function(x, inverse = FALSE) {
  toolbox_run("spectra", "dft", list(x), list(inverse = isTRUE(inverse)))$values
}

#' Discrete Fourier transform of real-valued data
#'
#' Mirrors the C# `Fourier.RealFFT`: transforms `length(x)` real values in place (`length(x)`
#' must be a power of two) into the positive-frequency half of the complex transform.
#'
#' @param x numeric vector, real-valued, power-of-two length.
#' @param inverse if `TRUE`, computes the inverse transform of a complex array that is the
#'   transform of real data (matching the C# doc comment -- multiply by `2/length(x)` for the
#'   true inverse).
#' @return the transformed vector, same length as `x`.
#' @examples
#' dft_real(c(1, 2, 3, 4))
#' @export
dft_real <- function(x, inverse = FALSE) {
  toolbox_run("spectra", "dft_real", list(x), list(inverse = isTRUE(inverse)))$values
}

#' Bluestein arbitrary-length complex FFT
#'
#' Mirrors the C# `Fourier.BluesteinFFT`: computes the complex discrete Fourier transform of any
#' positive length `n` (packed as `[re0, im0, re1, im1, ...]`, length `2 * n`), not restricted
#' to powers of two.
#'
#' @param x numeric vector of even length holding interleaved complex values
#'   `[re0, im0, re1, im1, ...]`.
#' @param inverse if `TRUE`, computes `n` times the inverse transform (divide by `n` for the
#'   true inverse, matching [dft()]).
#' @return the transformed numeric vector, same length as `x`.
#' @examples
#' bluestein_fft(c(1, 0, 2, 0, 3, 0))
#' @export
bluestein_fft <- function(x, inverse = FALSE) {
  if (!is.numeric(x)) {
    stop("`x` must be numeric", call. = FALSE)
  }
  toolbox_run("spectra", "bluestein_fft", list(as.double(x)), list(inverse = isTRUE(inverse)))$values
}

#' Full linear convolution via FFT
#'
#' Mirrors the C# `Fourier.Convolve`: computes the full linear convolution of two non-empty real
#' vectors `x` and `y`, returning a vector of length `length(x) + length(y) - 1`.
#'
#' @param x,y non-empty numeric vectors (need not have equal length).
#' @return a numeric vector of length `length(x) + length(y) - 1`.
#' @examples
#' convolve_fft(c(1, 2, 3), c(0, 1, 0.5))
#' @export
convolve_fft <- function(x, y) {
  if (!is.numeric(x) || !is.numeric(y)) {
    stop("`x` and `y` must be numeric vectors", call. = FALSE)
  }
  toolbox_run("spectra", "convolve", list(as.double(x), as.double(y)))$values
}

# The "histogram" and "interpolation" toolbox groups (Task 4). "histogram" mirrors the C#
# Histogram class (Rice-rule or explicit bin count, both deriving their range from the data --
# there is no lower/upper-bound constructor overload to expose); "interpolation" mirrors Linear
# and Bilinear, including their independent x/y transforms and Linear's separate extrapolate path.

#' Bin a sample into a histogram
#'
#' Mirrors the C# `Histogram` class of the Numerics library. With `bins = NULL` the bin count
#' follows the Rice rule, `ceiling(2 * n^(1/3)) + 1`, exactly as the C# data constructor does.
#'
#' @param x numeric vector of observations, at least one element.
#' @param bins optional positive number of bins. `NULL` (the default) uses the Rice rule.
#' @return a data frame with columns `lower`, `upper`, `midpoint`, and `frequency`, carrying the
#'   histogram's `mean`, `median`, `mode`, `sd`, and `bin_width` as attributes.
#' @examples
#' h <- histogram(c(1, 2, 2.5, 3, 3.5, 4, 5, 7, 8, 9))
#' h
#' attr(h, "mode")
#' @export
histogram <- function(x, bins = NULL) {
  if (!is.numeric(x) || length(x) == 0L) {
    stop("`x` must be a non-empty numeric vector", call. = FALSE)
  }
  opts <- if (is.null(bins)) list() else list(bins = as.integer(bins))
  b <- toolbox_run("histogram", "bins", list(x), opts)
  out <- as.data.frame(matrix(b$values, ncol = 4L, byrow = TRUE))
  names(out) <- b$names
  s <- toolbox_run("histogram", "statistics", list(x), opts)
  for (i in seq_along(s$names)) attr(out, s$names[[i]]) <- s$values[[i]]
  out
}

#' Interpolate a paired series
#'
#' Mirrors the C# `Linear`, `CubicSpline`, and `Polynomial` interpolaters of the Numerics
#' library. `x_transform`, `y_transform`, and `extrapolate` are Linear-only in C# (neither
#' `CubicSpline` nor `Polynomial` has a transform surface or an `Extrapolate()` method), so
#' they must be left at their defaults for `method = "cubic_spline"` or `"polynomial"`.
#'
#' @param x,y numeric vectors of equal length defining the knots.
#' @param xout numeric vector of positions to interpolate at.
#' @param method `"linear"` (the default), `"cubic_spline"`, or `"polynomial"`.
#' @param order the polynomial order -- there are `order + 1` terms for each polynomial
#'   function. Required when `method = "polynomial"`; must be `NULL` otherwise.
#' @param x_transform,y_transform one of `"none"` (the default), `"logarithmic"` (also accepted
#'   as `"log"` -- both spellings are equivalent, see the note below), or `"normal_z"`.
#'   Linear-only.
#' @param sort_order `"ascending"` (the default) or `"descending"`, describing `x`.
#' @param extrapolate whether to extend the end segments beyond the knots. Default `FALSE`,
#'   which clamps to the end knot, matching the C# `Interpolate()` default; `TRUE` calls the C#
#'   `Extrapolate()` method instead. Linear-only.
#' @return a numeric vector the same length as `xout`.
#' @note `x_transform`/`y_transform` accept both `"log"` and `"logarithmic"` for the same
#'   `Transform::Logarithmic` value everywhere a transform argument appears in this package
#'   ([curve_interpolate()], [tabular_function()], and here); `"logarithmic"` (matching the C#
#'   enum member name `Transform.Logarithmic`) is the spelling used in this package's own
#'   examples and documentation.
#' @examples
#' interpolate(c(1, 2, 3, 4), c(10, 20, 30, 40), c(1.5, 2.5))
#' interpolate(c(1, 2, 3, 4), c(10, 20, 30, 40), c(1.5, 2.5), method = "cubic_spline")
#' interpolate(c(1, 2, 3, 4), c(10, 20, 30, 40), c(1.5, 2.5), method = "polynomial", order = 3)
#' @export
interpolate <- function(x, y, xout, method = c("linear", "cubic_spline", "polynomial"),
                        order = NULL,
                        x_transform = c("none", "logarithmic", "log", "normal_z"),
                        y_transform = c("none", "logarithmic", "log", "normal_z"),
                        sort_order = c("ascending", "descending"), extrapolate = FALSE) {
  check_pair(x, y)
  if (!is.numeric(xout)) {
    stop("`xout` must be numeric", call. = FALSE)
  }
  method <- match.arg(method)
  x_transform <- match.arg(x_transform)
  y_transform <- match.arg(y_transform)
  sort_order <- match.arg(sort_order)
  if (method != "linear" &&
      (x_transform != "none" || y_transform != "none" || isTRUE(extrapolate))) {
    stop("`x_transform`, `y_transform`, and `extrapolate` are linear-only; the C# ",
         "CubicSpline/Polynomial classes have neither a transform surface nor an ",
         "Extrapolate() method", call. = FALSE)
  }
  if (method == "polynomial") {
    if (is.null(order)) {
      stop("`order` is required when method = \"polynomial\"", call. = FALSE)
    }
  } else if (!is.null(order)) {
    stop("`order` only applies when method = \"polynomial\"", call. = FALSE)
  }
  opts <- list(sort_order = sort_order)
  if (method == "linear") {
    opts <- c(opts, list(x_transform = x_transform, y_transform = y_transform,
                         extrapolate = isTRUE(extrapolate)))
  } else if (method == "polynomial") {
    opts <- c(opts, list(order = as.integer(order)))
  }
  toolbox_run("interpolation", method, list(x, y, xout), opts)$values
}

#' Interpolate a 2D grid (bilinear interpolation)
#'
#' Mirrors the C# `Bilinear` interpolater of the Numerics library.
#'
#' @param x1,x2 numeric vectors of grid coordinates.
#' @param y numeric matrix with `length(x1)` rows and `length(x2)` columns, `y[i, j]` the value
#'   at `(x1[i], x2[j])`.
#' @param x1out,x2out numeric vectors of equal length, positions to interpolate at.
#' @param x1_transform,x2_transform,y_transform one of `"none"` (the default), `"logarithmic"`
#'   (also accepted as `"log"`), or `"normal_z"`. See the note on [interpolate()].
#' @param sort_order `"ascending"` (the default) or `"descending"`, describing `x1` and `x2`.
#' @return a numeric vector the same length as `x1out`/`x2out`.
#' @examples
#' interpolate_2d(c(1, 2, 3), c(1, 2, 3), diag(3), c(1.5), c(1.5))
#' @export
interpolate_2d <- function(x1, x2, y, x1out, x2out,
                           x1_transform = c("none", "logarithmic", "log", "normal_z"),
                           x2_transform = c("none", "logarithmic", "log", "normal_z"),
                           y_transform = c("none", "logarithmic", "log", "normal_z"),
                           sort_order = c("ascending", "descending")) {
  if (!is.numeric(x1) || !is.numeric(x2)) {
    stop("`x1` and `x2` must be numeric vectors", call. = FALSE)
  }
  y <- as.matrix(y)
  if (!identical(dim(y), c(length(x1), length(x2)))) {
    stop(sprintf("`y` must be a %d x %d matrix (length(x1) x length(x2)); got %d x %d",
                 length(x1), length(x2), nrow(y), ncol(y)), call. = FALSE)
  }
  if (!is.numeric(x1out) || !is.numeric(x2out) || length(x1out) != length(x2out)) {
    stop("`x1out` and `x2out` must be numeric vectors of the same length", call. = FALSE)
  }
  x1_transform <- match.arg(x1_transform)
  x2_transform <- match.arg(x2_transform)
  y_transform <- match.arg(y_transform)
  sort_order <- match.arg(sort_order)
  toolbox_run("interpolation", "bilinear",
              list(x1, x2, as.double(t(y)), x1out, x2out),
              list(x1_transform = x1_transform, x2_transform = x2_transform,
                   y_transform = y_transform, sort_order = sort_order))$values
}

# The "sampling" and "probability" toolbox groups (Task 6). "sampling" is the C# SobolSequence
# quasi-random low-discrepancy sequence and Stratify::XValues equal-width axis stratification;
# "probability" is Probability's joint-probability dispatch (plain dependency form and the
# indicator + correlation-matrix HPCM form).

#' Sobol quasi-random low-discrepancy sequence
#'
#' Mirrors the C# `SobolSequence` class. `dimension > 1` needs the new-joe-kuo-6 direction
#' numbers shipped with the package (`dimension == 1` needs no file, matching the C# ctor); the
#' installed file is located automatically with [system.file()].
#'
#' `n` and `dimension` are validated rather than passed through to the C++ layer, which would
#' otherwise silently return an empty result for a non-positive value instead of raising an
#' error.
#'
#' @param n number of points to generate, at least 1.
#' @param dimension spatial dimension, between 1 and 21201. Default 1.
#' @param skip number of points to skip before the first returned point: `skip = k` returns the
#'   same first point as the C# `SkipTo(k)` call, i.e. the sequence's `(k + 1)`-th point.
#'   Default 0 (no skip).
#' @param seed optional integer seed for the v2.2.0 linear matrix scramble and digital shift.
#'   `NULL` returns the original unscrambled sequence.
#' @return an `n` by `dimension` numeric matrix, every value in `[0, 1)`.
#' @examples
#' sobol_sequence(5, dimension = 2)
#' @export
sobol_sequence <- function(n, dimension = 1L, skip = 0L, seed = NULL) {
  if (!is.numeric(n) || length(n) != 1L || !is.finite(n) || n < 1) {
    stop("`n` must be a single positive integer", call. = FALSE)
  }
  if (!is.numeric(dimension) || length(dimension) != 1L || !is.finite(dimension) || dimension < 1) {
    stop("`dimension` must be a single positive integer", call. = FALSE)
  }
  path <- ""
  if (dimension > 1L) {
    path <- system.file("extdata", "new-joe-kuo-6.21201", package = "corehydror")
    if (!nzchar(path)) {
      stop("direction-numbers file not found in corehydror inst/extdata", call. = FALSE)
    }
  }
  opts <- list(dimension = as.integer(dimension), n = as.integer(n), skip = as.integer(skip),
               path = path, seed = if (is.null(seed)) NULL else as.integer(seed))
  r <- toolbox_run("sampling", "sobol", list(), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' Matrix multiplication, regularization, and SVD
#'
#' Mirrors `Matrix.Multiply`, `MatrixRegularization.MakeSymmetricPositiveDefinite`,
#' `MatrixRegularization.Regularize`, and `SingularValueDecomposition`.
#'
#' @param a,b numeric matrices (or numeric vector `b` for `svd_solve()`).
#' @param eps eigenvalue floor fraction for `regularize_matrix()` (default `1e-6`).
#' @param cap_mult eigenvalue median cap multiplier for `regularize_matrix()` (default `50`).
#' @param threshold singular value zeroing threshold for `svd_decomposition()` / `svd_solve()`;
#'   negative values (default `-1`) use the default roundoff threshold.
#' @return `matrix_multiply()`, `make_symmetric_positive_definite()`, and `regularize_matrix()`
#'   return numeric matrices; `svd_decomposition()` returns a list with `u`, `v`, `w`, `rank`,
#'   `nullity`, `inverse_condition`, and `threshold`; `svd_solve()` returns a numeric vector or
#'   matrix.
#' @name linalg_extras
#' @examples
#' a <- matrix(c(3, 1, 1, 3), nrow = 2)
#' svd_decomposition(a)
#' make_symmetric_positive_definite(matrix(c(1, 1.1, 1.1, 1), nrow = 2))
NULL

#' @rdname linalg_extras
#' @export
matrix_multiply <- function(a, b) {
  a <- as.matrix(a)
  b <- as.matrix(b)
  if (!is.numeric(a) || !is.numeric(b)) stop("`a` and `b` must be numeric matrices", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               b_rows = as.integer(nrow(b)), b_cols = as.integer(ncol(b)))
  r <- toolbox_run("linalg", "multiply", list(as.double(t(a)), as.double(t(b))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
make_symmetric_positive_definite <- function(a) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)))
  r <- toolbox_run("linalg", "make_symmetric_positive_definite", list(as.double(t(a))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
regularize_matrix <- function(a, eps = 1e-6, cap_mult = 50.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               eps = as.double(eps), cap_mult = as.double(cap_mult))
  r <- toolbox_run("linalg", "regularize", list(as.double(t(a))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
svd_decomposition <- function(a, threshold = -1.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  flat <- as.double(t(a))
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               threshold = as.double(threshold))
  ru <- toolbox_run("linalg", "svd_u", list(flat), opts)
  rv <- toolbox_run("linalg", "svd_v", list(flat), opts)
  rw <- toolbox_run("linalg", "svd_w", list(flat), opts)
  rs <- toolbox_run("linalg", "svd_summary", list(flat), opts)
  s <- stats::setNames(rs$values, rs$names)
  list(
    u = matrix(ru$values, nrow = ru$dims[[1]], ncol = ru$dims[[2]], byrow = TRUE),
    v = matrix(rv$values, nrow = rv$dims[[1]], ncol = rv$dims[[2]], byrow = TRUE),
    w = rw$values,
    rank = as.integer(s[["rank"]]),
    nullity = as.integer(s[["nullity"]]),
    inverse_condition = s[["inverse_condition"]],
    threshold = s[["threshold"]]
  )
}

#' @rdname linalg_extras
#' @export
svd_solve <- function(a, b, threshold = -1.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  flat_a <- as.double(t(a))
  if (is.matrix(b)) {
    opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
                 b_cols = as.integer(ncol(b)), threshold = as.double(threshold))
    r <- toolbox_run("linalg", "svd_solve_matrix", list(flat_a, as.double(t(b))), opts)
    return(matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE))
  }
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               threshold = as.double(threshold))
  toolbox_run("linalg", "svd_solve", list(flat_a, as.double(b)), opts)$values
}

#' Stratify an axis into equal-width bins
#'
#' Mirrors the C# `Stratify.XValues(StratificationOptions, isLogarithmic)`: splits
#' `[lower, upper]` into `bins` equal-width strata (equal-width in log10 space when
#' `logarithmic = TRUE`), each carrying a weight defaulting to its own width. `probability =
#' TRUE` always returns zero rows, matching `Stratify.XValues`'s own early return for
#' probability-space options -- the ported header exposes only the `StratificationOptions`
#' overload used by the BestFit estimators' profile-likelihood grids, not the
#' probability-stratification methods (`Probabilities`, `XToProbability`, ...), which are out of
#' scope (see `stratify.hpp`'s file header).
#'
#' `lower`, `upper`, and `bins` are validated rather than passed through to the C++ layer, which
#' would otherwise silently return zero rows for `lower >= upper` (and for `bins < 2`) instead of
#' raising an error.
#'
#' @param lower,upper bounds of the axis to stratify. `lower` must be less than `upper`.
#' @param bins number of bins, greater than 1.
#' @param logarithmic stratify on a log10 scale. Default `FALSE`.
#' @param probability mark the axis as a probability axis; kept only for parity with the C#
#'   constructor argument -- it always yields zero bins (see Details). Default `FALSE`.
#' @return a data frame with columns `lower`, `upper`, `midpoint`, `weight`, one row per bin.
#' @examples
#' stratify(0, 1, bins = 4)
#' @export
stratify <- function(lower, upper, bins, logarithmic = FALSE, probability = FALSE) {
  if (!is.numeric(lower) || !is.numeric(upper) || length(lower) != 1L || length(upper) != 1L ||
      !is.finite(lower) || !is.finite(upper)) {
    stop("`lower` and `upper` must be single numbers", call. = FALSE)
  }
  if (!is.numeric(bins) || length(bins) != 1L || !is.finite(bins) || bins < 2) {
    stop("`bins` must be a single integer greater than 1", call. = FALSE)
  }
  if (lower >= upper) {
    stop(sprintf("`lower` must be less than `upper`; got lower = %s, upper = %s", lower, upper),
         call. = FALSE)
  }
  opts <- list(lower = as.double(lower), upper = as.double(upper), bins = as.integer(bins),
               logarithmic = isTRUE(logarithmic), probability = isTRUE(probability))
  r <- toolbox_run("sampling", "stratify", list(), opts)
  out <- as.data.frame(matrix(r$values, ncol = 4L, byrow = TRUE))
  names(out) <- r$names
  out
}

#' Seeded Mersenne Twister draws
#'
#' Draw uniform doubles or 31-bit non-negative integers from the ported C# `MersenneTwister`
#' PRNG, bit-identical to `corehydropy::mersenne_twister()`.
#'
#' @param n non-negative integer number of draws.
#' @param seed optional integer seed; `NULL` uses the default seed.
#' @param kind `"double"` (uniform on `[0, 1)`, default) or `"int"`.
#' @return a numeric (or integer) vector of length `n`.
#' @examples
#' mersenne_twister(5, seed = 12345)
#' @export
mersenne_twister <- function(n, seed = NULL, kind = c("double", "int")) {
  kind <- match.arg(kind)
  opts <- list(n = as.integer(n), kind = kind)
  if (!is.null(seed)) opts$seed <- as.integer(seed)
  vals <- toolbox_run("sampling", "mersenne_twister", list(), opts)$values
  if (identical(kind, "int")) as.integer(vals) else vals
}

#' Stratify probabilities into importance-weighted bins
#'
#' Mirrors `Stratify.Probabilities` and `Stratify.ExceedanceProbabilities`.
#'
#' @param lower,upper probability bounds in `[0, 1]` with `lower < upper`.
#' @param bins integer number of bins (> 1).
#' @param importance importance distribution: `"uniform"` (default), `"normal"`, `"gumbel"`,
#'   or `"log10_uniform"`.
#' @param exhaustive logical; if `TRUE` (default), adjust the outer bin weights so weights sum to 1.
#' @return a data frame with columns `lower`, `upper`, `midpoint`, `weight`.
#' @name stratify_probabilities
#' @examples
#' stratify_probabilities(0.1, 0.9, bins = 4)
#' stratify_exceedance_probabilities(0.001, 0.99, bins = 10, importance = "normal")
NULL

#' @rdname stratify_probabilities
#' @export
stratify_probabilities <- function(lower, upper, bins,
                                   importance = c("uniform", "normal", "gumbel", "log10_uniform"),
                                   exhaustive = TRUE) {
  importance <- match.arg(importance)
  if (!is.numeric(bins) || length(bins) != 1L || !is.finite(bins) || bins < 2) {
    stop("`bins` must be a single integer greater than 1", call. = FALSE)
  }
  if (lower >= upper) {
    stop(sprintf("`lower` must be less than `upper`; got lower = %s, upper = %s", lower, upper),
         call. = FALSE)
  }
  opts <- list(lower = as.double(lower), upper = as.double(upper), bins = as.integer(bins),
               probability = TRUE, importance = importance, exhaustive = isTRUE(exhaustive))
  r <- toolbox_run("sampling", "stratify_probabilities", list(), opts)
  out <- as.data.frame(matrix(r$values, ncol = 4L, byrow = TRUE))
  names(out) <- r$names
  out
}

#' @rdname stratify_probabilities
#' @export
stratify_exceedance_probabilities <- function(lower, upper, bins,
                                              importance = c("uniform", "normal", "gumbel",
                                                             "log10_uniform"),
                                              exhaustive = TRUE) {
  importance <- match.arg(importance)
  if (!is.numeric(bins) || length(bins) != 1L || !is.finite(bins) || bins < 2) {
    stop("`bins` must be a single integer greater than 1", call. = FALSE)
  }
  if (lower >= upper) {
    stop(sprintf("`lower` must be less than `upper`; got lower = %s, upper = %s", lower, upper),
         call. = FALSE)
  }
  opts <- list(lower = as.double(lower), upper = as.double(upper), bins = as.integer(bins),
               probability = TRUE, importance = importance, exhaustive = isTRUE(exhaustive))
  r <- toolbox_run("sampling", "stratify_exceedance_probabilities", list(), opts)
  out <- as.data.frame(matrix(r$values, ncol = 4L, byrow = TRUE))
  names(out) <- r$names
  out
}

#' Joint probability of multiple events
#'
#' Mirrors the C# `Probability.JointProbability`. The plain form dispatches on a dependency
#' assumption alone (`"independent"` multiplies, `"positive"` takes the minimum, `"negative"`
#' clamps the excess of the sum over 1). Passing `indicators` (a 0/1 flag per component,
#' selecting which components participate) switches to the indicator-aware form; passing
#' `correlation` too routes `dependency = "correlation"` through Haden Smith's modification of
#' Pandey's Product-of-Conditional-Marginals method (HPCM).
#'
#' @param p numeric vector of marginal probabilities.
#' @param dependency one of `"independent"` (default), `"positive"`, `"negative"`,
#'   `"correlation"`. `"correlation"` requires both `indicators` and `correlation` -- the
#'   underlying C# method itself returns `NaN` for that combination rather than raising an
#'   error, but this wrapper rejects it up front and names the missing argument(s), rather than
#'   handing back a silent `NaN`.
#' @param indicators optional 0/1 vector, the same length as `p`.
#' @param correlation optional `length(p)` by `length(p)` correlation matrix; requires
#'   `indicators`.
#' @return a single numeric probability.
#' @examples
#' joint_probability(c(0.5, 0.5))
#' joint_probability(c(0.5, 0.5), dependency = "positive")
#' @export
joint_probability <- function(p, dependency = c("independent", "positive", "negative", "correlation"),
                              indicators = NULL, correlation = NULL) {
  dependency <- match.arg(dependency)
  if (!is.numeric(p) || length(p) == 0L) {
    stop("`p` must be a non-empty numeric vector", call. = FALSE)
  }
  if (!is.null(correlation) && is.null(indicators)) {
    stop("`correlation` requires `indicators`", call. = FALSE)
  }
  if (identical(dependency, "correlation")) {
    missing_args <- c(if (is.null(indicators)) "indicators", if (is.null(correlation)) "correlation")
    if (length(missing_args) > 0L) {
      stop(sprintf("dependency = \"correlation\" requires %s",
                   paste(sprintf("`%s`", missing_args), collapse = " and ")),
           call. = FALSE)
    }
  }
  data <- list(p)
  if (!is.null(indicators)) {
    if (length(indicators) != length(p)) {
      stop("`indicators` must be the same length as `p`", call. = FALSE)
    }
    data[[2]] <- as.double(indicators)
    if (!is.null(correlation)) {
      correlation <- as.matrix(correlation)
      n <- length(p)
      if (!identical(dim(correlation), c(n, n))) {
        stop(sprintf("`correlation` must be a %d x %d matrix", n, n), call. = FALSE)
      }
      data[[3]] <- as.double(t(correlation))
    }
  }
  toolbox_run("probability", "joint", data, list(dependency = dependency))$values[[1]]
}

#' Equicorrelated single factor event probabilities
#'
#' @param p marginal event probabilities.
#' @param rho common Gaussian correlation in `[0, 1]`.
#' @param relative_tolerance quadrature relative tolerance.
#' @return `union_single_factor()` returns one union probability.
#' @export
union_single_factor <- function(p, rho, relative_tolerance = 1e-8) {
  opts <- list(rho = rho, relative_tolerance = relative_tolerance)
  toolbox_run("probability", "union_single_factor", list(p), opts)$values[[1]]
}

#' @rdname union_single_factor
#' @param normal_thresholds standard normal event thresholds.
#' @param z shared standard normal factor value.
#' @return `single_factor_conditional_probabilities()` returns one probability per threshold.
#' @export
single_factor_conditional_probabilities <- function(normal_thresholds, rho, z) {
  opts <- list(rho = rho, z = z)
  toolbox_run("probability", "single_factor_conditional", list(normal_thresholds), opts)$values
}

# The "link" and "trend" toolbox groups (Task 7). "link" mirrors the seven Numerics link
# functions (numerics/functions/) plus the five BestFit-specific ones (models/link_functions/);
# "trend" evaluates the eleven TrendModelType trend models (models/trend_functions/) that
# trend(), the model-attachment spec builder in R/model.R, already names -- these verbs consume
# that existing object rather than a second constructor.

#' Construct a link function
#'
#' Mirrors the seven Numerics link functions and the five RMC.BestFit-specific ones (the
#' BestFit factory's own YeoJohnson case routes to the Numerics class -- see
#' `best_fit_link_function_factory.hpp` -- so there is one `"YeoJohnson"`, not two). Six of the
#' twelve take construction parameters, passed through `...` by name. `type` is matched
#' case-insensitively (as [trend()] already does) and normalized to its canonical spelling
#' before being sent to the C++ layer.
#'
#' @param type one of `link_names()`, matched case-insensitively.
#' @param ... named construction parameters for the parameterized links: `lambda` for
#'   `"YeoJohnson"`; `gamma0`, `scale`, `epsilon`, `delta` for `"ASinH"`; `a` for `"SES"`;
#'   `sigma0`, `a`, `lambda` for `"LogSES"`; `sigma0`, `log_scale`, `epsilon`, `delta` for
#'   `"LogASinH"`; `mu0`, `scale` for `"Centered"`. R spells the Yeo-Johnson/LogSES exponent
#'   `lambda`; Python spells it `lambda_`, because `lambda` is a reserved word there (see
#'   `corehydropy.toolbox.Link`).
#' @param inner a `corehydro_link` wrapped by `"Centered"`, ignored for every other type.
#' @return a `corehydro_link` spec list.
#' @examples
#' l <- link_function("Log")
#' link(l, c(1, 10, 100))
#' link_inverse(l, c(0, 1, 2))
#' @export
link_function <- function(type, ..., inner = NULL) {
  known <- link_names()
  hit <- match(tolower(type), tolower(known))
  if (is.na(hit)) {
    stop(sprintf("unknown link type \"%s\". Available: %s", type,
                 paste(known, collapse = ", ")), call. = FALSE)
  }
  type <- known[hit]
  params <- list(...)
  if (length(params) > 0L && (is.null(names(params)) || any(!nzchar(names(params))))) {
    stop("all link parameters passed via `...` must be named", call. = FALSE)
  }
  allowed_link_params <- list(
    Identity = character(0), Log = character(0), Logit = character(0),
    Probit = character(0), ComplementaryLogLog = character(0), FisherZ = character(0),
    YeoJohnson = "lambda",
    ASinH = c("gamma0", "scale", "epsilon", "delta"),
    SES = "a",
    LogSES = c("sigma0", "a", "lambda"),
    LogASinH = c("sigma0", "log_scale", "epsilon", "delta"),
    Centered = c("mu0", "scale")
  )
  allowed <- allowed_link_params[[type]]
  bad <- setdiff(names(params), allowed)
  if (length(bad) > 0L) {
    stop(sprintf(
      "unknown parameter(s) %s for link type \"%s\"; accepted: %s",
      paste(bad, collapse = ", "), type,
      if (length(allowed)) paste(allowed, collapse = ", ") else "(none)"
    ), call. = FALSE)
  }
  if (identical(type, "Centered") && is.null(inner)) {
    stop("link type \"Centered\" needs an `inner` link", call. = FALSE)
  }
  if (!identical(type, "Centered") && !is.null(inner)) {
    stop(sprintf("`inner` is only used for type \"Centered\"; got type \"%s\"", type),
         call. = FALSE)
  }
  if (!is.null(inner) && !inherits(inner, "corehydro_link")) {
    stop("`inner` must be a corehydro_link object; create one with link_function()", call. = FALSE)
  }
  structure(list(type = type, parameters = if (length(params) == 0L) NULL else params,
                 inner = inner), class = "corehydro_link")
}

#' Evaluate a link function
#'
#' @param l a `corehydro_link` from [link_function()].
#' @param x,eta numeric vectors on the data and linear-predictor scales.
#' @return a numeric vector the same length as the input.
#' @examples
#' l <- link_function("Logit")
#' link(l, c(0.1, 0.5, 0.9))
#' @export
link <- function(l, x) link_eval(l, "link", x)

#' @rdname link
#' @export
link_inverse <- function(l, eta) link_eval(l, "inverse_link", eta)

#' @rdname link
#' @export
link_derivative <- function(l, x) link_eval(l, "d_link", x)

#' Available link function types
#'
#' Calls through to the C++ `link` toolbox group's own `"names"` method -- the same table
#' `link_function()` builds a link from (`link_builder_table()` in `link.hpp`) -- so this list
#' can't drift from what `link_function()` actually accepts.
#'
#' @return a character vector of the twelve `type` names [link_function()] accepts.
#' @examples
#' link_names()
#' @export
link_names <- function() toolbox_run("link", "names")$names

link_eval <- function(l, method, v) {
  if (!inherits(l, "corehydro_link")) {
    stop("`l` must be a corehydro_link object; create one with link_function()", call. = FALSE)
  }
  if (!is.numeric(v) || length(v) == 0L) {
    stop("input must be a non-empty numeric vector", call. = FALSE)
  }
  toolbox_run("link", method, list(v), list(link = unclass_link(l)))$values
}

# Internal: strip the class so to_spec_json() emits a plain nested object.
unclass_link <- function(l) {
  spec <- list(type = l$type, parameters = l$parameters)
  if (!is.null(l$inner)) spec$inner <- unclass_link(l$inner)
  spec
}

#' @export
print.corehydro_link <- function(x, ...) {
  cat(sprintf("<corehydro_link> %s\n", x$type))
  invisible(x)
}

# Internal: user-facing trend indices are 1-based, matching trend()'s own `start_index` doc
# (which is already 0-based and passed straight through -- see trend()); the time index this
# converts is instead the point at which the trend is EVALUATED, so it gets the same 1-based ->
# 0-based treatment mv_indices() gives dimension indices in R/mvdist.R, minus mv_indices's
# upper-bound and no-duplicate checks (a trend's time index is not bounded to a fixed dimension
# count and repeating one to predict the same point twice is not an error).
trend_index <- function(idx, what = "index") {
  if (!is.numeric(idx) || length(idx) == 0L || any(!is.finite(idx))) {
    stop(sprintf("`%s` must be a non-empty finite numeric vector", what), call. = FALSE)
  }
  if (any(idx != trunc(idx))) {
    stop(sprintf("`%s` must be whole numbers; got %s", what,
                 paste(idx[idx != trunc(idx)], collapse = ", ")), call. = FALSE)
  }
  as.integer(idx) - 1L
}

#' Evaluate a trend model
#'
#' Builds the trend model named by `tr` (a [trend()] object) from its own class defaults, then
#' evaluates it at `index`. `tr`'s `parameter` field (which distribution parameter the trend
#' attaches to) is not used here -- this verb evaluates the trend model on its own, the same way
#' `set_trend_model()`'s type dispatch does before it further data-drives the parameter values
#' from a live model's distribution and data (this verb has no such model to consult, so a
#' `tr` with no explicit `values` predicts from the trend's own zero-valued class defaults).
#'
#' @param tr a `corehydro_trend` object from [trend()].
#' @param index a 1-based numeric vector of time indices to evaluate at.
#' @return a numeric vector, the same length as `index`.
#' @examples
#' tr <- trend("location", "Linear", start_index = 0, values = c(10, 2))
#' trend_predict(tr, 1:5)
#' @export
trend_predict <- function(tr, index) {
  if (!inherits(tr, "corehydro_trend")) {
    stop("`tr` must be a corehydro_trend object; create one with trend()", call. = FALSE)
  }
  idx <- trend_index(index, "index")
  toolbox_run("trend", "predict", list(idx), list(trend = unclass_trend(tr)))$values
}

#' @rdname trend_predict
#'
#' @return `trend_parameters()` returns a named numeric vector, the trend's own model-parameter
#'   values (see [model_parameter()]) at their class defaults, adjusted by any explicit `values`
#'   on `tr`.
#' @examples
#' trend_parameters(trend("location", "Linear", values = c(10, 2)))
#' @export
trend_parameters <- function(tr) {
  if (!inherits(tr, "corehydro_trend")) {
    stop("`tr` must be a corehydro_trend object; create one with trend()", call. = FALSE)
  }
  r <- toolbox_run("trend", "parameters", list(), list(trend = unclass_trend(tr)))
  stats::setNames(r$values, r$names)
}

#' Available trend model types
#'
#' Calls through to the C++ `trend` toolbox group's own `"names"` method -- the same table
#' [trend()] and `build_spec_trend()` (`model_spec.hpp`) validate `type` against
#' (`trend_model_type_table()`) -- so this list can't drift from what [trend()] actually
#' accepts.
#'
#' @return a character vector of the eleven `type` names [trend()] accepts.
#' @examples
#' trend_names()
#' @export
trend_names <- function() toolbox_run("trend", "names")$names

# Internal: strip the class and drop the model-attachment-only `parameter` field so
# to_spec_json() emits the plain {"type", "start_index"?, "values"?} object build_spec_trend()
# wants (numerics/support/toolbox/trend.hpp).
unclass_trend <- function(tr) {
  list(type = tr$type, start_index = tr$start_index, values = tr$values)
}

# The "linalg" toolbox group (P2 "math extras" Task 9): QRDecomposition (Householder
# reflections) and GaussJordanElimination. Matrices cross the runner boundary as ONE
# flattened row-major vector plus `rows`/`cols` options, the same convention
# interpolate_2d()'s bilinear `y` uses above -- since R matrices are stored column-major,
# every verb below flattens via `as.double(t(m))`, and every result comes back via
# `matrix(..., byrow = TRUE)`.

#' QR decomposition
#'
#' Mirrors the C# `QRDecomposition` class (Householder reflections): decomposes the `M x N`
#' matrix `a` into an `M x M` orthogonal matrix `q` and an `M x N` upper triangular matrix
#' `r` such that `q %*% r` reproduces `a`. The C# `RMatrix` property is named `r` here (`R`
#' has no naming collision in this package, unlike in the C# codebase).
#'
#' @param a a numeric matrix, M x N.
#' @return a list with elements `q` (M x M) and `r` (M x N).
#' @examples
#' a <- matrix(c(1, 0, 2, 1, 2, 5, 1, 5, -1), nrow = 3)
#' qr <- qr_decomposition(a)
#' qr$q %*% qr$r  # reproduces a
#' @export
qr_decomposition <- function(a) {
  a <- as.matrix(a)
  if (!is.numeric(a)) {
    stop("`a` must be a numeric matrix", call. = FALSE)
  }
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)))
  a_flat <- as.double(t(a))
  q <- toolbox_run("linalg", "qr_q", list(a_flat), opts)
  r <- toolbox_run("linalg", "qr_r", list(a_flat), opts)
  list(
    q = matrix(q$values, nrow = q$dims[1], ncol = q$dims[2], byrow = TRUE),
    r = matrix(r$values, nrow = r$dims[1], ncol = r$dims[2], byrow = TRUE)
  )
}

#' Solve a linear system by QR decomposition
#'
#' Mirrors the C# `QRDecomposition::Solve` overloads (vector and matrix right-hand sides).
#' `a` need not be square: an overdetermined system is solved in the least-squares sense; an
#' underdetermined system leaves the trailing `ncol(a) - min(nrow(a), ncol(a))` unknowns at
#' zero (matching `QRDecomposition.Solve`'s own truncated back-substitution, which only ever
#' fills indices below `min(m, n)`).
#'
#' @param a a numeric matrix, M x N.
#' @param b a numeric vector of length M, or a numeric matrix with M rows.
#' @return a numeric vector of length N when `b` is a vector, or an `N x ncol(b)` matrix when
#'   `b` is a matrix.
#' @examples
#' a <- matrix(c(1, 2, 3, 0, 1, 4, 5, 6, 0), nrow = 3, byrow = TRUE)
#' qr_solve(a, c(1, 2, 3))
#' @export
qr_solve <- function(a, b) {
  a <- as.matrix(a)
  if (!is.numeric(a)) {
    stop("`a` must be a numeric matrix", call. = FALSE)
  }
  rows <- nrow(a)
  cols <- ncol(a)
  a_flat <- as.double(t(a))
  opts <- list(rows = as.integer(rows), cols = as.integer(cols))
  if (is.matrix(b)) {
    if (!is.numeric(b)) {
      stop("`b` must be numeric", call. = FALSE)
    }
    if (nrow(b) != rows) {
      stop(sprintf("`b` must have %d rows, matching `a`; got %d", rows, nrow(b)), call. = FALSE)
    }
    opts$b_cols <- as.integer(ncol(b))
    b_flat <- as.double(t(b))
    r <- toolbox_run("linalg", "qr_solve_matrix", list(a_flat, b_flat), opts)
    matrix(r$values, nrow = r$dims[1], ncol = r$dims[2], byrow = TRUE)
  } else {
    if (!is.numeric(b) || length(b) != rows) {
      stop(sprintf("`b` must be a numeric vector of length %d, matching `a`'s rows; got %d",
                   rows, length(b)), call. = FALSE)
    }
    toolbox_run("linalg", "qr_solve", list(a_flat, as.double(b)), opts)$values
  }
}

#' Gauss-Jordan elimination
#'
#' Mirrors the C# `GaussJordanElimination::Solve(ref Matrix A, ref Matrix B)`: one full-pivot
#' Gauss-Jordan reduction that produces `a`'s inverse and, when `b` is supplied, the solution
#' set of `a %*% x = b`. Unlike the C# `ref, ref` in-place API, `a` and `b` are never mutated
#' in R -- both results come back as new matrices.
#'
#' @param a a square numeric matrix, N x N.
#' @param b a numeric matrix with N rows (the right-hand sides). Omit for the inverse alone,
#'   in which case `solution` is an `N x 0` matrix.
#' @return a list with elements `inverse` (`a`'s inverse, N x N) and `solution` (`N x ncol(b)`).
#' @examples
#' a <- matrix(c(1, 3, 3, 1, 4, 3, 1, 3, 4), nrow = 3, byrow = TRUE)
#' gauss_jordan(a)$inverse
#' @export
gauss_jordan <- function(a, b = NULL) {
  a <- as.matrix(a)
  if (!is.numeric(a) || nrow(a) != ncol(a)) {
    stop("`a` must be a square numeric matrix", call. = FALSE)
  }
  n <- nrow(a)
  a_flat <- as.double(t(a))
  if (is.null(b)) {
    b_flat <- double(0)
    b_cols <- 0L
  } else {
    b <- as.matrix(b)
    if (!is.numeric(b) || nrow(b) != n) {
      stop(sprintf("`b` must have %d rows, matching `a`; got %d", n, nrow(b)), call. = FALSE)
    }
    b_flat <- as.double(t(b))
    b_cols <- as.integer(ncol(b))
  }
  opts <- list(rows = as.integer(n), cols = as.integer(n), b_cols = b_cols)
  inv <- toolbox_run("linalg", "gauss_jordan_inverse", list(a_flat, b_flat), opts)
  sol <- toolbox_run("linalg", "gauss_jordan_solution", list(a_flat, b_flat), opts)
  list(
    inverse = matrix(inv$values, nrow = inv$dims[1], ncol = inv$dims[2], byrow = TRUE),
    solution = matrix(sol$values, nrow = sol$dims[1], ncol = sol$dims[2], byrow = TRUE)
  )
}

#' Symmetric eigendecomposition
#'
#' Mirrors the C# `EigenValueDecomposition` class (Jacobi or Householder-tridiagonal QL):
#' computes the real eigenvalues and orthonormal eigenvectors of a symmetric matrix `a`, along
#' with convergence status and the effective sample size derived from its spectrum.
#'
#' @param a a square symmetric numeric matrix.
#' @param method eigensolver: `"jacobi"` (default) or `"ql"`.
#' @return a list with `values` (numeric vector of eigenvalues), `vectors` (matrix whose columns
#'   are the corresponding eigenvectors), `converged` (logical), and `effective_sample_size`
#'   (numeric scalar).
#' @examples
#' a <- matrix(c(2, 1, 1, 2), nrow = 2)
#' eigen_symmetric(a)
#' eigen_symmetric(a, method = "ql")
#' @export
eigen_symmetric <- function(a, method = c("jacobi", "ql")) {
  method <- match.arg(method)
  a <- as.matrix(a)
  if (!is.numeric(a) || nrow(a) != ncol(a)) {
    stop("`a` must be a square numeric matrix", call. = FALSE)
  }
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)), method = method)
  a_flat <- as.double(t(a))
  vals <- toolbox_run("linalg", "eigen_values", list(a_flat), opts)$values
  vecs_r <- toolbox_run("linalg", "eigen_vectors", list(a_flat), opts)
  sm <- toolbox_run("linalg", "eigen_summary", list(a_flat), opts)
  sm_named <- stats::setNames(sm$values, sm$names)
  list(
    values = vals,
    vectors = matrix(vecs_r$values, nrow = vecs_r$dims[[1]], ncol = vecs_r$dims[[2]], byrow = TRUE),
    converged = unname(sm_named[["converged"]]) != 0,
    effective_sample_size = unname(sm_named[["effective_sample_size"]])
  )
}

#' Jittered Cholesky factorization
#'
#' Mirrors the C# `CholeskyDecomposition.TryCholesky`: attempts Cholesky factorization of a
#' symmetric matrix `a`, escalating relative diagonal jitter from `min_relative_jitter` up to
#' `max_relative_jitter` if `a` is near-singular or slightly indefinite.
#'
#' @param a a square symmetric numeric matrix.
#' @param min_relative_jitter initial relative diagonal jitter added on retry. Default `1e-10`.
#' @param max_relative_jitter maximum relative diagonal jitter allowed before reporting failure.
#'   Default `1e-2`.
#' @return a list with `succeeded` (logical), `jitter` (absolute diagonal jitter added; `0` when
#'   `a` factored directly), and `l` (lower-triangular Cholesky factor matrix, or `NULL` when
#'   `succeeded` is `FALSE`).
#' @examples
#' try_cholesky(matrix(c(4, 2, 2, 3), nrow = 2))
#' try_cholesky(matrix(c(1, 1, 1, 1), nrow = 2))
#' @export
try_cholesky <- function(a, min_relative_jitter = 1e-10, max_relative_jitter = 1e-2) {
  a <- as.matrix(a)
  if (!is.numeric(a) || nrow(a) != ncol(a)) {
    stop("`a` must be a square numeric matrix", call. = FALSE)
  }
  opts <- list(
    rows = as.integer(nrow(a)),
    cols = as.integer(ncol(a)),
    min_relative_jitter = as.double(min_relative_jitter),
    max_relative_jitter = as.double(max_relative_jitter)
  )
  a_flat <- as.double(t(a))
  st <- toolbox_run("linalg", "try_cholesky_status", list(a_flat), opts)
  st_named <- stats::setNames(st$values, st$names)
  succeeded <- unname(st_named[["succeeded"]]) != 0
  l_mat <- if (succeeded) {
    lr <- toolbox_run("linalg", "try_cholesky", list(a_flat), opts)
    matrix(lr$values, nrow = lr$dims[[1]], ncol = lr$dims[[2]], byrow = TRUE)
  } else {
    NULL
  }
  list(succeeded = succeeded, jitter = unname(st_named[["jitter"]]), l = l_mat)
}

#' Transpose-multiply matrices (`t(a) %*% b`)
#'
#' Mirrors the C# `Matrix.TransposeMultiply`: computes \eqn{A^\top B} (or \eqn{A^\top A} when
#' `b` is omitted) without forming the transpose explicitly.
#'
#' @param a numeric matrix.
#' @param b optional numeric matrix with the same number of rows as `a`. When `NULL` (default),
#'   computes `t(a) %*% a`.
#' @return a numeric matrix with `ncol(a)` rows and `ncol(b)` (or `ncol(a)`) columns.
#' @examples
#' a <- matrix(c(1, 2, 3, 4, 5, 6), nrow = 3)
#' transpose_multiply(a)
#' @export
transpose_multiply <- function(a, b = NULL) {
  a <- as.matrix(a)
  if (!is.numeric(a)) {
    stop("`a` must be a numeric matrix", call. = FALSE)
  }
  a_flat <- as.double(t(a))
  if (is.null(b)) {
    opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)))
    r <- toolbox_run("linalg", "transpose_multiply", list(a_flat), opts)
  } else {
    b <- as.matrix(b)
    if (!is.numeric(b)) {
      stop("`b` must be a numeric matrix", call. = FALSE)
    }
    opts <- list(
      rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
      b_rows = as.integer(nrow(b)), b_cols = as.integer(ncol(b))
    )
    r <- toolbox_run("linalg", "transpose_multiply", list(a_flat, as.double(t(b))), opts)
  }
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' Matrix multiplication, regularization, and SVD
#'
#' Mirrors `Matrix.Multiply`, `MatrixRegularization.MakeSymmetricPositiveDefinite`,
#' `MatrixRegularization.Regularize`, and `SingularValueDecomposition`.
#'
#' @param a,b numeric matrices (or numeric vector `b` for `svd_solve()`).
#' @param eps eigenvalue floor fraction for `regularize_matrix()` (default `1e-6`).
#' @param cap_mult eigenvalue median cap multiplier for `regularize_matrix()` (default `50`).
#' @param threshold singular value zeroing threshold for `svd_decomposition()` / `svd_solve()`;
#'   negative values (default `-1`) use the default roundoff threshold.
#' @return `matrix_multiply()`, `make_symmetric_positive_definite()`, and `regularize_matrix()`
#'   return numeric matrices; `svd_decomposition()` returns a list with `u`, `v`, `w`, `rank`,
#'   `nullity`, `inverse_condition`, and `threshold`; `svd_solve()` returns a numeric vector or
#'   matrix.
#' @name linalg_extras
#' @examples
#' a <- matrix(c(3, 1, 1, 3), nrow = 2)
#' svd_decomposition(a)
#' make_symmetric_positive_definite(matrix(c(1, 1.1, 1.1, 1), nrow = 2))
NULL

#' @rdname linalg_extras
#' @export
matrix_multiply <- function(a, b) {
  a <- as.matrix(a)
  b <- as.matrix(b)
  if (!is.numeric(a) || !is.numeric(b)) stop("`a` and `b` must be numeric matrices", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               b_rows = as.integer(nrow(b)), b_cols = as.integer(ncol(b)))
  r <- toolbox_run("linalg", "multiply", list(as.double(t(a)), as.double(t(b))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
make_symmetric_positive_definite <- function(a) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)))
  r <- toolbox_run("linalg", "make_symmetric_positive_definite", list(as.double(t(a))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
regularize_matrix <- function(a, eps = 1e-6, cap_mult = 50.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               eps = as.double(eps), cap_mult = as.double(cap_mult))
  r <- toolbox_run("linalg", "regularize", list(as.double(t(a))), opts)
  matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
}

#' @rdname linalg_extras
#' @export
svd_decomposition <- function(a, threshold = -1.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  flat <- as.double(t(a))
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               threshold = as.double(threshold))
  ru <- toolbox_run("linalg", "svd_u", list(flat), opts)
  rv <- toolbox_run("linalg", "svd_v", list(flat), opts)
  rw <- toolbox_run("linalg", "svd_w", list(flat), opts)
  rs <- toolbox_run("linalg", "svd_summary", list(flat), opts)
  s <- stats::setNames(rs$values, rs$names)
  list(
    u = matrix(ru$values, nrow = ru$dims[[1]], ncol = ru$dims[[2]], byrow = TRUE),
    v = matrix(rv$values, nrow = rv$dims[[1]], ncol = rv$dims[[2]], byrow = TRUE),
    w = rw$values,
    rank = as.integer(s[["rank"]]),
    nullity = as.integer(s[["nullity"]]),
    inverse_condition = s[["inverse_condition"]],
    threshold = s[["threshold"]]
  )
}

#' @rdname linalg_extras
#' @export
svd_solve <- function(a, b, threshold = -1.0) {
  a <- as.matrix(a)
  if (!is.numeric(a)) stop("`a` must be a numeric matrix", call. = FALSE)
  flat_a <- as.double(t(a))
  if (is.matrix(b)) {
    opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
                 b_cols = as.integer(ncol(b)), threshold = as.double(threshold))
    r <- toolbox_run("linalg", "svd_solve_matrix", list(flat_a, as.double(t(b))), opts)
    return(matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE))
  }
  opts <- list(rows = as.integer(nrow(a)), cols = as.integer(ncol(a)),
               threshold = as.double(threshold))
  toolbox_run("linalg", "svd_solve", list(flat_a, as.double(b)), opts)$values
}

# The "special" toolbox group (P2 "math extras" Task 10): the ported Debye and Evaluate special
# functions. Both verbs vectorize over `x`, returning one value per element -- there is no
# matrix result here, so no flatten/reassemble step like `linalg`'s above.

#' The Debye function
#'
#' Mirrors the C# `Debye.Function`: a piecewise approximation of
#' `D(x) = (n/x^n) * integral_0^x t^n / (e^t - 1) dt`, vectorized over `x`.
#'
#' @param x a non-negative numeric vector.
#' @return a numeric vector the same length as `x`.
#' @examples
#' debye(0.5)
#' debye(c(0.1, 1, 10))
#' @export
debye <- function(x) {
  toolbox_run("special", "debye", list(as.double(x)))$values
}

#' Evaluate a polynomial
#'
#' Mirrors the C# `Evaluate` class's three polynomial evaluators (Horner's method), vectorized
#' over `x` against one shared `coefficients` vector: `variant = "standard"` calls
#' `Evaluate.Polynomial` (coefficients in ASCENDING order, `coefficients[1]` the constant term);
#' `"reverse"` calls `Evaluate.PolynomialRev` (coefficients in DESCENDING order,
#' `coefficients[1]` the highest-order term), optionally truncated to order `n + 1` via `n`;
#' `"reverse_unit"` calls `Evaluate.PolynomialRev_1` (DESCENDING order with an implicit leading
#' coefficient of 1).
#'
#' @param coefficients a numeric vector of polynomial coefficients.
#' @param x a numeric vector, the points at which to evaluate.
#' @param variant one of `"standard"` (default), `"reverse"`, or `"reverse_unit"`.
#' @param n an optional integer redefining the polynomial's order to `n + 1`; only valid with
#'   `variant = "reverse"`.
#' @return a numeric vector the same length as `x`.
#' @examples
#' polynomial_eval(c(3, 5, 7), 4)
#' polynomial_eval(c(3, 5, 7), 4, variant = "reverse")
#' polynomial_eval(c(3, 5, 7), 4, variant = "reverse", n = 1)
#' @export
polynomial_eval <- function(coefficients, x, variant = c("standard", "reverse", "reverse_unit"),
                            n = NULL) {
  variant <- match.arg(variant)
  if (!is.null(n) && variant != "reverse") {
    stop("`n` is only valid with variant = \"reverse\"", call. = FALSE)
  }
  method <- switch(variant,
    standard = "polynomial",
    reverse = "polynomial_rev",
    reverse_unit = "polynomial_rev_1"
  )
  opts <- if (is.null(n)) list() else list(n = as.integer(n))
  toolbox_run("special", method, list(as.double(coefficients), as.double(x)), opts)$values
}

#' Exponentially scaled modified Bessel functions
#'
#' Mirrors the C# `Bessel.I0e` and `Bessel.I1e`: computes \eqn{e^{-|x|} I_0(x)} and
#' \eqn{e^{-|x|} I_1(x)}, avoiding overflow at large arguments.
#'
#' @param x numeric vector.
#' @return a numeric vector the same length as `x`.
#' @name bessel_scaled
#' @examples
#' bessel_i0e(c(0, 1, 10))
#' bessel_i1e(c(0, 1, 10))
NULL

#' @rdname bessel_scaled
#' @export
bessel_i0e <- function(x) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "bessel_i0e", list(as.double(x)))$values
}

#' @rdname bessel_scaled
#' @export
bessel_i1e <- function(x) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "bessel_i1e", list(as.double(x)))$values
}

#' Logarithm of the Beta function
#'
#' Mirrors the C# `Beta.LogFunction`: evaluates \eqn{\ln B(a, b)} elementwise with Stirling
#' correction for large arguments.
#'
#' @param a,b numeric vectors of equal length.
#' @return a numeric vector the same length as `a`.
#' @examples
#' beta_log(c(2, 10), c(3, 20))
#' @export
beta_log <- function(a, b) {
  if (!is.numeric(a) || !is.numeric(b)) {
    stop("`a` and `b` must be numeric vectors", call. = FALSE)
  }
  if (length(a) != length(b)) {
    stop(sprintf("`a` and `b` must have the same length; got %d and %d",
                 length(a), length(b)), call. = FALSE)
  }
  toolbox_run("special", "beta_log", list(as.double(a), as.double(b)))$values
}

#' Gamma and incomplete beta special functions
#'
#' Mirrors the C# `Gamma` and `Beta` special-function methods.
#'
#' @param x,a,b,y numeric vectors.
#' @return a numeric vector.
#' @name gamma_beta_special
#' @examples
#' gamma_func(5)
#' log_gamma(5)
#' beta_incomplete(2, 3, 0.5)
NULL

#' @rdname gamma_beta_special
#' @export
gamma_func <- function(x) {
  toolbox_run("special", "gamma", list(as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
log_gamma <- function(x) {
  toolbox_run("special", "log_gamma", list(as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
digamma <- function(x) {
  toolbox_run("special", "digamma", list(as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
trigamma <- function(x) {
  toolbox_run("special", "trigamma", list(as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
lower_incomplete_gamma <- function(a, x) {
  toolbox_run("special", "lower_incomplete_gamma", list(as.double(a), as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
upper_incomplete_gamma <- function(a, x) {
  toolbox_run("special", "upper_incomplete_gamma", list(as.double(a), as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
inverse_lower_incomplete_gamma <- function(a, y) {
  toolbox_run("special", "inverse_lower_incomplete_gamma", list(as.double(a), as.double(y)))$values
}

#' @rdname gamma_beta_special
#' @export
inverse_upper_incomplete_gamma <- function(a, y) {
  toolbox_run("special", "inverse_upper_incomplete_gamma", list(as.double(a), as.double(y)))$values
}

#' @rdname gamma_beta_special
#' @export
beta_incomplete <- function(a, b, x) {
  toolbox_run("special", "beta_incomplete",
              list(as.double(a), as.double(b), as.double(x)))$values
}

#' @rdname gamma_beta_special
#' @export
beta_incomplete_inverse <- function(a, b, y) {
  toolbox_run("special", "beta_incomplete_inverse",
              list(as.double(a), as.double(b), as.double(y)))$values
}

#' Evaluate a Chebyshev series
#'
#' Mirrors the C# `Evaluate.Chebyshev` (Clenshaw's recurrence), vectorized over `x`.
#'
#' @param coefficients numeric vector of Chebyshev coefficients.
#' @param x numeric vector of evaluation points.
#' @param terms optional integer number of leading terms to evaluate. `NULL` (default) uses all
#'   entries of `coefficients`.
#' @return a numeric vector the same length as `x`.
#' @examples
#' chebyshev_eval(c(1, 0.5, 0.25), c(-0.5, 0, 0.5))
#' @export
chebyshev_eval <- function(coefficients, x, terms = NULL) {
  if (!is.numeric(coefficients) || !is.numeric(x)) {
    stop("`coefficients` and `x` must be numeric", call. = FALSE)
  }
  opts <- if (is.null(terms)) list() else list(terms = as.integer(terms))
  toolbox_run("special", "chebyshev", list(as.double(coefficients), as.double(x)), opts)$values
}

#' Numerically stable summation and transcendental primitives
#'
#' Mirrors the C# `Tools` stability primitives added in Numerics v2.3.0: Neumaier/Kahan
#' compensated summation (`compensated_sum()`), shifted log-sum-exp (`log_sum_exp()`, scalar or
#' across a matrix axis), overflow-safe Euclidean hypotenuse (`hypot_vec()`), and accurate
#' \eqn{\ln(1 + x)} (`log1p_accurate()`) and \eqn{e^x - 1} (`expm1_accurate()`).
#'
#' @param x numeric vector (or numeric matrix for `log_sum_exp()` with `axis`).
#' @param kahan logical; use Kahan summation (`TRUE`) instead of Neumaier summation (`FALSE`,
#'   the default).
#' @param axis optional integer axis for `log_sum_exp()` on a matrix: `0L` reduces down columns
#'   (returning one value per column), `1L` reduces across rows (returning one value per row),
#'   and `NULL` (default) reduces the whole vector to a single scalar.
#' @param a,b equal-length numeric vectors for `hypot_vec()`.
#' @return `compensated_sum()` and `log_sum_exp(x)` return a single numeric scalar;
#'   `log_sum_exp(x, axis = 0L|1L)`, `hypot_vec()`, `log1p_accurate()`, and `expm1_accurate()`
#'   return numeric vectors.
#' @name numerical_primitives
#' @examples
#' compensated_sum(c(1e16, 1, -1e16))
#' log_sum_exp(c(-1000, -1001))
#' hypot_vec(c(3, 5), c(4, 12))
#' log1p_accurate(1e-12)
#' expm1_accurate(1e-12)
NULL

#' @rdname numerical_primitives
#' @export
compensated_sum <- function(x, kahan = FALSE) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "compensated_sum", list(as.double(x)),
              list(kahan = isTRUE(kahan)))$values[[1]]
}

#' @rdname numerical_primitives
#' @export
compensated_cumulative_sum <- function(x, kahan = FALSE) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "compensated_cumulative_sum", list(as.double(x)),
              list(kahan = isTRUE(kahan)))$values
}

#' @rdname numerical_primitives
#' @export
log_sum_exp <- function(x, axis = NULL) {
  if (is.null(axis)) {
    if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
    return(toolbox_run("special", "log_sum_exp", list(as.double(x)))$values[[1]])
  }
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.numeric(x) || !is.matrix(x)) {
    stop("`x` must be a numeric matrix when `axis` is supplied", call. = FALSE)
  }
  if (!is.numeric(axis) || length(axis) != 1L || !axis %in% c(0, 1)) {
    stop("`axis` must be 0 (columns) or 1 (rows)", call. = FALSE)
  }
  opts <- list(rows = as.integer(nrow(x)), cols = as.integer(ncol(x)), axis = as.integer(axis))
  toolbox_run("special", "log_sum_exp_axis", list(as.double(t(x))), opts)$values
}

#' @rdname numerical_primitives
#' @export
hypot_vec <- function(a, b) {
  if (!is.numeric(a) || !is.numeric(b)) {
    stop("`a` and `b` must be numeric vectors", call. = FALSE)
  }
  if (length(a) != length(b)) {
    stop(sprintf("`a` and `b` must have the same length; got %d and %d",
                 length(a), length(b)), call. = FALSE)
  }
  toolbox_run("special", "hypot", list(as.double(a), as.double(b)))$values
}

#' @rdname numerical_primitives
#' @export
log1p_accurate <- function(x) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "log1p", list(as.double(x)))$values
}

#' @rdname numerical_primitives
#' @export
expm1_accurate <- function(x) {
  if (!is.numeric(x)) stop("`x` must be numeric", call. = FALSE)
  toolbox_run("special", "expm1", list(as.double(x)))$values
}

# The "functions" toolbox group: all serializable IUnivariateFunction implementations plus the
# posterior ensemble sampler. Nested objects use the shared JSON spec grammar.

normalize_function_spec <- function(spec) {
  if (!is.list(spec)) return(spec)
  out <- spec
  if (!is.null(out$parameters)) out$parameters <- spec_array(as.double(out$parameters))
  if (!is.null(out$weights)) out$weights <- spec_array(as.double(out$weights))
  if (!is.null(out$functions) && is.list(out$functions)) {
    out$functions <- spec_array(lapply(unname(out$functions), normalize_function_spec))
  }
  if (!is.null(out$template) && is.list(out$template)) {
    out$template <- normalize_function_spec(out$template)
  }
  if (!is.null(out$parameter_sets) && is.list(out$parameter_sets)) {
    out$parameter_sets <- spec_array(lapply(unname(out$parameter_sets),
                                            function(p) spec_array(as.double(p))))
  }
  out
}

#' Evaluate a univariate function
#'
#' Mirrors the Numerics linear, power, segmented power, composite, and ensemble function
#' surfaces. A character `type` keeps the compact linear and power interface. A list `type` is a
#' shared function spec and `parameters` is then the evaluation vector. Composite specs contain
#' nested `functions` and optional `weights` and `mode`. Ensemble specs contain a `template`,
#' `parameter_sets`, and either `sample_index` or `sample_percentile`.
#'
#' Linear and power functions support optional normally distributed noise via `confidence_level`.
#' `is_inverse` (PowerFunction's own
#' `IsInverse` switch) selects which of the forward power law or its algebraic inverse
#' `Function()`/`inverse = TRUE` evaluates -- an independent axis from `inverse` itself, which
#' picks `Function()` vs. `InverseFunction()` on whichever of the two `is_inverse` selects.
#'
#' @param type `"linear"`, `"power"`, or `"segmented_power"`, matched case-insensitively, or a
#'   shared function spec list.
#' @param parameters a numeric parameter vector for a character `type`. For a spec list, the
#'   values at which to evaluate the function.
#' @param x optional numeric values at which to evaluate a spec list. For a character `type`, the
#'   values at which to evaluate the function or inverse function.
#' @param inverse if `TRUE`, evaluates the inverse function (`InverseFunction()`) instead of the
#'   forward function (`Function()`).
#' @param is_inverse `"power"`-only: `PowerFunction`'s own `IsInverse` property. An error for
#'   `type = "linear"`.
#' @param confidence_level if given, evaluates the non-deterministic path at this quantile level;
#'   if `NULL` (default), evaluates deterministically.
#' @return a numeric vector the same length as `x`.
#' @examples
#' univariate_function("linear", c(0, 1, 0), c(1, 2, 3))
#' univariate_function("power", c(5, 2, 0, 3), 6)
#' univariate_function("power", c(5, 2, 0, 3), 6, confidence_level = 0.75)
#' @export
univariate_function <- function(type, parameters, x = NULL, inverse = FALSE, is_inverse = FALSE,
                                 confidence_level = NULL) {
  if (is.list(type)) {
    values <- if (is.null(x)) parameters else x
    if (!is.numeric(values) || length(values) == 0L) {
      stop("`x` must be a non-empty numeric vector", call. = FALSE)
    }
    opts <- list(spec = normalize_function_spec(type))
    if (!is.null(confidence_level)) opts$confidence_level <- as.double(confidence_level)
    method <- if (isTRUE(inverse)) "inverse" else "evaluate"
    return(toolbox_run("functions", method, list(as.double(values)), opts)$values)
  }
  known <- c("linear", "power", "segmented_power")
  hit <- match(tolower(type), known)
  if (is.na(hit)) {
    stop(sprintf("unknown function type \"%s\". Available: %s", type,
                 paste(known, collapse = ", ")), call. = FALSE)
  }
  type <- known[hit]
  if (isTRUE(is_inverse) && !identical(type, "power")) {
    stop(sprintf("`is_inverse` is only used for type \"power\"; got type \"%s\"", type),
         call. = FALSE)
  }
  if (!is.numeric(parameters) || length(parameters) == 0L) {
    stop("`parameters` must be a non-empty numeric vector", call. = FALSE)
  }
  if (!is.numeric(x) || length(x) == 0L) {
    stop("`x` must be a non-empty numeric vector", call. = FALSE)
  }
  opts <- list(parameters = spec_array(as.double(parameters)))
  opts[["function"]] <- type
  if (identical(type, "power")) opts$is_inverse <- isTRUE(is_inverse)
  if (!is.null(confidence_level)) opts$confidence_level <- as.double(confidence_level)
  method <- if (isTRUE(inverse)) "inverse" else "evaluate"
  toolbox_run("functions", method, list(as.double(x)), opts)$values
}

# The "network" toolbox group (P3 optimizers Task 10): the Dijkstra shortest-path solver over an
# edge list. Edges cross the runner boundary as four parallel numeric vectors -- from, to,
# weight, edge index -- with the destinations in the options object, and the result table comes
# back flattened row-major with dims = {node_count, 3}, the same convention `linalg`'s matrix
# results use above.

# Internal: reject the mistakes an edge list can make, naming the argument. Returns the
# validated, coerced edge index vector.
check_edges <- function(from, to, weight, edge_index) {
  if (!is.numeric(from) || !is.numeric(to) || !is.numeric(weight)) {
    stop("`from`, `to` and `weight` must be numeric vectors", call. = FALSE)
  }
  n <- length(from)
  if (n == 0L) {
    stop("`from`, `to` and `weight` must describe at least one edge", call. = FALSE)
  }
  if (length(to) != n || length(weight) != n) {
    stop(sprintf(paste0("`from`, `to` and `weight` must have the same length; ",
                        "got %d, %d and %d"), n, length(to), length(weight)), call. = FALSE)
  }
  if (is.null(edge_index)) {
    return(as.double(seq_len(n) - 1L))
  }
  if (!is.numeric(edge_index) || length(edge_index) != n) {
    stop(sprintf("`edge_index` must be a numeric vector the same length as `from`; got %d for %d",
                 length(edge_index), n), call. = FALSE)
  }
  check_node_indices(edge_index, "edge_index")
  as.double(edge_index)
}

# Internal: a node index is a whole, non-negative number. The shared C++ group header checks this
# too (a fixture case reaches it directly), but checking here as well keeps the message naming
# the R argument and keeps the two packages' errors identical.
check_node_indices <- function(x, what) {
  if (any(!is.finite(x)) || any(x != floor(x)) || any(x < 0)) {
    stop(sprintf("`%s` must be whole, non-negative node indices", what), call. = FALSE)
  }
  invisible(NULL)
}

#' Shortest paths through a network
#'
#' Mirrors the C# `Dijkstra.Solve` overloads: solves the cheapest route from EVERY node of a
#' directed, weighted graph to a set of destination nodes at once, running the search backwards
#' from the destinations. The answer is a routing table -- for each node, which neighbour to step
#' to, along which edge, and at what remaining cost.
#'
#' Node indices are 0-based in both `corehydror` and `corehydropy`, matching the C# result table
#' the two packages share; a graph with `n` nodes uses indices `0` to `n - 1`. Unreachable nodes
#' carry `cost = Inf` with `next_node = -1` and `edge_index = -1`, and a destination node carries
#' `cost = 0` with `next_node` equal to its own index.
#'
#' Costs accumulate in single precision, because the ported solver does (C# declares
#' `float Weight` and its own tests assert the table by exact `float` equality). Fractional
#' weights therefore round to `float` before they are summed.
#'
#' @param from,to,weight numeric vectors of the same length, one element per directed edge:
#'   the start node index, the end node index, and the cost of traversing the edge. `from` and
#'   `to` must be whole, non-negative numbers.
#' @param destinations a numeric vector of one or more destination node indices. With several
#'   destinations, each node keeps whichever destination it reaches most cheaply.
#' @param edge_index an optional numeric vector the same length as `from`, labelling each edge
#'   (typically an index into whatever the edges came from -- a river reach, a road segment).
#'   Defaults to `0:(length(from) - 1)`. These labels are what the `edge_index` result column
#'   reports, and they need not be distinct.
#' @param node_count an optional node count. Defaults to `max(from, to) + 1`; supply a larger
#'   value to include isolated nodes carrying no edge, which then report `cost = Inf`. A value
#'   below `max(from, to) + 1` is an error: the graph would not fit the routing table it asks for.
#' @param nearest if `TRUE`, use the v2.2 single-pass multi-source solver. Costs match the regular
#'   multi-destination solve, but exact-cost ties use deterministic heap order instead of
#'   destination order.
#' @return a data frame with one row per node, in node-index order, and columns `next_node`,
#'   `edge_index` (both integer) and `cost` (numeric).
#' @examples
#' # 0 -> 1 -> 2, plus a disconnected node 3
#' shortest_path(
#'   from = c(0, 1),
#'   to = c(1, 2),
#'   weight = c(1, 1),
#'   destinations = 2,
#'   node_count = 4
#' )
#' @export
shortest_path <- function(from, to, weight, destinations, edge_index = NULL, node_count = NULL,
                          nearest = FALSE) {
  edge_index <- check_edges(from, to, weight, edge_index)
  if (!is.numeric(destinations)) {
    stop("`destinations` must be a numeric vector of node indices", call. = FALSE)
  }
  if (length(destinations) == 0L) {
    stop("`destinations` must name at least one destination node", call. = FALSE)
  }
  check_node_indices(from, "from")
  check_node_indices(to, "to")
  check_node_indices(destinations, "destinations")
  opts <- list(destinations = spec_array(as.double(destinations)))
  n_nodes <- max(from, to) + 1
  if (!is.null(node_count)) {
    if (!is.numeric(node_count) || length(node_count) != 1L || !is.finite(node_count) ||
        node_count < 1) {
      stop("`node_count` must be a single positive number", call. = FALSE)
    }
    n_nodes <- as.double(node_count)
    # A `node_count` below `max(from, to) + 1` cannot describe the edge list. The ported solver
    # raises the C# IndexOutOfRangeException message from inside itself when it reaches the
    # offending index, which is both late and unhelpful here, so reject it up front and name the
    # argument. This is deliberately STRICTER than the C# solver, whose bounds check is lazy: it
    # accepts a too-small count as long as no out-of-range index is ever reached (see
    # dijkstra.hpp note 9). That input is a graph the caller cannot have meant.
    if (n_nodes < max(from, to) + 1) {
      stop(sprintf(paste0("`node_count` must be at least %d, the number of nodes `from` and `to` ",
                          "describe; got %d"),
                   as.integer(max(from, to) + 1), as.integer(n_nodes)), call. = FALSE)
    }
    opts$node_count <- n_nodes
  }
  if (any(destinations >= n_nodes)) {
    stop(sprintf("`destinations` is out of range for a network of %d nodes", as.integer(n_nodes)),
         call. = FALSE)
  }
  if (!is.logical(nearest) || length(nearest) != 1L || is.na(nearest)) {
    stop("`nearest` must be TRUE or FALSE", call. = FALSE)
  }
  method <- if (nearest) "dijkstra_nearest" else "dijkstra"
  r <- toolbox_run(
    "network", method,
    list(from, to, weight, edge_index),
    opts
  )
  m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
  data.frame(
    next_node = as.integer(m[, 1]),
    edge_index = as.integer(m[, 2]),
    cost = m[, 3]
  )
}

#' Multi-source double-precision shortest distances on a CSR graph
#'
#' Mirrors the C# `Dijkstra.ShortestDistances` (Numerics v2.3.0): runs double-precision
#' multi-source Dijkstra forward over a directed graph in Compressed Sparse Row (CSR) format,
#' optionally bounded by a distance `limit` and optionally returning predecessor and nearest
#' source arrays.
#'
#' @details
#' Node indices (`to_node`, `sources`, `predecessor`, `nearest_source`) and `row_start` offsets
#' are 0-BASED in both R and Python, matching [shortest_path()]. Unreachable nodes (or nodes
#' beyond `limit`) carry `Inf` distance and `-1L` predecessor / nearest source.
#'
#' @param row_start integer vector of length `node_count + 1` giving the 0-based CSR row offsets.
#' @param to_node integer vector of 0-based destination node indices for each directed edge.
#' @param weight numeric vector of non-negative double-precision edge weights, same length as
#'   `to_node`.
#' @param node_count single non-negative integer number of nodes in the graph.
#' @param sources integer vector of 0-based source node indices.
#' @param limit optional maximum distance cutoff. `Inf` (the default) imposes no cutoff.
#' @param include_details logical; when `FALSE` (default), returns the numeric distance vector
#'   of length `node_count`; when `TRUE`, returns a data frame with columns `distance`,
#'   `predecessor`, and `nearest_source`.
#' @return a numeric vector of length `node_count`, or (when `include_details = TRUE`) a data
#'   frame with columns `distance` (numeric), `predecessor` (integer), and `nearest_source`
#'   (integer).
#' @seealso [shortest_path()].
#' @examples
#' # 0 -> 1 (weight 2), 1 -> 2 (weight 3), 0 -> 2 (weight 10)
#' shortest_distances(
#'   row_start = c(0, 2, 3, 3),
#'   to_node = c(1, 2, 2),
#'   weight = c(2, 10, 3),
#'   node_count = 3,
#'   sources = 0,
#'   include_details = TRUE
#' )
#' @export
shortest_distances <- function(row_start, to_node, weight, node_count, sources, limit = Inf,
                               include_details = FALSE) {
  if (!is.numeric(row_start) || !is.numeric(to_node) || !is.numeric(weight)) {
    stop("`row_start`, `to_node`, and `weight` must be numeric vectors", call. = FALSE)
  }
  if (!is.numeric(node_count) || length(node_count) != 1L || !is.finite(node_count)) {
    stop("`node_count` must be a single finite integer", call. = FALSE)
  }
  if (!is.numeric(sources)) {
    stop("`sources` must be numeric", call. = FALSE)
  }
  if (!is.numeric(limit) || length(limit) != 1L || is.na(limit)) {
    stop("`limit` must be a single number (or Inf)", call. = FALSE)
  }
  if (is.infinite(limit) && limit < 0) {
    stop("`limit` must be non-negative", call. = FALSE)
  }
  opts <- list(
    node_count = as.double(node_count),
    sources = spec_array(as.double(sources)),
    include_details = isTRUE(include_details)
  )
  if (is.finite(limit)) {
    opts$limit <- as.double(limit)
  }
  r <- toolbox_run(
    "network", "dijkstra_shortest_distances",
    list(as.double(row_start), as.double(to_node), as.double(weight)),
    opts
  )
  if (!isTRUE(include_details)) {
    return(r$values)
  }
  m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
  data.frame(
    distance = m[, 1],
    predecessor = as.integer(m[, 2]),
    nearest_source = as.integer(m[, 3])
  )
}

# The "hypothesis" toolbox group (P4 Task 3, completed in P5): the thirteen ported hypothesis
# tests over
# numerics/data/hypothesis_tests.hpp (a port of the C# `HypothesisTests` static class). Mirrors
# corehydropy's own hypothesis_test() verb; both packages share this signature and produce
# identical error text so a change here is not one-sided.

.hypothesis_methods <- c(
  "one_sample_t", "equal_variance_t", "unequal_variance_t", "paired_t", "f", "f_models",
  "jarque_bera", "wald_wolfowitz", "ljung_box", "mann_whitney", "mann_kendall", "linear_trend",
  "unimodality", "two_sample_ks", "hartigan_dip", "hartigan_dip_test"
)
.hypothesis_two_sample <- c(
  "equal_variance_t", "unequal_variance_t", "paired_t", "f", "mann_whitney", "two_sample_ks"
)

#' Hypothesis tests
#'
#' Mirrors the C# `HypothesisTests` static class: sixteen one- and two-sample parametric and
#' nonparametric hypothesis tests, reached through the shared `hypothesis` toolbox group. Most
#' methods return the 2-sided `p_value`; `"f_models"` returns `c(f_statistic =, p_value =)`;
#' `"two_sample_ks"` and `"hartigan_dip"` return `c(statistic =)` (the test statistic itself).
#'
#' @details
#' Argument use by method, and the C# guard each one inherits:
#' * `"one_sample_t"`: `x`, `population_mean` (default 0). Needs at least 2 observations.
#' * `"equal_variance_t"` / `"unequal_variance_t"`: `x`, `y`. `equal_variance_t` needs a
#'   combined length of at least 3; `unequal_variance_t` has no length guard (upstream has none
#'   either).
#' * `"paired_t"`: `x`, `y`, which must be the same length.
#' * `"f"`: `x`, `y`, each needing at least 2 observations.
#' * `"f_models"`: `sse_restricted`, `sse_full`, `df_restricted`, `df_full` (all required; `x`
#'   and `y` are ignored). `df_restricted` must differ from `df_full`, and `df_full` must be
#'   positive.
#' * `"jarque_bera"` / `"wald_wolfowitz"`: `x`. No length guard (`wald_wolfowitz` needs >= 3).
#' * `"ljung_box"`: `x`, `lag_max` (default `NULL`, meaning
#'   `floor(min(10 * log10(length(x)), length(x) - 1))`, the C# default rule).
#' * `"mann_whitney"`: `x`, `y`. `x` must be no longer than `y`, each must have more than 3
#'   observations, and the combined length must exceed 20.
#' * `"mann_kendall"`: `x`. Needs at least 10 observations.
#' * `"linear_trend"`: `x` (the sample), `index` (default `seq_along(x)`, i.e. `1:length(x)` --
#'   a VALUE the regression is fit against, not an index into `x`). `index` and `x` must be the
#'   same length.
#' * `"unimodality"`: `x`. Needs at least 10 observations. With `realizations = NULL` (the
#'   default), fits a 1-component and a 2-component Gaussian mixture model (seed 12345) and
#'   returns the asymptotic chi-square(3) likelihood-ratio p-value. Passing `realizations` (and
#'   optional `seed`, default `12345L`) runs the v2.3.0 parametric bootstrap unimodality test.
#' * `"two_sample_ks"`: `x`, `y` (both non-empty, finite, sorted ascending). Returns the
#'   two-sample Kolmogorov-Smirnov statistic \eqn{D}.
#' * `"hartigan_dip"`: `x` (finite). Returns Hartigan's dip statistic for unimodality.
#' * `"hartigan_dip_test"`: `x` (finite), with optional `realizations` (default `2000L`) and
#'   `seed` (default `12345L`). Returns the Monte Carlo p-value of Hartigan's dip test.
#'
#' @param x numeric vector: the sample (the two-sample methods' first sample, or the response
#'   series for `"linear_trend"`). Ignored for `"f_models"`.
#' @param y numeric vector, the second sample. Required for the two-sample methods listed above,
#'   and rejected (must be `NULL`) for every other method -- earlier versions silently discarded
#'   a `y` supplied to a one-sample method instead of raising.
#' @param method one of `"one_sample_t"`, `"equal_variance_t"`, `"unequal_variance_t"`,
#'   `"paired_t"`, `"f"`, `"f_models"`, `"jarque_bera"`, `"wald_wolfowitz"`, `"ljung_box"`,
#'   `"mann_whitney"`, `"mann_kendall"`, `"linear_trend"`, `"unimodality"`, `"two_sample_ks"`,
#'   `"hartigan_dip"`, `"hartigan_dip_test"`.
#' @param population_mean the hypothesized mean for `"one_sample_t"`. Default 0.
#' @param lag_max the max lag for `"ljung_box"`. Default `NULL` (use the C# default rule).
#' @param index the index (x-axis) vector for `"linear_trend"`. Default `NULL`, meaning
#'   `seq_along(x)`.
#' @param sse_restricted,sse_full,df_restricted,df_full the four `"f_models"` inputs: the
#'   restricted and full models' sum of squared errors and degrees of freedom.
#' @param realizations optional integer number of Monte Carlo / bootstrap realizations for
#'   `"hartigan_dip_test"` (defaults to `2000L` when `NULL`) or `"unimodality"` (`NULL` uses
#'   the asymptotic chi-square test; an integer switches to the parametric bootstrap).
#' @param seed optional integer PRNG seed for `"hartigan_dip_test"` and bootstrapped
#'   `"unimodality"` (defaults to `12345L` when `NULL`).
#' @return a named numeric vector: `p_value` for p-value methods, `c(f_statistic =, p_value =)`
#'   for `"f_models"`, and `c(statistic =)` for `"two_sample_ks"` and `"hartigan_dip"`.
#' @examples
#' hypothesis_test(c(4, 5, 5, 6, 9, 12, 13, 14, 14, 19, 22, 24, 25), method = "jarque_bera")
#' hypothesis_test(c(1, 2, 3, 4), c(1.5, 2.5, 3.5, 4.5), method = "two_sample_ks")
#' hypothesis_test(c(1, 1.1, 1.2, 5, 5.1, 5.2), method = "hartigan_dip")
#' @export
hypothesis_test <- function(x = NULL, y = NULL, method = "jarque_bera", population_mean = 0,
                            lag_max = NULL, index = NULL, sse_restricted = NULL, sse_full = NULL,
                            df_restricted = NULL, df_full = NULL, realizations = NULL,
                            seed = NULL) {
  if (!method %in% .hypothesis_methods) {
    stop(sprintf("`method` must be one of %s; got \"%s\"",
                 paste(sprintf("\"%s\"", .hypothesis_methods), collapse = ", "), method),
         call. = FALSE)
  }
  if (method %in% .hypothesis_two_sample && is.null(y)) {
    stop(sprintf("`y` is required for method \"%s\"", method), call. = FALSE)
  }
  # C2 (P4 whole-branch review): a one-sample method silently DISCARDED a non-NULL `y` --
  # `hypothesis_test(a, b)` at the default method equalled `hypothesis_test(a)`. Reject it
  # instead, the way R/callback.R:1028 rejects a delegate that does not belong to the chosen
  # sampler.
  if (!method %in% .hypothesis_two_sample && !is.null(y)) {
    stop(sprintf("`y` is not used by method \"%s\"; leave it NULL", method), call. = FALSE)
  }
  if (!method %in% c("unimodality", "hartigan_dip_test") &&
      (!is.null(realizations) || !is.null(seed))) {
    stop(sprintf("`realizations` and `seed` only apply to \"unimodality\" and \"hartigan_dip_test\"; got \"%s\"",
                 method), call. = FALSE)
  }
  if (identical(method, "unimodality") && is.null(realizations) && !is.null(seed)) {
    stop("`seed` is only used by method \"unimodality\" when `realizations` is also supplied",
         call. = FALSE)
  }

  if (identical(method, "f_models")) {
    if (is.null(sse_restricted) || is.null(sse_full) || is.null(df_restricted) || is.null(df_full)) {
      stop(paste0("`sse_restricted`, `sse_full`, `df_restricted`, and `df_full` are all ",
                  "required for method \"f_models\""), call. = FALSE)
    }
    r <- toolbox_run("hypothesis", "f_models", list(), list(
      sse_restricted = as.double(sse_restricted),
      sse_full = as.double(sse_full),
      df_restricted = as.double(df_restricted),
      df_full = as.double(df_full)
    ))
    return(stats::setNames(r$values, r$names))
  }

  if (identical(method, "linear_trend")) {
    idx <- if (is.null(index)) seq_along(x) else index
    r <- toolbox_run("hypothesis", "linear_trend", list(as.double(idx), as.double(x)))
    return(stats::setNames(r$values, "p_value"))
  }

  data <- if (method %in% .hypothesis_two_sample) {
    list(as.double(x), as.double(y))
  } else {
    list(as.double(x))
  }
  opts <- switch(method,
    one_sample_t = list(population_mean = as.double(population_mean)),
    ljung_box = list(lag_max = as.double(if (is.null(lag_max)) -1 else lag_max)),
    unimodality = {
      o <- list()
      if (!is.null(realizations)) o$realizations <- as.integer(realizations)
      if (!is.null(seed)) o$seed <- as.integer(seed)
      o
    },
    hartigan_dip_test = list(
      realizations = as.integer(if (is.null(realizations)) 2000L else realizations),
      seed = as.integer(if (is.null(seed)) 12345L else seed)
    ),
    list()
  )
  r <- toolbox_run("hypothesis", method, data, opts)
  label <- if (method %in% c("two_sample_ks", "hartigan_dip")) "statistic" else "p_value"
  stats::setNames(r$values, label)
}

# The "paired_data" toolbox group (P4 Task 10): OrderedPairedData/UncertainOrderedPairedData/
# LineSimplification (numerics/data/paired_data/, P4 Tasks 7-9), plus TabularFunction's
# tabular/tabular_inverse arm on the "functions" group. Every curve verb below reads the same
# strict_x/strict_y/order_x/order_y shape contract paired_data.hpp documents;
# curve_interpolate() additionally reads x_transform/y_transform. Only five verbs are exported --
# line_simplify, search, and is_valid are reachable through the fixture/oracle-gate surface but
# are not given an R-facing wrapper by this task.

# The order_x/order_y/x_transform/y_transform choices every curve verb below validates against,
# declared once. `"logarithmic"` (matching the C# enum member name `Transform.Logarithmic`) is
# this package's documented spelling; `"log"` is accepted as an equivalent alias (both parse to
# the same value core-side) so a value valid for interpolate()/interpolate_2d() is also valid
# here -- see the P4 whole-branch-review finding M2.
.paired_data_orders <- c("ascending", "descending", "none")
.paired_data_transforms <- c("none", "logarithmic", "log", "normal_z")
.paired_data_extrapolation <- c("none", "below", "above", "both")

# Internal: build a `distributions` list of corehydro_dist objects, recycling a single one across
# every `x`. Shared by uncertain_curve_sample() and tabular_function(), which use identical
# recycling and error text.
paired_data_distributions <- function(distributions, x) {
  if (inherits(distributions, "corehydro_dist")) distributions <- list(distributions)
  if (!is.list(distributions) || length(distributions) == 0L ||
      !all(vapply(distributions, inherits, logical(1), "corehydro_dist"))) {
    stop("`distributions` must be a corehydro_dist or a list of corehydro_dist objects",
         call. = FALSE)
  }
  if (length(distributions) == 1L && length(x) > 1L) {
    distributions <- rep(distributions, length(x))
  }
  if (length(distributions) != length(x)) {
    stop(sprintf("`distributions` must have length 1 or length(x) (%d); got %d",
                 length(x), length(distributions)), call. = FALSE)
  }
  spec_array(unname(distributions))
}

#' Interpolate a paired x-y curve
#'
#' Mirrors the C# `OrderedPairedData.GetYFromX`/`GetXFromY`: linear interpolation over a curve
#' that keeps itself sorted/validated against a caller-chosen monotonicity contract, with
#' optional per-axis transforms (log10 or the standard normal z-score) applied before/after
#' interpolation. Exactly one of `xout`/`yout` must be supplied.
#'
#' @param x,y numeric vectors of equal length (at least two), the curve's ordinates.
#' @param xout numeric vector of x positions to interpolate y at.
#' @param yout numeric vector of y positions to interpolate x at.
#' @param x_transform,y_transform one of `"none"` (default), `"logarithmic"` (also accepted as
#'   `"log"`), or `"normal_z"`.
#' @param extrapolation sides on which to extend the boundary segment: `"none"` (default),
#'   `"below"`, `"above"`, or `"both"`.
#' @param order_x,order_y one of `"ascending"` (default), `"descending"`, or `"none"`.
#' @param strict_x,strict_y require x/y to strictly increase/decrease (per `order_x`/`order_y`)
#'   between consecutive ordinates. Default `TRUE`.
#' @return a numeric vector, the same length as whichever of `xout`/`yout` was supplied.
#' @examples
#' curve_interpolate(c(50, 100, 150, 200, 250), c(100, 200, 300, 400, 500), xout = 75)
#' @export
curve_interpolate <- function(x, y, xout = NULL, yout = NULL,
                              x_transform = "none", y_transform = "none",
                              extrapolation = "none",
                              order_x = "ascending", order_y = "ascending",
                              strict_x = TRUE, strict_y = TRUE) {
  check_pair(x, y)
  if (is.null(xout) == is.null(yout)) {
    stop("exactly one of `xout` or `yout` must be supplied", call. = FALSE)
  }
  # check_choice() rather than match.arg(): see R/fit.R:22 and the P4 whole-branch-review
  # finding M3 -- match.arg's prefix matching would silently accept "log" as a prefix of
  # "logarithmic" rather than the (also valid) full "log" token, and would accept ANY
  # unambiguous prefix Python does not.
  x_transform <- check_choice(x_transform, .paired_data_transforms, "x_transform")
  y_transform <- check_choice(y_transform, .paired_data_transforms, "y_transform")
  extrapolation <- check_choice(extrapolation, .paired_data_extrapolation, "extrapolation")
  order_x <- check_choice(order_x, .paired_data_orders, "order_x")
  order_y <- check_choice(order_y, .paired_data_orders, "order_y")
  opts <- list(strict_x = isTRUE(strict_x), strict_y = isTRUE(strict_y),
               order_x = order_x, order_y = order_y,
               x_transform = x_transform, y_transform = y_transform,
               extrapolation = extrapolation)
  if (!is.null(xout)) {
    if (!is.numeric(xout)) {
      stop("`xout` must be numeric", call. = FALSE)
    }
    toolbox_run("paired_data", "interpolate_y", list(x, y, xout), opts)$values
  } else {
    if (!is.numeric(yout)) {
      stop("`yout` must be numeric", call. = FALSE)
    }
    toolbox_run("paired_data", "interpolate_x", list(x, y, yout), opts)$values
  }
}

#' Area under a paired x-y curve
#'
#' Mirrors the C# `OrderedPairedData.TrapezoidalAreaUnderY`/`TrapezoidalAreaUnderX`: the
#' trapezoidal-rule area between the curve and the x-axis (`under = "y"`) or the y-axis
#' (`under = "x"`). Requires x (for `under = "y"`) or y (for `under = "x"`) to be sorted
#' ascending or descending -- `order_x`/`order_y = "none"` raises the same error the C# method
#' does.
#'
#' @inheritParams curve_interpolate
#' @param under one of `"y"` (default, area under the curve against the x-axis) or `"x"` (area
#'   against the y-axis).
#' @return a single number.
#' @examples
#' curve_area(c(1, 2, 3, 4), c(1, 4, 9, 16))
#' @export
curve_area <- function(x, y, under = "y",
                       order_x = "ascending", order_y = "ascending",
                       strict_x = TRUE, strict_y = TRUE) {
  check_pair(x, y)
  under <- check_choice(under, c("y", "x"), "under")
  order_x <- check_choice(order_x, .paired_data_orders, "order_x")
  order_y <- check_choice(order_y, .paired_data_orders, "order_y")
  opts <- list(strict_x = isTRUE(strict_x), strict_y = isTRUE(strict_y),
               order_x = order_x, order_y = order_y)
  method <- if (identical(under, "y")) "area_under_y" else "area_under_x"
  toolbox_run("paired_data", method, list(x, y), opts)$values[[1]]
}

#' Simplify a paired x-y curve
#'
#' Mirrors the C# `OrderedPairedData`'s three curve-simplification algorithms: Douglas-Peucker
#' (`method = "rdp"`, needs `tolerance`), Visvalingam-Whyatt (`method = "visvalingam"`, needs
#' `num_to_keep`), and Lang (`method = "lang"`, needs `tolerance` and `look_ahead`). NOTE: unlike
#' `rdp`/`visvalingam`, which always keep the curve's first and last point, `lang` does not
#' force-keep the trailing point -- a real, verified-against-the-real-C#-library upstream
#' behavior (see `ordered_paired_data.hpp`'s sixth transcription note), not a port bug.
#'
#' @inheritParams curve_interpolate
#' @param method one of `"rdp"` (default), `"visvalingam"`, or `"lang"`.
#' @param tolerance perpendicular-distance tolerance; required for `method` `"rdp"` or `"lang"`.
#' @param num_to_keep number of points to keep; required for `method = "visvalingam"`, and must be
#'   at least 2 (the algorithm always keeps the curve's first and last point, and needs at least
#'   3 ordinates to triangulate at every intermediate step).
#' @param look_ahead the Lang algorithm's look-ahead window; required for `method = "lang"`.
#' @return a data frame with columns `x` and `y`.
#' @examples
#' x <- c(0, 1.57, 3.14, 4.71, 6.28)
#' y <- c(0, 1, 0, -1, 0)
#' curve_simplify(x, y, method = "rdp", tolerance = 0.01, strict_y = FALSE, order_y = "none")
#' @export
curve_simplify <- function(x, y, method = "rdp", tolerance = NULL, num_to_keep = NULL,
                           look_ahead = NULL,
                           order_x = "ascending", order_y = "ascending",
                           strict_x = TRUE, strict_y = TRUE) {
  check_pair(x, y)
  if (!method %in% c("rdp", "visvalingam", "lang")) {
    stop(sprintf("`method` must be one of \"rdp\", \"visvalingam\", \"lang\"; got \"%s\"", method),
         call. = FALSE)
  }
  order_x <- check_choice(order_x, .paired_data_orders, "order_x")
  order_y <- check_choice(order_y, .paired_data_orders, "order_y")
  opts <- list(strict_x = isTRUE(strict_x), strict_y = isTRUE(strict_y),
               order_x = order_x, order_y = order_y, algorithm = method)
  if (identical(method, "rdp")) {
    if (is.null(tolerance)) {
      stop("`tolerance` is required when method = \"rdp\"", call. = FALSE)
    }
    opts$tolerance <- as.double(tolerance)
  } else if (identical(method, "visvalingam")) {
    if (is.null(num_to_keep)) {
      stop("`num_to_keep` is required when method = \"visvalingam\"", call. = FALSE)
    }
    # Visvalingam-Whyatt always keeps the curve's first and last point, so it needs at least
    # 3 ordinates to triangulate; below that the C++ layer throws (matching the C# List<T>
    # indexer's ArgumentOutOfRangeException) rather than reading out of bounds. Checked here too
    # so the caller gets one clear message instead of the runner's internal one.
    if (!is.numeric(num_to_keep) || length(num_to_keep) != 1L || !is.finite(num_to_keep) ||
        num_to_keep < 2) {
      stop("`num_to_keep` must be a single integer of at least 2", call. = FALSE)
    }
    opts$num_to_keep <- as.integer(num_to_keep)
  } else {
    if (is.null(tolerance) || is.null(look_ahead)) {
      stop("`tolerance` and `look_ahead` are both required when method = \"lang\"", call. = FALSE)
    }
    opts$tolerance <- as.double(tolerance)
    opts$look_ahead <- as.integer(look_ahead)
  }
  r <- toolbox_run("paired_data", "simplify", list(x, y), opts)
  m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
  data.frame(x = m[, 1], y = m[, 2])
}

#' Sample an uncertain paired curve
#'
#' Mirrors the C# `UncertainOrderedPairedData.CurveSample()`/`CurveSample(double)`: collapses a
#' curve whose Y-coordinate is a whole distribution at each x down to a plain x-y curve, either
#' at the distributions' means (`probability = NULL`, the default) or at a shared quantile
#' (`probability` in `[0, 1]`).
#'
#' @param x numeric vector of x positions, at least one element.
#' @param distributions a [distribution()] object, or a list of them the same length as `x` --
#'   one distribution per x position. A single distribution is recycled across every `x`.
#' @param probability quantile in `[0, 1]` to sample at; `NULL` (default) samples the mean.
#'   Values outside `[0, 1]` are rejected -- the underlying C# `CurveSample(double)` silently
#'   clamps them instead, so this range check is enforced here rather than core-side.
#' @param order_x,order_y one of `"ascending"` (default), `"descending"`, or `"none"`.
#' @param strict_x,strict_y require x/y to strictly increase/decrease (per `order_x`/`order_y`)
#'   between consecutive ordinates. Default `TRUE`.
#' @return a data frame with columns `x` and `y`.
#' @examples
#' x <- c(1, 2, 3, 5)
#' d <- list(distribution("Triangular", c(1, 2, 3)), distribution("Triangular", c(2, 4, 5)),
#'           distribution("Triangular", c(6, 8, 12)), distribution("Triangular", c(13, 19, 20)))
#' uncertain_curve_sample(x, d, probability = 0.5)
#' @export
uncertain_curve_sample <- function(x, distributions, probability = NULL,
                                   order_x = "ascending", order_y = "ascending",
                                   strict_x = TRUE, strict_y = TRUE) {
  if (!is.numeric(x) || length(x) == 0L) {
    stop("`x` must be a non-empty numeric vector", call. = FALSE)
  }
  distributions <- paired_data_distributions(distributions, x)
  order_x <- check_choice(order_x, .paired_data_orders, "order_x")
  order_y <- check_choice(order_y, .paired_data_orders, "order_y")
  opts <- list(strict_x = isTRUE(strict_x), strict_y = isTRUE(strict_y),
               order_x = order_x, order_y = order_y, distributions = distributions)
  if (!is.null(probability)) {
    # C3 (P4 whole-branch review): the core clamp (uncertain_ordered_paired_data.hpp) is a
    # faithful port of C# CurveSample(double), which silently clamps an out-of-range quantile
    # instead of raising -- `probability = 50` silently returned the 100% quantile. That core
    # behavior is untouched; this host-layer range check is what actually rejects the mistake.
    if (!is.numeric(probability) || length(probability) != 1L || !is.finite(probability) ||
        probability < 0 || probability > 1) {
      stop("`probability` must be a single number in [0, 1]", call. = FALSE)
    }
    opts$probability <- as.double(probability)
  }
  r <- toolbox_run("paired_data", "curve_sample", list(x), opts)
  m <- matrix(r$values, nrow = r$dims[[1]], ncol = r$dims[[2]], byrow = TRUE)
  data.frame(x = m[, 1], y = m[, 2])
}

#' Evaluate a tabular function
#'
#' Mirrors the C# `TabularFunction`: builds an uncertain paired curve from `x` and
#' `distributions`, samples it once (the mean curve, or `confidence_level` if given), and
#' evaluates `Function()`/`InverseFunction()` at `at`. Unlike [curve_interpolate()] and friends,
#' the underlying curve's shape contract is not configurable here -- `TabularFunction` is always
#' built strict, ascending on both axes, matching every use in the ported C# test suite.
#'
#' @param x numeric vector, the curve's x positions, at least one element.
#' @param distributions a [distribution()] object, or a list of them the same length as `x` --
#'   one distribution per x position. A single distribution is recycled across every `x`.
#' @param at numeric vector of points to evaluate at (or, when `inverse = TRUE`, points to
#'   evaluate the inverse function at).
#' @param inverse if `TRUE`, evaluates `InverseFunction()` instead of `Function()`.
#' @param x_transform,y_transform one of `"none"` (default), `"logarithmic"` (also accepted as
#'   `"log"`), or `"normal_z"`.
#' @param extrapolation sides on which to extend the boundary segment: `"none"` (default),
#'   `"below"`, `"above"`, or `"both"`.
#' @param confidence_level quantile in `[0, 1]` to sample the curve at; `NULL` (default) samples
#'   the mean.
#' @param allow_negative_y_values allow a negative or `NaN` result to pass through unmodified,
#'   rather than clamping it to `0`. Default `FALSE` (clamp), matching every use in the ported
#'   C# test suite -- the C# class default is `TRUE`.
#' @return a numeric vector, the same length as `at`.
#' @examples
#' x <- c(50, 100, 150, 200, 250)
#' d <- lapply(c(100, 200, 300, 400, 500), function(v) distribution("Deterministic", v))
#' tabular_function(x, d, at = 50, x_transform = "logarithmic")
#' @export
tabular_function <- function(x, distributions, at, inverse = FALSE,
                             x_transform = "none", y_transform = "none",
                             extrapolation = "none",
                             confidence_level = NULL, allow_negative_y_values = FALSE) {
  if (!is.numeric(x) || length(x) == 0L) {
    stop("`x` must be a non-empty numeric vector", call. = FALSE)
  }
  distributions <- paired_data_distributions(distributions, x)
  if (!is.numeric(at) || length(at) == 0L) {
    stop("`at` must be a non-empty numeric vector", call. = FALSE)
  }
  x_transform <- check_choice(x_transform, .paired_data_transforms, "x_transform")
  y_transform <- check_choice(y_transform, .paired_data_transforms, "y_transform")
  extrapolation <- check_choice(extrapolation, .paired_data_extrapolation, "extrapolation")
  opts <- list(x = spec_array(as.double(x)), distributions = distributions,
               x_transform = x_transform, y_transform = y_transform,
               extrapolation = extrapolation,
               allow_negative_y_values = isTRUE(allow_negative_y_values))
  if (!is.null(confidence_level)) opts$confidence_level <- as.double(confidence_level)
  method <- if (isTRUE(inverse)) "tabular_inverse" else "tabular"
  toolbox_run("functions", method, list(at), opts)$values
}
