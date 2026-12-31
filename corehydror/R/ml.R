# The "ml" toolbox group (P5): the whole ported Numerics.MachineLearning namespace -- five
# supervised learners and three unsupervised ones -- over
# core/include/corehydro/numerics/support/toolbox/ml.hpp. Its own file rather than an addition to
# R/toolbox.R for the same reason regression.R is separate: these eight verbs share a matrix
# input contract and a set of helpers that no other toolbox verb uses.
#
# Mirrors corehydropy's own ml module; both packages share every signature, default and error
# message, so a change here is not one-sided.

# Internal: coerce a predictor argument to a matrix and flatten it ROW-MAJOR, which is the layout
# the shared runner assumes (see ml.hpp's file header). R is column-major, so `t(x)` is the
# transpose that produces it -- exactly what linear_regression() does for the same reason.
ml_matrix <- function(x, arg = "x") {
  if (is.data.frame(x)) x <- as.matrix(x)
  # Check BEFORE coercing: `as.double()` on a character vector returns NAs with a warning rather
  # than erroring, so coercing first would let `ml_matrix(letters)` through as an all-NA numeric
  # matrix -- while numpy's `asarray(..., dtype=float)` raises on the Python side. Checking first
  # keeps the two languages' behaviour identical, which is the point of these paired verbs.
  if (!is.numeric(x)) {
    stop(sprintf("`%s` must be numeric", arg), call. = FALSE)
  }
  # Reject three or more dimensions rather than silently flattening them into one column, which
  # is what `matrix(as.double(x), ncol = 1)` would do. numpy rejects the same shape.
  if (length(dim(x)) > 2L) {
    stop(sprintf("`%s` must be one- or two-dimensional", arg), call. = FALSE)
  }
  if (!is.matrix(x)) x <- matrix(as.double(x), ncol = 1L)
  storage.mode(x) <- "double"
  x
}

ml_flat <- function(x) as.double(t(x))

# Internal: the shared validation every supervised verb performs.
ml_check_xy <- function(x, y) {
  if (!is.numeric(y) || length(y) != nrow(x)) {
    stop(sprintf(
      "`y` must be numeric with one value per row of `x`; got %d and %d",
      length(y), nrow(x)
    ), call. = FALSE)
  }
  invisible(NULL)
}

# Internal: validate and flatten `newdata` against a training matrix's column count.
ml_newdata <- function(newdata, x) {
  nd <- ml_matrix(newdata, "newdata")
  if (ncol(nd) != ncol(x)) {
    stop(sprintf(
      "`newdata` must have the same number of columns as `x`; got %d and %d",
      ncol(nd), ncol(x)
    ), call. = FALSE)
  }
  nd
}

# Internal: reshape a runner result carrying `dims` back into an R matrix. The runner flattens
# row-major; `byrow = TRUE` undoes it.
ml_reshape <- function(r) {
  matrix(r$values, nrow = r$dims[1], ncol = r$dims[2], byrow = TRUE)
}

# Internal: resolve a positive integer PRNG seed shared across multi-call stateless ML verbs.
# Passing seed <= 0 (including NULL -> -1) to separate toolbox_run() calls would invoke C++'s
# clock-seeded MersenneTwister with a different counter on each call, returning means/labels/
# sigmas from independent fits. Drawing ONE positive seed up front keeps every field from the
# same fit while preserving clock-seeded randomness when seed is NULL or <= 0.
ml_resolve_seed <- function(seed, allow_zero_deterministic = FALSE) {
  if (is.null(seed)) {
    return(sample.int(.Machine$integer.max, 1L))
  }
  if (!is.numeric(seed) || length(seed) != 1L || is.na(seed) || !is.finite(seed) ||
      seed != trunc(seed) || abs(seed) > .Machine$integer.max) {
    stop("`seed` must be a single 32-bit whole number or NULL", call. = FALSE)
  }
  s <- as.integer(seed)
  if (!isTRUE(allow_zero_deterministic) && s <= 0L) {
    sample.int(.Machine$integer.max, 1L)
  } else {
    s
  }
}

#' k-means clustering
#'
#' Mirrors the C# `KMeans` class: partitions the rows of `x` into `k` clusters, each row
#' belonging to the cluster with the nearest centroid. Initialization is k-means++ by default.
#'
#' @details
#' Two details inherited from upstream are worth knowing:
#' * `labels` are 0-BASED in both R and Python, matching the library's own indexing (the same
#'   choice [shortest_path()] made for node indices). Add 1 before using them to subset an R
#'   object.
#' * `k` must be between 1 and `nrow(x)`. Empty clusters are relocated to distinct farthest
#'   observations, and a one-cluster fit reports the sample mean.
#'
#' @param x a numeric matrix or data frame with one row per observation, or a numeric vector for
#'   a single feature.
#' @param k the number of clusters.
#' @param seed integer PRNG seed. `NULL` (the default) uses the computer clock, so the fit is not
#'   reproducible; supply a seed for a reproducible fit.
#' @param kmeans_plus_plus use k-means++ initialization (the default) rather than a uniform draw.
#' @param max_iterations the iteration cap. Default 1000.
#' @return a list with `means` (a `k` by `ncol(x)` matrix of cluster centroids), `labels` (a
#'   0-based integer vector, one per row of `x`), and `iterations`.
#' @seealso [ml_gaussian_mixture()] for a covariance-aware generalization.
#' @examples
#' x <- cbind(c(1, 1.2, 0.8, 8, 8.3, 7.9), c(2, 2.1, 1.9, 9, 9.2, 8.8))
#' fit <- ml_kmeans(x, k = 2, seed = 12345)
#' fit$means
#' @export
ml_kmeans <- function(x, k, seed = NULL, kmeans_plus_plus = TRUE, max_iterations = 1000) {
  x <- ml_matrix(x)
  opts <- list(
    rows = nrow(x), columns = ncol(x), k = as.integer(k),
    seed = ml_resolve_seed(seed),
    kmeans_plus_plus = isTRUE(kmeans_plus_plus),
    max_iterations = as.integer(max_iterations)
  )
  flat <- list(ml_flat(x))
  list(
    means = ml_reshape(toolbox_run("ml", "kmeans_means", flat, opts)),
    labels = as.integer(toolbox_run("ml", "kmeans_labels", flat, opts)$values),
    iterations = as.integer(toolbox_run("ml", "kmeans_iterations", flat, opts)$values[1])
  )
}

#' Gaussian mixture model
#'
#' Mirrors the C# `GaussianMixtureModel` class: fits a mixture of `k` multivariate normals by
#' expectation-maximization, initialized from a k-means fit. It generalizes [ml_kmeans()] by
#' carrying a full covariance per component rather than only a centre.
#'
#' @details
#' `labels` are 0-BASED, as in [ml_kmeans()]. `log_likelihood` is the full normalized mixture log
#' likelihood from the latest expectation step, including when the fit reaches `max_iterations`.
#'
#' @param x a numeric matrix or data frame with one row per observation, or a numeric vector.
#' @param k the number of mixture components.
#' @param seed integer PRNG seed; `NULL` (the default) uses the computer clock.
#' @param kmeans_plus_plus use k-means++ initialization for the starting fit. Default `TRUE`.
#' @param max_iterations the EM iteration cap. Default 1000.
#' @param tolerance the relative convergence tolerance on the log-likelihood. Default 1e-8.
#' @return a list with `means` (`k` by `ncol(x)`), `sigmas` (a length-`k` list of
#'   `ncol(x)` by `ncol(x)` covariance matrices), `weights`, `labels` (0-based),
#'   `log_likelihood`, and `iterations`.
#' @examples
#' x <- c(1, 1.2, 0.9, 1.1, 1.05, 8, 8.3, 7.9, 8.1, 8.2, 1.0, 8.0)
#' fit <- ml_gaussian_mixture(x, k = 2, seed = 12345)
#' round(fit$weights, 3)
#' @export
ml_gaussian_mixture <- function(x, k, seed = NULL, kmeans_plus_plus = TRUE,
                                max_iterations = 1000, tolerance = 1e-8) {
  x <- ml_matrix(x)
  opts <- list(
    rows = nrow(x), columns = ncol(x), k = as.integer(k),
    seed = ml_resolve_seed(seed),
    kmeans_plus_plus = isTRUE(kmeans_plus_plus),
    max_iterations = as.integer(max_iterations),
    tolerance = as.double(tolerance)
  )
  flat <- list(ml_flat(x))
  stacked <- ml_reshape(toolbox_run("ml", "gmm_sigmas", flat, opts))
  p <- ncol(x)
  sigmas <- lapply(seq_len(k), function(i) stacked[((i - 1L) * p + 1L):(i * p), , drop = FALSE])
  list(
    means = ml_reshape(toolbox_run("ml", "gmm_means", flat, opts)),
    sigmas = sigmas,
    weights = toolbox_run("ml", "gmm_weights", flat, opts)$values,
    labels = as.integer(toolbox_run("ml", "gmm_labels", flat, opts)$values),
    log_likelihood = toolbox_run("ml", "gmm_log_likelihood", flat, opts)$values[1],
    iterations = as.integer(toolbox_run("ml", "gmm_iterations", flat, opts)$values[1])
  )
}

#' Jenks natural breaks classification
#'
#' Mirrors the C# `JenksNaturalBreaks` class: partitions a one-dimensional sample into
#' `n_clusters` classes minimizing the within-class sum of squared deviations.
#'
#' @details
#' Upstream fails on fully degenerate input: if every value of `x` is identical, the underlying
#' algorithm computes a negative class boundary and errors. Any spread at all is fine, including
#' heavily tied data.
#'
#' @param x a numeric vector to classify.
#' @param n_clusters the number of classes. Must be at least 1 and no more than `length(x)`.
#' @param is_data_sorted set `TRUE` to skip the internal sort when `x` is already ascending.
#' @return a list with `breaks` (each class's maximum value), `clusters` (an `n_clusters` by 8
#'   matrix with columns `start_index`, `end_index`, `count`, `min`, `max`, `sum`, `average`,
#'   `variance`; the two index columns are 0-based positions into the SORTED data), and `gvf`,
#'   the goodness-of-variance-fit measure, which approaches 1 for a better fit.
#' @examples
#' x <- c(1, 1.2, 1.4, 8, 8.3, 8.6, 30, 31, 32)
#' ml_jenks_breaks(x, n_clusters = 3)$breaks
#' @export
ml_jenks_breaks <- function(x, n_clusters, is_data_sorted = FALSE) {
  if (!is.numeric(x)) {
    stop("`x` must be numeric", call. = FALSE)
  }
  opts <- list(n_clusters = as.integer(n_clusters), is_data_sorted = isTRUE(is_data_sorted))
  data <- list(as.double(x))
  clusters <- ml_reshape(toolbox_run("ml", "jenks_clusters", data, opts))
  colnames(clusters) <- c(
    "start_index", "end_index", "count", "min", "max", "sum", "average", "variance"
  )
  list(
    breaks = toolbox_run("ml", "jenks_breaks", data, opts)$values,
    clusters = clusters,
    gvf = toolbox_run("ml", "jenks_gvf", data, opts)$values[1]
  )
}

#' Decision tree regression or classification
#'
#' Mirrors the C# `DecisionTree` class: recursively splits the training data on the feature and
#' threshold that most reduce variance (regression) or most increase information gain
#' (classification), then predicts by walking a new observation down the tree.
#'
#' @details
#' Pure nodes stop in both regression and classification. `minimum_split_size` and `max_depth`
#' provide additional controls over tree size.
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation.
#' @param y the training response, one value per row of `x`.
#' @param newdata predictors to predict for, with the same number of columns as `x`.
#' @param seed integer PRNG seed for the random feature subsets; `NULL` uses the computer clock.
#' @param regression `TRUE` (the default) fits a regression tree; `FALSE` a classifier.
#' @param features the number of random features to consider at each split. `NULL` (the default)
#'   uses the library's own `max(1, ncol(x) - 1)`.
#' @param minimum_split_size the smallest node the tree will split. Default 2.
#' @param max_depth the recursion cap. Default 100.
#' @return a numeric vector of predictions, one per row of `newdata`.
#' @seealso [ml_random_forest()], which averages many bootstrapped trees.
#' @examples
#' x <- c(1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105)
#' y <- c(10, 10, 10, 10, 10, 10, 100, 100, 100, 100, 100, 100)
#' ml_decision_tree(x, y, newdata = c(3, 104), seed = 7)
#' @export
ml_decision_tree <- function(x, y, newdata, seed = NULL, regression = TRUE, features = NULL,
                             minimum_split_size = 2, max_depth = 100) {
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  nd <- ml_newdata(newdata, x)
  opts <- list(
    rows = nrow(x), columns = ncol(x), predict_rows = nrow(nd),
    seed = as.integer(if (is.null(seed)) -1L else seed),
    is_regression = isTRUE(regression),
    minimum_split_size = as.integer(minimum_split_size),
    max_depth = as.integer(max_depth)
  )
  if (!is.null(features)) opts$features <- as.integer(features)
  toolbox_run("ml", "decision_tree_predict",
              list(ml_flat(x), as.double(y), ml_flat(nd)), opts)$values
}

#' Random forest regression or classification
#'
#' Mirrors the C# `RandomForest` class: fits `number_of_trees` decision trees on bootstrap
#' resamples of the training data and reports the spread of their predictions as an interval.
#'
#' @details
#' Training cost is linear in `number_of_trees`, and the library's default of 1000 is the knob to
#' turn if a call is slow -- a few dozen trees is usually enough to see the shape of the answer.
#' A seeded run is bit-identical between R and Python, because the whole computation lives in the
#' shared compiled core.
#'
#' For a classifier every column is floored to an integer class label, including `mean`.
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation.
#' @param y the training response, one value per row of `x`.
#' @param newdata predictors to predict for, with the same number of columns as `x`.
#' @param seed integer PRNG seed; `NULL` uses the computer clock.
#' @param regression `TRUE` (the default) fits regression trees; `FALSE` classifiers.
#' @param features the number of random features per split. `NULL` uses `max(1, ncol(x) - 1)`.
#' @param minimum_split_size the smallest node a tree will split. Default 2.
#' @param max_depth the recursion cap. Default 100.
#' @param number_of_trees how many trees to grow. Default 1000.
#' @param alpha the interval level: 0.1 (the default) gives a 90% interval.
#' @return a matrix with one row per row of `newdata` and columns `lower`, `median`, `upper`,
#'   `mean`.
#' @examples
#' x <- c(1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105)
#' y <- c(10, 11, 10, 11, 10, 11, 100, 101, 100, 101, 100, 101)
#' ml_random_forest(x, y, newdata = c(3, 104), seed = 42, number_of_trees = 25)
#' @export
ml_random_forest <- function(x, y, newdata, seed = NULL, regression = TRUE, features = NULL,
                             minimum_split_size = 2, max_depth = 100, number_of_trees = 1000,
                             alpha = 0.1) {
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  nd <- ml_newdata(newdata, x)
  opts <- list(
    rows = nrow(x), columns = ncol(x), predict_rows = nrow(nd),
    seed = as.integer(if (is.null(seed)) -1L else seed),
    is_regression = isTRUE(regression),
    minimum_split_size = as.integer(minimum_split_size),
    max_depth = as.integer(max_depth),
    number_of_trees = as.integer(number_of_trees),
    alpha = as.double(alpha)
  )
  if (!is.null(features)) opts$features <- as.integer(features)
  r <- toolbox_run("ml", "random_forest_predict",
                   list(ml_flat(x), as.double(y), ml_flat(nd)), opts)
  out <- ml_reshape(r)
  colnames(out) <- r$names
  out
}

#' k-nearest-neighbors regression or classification
#'
#' Mirrors the C# `KNearestNeighbors` class: predicts from the `k` training rows closest to each
#' new observation -- an inverse-squared-distance weighted average of their responses for
#' regression, or their most common response for classification.
#' Exact distance ties are resolved by the lowest training-row index.
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation.
#' @param y the training response, one value per row of `x`.
#' @param newdata predictors to predict for, with the same number of columns as `x`.
#' @param k the number of neighbors.
#' @param regression `TRUE` (the default) for a weighted average; `FALSE` for the modal class.
#' @param what which result to return: `"prediction"` (the default), `"neighbors"` (the indices
#'   of each new observation's neighbors), `"bootstrap"` (a prediction from one bootstrap
#'   resample of the training data), or `"intervals"` (bootstrapped prediction intervals).
#' @param seed integer PRNG seed, used by `"bootstrap"` and `"intervals"`; `NULL` uses the clock.
#' @param realizations the number of bootstrap resamples for `"intervals"`. Default 1000.
#' @param alpha the interval level for `"intervals"`: 0.1 (the default) gives a 90% interval.
#' @return for `"prediction"` and `"bootstrap"`, a numeric vector; for `"neighbors"`, a matrix of
#'   0-BASED training-row indices with one row per row of `newdata` and `k` columns; for
#'   `"intervals"`, a matrix with columns `lower`, `median`, `upper`, `mean`. Note `"intervals"`
#'   always reports percentiles, even for a classifier -- upstream has no classification branch
#'   there.
#' @examples
#' x <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
#' y <- c(10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
#' ml_knn(x, y, newdata = 4.5, k = 2)
#' @export
ml_knn <- function(x, y, newdata, k, regression = TRUE,
                   what = c("prediction", "neighbors", "bootstrap", "intervals"),
                   seed = NULL, realizations = 1000, alpha = 0.1) {
  what <- check_choice(what[1], c("prediction", "neighbors", "bootstrap", "intervals"), "what")
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  nd <- ml_newdata(newdata, x)
  opts <- list(
    rows = nrow(x), columns = ncol(x), predict_rows = nrow(nd), k = as.integer(k),
    is_regression = isTRUE(regression),
    seed = as.integer(if (is.null(seed)) -1L else seed),
    realizations = as.integer(realizations), alpha = as.double(alpha)
  )
  data <- list(ml_flat(x), as.double(y), ml_flat(nd))
  method <- switch(what,
    prediction = "knn_predict",
    neighbors = "knn_neighbors",
    bootstrap = "knn_bootstrap_predict",
    intervals = "knn_prediction_intervals"
  )
  r <- toolbox_run("ml", method, data, opts)
  if (identical(what, "neighbors")) {
    out <- ml_reshape(r)
    storage.mode(out) <- "integer"
    return(out)
  }
  if (identical(what, "intervals")) {
    out <- ml_reshape(r)
    colnames(out) <- r$names
    return(out)
  }
  r$values
}

#' Gaussian naive Bayes classification
#'
#' Mirrors the C# `NaiveBayes` class: assumes each feature is normally distributed given the
#' class and independent of the other features, then assigns each new observation the class with
#' the highest posterior probability.
#'
#' @details
#' `classes` follows the order the class labels FIRST APPEAR in `y`, not sorted order, and every
#' per-class row of `means`, `standard_deviations` and `priors` is indexed to match. A class with
#' a single member gets a standard deviation of 1e-6 rather than 0.
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation.
#' @param y the training class labels, one per row of `x`.
#' @param newdata predictors to classify, with the same number of columns as `x`. `NULL` (the
#'   default) trains without predicting.
#' @return a list with `classes`, `means` and `standard_deviations` (both one row per class and
#'   one column per feature), `priors`, and -- when `newdata` is supplied -- `prediction`, the
#'   predicted class label for each row of `newdata`.
#' @examples
#' x <- c(1, 1.1, 0.9, 1.2, 1.05, 5, 5.1, 4.9, 5.2, 5.05)
#' y <- c(0, 0, 0, 0, 0, 1, 1, 1, 1, 1)
#' ml_naive_bayes(x, y, newdata = c(1.0, 5.0))$prediction
#' @export
ml_naive_bayes <- function(x, y, newdata = NULL) {
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  opts <- list(rows = nrow(x), columns = ncol(x))
  data <- list(ml_flat(x), as.double(y))
  out <- list(
    classes = toolbox_run("ml", "naive_bayes_classes", data, opts)$values,
    means = ml_reshape(toolbox_run("ml", "naive_bayes_means", data, opts)),
    standard_deviations = ml_reshape(toolbox_run("ml", "naive_bayes_sds", data, opts)),
    priors = toolbox_run("ml", "naive_bayes_priors", data, opts)$values
  )
  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, x)
    opts$predict_rows <- nrow(nd)
    out$prediction <- toolbox_run("ml", "naive_bayes_predict",
                                  list(ml_flat(x), as.double(y), ml_flat(nd)), opts)$values
  }
  out
}

# The five GLM families, which are the five LinkFunctionType members GeneralizedLinearModel
# implements a log-likelihood for. The other two link types the Numerics link layer offers
# (yeo_johnson, fisher_z) have no GLM family and are rejected by name rather than failing inside
# the first likelihood evaluation.
kGlmLinks <- c("identity", "log", "logit", "probit", "complementary_log_log")
kGlmLocalMethods <- c("nelder_mead", "bfgs", "powell", "adam", "gradient_descent")

#' Generalized linear model
#'
#' Mirrors the C# `GeneralizedLinearModel` class: fits a linear predictor mapped to the response
#' scale by a link function, by maximizing the family log-likelihood with a local optimizer.
#'
#' @details
#' The `link` selects the family as well as the transform: `"identity"` is Normal, `"log"` is
#' Poisson, and `"logit"`, `"probit"` and `"complementary_log_log"` are Binomial.
#'
#' `local_method` accepts all five optimizers here, unlike [optim_minimize()]'s `local_method`
#' argument (which takes three) -- the two upstream classes construct different sets, and this
#' surface follows each one rather than imposing a single list.
#'
#' @param x a numeric matrix or data frame of predictors, one row per observation.
#' @param y the response, one value per row of `x`.
#' @param intercept fit an intercept term. Default `TRUE`.
#' @param link one of `"identity"`, `"log"`, `"logit"`, `"probit"`,
#'   `"complementary_log_log"`.
#' @param local_method the optimizer: one of `"nelder_mead"` (the default), `"bfgs"`, `"powell"`,
#'   `"adam"`, `"gradient_descent"`.
#' @param robust_se use the sandwich (heteroskedasticity-consistent) covariance rather than the
#'   delta-method one. Changes the standard errors, not the coefficients. Default `FALSE`.
#' @param newdata optional predictors to predict for. When supplied the result gains `prediction`
#'   and `prediction_intervals`.
#' @param alpha the interval level for `prediction_intervals`. Default 0.1, a 90% interval.
#' @return a list with `coefficients`, `standard_errors`, `z_values`, `p_values`, `sigma`, `df`,
#'   `n`, `aic`, `aicc`, `bic`, `vcov` and `residuals`; plus `prediction` and
#'   `prediction_intervals` (columns `lower`, `mean`, `upper`) when `newdata` is supplied.
#' @seealso [linear_regression()] for ordinary least squares by SVD.
#' @examples
#' x <- c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
#' y <- c(2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.2)
#' fit <- ml_glm(x, y)
#' round(fit$coefficients, 3)
#' @export
ml_glm <- function(x, y, intercept = TRUE, link = "identity", local_method = "nelder_mead",
                   robust_se = FALSE, newdata = NULL, alpha = 0.1) {
  link <- check_choice(link, kGlmLinks, "link")
  local_method <- check_choice(local_method, kGlmLocalMethods, "local_method")
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  opts <- list(
    rows = nrow(x), columns = ncol(x), intercept = isTRUE(intercept), link = link,
    local_method = local_method, robust_se = isTRUE(robust_se), alpha = as.double(alpha)
  )
  data <- list(ml_flat(x), as.double(y))

  fit <- toolbox_run("ml", "glm_fit", data, opts)
  named <- stats::setNames(fit$values, fit$names)
  p <- sum(startsWith(fit$names, "beta_"))
  pick <- function(prefix) unname(named[paste0(prefix, seq_len(p))])

  out <- list(
    coefficients = pick("beta_"),
    standard_errors = pick("se_"),
    z_values = pick("z_"),
    p_values = pick("p_"),
    sigma = unname(named[["sigma"]]),
    df = as.integer(named[["df"]]),
    n = as.integer(named[["n"]]),
    aic = unname(named[["aic"]]),
    aicc = unname(named[["aicc"]]),
    bic = unname(named[["bic"]]),
    vcov = ml_reshape(toolbox_run("ml", "glm_covariance", data, opts)),
    residuals = toolbox_run("ml", "glm_residuals", data, opts)$values
  )
  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, x)
    opts$predict_rows <- nrow(nd)
    data3 <- list(ml_flat(x), as.double(y), ml_flat(nd))
    out$prediction <- toolbox_run("ml", "glm_predict", data3, opts)$values
    pi <- toolbox_run("ml", "glm_predict_intervals", data3, opts)
    band <- ml_reshape(pi)
    colnames(band) <- pi$names
    out$prediction_intervals <- band
  }
  out
}

#' Gaussian process regression
#'
#' Mirrors the C# `GaussianProcessRegression` class: fits a Gaussian process with a stationary
#' kernel (`"squared_exponential"`, `"matern32"`, `"matern52"`, or `"exponential"`) and a zero,
#' constant, or linear mean function by maximizing the log marginal likelihood (or conditions on
#' fixed hyperparameters when both `signal_variance` and `length_scales` are supplied).
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation, or a
#'   numeric vector for a single feature.
#' @param y the training response, one value per row of `x`.
#' @param newdata optional predictors to predict for, with the same number of columns as `x`.
#'   When supplied, the result includes `prediction`, `variance`, and `prediction_intervals`
#'   (columns `lower`, `mean`, `upper`).
#' @param kernel covariance kernel: `"matern52"` (default), `"matern32"`,
#'   `"squared_exponential"` (also `"rbf"` / `"se"`), or `"exponential"` (`"matern12"`).
#' @param mean prior mean function: `"constant"` (default), `"zero"`, or `"linear"`.
#' @param use_ard logical; fit separate per-feature length scales (ARD, default `TRUE`) or a
#'   single isotropic length scale (`FALSE`).
#' @param noise_variance optional observation noise variance. When supplied without
#'   `signal_variance`/`length_scales`, fixes the noise variance while optimizing the remaining
#'   hyperparameters.
#' @param signal_variance,length_scales optional fixed kernel hyperparameters (must be supplied
#'   together to bypass hyperparameter optimization).
#' @param restarts number of random hyperparameter restarts. Default `0L`.
#' @param seed integer PRNG seed for restarts; `NULL` uses a random seed shared across every
#'   field of the call. Default `12345L`.
#' @param max_iterations maximum L-BFGS-B iterations per optimization run. Default `200L`.
#' @param tolerance optimization convergence tolerance. Default `1e-5`.
#' @param include_noise logical; include observation noise variance in predictive variance and
#'   intervals when `newdata` is supplied. Default `FALSE`.
#' @param alpha interval significance level for `prediction_intervals` (`0.05` gives a 95%
#'   interval). Default `0.05`.
#' @param loo logical; also compute analytical leave-one-out cross-validation predictions and
#'   variances (`$loo`, an `n` by 2 matrix with columns `mean` and `variance`). Default `FALSE`.
#' @return a list with `log_marginal_likelihood`, `signal_variance`, `noise_variance`, `jitter`,
#'   `length_scales`, and `mean_coefficients`; plus `prediction`, `variance`, and
#'   `prediction_intervals` when `newdata` is supplied, and `loo` when `loo = TRUE`.
#' @examples
#' x <- seq(0, 1, length.out = 10)
#' y <- sin(2 * pi * x)
#' fit <- ml_gpr(x, y, newdata = c(0.25, 0.75))
#' fit$prediction
#' @export
ml_gpr <- function(x, y, newdata = NULL, kernel = "matern52", mean = "constant", use_ard = TRUE,
                   noise_variance = NULL, signal_variance = NULL, length_scales = NULL,
                   restarts = 0L, seed = 12345L, max_iterations = 200L, tolerance = 1e-5,
                   include_noise = FALSE, alpha = 0.05, loo = FALSE) {
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  opts <- list(
    rows = nrow(x), columns = ncol(x),
    kernel = as.character(kernel)[1],
    mean = as.character(mean)[1],
    use_ard = isTRUE(use_ard),
    restarts = as.integer(restarts),
    seed = ml_resolve_seed(seed, allow_zero_deterministic = TRUE),
    max_iterations = as.integer(max_iterations),
    tolerance = as.double(tolerance)
  )
  if (!is.null(noise_variance)) opts$noise_variance <- as.double(noise_variance)
  if (!is.null(signal_variance)) opts$signal_variance <- as.double(signal_variance)
  if (!is.null(length_scales)) {
    if (!is.numeric(length_scales) || length(length_scales) == 0L) {
      stop("`length_scales` must be a non-empty numeric vector", call. = FALSE)
    }
    opts$length_scales <- spec_array(as.double(length_scales))
  }

  data <- list(ml_flat(x), as.double(y))
  fit <- toolbox_run("ml", "gpr_fit", data, opts)
  named <- stats::setNames(fit$values, fit$names)
  n_ell <- as.integer(named[["n_length_scales"]])
  n_beta <- as.integer(named[["n_mean_coefficients"]])
  out <- list(
    log_marginal_likelihood = unname(named[["log_marginal_likelihood"]]),
    signal_variance = unname(named[["signal_variance"]]),
    noise_variance = unname(named[["noise_variance"]]),
    jitter = unname(named[["jitter"]]),
    length_scales = if (n_ell > 0L) {
      unname(named[paste0("length_scale_", seq_len(n_ell) - 1L)])
    } else {
      numeric(0)
    },
    mean_coefficients = if (n_beta > 0L) {
      unname(named[paste0("mean_coef_", seq_len(n_beta) - 1L)])
    } else {
      numeric(0)
    }
  )

  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, x)
    pred_opts <- c(opts, list(
      predict_rows = nrow(nd),
      include_noise = isTRUE(include_noise),
      alpha = as.double(alpha)
    ))
    data3 <- list(ml_flat(x), as.double(y), ml_flat(nd))
    pv <- toolbox_run("ml", "gpr_predict_with_variance", data3, pred_opts)
    pv_mat <- ml_reshape(pv)
    out$prediction <- pv_mat[, 1]
    out$variance <- pv_mat[, 2]
    pi <- toolbox_run("ml", "gpr_predict_intervals", data3, pred_opts)
    band <- ml_reshape(pi)
    colnames(band) <- pi$names
    out$prediction_intervals <- band
  }

  if (isTRUE(loo)) {
    lo <- toolbox_run("ml", "gpr_loo", data, opts)
    lo_mat <- ml_reshape(lo)
    colnames(lo_mat) <- lo$names
    out$loo <- lo_mat
  }

  out
}

#' Spatial kriging interpolation
#'
#' Mirrors the C# `Kriging` class: simple, ordinary, or universal kriging over an isotropic
#' variogram model (`"spherical"`, `"exponential"`, or `"gaussian"`), with analytical
#' leave-one-out cross-validation.
#'
#' @param coords a numeric matrix or data frame of observation coordinates (one row per site), or
#'   a numeric vector for 1D coordinates.
#' @param y observed values, one per row of `coords`.
#' @param newdata optional query coordinates with the same number of columns as `coords`. When
#'   supplied, adds `prediction` and `variance` to the returned list.
#' @param model variogram model: `"spherical"` (default), `"exponential"`, or `"gaussian"`.
#' @param nugget variogram nugget effect (non-negative). Default `0.0`.
#' @param partial_sill variogram partial sill (positive). Default `1.0`.
#' @param range variogram range parameter (positive). Default `1.0`.
#' @param type kriging variant: `"ordinary"` (default), `"simple"`, or `"universal"`.
#' @param mean known mean for `type = "simple"`. Default `0.0`.
#' @param cross_validate logical; compute leave-one-out cross-validation (`$cross_validation`, an
#'   `n` by 2 matrix with columns `mean` and `variance`). Default `FALSE`.
#' @return a list with `nugget`, `partial_sill`, `sill`, `range`, `known_mean`, `n`,
#'   `dimensions`, and `trend_coefficients`; plus `prediction` and `variance` when `newdata` is
#'   supplied, and `cross_validation` when `cross_validate = TRUE`.
#' @seealso [variogram_semivariance()], [variogram_covariance()].
#' @examples
#' coords <- cbind(c(0, 1, 0, 1), c(0, 0, 1, 1))
#' y <- c(1, 2, 2, 3)
#' fit <- ml_kriging(coords, y, newdata = cbind(0.5, 0.5), range = 2.0)
#' fit$prediction
#' @export
ml_kriging <- function(coords, y, newdata = NULL, model = "spherical", nugget = 0.0,
                       partial_sill = 1.0, range = 1.0, type = "ordinary", mean = 0.0,
                       cross_validate = FALSE) {
  coords <- ml_matrix(coords, "coords")
  ml_check_xy(coords, y)
  opts <- list(
    rows = nrow(coords), columns = ncol(coords),
    model = as.character(model)[1],
    nugget = as.double(nugget),
    partial_sill = as.double(partial_sill),
    range = as.double(range),
    type = as.character(type)[1],
    mean = as.double(mean)
  )
  data <- list(ml_flat(coords), as.double(y))
  fit <- toolbox_run("ml", "kriging_fit", data, opts)
  named <- stats::setNames(fit$values, fit$names)
  n_trend <- as.integer(named[["n_trend_coefficients"]])
  out <- list(
    nugget = unname(named[["nugget"]]),
    partial_sill = unname(named[["partial_sill"]]),
    sill = unname(named[["sill"]]),
    range = unname(named[["range"]]),
    known_mean = unname(named[["known_mean"]]),
    n = as.integer(named[["n"]]),
    dimensions = as.integer(named[["dimensions"]]),
    trend_coefficients = if (n_trend > 0L) {
      unname(named[paste0("trend_", seq_len(n_trend) - 1L)])
    } else {
      numeric(0)
    }
  )

  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, coords)
    pred_opts <- c(opts, list(predict_rows = nrow(nd)))
    pv <- toolbox_run("ml", "kriging_predict_with_variance",
                      list(ml_flat(coords), as.double(y), ml_flat(nd)), pred_opts)
    pv_mat <- ml_reshape(pv)
    out$prediction <- pv_mat[, 1]
    out$variance <- pv_mat[, 2]
  }

  if (isTRUE(cross_validate)) {
    cv <- toolbox_run("ml", "kriging_cross_validate", data, opts)
    cv_mat <- ml_reshape(cv)
    colnames(cv_mat) <- cv$names
    out$cross_validation <- cv_mat
  }

  out
}

#' Isotropic variogram semivariance and covariance
#'
#' Evaluates the ported Numerics variogram models (`"spherical"`, `"exponential"`, or
#' `"gaussian"`) at lag distances `lags`.
#'
#' @param lags numeric vector of non-negative lag distances.
#' @param model variogram model: `"spherical"` (default), `"exponential"`, or `"gaussian"`.
#' @param nugget nugget effect (non-negative). Default `0.0`.
#' @param partial_sill partial sill (positive). Default `1.0`.
#' @param range variogram range parameter (positive). Default `1.0`.
#' @return a numeric vector of semivariance or covariance values, the same length as `lags`.
#' @seealso [ml_kriging()].
#' @examples
#' variogram_semivariance(c(0, 0.5, 1.0, 2.0), model = "spherical", partial_sill = 2, range = 1)
#' variogram_covariance(c(0, 0.5, 1.0, 2.0), model = "spherical", partial_sill = 2, range = 1)
#' @export
variogram_semivariance <- function(lags, model = "spherical", nugget = 0.0, partial_sill = 1.0,
                                   range = 1.0) {
  if (!is.numeric(lags)) {
    stop("`lags` must be numeric", call. = FALSE)
  }
  opts <- list(
    model = as.character(model)[1],
    nugget = as.double(nugget),
    partial_sill = as.double(partial_sill),
    range = as.double(range)
  )
  toolbox_run("ml", "kriging_semivariance", list(as.double(lags)), opts)$values
}

#' @rdname variogram_semivariance
#' @export
variogram_covariance <- function(lags, model = "spherical", nugget = 0.0, partial_sill = 1.0,
                                 range = 1.0) {
  if (!is.numeric(lags)) {
    stop("`lags` must be numeric", call. = FALSE)
  }
  opts <- list(
    model = as.character(model)[1],
    nugget = as.double(nugget),
    partial_sill = as.double(partial_sill),
    range = as.double(range)
  )
  toolbox_run("ml", "kriging_covariance", list(as.double(lags)), opts)$values
}

#' Elastic net, lasso, and ridge regression
#'
#' Mirrors the C# `ElasticNetRegression` class: coordinate-descent regularization path over
#' \eqn{\lambda} mixing \eqn{\ell_1} (`alpha = 1`, lasso) and \eqn{\ell_2} (`alpha = 0`, ridge)
#' penalties, with optional K-fold cross-validation (`lambda_min` and `lambda_1se`).
#'
#' @param x a numeric matrix or data frame of training predictors, one row per observation, or a
#'   numeric vector for a single feature.
#' @param y the training response, one value per row of `x`.
#' @param newdata optional predictors to predict for, with the same number of columns as `x`.
#' @param alpha elastic net mixing parameter in `[0, 1]` (`1.0` lasso, `0.0` ridge). Default
#'   `1.0`.
#' @param lambda optional single non-negative regularization parameter (mutually exclusive with
#'   `lambdas`).
#' @param lambdas optional numeric vector of regularization parameters defining the path
#'   (mutually exclusive with `lambda`).
#' @param n_lambdas number of automatic path values when neither `lambda` nor `lambdas` is
#'   supplied. Default `100L`.
#' @param lambda_min_ratio optional ratio of smallest to largest automatic lambda.
#' @param standardize logical; standardize predictors internally before fitting. Default `TRUE`.
#' @param intercept logical; fit an intercept term. Default `TRUE`.
#' @param tolerance coordinate-descent convergence tolerance. Default `1e-7`.
#' @param max_iterations maximum coordinate-descent iterations. Default `100000L`.
#' @param penalty_factors optional numeric vector of non-negative per-predictor penalty factors
#'   (length `ncol(x)`).
#' @param cv logical; run K-fold cross-validation along the path. Automatically enabled when `s`
#'   is supplied. Default `FALSE`.
#' @param folds number of cross-validation folds. Default `10L`.
#' @param seed integer PRNG seed for fold assignment. Default `12345L`.
#' @param s optional selection rule for `newdata` predictions: `"lambda_min"`, `"lambda_1se"`
#'   (which automatically enables CV), or a single non-negative 0-based integer path index. When
#'   `cv = TRUE` and `s = NULL`, predictions use `"lambda_min"`; when `cv = FALSE` and `s = NULL`,
#'   predictions use the last (smallest) lambda on the path.
#' @return a list with `lambdas`, `intercepts`, `deviance_ratio`, `nonzero_count`,
#'   `coefficients` (a `length(lambdas)` by `ncol(x)` matrix), `alpha`, `iterations`, `converged`,
#'   `n`, and `p`. When `cv = TRUE` or `s` names a CV rule (`"lambda_min"` / `"lambda_1se"`), also
#'   includes `lambda_min_index`, `lambda_1se_index` (0-based), `lambda_min`, `lambda_1se`, `cvm`,
#'   `cvsd`, `intercept_min`, `coef_min`, `intercept_1se`, `coef_1se`, and `cv_curve`. When
#'   `newdata` is supplied, also includes `prediction`.
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(60), ncol = 3)
#' y <- 1 + 2 * x[, 1] - x[, 2] + rnorm(20, sd = 0.1)
#' fit <- ml_elastic_net(x, y, alpha = 1, lambda = 0.05, newdata = x[1:3, ])
#' fit$coefficients
#' @export
ml_elastic_net <- function(x, y, newdata = NULL, alpha = 1.0, lambda = NULL, lambdas = NULL,
                           n_lambdas = 100L, lambda_min_ratio = NULL, standardize = TRUE,
                           intercept = TRUE, tolerance = 1e-7, max_iterations = 100000L,
                           penalty_factors = NULL, cv = FALSE, folds = 10L, seed = 12345L,
                           s = NULL) {
  x <- ml_matrix(x)
  ml_check_xy(x, y)
  if (!is.null(lambda) && !is.null(lambdas)) {
    stop("specify either `lambda` or `lambdas`, not both", call. = FALSE)
  }

  s_is_cv_rule <- FALSE
  s_index <- NULL
  if (!is.null(s)) {
    if (is.character(s) && length(s) == 1L && !is.na(s)) {
      tok <- tolower(gsub("[_ -]", "", s))
      if (!tok %in% c("lambdamin", "min", "lambda1se", "1se", "lambdaonestandarderror")) {
        stop(sprintf(
          "unknown `s` '%s'; expected \"lambda_min\", \"lambda_1se\", or a 0-based integer path index",
          s
        ), call. = FALSE)
      }
      s_is_cv_rule <- TRUE
    } else if (is.numeric(s) && length(s) == 1L && is.finite(s) && s == trunc(s) &&
               s >= 0 && s <= .Machine$integer.max) {
      s_index <- as.integer(s)
    } else {
      stop(
        "`s` must be \"lambda_min\", \"lambda_1se\", a single non-negative 0-based integer path index, or NULL",
        call. = FALSE
      )
    }
  }

  opts <- list(
    rows = nrow(x), columns = ncol(x),
    alpha = as.double(alpha),
    n_lambdas = as.integer(n_lambdas),
    standardize = isTRUE(standardize),
    intercept = isTRUE(intercept),
    tolerance = as.double(tolerance),
    max_iterations = as.integer(max_iterations)
  )
  if (!is.null(lambda_min_ratio)) opts$lambda_min_ratio <- as.double(lambda_min_ratio)
  if (!is.null(lambda)) {
    if (!is.numeric(lambda) || length(lambda) != 1L) {
      stop("`lambda` must be a single number; pass a vector via `lambdas`", call. = FALSE)
    }
    opts$lambda <- as.double(lambda)
  }
  if (!is.null(lambdas)) {
    if (!is.numeric(lambdas) || length(lambdas) == 0L) {
      stop("`lambdas` must be a non-empty numeric vector", call. = FALSE)
    }
    opts$lambdas <- spec_array(as.double(lambdas))
  }
  if (!is.null(penalty_factors)) {
    if (!is.numeric(penalty_factors) || length(penalty_factors) == 0L) {
      stop("`penalty_factors` must be a non-empty numeric vector", call. = FALSE)
    }
    opts$penalty_factors <- spec_array(as.double(penalty_factors))
  }

  data <- list(ml_flat(x), as.double(y))
  fit_r <- toolbox_run("ml", "elastic_net_fit", data, opts)
  fit_named <- stats::setNames(fit_r$values, fit_r$names)
  path_r <- toolbox_run("ml", "elastic_net_path", data, opts)
  path_mat <- ml_reshape(path_r)
  coef_r <- toolbox_run("ml", "elastic_net_coefficients", data, opts)

  if (!is.null(s_index) && s_index >= nrow(path_mat)) {
    stop(sprintf(
      "`s` path index %d is out of range for a path of length %d (valid: 0..%d)",
      s_index, nrow(path_mat), nrow(path_mat) - 1L
    ), call. = FALSE)
  }

  out <- list(
    lambdas = path_mat[, 1],
    intercepts = path_mat[, 2],
    deviance_ratio = path_mat[, 3],
    nonzero_count = as.integer(path_mat[, 4]),
    coefficients = ml_reshape(coef_r),
    alpha = unname(fit_named[["alpha"]]),
    iterations = as.integer(fit_named[["iterations"]]),
    converged = unname(fit_named[["converged"]]) != 0,
    n = as.integer(fit_named[["n"]]),
    p = as.integer(fit_named[["p"]])
  )

  run_cv <- isTRUE(cv) || s_is_cv_rule
  cv_seed <- NULL
  if (run_cv) {
    cv_seed <- ml_resolve_seed(seed, allow_zero_deterministic = TRUE)
    cv_opts <- c(opts, list(folds = as.integer(folds), seed = cv_seed))
    cv_r <- toolbox_run("ml", "elastic_net_cv", data, cv_opts)
    named <- stats::setNames(cv_r$values, cv_r$names)
    p <- as.integer(named[["n_predictors"]])
    cv_curve_r <- toolbox_run("ml", "elastic_net_cv_curve", data, cv_opts)
    cv_curve_mat <- ml_reshape(cv_curve_r)
    colnames(cv_curve_mat) <- cv_curve_r$names
    out$lambda_min_index <- as.integer(named[["lambda_min_index"]])
    out$lambda_1se_index <- as.integer(named[["lambda_1se_index"]])
    out$lambda_min <- unname(named[["lambda_min"]])
    out$lambda_1se <- unname(named[["lambda_1se"]])
    out$cvm <- cv_curve_mat[, 2]
    out$cvsd <- cv_curve_mat[, 3]
    out$intercept_min <- unname(named[["intercept_min"]])
    out$coef_min <- if (p > 0L) unname(named[paste0("coef_min_", seq_len(p) - 1L)]) else numeric(0)
    out$intercept_1se <- unname(named[["intercept_1se"]])
    out$coef_1se <- if (p > 0L) unname(named[paste0("coef_1se_", seq_len(p) - 1L)]) else numeric(0)
    out$cv_curve <- cv_curve_mat
    out$iterations <- as.integer(named[["iterations"]])
    out$converged <- unname(named[["converged"]]) != 0
  }

  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, x)
    pred_opts <- c(opts, list(predict_rows = nrow(nd)))
    if (!is.null(s_index)) {
      pred_opts$lambda_index <- s_index
    } else if (run_cv) {
      pred_opts$folds <- as.integer(folds)
      pred_opts$seed <- cv_seed
      pred_opts$s <- if (s_is_cv_rule) as.character(s)[1] else "lambda_min"
    }
    out$prediction <- toolbox_run("ml", "elastic_net_predict",
                                  list(ml_flat(x), as.double(y), ml_flat(nd)), pred_opts)$values
  }

  out
}

#' Principal component analysis
#'
#' Mirrors the C# `PrincipalComponentAnalysis` class: computes principal components from the
#' sample covariance or correlation matrix, returning explained variances, principal axes
#' (`components`), loadings (`L = V * sqrt(lambda)`), and scores, plus projections for optional
#' `newdata`. `ml_pca_inverse_transform()` reconstructs observations in the original feature
#' space from component `scores`.
#'
#' @param x a numeric matrix or data frame of training observations (one row per observation, one
#'   column per feature).
#' @param newdata optional numeric matrix or data frame to project into the fitted component
#'   space (`$transformed`).
#' @param basis `"covariance"` (default) or `"correlation"`.
#' @param n_components optional number of principal components to retain. `NULL` (default)
#'   retains all components.
#' @return `ml_pca()` returns a list with `n_samples`, `n_features`, `n_components`,
#'   `total_variance`, `explained_variance`, `explained_variance_ratio`,
#'   `cumulative_variance_ratio`, `singular_values`, `means`, `scales`, `components`
#'   (`n_components` by `ncol(x)`), `loadings` (`ncol(x)` by `n_components`), and `scores`
#'   (`nrow(x)` by `n_components`), plus `transformed` (`nrow(newdata)` by `n_components`) when
#'   `newdata` is supplied. `ml_pca_inverse_transform()` returns a numeric matrix with
#'   `nrow(scores)` rows and `ncol(x)` columns.
#' @examples
#' x <- cbind(c(2.5, 0.5, 2.2, 1.9, 3.1, 2.3, 2, 1, 1.5, 1.1),
#'            c(2.4, 0.7, 2.9, 2.2, 3.0, 2.7, 1.6, 1.1, 1.6, 0.9))
#' fit <- ml_pca(x)
#' fit$explained_variance_ratio
#' ml_pca_inverse_transform(x, fit$scores)
#' @export
ml_pca <- function(x, newdata = NULL, basis = "covariance", n_components = NULL) {
  x <- ml_matrix(x)
  opts <- list(
    rows = nrow(x), columns = ncol(x),
    basis = as.character(basis)[1]
  )
  if (!is.null(n_components)) opts$n_components <- as.integer(n_components)
  flat <- list(ml_flat(x))

  sm <- toolbox_run("ml", "pca_summary", flat, opts)
  named <- stats::setNames(sm$values, sm$names)
  k <- as.integer(named[["n_components"]])
  p <- as.integer(named[["n_features"]])
  pick0 <- function(prefix, count) {
    if (count == 0L) numeric(0) else unname(named[paste0(prefix, seq_len(count) - 1L)])
  }

  out <- list(
    n_samples = as.integer(named[["n_samples"]]),
    n_features = p,
    n_components = k,
    total_variance = unname(named[["total_variance"]]),
    explained_variance = pick0("explained_variance_", k),
    explained_variance_ratio = pick0("explained_variance_ratio_", k),
    cumulative_variance_ratio = pick0("cumulative_variance_ratio_", k),
    singular_values = pick0("singular_values_", k),
    means = pick0("means_", p),
    scales = pick0("scales_", p),
    components = ml_reshape(toolbox_run("ml", "pca_components", flat, opts)),
    loadings = ml_reshape(toolbox_run("ml", "pca_loadings", flat, opts)),
    scores = ml_reshape(toolbox_run("ml", "pca_scores", flat, opts))
  )

  if (!is.null(newdata)) {
    nd <- ml_newdata(newdata, x)
    t_opts <- c(opts, list(predict_rows = nrow(nd)))
    out$transformed <- ml_reshape(
      toolbox_run("ml", "pca_transform", list(ml_flat(x), ml_flat(nd)), t_opts)
    )
  }

  out
}

#' @rdname ml_pca
#' @param scores numeric matrix of principal component scores (`n_test` by `n_components`) to
#'   project back into feature space.
#' @export
ml_pca_inverse_transform <- function(x, scores, basis = "covariance", n_components = NULL) {
  x <- ml_matrix(x)
  scores <- ml_matrix(scores, "scores")
  opts <- list(
    rows = nrow(x), columns = ncol(x),
    basis = as.character(basis)[1],
    predict_rows = nrow(scores)
  )
  if (!is.null(n_components)) opts$n_components <- as.integer(n_components)
  ml_reshape(
    toolbox_run("ml", "pca_inverse_transform", list(ml_flat(x), ml_flat(scores)), opts)
  )
}
