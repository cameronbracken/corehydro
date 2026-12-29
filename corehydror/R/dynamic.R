# The "dynamic" toolbox group (Numerics v2.3.0): discrete knapsack solver and multi-objective
# Pareto-front utilities over core/include/corehydro/numerics/support/toolbox/dynamic.hpp.
#
# Mirrors corehydropy's dynamic/pareto verbs verb for verb.

# Internal: validate and coerce a 2D numeric point set for Pareto verbs.
pareto_matrix <- function(x, arg = "points") {
  if (is.data.frame(x)) x <- as.matrix(x)
  if (!is.numeric(x) || !is.matrix(x)) {
    stop(sprintf("`%s` must be a numeric matrix or data frame", arg), call. = FALSE)
  }
  storage.mode(x) <- "double"
  x
}

# Internal: serialize the `minimize` option (scalar boolean or per-objective boolean array).
pareto_minimize_opt <- function(minimize) {
  if (!is.logical(minimize) || length(minimize) == 0L || anyNA(minimize)) {
    stop("`minimize` must be TRUE, FALSE, or a logical vector with no NAs", call. = FALSE)
  }
  if (length(minimize) == 1L) minimize[[1]] else spec_array(minimize)
}

#' 0/1 and multidimensional knapsack solver
#'
#' Mirrors the C# `Knapsack.Solve` overloads: solves either the single-constraint 0/1 knapsack
#' problem (when `weights` is a numeric vector and `capacity` is a single number) or the
#' multi-constraint 0/1 knapsack problem (when `weights` is an `n` by `d` numeric matrix/data
#' frame and `capacity` is a length-`d` capacity vector).
#'
#' @details
#' Selected item indices in `$selected` are 0-BASED in both R and Python, matching the ported
#' library and [shortest_path()]. Add 1 before subsetting an R vector.
#'
#' @param weights a numeric vector of non-negative integer item weights (1D knapsack), or an
#'   `n` by `d` numeric matrix/data frame of item weights per constraint (multidimensional
#'   knapsack).
#' @param values numeric vector of item values (length `n`).
#' @param capacity single non-negative integer capacity (1D) or length-`d` vector of capacities
#'   (multidimensional).
#' @return a list with `max_value` (numeric scalar) and `selected` (0-based integer vector of
#'   chosen item indices in ascending order).
#' @examples
#' knapsack(weights = c(2, 3, 4, 5), values = c(3, 4, 5, 6), capacity = 5)
#' knapsack(
#'   weights = matrix(c(2, 1, 3, 2, 4, 3), nrow = 3, byrow = TRUE),
#'   values = c(3, 4, 5),
#'   capacity = c(5, 3)
#' )
#' @export
knapsack <- function(weights, values, capacity) {
  if (!is.numeric(values)) {
    stop("`values` must be a numeric vector", call. = FALSE)
  }
  if (!is.numeric(capacity) || length(capacity) == 0L) {
    stop("`capacity` must be numeric", call. = FALSE)
  }
  multi <- is.matrix(weights) || is.data.frame(weights) || length(capacity) > 1L
  if (multi) {
    if (is.data.frame(weights)) weights <- as.matrix(weights)
    if (!is.numeric(weights) || !is.matrix(weights)) {
      stop("`weights` must be a numeric matrix or data frame for multidimensional knapsack",
           call. = FALSE)
    }
    opts <- list(
      capacities = spec_array(as.double(capacity)),
      rows = as.integer(nrow(weights)),
      cols = as.integer(ncol(weights))
    )
    r <- toolbox_run("dynamic", "knapsack_multi",
                     list(as.double(t(weights)), as.double(values)), opts)
  } else {
    if (!is.numeric(weights)) {
      stop("`weights` must be a numeric vector", call. = FALSE)
    }
    opts <- list(capacity = as.double(capacity[[1]]))
    r <- toolbox_run("dynamic", "knapsack_01", list(as.double(weights), as.double(values)), opts)
  }
  list(
    max_value = r$values[[1]],
    selected = if (length(r$values) > 1L) as.integer(r$values[-1]) else integer(0)
  )
}

#' Multi-objective Pareto-front utilities
#'
#' Mirrors the C# `ParetoFront` class of the Numerics library: dominance testing, non-dominated
#' front extraction, NSGA-II non-dominated sorting, crowding distances, dominated hypervolume,
#' and generational / inverted generational distance quality indicators.
#'
#' @details
#' Row indices returned by `pareto_front()` and accepted by `pareto_crowding_distance()` are
#' 0-BASED in both R and Python, matching the ported library. `pareto_non_dominated_sort()`
#' returns 0-based front ranks (0 is the first non-dominated front).
#'
#' @param a,b numeric objective vectors of equal length for `pareto_dominates()`.
#' @param points numeric matrix or data frame of objective vectors, one row per solution and one
#'   column per objective.
#' @param minimize `TRUE` (default, minimize every objective), `FALSE` (maximize every
#'   objective), or a logical vector of length `ncol(points)` (or `length(a)`) specifying the
#'   direction per objective.
#' @param front_indices optional 0-based integer vector of row indices defining a single front
#'   within `points` for `pareto_crowding_distance()`. When `NULL`, crowding distances are
#'   computed over all rows of `points`.
#' @param reference_point numeric vector of length `ncol(points)` giving the reference point for
#'   hypervolume computation.
#' @param approx,reference numeric matrices or data frames with the same number of columns
#'   giving the approximate and reference Pareto fronts for `pareto_gd()` and `pareto_igd()`.
#' @return
#' * `pareto_dominates()`: logical scalar (`TRUE` if `a` Pareto-dominates `b`).
#' * `pareto_front()`: 0-based integer vector of non-dominated row indices in ascending order.
#' * `pareto_non_dominated_sort()`: integer vector of length `nrow(points)` giving the 0-based
#'   front rank of each row.
#' * `pareto_crowding_distance()`: numeric vector of crowding distances (boundary points carry
#'   `Inf`).
#' * `pareto_hypervolume()`, `pareto_gd()`, `pareto_igd()`: single numeric scalar.
#' @name pareto
#' @examples
#' pts <- matrix(c(1, 5, 2, 3, 4, 2, 3, 4), ncol = 2, byrow = TRUE)
#' pareto_dominates(c(1, 2), c(2, 3))
#' pareto_front(pts)
#' pareto_non_dominated_sort(pts)
#' pareto_crowding_distance(pts, pareto_front(pts))
#' pareto_hypervolume(pts, reference_point = c(6, 6))
#' pareto_gd(pts[c(1, 2, 3), ], pts[c(1, 2, 3), ])
#' pareto_igd(pts[c(1, 2, 3), ], pts[c(1, 2, 3), ])
NULL

#' @rdname pareto
#' @export
pareto_dominates <- function(a, b, minimize = TRUE) {
  if (!is.numeric(a) || !is.numeric(b)) {
    stop("`a` and `b` must be numeric vectors", call. = FALSE)
  }
  opts <- list(minimize = pareto_minimize_opt(minimize))
  toolbox_run("dynamic", "pareto_dominates", list(as.double(a), as.double(b)), opts)$values[[1]] != 0
}

#' @rdname pareto
#' @export
pareto_front <- function(points, minimize = TRUE) {
  pts <- pareto_matrix(points, "points")
  opts <- list(rows = nrow(pts), cols = ncol(pts), minimize = pareto_minimize_opt(minimize))
  as.integer(toolbox_run("dynamic", "pareto_front", list(as.double(t(pts))), opts)$values)
}

#' @rdname pareto
#' @export
pareto_non_dominated_sort <- function(points, minimize = TRUE) {
  pts <- pareto_matrix(points, "points")
  opts <- list(rows = nrow(pts), cols = ncol(pts), minimize = pareto_minimize_opt(minimize))
  as.integer(toolbox_run("dynamic", "pareto_non_dominated_sort",
                         list(as.double(t(pts))), opts)$values)
}

#' @rdname pareto
#' @export
pareto_crowding_distance <- function(points, front_indices = NULL, minimize = TRUE) {
  pts <- pareto_matrix(points, "points")
  opts <- list(rows = nrow(pts), cols = ncol(pts), minimize = pareto_minimize_opt(minimize))
  data <- if (is.null(front_indices)) {
    list(as.double(t(pts)))
  } else {
    if (!is.numeric(front_indices)) {
      stop("`front_indices` must be numeric", call. = FALSE)
    }
    list(as.double(t(pts)), as.double(front_indices))
  }
  toolbox_run("dynamic", "pareto_crowding_distance", data, opts)$values
}

#' @rdname pareto
#' @export
pareto_hypervolume <- function(points, reference_point, minimize = TRUE) {
  pts <- pareto_matrix(points, "points")
  if (!is.numeric(reference_point)) {
    stop("`reference_point` must be a numeric vector", call. = FALSE)
  }
  opts <- list(rows = nrow(pts), cols = ncol(pts), minimize = pareto_minimize_opt(minimize))
  toolbox_run("dynamic", "pareto_hypervolume",
              list(as.double(t(pts)), as.double(reference_point)), opts)$values[[1]]
}

#' @rdname pareto
#' @export
pareto_gd <- function(approx, reference) {
  ap <- pareto_matrix(approx, "approx")
  rf <- pareto_matrix(reference, "reference")
  if (ncol(ap) != ncol(rf)) {
    stop(sprintf("`approx` and `reference` must have the same number of columns; got %d and %d",
                 ncol(ap), ncol(rf)), call. = FALSE)
  }
  opts <- list(rows = nrow(ap), ref_rows = nrow(rf), cols = ncol(ap))
  toolbox_run("dynamic", "pareto_gd", list(as.double(t(ap)), as.double(t(rf))), opts)$values[[1]]
}

#' @rdname pareto
#' @export
pareto_igd <- function(approx, reference) {
  ap <- pareto_matrix(approx, "approx")
  rf <- pareto_matrix(reference, "reference")
  if (ncol(ap) != ncol(rf)) {
    stop(sprintf("`approx` and `reference` must have the same number of columns; got %d and %d",
                 ncol(ap), ncol(rf)), call. = FALSE)
  }
  opts <- list(rows = nrow(ap), ref_rows = nrow(rf), cols = ncol(ap))
  toolbox_run("dynamic", "pareto_igd", list(as.double(t(ap)), as.double(t(rf))), opts)$values[[1]]
}
