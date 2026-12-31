# The general-purpose optimizer surface over the seventeen ported Numerics optimizers (DE,
# particle swarm, shuffled complex evolution, simulated annealing, CMA-ES, dynamically
# dimensioned search, multi-start, MLSL, BFGS, L-BFGS-B, Powell, ADAM, gradient descent,
# Nelder-Mead, Brent, golden section, augmented Lagrange). Unlike every other verb in
# toolbox.R/gof.R
# (which pass serializable data through the shared run_toolbox dispatcher), an optimizer takes a
# live R function, so this goes through its own runner (core/include/corehydro/numerics/support/
# optimizer_runner.hpp) and its own glue (ch_optim_run_ / ch_optim_run_grad_ /
# ch_optim_run_constrained_ in src/toolbox.cpp),
# rather than ch_toolbox_run_. Mirrors corehydropy's src/corehydropy/optim.py verb for verb.

#' Minimize or maximize a user-written objective
#'
#' Runs one of the seventeen ported Numerics optimizers over an R function. The optimizer's
#' random number generator lives in C++, so a seeded run reproduces exactly, and reproduces
#' identically in corehydropy.
#'
#' `optim_maximize()` accepts every method, including `"augmented_lagrange"`. Numerics v2.2.0
#' scales the primary objective inside the augmented Lagrangian while leaving constraint penalties
#' direction neutral.
#'
#' @param objective a function taking a numeric parameter vector and returning a single number.
#' @param lower,upper numeric vectors of parameter bounds, the same length as the parameter
#'   vector. Required for every method, including `"de"`, `"brent"` and `"golden_section"`, which
#'   take no `initial`. `"brent"` and `"golden_section"` are one-dimensional: pass a single bound
#'   each. `"lbfgsb"` permits `-Inf` in `lower` and `Inf` in `upper` for unbounded coordinates;
#'   every other method requires finite bounds.
#' @param initial optional numeric vector of starting values, the same length as `lower`/`upper`.
#'   Required for `"bfgs"`, `"lbfgsb"`, `"powell"`, `"mlsl"`, `"multi_start"`, `"adam"`,
#'   `"gradient_descent"`, `"nelder_mead"`, and `"augmented_lagrange"`. Optional for `"cmaes"`
#'   and `"dds"`.
#' @param method one of `"de"` (differential evolution, the default), `"particle_swarm"`, `"sce"`
#'   (shuffled complex evolution), `"simulated_annealing"`, `"cmaes"` (covariance matrix
#'   adaptation evolution strategy), `"dds"` (dynamically dimensioned search), `"multi_start"`,
#'   `"mlsl"`, `"bfgs"`, `"lbfgsb"`, `"powell"`, `"adam"`, `"gradient_descent"`, `"nelder_mead"`,
#'   `"brent"`, `"golden_section"`, or `"augmented_lagrange"` (the constrained method).
#' @param gradient optional function taking the parameter vector and returning one partial
#'   derivative per parameter. Accepted by `"bfgs"`, `"lbfgsb"`, `"adam"`, and
#'   `"gradient_descent"`, an error for every other method. Omitted, these methods differentiate
#'   the objective numerically, exactly as the upstream C# classes do with a null gradient.
#' @param seed optional integer seed for the stochastic methods (`"de"`, `"particle_swarm"`,
#'   `"sce"`, `"simulated_annealing"`, `"cmaes"`, `"dds"`, `"multi_start"`, `"mlsl"`); an error
#'   for any other method.
#' @param control a named list of optimizer settings. Every method accepts `max_iterations`,
#'   `absolute_tolerance` and `relative_tolerance`. Every method except `"nelder_mead"` (the one
#'   class that does not derive from the ported `Optimizer` base) additionally accepts
#'   `max_function_evaluations`, `report_failure` (default `TRUE`, which surfaces a
#'   configuration failure as an R error rather than returning a failed status quietly) and
#'   `compute_hessian`. The method-specific settings are `population_size` (`"de"`,
#'   `"particle_swarm"`, `"cmaes"`); `integer_parameters` and `initial_population` (`"de"`);
#'   `complexes`, `cce_iterations` and `tolerance_steps` (`"sce"`);
#'   `initial_temperature`, `min_temperature`, `cooling_rate`, `update_cycles`,
#'   `temperature_cycles` and `tolerance_steps` (`"simulated_annealing"`);
#'   `initial_step_size` and `restarts` (`"cmaes"`); `evaluation_budget` and `perturbation_size`
#'   (`"dds"`); `polish` and `polish_method` (one of `"bfgs"`, `"nelder_mead"`, `"powell"`;
#'   accepted by `"de"`, `"particle_swarm"`, `"sce"`, `"simulated_annealing"`, `"cmaes"`,
#'   `"dds"`); `local_method` (`"multi_start"`, `"mlsl"`, one of `"bfgs"`, `"nelder_mead"`,
#'   `"powell"`, `"lbfgsb"`); `local_absolute_tolerance`, `local_relative_tolerance`, `polish`
#'   (`"multi_start"`); `scale_initial_inverse_hessian` (`"bfgs"`); `memory_size` and
#'   `max_line_search_steps` (`"lbfgsb"`); `alpha`, the step size or learning rate (`"adam"`,
#'   `"gradient_descent"`); and `beta1`, `beta2`, the two decay factors (`"adam"`). Passing a
#'   setting a method does not read is an error rather than a silent no-op. `compute_hessian`
#'   DEFAULTS TO `TRUE` for the multi-dimensional `Optimizer`-base methods (and `FALSE` for
#'   `"brent"` when omitted), so pass `control = list(compute_hessian = FALSE)` to skip it or
#'   `control = list(compute_hessian = TRUE)` to request it on `"brent"`.
#' @param constraints a list of [optim_constraint()] objects. Required by, and accepted only by,
#'   `method = "augmented_lagrange"`.
#' @param inner an optional named list describing the inner optimizer the augmented Lagrange
#'   method drives, with names `method`, `initial`, `lower`, `upper`, `seed` and `control`. Any
#'   vector left out falls back to the top-level one, so `list(method = "powell")` is enough.
#'   Accepted only by `method = "augmented_lagrange"`; omitted, the inner optimizer is `"bfgs"`
#'   over the top-level `initial`/`lower`/`upper`. The inner method may be any method except
#'   `"augmented_lagrange"` itself, `"nelder_mead"`, and `"brent"`.
#' @return a `corehydro_optim` list with `parameters`, `value` (the objective's own value at the
#'   optimum, in its own sign convention -- not negated for `optim_maximize()`), `iterations`,
#'   `function_evaluations`, `status`, and `hessian` (populated by default for multi-dimensional
#'   `Optimizer`-base methods; `NULL` for `"nelder_mead"`, for `"brent"` unless
#'   `compute_hessian = TRUE`, or when `compute_hessian = FALSE`). For `"augmented_lagrange"` it
#'   additionally carries `multipliers`, a list of the three Lagrange multiplier vectors --
#'   `equality`, `less_than` and `greater_than` -- each holding one entry per constraint of that
#'   type, in the order the constraints were given.
#' @examples
#' rosenbrock <- function(p) (1 - p[1])^2 + 100 * (p[2] - p[1]^2)^2
#' fit <- optim_minimize(rosenbrock, lower = c(-5, -5), upper = c(5, 5), seed = 42)
#' round(fit$parameters, 3)
#'
#' # Constrained: minimize the same function on the unit disk.
#' con <- optim_constraint(function(p) p[1]^2 + p[2]^2, value = 2, type = "le")
#' fit <- optim_minimize(rosenbrock, initial = c(0, 0), lower = c(-1.5, -1.5),
#'                       upper = c(1.5, 1.5), method = "augmented_lagrange",
#'                       constraints = list(con))
#' round(fit$parameters, 3)
#' @export
optim_minimize <- function(objective, lower = NULL, upper = NULL, initial = NULL,
                           method = c("de", "particle_swarm", "sce", "simulated_annealing",
                                      "cmaes", "dds", "multi_start", "mlsl", "bfgs", "lbfgsb",
                                      "powell", "adam", "gradient_descent", "nelder_mead",
                                      "brent", "golden_section", "augmented_lagrange"),
                           seed = NULL, control = list(), gradient = NULL,
                           constraints = NULL, inner = NULL) {
  optim_run(objective, lower, upper, initial, match.arg(method), seed, control,
            maximize = FALSE, gradient = gradient, constraints = constraints, inner = inner)
}

#' @rdname optim_minimize
#' @export
optim_maximize <- function(objective, lower = NULL, upper = NULL, initial = NULL,
                           method = c("de", "particle_swarm", "sce", "simulated_annealing",
                                      "cmaes", "dds", "multi_start", "mlsl", "bfgs", "lbfgsb",
                                      "powell", "adam", "gradient_descent", "nelder_mead",
                                      "brent", "golden_section", "augmented_lagrange"),
                           seed = NULL, control = list(), gradient = NULL,
                           constraints = NULL, inner = NULL) {
  optim_run(objective, lower, upper, initial, match.arg(method), seed, control,
            maximize = TRUE, gradient = gradient, constraints = constraints, inner = inner)
}

#' Declare one constraint for the augmented Lagrange optimizer
#'
#' Pairs a constraint function with the value it is compared against and the comparison type.
#' Pass a list of these as `constraints` to [optim_minimize()] with
#' `method = "augmented_lagrange"`.
#'
#' @param f a function taking a numeric parameter vector and returning a single number -- the
#'   left-hand side of the constraint.
#' @param value the number `f` is compared against.
#' @param type `"eq"` for `f(x) == value`, `"le"` for `f(x) <= value`, or `"ge"` for
#'   `f(x) >= value`.
#' @param tolerance how far from `value` still counts as feasible, matching the upstream
#'   `Constraint` class's own default.
#' @return a `corehydro_constraint` list.
#' @examples
#' # x + y == 4
#' optim_constraint(function(p) p[1] + p[2], value = 4, type = "eq")
#' @export
optim_constraint <- function(f, value, type = c("eq", "le", "ge"), tolerance = 1e-8) {
  type <- match.arg(type)
  if (!is.function(f)) {
    stop("`f` must be a function taking a numeric vector and returning one number", call. = FALSE)
  }
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value)) {
    stop("`value` must be a single finite number", call. = FALSE)
  }
  if (!is.numeric(tolerance) || length(tolerance) != 1L || !is.finite(tolerance) ||
        tolerance < 0) {
    stop("`tolerance` must be a single non-negative number", call. = FALSE)
  }
  structure(list(f = f, value = as.double(value), type = type,
                 tolerance = as.double(tolerance)),
            class = "corehydro_constraint")
}

#' @export
print.corehydro_constraint <- function(x, ...) {
  op <- c(eq = "==", le = "<=", ge = ">=")[[x$type]]
  cat(sprintf("<corehydro_constraint> f(x) %s %.8g (tolerance %.8g)\n", op, x$value, x$tolerance))
  invisible(x)
}

# The three tolerance/iteration knobs every one of the seventeen optimizer classes exposes, plus
# the three only the classes deriving from the ported `Optimizer` base take. "nelder_mead" is the
# one standalone class; "brent" now derives from Optimizer as of v2.3.0 (with compute_hessian
# defaulting to FALSE in optimizer_runner.hpp when omitted).
kOptimScalarControls <- c("max_iterations", "absolute_tolerance", "relative_tolerance")
kOptimBaseControls <- c(kOptimScalarControls, "max_function_evaluations", "report_failure",
                        "compute_hessian")
# Per-method: which control names it accepts, whether it requires `initial` (`needs_initial`),
# whether it accepts `initial` at all (`accepts_initial`, true for required methods plus cmaes/dds
# where it is optional), whether it is stochastic (accepts `seed`), and whether it takes an
# analytic `gradient`. Every validation message below reads off this one table so the R and Python
# surfaces cannot drift.
kOptimMethods <- list(
  de                  = list(controls = c(kOptimBaseControls, "population_size", "polish",
                                          "polish_method", "integer_parameters",
                                          "initial_population"),
                             needs_initial = FALSE, accepts_initial = FALSE,
                             stochastic = TRUE, gradient = FALSE),
  particle_swarm      = list(controls = c(kOptimBaseControls, "population_size", "polish",
                                          "polish_method"),
                             needs_initial = FALSE, accepts_initial = FALSE,
                             stochastic = TRUE, gradient = FALSE),
  sce                 = list(controls = c(kOptimBaseControls, "complexes", "cce_iterations",
                                          "tolerance_steps", "polish", "polish_method"),
                             needs_initial = FALSE, accepts_initial = FALSE,
                             stochastic = TRUE, gradient = FALSE),
  simulated_annealing = list(controls = c(kOptimBaseControls, "initial_temperature",
                                          "min_temperature", "cooling_rate", "update_cycles",
                                          "temperature_cycles", "tolerance_steps", "polish",
                                          "polish_method"),
                             needs_initial = FALSE, accepts_initial = FALSE,
                             stochastic = TRUE, gradient = FALSE),
  cmaes               = list(controls = c(kOptimBaseControls, "population_size",
                                          "initial_step_size", "restarts", "polish",
                                          "polish_method"),
                             needs_initial = FALSE, accepts_initial = TRUE,
                             stochastic = TRUE, gradient = FALSE),
  dds                 = list(controls = c(kOptimBaseControls, "evaluation_budget",
                                          "perturbation_size", "polish", "polish_method"),
                             needs_initial = FALSE, accepts_initial = TRUE,
                             stochastic = TRUE, gradient = FALSE),
  multi_start         = list(controls = c(kOptimBaseControls, "local_method",
                                          "local_absolute_tolerance", "local_relative_tolerance",
                                          "polish"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = TRUE, gradient = FALSE),
  mlsl                = list(controls = c(kOptimBaseControls, "local_method"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = TRUE, gradient = FALSE),
  bfgs                = list(controls = c(kOptimBaseControls, "scale_initial_inverse_hessian"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = FALSE, gradient = TRUE),
  lbfgsb              = list(controls = c(kOptimBaseControls, "memory_size",
                                          "max_line_search_steps"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = FALSE, gradient = TRUE,
                             unbounded_box = TRUE),
  powell              = list(controls = kOptimBaseControls, needs_initial = TRUE,
                             accepts_initial = TRUE, stochastic = FALSE, gradient = FALSE),
  adam                = list(controls = c(kOptimBaseControls, "alpha", "beta1", "beta2"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = FALSE, gradient = TRUE),
  gradient_descent    = list(controls = c(kOptimBaseControls, "alpha"),
                             needs_initial = TRUE, accepts_initial = TRUE,
                             stochastic = FALSE, gradient = TRUE),
  nelder_mead         = list(controls = kOptimScalarControls, needs_initial = TRUE,
                             accepts_initial = TRUE, stochastic = FALSE, gradient = FALSE),
  brent               = list(controls = kOptimBaseControls, needs_initial = FALSE,
                             accepts_initial = FALSE, stochastic = FALSE, gradient = FALSE),
  golden_section      = list(controls = kOptimBaseControls, needs_initial = FALSE,
                             accepts_initial = FALSE, stochastic = FALSE, gradient = FALSE),
  # The one constrained method. `needs_initial` is TRUE because its default inner optimizer is
  # BFGS over the top-level `initial`/`lower`/`upper`, and an `inner` spec that omits a vector
  # falls back to the same ones.
  augmented_lagrange  = list(controls = kOptimBaseControls, needs_initial = TRUE,
                             accepts_initial = TRUE, stochastic = FALSE, gradient = FALSE,
                             constrained = TRUE)
)
kOptimMethodNames <- names(kOptimMethods)
kOptimControl <- unique(unlist(lapply(kOptimMethods, `[[`, "controls"), use.names = FALSE))
kOptimNeedsInitial <- kOptimMethodNames[vapply(kOptimMethods, `[[`, logical(1), "needs_initial")]
kOptimAcceptsInitial <- kOptimMethodNames[vapply(kOptimMethods, `[[`, logical(1), "accepts_initial")]
kOptimStochasticMethods <- kOptimMethodNames[vapply(kOptimMethods, `[[`, logical(1), "stochastic")]
kOptimGradientMethods <- kOptimMethodNames[vapply(kOptimMethods, `[[`, logical(1), "gradient")]
# The methods taking `constraints` and `inner`. Read off the same table (an absent `constrained`
# field means FALSE) so the two arguments can never drift from the method list above.
kOptimConstraintMethods <- kOptimMethodNames[vapply(
  kOptimMethods, function(m) isTRUE(m$constrained), logical(1))]
kOptimUnboundedBoxMethods <- kOptimMethodNames[vapply(
  kOptimMethods, function(m) isTRUE(m$unbounded_box), logical(1))]
# The three ConstraintType members, in the short spelling optimizer_runner.hpp's spec grammar
# takes: "eq" for ==, "le" for <=, "ge" for >=.
kOptimConstraintTypes <- c("eq", "le", "ge")
# The keys an `inner` sub-spec may carry. `seed` is there because an inner optimizer may be one of
# the stochastic methods; the C++ runner reads exactly these.
kOptimInnerKeys <- c("method", "initial", "lower", "upper", "control", "seed")
# The four local methods MLSL and MultiStart construct, and the three polish methods global
# optimizers validate against (see optimizer_polish.hpp).
kOptimLocalMethods <- c("bfgs", "nelder_mead", "powell", "lbfgsb")
kOptimPolishMethods <- c("bfgs", "nelder_mead", "powell")

# Internal: serialize a bound vector, encoding -Inf / Inf as "-inf" / "inf" strings only when
# `allow_inf` is TRUE (methods in `kOptimUnboundedBoxMethods`, matching Python's
# `_UNBOUNDED_BOX_METHODS`).
optim_bound_spec <- function(v, allow_inf = FALSE) {
  v <- as.double(v)
  if (!isTRUE(allow_inf) || all(is.finite(v))) return(spec_array(v))
  spec_array(lapply(v, function(x) {
    if (is.infinite(x)) {
      if (x < 0) "-inf" else "inf"
    } else {
      x
    }
  }))
}

# Internal: validate a control list against `method`'s allowed controls (shared by top-level
# `control` and `inner$control`).
optim_validate_control <- function(control, method, label = "control") {
  if (is.null(control)) return(invisible(NULL))
  if (!is.list(control)) {
    stop(sprintf("`%s` must be a named list", label), call. = FALSE)
  }
  if (length(control) > 0L && (is.null(names(control)) || any(!nzchar(names(control))))) {
    stop(sprintf("all entries in `%s` must be named", label), call. = FALSE)
  }
  unknown <- setdiff(names(control), kOptimControl)
  if (length(unknown) > 0L) {
    stop(sprintf("unknown %s name(s): %s. Available: %s",
                 label, paste(unknown, collapse = ", "), paste(kOptimControl, collapse = ", ")),
         call. = FALSE)
  }
  # A control name this method's C++ arm never reads would silently look like it did something,
  # so reject it and name the methods that do read it.
  wrong_method <- setdiff(names(control), kOptimMethods[[method]]$controls)
  if (length(wrong_method) > 0L) {
    accepts <- kOptimMethodNames[vapply(kOptimMethods,
                                        function(m) any(wrong_method %in% m$controls),
                                        logical(1))]
    stop(sprintf("%s name(s) %s only apply to method(s) %s; got method \"%s\"",
                 label, paste(wrong_method, collapse = ", "), paste(accepts, collapse = ", "), method),
         call. = FALSE)
  }
  if ("local_method" %in% names(control)) {
    lm <- control$local_method
    if (length(lm) != 1L || !is.character(lm) || !lm %in% kOptimLocalMethods) {
      stop(sprintf("`local_method` must be one of %s; got %s",
                   paste(sprintf('"%s"', kOptimLocalMethods), collapse = ", "),
                   paste(format(lm), collapse = ", ")), call. = FALSE)
    }
  }
  if ("polish_method" %in% names(control)) {
    pm <- control$polish_method
    if (length(pm) != 1L || !is.character(pm) || !pm %in% kOptimPolishMethods) {
      stop(sprintf("`polish_method` must be one of %s; got %s",
                   paste(sprintf('"%s"', kOptimPolishMethods), collapse = ", "),
                   paste(format(pm), collapse = ", ")), call. = FALSE)
    }
  }
  invisible(NULL)
}

# Internal: normalize array/matrix-valued control entries (`integer_parameters`,
# `initial_population`) so length-1 vectors stay JSON arrays and matrices serialize row-major.
optim_normalize_control <- function(control) {
  if (is.null(control) || length(control) == 0L) return(NULL)
  out <- control
  if (!is.null(out$integer_parameters)) {
    ip <- out$integer_parameters
    if (is.logical(ip)) {
      if (anyNA(ip)) {
        stop("`control$integer_parameters` must not contain NA", call. = FALSE)
      }
      out$integer_parameters <- spec_array(as.logical(ip))
    } else if (is.numeric(ip)) {
      if (any(!is.finite(ip)) || any(ip != trunc(ip)) || any(abs(ip) > .Machine$integer.max)) {
        stop("`control$integer_parameters` must be finite whole numbers (or logical)",
             call. = FALSE)
      }
      out$integer_parameters <- spec_array(as.integer(ip))
    } else {
      stop("`control$integer_parameters` must be a logical or integer vector", call. = FALSE)
    }
  }
  if (!is.null(out$initial_population)) {
    pop <- out$initial_population
    if (is.data.frame(pop)) pop <- as.matrix(pop)
    if (is.matrix(pop)) {
      out$initial_population <- spec_matrix(pop, "control$initial_population")
    } else if (is.list(pop)) {
      out$initial_population <- spec_array(lapply(unname(pop), function(row) {
        spec_array(as.double(row))
      }))
    } else if (is.numeric(pop)) {
      out$initial_population <- spec_array(as.double(pop))
    } else {
      stop("`control$initial_population` must be a numeric matrix, list of vectors, or vector",
           call. = FALSE)
    }
  }
  out
}

# Internal: the `inner` sub-spec, shaped exactly like a top-level spec (the C++ runner reads both
# through the same reader) minus `maximize`, which AugmentedLagrange never gives its inner
# optimizer -- it always drives it through minimize(), whatever the outer request. A vector left
# out here falls back to the top-level one C++-side, so naming only a method is enough.
optim_inner_spec <- function(inner) {
  allow_inf <- inner$method %in% kOptimUnboundedBoxMethods
  if (!is.null(inner$lower)) {
    if (!is.numeric(inner$lower)) {
      stop("`inner$lower` must be numeric", call. = FALSE)
    }
    if (allow_inf) {
      if (anyNA(inner$lower)) stop("`inner$lower` must not contain NA or NaN", call. = FALSE)
      if (any(inner$lower == Inf)) stop("`inner$lower` cannot be +Inf", call. = FALSE)
    } else if (any(!is.finite(inner$lower))) {
      stop(sprintf("`inner$lower` must be finite for inner method \"%s\"", inner$method),
           call. = FALSE)
    }
  }
  if (!is.null(inner$upper)) {
    if (!is.numeric(inner$upper)) {
      stop("`inner$upper` must be numeric", call. = FALSE)
    }
    if (allow_inf) {
      if (anyNA(inner$upper)) stop("`inner$upper` must not contain NA or NaN", call. = FALSE)
      if (any(inner$upper == -Inf)) stop("`inner$upper` cannot be -Inf", call. = FALSE)
    } else if (any(!is.finite(inner$upper))) {
      stop(sprintf("`inner$upper` must be finite for inner method \"%s\"", inner$method),
           call. = FALSE)
    }
  }
  if (!is.null(inner$lower) && !is.null(inner$upper)) {
    if (length(inner$lower) != length(inner$upper)) {
      stop(sprintf("`inner$lower` and `inner$upper` must have the same length; got %d and %d",
                   length(inner$lower), length(inner$upper)), call. = FALSE)
    }
    if (any(inner$lower >= inner$upper)) {
      stop("every `inner$lower` bound must be below its `inner$upper` bound", call. = FALSE)
    }
  }
  list(
    method = inner$method,
    lower = if (is.null(inner$lower)) NULL else optim_bound_spec(inner$lower, allow_inf),
    upper = if (is.null(inner$upper)) NULL else optim_bound_spec(inner$upper, allow_inf),
    initial = if (is.null(inner$initial)) NULL else spec_array(as.double(inner$initial)),
    seed = if (is.null(inner$seed)) NULL else as.integer(inner$seed),
    control = optim_normalize_control(inner$control)
  )
}

# Internal: validate everything R-side, then make one call. Both verbs share this so their
# messages and defaults can never drift apart.
optim_run <- function(objective, lower, upper, initial, method, seed, control, maximize,
                      gradient = NULL, constraints = NULL, inner = NULL) {
  if (!is.function(objective)) {
    stop("`objective` must be a function taking a numeric vector and returning one number",
         call. = FALSE)
  }
  if (!is.null(gradient) && !is.function(gradient)) {
    stop("`gradient` must be a function taking a numeric vector and returning one value per ",
         "parameter", call. = FALSE)
  }
  if (!is.null(gradient) && !method %in% kOptimGradientMethods) {
    stop(sprintf("`gradient` only applies to method(s) %s; got method \"%s\"",
                 paste(sprintf('"%s"', kOptimGradientMethods), collapse = ", "), method),
         call. = FALSE)
  }
  if (is.null(lower) || is.null(upper)) {
    stop(sprintf("method \"%s\" needs `lower` and `upper` bounds", method), call. = FALSE)
  }
  if (length(lower) != length(upper)) {
    stop(sprintf("`lower` and `upper` must have the same length; got %d and %d",
                 length(lower), length(upper)), call. = FALSE)
  }
  allow_inf <- method %in% kOptimUnboundedBoxMethods
  if (allow_inf) {
    if (anyNA(lower) || anyNA(upper)) {
      stop("`lower` and `upper` must not contain NA or NaN", call. = FALSE)
    }
    if (any(lower == Inf) || any(upper == -Inf)) {
      stop("`lower` cannot be +Inf and `upper` cannot be -Inf", call. = FALSE)
    }
  } else if (any(!is.finite(lower)) || any(!is.finite(upper))) {
    stop("`lower` and `upper` must be finite", call. = FALSE)
  }
  if (any(lower >= upper)) {
    stop("every `lower` bound must be below its `upper` bound", call. = FALSE)
  }
  if (method %in% kOptimNeedsInitial && is.null(initial)) {
    stop(sprintf("method \"%s\" needs `initial` starting values", method), call. = FALSE)
  }
  if (!is.null(initial) && length(initial) != length(lower)) {
    stop(sprintf("`initial` must have the same length as `lower`/`upper`; got %d and %d",
                 length(initial), length(lower)), call. = FALSE)
  }
  if (!is.null(seed) && !method %in% kOptimStochasticMethods) {
    stop(sprintf("`seed` only applies to the stochastic methods %s; got method \"%s\"",
                 paste(sprintf('"%s"', kOptimStochasticMethods), collapse = ", "), method),
         call. = FALSE)
  }
  optim_validate_control(control, method, label = "control")
  # `initial` is only read by methods that accept it; the others never look at it,
  # so a caller-supplied `initial` for one of those would silently do nothing.
  if (!is.null(initial) && !method %in% kOptimAcceptsInitial) {
    stop(sprintf("`initial` only applies to method(s) %s; got method \"%s\"",
                 paste(kOptimAcceptsInitial, collapse = ", "), method), call. = FALSE)
  }
  for (arg in c("constraints", "inner")) {
    if (!is.null(get(arg)) && !method %in% kOptimConstraintMethods) {
      stop(sprintf("`%s` only applies to method(s) %s; got method \"%s\"", arg,
                   paste(sprintf('"%s"', kOptimConstraintMethods), collapse = ", "), method),
           call. = FALSE)
    }
  }
  if (method %in% kOptimConstraintMethods) {
    if (!is.list(constraints) || length(constraints) == 0L) {
      stop(sprintf(paste0("method \"%s\" needs a non-empty list of `constraints`, each built by ",
                          "`optim_constraint()`"), method), call. = FALSE)
    }
    if (!all(vapply(constraints, inherits, logical(1), "corehydro_constraint"))) {
      stop("every element of `constraints` must come from `optim_constraint()`", call. = FALSE)
    }
    if (!is.null(inner)) {
      if (!is.list(inner) || is.null(inner$method)) {
        stop("`inner` must be a named list carrying at least a `method`", call. = FALSE)
      }
      bad <- setdiff(names(inner), kOptimInnerKeys)
      if (length(bad) > 0L) {
        stop(sprintf("unknown `inner` name(s): %s. Available: %s",
                     paste(bad, collapse = ", "), paste(kOptimInnerKeys, collapse = ", ")),
             call. = FALSE)
      }
      if (!inner$method %in% kOptimMethodNames) {
        stop(sprintf("`inner$method` must be one of %s; got \"%s\"",
                     paste(kOptimMethodNames, collapse = ", "), inner$method), call. = FALSE)
      }
      if (!is.null(inner$control)) {
        optim_validate_control(inner$control, inner$method, label = "inner$control")
      }
    }
  }
  # An `optim_constraint()` object has a serializable half (type/value/tolerance) and a function
  # half, and the two are paired POSITIONALLY by the C++ runner -- the serializable halves go into
  # the spec's `constraints` array in order, the functions into the callback list in the SAME
  # order. Split in one pass so the two can never fall out of step.
  constraint_specs <- NULL
  constraint_fns <- NULL
  if (!is.null(constraints)) {
    constraint_specs <- spec_array(lapply(constraints, function(cn) {
      list(type = cn$type, value = cn$value, tolerance = cn$tolerance)
    }))
    constraint_fns <- lapply(constraints, `[[`, "f")
  }
  spec <- to_spec_json(list(
    method = method, maximize = maximize,
    lower = if (is.null(lower)) NULL else optim_bound_spec(lower, allow_inf),
    upper = if (is.null(upper)) NULL else optim_bound_spec(upper, allow_inf),
    initial = if (is.null(initial)) NULL else spec_array(as.double(initial)),
    seed = if (is.null(seed)) NULL else as.integer(seed),
    constraints = constraint_specs,
    inner = if (is.null(inner)) NULL else optim_inner_spec(inner),
    control = optim_normalize_control(control)
  ))
  # The gradient and the constraint functions travel as EXTRA callbacks, not in the spec, so each
  # needs its own entry point (cpp11 registration is by signature). An absent gradient is the
  # ported classes' null Gradient, which falls back to numerical differentiation exactly as C#
  # does.
  r <- if (!is.null(constraint_fns)) {
    ch_optim_run_constrained_(spec, objective, constraint_fns)
  } else if (is.null(gradient)) {
    ch_optim_run_(spec, objective)
  } else {
    ch_optim_run_grad_(spec, objective, gradient)
  }
  # The three multiplier vectors are folded into one list, and are present only for the one method
  # that has multipliers at all.
  if (method %in% kOptimConstraintMethods) {
    r$multipliers <- list(equality = r$lambda, less_than = r$mu, greater_than = r$nu)
  }
  r$lambda <- NULL
  r$mu <- NULL
  r$nu <- NULL
  if (length(r$hessian) > 0L) {
    r$hessian <- matrix(r$hessian, nrow = r$hessian_dims[[1]], ncol = r$hessian_dims[[2]],
                        byrow = TRUE)
  } else {
    r$hessian <- NULL
  }
  r$hessian_dims <- NULL
  structure(r, class = "corehydro_optim")
}

#' @export
print.corehydro_optim <- function(x, ...) {
  cat(sprintf("<corehydro_optim> %s after %d iterations (%d evaluations)\n",
              x$status, x$iterations, x$function_evaluations))
  cat(sprintf("  value: %.8g\n", x$value))
  cat(sprintf("  parameters: %s\n", paste(format(x$parameters, digits = 6), collapse = ", ")))
  # Only "augmented_lagrange" has multipliers, and only the sets its own constraints populated:
  # each of the three is sized by counting the constraints of that type, so an empty one means the
  # problem carried no constraint of it and there is nothing to show.
  for (set in names(x$multipliers)) {
    if (length(x$multipliers[[set]]) > 0L) {
      cat(sprintf("  %s multipliers: %s\n", gsub("_", " ", set),
                  paste(format(x$multipliers[[set]], digits = 6), collapse = ", ")))
    }
  }
  invisible(x)
}
