# The "regional" toolbox group (Numerics v2.3.0): the ported Hosking-Wallis regional frequency
# analysis layer (RegionalData, RegionalGrowthCurve, RegionalHomogeneityTest) over
# core/include/corehydro/numerics/support/toolbox/regional.hpp.
#
# Mirrors corehydropy's regional module verb for verb.

# Internal: exact-name lookup across aliases (avoids R's `$` partial matching, where `$t` would
# match `$t3` or `$tau3`).
regional_pick_field <- function(obj, aliases, label, required = TRUE) {
  for (nm in aliases) {
    val <- obj[[nm, exact = TRUE]]
    if (!is.null(val)) {
      if (!is.numeric(val)) {
        stop(sprintf("`sites$%s` must be numeric", nm), call. = FALSE)
      }
      return(as.double(val))
    }
  }
  if (required) {
    stop(sprintf(
      "`sites` with `from_moments = TRUE` must provide %s (%s)",
      label, paste(sprintf("`%s`", aliases), collapse = " or ")
    ), call. = FALSE)
  }
  NULL
}

# Internal: prepare `(data, options, site_names)` for every regional toolbox verb.
regional_prepare_sites <- function(sites, names = NULL, from_moments = FALSE) {
  from_moments <- isTRUE(from_moments)
  site_names <- names

  if (!from_moments) {
    if (!is.list(sites) || is.data.frame(sites) || length(sites) == 0L) {
      stop("`sites` must be a non-empty list of numeric sample vectors when `from_moments = FALSE`",
           call. = FALSE)
    }
    if (is.null(site_names)) {
      nms <- base::names(sites)
      if (!is.null(nms) && all(nzchar(nms))) {
        site_names <- nms
      }
    }
    data <- lapply(seq_along(sites), function(i) {
      s <- sites[[i]]
      if (!is.numeric(s)) {
        stop(sprintf("site %d in `sites` must be a numeric vector", i), call. = FALSE)
      }
      as.double(s)
    })
    k <- length(data)
  } else {
    if (!is.list(sites) && !is.data.frame(sites)) {
      stop("`sites` must be a data.frame or named list when `from_moments = TRUE`", call. = FALSE)
    }
    if (is.null(site_names)) {
      for (nm in c("name", "names", "site", "sites")) {
        cand <- sites[[nm, exact = TRUE]]
        if (!is.null(cand) && is.character(cand)) {
          site_names <- cand
          break
        }
      }
    }
    n_vec <- regional_pick_field(sites, c("n", "record_lengths"), "record lengths")
    l1_vec <- regional_pick_field(sites, c("l1", "mean"), "site means")
    lcv_vec <- regional_pick_field(sites, c("l_cv", "t"), "site L-CV values")
    t3_vec <- regional_pick_field(sites, c("t3", "tau3"), "site L-skewness")
    t4_vec <- regional_pick_field(sites, c("t4", "tau4"), "site L-kurtosis")
    t5_vec <- regional_pick_field(sites, c("t5", "tau5"), "site tau5", required = FALSE)
    data <- list(n_vec, l1_vec, lcv_vec, t3_vec, t4_vec)
    if (!is.null(t5_vec) && length(t5_vec) > 0L) {
      data[[6L]] <- t5_vec
    }
    k <- length(n_vec)
  }

  opts <- list(from_moments = from_moments)
  if (!is.null(site_names)) {
    site_names <- as.character(site_names)
    if (length(site_names) != k) {
      stop(sprintf("`names` must have one entry per site; got %d for %d site(s)",
                   length(site_names), k), call. = FALSE)
    }
    opts$names <- spec_array(site_names)
  }
  list(data = data, opts = opts, site_names = site_names)
}

#' Regional L-moment summary and Hosking-Wallis discordancy
#'
#' Mirrors the C# `RegionalData` class of the Numerics library: computes site-level sample
#' L-moments, Hosking-Wallis discordancy statistics \eqn{D_i}, record-length-weighted (or
#' custom-weighted) regional average L-moment ratios, and the discordancy critical value.
#'
#' @param sites when `from_moments = FALSE` (the default), a non-empty list of numeric sample
#'   vectors, one per site (`NA` entries represent missing years and are omitted; each site needs
#'   at least 4 finite observations and a positive sample mean). When `from_moments = TRUE`, a
#'   data frame or named list providing precomputed site L-moments with columns/fields `n`,
#'   `l1` (or `mean`), `l_cv` (or `t`), `t3` (or `tau3`), `t4` (or `tau4`), and optional
#'   `t5` (or `tau5`).
#' @param names optional character vector of site names, one per site. When omitted and `sites`
#'   is a named list (or carries a character `name`/`names` column), those names are used.
#' @param weights optional numeric vector of non-negative custom site weights used for the
#'   regional average L-moments. `NULL` (the default) weights by site record length `n`.
#' @param significance significance level for the Hosking-Wallis discordancy critical value:
#'   `0.10` (the default) or `0.05`.
#' @param from_moments logical; `FALSE` (default) treats `sites` as raw per-site sample vectors,
#'   `TRUE` as precomputed site L-moment summaries.
#' @return a list with summary scalars `n_sites`, `total_n`, `regional_l1`, `regional_l2`,
#'   `regional_t`, `regional_t3`, `regional_t4`, `regional_t5`, and `discordancy_critical_value`,
#'   plus a `sites` data frame with columns `n`, `l1`, `l2`, `t`, `t3`, `t4`, and `discordancy`.
#' @seealso [regional_growth_curve()], [regional_homogeneity_test()].
#' @examples
#' sites <- list(
#'   A = c(100, 120, 135, 110, 150, 125, 140, 115, 130, 145),
#'   B = c(200, 230, 260, 210, 290, 240, 275, 225, 255, 280),
#'   C = c(50, 58, 66, 54, 72, 61, 68, 56, 63, 70),
#'   D = c(300, 345, 390, 320, 430, 360, 410, 335, 380, 420)
#' )
#' rd <- regional_data(sites)
#' rd$regional_t
#' rd$sites
#' @export
regional_data <- function(sites, names = NULL, weights = NULL, significance = 0.10,
                          from_moments = FALSE) {
  prep <- regional_prepare_sites(sites, names = names, from_moments = from_moments)
  if (!is.numeric(significance) || length(significance) != 1L || !is.finite(significance)) {
    stop("`significance` must be a single finite number (0.10 or 0.05)", call. = FALSE)
  }
  summary_opts <- prep$opts
  summary_opts$significance <- as.double(significance)
  if (!is.null(weights)) {
    if (!is.numeric(weights) || length(weights) == 0L) {
      stop("`weights` must be a non-empty numeric vector", call. = FALSE)
    }
    summary_opts$weights <- spec_array(as.double(weights))
  }

  sr <- toolbox_run("regional", "regional_summary", prep$data, summary_opts)
  sm <- stats::setNames(sr$values, sr$names)

  st <- toolbox_run("regional", "regional_sites", prep$data, prep$opts)
  sites_mat <- matrix(st$values, nrow = st$dims[[1]], ncol = st$dims[[2]], byrow = TRUE)
  sites_df <- as.data.frame(sites_mat)
  colnames(sites_df) <- st$names
  sites_df$n <- as.integer(sites_df$n)
  if (!is.null(prep$site_names) && !anyDuplicated(prep$site_names)) {
    rownames(sites_df) <- prep$site_names
  }

  list(
    n_sites = as.integer(sm[["n_sites"]]),
    total_n = as.integer(sm[["total_n"]]),
    regional_l1 = unname(sm[["regional_l1"]]),
    regional_l2 = unname(sm[["regional_l2"]]),
    regional_t = unname(sm[["regional_t"]]),
    regional_t3 = unname(sm[["regional_t3"]]),
    regional_t4 = unname(sm[["regional_t4"]]),
    regional_t5 = unname(sm[["regional_t5"]]),
    discordancy_critical_value = unname(sm[["discordancy_critical_value"]]),
    sites = sites_df
  )
}

#' Fit a Hosking-Wallis regional growth curve and site quantiles
#'
#' Mirrors the C# `RegionalGrowthCurve` class of the Numerics library: fits one of the six
#' supported dimensionless regional distributions (mean 1) by regional L-moments, evaluates growth
#' factors \eqn{q(F)} at `probabilities`, and scales them into site quantiles \eqn{\hat{Q}_i(F) =
#' \hat{\mu}_i q(F)} when site data or `site_mean` is supplied.
#'
#' @param sites optional site data (same shapes as [regional_data()]). Omit when passing scalar
#'   regional L-moment ratios `l_cv` and `tau3` (and optional `tau4`) directly.
#' @param family growth curve distribution family: `"glo"`, `"gev"` (default), `"gno"`, `"pe3"`,
#'   `"gpa"`, or `"kappa_four"` (their full C# names such as `"GeneralizedExtremeValue"` are also
#'   accepted).
#' @param probabilities numeric vector of non-exceedance probabilities in `(0, 1)`.
#' @param site_mean optional single positive index-flood mean used to scale growth factors into
#'   quantiles for one site (overrides multi-site scaling when `sites` is also supplied).
#' @param from_moments logical; passed through when `sites` is supplied. Default `FALSE`.
#' @param l_cv,tau3,tau4 scalar regional L-moment ratios used when `sites` is `NULL` (`tau4` is
#'   required for `family = "kappa_four"`).
#' @param weights optional custom site weights when `sites` is supplied.
#' @return a list with `family`, `parameters` (named numeric vector), `probabilities`,
#'   `growth_factors`, and -- when `sites` or `site_mean` is supplied -- `site_quantiles` (a
#'   numeric vector when `site_mean` is given, or a sites-by-probabilities matrix when `sites` is
#'   given).
#' @seealso [regional_data()], [regional_homogeneity_test()].
#' @examples
#' curve <- regional_growth_curve(
#'   family = "gev",
#'   l_cv = 0.20,
#'   tau3 = 0.15,
#'   probabilities = c(0.5, 0.9, 0.99),
#'   site_mean = 1000
#' )
#' curve$growth_factors
#' curve$site_quantiles
#' @export
regional_growth_curve <- function(sites = NULL, family = "gev", probabilities = c(0.5, 0.9, 0.99),
                                  site_mean = NULL, from_moments = FALSE, l_cv = NULL,
                                  tau3 = NULL, tau4 = NULL, weights = NULL) {
  if (!is.character(family) || length(family) != 1L || !nzchar(family)) {
    stop("`family` must be a single non-empty distribution family name", call. = FALSE)
  }
  if (!is.numeric(probabilities) || length(probabilities) == 0L) {
    stop("`probabilities` must be a non-empty numeric vector", call. = FALSE)
  }

  has_sites <- !is.null(sites)
  has_direct <- !is.null(l_cv) || !is.null(tau3) || !is.null(tau4)
  if (has_sites && has_direct) {
    stop("specify either `sites` or direct regional moments (`l_cv`/`tau3`/`tau4`), not both",
         call. = FALSE)
  }
  if (!has_sites && (is.null(l_cv) || is.null(tau3))) {
    stop("supply either `sites` or both `l_cv` and `tau3`", call. = FALSE)
  }

  if (has_sites) {
    prep <- regional_prepare_sites(sites, from_moments = from_moments)
    data <- prep$data
    opts <- prep$opts
    if (!is.null(weights)) {
      if (!is.numeric(weights) || length(weights) == 0L) {
        stop("`weights` must be a non-empty numeric vector", call. = FALSE)
      }
      opts$weights <- spec_array(as.double(weights))
    }
  } else {
    data <- list()
    opts <- list(l_cv = as.double(l_cv), tau3 = as.double(tau3))
    if (!is.null(tau4)) opts$tau4 <- as.double(tau4)
  }

  opts$family <- family
  rp <- toolbox_run("regional", "regional_growth_parameters", data, opts)
  opts_probs <- c(opts, list(probabilities = spec_array(as.double(probabilities))))
  rgf <- toolbox_run("regional", "regional_growth_factors", data, opts_probs)

  out <- list(
    family = family,
    parameters = stats::setNames(rp$values, rp$names),
    probabilities = as.double(probabilities),
    growth_factors = rgf$values
  )

  if (!is.null(site_mean)) {
    if (!is.numeric(site_mean) || length(site_mean) != 1L || !is.finite(site_mean)) {
      stop("`site_mean` must be a single finite number", call. = FALSE)
    }
    opts_sq <- c(opts_probs, list(site_mean = as.double(site_mean)))
    out$site_quantiles <- toolbox_run("regional", "regional_site_quantiles", data, opts_sq)$values
  } else if (has_sites) {
    sq <- toolbox_run("regional", "regional_site_quantiles", data, opts_probs)
    out$site_quantiles <- matrix(sq$values, nrow = sq$dims[[1]], ncol = sq$dims[[2]], byrow = TRUE)
  }

  out
}

#' Hosking-Wallis heterogeneity and goodness-of-fit tests
#'
#' Mirrors the C# `RegionalHomogeneityTest` class of the Numerics library: fits a four-parameter
#' Kappa parent distribution (falling back to Generalized Logistic when the regional L-moment
#' ratios lie outside the Kappa region), simulates `simulations` synthetic homogeneous regions
#' from a seeded Mersenne Twister, and computes heterogeneity statistics \eqn{H_1, H_2, H_3} and
#' goodness-of-fit statistics \eqn{Z^{\mathrm{DIST}}} for the five three-parameter candidate
#' families (`glo`, `gev`, `gno`, `pe3`, `gpa`).
#'
#' @param sites site data (same shapes as [regional_data()]).
#' @param simulations number of Monte Carlo homogeneous-region simulations. Default `500L`.
#' @param seed integer PRNG seed for reproducibility (bit-identical across R and Python). Default
#'   `12345L`.
#' @param critical_value threshold on \eqn{|Z^{\mathrm{DIST}}|} defining acceptable candidate
#'   distributions. Default `1.64`.
#' @param from_moments logical; `FALSE` (default) treats `sites` as raw per-site samples, `TRUE`
#'   as precomputed site L-moments.
#' @return a list with:
#'   * `h1`, `h2`, `h3`: the three Hosking-Wallis heterogeneity statistics;
#'   * `observed_v`, `sim_mean_v`, `sim_sd_v`: length-3 numeric vectors of observed dispersion
#'     statistics and their simulated means and standard deviations;
#'   * `kappa_parameters`: named numeric vector `c(xi, alpha, k, h)` of the fitted parent;
#'   * `is_glo_parent`: logical indicating whether the Generalized Logistic fallback was used;
#'   * `nonpositive_mean_simulations`: integer count of simulated regions skipped due to a
#'     non-positive site sample mean;
#'   * `tau4_bias`, `tau4_sd`: Monte Carlo bias and standard deviation of regional L-kurtosis;
#'   * `z`: named numeric vector of \eqn{Z^{\mathrm{DIST}}} statistics (`glo`, `gev`, `gno`,
#'     `pe3`, `gpa`);
#'   * `tau4`: named numeric vector of theoretical \eqn{\tau_4} values for the five candidates;
#'   * `acceptable`: character vector of candidate family names with
#'     \eqn{|Z^{\mathrm{DIST}}| \le \text{critical\_value}}.
#' @seealso [regional_data()], [regional_growth_curve()].
#' @examples
#' moments <- data.frame(
#'   n = c(30, 25, 40, 35, 28),
#'   l1 = c(100, 150, 200, 120, 180),
#'   l_cv = c(0.20, 0.21, 0.19, 0.22, 0.20),
#'   t3 = c(0.15, 0.17, 0.14, 0.16, 0.15),
#'   t4 = c(0.14, 0.15, 0.13, 0.16, 0.14)
#' )
#' res <- regional_homogeneity_test(moments, simulations = 100L, seed = 12345L,
#'                                  from_moments = TRUE)
#' res$h1
#' res$acceptable
#' @export
regional_homogeneity_test <- function(sites, simulations = 500L, seed = 12345L,
                                      critical_value = 1.64, from_moments = FALSE) {
  prep <- regional_prepare_sites(sites, from_moments = from_moments)
  if (!is.numeric(simulations) || length(simulations) != 1L || !is.finite(simulations) ||
      simulations < 1) {
    stop("`simulations` must be a single positive integer", call. = FALSE)
  }
  if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed)) {
    stop("`seed` must be a single finite integer", call. = FALSE)
  }
  if (!is.numeric(critical_value) || length(critical_value) != 1L || !is.finite(critical_value) ||
      critical_value < 0) {
    stop("`critical_value` must be a single non-negative finite number", call. = FALSE)
  }
  opts <- c(prep$opts, list(
    simulations = as.integer(simulations),
    seed = as.integer(seed),
    critical_value = as.double(critical_value)
  ))
  r <- toolbox_run("regional", "regional_homogeneity", prep$data, opts)
  v <- stats::setNames(r$values, r$names)
  fams <- c("glo", "gev", "gno", "pe3", "gpa")
  list(
    h1 = unname(v[["h1"]]),
    h2 = unname(v[["h2"]]),
    h3 = unname(v[["h3"]]),
    observed_v = unname(c(v[["observed_v1"]], v[["observed_v2"]], v[["observed_v3"]])),
    sim_mean_v = unname(c(v[["sim_mean_v1"]], v[["sim_mean_v2"]], v[["sim_mean_v3"]])),
    sim_sd_v = unname(c(v[["sim_sd_v1"]], v[["sim_sd_v2"]], v[["sim_sd_v3"]])),
    kappa_parameters = c(
      xi = unname(v[["kappa_xi"]]),
      alpha = unname(v[["kappa_alpha"]]),
      k = unname(v[["kappa_k"]]),
      h = unname(v[["kappa_h"]])
    ),
    is_glo_parent = unname(v[["is_glo_parent"]]) != 0,
    nonpositive_mean_simulations = as.integer(unname(v[["nonpositive_mean_simulations"]])),
    tau4_bias = unname(v[["tau4_bias"]]),
    tau4_sd = unname(v[["tau4_sd"]]),
    z = stats::setNames(unname(v[paste0("z_", fams)]), fams),
    tau4 = stats::setNames(unname(v[paste0("tau4_", fams)]), fams),
    acceptable = fams[unname(v[paste0("acceptable_", fams)]) != 0]
  )
}
