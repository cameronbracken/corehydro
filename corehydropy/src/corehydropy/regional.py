"""Hosking-Wallis regional frequency analysis.

The ``"regional"`` toolbox group: the ported ``Numerics.Distributions.Regional`` namespace
(``RegionalData``, ``RegionalGrowthCurve``, ``RegionalHomogeneityTest``) over
``core/include/corehydro/numerics/support/toolbox/regional.hpp``.

Mirrors ``corehydror``'s regional verbs verb for verb.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .toolbox import _toolbox_run

__all__ = [
    "regional_data",
    "regional_growth_curve",
    "regional_homogeneity_test",
]

_HOMOGENEITY_FAMILIES = ("glo", "gev", "gno", "pe3", "gpa")


def _pick_moment_vector(mapping: Mapping, keys: tuple[str, ...], required: bool = True):
    """Internal: resolve one site L-moment vector from a mapping with key aliases."""
    present = [k for k in keys if k in mapping and mapping[k] is not None]
    if len(present) > 1:
        names = ", ".join(f"'{k}'" for k in present)
        raise ValueError(f"`sites` specifies conflicting aliases {names}; supply only one")
    if not present:
        if required:
            expected = " or ".join(f"'{k}'" for k in keys)
            raise ValueError(f"`sites` with `from_moments=True` requires key {expected}")
        return None
    return np.atleast_1d(np.asarray(mapping[present[0]], dtype=float)).ravel()


def _prepare_regional_inputs(sites, from_moments: bool = False, names=None):
    """Internal: coerce raw site samples or precomputed site L-moments to runner data/options."""
    options: dict = {"from_moments": bool(from_moments)}
    resolved_names = None

    if from_moments:
        if not isinstance(sites, Mapping):
            raise TypeError(
                "`sites` must be a dict/mapping of site L-moment vectors when `from_moments=True`"
            )
        n_arr = _pick_moment_vector(sites, ("n",), required=True)
        l1_arr = _pick_moment_vector(sites, ("l1", "mean"), required=True)
        l_cv_arr = _pick_moment_vector(sites, ("l_cv", "t"), required=True)
        t3_arr = _pick_moment_vector(sites, ("t3", "tau3"), required=True)
        t4_arr = _pick_moment_vector(sites, ("t4", "tau4"), required=True)
        t5_arr = _pick_moment_vector(sites, ("t5", "tau5"), required=False)

        k_sites = int(n_arr.size)
        for label, vec in (("l1", l1_arr), ("l_cv", l_cv_arr), ("t3", t3_arr), ("t4", t4_arr)):
            if vec.size != k_sites:
                raise ValueError(
                    f"`sites['{label}']` must have length {k_sites}, matching `n`; got {vec.size}"
                )
        data = [n_arr, l1_arr, l_cv_arr, t3_arr, t4_arr]
        if t5_arr is not None:
            if t5_arr.size != k_sites:
                raise ValueError(
                    f"`sites['t5']` must have length {k_sites}, matching `n`; got {t5_arr.size}"
                )
            data.append(t5_arr)
        if names is None and "names" in sites and sites["names"] is not None:
            names = sites["names"]
    else:
        if isinstance(sites, (str, bytes)):
            raise TypeError("`sites` must be a sequence of 1D numeric site samples")
        if isinstance(sites, Mapping):
            if names is None:
                names = list(sites.keys())
            raw_sites = list(sites.values())
        else:
            if isinstance(sites, np.ndarray) and sites.ndim == 1:
                raise ValueError(
                    "`sites` must be a sequence of 1D site samples (or a 2D array with one site "
                    "per row), not a single 1D array"
                )
            raw_sites = list(sites)
        if not raw_sites:
            raise ValueError("`sites` must contain at least one site")
        data = [np.atleast_1d(np.asarray(s, dtype=float)).ravel() for s in raw_sites]
        k_sites = len(data)

    if names is not None:
        resolved_names = [str(nm) for nm in names]
        if len(resolved_names) != k_sites:
            raise ValueError(
                f"`names` must have one entry per site ({k_sites}); got {len(resolved_names)}"
            )
        options["names"] = resolved_names
    else:
        resolved_names = [str(i + 1) for i in range(k_sites)]

    return data, options, resolved_names


def regional_data(
    sites,
    names=None,
    weights=None,
    significance: float = 0.10,
    from_moments: bool = False,
) -> dict:
    """Summarize multi-site data and compute Hosking-Wallis discordancy statistics.

    Mirrors the C# ``RegionalData`` class: aggregates site-level sample L-moments into regional
    record-length-weighted (or custom-weighted) averages and evaluates each site's discordancy
    measure :math:`D_i` alongside the critical value at ``significance``.

    Parameters
    ----------
    sites : sequence of array_like or Mapping
        When ``from_moments=False`` (default), a sequence (or mapping of name to sequence) of
        1-D numeric site samples. ``NaN`` entries mark missing years and are omitted per site.
        When ``from_moments=True``, a mapping with keys ``n``, ``l1`` (or ``mean``), ``l_cv``
        (or ``t``), ``t3`` (or ``tau3``), ``t4`` (or ``tau4``), and optional ``t5`` (or
        ``tau5``).
    names : sequence of str, optional
        Site names, one per site. Defaults to ``["1", "2", ...]`` (or the mapping keys when
        ``sites`` is a mapping with ``from_moments=False``).
    weights : array_like, optional
        Custom positive site weights for the regional L-moment averages. ``None`` uses record
        lengths.
    significance : float, default 0.10
        Significance level for the discordancy critical value (typically ``0.10`` or ``0.05``).
    from_moments : bool, default False
        Set ``True`` when ``sites`` carries precomputed site L-moments rather than raw samples.

    Returns
    -------
    dict
        Regional summary scalars (``n_sites``, ``total_n``, ``regional_l1``, ``regional_l2``,
        ``regional_t``, ``regional_t3``, ``regional_t4``, ``regional_t5``,
        ``discordancy_critical_value``), ``site_names`` (list of str), and ``sites`` (a dict
        of 1-D :class:`numpy.ndarray` keyed by ``n``, ``l1``, ``l2``, ``t``, ``t3``, ``t4``,
        ``discordancy``).
    """
    data, base_opts, resolved_names = _prepare_regional_inputs(
        sites, from_moments=from_moments, names=names
    )
    summary_opts = dict(base_opts, significance=float(significance))
    if weights is not None:
        summary_opts["weights"] = np.atleast_1d(np.asarray(weights, dtype=float)).ravel().tolist()

    summary = _toolbox_run("regional", "regional_summary", data, summary_opts)
    named = dict(zip(summary["names"], summary["values"]))

    site_res = _toolbox_run("regional", "regional_sites", data, base_opts)
    rows, cols = int(site_res["dims"][0]), int(site_res["dims"][1])
    table = np.asarray(site_res["values"], dtype=float).reshape(rows, cols)
    sites_dict = {
        col: table[:, j].astype(int) if col == "n" else table[:, j]
        for j, col in enumerate(site_res["names"])
    }

    return {
        "n_sites": int(named["n_sites"]),
        "total_n": int(named["total_n"]),
        "regional_l1": float(named["regional_l1"]),
        "regional_l2": float(named["regional_l2"]),
        "regional_t": float(named["regional_t"]),
        "regional_t3": float(named["regional_t3"]),
        "regional_t4": float(named["regional_t4"]),
        "regional_t5": float(named["regional_t5"]),
        "discordancy_critical_value": float(named["discordancy_critical_value"]),
        "site_names": resolved_names,
        "sites": sites_dict,
    }


def regional_growth_curve(
    sites=None,
    family: str = "gev",
    probabilities=(0.5, 0.9, 0.99),
    site_mean: float | None = None,
    from_moments: bool = False,
    l_cv: float | None = None,
    tau3: float | None = None,
    tau4: float | None = None,
    weights=None,
) -> dict:
    """Fit a Hosking-Wallis regional growth curve and compute site quantiles.

    Mirrors the C# ``RegionalGrowthCurve`` class. Accepts either multi-site data (raw samples
    or precomputed site L-moments) or direct regional L-moment ratios ``l_cv``/``tau3`` (and
    optional ``tau4`` for ``"kappa_four"``).

    Parameters
    ----------
    sites : sequence of array_like or Mapping, optional
        Multi-site data (see :func:`regional_data`). Omit to evaluate directly from ``l_cv``
        and ``tau3``.
    family : str, default "gev"
        Growth-curve distribution family: ``"glo"``, ``"gev"``, ``"gno"``, ``"pe3"``,
        ``"gpa"``, or ``"kappa_four"`` (full C# names are also accepted).
    probabilities : array_like, default (0.5, 0.9, 0.99)
        Non-exceedance probabilities in ``(0, 1)``.
    site_mean : float, optional
        Index flood (at-site mean) for single-site quantile scaling. When provided,
        ``site_quantiles`` is a 1-D array of length ``len(probabilities)``; when omitted and
        ``sites`` is provided, ``site_quantiles`` is a 2-D ``(K, m)`` array scaled by each
        site's mean.
    from_moments : bool, default False
        Set ``True`` when ``sites`` carries precomputed site L-moments.
    l_cv, tau3, tau4 : float, optional
        Direct regional L-moment ratios when ``sites`` is ``None``.
    weights : array_like, optional
        Optional site weights when ``sites`` is supplied.

    Returns
    -------
    dict
        Keys ``family``, ``parameters`` (dict of named parameters), ``probabilities``
        (:class:`numpy.ndarray`), ``growth_factors`` (:class:`numpy.ndarray`), and
        ``site_quantiles`` (:class:`numpy.ndarray` or ``None`` when neither ``sites`` nor
        ``site_mean`` is given).
    """
    has_direct = l_cv is not None or tau3 is not None or tau4 is not None
    if sites is not None and has_direct:
        raise ValueError(
            "supply either `sites` or direct L-moment ratios (`l_cv`, `tau3`, `tau4`), not both"
        )
    if sites is None and (l_cv is None or tau3 is None):
        raise ValueError("`regional_growth_curve` requires either `sites` or both `l_cv` and `tau3`")

    probs = np.atleast_1d(np.asarray(probabilities, dtype=float)).ravel()
    if sites is not None:
        data, options, _ = _prepare_regional_inputs(sites, from_moments=from_moments)
        if weights is not None:
            options["weights"] = np.atleast_1d(np.asarray(weights, dtype=float)).ravel().tolist()
    else:
        data = []
        options = {"l_cv": float(l_cv), "tau3": float(tau3)}
        if tau4 is not None:
            options["tau4"] = float(tau4)

    options["family"] = str(family)
    options["probabilities"] = probs.tolist()

    param_res = _toolbox_run("regional", "regional_growth_parameters", data, options)
    parameters = dict(zip(param_res["names"], (float(v) for v in param_res["values"])))

    gf_res = _toolbox_run("regional", "regional_growth_factors", data, options)
    growth_factors = np.asarray(gf_res["values"], dtype=float)

    if site_mean is not None:
        q_opts = dict(options, site_mean=float(site_mean))
        q_res = _toolbox_run("regional", "regional_site_quantiles", data, q_opts)
        site_quantiles = np.asarray(q_res["values"], dtype=float)
    elif sites is not None:
        q_res = _toolbox_run("regional", "regional_site_quantiles", data, options)
        site_quantiles = np.asarray(q_res["values"], dtype=float).reshape(
            int(q_res["dims"][0]), int(q_res["dims"][1])
        )
    else:
        site_quantiles = None

    return {
        "family": str(family),
        "parameters": parameters,
        "probabilities": probs,
        "growth_factors": growth_factors,
        "site_quantiles": site_quantiles,
    }


def regional_homogeneity_test(
    sites,
    simulations: int = 500,
    seed: int = 12345,
    critical_value: float = 1.64,
    from_moments: bool = False,
) -> dict:
    """Hosking-Wallis regional heterogeneity (H) and goodness-of-fit (Z) tests.

    Mirrors the C# ``RegionalHomogeneityTest`` class: fits a regional four-parameter Kappa
    parent distribution (falling back to GLO when Kappa is infeasible), simulates
    ``simulations`` homogeneous regions with the observed site record lengths, and computes the
    three heterogeneity statistics ``h1``, ``h2``, ``h3`` and the five candidate-family
    goodness-of-fit ``Z`` statistics (GLO, GEV, GNO, PE3, GPA).

    Parameters
    ----------
    sites : sequence of array_like or Mapping
        Multi-site data (see :func:`regional_data`).
    simulations : int, default 500
        Number of Monte Carlo regional simulations.
    seed : int, default 12345
        PRNG seed for reproducible simulations.
    critical_value : float, default 1.64
        Threshold on :math:`|Z|` used to determine ``acceptable`` candidate families.
    from_moments : bool, default False
        Set ``True`` when ``sites`` carries precomputed site L-moments.

    Returns
    -------
    dict
        Keys ``h1``, ``h2``, ``h3``, ``observed_v``, ``sim_mean_v``, ``sim_sd_v``,
        ``kappa_parameters`` (dict ``xi``, ``alpha``, ``k``, ``h``), ``is_glo_parent`` (bool),
        ``nonpositive_mean_simulations`` (int), ``tau4_bias``, ``tau4_sd``, ``z`` (dict keyed
        by ``glo``, ``gev``, ``gno``, ``pe3``, ``gpa``), ``tau4`` (dict with the same keys),
        and ``acceptable`` (list of acceptable family names).
    """
    data, options, _ = _prepare_regional_inputs(sites, from_moments=from_moments)
    options.update({
        "simulations": int(simulations),
        "seed": int(seed),
        "critical_value": float(critical_value),
    })
    r = _toolbox_run("regional", "regional_homogeneity", data, options)
    named = dict(zip(r["names"], r["values"]))

    return {
        "h1": float(named["h1"]),
        "h2": float(named["h2"]),
        "h3": float(named["h3"]),
        "observed_v": np.array(
            [named["observed_v1"], named["observed_v2"], named["observed_v3"]], dtype=float
        ),
        "sim_mean_v": np.array(
            [named["sim_mean_v1"], named["sim_mean_v2"], named["sim_mean_v3"]], dtype=float
        ),
        "sim_sd_v": np.array(
            [named["sim_sd_v1"], named["sim_sd_v2"], named["sim_sd_v3"]], dtype=float
        ),
        "kappa_parameters": {
            "xi": float(named["kappa_xi"]),
            "alpha": float(named["kappa_alpha"]),
            "k": float(named["kappa_k"]),
            "h": float(named["kappa_h"]),
        },
        "is_glo_parent": bool(named["is_glo_parent"] != 0.0),
        "nonpositive_mean_simulations": int(named["nonpositive_mean_simulations"]),
        "tau4_bias": float(named["tau4_bias"]),
        "tau4_sd": float(named["tau4_sd"]),
        "z": {fam: float(named[f"z_{fam}"]) for fam in _HOMOGENEITY_FAMILIES},
        "tau4": {fam: float(named[f"tau4_{fam}"]) for fam in _HOMOGENEITY_FAMILIES},
        "acceptable": [
            fam for fam in _HOMOGENEITY_FAMILIES if named[f"acceptable_{fam}"] != 0.0
        ],
    }
