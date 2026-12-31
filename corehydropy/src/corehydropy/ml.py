"""Machine learning.

The "ml" toolbox group: the whole ported ``Numerics.MachineLearning`` namespace -- eight
supervised learners (decision trees, random forests, k-nearest neighbors, Gaussian naive Bayes,
generalized linear models, Gaussian process regression, kriging, elastic net regression) and
four unsupervised ones (k-means, Gaussian mixture models, Jenks natural breaks, principal
component analysis) -- over ``core/include/corehydro/numerics/support/toolbox/ml.hpp``.

Mirrors corehydror's own ml.R; both packages share every signature, default and error message,
so a change here is not one-sided.
"""

from __future__ import annotations

import builtins
import secrets
import numpy as np

from .toolbox import _toolbox_run

__all__ = [
    "ml_kmeans",
    "ml_gaussian_mixture",
    "ml_jenks_breaks",
    "ml_decision_tree",
    "ml_random_forest",
    "ml_knn",
    "ml_naive_bayes",
    "ml_glm",
    "ml_gpr",
    "ml_kriging",
    "variogram_semivariance",
    "variogram_covariance",
    "ml_elastic_net",
    "ml_pca",
    "ml_pca_inverse_transform",
]


def _ml_matrix(x, arg: str = "x") -> np.ndarray:
    """Coerce a predictor argument to a 2-D float array with one row per observation.

    Raises the same message corehydror's `ml_matrix()` raises rather than letting numpy's own
    "could not convert string to float" through, so a non-numeric argument reads the same way in
    both languages.
    """
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"`{arg}` must be numeric") from None
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"`{arg}` must be one- or two-dimensional")
    return a


def _ml_flat(a: np.ndarray) -> list[float]:
    """Flatten ROW-MAJOR, the layout the shared runner assumes (see ml.hpp's file header)."""
    return [float(v) for v in np.ascontiguousarray(a, dtype=float).ravel(order="C")]


def _ml_check_xy(x: np.ndarray, y) -> np.ndarray:
    ya = np.asarray(y, dtype=float).ravel()
    if ya.size != x.shape[0]:
        raise ValueError(
            f"`y` must be numeric with one value per row of `x`; got {ya.size} and {x.shape[0]}"
        )
    return ya


def _ml_newdata(newdata, x: np.ndarray) -> np.ndarray:
    nd = _ml_matrix(newdata, "newdata")
    if nd.shape[1] != x.shape[1]:
        raise ValueError(
            "`newdata` must have the same number of columns as `x`; "
            f"got {nd.shape[1]} and {x.shape[1]}"
        )
    return nd


def _ml_reshape(r: dict) -> np.ndarray:
    """Reshape a runner result carrying ``dims`` back into a 2-D array (the runner is row-major)."""
    return np.asarray(r["values"], dtype=float).reshape(r["dims"][0], r["dims"][1])


def _choice(value, choices, what: str) -> str:
    if value not in choices:
        raise ValueError(f"unknown {what} '{value}'; expected one of {', '.join(choices)}")
    return str(value)


def _ml_resolve_seed(seed: int | None, *, allow_nonpositive: bool = False) -> int:
    """Resolve ONE PRNG seed shared across multi-call stateless ML verbs.

    When ``allow_nonpositive`` is ``False`` (``ml_kmeans``, ``ml_gaussian_mixture``), passing
    ``seed <= 0`` (including ``None`` -> -1) to separate ``_toolbox_run()`` calls invokes C++'s
    clock-seeded ``MersenneTwister`` with a different counter on each call, returning means,
    labels, and sigmas from independent fits, so any ``seed <= 0`` draws one shared positive seed.

    When ``allow_nonpositive`` is ``True`` (``ml_gpr``, ``ml_elastic_net``), C++ seeds
    ``MersenneTwister(static_cast<uint32_t>(seed))`` directly, so ``seed = 0`` (and any explicit
    integer) is deterministic; only ``seed is None`` draws a fresh shared seed.
    """
    if seed is None:
        return secrets.randbelow(2147483647) + 1
    if isinstance(seed, bool):
        raise TypeError("`seed` must be an integer or None")
    s = int(seed)
    if allow_nonpositive:
        return s
    return (secrets.randbelow(2147483647) + 1) if s <= 0 else s


def ml_kmeans(x, k: int, seed: int | None = None, kmeans_plus_plus: bool = True,
              max_iterations: int = 1000) -> dict:
    """k-means clustering.

    Mirrors the C# ``KMeans`` class: partitions the rows of ``x`` into ``k`` clusters, each row
    belonging to the cluster with the nearest centroid. Initialization is k-means++ by default.

    Two details inherited from upstream are worth knowing:

    - ``labels`` are 0-BASED in both Python and R, matching the library's own indexing (the same
      choice :func:`shortest_path` made for node indices).
    - ``k`` must be between 1 and the number of rows. Empty clusters are relocated to distinct
      farthest observations, and a one-cluster fit reports the sample mean.

    Parameters
    ----------
    x : array_like
        A 2-D array with one row per observation, or a 1-D array for a single feature.
    k : int
        The number of clusters.
    seed : int, optional
        PRNG seed. ``None`` (the default) uses the computer clock, so the fit is not
        reproducible; supply a seed for a reproducible fit.
    kmeans_plus_plus : bool, default True
        Use k-means++ initialization rather than a uniform draw.
    max_iterations : int, default 1000
        The iteration cap.

    Returns
    -------
    dict
        ``means`` (a ``k`` by ``x.shape[1]`` array of centroids), ``labels`` (a 0-based integer
        array, one per row of ``x``), and ``iterations``.

    Examples
    --------
    >>> from corehydropy import ml_kmeans
    >>> x = [[1, 2], [1.2, 2.1], [0.8, 1.9], [8, 9], [8.3, 9.2], [7.9, 8.8]]
    >>> fit = ml_kmeans(x, k=2, seed=12345)
    >>> fit["means"].shape
    (2, 2)
    """
    xa = _ml_matrix(x)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "k": int(k),
        "seed": _ml_resolve_seed(seed),
        "kmeans_plus_plus": bool(kmeans_plus_plus),
        "max_iterations": int(max_iterations),
    }
    data = [_ml_flat(xa)]
    return {
        "means": _ml_reshape(_toolbox_run("ml", "kmeans_means", data, options)),
        "labels": np.asarray(
            _toolbox_run("ml", "kmeans_labels", data, options)["values"], dtype=int
        ),
        "iterations": int(_toolbox_run("ml", "kmeans_iterations", data, options)["values"][0]),
    }


def ml_gaussian_mixture(x, k: int, seed: int | None = None, kmeans_plus_plus: bool = True,
                        max_iterations: int = 1000, tolerance: float = 1e-8) -> dict:
    """Gaussian mixture model.

    Mirrors the C# ``GaussianMixtureModel`` class: fits a mixture of ``k`` multivariate normals
    by expectation-maximization, initialized from a k-means fit. It generalizes
    :func:`ml_kmeans` by carrying a full covariance per component rather than only a centre.

    ``labels`` are 0-BASED, as in :func:`ml_kmeans`. ``log_likelihood`` is the full normalized
    mixture log likelihood from the latest expectation step, including when the fit reaches
    ``max_iterations``.

    Parameters
    ----------
    x : array_like
        A 2-D array with one row per observation, or a 1-D array.
    k : int
        The number of mixture components.
    seed : int, optional
        PRNG seed; ``None`` uses the computer clock.
    kmeans_plus_plus : bool, default True
        Use k-means++ initialization for the starting fit.
    max_iterations : int, default 1000
        The EM iteration cap.
    tolerance : float, default 1e-8
        The relative convergence tolerance on the log-likelihood.

    Returns
    -------
    dict
        ``means`` (``k`` by p), ``sigmas`` (a length-``k`` list of p-by-p covariance arrays),
        ``weights``, ``labels`` (0-based), ``log_likelihood``, and ``iterations``.

    Examples
    --------
    >>> from corehydropy import ml_gaussian_mixture
    >>> x = [1, 1.2, 0.9, 1.1, 1.05, 8, 8.3, 7.9, 8.1, 8.2, 1.0, 8.0]
    >>> fit = ml_gaussian_mixture(x, k=2, seed=12345)
    >>> len(fit["sigmas"])
    2
    """
    xa = _ml_matrix(x)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "k": int(k),
        "seed": _ml_resolve_seed(seed),
        "kmeans_plus_plus": bool(kmeans_plus_plus),
        "max_iterations": int(max_iterations),
        "tolerance": float(tolerance),
    }
    data = [_ml_flat(xa)]
    stacked = _ml_reshape(_toolbox_run("ml", "gmm_sigmas", data, options))
    p = int(xa.shape[1])
    sigmas = [stacked[i * p:(i + 1) * p, :] for i in range(int(k))]
    return {
        "means": _ml_reshape(_toolbox_run("ml", "gmm_means", data, options)),
        "sigmas": sigmas,
        "weights": np.asarray(_toolbox_run("ml", "gmm_weights", data, options)["values"]),
        "labels": np.asarray(
            _toolbox_run("ml", "gmm_labels", data, options)["values"], dtype=int
        ),
        "log_likelihood": float(
            _toolbox_run("ml", "gmm_log_likelihood", data, options)["values"][0]
        ),
        "iterations": int(_toolbox_run("ml", "gmm_iterations", data, options)["values"][0]),
    }


def ml_jenks_breaks(x, n_clusters: int, is_data_sorted: bool = False) -> dict:
    """Jenks natural breaks classification.

    Mirrors the C# ``JenksNaturalBreaks`` class: partitions a one-dimensional sample into
    ``n_clusters`` classes minimizing the within-class sum of squared deviations.

    Upstream fails on fully degenerate input: if every value of ``x`` is identical, the
    underlying algorithm computes a negative class boundary and errors. Any spread at all is
    fine, including heavily tied data.

    Parameters
    ----------
    x : array_like
        The values to classify.
    n_clusters : int
        The number of classes. Must be at least 1 and no more than ``len(x)``.
    is_data_sorted : bool, default False
        Set ``True`` to skip the internal sort when ``x`` is already ascending.

    Returns
    -------
    dict
        ``breaks`` (each class's maximum value), ``clusters`` (an ``n_clusters`` by 8 array with
        columns ``start_index``, ``end_index``, ``count``, ``min``, ``max``, ``sum``,
        ``average``, ``variance``; the two index columns are 0-based positions into the SORTED
        data), and ``gvf``, the goodness-of-variance-fit measure, which approaches 1 for a better
        fit.

    Examples
    --------
    >>> from corehydropy import ml_jenks_breaks
    >>> x = [1, 1.2, 1.4, 8, 8.3, 8.6, 30, 31, 32]
    >>> len(ml_jenks_breaks(x, n_clusters=3)["breaks"])
    3
    """
    data = [[float(v) for v in np.asarray(x, dtype=float).ravel()]]
    options = {"n_clusters": int(n_clusters), "is_data_sorted": bool(is_data_sorted)}
    return {
        "breaks": np.asarray(_toolbox_run("ml", "jenks_breaks", data, options)["values"]),
        "clusters": _ml_reshape(_toolbox_run("ml", "jenks_clusters", data, options)),
        "gvf": float(_toolbox_run("ml", "jenks_gvf", data, options)["values"][0]),
    }


def ml_decision_tree(x, y, newdata, seed: int | None = None, regression: bool = True,
                     features: int | None = None, minimum_split_size: int = 2,
                     max_depth: int = 100) -> np.ndarray:
    """Decision tree regression or classification.

    Mirrors the C# ``DecisionTree`` class: recursively splits the training data on the feature
    and threshold that most reduce variance (regression) or most increase information gain
    (classification), then predicts by walking a new observation down the tree.

    Pure nodes stop in both regression and classification. ``minimum_split_size`` and
    ``max_depth`` provide additional controls over tree size.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation.
    y : array_like
        The training response, one value per row of ``x``.
    newdata : array_like
        Predictors to predict for, with the same number of columns as ``x``.
    seed : int, optional
        PRNG seed for the random feature subsets; ``None`` uses the computer clock.
    regression : bool, default True
        ``True`` fits a regression tree; ``False`` a classifier.
    features : int, optional
        The number of random features to consider at each split. ``None`` (the default) uses the
        library's own ``max(1, x.shape[1] - 1)``.
    minimum_split_size : int, default 2
        The smallest node the tree will split.
    max_depth : int, default 100
        The recursion cap.

    Returns
    -------
    numpy.ndarray
        One prediction per row of ``newdata``.

    Examples
    --------
    >>> from corehydropy import ml_decision_tree
    >>> x = [1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105]
    >>> y = [10, 10, 10, 10, 10, 10, 100, 100, 100, 100, 100, 100]
    >>> ml_decision_tree(x, y, newdata=[3, 104], seed=7).tolist()
    [10.0, 100.0]
    """
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    nd = _ml_newdata(newdata, xa)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "predict_rows": int(nd.shape[0]),
        "seed": int(-1 if seed is None else seed),
        "is_regression": bool(regression),
        "minimum_split_size": int(minimum_split_size),
        "max_depth": int(max_depth),
    }
    if features is not None:
        options["features"] = int(features)
    r = _toolbox_run("ml", "decision_tree_predict",
                     [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)], options)
    return np.asarray(r["values"])


def ml_random_forest(x, y, newdata, seed: int | None = None, regression: bool = True,
                     features: int | None = None, minimum_split_size: int = 2,
                     max_depth: int = 100, number_of_trees: int = 1000,
                     alpha: float = 0.1) -> np.ndarray:
    """Random forest regression or classification.

    Mirrors the C# ``RandomForest`` class: fits ``number_of_trees`` decision trees on bootstrap
    resamples of the training data and reports the spread of their predictions as an interval.

    Training cost is linear in ``number_of_trees``, and the library's default of 1000 is the knob
    to turn if a call is slow -- a few dozen trees is usually enough to see the shape of the
    answer. A seeded run is bit-identical between Python and R, because the whole computation
    lives in the shared compiled core.

    For a classifier every column is floored to an integer class label, including ``mean``.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation.
    y : array_like
        The training response, one value per row of ``x``.
    newdata : array_like
        Predictors to predict for, with the same number of columns as ``x``.
    seed : int, optional
        PRNG seed; ``None`` uses the computer clock.
    regression : bool, default True
        ``True`` fits regression trees; ``False`` classifiers.
    features : int, optional
        The number of random features per split. ``None`` uses ``max(1, x.shape[1] - 1)``.
    minimum_split_size : int, default 2
        The smallest node a tree will split.
    max_depth : int, default 100
        The recursion cap.
    number_of_trees : int, default 1000
        How many trees to grow.
    alpha : float, default 0.1
        The interval level: 0.1 gives a 90% interval.

    Returns
    -------
    numpy.ndarray
        One row per row of ``newdata``, with four columns in the order ``lower``, ``median``,
        ``upper``, ``mean``. (The R twin returns the same table with those column names attached;
        numpy arrays carry no dimnames, so the order is fixed and documented instead -- the same
        convention :meth:`LinearRegressionResult.predict` already uses for its interval table.)

    Examples
    --------
    >>> from corehydropy import ml_random_forest
    >>> x = [1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105]
    >>> y = [10, 11, 10, 11, 10, 11, 100, 101, 100, 101, 100, 101]
    >>> ml_random_forest(x, y, newdata=[3, 104], seed=42, number_of_trees=25).shape
    (2, 4)
    """
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    nd = _ml_newdata(newdata, xa)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "predict_rows": int(nd.shape[0]),
        "seed": int(-1 if seed is None else seed),
        "is_regression": bool(regression),
        "minimum_split_size": int(minimum_split_size),
        "max_depth": int(max_depth),
        "number_of_trees": int(number_of_trees),
        "alpha": float(alpha),
    }
    if features is not None:
        options["features"] = int(features)
    r = _toolbox_run("ml", "random_forest_predict",
                     [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)], options)
    return _ml_reshape(r)


def ml_knn(x, y, newdata, k: int, regression: bool = True, what: str = "prediction",
           seed: int | None = None, realizations: int = 1000, alpha: float = 0.1):
    """k-nearest-neighbors regression or classification.

    Mirrors the C# ``KNearestNeighbors`` class: predicts from the ``k`` training rows closest to
    each new observation -- an inverse-squared-distance weighted average of their responses for
    regression, or their most common response for classification.
    Exact distance ties are resolved by the lowest training-row index.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation.
    y : array_like
        The training response, one value per row of ``x``.
    newdata : array_like
        Predictors to predict for, with the same number of columns as ``x``.
    k : int
        The number of neighbors.
    regression : bool, default True
        ``True`` for a weighted average; ``False`` for the modal class.
    what : {"prediction", "neighbors", "bootstrap", "intervals"}
        Which result to return: the prediction (the default), the indices of each new
        observation's neighbors, a prediction from one bootstrap resample of the training data,
        or bootstrapped prediction intervals.
    seed : int, optional
        PRNG seed, used by ``"bootstrap"`` and ``"intervals"``; ``None`` uses the clock.
    realizations : int, default 1000
        The number of bootstrap resamples for ``"intervals"``.
    alpha : float, default 0.1
        The interval level for ``"intervals"``: 0.1 gives a 90% interval.

    Returns
    -------
    numpy.ndarray
        For ``"prediction"`` and ``"bootstrap"``, a 1-D array. For ``"neighbors"``, a 2-D array
        of 0-BASED training-row indices with one row per row of ``newdata`` and ``k`` columns.
        For ``"intervals"``, a 2-D array with four columns in the order ``lower``, ``median``,
        ``upper``, ``mean`` -- note ``"intervals"`` always reports percentiles, even for a
        classifier, because upstream has no classification branch there.

    Examples
    --------
    >>> from corehydropy import ml_knn
    >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    >>> y = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    >>> float(ml_knn(x, y, newdata=[4.5], k=2)[0])
    45.0
    """
    what = _choice(what, ("prediction", "neighbors", "bootstrap", "intervals"), "what")
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    nd = _ml_newdata(newdata, xa)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "predict_rows": int(nd.shape[0]),
        "k": int(k), "is_regression": bool(regression),
        "seed": int(-1 if seed is None else seed),
        "realizations": int(realizations), "alpha": float(alpha),
    }
    data = [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)]
    method = {
        "prediction": "knn_predict",
        "neighbors": "knn_neighbors",
        "bootstrap": "knn_bootstrap_predict",
        "intervals": "knn_prediction_intervals",
    }[what]
    r = _toolbox_run("ml", method, data, options)
    if what == "neighbors":
        return _ml_reshape(r).astype(int)
    if what == "intervals":
        return _ml_reshape(r)
    return np.asarray(r["values"])


def ml_naive_bayes(x, y, newdata=None) -> dict:
    """Gaussian naive Bayes classification.

    Mirrors the C# ``NaiveBayes`` class: assumes each feature is normally distributed given the
    class and independent of the other features, then assigns each new observation the class
    with the highest posterior probability.

    ``classes`` follows the order the class labels FIRST APPEAR in ``y``, not sorted order, and
    every per-class row of ``means``, ``standard_deviations`` and ``priors`` is indexed to match.
    A class with a single member gets a standard deviation of 1e-6 rather than 0.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation.
    y : array_like
        The training class labels, one per row of ``x``.
    newdata : array_like, optional
        Predictors to classify, with the same number of columns as ``x``. ``None`` (the default)
        trains without predicting.

    Returns
    -------
    dict
        ``classes``, ``means`` and ``standard_deviations`` (both one row per class and one column
        per feature), ``priors``, and -- when ``newdata`` is supplied -- ``prediction``.

    Examples
    --------
    >>> from corehydropy import ml_naive_bayes
    >>> x = [1, 1.1, 0.9, 1.2, 1.05, 5, 5.1, 4.9, 5.2, 5.05]
    >>> y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    >>> ml_naive_bayes(x, y, newdata=[1.0, 5.0])["prediction"].tolist()
    [0.0, 1.0]
    """
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    options = {"rows": int(xa.shape[0]), "columns": int(xa.shape[1])}
    data = [_ml_flat(xa), [float(v) for v in ya]]
    out = {
        "classes": np.asarray(_toolbox_run("ml", "naive_bayes_classes", data, options)["values"]),
        "means": _ml_reshape(_toolbox_run("ml", "naive_bayes_means", data, options)),
        "standard_deviations": _ml_reshape(
            _toolbox_run("ml", "naive_bayes_sds", data, options)
        ),
        "priors": np.asarray(_toolbox_run("ml", "naive_bayes_priors", data, options)["values"]),
    }
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        options = dict(options, predict_rows=int(nd.shape[0]))
        r = _toolbox_run("ml", "naive_bayes_predict",
                         [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)], options)
        out["prediction"] = np.asarray(r["values"])
    return out


# The five GLM families, which are the five LinkFunctionType members GeneralizedLinearModel
# implements a log-likelihood for. The other two link types the Numerics link layer offers
# (yeo_johnson, fisher_z) have no GLM family and are rejected by name rather than failing inside
# the first likelihood evaluation.
_GLM_LINKS = ("identity", "log", "logit", "probit", "complementary_log_log")
_GLM_LOCAL_METHODS = ("nelder_mead", "bfgs", "powell", "adam", "gradient_descent")


def ml_glm(x, y, intercept: bool = True, link: str = "identity",
           local_method: str = "nelder_mead", robust_se: bool = False, newdata=None,
           alpha: float = 0.1) -> dict:
    """Generalized linear model.

    Mirrors the C# ``GeneralizedLinearModel`` class: fits a linear predictor mapped to the
    response scale by a link function, by maximizing the family log-likelihood with a local
    optimizer.

    The ``link`` selects the family as well as the transform: ``"identity"`` is Normal,
    ``"log"`` is Poisson, and ``"logit"``, ``"probit"`` and ``"complementary_log_log"`` are
    Binomial.

    ``local_method`` accepts all five optimizers here, unlike :func:`optim_minimize`'s
    ``local_method`` argument (which takes three) -- the two upstream classes construct different
    sets, and this surface follows each one rather than imposing a single list.

    Parameters
    ----------
    x : array_like
        Predictors, one row per observation.
    y : array_like
        The response, one value per row of ``x``.
    intercept : bool, default True
        Fit an intercept term.
    link : {"identity", "log", "logit", "probit", "complementary_log_log"}
        The link function, which also selects the family.
    local_method : {"nelder_mead", "bfgs", "powell", "adam", "gradient_descent"}
        The optimizer.
    robust_se : bool, default False
        Use the sandwich (heteroskedasticity-consistent) covariance rather than the delta-method
        one. Changes the standard errors, not the coefficients.
    newdata : array_like, optional
        Predictors to predict for. When supplied the result gains ``prediction`` and
        ``prediction_intervals``.
    alpha : float, default 0.1
        The interval level for ``prediction_intervals``: 0.1 gives a 90% interval.

    Returns
    -------
    dict
        ``coefficients``, ``standard_errors``, ``z_values``, ``p_values``, ``sigma``, ``df``,
        ``n``, ``aic``, ``aicc``, ``bic``, ``vcov`` and ``residuals``; plus ``prediction`` and
        ``prediction_intervals`` when ``newdata`` is supplied. The interval table has three
        columns in the order ``lower``, ``mean``, ``upper``.

    Examples
    --------
    >>> from corehydropy import ml_glm
    >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    >>> y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.2]
    >>> len(ml_glm(x, y)["coefficients"])
    2
    """
    link = _choice(link, _GLM_LINKS, "link")
    local_method = _choice(local_method, _GLM_LOCAL_METHODS, "local_method")
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    options = {
        "rows": int(xa.shape[0]), "columns": int(xa.shape[1]), "intercept": bool(intercept),
        "link": link, "local_method": local_method, "robust_se": bool(robust_se),
        "alpha": float(alpha),
    }
    data = [_ml_flat(xa), [float(v) for v in ya]]

    fit = _toolbox_run("ml", "glm_fit", data, options)
    named = dict(zip(fit["names"], fit["values"]))
    p = sum(1 for n in fit["names"] if n.startswith("beta_"))
    pick = lambda prefix: np.asarray([named[f"{prefix}{i + 1}"] for i in range(p)])  # noqa: E731

    out = {
        "coefficients": pick("beta_"),
        "standard_errors": pick("se_"),
        "z_values": pick("z_"),
        "p_values": pick("p_"),
        "sigma": float(named["sigma"]),
        "df": int(named["df"]),
        "n": int(named["n"]),
        "aic": float(named["aic"]),
        "aicc": float(named["aicc"]),
        "bic": float(named["bic"]),
        "vcov": _ml_reshape(_toolbox_run("ml", "glm_covariance", data, options)),
        "residuals": np.asarray(_toolbox_run("ml", "glm_residuals", data, options)["values"]),
    }
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        options = dict(options, predict_rows=int(nd.shape[0]))
        data3 = [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)]
        out["prediction"] = np.asarray(
            _toolbox_run("ml", "glm_predict", data3, options)["values"]
        )
        out["prediction_intervals"] = _ml_reshape(
            _toolbox_run("ml", "glm_predict_intervals", data3, options)
        )
    return out


def ml_gpr(
    x,
    y,
    newdata=None,
    kernel: str = "matern52",
    mean: str = "constant",
    use_ard: bool = True,
    noise_variance: float | None = None,
    signal_variance: float | None = None,
    length_scales=None,
    restarts: int = 0,
    seed: int | None = 12345,
    max_iterations: int = 200,
    tolerance: float = 1e-5,
    include_noise: bool = False,
    alpha: float = 0.05,
    loo: bool = False,
) -> dict:
    """Gaussian process regression.

    Mirrors the C# ``GaussianProcessRegression`` class: fits a Gaussian process with a
    parametric mean function (zero, constant, or linear) and covariance kernel
    (squared exponential, Matern 3/2, Matern 5/2, or exponential) by maximizing the log
    marginal likelihood, or conditions directly on caller-supplied hyperparameters.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation (1-D for a single feature).
    y : array_like
        Training responses, one value per row of ``x``.
    newdata : array_like, optional
        Predictors to predict for, with the same number of columns as ``x``. When supplied,
        the returned dict gains ``prediction``, ``variance``, and ``prediction_intervals``
        (columns ``lower``, ``mean``, ``upper``).
    kernel : {"squared_exponential", "matern32", "matern52", "exponential"}, default "matern52"
        Covariance kernel family (aliases ``"rbf"``, ``"se"``, ``"matern12"`` and C# PascalCase
        names are also accepted).
    mean : {"zero", "constant", "linear"}, default "constant"
        Prior mean function.
    use_ard : bool, default True
        Use automatic relevance determination (one length scale per input dimension).
    noise_variance : float, optional
        Fixed observation noise variance. When ``signal_variance`` and ``length_scales`` are
        omitted, fixes the noise variance during marginal-likelihood optimization.
    signal_variance : float, optional
        Fixed signal variance (must be supplied together with ``length_scales``).
    length_scales : float or array_like, optional
        Fixed kernel length scale(s) (must be supplied together with ``signal_variance``).
    restarts : int, default 0
        Number of random optimizer restarts for hyperparameter optimization.
    seed : int, default 12345
        PRNG seed for restarts.
    max_iterations : int, default 200
        Optimizer iteration cap.
    tolerance : float, default 1e-5
        Optimizer convergence tolerance.
    include_noise : bool, default False
        Include observation noise variance in predictive variance and prediction intervals.
    alpha : float, default 0.05
        Two-sided interval level (0.05 gives 95% prediction intervals).
    loo : bool, default False
        When ``True``, also compute exact analytic leave-one-out predictions and variances under
        key ``"loo"`` (dict with ``mean`` and ``variance``).

    Returns
    -------
    dict
        Keys ``log_marginal_likelihood``, ``signal_variance``, ``noise_variance``, ``jitter``,
        ``length_scales``, ``mean_coefficients``; plus ``prediction``, ``variance``, and
        ``prediction_intervals`` when ``newdata`` is supplied; plus ``loo`` when ``loo=True``.
    """
    if (signal_variance is None) != (length_scales is None):
        raise ValueError(
            "fixed hyperparameters require both `signal_variance` and `length_scales`"
        )
    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    options: dict = {
        "rows": int(xa.shape[0]),
        "columns": int(xa.shape[1]),
        "kernel": str(kernel),
        "mean": str(mean),
        "use_ard": bool(use_ard),
        "number_of_restarts": int(restarts),
        "seed": _ml_resolve_seed(seed, allow_nonpositive=True),
        "max_iterations": int(max_iterations),
        "tolerance": float(tolerance),
        "include_noise": bool(include_noise),
        "alpha": float(alpha),
    }
    if noise_variance is not None:
        options["noise_variance"] = float(noise_variance)
    if signal_variance is not None:
        options["signal_variance"] = float(signal_variance)
    if length_scales is not None:
        options["length_scales"] = (
            np.atleast_1d(np.asarray(length_scales, dtype=float)).ravel().tolist()
        )

    data = [_ml_flat(xa), [float(v) for v in ya]]
    fit = _toolbox_run("ml", "gpr_fit", data, options)
    named = dict(zip(fit["names"], fit["values"]))
    n_ell = int(named["n_length_scales"])
    n_beta = int(named["n_mean_coefficients"])

    out: dict = {
        "log_marginal_likelihood": float(named["log_marginal_likelihood"]),
        "signal_variance": float(named["signal_variance"]),
        "noise_variance": float(named["noise_variance"]),
        "jitter": float(named["jitter"]),
        "length_scales": np.asarray(
            [named[f"length_scale_{i}"] for i in range(n_ell)], dtype=float
        ),
        "mean_coefficients": np.asarray(
            [named[f"mean_coef_{i}"] for i in range(n_beta)], dtype=float
        ),
    }
    if loo:
        loo_mat = _ml_reshape(_toolbox_run("ml", "gpr_loo", data, options))
        out["loo"] = {"mean": loo_mat[:, 0], "variance": loo_mat[:, 1]}
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        opts_nd = dict(options, predict_rows=int(nd.shape[0]))
        data3 = [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)]
        pv = _ml_reshape(_toolbox_run("ml", "gpr_predict_with_variance", data3, opts_nd))
        out["prediction"] = pv[:, 0]
        out["variance"] = pv[:, 1]
        out["prediction_intervals"] = _ml_reshape(
            _toolbox_run("ml", "gpr_predict_intervals", data3, opts_nd)
        )
    return out


def variogram_semivariance(
    lags,
    model: str = "spherical",
    nugget: float = 0.0,
    partial_sill: float = 1.0,
    range: float = 1.0,
) -> np.ndarray:
    """Evaluate a parametric variogram semivariance function at lag distances.

    Mirrors ``Kriging.Semivariance(double h)``.

    Parameters
    ----------
    lags : float or array_like
        Non-negative lag distances.
    model : {"spherical", "exponential", "gaussian"}, default "spherical"
        Variogram model family.
    nugget : float, default 0.0
        Nugget variance (discontinuity at lag 0).
    partial_sill : float, default 1.0
        Structured variance component (sill minus nugget).
    range : float, default 1.0
        Correlation range parameter.

    Returns
    -------
    numpy.ndarray
        Semivariance evaluated at each lag.
    """
    la = np.atleast_1d(np.asarray(lags, dtype=float)).ravel()
    options = {
        "model": str(model),
        "nugget": float(nugget),
        "partial_sill": float(partial_sill),
        "range": float(range),
    }
    return np.asarray(_toolbox_run("ml", "kriging_semivariance", [la], options)["values"])


def variogram_covariance(
    lags,
    model: str = "spherical",
    nugget: float = 0.0,
    partial_sill: float = 1.0,
    range: float = 1.0,
) -> np.ndarray:
    """Evaluate a parametric variogram covariance function at lag distances.

    Mirrors ``Kriging.Covariance(double h)``.

    Parameters
    ----------
    lags : float or array_like
        Non-negative lag distances.
    model : {"spherical", "exponential", "gaussian"}, default "spherical"
        Variogram model family.
    nugget : float, default 0.0
        Nugget variance.
    partial_sill : float, default 1.0
        Structured variance component.
    range : float, default 1.0
        Correlation range parameter.

    Returns
    -------
    numpy.ndarray
        Covariance evaluated at each lag.
    """
    la = np.atleast_1d(np.asarray(lags, dtype=float)).ravel()
    options = {
        "model": str(model),
        "nugget": float(nugget),
        "partial_sill": float(partial_sill),
        "range": float(range),
    }
    return np.asarray(_toolbox_run("ml", "kriging_covariance", [la], options)["values"])


def ml_kriging(
    coords,
    y,
    newdata=None,
    model: str = "spherical",
    nugget: float = 0.0,
    partial_sill: float = 1.0,
    range: float = 1.0,
    type: str = "ordinary",
    mean: float = 0.0,
    cross_validate: bool = False,
) -> dict:
    """Simple, ordinary, or universal kriging spatial interpolation.

    Mirrors the C# ``Kriging`` class.

    Parameters
    ----------
    coords : array_like
        Training spatial coordinates, one row per observation (1-D for 1-D coordinates).
    y : array_like
        Observed values, one per row of ``coords``.
    newdata : array_like, optional
        Query coordinates with the same number of columns as ``coords``. When supplied, the
        returned dict gains ``prediction`` and ``variance``.
    model : {"spherical", "exponential", "gaussian"}, default "spherical"
        Variogram model.
    nugget : float, default 0.0
        Nugget variance.
    partial_sill : float, default 1.0
        Partial sill (sill minus nugget).
    range : float, default 1.0
        Variogram range.
    type : {"simple", "ordinary", "universal"}, default "ordinary"
        Kriging variant.
    mean : float, default 0.0
        Known global mean (used when ``type="simple"``).
    cross_validate : bool, default False
        When ``True``, also compute leave-one-out cross-validation predictions and variances
        under key ``"cross_validation"`` (dict with ``mean`` and ``variance``).

    Returns
    -------
    dict
        Keys ``model``, ``type``, ``nugget``, ``partial_sill``, ``sill``, ``range``,
        ``known_mean``, ``n``, ``dimensions``, ``trend_coefficients``; plus ``prediction`` and
        ``variance`` when ``newdata`` is supplied; plus ``cross_validation`` when
        ``cross_validate=True``.
    """
    xa = _ml_matrix(coords, "coords")
    ya = _ml_check_xy(xa, y)
    options: dict = {
        "rows": int(xa.shape[0]),
        "columns": int(xa.shape[1]),
        "model": str(model),
        "nugget": float(nugget),
        "partial_sill": float(partial_sill),
        "range": float(range),
        "type": str(type),
        "mean": float(mean),
    }
    data = [_ml_flat(xa), [float(v) for v in ya]]
    fit = _toolbox_run("ml", "kriging_fit", data, options)
    named = dict(zip(fit["names"], fit["values"]))
    n_trend = int(named["n_trend_coefficients"])

    out: dict = {
        "model": str(model),
        "type": str(type),
        "nugget": float(named["nugget"]),
        "partial_sill": float(named["partial_sill"]),
        "sill": float(named["sill"]),
        "range": float(named["range"]),
        "known_mean": float(named["known_mean"]),
        "n": int(named["n"]),
        "dimensions": int(named["dimensions"]),
        "trend_coefficients": np.asarray(
            [named[f"trend_{i}"] for i in builtins.range(n_trend)], dtype=float
        ),
    }
    if cross_validate:
        cv_mat = _ml_reshape(_toolbox_run("ml", "kriging_cross_validate", data, options))
        out["cross_validation"] = {"mean": cv_mat[:, 0], "variance": cv_mat[:, 1]}
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        opts_nd = dict(options, predict_rows=int(nd.shape[0]))
        data3 = [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)]
        pv = _ml_reshape(_toolbox_run("ml", "kriging_predict_with_variance", data3, opts_nd))
        out["prediction"] = pv[:, 0]
        out["variance"] = pv[:, 1]
    return out


def ml_elastic_net(
    x,
    y,
    newdata=None,
    alpha: float = 1.0,
    lambda_: float | None = None,
    lambdas=None,
    n_lambdas: int = 100,
    lambda_min_ratio: float | None = None,
    standardize: bool = True,
    intercept: bool = True,
    tolerance: float = 1e-7,
    max_iterations: int = 100000,
    penalty_factors=None,
    cv: bool = False,
    folds: int = 10,
    seed: int | None = 12345,
    s: str | int | None = None,
) -> dict:
    """Elastic net (lasso / ridge) regularized linear regression.

    Mirrors the C# ``ElasticNetRegression`` class: solves the elastic net regularization path
    via cyclical coordinate descent, with optional K-fold cross-validation.

    Parameters
    ----------
    x : array_like
        Training predictors, one row per observation (1-D for a single feature).
    y : array_like
        Training responses, one value per row of ``x``.
    newdata : array_like, optional
        Predictors to predict for. When supplied, the returned dict gains ``prediction``.
    alpha : float, default 1.0
        Elastic net mixing parameter in ``[0, 1]``: ``1.0`` is lasso, ``0.0`` is ridge.
    lambda_ : float, optional
        Single regularization penalty (spelled ``lambda_`` because ``lambda`` is a Python
        keyword). Mutually exclusive with ``lambdas``.
    lambdas : array_like, optional
        User-supplied descending penalty sequence. Mutually exclusive with ``lambda_``.
    n_lambdas : int, default 100
        Length of the automatically constructed penalty path when neither ``lambda_`` nor
        ``lambdas`` is supplied.
    lambda_min_ratio : float, optional
        Ratio of smallest to largest automatic penalty. ``None`` uses the library default.
    standardize : bool, default True
        Standardize predictors before fitting (coefficients are always returned on the original
        scale).
    intercept : bool, default True
        Include an unpenalized intercept term.
    tolerance : float, default 1e-7
        Coordinate-descent convergence tolerance.
    max_iterations : int, default 100000
        Coordinate-descent iteration cap.
    penalty_factors : array_like, optional
        Per-predictor non-negative penalty multipliers (length ``x.shape[1]``).
    cv : bool, default False
        When ``True``, run K-fold cross-validation across the path and attach ``lambda_min``,
        ``lambda_1se``, ``lambda_min_index``, ``lambda_1se_index``, ``cvm``, ``cvsd``,
        ``intercept_min``, ``coef_min``, ``intercept_1se``, and ``coef_1se``.
    folds : int, default 10
        Number of cross-validation folds when ``cv=True`` or ``s`` names a CV selection rule.
    seed : int, default 12345
        PRNG seed for cross-validation fold assignment.
    s : {"lambda_min", "lambda_1se"} or int, optional
        Which path entry ``newdata`` predicts at: ``"lambda_min"`` or ``"lambda_1se"`` (runs
        CV), or a 0-based path index. When ``None``, defaults to ``"lambda_min"`` if
        ``cv=True``, otherwise the final path entry (the sole entry when ``lambda_`` is given).

    Returns
    -------
    dict
        Keys ``lambdas``, ``intercepts``, ``deviance_ratio``, ``nonzero_count``,
        ``coefficients`` (shape ``(m, p)``), ``alpha``, ``iterations``, ``converged``, ``n``,
        ``p``; plus cross-validation fields when ``cv=True``; plus ``prediction`` when
        ``newdata`` is supplied.
    """
    if lambda_ is not None and lambdas is not None:
        raise ValueError("specify either `lambda_` or `lambdas`, not both")
    s_is_cv = False
    s_canonical: str | None = None
    s_index: int | None = None
    if s is not None:
        if isinstance(s, bool):
            raise ValueError(
                "`s` must be 'lambda_min', 'lambda_1se', or a non-negative integer path index"
            )
        if isinstance(s, (int, np.integer)):
            s_index = int(s)
            if s_index < 0:
                raise ValueError(f"`s` path index must be non-negative; got {s_index}")
        elif isinstance(s, str):
            norm_s = "".join(ch for ch in s.lower() if ch not in ("_", "-", " "))
            if norm_s in ("lambdamin", "min"):
                s_is_cv = True
                s_canonical = "lambda_min"
            elif norm_s in ("lambda1se", "1se", "lambdaonestandarderror"):
                s_is_cv = True
                s_canonical = "lambda_1se"
            else:
                raise ValueError(
                    f"unknown elastic_net selection '{s}'; expected 'lambda_min', "
                    "'lambda_1se', or an integer path index"
                )
        else:
            raise ValueError(
                "`s` must be 'lambda_min', 'lambda_1se', or a non-negative integer path index"
            )

    xa = _ml_matrix(x)
    ya = _ml_check_xy(xa, y)
    resolved_seed = _ml_resolve_seed(seed, allow_nonpositive=True)
    options: dict = {
        "rows": int(xa.shape[0]),
        "columns": int(xa.shape[1]),
        "alpha": float(alpha),
        "n_lambdas": int(n_lambdas),
        "standardize": bool(standardize),
        "intercept": bool(intercept),
        "tolerance": float(tolerance),
        "max_iterations": int(max_iterations),
        "folds": int(folds),
        "seed": resolved_seed,
    }
    if lambda_min_ratio is not None:
        options["lambda_min_ratio"] = float(lambda_min_ratio)
    if lambda_ is not None:
        options["lambda"] = float(lambda_)
    if lambdas is not None:
        options["lambdas"] = np.atleast_1d(np.asarray(lambdas, dtype=float)).ravel().tolist()
    if penalty_factors is not None:
        options["penalty_factors"] = (
            np.atleast_1d(np.asarray(penalty_factors, dtype=float)).ravel().tolist()
        )

    data = [_ml_flat(xa), [float(v) for v in ya]]
    fit = _toolbox_run("ml", "elastic_net_fit", data, options)
    named = dict(zip(fit["names"], fit["values"]))
    path = _ml_reshape(_toolbox_run("ml", "elastic_net_path", data, options))
    coefs = _ml_reshape(_toolbox_run("ml", "elastic_net_coefficients", data, options))
    if s_index is not None and s_index >= path.shape[0]:
        raise ValueError(
            f"`s` path index {s_index} is out of range for path length {path.shape[0]}"
        )

    out: dict = {
        "lambdas": path[:, 0],
        "intercepts": path[:, 1],
        "deviance_ratio": path[:, 2],
        "nonzero_count": path[:, 3].astype(int),
        "coefficients": coefs,
        "alpha": float(named["alpha"]),
        "iterations": int(named["iterations"]),
        "converged": bool(named["converged"] != 0.0),
        "n": int(named["n"]),
        "p": int(named["p"]),
    }
    run_cv = bool(cv) or s_is_cv
    if run_cv:
        cv_res = _toolbox_run("ml", "elastic_net_cv", data, options)
        cv_named = dict(zip(cv_res["names"], cv_res["values"]))
        m = int(cv_named["path_length"])
        p = int(cv_named["n_predictors"])
        out.update({
            "lambda_min": float(cv_named["lambda_min"]),
            "lambda_1se": float(cv_named["lambda_1se"]),
            "lambda_min_index": int(cv_named["lambda_min_index"]),
            "lambda_1se_index": int(cv_named["lambda_1se_index"]),
            "cvm": np.asarray([cv_named[f"cv_mse_{k}"] for k in range(m)], dtype=float),
            "cvsd": np.asarray([cv_named[f"cv_se_{k}"] for k in range(m)], dtype=float),
            "intercept_min": float(cv_named["intercept_min"]),
            "coef_min": np.asarray([cv_named[f"coef_min_{j}"] for j in range(p)], dtype=float),
            "intercept_1se": float(cv_named["intercept_1se"]),
            "coef_1se": np.asarray([cv_named[f"coef_1se_{j}"] for j in range(p)], dtype=float),
        })
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        opts_nd = dict(options, predict_rows=int(nd.shape[0]))
        if s_index is not None:
            opts_nd["lambda_index"] = s_index
        elif s_canonical is not None:
            opts_nd["s"] = s_canonical
        elif cv:
            opts_nd["s"] = "lambda_min"
        data3 = [_ml_flat(xa), [float(v) for v in ya], _ml_flat(nd)]
        out["prediction"] = np.asarray(
            _toolbox_run("ml", "elastic_net_predict", data3, opts_nd)["values"], dtype=float
        )
    return out


def ml_pca(
    x,
    newdata=None,
    basis: str = "covariance",
    n_components: int | None = None,
) -> dict:
    """Principal component analysis.

    Mirrors the C# ``PrincipalComponentAnalysis`` class: computes principal axes, loadings,
    scores, and explained variance on either the covariance or correlation matrix, and
    optionally projects ``newdata`` into the learned component space.

    Parameters
    ----------
    x : array_like
        Training data matrix, one row per observation.
    newdata : array_like, optional
        Additional observations to project into the principal-component space. When supplied,
        the returned dict gains ``transformed``.
    basis : {"covariance", "correlation"}, default "covariance"
        Whether to decompose the sample covariance matrix (centered) or correlation matrix
        (centered and scaled).
    n_components : int, optional
        Number of components to retain. ``None`` retains all available components.

    Returns
    -------
    dict
        Keys ``n_samples``, ``n_features``, ``n_components``, ``total_variance``,
        ``explained_variance``, ``explained_variance_ratio``, ``cumulative_variance_ratio``,
        ``singular_values``, ``means``, ``scales``, ``components`` (shape ``(k, p)``),
        ``loadings`` (shape ``(p, k)``), and ``scores`` (shape ``(n, k)``); plus
        ``transformed`` (shape ``(n_test, k)``) when ``newdata`` is supplied.
    """
    xa = _ml_matrix(x)
    options: dict = {
        "rows": int(xa.shape[0]),
        "columns": int(xa.shape[1]),
        "basis": str(basis),
    }
    if n_components is not None:
        options["n_components"] = int(n_components)

    data = [_ml_flat(xa)]
    summary = _toolbox_run("ml", "pca_summary", data, options)
    named = dict(zip(summary["names"], summary["values"]))
    k = int(named["n_components"])
    p = int(named["n_features"])

    out: dict = {
        "n_samples": int(named["n_samples"]),
        "n_features": p,
        "n_components": k,
        "total_variance": float(named["total_variance"]),
        "explained_variance": np.asarray(
            [named[f"explained_variance_{i}"] for i in range(k)], dtype=float
        ),
        "explained_variance_ratio": np.asarray(
            [named[f"explained_variance_ratio_{i}"] for i in range(k)], dtype=float
        ),
        "cumulative_variance_ratio": np.asarray(
            [named[f"cumulative_variance_ratio_{i}"] for i in range(k)], dtype=float
        ),
        "singular_values": np.asarray(
            [named[f"singular_values_{i}"] for i in range(k)], dtype=float
        ),
        "means": np.asarray([named[f"means_{j}"] for j in range(p)], dtype=float),
        "scales": np.asarray([named[f"scales_{j}"] for j in range(p)], dtype=float),
        "components": _ml_reshape(_toolbox_run("ml", "pca_components", data, options)),
        "loadings": _ml_reshape(_toolbox_run("ml", "pca_loadings", data, options)),
        "scores": _ml_reshape(_toolbox_run("ml", "pca_scores", data, options)),
    }
    if newdata is not None:
        nd = _ml_newdata(newdata, xa)
        opts_nd = dict(options, predict_rows=int(nd.shape[0]))
        out["transformed"] = _ml_reshape(
            _toolbox_run("ml", "pca_transform", [_ml_flat(xa), _ml_flat(nd)], opts_nd)
        )
    return out


def ml_pca_inverse_transform(
    x,
    scores,
    basis: str = "covariance",
    n_components: int | None = None,
) -> np.ndarray:
    """Reconstruct feature-space observations from principal component scores.

    Mirrors ``PrincipalComponentAnalysis.InverseTransform``.

    Parameters
    ----------
    x : array_like
        Training data matrix that defines the PCA basis.
    scores : array_like
        Principal component scores, shape ``(n_samples, n_components)`` (or 1-D when
        ``n_components == 1``).
    basis : {"covariance", "correlation"}, default "covariance"
        PCA decomposition basis.
    n_components : int, optional
        Number of retained components. ``None`` uses all components.

    Returns
    -------
    numpy.ndarray
        Reconstructed feature matrix of shape ``(n_samples, x.shape[1])``.
    """
    xa = _ml_matrix(x)
    sa = _ml_matrix(scores, "scores")
    options: dict = {
        "rows": int(xa.shape[0]),
        "columns": int(xa.shape[1]),
        "basis": str(basis),
        "predict_rows": int(sa.shape[0]),
    }
    if n_components is not None:
        options["n_components"] = int(n_components)
    return _ml_reshape(
        _toolbox_run("ml", "pca_inverse_transform", [_ml_flat(xa), _ml_flat(sa)], options)
    )
