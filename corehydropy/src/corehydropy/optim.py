"""The general-purpose optimizer surface over the seventeen ported Numerics optimizers (DE, particle
swarm, shuffled complex evolution, simulated annealing, CMA-ES, DDS, multi-start, MLSL, BFGS,
L-BFGS-B, Powell, ADAM, gradient descent, Nelder-Mead, Brent, golden section, augmented Lagrange).
Unlike every other verb in toolbox.py/gof.py
(which pass serializable data through the shared ``toolbox_run`` dispatcher), an optimizer takes a
live Python function, so this goes through its own runner (``core/include/corehydro/numerics/
support/optimizer_runner.hpp``) and its own bindings (``optim_run`` / ``optim_run_grad`` /
``optim_run_constrained`` in ``bindings/toolbox.cpp``), rather than ``toolbox_run``. Mirrors ``corehydror``'s ``R/optim.R`` verb
for verb.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import _core
from ._json import dumps_spec

__all__ = ["Constraint", "OptimResult", "optim_minimize", "optim_maximize"]

# The three tolerance/iteration knobs every one of the seventeen optimizer classes exposes, plus
# the three every class deriving from the ported `Optimizer` base takes. ``"nelder_mead"`` is the
# one standalone class (see optimizer_runner.hpp's file header); ``"brent"`` now derives from
# ``Optimizer`` as of v2.3.0 (while keeping ``compute_hessian`` omitted unless explicitly
# requested so existing callers pay no extra finite-difference probes).
_SCALAR_CONTROLS = ("max_iterations", "absolute_tolerance", "relative_tolerance")
_BASE_CONTROLS = _SCALAR_CONTROLS + (
    "max_function_evaluations", "report_failure", "compute_hessian",
)
# Per-method: which control names it accepts, whether it needs `initial` (or accepts an optional
# `initial`, as CMA-ES and DDS do), whether it is stochastic (accepts a seed), whether it takes an
# analytic gradient, and whether it accepts infinite box bounds (`lbfgsb`). Every validation
# message below reads off this one table so the Python and R surfaces cannot drift. Every method
# needs `lower`/`upper`; a method with ``needs_initial`` additionally needs an initial guess, and
# all three of `initial`/`lower`/`upper` are then required to be the same length, which the
# underlying C++ constructors validate once the request reaches them (NelderMead's ctor does not
# validate this itself -- see optimizer_runner.hpp's "nelder_mead" arm -- so the length check
# below is load-bearing, not just a friendlier error, for that one method).
_METHOD_TABLE = {
    "de": {"controls": _BASE_CONTROLS + ("population_size", "polish", "polish_method",
                                         "integer_parameters", "initial_population"),
           "needs_initial": False, "stochastic": True, "gradient": False},
    "particle_swarm": {"controls": _BASE_CONTROLS + ("population_size", "polish", "polish_method"),
                       "needs_initial": False, "stochastic": True, "gradient": False},
    "sce": {"controls": _BASE_CONTROLS + ("complexes", "cce_iterations", "tolerance_steps",
                                          "polish", "polish_method"),
            "needs_initial": False, "stochastic": True, "gradient": False},
    "simulated_annealing": {
        "controls": _BASE_CONTROLS + ("initial_temperature", "min_temperature", "cooling_rate",
                                      "update_cycles", "temperature_cycles", "tolerance_steps",
                                      "polish", "polish_method"),
        "needs_initial": False, "stochastic": True, "gradient": False},
    "cmaes": {"controls": _BASE_CONTROLS + ("population_size", "initial_step_size", "restarts",
                                            "polish", "polish_method"),
              "needs_initial": False, "optional_initial": True, "stochastic": True,
              "gradient": False},
    "dds": {"controls": _BASE_CONTROLS + ("evaluation_budget", "perturbation_size",
                                          "polish", "polish_method"),
            "needs_initial": False, "optional_initial": True, "stochastic": True,
            "gradient": False},
    "multi_start": {"controls": _BASE_CONTROLS + ("local_method", "local_absolute_tolerance",
                                                  "local_relative_tolerance", "polish"),
                    "needs_initial": True, "stochastic": True, "gradient": False},
    "mlsl": {"controls": _BASE_CONTROLS + ("local_method",),
             "needs_initial": True, "stochastic": True, "gradient": False},
    "bfgs": {"controls": _BASE_CONTROLS + ("scale_initial_inverse_hessian",),
             "needs_initial": True, "stochastic": False, "gradient": True},
    "lbfgsb": {"controls": _BASE_CONTROLS + ("memory_size", "max_line_search_steps"),
               "needs_initial": True, "stochastic": False, "gradient": True,
               "unbounded_box": True},
    "powell": {"controls": _BASE_CONTROLS, "needs_initial": True, "stochastic": False,
               "gradient": False},
    "adam": {"controls": _BASE_CONTROLS + ("alpha", "beta1", "beta2"),
             "needs_initial": True, "stochastic": False, "gradient": True},
    "gradient_descent": {"controls": _BASE_CONTROLS + ("alpha",),
                         "needs_initial": True, "stochastic": False, "gradient": True},
    "nelder_mead": {"controls": _SCALAR_CONTROLS, "needs_initial": True, "stochastic": False,
                    "gradient": False},
    "brent": {"controls": _BASE_CONTROLS, "needs_initial": False, "stochastic": False,
              "gradient": False},
    "golden_section": {"controls": _BASE_CONTROLS, "needs_initial": False, "stochastic": False,
                       "gradient": False},
    # The one constrained method. ``needs_initial`` is True because its default inner optimizer is
    # BFGS over the top-level ``initial``/``lower``/``upper``, and an ``inner`` spec that omits a
    # vector falls back to the same ones.
    "augmented_lagrange": {"controls": _BASE_CONTROLS, "needs_initial": True, "stochastic": False,
                           "gradient": False, "constrained": True},
}
_METHODS = tuple(_METHOD_TABLE)
_CONTROL_KEYS = {name for spec in _METHOD_TABLE.values() for name in spec["controls"]}
_STOCHASTIC_METHODS = {m for m, spec in _METHOD_TABLE.items() if spec["stochastic"]}
_NEEDS_INITIAL = {m for m, spec in _METHOD_TABLE.items() if spec["needs_initial"]}
_ACCEPTS_INITIAL = {
    m for m, spec in _METHOD_TABLE.items()
    if spec["needs_initial"] or spec.get("optional_initial")
}
_GRADIENT_METHODS = {m for m, spec in _METHOD_TABLE.items() if spec["gradient"]}
_UNBOUNDED_BOX_METHODS = {m for m, spec in _METHOD_TABLE.items() if spec.get("unbounded_box")}
# The methods taking `constraints` and `inner`. Read off the same table (an absent ``constrained``
# key means False) so the two arguments can never drift from the method list above.
_CONSTRAINT_METHODS = {m for m, spec in _METHOD_TABLE.items() if spec.get("constrained")}
# The three ConstraintType members, in the short spelling optimizer_runner.hpp's spec grammar
# takes: "eq" for ==, "le" for <=, "ge" for >=.
_CONSTRAINT_TYPES = ("eq", "le", "ge")
# The keys an ``inner`` sub-spec may carry. ``seed`` is there because an inner optimizer may be one
# of the stochastic methods; the C++ runner reads exactly these.
_INNER_KEYS = ("method", "initial", "lower", "upper", "control", "seed")
# The four local methods MLSL and MultiStart construct. ADAM and GradientDescent are LocalMethod
# members upstream but throw "Unsupported local method" inside both classes (see
# optimization/support/local_method.hpp), so they are not offered here.
_LOCAL_METHODS = ("bfgs", "nelder_mead", "powell", "lbfgsb")
# Global polishing (Optimizer::validate_polish_method) supports BFGS, Nelder-Mead, and Powell.
_POLISH_METHODS = ("bfgs", "nelder_mead", "powell")


class Constraint:
    """One constraint for the augmented Lagrange optimizer.

    Pairs a constraint function with the value it is compared against and the comparison type.
    Pass a list of these as ``constraints`` to :func:`optim_minimize` with
    ``method="augmented_lagrange"``.

    Parameters
    ----------
    function : callable
        Takes a numeric parameter vector and returns a single number -- the left-hand side of the
        constraint.
    value : float
        The number ``function`` is compared against.
    type : {"eq", "le", "ge"}
        ``"eq"`` for ``f(x) == value``, ``"le"`` for ``f(x) <= value``, ``"ge"`` for
        ``f(x) >= value``.
    tolerance : float
        How far from ``value`` still counts as feasible, matching the upstream ``Constraint``
        class's own default.

    Examples
    --------
    >>> from corehydropy import Constraint
    >>> Constraint(lambda p: p[0] + p[1], value=4.0, type="eq")   # x + y == 4
    <Constraint f(x) == 4 (tolerance 1e-08)>
    """

    __slots__ = ("function", "value", "type", "tolerance")

    def __init__(self, function, value: float, type: str = "eq", tolerance: float = 1e-8) -> None:
        if not callable(function):
            raise TypeError(
                "`function` must be a callable taking a numeric vector and returning one number"
            )
        if type not in _CONSTRAINT_TYPES:
            raise ValueError(f"`type` must be one of {list(_CONSTRAINT_TYPES)}; got {type!r}")
        value = float(value)
        tolerance = float(tolerance)
        if tolerance < 0:
            raise ValueError(f"`tolerance` must be non-negative; got {tolerance!r}")
        self.function = function
        self.value = value
        self.type = type
        self.tolerance = tolerance

    def __repr__(self) -> str:
        op = {"eq": "==", "le": "<=", "ge": ">="}[self.type]
        return f"<Constraint f(x) {op} {self.value:g} (tolerance {self.tolerance:g})>"


class OptimResult:
    """The result of :func:`optim_minimize`/:func:`optim_maximize`.

    Carries no C++ state: every field is a plain Python value, so an instance serializes with
    :mod:`pickle`.

    Attributes
    ----------
    parameters : numpy.ndarray
        The optimum.
    value : float
        The objective's own value there, in its own sign convention -- not negated for
        :func:`optim_maximize`.
    iterations : int
    function_evaluations : int
    status : str
    hessian : numpy.ndarray or None
        The numerically differentiated Hessian at the optimum. Computed BY DEFAULT for
        ``"de"``, ``"bfgs"``, ``"powell"``, and ``"mlsl"`` (matching the ported C# ``Optimizer``
        base), by extra objective evaluations -- pass ``control={"compute_hessian": False}`` to
        skip it and those evaluations. Always ``None`` for ``"nelder_mead"`` and ``"brent"``,
        which never compute one.
    multipliers : dict or None
        For ``"augmented_lagrange"``, the three Lagrange multiplier vectors under the keys
        ``"equality"``, ``"less_than"`` and ``"greater_than"``, each holding one entry per
        constraint of that type, in the order the constraints were given. ``None`` for every other
        method, none of which has multipliers.
    """

    __slots__ = ("parameters", "value", "iterations", "function_evaluations", "status", "hessian",
                 "multipliers")

    def __init__(self, **fields) -> None:
        for name in self.__slots__:
            setattr(self, name, fields[name])

    def __repr__(self) -> str:
        out = (
            f"<OptimResult {self.status} after {self.iterations} iterations "
            f"({self.function_evaluations} evaluations)>\n"
            f"  value: {self.value:.8g}\n"
            f"  parameters: {np.array2string(self.parameters, precision=6)}"
        )
        # Only "augmented_lagrange" has multipliers, and only the sets its own constraints
        # populated: each of the three is sized by counting the constraints of that type, so an
        # empty one means the problem carried no constraint of it and there is nothing to show.
        for name, values in (self.multipliers or {}).items():
            if len(values) > 0:
                out += (f"\n  {name.replace('_', ' ')} multipliers: "
                        f"{np.array2string(values, precision=6)}")
        return out


def _encode_bounds(arr: np.ndarray, allow_inf: bool) -> list:
    """Internal: serialize box bounds, encoding +/-inf as string tokens for L-BFGS-B."""
    if not allow_inf:
        return arr.tolist()
    out: list = []
    for v in arr:
        fv = float(v)
        if math.isinf(fv):
            out.append("-inf" if fv < 0 else "inf")
        else:
            out.append(fv)
    return out


def _inner_spec(inner: dict) -> dict:
    """Internal: the ``inner`` sub-spec, shaped exactly like a top-level spec (the C++ runner reads
    both through the same reader) minus ``maximize``, which AugmentedLagrange never gives its inner
    optimizer -- it always drives it through minimize(), whatever the outer request. A vector left
    out here falls back to the top-level one C++-side, so naming only a method is enough."""
    spec: dict = {"method": inner["method"]}
    allow_inf = inner["method"] in _UNBOUNDED_BOX_METHODS
    for key in ("lower", "upper"):
        if inner.get(key) is not None:
            spec[key] = _encode_bounds(np.asarray(inner[key], dtype=float).ravel(), allow_inf)
    if inner.get("initial") is not None:
        spec["initial"] = np.asarray(inner["initial"], dtype=float).ravel().tolist()
    if inner.get("seed") is not None:
        spec["seed"] = int(inner["seed"])
    if inner.get("control"):
        spec["control"] = inner["control"]
    return spec


def _validate_control(method: str, control: dict) -> None:
    """Internal: validate a ``control`` mapping against ``method``'s allowed controls."""
    if not isinstance(control, dict):
        raise TypeError("`control` must be a dict")
    unknown = set(control) - _CONTROL_KEYS
    if unknown:
        raise ValueError(
            f"unknown control name(s): {sorted(unknown)}. Available: {sorted(_CONTROL_KEYS)}"
        )
    # A control name this method's C++ arm never reads would silently look like it did something,
    # so reject it and name the methods that do read it.
    wrong_method = sorted(set(control) - set(_METHOD_TABLE[method]["controls"]))
    if wrong_method:
        accepts = sorted(m for m, s in _METHOD_TABLE.items()
                         if any(name in s["controls"] for name in wrong_method))
        raise ValueError(
            f"control name(s) {wrong_method} only apply to method(s) {accepts}; "
            f"got method {method!r}"
        )
    if "local_method" in control and control["local_method"] not in _LOCAL_METHODS:
        raise ValueError(
            f"`local_method` must be one of {list(_LOCAL_METHODS)}; "
            f"got {control['local_method']!r}"
        )
    if "polish_method" in control and control["polish_method"] not in _POLISH_METHODS:
        raise ValueError(
            f"`polish_method` must be one of {list(_POLISH_METHODS)}; "
            f"got {control['polish_method']!r}"
        )


def _optim_run(objective, lower, upper, initial, method: str, seed, control: dict, maximize: bool,
               gradient=None, constraints=None, inner=None) -> OptimResult:
    """Internal: validate everything Python-side, then make one call. Both verbs share this so
    their messages and defaults can never drift apart."""
    if not callable(objective):
        raise TypeError("`objective` must be a callable taking a numeric vector and returning one number")
    if gradient is not None and not callable(gradient):
        raise TypeError(
            "`gradient` must be a callable taking a numeric vector and returning one value per "
            "parameter"
        )
    if method not in _METHODS:
        raise ValueError(f"`method` must be one of {_METHODS}; got {method!r}")
    if gradient is not None and method not in _GRADIENT_METHODS:
        raise ValueError(
            f"`gradient` only applies to method(s) {sorted(_GRADIENT_METHODS)}; "
            f"got method {method!r}"
        )
    if lower is None or upper is None:
        raise ValueError(f"method {method!r} needs `lower` and `upper` bounds")
    lower_a = np.asarray(lower, dtype=float).ravel()
    upper_a = np.asarray(upper, dtype=float).ravel()
    if lower_a.size != upper_a.size:
        raise ValueError(
            f"`lower` and `upper` must have the same length; got {lower_a.size} and {upper_a.size}"
        )
    if np.any(lower_a >= upper_a):
        raise ValueError("every `lower` bound must be below its `upper` bound")
    if method in _NEEDS_INITIAL and initial is None:
        raise ValueError(f"method {method!r} needs `initial` starting values")
    initial_a = None
    if initial is not None:
        initial_a = np.asarray(initial, dtype=float).ravel()
        if initial_a.size != lower_a.size:
            raise ValueError(
                f"`initial` must have the same length as `lower`/`upper`; got {initial_a.size} "
                f"and {lower_a.size}"
            )
    if seed is not None and method not in _STOCHASTIC_METHODS:
        raise ValueError(
            f"`seed` only applies to the stochastic methods {sorted(_STOCHASTIC_METHODS)}; "
            f"got method {method!r}"
        )
    _validate_control(method, control)
    # `initial` is only read by the arms of the methods that need or optionally accept it; the
    # others never look at it, so a caller-supplied `initial` for one of those would silently do
    # nothing.
    if initial is not None and method not in _ACCEPTS_INITIAL:
        raise ValueError(
            f"`initial` only applies to method(s) {sorted(_ACCEPTS_INITIAL)}; got method {method!r}"
        )
    for name, value in (("constraints", constraints), ("inner", inner)):
        if value is not None and method not in _CONSTRAINT_METHODS:
            raise ValueError(
                f"`{name}` only applies to method(s) {sorted(_CONSTRAINT_METHODS)}; "
                f"got method {method!r}"
            )
    if method in _CONSTRAINT_METHODS:
        if not constraints:
            raise ValueError(
                f"method {method!r} needs a non-empty list of `constraints`, each a Constraint"
            )
        if not all(isinstance(c, Constraint) for c in constraints):
            raise TypeError("every element of `constraints` must be a Constraint")
        if inner is not None:
            if not isinstance(inner, dict) or "method" not in inner:
                raise ValueError("`inner` must be a dict carrying at least a `method`")
            bad = sorted(set(inner) - set(_INNER_KEYS))
            if bad:
                raise ValueError(
                    f"unknown `inner` name(s): {bad}. Available: {list(_INNER_KEYS)}"
                )
            if inner["method"] not in _METHODS:
                raise ValueError(
                    f"`inner['method']` must be one of {_METHODS}; got {inner['method']!r}"
                )
            if inner.get("control") is not None:
                _validate_control(inner["method"], inner["control"])

    allow_inf = method in _UNBOUNDED_BOX_METHODS
    spec: dict = {"method": method, "maximize": bool(maximize)}
    spec["lower"] = _encode_bounds(lower_a, allow_inf)
    spec["upper"] = _encode_bounds(upper_a, allow_inf)
    if initial_a is not None:
        spec["initial"] = initial_a.tolist()
    if seed is not None:
        spec["seed"] = int(seed)
    # A Constraint has a serializable half (type/value/tolerance) and a function half, and the two
    # are paired POSITIONALLY by the C++ runner -- the serializable halves go into the spec's
    # `constraints` array in order, the functions into the callback list in the SAME order. Split
    # in one pass so the two can never fall out of step.
    constraint_fns = None
    if constraints:
        spec["constraints"] = [
            {"type": c.type, "value": c.value, "tolerance": c.tolerance} for c in constraints
        ]
        constraint_fns = [c.function for c in constraints]
    if inner is not None:
        spec["inner"] = _inner_spec(inner)
    if control:
        spec["control"] = control

    # The return value is deliberately NOT converted/validated here -- it is handed to the C++
    # binding's py::cast<double> as-is, so a wrong-shape return raises the SAME
    # "the objective must return a single number" error the R glue raises (see
    # bindings/toolbox.cpp's optim_run), rather than a generic Python TypeError from a premature
    # float() call on this side.
    def _objective(p):
        return objective(np.asarray(p, dtype=float))

    # The gradient and the constraint functions travel as EXTRA callbacks, not in the spec, so each
    # goes through its own binding. An absent gradient is the ported classes' null Gradient, which
    # falls back to numerical differentiation exactly as C# does.
    if constraint_fns is not None:
        def _constraint(fn):
            return lambda p: fn(np.asarray(p, dtype=float))

        r = _core.optim_run_constrained(dumps_spec(spec), _objective,
                                        [_constraint(fn) for fn in constraint_fns])
    elif gradient is None:
        r = _core.optim_run(dumps_spec(spec), _objective)
    else:
        def _gradient(p):
            return np.atleast_1d(np.asarray(gradient(np.asarray(p, dtype=float)), dtype=float)).tolist()

        r = _core.optim_run_grad(dumps_spec(spec), _objective, _gradient)
    hessian = None
    if r["hessian"]:
        hessian = np.asarray(r["hessian"], dtype=float).reshape(r["hessian_dims"][0], r["hessian_dims"][1])
    # The three multiplier vectors are folded into one dict, and are present only for the one
    # method that has multipliers at all.
    multipliers = None
    if method in _CONSTRAINT_METHODS:
        multipliers = {
            "equality": np.asarray(r["lambda"], dtype=float),
            "less_than": np.asarray(r["mu"], dtype=float),
            "greater_than": np.asarray(r["nu"], dtype=float),
        }
    return OptimResult(
        parameters=np.asarray(r["parameters"], dtype=float),
        value=float(r["value"]),
        iterations=int(r["iterations"]),
        function_evaluations=int(r["function_evaluations"]),
        status=r["status"],
        hessian=hessian,
        multipliers=multipliers,
    )


def optim_minimize(objective, lower=None, upper=None, initial=None, method: str = "de", seed=None,
                   control: dict | None = None, gradient=None, constraints=None,
                   inner: dict | None = None) -> OptimResult:
    """Minimize a user-written objective.

    Runs one of the seventeen ported Numerics optimizers over a Python function. The optimizer's
    random number generator lives in C++, so a seeded run reproduces exactly, and reproduces
    identically in corehydror.

    Parameters
    ----------
    objective : callable
        Takes a numeric parameter vector (:class:`numpy.ndarray`) and returns a single number.
    lower, upper : array_like
        Parameter bounds, the same length as the parameter vector. Required for every method,
        including ``"de"``, ``"brent"`` and ``"golden_section"``, which take no ``initial``.
        ``"brent"`` and ``"golden_section"`` are one-dimensional: pass a single bound each.
        ``"lbfgsb"`` additionally accepts ``-inf``/``inf`` for unbounded coordinates.
    initial : array_like, optional
        Starting values, the same length as ``lower``/``upper``. Required for ``"bfgs"``,
        ``"lbfgsb"``, ``"powell"``, ``"mlsl"``, ``"multi_start"``, ``"adam"``,
        ``"gradient_descent"``, ``"nelder_mead"``, and ``"augmented_lagrange"``; optional for
        ``"cmaes"`` and ``"dds"``.
    method : {"de", "particle_swarm", "sce", "simulated_annealing", "cmaes", "dds", "multi_start", \
"mlsl", "bfgs", "lbfgsb", "powell", "adam", "gradient_descent", "nelder_mead", "brent", \
"golden_section", "augmented_lagrange"}
        ``"de"`` (differential evolution) is the default. The seven global methods are ``"de"``,
        ``"particle_swarm"``, ``"sce"`` (shuffled complex evolution), ``"simulated_annealing"``,
        ``"cmaes"`` (covariance matrix adaptation evolution strategy), ``"dds"`` (dynamically
        dimensioned search), and ``"multi_start"``; ``"mlsl"`` is multi-level single linkage;
        ``"augmented_lagrange"`` is the one constrained method; the rest are local.
    seed : int, optional
        Seed for the stochastic methods (``"de"``, ``"particle_swarm"``, ``"sce"``,
        ``"simulated_annealing"``, ``"cmaes"``, ``"dds"``, ``"multi_start"``, ``"mlsl"``); an
        error for any other method.
    control : dict, optional
        Optimizer settings. Every method accepts ``max_iterations``, ``absolute_tolerance`` and
        ``relative_tolerance``. Every method except ``"nelder_mead"`` additionally accepts
        ``max_function_evaluations``, ``report_failure`` (default ``True``, which surfaces a
        configuration failure as a Python exception rather than returning a failed status
        quietly) and ``compute_hessian`` (defaults to ``False`` for ``"brent"`` unless
        explicitly requested). The method-specific settings are ``population_size`` (``"de"``,
        ``"particle_swarm"``, ``"cmaes"``); ``integer_parameters`` and ``initial_population``
        (``"de"``); ``complexes``, ``cce_iterations`` and ``tolerance_steps`` (``"sce"``);
        ``initial_temperature``, ``min_temperature``, ``cooling_rate``, ``update_cycles``,
        ``temperature_cycles`` and ``tolerance_steps`` (``"simulated_annealing"``);
        ``initial_step_size`` and ``restarts`` (``"cmaes"``); ``evaluation_budget`` and
        ``perturbation_size`` (``"dds"``); ``polish`` and ``polish_method`` (``"bfgs"``,
        ``"nelder_mead"``, or ``"powell"`` for ``"de"``, ``"particle_swarm"``, ``"sce"``,
        ``"simulated_annealing"``, ``"cmaes"``, ``"dds"``); ``local_method`` (``"multi_start"``,
        ``"mlsl"``, one of ``"bfgs"``, ``"nelder_mead"``, ``"powell"``, ``"lbfgsb"``);
        ``local_absolute_tolerance``, ``local_relative_tolerance``, ``polish``
        (``"multi_start"``); ``scale_initial_inverse_hessian`` (``"bfgs"``); ``memory_size`` and
        ``max_line_search_steps`` (``"lbfgsb"``); ``alpha``, the step size or learning rate
        (``"adam"``, ``"gradient_descent"``); and ``beta1``, ``beta2``, the two decay factors
        (``"adam"``). Passing a setting a method does not read is an error rather than a silent
        no-op.
    gradient : callable, optional
        Takes the parameter vector and returns one partial derivative per parameter. Accepted by
        ``"bfgs"``, ``"lbfgsb"``, ``"adam"``, and ``"gradient_descent"``, an error for every
        other method. Omitted, these methods differentiate the objective numerically, exactly as
        the upstream C# classes do with a null gradient.
    constraints : list of Constraint, optional
        Required by, and accepted only by, ``method="augmented_lagrange"``.
    inner : dict, optional
        The inner optimizer the augmented Lagrange method drives, with the keys ``"method"``,
        ``"initial"``, ``"lower"``, ``"upper"``, ``"seed"`` and ``"control"``. Any vector left out
        falls back to the top-level one, so ``{"method": "powell"}`` is enough. Accepted only by
        ``method="augmented_lagrange"``; omitted, the inner optimizer is ``"bfgs"`` over the
        top-level ``initial``/``lower``/``upper``. The inner method may be any method except
        ``"augmented_lagrange"`` itself and the two standalone classes
        ``"nelder_mead"``/``"brent"``.

    Returns
    -------
    OptimResult

    Examples
    --------
    >>> from corehydropy import Constraint, optim_minimize
    >>> def rosenbrock(p):
    ...     return (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2
    >>> fit = optim_minimize(rosenbrock, lower=[-5, -5], upper=[5, 5], seed=42)
    >>> import numpy as np
    >>> np.round(fit.parameters, 3)
    array([1., 1.])

    Constrained: minimize the same function on the unit disk.

    >>> con = Constraint(lambda p: p[0] ** 2 + p[1] ** 2, value=2.0, type="le")
    >>> fit = optim_minimize(rosenbrock, initial=[0, 0], lower=[-1.5, -1.5], upper=[1.5, 1.5],
    ...                      method="augmented_lagrange", constraints=[con])
    >>> np.round(fit.parameters, 3)
    array([1., 1.])
    """
    return _optim_run(objective, lower, upper, initial, method, seed, control or {}, maximize=False,
                      gradient=gradient, constraints=constraints, inner=inner)


def optim_maximize(objective, lower=None, upper=None, initial=None, method: str = "de", seed=None,
                   control: dict | None = None, gradient=None, constraints=None,
                   inner: dict | None = None) -> OptimResult:
    """Maximize a user-written objective. See :func:`optim_minimize` for the arguments.

    Every method is accepted, including ``"augmented_lagrange"``. Numerics v2.2.0 scales the
    primary objective inside the augmented Lagrangian while leaving constraint penalties
    direction neutral.

    Examples
    --------
    >>> from corehydropy import optim_maximize
    >>> def peak(p):
    ...     return -((p[0] - 2) ** 2 + (p[1] + 1) ** 2)
    >>> fit = optim_maximize(peak, lower=[-10, -10], upper=[10, 10], seed=7)
    >>> import numpy as np
    >>> np.round(fit.parameters, 3)
    array([ 2., -1.])
    """
    return _optim_run(objective, lower, upper, initial, method, seed, control or {}, maximize=True,
                      gradient=gradient, constraints=constraints, inner=inner)
