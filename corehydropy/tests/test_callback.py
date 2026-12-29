import copy
import math
import pickle

import numpy as np
import pytest

import corehydropy as ch
from corehydropy.callback import _rng_probe


def _boom(*_args):
    raise ValueError("my own error")


def test_root_find_solves_a_python_function():
    assert ch.root_find(lambda x: x**2 - 2, lower=0, upper=2) == pytest.approx(
        math.sqrt(2), abs=1e-8
    )


def test_root_find_needs_a_bracketed_root():
    with pytest.raises(Exception, match="not bracketed"):
        ch.root_find(lambda x: x**2 + 1, lower=0, upper=2)


def test_root_find_solves_with_bisection_secant_and_newton():
    def quad(x):
        return x**2 - 2

    def quad_deriv(x):
        return 2 * x

    assert ch.root_find(
        quad, lower=0, upper=4, method="bisection", first_guess=1
    ) == pytest.approx(math.sqrt(2), abs=1e-5)

    def cubic(x):
        return x**3 - x - 1

    assert ch.root_find(cubic, lower=-1, upper=5, method="secant") == pytest.approx(
        1.32472, abs=1e-5
    )

    # The basic (unbracketed) variant.
    assert ch.root_find(
        quad, method="newton", df=quad_deriv, first_guess=1
    ) == pytest.approx(math.sqrt(2), abs=1e-5)

    # Both lower and upper present selects the robust (bracket-aware) variant.
    def trig(x):
        return 2 * math.sin(x) - 3 * math.cos(x) - 0.5

    def trig_deriv(x):
        return 2 * math.cos(x) + 3 * math.sin(x)

    assert ch.root_find(
        trig, method="newton", df=trig_deriv, first_guess=0.5, lower=0, upper=math.pi
    ) == pytest.approx(1.12191713, abs=1e-5)

    with pytest.raises(Exception, match="first_guess"):
        ch.root_find(quad, lower=0, upper=4, method="bisection")
    with pytest.raises(Exception, match="df"):
        ch.root_find(quad, method="newton", first_guess=1)
    with pytest.raises(Exception, match="first_guess"):
        ch.root_find(quad, method="newton", df=quad_deriv)
    with pytest.raises(Exception, match="lower.*upper"):
        ch.root_find(quad, method="secant")
    with pytest.raises(Exception, match="lower.*upper"):
        ch.root_find(quad, lower=0, upper=None)


def test_root_find_system_solves_a_linear_system():
    # Test_NewtonRaphson.Test_Multi_LinearSystem: F([x;y]) = [3x + y - 9, x + 2y - 8], root [2, 3].
    def f(v):
        return [3 * v[0] + v[1] - 9, v[0] + 2 * v[1] - 8]

    def j(v):
        return [[3, 1], [1, 2]]

    root = ch.root_find_system(f, j, first_guess=[0, 0])
    np.testing.assert_allclose(root, [2, 3], atol=1e-5)

    # An error inside either callback reaches the caller unchanged, the same guard contract every
    # other callback method carries.
    with pytest.raises(Exception, match="my own error"):
        ch.root_find_system(_boom, j, first_guess=[0, 0])
    with pytest.raises(Exception, match="my own error"):
        ch.root_find_system(f, _boom, first_guess=[0, 0])


def test_derivative_differentiates_a_python_function():
    # f(x) = x^3, f'(2) = 12
    assert ch.derivative(lambda x: x**3, 2) == pytest.approx(12.0, abs=1e-6)
    # f(x) = sin(x), f'(pi / 3) = cos(pi / 3) = 0.5
    assert ch.derivative(math.sin, math.pi / 3) == pytest.approx(0.5, abs=1e-6)


def test_gradient_and_hessian_differentiate_a_python_function():
    def rosenbrock(p):
        return (1 - p[0]) ** 2 + 100 * (p[1] - p[0] ** 2) ** 2

    g = ch.gradient(rosenbrock, [1.0, 1.0])
    assert g == pytest.approx([0.0, 0.0], abs=1e-6)
    h = ch.hessian(rosenbrock, [1.0, 1.0])
    assert h.shape == (2, 2)
    assert h[0, 1] == pytest.approx(h[1, 0], abs=1e-6)

    # f(x, y) = x^2 + 2y^2 + xy has the constant Hessian [[2, 1], [1, 4]].
    quad = ch.hessian(lambda p: p[0] ** 2 + 2 * p[1] ** 2 + p[0] * p[1], [1.0, 2.0])
    assert quad == pytest.approx(np.array([[2.0, 1.0], [1.0, 4.0]]), abs=1e-3)


def test_quadrature_integrates_a_python_function():
    # Closed forms only: the C#-pinned oracles live in fixtures/callback/math.json.
    q = ch.quadrature(lambda x: x**2, 0, 3)
    assert q == pytest.approx(9.0, abs=1e-10)
    assert q.status == "Success"
    assert q.function_evaluations > 0
    # The result IS a float, so it composes with anything expecting one.
    assert isinstance(q, float)
    assert ch.quadrature(math.sin, 0, math.pi) == pytest.approx(2.0, abs=1e-8)
    assert ch.quadrature(math.exp, 0, 1) == pytest.approx(math.e - 1, abs=1e-8)


def test_quadrature_reports_the_rules_own_standard_error():
    # x**2 needs no subdivision (G10K21 is exact for it), so the accumulated error is nothing but
    # the rounding floor of the two rules' weighted sums. NOT bit-exact zero, and asserting that
    # was a portability bug: whether the Gauss and Kronrod sums round to the same double depends
    # on whether the compiler contracts `weight * fsum + acc` into an FMA. It does on arm64 (the
    # error is then exactly 0); it does not on a baseline x86-64 build with no FMA instruction,
    # where the error is 1.7763568394002505e-15 and `== 0.0` fails. The exact-zero case that IS
    # portable -- x**3 on [0, 1], where both sums round identically either way -- is pinned as an
    # oracle in fixtures/callback/math.json's quadrature_x_cubed, so it is covered there.
    assert ch.quadrature(lambda x: x**2, 0, 3).standard_error < 1e-14
    # A Lorentzian peak of half-width 0.01 does subdivide, so the error estimate is real. The
    # C#-pinned values for this exact run are fixtures/callback/math.json's
    # quadrature_peak_subdivides; here only the qualitative properties, to keep the oracle in the
    # fixture where it belongs.
    peak = ch.quadrature(lambda x: 1.0 / (1.0 + 1.0e4 * x * x), -1, 1)
    assert peak.function_evaluations > 21
    assert 0.0 < peak.standard_error < 1e-6


def test_a_quadrature_result_survives_pickle_and_deepcopy():
    # A float subclass whose __new__ takes more than the value needs __getnewargs__ or both round
    # trips raise "__new__() missing required positional arguments". OptimResult, the other object
    # this surface returns, is picklable, so this one has to be too.
    q = ch.quadrature(lambda x: 1.0 / (1.0 + 1.0e4 * x * x), -1, 1)
    for clone in (pickle.loads(pickle.dumps(q)), copy.deepcopy(q), copy.copy(q)):
        assert isinstance(clone, ch.QuadratureResult)
        assert float(clone) == float(q)
        assert clone.status == q.status
        assert clone.function_evaluations == q.function_evaluations
        assert clone.standard_error == q.standard_error


def test_a_quadrature_result_reprs_its_report():
    # The bare float repr would hide everything but the value; R's print() shows both attributes.
    q = ch.quadrature(lambda x: x**2, 0, 3)
    text = repr(q)
    assert "status='Success'" in text
    assert f"function_evaluations={q.function_evaluations}" in text
    assert "standard_error=" in text


def test_quadrature_supports_method_variants():
    # Test_AdaptiveGaussLobatto.Test_FXX: 0.5 + 24x + 3x^2 on [0, 2], true = 57.
    assert ch.quadrature(
        lambda x: 0.5 + 24.0 * x + 3.0 * x**2, 0, 2, method="gauss_lobatto"
    ) == pytest.approx(57.0, abs=1e-3)
    # Test_Integration.Test_MidPoint: x^3 on [0, 1] with 1000 fixed steps, true = 0.25.
    assert ch.quadrature(lambda x: x**3, 0, 1, method="midpoint", steps=1000) == pytest.approx(
        0.25, abs=1e-3
    )
    assert ch.quadrature(lambda x: x**3, 0, 1, method="simpsons") == pytest.approx(0.25, abs=1e-3)
    assert ch.quadrature(lambda x: x**3, 0, 1, method="trapezoidal") == pytest.approx(
        0.25, abs=1e-3
    )
    assert ch.quadrature(lambda x: x**3, 0, 1, method="adaptive_simpsons") == pytest.approx(
        0.25, abs=1e-3
    )
    assert ch.quadrature(lambda x: x**3, 0, 1, method="gauss_legendre") == pytest.approx(
        0.25, abs=1e-3
    )
    assert ch.quadrature(lambda x: x**3, 0, 1, method="gauss_legendre20") == pytest.approx(
        0.25, abs=1e-10
    )
    assert ch.quadrature(
        lambda x: x**3, 0, 1, method="simpsons_fixed", steps=1000
    ) == pytest.approx(0.25, abs=1e-3)
    assert ch.quadrature(
        lambda x: x**3, 0, 1, method="trapezoidal_fixed", steps=1000
    ) == pytest.approx(0.25, abs=1e-3)
    # Absent `method` still reaches the AdaptiveGaussKronrod path, byte-identical to before.
    assert ch.quadrature(lambda x: x**2, 0, 3).status == "Success"

    # `min_depth`/`max_depth` only apply to method="gauss_kronrod" or "adaptive_simpsons".
    with pytest.raises(ValueError, match="adaptive_simpsons"):
        ch.quadrature(lambda x: x, 0, 1, method="gauss_lobatto", min_depth=1)
    # `steps` only applies to the fixed-step statics and midpoint.
    with pytest.raises(ValueError, match="steps"):
        ch.quadrature(lambda x: x, 0, 1, method="gauss_lobatto", steps=10)

    # The tolerance-family options only apply to the five adaptive methods, not the five
    # fixed-rule statics: a fixed-rule method silently ignoring these used to be a no-op (review
    # finding).
    with pytest.raises(ValueError, match="absolute_tolerance"):
        ch.quadrature(lambda x: x, 0, 1, method="midpoint", absolute_tolerance=1e-12)
    with pytest.raises(ValueError, match="relative_tolerance"):
        ch.quadrature(lambda x: x, 0, 1, method="gauss_legendre", relative_tolerance=1e-12)
    with pytest.raises(ValueError, match="max_function_evaluations"):
        ch.quadrature(lambda x: x, 0, 1, method="simpsons_fixed", max_function_evaluations=100)


def test_quadrature_2d_integrates_over_a_rectangle():
    q = ch.quadrature_2d(lambda x, y: x + y, 0, 1, 0, 1)
    assert float(q) == pytest.approx(1.0, abs=1e-3)
    assert q.status == "Success"
    assert q.function_evaluations > 0
    assert q.standard_error >= 0.0

    gk = ch.quadrature_2d(
        lambda x, y: x + y, 0, 1, 0, 1, method="adaptive_gauss_kronrod"
    )
    assert float(gk) == pytest.approx(1.0, abs=1e-12)
    assert gk.status == "Success"
    assert gk.function_evaluations == 441

    def boom(x, y):
        raise ValueError("my own error")

    with pytest.raises(ValueError, match="my own error"):
        ch.quadrature_2d(boom, 0, 1, 0, 1)
    with pytest.raises(ValueError, match="must be below"):
        ch.quadrature_2d(lambda x, y: x + y, 1, 0, 0, 1)
    with pytest.raises(ValueError, match="method"):
        ch.quadrature_2d(lambda x, y: x + y, 0, 1, 0, 1, method="nope")


def test_ode_solve_rk4_on_exponential_growth():
    # dy/dt = y, y(0) = 1: the exact solution is y(t) = exp(t), so 100 rk4 steps to t = 1 should
    # land within 1e-5 of e. R's twin asserts the identical setup.
    y = ch.ode_solve(lambda t, y: y, initial_value=1, start_time=0, end_time=1, time_steps=100)
    assert len(y) == 100
    assert y[0] == pytest.approx(1.0)
    assert y[-1] == pytest.approx(math.e, abs=1e-5)


def test_ode_solve_reproduces_the_test_runge_kutta_family():
    def ode(t, y):
        return y - t**2 + 1

    valid = [0.5, 1.425639364649936, 2.640859085770477, 4.009155464830968, 5.305471950534675]

    rk2 = ch.ode_solve(ode, 0.5, 0, end_time=2, time_steps=5, method="rk2")
    assert list(rk2) == pytest.approx(valid, abs=1)

    rk4 = ch.ode_solve(ode, 0.5, 0, end_time=2, time_steps=5, method="rk4")
    assert list(rk4) == pytest.approx(valid, abs=1e-2)

    # The single-step overload: dt with no end_time returns one number, called in a loop.
    single = [0.5]
    y0, t0 = 0.5, 0.0
    for _ in range(4):
        y0 = ch.ode_solve(ode, y0, t0, dt=0.5, method="rk4")
        t0 += 0.5
        single.append(y0)
    assert single == pytest.approx(valid, abs=1e-2)

    rkf = [0.5]
    y0, t0 = 0.5, 0.0
    for _ in range(4):
        y0 = ch.ode_solve(ode, y0, t0, dt=0.5, dt_min=0.001, method="rkf")
        t0 += 0.5
        rkf.append(y0)
    assert rkf == pytest.approx(valid, abs=1e-4)

    rkck = [0.5]
    y0, t0 = 0.5, 0.0
    for _ in range(4):
        y0 = ch.ode_solve(ode, y0, t0, dt=0.5, dt_min=0.001, method="cash_karp")
        t0 += 0.5
        rkck.append(y0)
    assert rkck == pytest.approx(valid, abs=1e-3)


def test_ode_solve_refuses_a_bad_shape_and_reports_the_users_own_error():
    def boom(t, y):
        raise ValueError("my own error")

    with pytest.raises(ValueError, match="my own error"):
        ch.ode_solve(boom, 1, 0, end_time=1, time_steps=10)
    with pytest.raises(TypeError, match="must be a function"):
        ch.ode_solve("nope", 1, 0, end_time=1, time_steps=10)
    with pytest.raises(ValueError, match="end_time"):
        ch.ode_solve(lambda t, y: y, 1, 0, method="rk2")
    with pytest.raises(ValueError, match="dt_min"):
        ch.ode_solve(lambda t, y: y, 1, 0, dt=0.5, method="rkf")
    with pytest.raises(ValueError, match="method"):
        ch.ode_solve(lambda t, y: y, 1, 0, end_time=1, time_steps=10, method="nope")


def test_an_unsupplied_option_leaves_the_ported_default_in_force():
    # The wrapper writes an option key only when the caller passes one, so None and the ported
    # default must give the identical run. R's twin asserts the same.
    def f(x):
        return 1.0 / (1.0 + 1.0e4 * x * x)

    default_run = ch.quadrature(f, -1, 1)
    explicit_run = ch.quadrature(
        f,
        -1,
        1,
        absolute_tolerance=1e-8,
        relative_tolerance=1e-8,
        max_function_evaluations=10000000,
    )
    assert float(default_run) == float(explicit_run)
    assert default_run.function_evaluations == explicit_run.function_evaluations
    assert ch.root_find(lambda x: x**2 - 2, lower=0, upper=2) == ch.root_find(
        lambda x: x**2 - 2, lower=0, upper=2, tolerance=1e-8, max_iterations=1000
    )
    assert ch.derivative(lambda x: x**3, 2) == ch.derivative(lambda x: x**3, 2, step_size=-1.0)


def test_quadrature_reports_the_evaluation_cap_in_its_status():
    # 1 / sqrt(x) is unbounded at 0, so the rule never converges and the cap stops it.
    q = ch.quadrature(
        lambda x: 0.0 if x <= 0 else 1.0 / math.sqrt(x), 0, 1, max_function_evaluations=1000
    )
    assert q.status == "MaximumFunctionEvaluationsReached"
    assert q.function_evaluations >= 1000


def test_quadrature_matches_the_r_verb_argument_checks():
    with pytest.raises(ValueError):
        ch.quadrature(lambda x: x, 1, 0)
    with pytest.raises(ValueError, match="between 1e-15 and 1"):
        ch.quadrature(lambda x: x, 0, 1, absolute_tolerance=0.0)
    with pytest.raises(ValueError, match="between 1e-15 and 1"):
        ch.quadrature(lambda x: x, 0, 1, relative_tolerance=2.0)


@pytest.mark.parametrize(
    "call",
    [
        lambda f: ch.root_find(f, lower=0, upper=2),
        lambda f: ch.derivative(f, 2.0),
        lambda f: ch.gradient(f, [1.0, 1.0]),
        lambda f: ch.hessian(f, [1.0, 1.0]),
        # Quadrature is the arm where the TRAILING rethrow carries the weight: the ported
        # integrator neither throws nor converges on the guard's NaN sentinel, it just runs to
        # the evaluation cap and reports a NaN result, which would otherwise look like an answer.
        lambda f: ch.quadrature(f, 0, 3, max_function_evaluations=5000),
    ],
    ids=["root_find", "derivative", "gradient", "hessian", "quadrature"],
)
def test_an_error_inside_the_callback_reaches_the_caller(call):
    # Every method, not just one: the guard's sentinel is a value each ported routine can itself
    # reject, so an unwrapped drive site would report the internal error instead of this one.
    with pytest.raises(ValueError, match="my own error"):
        call(_boom)


def test_a_callback_returning_a_non_scalar_is_rejected():
    with pytest.raises(Exception, match="single number"):
        ch.root_find(lambda x: [1.0, 2.0], lower=0, upper=2)
    with pytest.raises(Exception, match="single number"):
        ch.gradient(lambda p: [1.0, 2.0], [1.0, 1.0])
    with pytest.raises(Exception, match="single number"):
        ch.quadrature(lambda x: [1.0, 2.0], 0, 1)


@pytest.mark.parametrize(
    "point", [[1.0, math.inf], [1.0, -math.inf], [1.0, math.nan], []], ids=["inf", "-inf", "nan", "empty"]
)
def test_a_non_finite_point_is_rejected_by_name(point):
    # The R twin (corehydror/tests/testthat/test-callback.R) asserts the identical message; R used
    # to let a non-finite point through to the spec serializer, which failed with an error naming
    # neither `x` nor the verb.
    expected = r"`x` must be a non-empty numeric vector of finite values"
    with pytest.raises(ValueError, match=expected):
        ch.gradient(lambda p: sum(v**2 for v in p), point)
    with pytest.raises(ValueError, match=expected):
        ch.hessian(lambda p: sum(v**2 for v in p), point)


def test_argument_checks_fire_before_the_core_is_reached():
    with pytest.raises(TypeError):
        ch.root_find("not a function", lower=0, upper=2)
    with pytest.raises(ValueError):
        ch.root_find(lambda x: x, lower=2, upper=0)
    with pytest.raises(ValueError):
        ch.gradient(lambda p: sum(p), [])


# --- the RNG handle -------------------------------------------------------------------------
#
# The handle cannot be constructed by a user -- it is only ever handed to a callback -- so it is
# tested through _rng_probe(), the internal verb that seeds a generator, hands a handle to `f`, and
# returns what `f` drew. The C#-pinned values for these runs live in
# fixtures/callback/rng_handle.json; here only the properties, and the lifetime rule. The R twin
# (corehydror/tests/testthat/test-callback.R) asserts the identical things.


def test_the_rng_handle_draws_from_the_core_seeded_stream_and_invalidates_after_the_call():
    captured = {}

    def f(parameters, rng):
        captured["rng"] = rng
        return rng.uniform(int(parameters[0]))

    out = _rng_probe(seed=12345, parameters=[3], f=f)
    assert len(out) == 3
    assert all(0.0 < v < 1.0 for v in out)
    assert isinstance(captured["rng"], ch.Rng)
    # The handle borrows the generator; using it after the call must raise, not read freed memory.
    with pytest.raises(RuntimeError, match="no longer valid"):
        captured["rng"].uniform(1)
    with pytest.raises(RuntimeError, match="no longer valid"):
        captured["rng"].integers(1, 0, 10)


def test_the_same_seed_gives_the_same_draws_and_a_different_seed_does_not():
    def draw(seed):
        return _rng_probe(seed, [5], lambda parameters, rng: rng.uniform(int(parameters[0])))

    assert draw(12345) == draw(12345)
    assert draw(12345) != draw(54321)


def test_rng_integers_draws_whole_numbers_on_a_half_open_range():
    k = _rng_probe(
        999,
        [50, 3, 7],
        lambda parameters, rng: rng.integers(*(int(v) for v in parameters)),
    )
    assert len(k) == 50
    # The upper bound is EXCLUDED, as in C# Next(minInclusive, maxExclusive).
    assert all(v in (3, 4, 5, 6) for v in k)
    # Uniforms and integers share one state, so interleaving them is not the same as taking them
    # separately -- the second uniform must continue after the integer, not repeat it.
    interleaved = _rng_probe(
        2024,
        [],
        lambda parameters, rng: list(rng.uniform(1))
        + [float(v) for v in rng.integers(1, 0, 1000)]
        + list(rng.uniform(1)),
    )
    straight = _rng_probe(2024, [], lambda parameters, rng: rng.uniform(2))
    assert interleaved[0] == straight[0]
    assert interleaved[2] != straight[1]


def test_a_handle_stored_from_an_earlier_call_is_dead_inside_a_later_one():
    # The misuse a garbage-collected host makes easy: keep the object, call again, reach for the
    # old one. The second call's handle is live; the first call's is not, and says so.
    kept = {}

    def first(parameters, rng):
        kept["rng"] = rng
        return rng.uniform(1)

    _rng_probe(1, [1], first)

    def second(parameters, rng):
        with pytest.raises(RuntimeError, match="no longer valid"):
            kept["rng"].uniform(1)
        return rng.uniform(1)

    assert len(_rng_probe(2, [1], second)) == 1

    # A handle captured in a closure built inside the callback is the same story: the closure
    # outlives the call, the borrow does not.
    def capture(parameters, rng):
        kept["later"] = lambda: rng.uniform(1)
        return rng.uniform(1)

    _rng_probe(3, [1], capture)
    with pytest.raises(RuntimeError, match="no longer valid"):
        kept["later"]()


def test_a_nested_call_gets_its_own_handle_and_leaves_the_outer_one_alone():
    # Each call scopes its OWN borrow, so an inner call cannot invalidate the outer handle and
    # cannot disturb the outer generator. Tasks 5 and 6 need this: a proposal that runs a nested
    # seeded verb must come back to a live handle and an undisturbed stream.
    def outer_fn(parameters, outer):
        a = list(outer.uniform(1))
        inner = _rng_probe(6, [1], lambda p2, rng2: rng2.uniform(1))
        return a + inner + list(outer.uniform(1))

    out = _rng_probe(5, [1], outer_fn)
    straight = _rng_probe(5, [1], lambda parameters, rng: rng.uniform(2))
    assert [out[0], out[2]] == straight


def test_the_rng_handle_rejects_nonsense_arguments():
    with pytest.raises(ValueError, match="positive whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.uniform(0))
    with pytest.raises(ValueError, match="must be below"):
        _rng_probe(1, [1], lambda parameters, rng: rng.integers(2, 5, 5))
    # The class is handed out, never constructed: a user cannot make one to point anywhere.
    with pytest.raises(TypeError):
        ch.Rng()


def test_an_error_raised_inside_an_rng_callback_reaches_the_caller_unchanged():
    with pytest.raises(ValueError, match="my own error"):
        _rng_probe(1, [1], _boom)


def test_a_range_wider_than_an_int32_span_is_an_error_not_an_overflowed_draw():
    # rng.integers hands `max - min` to the ported Next(int). C# computes that subtraction
    # unchecked and throws once it wraps negative; the same expression in C++ is undefined
    # behaviour, and integers(1, -2_000_000_000, 2_000_000_000) used to return an arbitrary
    # out-of-range integer (-208904155) in both languages. The R twin
    # (corehydror/tests/testthat/test-callback.R) asserts the same boundary.
    int_max = 2147483647
    at_boundary = _rng_probe(
        11, [1], lambda parameters, rng: [float(v) for v in rng.integers(1, 0, int_max)]
    )
    assert len(at_boundary) == 1
    assert 0 <= at_boundary[0] < int_max
    with pytest.raises(ValueError, match="too wide"):
        _rng_probe(11, [1], lambda parameters, rng: rng.integers(1, -1, int_max))
    with pytest.raises(ValueError, match="too wide"):
        _rng_probe(
            11, [1], lambda parameters, rng: rng.integers(1, -2_000_000_000, 2_000_000_000)
        )


def test_the_int_min_bound_is_the_same_in_both_packages():
    # R's rng_is_whole() tests `abs(x) <= .Machine$integer.max` (2147483647), so R refuses
    # -2147483648 -- and Python accepted it, making `integers(1, -2147483648, -2147483000)` a
    # legal call in one package and an error in the other. Both refuse it now, written as an int
    # and as a float, because the int path (__index__) casts it happily and needs its own bound.
    with pytest.raises(TypeError, match="single finite whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.integers(1, -2147483648, -2147483000))
    with pytest.raises(TypeError, match="single finite whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.integers(1, -2147483648.0, -2147483000))
    # One below the bound is still fine, so this is a boundary and not a blanket refusal.
    drawn = _rng_probe(
        1, [1], lambda parameters, rng: [float(v) for v in rng.integers(1, -2147483647, -2147483000)]
    )
    assert -2147483647 <= drawn[0] < -2147483000


def test_a_fractional_count_is_refused_rather_than_truncated_as_r_refuses_it():
    # R would happily make 2.7 into 2 while Python raised its own overload dump, so the same call
    # meant different things in the two packages and neither message named the argument. Both now
    # refuse it by name, in the same words.
    with pytest.raises(TypeError, match="`n` must be a single positive whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.uniform(2.7))
    with pytest.raises(TypeError, match="`n` must be a single positive whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.integers(2.7, 0, 5))
    with pytest.raises(TypeError, match="single finite whole number"):
        _rng_probe(1, [1], lambda parameters, rng: rng.integers(1, 0.5, 5))
    # A whole number spelled as a float is still a whole number -- which matters here, because
    # every number a callback is handed arrives as one (`parameters[0]`), exactly as in R.
    drawn = _rng_probe(1, [1], lambda parameters, rng: rng.uniform(2.0))
    assert len(drawn) == 2
    assert _rng_probe(1, [3], lambda parameters, rng: rng.uniform(parameters[0])) == _rng_probe(
        1, [3], lambda parameters, rng: rng.uniform(3)
    )


def test_a_handle_leaked_out_of_a_callback_that_then_raises_is_dead():
    # The unwind path, which only the C++ suite covered. A destructor runs whether the call returns
    # or throws, so the scope invalidates the borrow either way -- and a user who stashed the handle
    # before their own error meets a message rather than freed memory. The R twin is identical.
    leaked = {}

    def leak_then_raise(parameters, rng):
        leaked["rng"] = rng
        rng.uniform(1)
        raise ValueError("my own error, raised half way through")

    with pytest.raises(ValueError, match="my own error, raised half way through"):
        _rng_probe(1, [1], leak_then_raise)

    assert "rng" in leaked
    with pytest.raises(RuntimeError, match="no longer valid"):
        leaked["rng"].uniform(1)
    with pytest.raises(RuntimeError, match="no longer valid"):
        leaked["rng"].integers(1, 0, 2)


# --- mcmc_posterior --------------------------------------------------------------------------


def _gaussian_kernel(p):
    """The Gaussian kernel the fixture catalog uses, written the same way: arithmetic only,
    summed in an explicit loop rather than through sum()."""
    data = (4.9, 5.1, 5.0, 5.2, 4.8)
    acc = 0.0
    for x in data:
        acc += (x - p[0]) * (x - p[0])
    return -0.5 * acc


_ONE_PRIOR = [ch.Distribution("Uniform", [0.0, 10.0])]


def _run(**kwargs):
    args = dict(
        iterations=300, warmup=100, chains=2, thinning=1, seed=12345, initialize="Randomize"
    )
    args.update(kwargs)
    return ch.mcmc_posterior(_gaussian_kernel, [ch.Distribution("Uniform", [0.0, 10.0])], **args)


def test_mcmc_posterior_recovers_the_mean_of_a_user_written_posterior():
    fit = _run()
    assert fit["posterior_mean"][0] == pytest.approx(5.0, abs=0.2)
    assert fit["map"][0] == pytest.approx(5.0, abs=0.2)
    # The full mcmc_sample() shape, so a user can move between the two functions.
    assert list(fit) == list(ch.mcmc_sample([4.9, 5.1, 5.0, 5.2, 4.8], "Normal", iterations=200))
    assert fit["parameters"] == ["p1"]
    assert len(fit["chains"]) == 2
    assert fit["chains"][0].shape == (300, 1)
    assert len(fit["acceptance_rates"]) == 2


def test_two_seeded_mcmc_posterior_runs_are_identical():
    a, b = _run(), _run()
    assert (a["chains"][0] == b["chains"][0]).all()
    assert a["map_fitness"] == b["map_fitness"]
    # A different seed is a different chain, so the equality above is not vacuous.
    assert not (_run(seed=999)["chains"][0] == a["chains"][0]).all()


def test_a_two_parameter_model_reads_its_priors_in_order():
    # The prior list's length IS the parameter count, and the order is the order the
    # log-likelihood indexes. A straight line through eight points, intercept then slope.
    def ll(p):
        t = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        y = (2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1)
        acc = 0.0
        for i in range(len(t)):
            residual = y[i] - p[0] - p[1] * t[i]
            acc += residual * residual
        return -0.5 * acc

    fit = ch.mcmc_posterior(
        ll,
        [ch.Distribution("Uniform", [-5.0, 5.0]), ch.Distribution("Uniform", [0.0, 5.0])],
        sampler="DEMCz", iterations=300, warmup=100, chains=3, thinning=1, seed=12345,
        initialize="Randomize",
    )
    assert fit["parameters"] == ["p1", "p2"]
    assert fit["map"][0] == pytest.approx(0.1, abs=0.5)
    assert fit["map"][1] == pytest.approx(2.0, abs=0.2)


# A model whose full conditional really is uniform, so the proposal below is an EXACT Gibbs step
# (draw from the conditional, accept unconditionally) rather than a random walk in Gibbs clothing:
# with x_i ~ Uniform(mu - 1, mu + 1) and a flat prior, mu given the data is
# Uniform(max(x) - 1, min(x) + 1). For this data that is Uniform(4.2, 5.8), mean exactly 5 and sd
# 1.6 / sqrt(12) = 0.4619. Arithmetic only, matching the fixture catalog.
_UNIFORM_WIDTH_DATA = (4.9, 5.1, 5.0, 5.2, 4.8)


def _uniform_width_kernel(p):
    for x in _UNIFORM_WIDTH_DATA:
        if x - p[0] > 1.0 or p[0] - x > 1.0:
            return float("-inf")
    return 0.0


def _uniform_conditional(parameters, rng):
    lo = max(_UNIFORM_WIDTH_DATA) - 1.0
    hi = min(_UNIFORM_WIDTH_DATA) + 1.0
    return [lo + rng.uniform(1)[0] * (hi - lo)]


# ALL EIGHT samplers mcmc_posterior()'s own `sampler` argument accepts. A guard wired for one
# sampler's arm and silently missing on another is exactly the shape of bug a previous phase
# shipped, and a single-sampler test cannot catch it.
_ALL_SAMPLERS = [
    ("RWMH", 2, 100, 50),
    ("ARWMH", 2, 100, 50),
    ("DEMCz", 3, 100, 50),
    ("DEMCzs", 3, 100, 50),
    ("HMC", 2, 100, 50),
    ("NUTS", 2, 100, 50),
    # SNIS is not a Markov chain: its own ported validation rejects any warm-up and requires
    # iterations >= output_length, which mcmc_posterior() does not expose (fixed at the ported
    # default, 10000) -- so this is the smallest legal call, not an arbitrary round number.
    ("SNIS", 1, 10000, None),
    # Gibbs runs one chain by construction and needs a working proposal before the log-likelihood
    # is ever reached, so it is the arm where two callbacks are live at once.
    ("Gibbs", None, 100, 50),
]


@pytest.mark.parametrize("initialize", ["Randomize", "MAP"])
@pytest.mark.parametrize("sampler,chains,iterations,warmup", _ALL_SAMPLERS)
def test_an_error_raised_inside_the_log_likelihood_reaches_the_caller(
    sampler, chains, iterations, warmup, initialize
):
    # On BOTH initialization paths, and they fail differently underneath: "Randomize" never raises
    # of its own accord (-infinity is a legal, always rejected fitness, so the chain runs to
    # completion), while "MAP" hands DifferentialEvolution nothing but -infinity and can throw
    # from its own internals first. Only the guard makes the user's own message win in both.
    def boom(p):
        raise ValueError("my own error")

    kwargs = dict(
        sampler=sampler, iterations=iterations, chains=chains, thinning=1, seed=12345,
        initialize=initialize,
    )
    if warmup is not None:
        kwargs["warmup"] = warmup
    if sampler == "Gibbs":
        kwargs["proposal"] = _uniform_conditional
    with pytest.raises(ValueError, match="my own error"):
        ch.mcmc_posterior(boom, _ONE_PRIOR, **kwargs)


def test_mcmc_posterior_refuses_a_prior_list_that_is_not_one():
    with pytest.raises(TypeError, match="non-empty sequence of Distribution objects"):
        ch.mcmc_posterior(_gaussian_kernel, [])
    with pytest.raises(TypeError, match="non-empty sequence of Distribution objects"):
        ch.mcmc_posterior(_gaussian_kernel, "Uniform")
    with pytest.raises(TypeError, match="non-empty sequence of Distribution objects"):
        ch.mcmc_posterior(_gaussian_kernel, [ch.Distribution("Uniform", [0.0, 10.0]), 3])
    with pytest.raises(TypeError, match="`log_likelihood` must be a function"):
        ch.mcmc_posterior("not a function", _ONE_PRIOR)
    with pytest.raises(ValueError, match="unknown sampler"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, sampler="Nope")
    # Gibbs is a legal sampler now, but not without the one thing it cannot default.
    with pytest.raises(ValueError, match="requires a `proposal` function"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, sampler="Gibbs")
    # A None seed used to reach int(None) and fail deep inside the JSON builder with a message
    # that never names the argument; it is now refused by name before that point.
    with pytest.raises(TypeError, match="`seed` must not be None"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, seed=None)
    # A single Distribution is accepted for a one-parameter model.
    fit = ch.mcmc_posterior(
        _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), iterations=100, warmup=50,
        chains=2, thinning=1, seed=12345, initialize="Randomize",
    )
    assert fit["parameters"] == ["p1"]


def test_a_log_likelihood_indexing_past_its_priors_fails_by_name():
    # The likeliest user error on this surface: two parameters written, one prior given. Python
    # raises IndexError of its own accord, and the guard has to carry it out intact.
    with pytest.raises(IndexError):
        ch.mcmc_posterior(
            lambda p: -0.5 * (p[0] * p[0] + p[1] * p[1]), _ONE_PRIOR, iterations=100, warmup=50,
            chains=2, thinning=1, seed=12345, initialize="Randomize",
        )


def test_output_length_is_exposed_and_reproduces_the_cross_language_fixture():
    # The fixture fixtures/callback/callback_cross_language.json runs this construct with
    # output_length 100 and asserts its posterior mean and median at ZERO tolerance. Until the
    # option was exposed, those two numbers could not be reproduced through the public verb at all:
    # the ported sampler summarizes the OUTPUT BLOCK, not the recorded chain, and the block's
    # default length is 10,000. The same call in R returns the same doubles.
    fit = ch.mcmc_posterior(
        _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler="Gibbs",
        proposal=_uniform_conditional, iterations=300, warmup=100, thinning=1,
        output_length=100, seed=12345, initialize="Randomize",
    )
    assert fit["posterior_mean"][0] == 4.984069999799132
    assert fit["posterior_median"][0] == 4.943827163241803
    # The recorded chain is untouched by it: same length, same states, same MAP.
    assert fit["chains"][0].shape == (300, 1)
    assert fit["map"][0] == 5.7310633707791565

    # The ported floor is refused by name in both verbs rather than by the ported sentence.
    floor = "at least 100"
    with pytest.raises(ValueError, match=floor):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, output_length=99)
    with pytest.raises(ValueError, match=floor):
        ch.mcmc_sample([4.9, 5.1, 5.0], "Normal", output_length=99)


def test_snis_is_refused_the_settings_its_own_ported_validation_refuses():
    with pytest.raises(ValueError, match="supports `chains=1` only"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, sampler="SNIS", chains=4)
    # And it runs when left alone: no auto-derived warm-up, because its ValidateSettings rejects
    # any. Its other ported rule is `Iterations >= OutputLength`, and OutputLength is not a
    # setting this surface exposes, so 10,000 is the smallest iteration count SNIS accepts here.
    fit = ch.mcmc_posterior(
        _gaussian_kernel, _ONE_PRIOR, sampler="SNIS", iterations=10000, seed=12345,
        initialize="Randomize",
    )
    assert fit["posterior_mean"][0] == pytest.approx(5.0, abs=0.5)


# --- the Gibbs proposal and the HMC/NUTS gradient ---------------------------------------------


def test_gibbs_runs_with_a_user_written_proposal():
    fit = ch.mcmc_posterior(
        _uniform_width_kernel, [ch.Distribution("Uniform", [0.0, 10.0])],
        sampler="Gibbs", proposal=_uniform_conditional,
        iterations=500, warmup=100, thinning=1, seed=12345, initialize="Randomize",
    )
    assert fit["posterior_mean"][0] == pytest.approx(5.0, abs=0.5)
    # The conditional's own moments, which say the draws came from the proposal and not from some
    # fallback: Uniform(4.2, 5.8) has sd 0.4619, and no state can fall outside its support.
    assert fit["posterior_sd"][0] == pytest.approx(0.4619, abs=0.05)
    assert ((fit["chains"][0] >= 4.2) & (fit["chains"][0] <= 5.8)).all()
    # The ported constructor forces one chain; Gelman-Rubin needs two, so rhat is NaN here.
    assert len(fit["chains"]) == 1
    assert math.isnan(fit["rhat"][0])


def test_two_seeded_gibbs_runs_are_identical_and_the_proposal_draws_off_the_core_stream():
    def run(seed):
        return ch.mcmc_posterior(
            _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
            sampler="Gibbs", proposal=_uniform_conditional,
            iterations=300, warmup=100, thinning=1, seed=seed, initialize="Randomize",
        )["chains"][0]

    assert (run(12345) == run(12345)).all()
    # A different seed is a different chain, which is what says the proposal is drawing off the
    # generator the run seeded rather than off Python's own.
    assert not (run(12345) == run(999)).all()


def test_a_proposal_returning_the_wrong_number_of_values_is_refused_by_name():
    with pytest.raises(ValueError, match="must return one value per parameter"):
        ch.mcmc_posterior(
            _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
            sampler="Gibbs", proposal=lambda parameters, rng: list(rng.uniform(2)),
            iterations=100, warmup=50, thinning=1, seed=12345, initialize="Randomize",
        )


def test_a_proposal_returning_nan_is_refused():
    # Review fix (Task 5, finding 1): as_vector_vector_fn (corehydropy/src/bindings/callback.cpp)
    # converts BOTH the Gibbs proposal and the HMC/NUTS gradient, and used to have no NaN check at
    # all, while its R twin (corehydror/src/callback.cpp) has always rejected NA/NaN by name. A
    # proposal returning nan was therefore a clear error in R and a silently garbage chain in
    # Python. +/-inf is deliberately NOT refused here (see the gradient case below) -- only nan is.
    with pytest.raises(RuntimeError, match="returned nan rather than a number"):
        ch.mcmc_posterior(
            _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
            sampler="Gibbs", proposal=lambda parameters, rng: [float("nan")],
            iterations=100, warmup=50, thinning=1, seed=12345, initialize="Randomize",
        )


@pytest.mark.parametrize("initialize", ["Randomize", "MAP"])
def test_an_error_raised_inside_the_proposal_reaches_the_caller(initialize):
    # The proposal's OWN guard, which no log-likelihood test can prove: it runs beside the
    # log-likelihood on a SHARED abort state, so the first throw -- whichever callback it comes
    # from -- short-circuits both and is the message that surfaces.
    def boom(parameters, rng):
        raise ValueError("my own proposal error")

    with pytest.raises(ValueError, match="my own proposal error"):
        ch.mcmc_posterior(
            _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
            sampler="Gibbs", proposal=boom,
            iterations=100, warmup=50, thinning=1, seed=12345, initialize=initialize,
        )


def test_a_handle_leaked_out_of_a_proposal_is_dead_afterwards():
    leaked = {}

    def leaky(parameters, rng):
        leaked["rng"] = rng
        return _uniform_conditional(parameters, rng)

    ch.mcmc_posterior(
        _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
        sampler="Gibbs", proposal=leaky,
        iterations=100, warmup=50, thinning=1, seed=12345, initialize="Randomize",
    )
    with pytest.raises(RuntimeError, match="no longer valid"):
        leaked["rng"].uniform(1)


@pytest.mark.parametrize("sampler", ["HMC", "NUTS"])
def test_hmc_and_nuts_accept_an_analytic_gradient_and_still_default_without_one(sampler):
    # The smooth Gaussian kernel again, with its analytic gradient d/dmu = sum(x - mu).
    calls = {"n": 0}

    def grad(p):
        calls["n"] += 1
        acc = 0.0
        for x in (4.9, 5.1, 5.0, 5.2, 4.8):
            acc += x - p[0]
        return [acc]

    kwargs = dict(
        sampler=sampler, iterations=200, warmup=50, chains=2, thinning=1, seed=12345,
        initialize="Randomize",
    )
    with_gradient = ch.mcmc_posterior(
        _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), gradient=grad, **kwargs
    )
    assert calls["n"] > 0  # the user's gradient really was the one used
    assert with_gradient["posterior_mean"][0] == pytest.approx(5.0, abs=0.3)
    # No gradient leaves the ported bound-aware finite-difference default in force.
    without = ch.mcmc_posterior(
        _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), **kwargs
    )
    assert without["posterior_mean"][0] == pytest.approx(5.0, abs=0.3)
    # A DELIBERATELY WRONG gradient is what proves the supplied function drives the leapfrog
    # rather than being quietly ignored. Comparing the analytic run with the default one would
    # not: the central difference of a quadratic log-density is exact up to rounding, so those two
    # agree to about 4e-16 (fixtures/callback/mcmc.json's two HMC cases say the same thing with
    # real numbers). Half the true gradient rather than zero: a zero gradient leaves the momentum
    # unturned, so NUTS never detects a U-turn and builds its full 2**10 tree every iteration --
    # correct behaviour, but a million callbacks for one assertion.
    wrong = ch.mcmc_posterior(
        _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]),
        gradient=lambda p: [0.5 * grad(p)[0]], **kwargs
    )
    assert not (wrong["chains"][0] == without["chains"][0]).all()


@pytest.mark.parametrize("sampler", ["HMC", "NUTS"])
@pytest.mark.parametrize("initialize", ["Randomize", "MAP"])
def test_a_gradient_that_raises_reaches_the_caller(sampler, initialize):
    def boom(p):
        raise ValueError("my own gradient error")

    with pytest.raises(ValueError, match="my own gradient error"):
        ch.mcmc_posterior(
            _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler=sampler,
            gradient=boom, iterations=100, warmup=50, chains=2, thinning=1, seed=12345,
            initialize=initialize,
        )


def test_a_gradient_returning_the_wrong_number_of_values_is_refused_by_name():
    with pytest.raises(ValueError, match="must return one value per parameter"):
        ch.mcmc_posterior(
            _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler="HMC",
            gradient=lambda p: [1.0, 2.0], iterations=100, warmup=50, chains=2, thinning=1,
            seed=12345, initialize="Randomize",
        )


@pytest.mark.parametrize("sampler", ["HMC", "NUTS"])
def test_a_gradient_returning_nan_is_refused(sampler):
    # Review fix (Task 5, finding 1): mirrors as_vector_scalar_fn's own std::isnan loop (which
    # already refused a nan LOG-LIKELIHOOD) so the vector-returning converter refuses a nan
    # ELEMENT too, for parity with corehydror's as_vector_vector_fn, which has always rejected
    # NA/NaN. +/-inf is deliberately NOT refused: an out-of-support log-density legitimately
    # returns -inf and every sampler treats it as a rejected point, but nan is never an answer.
    with pytest.raises(RuntimeError, match="returned nan rather than a number"):
        ch.mcmc_posterior(
            _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler=sampler,
            gradient=lambda p: [float("nan")], iterations=100, warmup=50, chains=2, thinning=1,
            seed=12345, initialize="Randomize",
        )


def test_a_one_parameter_proposal_or_gradient_may_return_a_bare_number():
    # The same rule the bootstrap delegates follow: R has no scalar type, so a one-parameter
    # proposal or gradient there is written as a bare numeric, and Python accepts the same spelling
    # rather than making the two packages' examples differ over a pair of brackets.
    kwargs = dict(iterations=300, warmup=100, thinning=1, seed=12345, initialize="Randomize")
    bare = ch.mcmc_posterior(
        _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler="Gibbs",
        proposal=lambda parameters, rng: _uniform_conditional(parameters, rng)[0], **kwargs,
    )["chains"][0]
    wrapped = ch.mcmc_posterior(
        _uniform_width_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler="Gibbs",
        proposal=_uniform_conditional, **kwargs,
    )["chains"][0]
    assert (bare == wrapped).all()

    # The Gaussian kernel's analytic gradient, d/dmu = sum(x - mu), returned bare.
    def grad_bare(p):
        acc = 0.0
        for x in (4.9, 5.1, 5.0, 5.2, 4.8):
            acc += x - p[0]
        return acc

    for sampler in ("HMC", "NUTS"):
        assert ch.mcmc_posterior(
            _gaussian_kernel, ch.Distribution("Uniform", [0.0, 10.0]), sampler=sampler,
            gradient=grad_bare, chains=2, **kwargs,
        )["posterior_mean"][0] == pytest.approx(5.0, abs=0.5)


def test_each_delegate_is_refused_by_the_samplers_that_have_no_use_for_it():
    with pytest.raises(ValueError, match="only used by the Gibbs sampler"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, proposal=_uniform_conditional)
    with pytest.raises(ValueError, match="only used by the HMC and NUTS samplers"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, gradient=lambda p: [1.0])
    with pytest.raises(TypeError, match="`proposal` must be a function"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, sampler="Gibbs", proposal="nope")
    with pytest.raises(TypeError, match="`gradient` must be a function"):
        ch.mcmc_posterior(_gaussian_kernel, _ONE_PRIOR, sampler="HMC", gradient="nope")


# --- bootstrap_custom, the four bootstrap delegates -------------------------------------------
#
# The model throughout is the plainest one there is: an iid resample of a fixed sample, fitted by
# its mean. Written with `+ - * /` and an explicit loop rather than statistics.mean(), so the
# identical call in R resamples AND computes the identical numbers. The C#-pinned oracle for this
# same model lives in fixtures/callback/bootstrap.json.
_BOOT_DATA = [4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7]


def _boot_resample(data, parameters, rng):
    # rng.integers draws on [0, n), counting from 0 exactly as the ported delegate does.
    return [data[k] for k in rng.integers(len(data), 0, len(data))]


def _boot_fit(data):
    acc = 0.0
    for x in data:
        acc += x
    return [acc / len(data)]


def _boot_statistic(parameters):
    return parameters


def _boot_jackknife(data, index):
    return list(data[:index]) + list(data[index + 1:])


def _boot_sample_mean():
    acc = 0.0
    for x in _BOOT_DATA:
        acc += x
    return acc / len(_BOOT_DATA)


def test_bootstrap_custom_brackets_the_sample_mean():
    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, replicates=500, seed=12345
    )
    assert res["lower"][0] < _boot_sample_mean() < res["upper"][0]
    # The point estimate is the statistic of the ORIGINAL fit, not a bootstrap average.
    assert res["estimate"][0] == pytest.approx(_boot_sample_mean(), rel=1e-15)
    assert res["failed_replicates"] == 0
    assert res["valid_count"][0] == 500


def test_a_length_one_return_may_be_written_as_a_bare_number_as_it_is_in_r():
    # R has no scalar type: `acc / length(data)` there IS a numeric of length one, and corehydror's
    # own documented bootstrap_custom example fits the mean exactly that way. Python used to require
    # `[acc / len(data)]`, so the two packages' examples could not be transliterations of each
    # other -- the cross-language asymmetry this project least tolerates. A bare number is now the
    # one-element sequence it stands for, here and in every other callback that returns numbers.
    def fit_bare(data):
        acc = 0.0
        for x in data:
            acc += x
        return acc / len(data)

    def statistic_bare(parameters):
        return parameters[0]

    def resample_bare(data, parameters, rng):
        return [data[k] for k in rng.integers(len(data), 0, len(data))]

    kwargs = dict(replicates=200, seed=12345)
    bare = ch.bootstrap_custom(_BOOT_DATA, resample_bare, fit_bare, statistic_bare, **kwargs)
    wrapped = ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, **kwargs)
    assert bare["estimate"][0] == wrapped["estimate"][0]
    assert bare["lower"][0] == wrapped["lower"][0]
    assert bare["upper"][0] == wrapped["upper"][0]

    # The same for a jackknife of a one-observation sample, which is the only data delegate that
    # can legitimately return one number.
    assert ch.bootstrap_custom(
        [1.0, 2.0], resample_bare, fit_bare, statistic_bare,
        jackknife=lambda data, index: data[1 - index], replicates=50, seed=1, ci_method="BCa",
    )["estimate"][0] == pytest.approx(1.5, rel=1e-15)


def test_two_seeded_bootstrap_runs_are_identical_and_the_resample_draws_off_the_core_stream():
    def run(seed):
        return ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, replicates=200, seed=seed
        )["lower"][0]

    assert run(12345) == run(12345)
    # A different seed is a different interval, which is what says the resample is drawing off the
    # generator the run seeded rather than off Python's own.
    assert run(12345) != run(999)


def test_bca_without_a_jackknife_is_refused_before_any_resampling_happens():
    calls = []

    def counting_resample(data, parameters, rng):
        calls.append(1)
        return _boot_resample(data, parameters, rng)

    with pytest.raises(ValueError, match="jackknife"):
        ch.bootstrap_custom(
            _BOOT_DATA, counting_resample, _boot_fit, _boot_statistic,
            replicates=500, seed=12345, ci_method="BCa",
        )
    # The ported class only checks this inside GetConfidenceIntervals, i.e. after every replicate
    # has already called back into Python. Zero resample calls is the proof that this comes first.
    assert calls == []


def test_an_error_raised_inside_each_of_the_four_delegates_reaches_the_caller():
    # One test per delegate: a guard wired for one and missing on another is exactly the shape of
    # bug a four-callback surface invites, and a test that only makes `fit` throw cannot catch it.
    with pytest.raises(ValueError, match="my own error"):
        ch.bootstrap_custom(_BOOT_DATA, _boom, _boot_fit, _boot_statistic,
                            replicates=20, seed=12345)
    with pytest.raises(ValueError, match="my own error"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boom, _boot_statistic,
                            replicates=20, seed=12345)
    with pytest.raises(ValueError, match="my own error"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boom,
                            replicates=20, seed=12345)
    with pytest.raises(ValueError, match="my own error"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            jackknife=_boom, replicates=20, seed=12345, ci_method="BCa")


@pytest.mark.parametrize("ci_method", ["Percentile", "BiasCorrected", "Normal", "BCa"])
def test_every_confidence_interval_method_runs_and_brackets_the_estimate(ci_method):
    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, jackknife=_boot_jackknife,
        replicates=200, seed=12345, ci_method=ci_method,
    )
    assert res["lower"][0] < res["upper"][0]
    assert res["estimate"][0] == pytest.approx(_boot_sample_mean(), rel=1e-15)
    assert res["ci_method"] == ci_method


def test_bootstrap_t_runs_the_studentized_workflow():
    # BootstrapT nests `inner_replicates` more resample+fit pairs inside every replicate, so it is
    # driven small here on purpose.
    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
        replicates=40, inner_replicates=20, seed=12345, ci_method="BootstrapT",
    )
    assert res["lower"][0] < res["upper"][0]


def test_max_retries_reaches_the_ported_class_and_bounds_the_retry_count():
    with pytest.raises(ValueError, match="`max_retries` must be a single positive whole number"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            replicates=20, seed=12345, max_retries=0)
    # A fit that always returns a non-finite parameter is a failed replicate by the ported
    # class's own vocabulary (see the nan-symmetry test above), so it is retried up to
    # `max_retries` times and then given up on -- proving the knob reaches C++ rather than being
    # silently ignored, by counting exactly how many times `fit` is called.
    fit_calls = []

    def always_fails(data):
        fit_calls.append(1)
        return [float("nan")]

    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, always_fails, _boot_statistic,
        replicates=5, seed=12345, parameters=[5.0], max_retries=3,
    )
    assert res["failed_replicates"] == 5
    assert len(fit_calls) == 5 * 3


def test_a_statistic_of_more_than_one_value_is_labelled_per_statistic():
    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, _boot_fit, lambda p: [p[0], p[0] * p[0]],
        replicates=200, seed=12345,
    )
    assert len(res["estimate"]) == 2
    assert res["estimate"][1] == pytest.approx(_boot_sample_mean() ** 2, rel=1e-15)
    assert res["lower"][1] < res["upper"][1]


def test_wrong_shaped_returns_are_refused_by_name():
    with pytest.raises(ValueError, match="must return one value per parameter"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, lambda data: [1.0, 2.0], _boot_statistic,
                            replicates=20, seed=12345, parameters=[5.0])
    with pytest.raises(ValueError, match="resample function must return at least one value"):
        ch.bootstrap_custom(_BOOT_DATA, lambda data, parameters, rng: [], _boot_fit,
                            _boot_statistic, replicates=20, seed=12345)
    # A jackknife that drops nothing. The ported BCa would answer it with 0/0 and a NaN interval
    # rather than an error, so the guarded delegate names it instead.
    with pytest.raises(ValueError, match="must return fewer values than it was given"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            jackknife=lambda data, index: list(data),
                            replicates=20, seed=12345, ci_method="BCa")


def test_a_resample_or_jackknife_returning_nan_is_refused_and_a_fit_or_statistic_is_not():
    # The split is deliberate and matches corehydror's converters exactly. Data has no non-finite
    # meaning, so a nan sample would surface inside the user's OWN fit two calls later.
    with pytest.raises(RuntimeError, match="resample function returned nan"):
        ch.bootstrap_custom(_BOOT_DATA, lambda data, parameters, rng: [data[0], float("nan")],
                            _boot_fit, _boot_statistic, replicates=20, seed=12345)
    with pytest.raises(RuntimeError, match="jackknife function returned nan"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            jackknife=lambda data, index: [float("nan")] + _boot_jackknife(data, index),
                            replicates=20, seed=12345, ci_method="BCa")
    # A fit or a statistic is different: the ported class tests those for finiteness itself and
    # reads a non-finite value as "this replicate failed", retries it, and reports the count.
    # Refusing it here would steal that behaviour, so an all-nan fit is a run of failed replicates.
    failing = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, lambda data: [float("nan")], _boot_statistic,
        replicates=5, seed=12345, parameters=[5.0],
    )
    assert failing["failed_replicates"] == 5
    assert failing["valid_count"][0] == 0


# --- bootstrap_custom, the pivotal run type ----------------------------------------------------
#
# The pivotal bootstrap fits through ONE delegate the other run type does not have: a
# covariance-aware fit returning the parameters AND their covariance. The model here is the
# two-parameter Normal location-scale MLE of the same eight observations, whose covariance is
# analytic -- diag(s2 / n, s2 / (2n)) -- so the whole callback is arithmetic plus sqrt, and sqrt is
# the one libm function IEEE 754 requires to be correctly rounded, so the identical call in R
# computes the identical numbers. The C#-pinned oracle for this same model lives in
# fixtures/callback/bootstrap.json, and its cross-language twin at ZERO tolerance in
# fixtures/callback/callback_cross_language.json.
def _boot_fit_with_covariance(data):
    n = float(len(data))
    acc = 0.0
    for x in data:
        acc += x
    mu = acc / n
    ss = 0.0
    for x in data:
        ss += (x - mu) * (x - mu)
    s2 = ss / n
    return {
        "parameters": [mu, math.sqrt(s2)],
        "covariance": [[s2 / n, 0.0], [0.0, s2 / (2.0 * n)]],
    }


def test_a_seeded_pivotal_run_reports_its_diagnostics_and_both_interval_blocks():
    res = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
        fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
        replicates=200, seed=12345,
    )
    diagnostics = res["pivotal_diagnostics"]
    assert diagnostics["requested_replicates"] == 200
    assert diagnostics["failed_raw_replicates"] == 0
    assert diagnostics["rejected_raw_replicates"] == 0
    assert diagnostics["accepted_raw_replicates"] == 200
    assert diagnostics["retained_pivotal_replicates"] == 200
    assert (
        diagnostics["retained_pivotal_replicates"] + diagnostics["invalid_pivotal_replicates"]
        == diagnostics["accepted_raw_replicates"]
    )
    assert res["run_type"] == "pivotal"

    # Two interval blocks, not one: the pivotal ensemble and the raw covariance-aware fits it was
    # built from (GetRawPivotalConfidenceIntervals). Both bracket the population estimate.
    assert len(res["estimate"]) == 2
    assert res["lower"][0] < res["estimate"][0] < res["upper"][0]
    assert res["raw_lower"][0] < res["estimate"][0] < res["raw_upper"][0]
    # And they are NOT the same interval: the transform reinflates each raw fit through the parent
    # covariance, so the two blocks disagree even though they come from one run.
    assert res["lower"][0] != res["raw_lower"][0]
    assert res["upper"][1] != res["raw_upper"][1]


def test_a_seeded_pivotal_run_repeats_exactly_and_moves_with_the_seed():
    def run(seed):
        return ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=100, seed=seed,
        )["lower"][0]

    assert run(12345) == run(12345)
    assert run(12345) != run(999)


def test_the_pivotal_options_reach_the_ported_class():
    def base(**kwargs):
        return ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=100, seed=12345, **kwargs,
        )

    plain = base()

    # A z limit small enough to reject draws: the Drop default then retains fewer than it accepted,
    # and the two counts still add up.
    limited = base(pivotal_z_limit=0.5)
    assert limited["pivotal_diagnostics"]["invalid_pivotal_replicates"] > 0
    assert (
        limited["pivotal_diagnostics"]["retained_pivotal_replicates"]
        == limited["pivotal_diagnostics"]["accepted_raw_replicates"]
        - limited["pivotal_diagnostics"]["invalid_pivotal_replicates"]
    )
    # UseRaw keeps every draw instead of dropping the invalid ones, which is the one thing the
    # policy can be observed to do.
    kept = base(pivotal_z_limit=0.5, pivotal_invalid_draw_policy="use_raw")
    assert (
        kept["pivotal_diagnostics"]["retained_pivotal_replicates"]
        == kept["pivotal_diagnostics"]["accepted_raw_replicates"]
    )
    assert (
        kept["pivotal_diagnostics"]["invalid_pivotal_replicates"]
        == limited["pivotal_diagnostics"]["invalid_pivotal_replicates"]
    )

    # Jitter perturbs the standardized vector, so it must move the interval and nothing else.
    jittered = base(add_pivotal_jitter=True, pivotal_jitter_scale=0.5)
    assert jittered["lower"][0] != plain["lower"][0]
    # A named link is resolved core-side, so it must move the interval. NOTE the link is on the MEAN
    # here, not on the scale, and that is not arbitrary: for this model's analytic covariance the log
    # link on sigma is invariant. Identity gives a pivotal draw of a + (a / r)(a - r) = a^2 / r
    # (because the covariance of sigma-hat is sigma^2 / 2n, so the ratio of the two Cholesky factors
    # is a / r), and the log link gives exp(2 log a - log r) = a^2 / r as well -- the same number to
    # about 1e-11. A test that linked sigma would therefore pass whether or not the link reached the
    # core at all.
    linked = base(pivotal_links=["Log", None])
    assert linked["lower"][0] != plain["lower"][0]


def test_an_error_raised_inside_fit_with_covariance_reaches_the_caller():
    with pytest.raises(ValueError, match="my own error"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boom, run_type="pivotal", replicates=20, seed=12345,
        )


def test_the_pivotal_run_type_refuses_the_arguments_it_cannot_use():
    with pytest.raises(ValueError, match="unknown run_type"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            run_type="nope")
    with pytest.raises(TypeError, match=r"`fit_with_covariance` must be a function taking \(data\)"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            run_type="pivotal")
    # `fit` is not used by the pivotal run: refused rather than silently ignored.
    with pytest.raises(ValueError, match="`fit` is not used"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=20, seed=12345,
        )
    with pytest.raises(ValueError, match='only used when `run_type` is "pivotal"'):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            fit_with_covariance=_boot_fit_with_covariance)
    with pytest.raises(ValueError, match='only used when `run_type` is "pivotal"'):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            pivotal_z_limit=3.0)
    # And the other way round: the two arguments the pivotal run has no use for. Neither the BCa
    # jackknife nor the studentized inner replicates can be reached from it, since it takes only a
    # percentile interval.
    for unused in ({"jackknife": _boot_jackknife}, {"inner_replicates": 20}):
        (name,) = unused
        with pytest.raises(ValueError, match=f'`{name}` is not used when `run_type` is "pivotal"'):
            ch.bootstrap_custom(
                _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
                fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
                replicates=20, seed=12345, **unused,
            )
    # C# refuses anything but a percentile interval after a pivotal run; the refusal is made before
    # the first replicate here rather than after all of them, exactly as the BCa one is.
    calls = []

    def counting_resample(data, parameters, rng):
        calls.append(1)
        return _boot_resample(data, parameters, rng)

    with pytest.raises(ValueError, match="percentile"):
        ch.bootstrap_custom(
            _BOOT_DATA, counting_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=100, seed=12345, ci_method="BiasCorrected",
        )
    assert calls == []
    # One link per parameter, checked before the run rather than inside it.
    with pytest.raises(ValueError, match="one link per parameter"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=20, seed=12345, pivotal_links=["Log"],
        )
    with pytest.raises(ValueError, match="unknown link type"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=20, seed=12345, pivotal_links=["Nope", None],
        )
    # A covariance-aware fit returning the wrong shape is named rather than left to fail every
    # replicate in silence.
    with pytest.raises(ValueError, match="covariance"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=lambda data: {"parameters": [1.0, 2.0], "covariance": [[1.0]]},
            run_type="pivotal", replicates=20, seed=12345,
        )
    # And the one ambiguous return: two bare numbers are a fitted vector written without its
    # covariance as often as they are a one-parameter fit, so they are refused rather than guessed
    # at -- the same rule the moment condition function follows.
    with pytest.raises(RuntimeError, match="'parameters'"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=lambda data: [1.0, 2.0],
            run_type="pivotal", replicates=20, seed=12345,
        )
    # Both pivotal-only scalar options are refused by name when non-finite, matching R
    # (corehydror/R/callback.R): a NaN jitter scale would otherwise pass through `float(...)`
    # unchecked and silently empty the retained ensemble under the drop policy, and R refuses an
    # infinite z-limit even though it is technically "positive".
    with pytest.raises(ValueError, match="`pivotal_jitter_scale` must be a single finite number"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=20, seed=12345, pivotal_jitter_scale=float("nan"),
        )
    with pytest.raises(ValueError, match="`pivotal_z_limit` must be a single positive number"):
        ch.bootstrap_custom(
            _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
            fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
            replicates=20, seed=12345, pivotal_z_limit=float("inf"),
        )


def test_an_explicit_original_covariance_replaces_the_one_the_fit_reports():
    # Supplying the parent covariance is the C# second constructor's own shape; a much wider one
    # reinflates every draw further, so the pivotal interval has to widen with it.
    narrow = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
        fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
        replicates=100, seed=12345,
    )
    wide = ch.bootstrap_custom(
        _BOOT_DATA, _boot_resample, statistic=_boot_statistic,
        fit_with_covariance=_boot_fit_with_covariance, run_type="pivotal",
        original_covariance=[[1.0, 0.0], [0.0, 1.0]], replicates=100, seed=12345,
    )
    assert (wide["upper"][0] - wide["lower"][0]) > (narrow["upper"][0] - narrow["lower"][0])
    # The raw block is the same either way: it is the raw fits, which the parent covariance does
    # not touch.
    assert wide["raw_lower"][0] == pytest.approx(narrow["raw_lower"][0], rel=1e-15)


def test_bootstrap_custom_refuses_arguments_that_are_not_what_they_claim():
    with pytest.raises(ValueError, match="`data` must be a non-empty numeric vector"):
        ch.bootstrap_custom([], _boot_resample, _boot_fit, _boot_statistic)
    with pytest.raises(TypeError, match=r"`resample` must be a function taking \(data, parameters, rng\)"):
        ch.bootstrap_custom(_BOOT_DATA, "nope", _boot_fit, _boot_statistic)
    with pytest.raises(TypeError, match=r"`fit` must be a function taking \(data\)"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, "nope", _boot_statistic)
    with pytest.raises(TypeError, match=r"`statistic` must be a function taking \(parameters\)"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, "nope")
    with pytest.raises(TypeError, match=r"`jackknife` must be a function taking \(data, index\)"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            jackknife="nope")
    with pytest.raises(ValueError, match="`replicates` must be a single positive whole number"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, replicates=0)
    with pytest.raises(ValueError, match="`alpha` must be a single number between 0 and 1"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic, alpha=1.0)
    with pytest.raises(ValueError, match="unknown ci_method"):
        ch.bootstrap_custom(_BOOT_DATA, _boot_resample, _boot_fit, _boot_statistic,
                            ci_method="Nope")


def test_a_handle_leaked_out_of_a_resample_callback_is_dead_afterwards():
    # The same lifetime guarantee the Gibbs proposal's handle carries, at the second site that
    # hands one out: the borrow is invalidated when the callback returns, so a stored handle raises
    # rather than reading freed memory.
    leaked = []

    def leaking_resample(data, parameters, rng):
        leaked.append(rng)
        return _boot_resample(data, parameters, rng)

    ch.bootstrap_custom(_BOOT_DATA, leaking_resample, _boot_fit, _boot_statistic,
                        replicates=5, seed=12345)
    with pytest.raises(RuntimeError, match="no longer valid"):
        leaked[0].uniform(1)


# --- fit_gmm_moments -------------------------------------------------------------------------
#
# The model throughout is the just-identified two-parameter method-of-moments fit of a Normal:
# theta = (mu, sigma2) and
#
#   g(theta) = [mean(x - mu), mean((x - mu)^2 - sigma2)]
#
# whose unique root -- and so the GMM optimum, since q = p makes g(theta-hat) = 0 attainable -- is
# the sample mean and the POPULATION variance. So these tests check arithmetic anyone can do by
# hand rather than a regression against whatever the optimizer returned. The C#-pinned oracle for
# this same model lives in fixtures/callback/gmm.json. Every sum is an explicit loop, never sum():
# R's sum() and mean() accumulate in extended precision where the shared core, Python and C#
# accumulate in double, and one differing bit moves a fitted parameter.
_GMM_DATA = (4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7)


def _gmm_moments(p):
    n = float(len(_GMM_DATA))
    g0 = g1 = s00 = s01 = s11 = 0.0
    for x in _GMM_DATA:
        a = x - p[0]
        b = a * a - p[1]
        g0 += a
        g1 += b
        s00 += a * a
        s01 += a * b
        s11 += b * b
    return ([g0 / n, g1 / n], [[s00 / n, s01 / n], [s01 / n, s11 / n]])


def _gmm_jacobian(p):
    acc = 0.0
    for x in _GMM_DATA:
        acc += x - p[0]
    return [[-1.0, 0.0], [-2.0 * acc / len(_GMM_DATA), -1.0]]


def _gmm_fit(**kwargs):
    return ch.fit_gmm_moments(
        _gmm_moments, initial=[5.0, 0.5], lower=[0.0, 0.001], upper=[10.0, 10.0],
        sample_size=len(_GMM_DATA), **kwargs
    )


def _gmm_closed_form():
    n = float(len(_GMM_DATA))
    acc = 0.0
    for x in _GMM_DATA:
        acc += x
    mu = acc / n
    acc2 = 0.0
    for x in _GMM_DATA:
        acc2 += (x - mu) * (x - mu)
    return (mu, acc2 / n)


def test_fit_gmm_moments_recovers_the_closed_form_solution():
    f = _gmm_fit()
    mu, sigma2 = _gmm_closed_form()
    assert f.method == "GMM"
    assert f.parameter_names == ["p1", "p2"]
    assert f.parameters["p1"] == pytest.approx(mu, rel=1e-9)
    assert f.parameters["p2"] == pytest.approx(sigma2, rel=1e-9)
    assert f.nobs == len(_GMM_DATA)
    assert f.converged
    # The accessors behave exactly as they do for a fit_gmm() fit.
    assert f.covariance.shape == (2, 2)
    assert all(se > 0 for se in f.standard_errors.values())
    assert f.standard_errors["p1"] == pytest.approx(math.sqrt(f.covariance[0][0]), rel=1e-12)
    assert f.log_likelihood is None and f.aic is None and f.bic is None
    assert "j-statistic" in f.summary()
    with pytest.raises(ValueError, match="no interval surface"):
        f.confint()


def test_a_just_identified_fit_reports_none_for_the_j_statistic_p_value():
    # Zero degrees of freedom: q == p leaves no over-identifying restriction to test the
    # specification with, so the ported post_process() writes NaN and this package reports None.
    # That is correct rather than a defect -- see docs/upstream-csharp-issues.md.
    assert _gmm_fit().j_stat_pval is None


def test_the_j_statistic_never_fails_a_just_identified_fit():
    # J itself is NOT asserted, deliberately. On a just-identified fit the residual covariance it
    # is scaled by is theoretically zero, so g' V^-1 g is whatever inverting a numerically singular
    # matrix gives: measured across these four optimizers, all agreeing on the parameters to 1e-9,
    # -1.3e-09, 8.6e+19, -7.7e-15 and 0.126 -- and under NelderMead it throws outright from Python,
    # where the core reports nan rather than failing an otherwise exact fit. THAT is what this pins.
    mu, _ = _gmm_closed_form()
    for optimizer in ("BFGS", "NelderMead", "Powell", "MultilevelSingleLinkage"):
        f = _gmm_fit(optimizer=optimizer)
        assert f.parameters["p1"] == pytest.approx(mu, rel=1e-5)
        assert f.j_stat_pval is None


def _gmm_moments3(p):
    # The OVER-IDENTIFIED companion of _gmm_moments: the same Normal model and the same eight
    # observations with mean((x - mu)^3) added as a third condition, zero for a Normal and so
    # leaving the model itself unchanged. q = 3 > p = 2. Three things are reachable only from here
    # -- a non-zero degrees of freedom, the chi-squared p-value branch, and the refusal of OneStep.
    n = float(len(_GMM_DATA))
    g0 = g1 = g2 = 0.0
    s00 = s01 = s02 = s11 = s12 = s22 = 0.0
    for x in _GMM_DATA:
        a = x - p[0]
        b = a * a - p[1]
        c = a * a * a
        g0 += a
        g1 += b
        g2 += c
        s00 += a * a
        s01 += a * b
        s02 += a * c
        s11 += b * b
        s12 += b * c
        s22 += c * c
    return (
        [g0 / n, g1 / n, g2 / n],
        [[s00 / n, s01 / n, s02 / n], [s01 / n, s11 / n, s12 / n], [s02 / n, s12 / n, s22 / n]],
    )


def _gmm_fit3(**kwargs):
    return ch.fit_gmm_moments(
        _gmm_moments3, initial=[5.0, 0.5], lower=[0.0, 0.001], upper=[10.0, 10.0],
        sample_size=len(_GMM_DATA), **kwargs
    )


def test_an_over_identified_fit_reports_a_real_p_value_from_the_chi_squared_branch():
    f = _gmm_fit3()
    assert f.number_of_moment_conditions == 3
    assert f.degree_of_freedom == 1
    # THE property this case exists for. Everywhere else on this surface q == p, the degrees of
    # freedom are zero and the ported post_process() writes a structural NaN; here it takes its
    # chi-squared branch instead and the p-value is a real probability.
    assert f.j_stat_pval is not None
    assert 0.0 <= f.j_stat_pval <= 1.0
    # J ITSELF is still not asserted, and over-identifying is often assumed to fix that and does
    # not: V has rank exactly q - p for any q and p, so it is singular here too -- the rank only
    # moves from 0 to 1 -- and inverting it amplifies the optimizer's convergence tolerance. On
    # this fit the real C# library returns 214.59 where the shared core returns -129.46, from
    # parameters that agree to 2e-11. So the branch being TAKEN is what is pinned, not what it
    # produced. The C#-pinned oracle for everything that does reproduce is fixtures/callback/gmm.json.
    mu, _ = _gmm_closed_form()
    assert f.parameters["p1"] != mu
    assert all(se > 0 for se in f.standard_errors.values())
    assert f.covariance.shape == (2, 2)  # p x p, not q x q


def test_one_step_is_accepted_for_an_over_identified_problem():
    # BestFit v2.0.1 allows OneStep on over-identified problems, leaving Hansen's J and its p-value
    # as NaN because the identity weighting matrix is not efficient.
    f1 = _gmm_fit3(strategy="OneStep")
    assert f1.degree_of_freedom == 1
    assert f1.gmm_iterations == 1
    assert math.isnan(f1.j_stat)
    assert f1.j_stat_pval is None
    for strategy in ("TwoStep", "Iterative"):
        f = _gmm_fit3(strategy=strategy)
        assert f.degree_of_freedom == 1
        assert math.isfinite(f.j_stat) and f.j_stat >= 0.0


def test_the_j_statistic_is_summarized_only_where_it_means_something():
    # At zero degrees of freedom the number is whatever inverting a singular matrix gave, so
    # summary() names the reason instead of showing it. The attribute itself stays on the fit, and
    # corehydror's print.corehydro_fit does exactly the same.
    just = _gmm_fit()
    assert "j-statistic: not interpretable at 0 degrees of freedom" in just.summary()
    assert just.j_stat is not None
    assert "j-stat=" not in repr(just)

    over = _gmm_fit3()
    assert f"j-statistic: {over.j_stat:g}" in over.summary()
    assert "p-value" in over.summary()
    assert "j-stat=" in repr(over)

    # Non-zero degrees of freedom is not on its own enough: the residual covariance can be singular
    # enough that inverting it raises, in which case the ported post_process() reports NaN. "nan" on
    # that line says less than saying so, so the display is gated on isfinite() as well as on the
    # degrees of freedom. corehydror's print.corehydro_fit is gated the same way.
    over.j_stat = float("nan")
    assert "j-statistic: could not be computed for this fit" in over.summary()
    assert "nan" not in over.summary()
    assert "j-stat=" not in repr(over)


def test_a_gmm_moments_fit_carries_the_same_gmm_bookkeeping_r_does():
    # corehydror's fit_gmm_moments() puts $degree_of_freedom and $number_of_moment_conditions on
    # its fit; both are real GMM output, and the two languages have to agree on the field set.
    f = _gmm_fit()
    assert f.degree_of_freedom == 0
    assert f.number_of_moment_conditions == 2
    # Both are also the only route to the degrees of freedom, since j_stat_pval collapses the
    # "zero degrees of freedom" and "J could not be computed" cases into the same None.
    assert _gmm_fit3().degree_of_freedom == 1


def test_two_fit_gmm_moments_runs_are_identical():
    # There is no generator anywhere in this fit.
    a, b = _gmm_fit(), _gmm_fit()
    assert a.parameters == b.parameters
    assert (a.covariance == b.covariance).all()


def test_the_analytic_jacobian_and_the_penalty_both_reach_the_estimator():
    mu, sigma2 = _gmm_closed_form()
    analytic = _gmm_fit(jacobian=_gmm_jacobian)
    assert analytic.parameters["p1"] == pytest.approx(mu, rel=1e-9)
    assert analytic.parameters["p2"] == pytest.approx(sigma2, rel=1e-9)
    # NOTE what this does NOT prove. _gmm_moments is quadratic in mu and linear in sigma2, so its
    # Jacobian is linear and the ported central difference computes it exactly; the two fits agree
    # to 5.4e-13 whether the delegate is used or ignored. The test that the delegate's RETURN is
    # used is the cubic one below, whose oracle is fixtures/callback/gmm.json's
    # analytic_jacobian_cubic.
    assert analytic.covariance == pytest.approx(_gmm_fit().covariance, rel=1e-9)
    # A ridge penalty pulling sigma2 towards 1 moves the estimate off the closed form. An ignored
    # penalty delegate would return the unpenalized answer, which is what this compares against.
    penalized = _gmm_fit(penalty=lambda p: 0.5 * (p[1] - 1.0) * (p[1] - 1.0))
    assert _gmm_fit().parameters["p2"] < penalized.parameters["p2"] < 1.0


# The CUBIC-JACOBIAN model, the one that can tell an analytic Jacobian from the ported numerical
# one. theta = (mu, sigma) matched on the first and fourth central moments of a Normal, over the
# same eight observations with the decimal point moved two places: dg2/dsigma = -1200 t^3 is cubic,
# and a central difference is exact only up to a quadratic derivative. The C#-pinned oracle for this
# exact fit is fixtures/callback/gmm.json's analytic_jacobian_cubic.
_GMM_SMALL_DATA = (0.041, 0.052, 0.048, 0.055, 0.049, 0.051, 0.053, 0.047)


def _gmm_moments4(p):
    n = float(len(_GMM_SMALL_DATA))
    t = p[1] * 100.0
    t4 = 3.0 * t * t * t * t
    g0 = g1 = s00 = s01 = s11 = 0.0
    for x in _GMM_SMALL_DATA:
        a = x - p[0]
        u = a * 100.0
        b = u * u * u * u - t4
        g0 += a
        g1 += b
        s00 += a * a
        s01 += a * b
        s11 += b * b
    return ([g0 / n, g1 / n], [[s00 / n, s01 / n], [s01 / n, s11 / n]])


def _gmm_jacobian4(p):
    acc = 0.0
    for x in _GMM_SMALL_DATA:
        u = (x - p[0]) * 100.0
        acc += u * u * u
    t = p[1] * 100.0
    return [[-1.0, 0.0], [-400.0 * acc / 8.0, -1200.0 * t * t * t]]


def test_an_analytic_jacobian_the_numerical_one_cannot_reproduce_changes_the_answer():
    args = (_gmm_moments4, [0.05, 0.005], [0.0, 1e-4], [0.5, 0.5], 8)
    numerical = ch.fit_gmm_moments(*args)
    analytic = ch.fit_gmm_moments(*args, jacobian=_gmm_jacobian4)

    # Both fits land on the closed form: the root is the sample mean and
    # (mean((x - mu)^4) / 3)^(1/4), and both Jacobians point downhill to it. The PARAMETERS are not
    # what discriminates.
    fourth = sum((x - 0.0495) ** 4 for x in _GMM_SMALL_DATA) / 8.0
    assert analytic.parameters["p1"] == pytest.approx(0.0495, rel=1e-8)
    assert analytic.parameters["p2"] == pytest.approx((fourth / 3.0) ** 0.25, rel=1e-8)

    # The SANDWICH is. D enters the bread D'WD, so a Jacobian the central difference cannot
    # reproduce moves the standard errors and the covariance by far more than the 1e-7 the fixture
    # pins them at: measured here, 6.2e-04 on the sigma standard error and 1.2e-03 on its variance.
    se_a, se_n = analytic.standard_errors, numerical.standard_errors
    assert abs(se_a["p2"] - se_n["p2"]) / se_a["p2"] > 1e-4
    va, vn = analytic.covariance[1][1], numerical.covariance[1][1]
    assert abs(va - vn) / va > 1e-3
    # The mu column of the Jacobian is exact either way (dg1/dmu = -1), so its standard error does
    # not move. That is the control: the difference above is the cubic column, not a wandering fit.
    assert se_a["p1"] == pytest.approx(se_n["p1"], rel=1e-9)


def test_every_strategy_fit_gmm_moments_accepts_finds_the_same_optimum():
    # The optimizers are covered by the J-statistic test above, which fits with all four.
    mu, _ = _gmm_closed_form()
    for strategy in ("OneStep", "TwoStep", "Iterative"):
        assert _gmm_fit(strategy=strategy).parameters["p1"] == pytest.approx(mu, rel=1e-8)


def test_a_moment_condition_function_returning_the_wrong_shape_is_refused_naming_g_and_s():
    # The exception TYPE says which layer refused: a check in bindings/callback.cpp (the shape of
    # what the callback handed back) raises RuntimeError, one in callback/gmm.hpp (a length or a
    # shape only the fit knows) raises ValueError, exactly as the bootstrap delegates' checks do.
    shape = r"'g'.*moment vector.*'s'.*weighting matrix"
    with pytest.raises(RuntimeError, match=shape):
        ch.fit_gmm_moments(lambda p: 1.0, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # A sequence, but not of two things.
    with pytest.raises(RuntimeError, match=shape):
        ch.fit_gmm_moments(lambda p: [1.0, 2.0, 3.0], [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # A FLAT PAIR of numbers -- the likeliest mistake when q is 2, since `[g0, g1]` looks like just
    # the moment vector, and the one wrong shape that passes the length-2 check above. It must be
    # refused by the message naming BOTH elements: without the explicit sequence check in
    # bindings/callback.cpp it is reported as "'g' ... must be a sequence of numbers; got 0.0",
    # which points at the wrong thing entirely. R refuses the identical mistake with the shape
    # message (test-callback.R's counterpart of this test), so this is also what keeps the two
    # languages saying the same sentence about the same error.
    with pytest.raises(RuntimeError, match=shape):
        ch.fit_gmm_moments(lambda p: [0.0, 0.0], [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    with pytest.raises(RuntimeError, match=shape):
        ch.fit_gmm_moments(lambda p: list(_gmm_moments(p)[0]),
                           [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # A dict missing one of the two keys.
    with pytest.raises(RuntimeError, match=shape):
        ch.fit_gmm_moments(lambda p: {"g": [0.0, 0.0]}, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # The two the wrong way round: `s` holding the moment vector, `g` holding the matrix.
    with pytest.raises(RuntimeError, match=r"'g' \(the moment vector\) must be a sequence"):
        ch.fit_gmm_moments(lambda p: (_gmm_moments(p)[1], _gmm_moments(p)[0]),
                           [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # A moment vector whose length changes between calls, the only way it can disagree with the q
    # the up-front probe measured.
    calls = []

    def growing(p):
        calls.append(1)
        g, s = _gmm_moments(p)
        return (g + [0.0] if len(calls) > 1 else g), s

    with pytest.raises(ValueError,
                       match=r"'g' \(the moment vector\) must hold one value per moment condition"):
        ch.fit_gmm_moments(growing, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # An `s` that is not square.
    with pytest.raises(ValueError, match=r"'s' \(the weighting matrix\) must be a square matrix"):
        ch.fit_gmm_moments(lambda p: (_gmm_moments(p)[0], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                           [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # An `s` written flat rather than as a sequence of rows -- the mistake the tuple form invites.
    with pytest.raises(RuntimeError, match="sequence of ROWS"):
        ch.fit_gmm_moments(lambda p: (_gmm_moments(p)[0], [1.0, 0.0, 0.0, 1.0]),
                           [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    # A jacobian of the wrong shape: q x p, and the message says which way round.
    with pytest.raises(ValueError, match="jacobian function must return a 2 x 2 matrix"):
        _gmm_fit(jacobian=lambda p: [[0.0, 0.0, 0.0]])


def test_an_error_raised_inside_each_of_the_three_gmm_delegates_reaches_the_caller():
    # One test per delegate: a guard wired for one and missing on another is exactly the shape of
    # bug this invites. The moment conditions are tested twice, because raising on the FIRST call
    # is caught by the up-front probe (before the estimator exists) and raising later is the case
    # the guard has to carry -- by then the ported optimizer's catch-all would otherwise swallow it.
    def boom(p):
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        ch.fit_gmm_moments(boom, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)

    calls = []

    def boom_later(p):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("boom later")
        return _gmm_moments(p)

    with pytest.raises(ValueError, match="boom later"):
        ch.fit_gmm_moments(boom_later, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)

    with pytest.raises(ValueError, match="jacobian boom"):
        _gmm_fit(jacobian=boom_jacobian)
    with pytest.raises(ValueError, match="penalty boom"):
        _gmm_fit(penalty=boom_penalty)


def test_a_one_moment_condition_model_may_write_g_and_s_bare():
    # q == 1: `g` is one number and `s` is a 1 x 1 matrix. R writes both as bare numerics (a
    # length-1 numeric with no `dim` has always been read as the 1 x 1 matrix), so Python accepts
    # them the same way. The dict form names both elements and is never ambiguous.
    x = (4.1, 5.2, 4.8, 5.5, 4.9, 5.1, 5.3, 4.7)

    def one_moment(p):
        g = s = 0.0
        for xi in x:
            a = xi - p[0]
            g += a
            s += a * a
        return {"g": g / 8.0, "s": s / 8.0}

    fit = ch.fit_gmm_moments(one_moment, [5.0], [0.0], [10.0], 8)
    assert fit.number_of_moment_conditions == 1
    assert fit.parameters["p1"] == pytest.approx(4.95, rel=1e-8)

    # The tuple form works too, as long as it is not ambiguous: `([g], s)` names the moment vector
    # by writing it as a sequence.
    assert ch.fit_gmm_moments(
        lambda p: ([one_moment(p)["g"]], one_moment(p)["s"]), [5.0], [0.0], [10.0], 8
    ).parameters["p1"] == pytest.approx(4.95, rel=1e-8)

    # And the one shape that IS ambiguous is refused rather than guessed at: `(number, number)`
    # could be a q == 1 model or the flat `[g0, g1]` a q == 2 model writes by mistake, and reading
    # it as the first would fit a different model in silence.
    with pytest.raises(RuntimeError, match="cannot be told apart from a flat moment vector"):
        ch.fit_gmm_moments(lambda p: (0.0, 1.0), [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)


def test_an_error_raised_in_the_post_processing_re_entry_reports_the_users_message():
    # post_process() recomputes S, the Jacobian and g at the fitted parameters AFTER the fit itself
    # has finished, so it is a THIRD place the moment function is entered -- and its own throw is
    # deliberately swallowed there, so an uncomputable J-statistic does not fail an otherwise exact
    # fit. An error raised for the first time inside that re-entry must still surface with the
    # user's own wording, not the ported "Singular matrix in LU decomposition" the guard's
    # zero-moment sentinel provokes one line later. corehydror's suite pins the same thing.
    #
    # The raise goes on the LAST call a clean run makes, which is inside post_process by
    # construction: nothing but post_process runs after the fit, and it does call the function
    # (measured against the estimator for this fit: 115 calls in estimate(), 14 more in
    # post_process()). Raising one call later never fires, which is what pins the count.
    args = ([5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    counted = []

    def counting(p):
        counted.append(1)
        return _gmm_moments(p)

    ch.fit_gmm_moments(counting, *args)
    total = len(counted)
    assert total > 1

    calls = []

    def boom_at_total(p):
        calls.append(1)
        if len(calls) == total:
            raise ValueError("boom in post-processing")
        return _gmm_moments(p)

    with pytest.raises(ValueError, match="boom in post-processing"):
        ch.fit_gmm_moments(boom_at_total, *args)

    later = []

    def boom_after_total(p):
        later.append(1)
        if len(later) == total + 1:
            raise ValueError("never reached")
        return _gmm_moments(p)

    mu, sigma2 = _gmm_closed_form()
    never = ch.fit_gmm_moments(boom_after_total, *args)
    assert never.parameters["p1"] == pytest.approx(mu, rel=1e-9)
    assert never.parameters["p2"] == pytest.approx(sigma2, rel=1e-9)


def boom_jacobian(p):
    raise ValueError("jacobian boom")


def boom_penalty(p):
    raise ValueError("penalty boom")


def test_nan_is_refused_in_s_and_the_jacobian_and_allowed_in_g_and_the_penalty():
    # The rule, drawn by what each value MEANS to the ported estimator and identical in R: Q() ends
    # with `is_finite(qv) ? qv : double.max`, so a non-finite `g` (or penalty) is the estimator's
    # own way of learning a corner of the box is infeasible; nothing tests `s` or the jacobian, so
    # a nan there would reach the fitted standard errors without a word.
    nan = float("nan")
    with pytest.raises(RuntimeError, match=r"'s' \(the weighting matrix\) returned nan"):
        ch.fit_gmm_moments(lambda p: (_gmm_moments(p)[0], [[nan, nan], [nan, nan]]),
                           [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    with pytest.raises(RuntimeError, match="jacobian function returned nan"):
        _gmm_fit(jacobian=lambda p: [[nan, nan], [nan, nan]])

    # `g` may go non-finite at a trial point and the fit still completes: nan only at parameters
    # far from the optimum, which the optimizer then steps away from.
    def nan_far_away(p):
        g, s = _gmm_moments(p)
        return ([nan, nan] if p[1] > 5.0 else g), s

    mu, sigma2 = _gmm_closed_form()
    f = ch.fit_gmm_moments(nan_far_away, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    assert f.parameters["p1"] == pytest.approx(mu, rel=1e-9)
    assert f.parameters["p2"] == pytest.approx(sigma2, rel=1e-9)
    # And a penalty may too.
    assert _gmm_fit(penalty=lambda p: nan if p[1] > 5.0 else 0.0).converged


def test_fit_gmm_moments_refuses_arguments_that_are_not_what_they_claim():
    with pytest.raises(TypeError, match="`moment_conditions` must be a function"):
        ch.fit_gmm_moments("nope", [5.0, 0.5], [0.0, 0.001], [10.0, 10.0], 8)
    with pytest.raises(ValueError, match="needs `lower` and `upper` bounds"):
        ch.fit_gmm_moments(_gmm_moments, [5.0, 0.5], sample_size=8)
    with pytest.raises(ValueError, match="must be the same length; they are 2, 1 and 2"):
        ch.fit_gmm_moments(_gmm_moments, [5.0, 0.5], [0.0], [10.0, 10.0], 8)
    with pytest.raises(ValueError, match="`sample_size` must be a single positive whole number"):
        ch.fit_gmm_moments(_gmm_moments, [5.0, 0.5], [0.0, 0.001], [10.0, 10.0])
    with pytest.raises(ValueError, match="unknown optimizer 'Nope'"):
        _gmm_fit(optimizer="Nope")
    with pytest.raises(ValueError, match="unknown GMM estimation strategy 'Nope'"):
        _gmm_fit(strategy="Nope")
    with pytest.raises(TypeError, match="`jacobian` must be a function"):
        _gmm_fit(jacobian="nope")
    with pytest.raises(TypeError, match="`penalty` must be a function"):
        _gmm_fit(penalty="nope")


def test_the_model_only_verbs_refuse_a_fit_gmm_moments_fit_by_name():
    f = _gmm_fit()
    # All of these need the model a fit_gmm() fit carries; this one has only the user's moment
    # conditions.
    with pytest.raises(ValueError, match="no distribution to take a quantile of"):
        ch.quantile_variance(f, 0.01)
    with pytest.raises(ValueError, match="needs a fit built from a model"):
        ch.fit_diagnostics(f)
    with pytest.raises(ValueError, match="needs a fit built from a model"):
        f.to_json()
    with pytest.raises(ValueError, match="needs a fit built from a model"):
        f.to_model()
    assert f.model is None
