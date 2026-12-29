// Standalone tests for Numerics v2.3.0 (f97fb00) updates across:
//   - Root Finding (Brent SciPy brentq, Bisection, NewtonRaphson)
//   - Differentiation (RiddersMethod default step + halving fallback, IsStopRequest)
//   - Fourier (FFT odd-length guard, BluesteinFFT, Convolve, Autocorrelation 2n zero-pad)
//   - ODE Solvers (RungeKutta Fehlberg & CashKarp fixes)
//   - Integration (AdaptiveGaussKronrod QAGS + LocalBisection, 2D GK, Lobatto, AdaptiveSimpsons 1D/2D,
//                  Miser, MonteCarloIntegration, SimpsonsRule, TrapezoidalRule, Vegas)
//   - Functions extensions (LinkFunctionExtensions, UnivariateFunctionExtensions)
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/functions/linear_function.hpp"
#include "corehydro/numerics/functions/link_function_extensions.hpp"
#include "corehydro/numerics/functions/log_link.hpp"
#include "corehydro/numerics/functions/logit_link.hpp"
#include "corehydro/numerics/functions/power_function.hpp"
#include "corehydro/numerics/functions/univariate_function_extensions.hpp"
#include "corehydro/numerics/functions/yeo_johnson_link.hpp"
#include "corehydro/numerics/math/differentiation/numerical_derivative.hpp"
#include "corehydro/numerics/math/fourier/fourier.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod_2d.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_lobatto.hpp"
#include "corehydro/numerics/math/integration/adaptive_simpsons_rule.hpp"
#include "corehydro/numerics/math/integration/adaptive_simpsons_rule_2d.hpp"
#include "corehydro/numerics/math/integration/miser.hpp"
#include "corehydro/numerics/math/integration/monte_carlo_integration.hpp"
#include "corehydro/numerics/math/integration/simpsons_rule.hpp"
#include "corehydro/numerics/math/integration/trapezoidal_rule.hpp"
#include "corehydro/numerics/math/integration/vegas.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/ode/runge_kutta.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/math/rootfinding/bisection.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/rootfinding/newton_raphson.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/tools.hpp"

using namespace corehydro::numerics;
namespace rf = corehydro::numerics::math::rootfinding;
namespace diff = corehydro::numerics::math::differentiation;
namespace fourier = corehydro::numerics::math::fourier;
namespace ode = corehydro::numerics::math::ode;
namespace integ = corehydro::numerics::math::integration;
namespace linalg = corehydro::numerics::math::linalg;
namespace opt = corehydro::numerics::math::optimization;
namespace funcs = corehydro::numerics::functions;

namespace {

std::uint64_t double_to_bits(double x) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

// ---- Root Finding -------------------------------------------------------------------------

void test_brent_v230() {
    auto f = [](double x) { return x * x - 2.0; };
    double r1 = rf::solve(f, 0.0, 4.0);
    double r2 = rf::solve(f, 0.0, 4.0, 1E-8, rf::kMinimumRelativeTolerance, 1000, true);
    CHECK_EQ(double_to_bits(r1), double_to_bits(r2));
    CHECK_NEAR(r1, std::sqrt(2.0), 1E-8);

    // Tight absolute + relative tolerances.
    double r_tight = rf::solve(f, 0.0, 4.0, 0.0, 1E-15, 1000, true);
    CHECK_NEAR(r_tight, std::sqrt(2.0), 1E-14);

    // Exact endpoint zero returned immediately.
    CHECK_EQ(rf::solve([](double x) { return x - 1.0; }, 1.0, 5.0), 1.0);
    CHECK_EQ(rf::solve([](double x) { return x - 5.0; }, 1.0, 5.0), 5.0);

    // Invalid tolerance guards.
    CHECK_THROWS(rf::solve(f, 0.0, 4.0, -1.0, rf::kMinimumRelativeTolerance));
    CHECK_THROWS(rf::solve(f, 0.0, 4.0, std::numeric_limits<double>::quiet_NaN(),
                           rf::kMinimumRelativeTolerance));
    CHECK_THROWS(rf::solve(f, 0.0, 4.0, 1E-8, rf::kMinimumRelativeTolerance * 0.5));
    CHECK_THROWS(rf::solve(f, 0.0, 4.0, 1E-8, std::numeric_limits<double>::quiet_NaN()));

    // Non-convergence with report_failure=false returns last xcur.
    double approx = rf::solve(f, 0.0, 4.0, 1E-15, rf::kMinimumRelativeTolerance, 1, false);
    CHECK_TRUE(is_finite(approx));
    CHECK_THROWS(rf::solve(f, 0.0, 4.0, 1E-15, rf::kMinimumRelativeTolerance, 1, true));

    // Bracket checks final step as well.
    double lo = 0.0, hi = 1.0, f1 = 0.0, f2 = 0.0;
    auto shifted = [](double x) { return x - 2.0; };
    CHECK_TRUE(rf::bracket(shifted, lo, hi, f1, f2, 1));
    CHECK_TRUE(f1 * f2 < 0.0);

    double eq1 = 1.0, eq2 = 1.0;
    bool threw_invalid = false;
    try {
        rf::bracket(shifted, eq1, eq2, f1, f2);
    } catch (const std::invalid_argument&) {
        threw_invalid = true;
    }
    CHECK_TRUE(threw_invalid);
}

void test_bisection_v230() {
    // first_guess does not affect search (reset to xl/xh).
    auto f = [](double x) { return x * x - 2.0; };
    double r_a = rf::bisection_solve(f, 0.1, 0.0, 4.0, 1E-10);
    double r_b = rf::bisection_solve(f, 3.9, 0.0, 4.0, 1E-10);
    CHECK_EQ(double_to_bits(r_a), double_to_bits(r_b));
    CHECK_NEAR(r_a, std::sqrt(2.0), 1E-9);

    // Single-bound NaN tolerated (lower bound undefined).
    auto edge_nan = [](double x) {
        return x <= 0.0 ? std::numeric_limits<double>::quiet_NaN() : std::log(x);
    };
    double r_log = rf::bisection_solve(edge_nan, 1.5, 0.0, 3.0, 1E-9);
    CHECK_NEAR(r_log, 1.0, 1E-8);

    // Both-bound NaN throws.
    auto all_nan = [](double) { return std::numeric_limits<double>::quiet_NaN(); };
    CHECK_THROWS(rf::bisection_solve(all_nan, 0.5, 0.0, 1.0));

    // Midpoint NaN throws when report_failure=true, returns NaN when false.
    auto mid_nan = [](double x) {
        if (x == 0.0) return -1.0;
        if (x == 1.0) return 1.0;
        return std::numeric_limits<double>::quiet_NaN();
    };
    CHECK_THROWS(rf::bisection_solve(mid_nan, 0.5, 0.0, 1.0, 1E-8, 100, true));
    CHECK_TRUE(std::isnan(rf::bisection_solve(mid_nan, 0.5, 0.0, 1.0, 1E-8, 100, false)));
}

void test_newton_raphson_v230() {
    // RobustSolve single-bound NaN tolerated.
    auto f = [](double x) {
        return x <= 0.0 ? std::numeric_limits<double>::quiet_NaN() : std::log(x);
    };
    auto df = [](double x) { return 1.0 / x; };
    double r = rf::newton_raphson_robust_solve(f, df, 1.5, 0.0, 3.0, 1E-10);
    CHECK_NEAR(r, 1.0, 1E-9);

    // RobustSolve both-bound NaN throws.
    auto all_nan = [](double) { return std::numeric_limits<double>::quiet_NaN(); };
    CHECK_THROWS(rf::newton_raphson_robust_solve(all_nan, df, 0.5, 0.0, 1.0));

    // RobustSolve interior NaN throws / returns NaN.
    auto bad_int = [](double x) {
        if (x == 0.0) return -1.0;
        if (x == 2.0) return 1.0;
        return x == 1.0 ? 0.5 : std::numeric_limits<double>::quiet_NaN();
    };
    CHECK_THROWS(rf::newton_raphson_robust_solve(bad_int, [](double) { return 1.0; }, 1.0, 0.0,
                                                 2.0, 1E-8, 100, true));
    CHECK_TRUE(std::isnan(rf::newton_raphson_robust_solve(bad_int, [](double) { return 1.0; }, 1.0,
                                                          0.0, 2.0, 1E-8, 100, false)));

    // Multivariate Solve with tiny-scaled non-singular Jacobian (row-scaled singularity test).
    const double s = 1E-12;
    auto F = [s](const linalg::Vector& v) {
        return linalg::Vector(
            std::vector<double>{s * (3.0 * v[0] + v[1] - 9.0), s * (v[0] + 2.0 * v[1] - 8.0)});
    };
    auto J = [s](const linalg::Vector&) {
        return linalg::Matrix(2, 2, std::vector<double>{3.0 * s, 1.0 * s, 1.0 * s, 2.0 * s});
    };
    linalg::Vector sol =
        rf::newton_raphson_solve_system(F, J, linalg::Vector(std::vector<double>{0.0, 0.0}), 1E-10);
    CHECK_NEAR(sol[0], 2.0, 1E-9);
    CHECK_NEAR(sol[1], 3.0, 1E-9);
}

// ---- Differentiation ----------------------------------------------------------------------

void test_differentiation_v230() {
    // RiddersMethod on exp(x) at 0.7: default large initial step matches Test_Differentiation.cs:494.
    double err = 0.0;
    double d_exp = diff::ridders_method([](double x) { return std::exp(x); }, 0.7, err);
    CHECK_NEAR(d_exp, std::exp(0.7), 2E-14 * std::exp(0.7));
    CHECK_TRUE(err < 1E-13);

    // RiddersMethod on log(x) at 0.05: default step 0.105 leaves domain (0.05 - 0.105 < 0),
    // triggers halving fallback and recovers derivative 1 / 0.05 = 20.
    double err_log = 0.0;
    double d_log = diff::ridders_method([](double x) { return std::log(x); }, 0.05, err_log);
    CHECK_NEAR(d_log, 20.0, 1E-11);
    CHECK_TRUE(is_finite(err_log));

    // IsStopRequest: OperationCanceledException and Optimizer budget stops propagate out of
    // gradient and hessian rather than retrying.
    int calls = 0;
    auto canceling = [&](const std::vector<double>& x) -> double {
        ++calls;
        if (calls == 1) return x[0] * x[0];
        throw diff::OperationCanceledException("stop");
    };
    CHECK_THROWS(diff::gradient(canceling, {1.0}));
    CHECK_EQ(calls, 2);

    calls = 0;
    auto budget_stop = [&](const std::vector<double>& x) -> double {
        ++calls;
        if (calls == 1) return x[0] * x[0];
        throw opt::ArgumentException("The maximum number of function evaluations has been reached.",
                                     opt::ArgumentErrorKind::MaxFunctionEvaluations);
    };
    CHECK_THROWS(diff::hessian(budget_stop, {1.0}));
    CHECK_EQ(calls, 2);

    // Ordinary numeric runtime_error is still retried with halved step.
    int ordinary_calls = 0;
    auto flaky = [&](const std::vector<double>& x) -> double {
        ++ordinary_calls;
        if (std::fabs(x[0] - 1.0) > 1E-5) throw std::runtime_error("out of local domain");
        return x[0] * x[0];
    };
    auto g = diff::gradient(flaky, {1.0});
    CHECK_NEAR(g[0], 2.0, 1E-5);
    CHECK_TRUE(ordinary_calls > 3);
}

// ---- Fourier ------------------------------------------------------------------------------

void test_fourier_v230() {
    // FFT rejects odd length.
    std::vector<double> odd = {1.0, 2.0, 3.0, 4.0, 5.0};
    CHECK_THROWS(fourier::fft(odd));

    // BluesteinFFT on prime length n=7 matches direct DFT, and inverse round-trips.
    const int n = 7;
    std::vector<double> orig = {1.0, -0.5, 2.5, 1.0, -1.0, 0.25, 0.0, 3.0,
                                4.0, -2.0, -0.5, 0.5, 1.5, -1.5};
    std::vector<double> expected(2 * n, 0.0);
    for (int k = 0; k < n; ++k) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < n; ++j) {
            double ang = 2.0 * kPi * j * k / n;
            double c = std::cos(ang), s = std::sin(ang);
            double hr = orig[static_cast<std::size_t>(2 * j)];
            double hi = orig[static_cast<std::size_t>(2 * j + 1)];
            re += hr * c - hi * s;
            im += hr * s + hi * c;
        }
        expected[static_cast<std::size_t>(2 * k)] = re;
        expected[static_cast<std::size_t>(2 * k + 1)] = im;
    }
    std::vector<double> work = orig;
    fourier::bluestein_fft(work, false);
    for (std::size_t i = 0; i < work.size(); ++i) CHECK_NEAR(work[i], expected[i], 1E-12);
    fourier::bluestein_fft(work, true);
    for (std::size_t i = 0; i < work.size(); ++i) CHECK_NEAR(work[i] / n, orig[i], 1E-12);

    // n = 1 trivial pass-through; empty/odd throw.
    std::vector<double> one = {3.5, -1.25};
    fourier::bluestein_fft(one);
    CHECK_EQ(one[0], 3.5);
    CHECK_EQ(one[1], -1.25);
    std::vector<double> empty;
    CHECK_THROWS(fourier::bluestein_fft(empty));
    CHECK_THROWS(fourier::bluestein_fft(odd));

    // Convolve matches direct sum.
    std::vector<double> a = {1.0, 2.0, 3.0, -1.0, 0.5};
    std::vector<double> b = {4.0, -2.0, 1.0};
    std::vector<double> conv = fourier::convolve(a, b);
    CHECK_EQ(conv.size(), a.size() + b.size() - 1);
    for (std::size_t k = 0; k < conv.size(); ++k) {
        double direct = 0.0;
        for (std::size_t j = 0; j < a.size(); ++j) {
            if (k >= j && k - j < b.size()) direct += a[j] * b[k - j];
        }
        CHECK_NEAR(conv[k], direct, 1E-12);
    }
    CHECK_THROWS(fourier::convolve({}, b));

    // Autocorrelation zero-pads to >= 2*n so power-of-2 series has zero wraparound bias.
    std::vector<double> series = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    auto acf = fourier::autocorrelation(series, 5);
    CHECK_TRUE(acf.has_value());
    double mean = 4.5;
    double denom = 0.0;
    for (double v : series) denom += (v - mean) * (v - mean);
    for (int lag = 0; lag <= 5; ++lag) {
        double num = 0.0;
        for (std::size_t t = 0; t + static_cast<std::size_t>(lag) < series.size(); ++t) {
            num += (series[t] - mean) * (series[t + static_cast<std::size_t>(lag)] - mean);
        }
        CHECK_NEAR((*acf)[static_cast<std::size_t>(lag)][1], num / denom, 1E-12);
    }
}

// ---- ODE / RungeKutta ---------------------------------------------------------------------

void test_runge_kutta_v230() {
    auto f = [](double, double y) { return y; };
    double exact = std::exp(1.0);
    double rkf = ode::fehlberg(f, 1.0, 0.0, 1.0, 1E-6, 1E-10);
    double ck = ode::cash_karp(f, 1.0, 0.0, 1.0, 1E-6, 1E-10);
    CHECK_NEAR(rkf, exact, 1E-9);
    CHECK_NEAR(ck, exact, 1E-9);

    // High-order polynomial dy/dt = 4 t^3 -> y(1) = 1. Exact for 4th/5th order in a single step,
    // so error is ~0 (no minTolerance floor!) and only 6 function evaluations are needed.
    int evals_rkf = 0, evals_ck = 0;
    double p_rkf = ode::fehlberg([&](double t, double) { ++evals_rkf; return 4.0 * t * t * t; },
                                 0.0, 0.0, 1.0, 1E-6, 1E-10);
    double p_ck = ode::cash_karp([&](double t, double) { ++evals_ck; return 4.0 * t * t * t; },
                                 0.0, 0.0, 1.0, 1E-6, 1E-10);
    CHECK_NEAR(p_rkf, 1.0, 1E-14);
    CHECK_NEAR(p_ck, 1.0, 1E-14);
    CHECK_EQ(evals_rkf, 6);
    CHECK_EQ(evals_ck, 6);
}

// ---- Integration --------------------------------------------------------------------------

void test_agk_qags_and_local_v230() {
    // Constructor guards for non-finite bounds.
    auto id = [](double x) { return x; };
    CHECK_THROWS(integ::AdaptiveGaussKronrod(id, std::numeric_limits<double>::quiet_NaN(), 1.0));
    CHECK_THROWS(integ::AdaptiveGaussKronrod(id, 0.0, std::numeric_limits<double>::infinity()));
    CHECK_THROWS(integ::AdaptiveGaussKronrod(id, -std::numeric_limits<double>::infinity(), 0.0));

    // Smooth integrand in QAGS: matches scipy.integrate.quad 1.18.1 (DQAGSE) (bit-identical with
    // -ffp-contract=off; exact analytic value (1 + exp(-2) * (3*sin(6) - cos(6))) / 10).
    {
        integ::AdaptiveGaussKronrod qags(
            [](double x) { return std::exp(-x) * std::cos(3.0 * x); }, 0.0, 2.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Success);
        double exact = (1.0 + std::exp(-2.0) * (3.0 * std::sin(6.0) - std::cos(6.0))) / 10.0;
        CHECK_NEAR(qags.result(), exact, 1E-15);
        CHECK_EQ(qags.function_evaluations(), 21);
    }

    // Endpoint singularities: exact QUADPACK evaluation counts and < 1e-12 accuracy.
    struct Case {
        std::function<double(double)> f;
        double exact;
        int evals;
        double tol;
    };
    std::vector<Case> cases = {
        {[](double x) { return 1.0 / std::sqrt(x); }, 2.0, 231, 1E-14},
        {[](double x) { return std::log(x); }, -1.0, 231, 1E-14},
        {[](double x) { return std::pow(x, -0.9); }, 10.0, 231, 1E-12},
        {[](double x) { return std::log(x) / std::sqrt(x); }, -4.0, 315, 1E-12},
    };
    for (const auto& c : cases) {
        integ::AdaptiveGaussKronrod qags(c.f, 0.0, 1.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Success);
        CHECK_NEAR(qags.result(), c.exact, c.tol);
        CHECK_EQ(qags.function_evaluations(), c.evals);
        CHECK_EQ(qags.iterations(), (c.evals / 21 - 1) / 2);
    }

    // Infinite center node 1/sqrt(|x|) on [-1, 1]: exact QUADPACK match.
    {
        integ::AdaptiveGaussKronrod qags([](double x) { return 1.0 / std::sqrt(std::fabs(x)); },
                                         -1.0, 1.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Success);
        CHECK_NEAR(qags.result(), 4.0, 1E-12);
        CHECK_TRUE(qags.standard_error() <= 1E-12);
        CHECK_EQ(qags.function_evaluations(), 483);
    }

    // Divergent 1/x on [0, 1] -> MaximumIterationsReached at depth 100.
    {
        integ::AdaptiveGaussKronrod qags([](double x) { return 1.0 / x; }, 0.0, 1.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::MaximumIterationsReached);
        CHECK_NEAR(qags.result(), 77.027346883945313, 1E-10);
        CHECK_EQ(qags.iterations(), 100);
        CHECK_EQ(qags.function_evaluations(), 4221);
        CHECK_NEAR(qags.standard_error(), 9.35056, 1E-5);
    }

    // QAGS NaN integrand fails fast with Failure.
    {
        integ::AdaptiveGaussKronrod qags(
            [](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.report_failure = false;
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Failure);
        CHECK_TRUE(std::isnan(qags.result()));
        CHECK_EQ(qags.function_evaluations(), 4221);

        qags.report_failure = true;
        CHECK_THROWS(qags.integrate());
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Failure);
    }

    // QAGS stratified bins + recorder weights sum to domain width.
    {
        double w_sum = 0.0;
        double weighted_f = 0.0;
        integ::AdaptiveGaussKronrod qags([](double x) { return x * x; }, 0.0, 2.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.recorder = [&](double, double w, double fx) {
            w_sum += w;
            weighted_f += w * fx;
        };
        std::vector<sampling::StratificationBin> bins = {sampling::StratificationBin(0.0, 1.0),
                                                         sampling::StratificationBin(1.0, 2.0)};
        qags.integrate(bins);
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Success);
        CHECK_NEAR(qags.result(), 8.0 / 3.0, 1E-12);
        CHECK_NEAR(w_sum, 2.0, 1E-12);
        CHECK_NEAR(weighted_f, qags.result(), 1E-12);
    }

    // QAGS validate allows abs_tol = 0 with rel_tol >= 50 * Epmach, rejects smaller.
    {
        integ::AdaptiveGaussKronrod qags([](double x) { return x * x; }, 0.0, 1.0);
        qags.set_method(integ::AdaptiveGaussKronrodMethod::Qags);
        qags.absolute_tolerance = 0.0;
        qags.relative_tolerance = 1E-12;
        qags.integrate();
        CHECK_EQ(qags.status(), integ::IntegrationStatus::Success);
        qags.relative_tolerance = 1E-20;
        CHECK_THROWS(qags.integrate());
    }

    // LocalBisection forced acceptance -> MaximumIterationsReached; NaN fail-fast -> Failure.
    {
        integ::AdaptiveGaussKronrod local([](double x) { return x < 0.3 ? 0.0 : 1.0; }, 0.0, 1.0);
        local.max_depth = 2;
        local.integrate();
        CHECK_EQ(local.status(), integ::IntegrationStatus::MaximumIterationsReached);

        integ::AdaptiveGaussKronrod nan_local(
            [](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0);
        nan_local.max_depth = 3;
        nan_local.report_failure = false;
        nan_local.integrate();
        CHECK_EQ(nan_local.status(), integ::IntegrationStatus::Failure);
    }
}

void test_other_integrators_v230() {
    // AdaptiveGaussKronrod2D non-finite fail-fast.
    {
        integ::AdaptiveGaussKronrod2D gk2(
            [](double, double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0, 0.0,
            1.0);
        gk2.max_depth = 1;
        gk2.report_failure = false;
        gk2.integrate();
        CHECK_EQ(gk2.status(), integ::IntegrationStatus::Failure);
        gk2.report_failure = true;
        CHECK_THROWS(gk2.integrate());
    }

    // AdaptiveGaussLobatto non-finite fail-fast.
    {
        integ::AdaptiveGaussLobatto lob(
            [](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0);
        lob.max_iterations = 5;
        lob.report_failure = false;
        lob.integrate();
        CHECK_EQ(lob.status(), integ::IntegrationStatus::Failure);
        lob.report_failure = true;
        CHECK_THROWS(lob.integrate());
    }

    // AdaptiveSimpsonsRule forced acceptance & NaN fail-fast.
    {
        integ::AdaptiveSimpsonsRule asr([](double x) { return x < 0.3 ? 0.0 : 1.0; }, 0.0, 1.0);
        asr.max_depth = 2;
        asr.integrate();
        CHECK_EQ(asr.status(), integ::IntegrationStatus::MaximumIterationsReached);

        integ::AdaptiveSimpsonsRule nan_asr(
            [](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0);
        nan_asr.max_depth = 2;
        nan_asr.report_failure = false;
        nan_asr.integrate();
        CHECK_EQ(nan_asr.status(), integ::IntegrationStatus::Failure);
    }

    // AdaptiveSimpsonsRule2D forced acceptance.
    {
        integ::AdaptiveSimpsonsRule2D asr2(
            [](double x, double y) { return (x + y < 0.7) ? 0.0 : 1.0; }, 0.0, 1.0, 0.0, 1.0);
        asr2.max_depth = 1;
        asr2.integrate();
        CHECK_EQ(asr2.status(), integ::IntegrationStatus::MaximumIterationsReached);
    }

    // Miser sets Success and resets Sobol on repeat call (1D needs no sobol_path).
    {
        integ::Miser miser([](const std::vector<double>& x) { return x[0] * x[0]; }, 1, {0.0},
                           {1.0});
        miser.max_function_evaluations = 500;
        miser.integrate();
        CHECK_EQ(miser.status(), integ::IntegrationStatus::Success);
        double first = miser.result();
        miser.integrate();
        CHECK_EQ(miser.status(), integ::IntegrationStatus::Success);
        CHECK_EQ(double_to_bits(miser.result()), double_to_bits(first));
    }

    // MonteCarloIntegration: default use_sobol_sequence == false, Sobol deterministic, caps at
    // min(max_iterations, max_function_evaluations), status accurate.
    {
        integ::MonteCarloIntegration mc([](const std::vector<double>& x) { return x[0] * x[0]; }, 1,
                                        {0.0}, {1.0});
        CHECK_TRUE(!mc.use_sobol_sequence);
        mc.use_sobol_sequence = true;
        mc.max_iterations = 500;
        mc.max_function_evaluations = 200;
        mc.relative_tolerance = 1E-12;
        mc.integrate();
        CHECK_EQ(mc.function_evaluations(), 200);
        CHECK_EQ(mc.status(), integ::IntegrationStatus::MaximumFunctionEvaluationsReached);
        double first = mc.result();
        mc.integrate();
        CHECK_EQ(double_to_bits(mc.result()), double_to_bits(first));

        mc.max_function_evaluations = 1000;
        mc.max_iterations = 150;
        mc.integrate();
        CHECK_EQ(mc.function_evaluations(), 150);
        CHECK_EQ(mc.status(), integ::IntegrationStatus::MaximumIterationsReached);

        mc.relative_tolerance = 0.2;
        mc.max_iterations = 5000;
        mc.max_function_evaluations = 5000;
        mc.integrate();
        CHECK_EQ(mc.status(), integ::IntegrationStatus::Success);
    }

    // SimpsonsRule & TrapezoidalRule populate result = best on non-success exits.
    {
        integ::SimpsonsRule simp([](double x) { return std::sin(50.0 * x); }, 0.0, 1.0);
        simp.max_iterations = 2;
        simp.integrate();
        CHECK_EQ(simp.status(), integ::IntegrationStatus::MaximumIterationsReached);
        CHECK_TRUE(is_finite(simp.result()));

        integ::TrapezoidalRule trap([](double x) { return std::sin(50.0 * x); }, 0.0, 1.0);
        trap.max_iterations = 2;
        trap.integrate();
        CHECK_EQ(trap.status(), integ::IntegrationStatus::MaximumIterationsReached);
        CHECK_TRUE(is_finite(trap.result()));

        int count = 0;
        integ::TrapezoidalRule fail_trap(
            [&](double x) {
                if (++count > 3) throw std::runtime_error("boom");
                return x * x;
            },
            0.0, 1.0);
        fail_trap.report_failure = false;
        fail_trap.integrate();
        CHECK_EQ(fail_trap.status(), integ::IntegrationStatus::Failure);
        // Pass 0 (f(0), f(1)) gives 0.5; pass 1 (f(0.5)) gives 0.375; pass 2 throws on 4th call.
        CHECK_NEAR(fail_trap.result(), 0.375, 1E-12);
    }

    // Vegas resets per-call counters on repeat integrate().
    {
        integ::Vegas vegas([](const std::vector<double>& x, double) { return x[0] * x[0]; }, 1,
                           {0.0}, {1.0});
        vegas.independent_evaluations = 2;
        vegas.function_calls = 200;
        vegas.check_convergence = false;
        vegas.integrate();
        int evals1 = vegas.function_evaluations();
        int iters1 = vegas.iterations();
        vegas.initialize = 1;
        vegas.integrate();
        CHECK_EQ(vegas.function_evaluations(), evals1);
        CHECK_EQ(vegas.iterations(), iters1);
        CHECK_EQ(vegas.status(), integ::IntegrationStatus::Success);
    }
}

// ---- Functions Extensions -----------------------------------------------------------------

void test_function_extensions_v230() {
    // LinkFunctionExtensions
    funcs::LogLink log_link;
    std::vector<double> xs = {0.5, 1.0, 2.5, 10.0};
    auto etas = funcs::link(log_link, xs);
    auto back = funcs::inverse_link(log_link, etas);
    auto derivs = funcs::d_link(log_link, xs);
    CHECK_EQ(etas.size(), xs.size());
    for (std::size_t i = 0; i < xs.size(); ++i) {
        CHECK_EQ(double_to_bits(etas[i]), double_to_bits(log_link.link(xs[i])));
        CHECK_EQ(double_to_bits(back[i]), double_to_bits(log_link.inverse_link(etas[i])));
        CHECK_EQ(double_to_bits(derivs[i]), double_to_bits(log_link.d_link(xs[i])));
    }

    funcs::LogitLink logit;
    std::vector<double> ps = {0.1, 0.5, 0.9};
    auto l_etas = funcs::link(logit, ps);
    auto l_back = funcs::inverse_link(logit, l_etas);
    for (std::size_t i = 0; i < ps.size(); ++i) CHECK_NEAR(l_back[i], ps[i], 1E-14);

    // UnivariateFunctionExtensions
    funcs::LinearFunction lin(2.0, 3.0);
    std::vector<double> ux = {-1.0, 0.0, 2.5, 5.0};
    auto uy = funcs::function(lin, ux);
    auto uback = funcs::inverse_function(lin, uy);
    CHECK_EQ(uy.size(), ux.size());
    for (std::size_t i = 0; i < ux.size(); ++i) {
        CHECK_EQ(double_to_bits(uy[i]), double_to_bits(lin.function(ux[i])));
        CHECK_EQ(double_to_bits(uback[i]), double_to_bits(lin.inverse_function(uy[i])));
    }
}

}  // namespace

int main() {
    test_brent_v230();
    test_bisection_v230();
    test_newton_raphson_v230();
    test_differentiation_v230();
    test_fourier_v230();
    test_runge_kutta_v230();
    test_agk_qags_and_local_v230();
    test_other_integrators_v230();
    test_function_extensions_v230();
    return chtest::summary("numerics_v230_calculus_fourier");
}
