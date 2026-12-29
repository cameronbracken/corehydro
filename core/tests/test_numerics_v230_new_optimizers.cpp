// Unit tests for the three NEW Numerics v2.3.0 (f97fb00) Optimizers:
//   LBFGSB (Local/LBFGSB.cs)
//   CMAES  (Global/CMAES.cs)
//   DynamicallyDimensionedSearch (Global/DynamicallyDimensionedSearch.cs)
//
// Curated directly from upstream/Numerics/Test_Numerics/Mathematics/Optimization/ @ f97fb00:
//   Local/Test_LBFGSB.cs
//   Local/Test_LBFGSBRegression.cs
//   Global/Test_CMAES.cs
//   Global/Test_DynamicallyDimensionedSearch.cs
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "corehydro/numerics/math/optimization/cmaes.hpp"
#include "corehydro/numerics/math/optimization/dynamically_dimensioned_search.hpp"
#include "corehydro/numerics/math/optimization/lbfgsb.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/optimization_status.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/tools.hpp"

#include "check.hpp"
#include "optimization_test_functions.hpp"

namespace opt = corehydro::numerics::math::optimization;
using opt::CMAES;
using opt::DynamicallyDimensionedSearch;
using opt::LBFGSB;
using opt::LocalMethod;
using opt::OptimizationStatus;
using opt::Optimizer;

namespace {

std::uint64_t double_bits(double d) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    return bits;
}

std::string hex16(std::uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llX", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string fingerprint_of(const Optimizer& solver) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](double d) {
        hash ^= double_bits(d);
        hash *= 1099511628211ULL;
    };
    for (const auto& p : solver.parameter_set_trace()) {
        mix(p.fitness);
        for (double v : p.values) mix(v);
    }
    std::string values;
    const auto& best = solver.best_parameter_set().values;
    for (std::size_t i = 0; i < best.size(); ++i) {
        if (i > 0) values += ",";
        values += hex16(double_bits(best[i]));
    }
    return "x=" + values + "|f=" + hex16(double_bits(solver.best_parameter_set().fitness)) +
           "|it=" + std::to_string(solver.iterations()) +
           "|fe=" + std::to_string(solver.function_evaluations()) +
           "|st=" + opt::status_name(solver.status()) +
           "|trace=" + std::to_string(solver.parameter_set_trace().size()) + ":" + hex16(hash);
}

double rosenbrock_prod(const std::vector<double>& x) {
    double s = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        double b = 1.0 - x[i];
        s += 100.0 * a * a + b * b;
    }
    return s;
}

std::vector<double> rosenbrock_grad(const std::vector<double>& x) {
    std::vector<double> g(x.size(), 0.0);
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        g[i] += -400.0 * x[i] * a - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * a;
    }
    return g;
}

double six_hump_camel(const std::vector<double>& v) {
    double x = v[0], y = v[1], x2 = x * x, y2 = y * y;
    return (4.0 - 2.1 * x2 + x2 * x2 / 3.0) * x2 + x * y + (-4.0 + 4.0 * y2) * y2;
}

double sphere_shifted(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += (v - 1.0) * (v - 1.0);
    return s;
}

double shifted_rastrigin(const std::vector<double>& x) {
    double f = 10.0 * static_cast<double>(x.size());
    for (double v : x) {
        double z = v - 1.0;
        f += z * z - 10.0 * std::cos(2.0 * corehydro::numerics::kPi * z);
    }
    return f;
}

std::function<double(const std::vector<double>&)> make_ellipsoid(int n, bool rotate,
                                                                 bool about_origin = false) {
    std::vector<std::vector<double>> R(static_cast<std::size_t>(n),
                                       std::vector<double>(static_cast<std::size_t>(n), 0.0));
    for (int i = 0; i < n; ++i)
        R[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
    for (int p = 0; p < n && rotate; ++p) {
        for (int q = p + 1; q < n; ++q) {
            double t = 0.5 + static_cast<double>(p * q);
            double cs = std::cos(t), sn = std::sin(t);
            for (int j = 0; j < n; ++j) {
                double ap = R[static_cast<std::size_t>(p)][static_cast<std::size_t>(j)];
                double aq = R[static_cast<std::size_t>(q)][static_cast<std::size_t>(j)];
                R[static_cast<std::size_t>(p)][static_cast<std::size_t>(j)] = cs * ap - sn * aq;
                R[static_cast<std::size_t>(q)][static_cast<std::size_t>(j)] = sn * ap + cs * aq;
            }
        }
    }
    std::vector<double> c(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        c[static_cast<std::size_t>(i)] = std::pow(10.0, 6.0 * i / (n - 1));
    return [R = std::move(R), c = std::move(c), n, about_origin](const std::vector<double>& x) {
        double f = 0.0;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            double z = 0.0;
            if (about_origin) {
                for (int j = 0; j < n; ++j) z += R[ui][static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
                z -= 1.0;
            } else {
                for (int j = 0; j < n; ++j)
                    z += R[ui][static_cast<std::size_t>(j)] * (x[static_cast<std::size_t>(j)] - 1.0);
            }
            f += c[ui] * z * z;
        }
        return f;
    };
}

double corner_fn(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) {
        double d = v - 1.0;
        s += d * d;
    }
    return s;
}

double griewank(const std::vector<double>& x) {
    double s = 0.0, p = 1.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        s += x[i] * x[i];
        p *= std::cos(x[i] / std::sqrt(static_cast<double>(i + 1)));
    }
    return s / 4000.0 - p + 1.0;
}

double paper_rastrigin(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += v * v - std::cos(2.0 * corehydro::numerics::kPi * v);
    return s;
}

LBFGSB make_scipy_lbfgsb(Optimizer::Objective f, std::vector<double> x0,
                         std::vector<double> lower, std::vector<double> upper,
                         LBFGSB::GradientFunction grad) {
    const int n = static_cast<int>(x0.size());
    LBFGSB solver(std::move(f), n, std::move(x0), std::move(lower), std::move(upper),
                  std::move(grad));
    solver.absolute_tolerance = 1E-5;
    solver.relative_tolerance = 2.220446049250313E-9;
    solver.compute_hessian = false;
    return solver;
}

// ===================== LBFGSB (Test_LBFGSB.cs) =====================

void test_lbfgsb_standard_functions() {
    // FXYZ
    {
        LBFGSB s(test_functions::fxyz, 3, {0.2, 0.5, 0.5}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
        s.minimize();
        CHECK_NEAR(s.best_parameter_set().fitness, 0.0, 1E-4);
        CHECK_NEAR(s.best_parameter_set().values[0], 0.125, 1E-4);
        CHECK_NEAR(s.best_parameter_set().values[1], 0.2, 1E-4);
        CHECK_NEAR(s.best_parameter_set().values[2], 0.35, 1E-4);
    }
    // DeJong 5-D
    {
        LBFGSB s(test_functions::de_jong, 5, {1.0, -1.0, 2.0, -2.0, 1.0},
                 std::vector<double>(5, -5.12), std::vector<double>(5, 5.12));
        s.minimize();
        CHECK_NEAR(s.best_parameter_set().fitness, 0.0, 1E-4);
        for (double v : s.best_parameter_set().values) CHECK_NEAR(v, 0.0, 1E-4);
    }
    // SumOfPowerFunctions 3-D
    {
        LBFGSB s(test_functions::sum_of_power_functions, 3, {0.5, -0.5, 0.5}, {-1.0, -1.0, -1.0},
                 {1.0, 1.0, 1.0});
        s.minimize();
        CHECK_NEAR(s.best_parameter_set().fitness, 0.0, 1E-4);
        for (double v : s.best_parameter_set().values) CHECK_NEAR(v, 0.0, 1E-2);
    }
    // Rosenbrock 2-D
    {
        LBFGSB s(test_functions::rosenbrock, 2, {0.0, 0.0}, {-2.048, -2.048}, {2.048, 2.048});
        s.minimize();
        CHECK_NEAR(s.best_parameter_set().fitness, 0.0, 1E-4);
        CHECK_NEAR(s.best_parameter_set().values[0], 1.0, 1E-3);
        CHECK_NEAR(s.best_parameter_set().values[1], 1.0, 1E-3);
    }
    // Booth, Matyas, McCormick, Beale
    {
        LBFGSB booth(test_functions::booth, 2, {0.0, 0.0}, {-10.0, -10.0}, {10.0, 10.0});
        booth.minimize();
        CHECK_NEAR(booth.best_parameter_set().fitness, 0.0, 1E-4);
        CHECK_NEAR(booth.best_parameter_set().values[0], 1.0, 1E-4);
        CHECK_NEAR(booth.best_parameter_set().values[1], 3.0, 1E-4);

        LBFGSB matyas(test_functions::matyas, 2, {1.0, -1.0}, {-10.0, -10.0}, {10.0, 10.0});
        matyas.minimize();
        CHECK_NEAR(matyas.best_parameter_set().fitness, 0.0, 1E-4);
        CHECK_NEAR(matyas.best_parameter_set().values[0], 0.0, 1E-4);
        CHECK_NEAR(matyas.best_parameter_set().values[1], 0.0, 1E-4);

        LBFGSB mc(test_functions::mccormick, 2, {0.0, 0.0}, {-1.5, -3.0}, {4.0, 4.0});
        mc.minimize();
        CHECK_NEAR(mc.best_parameter_set().fitness, -1.9133, 1E-4);
        CHECK_NEAR(mc.best_parameter_set().values[0], -0.54719, 1E-4);
        CHECK_NEAR(mc.best_parameter_set().values[1], -1.54719, 1E-4);

        LBFGSB beale(test_functions::beale, 2, {0.0, 0.0}, {-4.5, -4.5}, {4.5, 4.5});
        beale.minimize();
        CHECK_NEAR(beale.best_parameter_set().fitness, 0.0, 1E-4);
        CHECK_NEAR(beale.best_parameter_set().values[0], 3.0, 1E-3);
        CHECK_NEAR(beale.best_parameter_set().values[1], 0.5, 1E-3);
    }
}

void test_lbfgsb_fingerprints_and_scipy_oracles() {
    // Test_DefaultRunFingerprint: verify exact determinism, exact it/fe/status match with
    // C# Test_LBFGSB.Test_DefaultRunFingerprint, and agreement with the C# AVX2 oracle
    // coordinates/fitness (CrossProductKernel::dot uses scalar left-to-right summation
    // rather than x86-64 4-lane AVX2 SIMD reduction, causing ~1e-14 / ~2e-11 rounding delta).
    {
        auto from_hex = [](std::uint64_t b) {
            double d = 0.0;
            std::memcpy(&d, &b, sizeof(d));
            return d;
        };
        std::vector<double> lo(4, -5.0), hi(4, 5.0), init = {-1.2, 1.0, -1.2, 1.0};

        LBFGSB analytic(rosenbrock_prod, 4, init, lo, hi, rosenbrock_grad);
        analytic.compute_hessian = false;
        analytic.minimize();
        LBFGSB analytic2(rosenbrock_prod, 4, init, lo, hi, rosenbrock_grad);
        analytic2.compute_hessian = false;
        analytic2.minimize();
        CHECK_EQ(fingerprint_of(analytic), fingerprint_of(analytic2));
        CHECK_EQ(analytic.status(), OptimizationStatus::Success);
        CHECK_EQ(analytic.iterations(), 40);
        CHECK_EQ(analytic.function_evaluations(), 50);
        const std::uint64_t exp_ax[4] = {0x3FEFFFFFB5B8D885ULL, 0x3FEFFFFF744791BDULL,
                                         0x3FEFFFFEFF926A24ULL, 0x3FEFFFFE13E6761AULL};
        for (int i = 0; i < 4; ++i)
            CHECK_NEAR(analytic.best_parameter_set().values[static_cast<std::size_t>(i)],
                       from_hex(exp_ax[i]), 1E-13);
        CHECK_NEAR(analytic.best_parameter_set().fitness, from_hex(0x3D67C28E6B62346FULL), 1E-18);

        LBFGSB numeric(rosenbrock_prod, 4, init, lo, hi);
        numeric.compute_hessian = false;
        numeric.minimize();
        LBFGSB numeric2(rosenbrock_prod, 4, init, lo, hi);
        numeric2.compute_hessian = false;
        numeric2.minimize();
        CHECK_EQ(fingerprint_of(numeric), fingerprint_of(numeric2));
        CHECK_EQ(numeric.status(), OptimizationStatus::Success);
        CHECK_EQ(numeric.iterations(), 38);
        CHECK_EQ(numeric.function_evaluations(), 476);
        const std::uint64_t exp_nx[4] = {0x3FEFFFFD85480D67ULL, 0x3FEFFFFAF9564CFAULL,
                                         0x3FEFFFF60A3724C7ULL, 0x3FEFFFEB86EE215AULL};
        for (int i = 0; i < 4; ++i)
            CHECK_NEAR(numeric.best_parameter_set().values[static_cast<std::size_t>(i)],
                       from_hex(exp_nx[i]), 1E-10);
        CHECK_NEAR(numeric.best_parameter_set().fitness, from_hex(0x3DC44EF165C67BB2ULL), 1E-15);
    }

    // Test_SciPyUnboundedRosenbrock (n = 2, 5, 10)
    const double ninf = -std::numeric_limits<double>::infinity();
    const double pinf = std::numeric_limits<double>::infinity();
    {
        struct Case {
            int n, iters, evals;
            double last;
        };
        for (const auto& c : std::vector<Case>{{2, 36, 44, 0.9999980209057526},
                                               {5, 49, 66, 1.0000034959616948},
                                               {10, 71, 88, 0.999999553338158}}) {
            std::vector<double> x0(static_cast<std::size_t>(c.n));
            for (int i = 0; i < c.n; ++i)
                x0[static_cast<std::size_t>(i)] = (i % 2 == 0) ? -1.2 : 1.0;
            auto solver = make_scipy_lbfgsb(test_functions::rosenbrock, x0,
                                            std::vector<double>(static_cast<std::size_t>(c.n), ninf),
                                            std::vector<double>(static_cast<std::size_t>(c.n), pinf),
                                            rosenbrock_grad);
            solver.minimize();
            CHECK_EQ(solver.status(), OptimizationStatus::Success);
            CHECK_EQ(solver.iterations(), c.iters);
            CHECK_EQ(solver.function_evaluations(), c.evals);
            CHECK_NEAR(solver.best_parameter_set().values[static_cast<std::size_t>(c.n - 1)], c.last,
                       1E-8);
        }
    }

    // Test_SciPyActiveBounds
    {
        std::vector<double> w = {1, 2, 3, 4, 5, 6}, c = {-1, 0.5, 2, 0.3, -0.2, 1.5};
        auto solver = make_scipy_lbfgsb(
            [&](const std::vector<double>& x) {
                double s = 0.0;
                for (std::size_t i = 0; i < 6; ++i) s += w[i] * (x[i] - c[i]) * (x[i] - c[i]);
                return s;
            },
            std::vector<double>(6, 0.5), std::vector<double>(6, 0.0), std::vector<double>(6, 1.0),
            [&](const std::vector<double>& x) {
                std::vector<double> g(6);
                for (std::size_t i = 0; i < 6; ++i) g[i] = 2.0 * w[i] * (x[i] - c[i]);
                return g;
            });
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.iterations(), 3);
        CHECK_EQ(solver.function_evaluations(), 4);
        std::vector<double> expected = {0.0, 0.5, 1.0, 0.3, 0.0, 1.0};
        for (std::size_t i = 0; i < 6; ++i)
            CHECK_NEAR(solver.best_parameter_set().values[i], expected[i], 1E-12);
        CHECK_NEAR(solver.best_parameter_set().fitness, 5.7, 1E-12);
    }

    // Test_SciPyAllBoundSolution
    {
        std::vector<double> a = {3, -2, 1, -4};
        auto solver = make_scipy_lbfgsb(
            [&](const std::vector<double>& x) {
                double s = 0.0;
                for (std::size_t i = 0; i < 4; ++i) s += a[i] * x[i] + 0.05 * x[i] * x[i];
                return s;
            },
            std::vector<double>(4, 0.0), std::vector<double>(4, -1.0), std::vector<double>(4, 1.0),
            [&](const std::vector<double>& x) {
                std::vector<double> g(4);
                for (std::size_t i = 0; i < 4; ++i) g[i] = a[i] + 0.1 * x[i];
                return g;
            });
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.iterations(), 1);
        CHECK_EQ(solver.function_evaluations(), 2);
        std::vector<double> expected = {-1.0, 1.0, -1.0, 1.0};
        for (std::size_t i = 0; i < 4; ++i)
            CHECK_EQ(solver.best_parameter_set().values[i], expected[i]);
    }

    // Test_SciPyOneSidedAndFixedBounds
    {
        struct Case {
            double lo, hi;
            int iters, evals;
            double first, fitness;
        };
        for (const auto& c : std::vector<Case>{
                 {1.2, pinf, 14, 18, -1.091062466466572, 4.613408209925441},
                 {ninf, 0.8, 33, 44, 0.8947558926512551, 0.17942774085030944},
                 {0.5, 0.5, 12, 13, -0.6984564344300603, 3.7064681305022917}}) {
            auto solver = make_scipy_lbfgsb(
                test_functions::rosenbrock, {-1.2, 1.0, -1.2, 1.0}, {ninf, c.lo, ninf, ninf},
                {pinf, c.hi, pinf, pinf}, rosenbrock_grad);
            solver.minimize();
            CHECK_EQ(solver.status(), OptimizationStatus::Success);
            CHECK_EQ(solver.iterations(), c.iters);
            CHECK_EQ(solver.function_evaluations(), c.evals);
            CHECK_NEAR(solver.best_parameter_set().values[0], c.first, 1E-10);
            CHECK_NEAR(solver.best_parameter_set().fitness, c.fitness, 1E-12);
            CHECK_EQ(solver.best_parameter_set().values[1], std::isinf(c.hi) ? c.lo : c.hi);
        }
    }
}

void test_lbfgsb_edge_cases_and_regressions() {
    const double ninf = -std::numeric_limits<double>::infinity();
    const double pinf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Gradient does not probe outside bounds
    {
        int violations = 0;
        LBFGSB s(
            [&](const std::vector<double>& x) {
                if (x[0] < 0.0 || x[0] > 1.0 || x[1] < 0.0 || x[1] > 1.0) ++violations;
                return (x[0] - 2.0) * (x[0] - 2.0) + (x[1] + 2.0) * (x[1] + 2.0);
            },
            2, {0.5, 0.5}, {0.0, 0.0}, {1.0, 1.0});
        s.minimize();
        CHECK_EQ(violations, 0);
        CHECK_NEAR(s.best_parameter_set().values[0], 1.0, 1E-6);
        CHECK_NEAR(s.best_parameter_set().values[1], 0.0, 1E-6);
    }

    // Linear boundary optimum, stationary start, all fixed, start outside box
    {
        LBFGSB lin([](const std::vector<double>& x) { return -x[0]; }, 1, {0.0}, {0.0}, {1.0},
                   [](const std::vector<double>&) { return std::vector<double>{-1.0}; });
        lin.minimize();
        CHECK_EQ(lin.status(), OptimizationStatus::Success);
        CHECK_EQ(lin.best_parameter_set().values[0], 1.0);
        CHECK_EQ(lin.iterations(), 1);
        CHECK_TRUE(lin.hessian().has_value());

        std::vector<double> first_eval;
        LBFGSB proj(
            [&](const std::vector<double>& x) {
                if (first_eval.empty()) first_eval = x;
                return (x[0] - 0.5) * (x[0] - 0.5) + x[1] * x[1];
            },
            2, {5.0, -3.0}, {0.0, -1.0}, {1.0, 1.0},
            [](const std::vector<double>& x) {
                return std::vector<double>{2.0 * (x[0] - 0.5), 2.0 * x[1]};
            });
        proj.compute_hessian = false;
        proj.minimize();
        CHECK_EQ(first_eval[0], 1.0);
        CHECK_EQ(first_eval[1], -1.0);
        CHECK_EQ(proj.status(), OptimizationStatus::Success);
        CHECK_NEAR(proj.best_parameter_set().values[0], 0.5, 1E-8);
        CHECK_NEAR(proj.best_parameter_set().values[1], 0.0, 1E-8);

        int grad_calls = 0;
        LBFGSB stat(
            [](const std::vector<double>& p) { return p[0] * p[0]; }, 1, {0.0}, {-10.0}, {10.0},
            [&](const std::vector<double>& p) {
                ++grad_calls;
                return std::vector<double>{2.0 * p[0]};
            });
        stat.compute_hessian = false;
        stat.minimize();
        CHECK_EQ(stat.status(), OptimizationStatus::Success);
        CHECK_EQ(stat.iterations(), 0);
        CHECK_EQ(stat.function_evaluations(), 1);
        CHECK_EQ(grad_calls, 1);

        LBFGSB fixed(test_functions::rosenbrock, 2, {0.0, 3.0}, {0.5, 0.25}, {0.5, 0.25},
                     rosenbrock_grad);
        fixed.compute_hessian = false;
        fixed.minimize();
        CHECK_EQ(fixed.status(), OptimizationStatus::Success);
        CHECK_EQ(fixed.iterations(), 0);
        CHECK_EQ(fixed.best_parameter_set().values[0], 0.5);
        CHECK_EQ(fixed.best_parameter_set().values[1], 0.25);
    }

    // Non-finite trial objective & gradient step back
    {
        LBFGSB s1(
            [nan](const std::vector<double>& x) {
                return x[0] > 0.0 ? nan : (x[0] + 0.1) * (x[0] + 0.1);
            },
            1, {-1.0}, {ninf}, {pinf},
            [](const std::vector<double>& x) { return std::vector<double>{2.0 * (x[0] + 0.1)}; });
        s1.compute_hessian = false;
        s1.absolute_tolerance = 1E-10;
        s1.minimize();
        CHECK_EQ(s1.status(), OptimizationStatus::Success);
        CHECK_NEAR(s1.best_parameter_set().values[0], -0.1, 1E-8);

        LBFGSB s2(
            [](const std::vector<double>& x) { return (x[0] + 0.1) * (x[0] + 0.1); }, 1, {-1.0},
            {-10.0}, {10.0}, [pinf](const std::vector<double>& x) {
                return std::vector<double>{x[0] > 0.0 ? pinf : 2.0 * (x[0] + 0.1)};
            });
        s2.compute_hessian = false;
        s2.absolute_tolerance = 1E-10;
        s2.report_failure = false;
        s2.minimize();
        CHECK_EQ(s2.status(), OptimizationStatus::Success);
        CHECK_NEAR(s2.best_parameter_set().values[0], -0.1, 1E-8);
    }

    // Rank-deficient curvature, Maximize, LineSearchFailed, EvaluationBudget, IterationBudget
    {
        LBFGSB rd(
            [](const std::vector<double>& x) {
                double r = x[0] + x[1] - 1.0;
                return r * r;
            },
            2, {3.0, -1.0}, {-5.0, -5.0}, {5.0, 5.0},
            [](const std::vector<double>& x) {
                double r = 2.0 * (x[0] + x[1] - 1.0);
                return std::vector<double>{r, r};
            });
        rd.compute_hessian = false;
        rd.minimize();
        CHECK_EQ(rd.status(), OptimizationStatus::Success);
        CHECK_NEAR(rd.best_parameter_set().values[0] + rd.best_parameter_set().values[1], 1.0,
                   1E-6);

        LBFGSB max_s(
            [](const std::vector<double>& x) { return -(x[0] - 2.0) * (x[0] - 2.0); }, 1, {0.0},
            {-10.0}, {1.5},
            [](const std::vector<double>& x) { return std::vector<double>{-2.0 * (x[0] - 2.0)}; });
        max_s.compute_hessian = false;
        max_s.maximize();
        CHECK_EQ(max_s.status(), OptimizationStatus::Success);
        CHECK_EQ(max_s.best_parameter_set().values[0], 1.5);
        CHECK_NEAR(max_s.best_parameter_set().fitness, 0.25, 1E-12);

        LBFGSB lsf([](const std::vector<double>&) { return 1.0; }, 1, {0.0}, {-10.0}, {10.0},
                   [](const std::vector<double>&) { return std::vector<double>{1.0}; });
        lsf.report_failure = false;
        lsf.minimize();
        CHECK_EQ(lsf.status(), OptimizationStatus::LineSearchFailed);
        CHECK_EQ(lsf.best_parameter_set().values[0], 0.0);
        CHECK_TRUE(lsf.hessian().has_value());

        for (bool analytic : {true, false}) {
            LBFGSB eb([](const std::vector<double>& p) { return -p[0]; }, 1, {0.0}, {ninf}, {pinf},
                      analytic ? LBFGSB::GradientFunction([](const std::vector<double>&) {
                                     return std::vector<double>{-1.0};
                                 })
                               : nullptr);
            eb.max_function_evaluations = 10;
            eb.report_failure = false;
            eb.compute_hessian = false;
            eb.minimize();
            CHECK_EQ(eb.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
            CHECK_EQ(eb.function_evaluations(), 10);
        }

        // RoundedObjective_StillChecksWolfeGradient & RoundoffRise_WithoutStationarity
        LBFGSB rnd_obj(
            [](const std::vector<double>& p) { return 1e12 + (p[0] - 1.0) * (p[0] - 1.0); }, 1,
            {1.0001}, {-10.0}, {10.0},
            [](const std::vector<double>& p) { return std::vector<double>{2.0 * (p[0] - 1.0)}; });
        rnd_obj.compute_hessian = false;
        rnd_obj.minimize();
        CHECK_EQ(rnd_obj.status(), OptimizationStatus::Success);
        CHECK_NEAR(rnd_obj.best_parameter_set().values[0], 1.0, 1e-12);
        CHECK_EQ(rnd_obj.iterations(), 1);
        CHECK_EQ(rnd_obj.function_evaluations(), 3);

        LBFGSB rise(
            [](const std::vector<double>& p) {
                return p[0] == 0.0 ? 1.0 : 1.0 + 4.0 * corehydro::numerics::kDoubleMachineEpsilon;
            },
            1, {0.0}, {-10.0}, {10.0},
            [](const std::vector<double>&) { return std::vector<double>{1e-7}; });
        rise.compute_hessian = false;
        rise.report_failure = false;
        rise.minimize();
        CHECK_EQ(rise.status(), OptimizationStatus::Success);
        CHECK_EQ(rise.best_parameter_set().values[0], 0.0);
        CHECK_EQ(rise.iterations(), 1);
        CHECK_EQ(rise.function_evaluations(), 10);

        // Invalid arguments & GPR-style invocation contract
        auto f = [](const std::vector<double>& x) { return x[0] * x[0]; };
        CHECK_THROWS(LBFGSB(f, 2, {0.0}, {0.0}, {1.0}));
        CHECK_THROWS(LBFGSB(f, 1, {0.0}, {1.0}, {0.0}));
        CHECK_THROWS(LBFGSB(f, 1, {0.0}, {nan}, {1.0}));
        CHECK_THROWS(LBFGSB(f, 1, {nan}, {0.0}, {1.0}));
        LBFGSB bad_m(f, 1, {0.0}, {-1.0}, {1.0});
        bad_m.memory_size = 0;
        CHECK_THROWS(bad_m.minimize());
        LBFGSB bad_ls(f, 1, {0.0}, {-1.0}, {1.0});
        bad_ls.max_line_search_steps = 0;
        CHECK_THROWS(bad_ls.minimize());
    }
}

// ===================== CMAES (Test_CMAES.cs) =====================

void test_cmaes() {
    // Test_DefaultParameters
    {
        CHECK_EQ(CMAES(sphere_shifted, 1, {0.0}, {1.0}).population_size, 4);
        CHECK_EQ(CMAES(sphere_shifted, 10, std::vector<double>(10, 0.0),
                       std::vector<double>(10, 1.0))
                     .population_size,
                 10);
        CHECK_EQ(CMAES(sphere_shifted, 20, std::vector<double>(20, 0.0),
                       std::vector<double>(20, 1.0))
                     .population_size,
                 12);
        CMAES s(sphere_shifted, 3, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
        CHECK_EQ(s.restarts, 9);
        CHECK_EQ(s.initial_step_size, 0.3);
        CHECK_EQ(s.prng_seed, 12345);
    }

    // Test_BoundTransform (pycma 4.5.0 exact oracle values)
    {
        for (double y = -10.0; y <= 10.0; y += 0.013) {
            double t = CMAES::transform(y);
            CHECK_TRUE(t >= 0.0 && t <= 1.0);
            CHECK_NEAR(t, CMAES::transform(y + 2.2), 1E-12);
        }
        CHECK_EQ(CMAES::transform(0.3), 0.3);
        CHECK_NEAR(CMAES::transform(-0.05), 0.0, 1E-15);
        CHECK_NEAR(CMAES::transform(1.05), 1.0, 1E-15);
        CHECK_NEAR(CMAES::transform(-0.2), 0.1, 1E-14);
        CHECK_NEAR(CMAES::transform(0.01), 0.018, 1E-14);
        CHECK_NEAR(CMAES::transform(0.99), 0.982, 1E-14);
        CHECK_NEAR(CMAES::transform(1.3), 0.8, 1E-14);
        CHECK_NEAR(CMAES::transform(3.0), 0.8, 1E-12);
        for (double u = 0.0; u <= 1.0; u += 0.01)
            CHECK_NEAR(CMAES::transform(CMAES::inverse_transform(u)), u, 1E-14);
    }

    // Test_Sphere (10-D)
    {
        CMAES solver(sphere_shifted, 10, std::vector<double>(10, -5.0),
                     std::vector<double>(10, 5.0));
        solver.restarts = 0;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_NEAR(solver.best_parameter_set().fitness, 0.0, 1E-8);
        for (double v : solver.best_parameter_set().values) CHECK_NEAR(v, 1.0, 1E-4);
    }

    // Test_RotatedEllipsoid (10-D, condition 1e6)
    {
        CMAES solver(make_ellipsoid(10, true), 10, std::vector<double>(10, -5.0),
                     std::vector<double>(10, 5.0));
        solver.restarts = 0;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_NEAR(solver.best_parameter_set().fitness, 0.0, 1E-8);
        for (double v : solver.best_parameter_set().values) CHECK_NEAR(v, 1.0, 1E-3);
    }

    // Test_Rosenbrock (2, 5, 10-D)
    for (int n : {2, 5, 10}) {
        CMAES solver(test_functions::rosenbrock, n,
                     std::vector<double>(static_cast<std::size_t>(n), -5.0),
                     std::vector<double>(static_cast<std::size_t>(n), 5.0));
        solver.restarts = 2;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_NEAR(solver.best_parameter_set().fitness, 0.0, 1E-8);
        for (double v : solver.best_parameter_set().values) CHECK_NEAR(v, 1.0, 1E-3);
    }

    // Test_RastriginIPOP (5-D)
    {
        CMAES single(shifted_rastrigin, 5, std::vector<double>(5, -5.12),
                     std::vector<double>(5, 5.12));
        single.restarts = 0;
        single.minimize();
        CHECK_TRUE(single.best_parameter_set().fitness > 0.5);

        CMAES solver(shifted_rastrigin, 5, std::vector<double>(5, -5.12),
                     std::vector<double>(5, 5.12));
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_TRUE(solver.restarts_performed() > 0);
        CHECK_EQ(solver.run_terminations().size(),
                 static_cast<std::size_t>(solver.restarts_performed() + 1));
        for (std::size_t r = 0; r < solver.run_terminations().size(); ++r) {
            const std::string& term = solver.run_terminations()[r];
            std::size_t p1 = term.find('|');
            std::size_t p2 = term.find('|', p1 + 1);
            CHECK_EQ(term.substr(p1 + 1, p2 - p1 - 1), std::to_string(8 << r));
        }
        CHECK_NEAR(solver.best_parameter_set().fitness, 0.0, 1E-8);
        for (double v : solver.best_parameter_set().values) CHECK_NEAR(v, 1.0, 1E-4);
    }

    // Test_SixHumpCamel
    {
        CMAES solver(six_hump_camel, 2, {-3.0, -2.0}, {3.0, 2.0});
        solver.restarts = 0;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_NEAR(solver.best_parameter_set().fitness, -1.0316284534898774, 1E-8);
        double x = solver.best_parameter_set().values[0];
        double y = solver.best_parameter_set().values[1];
        CHECK_NEAR(std::fabs(x), 0.08984201368301331, 1E-4);
        CHECK_NEAR(std::fabs(y), 0.7126564032704135, 1E-4);
        CHECK_TRUE(x * y < 0.0);
    }

    // Test_Determinism, Test_BoundsRespected, Test_StartNearBound, Test_InitialValues, Test_Maximize
    {
        auto run_fp = [](int seed) {
            CMAES s(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
            s.prng_seed = seed;
            s.restarts = 1;
            s.compute_hessian = false;
            s.minimize();
            return fingerprint_of(s);
        };
        CHECK_EQ(run_fp(7), run_fp(7));
        CHECK_TRUE(run_fp(7) != run_fp(8));

        std::vector<double> lo = {-5.0, -1.0, 2.0}, hi = {5.0, 1.0, 3.0};
        bool inside = true;
        CMAES bnd(
            [&](const std::vector<double>& x) {
                for (std::size_t i = 0; i < 3; ++i) inside = inside && x[i] >= lo[i] && x[i] <= hi[i];
                return (x[0] - 10.0) * (x[0] - 10.0) + x[1] * x[1] + (x[2] - 2.5) * (x[2] - 2.5);
            },
            3, lo, hi);
        bnd.restarts = 1;
        bnd.compute_hessian = false;
        bnd.minimize();
        CHECK_TRUE(inside);
        CHECK_EQ(bnd.status(), OptimizationStatus::Success);
        CHECK_NEAR(bnd.best_parameter_set().values[0], 5.0, 1E-4);
        CHECK_NEAR(bnd.best_parameter_set().values[1], 0.0, 1E-4);
        CHECK_NEAR(bnd.best_parameter_set().values[2], 2.5, 1E-4);

        for (int seed = 1; seed <= 5; ++seed) {
            CMAES near_bnd(sphere_shifted, 10, std::vector<double>(10, -4.0),
                           std::vector<double>(10, -5.0), std::vector<double>(10, 5.0));
            near_bnd.restarts = 0;
            near_bnd.prng_seed = seed;
            near_bnd.compute_hessian = false;
            near_bnd.record_traces = false;
            near_bnd.minimize();
            CHECK_EQ(near_bnd.status(), OptimizationStatus::Success);
            CHECK_TRUE(near_bnd.best_parameter_set().fitness < 1E-8);
        }

        CMAES init_s(test_functions::rosenbrock, 2, {-1.2, 1.0}, {-5.0, -5.0}, {5.0, 5.0});
        init_s.restarts = 0;
        init_s.initial_step_size = 0.05;
        init_s.minimize();
        CHECK_EQ(init_s.status(), OptimizationStatus::Success);
        CHECK_NEAR(init_s.best_parameter_set().values[0], 1.0, 1E-4);
        CHECK_NEAR(init_s.best_parameter_set().values[1], 1.0, 1E-4);
        CHECK_EQ((*init_s.initial_values())[0], -1.2);

        CMAES max_s([](const std::vector<double>& x) { return -sphere_shifted(x); }, 3,
                    {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        max_s.restarts = 0;
        max_s.maximize();
        CHECK_EQ(max_s.status(), OptimizationStatus::Success);
        for (double v : max_s.best_parameter_set().values) CHECK_NEAR(v, 1.0, 1E-4);
    }

    // Test_BudgetEndsRestarts, Test_Polish, Test_DefaultEvaluationBudget, Test_InvalidInputs
    {
        CMAES budget(shifted_rastrigin, 5, std::vector<double>(5, -5.12),
                     std::vector<double>(5, 5.12));
        budget.max_function_evaluations = 20000;
        budget.compute_hessian = false;
        budget.minimize();
        CHECK_EQ(budget.status(), OptimizationStatus::Success);
        CHECK_EQ(budget.function_evaluations(), 20000);

        CMAES cut(sphere_shifted, 10, std::vector<double>(10, -5.0), std::vector<double>(10, 5.0));
        cut.max_function_evaluations = 100;
        cut.report_failure = false;
        cut.minimize();
        CHECK_EQ(cut.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);

        CMAES plain(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        plain.restarts = 0;
        plain.compute_hessian = false;
        plain.minimize();
        CMAES polished(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        polished.restarts = 0;
        polished.polish = true;
        polished.minimize();
        CHECK_EQ(polished.status(), OptimizationStatus::Success);
        CHECK_TRUE(polished.best_parameter_set().fitness <= plain.best_parameter_set().fitness);
        CHECK_TRUE(polished.function_evaluations() > plain.function_evaluations());
        CHECK_TRUE(polished.hessian().has_value());

        CMAES def6(rosenbrock_prod, 6, std::vector<double>(6, -5.0), std::vector<double>(6, 5.0));
        CHECK_EQ(def6.max_function_evaluations, 60000);

        CHECK_THROWS(CMAES(sphere_shifted, 2, {0.0}, {1.0, 1.0}));
        CHECK_THROWS(CMAES(sphere_shifted, 2, {0.0, 1.0}, {1.0, 1.0}));
        CHECK_THROWS(CMAES(sphere_shifted, 2, {2.0, 0.5}, {0.0, 0.0}, {1.0, 1.0}));
        CMAES bad_pop(sphere_shifted, 2, {0.0, 0.0}, {1.0, 1.0});
        bad_pop.population_size = 1;
        CHECK_THROWS(bad_pop.minimize());
        CMAES bad_step(sphere_shifted, 2, {0.0, 0.0}, {1.0, 1.0});
        bad_step.initial_step_size = 0.0;
        CHECK_THROWS(bad_step.minimize());
        CMAES bad_rst(sphere_shifted, 2, {0.0, 0.0}, {1.0, 1.0});
        bad_rst.restarts = -1;
        CHECK_THROWS(bad_rst.minimize());
    }
}

// ===================== DynamicallyDimensionedSearch =====================

void test_dds() {
    auto assert_golden = [](DynamicallyDimensionedSearch& solver, int m,
                            const std::vector<double>& expected_x, double expected_f,
                            const std::vector<double>& expected_trace) {
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.function_evaluations(), m);
        CHECK_NEAR(solver.best_parameter_set().fitness, expected_f,
                   1E-12 * (1.0 + std::fabs(expected_f)));
        for (std::size_t j = 0; j < expected_x.size(); ++j)
            CHECK_NEAR(solver.best_parameter_set().values[j], expected_x[j], 1E-12);
        int at[3] = {10, m / 2, m};
        for (int k = 0; k < 3; ++k) {
            double actual_t =
                solver.parameter_set_trace()[static_cast<std::size_t>(at[k] - 1)].fitness;
            CHECK_NEAR(actual_t, expected_trace[static_cast<std::size_t>(k)],
                       1E-12 * (1.0 + std::fabs(expected_trace[static_cast<std::size_t>(k)])));
        }
    };

    // Golden oracles from generate-dds-oracles.py (Test_DynamicallyDimensionedSearch.cs)
    {
        DynamicallyDimensionedSearch s1(rosenbrock_prod, 3, {-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0});
        s1.evaluation_budget = 300;
        s1.compute_hessian = false;
        assert_golden(s1, 300, {1.0946599623913222, 1.211930379214572, 1.4667920000299661},
                      0.07290042225273985,
                      {23.0106635540253, 4.5328915242393535, 0.07290042225273985});

        DynamicallyDimensionedSearch s2(six_hump_camel, 2, {2.5, -1.5}, {-3.0, -2.0}, {3.0, 2.0});
        s2.evaluation_budget = 200;
        s2.prng_seed = 7;
        s2.compute_hessian = false;
        assert_golden(s2, 200, {-0.08989866856241609, 0.740503291864123}, -1.0250311586015715,
                      {-0.7434012942578552, -0.8448091630111557, -1.0250311586015715});
        CHECK_EQ(s2.iterations(), 199);

        DynamicallyDimensionedSearch s3(corner_fn, 4, {0.0, 0.0, 0.0, 0.0}, {1.0, 1.0, 1.0, 1.0});
        s3.evaluation_budget = 100;
        s3.prng_seed = 99;
        s3.perturbation_size = 0.5;
        s3.compute_hessian = false;
        assert_golden(s3, 100, {1.0, 1.0, 0.9729030312213184, 0.9689961841672494},
                      0.001695482313183962,
                      {0.38569799138618044, 0.009248759952445689, 0.001695482313183962});
    }

    // Test_SeededRunFingerprint (bit-for-bit)
    {
        DynamicallyDimensionedSearch a(rosenbrock_prod, 3, {-2.0, -2.0, -2.0}, {2.0, 2.0, 2.0});
        a.evaluation_budget = 500;
        a.compute_hessian = false;
        a.minimize();
        CHECK_EQ(fingerprint_of(a),
                 std::string("x=BFF2B2CE3E33E989,3FF604F7981C19DA,3FFE45990207C2BE|"
                             "f=40136C78017992C6|it=495|fe=500|st=Success|"
                             "trace=500:36029C894805F9ED"));

        DynamicallyDimensionedSearch b(six_hump_camel, 2, {0.5, 0.5}, {-3.0, -2.0}, {3.0, 2.0});
        b.evaluation_budget = 300;
        b.prng_seed = 7;
        b.compute_hessian = false;
        b.maximize();
        CHECK_EQ(fingerprint_of(b),
                 std::string("x=C0079645933BB60C,BFFFF04F14AD7C18|f=C062902391F8874D|it=299|fe=300|"
                             "st=Success|trace=300:9656E2143266C89E"));
    }

    // Test_Reflect
    {
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(0.5, 0.0, 1.0), 0.5);
        CHECK_NEAR(DynamicallyDimensionedSearch::reflect(-0.2, 0.0, 1.0), 0.2, 1E-15);
        CHECK_NEAR(DynamicallyDimensionedSearch::reflect(1.3, 0.0, 1.0), 0.7, 1E-15);
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(-1.5, 0.0, 1.0), 0.0);
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(2.5, 0.0, 1.0), 1.0);
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(0.0, 0.0, 1.0), 0.0);
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(1.0, 0.0, 1.0), 1.0);
        CHECK_EQ(DynamicallyDimensionedSearch::reflect(-5.0, -4.0, -1.0), -3.0);
    }

    // Test_BudgetIsSpentAndReportedAsSuccess & Test_HardCapsStopEarly
    {
        for (const auto& pair : std::vector<std::pair<int, int>>{{10, 5}, {1000, 5}, {2000, 10}}) {
            DynamicallyDimensionedSearch s(test_functions::de_jong, 3, {-5.12, -5.12, -5.12},
                                           {5.12, 5.12, 5.12});
            s.evaluation_budget = pair.first;
            s.minimize();
            CHECK_EQ(s.status(), OptimizationStatus::Success);
            CHECK_EQ(s.function_evaluations(), pair.first);
            CHECK_EQ(s.iterations(), pair.first - pair.second);
            CHECK_EQ(static_cast<int>(s.parameter_set_trace().size()), pair.first);
            CHECK_TRUE(s.hessian().has_value());
        }

        DynamicallyDimensionedSearch cap_fe(test_functions::de_jong, 3, {-5.12, -5.12, -5.12},
                                            {5.12, 5.12, 5.12});
        cap_fe.evaluation_budget = 1000;
        cap_fe.max_function_evaluations = 400;
        cap_fe.report_failure = false;
        cap_fe.minimize();
        CHECK_EQ(cap_fe.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
        CHECK_EQ(cap_fe.function_evaluations(), 400);
        CHECK_TRUE(!cap_fe.hessian().has_value());

        DynamicallyDimensionedSearch cap_it(test_functions::de_jong, 3, {-5.12, -5.12, -5.12},
                                            {5.12, 5.12, 5.12});
        cap_it.evaluation_budget = 1000;
        cap_it.max_iterations = 100;
        cap_it.report_failure = false;
        cap_it.minimize();
        CHECK_EQ(cap_it.status(), OptimizationStatus::MaximumIterationsReached);
        CHECK_EQ(cap_it.iterations(), 100);
        CHECK_EQ(cap_it.function_evaluations(), 105);
    }

    // Test_BoundsRespected, Test_PaperRastrigin10D, Test_Griewank, Test_Maximize
    {
        std::vector<double> lo = {-1.0, 0.0, 10.0}, hi = {1.0, 0.01, 20.0};
        int outside = 0;
        DynamicallyDimensionedSearch s(
            [&](const std::vector<double>& x) {
                for (std::size_t j = 0; j < 3; ++j)
                    if (x[j] < lo[j] || x[j] > hi[j]) ++outside;
                return corner_fn(x);
            },
            3, lo, hi);
        s.evaluation_budget = 2000;
        s.perturbation_size = 1.0;
        s.compute_hessian = false;
        s.minimize();
        CHECK_EQ(outside, 0);
        CHECK_EQ(s.function_evaluations(), 2000);

        int close = 0;
        for (int seed = 1; seed <= 10; ++seed) {
            DynamicallyDimensionedSearch pr(paper_rastrigin, 10, std::vector<double>(10, -2.0),
                                            std::vector<double>(10, 2.0));
            pr.evaluation_budget = 2000;
            pr.prng_seed = seed;
            pr.compute_hessian = false;
            pr.record_traces = false;
            pr.minimize();
            double gap = pr.best_parameter_set().fitness + 10.0;
            CHECK_TRUE(gap < 0.2);
            if (gap <= 0.08) ++close;
        }
        CHECK_TRUE(close >= 8);

        int gr_ok = 0;
        for (int seed = 1; seed <= 5; ++seed) {
            DynamicallyDimensionedSearch gr(griewank, 5, std::vector<double>(5, -600.0),
                                            std::vector<double>(5, 600.0));
            gr.evaluation_budget = 5000;
            gr.prng_seed = seed;
            gr.compute_hessian = false;
            gr.minimize();
            CHECK_TRUE(gr.best_parameter_set().fitness < 0.25);
            if (gr.best_parameter_set().fitness < 0.1) ++gr_ok;
        }
        CHECK_TRUE(gr_ok >= 3);

        DynamicallyDimensionedSearch mx(
            [](const std::vector<double>& x) { return -test_functions::de_jong(x); }, 2,
            {-5.0, -5.0}, {5.0, 5.0});
        mx.evaluation_budget = 2000;
        mx.maximize();
        CHECK_EQ(mx.status(), OptimizationStatus::Success);
        CHECK_NEAR(-mx.best_parameter_set().fitness, 0.0, 1E-4);
    }

    // Test_Polish & Test_PolishSkippedWhenBudgetNearlySpent & Validation
    {
        std::vector<double> lo3 = {-5.0, -5.0, -5.0}, hi3 = {5.0, 5.0, 5.0};
        DynamicallyDimensionedSearch plain(rosenbrock_prod, 3, lo3, hi3);
        plain.compute_hessian = false;
        plain.minimize();

        DynamicallyDimensionedSearch polished(rosenbrock_prod, 3, lo3, hi3);
        polished.polish = true;
        polished.minimize();
        CHECK_EQ(polished.status(), OptimizationStatus::Success);
        CHECK_TRUE(polished.best_parameter_set().fitness < plain.best_parameter_set().fitness);
        CHECK_TRUE(polished.best_parameter_set().fitness < 1E-8);
        CHECK_TRUE(polished.function_evaluations() > plain.function_evaluations());
        CHECK_TRUE(polished.hessian().has_value());

        DynamicallyDimensionedSearch near_plain(rosenbrock_prod, 3, lo3, hi3);
        near_plain.evaluation_budget = 200;
        near_plain.max_function_evaluations = 205;
        near_plain.minimize();
        for (bool rf : {true, false}) {
            DynamicallyDimensionedSearch near_pol(rosenbrock_prod, 3, lo3, hi3);
            near_pol.evaluation_budget = 200;
            near_pol.max_function_evaluations = 205;
            near_pol.polish = true;
            near_pol.report_failure = rf;
            near_pol.minimize();
            CHECK_EQ(near_pol.status(), OptimizationStatus::Success);
            CHECK_EQ(near_pol.function_evaluations(), near_plain.function_evaluations());
            CHECK_EQ(near_pol.best_parameter_set().fitness,
                     near_plain.best_parameter_set().fitness);
            CHECK_TRUE(near_pol.hessian().has_value());
        }

        DynamicallyDimensionedSearch ten(rosenbrock_prod, 3, lo3, hi3);
        ten.evaluation_budget = 200;
        ten.max_function_evaluations = 210;
        ten.polish = true;
        ten.minimize();
        CHECK_TRUE(ten.status() != OptimizationStatus::None);
        CHECK_TRUE(ten.function_evaluations() <= 210);
        CHECK_TRUE(ten.best_parameter_set().fitness <= near_plain.best_parameter_set().fitness);

        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (double r : {0.0, -0.1, 1.0000001, nan}) {
            DynamicallyDimensionedSearch bad_r(test_functions::de_jong, 2, {-5.0, -5.0},
                                               {5.0, 5.0});
            bad_r.perturbation_size = r;
            CHECK_THROWS(bad_r.minimize());
            CHECK_EQ(bad_r.status(), OptimizationStatus::Failure);
        }
        CHECK_THROWS(DynamicallyDimensionedSearch(test_functions::de_jong, 2, {-5.0, -5.0, -5.0},
                                                  {5.0, 5.0}));
        CHECK_THROWS(DynamicallyDimensionedSearch(test_functions::de_jong, 2, {5.0, 5.0},
                                                  {5.0, 5.0}));
        CHECK_THROWS(DynamicallyDimensionedSearch(test_functions::de_jong, 2, {0.0, 6.0},
                                                  {-5.0, -5.0}, {5.0, 5.0}));
        CHECK_THROWS(DynamicallyDimensionedSearch(test_functions::de_jong, 2, {0.0, nan},
                                                  {-5.0, -5.0}, {5.0, 5.0}));
        DynamicallyDimensionedSearch bad_m(test_functions::de_jong, 2, {-5.0, -5.0}, {5.0, 5.0});
        bad_m.evaluation_budget = 9;
        CHECK_THROWS(bad_m.minimize());
    }
}

}  // namespace

int main() {
    test_lbfgsb_standard_functions();
    test_lbfgsb_fingerprints_and_scipy_oracles();
    test_lbfgsb_edge_cases_and_regressions();
    test_cmaes();
    test_dds();
    return chtest::summary("test_numerics_v230_new_optimizers");
}
