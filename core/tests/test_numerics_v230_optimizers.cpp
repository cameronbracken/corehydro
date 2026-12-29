// Unit tests for Numerics v2.3.0 (f97fb00) updates to Support and existing Local,
// Constrained, and Global Optimizers.
//
// Curated directly from upstream/Numerics/Test_Numerics/Mathematics/Optimization/ @ f97fb00:
//   Support/Test_Optimizer.cs
//   Local/Test_BrentSearch.cs
//   Local/Test_Powell.cs
//   Local/Test_BFGS.cs
//   Local/Test_Adam.cs
//   Local/Test_GradientDescent.cs
//   Constrained/Test_AugmentedLagrange.cs
//   Global/Test_DifferentialEvolution.cs
//   Global/Test_MLSL.cs
//   Global/Test_MultiStart.cs
//   Global/Test_ParticleSwarm.cs
//   Global/Test_ShuffledComplexEvolution.cs
//   Global/Test_SimulatedAnnealing.cs
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "corehydro/numerics/math/optimization/adam.hpp"
#include "corehydro/numerics/math/optimization/augmented_lagrange.hpp"
#include "corehydro/numerics/math/optimization/bfgs.hpp"
#include "corehydro/numerics/math/optimization/brent_search.hpp"
#include "corehydro/numerics/math/optimization/constraint/constraint.hpp"
#include "corehydro/numerics/math/optimization/constraint/constraint_type.hpp"
#include "corehydro/numerics/math/optimization/differential_evolution.hpp"
#include "corehydro/numerics/math/optimization/gradient_descent.hpp"
#include "corehydro/numerics/math/optimization/mlsl.hpp"
#include "corehydro/numerics/math/optimization/multi_start.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/optimization/particle_swarm.hpp"
#include "corehydro/numerics/math/optimization/powell.hpp"
#include "corehydro/numerics/math/optimization/shuffled_complex_evolution.hpp"
#include "corehydro/numerics/math/optimization/simulated_annealing.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/nelder_mead_solver.hpp"
#include "corehydro/numerics/math/optimization/support/optimization_status.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

#include "check.hpp"
#include "optimization_test_functions.hpp"

namespace opt = corehydro::numerics::math::optimization;
namespace samp = corehydro::numerics::sampling;
using opt::ADAM;
using opt::AugmentedLagrange;
using opt::BFGS;
using opt::BrentSearch;
using opt::Constraint;
using opt::ConstraintType;
using opt::DifferentialEvolution;
using opt::GradientDescent;
using opt::IConstraint;
using opt::LocalMethod;
using opt::MLSL;
using opt::MultiStart;
using opt::NelderMead;
using opt::NelderMeadSolver;
using opt::OptimizationStatus;
using opt::Optimizer;
using opt::ParticleSwarm;
using opt::Powell;
using opt::ShuffledComplexEvolution;
using opt::SimulatedAnnealing;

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

// Mirrors upstream OptimizerFingerprint.Of(Optimizer).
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

// Mirrors upstream OptimizerFingerprint.Rosenbrock (products only).
double rosenbrock_prod(const std::vector<double>& x) {
    double s = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        double b = 1.0 - x[i];
        s += 100.0 * a * a + b * b;
    }
    return s;
}

// Mirrors upstream OptimizerFingerprint.SixHumpCamel (products only).
double six_hump_camel(const std::vector<double>& v) {
    double x = v[0], y = v[1], x2 = x * x, y2 = y * y;
    return (4.0 - 2.1 * x2 + x2 * x2 / 3.0) * x2 + x * y + (-4.0 + 4.0 * y2) * y2;
}

// Analytic Rosenbrock gradient written with products only.
std::vector<double> rosenbrock_grad(const std::vector<double>& x) {
    std::vector<double> g(x.size(), 0.0);
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        g[i] += -400.0 * x[i] * a - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * a;
    }
    return g;
}

// ===================== Support: Enums & Optimizer NaN =====================

void test_support_enums_and_nan() {
    CHECK_EQ(opt::status_name(OptimizationStatus::Cancelled), std::string("Cancelled"));
    CHECK_EQ(static_cast<int>(LocalMethod::LBFGSB), static_cast<int>(LocalMethod::Powell) + 1);

    // Test_NaNObjective_RanksWorst (Test_Optimizer.cs)
    auto nan_f = [](const std::vector<double>& x) {
        return x[0] < 0.5 ? std::numeric_limits<double>::quiet_NaN() : (x[0] - 2.0) * (x[0] - 2.0);
    };
    NelderMeadSolver nm(nan_f, 1, {0.45}, {0.0}, {5.0});
    nm.minimize();
    CHECK_EQ(nm.status(), OptimizationStatus::Success);
    CHECK_NEAR(nm.best_parameter_set().values[0], 2.0, 1E-3);
    CHECK_TRUE(corehydro::numerics::is_finite(nm.best_parameter_set().fitness));

    NelderMead nm_standalone(nan_f, 1, {0.45}, {0.0}, {5.0});
    nm_standalone.minimize();
    CHECK_EQ(nm_standalone.status(), OptimizationStatus::Success);
    CHECK_NEAR(nm_standalone.best_parameters()[0], 2.0, 1E-3);

    DifferentialEvolution de(
        [](const std::vector<double>& x) {
            return x[0] < -4.5 ? std::numeric_limits<double>::quiet_NaN()
                               : (x[0] - 2.0) * (x[0] - 2.0);
        },
        1, {-5.0}, {5.0});
    de.population_size = 10;
    de.minimize();
    CHECK_EQ(de.status(), OptimizationStatus::Success);
    CHECK_NEAR(de.best_parameter_set().values[0], 2.0, 1E-3);
    CHECK_TRUE(de.iterations() < 10000);
}

// ===================== BrentSearch (Test_BrentSearch.cs) =====================

void test_brent_search_v230() {
    // Test_DefaultTolerances
    {
        BrentSearch solver([](double x) { return x * x * x * x; }, -1.0, 2.0);
        CHECK_EQ(solver.absolute_tolerance, 3.0 * (corehydro::numerics::kDoubleMachineEpsilon * 1E-3));
        CHECK_EQ(solver.relative_tolerance, 1E-8);
        CHECK_EQ(solver.absolute_tolerance / 3.0, corehydro::numerics::kDoubleMachineEpsilon * 1E-3);
        solver.minimize();
        CHECK_NEAR(solver.best_parameter(), 0.0, 1E-20);

        BrentSearch shifted([](double x) { return (x - 1E-12) * (x - 1E-12); }, -1.0, 1.0);
        shifted.minimize();
        CHECK_NEAR(shifted.best_parameter(), 1E-12, 1E-19);
    }

    // Test_IterationsAreCounted
    {
        BrentSearch solver([](double x) { return (x - 1.0) * (x - 1.0); }, -3.0, 5.0);
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_TRUE(solver.iterations() > 0);
        CHECK_EQ(solver.iterations(), solver.function_evaluations() - 1);
    }

    // Test_SeededRunFingerprint
    {
        BrentSearch solver([](double x) { return (x - 1.0) * (x - 1.0) * (x + 2.0); }, -1.5, 4.0);
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(fingerprint_of(solver),
                 std::string("x=3FF00000003F52A8|f=3C477EAE10345EBA|it=12|fe=13|st=Success|"
                             "trace=13:D01A04FA0F958673"));
    }

    // Test_BitwiseScipyMinimizeScalarBounded (SciPy 1.18.1 exact bitwise oracles)
    {
        struct Case {
            std::function<double(double)> f;
            double lo, hi;
            bool maximize;
            double x, fx;
            int evals;
        };
        std::vector<Case> cases = {
            {[](double x) { return (x + 3.0) * ((x - 1.0) * (x - 1.0)); }, -3.0, 3.0, false,
             1.0000002210646803, 1.95478382377075e-13, 11},
            {[](double x) { return x * x; }, -5.12, 5.12, false, 0.0, 0.0, 6},
            {[](double x) { return x * x * x * x - 3.0 * x * x * x + 2.0; }, 0.0, 5.0, false,
             2.2499994695548797, -6.542968749997151, 12},
            {[](double x) { return std::fabs(x - 0.3); }, -1.0, 1.0, false, 0.29999957916974357,
             4.2083025642014604e-07, 19},
            {[](double x) { return (x - 1000.0) * (x - 1000.0); }, 0.0, 2000.0, false, 1000.0, 0.0,
             6},
            {[](double x) { return std::cos(x); }, 0.0, 6.0, false, 3.1415926891518526,
             -0.9999999999999993, 9},
            {[](double x) { return (x + 3.0) * ((x - 1.0) * (x - 1.0)); }, -3.0, 3.0, true,
             -1.6666659774370731, -9.48148148147958, 11},
        };
        for (const auto& c : cases) {
            BrentSearch solver(c.f, c.lo, c.hi);
            solver.relative_tolerance = std::sqrt(2.2E-16);
            solver.absolute_tolerance = 1E-5;
            solver.max_function_evaluations = 500;
            solver.compute_hessian = false;
            if (c.maximize)
                solver.maximize();
            else
                solver.minimize();
            CHECK_EQ(double_bits(solver.best_parameter()), double_bits(c.x));
            CHECK_EQ(double_bits(solver.best_fitness()), double_bits(c.fx));
            CHECK_EQ(solver.function_evaluations(), c.evals);
            CHECK_EQ(solver.status(), OptimizationStatus::Success);
        }
    }

    // Test_ScipyEvaluationBudget
    {
        BrentSearch solver([](double x) { return std::fabs(x - 0.3); }, -1.0, 1.0);
        solver.relative_tolerance = std::sqrt(2.2E-16);
        solver.absolute_tolerance = 1E-5;
        solver.max_function_evaluations = 12;
        solver.report_failure = false;
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(double_bits(solver.best_parameter()), double_bits(0.3002178696074389));
        CHECK_EQ(solver.function_evaluations(), 12);
        CHECK_EQ(solver.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
    }

    // ReportFailure = false on bracket() records status without throwing
    {
        BrentSearch solver([](double x) { return -x; }, 0.0, 1.0);
        solver.max_iterations = 10;
        solver.report_failure = false;
        solver.bracket(1.0, 2.0);
        CHECK_EQ(solver.status(), OptimizationStatus::MaximumIterationsReached);
        CHECK_EQ(solver.lower_bound(), 0.0);
        CHECK_EQ(solver.upper_bound(), 1.0);

        BrentSearch nan_solver([](double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0,
                               1.0);
        nan_solver.report_failure = false;
        nan_solver.bracket();
        CHECK_EQ(nan_solver.status(), OptimizationStatus::Failure);
    }
}

// ===================== Powell (Test_Powell.cs) =====================

void test_powell_v230() {
    Powell a(rosenbrock_prod, 4, {-1.2, 1.0, -1.2, 1.0}, {-5.0, -5.0, -5.0, -5.0},
             {10.0, 10.0, 10.0, 10.0});
    a.compute_hessian = false;
    a.minimize();
    CHECK_EQ(fingerprint_of(a),
             std::string("x=3FEFFFFFFFFA2924,3FEFFFFFFFFC9655,3FF0000000008DFF,3FF000000000402E|"
                         "f=3C2A4F3EC1F5C880|it=28|fe=2989|st=Success|trace=2989:B49F6E0DD43AC716"));

    Powell b(six_hump_camel, 2, {0.25, 0.25}, {-3.0, -2.0}, {0.5, 0.5});
    b.compute_hessian = false;
    b.minimize();
    CHECK_EQ(fingerprint_of(b),
             std::string("x=BFB010FE65E64738,3FE0000000000000|f=BFE88043B725DD36|it=2|fe=321|"
                         "st=Success|trace=321:BF48452C3758191C"));
}

// ===================== BFGS (Test_BFGS.cs) =====================

void test_bfgs_v230() {
    std::vector<double> lower = {-5.0, -5.0, -5.0, -5.0};
    std::vector<double> upper = {5.0, 5.0, 5.0, 5.0};
    std::vector<double> init = {-1.2, 1.0, -1.2, 1.0};

    // Test_DefaultRunFingerprint
    BFGS analytic(rosenbrock_prod, 4, init, lower, upper, rosenbrock_grad);
    analytic.compute_hessian = false;
    CHECK_TRUE(!analytic.scale_initial_inverse_hessian);
    analytic.minimize();
    CHECK_EQ(fingerprint_of(analytic),
             std::string("x=3FF0000000000190,3FF00000000002AC,3FF0000000000379,3FF000000000070E|"
                         "f=3AF8977A50000000|it=53|fe=70|st=Success|trace=70:657805CBE3843D64"));

    BFGS numeric(rosenbrock_prod, 4, init, lower, upper);
    numeric.compute_hessian = false;
    numeric.minimize();
    CHECK_EQ(fingerprint_of(numeric),
             std::string("x=3FEFFFFFF196B322,3FEFFFFFE351D592,3FEFFFFFC6C8337C,3FEFFFFF8D9067EA|"
                         "f=3D10D4349B4ECA6A|it=53|fe=601|st=Success|trace=601:E91216A032522E8B"));

    // Test_ScaledInitialMetricConverges & Test_ScaledInitialMetricHandlesSmallObjectiveScale
    auto scaled_rosenbrock = [&](double c, bool scale) {
        BFGS s([c](const std::vector<double>& x) { return c * rosenbrock_prod(x); }, 4, init, lower,
               upper, [c](const std::vector<double>& x) {
                   auto g = rosenbrock_grad(x);
                   for (double& v : g) v *= c;
                   return g;
               });
        s.compute_hessian = false;
        s.scale_initial_inverse_hessian = scale;
        s.absolute_tolerance = 1E-8 * c;
        s.minimize();
        return s;
    };

    auto u1 = scaled_rosenbrock(1.0, false);
    auto s1 = scaled_rosenbrock(1.0, true);
    CHECK_EQ(s1.status(), OptimizationStatus::Success);
    for (int i = 0; i < 4; ++i)
        CHECK_NEAR(s1.best_parameter_set().values[static_cast<std::size_t>(i)], 1.0, 1E-8);
    CHECK_TRUE(s1.function_evaluations() < u1.function_evaluations());

    double c = 1.0 / 1048576.0;
    auto u2 = scaled_rosenbrock(c, false);
    auto s2 = scaled_rosenbrock(c, true);
    CHECK_EQ(u2.status(), OptimizationStatus::Success);
    CHECK_EQ(s2.status(), OptimizationStatus::Success);
    for (int i = 0; i < 4; ++i)
        CHECK_NEAR(s2.best_parameter_set().values[static_cast<std::size_t>(i)], 1.0, 1E-8);
    CHECK_TRUE(s2.function_evaluations() < u2.function_evaluations());
}

// ===================== ADAM & GradientDescent =====================

void test_adam_and_gd_maximize_with_gradient() {
    auto neg_quad = [](const std::vector<double>& x) { return -(x[0] - 1.0) * (x[0] - 1.0); };
    auto neg_grad = [](const std::vector<double>& x) {
        return std::vector<double>{-2.0 * (x[0] - 1.0)};
    };

    ADAM adam(neg_quad, 1, {0.0}, {-5.0}, {5.0}, 0.1, neg_grad);
    adam.maximize();
    CHECK_EQ(adam.status(), OptimizationStatus::Success);
    CHECK_NEAR(adam.best_parameter_set().values[0], 1.0, 1E-3);

    GradientDescent gd(neg_quad, 1, {0.0}, {-5.0}, {5.0}, 0.1, neg_grad);
    gd.maximize();
    CHECK_EQ(gd.status(), OptimizationStatus::Success);
    CHECK_NEAR(gd.best_parameter_set().values[0], 1.0, 1E-3);
}

// ===================== AugmentedLagrange =====================

void test_augmented_lagrange_active_inequality() {
    auto f = [](const std::vector<double>& x) {
        return (x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 1.0) * (x[1] - 1.0);
    };
    auto constraint = std::make_shared<Constraint>(
        [](const std::vector<double>& x) { return x[0] + x[1]; }, 2, 2.0,
        ConstraintType::LesserThanOrEqualTo);

    BFGS bfgs(f, 2, {0.0, 0.0}, {-10.0, -10.0}, {10.0, 10.0});
    AugmentedLagrange al(f, bfgs, {constraint});
    al.minimize();
    CHECK_EQ(al.status(), OptimizationStatus::Success);
    CHECK_NEAR(al.best_parameter_set().values[0], 1.5, 1E-6);
    CHECK_NEAR(al.best_parameter_set().values[1], 0.5, 1E-6);
    CHECK_NEAR(al.mu()[0], 1.0, 1E-4);

    NelderMeadSolver nm(f, 2, {0.0, 0.0}, {-10.0, -10.0}, {10.0, 10.0});
    AugmentedLagrange al2(f, nm, {constraint});
    al2.minimize();
    CHECK_EQ(al2.status(), OptimizationStatus::Success);
    CHECK_TRUE(al2.best_parameter_set().values[0] + al2.best_parameter_set().values[1] <=
               2.0 + 1E-8);
    CHECK_NEAR(al2.best_parameter_set().fitness, 0.5, 1E-4);
}

// ===================== DifferentialEvolution =====================

void test_differential_evolution_v230() {
    // Test_SelectDonors_MatchesStableShuffle
    for (int pop : {4, 5, 10, 37}) {
        samp::MersenneTwister ref_rng(91);
        samp::MersenneTwister fast_rng(91);
        for (int trial = 0; trial < 200; ++trial) {
            int target = trial % pop;
            std::vector<std::pair<double, int>> keyed;
            for (int x = 0; x < pop; ++x) {
                if (x == target) continue;
                keyed.emplace_back(ref_rng.next_double(), x);
            }
            std::stable_sort(keyed.begin(), keyed.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
            int r0 = -1, r1 = -1, r2 = -1;
            DifferentialEvolution::select_donors(fast_rng, pop, target, r0, r1, r2);
            CHECK_EQ(r0, keyed[0].second);
            CHECK_EQ(r1, keyed[1].second);
            CHECK_EQ(r2, keyed[2].second);
        }
        CHECK_EQ(ref_rng.next_double(), fast_rng.next_double());
    }

    // Test_SeededRunFingerprint (4 exact fingerprints)
    std::vector<double> lo3 = {-5.0, -5.0, -5.0};
    std::vector<double> hi3 = {5.0, 5.0, 5.0};
    {
        DifferentialEvolution a(rosenbrock_prod, 3, lo3, hi3);
        a.compute_hessian = false;
        a.minimize();
        CHECK_EQ(fingerprint_of(a),
                 std::string("x=3FEFFFF4FD66B384,3FEFFFE80FC16821,3FEFFFC56F5F7E6A|"
                             "f=3E28631D229539D4|it=135|fe=4080|st=Success|"
                             "trace=4080:5647497C593DC47A"));

        DifferentialEvolution b(six_hump_camel, 2, {-3.0, -2.0}, {3.0, 2.0});
        b.prng_seed = 7;
        b.compute_hessian = false;
        b.minimize();
        CHECK_EQ(fingerprint_of(b),
                 std::string("x=BFB6FFEBC551E82B,3FE6CE0357BCBCE5|f=BFF0818CD62E6A4C|it=43|fe=880|"
                             "st=Success|trace=880:98F35F8755E70BE0"));

        DifferentialEvolution c([](const std::vector<double>& x) { return -rosenbrock_prod(x); }, 3,
                                lo3, hi3);
        c.population_size = 4;
        c.max_iterations = 200;
        c.report_failure = false;
        c.compute_hessian = false;
        c.maximize();
        CHECK_EQ(fingerprint_of(c),
                 std::string("x=3FB74776CF1C104C,BFD258DC0C2ED8EF,3FA88959C0DA1627|"
                             "f=402698C91529DB9D|it=106|fe=428|st=Success|"
                             "trace=428:692D3206F9C961FA"));

        DifferentialEvolution d(rosenbrock_prod, 3, lo3, hi3);
        d.max_function_evaluations = 500;
        d.report_failure = false;
        d.minimize();
        CHECK_EQ(fingerprint_of(d),
                 std::string("x=3FF63FBEF6B5E002,3FFE5AE60D002B70,400DAEB7D588CECD|"
                             "f=4002938BDDDF2B7B|it=16|fe=500|"
                             "st=MaximumFunctionEvaluationsReached|trace=500:AC198443EE0908A4"));
    }

    // Test_Polish
    {
        DifferentialEvolution plain(rosenbrock_prod, 3, lo3, hi3);
        plain.compute_hessian = false;
        plain.minimize();
        for (LocalMethod m : {LocalMethod::NelderMead, LocalMethod::BFGS, LocalMethod::Powell}) {
            DifferentialEvolution polished(rosenbrock_prod, 3, lo3, hi3);
            polished.polish = true;
            polished.polish_method = m;
            polished.minimize();
            CHECK_EQ(polished.status(), OptimizationStatus::Success);
            CHECK_TRUE(polished.best_parameter_set().fitness <= plain.best_parameter_set().fitness);
            CHECK_TRUE(polished.function_evaluations() > plain.function_evaluations());
            CHECK_TRUE(polished.hessian().has_value());
        }
        DifferentialEvolution invalid(rosenbrock_prod, 3, lo3, hi3);
        invalid.polish = true;
        invalid.polish_method = LocalMethod::ADAM;
        CHECK_THROWS(invalid.minimize());
    }

    // Test_IntegerParameters
    {
        auto f = [](const std::vector<double>& v) {
            return (v[0] - 2.4) * (v[0] - 2.4) + (v[1] + 1.6) * (v[1] + 1.6) +
                   (v[0] - v[1] - 3.7) * (v[0] - v[1] - 3.7) / 4.0;
        };
        double best = std::numeric_limits<double>::infinity(), bx = 0.0, by = 0.0;
        for (int x = -5; x <= 5; ++x) {
            for (int y = -5; y <= 5; ++y) {
                double val = f({static_cast<double>(x), static_cast<double>(y)});
                if (val < best) {
                    best = val;
                    bx = x;
                    by = y;
                }
            }
        }
        DifferentialEvolution solver(f, 2, {-5.3, -5.0}, {5.0, 5.7});
        solver.integer_parameters = {true, true};
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.best_parameter_set().values[0], bx);
        CHECK_EQ(solver.best_parameter_set().values[1], by);
        CHECK_EQ(solver.best_parameter_set().fitness, best);
        for (const auto& p : solver.parameter_set_trace()) {
            for (double v : p.values) CHECK_EQ(std::round(v), v);
        }

        double mixed_best = std::numeric_limits<double>::infinity();
        for (int x = -5; x <= 5; ++x) {
            double y = (x - 3.7 - 6.4) / 5.0;
            mixed_best = std::min(mixed_best, f({static_cast<double>(x), y}));
        }
        DifferentialEvolution mixed(f, 2, {-5.0, -5.0}, {5.0, 5.0});
        mixed.integer_parameters = {true, false};
        mixed.compute_hessian = false;
        mixed.polish = true;
        mixed.minimize();
        CHECK_EQ(std::round(mixed.best_parameter_set().values[0]),
                 mixed.best_parameter_set().values[0]);
        CHECK_NEAR(mixed.best_parameter_set().fitness, mixed_best, 1E-6);

        DifferentialEvolution bad_bounds(f, 2, {0.2, 0.0}, {0.8, 1.0});
        bad_bounds.integer_parameters = {true, false};
        CHECK_THROWS(bad_bounds.minimize());

        DifferentialEvolution bad_len(f, 2, {0.0, 0.0}, {1.0, 1.0});
        bad_len.integer_parameters = {true};
        CHECK_THROWS(bad_len.minimize());
    }

    // Test_InitialPopulation
    {
        DifferentialEvolution plain(rosenbrock_prod, 3, lo3, hi3);
        plain.compute_hessian = false;
        plain.minimize();

        DifferentialEvolution warm(rosenbrock_prod, 3, lo3, hi3);
        warm.compute_hessian = false;
        warm.initial_population = {{1.0, 1.0, 1.0}};
        warm.minimize();
        CHECK_EQ(warm.status(), OptimizationStatus::Success);
        CHECK_EQ(warm.best_parameter_set().fitness, 0.0);
        CHECK_EQ(warm.parameter_set_trace()[0].fitness, 0.0);
        CHECK_TRUE(warm.best_parameter_set().fitness <= plain.best_parameter_set().fitness);

        DifferentialEvolution bad_oob(rosenbrock_prod, 3, lo3, hi3);
        bad_oob.initial_population = {{9.0, 0.0, 0.0}};
        CHECK_THROWS(bad_oob.minimize());

        DifferentialEvolution bad_dim(rosenbrock_prod, 3, lo3, hi3);
        bad_dim.initial_population = {{0.0, 0.0}};
        CHECK_THROWS(bad_dim.minimize());
    }
}

// ===================== MLSL (Test_MLSL.cs) =====================

void test_mlsl_v230() {
    // Test_SeededRunFingerprint
    {
        MLSL solver(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0},
                    LocalMethod::NelderMead);
        solver.report_failure = false;
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(fingerprint_of(solver),
                 std::string("x=BFB70111C74D341E,3FE6CDF3B4EC5D9F|f=BFF0818CD55EBD58|it=5|fe=367|"
                             "st=Success|trace=367:20D144B6410105F9"));
    }

    // Test_CriticalDistance_FindsRosenbrock5
    {
        std::vector<double> lo(5, -5.0), hi(5, 10.0), init(5, 5.95);
        for (int seed : {12345, 7, 99}) {
            MLSL solver(rosenbrock_prod, 5, init, lo, hi, LocalMethod::NelderMead);
            solver.prng_seed = seed;
            solver.compute_hessian = false;
            solver.report_failure = false;
            solver.minimize();
            CHECK_TRUE(solver.best_parameter_set().fitness < 1E-6);
        }
    }

    // Test_LBFGSBLocalSearchWithActiveBound
    {
        auto f = [](const std::vector<double>& p) {
            return (p[0] - 2.0) * (p[0] - 2.0) + (p[1] - 0.3) * (p[1] - 0.3);
        };
        MLSL solver(f, 2, {0.5, 0.5}, {0.0, 0.0}, {1.0, 1.0}, LocalMethod::LBFGSB);
        solver.report_failure = false;
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.best_parameter_set().values[0], 1.0);
        CHECK_NEAR(solver.best_parameter_set().values[1], 0.3, 1E-6);
        CHECK_EQ(fingerprint_of(solver),
                 std::string("x=3FF0000000000000,3FD3333333337C2E|f=3FF0000000000000|it=5|fe=268|"
                             "st=Success|trace=268:90D62B75173B6F80"));
    }

    // Test_LocalSearchWithNearlySpentBudget
    {
        for (bool rf : {true, false}) {
            MLSL solver(rosenbrock_prod, 2, {0.1, 0.1}, {-5.0, -5.0}, {5.0, 5.0},
                        LocalMethod::NelderMead);
            solver.max_function_evaluations = 280;
            solver.report_failure = rf;
            solver.minimize();
            CHECK_EQ(solver.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
            CHECK_EQ(solver.function_evaluations(), 280);
        }
    }
}

// ===================== MultiStart (Test_MultiStart.cs) =====================

void test_multi_start_v230() {
    // Test_SeededRunFingerprint
    {
        MultiStart a(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0},
                     LocalMethod::NelderMead);
        a.max_iterations = 10;
        a.report_failure = false;
        a.compute_hessian = false;
        a.minimize();
        CHECK_EQ(fingerprint_of(a),
                 std::string("x=BFB7019491425294,3FE6CE0AC7BDBD28|f=BFF0818CD58D6B55|it=10|fe=884|"
                             "st=Success|trace=884:2A20AAD904B2F617"));

        MultiStart b(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0}, LocalMethod::Powell);
        b.max_iterations = 10;
        b.report_failure = false;
        b.compute_hessian = false;
        b.minimize();
        CHECK_EQ(fingerprint_of(b),
                 std::string("x=3FB6FFE2D4D130E2,BFE6CE14CD6483CF|f=BFF0818CD655CB15|it=10|fe=2347|"
                             "st=Success|trace=2347:3357740C55648D6E"));
    }

    // Test_StatusHessianAndBudget
    {
        MultiStart solver(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0});
        solver.max_iterations = 10;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_TRUE(solver.hessian().has_value());
        CHECK_NEAR(solver.best_parameter_set().fitness, -1.031628453489877, 1E-8);

        MultiStart unpolished(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0});
        unpolished.max_iterations = 10;
        unpolished.polish = false;
        unpolished.minimize();
        CHECK_EQ(unpolished.status(), OptimizationStatus::Success);

        MultiStart budget(six_hump_camel, 2, {1.0, 1.0}, {-3.0, -2.0}, {3.0, 2.0},
                          LocalMethod::NelderMead);
        budget.max_function_evaluations = 200;
        budget.minimize();
        CHECK_EQ(budget.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
        CHECK_EQ(budget.function_evaluations(), 200);
    }

    // Test_LBFGSBLocalSearchWithActiveBound
    {
        auto f = [](const std::vector<double>& p) {
            return (p[0] - 2.0) * (p[0] - 2.0) + (p[1] - 0.3) * (p[1] - 0.3);
        };
        MultiStart solver(f, 2, {0.5, 0.5}, {0.0, 0.0}, {1.0, 1.0}, LocalMethod::LBFGSB);
        solver.max_iterations = 10;
        solver.report_failure = false;
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.best_parameter_set().values[0], 1.0);
        CHECK_NEAR(solver.best_parameter_set().values[1], 0.3, 1E-6);
        CHECK_EQ(fingerprint_of(solver),
                 std::string("x=3FF0000000000000,3FD3333333337FDE|f=3FF0000000000000|it=10|fe=211|"
                             "st=Success|trace=211:D280F2AC3DA103F4"));
    }

    // Test_LocalSearchWithNearlySpentBudget
    {
        for (bool rf : {true, false}) {
            for (int budget : {190, 194, 198}) {
                MultiStart solver(rosenbrock_prod, 2, {0.1, 0.1}, {-5.0, -5.0}, {5.0, 5.0},
                                  LocalMethod::NelderMead);
                solver.max_function_evaluations = budget;
                solver.report_failure = rf;
                solver.minimize();
                CHECK_EQ(solver.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
                CHECK_EQ(solver.function_evaluations(), budget);
            }
        }
    }

    // Test_PowellLocalSearchAtEvaluationCap
    {
        for (bool rf : {true, false}) {
            MultiStart solver(rosenbrock_prod, 2, {0.1, 0.1}, {-5.0, -5.0}, {5.0, 5.0},
                              LocalMethod::Powell);
            solver.max_function_evaluations = 272;
            solver.report_failure = rf;
            solver.minimize();
            CHECK_EQ(solver.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
            CHECK_TRUE(solver.function_evaluations() <= 272);
        }
    }
}

// ===================== ParticleSwarm (Test_ParticleSwarm.cs) =====================

void test_particle_swarm_v230() {
    ParticleSwarm solver(rosenbrock_prod, 4, {-5.0, -5.0, -5.0, -5.0}, {5.0, 5.0, 5.0, 5.0});
    solver.max_iterations = 100;
    solver.report_failure = false;
    solver.minimize();
    CHECK_EQ(fingerprint_of(solver),
             std::string("x=3FF13FAB4E7227EB,3FF28A272A36964E,3FF58779459F1C49,3FFCFEEC6B57E706|"
                         "f=3FC3967AE6041C3B|it=100|fe=3000|st=MaximumIterationsReached|"
                         "trace=3000:511E57EF29D554AC"));

    ParticleSwarm plain(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
    plain.compute_hessian = false;
    plain.report_failure = false;
    plain.minimize();

    ParticleSwarm polished(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
    polished.polish = true;
    polished.compute_hessian = false;
    polished.report_failure = false;
    polished.minimize();
    CHECK_TRUE(polished.best_parameter_set().fitness <= plain.best_parameter_set().fitness);
    CHECK_TRUE(polished.function_evaluations() > plain.function_evaluations());
}

// ===================== ShuffledComplexEvolution =====================

void test_sce_v230() {
    std::vector<double> lo4(4, -5.0), hi4(4, 5.0);
    for (int seed : {1, 2, 3, 4, 5}) {
        ShuffledComplexEvolution solver(rosenbrock_prod, 4, lo4, hi4);
        solver.prng_seed = seed;
        solver.compute_hessian = false;
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_EQ(solver.best_parameter_set().fitness, 0.0);
    }

    ShuffledComplexEvolution pinned(rosenbrock_prod, 4, lo4, hi4);
    pinned.compute_hessian = false;
    pinned.minimize();
    CHECK_EQ(fingerprint_of(pinned),
             std::string("x=3FF0000000000000,3FF0000000000000,3FF0000000000000,3FF0000000000000|"
                         "f=0000000000000000|it=71|fe=8943|st=Success|trace=8943:AC77D6F0A74720B7"));

    ShuffledComplexEvolution plain(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
    plain.compute_hessian = false;
    plain.report_failure = false;
    plain.minimize();

    ShuffledComplexEvolution polished(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
    polished.polish = true;
    polished.compute_hessian = false;
    polished.report_failure = false;
    polished.minimize();
    CHECK_TRUE(polished.best_parameter_set().fitness <= plain.best_parameter_set().fitness);
    CHECK_TRUE(polished.function_evaluations() > plain.function_evaluations());
}

// ===================== SimulatedAnnealing =====================

void test_simulated_annealing_v230() {
    // Test_SeededRunFingerprint (note: Polish defaults to true)
    {
        SimulatedAnnealing solver(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        CHECK_TRUE(solver.polish);
        solver.max_iterations = 30;
        solver.report_failure = false;
        solver.minimize();
        CHECK_EQ(fingerprint_of(solver),
                 std::string("x=3FF0000000712C98,3FF0000000D85370,3FF0000001B39714|"
                             "f=3C71371A26ACB800|it=30|fe=3813|st=MaximumIterationsReached|"
                             "trace=3813:23DAD742FEFEDBF3"));
    }

    // Test_StallStopAndPolish
    {
        SimulatedAnnealing solver(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        solver.minimize();
        CHECK_EQ(solver.status(), OptimizationStatus::Success);
        CHECK_TRUE(solver.hessian().has_value());
        CHECK_TRUE(solver.best_parameter_set().fitness < 1E-10);
        CHECK_TRUE(solver.function_evaluations() < 100000);

        SimulatedAnnealing unpolished(rosenbrock_prod, 3, {-5.0, -5.0, -5.0}, {5.0, 5.0, 5.0});
        unpolished.polish = false;
        unpolished.minimize();
        CHECK_EQ(unpolished.status(), OptimizationStatus::Success);
        CHECK_TRUE(unpolished.best_parameter_set().fitness > solver.best_parameter_set().fitness);
    }
}

}  // namespace

int main() {
    test_support_enums_and_nan();
    test_brent_search_v230();
    test_powell_v230();
    test_bfgs_v230();
    test_adam_and_gd_maximize_with_gradient();
    test_augmented_lagrange_active_inequality();
    test_differential_evolution_v230();
    test_mlsl_v230();
    test_multi_start_v230();
    test_particle_swarm_v230();
    test_sce_v230();
    test_simulated_annealing_v230();
    return chtest::summary("test_numerics_v230_optimizers");
}
