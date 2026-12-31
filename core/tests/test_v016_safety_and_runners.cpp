// Regression tests for v0.1.6 PR 1: C++ memory safety, undefined behavior,
// NaN-safe sorting / min-max propagation, v2.3.0 optimizer capability wiring,
// and runner / utility edge-case hardening.
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "corehydro/analyses/bivariate/bivariate_analysis.hpp"
#include "corehydro/analyses/bivariate/coincident_frequency_analysis.hpp"
#include "corehydro/analyses/rating_curve/rating_curve_analysis.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_analysis.hpp"
#include "corehydro/analyses/time_series/ar_analysis.hpp"
#include "corehydro/analyses/time_series/arima_analysis.hpp"
#include "corehydro/analyses/time_series/arimax_analysis.hpp"
#include "corehydro/analyses/time_series/ma_analysis.hpp"
#include "corehydro/analyses/univariate/univariate_analysis.hpp"
#include "corehydro/estimation/generalized_method_of_moments.hpp"
#include "corehydro/estimation/support/optimizer_adapters.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/kernel_density.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/pert.hpp"
#include "corehydro/numerics/distributions/support/dist_runner.hpp"
#include "corehydro/numerics/functions/segmented_power_function.hpp"
#include "corehydro/numerics/machine_learning/supervised/decision_tree.hpp"
#include "corehydro/numerics/machine_learning/supervised/elastic_net_regression.hpp"
#include "corehydro/numerics/math/integration/adaptive_gauss_kronrod.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/matrix_regularization.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/optimization/augmented_lagrange.hpp"
#include "corehydro/numerics/math/optimization/bfgs.hpp"
#include "corehydro/numerics/math/optimization/constraint/constraint.hpp"
#include "corehydro/numerics/math/optimization/powell.hpp"
#include "corehydro/numerics/math/optimization/shuffled_complex_evolution.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_diagnostics.hpp"
#include "corehydro/numerics/support/callback_runner.hpp"
#include "corehydro/numerics/support/optimizer_runner.hpp"
#include "corehydro/numerics/support/toolbox_runner.hpp"
#include "corehydro/numerics/tools.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
using namespace corehydro::numerics::math::linalg;
using namespace corehydro::numerics::math::optimization;
using namespace corehydro::numerics::support;

// 1. tools.hpp: strided compensated_sum bounds + nan_min / nan_max
static void test_tools_compensated_sum_and_nan_minmax() {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Empty vector: count == 0 at offset == 0 returns NaN; offset > 0 or count >= 1 throws.
    std::vector<double> empty;
    CHECK_TRUE(std::isnan(compensated_sum(empty, 0, 0, 1)));
    CHECK_THROWS_MSG(compensated_sum(empty, 1, 0, 1), "offset");
    CHECK_THROWS_MSG(compensated_sum(empty, 0, 1, 1), "offset");

    // Non-empty vector: offset == size with count == 0 returns NaN; count >= 1 throws (no underflow).
    std::vector<double> vals = {1.0, 2.0, 3.0};
    CHECK_TRUE(std::isnan(compensated_sum(vals, 3, 0, 1)));
    CHECK_THROWS_MSG(compensated_sum(vals, 3, 1, 1), "offset");
    CHECK_THROWS_MSG(compensated_sum(vals, 4, 0, 1), "offset");
    CHECK_NEAR(compensated_sum(vals, 1, 2, 1), 5.0, 1e-12);
    CHECK_NEAR(compensated_sum(vals, 0, 2, 2), 4.0, 1e-12);

    // nan_min / nan_max match C# Math.Min / Math.Max (propagate NaN from either side).
    CHECK_EQ(nan_min(2.0, 5.0), 2.0);
    CHECK_EQ(nan_max(2.0, 5.0), 5.0);
    CHECK_TRUE(std::isnan(nan_min(nan, 5.0)));
    CHECK_TRUE(std::isnan(nan_min(2.0, nan)));
    CHECK_TRUE(std::isnan(nan_max(nan, 5.0)));
    CHECK_TRUE(std::isnan(nan_max(2.0, nan)));
}

// 2. matrix_regularization.hpp: empty 0x0 matrix no longer OOBs in median_from_vector
static void test_matrix_regularization_empty() {
    Matrix empty(0, 0);
    Matrix reg = MatrixRegularization::regularize(empty);
    CHECK_EQ(reg.number_of_rows(), 0);
    CHECK_EQ(reg.number_of_columns(), 0);

    Matrix m(2, 2);
    m(0, 0) = 2.0;
    m(0, 1) = 0.5;
    m(1, 0) = 0.5;
    m(1, 1) = 3.0;
    Matrix reg2 = MatrixRegularization::regularize(m);
    CHECK_EQ(reg2.number_of_rows(), 2);
    CHECK_TRUE(std::isfinite(reg2(0, 0)) && reg2(0, 0) > 0.0);
}

// 3. cholesky_decomposition.hpp: log10 difference avoids 1e300 / 1e-300 -> +Inf UB
static void test_cholesky_try_cholesky_wide_jitter_range() {
    Matrix a(2, 2);
    a(0, 0) = -1.0;
    a(0, 1) = 0.0;
    a(1, 0) = 0.0;
    a(1, 1) = -1.0;
    std::optional<CholeskyDecomposition> decomp;
    double jitter = 0.0;
    bool ok = CholeskyDecomposition::try_cholesky(a, 1e-300, 1e300, decomp, jitter);
    CHECK_TRUE(ok);
    CHECK_TRUE(decomp.has_value());
    CHECK_TRUE(std::isfinite(jitter) && jitter > 1.0);
}

// 4. shuffled_complex_evolution.hpp: hoisted evaluate() with mutating objective
static void test_sce_mutating_objective_order() {
    auto obj = [](std::vector<double>& x) -> double {
        // Normalize x onto x[0] + x[1] = 1 in place (as MixtureModel does).
        double s = x[0] + x[1];
        if (s > 0.0) {
            x[0] /= s;
            x[1] /= s;
        }
        return (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.7) * (x[1] - 0.7);
    };
    ShuffledComplexEvolution sce(obj, 2, {0.01, 0.01}, {1.0, 1.0});
    sce.complexes = 2;
    sce.cce_iterations = 5;
    sce.max_iterations = 15;
    sce.prng_seed = 42;
    sce.compute_hessian = false;
    sce.minimize();
    const auto& best = sce.best_parameter_set();
    CHECK_EQ(best.values.size(), std::size_t{2});
    CHECK_NEAR(best.values[0] + best.values[1], 1.0, 1e-9);
    CHECK_NEAR(best.values[0], 0.3, 1e-2);
}

// 5. NaN-safe std::sort across Pert, MCMCDiagnostics, DecisionTree, and analysis headers
static void test_nan_safe_sorts() {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Pert::estimate_method_of_percentiles with NaN values should not UB/crash.
    Pert pert;
    std::vector<double> sample = {1.0, nan, 2.0, 3.0, 4.0, nan, 5.0, 6.0, 7.0, 8.0};
    pert.estimate_method_of_percentiles(sample);
    CHECK_TRUE(std::isfinite(pert.min_val()) || std::isnan(pert.min_val()));

    // MCMC rank_normalize with NaN entries should not UB/crash.
    std::vector<std::vector<double>> chains = {
        {1.0, nan, 2.0, 3.0, 4.0, 5.0},
        {1.5, 2.5, nan, 3.5, 4.5, 5.5},
    };
    auto normalized =
        corehydro::numerics::sampling::mcmc::diagnostics_detail::rank_normalize(chains);
    CHECK_EQ(normalized.size(), std::size_t{2});
    CHECK_EQ(normalized[0].size(), std::size_t{6});

    // DecisionTree with NaN feature entries fits cleanly.
    Matrix x(12, 1);
    Vector y(12);
    for (int i = 0; i < 12; ++i) {
        x(i, 0) = (i == 2 || i == 7) ? nan : static_cast<double>(i);
        y[i] = (i < 6) ? 1.0 : 10.0;
    }
    corehydro::numerics::machine_learning::DecisionTree tree(x, y, true);
    tree.train();
    auto preds = tree.predict(std::vector<double>{1.5});
    CHECK_TRUE(preds.has_value() && !preds->empty() && std::isfinite((*preds)[0]));
}

// 6. v2.3.0 NelderMead & BrentSearch wiring in adapters, GMM, and optimizer_runner
static void test_v230_optimizer_wiring() {
    // 6a. NelderMeadOptimizerAdapter: start-point probe + real status propagation.
    {
        auto flat_obj = [](std::vector<double>&) { return 42.0; };
        corehydro::estimation::detail::NelderMeadOptimizerAdapter nm_probe(
            flat_obj, 2, {0.5, 0.5}, {-5.0, -5.0}, {5.0, 5.0});
        nm_probe.enable_start_point_probe = true;
        nm_probe.compute_hessian = false;
        nm_probe.minimize();
        CHECK_EQ(nm_probe.status(), OptimizationStatus::Success);
        CHECK_EQ(nm_probe.iterations(), 0);
    }
    {
        auto rosenbrock = [](std::vector<double>& x) {
            double a = 1.0 - x[0];
            double b = x[1] - x[0] * x[0];
            return a * a + 100.0 * b * b;
        };
        corehydro::estimation::detail::NelderMeadOptimizerAdapter nm_cap(
            rosenbrock, 2, {-1.2, 1.0}, {-5.0, -5.0}, {5.0, 5.0});
        nm_cap.max_iterations = 11;
        nm_cap.report_failure = false;
        nm_cap.compute_hessian = false;
        nm_cap.minimize();
        CHECK_EQ(nm_cap.status(), OptimizationStatus::MaximumIterationsReached);
        CHECK_EQ(nm_cap.iterations(), 11);
    }

    // 6b. BrentOptimizerAdapter: forwards max_function_evaluations and propagates status.
    {
        auto nonsmooth = [](std::vector<double>& x) {
            return std::fabs(x[0] - 0.314159265) + 0.01 * std::sin(50.0 * x[0]);
        };
        corehydro::estimation::detail::BrentOptimizerAdapter brent_cap(nonsmooth, 1, -100.0, 100.0);
        brent_cap.max_function_evaluations = 11;
        brent_cap.relative_tolerance = 1e-15;
        brent_cap.absolute_tolerance = 1e-15;
        brent_cap.report_failure = false;
        brent_cap.compute_hessian = false;
        brent_cap.minimize();
        CHECK_EQ(brent_cap.status(), OptimizationStatus::MaximumFunctionEvaluationsReached);
        CHECK_TRUE(brent_cap.function_evaluations() <= 11);

        auto quad = [](std::vector<double>& x) { return (x[0] - 0.3) * (x[0] - 0.3); };
        corehydro::estimation::detail::BrentOptimizerAdapter brent_ok(quad, 1, -2.0, 2.0);
        brent_ok.report_failure = false;
        brent_ok.compute_hessian = false;
        brent_ok.minimize();
        CHECK_EQ(brent_ok.status(), OptimizationStatus::Success);
        CHECK_NEAR(brent_ok.best_parameter_set().values[0], 0.3, 1e-6);
        CHECK_NEAR(brent_ok.best_parameter_set().fitness, 0.0, 1e-10);
    }

    // 6c. GMM with NelderMead exercises start-point probe wiring without regressions.
    {
        std::vector<double> sample = {1.0, 2.0, 3.0, 4.0, 5.0};
        corehydro::estimation::MomentConditionFunction moments =
            [&](const std::vector<double>& theta) -> corehydro::estimation::MomentConditionResult {
            double mu = theta[0];
            double mean_g = 0.0;
            for (double v : sample) mean_g += (v - mu);
            mean_g /= static_cast<double>(sample.size());
            double var_g = 0.0;
            for (double v : sample) {
                double d = (v - mu) - mean_g;
                var_g += d * d;
            }
            var_g /= static_cast<double>(sample.size());
            Matrix s(1, 1);
            s(0, 0) = std::max(var_g, 1e-6);
            return {Vector(std::vector<double>{mean_g}), s};
        };
        corehydro::estimation::GeneralizedMethodOfMoments gmm(
            moments, 1, 1, static_cast<int>(sample.size()), {0.0}, {-10.0}, {10.0});
        gmm.set_optimizer_method(corehydro::estimation::OptimizationMethod::NelderMead);
        gmm.estimate();
        CHECK_EQ(gmm.status(), OptimizationStatus::Success);
        CHECK_NEAR(gmm.best_parameter_set().values[0], 3.0, 1e-4);
    }

    // 6d. optimizer_runner.hpp: nelder_mead reports real status and iterations.
    {
        auto rosenbrock = [](const std::vector<double>& x) {
            double a = 1.0 - x[0];
            double b = x[1] - x[0] * x[0];
            return a * a + 100.0 * b * b;
        };
        OptimResult r_cap = run_optimizer(
            R"({"method":"nelder_mead","initial":[-1.2,1.0],"lower":[-5,-5],"upper":[5,5],)"
            R"("control":{"max_iterations":1}})",
            rosenbrock);
        CHECK_EQ(r_cap.status, std::string("MaximumIterationsReached"));
        CHECK_EQ(r_cap.iterations, 1);

        OptimResult r_ok = run_optimizer(
            R"({"method":"nelder_mead","initial":[0.5,0.5],"lower":[-5,-5],"upper":[5,5],)"
            R"("control":{"max_iterations":5000}})",
            rosenbrock);
        CHECK_EQ(r_ok.status, std::string("Success"));
        CHECK_TRUE(r_ok.iterations > 0);
    }
}

// 7. Checked double-to-int conversions (timeseries, network, callback/math, beta)
static void test_checked_int_conversions() {
    // 7a. toolbox/timeseries.hpp
    CHECK_THROWS(run_toolbox("timeseries", "date_add", {{0.0}}, R"({"steps": 1e20})"));
    CHECK_THROWS(run_toolbox("timeseries", "date_add_months", {{0.0}}, R"({"amount": 1e20})"));
    CHECK_THROWS(run_toolbox("timeseries", "moving_average",
                             {{0.0, 86400.0, 172800.0}, {1.0, 2.0, 3.0}},
                             R"({"period": 1e20})"));
    CHECK_THROWS(run_toolbox("timeseries", "math",
                             {{0.0, 86400.0}, {1.0, 2.0}, {1e20}},
                             R"({"func": "add", "constant": 1.0})"));
    // Valid negative sentinel (-1) for min_valid_count still works.
    ToolboxResult ma = run_toolbox("timeseries", "moving_average",
                                   {{0.0, 86400.0, 172800.0}, {1.0, 2.0, 3.0}},
                                   R"({"period": 2, "min_valid_count": -1})");
    CHECK_EQ(ma.dims.size(), std::size_t{2});
    CHECK_TRUE(ma.dims[0] == 2);

    // 7b. toolbox/network.hpp: network_index rejects > INT_MAX.
    CHECK_THROWS_MSG(
        run_toolbox("network", "shortest_path",
                    {{0.0}, {1e20}, {1.0}, {0.0}},
                    R"({"destinations": [1]})"),
        "32-bit");

    // 7c. callback/math.hpp: ode_solve rejects out-of-range time_steps for rk2 and rk4.
    CallbackSet cbs;
    cbs.scalar_xy = [](double, double y) { return y; };
    CHECK_THROWS_MSG(
        run_callback("math", "ode_solve",
                     R"({"method":"rk2","initial_value":1.0,"start_time":0.0,)"
                     R"("end_time":1.0,"time_steps":1e20})",
                     cbs),
        "time_steps");
    CHECK_THROWS_MSG(
        run_callback("math", "ode_solve",
                     R"({"method":"rk4","initial_value":1.0,"start_time":0.0,)"
                     R"("end_time":1.0,"time_steps":1e20})",
                     cbs),
        "time_steps");

    // 7d. math/special/beta.hpp: NaN and overflow guards in incomplete_ratio.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double lb = corehydro::numerics::math::special::beta::log_function(2.0, 2.0);
    CHECK_TRUE(std::isnan(
        corehydro::numerics::math::special::beta::incomplete_ratio(nan, 2.0, 2.0, lb)));
    CHECK_TRUE(std::isnan(
        corehydro::numerics::math::special::beta::incomplete_ratio(0.5, nan, 2.0, lb)));
    CHECK_TRUE(std::isnan(
        corehydro::numerics::math::special::beta::incomplete_ratio(0.5, 2.0, nan, lb)));
    CHECK_TRUE(std::isnan(
        corehydro::numerics::math::special::beta::incomplete_ratio(0.5, 1e300, 1e300, 0.0)));
    CHECK_NEAR(
        corehydro::numerics::math::special::beta::incomplete_ratio(0.5, 2.0, 2.0, lb), 0.5, 1e-12);
}

// 8. nan_min / nan_max propagation (AugmentedLagrange, KolmogorovSmirnov, WilsonScoreInterval)
static void test_nan_minmax_propagation() {
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // 8a. AugmentedLagrange propagates NaN from constraint instead of clamping to 0.
    {
        // All-NaN constraint causes augmented Lagrangian to evaluate to NaN (not 0), so inner
        // optimizer produces no valid point and AugmentedLagrange fails cleanly without crashing.
        auto obj = [](std::vector<double>& x) { return x[0] * x[0]; };
        BFGS inner(obj, 1, {0.5}, {-5.0}, {5.0});
        inner.max_iterations = 11;
        inner.report_failure = false;
        inner.compute_hessian = false;
        auto always_nan = std::make_shared<Constraint>(
            [nan](const std::vector<double>&) { return nan; }, 1, 0.0,
            ConstraintType::LesserThanOrEqualTo, 1e-6);
        AugmentedLagrange al(obj, inner, {always_nan});
        al.max_iterations = 11;
        al.report_failure = false;
        al.compute_hessian = false;
        al.minimize();
        CHECK_EQ(al.status(), OptimizationStatus::Failure);
    }
    {
        // Deterministic inner optimizer: verifies that a NaN constraint propagates NaN into all
        // three multiplier vectors (lambda, mu, nu) via nan_max/nan_min rather than clamping to 0.
        struct FixedPointInner final : Optimizer {
            explicit FixedPointInner(Objective obj) : Optimizer(std::move(obj), 1) {}
            void optimize() override {
                std::vector<double> p{0.5};
                bool cancel = false;
                (void)evaluate(p, cancel);
                best_parameter_set_ = ParameterSet(p, 0.0);
                update_status(OptimizationStatus::Success);
            }
        };
        auto obj = [](std::vector<double>& x) { return x[0] * x[0]; };
        FixedPointInner inner(obj);
        inner.report_failure = false;
        inner.compute_hessian = false;
        auto nan_eq = std::make_shared<Constraint>(
            [nan](const std::vector<double>&) { return nan; }, 1, 0.0,
            ConstraintType::EqualTo, 1e-6);
        auto nan_le = std::make_shared<Constraint>(
            [nan](const std::vector<double>&) { return nan; }, 1, 0.0,
            ConstraintType::LesserThanOrEqualTo, 1e-6);
        auto nan_ge = std::make_shared<Constraint>(
            [nan](const std::vector<double>&) { return nan; }, 1, 0.0,
            ConstraintType::GreaterThanOrEqualTo, 1e-6);
        AugmentedLagrange al(obj, inner, {nan_eq, nan_le, nan_ge});
        al.max_iterations = 11;
        al.report_failure = false;
        al.compute_hessian = false;
        al.minimize();
        CHECK_EQ(al.lambda().size(), std::size_t{1});
        CHECK_EQ(al.mu().size(), std::size_t{1});
        CHECK_EQ(al.nu().size(), std::size_t{1});
        CHECK_TRUE(std::isnan(al.lambda()[0]));
        CHECK_TRUE(std::isnan(al.mu()[0]));
        CHECK_TRUE(std::isnan(al.nu()[0]));
    }

    // 8b. GoodnessOfFit::kolmogorov_smirnov propagates NaN instead of swallowing it.
    {
        Normal n(0.0, 1.0);
        double d = corehydro::numerics::data::GoodnessOfFit::kolmogorov_smirnov(
            {0.0, nan, 1.0}, n);
        CHECK_TRUE(std::isnan(d));
    }

    // 8c. Wilson score interval normal behavior remains intact.
    {
        auto ci = corehydro::numerics::data::wilson_score_interval(5.0, 10.0, 0.95);
        CHECK_TRUE(ci.first > 0.0 && ci.first < 0.5);
        CHECK_TRUE(ci.second > 0.5 && ci.second < 1.0);
    }
}

// 9. Runner & utility edge-case bugs
static void test_runner_and_utility_edge_cases() {
    // 9a. dist_runner.hpp: mvn_spec_string skips null Genz keys.
    {
        const std::string spec =
            R"({"family":"MultivariateNormal","mean":[0.0,1.0],)"
            R"("covariance":[[1.0,0.2],[0.2,1.0]],)"
            R"("seed":null,"max_evaluations":null,"abs_error":null,"rel_error":null})";
        auto marg = corehydro::numerics::distributions::support::run_mvdist(
            spec, "marginal", "[0]");
        CHECK_TRUE(!marg.spec.empty());
        auto cond = corehydro::numerics::distributions::support::run_mvdist(
            spec, "conditional", "[1, 0.5]");
        CHECK_TRUE(!cond.spec.empty());
    }

    // 9b. optimizer_runner.hpp: golden_section rejected as augmented_lagrange inner optimizer.
    {
        OptimCallbacks cbs;
        cbs.objective = [](const std::vector<double>& x) { return x[0] * x[0]; };
        cbs.constraints = {[](const std::vector<double>& x) { return x[0]; }};
        CHECK_THROWS_MSG(
            run_optimizer(
                R"({"method":"augmented_lagrange","initial":[1.0],"lower":[-5.0],"upper":[5.0],)"
                R"("inner":{"method":"golden_section"},)"
                R"("constraints":[{"type":"ge","value":0.5,"tolerance":1e-6}]})",
                cbs),
            "golden_section");
    }

    // 9c. SegmentedPowerFunction: kDoubleMachineEpsilon and inverse_function clamp.
    {
        corehydro::numerics::functions::SegmentedPowerFunction spf(1);
        auto min_params = spf.minimum_of_parameters();
        CHECK_EQ(min_params[2], kDoubleMachineEpsilon);
        spf.set_maximum(10.0);
        double x = spf.inverse_function(1e-300);
        CHECK_TRUE(x >= spf.minimum() && x <= spf.maximum());
        double x_hi = spf.inverse_function(1e300);
        CHECK_EQ(x_hi, spf.maximum());
    }

    // 9d. Powell: ibig == 0 guard prevents ximat[j][-1] heap underflow.
    {
        // Objective where initial point is higher than extrapolated point without any coordinate
        // direction improving (e.g. diagonal valley on a discrete grid / constant along axes).
        auto axial_flat = [](std::vector<double>& x) -> double {
            if (x[0] == 0.0 || x[1] == 0.0) return 1.0;
            return 1.0 - x[0] * x[1];
        };
        Powell p(axial_flat, 2, {0.0, 0.0}, {-1.0, -1.0}, {1.0, 1.0});
        p.max_iterations = 11;
        p.report_failure = false;
        p.compute_hessian = false;
        p.minimize();
        CHECK_EQ(p.best_parameter_set().values.size(), std::size_t{2});
    }
}

// 10. Track B UB/OOB safety guards (ElasticNetRegression, KernelDensity, AdaptiveGaussKronrod)
static void test_track_b_ub_guards() {
    // 10a. ElasticNetRegression: empty path in cross_validate throws std::out_of_range.
    {
        Matrix x(6, 2);
        Vector y(6);
        for (int i = 0; i < 6; ++i) {
            x(i, 0) = static_cast<double>(i + 1);
            x(i, 1) = static_cast<double>((i + 1) * (i + 1));
            y[i] = 2.0 * x(i, 0) - 0.5 * x(i, 1) + 1.0;
        }
        corehydro::numerics::machine_learning::ElasticNetRegression en(x, y);
        en.set_max_iterations(1);
        en.set_user_lambdas(std::vector<double>{1e-6});
        en.fit();
        CHECK_TRUE(en.lambdas().empty());
        CHECK_THROWS_MSG(en.cross_validate(3, 42), "empty");
    }

    // 10b. KernelDensity: huge bandwidth / tiny range throws std::overflow_error in mode().
    {
        std::vector<double> data = {1.0, 1.0 + 1e-12, 1.0 + 2e-12, 1.0 + 3e-12};
        KernelDensity kde(data, KernelType::Gaussian, 1e12);
        CHECK_THROWS_MSG(kde.mode(), "overflow");
    }

    // 10c. AdaptiveGaussKronrod: normal QAGS integration remains accurate and epsilon table
    //      stays guarded against OOB.
    {
        corehydro::numerics::math::integration::AdaptiveGaussKronrod agk(
            [](double x) { return std::sin(x); }, 0.0, kPi);
        agk.set_method(corehydro::numerics::math::integration::AdaptiveGaussKronrodMethod::Qags);
        agk.integrate();
        CHECK_NEAR(agk.result(), 2.0, 1e-8);
    }
}

int main() {
    test_tools_compensated_sum_and_nan_minmax();
    test_matrix_regularization_empty();
    test_cholesky_try_cholesky_wide_jitter_range();
    test_sce_mutating_objective_order();
    test_nan_safe_sorts();
    test_v230_optimizer_wiring();
    test_checked_int_conversions();
    test_nan_minmax_propagation();
    test_runner_and_utility_edge_cases();
    test_track_b_ub_guards();
    return chtest::summary("v016_safety_and_runners");
}
