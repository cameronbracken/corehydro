// Regression tests for PR 3 (zero-overlap C++ port parity fixes against
// Numerics v2.2.0 @ 7e8e8d1 and RMC-BestFit v2.0.0 @ c2e6192).
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/analyses/support/analysis_runner.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/models/model_spec.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/histogram.hpp"
#include "corehydro/numerics/data/hypothesis_tests.hpp"
#include "corehydro/numerics/data/multiple_grubbs_beck_test.hpp"
#include "corehydro/numerics/data/probability.hpp"
#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/triangular.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp"
#include "corehydro/numerics/distributions/weibull.hpp"
#include "corehydro/numerics/functions/complementary_log_log_link.hpp"
#include "corehydro/numerics/functions/composite_function.hpp"
#include "corehydro/numerics/functions/linear_function.hpp"
#include "corehydro/numerics/functions/logit_link.hpp"
#include "corehydro/numerics/functions/probit_link.hpp"
#include "corehydro/numerics/functions/univariate_function_factory.hpp"
#include "corehydro/numerics/machine_learning/supervised/decision_tree.hpp"
#include "corehydro/numerics/machine_learning/supervised/naive_bayes.hpp"
#include "corehydro/numerics/math/optimization/support/nelder_mead_solver.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_diagnostics.hpp"
#include "corehydro/numerics/support/toolbox_runner.hpp"

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
    }
}

void check_near(double actual, double expected, double tol, const char* expr, int line) {
    bool ok = std::isfinite(actual) && std::fabs(actual - expected) <= tol;
    if (ok) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "FAIL line " << line << ": " << expr << " (got " << actual << ", expected "
                  << expected << ", tol " << tol << ")\n";
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)
#define CHECK_NEAR(a, e, t) check_near((a), (e), (t), #a " ~= " #e, __LINE__)
#define CHECK_THROWS(stmt)                                                   \
    do {                                                                     \
        bool threw_ = false;                                                 \
        try {                                                                \
            stmt;                                                            \
        } catch (const std::exception&) {                                    \
            threw_ = true;                                                   \
        }                                                                    \
        check(threw_, "expected throw: " #stmt, __LINE__);                   \
    } while (false)

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// 1. probability.hpp: negative_joint_probability + [0, 1] clamps
void test_probability_parity() {
    using namespace corehydro::numerics::data::probability;
    CHECK_NEAR(negative_joint_probability({0.8, 0.9}), 0.7, 1e-12);
    CHECK_NEAR(negative_joint_probability({1.0, 1.0}), 1.0, 1e-12);
    CHECK_NEAR(negative_joint_probability({0.2, 0.3}), 0.0, 1e-12);
    CHECK_NEAR(negative_joint_probability({0.8, 0.9, 0.9}, {1, 1, 0}), 0.7, 1e-12);
    CHECK_NEAR(negative_joint_probability({0.8, 0.9}, {0, 0}), 1.0, 1e-12);
    CHECK_NEAR(negative_joint_probability({0.9, 0.9, 0.9}), 0.7, 1e-12);
    CHECK_NEAR(positively_dependent_union({1.5}), 1.0, 1e-12);
    CHECK_NEAR(positively_dependent_union({-0.5}), 0.0, 1e-12);
    CHECK_NEAR(negatively_dependent_union({1.5}), 1.0, 1e-12);
    CHECK_NEAR(negatively_dependent_union({-0.5}), 0.0, 1e-12);
    // 6-arg union_pcm clamp check (strong negative correlation where raw sum - joint > 1.0)
    Matrix2D corr{{1.0, -0.95}, {-0.95, 1.0}};
    double u = union_pcm({0.9, 0.9}, {2, 1}, {{1, 0}, {0, 1}, {1, 1}}, corr);
    CHECK(u >= 0.0 && u <= 1.0);
}

// 2. bootstrap_analysis.hpp: expected_probabilities with unsorted quantiles
void test_bootstrap_expected_probabilities_unsorted() {
    using namespace corehydro::numerics::distributions;
    Normal dist(100.0, 15.0);
    corehydro::numerics::BootstrapAnalysis ba(dist, ParameterEstimationMethod::MaximumLikelihood,
                                              40, 100, 42);

    std::vector<double> sorted_q{60.0, 80.0, 100.0, 120.0, 140.0};
    std::vector<double> unsorted_q{140.0, 60.0, 120.0, 80.0, 100.0};
    std::vector<double> probs{0.1, 0.5, 0.9};

    auto exp_sorted = ba.expected_probabilities(sorted_q, probs);
    auto exp_unsorted = ba.expected_probabilities(unsorted_q, probs);
    CHECK(exp_sorted.size() == exp_unsorted.size());
    for (std::size_t i = 0; i < exp_sorted.size(); ++i) {
        CHECK_NEAR(exp_unsorted[i], exp_sorted[i], 1e-12);
    }
    CHECK(exp_unsorted[0] < exp_unsorted[1] && exp_unsorted[1] < exp_unsorted[2]);
}

// 3. goodness_of_fit.hpp: double.Epsilon -> denorm_min() + chi_squared left-closed bins
void test_goodness_of_fit_parity() {
    using namespace corehydro::numerics::data;
    using namespace corehydro::numerics::distributions;
    std::vector<double> obs{1e-20, 2e-20, 3e-20, 4e-20};
    std::vector<double> mod{1.1e-20, 1.9e-20, 3.1e-20, 3.9e-20};

    CHECK(std::isfinite(GoodnessOfFit::mape(obs, mod)));
    CHECK(GoodnessOfFit::mape(obs, mod) < 10.0);
    CHECK(std::isfinite(GoodnessOfFit::smape(obs, mod)));
    CHECK(GoodnessOfFit::smape(obs, mod) < 10.0);
    CHECK(GoodnessOfFit::kling_gupta_efficiency(obs, mod) > 0.9);
    CHECK(GoodnessOfFit::kling_gupta_efficiency_mod(obs, mod) > 0.9);
    CHECK(GoodnessOfFit::volumetric_efficiency(obs, mod) > 0.9);

    // Exact interior bin boundary observation: compare GoodnessOfFit::chi_squared against
    // Histogram (left-closed [a, b)).
    // n = 8 -> Rice Rule: ceil(2 * 8^(1/3)) + 1 = ceil(4) + 1 = 5 bins on [0, 5] => width 1.0,
    // interior boundaries at 1.0, 2.0, 3.0, 4.0.
    std::vector<double> sample{0.0, 1.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0};
    Normal norm(2.5, 1.5);
    Histogram hist(sample);
    double expected_x2 = 0.0;
    for (int i = 0; i < hist.number_of_bins(); ++i) {
        auto b = hist.bin(i);
        double e = static_cast<double>(sample.size()) * (norm.cdf(b.upper_bound) - norm.cdf(b.lower_bound));
        double d = static_cast<double>(b.frequency) - e;
        expected_x2 += d * d / e;
    }
    CHECK_NEAR(GoodnessOfFit::chi_squared(sample, norm), expected_x2, 1e-12);
}

// 4. NaN propagation in links, MGBT, Exponential, NaiveBayes
void test_nan_propagation() {
    using namespace corehydro::numerics::functions;
    LogitLink logit;
    ProbitLink probit;
    ComplementaryLogLogLink cloglog;

    CHECK(std::isnan(logit.link(kNaN)));
    CHECK(std::isnan(logit.d_link(kNaN)));
    CHECK(std::isnan(probit.link(kNaN)));
    CHECK(std::isnan(probit.d_link(kNaN)));
    CHECK(std::isnan(cloglog.link(kNaN)));
    CHECK(std::isnan(cloglog.d_link(kNaN)));

    corehydro::numerics::distributions::Exponential exp_dist(0.0, 2.0);
    auto cm = exp_dist.conditional_moments(kNaN, 5.0);
    for (double m : cm) CHECK(std::isnan(m));

    // v2.3.0 parity with C# MultipleGrubbsBeckTest: AGK fails fast on a NaN integrand
    // (pvaluew[0] = NaN), so Step 2/3 skips i=1 and breaks at i=2, counting the NaN itself as
    // 1 low outlier; a NaN-free copy still returns 0.
    std::vector<double> floods{100.0, 110.0, 120.0, 130.0, 140.0, 150.0,
                               160.0, 170.0, 180.0, 190.0, 200.0, kNaN};
    int lo = corehydro::numerics::data::MultipleGrubbsBeckTest::function(floods);
    CHECK(lo == 1);
    std::vector<double> floods_clean{100.0, 110.0, 120.0, 130.0, 140.0, 150.0,
                                     160.0, 170.0, 180.0, 190.0, 200.0};
    CHECK(corehydro::numerics::data::MultipleGrubbsBeckTest::function(floods_clean) == 0);

    // NaiveBayes NaN propagation in variance clamp (>= 10 training points required)
    using namespace corehydro::numerics::machine_learning;
    corehydro::numerics::math::linalg::Matrix X(std::vector<std::vector<double>>{
        {1.0}, {2.0}, {3.0}, {4.0}, {kNaN}, {10.0}, {11.0}, {12.0}, {13.0}, {14.0}});
    corehydro::numerics::math::linalg::Vector y(
        std::vector<double>{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0});
    NaiveBayes nb(X, y);
    nb.train();
    CHECK(std::isnan(nb.standard_deviations()[0][0]));
}

// Non-cloneable custom function to test recursive_mutex & deterministic bypass in CompositeFunction
class NonCloneableLinear final : public corehydro::numerics::functions::IUnivariateFunction {
   public:
    NonCloneableLinear(double slope, bool deterministic)
        : slope_(slope), deterministic_(deterministic) {}

    std::unique_ptr<IUnivariateFunction> clone() const override { return nullptr; }
    int number_of_parameters() const override { return 1; }
    bool parameters_valid() const override { return true; }
    double minimum() const override { return -1e6; }
    void set_minimum(double) override {}
    double maximum() const override { return 1e6; }
    void set_maximum(double) override {}
    std::vector<double> minimum_of_parameters() const override { return {0.0}; }
    std::vector<double> maximum_of_parameters() const override { return {1e6}; }
    bool is_deterministic() const override { return deterministic_; }
    void set_is_deterministic(bool v) override { deterministic_ = v; }
    double confidence_level() const override { return level_; }
    void set_confidence_level(double v) override {
        ++confidence_mutations;
        level_ = v;
    }
    void set_parameters(const std::vector<double>&) override {}
    bool validate_parameters(const std::vector<double>&, bool) const override { return true; }
    double function(double x) const override {
        return slope_ * x + (deterministic_ ? 0.0 : (level_ - 0.5));
    }
    double inverse_function(double y) const override {
        return (y - (deterministic_ ? 0.0 : (level_ - 0.5))) / slope_;
    }

    int confidence_mutations = 0;

   private:
    double slope_;
    bool deterministic_;
    double level_ = 0.5;
};

// 5. composite_function.hpp: 4 fixes
void test_composite_function_parity() {
    using namespace corehydro::numerics::functions;

    // 5a. Trailing zero weight at confidence_level == 1.0
    {
        std::vector<std::unique_ptr<IUnivariateFunction>> children;
        auto c0 = std::make_unique<LinearFunction>(0.0, 1.0);
        auto c1 = std::make_unique<LinearFunction>(10.0, 1.0);
        auto c2 = std::make_unique<LinearFunction>(100.0, 1.0);
        children.push_back(std::move(c0));
        children.push_back(std::move(c1));
        children.push_back(std::move(c2));
        CompositeFunction comp(std::move(children), {0.4, 0.6, 0.0});
        comp.set_mode(CompositeFunctionMode::Mixture);
        comp.set_confidence_level(1.0);
        CHECK_NEAR(comp.function(5.0), 15.0, 1e-12);
        CHECK_NEAR(comp.inverse_function(15.0), 5.0, 1e-9);
    }

    // 5b. Nested non-cloneable CompositeFunction does not deadlock (recursive_mutex)
    {
        std::vector<std::unique_ptr<IUnivariateFunction>> inner_children;
        inner_children.push_back(std::make_unique<NonCloneableLinear>(2.0, false));
        auto inner = std::make_unique<CompositeFunction>(std::move(inner_children),
                                                         std::vector<double>{1.0});
        // Wrap inner in a non-cloneable proxy? Even simpler: inner itself fails clone()
        // because its child returns nullptr! Actually CompositeFunction::clone() throws when
        // a child returns nullptr — so let's make a non-cloneable outer child that calls an
        // inner CompositeFunction with a NonCloneableLinear child.
        struct NestedNonCloneable final : public IUnivariateFunction {
            std::unique_ptr<CompositeFunction> inner;
            explicit NestedNonCloneable(std::unique_ptr<CompositeFunction> in)
                : inner(std::move(in)) {}
            std::unique_ptr<IUnivariateFunction> clone() const override { return nullptr; }
            int number_of_parameters() const override { return 1; }
            bool parameters_valid() const override { return true; }
            double minimum() const override { return -1e6; }
            void set_minimum(double) override {}
            double maximum() const override { return 1e6; }
            void set_maximum(double) override {}
            std::vector<double> minimum_of_parameters() const override { return {0.0}; }
            std::vector<double> maximum_of_parameters() const override { return {1e6}; }
            bool is_deterministic() const override { return false; }
            void set_is_deterministic(bool) override {}
            double confidence_level() const override { return inner->confidence_level(); }
            void set_confidence_level(double v) override { inner->set_confidence_level(v); }
            void set_parameters(const std::vector<double>&) override {}
            bool validate_parameters(const std::vector<double>&, bool) const override { return true; }
            double function(double x) const override { return inner->function(x); }
            double inverse_function(double y) const override { return inner->inverse_function(y); }
        };
        std::vector<std::unique_ptr<IUnivariateFunction>> outer_children;
        outer_children.push_back(std::make_unique<NestedNonCloneable>(std::move(inner)));
        CompositeFunction outer(std::move(outer_children), {1.0});
        outer.set_confidence_level(0.75);
        CHECK_NEAR(outer.function(3.0), 6.25, 1e-12);
    }

    // 5c. Deterministic child bypasses locking/level mutation
    {
        auto det_raw = new NonCloneableLinear(3.0, true);
        std::vector<std::unique_ptr<IUnivariateFunction>> children;
        children.emplace_back(det_raw);
        children.push_back(std::make_unique<NonCloneableLinear>(1.0, false));
        CompositeFunction comp(std::move(children), {0.5, 0.5});
        comp.set_confidence_level(0.9);
        CHECK_NEAR(comp.function(2.0), 0.5 * 6.0 + 0.5 * 2.4, 1e-12);
        CHECK(det_raw->confidence_mutations == 0);
    }

    // 5d. inverse_function checks finite bracketing cleanly for out-of-range y
    {
        auto c0 = std::make_unique<LinearFunction>(0.0, 0.0);  // constant 0
        std::vector<std::unique_ptr<IUnivariateFunction>> children;
        children.push_back(std::move(c0));
        CompositeFunction comp(std::move(children), {1.0});
        CHECK_THROWS((void)comp.inverse_function(5.0));
    }
}

// 6. generalized_logistic.hpp: solve_for_kappa & direct_method_of_moments
void test_generalized_logistic_parity() {
    using namespace corehydro::numerics::distributions;
    GeneralizedLogistic gl;
    CHECK_NEAR(gl.solve_for_kappa(0.0), 0.0, 1e-15);
    CHECK(std::isnan(gl.solve_for_kappa(10.0)));
    CHECK(std::isnan(gl.solve_for_kappa(-10.0)));
    CHECK_THROWS((void)gl.solve_for_kappa(kNaN));

    double k = gl.solve_for_kappa(1.5);
    CHECK(std::isfinite(k) && std::fabs(k) < 1.0 / 3.0);
    CHECK_NEAR(GeneralizedLogistic(0.0, 1.0, k).skewness(), 1.5, 1e-6);

    auto p = gl.direct_method_of_moments({10.0, 2.0, 0.0});
    CHECK_NEAR(p[0], 10.0, 1e-12);
    CHECK_NEAR(p[1], 2.0 * std::sqrt(3.0) / 3.14159265358979323846, 1e-12);
    CHECK_NEAR(p[2], 0.0, 1e-15);
}

// 7. ln_normal.hpp: clamped physical moments flag, parameters_from_moments, indirect validation
void test_ln_normal_parity() {
    using namespace corehydro::numerics::distributions;
    LnNormal ln;
    ln.set_parameters(10.0, 1e-20);  // triggers sigma clamp to 1e-16
    // Physical moments flag must NOT remain true when sigma was clamped.
    CHECK(ln.standard_deviation() > 1e-16);

    auto p = ln.parameters_from_moments({10.0, 3.0});
    CHECK_NEAR(p[0], 10.0, 1e-12);
    CHECK_NEAR(p[1], 3.0, 1e-12);
    CHECK_THROWS((void)ln.parameters_from_moments({10.0, -1.0}));
    CHECK_THROWS((void)LnNormal::indirect_mom({1.0, 2.0, 0.0, 4.0}));
    CHECK_THROWS((void)ln.indirect_lmom({1.0, -2.0, 3.0, 4.0}));
}

// 8. weibull.hpp: overflow & cancellation-safe moments
void test_weibull_parity() {
    using namespace corehydro::numerics::distributions;
    Weibull w_high_shape(10.0, 1000.0);
    CHECK(std::isfinite(w_high_shape.mean()));
    CHECK(std::isfinite(w_high_shape.standard_deviation()) && w_high_shape.standard_deviation() > 0.0);
    CHECK(std::isfinite(w_high_shape.skewness()));
    CHECK(std::isfinite(w_high_shape.kurtosis()));

    Weibull w_huge_scale(1e200, 2.0);
    CHECK(std::isfinite(w_huge_scale.mean()));
    CHECK(std::isfinite(w_huge_scale.standard_deviation()));
    CHECK_NEAR(w_huge_scale.standard_deviation() / 1e200,
               Weibull(1.0, 2.0).standard_deviation(), 1e-12);
}

// 9. triangular.hpp: 1e-15 degenerate threshold
void test_triangular_parity() {
    using namespace corehydro::numerics::distributions;
    Triangular t(1.0, 1.0 + 1e-6, 1.0 + 2e-6);
    CHECK_NEAR(t.pdf(1.0 + 1e-6), 1e6, 1e-3);
    CHECK_NEAR(t.cdf(1.0 + 1e-6), 0.5, 1e-9);
    CHECK_NEAR(t.inverse_cdf(0.5), 1.0 + 1e-6, 1e-12);
    Triangular t0(0.0, 1e-6, 2e-6);
    CHECK_NEAR(t0.cdf(1e-6), 0.5, 1e-12);
}

// 10. decision_tree.hpp: internal 4-arg ctor with seed == 0 is deterministic
void test_decision_tree_seed_zero() {
    using namespace corehydro::numerics::machine_learning;
    auto X = std::make_shared<corehydro::numerics::math::linalg::Matrix>(
        std::vector<std::vector<double>>{
            {1.0, 5.0}, {2.0, 4.0}, {3.0, 3.0}, {4.0, 2.0}, {5.0, 1.0},
            {6.0, 6.0}, {7.0, 5.0}, {8.0, 4.0}, {9.0, 3.0}, {10.0, 2.0},
            {11.0, 1.0}, {12.0, 0.0}});
    auto y = std::make_shared<corehydro::numerics::math::linalg::Vector>(
        std::vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
    std::vector<int> idx{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    DecisionTree t1(X, y, idx, 0);
    DecisionTree t2(X, y, idx, 0);
    t1.set_features(1);
    t2.set_features(1);
    t1.train();
    t2.train();
    auto p1 = t1.predict(*X);
    auto p2 = t2.predict(*X);
    CHECK(p1.has_value() && p2.has_value() && p1->size() == p2->size());
    for (std::size_t i = 0; i < p1->size(); ++i) CHECK_NEAR((*p1)[i], (*p2)[i], 1e-15);
}

// 11. nelder_mead_solver.hpp: cancel, budget, iterations, status
void test_nelder_mead_solver_parity() {
    using namespace corehydro::numerics::math::optimization;
    auto rosenbrock = [](const std::vector<double>& x) {
        double a = 1.0 - x[0];
        double b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    NelderMeadSolver solver(rosenbrock, 2, {-1.2, 1.0}, {-5.0, -5.0}, {5.0, 5.0});
    solver.max_function_evaluations = 15;
    solver.report_failure = false;
    solver.minimize();
    CHECK(solver.function_evaluations() <= 15);
    CHECK(solver.iterations() > 0);
    CHECK(solver.status() == OptimizationStatus::MaximumFunctionEvaluationsReached);
}

// 12. bayesian_analysis.hpp: set_type updates sampler-specific defaults
void test_bayesian_analysis_set_type() {
    using namespace corehydro::models;
    using namespace corehydro::estimation;
    auto dist = std::make_unique<corehydro::numerics::distributions::Normal>(10.0, 2.0);
    UnivariateDistributionModel model(std::move(dist),
                                      {8.0, 9.0, 10.0, 11.0, 12.0, 9.5, 10.5, 11.5});
    BayesianAnalysis ba(model, SamplerType::DEMCzs);
    ba.set_type(SamplerType::ARWMH);
    CHECK_NEAR(ba.scale(), 2.38 * 2.38 / 2.0, 1e-12);
    CHECK(ba.number_of_chains() == 4);

    ba.set_type(SamplerType::NUTS);
    CHECK(ba.thinning_interval() == 1);
    CHECK(ba.number_of_chains() == 4);
}

// 13. analysis_runner.hpp: explicit warmup_iterations, iterations < 100, typo throws
void test_analysis_runner_parity() {
    using namespace corehydro::models;
    using namespace corehydro::estimation;
    using namespace corehydro::analyses::support;

    auto dist = std::make_unique<corehydro::numerics::distributions::Normal>(10.0, 2.0);
    UnivariateDistributionModel model(std::move(dist),
                                      {8.0, 9.0, 10.0, 11.0, 12.0, 9.5, 10.5, 11.5});
    BayesianAnalysis ba(model, SamplerType::DEMCzs);
    auto c1 = spec::parse_json(R"({"sampler":"DEMCzs","iterations":200,"warmup_iterations":75})");
    apply_runner_bayes_knobs(ba, c1);
    CHECK(ba.iterations() == 200);
    CHECK(ba.warmup_iterations() == 75);

    auto c2 = spec::parse_json(R"({"sampler":"DEMCzs","iterations":40})");
    apply_runner_bayes_knobs(ba, c2);
    CHECK(ba.iterations() == 40);
    CHECK(ba.warmup_iterations() < ba.iterations());

    // Unknown composite_type / average_method throw instead of silently falling back
    auto bad_ct = spec::parse_json(
        R"({"model":{"families":["Normal","Gumbel"],"dataset":"d"},"composite_type":"Typo"})");
    auto ds = spec::parse_json(R"({"d":[10,12,14,15,16,18,20,22,24,26]})");
    CHECK_THROWS((void)run_composite(bad_ct, ds));

    auto bad_am = spec::parse_json(
        R"({"model":{"families":["Normal","Gumbel"],"dataset":"d"},"average_method":"Typo"})");
    CHECK_THROWS((void)run_composite(bad_am, ds));
}

// 14. model_spec.hpp: parameter override sync, ARIMAX ordering + trend typo, SpatialGEV flags,
//     Bivariate PseudoLikelihood ordering
void test_model_spec_parity() {
    using namespace corehydro::models;

    // 14a. Per-parameter `value` override syncs into wrapped distribution
    {
        auto m = spec::build_model_from_json(
            R"({"type":"univariate_distribution","family":"Normal","dataset":"d",
                "parameters":[{"index":0,"value":42.5}]})",
            {10.0, 12.0, 14.0, 16.0, 18.0, 20.0});
        auto* um = dynamic_cast<UnivariateDistributionModel*>(m.get());
        CHECK(um != nullptr);
        CHECK_NEAR(um->distribution().get_parameters()[0], 42.5, 1e-12);
    }

    // 14b. ARIMAX unknown trend throws; transform applied after orders
    {
        std::vector<double> series;
        for (int i = 0; i < 40; ++i) series.push_back(10.0 + 0.5 * i + std::sin(i * 0.4));
        CHECK_THROWS((void)spec::build_model_from_json(
            R"({"type":"time_series","subtype":"arimax","dataset":"s",
                "orders":{"p":2,"d":1,"q":0,"b":0},"trend":"Linera"})",
            series));

        auto m_spec = spec::build_model_from_json(
            R"({"type":"time_series","subtype":"arimax","dataset":"s",
                "orders":{"p":2,"d":1,"q":0,"b":0},"transform":"Logarithmic"})",
            series);
        auto ts = spec::build_time_series(spec::parse_json("{}"), series);
        ARIMAX m_manual(ts);
        m_manual.set_ar_order_p(2);
        m_manual.set_diff_order_d(1);
        m_manual.set_ma_order_q(0);
        m_manual.set_x_order_b(0);
        m_manual.set_transform_type(Transform::Logarithmic);

        auto vals = m_manual.parameter_values();
        std::vector<double> vals1 = vals;
        std::vector<double> vals2 = vals;
        CHECK_NEAR(m_spec->data_log_likelihood(vals1), m_manual.data_log_likelihood(vals2), 1e-10);
    }

    // 14c. SpatialGEV flags: log-link false updates bounds; copula/errors create valid model
    {
        auto m_lin = spec::build_model_from_json(
            R"({"type":"spatial_gev",
                "at_site_data":[[100,110],[120,130],[140,150],[160,170],[180,190]],
                "coordinates":[[0,0],[1,1]],
                "use_log_link_for_location":false,
                "use_log_link_for_scale":false})",
            {});
        CHECK(m_lin->validate().is_valid);
        // Identity-link location intercept should be around ~145, not log(145) ~ 4.97
        CHECK(m_lin->parameters()[0].value() > 50.0);

        auto m_cop = spec::build_model_from_json(
            R"({"type":"spatial_gev",
                "at_site_data":[[100,110],[120,130],[140,150],[160,170],[180,190]],
                "coordinates":[[0,0],[1,1]],
                "use_copula_dependence":true,
                "use_location_errors":true})",
            {});
        CHECK(m_cop->validate().is_valid);
        CHECK(m_cop->number_of_parameters() > 3);
    }

    // 14d. Bivariate PseudoLikelihood sets method before copula type
    {
        auto m = spec::build_model_from_json(
            R"({"type":"bivariate","copula":"Normal","estimation_method":"PseudoLikelihood",
                "marginal_x":{"family":"Normal","data":[10,12,14,16,18,20],"parameter_values":[15,3.5]},
                "marginal_y":{"family":"Normal","data":[11,13,15,17,19,21],"parameter_values":[16,3.5]}})",
            {});
        auto* bm = dynamic_cast<BivariateDistribution*>(m.get());
        CHECK(bm != nullptr);
        CHECK(bm->copula_estimation_method() ==
              corehydro::numerics::distributions::copulas::CopulaEstimationMethod::PseudoLikelihood);
        CHECK(bm->validate().is_valid);
    }
}

// 15. mcmc_diagnostics banker's rounding & hypothesis_tests mann_whitney_test tolerance ties
void test_misc_parity() {
    using namespace corehydro::numerics::sampling::mcmc;
    int n = minimum_sample_size(0.9, 0.01, 0.95);
    CHECK(n == 3500 || n == 3400);  // standard value is 3500 (3457.3 -> 3500)
    CHECK(n == 3500);

    // Mann-Whitney tolerance ties: perturbing a duplicate by 1e-17 (within 1.11e-16) should match
    // exact tie p-value.
    std::vector<double> s1{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0};
    std::vector<double> s2_exact{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 12.0};
    std::vector<double> s2_near = s2_exact;
    s2_near[0] += 1e-17;  // within kDoubleMachineEpsilon (~1.11e-16)
    double p_exact = corehydro::numerics::data::hypothesis_tests::mann_whitney_test(s1, s2_exact);
    double p_near = corehydro::numerics::data::hypothesis_tests::mann_whitney_test(s1, s2_near);
    CHECK_NEAR(p_near, p_exact, 1e-15);
}

// 16. toolbox/functions.hpp: confidence_level cannot bypass sigma > 0 validation on spec
void test_functions_toolbox_parity() {
    using namespace corehydro::numerics::support;
    CHECK_THROWS((void)run_toolbox(
        "functions", "evaluate", {{1.0}},
        R"({"spec":{"type":"linear","parameters":[0,1,0]},"confidence_level":0.5})"));
}

}  // namespace

int main() {
    test_probability_parity();
    test_bootstrap_expected_probabilities_unsorted();
    test_goodness_of_fit_parity();
    test_nan_propagation();
    test_composite_function_parity();
    test_generalized_logistic_parity();
    test_ln_normal_parity();
    test_weibull_parity();
    test_triangular_parity();
    test_decision_tree_seed_zero();
    test_nelder_mead_solver_parity();
    test_bayesian_analysis_set_type();
    test_analysis_runner_parity();
    test_model_spec_parity();
    test_misc_parity();
    test_functions_toolbox_parity();

    std::cout << "test_port_parity: " << g_passed << " passed, " << g_failed << " failed\n";
    return g_failed == 0 ? 0 : 1;
}
