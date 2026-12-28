// Regression tests for PR 1: C++ memory safety, undefined behavior, lifetime,
// NaN-safe sorting, and json_lite locale/nesting/non-finite hardening.
#include <clocale>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "check.hpp"
#include "corehydro/analyses/bivariate/coincident_frequency_analysis.hpp"
#include "corehydro/analyses/support/analysis_runner.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/estimation/generalized_method_of_moments.hpp"
#include "corehydro/estimation/maximum_a_posteriori.hpp"
#include "corehydro/estimation/maximum_likelihood.hpp"
#include "corehydro/estimation/support/fit_runner.hpp"
#include "corehydro/models/json_lite.hpp"
#include "corehydro/models/model_spec.hpp"
#include "corehydro/models/time_series/arima.hpp"
#include "corehydro/models/time_series/auto_regressive.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/hypothesis_tests.hpp"
#include "corehydro/numerics/data/interpolation/cubic_spline.hpp"
#include "corehydro/numerics/data/interpolation/polynomial.hpp"
#include "corehydro/numerics/data/paired_data/ordered_paired_data.hpp"
#include "corehydro/numerics/data/paired_data/uncertain_ordered_paired_data.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/data/time_series/support/date_time.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/distributions/binomial.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/copulas/base/bivariate_copula_estimation.hpp"
#include "corehydro/numerics/distributions/copulas/clayton_copula.hpp"
#include "corehydro/numerics/distributions/copulas/normal_copula.hpp"
#include "corehydro/numerics/distributions/copulas/student_t_copula.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/inverse_chi_squared.hpp"
#include "corehydro/numerics/distributions/kappa_four.hpp"
#include "corehydro/numerics/distributions/multivariate/bivariate_empirical.hpp"
#include "corehydro/numerics/distributions/multivariate/dirichlet.hpp"
#include "corehydro/numerics/distributions/multivariate/multinomial.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_student_t.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/poisson.hpp"
#include "corehydro/numerics/distributions/support/dist_runner.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp"
#include "corehydro/numerics/functions/linear_function.hpp"
#include "corehydro/numerics/functions/power_function.hpp"
#include "corehydro/numerics/machine_learning/supervised/decision_tree.hpp"
#include "corehydro/numerics/machine_learning/supervised/k_nearest_neighbors.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/gaussian_mixture_model.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/k_means.hpp"
#include "corehydro/numerics/math/integration/vegas.hpp"
#include "corehydro/numerics/math/linalg/gauss_jordan_elimination.hpp"
#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/singular_value_decomposition.hpp"
#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/sampling/mcmc/hmc.hpp"
#include "corehydro/numerics/sampling/mcmc/nuts.hpp"
#include "corehydro/numerics/sampling/mcmc/snis.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_diagnostics.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/sobol.hpp"
#include "corehydro/numerics/support/toolbox_runner.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
using namespace corehydro::numerics::distributions::copulas;
using namespace corehydro::numerics::math::linalg;
namespace spec = corehydro::models::spec;

static void test_json_lite_hardening() {
    // Nesting depth cap prevents stack overflow.
    std::string deep(1000, '[');
    deep.append(1000, ']');
    CHECK_THROWS_MSG(spec::parse_json(deep), "depth");

    // Non-RFC numbers and overflow rejected (including libstdc++ DBL_MAX-clamped overflow).
    CHECK_THROWS(spec::parse_json("+1"));
    CHECK_THROWS(spec::parse_json(".5"));
    CHECK_THROWS(spec::parse_json("1."));
    CHECK_THROWS(spec::parse_json("007"));
    CHECK_THROWS(spec::parse_json("1e999"));
    CHECK_THROWS(spec::parse_json("-1e999"));
    CHECK_THROWS(spec::parse_json("1e309"));

    // Exact DBL_MAX, subnormals, and underflow-to-zero succeed portably across STLs.
    CHECK_EQ(spec::parse_json("1.7976931348623157e308").as_double(),
             std::numeric_limits<double>::max());
    const auto sub = spec::parse_json("4.9406564584124654e-324");
    CHECK_TRUE(sub.as_double() > 0.0);
    CHECK_EQ(spec::parse_json("1e-999").as_double(), 0.0);

    // Out-of-range int rejected (no UB cast).
    CHECK_THROWS(spec::parse_json("1e20").as_int());

    // Explicit JSON null falls back to default in value_or.
    const auto obj = spec::parse_json(R"({"a": null, "b": 7})");
    CHECK_EQ(obj.value_or("a", 42), 42);
    CHECK_EQ(obj.value_or("a", "fallback"), std::string("fallback"));
    CHECK_EQ(obj.value_or("b", 0), 7);

    // Surrogate pairs decode to UTF-8; lone surrogates fail.
    const auto emoji = spec::parse_json(R"("\uD83D\uDE00")");
    CHECK_EQ(emoji.as_string(), std::string("\xF0\x9F\x98\x80"));
    CHECK_THROWS(spec::parse_json(R"("\uD83D")"));

    // Non-finite numbers serialize as valid RFC 8259 null in fitted_spec.
    const auto model_obj = spec::parse_json(R"({"family":"Normal"})");
    const std::string fs = corehydro::estimation::support::fitted_spec(
        model_obj, {1.5, std::numeric_limits<double>::quiet_NaN()});
    const auto reparsed = spec::parse_json(fs);
    CHECK_NEAR(reparsed.at("parameter_values").items()[0].as_double(), 1.5, 1e-15);
    CHECK_TRUE(reparsed.at("parameter_values").items()[1].is_null());

    // Locale independence if a comma-decimal locale is installed.
    const char* prev = std::setlocale(LC_NUMERIC, nullptr);
    std::string saved = prev ? prev : "C";
    if (std::setlocale(LC_NUMERIC, "de_DE.UTF-8") != nullptr ||
        std::setlocale(LC_NUMERIC, "fr_FR.UTF-8") != nullptr) {
        const auto parsed = spec::parse_json(R"({"x": 1.5, "y": -2.25e-3})");
        CHECK_NEAR(parsed.at("x").as_double(), 1.5, 1e-15);
        CHECK_NEAR(parsed.at("y").as_double(), -2.25e-3, 1e-18);
        const std::string out = spec::to_json_string(parsed);
        CHECK_TRUE(out.find("1.5") != std::string::npos);
        CHECK_TRUE(out.find("1,5") == std::string::npos);
        std::setlocale(LC_NUMERIC, saved.c_str());
    }
}

static void test_time_series_and_datetime_safety() {
    using corehydro::numerics::data::DateTime;
    using corehydro::numerics::data::TimeInterval;
    using corehydro::numerics::data::TimeSeries;

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    CHECK_THROWS(DateTime::from_unix_seconds(nan));
    CHECK_THROWS(DateTime::from_unix_seconds(inf));
    CHECK_THROWS(DateTime::from_unix_seconds(-inf));
    CHECK_THROWS(DateTime::from_unix_seconds(1e15));
    CHECK_THROWS(DateTime::from_unix_seconds(-1e15));

    // Irregular/monthly convert_time_interval must return nullopt without NaN->int UB.
    TimeSeries monthly(TimeInterval::OneMonth, DateTime(2020, 1, 1),
                       std::vector<double>{1.0, 2.0, 3.0});
    CHECK_TRUE(!monthly.convert_time_interval(TimeInterval::OneDay).has_value());

    TimeSeries daily(TimeInterval::OneDay, DateTime(2020, 1, 1),
                     std::vector<double>{1.0, 2.0, 3.0, 4.0});
    CHECK_THROWS(daily.difference(-1, 1));
    CHECK_THROWS(daily.resample_with_block_bootstrap(5, 0, 1));
    CHECK_THROWS(daily.resample_with_block_bootstrap(5, -2, 1));

    TimeSeries empty_ts(TimeInterval::OneDay);
    CHECK_THROWS(empty_ts.summary_hypothesis_test());

    // Monthly percentiles with NaNs must not invoke std::sort UB.
    std::vector<double> vals(25, 1.0);
    vals[0] = nan;
    vals[7] = nan;
    vals[19] = nan;
    TimeSeries with_nans(TimeInterval::OneDay, DateTime(2020, 1, 1), vals);
    auto mp = with_nans.monthly_percentiles({0.5});
    CHECK_EQ(mp.size(), std::size_t{12});
}

static void test_mcmc_and_diagnostics_safety() {
    using namespace corehydro::numerics::sampling::mcmc;

    // Chain lengths 6, 7, 8, 9 split to n = 3, 4: must not underflow n - 5.
    for (int len : {6, 7, 8, 9}) {
        std::vector<double> chain;
        for (int i = 0; i < len; ++i) chain.push_back(static_cast<double>(i) + 0.5);
        double ess = effective_sample_size(chain);
        CHECK_TRUE(std::isfinite(ess) && ess > 0.0);
    }

    // SNIS on flat likelihood with iterations == output_length must not underflow idx = -1.
    std::vector<std::shared_ptr<UnivariateDistributionBase>> priors = {
        std::make_shared<Normal>(0.0, 1.0)};
    SNIS snis(priors, [](const std::vector<double>&) { return 0.0; });
    snis.initialize = MCMCSampler::InitializationType::Randomize;
    snis.set_number_of_chains(1);
    snis.set_warmup_iterations(0);
    snis.set_iterations(100);
    snis.output_length = 100;
    snis.set_prng_seed(42);
    snis.sample();
    CHECK_EQ(snis.output().size(), std::size_t{1});
    CHECK_EQ(snis.output()[0].size(), std::size_t{100});

    // Unseeded UserDefined initialization must throw instead of calling back() on empty chain.
    HMC unseeded(priors, [](const std::vector<double>& x) { return -0.5 * x[0] * x[0]; });
    unseeded.initialize = MCMCSampler::InitializationType::UserDefined;
    unseeded.set_number_of_chains(1);
    unseeded.set_iterations(100);
    unseeded.set_warmup_iterations(50);
    unseeded.set_thinning_interval(1);
    unseeded.output_length = 100;
    CHECK_THROWS(unseeded.sample());

    // HMC/NUTS short mass vector must not OOB in ctor (must throw cleanly on sample()).
    HMC hmc(priors, [](const std::vector<double>&) { return 0.0; }, Vector(0));
    CHECK_THROWS(hmc.sample());
    NUTS nuts(priors, [](const std::vector<double>&) { return 0.0; }, Vector(0));
    CHECK_THROWS(nuts.sample());

    // NUTS malformed gradient length must throw rather than OOB in leapfrog_in_place.
    NUTS nuts_bad_grad(
        priors, [](const std::vector<double>&) { return 0.0; }, std::nullopt, 0.1, 3,
        [](const std::vector<double>&) { return Vector(0); });
    nuts_bad_grad.initialize = MCMCSampler::InitializationType::Randomize;
    nuts_bad_grad.set_number_of_chains(1);
    nuts_bad_grad.set_iterations(100);
    nuts_bad_grad.set_warmup_iterations(50);
    nuts_bad_grad.set_thinning_interval(1);
    nuts_bad_grad.output_length = 100;
    CHECK_THROWS(nuts_bad_grad.sample());

    // Moving a default-gradient HMC or NUTS must not dangle `this` (no UAF under ASan).
    auto make_moved_hmc = [&]() {
        HMC tmp(priors, [](const std::vector<double>& x) { return -0.5 * x[0] * x[0]; });
        tmp.initialize = MCMCSampler::InitializationType::Randomize;
        tmp.set_number_of_chains(1);
        tmp.set_initial_iterations(2);
        tmp.set_iterations(100);
        tmp.set_warmup_iterations(50);
        tmp.set_thinning_interval(1);
        tmp.output_length = 100;
        tmp.set_steps(2);
        tmp.set_prng_seed(42);
        HMC moved(std::move(tmp));
        return moved;
    };
    HMC moved_hmc = make_moved_hmc();
    moved_hmc.sample();
    CHECK_EQ(moved_hmc.output()[0].size(), std::size_t{100});

    auto make_moved_nuts = [&]() {
        NUTS tmp(priors, [](const std::vector<double>& x) { return -0.5 * x[0] * x[0]; });
        tmp.initialize = MCMCSampler::InitializationType::Randomize;
        tmp.set_number_of_chains(1);
        tmp.set_initial_iterations(2);
        tmp.set_iterations(100);
        tmp.set_warmup_iterations(50);
        tmp.set_thinning_interval(1);
        tmp.output_length = 100;
        tmp.set_max_tree_depth(3);
        tmp.set_prng_seed(42);
        NUTS moved(std::move(tmp));
        return moved;
    };
    NUTS moved_nuts = make_moved_nuts();
    moved_nuts.sample();
    CHECK_EQ(moved_nuts.output()[0].size(), std::size_t{100});

    // Static checks: self-capturing estimators are non-copyable & non-movable.
    static_assert(!std::is_move_constructible_v<corehydro::estimation::MaximumLikelihood>);
    static_assert(!std::is_move_constructible_v<corehydro::estimation::MaximumAPosteriori>);
    static_assert(!std::is_move_constructible_v<corehydro::estimation::BayesianAnalysis>);
    static_assert(!std::is_move_constructible_v<corehydro::estimation::GeneralizedMethodOfMoments>);
    CHECK_TRUE(true);
}

static void test_distributions_and_copulas_safety() {
    using namespace corehydro::numerics::distributions::support;

    // Copula missing/short parameter specs must throw rather than OOB read.
    CHECK_THROWS(run_copula(R"({"family":"StudentT","theta":0.5})", "pdf", "[0.5, 0.5]"));
    ClaytonCopula clay;
    CHECK_THROWS(clay.set_copula_parameters({}));
    NormalCopula ncop;
    CHECK_THROWS(ncop.set_copula_parameters({}));
    StudentTCopula tcop;
    CHECK_THROWS(tcop.set_copula_parameters({0.5}));

    // Copula MLE mismatched sample sizes must throw rather than heap overflow.
    ClaytonCopula fit_cop;
    fit_cop.marginal_distribution_x = std::make_unique<Normal>(0.0, 1.0);
    fit_cop.marginal_distribution_y = std::make_unique<Normal>(0.0, 1.0);
    CHECK_THROWS(estimate(fit_cop, {1.0, 2.0, 3.0, 4.0, 5.0}, {1.0, 2.0, 3.0},
                          CopulaEstimationMethod::FullLikelihood));

    // Flat distributions short parameters must throw rather than OOB read.
    CHECK_THROWS(run_dist(R"({"family":"Normal","parameters":[0.0]})", "pdf", "[0.0]"));
    CHECK_THROWS(run_dist(R"({"family":"KappaFour","parameters":[1.0,2.0]})", "pdf", "[0.0]"));
    KappaFour k4;
    CHECK_THROWS(k4.set_parameters({1.0, 2.0}));

    // MultivariateNormal dimension checks & zero dimension.
    CHECK_THROWS(MultivariateNormal(0));
    MultivariateNormal mvn3(3);
    CHECK_THROWS(mvn3.cdf({0.0, 0.0, 0.0, 0.0}));
    CHECK_THROWS(mvn3.cdf({0.0, 0.0}));
    CHECK_THROWS(mvn3.interval({0.0, 0.0}, {1.0, 1.0, 1.0}));
    CHECK_THROWS(mvn3.inverse_cdf({0.5, 0.5}));

    BivariateEmpirical be;
    CHECK_THROWS(be.pdf({0.5}));
    CHECK_THROWS(be.cdf({0.5}));

    // Multinomial NaN and int overflow guards.
    Multinomial mult(1, {0.5, 0.5});
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK_TRUE(std::isinf(mult.log_pmf({nan, 1.0})) && mult.log_pmf({nan, 1.0}) < 0.0);
    Multinomial mult10(10, {0.3, 0.3, 0.4});
    CHECK_TRUE(std::isinf(mult10.log_pmf({2e9, 2e9, 294967306.0})));

    // Discrete distribution int-range casts must not UB.
    ChiSquared chi;
    chi.set_parameters(3e9);
    CHECK_TRUE(!chi.parameters_valid());
    InverseChiSquared ichi;
    ichi.set_parameters(3e9, 1.0);
    CHECK_TRUE(!ichi.parameters_valid());
    Binomial bin;
    bin.set_parameters({0.5, 3e9});
    CHECK_TRUE(!bin.parameters_valid());
    Poisson pois(1.0);
    CHECK_EQ(pois.pdf(std::numeric_limits<double>::infinity()), 0.0);
    CHECK_EQ(pois.cdf(std::numeric_limits<double>::infinity()), 1.0);
    CHECK_NEAR(pois.pdf(3e9), 0.0, 1e-15);
    CHECK_THROWS(pois.inverse_cdf(nan));

    // Negative sample size must throw rather than wrap size_t.
    Normal n01(0.0, 1.0);
    CHECK_THROWS(n01.generate_random_values(-1, 1));
    CHECK_THROWS(mvn3.generate_random_values(-1, 1));
    CHECK_THROWS(clay.generate_random_values(-1, 1));

    // Empty EmpiricalDistribution must throw cleanly on minimum()/maximum().
    EmpiricalDistribution emp({}, {});
    CHECK_THROWS(emp.minimum());
    CHECK_THROWS(emp.maximum());

    // Temporary BootstrapAnalysis::estimate() keeps parent_distribution alive.
    Normal parent(10.0, 2.0);
    auto boot_res =
        BootstrapAnalysis(parent, ParameterEstimationMethod::MaximumLikelihood, 20, 100, 42)
            .estimate({0.5, 0.9});
    CHECK_TRUE(boot_res.parent_distribution != nullptr);
    CHECK_NEAR(boot_res.parent_distribution->mean(), 10.0, 1e-12);
}

static void test_linalg_data_ml_and_models_safety() {
    // Matrix / LU / SVD / GaussJordan / Evaluate / Sobol / MersenneTwister bounds.
    CHECK_THROWS(Matrix(-2, 2));
    CHECK_THROWS(Matrix(-2, -2, {1.0, 2.0, 3.0, 4.0}));

    Matrix tall(3, 2, {1.0, 0.0, 0.0, 1.0, 1.0, 1.0});
    CHECK_THROWS(LUDecomposition(tall));
    LUDecomposition lu(Matrix(2, 2, {2.0, 0.0, 0.0, 4.0}));
    Matrix rhs(2, 3, {2.0, 4.0, 6.0, 8.0, 12.0, 16.0});
    Matrix sol = lu.solve(rhs);
    CHECK_EQ(sol.number_of_rows(), 2);
    CHECK_EQ(sol.number_of_columns(), 3);
    CHECK_NEAR(sol(0, 2), 3.0, 1e-12);
    CHECK_NEAR(sol(1, 2), 4.0, 1e-12);

    SingularValueDecomposition svd(tall);
    CHECK_THROWS(svd.solve(Matrix(2, 2, {1.0, 0.0, 0.0, 1.0})));
    Matrix svd_sol = svd.solve(Matrix(3, 2, {1.0, 2.0, 1.0, 2.0, 2.0, 4.0}));
    CHECK_EQ(svd_sol.number_of_rows(), 2);
    CHECK_EQ(svd_sol.number_of_columns(), 2);
    CHECK_NEAR(svd_sol(0, 0), 1.0, 1e-10);

    Matrix gja(2, 3);
    Matrix gjb(2, 1);
    CHECK_THROWS(gauss_jordan_solve(gja, gjb));

    CHECK_THROWS(math::special::evaluate_polynomial({}, 1.0));
    CHECK_THROWS(math::special::evaluate_polynomial_rev({}, 1.0));
    CHECK_THROWS(math::special::evaluate_polynomial_rev_1({}, 1.0));

    CHECK_THROWS(sampling::SobolSequence(-1));
    sampling::SobolSequence sob(1);
    CHECK_THROWS(sob.skip_to(-1));

    CHECK_THROWS(sampling::MersenneTwister(std::vector<std::uint32_t>{}));

    // Vegas all-zero integrand must not hit refine_grid OOB.
    math::integration::Vegas vegas(
        [](const std::vector<double>&, double) { return 0.0; }, 1, {0.0}, {1.0});
    vegas.use_sobol_sequence = false;
    vegas.random = sampling::MersenneTwister(42);
    vegas.independent_evaluations = 2;
    vegas.function_calls = 50;
    vegas.integrate();
    CHECK_EQ(vegas.result(), 0.0);

    // Paired data / interpolation / functions / GOF / HypothesisTests / ML guards.
    using namespace corehydro::numerics::data;
    CHECK_THROWS(paired_data::OrderedPairedData({1.0, 2.0}, {1.0}, true, SortOrder::Ascending, true,
                                                SortOrder::Ascending));
    paired_data::OrderedPairedData opd({1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}, true, SortOrder::Ascending,
                                       true, SortOrder::Ascending);
    opd.remove_range(0, -1);  // no-op, not UB
    CHECK_EQ(opd.count(), 3);
    CHECK_THROWS(Polynomial(-1, {0.0, 1.0}, {0.0, 1.0}));

    functions::LinearFunction lf;
    CHECK_THROWS(lf.set_parameters({1.0}));
    functions::PowerFunction pf;
    CHECK_THROWS(pf.set_parameters({1.0, 2.0}));

    CHECK_TRUE(GoodnessOfFit::aic_weights({}).empty());
    CHECK_THROWS(hypothesis_tests::wald_wolfowitz_test({}));
    CHECK_THROWS(hypothesis_tests::ljung_box_test({}));

    // NaN-safe sorting in statistics & kNN.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> nan_vec(30, 1.0);
    nan_vec[2] = nan;
    nan_vec[11] = nan;
    nan_vec[23] = nan;
    auto fns = five_number_summary(nan_vec);
    CHECK_EQ(fns.size(), std::size_t{5});

    using namespace corehydro::numerics::machine_learning;
    Matrix xm(10, 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    Vector yv(std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    CHECK_THROWS(KNearestNeighbors(xm, yv, 0));
    CHECK_THROWS(KNearestNeighbors(xm, yv, 11));
    CHECK_THROWS(KMeans::initialize(xm, 0));
    CHECK_THROWS(GaussianMixtureModel(xm, -1));
    DecisionTree dt(xm, yv);
    CHECK_THROWS(dt.predict_row({1.0}));

    // TimeSeries models sample_size < order must not overflow heap.
    TimeSeries ts(TimeInterval::OneYear, DateTime(2000, 1, 1),
                  {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0});
    corehydro::models::AutoRegressive ar(ts, 3);
    auto ar_draw = ar.generate_random_values(2, 42);
    CHECK_EQ(ar_draw.size(), std::size_t{2});
    corehydro::models::ARIMA arima(ts, 2, 0, 1);
    auto arima_draw = arima.generate_random_values(1, 42);
    CHECK_EQ(arima_draw.size(), std::size_t{1});

    // OwningBivariateDistribution::clone() must remain valid after original is destroyed.
    const std::string biv_json = R"({
        "type": "bivariate",
        "copula": "Clayton",
        "marginal_x": {"family": "Normal", "data": [1,2,3,4,5,6,7,8,9,10], "parameter_values": [5.5, 3.0]},
        "marginal_y": {"family": "Normal", "data": [2,3,4,5,6,7,8,9,10,11], "parameter_values": [6.5, 3.0]}
    })";
    std::unique_ptr<corehydro::models::BivariateDistribution> cloned_biv;
    {
        auto built = spec::build_model_from_json(biv_json, {});
        auto* owning = dynamic_cast<spec::OwningBivariateDistribution*>(built.get());
        CHECK_TRUE(owning != nullptr);
        cloned_biv = std::make_unique<spec::OwningBivariateDistribution>(owning->clone());
    }
    CHECK_TRUE(cloned_biv->validate().is_valid);
    std::vector<double> biv_params = {1.5};
    CHECK_TRUE(std::isfinite(cloned_biv->data_log_likelihood(biv_params)));

    // analysis_runner run_coincident rejects mismatched response dimensions.
    CHECK_THROWS(corehydro::analyses::support::run_extended_analysis(
        "CoincidentFrequencyAnalysis",
        R"({"model":{"marginal_x":{"family":"Normal","data":[1,2,3,4,5,6,7,8,9,10],"parameter_values":[5.5,3.0]},
                     "marginal_y":{"family":"Normal","data":[2,3,4,5,6,7,8,9,10,11],"parameter_values":[6.5,3.0]},
                     "copula":"Clayton"},
            "x_values":[1,2],"y_values":[1,2],"response_rows":5,"response_cols":5,"response":[1,2,3,4],
            "iterations":100,"output_length":100,"thinning_interval":1,"seed":1})",
        "{}"));
}

int main() {
    test_json_lite_hardening();
    test_time_series_and_datetime_safety();
    test_mcmc_and_diagnostics_safety();
    test_distributions_and_copulas_safety();
    test_linalg_data_ml_and_models_safety();
    return chtest::summary("memory_safety_ub");
}
