// Standalone tests for corehydro::estimation::MaximumLikelihood (Phase 4, Task T7).
//
// Oracle for behavior is the C# source itself (upstream/RMC-BestFit/src/RMC.BestFit/Estimation/
// MaximumLikelihood.cs @ fc28c0c) -- see maximum_likelihood.hpp's header for the exact
// method/line mapping and the sign-convention / adapter / gating notes. This ctest asserts:
//   - Estimate() with NelderMead succeeds on the Phase-4 dataset + a Normal model.
//   - The sign convention: maximum_log_likelihood() == model.data_log_likelihood(best values).
//   - A LOOSE real-oracle anchor (spike-proven against the REAL C# library, NelderMead): the
//     exact cross-language oracle + tolerance policy is T12's job -- C++ NelderMead may differ
//     from C# NelderMead by ULP-accumulated amounts, so this is a sanity check only (rel ~1e-3).
//   - GetCovarianceMatrix is symmetric and Cholesky-factorizable (positive-definite); standard
//     errors are all positive.
//   - GetAIC/GetBIC match GoodnessOfFit::aic/bic directly.
//   - ParameterConfidenceIntervals brackets the fitted point estimate.
//   - Un-gated optimizers (Phase 6, B7): BFGS/Powell/MultilevelSingleLinkage construct for
//     real, estimate() succeeds, the max log-likelihood matches the fixture anchor at rel
//     1e-6, and the point estimates match the anchor at rel 1e-3 plus the analytic MLE at rel
//     1e-4 (see that test's TOLERANCES note); Brent on a 2-parameter model still throws.
//   - profile_likelihood()/get_sandwich_covariance_matrix()/get_robust_standard_errors()/
//     get_observation_influence()/get_cooks_distance()/set_optimizer_method()/clear_results():
//     self-consistency + shape checks only (exact oracles are T12's job).
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/estimation/covariance_computation_status.hpp"
#include "corehydro/estimation/maximum_likelihood.hpp"
#include "corehydro/estimation/optimization_method.hpp"
#include "corehydro/estimation/profile_likelihood_interval_bracketer.hpp"
#include "corehydro/estimation/profile_likelihood_warm_start_cache.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/univariate_distribution/univariate_distribution_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/tools.hpp"
#include "check.hpp"

using corehydro::estimation::CovarianceComputationStatus;
using corehydro::estimation::MaximumLikelihood;
using corehydro::estimation::OptimizationMethod;
using corehydro::estimation::ProfileLikelihoodIntervalBracketer;
using corehydro::estimation::ProfileLikelihoodWarmStartCache;
using corehydro::models::DataComponent;
using corehydro::models::ModelBase;
using corehydro::models::ModelParameter;
using corehydro::models::UnivariateDistributionModel;
using corehydro::models::ValidationResult;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::distributions::ChiSquared;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::math::linalg::CholeskyDecomposition;
using corehydro::numerics::math::linalg::Matrix;

namespace {

// Phase-4 dataset (brief's canonical sample; matches test_univariate_distribution_model.cpp).
std::vector<double> sample_data() {
    return {12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600};
}

void test_estimate_succeeds_with_nelder_mead() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);

    bool ok = mle.estimate();

    CHECK_TRUE(ok);
    CHECK_TRUE(mle.is_estimated());
    CHECK_TRUE(mle.status() == corehydro::numerics::math::optimization::OptimizationStatus::Success);
}

void test_sign_convention_matches_data_log_likelihood() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    std::vector<double> best = mle.best_parameter_set().values;  // mutable lvalue (M14 signature)
    double from_model = model.data_log_likelihood(best);
    CHECK_NEAR(mle.maximum_log_likelihood(), from_model, 1e-9);
}

// LOOSE real-oracle anchor (spike-proven against the real C# Numerics/RMC-BestFit library,
// NelderMead): fitted mu ~ 16026.055, sigma ~ 5058.828, maximum_log_likelihood ~ -99.4793.
// The exact oracle + tolerance policy lands with T12; this is a sanity check only.
void test_loose_oracle_anchor() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    const auto& best = mle.best_parameter_set().values;
    CHECK_TRUE(best.size() == 2);

    double rel_tol = 1e-3;
    CHECK_TRUE(std::fabs(best[0] - 16026.055) <= rel_tol * std::fabs(16026.055));
    CHECK_TRUE(std::fabs(best[1] - 5058.828) <= rel_tol * std::fabs(5058.828));
    CHECK_TRUE(std::fabs(mle.maximum_log_likelihood() - (-99.4793)) <= rel_tol * std::fabs(99.4793));
}

void test_covariance_matrix_is_symmetric_and_positive_definite() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    auto covariance = mle.get_covariance_matrix();
    CHECK_TRUE(covariance.number_of_rows() == 2);
    CHECK_TRUE(covariance.number_of_columns() == 2);
    CHECK_NEAR(covariance(0, 1), covariance(1, 0), 1e-9);

    bool threw = false;
    try {
        CholeskyDecomposition chol(covariance);
        (void)chol;
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK_TRUE(!threw);

    auto standard_errors = mle.get_standard_errors();
    CHECK_TRUE(standard_errors.size() == 2);
    for (double se : standard_errors) CHECK_TRUE(se > 0.0);
}

void test_aic_and_bic_match_goodness_of_fit() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    double mll = mle.maximum_log_likelihood();
    CHECK_NEAR(mle.get_aic(), GoodnessOfFit::aic(2, mll), 1e-12);
    CHECK_NEAR(mle.get_bic(10), GoodnessOfFit::bic(10, 2, mll), 1e-12);
}

void test_parameter_confidence_intervals_bracket_the_estimate() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    auto cis = mle.parameter_confidence_intervals(0.1);
    const auto& best = mle.best_parameter_set().values;

    CHECK_TRUE(cis.number_of_rows() == 2);
    CHECK_TRUE(cis.number_of_columns() == 2);
    for (int i = 0; i < 2; ++i) {
        CHECK_TRUE(cis(i, 0) <= best[static_cast<std::size_t>(i)]);
        CHECK_TRUE(best[static_cast<std::size_t>(i)] <= cis(i, 1));
    }
}

// B7 (Phase 6): the Phase-4 gate on BFGS/Powell/MultilevelSingleLinkage is GONE -- all three
// construct for real (mirroring the C# SetUpOptimizer switch) and Estimate() succeeds. MLSL is
// internally seeded (PRNGSeed = 12345), so its result is deterministic.
//
// TOLERANCES (investigated -- the brief asked for rel 1e-6 against the NelderMead anchor from
// fixtures/estimation/mle_normal_smoke.json): the anchor is a simplex STOPPING POINT that
// itself sits rel ~5.9e-5 (mu) / ~1.0e-4 (sigma) away from the analytic Normal MLE (mu =
// sample mean = 16027 exactly; sigma = sqrt(SS/n)). BFGS/Powell land on the analytic optimum
// to rel ~1e-8 and MLSL to ~5e-5 -- all three are CLOSER to the true optimum than the anchor,
// so rel 1e-6 parameter agreement with the anchor is unattainable by construction. Parameters
// therefore get rel 1e-3 against the anchor PLUS a tighter rel 1e-4 cross-check against the
// analytic optimum; the maximum log-likelihood IS optimizer-stable (flat surface at the mode)
// and keeps the brief's rel 1e-6 against the anchor.
// B12 handoff: these are deliberate self-consistency tolerances for optimizer-dependent
// quantities; B12 replaces them with exact emitter-produced oracles for each optimizer.
void test_ungated_optimization_methods_estimate_and_match_anchor() {
    const OptimizationMethod methods[] = {OptimizationMethod::BFGS, OptimizationMethod::Powell,
                                          OptimizationMethod::MultilevelSingleLinkage};
    const double anchor_mu = 16026.055013737448;    // fixtures/estimation/mle_normal_smoke.json
    const double anchor_sigma = 5058.828006631213;  // (NelderMead, exact C# oracle values)
    const double anchor_mll = -99.47930656785014;
    const double anchor_rel_tol = 1e-3;  // see TOLERANCES note above (B12 handoff)
    const double mll_rel_tol = 1e-6;

    // Analytic Normal MLE (derived, not a hardcoded oracle): mu = sample mean,
    // sigma = sqrt(sum((x - mu)^2) / n).
    const std::vector<double> data = sample_data();
    double mean = 0.0;
    for (double v : data) mean += v;
    mean /= static_cast<double>(data.size());
    double ss = 0.0;
    for (double v : data) ss += (v - mean) * (v - mean);
    const double analytic_mu = mean;
    const double analytic_sigma = std::sqrt(ss / static_cast<double>(data.size()));
    const double analytic_rel_tol = 1e-4;  // MLSL's local NelderMead polish lands within ~5e-5

    for (OptimizationMethod method : methods) {
        UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
        MaximumLikelihood mle(model, method);  // gate is gone: must not throw

        CHECK_TRUE(mle.estimate());
        CHECK_TRUE(mle.is_estimated());
        CHECK_TRUE(mle.status() ==
                   corehydro::numerics::math::optimization::OptimizationStatus::Success);
        CHECK_TRUE(mle.total_function_evaluations() > 0);

        const auto& best = mle.best_parameter_set().values;
        CHECK_TRUE(best.size() == 2);
        CHECK_TRUE(std::fabs(best[0] - anchor_mu) <= anchor_rel_tol * std::fabs(anchor_mu));
        CHECK_TRUE(std::fabs(best[1] - anchor_sigma) <= anchor_rel_tol * std::fabs(anchor_sigma));
        CHECK_TRUE(std::fabs(best[0] - analytic_mu) <= analytic_rel_tol * std::fabs(analytic_mu));
        CHECK_TRUE(std::fabs(best[1] - analytic_sigma) <=
                   analytic_rel_tol * std::fabs(analytic_sigma));
        CHECK_TRUE(std::fabs(mle.maximum_log_likelihood() - anchor_mll) <=
                   mll_rel_tol * std::fabs(anchor_mll));

        // Sign convention holds for the new optimizers too (same 1e-9 identity the NelderMead
        // test asserts): maximum_log_likelihood() == data_log_likelihood(best values).
        std::vector<double> best_copy = best;  // mutable lvalue (M14 signature)
        CHECK_NEAR(mle.maximum_log_likelihood(), model.data_log_likelihood(best_copy), 1e-9);
    }
}

void test_brent_on_two_parameter_model_throws() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    CHECK_THROWS(MaximumLikelihood(model, OptimizationMethod::Brent));
}

// profile_likelihood(): one Matrix(bins, 2) per parameter, midpoints within [lower, upper],
// and the loglik entry at the bin closest to the fitted value finite (self-consistency only --
// exact oracle is T12). NOTE: unlike the fitted point, the FAR ends of the default constraint
// ranges (get_parameter_constraints() sets very wide bounds, e.g. mu in +-1e6 for this sample)
// legitimately underflow the Normal density to exactly 0, so data_log_likelihood() returns -inf
// there -- a correct mathematical result, not a bug -- so this test only requires "not NaN"
// everywhere and finiteness specifically near the optimum.
void test_profile_likelihood_shape_and_finiteness() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    const int bins = 25;
    auto profiles = mle.profile_likelihood(bins);
    CHECK_TRUE(profiles.size() == static_cast<std::size_t>(model.number_of_parameters()));
    const auto& best = mle.best_parameter_set().values;

    for (std::size_t p = 0; p < profiles.size(); ++p) {
        const auto& profile = profiles[p];
        CHECK_TRUE(profile.number_of_rows() == bins);
        CHECK_TRUE(profile.number_of_columns() == 2);

        const auto& parameter = model.parameters()[p];
        int closest_bin = 0;
        double closest_distance = std::numeric_limits<double>::infinity();
        for (int j = 0; j < bins; ++j) {
            double midpoint = profile(j, 0);
            CHECK_TRUE(midpoint >= parameter.lower_bound());
            CHECK_TRUE(midpoint <= parameter.upper_bound());
            CHECK_TRUE(!std::isnan(profile(j, 1)));

            double distance = std::fabs(midpoint - best[p]);
            if (distance < closest_distance) {
                closest_distance = distance;
                closest_bin = j;
            }
        }
        CHECK_TRUE(std::isfinite(profile(closest_bin, 1)));
    }
}

// get_sandwich_covariance_matrix() / get_robust_standard_errors(): symmetric matrix, all
// robust standard errors strictly positive (self-consistency only -- exact oracle is T12).
void test_sandwich_covariance_and_robust_standard_errors() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    auto sandwich = mle.get_sandwich_covariance_matrix();
    CHECK_TRUE(sandwich.number_of_rows() == 2);
    CHECK_TRUE(sandwich.number_of_columns() == 2);
    CHECK_NEAR(sandwich(0, 1), sandwich(1, 0), 1e-9);

    auto robust_se = mle.get_robust_standard_errors();
    CHECK_TRUE(robust_se.size() == 2);
    for (double se : robust_se) CHECK_TRUE(se > 0.0);
}

// get_observation_influence(): Nx(NumberOfParameters) Matrix, every entry finite.
void test_observation_influence_shape_and_finiteness() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    auto influence = mle.get_observation_influence();
    CHECK_TRUE(influence.number_of_rows() == static_cast<int>(sample_data().size()));
    CHECK_TRUE(influence.number_of_columns() == model.number_of_parameters());

    for (int i = 0; i < influence.number_of_rows(); ++i)
        for (int j = 0; j < influence.number_of_columns(); ++j) CHECK_TRUE(std::isfinite(influence(i, j)));
}

// get_cooks_distance(): length n_obs, every entry >= 0 (it's a quadratic-form / p measure).
void test_cooks_distance_shape_and_nonnegative() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());

    auto cooks_d = mle.get_cooks_distance();
    CHECK_TRUE(cooks_d.size() == sample_data().size());
    for (double d : cooks_d) CHECK_TRUE(std::isfinite(d) && d >= 0.0);
}

// set_optimizer_method()/clear_results(): switching methods (or calling clear_results directly)
// resets is_estimated()/status() to their pre-estimate state.
void test_set_optimizer_method_and_clear_results_reset_state() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(mle.estimate());
    CHECK_TRUE(mle.is_estimated());

    mle.clear_results();
    CHECK_TRUE(!mle.is_estimated());
    CHECK_TRUE(mle.status() == corehydro::numerics::math::optimization::OptimizationStatus::None);

    CHECK_TRUE(mle.estimate());
    CHECK_TRUE(mle.is_estimated());

    // Switching to a different method clears results and rebuilds the optimizer.
    mle.set_optimizer_method(OptimizationMethod::DifferentialEvolution);
    CHECK_TRUE(!mle.is_estimated());
    CHECK_TRUE(mle.optimizer_method() == OptimizationMethod::DifferentialEvolution);

    // Setting the SAME method is a no-op (C# 59-71 guards on method != current method): prior
    // results should survive.
    CHECK_TRUE(mle.estimate());
    mle.set_optimizer_method(OptimizationMethod::DifferentialEvolution);
    CHECK_TRUE(mle.is_estimated());
}

// ======================================================================================
// BestFit v2.0.1 tests: CovarianceComputationStatus, ProfileLikelihoodWarmStartCache,
// ProfileLikelihoodIntervalBracketer, true profile likelihood, 1-param covariance,
// bounded Hessian, conditional regularization, and explicit covariance failures.
// ======================================================================================

// Correlated 2-parameter quadratic model with optional support cutoff on theta_0:
//   L(t0, t1) = -0.5 / (1 - rho^2) * (t0^2 - 2*rho*t0*t1 + t1^2)
// Exact MLE: (0, 0). Profile for fixed t0 = t: optimal t1 = rho*t, L_prof(t) = -0.5 * t^2
// (whereas slice at t1 = 0 is -0.5 * t^2 / (1 - rho^2)).
class SupportRestrictedQuadraticModel : public ModelBase {
   public:
    SupportRestrictedQuadraticModel(double rho, double lower_bound, double upper_bound,
                                    std::vector<double> start, double support_cutoff)
        : rho_(rho), support_cutoff_(support_cutoff) {
        parameters_.emplace_back("Test", "theta0", start[0], lower_bound, upper_bound,
                                 std::make_unique<Uniform>(lower_bound, upper_bound));
        parameters_.emplace_back("Test", "theta1", start[1], lower_bound, upper_bound,
                                 std::make_unique<Uniform>(lower_bound, upper_bound));
    }

    double data_log_likelihood(std::vector<double>& p) const override {
        if (p.size() != 2 || !std::isfinite(p[0]) || !std::isfinite(p[1])) {
            return -std::numeric_limits<double>::infinity();
        }
        if (p[0] < support_cutoff_) {
            return -std::numeric_limits<double>::infinity();
        }
        const double denom = 1.0 - rho_ * rho_;
        return -0.5 * (p[0] * p[0] - 2.0 * rho_ * p[0] * p[1] + p[1] * p[1]) / denom;
    }

    std::vector<double> pointwise_data_log_likelihood(const std::vector<double>& p) const override {
        std::vector<double> copy = p;
        return {data_log_likelihood(copy)};
    }

    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>&) const override {
        return {};
    }

    void set_default_parameters() override {}
    ValidationResult validate() const override { return {}; }

   private:
    double rho_;
    double support_cutoff_;
};

// 1-parameter Normal location model with known sigma = 2.0.
// Exact MLE: mu_hat = sample mean, Fisher info = n / sigma^2, Var(mu_hat) = sigma^2 / n.
class OneParamNormalLocationModel : public ModelBase {
   public:
    OneParamNormalLocationModel(std::vector<double> data, double sigma, double lower, double upper,
                                double init, bool reject_outside_bounds = false)
        : data_(std::move(data)),
          sigma_(sigma),
          lower_(lower),
          upper_(upper),
          reject_outside_bounds_(reject_outside_bounds) {
        parameters_.emplace_back("Normal", "mu", init, lower, upper,
                                 std::make_unique<Uniform>(lower, upper));
    }

    double data_log_likelihood(std::vector<double>& p) const override {
        if (p.size() != 1 || !std::isfinite(p[0])) {
            return -std::numeric_limits<double>::infinity();
        }
        if (reject_outside_bounds_ && (p[0] < lower_ || p[0] > upper_)) {
            return -std::numeric_limits<double>::infinity();
        }
        const double inv_var = 1.0 / (sigma_ * sigma_);
        const double norm_const = -0.5 * std::log(2.0 * corehydro::numerics::kPi * sigma_ * sigma_);
        double sum = 0.0;
        for (double x : data_) {
            const double d = x - p[0];
            sum += norm_const - 0.5 * d * d * inv_var;
        }
        return sum;
    }

    std::vector<double> pointwise_data_log_likelihood(const std::vector<double>& p) const override {
        const double inv_var = 1.0 / (sigma_ * sigma_);
        const double norm_const = -0.5 * std::log(2.0 * corehydro::numerics::kPi * sigma_ * sigma_);
        std::vector<double> out;
        out.reserve(data_.size());
        for (double x : data_) {
            const double d = x - p[0];
            out.push_back(norm_const - 0.5 * d * d * inv_var);
        }
        return out;
    }

    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>&) const override {
        return {};
    }

    void set_default_parameters() override {}
    ValidationResult validate() const override { return {}; }

   private:
    std::vector<double> data_;
    double sigma_;
    double lower_;
    double upper_;
    bool reject_outside_bounds_;
};

// 2-parameter model whose data log-likelihood is flat in parameter 1 (singular Hessian).
class RankDeficientQuadraticModel : public ModelBase {
   public:
    RankDeficientQuadraticModel() {
        parameters_.emplace_back("Test", "theta0", 0.5, -5.0, 5.0,
                                 std::make_unique<Uniform>(-5.0, 5.0));
        parameters_.emplace_back("Test", "theta1", 0.25, -5.0, 5.0,
                                 std::make_unique<Uniform>(-5.0, 5.0));
    }

    double data_log_likelihood(std::vector<double>& p) const override {
        if (p.size() != 2 || !std::isfinite(p[0]) || !std::isfinite(p[1])) {
            return -std::numeric_limits<double>::infinity();
        }
        return -0.5 * p[0] * p[0];
    }

    std::vector<double> pointwise_data_log_likelihood(const std::vector<double>& p) const override {
        return {-0.5 * p[0] * p[0]};
    }

    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>&) const override {
        return {};
    }

    void set_default_parameters() override {}
    ValidationResult validate() const override { return {}; }
};

void test_covariance_computation_status_values_are_stable() {
    CHECK_EQ(static_cast<int>(CovarianceComputationStatus::NotComputed), 0);
    CHECK_EQ(static_cast<int>(CovarianceComputationStatus::Available), 1);
    CHECK_EQ(static_cast<int>(CovarianceComputationStatus::Regularized), 2);
    CHECK_EQ(static_cast<int>(CovarianceComputationStatus::Failed), 3);
}

void test_warm_start_cache_nearest_first_and_retry() {
    std::vector<double> initial{0.0};
    ProfileLikelihoodWarmStartCache cache(0.0, initial);
    // Caller mutation must not alter cached start.
    initial[0] = 999.0;

    (void)cache.evaluate(1.0, [](const std::vector<double>&) {
        return ProfileLikelihoodWarmStartCache::EvaluationResult{1.0, {1.0}};
    });
    CHECK_EQ(cache.size(), static_cast<std::size_t>(2));

    std::vector<double> attempted;
    double diff = cache.evaluate(0.75, [&](const std::vector<double>& start) {
        attempted.push_back(start[0]);
        if (start[0] == 1.0) {
            throw std::runtime_error("Nearest warm start did not converge.");
        }
        return ProfileLikelihoodWarmStartCache::EvaluationResult{-0.25, {0.75}};
    });

    CHECK_NEAR(diff, -0.25, 1e-12);
    CHECK_EQ(attempted.size(), static_cast<std::size_t>(2));
    CHECK_NEAR(attempted[0], 1.0, 1e-12);
    CHECK_NEAR(attempted[1], 0.0, 1e-12);
    CHECK_EQ(cache.size(), static_cast<std::size_t>(3));

    // Exact-coordinate revisit replaces in place rather than growing the cache.
    (void)cache.evaluate(0.75, [](const std::vector<double>&) {
        return ProfileLikelihoodWarmStartCache::EvaluationResult{-0.25, {0.75}};
    });
    CHECK_EQ(cache.size(), static_cast<std::size_t>(3));

    // All starts failing throws std::runtime_error preserving first failure context.
    CHECK_THROWS_MSG(
        cache.evaluate(0.5, [](const std::vector<double>&)
                                -> ProfileLikelihoodWarmStartCache::EvaluationResult {
            throw std::runtime_error("first-failure-sentinel");
        }),
        "first-failure-sentinel");
}

void test_interval_bracketer_contracts() {
    // 1. Lower nonfinite model bound finds finite root.
    double lower_root = ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [](double v) { return v + 2.0; }, 0.0, -std::numeric_limits<double>::infinity(), true);
    CHECK_TRUE(std::isfinite(lower_root));
    CHECK_NEAR(lower_root, -2.0, 1e-6);

    // 2. Upper throwing finite bound backs off via bisection and finds finite root.
    double upper_root = ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [](double v) {
            if (v >= 2.3) throw std::runtime_error("bound unavailable");
            return 2.0 - v;
        },
        0.0, 3.0, false);
    CHECK_TRUE(std::isfinite(upper_root));
    CHECK_NEAR(upper_root, 2.0, 1e-6);

    // 3. Stateful endpoint callback uses observed finite bracket values (endpoints evaluated once).
    int lower_evals = 0;
    int upper_evals = 0;
    double stateful_root = ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [&](double v) {
            if (std::fabs(v - 1.6) < 1e-12) {
                ++lower_evals;
                return 0.4;
            }
            if (std::fabs(v - 2.56) < 1e-12) {
                ++upper_evals;
                if (upper_evals > 1) {
                    throw std::runtime_error("repeated endpoint evaluation");
                }
                return -0.56;
            }
            if (v > 3.0) throw std::runtime_error("expanded outside bracket");
            return 2.0 - v;
        },
        0.0, 3.0, false);
    CHECK_NEAR(stateful_root, 2.0, 1e-6);
    CHECK_EQ(lower_evals, 1);
    CHECK_EQ(upper_evals, 1);

    // 4. Finite bound without crossing returns bound without leaving [bound, estimate].
    std::vector<double> visited;
    double bound_result = ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [&](double v) {
            visited.push_back(v);
            return 1.0;
        },
        0.0, -3.0, true);
    CHECK_NEAR(bound_result, -3.0, 1e-12);
    for (double v : visited) CHECK_TRUE(v >= -3.0 && v <= 0.0);

    // 5. Nonfinite bound without crossing throws std::runtime_error.
    CHECK_THROWS(ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [](double) { return 1.0; }, 0.0, std::numeric_limits<double>::infinity(), false));

    // 6. Model bound equal to estimate returns estimate; wrong-side bound / nonfinite estimate throw.
    CHECK_NEAR(ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
                   [](double) { return 1.0; }, 2.5, 2.5, true),
               2.5, 1e-12);
    CHECK_THROWS(ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [](double) { return 1.0; }, std::numeric_limits<double>::quiet_NaN(), 0.0, true));
    CHECK_THROWS(ProfileLikelihoodIntervalBracketer::find_threshold_crossing(
        [](double) { return 1.0; }, 0.0, 2.0, true));
}

void test_true_profile_likelihood_and_supported_grid_points() {
    const double rho = 0.5;
    const double lower = -4.0;
    const double upper = 4.0;
    const double cutoff = -1.0;
    const int bins = 16;

    SupportRestrictedQuadraticModel model(rho, lower, upper, {0.5, 0.5}, cutoff);
    MaximumLikelihood mle(model, OptimizationMethod::BFGS);
    mle.set_compute_hessian(false);
    mle.set_report_failure(true);

    CHECK_TRUE(mle.estimate());
    CHECK_NEAR(mle.best_parameter_set().values[0], 0.0, 1e-6);
    CHECK_NEAR(mle.best_parameter_set().values[1], 0.0, 1e-6);

    auto profiles = mle.profile_likelihood(bins);
    const Matrix& actual = profiles[0];
    int supported_count = 0;
    int unsupported_nan_count = 0;
    for (int idx = 0; idx < bins; ++idx) {
        const double expected_x = lower + ((idx + 0.5) * (upper - lower) / bins);
        CHECK_NEAR(actual(idx, 0), expected_x, 1e-12);
        if (actual(idx, 0) < cutoff) {
            CHECK_TRUE(std::isnan(actual(idx, 1)));
            ++unsupported_nan_count;
        } else {
            const double expected_profile = -0.5 * actual(idx, 0) * actual(idx, 0);
            CHECK_NEAR(actual(idx, 1), expected_profile, 1e-6);
            if (std::fabs(actual(idx, 0)) > 0.25) {
                const double old_slice = -0.5 * actual(idx, 0) * actual(idx, 0) / (1.0 - rho * rho);
                CHECK_TRUE(actual(idx, 1) > old_slice + 1e-3);
            }
            ++supported_count;
        }
    }
    CHECK_EQ(supported_count, 10);
    CHECK_EQ(unsupported_nan_count, 6);
}

void test_true_profile_confidence_intervals_and_fixed_nuisance() {
    const double rho = 0.5;
    const double alpha = 0.1;
    const double expected_half_width = std::sqrt(ChiSquared(1).inverse_cdf(1.0 - alpha));

    // Free nuisance: profiled CI half-width is sqrt(chi2_1(1 - alpha)), wider than slice.
    SupportRestrictedQuadraticModel free_model(rho, -10.0, 10.0, {0.5, 0.5}, -100.0);
    MaximumLikelihood free_mle(free_model, OptimizationMethod::BFGS);
    CHECK_TRUE(free_mle.estimate());
    Matrix free_cis = free_mle.parameter_confidence_intervals(alpha);
    CHECK_NEAR(free_cis(0, 0), -expected_half_width, 1e-4);
    CHECK_NEAR(free_cis(0, 1), expected_half_width, 1e-4);
    CHECK_NEAR(free_cis(1, 0), -expected_half_width, 1e-4);
    CHECK_NEAR(free_cis(1, 1), expected_half_width, 1e-4);

    // Fixed nuisance theta1: theta1 stays fixed at 0, so theta0 CI narrows to slice width
    // sqrt((1 - rho^2) * chi2_1(1 - alpha)).
    SupportRestrictedQuadraticModel fixed_model(rho, -10.0, 10.0, {0.5, 0.0}, -100.0);
    fixed_model.parameters()[1].set_is_fixed(true);
    MaximumLikelihood fixed_mle(fixed_model, OptimizationMethod::BFGS);
    CHECK_TRUE(fixed_mle.estimate());
    Matrix fixed_cis = fixed_mle.parameter_confidence_intervals(alpha);
    const double slice_half_width =
        std::sqrt((1.0 - rho * rho) * ChiSquared(1).inverse_cdf(1.0 - alpha));
    CHECK_NEAR(fixed_cis(0, 0), -slice_half_width, 1e-4);
    CHECK_NEAR(fixed_cis(0, 1), slice_half_width, 1e-4);
}

void test_one_parameter_covariance_and_bounded_hessian() {
    // 1-parameter Normal(mu, sigma=2): exact mu_hat = 10.0, Var(mu_hat) = sigma^2 / n = 4/5 = 0.8.
    std::vector<double> data{8.0, 9.0, 10.0, 11.0, 12.0};
    OneParamNormalLocationModel model(data, 2.0, 0.0, 20.0, 5.0);
    MaximumLikelihood mle(model, OptimizationMethod::BFGS);

    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::NotComputed);
    CHECK_TRUE(!mle.covariance_diagnostic().has_value());

    CHECK_TRUE(mle.estimate());
    CHECK_NEAR(mle.best_parameter_set().values[0], 10.0, 1e-6);

    Matrix cov(1, 1);
    CHECK_TRUE(mle.try_get_covariance_matrix(cov));
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::Available);
    CHECK_TRUE(!mle.covariance_diagnostic().has_value());
    CHECK_NEAR(cov(0, 0), 0.8, 1e-5);
    CHECK_NEAR(mle.get_standard_errors()[0], std::sqrt(0.8), 1e-5);
    CHECK_NEAR(mle.get_correlation_matrix()(0, 0), 1.0, 1e-12);

    Matrix sandwich(1, 1);
    CHECK_TRUE(mle.try_get_sandwich_covariance_matrix(sandwich));
    CHECK_TRUE(sandwich(0, 0) > 0.0);
    CHECK_TRUE(mle.get_robust_standard_errors()[0] > 0.0);

    Matrix infl = mle.get_observation_influence();
    CHECK_EQ(infl.number_of_rows(), 5);
    CHECK_EQ(infl.number_of_columns(), 1);
    auto cooks = mle.get_cooks_distance();
    CHECK_EQ(static_cast<int>(cooks.size()), 5);

    // Bounded numerical Hessian: optimum near lower bound with -inf outside [lower, upper].
    OneParamNormalLocationModel bound_model({0.0005, 0.0005, 0.0005, 0.0005}, 1.0, 0.0, 10.0, 1.0,
                                            /*reject_outside_bounds=*/true);
    MaximumLikelihood bound_mle(bound_model, OptimizationMethod::BFGS);
    CHECK_TRUE(bound_mle.estimate());
    Matrix bound_cov(1, 1);
    CHECK_TRUE(bound_mle.try_get_covariance_matrix(bound_cov));
    CHECK_TRUE(std::isfinite(bound_cov(0, 0)) && bound_cov(0, 0) > 0.0);
}

void test_covariance_status_and_failure_throws() {
    // Unestimated state -> try returns false (Failed), getters throw std::runtime_error.
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumLikelihood mle(model, OptimizationMethod::BFGS);
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::NotComputed);

    Matrix cov(2, 2);
    CHECK_TRUE(!mle.try_get_covariance_matrix(cov));
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_TRUE(mle.covariance_diagnostic().has_value());
    CHECK_EQ(cov(0, 0), 0.0);
    CHECK_THROWS(mle.get_covariance_matrix());
    CHECK_THROWS(mle.get_sandwich_covariance_matrix());

    // After estimation with compute_hessian = true -> Available.
    CHECK_TRUE(mle.estimate());
    CHECK_TRUE(mle.try_get_covariance_matrix(cov));
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::Available);
    CHECK_TRUE(!mle.covariance_diagnostic().has_value());

    // Disabling Hessian resets status to NotComputed, and then getters fail explicitly.
    mle.set_compute_hessian(false);
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::NotComputed);
    CHECK_TRUE(!mle.covariance_diagnostic().has_value());
    CHECK_TRUE(!mle.try_get_covariance_matrix(cov));
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_THROWS(mle.get_covariance_matrix());
    CHECK_THROWS(mle.get_observation_influence());
    CHECK_THROWS(mle.get_cooks_distance());

    // Clear results resets covariance status to NotComputed.
    mle.clear_results();
    CHECK_TRUE(mle.covariance_status() == CovarianceComputationStatus::NotComputed);
    CHECK_TRUE(!mle.covariance_diagnostic().has_value());

    // Singular Hessian (flat in theta1) -> Failed, zero matrix, getters throw.
    RankDeficientQuadraticModel singular_model;
    MaximumLikelihood singular_mle(singular_model, OptimizationMethod::BFGS);
    CHECK_TRUE(singular_mle.estimate());
    Matrix singular_cov(2, 2);
    CHECK_TRUE(!singular_mle.try_get_covariance_matrix(singular_cov));
    CHECK_TRUE(singular_mle.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_TRUE(singular_mle.covariance_diagnostic().has_value());
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) CHECK_EQ(singular_cov(r, c), 0.0);
    CHECK_THROWS(singular_mle.get_covariance_matrix());
    CHECK_THROWS(singular_mle.get_sandwich_covariance_matrix());
    CHECK_THROWS(singular_mle.get_observation_influence());
    CHECK_THROWS(singular_mle.get_cooks_distance());
}

}  // namespace

int main() {
    test_estimate_succeeds_with_nelder_mead();
    test_sign_convention_matches_data_log_likelihood();
    test_loose_oracle_anchor();
    test_covariance_matrix_is_symmetric_and_positive_definite();
    test_aic_and_bic_match_goodness_of_fit();
    test_parameter_confidence_intervals_bracket_the_estimate();
    test_ungated_optimization_methods_estimate_and_match_anchor();
    test_brent_on_two_parameter_model_throws();
    test_profile_likelihood_shape_and_finiteness();
    test_sandwich_covariance_and_robust_standard_errors();
    test_observation_influence_shape_and_finiteness();
    test_cooks_distance_shape_and_nonnegative();
    test_set_optimizer_method_and_clear_results_reset_state();

    // BestFit v2.0.1 tests.
    test_covariance_computation_status_values_are_stable();
    test_warm_start_cache_nearest_first_and_retry();
    test_interval_bracketer_contracts();
    test_true_profile_likelihood_and_supported_grid_points();
    test_true_profile_confidence_intervals_and_fixed_nuisance();
    test_one_parameter_covariance_and_bounded_hessian();
    test_covariance_status_and_failure_throws();

    return chtest::summary("maximum_likelihood");
}
