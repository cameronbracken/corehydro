// Standalone tests for corehydro::estimation::MaximumAPosteriori (Phase 4, Task T8).
//
// Oracle for behavior is the C# source itself (upstream/RMC-BestFit/src/RMC.BestFit/Estimation/
// MaximumAPosteriori.cs @ fc28c0c) -- see maximum_a_posteriori.hpp's header for the exact
// method/line mapping and the sign-convention / adapter / gating notes. This ctest asserts:
//   - Estimate() with NelderMead succeeds on the Phase-4 dataset + a Normal model.
//   - The sign convention: maximum_log_likelihood() == model.log_likelihood(best values)
//     (the log-POSTERIOR, data + prior -- NOT data_log_likelihood).
//   - A LOOSE anchor to the MLE fit: the Phase-4 Normal model's set_default_parameters() gives
//     each parameter a Uniform(lower, upper) prior, so the posterior = data loglik + a flat-prior
//     constant, and the MAP fit ~ the MLE fit (mu ~ 16026, sigma ~ 5058). The exact MAP oracle
//     (with an informative prior) is T12's job; this is a sanity check only.
//   - GetCovarianceMatrix is symmetric and Cholesky-factorizable (positive-definite); standard
//     errors are all positive.
//   - GetAIC/GetBIC match GoodnessOfFit::aic/bic on maximum_log_likelihood directly.
//   - ParameterConfidenceIntervals brackets the fitted point estimate.
//   - Un-gated optimizers (Phase 6, B7): BFGS/Powell/MultilevelSingleLinkage construct for
//     real, estimate() succeeds, the max log-posterior matches the fixture anchor at rel
//     1e-6, and the point estimates match the anchor at rel 1e-3 plus the analytic posterior
//     mode at rel 1e-4 (see that test's TOLERANCES note); Brent on a 2-parameter model still
//     throws; compute_leverage_diagnostics() throws before estimation and returns a real
//     LeverageDiagnostics after (D3 un-stub; structural invariants only).
//   - get_observation_influence()/get_cooks_distance(): shape/finiteness/nonnegativity only
//     (exact oracles are T12's job).
//   - NO sandwich/robust methods exist on this class (MAP has no analogue -- see the brief).
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/estimation/covariance_computation_status.hpp"
#include "corehydro/estimation/maximum_a_posteriori.hpp"
#include "corehydro/estimation/optimization_method.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/univariate_distribution/univariate_distribution_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/tools.hpp"
#include "check.hpp"

using corehydro::estimation::CovarianceComputationStatus;
using corehydro::estimation::MaximumAPosteriori;
using corehydro::estimation::OptimizationMethod;
using corehydro::models::DataComponent;
using corehydro::models::ModelBase;
using corehydro::models::UnivariateDistributionModel;
using corehydro::models::ValidationResult;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::distributions::ChiSquared;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionType;
using corehydro::numerics::math::linalg::CholeskyDecomposition;
using corehydro::numerics::math::linalg::Matrix;

namespace {

// Phase-4 dataset (brief's canonical sample; matches test_maximum_likelihood.cpp).
std::vector<double> sample_data() {
    return {12500, 15300, 9870, 21000, 18400, 11200, 26800, 14100, 19500, 11600};
}

void test_estimate_succeeds_with_nelder_mead() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);

    bool ok = map.estimate();

    CHECK_TRUE(ok);
    CHECK_TRUE(map.is_estimated());
    CHECK_TRUE(map.status() == corehydro::numerics::math::optimization::OptimizationStatus::Success);
}

// Sign convention: maximum_log_likelihood() is the log-POSTERIOR (data + prior), i.e.
// model.log_likelihood(best values) -- NOT model.data_log_likelihood(best values).
void test_sign_convention_matches_log_likelihood() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    std::vector<double> best = map.best_parameter_set().values;  // mutable lvalue (M14 signature)
    double from_model = model.log_likelihood(best);
    CHECK_NEAR(map.maximum_log_likelihood(), from_model, 1e-9);
}

// LOOSE anchor to the MLE fit: the model's default informative prior is the Uniform parameter
// priors PLUS the Jeffreys 1/scale prior (UseJeffreysRuleForScale, on by default -- wired in
// T12 to match the real C#), which pulls the posterior-mode scale modestly below the pure MLE
// (~4.7% here), so the MAP point estimate still lands within a loose 5% band of the MLE anchor
// (see test_maximum_likelihood.cpp). This is NOT a precise oracle -- the exact MAP oracle (real
// C# values, tight tolerances) lives in fixtures/estimation/map_normal.json (T12).
void test_loose_anchor_to_mle_fit() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    const auto& best = map.best_parameter_set().values;
    CHECK_TRUE(best.size() == 2);

    double rel_tol = 5e-2;
    CHECK_TRUE(std::fabs(best[0] - 16026.055) <= rel_tol * std::fabs(16026.055));
    CHECK_TRUE(std::fabs(best[1] - 5058.828) <= rel_tol * std::fabs(5058.828));
}

void test_covariance_matrix_is_symmetric_and_positive_definite() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    auto covariance = map.get_covariance_matrix();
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

    auto standard_errors = map.get_standard_errors();
    CHECK_TRUE(standard_errors.size() == 2);
    for (double se : standard_errors) CHECK_TRUE(se > 0.0);
}

// BestFit v2.0.1: MAP get_aic() and get_bic() evaluate model.data_log_likelihood(best)
// rather than model.log_likelihood(best) so prior densities/constants never enter AIC/BIC.
void test_aic_and_bic_match_goodness_of_fit() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    std::vector<double> best = map.best_parameter_set().values;
    double data_ll = model.data_log_likelihood(best);
    double post_ll = map.maximum_log_likelihood();
    CHECK_NEAR(map.get_aic(), GoodnessOfFit::aic(2, data_ll), 1e-12);
    CHECK_NEAR(map.get_bic(10), GoodnessOfFit::bic(10, 2, data_ll), 1e-12);
    CHECK_TRUE(std::fabs(map.get_aic() - GoodnessOfFit::aic(2, post_ll)) > 1.0);
}

void test_parameter_confidence_intervals_bracket_the_estimate() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    auto cis = map.parameter_confidence_intervals(0.1);
    const auto& best = map.best_parameter_set().values;

    CHECK_TRUE(cis.number_of_rows() == 2);
    CHECK_TRUE(cis.number_of_columns() == 2);
    for (int i = 0; i < 2; ++i) {
        CHECK_TRUE(cis(i, 0) <= best[static_cast<std::size_t>(i)]);
        CHECK_TRUE(best[static_cast<std::size_t>(i)] <= cis(i, 1));
    }
}

// B7 (Phase 6): the Phase-4 gate on BFGS/Powell/MultilevelSingleLinkage is GONE -- all three
// construct for real (mirroring the C# SetUpOptimizer switch, over the full posterior
// Model.LogLikelihood) and Estimate() succeeds. MLSL is internally seeded (PRNGSeed = 12345),
// so its result is deterministic.
//
// TOLERANCES (investigated -- the brief asked for rel 1e-6 against the NelderMead anchor from
// fixtures/estimation/map_normal.json; MAP != MLE here because of the default Jeffreys 1/scale
// prior): the anchor is a simplex STOPPING POINT that itself sits rel ~1.2e-4 (mu) / ~7.4e-4
// (sigma) away from the analytic posterior mode (Uniform parameter priors are flat in the
// interior, and the Jeffreys 1/sigma prior gives mode mu = sample mean = 16027 exactly, sigma
// = sqrt(SS/(n+1))). BFGS/Powell land on the analytic mode to rel ~1e-8 and MLSL to ~5e-5 --
// all three are CLOSER to the true mode than the anchor, so rel 1e-6 parameter agreement with
// the anchor is unattainable by construction. Parameters therefore get rel 1e-3 against the
// anchor PLUS a tighter rel 1e-4 cross-check against the analytic mode; the maximum
// log-posterior IS optimizer-stable (flat surface at the mode) and keeps the brief's rel 1e-6
// against the anchor.
// B12 handoff: these are deliberate self-consistency tolerances for optimizer-dependent
// quantities; B12 replaces them with exact emitter-produced oracles for each optimizer.
void test_ungated_optimization_methods_estimate_and_match_anchor() {
    const OptimizationMethod methods[] = {OptimizationMethod::BFGS, OptimizationMethod::Powell,
                                          OptimizationMethod::MultilevelSingleLinkage};
    const double anchor_mu = 16025.112431170044;    // fixtures/estimation/map_normal.json
    const double anchor_sigma = 4820.336059004547;  // (NelderMead, exact C# oracle values)
    const double anchor_mll = -134.00568236169357;
    const double anchor_rel_tol = 1e-3;  // see TOLERANCES note above (B12 handoff)
    const double mll_rel_tol = 1e-6;

    // Analytic posterior mode under the Jeffreys 1/sigma prior (derived, not a hardcoded
    // oracle): mu = sample mean, sigma = sqrt(sum((x - mu)^2) / (n + 1)).
    const std::vector<double> data = sample_data();
    double mean = 0.0;
    for (double v : data) mean += v;
    mean /= static_cast<double>(data.size());
    double ss = 0.0;
    for (double v : data) ss += (v - mean) * (v - mean);
    const double analytic_mu = mean;
    const double analytic_sigma = std::sqrt(ss / static_cast<double>(data.size() + 1));
    const double analytic_rel_tol = 1e-4;  // MLSL's local NelderMead polish lands within ~5e-5

    for (OptimizationMethod method : methods) {
        UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
        MaximumAPosteriori map(model, method);  // gate is gone: must not throw

        CHECK_TRUE(map.estimate());
        CHECK_TRUE(map.is_estimated());
        CHECK_TRUE(map.status() ==
                   corehydro::numerics::math::optimization::OptimizationStatus::Success);
        CHECK_TRUE(map.total_function_evaluations() > 0);

        const auto& best = map.best_parameter_set().values;
        CHECK_TRUE(best.size() == 2);
        CHECK_TRUE(std::fabs(best[0] - anchor_mu) <= anchor_rel_tol * std::fabs(anchor_mu));
        CHECK_TRUE(std::fabs(best[1] - anchor_sigma) <= anchor_rel_tol * std::fabs(anchor_sigma));
        CHECK_TRUE(std::fabs(best[0] - analytic_mu) <= analytic_rel_tol * std::fabs(analytic_mu));
        CHECK_TRUE(std::fabs(best[1] - analytic_sigma) <=
                   analytic_rel_tol * std::fabs(analytic_sigma));
        CHECK_TRUE(std::fabs(map.maximum_log_likelihood() - anchor_mll) <=
                   mll_rel_tol * std::fabs(anchor_mll));

        // Sign convention holds for the new optimizers too (same 1e-9 identity the NelderMead
        // test asserts): maximum_log_likelihood() == log_likelihood(best) -- the log-POSTERIOR.
        std::vector<double> best_copy = best;  // mutable lvalue (M14 signature)
        CHECK_NEAR(map.maximum_log_likelihood(), model.log_likelihood(best_copy), 1e-9);
    }
}

void test_brent_on_two_parameter_model_throws() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    CHECK_THROWS(MaximumAPosteriori(model, OptimizationMethod::Brent));
}

// compute_leverage_diagnostics(): Diagnostics layer now ported (D3 un-stub). Before estimation
// it still throws (guard); after estimation it returns a real LeverageDiagnostics at the MAP
// point. Structural invariants only -- exact leverage values are D6 emitter fixtures.
void test_leverage_diagnostics_after_estimation() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);

    // Guard: throws before estimation.
    CHECK_THROWS(map.compute_leverage_diagnostics());

    CHECK_TRUE(map.estimate());
    auto diag = map.compute_leverage_diagnostics();

    CHECK_EQ(static_cast<int>(diag.observations().size()),
             static_cast<int>(sample_data().size()));
    CHECK_EQ(diag.number_of_parameters(), model.number_of_parameters());
    CHECK_NEAR(diag.total_leverage(),
               diag.total_observation_leverage() + diag.total_prior_leverage(), 1e-9);
}

void test_profile_likelihood_shape_and_finiteness() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    const int bins = 25;
    auto profiles = map.profile_likelihood(bins);
    CHECK_TRUE(profiles.size() == static_cast<std::size_t>(model.number_of_parameters()));
    const auto& best = map.best_parameter_set().values;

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

// get_observation_influence(): Nx(NumberOfParameters) Matrix, every entry finite.
void test_observation_influence_shape_and_finiteness() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    auto influence = map.get_observation_influence();
    CHECK_TRUE(influence.number_of_rows() == static_cast<int>(sample_data().size()));
    CHECK_TRUE(influence.number_of_columns() == model.number_of_parameters());

    for (int i = 0; i < influence.number_of_rows(); ++i)
        for (int j = 0; j < influence.number_of_columns(); ++j) CHECK_TRUE(std::isfinite(influence(i, j)));
}

// get_cooks_distance(): length n_obs, every entry >= 0 (it's a quadratic-form / p measure).
void test_cooks_distance_shape_and_nonnegative() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());

    auto cooks_d = map.get_cooks_distance();
    CHECK_TRUE(cooks_d.size() == sample_data().size());
    for (double d : cooks_d) CHECK_TRUE(std::isfinite(d) && d >= 0.0);
}

// set_optimizer_method()/clear_results(): switching methods (or calling clear_results directly)
// resets is_estimated()/status() to their pre-estimate state.
void test_set_optimizer_method_and_clear_results_reset_state() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori map(model, OptimizationMethod::NelderMead);
    CHECK_TRUE(map.estimate());
    CHECK_TRUE(map.is_estimated());

    map.clear_results();
    CHECK_TRUE(!map.is_estimated());
    CHECK_TRUE(map.status() == corehydro::numerics::math::optimization::OptimizationStatus::None);

    CHECK_TRUE(map.estimate());
    CHECK_TRUE(map.is_estimated());

    // Switching to a different method clears results and rebuilds the optimizer.
    map.set_optimizer_method(OptimizationMethod::DifferentialEvolution);
    CHECK_TRUE(!map.is_estimated());
    CHECK_TRUE(map.optimizer_method() == OptimizationMethod::DifferentialEvolution);

    // Setting the SAME method is a no-op (C# guards on method != current method): prior
    // results should survive.
    CHECK_TRUE(map.estimate());
    map.set_optimizer_method(OptimizationMethod::DifferentialEvolution);
    CHECK_TRUE(map.is_estimated());
}

// ======================================================================================
// BestFit v2.0.1 tests: explicit initial values constructor, true profiled posterior,
// 1-param MAP covariance, bounded posterior Hessian, covariance status/diagnostic,
// explicit covariance failures, and Moore-Penrose initialization covariance fallback.
// ======================================================================================

class SupportRestrictedQuadraticMapModel : public ModelBase {
   public:
    SupportRestrictedQuadraticMapModel(double rho, double lower_bound, double upper_bound,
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

// 1-parameter conjugate Normal-Normal model:
//   data ~ Normal(mu, sigma=2), prior mu ~ Normal(0, tau=2)
// Exact posterior precision = n / sigma^2 + 1 / tau^2.
class OneParamConjugateNormalMapModel : public ModelBase {
   public:
    OneParamConjugateNormalMapModel(std::vector<double> data, double sigma, double prior_mean,
                                    double prior_sd, double lower, double upper, double init,
                                    bool reject_outside_bounds = false)
        : data_(std::move(data)),
          sigma_(sigma),
          lower_(lower),
          upper_(upper),
          reject_outside_bounds_(reject_outside_bounds) {
        parameters_.emplace_back("Normal", "mu", init, lower, upper,
                                 std::make_unique<Normal>(prior_mean, prior_sd));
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

// 2-parameter model whose posterior Hessian has rank `active_rank` (0 or 1 of 2):
//   active_rank == 1: L(t0, t1) = -0.5 * t0^2 (flat in t1)
//   active_rank == 0: L(t0, t1) = 0.0         (completely flat)
class RankDeficientPosteriorModel : public ModelBase {
   public:
    explicit RankDeficientPosteriorModel(int active_rank) : active_rank_(active_rank) {
        parameters_.emplace_back("Test", "theta0", 0.5, -5.0, 5.0,
                                 std::make_unique<Uniform>(-5.0, 5.0));
        parameters_.emplace_back("Test", "theta1", 0.25, -5.0, 5.0,
                                 std::make_unique<Uniform>(-5.0, 5.0));
    }

    double data_log_likelihood(std::vector<double>& p) const override {
        if (p.size() != 2 || !std::isfinite(p[0]) || !std::isfinite(p[1])) {
            return -std::numeric_limits<double>::infinity();
        }
        return active_rank_ == 1 ? -0.5 * p[0] * p[0] : 0.0;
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
    int active_rank_;
};

void test_explicit_initial_values_constructor_and_validation() {
    UnivariateDistributionModel model(UnivariateDistributionType::Normal, sample_data());
    const double original_p0 = model.parameters()[0].value();
    const double original_p1 = model.parameters()[1].value();

    std::vector<double> custom_start{15000.0, 4500.0};
    MaximumAPosteriori map(model, OptimizationMethod::BFGS, custom_start);

    // Explicit start is stored on the estimator without mutating the model parameters.
    CHECK_NEAR(map.initial_values()[0], 15000.0, 1e-12);
    CHECK_NEAR(map.initial_values()[1], 4500.0, 1e-12);
    CHECK_NEAR(model.parameters()[0].value(), original_p0, 1e-12);
    CHECK_NEAR(model.parameters()[1].value(), original_p1, 1e-12);
    CHECK_TRUE(map.estimate());
    CHECK_NEAR(map.best_parameter_set().values[0], 16027.0, 1e-2);

    // Validation guards: wrong length, out-of-bounds, and non-finite initial values throw.
    CHECK_THROWS(MaximumAPosteriori(model, OptimizationMethod::BFGS, std::vector<double>{15000.0}));
    CHECK_THROWS(MaximumAPosteriori(
        model, OptimizationMethod::BFGS,
        std::vector<double>{model.parameters()[0].upper_bound() + 10.0, 4500.0}));
    CHECK_THROWS(MaximumAPosteriori(
        model, OptimizationMethod::BFGS,
        std::vector<double>{std::numeric_limits<double>::quiet_NaN(), 4500.0}));
    CHECK_THROWS(MaximumAPosteriori(
        model, OptimizationMethod::BFGS,
        std::vector<double>{std::numeric_limits<double>::infinity(), 4500.0}));
}

void test_true_profiled_posterior_and_supported_grid_points() {
    const double rho = 0.5;
    const double lower = -4.0;
    const double upper = 4.0;
    const double cutoff = -1.0;
    const int bins = 16;
    const double log_prior_const = -2.0 * std::log(upper - lower);

    SupportRestrictedQuadraticMapModel model(rho, lower, upper, {0.5, 0.5}, cutoff);
    MaximumAPosteriori map(model, OptimizationMethod::BFGS);
    map.set_compute_hessian(false);
    map.set_report_failure(true);
    CHECK_TRUE(map.estimate());

    auto profiles = map.profile_likelihood(bins);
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
            const double expected_profile =
                (-0.5 * actual(idx, 0) * actual(idx, 0)) + log_prior_const;
            CHECK_NEAR(actual(idx, 1), expected_profile, 1e-6);
            ++supported_count;
        }
    }
    CHECK_EQ(supported_count, 10);
    CHECK_EQ(unsupported_nan_count, 6);

    // Profiled posterior confidence intervals match sqrt(chi2_1(1 - alpha)), and respect is_fixed.
    const double alpha = 0.1;
    const double expected_half_width = std::sqrt(ChiSquared(1).inverse_cdf(1.0 - alpha));
    SupportRestrictedQuadraticMapModel full_model(rho, -10.0, 10.0, {0.5, 0.5}, -100.0);
    MaximumAPosteriori full_map(full_model, OptimizationMethod::BFGS);
    CHECK_TRUE(full_map.estimate());
    Matrix cis = full_map.parameter_confidence_intervals(alpha);
    CHECK_NEAR(cis(0, 0), -expected_half_width, 1e-4);
    CHECK_NEAR(cis(0, 1), expected_half_width, 1e-4);

    SupportRestrictedQuadraticMapModel fixed_model(rho, -10.0, 10.0, {0.5, 0.0}, -100.0);
    fixed_model.parameters()[1].set_is_fixed(true);
    MaximumAPosteriori fixed_map(fixed_model, OptimizationMethod::BFGS);
    CHECK_TRUE(fixed_map.estimate());
    Matrix fixed_cis = fixed_map.parameter_confidence_intervals(alpha);
    const double slice_half_width =
        std::sqrt((1.0 - rho * rho) * ChiSquared(1).inverse_cdf(1.0 - alpha));
    CHECK_NEAR(fixed_cis(0, 0), -slice_half_width, 1e-4);
    CHECK_NEAR(fixed_cis(0, 1), slice_half_width, 1e-4);
}

void test_one_parameter_map_covariance_and_bounded_hessian() {
    // Conjugate Normal(mu, sigma=2) with prior Normal(0, tau=2), n=5, mean=10:
    // Posterior precision = 5/4 + 1/4 = 1.5 -> Var_post = 2/3, mode = (5*10/4) / 1.5 = 25/3.
    std::vector<double> data{8.0, 9.0, 10.0, 11.0, 12.0};
    OneParamConjugateNormalMapModel model(data, 2.0, 0.0, 2.0, -20.0, 20.0, 5.0);
    MaximumAPosteriori map(model, OptimizationMethod::BFGS);

    CHECK_TRUE(map.covariance_status() == CovarianceComputationStatus::NotComputed);
    CHECK_TRUE(map.estimate());
    CHECK_NEAR(map.best_parameter_set().values[0], 25.0 / 3.0, 1e-5);

    Matrix cov(1, 1);
    CHECK_TRUE(map.try_get_covariance_matrix(cov));
    CHECK_TRUE(map.covariance_status() == CovarianceComputationStatus::Available);
    CHECK_TRUE(!map.covariance_diagnostic().has_value());
    CHECK_NEAR(cov(0, 0), 2.0 / 3.0, 1e-5);
    CHECK_NEAR(map.get_standard_errors()[0], std::sqrt(2.0 / 3.0), 1e-5);
    CHECK_NEAR(map.get_correlation_matrix()(0, 0), 1.0, 1e-12);

    Matrix infl = map.get_observation_influence();
    CHECK_EQ(infl.number_of_rows(), 5);
    CHECK_EQ(infl.number_of_columns(), 1);
    auto cooks = map.get_cooks_distance();
    CHECK_EQ(static_cast<int>(cooks.size()), 5);

    // Bounded posterior Hessian near lower bound with -inf outside [lower, upper].
    OneParamConjugateNormalMapModel bound_model({0.0005, 0.0005, 0.0005, 0.0005}, 1.0, 0.0, 10.0,
                                                0.0, 10.0, 1.0, /*reject_outside_bounds=*/true);
    MaximumAPosteriori bound_map(bound_model, OptimizationMethod::BFGS);
    CHECK_TRUE(bound_map.estimate());
    Matrix bound_cov(1, 1);
    CHECK_TRUE(bound_map.try_get_covariance_matrix(bound_cov));
    CHECK_TRUE(std::isfinite(bound_cov(0, 0)) && bound_cov(0, 0) > 0.0);
}

void test_rank_deficient_covariance_and_moore_penrose_initialization_fallback() {
    // 1. Rank-1 posterior information (H = [[-1, 0], [0, 0]]):
    //    Public covariance MUST fail and throw; initialization covariance MUST succeed via
    //    regularized Moore-Penrose SVD without changing public CovarianceStatus from Failed.
    RankDeficientPosteriorModel rank1_model(1);
    MaximumAPosteriori rank1_map(rank1_model, OptimizationMethod::BFGS);
    CHECK_TRUE(rank1_map.estimate());

    Matrix cov(2, 2);
    CHECK_TRUE(!rank1_map.try_get_covariance_matrix(cov));
    CHECK_TRUE(rank1_map.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_TRUE(rank1_map.covariance_diagnostic().has_value());
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) CHECK_EQ(cov(r, c), 0.0);
    CHECK_THROWS(rank1_map.get_covariance_matrix());
    CHECK_THROWS(rank1_map.get_observation_influence());
    CHECK_THROWS(rank1_map.get_cooks_distance());

    Matrix init_cov(2, 2);
    std::string init_diag;
    CHECK_TRUE(rank1_map.try_get_initialization_covariance_matrix(init_cov, init_diag));
    CHECK_TRUE(rank1_map.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_TRUE(init_diag.find("rank deficient (1 of 2)") != std::string::npos);
    CHECK_NEAR(init_cov(0, 0), 1.0, 1e-4);
    CHECK_TRUE(init_cov(1, 1) > 0.0);
    CHECK_NEAR(init_cov(0, 1), init_cov(1, 0), 1e-12);
    CholeskyDecomposition chol1(init_cov);
    CHECK_TRUE(chol1.is_positive_definite());

    // 2. Rank-0 (zero) posterior information: Moore-Penrose fallback still produces SPD init cov.
    RankDeficientPosteriorModel rank0_model(0);
    MaximumAPosteriori rank0_map(rank0_model, OptimizationMethod::BFGS);
    CHECK_TRUE(rank0_map.estimate());

    Matrix init_cov0(2, 2);
    std::string init_diag0;
    CHECK_TRUE(rank0_map.try_get_initialization_covariance_matrix(init_cov0, init_diag0));
    CHECK_TRUE(rank0_map.covariance_status() == CovarianceComputationStatus::Failed);
    CHECK_TRUE(init_diag0.find("rank deficient (0 of 2)") != std::string::npos);
    CHECK_TRUE(init_cov0(0, 0) > 0.0 && init_cov0(1, 1) > 0.0);
    CHECK_NEAR(init_cov0(0, 1), init_cov0(1, 0), 1e-12);
    CholeskyDecomposition chol0(init_cov0);
    CHECK_TRUE(chol0.is_positive_definite());

    // 3. Unestimated / no-Hessian -> initialization covariance returns false with zero matrix.
    rank0_map.clear_results();
    CHECK_TRUE(rank0_map.covariance_status() == CovarianceComputationStatus::NotComputed);
    CHECK_TRUE(!rank0_map.covariance_diagnostic().has_value());
    Matrix unest_cov(2, 2);
    std::string unest_diag;
    CHECK_TRUE(!rank0_map.try_get_initialization_covariance_matrix(unest_cov, unest_diag));
    CHECK_TRUE(!unest_diag.empty());
    CHECK_EQ(unest_cov(0, 0), 0.0);
    CHECK_EQ(unest_cov(1, 1), 0.0);

    // 4. Well-conditioned MAP -> initialization covariance returns exact public covariance.
    UnivariateDistributionModel well_model(UnivariateDistributionType::Normal, sample_data());
    MaximumAPosteriori well_map(well_model, OptimizationMethod::BFGS);
    CHECK_TRUE(well_map.estimate());
    Matrix well_init_cov(2, 2);
    std::string well_init_diag;
    CHECK_TRUE(well_map.try_get_initialization_covariance_matrix(well_init_cov, well_init_diag));
    CHECK_TRUE(well_map.covariance_status() == CovarianceComputationStatus::Available);
    CHECK_TRUE(well_init_diag.empty());
    Matrix well_pub_cov = well_map.get_covariance_matrix();
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) CHECK_NEAR(well_init_cov(r, c), well_pub_cov(r, c), 1e-12);
}

}  // namespace

int main() {
    test_estimate_succeeds_with_nelder_mead();
    test_sign_convention_matches_log_likelihood();
    test_loose_anchor_to_mle_fit();
    test_covariance_matrix_is_symmetric_and_positive_definite();
    test_aic_and_bic_match_goodness_of_fit();
    test_parameter_confidence_intervals_bracket_the_estimate();
    test_ungated_optimization_methods_estimate_and_match_anchor();
    test_brent_on_two_parameter_model_throws();
    test_leverage_diagnostics_after_estimation();
    test_profile_likelihood_shape_and_finiteness();
    test_observation_influence_shape_and_finiteness();
    test_cooks_distance_shape_and_nonnegative();
    test_set_optimizer_method_and_clear_results_reset_state();

    // BestFit v2.0.1 tests.
    test_explicit_initial_values_constructor_and_validation();
    test_true_profiled_posterior_and_supported_grid_points();
    test_one_parameter_map_covariance_and_bounded_hessian();
    test_rank_deficient_covariance_and_moore_penrose_initialization_fallback();

    return chtest::summary("maximum_a_posteriori");
}
