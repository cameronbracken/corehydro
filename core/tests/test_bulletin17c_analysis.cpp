// Structural / behavioral tests for corehydro::analyses::Bulletin17CAnalysis (A7): the
// point-estimate GMM fit + the DEFAULT MultivariateNormal uncertainty-quantification path.
//
// These transcribe the STRUCTURAL C# tests from
//   RMC.BestFit.Tests/Univariate/Bulletin17CAnalysisTests.cs
// that exercise the ported A7 surface (construction, the default point estimator, the
// UncertaintyMethod enum, ClearResults lifecycle, Validate, unestimated-getter nulls). Per the
// Phase-8 policy there are NO seeded GMM/MVN oracle NUMBERS here -- the exact fitted parameters,
// covariance, and CI widths depend on the seeded optimizer + MVN stream and are the A11 dotnet
// emitter's job. A real run() over a small flood frame is included but only its STRUCTURAL /
// finite / monotone properties are asserted, never exact quantile numbers.
//
// DELIBERATE DEVIATION exercised here (documented in the header + report): the shipped default
// UncertaintyMethod is MultivariateNormal, NOT the C# ctor's LinkedMultivariateNormal (which is
// deferred to Phase 9 and would throw). So the C# test
// Constructor_DefaultUncertaintyMethod_IsLinkedMultivariateNormal is transcribed as
// test_default_uncertainty_method_is_multivariate_normal (asserting MVN).
//
// SKIPPED C# test methods (reasons in the report):
//   * XmlSerialization_RoundTrip_PreservesConfiguration, ToXElement_HasExpectedRootName,
//     Constructor_NullXmlOrModel_Throws -- XML (de)serialization surface, dropped project-wide.
//   * UncertaintyMethod_SettingDifferentValue_RaisesPropertyChange,
//     UncertaintyMethod_SettingSameValue_DoesNotRaisePropertyChange -- INotifyPropertyChanged;
//     no notification system in this port. (The state change itself -- setting a new method
//     clears results -- is a Phase-9 concern since the LinkedMVN default path is deferred.)
//   * CohnConfidenceIntervalResult_* -- the Cohn CI DTO lands in A9.
//
// X8 (LinkedMultivariateNormal) un-gates the LinkedMVN dispatch arm. The C# *Link* / GammaWeds* /
// PearsonScaleLink / PositiveParameterLink reflection tests (formerly deferred) are now transcribed
// as C++-only helper oracles in the X8 section below (the reflection probing becomes direct friend
// access). The C# Constructor_DefaultUncertaintyMethod_IsLinkedMultivariateNormal stays transcribed
// as the MVN-default deviation (the shipped C++ default is still MultivariateNormal, see the header).
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "corehydro/analyses/support/bootstrap_diagnostics.hpp"
#include "corehydro/analyses/support/cohn_confidence_interval_result.hpp"
#include "corehydro/analyses/univariate/bulletin17c_analysis.hpp"
#include "corehydro/models/data_frame/data_collections/exact_series.hpp"
#include "corehydro/models/data_frame/data_collections/interval_series.hpp"
#include "corehydro/models/data_frame/data_collections/threshold_series.hpp"
#include "corehydro/models/data_frame/data_collections/uncertain_series.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/data_frame/data_types/interval_data.hpp"
#include "corehydro/models/data_frame/data_types/threshold_data.hpp"
#include "corehydro/models/data_frame/data_types/uncertain_data.hpp"
#include "corehydro/models/link_functions/asinh_link.hpp"
#include "corehydro/models/link_functions/log_asinh_link.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/univariate_distribution/bulletin17c_distribution.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/log_normal.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/functions/identity_link.hpp"
#include "corehydro/numerics/functions/yeo_johnson_link.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

// Friend accessor for the private A8 acceleration_constants() method (C# private; not called on
// the shipped Bootstrap path -- see the header). Declared a friend in the analysis header so the
// C++-only determinism ctest can reach it without widening the public API.
namespace corehydro::analyses {
struct Bulletin17CAnalysisTestAccess {
    static std::vector<double> acceleration_constants(Bulletin17CAnalysis& a,
                                                      const std::vector<double>& theta_hats) {
        return a.acceleration_constants(theta_hats);
    }

    // T20b: the C# `:P0` percent formatter (private static; the MVN arm's abort message needs it).
    static std::string format_p0(double value) { return Bulletin17CAnalysis::format_p0(value); }

    // A9 Cohn CI building blocks (private in the class; reached here without widening the API).
    static std::vector<double> clamp_for_covariance(const std::vector<double>& p) {
        return Bulletin17CAnalysis::clamp_for_covariance(p);
    }
    static std::vector<double> clamp_for_quantile(const std::vector<double>& p) {
        return Bulletin17CAnalysis::clamp_for_quantile(p);
    }
    static double weighted_covariance(const std::vector<double>& x, const std::vector<double>& y,
                                      const std::vector<double>& w) {
        return Bulletin17CAnalysis::weighted_covariance(x, y, w);
    }
    static std::tuple<double, double, double, double> cohn_adjusted_student_t_ci(
        double q_hat, double var_q, double cov_q_se, double var_se, double confidence_level) {
        return Bulletin17CAnalysis::cohn_adjusted_student_t_ci(q_hat, var_q, cov_q_se, var_se,
                                                              confidence_level);
    }
    static void enforce_monotonicity(std::vector<double>& lower_ci, std::vector<double>& upper_ci,
                                     int n_prob) {
        Bulletin17CAnalysis::enforce_monotonicity(lower_ci, upper_ci, n_prob);
    }
    static std::pair<std::vector<std::vector<double>>, std::vector<double>> build_quadrature_grid(
        Bulletin17CAnalysis& a, const std::vector<double>& mean,
        const corehydro::numerics::math::linalg::Matrix& covariance, int dimension,
        int n_nodes_per_dim) {
        return a.build_quadrature_grid(mean, covariance, dimension, n_nodes_per_dim);
    }

    // X8 LinkedMVN link-builder helpers (private static; reached here for the C++-only oracle
    // ctests transcribed from the C# reflection tests).
    using ASinHLink = corehydro::models::link_functions::ASinHLink;
    using LogASinHLink = corehydro::models::link_functions::LogASinHLink;
    static ASinHLink create_location_link(double c, double se, double weds) {
        return Bulletin17CAnalysis::create_location_link(c, se, weds);
    }
    static ASinHLink create_pearson_location_link(double c, double se, double g, double weds) {
        return Bulletin17CAnalysis::create_pearson_location_link(c, se, g, weds);
    }
    static double orient_gamma_weds_for_link(double g, double raw_weds) {
        return Bulletin17CAnalysis::orient_gamma_weds_for_link(g, raw_weds);
    }
    static ASinHLink create_gamma_shape_link(double g, double gse, double dir) {
        return Bulletin17CAnalysis::create_gamma_shape_link(g, gse, dir);
    }
    static LogASinHLink create_positive_parameter_link(double c, double se) {
        return Bulletin17CAnalysis::create_positive_parameter_link(c, se);
    }
    static LogASinHLink create_pearson_scale_link(double c, double se) {
        return Bulletin17CAnalysis::create_pearson_scale_link(c, se);
    }
    static double smooth_step(double e0, double e1, double x) {
        return Bulletin17CAnalysis::smooth_step(e0, e1, x);
    }
    static double standardized_magnitude(double est, double se) {
        return Bulletin17CAnalysis::standardized_magnitude(est, se);
    }

    // v2.0.1 covariance-failure test seams (mirrors C# reflection setup in Bulletin17CAnalysisTests).
    static void set_estimated(Bulletin17CAnalysis& a, bool v) { a.set_is_estimated(v); }
    static void set_empty_analysis_results(Bulletin17CAnalysis& a) {
        a.analysis_results_.emplace();
    }
    static void inject_throwing_covariance_gmm(Bulletin17CAnalysis& a,
                                               const std::vector<double>& theta_hat) {
        int p = static_cast<int>(theta_hat.size());
        auto fail_flag = std::make_shared<bool>(false);
        std::vector<double> lowers(static_cast<std::size_t>(p));
        std::vector<double> uppers(static_cast<std::size_t>(p));
        for (int i = 0; i < p; ++i) {
            lowers[static_cast<std::size_t>(i)] = theta_hat[static_cast<std::size_t>(i)] - 100.0;
            uppers[static_cast<std::size_t>(i)] = theta_hat[static_cast<std::size_t>(i)] + 100.0;
        }
        auto moment_fn = [fail_flag, p](const std::vector<double>&)
            -> corehydro::estimation::MomentConditionResult {
            if (*fail_flag) {
                throw std::runtime_error("Forced GMM covariance failure for test fixture.");
            }
            return corehydro::estimation::MomentConditionResult{
                corehydro::numerics::math::linalg::Vector(
                    std::vector<double>(static_cast<std::size_t>(p), 0.0)),
                corehydro::numerics::math::linalg::Matrix::identity(p)};
        };
        a.gmm_.emplace(corehydro::estimation::MomentConditionFunction(moment_fn), p, p, 50,
                       theta_hat, lowers, uppers);
        a.gmm_->estimate();
        *fail_flag = true;
    }
    static std::optional<std::vector<Bulletin17CAnalysis::ParameterSet>>
    get_parameter_sets_mvn(Bulletin17CAnalysis& a) {
        return a.get_parameter_sets_from_multivariate_normal();
    }
    static std::optional<std::vector<Bulletin17CAnalysis::ParameterSet>>
    get_parameter_sets_linked_mvn(Bulletin17CAnalysis& a) {
        return a.get_parameter_sets_from_linked_multivariate_normal();
    }
};
}  // namespace corehydro::analyses

using corehydro::analyses::BootstrapDiagnostics;
using corehydro::analyses::Bulletin17CAnalysis;
using corehydro::analyses::Bulletin17CAnalysisTestAccess;
using corehydro::analyses::UncertaintyMethod;
using corehydro::models::Bulletin17CDistribution;
using corehydro::models::DataFrame;
using corehydro::models::ExactSeries;
using corehydro::models::IntervalData;
using corehydro::models::IntervalSeries;
using PET = corehydro::estimation::PointEstimateType;
using UDT = corehydro::numerics::distributions::UnivariateDistributionType;

namespace {

// Deterministic flood-like fixture, mirroring the C# inline LogNormal(8,0.4) draws. The ported
// Mersenne Twister is bit-exact, so these 50 values match the C# InlineFloodData exactly.
std::vector<double> flood_data() {
    return corehydro::numerics::distributions::LogNormal(8.0, 0.4).generate_random_values(50, 12345);
}

std::unique_ptr<Bulletin17CDistribution> make_lp3_model() {
    DataFrame df;
    df.set_exact_series(ExactSeries(flood_data()));
    df.calculate_plotting_positions();
    return std::make_unique<Bulletin17CDistribution>(std::move(df), UDT::LogPearsonTypeIII);
}

// T19: the same flood-like data PLUS one interval-censored observation, forcing
// get_parameter_sets_from_parametric_bootstrap()'s `clone_with_data_frame_flag` TRUE (mirrors
// fixtures/analyses/bulletin17c_analysis_smoke.json's lp3_bootstrap_warm_start case, which pins
// only the deterministic quantities -- see this file's header note on why the ensemble-aggregate
// mean_curve is NOT cross-language pinned there).
std::unique_ptr<Bulletin17CDistribution> make_lp3_model_with_interval() {
    DataFrame df;
    df.set_exact_series(ExactSeries(flood_data()));
    df.set_interval_series(IntervalSeries({IntervalData(50, 2600.0, 2800.0, 3000.0)}));
    df.calculate_plotting_positions();
    return std::make_unique<Bulletin17CDistribution>(std::move(df), UDT::LogPearsonTypeIII);
}

// ---- Constructor wires all required state (C# Constructor_WithModel_InitializesAllRequiredState) ----
void test_constructor_initializes_state() {
    auto model = make_lp3_model();
    Bulletin17CDistribution* raw = model.get();
    Bulletin17CAnalysis analysis(std::move(model));

    CHECK_TRUE(&analysis.bulletin17c_distribution() == raw);  // same model object
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
    CHECK_TRUE(analysis.gmm() == nullptr);                    // GMM created lazily in run()
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
}

// ---- Default point estimator is PosteriorMode (C# Constructor_DefaultPointEstimator_...) ----
void test_default_point_estimator_is_posterior_mode() {
    Bulletin17CAnalysis analysis(make_lp3_model());
    CHECK_TRUE(analysis.bayesian_analysis().point_estimator() == PET::PosteriorMode);
}

// ---- Default uncertainty method is MultivariateNormal (SHIPPED DEVIATION from C# LinkedMVN) ----
void test_default_uncertainty_method_is_multivariate_normal() {
    Bulletin17CAnalysis analysis(make_lp3_model());
    CHECK_TRUE(analysis.uncertainty_method() == UncertaintyMethod::MultivariateNormal);
}

// ---- Null model throws (C# Constructor_NullModel_Throws) ----
void test_null_model_throws() {
    CHECK_THROWS(Bulletin17CAnalysis(std::unique_ptr<Bulletin17CDistribution>(nullptr)));
}

// ---- UncertaintyMethod enum pins exactly four members in C# order (C# UncertaintyMethod_EnumHasFourMembers) ----
void test_uncertainty_method_enum_has_four_members() {
    CHECK_EQ(static_cast<int>(UncertaintyMethod::MultivariateNormal), 0);
    CHECK_EQ(static_cast<int>(UncertaintyMethod::LinkedMultivariateNormal), 1);
    CHECK_EQ(static_cast<int>(UncertaintyMethod::Bootstrap), 2);
    CHECK_EQ(static_cast<int>(UncertaintyMethod::BiasCorrectedBootstrap), 3);
}

// ---- ClearResults resets to un-estimated, preserves the model (C# ClearResults_...) ----
void test_clear_results_resets() {
    auto model = make_lp3_model();
    Bulletin17CDistribution* raw = model.get();
    Bulletin17CAnalysis analysis(std::move(model));

    analysis.clear_results();

    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
    CHECK_TRUE(analysis.gmm() == nullptr);
    CHECK_TRUE(&analysis.bulletin17c_distribution() == raw);
}

// ---- Validate is valid for a good LP3 fixture (C# Validate_GoodFixture_IsValid) ----
void test_validate_good_fixture_is_valid() {
    Bulletin17CAnalysis analysis(make_lp3_model());
    CHECK_TRUE(analysis.validate().is_valid);
}

// ---- Validate propagates a model failure -- no DataFrame (C# Validate_InvalidModel_...) ----
void test_validate_invalid_model_propagates() {
    Bulletin17CAnalysis analysis(std::make_unique<Bulletin17CDistribution>());  // default: no frame
    auto result = analysis.validate();
    CHECK_TRUE(!result.is_valid);
    CHECK_TRUE(result.validation_messages.size() > 0);
}

// ---- Getters return null before estimation (C# GetDistribution / GetPointEstimateDistribution) ----
void test_getters_null_when_unestimated() {
    Bulletin17CAnalysis analysis(make_lp3_model());
    CHECK_TRUE(analysis.get_distribution(0) == nullptr);
    CHECK_TRUE(analysis.get_point_estimate_distribution() == nullptr);
    CHECK_TRUE(analysis.get_point_estimate_distribution(PET::PosteriorMean) == nullptr);
}

// ---- A real run() through the DEFAULT MVN path: structural / finite / monotone only ----
void test_run_multivariate_normal_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->bayesian_analysis().set_output_length(200);  // keep the MVN draw count small/fast
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);

    const auto* results = analysis->analysis_results();
    CHECK_TRUE(results != nullptr);
    if (results != nullptr) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(results->mode_curve.size(), n);
        CHECK_EQ(results->confidence_intervals.size(), n);
        // Finite goodness-of-fit scalars.
        CHECK_TRUE(std::isfinite(results->aic));
        CHECK_TRUE(std::isfinite(results->bic));
        CHECK_TRUE(std::isfinite(results->rmse));
        CHECK_TRUE(std::isfinite(results->erl));
        // Mode curve is a quantile curve. The default ProbabilityOrdinates hold ASCENDING
        // exceedance probabilities, so mode_curve[i] = inverse_cdf(1 - ordinate[i]) DESCENDS.
        for (std::size_t i = 1; i < n; ++i)
            CHECK_TRUE(results->mode_curve[i] <= results->mode_curve[i - 1]);
        // Each CI brackets the mode curve.
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(results->confidence_intervals[i][0] <= results->mode_curve[i]);
            CHECK_TRUE(results->confidence_intervals[i][1] >= results->mode_curve[i]);
        }
    }

    // Positive-path getters resolve to live distributions once estimated.
    CHECK_TRUE(analysis->get_distribution(0) != nullptr);
    CHECK_TRUE(analysis->get_point_estimate_distribution() != nullptr);
}

// ---- A real run() through the BiasCorrectedBootstrap (pivotal-bootstrap) UQ path (X9, reworked
//      in T20): run() completes (no throw) and produces a populated, structural / finite /
//      monotone UncertaintyAnalysisResults with lower <= mode <= upper. The cross-language oracle
//      lives in the fixture (lp3_bias_corrected_bootstrap pins the ensemble-derived mean_curve and
//      the full boot_* surface against the real C#); this covers the same-language invariants the
//      fixture does not spell out. ----
void test_run_pivot_bootstrap_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->set_uncertainty_method(UncertaintyMethod::BiasCorrectedBootstrap);
    const int b = 30;  // small replicate count keeps the re-fit loop fast
    analysis->bayesian_analysis().set_output_length(b);
    analysis->run();  // no longer throws once X9 ships the pivot dispatch arm

    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);
    // T20: nothing was degraded or aborted -- the ensemble published, which also proves the
    // Phase-3 discard never tripped the T19 exact-count guard on this configuration.
    CHECK_TRUE(analysis->uncertainty_diagnostic_message().empty());

    // NOTE: unlike the LinkedMVN path, the pivot method builds a LOCAL LinkController (C# 2340) and
    // never installs one on the distribution, so there is no link-controller restore to assert here.

    // Diagnostics populated with the replicate accounting identity (Phase 1 fits B replicates).
    const auto* diag = analysis->bootstrap_results();
    CHECK_TRUE(diag != nullptr);
    if (diag != nullptr) {
        CHECK_EQ(diag->total_replicates(), b);
        // valid = total - failed by construction, so re-checking the sum against b is redundant
        // with the line above; assert instead that real fits actually succeeded (not all fell back).
        CHECK_TRUE(diag->valid_replicates() >= 1);
        // T20: RetainedReplicates is populated BY THIS ARM (C# 2447-2450) -- it no longer reads
        // through the legacy fallback to valid_replicates(). Every Phase-3 draw survives here.
        CHECK_EQ(diag->retained_replicates(), b);
        CHECK_EQ(diag->transform_failures(), 0);
        // T20: the z-limit became a CLIP (C# 2409), so IncrementPivotRejection is called nowhere.
        CHECK_EQ(diag->pivot_rejections(), 0);
    }

    // The stored posterior ensemble holds >= 2 finite parameter sets.
    const auto& results_bayes = analysis->bayesian_analysis().results();
    CHECK_TRUE(results_bayes.has_value());
    if (results_bayes.has_value()) {
        CHECK_TRUE(results_bayes->output.size() >= 2);
        for (const auto& ps : results_bayes->output)
            for (double v : ps.values) CHECK_TRUE(std::isfinite(v));
    }

    const auto* results = analysis->analysis_results();
    CHECK_TRUE(results != nullptr);
    if (results != nullptr) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(results->mode_curve.size(), n);
        CHECK_EQ(results->mean_curve.size(), n);
        CHECK_EQ(results->confidence_intervals.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(std::isfinite(results->mode_curve[i]));
            CHECK_TRUE(std::isfinite(results->mean_curve[i]));
        }
        // Mode curve DESCENDS on ascending exceedance ordinates (same as the MVN/Bootstrap tests).
        for (std::size_t i = 1; i < n; ++i)
            CHECK_TRUE(results->mode_curve[i] <= results->mode_curve[i - 1]);
        // Each CI brackets the mode curve.
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(results->confidence_intervals[i][0] <= results->mode_curve[i]);
            CHECK_TRUE(results->confidence_intervals[i][1] >= results->mode_curve[i]);
        }
    }
}

// ---- A real run() through the LinkedMultivariateNormal UQ path (X8): structural / finite /
//      monotone, ensemble size >= 2, and the identity LinkController restored afterward. The
//      exact seeded draw numbers are the X12 emitter's job -- only structural invariants here. ----
void test_run_linked_multivariate_normal_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->set_uncertainty_method(UncertaintyMethod::LinkedMultivariateNormal);
    analysis->bayesian_analysis().set_output_length(200);  // keep the LHS draw count small/fast
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);

    // The finally-guard restores the identity (empty) LinkController on every exit path.
    CHECK_EQ(analysis->bulletin17c_distribution().link_controller().count(), 0);

    // The stored posterior ensemble holds >= 2 finite parameter sets.
    const auto& results_bayes = analysis->bayesian_analysis().results();
    CHECK_TRUE(results_bayes.has_value());
    if (results_bayes.has_value()) {
        CHECK_TRUE(results_bayes->output.size() >= 2);
        for (const auto& ps : results_bayes->output)
            for (double v : ps.values) CHECK_TRUE(std::isfinite(v));
    }

    const auto* results = analysis->analysis_results();
    CHECK_TRUE(results != nullptr);
    if (results != nullptr) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(results->mode_curve.size(), n);
        CHECK_EQ(results->confidence_intervals.size(), n);
        CHECK_TRUE(std::isfinite(results->aic));
        CHECK_TRUE(std::isfinite(results->bic));
        CHECK_TRUE(std::isfinite(results->rmse));
        CHECK_TRUE(std::isfinite(results->erl));
        // Mode curve DESCENDS on ascending exceedance ordinates.
        for (std::size_t i = 1; i < n; ++i)
            CHECK_TRUE(results->mode_curve[i] <= results->mode_curve[i - 1]);
        // Each CI brackets the mode curve.
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(results->confidence_intervals[i][0] <= results->mode_curve[i]);
            CHECK_TRUE(results->confidence_intervals[i][1] >= results->mode_curve[i]);
        }
    }
}

// ============================ A8: parametric bootstrap + jackknife ============================

// ---- BootstrapDiagnostics counters (transcribed from BootstrapDiagnosticsTests.cs, non-XML) ----
void test_bootstrap_diagnostics_defaults_all_zero() {
    BootstrapDiagnostics d;
    CHECK_EQ(d.total_replicates(), 0);
    CHECK_EQ(d.failed_replicates(), 0);
    CHECK_EQ(d.valid_replicates(), 0);
    CHECK_EQ(d.total_retries(), 0);
    CHECK_EQ(d.total_function_evaluations(), 0);
    CHECK_EQ(d.pivot_rejections(), 0);
    CHECK_EQ(d.mahalanobis_rejections(), 0);
}

void test_bootstrap_diagnostics_rates_zero_when_no_replicates() {
    BootstrapDiagnostics d;
    CHECK_EQ(d.failure_rate(), 0.0);
    CHECK_EQ(d.average_retries(), 0.0);
    CHECK_EQ(d.average_function_evaluations(), 0.0);
    CHECK_EQ(d.pivot_rejection_rate(), 0.0);
    CHECK_EQ(d.mahalanobis_rejection_rate(), 0.0);
}

void test_bootstrap_diagnostics_valid_equals_total_minus_failed() {
    BootstrapDiagnostics d;
    d.set_total_replicates(100);
    for (int i = 0; i < 7; i++) d.increment_failed();
    CHECK_EQ(d.valid_replicates(), 93);
}

void test_bootstrap_diagnostics_failure_rate() {
    BootstrapDiagnostics d;
    d.set_total_replicates(200);
    for (int i = 0; i < 50; i++) d.increment_failed();
    CHECK_NEAR(d.failure_rate(), 0.25, 1e-12);
}

void test_bootstrap_diagnostics_add_retries_accumulates() {
    BootstrapDiagnostics d;
    d.set_total_replicates(10);
    d.add_retries(3);
    d.add_retries(7);
    CHECK_EQ(d.total_retries(), 10);
    CHECK_NEAR(d.average_retries(), 1.0, 1e-12);
}

void test_bootstrap_diagnostics_add_function_evaluations_accumulates() {
    BootstrapDiagnostics d;
    d.set_total_replicates(4);
    d.add_function_evaluations(20);
    d.add_function_evaluations(20);
    CHECK_EQ(d.total_function_evaluations(), 40);
    CHECK_NEAR(d.average_function_evaluations(), 10.0, 1e-12);
}

void test_bootstrap_diagnostics_pivot_rejection() {
    BootstrapDiagnostics d;
    d.set_total_replicates(100);
    d.increment_pivot_rejection();
    d.increment_pivot_rejection();
    CHECK_EQ(d.pivot_rejections(), 2);
    CHECK_NEAR(d.pivot_rejection_rate(), 0.02, 1e-12);
}

void test_bootstrap_diagnostics_mahalanobis_rejection() {
    BootstrapDiagnostics d;
    d.set_total_replicates(50);
    d.increment_mahalanobis_rejection();
    CHECK_EQ(d.mahalanobis_rejections(), 1);
    CHECK_NEAR(d.mahalanobis_rejection_rate(), 0.02, 1e-12);
}

// ---- v2.0.1 BootstrapDiagnostics updates (transcribed from BootstrapDiagnosticsTests.cs) ----

void test_bootstrap_diagnostics_t19_new_counters_default_zero() {
    BootstrapDiagnostics d;
    CHECK_EQ(d.attempted_replicates(), 0);
    CHECK_EQ(d.attempted_realizations(), 0);
    CHECK_EQ(d.bound_repairs(), 0);
    CHECK_EQ(d.bound_repair_rate(), 0.0);
    CHECK_EQ(d.transform_failures(), 0);
    CHECK_EQ(d.status_success_count(), 0);
    CHECK_EQ(d.status_maximum_iterations_count(), 0);
    CHECK_EQ(d.status_maximum_function_evaluations_count(), 0);
    CHECK_EQ(d.status_failure_count(), 0);
    CHECK_EQ(d.status_none_count(), 0);
    CHECK_EQ(d.optimizer_fallbacks(), 0);
}

// v2.0.1: AttemptedReplicates is per requested replicate (TotalReplicates when > 0), while
// AttemptedRealizations tracks fresh data realizations drawn (falling back to AttemptedReplicates
// when never incremented).
void test_bootstrap_diagnostics_attempted_replicates_and_realizations() {
    BootstrapDiagnostics d;
    d.set_total_replicates(50);
    CHECK_EQ(d.attempted_replicates(), 50);
    CHECK_EQ(d.attempted_realizations(), 50);  // never incremented -> falls back to attempted_replicates
    d.increment_attempted();
    d.increment_attempted();
    CHECK_EQ(d.attempted_replicates(), 50);    // stays per requested replicate
    CHECK_EQ(d.attempted_realizations(), 2);   // explicit realization count wins

    // When TotalReplicates is not recorded (0), AttemptedReplicates falls back to AttemptedRealizations.
    BootstrapDiagnostics d_zero_total;
    d_zero_total.increment_attempted();
    d_zero_total.increment_attempted();
    d_zero_total.increment_attempted();
    CHECK_EQ(d_zero_total.attempted_replicates(), 3);
    CHECK_EQ(d_zero_total.attempted_realizations(), 3);
}

// C# RetainedReplicates_NotRecorded_FallsBackToValidReplicates.
void test_bootstrap_diagnostics_retained_replicates_fallback() {
    BootstrapDiagnostics d;
    d.set_total_replicates(50);
    for (int i = 0; i < 8; i++) d.increment_failed();

    CHECK_EQ(d.retained_replicates(), 42);  // unset retained count falls back to valid_replicates()

    d.set_retained_replicates(40);
    CHECK_EQ(d.retained_replicates(), 40);  // an explicit retained count wins over the fallback
}

// C# RecordGMMStatus_RoutesEveryStatusToItsCounter (v2.0.1: LineSearchFailed -> status_failure_count).
void test_bootstrap_diagnostics_record_gmm_status_routes_every_status() {
    using corehydro::numerics::math::optimization::OptimizationStatus;
    BootstrapDiagnostics d;

    d.record_gmm_status(OptimizationStatus::Success);
    d.record_gmm_status(OptimizationStatus::MaximumIterationsReached);
    d.record_gmm_status(OptimizationStatus::MaximumIterationsReached);
    d.record_gmm_status(OptimizationStatus::MaximumFunctionEvaluationsReached);
    d.record_gmm_status(OptimizationStatus::Failure);
    d.record_gmm_status(OptimizationStatus::LineSearchFailed);
    d.record_gmm_status(OptimizationStatus::None);

    CHECK_EQ(d.status_success_count(), 1);
    CHECK_EQ(d.status_maximum_iterations_count(), 2);
    CHECK_EQ(d.status_maximum_function_evaluations_count(), 1);
    CHECK_EQ(d.status_failure_count(), 2);  // Failure + LineSearchFailed
    CHECK_EQ(d.status_none_count(), 1);
}

// C# BoundRepairs / BoundRepairRate (v2.0.1).
void test_bootstrap_diagnostics_bound_repairs_and_rate() {
    BootstrapDiagnostics d;
    d.set_total_replicates(100);
    for (int i = 0; i < 11; ++i) d.increment_bound_repair();
    CHECK_EQ(d.bound_repairs(), 11);
    CHECK_NEAR(d.bound_repair_rate(), 0.11, 1e-12);
}

// C# IncrementTransformFailure_IndependentOfPivotRejections.
void test_bootstrap_diagnostics_transform_failure_independent_of_pivot_rejection() {
    BootstrapDiagnostics d;
    d.increment_transform_failure();
    d.increment_transform_failure();
    d.increment_pivot_rejection();

    CHECK_EQ(d.transform_failures(), 2);
    CHECK_EQ(d.pivot_rejections(), 1);
}

// AddOptimizerFallbacks: accumulates like AddRetries/AddFunctionEvaluations; a non-positive count
// is a no-op (C# `if (count > 0) Interlocked.Add(...)`).
void test_bootstrap_diagnostics_add_optimizer_fallbacks_accumulates() {
    BootstrapDiagnostics d;
    d.add_optimizer_fallbacks(2);
    d.add_optimizer_fallbacks(3);
    d.add_optimizer_fallbacks(0);
    d.add_optimizer_fallbacks(-1);
    CHECK_EQ(d.optimizer_fallbacks(), 5);
}

// C# RatesAndCounts_ArePerRequestedReplicate (v2.0.1): rates divide by AttemptedReplicates
// (requested count), while AttemptedRealizations tracks retries separately.
void test_bootstrap_diagnostics_rates_per_requested_replicate() {
    BootstrapDiagnostics d;
    d.set_total_replicates(1000);
    for (int i = 0; i < 1000 + 9 * 100; ++i) d.increment_attempted();
    for (int i = 0; i < 100; ++i) d.increment_failed();
    d.add_retries(9 * 100);

    CHECK_EQ(d.attempted_realizations(), 1900);
    CHECK_EQ(d.attempted_replicates(), 1000);
    CHECK_EQ(d.valid_replicates(), 900);
    CHECK_NEAR(d.failure_rate(), 0.10, 1e-12);
    CHECK_NEAR(d.average_retries(), 0.9, 1e-12);
}

// ---- AccelerationConstants determinism (C++-only): deterministic given a fixed frame, finite,
//      length p (no PRNG in the jackknife). ----
void test_acceleration_constants_deterministic() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->run();  // MVN default fits the GMM point estimate
    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);

    std::vector<double> theta = analysis->gmm()->best_parameter_set().values;
    int p = analysis->bulletin17c_distribution().number_of_parameters();

    std::vector<double> a1 = Bulletin17CAnalysisTestAccess::acceleration_constants(*analysis, theta);
    std::vector<double> a2 = Bulletin17CAnalysisTestAccess::acceleration_constants(*analysis, theta);

    CHECK_EQ(static_cast<int>(a1.size()), p);
    CHECK_EQ(static_cast<int>(a2.size()), p);
    for (int i = 0; i < p; ++i) {
        CHECK_TRUE(std::isfinite(a1[static_cast<std::size_t>(i)]));
        CHECK_EQ(a1[static_cast<std::size_t>(i)], a2[static_cast<std::size_t>(i)]);  // deterministic
    }
}

// ---- A real run() through the Bootstrap UQ path: structural / finite / monotone + diagnostics. ----
void test_run_bootstrap_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->set_uncertainty_method(UncertaintyMethod::Bootstrap);
    const int b = 30;  // small replicate count keeps the re-fit loop fast
    analysis->bayesian_analysis().set_output_length(b);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);

    // Diagnostics populated with the replicate accounting identity.
    const auto* diag = analysis->bootstrap_results();
    CHECK_TRUE(diag != nullptr);
    if (diag != nullptr) {
        CHECK_EQ(diag->total_replicates(), b);
        // valid = total - failed by construction, so re-checking the sum against b is redundant
        // with the line above; assert instead that real fits actually succeeded (not all fell back).
        CHECK_TRUE(diag->valid_replicates() >= 1);

        // v2.0.1: parametric bootstrap records attempted_realizations, GMM statuses, and
        // retained_replicates; Mahalanobis rejection is removed.
        CHECK_EQ(diag->attempted_replicates(), diag->total_replicates());
        CHECK_TRUE(diag->attempted_realizations() >= b);
        CHECK_EQ(diag->retained_replicates(), b - diag->failed_replicates());
        CHECK_EQ(diag->transform_failures(), 0);
        CHECK_EQ(diag->mahalanobis_rejections(), 0);
        CHECK_TRUE(diag->status_success_count() >= 1);
    }

    // T19: UncertaintyDiagnosticMessage is never set by this arm either (see the header's T19
    // note); the plain accessor stays at its C# field-initializer default.
    CHECK_TRUE(analysis->uncertainty_diagnostic_message().empty());

    const auto* results = analysis->analysis_results();
    CHECK_TRUE(results != nullptr);
    if (results != nullptr) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(results->mode_curve.size(), n);
        CHECK_EQ(results->confidence_intervals.size(), n);
        for (std::size_t i = 0; i < n; ++i) CHECK_TRUE(std::isfinite(results->mode_curve[i]));
        // Mode curve DESCENDS on ascending exceedance ordinates (same as the MVN test).
        for (std::size_t i = 1; i < n; ++i)
            CHECK_TRUE(results->mode_curve[i] <= results->mode_curve[i - 1]);
        // Each CI brackets the mode curve.
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(results->confidence_intervals[i][0] <= results->mode_curve[i]);
            CHECK_TRUE(results->confidence_intervals[i][1] >= results->mode_curve[i]);
        }
    }
}

// ---- T19: run_uncertainty_quantification()'s shared-dispatch guards (C# 755-793 @ c2e6192) --
//      previously a review gap: these were found to be a genuine v2.0.0 delta (zero occurrences
//      of UncertaintyDiagnosticMessage at the fc28c0c pin) missed when the parametric-bootstrap
//      arm was read in isolation. output_length=1 makes ANY uncertainty method's collector
//      deliver exactly one (finite, right-dimension) valid parameter set -- too few to summarize
//      -- reaching the C# 787-793 "Only N valid..." guard with an EXACT, byte-for-byte C#
//      message. IsEstimated stays true (set before UQ runs); no MCMCResults gets published. ----
void test_uncertainty_diagnostic_message_insufficient_valid_sets() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->set_uncertainty_method(UncertaintyMethod::Bootstrap);
    analysis->bayesian_analysis().set_output_length(1);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_EQ(analysis->uncertainty_diagnostic_message(),
             std::string("Only 1 valid parameter sets out of 1 sampled realizations. "
                         "Uncertainty analysis was skipped."));
    CHECK_TRUE(!analysis->bayesian_analysis().results().has_value());
}

// ---- T20b: the MVN arm's rejection accounting + the two abort branches (C# 891 / 927-928 /
//      934-935 / 944-951 / 955-964 @ c2e6192). The shipped v2.0.0 method DELETED the
//      `acceptedTheta ??= thetaHat` parent substitution: a draw that fails all 10 retries now
//      leaves its slot at default(ParameterSet) (Values == null), is counted, and is filtered out
//      of the returned array, "no parent fallback, which would inject zero-variance mass at the
//      parent fit and bias the uncertainty bounds narrow" (the shipped comment, verbatim).
//
//      Reaching a rejection at all takes a frame whose GMM sandwich covariance is wide enough
//      that MVN draws leave the LP3 validity region (sigma > 0, |gamma| <= 6) more often than not
//      -- the retry loop only gives up after ELEVEN consecutive invalid draws, so a per-draw
//      rejection probability near 0.6 is needed before a single slot is ever abandoned. This frame
//      delivers it: 35 near-identical annual peaks plus one 5x outlier drive the fitted log-space
//      skew to the +6 validity boundary (gamma_hat = 5.9867) while the near-degenerate cluster
//      inflates SD(gamma) to ~8.7, so roughly 55% of draws fall outside |gamma| <= 6. The same
//      frame backs the lp3_multivariate_normal_rejected_draws fixture case, whose ensemble-derived
//      mean_curve is the cross-language oracle for the SHORT return. ----
std::unique_ptr<Bulletin17CDistribution> make_lp3_model_wide_covariance() {
    std::vector<double> peaks;
    for (int i = 0; i < 35; ++i) peaks.push_back(1000.0 + i);
    peaks.push_back(5000.0);
    DataFrame df;
    df.set_exact_series(ExactSeries(peaks));
    df.calculate_plotting_positions();
    return std::make_unique<Bulletin17CDistribution>(std::move(df), UDT::LogPearsonTypeIII);
}

// ---- T20b: the rate <= 50% path -- rejected slots are DROPPED, so the published ensemble is
//      SHORTER than OutputLength and no diagnostic message is set (C# 955-964 returns the
//      filtered array). Pre-T20b this returned exactly OutputLength sets with 4 copies of
//      thetaHat substituted in. MultivariateNormal is not a bootstrap method, so the shared
//      exact-count guard in run_uncertainty_quantification is bypassed and the short array is
//      published normally. ----
void test_mvn_rejected_draws_shorten_ensemble() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model_wide_covariance());
    analysis->set_uncertainty_method(UncertaintyMethod::MultivariateNormal);
    analysis->bayesian_analysis().set_output_length(1000);
    analysis->bayesian_analysis().set_prng_seed(12345);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    // No abort: 4 of 1000 rejected is a 0.4% rate, far under the 50% threshold.
    CHECK_EQ(analysis->uncertainty_diagnostic_message(), std::string(""));
    CHECK_TRUE(analysis->bayesian_analysis().results().has_value());
    if (analysis->bayesian_analysis().results().has_value()) {
        // The discriminating assertion: 996, NOT 1000. Every dropped slot is a draw that failed
        // its LHS sample and all ten retries.
        CHECK_EQ(analysis->bayesian_analysis().results()->output.size(), std::size_t{996});
        // Every published set is a real draw with three finite parameters (nothing default-built
        // leaked through the filter).
        for (const auto& ps : analysis->bayesian_analysis().results()->output) {
            CHECK_EQ(ps.values.size(), std::size_t{3});
            CHECK_TRUE(std::isfinite(ps.values[0]) && std::isfinite(ps.values[1]) &&
                       std::isfinite(ps.values[2]));
        }
    }
    CHECK_TRUE(analysis->analysis_results() != nullptr);
}

// ---- T20b: the > 50% abort (C# 944-951). B = 3 with two rejected draws is a 66.67% rate, which
//      exercises the `:P0` rounding (66.666...% -> "67%") as well as `:N0`. Returns null, so no
//      MCMCResults is published and the specific message wins over the shared covariance default
//      (the caller's `if (uncertainty_diagnostic_message_.empty())` precedence, C# 757-767). ----
void test_mvn_rejection_rate_abort_two_of_three() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model_wide_covariance());
    analysis->set_uncertainty_method(UncertaintyMethod::MultivariateNormal);
    analysis->bayesian_analysis().set_output_length(3);
    analysis->bayesian_analysis().set_prng_seed(13476);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_EQ(analysis->uncertainty_diagnostic_message(),
             std::string("Multivariate Normal sampling: 2 of 3 requested draws were rejected as "
                         "invalid parameter sets (67% rejection rate). Uncertainty quantification "
                         "was aborted. Consider the Bootstrap uncertainty method, which does not "
                         "rely on the asymptotic covariance."));
    CHECK_TRUE(!analysis->bayesian_analysis().results().has_value());
}

// ---- T20b: the same abort at a 100% rate (every draw rejected). ----
void test_mvn_rejection_rate_abort_all_rejected() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model_wide_covariance());
    analysis->set_uncertainty_method(UncertaintyMethod::MultivariateNormal);
    analysis->bayesian_analysis().set_output_length(2);
    analysis->bayesian_analysis().set_prng_seed(13477);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_EQ(analysis->uncertainty_diagnostic_message(),
             std::string("Multivariate Normal sampling: 2 of 2 requested draws were rejected as "
                         "invalid parameter sets (100% rejection rate). Uncertainty quantification "
                         "was aborted. Consider the Bootstrap uncertainty method, which does not "
                         "rely on the asymptotic covariance."));
    CHECK_TRUE(!analysis->bayesian_analysis().results().has_value());
}

// ---- T20b: the `validResults.Length < 2` abort (C# 955-964). One rejection out of two is a rate
//      of EXACTLY 0.50, which is not `> 0.50`, so the rate check passes and the second guard is
//      the one that fires -- the only configuration that reaches this branch of the MVN arm. ----
void test_mvn_insufficient_valid_draws_abort() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model_wide_covariance());
    analysis->set_uncertainty_method(UncertaintyMethod::MultivariateNormal);
    analysis->bayesian_analysis().set_output_length(2);
    analysis->bayesian_analysis().set_prng_seed(74);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_EQ(analysis->uncertainty_diagnostic_message(),
             std::string("Multivariate Normal sampling: only 1 of 2 requested draws were valid. "
                         "Uncertainty quantification was aborted."));
    CHECK_TRUE(!analysis->bayesian_analysis().results().has_value());
}

// ---- T20b: format_p0 reproduces C#'s `:P0` specifier under the en-US culture the oracle emitter
//      runs in. Oracles transcribed from a direct dotnet 10 probe of `v.ToString("P0", enUS)`:
//      en-US uses the `n%` pattern (no space before the sign, unlike InvariantCulture's `n %`),
//      and .NET rounds the EXACT decimal value of the double half-to-even. That makes 0.625 (which
//      IS exactly 62.5%) print "62%" while 0.505 (whose double is 50.500000000000000444...%)
//      prints "51%" -- a plain `value * 100` would collapse the latter back to exactly 50.5 and
//      print "50%". ----
void test_format_p0_matches_dotnet() {
    using TA = corehydro::analyses::Bulletin17CAnalysisTestAccess;
    CHECK_EQ(TA::format_p0(0.0), std::string("0%"));
    CHECK_EQ(TA::format_p0(0.004), std::string("0%"));
    CHECK_EQ(TA::format_p0(0.5), std::string("50%"));
    CHECK_EQ(TA::format_p0(0.505), std::string("51%"));
    CHECK_EQ(TA::format_p0(0.5051), std::string("51%"));
    CHECK_EQ(TA::format_p0(0.6), std::string("60%"));
    CHECK_EQ(TA::format_p0(0.625), std::string("62%"));
    CHECK_EQ(TA::format_p0(2.0 / 3.0), std::string("67%"));
    CHECK_EQ(TA::format_p0(0.675), std::string("68%"));
    CHECK_EQ(TA::format_p0(1.0), std::string("100%"));
}

// ---- T19: a real run() through the Bootstrap UQ path with an interval-censored observation on
//      the parent DataFrame, forcing get_parameter_sets_from_parametric_bootstrap()'s
//      clone_with_data_frame_flag TRUE (the Task 18 warm-start condition). Same-language-only
//      structural coverage: the fixture oracle (lp3_bootstrap_warm_start in
//      bulletin17c_analysis_smoke.json) pins only the deterministic quantities because the retry
//      COUNT and the resulting ensemble-average do not reproduce cross-language on this
//      configuration. Task 19b established the mechanism exactly, and it is NOT a BFGS port
//      divergence: the real C# Numerics BFGS, driven at the same near-stationary warm start on the
//      same replicate surface, stalls identically (MaximumFunctionEvaluationsReached at the 2000-
//      evaluation cap, ~21 evaluations per outer iteration on both sides). What differs is whether
//      a third iterative-GMM refinement pass runs at all: EstimateIterative's pass-to-pass
//      Tools.Distance test is the only one that can stop the loop here (the companion relChange
//      test is pinned above tolerance by the 1e-15 floor in its denominator), and the two runtimes
//      straddle AbsoluteTolerance 1e-8 (1.23e-8 here, 3.3e-11 in C#). The residual is inherent
//      conditioning of the censored resample fit, measured directly: perturbing a SINGLE resampled
//      exact value on replicate idx=32 by a relative 1e-13 displaces the converged fit by 2.4e-5
//      (amplification ~2.4e8) and flips the third pass from stalling to succeeding, while the same
//      perturbation at relative 1e-15 leaves the fit bit-identical; the unresampled parent fit on
//      the same censored frame reproduces C++-vs-C# to 3.0e-14 relative on the location parameter
//      (3.3e-12 worst-case across the three). See docs/upstream-csharp-issues.md,
//      "Interval-censored B17C bootstrap: GMM stopping-rule knife edge". This test covers what the
//      fixture deliberately does NOT: that the warm-start path produces a complete, well-formed
//      ensemble result. ----
void test_run_bootstrap_warm_start_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model_with_interval());
    analysis->set_uncertainty_method(UncertaintyMethod::Bootstrap);
    const int b = 30;  // small replicate count keeps the re-fit loop fast
    analysis->bayesian_analysis().set_output_length(b);
    analysis->run();

    CHECK_TRUE(analysis->is_estimated());
    CHECK_TRUE(analysis->gmm() != nullptr);

    // The interval series is genuinely on the parent frame (the condition
    // get_parameter_sets_from_parametric_bootstrap() reads).
    CHECK_EQ(static_cast<int>(analysis->bulletin17c_distribution().data_frame().interval_series().count()),
             1);

    const auto* diag = analysis->bootstrap_results();
    CHECK_TRUE(diag != nullptr);
    if (diag != nullptr) {
        CHECK_EQ(diag->total_replicates(), b);
        // Every replicate is delivered (fallback-to-parent semantics, T19 -- see
        // bulletin17c_analysis.hpp's header note): valid_replicates() == b regardless of how many
        // retries any individual replicate needed.
        CHECK_EQ(diag->valid_replicates(), b);
    }

    const auto* results = analysis->analysis_results();
    CHECK_TRUE(results != nullptr);
    if (results != nullptr) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(results->mode_curve.size(), n);
        CHECK_EQ(results->mean_curve.size(), n);
        CHECK_EQ(results->confidence_intervals.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(std::isfinite(results->mode_curve[i]));
            CHECK_TRUE(std::isfinite(results->mean_curve[i]));
            CHECK_TRUE(std::isfinite(results->confidence_intervals[i][0]));
            CHECK_TRUE(std::isfinite(results->confidence_intervals[i][1]));
        }
        // Mode curve DESCENDS on ascending exceedance ordinates.
        for (std::size_t i = 1; i < n; ++i)
            CHECK_TRUE(results->mode_curve[i] <= results->mode_curve[i - 1]);
        // Each CI brackets the mode curve.
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_TRUE(results->confidence_intervals[i][0] <= results->mode_curve[i]);
            CHECK_TRUE(results->confidence_intervals[i][1] >= results->mode_curve[i]);
        }
    }
}

// ============================ T20: pivotal-bootstrap surface (BestFit v2.0.0 @ c2e6192) ============================

// ---- CreatePivotYeoJohnsonLink, transcribed from the v2.0.0 C# Bulletin17CAnalysisTests
//      `PivotYeoJohnsonLink_ValidSamples_UsesNumericsLink`: a well-behaved sample yields the
//      NUMERICS YeoJohnsonLink (T17 deleted the BestFit duplicate, so there is only one). ----
void test_pivot_yeo_johnson_link_valid_samples() {
    auto link = Bulletin17CAnalysis::create_pivot_yeo_johnson_link(
        {-2.0, -1.0, -0.25, 0.0, 0.5, 1.0, 3.0}, "location");

    CHECK_TRUE(link != nullptr);
    CHECK_TRUE(dynamic_cast<const corehydro::numerics::functions::YeoJohnsonLink*>(link.get()) !=
               nullptr);
}

// ---- CreatePivotYeoJohnsonLink, transcribed from the C#
//      `PivotYeoJohnsonLink_FitFailure_UsesIdentityLink`: a degenerate (finite but unfittable)
//      sample falls back to IdentityLink, whose Link is the identity. ----
void test_pivot_yeo_johnson_link_fit_failure_uses_identity() {
    double max_double = std::numeric_limits<double>::max();
    auto link = Bulletin17CAnalysis::create_pivot_yeo_johnson_link(
        {-max_double, -max_double / 2.0, -max_double / 4.0}, "shape");

    CHECK_TRUE(link != nullptr);
    CHECK_TRUE(dynamic_cast<const corehydro::numerics::functions::IdentityLink*>(link.get()) !=
               nullptr);
    CHECK_NEAR(link->link(12.5), 12.5, 1e-12);
}

// ---- CreatePivotYeoJohnsonLink guard clauses that the C# tests do not name individually but the
//      shipped method spells out (C# 2087-2095): fewer than two samples, or any non-finite
//      sample, both fall back to IdentityLink rather than throwing. ----
void test_pivot_yeo_johnson_link_guard_clauses() {
    auto too_few = Bulletin17CAnalysis::create_pivot_yeo_johnson_link({1.0}, "location");
    CHECK_TRUE(dynamic_cast<const corehydro::numerics::functions::IdentityLink*>(too_few.get()) !=
               nullptr);

    auto non_finite = Bulletin17CAnalysis::create_pivot_yeo_johnson_link(
        {1.0, 2.0, std::numeric_limits<double>::quiet_NaN()}, "shape");
    CHECK_TRUE(dynamic_cast<const corehydro::numerics::functions::IdentityLink*>(
                   non_finite.get()) != nullptr);

    auto empty = Bulletin17CAnalysis::create_pivot_yeo_johnson_link({}, "location");
    CHECK_TRUE(dynamic_cast<const corehydro::numerics::functions::IdentityLink*>(empty.get()) !=
               nullptr);
}

// ============================ A9: Cohn-style delta-method confidence intervals ============================

using corehydro::analyses::CohnConfidenceIntervalResult;
using corehydro::numerics::math::linalg::Matrix;
using TA = Bulletin17CAnalysisTestAccess;

// ---- ClampForCovariance: sigma floor 1e-10, |gamma| clamp to 1.5, 0.063 floor sign-preserving ----
void test_clamp_for_covariance() {
    // sigma floored, gamma clamped to +1.5.
    auto c1 = TA::clamp_for_covariance({5.0, -3.0, 2.0});
    CHECK_NEAR(c1[0], 5.0, 1e-15);       // mu untouched
    CHECK_NEAR(c1[1], 1e-10, 1e-20);     // sigma floored to 1e-10
    CHECK_NEAR(c1[2], 1.5, 1e-15);       // gamma clamped to +1.5
    // gamma clamped to -1.5.
    auto c2 = TA::clamp_for_covariance({5.0, 1.0, -2.0});
    CHECK_NEAR(c2[2], -1.5, 1e-15);
    // 0.063 floor with sign preserved.
    auto c3 = TA::clamp_for_covariance({5.0, 1.0, 0.01});
    CHECK_NEAR(c3[2], 0.063, 1e-15);
    auto c4 = TA::clamp_for_covariance({5.0, 1.0, -0.02});
    CHECK_NEAR(c4[2], -0.063, 1e-15);
    // in-range gamma left alone; positive sigma left alone.
    auto c5 = TA::clamp_for_covariance({5.0, 0.4, 0.5});
    CHECK_NEAR(c5[1], 0.4, 1e-15);
    CHECK_NEAR(c5[2], 0.5, 1e-15);
}

// ---- ClampForQuantile: sigma floor only; gamma left UNCLAMPED ----
void test_clamp_for_quantile() {
    auto q1 = TA::clamp_for_quantile({5.0, -3.0, 2.0});
    CHECK_NEAR(q1[1], 1e-10, 1e-20);  // sigma floored
    CHECK_NEAR(q1[2], 2.0, 1e-15);    // gamma UNCLAMPED (distinct from covariance clamp)
    auto q2 = TA::clamp_for_quantile({5.0, 1.0, 0.01});
    CHECK_NEAR(q2[2], 0.01, 1e-15);   // tiny gamma NOT floored
}

// ---- WeightedCovariance: uniform reduces to population weighted covariance; wSum<=0 -> 0 ----
void test_weighted_covariance() {
    // uniform weights, x == y: population variance of {1,2,3} = 2/3.
    CHECK_NEAR(TA::weighted_covariance({1.0, 2.0, 3.0}, {1.0, 2.0, 3.0}, {1.0, 1.0, 1.0}),
               2.0 / 3.0, 1e-12);
    // anti-correlated cross covariance = -2/3.
    CHECK_NEAR(TA::weighted_covariance({1.0, 2.0, 3.0}, {3.0, 2.0, 1.0}, {1.0, 1.0, 1.0}),
               -2.0 / 3.0, 1e-12);
    // non-uniform weights: xbar = 2.5, cov = 0.25*2.25 + 0.75*0.25 = 0.75.
    CHECK_NEAR(TA::weighted_covariance({1.0, 3.0}, {1.0, 3.0}, {0.25, 0.75}), 0.75, 1e-12);
    // wSum <= 0 -> 0.
    CHECK_EQ(TA::weighted_covariance({1.0, 2.0}, {1.0, 2.0}, {0.0, 0.0}), 0.0);
}

// ---- CohnAdjustedStudentTCI: degenerate branches + a symmetric (beta1 == 0) normal case ----
void test_cohn_adjusted_student_t_ci() {
    // varQ <= 0 degenerate branch -> (qHat, qHat, 0, nuMin=5).
    {
        auto [lo, hi, b1, nu] = TA::cohn_adjusted_student_t_ci(50.0, 0.0, 1.0, 1.0, 0.90);
        CHECK_NEAR(lo, 50.0, 1e-15);
        CHECK_NEAR(hi, 50.0, 1e-15);
        CHECK_EQ(b1, 0.0);
        CHECK_NEAR(nu, 5.0, 1e-15);
    }
    {  // negative varQ hits the same branch.
        auto [lo, hi, b1, nu] = TA::cohn_adjusted_student_t_ci(7.0, -1.0, 1.0, 1.0, 0.90);
        CHECK_NEAR(lo, 7.0, 1e-15);
        CHECK_NEAR(hi, 7.0, 1e-15);
        CHECK_EQ(b1, 0.0);
        CHECK_NEAR(nu, 5.0, 1e-15);
    }
    // varSEgivenQ <= 0 -> nu forced to 1000 (before the max(nu,5)); beta1 = covQSE/varQ.
    {
        auto [lo, hi, b1, nu] = TA::cohn_adjusted_student_t_ci(100.0, 4.0, 2.0, 1.0, 0.90);
        (void)lo;
        (void)hi;
        CHECK_NEAR(b1, 0.5, 1e-15);         // covQSE/varQ = 2/4
        CHECK_NEAR(nu, 1000.0, 1e-12);      // varSEgivenQ = 1 - 4/4 = 0 -> 1000
    }
    // Normal, symmetric case: beta1 = 0, nu = 0.5*varQ/varSEgivenQ = 2 -> clamped to nuMin = 5.
    {
        double var_q = 4.0, cov_q_se = 0.0, var_se = 1.0, cl = 0.90;
        auto [lo, hi, b1, nu] = TA::cohn_adjusted_student_t_ci(100.0, var_q, cov_q_se, var_se, cl);
        CHECK_EQ(b1, 0.0);
        CHECK_NEAR(nu, 5.0, 1e-15);
        double t = corehydro::numerics::distributions::StudentT(5.0).inverse_cdf((1.0 + cl) / 2.0);
        double se_q = std::sqrt(var_q);
        CHECK_NEAR(hi, 100.0 + se_q * t, 1e-9);   // beta1 == 0 -> symmetric interval
        CHECK_NEAR(lo, 100.0 - se_q * t, 1e-9);
    }
}

// ---- EnforceMonotonicity: backward sweep makes both bounds non-increasing with index ----
void test_enforce_monotonicity() {
    std::vector<double> lo = {1.0, 5.0, 3.0, 9.0};  // ascending-AEP: should be non-increasing
    std::vector<double> hi = {2.0, 4.0, 8.0, 6.0};
    TA::enforce_monotonicity(lo, hi, 4);
    // backward sweep from i=2..0: each = max(self, next).
    // lo: start {1,5,3,9}; i=2 -> max(3,9)=9; i=1 -> max(5,9)=9; i=0 -> max(1,9)=9 => {9,9,9,9}.
    CHECK_NEAR(lo[0], 9.0, 1e-15);
    CHECK_NEAR(lo[1], 9.0, 1e-15);
    CHECK_NEAR(lo[2], 9.0, 1e-15);
    CHECK_NEAR(lo[3], 9.0, 1e-15);
    // hi: {2,4,8,6}; i=2 -> max(8,6)=8; i=1 -> max(4,8)=8; i=0 -> max(2,8)=8 => {8,8,8,6}.
    CHECK_NEAR(hi[0], 8.0, 1e-15);
    CHECK_NEAR(hi[1], 8.0, 1e-15);
    CHECK_NEAR(hi[2], 8.0, 1e-15);
    CHECK_NEAR(hi[3], 6.0, 1e-15);
}

// Helper: extract dimension d as a column vector across all grid nodes.
std::vector<double> grid_column(const std::vector<std::vector<double>>& grid, int d) {
    std::vector<double> col;
    col.reserve(grid.size());
    for (const auto& node : grid) col.push_back(node[static_cast<std::size_t>(d)]);
    return col;
}

// ---- BuildQuadratureGrid / CohnCholesky / BuildGridFromCholesky: Gaussian-quadrature exactness ----
//      2^p nodes, weights sum to 1, weighted centroid == mean, weighted covariance reproduces input.
void test_build_quadrature_grid_reproduces_moments() {
    Bulletin17CAnalysis analysis(make_lp3_model());  // build_quadrature_grid uses no GMM state

    // --- p = 2, diagonal covariance (exercises the Gamma-node scale dimension d=1). ---
    {
        std::vector<double> mean = {0.0, 2.0};  // mean[1] > 0 -> Gamma quadrature for sigma
        Matrix cov(2, 2);
        cov(0, 0) = 1.0;
        cov(1, 1) = 0.25;
        auto [grid, weights] = TA::build_quadrature_grid(analysis, mean, cov, 2, 2);
        CHECK_EQ(static_cast<int>(grid.size()), 4);  // 2^2
        double wsum = 0.0;
        for (double w : weights) wsum += w;
        CHECK_NEAR(wsum, 1.0, 1e-12);
        auto c0 = grid_column(grid, 0);
        auto c1 = grid_column(grid, 1);
        // Weighted centroid == mean.
        double m0 = 0.0, m1 = 0.0;
        for (std::size_t i = 0; i < grid.size(); ++i) {
            m0 += weights[i] * c0[i];
            m1 += weights[i] * c1[i];
        }
        CHECK_NEAR(m0, 0.0, 1e-9);
        CHECK_NEAR(m1, 2.0, 1e-9);
        // Weighted covariance reproduces the input covariance (first two moments exact).
        CHECK_NEAR(TA::weighted_covariance(c0, c0, weights), 1.0, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c1, c1, weights), 0.25, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c0, c1, weights), 0.0, 1e-6);
    }

    // --- p = 3, diagonal covariance. ---
    {
        std::vector<double> mean = {0.0, 2.0, 0.1};
        Matrix cov(3, 3);
        cov(0, 0) = 1.0;
        cov(1, 1) = 0.25;
        cov(2, 2) = 0.09;
        auto [grid, weights] = TA::build_quadrature_grid(analysis, mean, cov, 3, 2);
        CHECK_EQ(static_cast<int>(grid.size()), 8);  // 2^3
        double wsum = 0.0;
        for (double w : weights) wsum += w;
        CHECK_NEAR(wsum, 1.0, 1e-12);
        auto c0 = grid_column(grid, 0);
        auto c1 = grid_column(grid, 1);
        auto c2 = grid_column(grid, 2);
        CHECK_NEAR(TA::weighted_covariance(c0, c0, weights), 1.0, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c1, c1, weights), 0.25, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c2, c2, weights), 0.09, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c0, c2, weights), 0.0, 1e-6);
    }

    // --- p = 2, CORRELATED covariance (exercises the Cholesky cross-loading). ---
    {
        std::vector<double> mean = {0.0, 3.0};
        Matrix cov(2, 2);
        cov(0, 0) = 1.0;
        cov(1, 1) = 0.5;
        cov(0, 1) = 0.3;
        cov(1, 0) = 0.3;
        auto [grid, weights] = TA::build_quadrature_grid(analysis, mean, cov, 2, 2);
        auto c0 = grid_column(grid, 0);
        auto c1 = grid_column(grid, 1);
        CHECK_NEAR(TA::weighted_covariance(c0, c0, weights), 1.0, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c1, c1, weights), 0.5, 1e-6);
        CHECK_NEAR(TA::weighted_covariance(c0, c1, weights), 0.3, 1e-6);  // cross term reproduced
    }
}

// ---- compute_cohn_style_confidence_intervals: null when unestimated ----
void test_compute_cohn_style_null_when_unestimated() {
    Bulletin17CAnalysis analysis(make_lp3_model());
    CHECK_TRUE(!analysis.compute_cohn_style_confidence_intervals().has_value());
}

// ---- compute_cohn_style_confidence_intervals: end-to-end structural SMOKE on the LP3 fixture ----
void test_compute_cohn_style_structural() {
    auto analysis = std::make_unique<Bulletin17CAnalysis>(make_lp3_model());
    analysis->bayesian_analysis().set_output_length(200);
    analysis->run();
    CHECK_TRUE(analysis->is_estimated());

    auto ci = analysis->compute_cohn_style_confidence_intervals();
    CHECK_TRUE(ci.has_value());
    if (ci.has_value()) {
        std::size_t n = analysis->probability_ordinates().count();
        CHECK_EQ(ci->exceedance_probabilities.size(), n);
        CHECK_EQ(ci->point_estimates.size(), n);
        CHECK_EQ(ci->lower_ci.size(), n);
        CHECK_EQ(ci->upper_ci.size(), n);
        CHECK_EQ(ci->beta1.size(), n);
        CHECK_EQ(ci->nu.size(), n);
        CHECK_EQ(ci->quantile_variance.size(), n);
        CHECK_NEAR(ci->confidence_level, analysis->bayesian_analysis().credible_interval_width(),
                   1e-12);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_NEAR(ci->exceedance_probabilities[i], analysis->probability_ordinates()[i], 1e-15);
            CHECK_TRUE(std::isfinite(ci->point_estimates[i]));
            CHECK_TRUE(std::isfinite(ci->lower_ci[i]));
            CHECK_TRUE(std::isfinite(ci->upper_ci[i]));
            CHECK_TRUE(std::isfinite(ci->beta1[i]));
            CHECK_TRUE(std::isfinite(ci->nu[i]));
            CHECK_TRUE(ci->nu[i] >= 5.0);                     // nuMin floor
            CHECK_TRUE(ci->lower_ci[i] <= ci->upper_ci[i]);   // preserved through monotonicity
        }
        // Both bounds non-increasing with index (ascending-AEP ordinates), post-EnforceMonotonicity.
        for (std::size_t i = 1; i < n; ++i) {
            CHECK_TRUE(ci->lower_ci[i] <= ci->lower_ci[i - 1]);
            CHECK_TRUE(ci->upper_ci[i] <= ci->upper_ci[i - 1]);
        }
    }
}

// ============================ X8: LinkedMVN link-builder helpers ============================
// C++-only oracle ctests transcribing the C# reflection tests in Bulletin17CAnalysisTests.cs
// (the "Linked Multivariate Normal link helpers" region). Values are unaltered from the C#.

// ---- LocationLink_UsesSignedWedsForCensoringDirection (C# 286) ----
void test_location_link_uses_signed_weds() {
    auto left = TA::create_location_link(100.0, 5.0, -0.7);
    auto right = TA::create_location_link(100.0, 5.0, 0.7);
    CHECK_NEAR(left.parent_indicator(), -0.7, 1e-12);
    CHECK_NEAR(right.parent_indicator(), 0.7, 1e-12);
    CHECK_NEAR(left.epsilon_max(), 0.50, 1e-12);
    CHECK_NEAR(right.epsilon_max(), 0.50, 1e-12);
    CHECK_NEAR(left.delta(), 1.0, 1e-12);  // location WEDS changes asymmetry, not tail thickness
}

// ---- PearsonLocationLink_RetainsGammaBlendAndConservativeCap (C# 311) ----
void test_pearson_location_link_gamma_blend() {
    auto link = TA::create_pearson_location_link(100.0, 5.0, 0.4, -0.1);
    CHECK_NEAR(link.parent_indicator(), 0.10, 1e-12);  // 0.5*gammaHat + WEDS = 0.2 - 0.1
    CHECK_NEAR(link.epsilon_max(), 0.50, 1e-12);
    CHECK_NEAR(link.epsilon_slope(), 1.0, 1e-12);
    CHECK_NEAR(link.delta(), 1.0, 1e-12);
}

// ---- GammaWeds_PositiveGamma_UsesWedsMagnitudeWithPositiveDirection (C# 337) ----
void test_gamma_weds_positive_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(0.5, -0.8);
    auto link = TA::create_gamma_shape_link(0.5, 0.2, oriented);
    CHECK_TRUE(oriented > 0.65);
    CHECK_NEAR(link.parent_indicator(), oriented, 1e-12);
    CHECK_TRUE(link.epsilon_max() > 0.75);
}

// ---- GammaWeds_NegativeGamma_UsesWedsMagnitudeWithNegativeDirection (C# 364) ----
void test_gamma_weds_negative_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(-0.5, 0.8);
    auto link = TA::create_gamma_shape_link(-0.5, 0.2, oriented);
    CHECK_TRUE(oriented < -0.65);
    CHECK_NEAR(link.parent_indicator(), oriented, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 0.45, 1e-12);
}

// ---- GammaWeds_ZeroGamma_UsesSymmetricHeavyTails (C# 390) ----
void test_gamma_weds_zero_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(0.0, 0.0);
    auto link = TA::create_gamma_shape_link(0.0, 0.2, oriented);
    CHECK_NEAR(oriented, 0.0, 1e-12);
    CHECK_NEAR(link.parent_indicator(), 0.0, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 0.0, 1e-12);
    CHECK_TRUE(link.delta() < 1.0 && link.delta() > 0.90);
}

// ---- GammaWeds_SlightPositiveGamma_UsesPositiveDirectionAndHeavyTails (C# 417) ----
void test_gamma_weds_slight_positive_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(0.03, 1.0);
    auto link = TA::create_gamma_shape_link(0.03, 0.2, oriented);
    CHECK_NEAR(oriented, 1.0, 1e-12);
    CHECK_NEAR(link.parent_indicator(), 1.0, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 1.0, 1e-12);
    CHECK_TRUE(link.delta() < 1.0 && link.delta() > 0.90);
}

// ---- GammaWeds_SlightNegativeGamma_DampensLargeWedsMagnitude (C# 446) ----
void test_gamma_weds_slight_negative_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(-0.03, 1.0);
    auto link = TA::create_gamma_shape_link(-0.03, 0.2, oriented);
    CHECK_TRUE(std::abs(oriented) < 0.02);
    CHECK_NEAR(link.parent_indicator(), 0.0, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 0.0, 1e-12);
    CHECK_TRUE(link.delta() < 1.0 && link.delta() > 0.90);
}

// ---- GammaWeds_ModerateNegativeGamma_SmoothlyRestoresNegativeDirection (C# 473) ----
void test_gamma_weds_moderate_negative_gamma() {
    double oriented = TA::orient_gamma_weds_for_link(-0.35, 1.0);
    auto link = TA::create_gamma_shape_link(-0.35, 0.2, oriented);
    CHECK_NEAR(oriented, -0.784, 1e-12);
    CHECK_NEAR(link.parent_indicator(), -0.784, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 0.446, 1e-12);
    CHECK_TRUE(link.delta() > 0.95);
}

// ---- GammaWeds_PositiveGammaWithBalancedWeds_UsesPositiveFloor (C# 501) ----
void test_gamma_weds_positive_balanced() {
    double oriented = TA::orient_gamma_weds_for_link(0.03, 0.0);
    auto link = TA::create_gamma_shape_link(0.03, 0.2, oriented);
    CHECK_NEAR(oriented, 0.10, 1e-12);
    CHECK_NEAR(link.parent_indicator(), 0.10, 1e-12);
    CHECK_NEAR(link.epsilon_max(), 0.55, 1e-12);
    CHECK_TRUE(link.delta() < 1.0);
}

// ---- GammaTailDelta_NearZeroGamma_DecreasesAsGammaUncertaintyIncreases (C# 528) ----
void test_gamma_tail_delta_near_zero() {
    auto well = TA::create_gamma_shape_link(0.0, 0.1, 0.0);
    auto weak = TA::create_gamma_shape_link(0.0, 0.8, 0.0);
    CHECK_TRUE(weak.delta() < well.delta());
    CHECK_TRUE(weak.delta() >= 0.80);
    CHECK_NEAR(weak.epsilon_max(), 0.0, 1e-12);
}

// ---- PositiveParameterLink_UsesRelativeStandardErrorDrivenLogASinH (C# 551) ----
void test_positive_parameter_link_relative_se() {
    auto baseline = TA::create_positive_parameter_link(10.0, 1.0);
    auto scaled = TA::create_positive_parameter_link(100.0, 10.0);
    auto weak = TA::create_positive_parameter_link(10.0, 5.0);
    CHECK_NEAR(baseline.log_scale(), std::sqrt(std::log(1.01)), 1e-12);
    CHECK_NEAR(baseline.log_scale(), scaled.log_scale(), 1e-12);
    CHECK_NEAR(baseline.parent_indicator(), scaled.parent_indicator(), 1e-12);
    CHECK_TRUE(weak.parent_indicator() > baseline.parent_indicator());
    CHECK_TRUE(weak.delta() < baseline.delta());
}

// ---- PearsonScaleLink_UsesRelativeStandardErrorDrivenLogASinH (C# 579) ----
void test_pearson_scale_link_relative_se() {
    auto link = TA::create_pearson_scale_link(10.0, 1.0);
    CHECK_NEAR(link.sigma0(), 10.0, 1e-12);
    CHECK_NEAR(link.log_scale(), std::sqrt(std::log(1.01)), 1e-12);
    CHECK_NEAR(link.parent_indicator(), 1.0 / 3.5, 1e-12);  // relSE/(relSE+0.25) = 0.1/0.35
    CHECK_TRUE(link.use_adaptive_epsilon());
    CHECK_NEAR(link.epsilon_max(), 0.75, 1e-12);
    CHECK_NEAR(link.epsilon_slope(), 1.25, 1e-12);
    CHECK_TRUE(link.delta() < 1.0 && link.delta() > 0.90);
}

// ---- SmoothStep / StandardizedMagnitude closed forms (support-helper coverage) ----
void test_smooth_step_and_standardized_magnitude() {
    // smoothstep midpoint: t=0.5 -> 0.25*(3-1)=0.5.
    CHECK_NEAR(TA::smooth_step(0.0, 1.0, 0.5), 0.5, 1e-12);
    CHECK_NEAR(TA::smooth_step(0.0, 0.5, 0.35), 0.784, 1e-12);  // reused by orient(-0.35)
    CHECK_NEAR(TA::smooth_step(0.0, 1.0, -1.0), 0.0, 1e-12);    // below edge0 clamps to 0
    CHECK_NEAR(TA::smooth_step(0.0, 1.0, 2.0), 1.0, 1e-12);     // above edge1 clamps to 1
    // standardized magnitude = |estimate| / SE.
    CHECK_NEAR(TA::standardized_magnitude(2.0, 0.5), 4.0, 1e-12);
    CHECK_EQ(TA::standardized_magnitude(0.0, 0.5), 0.0);
}

// ============================ v2.0.1 additions ============================

// Transcribed from Bulletin17CAnalysisTests.cs:
// ResolveBootstrapReplicate_ExceptionThenRejection_RetriesUntilSuccess
void test_resolve_bootstrap_replicate_retries_until_success() {
    BootstrapDiagnostics diag;
    diag.set_total_replicates(1);
    std::vector<double> parent = {1.0, 2.0, 3.0};
    std::vector<double> accepted = {4.0, 5.0, 6.0};
    int attempts = 0;

    std::vector<double> actual = Bulletin17CAnalysis::resolve_bootstrap_replicate<std::vector<double>>(
        [&](int attempt_index) -> std::optional<std::vector<double>> {
            ++attempts;
            diag.increment_attempted();
            if (attempt_index == 0) throw std::runtime_error("deterministic attempt failure");
            if (attempt_index == 1) return std::nullopt;
            return accepted;
        },
        parent, /*max_attempts=*/3, diag);

    CHECK_EQ(actual.size(), accepted.size());
    for (std::size_t i = 0; i < accepted.size(); ++i) CHECK_EQ(actual[i], accepted[i]);
    CHECK_EQ(attempts, 3);
    CHECK_EQ(diag.attempted_realizations(), 3);
    CHECK_EQ(diag.total_retries(), 2);
    CHECK_EQ(diag.failed_replicates(), 0);
}

// Transcribed from Bulletin17CAnalysisTests.cs:
// ResolveBootstrapReplicate_ExhaustedAttempts_SubstitutesParentAndAccountsFailure
void test_resolve_bootstrap_replicate_exhausted_substitutes_parent() {
    BootstrapDiagnostics diag;
    diag.set_total_replicates(1);
    std::vector<double> parent = {1.0, 2.0, 3.0};
    int attempts = 0;

    std::vector<double> actual = Bulletin17CAnalysis::resolve_bootstrap_replicate<std::vector<double>>(
        [&](int) -> std::optional<std::vector<double>> {
            ++attempts;
            diag.increment_attempted();
            return std::nullopt;
        },
        parent, /*max_attempts=*/3, diag);

    CHECK_EQ(actual.size(), parent.size());
    for (std::size_t i = 0; i < parent.size(); ++i) CHECK_EQ(actual[i], parent[i]);
    CHECK_EQ(attempts, 3);
    CHECK_EQ(diag.total_retries(), 2);
    CHECK_EQ(diag.failed_replicates(), 1);
    CHECK_EQ(diag.retained_replicates(), 0);

    // Invalid max_attempts < 1 throws std::out_of_range.
    CHECK_THROWS(Bulletin17CAnalysis::resolve_bootstrap_replicate<std::vector<double>>(
        [](int) -> std::optional<std::vector<double>> { return std::nullopt; }, parent, 0, diag));
}

// Transcribed from Bulletin17CAnalysisTests.cs:
// RepairPivotParametersToBounds_InvalidComponents_RepairsInPlace & ValidComponents_RemainsUnchanged
void test_repair_pivot_parameters_to_bounds() {
    using corehydro::models::ModelParameter;

    std::vector<ModelParameter> params(3);
    params[0].set_lower_bound(0.0);
    params[0].set_upper_bound(5.0);
    params[1].set_lower_bound(1e-12);
    params[1].set_upper_bound(4.0);
    params[2].set_lower_bound(-6.0);
    params[2].set_upper_bound(6.0);

    // Invalid components (NaN and out-of-bounds) are repaired in place into strict interior.
    {
        std::vector<double> pivot = {std::numeric_limits<double>::quiet_NaN(), -1.0,
                                     -6.1364298074617105};
        std::vector<double> parent = {3.25, 0.5, -0.9};
        bool repaired = Bulletin17CAnalysis::repair_pivot_parameters_to_bounds(pivot, parent, params);
        CHECK_TRUE(repaired);
        CHECK_NEAR(pivot[0], parent[0], 1e-12);
        for (std::size_t i = 0; i < pivot.size(); ++i) {
            CHECK_TRUE(std::isfinite(pivot[i]));
            CHECK_TRUE(pivot[i] > params[i].lower_bound());
            CHECK_TRUE(pivot[i] < params[i].upper_bound());
        }
    }

    // Valid interior components remain unchanged.
    {
        std::vector<double> pivot = {3.25, 0.5, -0.9};
        std::vector<double> expected = pivot;
        std::vector<double> parent = {3.0, 0.4, 0.0};
        bool repaired = Bulletin17CAnalysis::repair_pivot_parameters_to_bounds(pivot, parent, params);
        CHECK_TRUE(!repaired);
        for (std::size_t i = 0; i < pivot.size(); ++i) CHECK_EQ(pivot[i], expected[i]);
    }

    // Mismatched dimensions throw.
    {
        std::vector<double> pivot = {3.25, 0.5};
        std::vector<double> parent = {3.0, 0.4, 0.0};
        CHECK_THROWS(Bulletin17CAnalysis::repair_pivot_parameters_to_bounds(pivot, parent, params));
    }
}

// Transcribed from Bulletin17CAnalysisTests.cs:
// ComputeCohnStyleConfidenceIntervals_NonLp3Family_ThrowsNotSupported
void test_cohn_scope_non_lp3_throws_logic_error() {
    for (UDT type : {UDT::Exponential, UDT::GammaDistribution, UDT::LogNormal, UDT::Normal,
                     UDT::PearsonTypeIII}) {
        DataFrame df;
        df.set_exact_series(ExactSeries(flood_data()));
        df.calculate_plotting_positions();
        Bulletin17CAnalysis analysis(std::make_unique<Bulletin17CDistribution>(std::move(df), type));
        bool caught_logic_error = false;
        std::string what_msg;
        try {
            (void)analysis.compute_cohn_style_confidence_intervals();
        } catch (const std::logic_error& ex) {
            caught_logic_error = true;
            what_msg = ex.what();
        }
        CHECK_TRUE(caught_logic_error);
        CHECK_TRUE(what_msg.find("Log-Pearson Type III") != std::string::npos);
    }
}

// Transcribed from Bulletin17CAnalysisTests.cs:
// ComputeCohnStyleConfidenceIntervals_Lp3CensoredOrUncertainData_ThrowsNotSupported
void test_cohn_scope_censored_or_uncertain_throws_logic_error() {
    using corehydro::models::ThresholdData;
    using corehydro::models::ThresholdSeries;
    using corehydro::models::UncertainData;
    using corehydro::models::UncertainSeries;
    using corehydro::numerics::distributions::Normal;

    auto verify_throws = [](DataFrame df) {
        Bulletin17CAnalysis analysis(
            std::make_unique<Bulletin17CDistribution>(std::move(df), UDT::LogPearsonTypeIII));
        bool caught_logic_error = false;
        std::string what_msg;
        try {
            (void)analysis.compute_cohn_style_confidence_intervals();
        } catch (const std::logic_error& ex) {
            caught_logic_error = true;
            what_msg = ex.what();
        }
        CHECK_TRUE(caught_logic_error);
        CHECK_TRUE(what_msg.find("require exact data") != std::string::npos);
    };

    // 1. Low outlier flag on an exact observation.
    {
        DataFrame df;
        df.set_exact_series(ExactSeries(flood_data()));
        df.exact_series()[0].set_is_low_outlier(true);
        verify_throws(std::move(df));
    }
    // 2. Uncertain observation.
    {
        DataFrame df;
        df.set_exact_series(ExactSeries(flood_data()));
        df.uncertain_series().add(UncertainData(1900, std::make_unique<Normal>(1000.0, 100.0)));
        verify_throws(std::move(df));
    }
    // 3. Interval-censored observation.
    {
        DataFrame df;
        df.set_exact_series(ExactSeries(flood_data()));
        df.interval_series().add(IntervalData(1900, 800.0, 1000.0, 1200.0));
        verify_throws(std::move(df));
    }
    // 4. Threshold-censored period.
    {
        DataFrame df;
        df.set_exact_series(ExactSeries(flood_data()));
        df.threshold_series().add(ThresholdData(1800, 1810, 1000.0));
        verify_throws(std::move(df));
    }
}

// Transcribed from Bulletin17CAnalysisTests.cs:
// Covariance failure graceful degradation for MVN, LinkedMVN, ERL, and Cohn CI.
void test_covariance_failure_graceful_degradation() {
    using corehydro::numerics::math::optimization::ParameterSet;
    using corehydro::numerics::sampling::mcmc::MCMCResults;

    // 1. MVN and LinkedMVN return nullopt, record "point estimate is still valid", keep is_estimated.
    for (int mode = 0; mode < 2; ++mode) {
        auto model = make_lp3_model();
        model->set_initial_parameters();
        std::vector<double> theta_hat;
        for (const auto& p : model->parameters()) theta_hat.push_back(p.value());

        Bulletin17CAnalysis analysis(std::move(model));
        TA::set_estimated(analysis, true);
        TA::inject_throwing_covariance_gmm(analysis, theta_hat);

        auto raw_sets = (mode == 0) ? TA::get_parameter_sets_mvn(analysis)
                                    : TA::get_parameter_sets_linked_mvn(analysis);
        CHECK_TRUE(!raw_sets.has_value());
        CHECK_TRUE(analysis.uncertainty_diagnostic_message().find("point estimate is still valid") !=
                   std::string::npos);
        CHECK_TRUE(analysis.is_estimated());
    }

    // 2. UpdatePointEstimateResults sets ERL to NaN without throwing when covariance fails.
    {
        auto model = make_lp3_model();
        model->set_initial_parameters();
        std::vector<double> theta_hat;
        for (const auto& p : model->parameters()) theta_hat.push_back(p.value());

        std::vector<ParameterSet> jittered;
        for (int i = 0; i < 30; ++i) {
            double offset = 0.001 * (i - 15);
            std::vector<double> vals(theta_hat.size());
            for (std::size_t j = 0; j < theta_hat.size(); ++j) {
                vals[j] = theta_hat[j] + offset * std::max(std::fabs(theta_hat[j]), 1.0);
            }
            jittered.emplace_back(std::move(vals), 0.0);
        }

        Bulletin17CAnalysis analysis(std::move(model));
        TA::set_estimated(analysis, true);
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(theta_hat, 0.0), std::move(jittered), 0.1),
            /*skip_information_criteria=*/true);
        TA::set_empty_analysis_results(analysis);
        TA::inject_throwing_covariance_gmm(analysis, theta_hat);

        analysis.update_point_estimate_results();
        CHECK_TRUE(analysis.analysis_results() != nullptr);
        CHECK_TRUE(std::isnan(analysis.analysis_results()->erl));
        CHECK_TRUE(std::isfinite(analysis.analysis_results()->aic));
        CHECK_TRUE(std::isfinite(analysis.analysis_results()->bic));
    }

    // 3. ComputeCohnStyleConfidenceIntervals returns nullopt without throwing when covariance fails.
    {
        auto model = make_lp3_model();
        model->set_initial_parameters();
        std::vector<double> theta_hat;
        for (const auto& p : model->parameters()) theta_hat.push_back(p.value());

        Bulletin17CAnalysis analysis(std::move(model));
        TA::inject_throwing_covariance_gmm(analysis, theta_hat);
        CHECK_TRUE(!analysis.compute_cohn_style_confidence_intervals().has_value());
    }
}

}  // namespace

int main() {
    test_constructor_initializes_state();
    test_default_point_estimator_is_posterior_mode();
    test_default_uncertainty_method_is_multivariate_normal();
    test_null_model_throws();
    test_uncertainty_method_enum_has_four_members();
    test_clear_results_resets();
    test_validate_good_fixture_is_valid();
    test_validate_invalid_model_propagates();
    test_getters_null_when_unestimated();
    test_run_multivariate_normal_structural();
    test_run_pivot_bootstrap_structural();
    test_run_linked_multivariate_normal_structural();

    // A8: parametric bootstrap + jackknife acceleration
    test_bootstrap_diagnostics_defaults_all_zero();
    test_bootstrap_diagnostics_rates_zero_when_no_replicates();
    test_bootstrap_diagnostics_valid_equals_total_minus_failed();
    test_bootstrap_diagnostics_failure_rate();
    test_bootstrap_diagnostics_add_retries_accumulates();
    test_bootstrap_diagnostics_add_function_evaluations_accumulates();
    test_bootstrap_diagnostics_pivot_rejection();
    test_bootstrap_diagnostics_mahalanobis_rejection();
    test_bootstrap_diagnostics_t19_new_counters_default_zero();
    test_bootstrap_diagnostics_attempted_replicates_and_realizations();
    test_bootstrap_diagnostics_retained_replicates_fallback();
    test_bootstrap_diagnostics_record_gmm_status_routes_every_status();
    test_bootstrap_diagnostics_bound_repairs_and_rate();
    test_bootstrap_diagnostics_transform_failure_independent_of_pivot_rejection();
    test_bootstrap_diagnostics_add_optimizer_fallbacks_accumulates();
    test_bootstrap_diagnostics_rates_per_requested_replicate();
    test_acceleration_constants_deterministic();
    test_run_bootstrap_structural();
    test_uncertainty_diagnostic_message_insufficient_valid_sets();
    test_run_bootstrap_warm_start_structural();

    // T20b: MVN-arm rejection accounting + the two abort branches
    test_mvn_rejected_draws_shorten_ensemble();
    test_mvn_rejection_rate_abort_two_of_three();
    test_mvn_rejection_rate_abort_all_rejected();
    test_mvn_insufficient_valid_draws_abort();
    test_format_p0_matches_dotnet();

    // T20: pivotal-bootstrap surface
    test_pivot_yeo_johnson_link_valid_samples();
    test_pivot_yeo_johnson_link_fit_failure_uses_identity();
    test_pivot_yeo_johnson_link_guard_clauses();

    // A9: Cohn-style delta-method confidence intervals
    test_clamp_for_covariance();
    test_clamp_for_quantile();
    test_weighted_covariance();
    test_cohn_adjusted_student_t_ci();
    test_enforce_monotonicity();
    test_build_quadrature_grid_reproduces_moments();
    test_compute_cohn_style_null_when_unestimated();
    test_compute_cohn_style_structural();

    // X8: LinkedMVN link-builder helpers (C++-only oracles transcribed from C# reflection tests)
    test_location_link_uses_signed_weds();
    test_pearson_location_link_gamma_blend();
    test_gamma_weds_positive_gamma();
    test_gamma_weds_negative_gamma();
    test_gamma_weds_zero_gamma();
    test_gamma_weds_slight_positive_gamma();
    test_gamma_weds_slight_negative_gamma();
    test_gamma_weds_moderate_negative_gamma();
    test_gamma_weds_positive_balanced();
    test_gamma_tail_delta_near_zero();
    test_positive_parameter_link_relative_se();
    test_pearson_scale_link_relative_se();
    test_smooth_step_and_standardized_magnitude();

    // v2.0.1 additions
    test_resolve_bootstrap_replicate_retries_until_success();
    test_resolve_bootstrap_replicate_exhausted_substitutes_parent();
    test_repair_pivot_parameters_to_bounds();
    test_cohn_scope_non_lp3_throws_logic_error();
    test_cohn_scope_censored_or_uncertain_throws_logic_error();
    test_covariance_failure_graceful_degradation();

    return chtest::summary("bulletin17c_analysis");
}
