// Structural / behavioral tests for corehydro::analyses::SpatialGEVAnalysis (X4).
//
// These transcribe the STRUCTURAL C# tests from
//   RMC.BestFit.Tests/SpatialExtremes/SpatialGEVAnalysisTests.cs @ fc28c0c
// There are NO numeric MCMC oracles here (per the Phase-10 policy; the seeded end-to-end run
// lands via the X12 emitter). The tests cover: construction (incl. the null guard), BayesianAnalysis
// model identity, default probability ordinates, validation (valid / minimal-2-site / missing-data),
// ClearResults state transitions, the not-estimated guards on GetSiteQuantiles /
// PredictAtUngaugedLocation, site-weight handling, the IBayesianAnalysis / AnalysisBase interface
// membership, and the CrossValidationResults nullability. Hardcoded oracles in this C++-only ctest
// are correct (public-API oracle values otherwise live in fixtures/*.json).
//
// The inline at-site data does NOT reproduce the C# `new Random(12345)` .NET stream (the core has no
// System.Random port); these structural asserts check dimensions / validity / not-estimated guards
// only, never specific sampled values, so any finite positive 30x5 grid suffices. The core's
// bit-exact MersenneTwister drives GEV inverse-CDF sampling to build a realistic grid.
//
// SKIPPED C# test methods (WPF/serialization/threading -- no numerical content), each dropped with
// its ported-surface counterpart:
//   - XmlSerialization_RoundTrip_* / XmlSerialization_WithBayesianSettings_* /
//     XmlSerialization_PreservesIsEstimatedFlag / ToXElement_CreatesValidXmlStructure /
//     Constructor_WithNullXElement_* / Constructor_XmlWithNullSpatialGEV_* : the XML ctor +
//     ToXElement are a project-wide non-port.
//   - ClearResults_RaisesPropertyChangedEvents / ProbabilityOrdinates_Change_ClearsResults /
//     ModelPropertyChange_PropagatesPropertyChanged : INotifyPropertyChanged cascades; no
//     notification system in this port (explicit-invalidation replaces the handlers).
//   - CancelAnalysis_WhenNotRunning_* / CancelAnalysis_CancelsBayesianSimulation : cancellation
//     dropped.
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/analyses/spatial_extremes/spatial_gev_analysis.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_bootstrap_results.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_cross_validation_fold_status.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_cross_validation_results.hpp"
#include "corehydro/analyses/spatial_extremes/spatial_gev_site_results.hpp"
#include "corehydro/analyses/support/analysis_base.hpp"
#include "corehydro/analyses/support/i_bayesian_analysis.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/estimation/covariance_computation_status.hpp"
#include "corehydro/models/spatial_extremes/copula_models/spatial_regression_errors.hpp"
#include "corehydro/models/spatial_extremes/spatial_correlation/correlation_function_type.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/trend_functions/general_linear_function.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/probability_ordinates.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

using corehydro::analyses::AnalysisBase;
using corehydro::analyses::IBayesianAnalysis;
using corehydro::analyses::SpatialGEVAnalysis;
using corehydro::analyses::SpatialGEVBootstrapResults;
using corehydro::analyses::SpatialGEVCrossValidationFoldStatus;
using corehydro::analyses::SpatialGEVCrossValidationResults;
using corehydro::analyses::SpatialGEVSiteResults;
using corehydro::analyses::SpatialGEVUncertaintyMethod;
using corehydro::estimation::CovarianceComputationStatus;
using corehydro::models::spatial_extremes::CorrelationFunctionType;
using corehydro::models::spatial_extremes::SpatialGEV;
using corehydro::models::spatial_extremes::SpatialRegressionErrors;
using corehydro::models::trend_functions::GeneralLinearFunction;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::data::ProbabilityOrdinates;
using corehydro::numerics::distributions::GeneralizedExtremeValue;
using corehydro::numerics::math::linalg::Matrix;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::MersenneTwister;
using corehydro::numerics::sampling::mcmc::MCMCResults;

using Grid = std::vector<std::vector<double>>;

namespace {

// Builds a realistic [n_obs][n_sites] grid of GEV(10000, 2500, 0) draws (bit-exact MersenneTwister
// -> GEV inverse-CDF). Values are illustrative only; the structural tests never compare them.
Grid make_at_site_data(int n_obs, int n_sites, std::uint32_t seed) {
    MersenneTwister mt(seed);
    GeneralizedExtremeValue gev(10000.0, 2500.0, 0.0);
    Grid data(static_cast<std::size_t>(n_obs),
              std::vector<double>(static_cast<std::size_t>(n_sites), 0.0));
    for (int site = 0; site < n_sites; ++site)
        for (int year = 0; year < n_obs; ++year)
            data[static_cast<std::size_t>(year)][static_cast<std::size_t>(site)] =
                gev.inverse_cdf(mt.next_double());
    return data;
}

Grid test_coordinates() {
    return {{0.0, 0.0}, {10.0, 5.0}, {22.0, 8.0}, {35.0, 12.0}, {50.0, 15.0}};
}

// 5-site x 30-observation default model (C# CreateTestSpatialGEV).
std::unique_ptr<SpatialGEV> make_test_spatial_gev() {
    return std::make_unique<SpatialGEV>(make_at_site_data(30, 5, 12345), test_coordinates(),
                                        GeneralLinearFunction("Location"),
                                        GeneralLinearFunction("Scale"),
                                        GeneralLinearFunction("Shape"));
}

// 2-site x 20-observation minimal model (C# CreateMinimalSpatialGEV).
std::unique_ptr<SpatialGEV> make_minimal_spatial_gev() {
    return std::make_unique<SpatialGEV>(make_at_site_data(20, 2, 54321),
                                        Grid{{0.0, 0.0}, {10.0, 0.0}},
                                        GeneralLinearFunction("Location"),
                                        GeneralLinearFunction("Scale"),
                                        GeneralLinearFunction("Shape"));
}

// 5-site x 30-observation model with 5 NaN cells (C# CreateSpatialGEVWithMissingData).
std::unique_ptr<SpatialGEV> make_spatial_gev_with_missing() {
    Grid data = make_at_site_data(30, 5, 12345);
    data[5][2] = std::numeric_limits<double>::quiet_NaN();
    data[10][0] = std::numeric_limits<double>::quiet_NaN();
    data[15][4] = std::numeric_limits<double>::quiet_NaN();
    data[20][1] = std::numeric_limits<double>::quiet_NaN();
    data[25][3] = std::numeric_limits<double>::quiet_NaN();
    return std::make_unique<SpatialGEV>(std::move(data), test_coordinates(),
                                        GeneralLinearFunction("Location"),
                                        GeneralLinearFunction("Scale"),
                                        GeneralLinearFunction("Shape"));
}

// ---- Constructor_WithSpatialGEV_InitializesCorrectly (C# 163) ----
void test_constructor_initializes() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
    CHECK_TRUE(analysis.site_results() == nullptr);
    CHECK_TRUE(analysis.cross_validation_results() == nullptr);
}

// ---- Constructor_WithNullSpatialGEV_ThrowsArgumentNullException (C# 183) ----
void test_null_model_throws() {
    CHECK_THROWS(SpatialGEVAnalysis(std::unique_ptr<SpatialGEV>{}));
}

// ---- Constructor_BayesianAnalysis_HasCorrectModel (C# 192) ----
void test_bayesian_has_correct_model() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    const corehydro::models::ModelBase* model_ptr =
        static_cast<const corehydro::models::ModelBase*>(&analysis.spatial_gev());
    CHECK_TRUE(&analysis.bayesian_analysis().model() == model_ptr);
}

// ---- Constructor_InitializesDefaultProbabilityOrdinates (C# 206) ----
void test_default_probability_ordinates() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
}

// ---- Validate_WithValidConfiguration / _WithMinimalSites / _WithMissingData (C# 361/389/403) ----
void test_validate() {
    SpatialGEVAnalysis valid(make_test_spatial_gev());
    CHECK_TRUE(valid.validate().is_valid);
    SpatialGEVAnalysis minimal(make_minimal_spatial_gev());
    CHECK_TRUE(minimal.validate().is_valid);
    SpatialGEVAnalysis missing(make_spatial_gev_with_missing());
    CHECK_TRUE(missing.validate().is_valid);
}

// ---- ClearResults_ResetsAllResults + ClearResults_ClearsBayesianAnalysisResults (C# 421/438) ----
void test_clear_results() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
    CHECK_TRUE(analysis.site_results() == nullptr);
    CHECK_TRUE(analysis.cross_validation_results() == nullptr);
    CHECK_TRUE(!analysis.bayesian_analysis().is_estimated());
    CHECK_TRUE(!analysis.bayesian_analysis().results().has_value());
}

// ---- GetSiteQuantiles_WhenNotEstimated_ThrowsInvalidOperationException (C# 559) ----
void test_get_site_quantiles_not_estimated_throws() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    std::vector<double> probs = {0.5, 0.1, 0.01};
    CHECK_THROWS(analysis.get_site_quantiles(0, probs));
}

// ---- PredictAtUngaugedLocation_WhenNotEstimated_Throws + _HasAccessibleCoordinates (C# 585/599) ----
void test_predict_at_ungauged_not_estimated_throws() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    std::vector<double> coords = {25.0, 10.0};
    std::vector<double> probs = {0.5, 0.1, 0.01};
    CHECK_THROWS(analysis.predict_at_ungauged_location(coords, {}, probs));
    // Coordinates on the underlying model are accessible.
    CHECK_EQ(analysis.spatial_gev().coordinates().size(), static_cast<std::size_t>(5));
}

// ---- SiteWeights_ZeroWeight_ExcludesSite (C# 695) ----
void test_site_weight_zero_excludes() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    analysis.spatial_gev().site_weights()[0] = 0.0;
    CHECK_EQ(analysis.spatial_gev().site_weights()[0], 0.0);
}

// ---- Analysis_ImplementsIBayesianAnalysis (C# 947) ----
void test_implements_ibayesian_analysis() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(dynamic_cast<IBayesianAnalysis*>(&analysis) != nullptr);
}

// ---- Analysis_InheritsFromAnalysisBase (C# 960) ----
void test_inherits_from_analysis_base() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(dynamic_cast<AnalysisBase*>(&analysis) != nullptr);
}

// ---- CrossValidationResults_InitiallyNull + ClearResults_ClearsCrossValidationResults (C# 977/989) ----
void test_cross_validation_results_null() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(analysis.cross_validation_results() == nullptr);
    analysis.clear_results();
    CHECK_TRUE(analysis.cross_validation_results() == nullptr);
}

// ---- SpatialGEV-surface asserts: site/observation count, coordinates, link functions (C# 714/726/738/754) ----
void test_spatial_gev_surface() {
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_EQ(analysis.spatial_gev().sites(), 5);
    CHECK_EQ(analysis.spatial_gev().observations(), 30);
    CHECK_EQ(analysis.spatial_gev().coordinates().size(), static_cast<std::size_t>(5));
    CHECK_EQ(analysis.spatial_gev().coordinates()[0].size(), static_cast<std::size_t>(2));
    // Link functions default to log-link and are configurable.
    CHECK_TRUE(analysis.spatial_gev().use_log_link_for_location());
    CHECK_TRUE(analysis.spatial_gev().use_log_link_for_scale());
    analysis.spatial_gev().set_use_log_link_for_location(false);
    analysis.spatial_gev().set_use_log_link_for_scale(false);
    CHECK_TRUE(!analysis.spatial_gev().use_log_link_for_location());
    CHECK_TRUE(!analysis.spatial_gev().use_log_link_for_scale());
}

// =========================================================================================
// v2.0.1: DTOs, Validate(Godambe+Errors), Information Criteria, Godambe, Kriging,
//         Regional Posterior, Uncertainty Dispatch, CV Accounting, Temporal Block Bootstrap
// =========================================================================================

// Subclass exposing protected `set_is_estimated` for injected-posterior deterministic tests
// (mirrors C# XML-restored `IsEstimated = true` in SpatialGEVAnalysisTests.CreateEstimatedAnalysis).
class TestableSpatialGEVAnalysis : public SpatialGEVAnalysis {
   public:
    using SpatialGEVAnalysis::SpatialGEVAnalysis;
    void set_estimated_for_test(bool value) { set_is_estimated(value); }
};

std::unique_ptr<SpatialGEV> make_spatial_gev_with_spatial_errors() {
    auto model = make_test_spatial_gev();
    model->set_location_errors(
        SpatialRegressionErrors(model->coordinates(), CorrelationFunctionType::Exponential));
    model->set_scale_errors(
        SpatialRegressionErrors(model->coordinates(), CorrelationFunctionType::Exponential));
    model->set_use_location_errors(true);
    model->set_use_scale_errors(true);
    model->set_default_parameters();
    return model;
}

std::vector<double> current_param_values(const SpatialGEV& model) {
    std::vector<double> values;
    values.reserve(model.parameters().size());
    for (const auto& p : model.parameters()) values.push_back(p.value());
    return values;
}

Grid create_draws(const SpatialGEV& model, int location_index) {
    std::vector<double> defaults = current_param_values(model);
    const double offsets[6][3] = {
        {0.00, 0.00, 0.00},  {0.02, -0.01, 0.03}, {-0.01, 0.02, -0.02},
        {0.03, 0.01, 0.01},  {-0.02, -0.02, 0.02}, {0.01, 0.03, -0.03},
    };
    Grid draws;
    draws.reserve(6);
    for (const auto& off : offsets) {
        std::vector<double> v = defaults;
        for (int k = 0; k < 3; ++k) v[static_cast<std::size_t>(location_index + k)] += off[k];
        draws.push_back(std::move(v));
    }
    return draws;
}

std::unique_ptr<TestableSpatialGEVAnalysis> create_estimated_analysis(
    std::unique_ptr<SpatialGEV> model, const Grid& draws, bool skip_ic = true) {
    std::vector<ParameterSet> sets;
    sets.reserve(draws.size());
    std::size_t best_idx = 0;
    double best_fit = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < draws.size(); ++i) {
        std::vector<double> p = draws[i];
        double ll = model->log_likelihood(p);
        sets.emplace_back(draws[i], ll);
        if (ll > best_fit) {
            best_fit = ll;
            best_idx = i;
        }
    }
    MCMCResults results(ParameterSet(sets[best_idx].values, sets[best_idx].fitness), sets, 0.1);

    auto analysis = std::make_unique<TestableSpatialGEVAnalysis>(std::move(model));
    ProbabilityOrdinates po;
    po.clear();
    po.push_back(0.5);
    po.push_back(0.1);
    po.push_back(0.02);
    analysis->set_probability_ordinates(std::move(po));
    analysis->bayesian_analysis().set_custom_mcmc_results(std::move(results), skip_ic);
    analysis->set_estimated_for_test(true);
    return analysis;
}

// ---- C# SpatialGEVResultsTests: FoldAccounting, SiteResults, BootstrapResults ----
void test_results_dtos_defaults_and_roundtrip() {
    SpatialGEVCrossValidationResults cv;
    CHECK_EQ(cv.fold_status.size(), static_cast<std::size_t>(0));
    CHECK_EQ(cv.fold_messages.size(), static_cast<std::size_t>(0));
    CHECK_EQ(cv.successful_folds, 0);
    CHECK_EQ(cv.total_folds, 0);

    cv.fold_status = {SpatialGEVCrossValidationFoldStatus::Succeeded,
                      SpatialGEVCrossValidationFoldStatus::NoObservations,
                      SpatialGEVCrossValidationFoldStatus::FitFailed,
                      SpatialGEVCrossValidationFoldStatus::PredictionFailed};
    cv.fold_messages = {"", "no data", "invalid", "not finite"};
    cv.successful_folds = 1;
    cv.total_folds = 4;
    CHECK_EQ(cv.fold_status.size(), static_cast<std::size_t>(4));
    CHECK_EQ(cv.successful_folds, 1);
    CHECK_EQ(cv.total_folds, 4);
    CHECK_TRUE(cv.fold_messages[2] == "invalid");
    CHECK_EQ(static_cast<int>(SpatialGEVCrossValidationFoldStatus::Succeeded), 0);
    CHECK_EQ(static_cast<int>(SpatialGEVCrossValidationFoldStatus::NoObservations), 1);
    CHECK_EQ(static_cast<int>(SpatialGEVCrossValidationFoldStatus::FitFailed), 2);
    CHECK_EQ(static_cast<int>(SpatialGEVCrossValidationFoldStatus::PredictionFailed), 3);

    SpatialGEVSiteResults site;
    CHECK_TRUE(site.uncertainty_method == SpatialGEVUncertaintyMethod::BayesianPosterior);
    site.uncertainty_method = SpatialGEVUncertaintyMethod::SpatialBootstrap;
    CHECK_TRUE(site.uncertainty_method == SpatialGEVUncertaintyMethod::SpatialBootstrap);

    SpatialGEVBootstrapResults boot;
    CHECK_EQ(boot.requested_replicates, 0);
    CHECK_EQ(boot.successful_replicates, 0);
    CHECK_EQ(boot.failed_replicates(), 0);
    CHECK_TRUE(boot.scheme.empty());

    boot.requested_replicates = 20;
    boot.successful_replicates = 17;
    boot.block_size = 4;
    boot.seed = 12345;
    boot.minimum_success_fraction = 0.5;
    boot.scheme = "temporal block bootstrap";
    CHECK_EQ(boot.failed_replicates(), 3);
    CHECK_EQ(boot.block_size, 4);
    CHECK_EQ(boot.seed, 12345);
    CHECK_NEAR(boot.minimum_success_fraction, 0.5, 0.0);
}

// ---- C# Validate_GodambeSandwichWithSpatialRegressionErrors_ReturnsInvalid (+ siblings) ----
void test_validate_godambe_with_spatial_regression_errors() {
    const std::string expected_msg =
        "Error: The Godambe sandwich uncertainty method cannot be used with spatial regression "
        "errors. Choose Bayesian posterior, Bayesian inflated, or spatial bootstrap uncertainty, "
        "or remove the spatial regression errors.";

    {
        SpatialGEVAnalysis analysis(make_spatial_gev_with_spatial_errors());
        analysis.set_uncertainty_method(SpatialGEVUncertaintyMethod::GodambeSandwich);
        auto v = analysis.validate();
        CHECK_TRUE(!v.is_valid);
        bool found = false;
        for (const auto& m : v.validation_messages) {
            if (m == expected_msg) found = true;
        }
        CHECK_TRUE(found);
    }

    {
        SpatialGEVAnalysis analysis(make_test_spatial_gev());
        analysis.set_uncertainty_method(SpatialGEVUncertaintyMethod::GodambeSandwich);
        auto v = analysis.validate();
        CHECK_TRUE(v.is_valid);
    }

    {
        SpatialGEVAnalysis analysis(make_spatial_gev_with_spatial_errors());
        analysis.set_uncertainty_method(SpatialGEVUncertaintyMethod::BayesianPosterior);
        auto v = analysis.validate();
        CHECK_TRUE(v.is_valid);
    }
}

// ---- C# ComputeInformationCriteria_UsesNonEmptyRowYearBlocks ----
void test_compute_information_criteria_nonempty_row_year_blocks() {
    Grid data = make_at_site_data(30, 5, 12345);
    for (int j = 0; j < 5; ++j) {
        data[4][static_cast<std::size_t>(j)] = std::numeric_limits<double>::quiet_NaN();
    }
    data[10][2] = std::numeric_limits<double>::quiet_NaN();
    SpatialGEV model(data, test_coordinates(), GeneralLinearFunction("Location"),
                     GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    std::vector<double> params = current_param_values(model);
    double log_ll = model.data_log_likelihood(params);

    auto ic = SpatialGEVAnalysis::compute_information_criteria(model, params);
    CHECK_EQ(ic.observation_blocks, 29);
    CHECK_NEAR(ic.aic, GoodnessOfFit::aic(model.number_of_parameters(), log_ll), 1e-12);
    CHECK_NEAR(ic.bic, GoodnessOfFit::bic(29, model.number_of_parameters(), log_ll), 1e-12);
    CHECK_TRUE(std::fabs(ic.bic - GoodnessOfFit::bic(30 * 5 - 6, model.number_of_parameters(),
                                                     log_ll)) > 1e-6);

    // All-NaN data yields 0 blocks and NaN BIC.
    Grid all_nan(5, std::vector<double>(2, std::numeric_limits<double>::quiet_NaN()));
    SpatialGEV empty_model(all_nan, Grid{{0.0, 0.0}, {10.0, 0.0}},
                           GeneralLinearFunction("Location"), GeneralLinearFunction("Scale"),
                           GeneralLinearFunction("Shape"));
    auto empty_ic =
        SpatialGEVAnalysis::compute_information_criteria(empty_model, current_param_values(empty_model));
    CHECK_EQ(empty_ic.observation_blocks, 0);
    CHECK_TRUE(std::isnan(empty_ic.bic));
}

// ---- C# PredictiveCriteria_FromInjectedDraws_UseRowYearPointwiseTerms ----
void test_predictive_criteria_use_row_year_pointwise_terms() {
    auto model = make_test_spatial_gev();
    Grid draws = create_draws(*model, 0);
    auto analysis = create_estimated_analysis(std::move(model), draws, /*skip_ic=*/false);
    const SpatialGEV& m = analysis->spatial_gev();

    const int rows = m.observations();
    const int draw_count = static_cast<int>(draws.size());
    Grid mat(static_cast<std::size_t>(rows),
             std::vector<double>(static_cast<std::size_t>(draw_count), 0.0));
    for (int d = 0; d < draw_count; ++d) {
        std::vector<double> pw = m.pointwise_data_log_likelihood(draws[static_cast<std::size_t>(d)]);
        CHECK_EQ(static_cast<int>(pw.size()), rows);
        for (int r = 0; r < rows; ++r) {
            mat[static_cast<std::size_t>(r)][static_cast<std::size_t>(d)] =
                pw[static_cast<std::size_t>(r)];
        }
    }

    double lppd = 0.0;
    double p_waic = 0.0;
    for (int r = 0; r < rows; ++r) {
        const auto& row = mat[static_cast<std::size_t>(r)];
        double max_val = -std::numeric_limits<double>::infinity();
        for (double v : row) max_val = std::max(max_val, v);
        double sum_exp = 0.0;
        double mean_val = 0.0;
        for (double v : row) {
            sum_exp += std::exp(v - max_val);
            mean_val += v;
        }
        mean_val /= static_cast<double>(draw_count);
        double var = 0.0;
        for (double v : row) var += (v - mean_val) * (v - mean_val);
        var /= static_cast<double>(draw_count - 1);
        lppd += max_val + std::log(sum_exp) - std::log(static_cast<double>(draw_count));
        p_waic += var;
    }

    CHECK_NEAR(analysis->bayesian_analysis().waic(), -2.0 * lppd + 2.0 * p_waic, 1e-8);
    CHECK_NEAR(analysis->bayesian_analysis().waic_pd(), p_waic, 1e-8);
    CHECK_EQ(static_cast<int>(analysis->bayesian_analysis().pareto_k().size()), rows);
    CHECK_TRUE(std::isfinite(analysis->bayesian_analysis().looic()));
}

// ---- C# ComputeGodambeCovariance_Singular/WellConditioned/Factor/WrongCount ----
void test_godambe_covariance_contracts() {
    // Singular Hessian (zero covariate column): strict failure without substitute matrix.
    {
        Matrix zero_cov(5, 1);
        auto model = std::make_unique<SpatialGEV>(
            make_at_site_data(30, 5, 12345), test_coordinates(),
            GeneralLinearFunction("Location", zero_cov), GeneralLinearFunction("Scale"),
            GeneralLinearFunction("Shape"));
        std::vector<double> params = current_param_values(*model);
        CHECK_EQ(params.size(), static_cast<std::size_t>(4));
        SpatialGEVAnalysis analysis(std::move(model));

        auto cov = analysis.compute_godambe_covariance(params);
        CHECK_TRUE(!cov.has_value());
        CHECK_TRUE(analysis.godambe_covariance() == nullptr);
        CHECK_TRUE(analysis.godambe_covariance_status() == CovarianceComputationStatus::Failed);
        CHECK_TRUE(analysis.godambe_covariance_diagnostic().has_value());
        CHECK_TRUE(analysis.godambe_covariance_diagnostic()->find("singular") != std::string::npos);
    }

    // Well-conditioned intercept-only model: available, symmetric, finite, positive variances;
    // ClearResults resets status to NotComputed.
    {
        auto model = make_test_spatial_gev();
        std::vector<double> params = current_param_values(*model);
        SpatialGEVAnalysis analysis(std::move(model));

        auto cov = analysis.compute_godambe_covariance(params);
        CHECK_TRUE(cov.has_value());
        CHECK_TRUE(analysis.godambe_covariance() != nullptr);
        CHECK_TRUE(analysis.godambe_covariance_status() == CovarianceComputationStatus::Available);
        CHECK_TRUE(!analysis.godambe_covariance_diagnostic().has_value());

        std::size_t n = params.size();
        CHECK_EQ(cov->size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            CHECK_EQ((*cov)[i].size(), n);
            CHECK_TRUE((*cov)[i][i] > 0.0 && std::isfinite((*cov)[i][i]));
            for (std::size_t j = 0; j < n; ++j) {
                CHECK_TRUE(std::isfinite((*cov)[i][j]));
                double tol = 1e-10 * std::max(1.0, std::fabs((*cov)[i][j]));
                CHECK_NEAR((*cov)[i][j], (*cov)[j][i], tol);
            }
        }

        analysis.clear_results();
        CHECK_TRUE(analysis.godambe_covariance() == nullptr);
        CHECK_TRUE(analysis.godambe_covariance_status() ==
                   CovarianceComputationStatus::NotComputed);
        CHECK_TRUE(!analysis.godambe_covariance_diagnostic().has_value());
    }

    // FactorGodambeCovariance rejects non-positive-definite covariance with contextual message.
    {
        Grid singular = {{1.0, 1.0}, {1.0, 1.0}};
        bool caught_expected = false;
        try {
            (void)SpatialGEVAnalysis::factor_godambe_covariance(singular);
        } catch (const std::runtime_error& ex) {
            std::string msg = ex.what();
            caught_expected = msg.find("Godambe sandwich covariance") != std::string::npos;
        }
        CHECK_TRUE(caught_expected);
    }

    // Wrong parameter count throws std::invalid_argument and leaves status NotComputed.
    {
        SpatialGEVAnalysis analysis(make_test_spatial_gev());
        bool caught_invalid = false;
        try {
            (void)analysis.compute_godambe_covariance(std::vector<double>{1.0});
        } catch (const std::invalid_argument&) {
            caught_invalid = true;
        }
        CHECK_TRUE(caught_invalid);
        CHECK_TRUE(analysis.godambe_covariance_status() ==
                   CovarianceComputationStatus::NotComputed);
        // No-arg overload without MAP throws std::runtime_error.
        CHECK_THROWS(analysis.compute_godambe_covariance());
    }
}

// ---- C# PredictAtUngaugedLocation_UsesConditionalGaussianProcessPerDraw + Covariate guard ----
void test_predict_at_ungauged_conditional_gp_and_covariate_validation() {
    auto model = make_test_spatial_gev();
    model->set_location_errors(
        SpatialRegressionErrors(model->coordinates(), CorrelationFunctionType::Exponential));
    model->set_use_location_errors(true);
    model->set_default_parameters();

    Grid draws = create_draws(*model, 0);
    const double errors[5] = {0.05, -0.04, 0.02, 0.01, -0.03};
    for (std::size_t d = 0; d < draws.size(); ++d) {
        draws[d][3] = 0.25;
        draws[d][4] = 20.0;
        for (int j = 0; j < 5; ++j) {
            draws[d][static_cast<std::size_t>(5 + j)] =
                errors[j] + 0.01 * static_cast<double>(d);
        }
    }

    std::vector<double> target = {12.0, 7.0};
    std::vector<double> probabilities = {0.5, 0.1, 0.01};

    double expected = 0.0;
    for (const auto& draw : draws) {
        SpatialGEV clone = model->clone();
        clone.set_parameter_values(draw);
        expected += clone.predict_at_ungauged(target, {}).first[0];
    }
    expected /= static_cast<double>(draws.size());

    auto analysis = create_estimated_analysis(std::move(model), draws);

    analysis->set_sample_conditional_residual(false);
    SpatialGEVSiteResults deterministic =
        analysis->predict_at_ungauged_location(target, {}, probabilities);

    analysis->set_sample_conditional_residual(true);
    SpatialGEVSiteResults sampled_a =
        analysis->predict_at_ungauged_location(target, {}, probabilities);
    SpatialGEVSiteResults sampled_b =
        analysis->predict_at_ungauged_location(target, {}, probabilities);

    CHECK_NEAR(deterministic.location_mean, expected, 1e-9 * expected);
    CHECK_NEAR(sampled_a.location_mean, sampled_b.location_mean, 0.0);
    CHECK_TRUE(std::fabs(deterministic.location_mean - sampled_a.location_mean) > 1e-9);
    CHECK_TRUE((sampled_a.location_upper - sampled_a.location_lower) >=
               (deterministic.location_upper - deterministic.location_lower) - 1e-12);

    // Covariate validation rejects missing/wrong-length covariate vectors for covariate trends.
    Matrix cov_mat(5, 2);
    Grid coords = test_coordinates();
    for (int j = 0; j < 5; ++j) {
        cov_mat(j, 0) = coords[static_cast<std::size_t>(j)][0];
        cov_mat(j, 1) = coords[static_cast<std::size_t>(j)][1];
    }
    auto cov_model = std::make_unique<SpatialGEV>(
        make_at_site_data(30, 5, 12345), coords, GeneralLinearFunction("Location", cov_mat),
        GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    Grid cov_draws = create_draws(*cov_model, 0);
    auto cov_analysis = create_estimated_analysis(std::move(cov_model), cov_draws);
    CHECK_THROWS(cov_analysis->predict_at_ungauged_location(target, {}, probabilities));
    CHECK_THROWS(cov_analysis->predict_at_ungauged_location(target, {1.0}, probabilities));
    auto ok_pred = cov_analysis->predict_at_ungauged_location(target, {12.0, 7.0}, probabilities);
    CHECK_EQ(ok_pred.site_index, -1);
    CHECK_TRUE(std::isfinite(ok_pred.location_mean));
}

// ---- C# RegionalCurve_FromInjectedDraws_IsPosteriorOfTheRegionalMean ----
void test_regional_curve_is_posterior_of_regional_mean() {
    Grid coords = test_coordinates();
    Matrix covariates(5, 2);
    for (int j = 0; j < 5; ++j) {
        covariates(j, 0) = coords[static_cast<std::size_t>(j)][0];
        covariates(j, 1) = coords[static_cast<std::size_t>(j)][1];
    }
    auto model = std::make_unique<SpatialGEV>(
        make_at_site_data(30, 5, 12345), coords, GeneralLinearFunction("Location", covariates),
        GeneralLinearFunction("Scale"), GeneralLinearFunction("Shape"));
    model->parameters()[1].set_value(0.004);
    model->parameters()[2].set_value(-0.003);
    model->set_parameter_values(current_param_values(*model));

    Grid draws = create_draws(*model, 0);
    SpatialGEV model_copy = model->clone();
    auto analysis = create_estimated_analysis(std::move(model), draws);
    double alpha = 1.0 - analysis->bayesian_analysis().credible_interval_width();

    analysis->rebuild_posterior_results();
    const auto* regional = analysis->analysis_results();
    CHECK_TRUE(regional != nullptr);

    const double probabilities[3] = {0.5, 0.1, 0.02};
    for (int p = 0; p < 3; ++p) {
        std::size_t up = static_cast<std::size_t>(p);
        std::vector<double> values(draws.size(), 0.0);
        for (std::size_t d = 0; d < draws.size(); ++d) {
            SpatialGEV clone = model_copy.clone();
            clone.set_parameter_values(draws[d]);
            double sum = 0.0;
            for (int j = 0; j < 5; ++j) sum += clone.inverse_cdf(1.0 - probabilities[p], j);
            values[d] = sum / 5.0;
        }
        double mean_val = corehydro::numerics::data::mean(values);
        std::sort(values.begin(), values.end());
        CHECK_NEAR(regional->mean_curve[up], mean_val, 1e-9 * mean_val);
        CHECK_NEAR(regional->confidence_intervals[up][0],
                   corehydro::numerics::data::percentile(values, alpha / 2.0, true),
                   1e-9 * mean_val);
        CHECK_NEAR(regional->confidence_intervals[up][1],
                   corehydro::numerics::data::percentile(values, 1.0 - alpha / 2.0, true),
                   1e-9 * mean_val);
    }

    CHECK_TRUE(analysis->site_results() != nullptr);
    for (const auto& s : *analysis->site_results()) {
        CHECK_TRUE(s.uncertainty_method == SpatialGEVUncertaintyMethod::BayesianPosterior);
    }
}

// ---- C# ApplyUncertaintyMethod_RecordsTheAppliedMethod (+ SpatialBootstrap + strict fail) ----
void test_apply_uncertainty_method_dispatch() {
    auto model = make_test_spatial_gev();
    Grid draws = create_draws(*model, 0);
    auto analysis = create_estimated_analysis(std::move(model), draws);
    analysis->bayesian_analysis().set_output_length(200);
    analysis->rebuild_posterior_results();

    double posterior_width = analysis->analysis_results()->confidence_intervals[1][1] -
                             analysis->analysis_results()->confidence_intervals[1][0];
    double site_width = (*analysis->site_results())[0].quantile_upper[1] -
                        (*analysis->site_results())[0].quantile_lower[1];

    // BayesianInflated widens BOTH site and regional intervals by sqrt(VIF).
    analysis->set_uncertainty_method(SpatialGEVUncertaintyMethod::BayesianInflated);
    analysis->apply_uncertainty_method();

    double sqrt_vif = std::sqrt(analysis->variance_inflation_factor());
    CHECK_TRUE(analysis->applied_uncertainty_method().has_value());
    CHECK_TRUE(*analysis->applied_uncertainty_method() ==
               SpatialGEVUncertaintyMethod::BayesianInflated);
    for (const auto& site : *analysis->site_results()) {
        CHECK_TRUE(site.uncertainty_method == SpatialGEVUncertaintyMethod::BayesianInflated);
    }
    double inflated_site_width = (*analysis->site_results())[0].quantile_upper[1] -
                                 (*analysis->site_results())[0].quantile_lower[1];
    double inflated_regional_width = analysis->analysis_results()->confidence_intervals[1][1] -
                                     analysis->analysis_results()->confidence_intervals[1][0];
    CHECK_NEAR(inflated_site_width, site_width * sqrt_vif, 1e-9 * site_width);
    CHECK_NEAR(inflated_regional_width, posterior_width * sqrt_vif, 1e-9 * posterior_width);

    // GodambeSandwich propagates Gaussian draws N(MAP, Sigma) through site + regional results.
    analysis->set_uncertainty_method(SpatialGEVUncertaintyMethod::GodambeSandwich);
    analysis->apply_uncertainty_method();

    CHECK_TRUE(*analysis->applied_uncertainty_method() ==
               SpatialGEVUncertaintyMethod::GodambeSandwich);
    CHECK_TRUE(analysis->godambe_covariance_status() == CovarianceComputationStatus::Available);
    for (const auto& site : *analysis->site_results()) {
        CHECK_TRUE(site.uncertainty_method == SpatialGEVUncertaintyMethod::GodambeSandwich);
        CHECK_TRUE(std::isfinite(site.location_lower) && site.location_lower <= site.location_mean &&
                   site.location_mean <= site.location_upper);
        for (std::size_t p = 0; p < site.quantile_lower.size(); ++p) {
            CHECK_TRUE(site.quantile_lower[p] <= site.quantile_upper[p]);
        }
    }
    CHECK_TRUE(std::isfinite(analysis->analysis_results()->confidence_intervals[1][0]));
    CHECK_TRUE(std::isfinite(analysis->analysis_results()->confidence_intervals[1][1]));

    // SpatialBootstrap runs temporal block bootstrap with warm-started MAP refits and records
    // BootstrapResults, replacing both site and regional bounds.
    analysis->set_uncertainty_method(SpatialGEVUncertaintyMethod::SpatialBootstrap);
    analysis->set_bootstrap_replicates(4);
    analysis->set_bootstrap_block_size(5);
    analysis->apply_uncertainty_method();

    CHECK_TRUE(*analysis->applied_uncertainty_method() ==
               SpatialGEVUncertaintyMethod::SpatialBootstrap);
    const SpatialGEVBootstrapResults* br = analysis->bootstrap_results();
    CHECK_TRUE(br != nullptr);
    CHECK_EQ(br->requested_replicates, 4);
    CHECK_TRUE(br->successful_replicates >= 2);
    CHECK_EQ(br->failed_replicates(), br->requested_replicates - br->successful_replicates);
    CHECK_EQ(br->block_size, 5);
    CHECK_EQ(br->seed, analysis->bayesian_analysis().prng_seed());
    CHECK_NEAR(br->minimum_success_fraction, 0.5, 1e-12);
    CHECK_TRUE(!br->scheme.empty());
    for (const auto& site : *analysis->site_results()) {
        CHECK_TRUE(site.uncertainty_method == SpatialGEVUncertaintyMethod::SpatialBootstrap);
        for (std::size_t p = 0; p < site.quantile_lower.size(); ++p) {
            CHECK_TRUE(std::isfinite(site.quantile_lower[p]) &&
                       std::isfinite(site.quantile_upper[p]) &&
                       site.quantile_lower[p] <= site.quantile_upper[p]);
        }
    }
    CHECK_TRUE(std::isfinite(analysis->analysis_results()->confidence_intervals[1][0]));
    CHECK_TRUE(std::isfinite(analysis->analysis_results()->confidence_intervals[1][1]));
    CHECK_TRUE(analysis->analysis_results()->confidence_intervals[1][0] <=
               analysis->analysis_results()->confidence_intervals[1][1]);

    // Singular Godambe fails strictly (no silent fallback to BayesianPosterior).
    Matrix zero_cov(5, 1);
    auto singular_model = std::make_unique<SpatialGEV>(
        make_at_site_data(30, 5, 12345), test_coordinates(),
        GeneralLinearFunction("Location", zero_cov), GeneralLinearFunction("Scale"),
        GeneralLinearFunction("Shape"));
    Grid singular_draws = create_draws(*singular_model, 0);
    auto singular_analysis = create_estimated_analysis(std::move(singular_model), singular_draws);
    singular_analysis->rebuild_posterior_results();
    singular_analysis->set_uncertainty_method(SpatialGEVUncertaintyMethod::GodambeSandwich);
    CHECK_THROWS(singular_analysis->apply_uncertainty_method());
    CHECK_TRUE(!singular_analysis->applied_uncertainty_method().has_value());
}

// ---- C# RunCrossValidationAsync_WhenNoFoldSucceeds + CompleteCrossValidation ----
void test_cross_validation_accounting_contracts() {
    // 2-site minimal model: every fold has 1 site -> invalid -> FitFailed -> throws, null result.
    {
        SpatialGEVAnalysis analysis(make_minimal_spatial_gev());
        bool caught = false;
        std::string msg;
        try {
            analysis.run_cross_validation();
        } catch (const std::runtime_error& ex) {
            caught = true;
            msg = ex.what();
        }
        CHECK_TRUE(caught);
        CHECK_TRUE(msg.find("no successful fold") != std::string::npos);
        CHECK_TRUE(msg.find("FitFailed") != std::string::npos);
        CHECK_TRUE(analysis.cross_validation_results() == nullptr);
        CHECK_TRUE(!analysis.is_estimated());
    }

    // CompleteCrossValidation averages only successful folds and preserves failed-fold NaN/status.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        SpatialGEVAnalysis analysis(make_test_spatial_gev());
        SpatialGEVCrossValidationResults results;
        results.site_prediction_errors = {2.0, nan, -4.0, nan, nan};
        results.site_rmse = {1.0, nan, 2.0, nan, nan};
        results.site_bias = {0.25, nan, -0.50, nan, nan};
        results.site_crps = {0.0, 0.0, 0.0, 0.0, 0.0};
        results.fold_status = {SpatialGEVCrossValidationFoldStatus::Succeeded,
                               SpatialGEVCrossValidationFoldStatus::PredictionFailed,
                               SpatialGEVCrossValidationFoldStatus::Succeeded,
                               SpatialGEVCrossValidationFoldStatus::FitFailed,
                               SpatialGEVCrossValidationFoldStatus::NoObservations};
        results.fold_messages = {"", "The held-out prediction failed.", "",
                                 "The reduced training model could not be fitted.",
                                 "The held-out site has no finite observation."};
        results.total_folds = 5;

        analysis.complete_cross_validation(std::move(results), {2.0, -4.0}, {0.25, -0.50}, 5);

        const auto* cv = analysis.cross_validation_results();
        CHECK_TRUE(cv != nullptr);
        CHECK_EQ(cv->successful_folds, 2);
        CHECK_EQ(cv->total_folds, 5);
        CHECK_NEAR(cv->mean_absolute_error, 3.0, 1e-12);
        CHECK_NEAR(cv->root_mean_square_error, std::sqrt(10.0), 1e-12);
        CHECK_NEAR(cv->mean_bias, -0.125, 1e-12);
        CHECK_TRUE(cv->fold_status[1] == SpatialGEVCrossValidationFoldStatus::PredictionFailed);
        CHECK_TRUE(cv->fold_status[3] == SpatialGEVCrossValidationFoldStatus::FitFailed);
        CHECK_TRUE(cv->fold_status[4] == SpatialGEVCrossValidationFoldStatus::NoObservations);
        CHECK_TRUE(std::isnan(cv->site_prediction_errors[1]));
        CHECK_TRUE(!analysis.is_estimated());
        CHECK_TRUE(!analysis.bayesian_analysis().is_estimated());
        CHECK_TRUE(analysis.analysis_results() == nullptr);
    }
}

// ---- C# BuildBlockBootstrapRows_DrawsContiguousWrappingBlocks + UncertaintySettings ----
void test_block_bootstrap_rows_and_settings() {
    MersenneTwister rng_a(12345);
    MersenneTwister rng_b(12345);
    std::vector<int> rows = SpatialGEVAnalysis::build_block_bootstrap_rows(30, 4, rng_a);
    std::vector<int> again = SpatialGEVAnalysis::build_block_bootstrap_rows(30, 4, rng_b);

    CHECK_EQ(rows.size(), static_cast<std::size_t>(30));
    CHECK_TRUE(rows == again);
    for (int r : rows) CHECK_TRUE(r >= 0 && r < 30);
    for (std::size_t i = 0; i < rows.size(); i += 4) {
        for (std::size_t k = 1; k < 4 && i + k < rows.size(); ++k) {
            CHECK_EQ(rows[i + k], (rows[i] + static_cast<int>(k)) % 30);
        }
    }

    MersenneTwister rng_c(1);
    std::vector<int> single = SpatialGEVAnalysis::build_block_bootstrap_rows(10, 1, rng_c);
    CHECK_EQ(single.size(), static_cast<std::size_t>(10));

    // Settings defaults and range guards.
    SpatialGEVAnalysis analysis(make_test_spatial_gev());
    CHECK_TRUE(!analysis.applied_uncertainty_method().has_value());
    CHECK_TRUE(analysis.bootstrap_results() == nullptr);
    CHECK_TRUE(analysis.sample_conditional_residual());
    CHECK_EQ(analysis.bootstrap_replicates(), 200);
    CHECK_EQ(analysis.bootstrap_block_size(), 0);
    CHECK_THROWS(analysis.set_bootstrap_replicates(0));
    CHECK_THROWS(analysis.set_bootstrap_replicates(-5));
    CHECK_THROWS(analysis.set_bootstrap_block_size(-1));
    analysis.set_bootstrap_replicates(50);
    analysis.set_bootstrap_block_size(3);
    CHECK_EQ(analysis.bootstrap_replicates(), 50);
    CHECK_EQ(analysis.bootstrap_block_size(), 3);
}

}  // namespace

int main() {
    test_constructor_initializes();
    test_null_model_throws();
    test_bayesian_has_correct_model();
    test_default_probability_ordinates();
    test_validate();
    test_clear_results();
    test_get_site_quantiles_not_estimated_throws();
    test_predict_at_ungauged_not_estimated_throws();
    test_site_weight_zero_excludes();
    test_implements_ibayesian_analysis();
    test_inherits_from_analysis_base();
    test_cross_validation_results_null();
    test_spatial_gev_surface();
    test_results_dtos_defaults_and_roundtrip();
    test_validate_godambe_with_spatial_regression_errors();
    test_compute_information_criteria_nonempty_row_year_blocks();
    test_predictive_criteria_use_row_year_pointwise_terms();
    test_godambe_covariance_contracts();
    test_predict_at_ungauged_conditional_gp_and_covariate_validation();
    test_regional_curve_is_posterior_of_regional_mean();
    test_apply_uncertainty_method_dispatch();
    test_cross_validation_accounting_contracts();
    test_block_bootstrap_rows_and_settings();

    return chtest::summary("spatial_gev_analysis");
}
