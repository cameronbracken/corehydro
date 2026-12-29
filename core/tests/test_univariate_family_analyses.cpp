// Structural / behavioral tests for the univariate-FAMILY analyses (D1):
//   corehydro::analyses::MixtureAnalysis, PointProcessAnalysis, CompetingRiskAnalysis.
//
// These transcribe the STRUCTURAL C# tests from
//   RMC.BestFit.Tests/Univariate/MixtureAnalysisTests.cs
//   RMC.BestFit.Tests/Univariate/PointProcessAnalysisTests.cs
//   RMC.BestFit.Tests/Univariate/CompetingRiskAnalysisTests.cs
// There are NO numeric MCMC oracles for these families (the real parity lives in the absent
// RMC.BestFit.Verification project); every assertion here is a config-default, a
// model-property, a return-null-when-unestimated, or a Validate() check. Data fixtures are
// generated from the ported bit-exact Mersenne Twister (deterministic).
//
// SKIPPED / ADAPTED C# test methods (reasons in task-D1-report.md):
//   * XmlSerialization_RoundTrip_*, Constructor_WithNullXElement_*, XmlSerialization_WithBayesianSettings_*,
//     ToXElement_CreatesValidXmlStructure -- XML (de)serialization surface, dropped project-wide.
//   * ProbabilityOrdinates_Change_RaisesPropertyChanged, ModelPropertyChange_ClearsResults --
//     INotifyPropertyChanged / INotifyCollectionChanged; no notification system in this port.
//   * CancelAnalysis_WhenNotRunning_DoesNotThrow -- CancelAnalysis is WPF cancellation plumbing,
//     dropped in AnalysisBase.
//   * RunAsync_RaisesAnalysisStarting/CompletedEvent -- run-lifecycle events, dropped in AnalysisBase.
//   * IUnivariateAnalysis_*_IsAccessible -- adapted to a single interface-upcast check per family.
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "corehydro/analyses/univariate/competing_risk_analysis.hpp"
#include "corehydro/analyses/univariate/mixture_analysis.hpp"
#include "corehydro/analyses/univariate/point_process_analysis.hpp"
#include "corehydro/analyses/support/i_univariate_analysis.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/data_frame/data_collections/exact_series.hpp"
#include "corehydro/models/univariate_distribution/competing_risks_model.hpp"
#include "corehydro/models/univariate_distribution/mixture_model.hpp"
#include "corehydro/models/univariate_distribution/point_process_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/gumbel.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "check.hpp"

using corehydro::analyses::CompetingRiskAnalysis;
using corehydro::analyses::IUnivariateAnalysis;
using corehydro::analyses::MixtureAnalysis;
using corehydro::analyses::PointProcessAnalysis;
using corehydro::estimation::PointEstimateType;
using corehydro::models::CompetingRisksModel;
using corehydro::models::DataFrame;
using corehydro::models::ExactSeries;
using corehydro::models::MixtureModel;
using corehydro::models::PointProcessModel;
using corehydro::numerics::data::GoodnessOfFit;
using corehydro::numerics::distributions::CompetingRisks;
using corehydro::numerics::distributions::Mixture;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionBase;
using corehydro::numerics::math::optimization::ParameterSet;
using corehydro::numerics::sampling::mcmc::MCMCResults;
using corehydro::numerics::sampling::mcmc::MCMCSampler;
using UDT = corehydro::numerics::distributions::UnivariateDistributionType;

namespace {

// ---- Deterministic fixtures (ported Mersenne Twister is bit-exact) ----------------------

DataFrame bimodal_frame() {
    // A Normal(5500, 600) "snowmelt" component plus a Normal(20000, 3000) "rainfall" component.
    std::vector<double> low = corehydro::numerics::distributions::Normal(5500.0, 600.0)
                                  .generate_random_values(10, 12345);
    std::vector<double> high = corehydro::numerics::distributions::Normal(20000.0, 3000.0)
                                   .generate_random_values(10, 67890);
    std::vector<double> all = low;
    all.insert(all.end(), high.begin(), high.end());
    DataFrame df;
    df.set_exact_series(ExactSeries(all));
    df.calculate_plotting_positions();
    return df;
}

DataFrame gumbel_frame(double location, double scale, int size) {
    std::vector<double> v = corehydro::numerics::distributions::Gumbel(location, scale)
                                .generate_random_values(size, 12345);
    DataFrame df;
    df.set_exact_series(ExactSeries(v));
    df.calculate_plotting_positions();
    return df;
}

std::unique_ptr<MixtureModel> make_mixture_model(
    const std::vector<UDT>& types = {UDT::Normal, UDT::Normal}) {
    return std::make_unique<MixtureModel>(bimodal_frame(), types);
}

std::unique_ptr<PointProcessModel> make_point_process_model() {
    auto model = std::make_unique<PointProcessModel>();
    model->set_data_frame(gumbel_frame(20000.0, 3000.0, 30));
    model->set_threshold(14000.0);
    return model;
}

std::unique_ptr<CompetingRisksModel> make_competing_risks_model(
    const std::vector<UDT>& types = {UDT::Gumbel, UDT::Gumbel}) {
    return std::make_unique<CompetingRisksModel>(gumbel_frame(15000.0, 4000.0, 30), types);
}

// =========================================================================================
// MixtureAnalysis
// =========================================================================================

// C# Constructor_WithMixtureModel_InitializesCorrectly
void test_mixture_constructor_initializes() {
    MixtureModel* raw = nullptr;
    auto model = make_mixture_model();
    raw = model.get();
    MixtureAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.mixture_distribution() == raw);
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Constructor_WithNullModel_ThrowsArgumentNullException
void test_mixture_null_model_throws() {
    CHECK_THROWS(MixtureAnalysis(std::unique_ptr<MixtureModel>{}));
}

// C# Constructor_BayesianAnalysis_HasCorrectModel
void test_mixture_bayesian_has_correct_model() {
    auto model = make_mixture_model();
    MixtureModel* raw = model.get();
    MixtureAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

// C# Validate_WithValidConfiguration_ReturnsValid / Validate_PropagatesModelValidation
void test_mixture_validate_valid() {
    MixtureAnalysis analysis(make_mixture_model());
    CHECK_TRUE(analysis.validate().is_valid);
}

// C# Validate_WithGEVComponents_ReturnsValid
void test_mixture_validate_gev_valid() {
    MixtureAnalysis analysis(make_mixture_model(
        {UDT::GeneralizedExtremeValue, UDT::GeneralizedExtremeValue}));
    CHECK_TRUE(analysis.validate().is_valid);
}

// C# ClearResults_ResetsAllResults
void test_mixture_clear_results() {
    MixtureAnalysis analysis(make_mixture_model());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# GetDistribution_WhenNotEstimated_ReturnsNull / GetPointEstimateDistribution_WhenNotEstimated
void test_mixture_getters_null_when_unestimated() {
    MixtureAnalysis analysis(make_mixture_model());
    CHECK_TRUE(analysis.get_distribution(0) == nullptr);
    CHECK_TRUE(analysis.get_point_estimate_distribution() == nullptr);
}

// C# Constructor_WithVariousComponentTypes_InitializesCorrectly (component type match)
void test_mixture_component_types() {
    for (UDT t : {UDT::Normal, UDT::LogNormal, UDT::Gumbel, UDT::GeneralizedExtremeValue}) {
        MixtureAnalysis analysis(make_mixture_model({t, t}));
        CHECK_TRUE(analysis.mixture_distribution().mixture()->component(0).type() == t);
    }
}

// C# Constructor_WithVariousComponentCounts_InitializesCorrectly / Constructor_WithSingleComponent
void test_mixture_component_counts() {
    for (int count : {1, 2, 3}) {
        std::vector<UDT> types(static_cast<std::size_t>(count), UDT::Normal);
        MixtureAnalysis analysis(make_mixture_model(types));
        CHECK_EQ(analysis.mixture_distribution().mixture()->component_count(), count);
    }
}

// C# ProbabilityOrdinates_DefaultInitialization_HasDefaultValues / ProbabilityOrdinates_CanBeModified
void test_mixture_probability_ordinates() {
    MixtureAnalysis analysis(make_mixture_model());
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    analysis.probability_ordinates().clear();
    analysis.probability_ordinates().add(0.5);
    analysis.probability_ordinates().add(0.1);
    analysis.probability_ordinates().add(0.01);
    CHECK_EQ(analysis.probability_ordinates().count(), static_cast<std::size_t>(3));
    CHECK_TRUE(analysis.probability_ordinates()[0] == 0.5);
}

// C# BayesianAnalysis_HasDefaultSettings
void test_mixture_bayesian_defaults() {
    MixtureAnalysis analysis(make_mixture_model());
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
    CHECK_TRUE(analysis.bayesian_analysis().warmup_iterations() >= 0);
}

// C# IUnivariateAnalysis_* (interface upcast is usable)
void test_mixture_interface_accessible() {
    MixtureAnalysis analysis(make_mixture_model());
    IUnivariateAnalysis& iface = analysis;
    CHECK_TRUE(iface.probability_ordinates().count() > 0);
    CHECK_TRUE(iface.get_distribution(0) == nullptr);
}

// =========================================================================================
// PointProcessAnalysis
// =========================================================================================

// C# Constructor_WithModel_InitializesCorrectly
void test_pp_constructor_initializes() {
    auto model = make_point_process_model();
    PointProcessModel* raw = model.get();
    PointProcessAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.point_process() == raw);
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Constructor_WithNullModel_ThrowsArgumentNullException
void test_pp_null_model_throws() {
    CHECK_THROWS(PointProcessAnalysis(std::unique_ptr<PointProcessModel>{}));
}

// C# Constructor_BayesianAnalysis_HasCorrectModel
void test_pp_bayesian_has_correct_model() {
    auto model = make_point_process_model();
    PointProcessModel* raw = model.get();
    PointProcessAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

// C# Validate_WithValidConfiguration_ReturnsValid
void test_pp_validate_valid() {
    PointProcessAnalysis analysis(make_point_process_model());
    CHECK_TRUE(analysis.validate().is_valid);
}

// C# ClearResults_ResetsAllResults
void test_pp_clear_results() {
    PointProcessAnalysis analysis(make_point_process_model());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# GetDistribution_WhenNotEstimated_ReturnsNull / GetPointEstimateDistribution_WhenNotEstimated
void test_pp_getters_null_when_unestimated() {
    PointProcessAnalysis analysis(make_point_process_model());
    CHECK_TRUE(analysis.get_distribution(0) == nullptr);
    CHECK_TRUE(analysis.get_point_estimate_distribution() == nullptr);
}

// C# Threshold_CanBeSet / ObservationPeriod_CanBeSet
void test_pp_threshold_and_years_settable() {
    PointProcessAnalysis analysis(make_point_process_model());
    analysis.point_process().set_threshold(15000.0);
    CHECK_TRUE(analysis.point_process().threshold() == 15000.0);
    analysis.point_process().set_total_years(365.25);
    CHECK_NEAR(analysis.point_process().total_years(), 365.25, 0.01);
}

// C# ProbabilityOrdinates_DefaultInitialization_HasDefaultValues
void test_pp_probability_ordinates_default() {
    PointProcessAnalysis analysis(make_point_process_model());
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
}

// C# BayesianAnalysis_HasDefaultSettings
void test_pp_bayesian_defaults() {
    PointProcessAnalysis analysis(make_point_process_model());
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
}

// C# IUnivariateAnalysis_ProbabilityOrdinates_IsAccessible
void test_pp_interface_accessible() {
    PointProcessAnalysis analysis(make_point_process_model());
    IUnivariateAnalysis& iface = analysis;
    CHECK_TRUE(iface.probability_ordinates().count() > 0);
}

// =========================================================================================
// CompetingRiskAnalysis
// =========================================================================================

// C# Constructor_WithModel_InitializesCorrectly
void test_cr_constructor_initializes() {
    auto model = make_competing_risks_model();
    CompetingRisksModel* raw = model.get();
    CompetingRiskAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.competing_risks_distribution() == raw);
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# Constructor_WithNullModel_ThrowsArgumentNullException
void test_cr_null_model_throws() {
    CHECK_THROWS(CompetingRiskAnalysis(std::unique_ptr<CompetingRisksModel>{}));
}

// C# Constructor_BayesianAnalysis_HasCorrectModel
void test_cr_bayesian_has_correct_model() {
    auto model = make_competing_risks_model();
    CompetingRisksModel* raw = model.get();
    CompetingRiskAnalysis analysis(std::move(model));
    CHECK_TRUE(&analysis.bayesian_analysis().model() == raw);
}

// C# Validate_WithValidConfiguration_ReturnsValid
void test_cr_validate_valid() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    CHECK_TRUE(analysis.validate().is_valid);
}

// C# Validate_WithGEVComponents_ReturnsValid
void test_cr_validate_gev_valid() {
    CompetingRiskAnalysis analysis(make_competing_risks_model(
        {UDT::GeneralizedExtremeValue, UDT::GeneralizedExtremeValue}));
    CHECK_TRUE(analysis.validate().is_valid);
}

// C# ClearResults_ResetsAllResults
void test_cr_clear_results() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    analysis.clear_results();
    CHECK_TRUE(!analysis.is_estimated());
    CHECK_TRUE(analysis.analysis_results() == nullptr);
}

// C# GetDistribution_WhenNotEstimated_ReturnsNull / GetPointEstimateDistribution_WhenNotEstimated
void test_cr_getters_null_when_unestimated() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    CHECK_TRUE(analysis.get_distribution(0) == nullptr);
    CHECK_TRUE(analysis.get_point_estimate_distribution() == nullptr);
}

// C# Constructor_WithVariousComponentCounts_InitializesCorrectly (component count match)
void test_cr_component_counts() {
    for (int count : {2, 3}) {
        std::vector<UDT> types(static_cast<std::size_t>(count), UDT::Gumbel);
        CompetingRiskAnalysis analysis(make_competing_risks_model(types));
        CHECK_EQ(analysis.competing_risks_distribution().competing_risks()->component_count(),
                 count);
    }
}

// C# ProbabilityOrdinates_DefaultInitialization_HasDefaultValues / ProbabilityOrdinates_CanBeModified
void test_cr_probability_ordinates() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    CHECK_TRUE(analysis.probability_ordinates().count() > 0);
    analysis.probability_ordinates().clear();
    analysis.probability_ordinates().add(0.5);
    analysis.probability_ordinates().add(0.1);
    analysis.probability_ordinates().add(0.01);
    CHECK_EQ(analysis.probability_ordinates().count(), static_cast<std::size_t>(3));
}

// C# BayesianAnalysis_HasDefaultSettings
void test_cr_bayesian_defaults() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    CHECK_TRUE(analysis.bayesian_analysis().iterations() > 0);
}

// C# IUnivariateAnalysis_ProbabilityOrdinates_IsAccessible
void test_cr_interface_accessible() {
    CompetingRiskAnalysis analysis(make_competing_risks_model());
    IUnivariateAnalysis& iface = analysis;
    CHECK_TRUE(iface.probability_ordinates().count() > 0);
}

// =========================================================================================
// v2.0.1 regressions: PointProcess seasonal annualization, CompetingRisk MAP seeding,
// Mixture K-1 identified sampler & frequency curves, AIC/BIC data-likelihood routing + RMSE guard
// =========================================================================================

// Test-only MCMCSampler subclass exposing the protected seeded_population_ / seeded_chains_
// via sample() materialization (IdentitySampler returns states unchanged).
class InspectableSampler : public MCMCSampler {
   public:
    InspectableSampler(int param_count, int chains, int initial_iters, int seed)
        : MCMCSampler(make_priors(param_count), [](const std::vector<double>&) { return 0.0; }) {
        is_population_sampler_ = true;
        set_number_of_chains(chains);
        set_iterations(100);
        set_warmup_iterations(1);
        set_thinning_interval(1);
        set_prng_seed(seed);
        set_initial_iterations(initial_iters);
        output_length = 100;
    }

    const std::vector<ParameterSet>& seeded_population_view() const { return seeded_population_; }
    const std::vector<std::vector<ParameterSet>>& seeded_chains_view() const {
        return seeded_chains_;
    }

   protected:
    ParameterSet chain_iteration(int, ParameterSet state) override { return state; }

   private:
    static std::vector<std::shared_ptr<UnivariateDistributionBase>> make_priors(int n) {
        std::vector<std::shared_ptr<UnivariateDistributionBase>> p;
        for (int i = 0; i < n; ++i) p.push_back(std::make_shared<Uniform>(0.0, 1.0));
        return p;
    }
};

// Transcribed from PointProcessAnalysisTests.cs:
// Seasonal GetDistribution / GetPointEstimateDistribution apply seasonal exposure annualization.
void test_pp_seasonal_getters_annualize_parameters() {
    auto model = std::make_unique<PointProcessModel>();
    model->set_data_frame(gumbel_frame(20000.0, 3000.0, 30));
    model->set_is_seasonal(true);
    model->set_total_years(10.0);
    model->set_default_parameters();

    std::vector<double> values = {80.5, 260.5, 100.0, 20.0, -0.10, 120.0, 25.0, 0.05};
    std::vector<ParameterSet> output = {ParameterSet(values, 0.0)};
    MCMCResults results(ParameterSet(values, 0.0), std::move(output), 0.10);

    PointProcessAnalysis analysis(std::move(model));
    analysis.bayesian_analysis().set_custom_mcmc_results(std::move(results),
                                                         /*skip_information_criteria=*/true);

    auto* indexed = dynamic_cast<CompetingRisks*>(analysis.get_distribution(0));
    auto* point_estimate = dynamic_cast<CompetingRisks*>(
        analysis.get_point_estimate_distribution(PointEstimateType::PosteriorMode));
    CHECK_TRUE(indexed != nullptr);
    CHECK_TRUE(point_estimate != nullptr);

    double first_weight = (80.0 + 366.0 - 260.0) / 366.0;
    double second_weight = (260.0 - 80.0) / 366.0;
    std::vector<double> expected = {
        100.0 + 20.0 / -0.10 * (1.0 - std::pow(first_weight, 0.10)),
        20.0 * std::pow(first_weight, 0.10),
        -0.10,
        120.0 + 25.0 / 0.05 * (1.0 - std::pow(second_weight, -0.05)),
        25.0 * std::pow(second_weight, -0.05),
        0.05};
    std::vector<double> idx_params = indexed->get_parameters();
    std::vector<double> pe_params = point_estimate->get_parameters();
    CHECK_EQ(idx_params.size(), expected.size());
    CHECK_EQ(pe_params.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK_NEAR(idx_params[i], expected[i], 1e-12);
        CHECK_NEAR(pe_params[i], expected[i], 1e-12);
    }
}

// PointProcessAnalysis AIC/BIC use data_log_likelihood at MAP and RMSE returns NaN when n <= k.
void test_pp_aic_bic_data_likelihood_and_rmse_guard() {
    auto model = make_point_process_model();
    std::vector<double> map_vals;
    for (const auto& p : model->parameters()) map_vals.push_back(p.value());
    // Attach a sharp informative prior far from MAP to distinguish data_log_likelihood from log_likelihood.
    model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(0.0, 100.0));

    PointProcessAnalysis analysis(std::move(model));
    std::vector<ParameterSet> output(10, ParameterSet(map_vals, 0.0));
    analysis.bayesian_analysis().set_output_length(10);
    analysis.bayesian_analysis().set_custom_mcmc_results(
        MCMCResults(ParameterSet(map_vals, 0.0), std::move(output), 0.10),
        /*skip_information_criteria=*/true);
    analysis.create_frequency_analysis_results();

    std::vector<double> mp = map_vals;
    double data_ll = analysis.point_process().data_log_likelihood(mp);
    double full_ll = analysis.point_process().log_likelihood(mp);
    CHECK_TRUE(std::fabs(data_ll - full_ll) > 1.0);
    int k = analysis.point_process().number_of_parameters();
    int n = analysis.point_process().data_frame().total_record_length();
    CHECK_NEAR(analysis.analysis_results()->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
    CHECK_NEAR(analysis.analysis_results()->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);
    CHECK_TRUE(std::isfinite(analysis.analysis_results()->rmse));

    // Tiny frame (n = 3 <= k = 3) -> RMSE is NaN via GoodnessOfFitGuards::rmse_or_nan.
    auto tiny_model = std::make_unique<PointProcessModel>();
    tiny_model->set_data_frame(gumbel_frame(20000.0, 3000.0, 3));
    tiny_model->set_threshold(14000.0);
    std::vector<double> tiny_map;
    for (const auto& p : tiny_model->parameters()) tiny_map.push_back(p.value());
    PointProcessAnalysis tiny_analysis(std::move(tiny_model));
    std::vector<ParameterSet> tiny_out(5, ParameterSet(tiny_map, 0.0));
    tiny_analysis.bayesian_analysis().set_output_length(5);
    tiny_analysis.bayesian_analysis().set_custom_mcmc_results(
        MCMCResults(ParameterSet(tiny_map, 0.0), std::move(tiny_out), 0.10),
        /*skip_information_criteria=*/true);
    tiny_analysis.create_frequency_analysis_results();
    CHECK_TRUE(std::isnan(tiny_analysis.analysis_results()->rmse));
}

// Transcribed from CompetingRiskAnalysisTests.cs: Validate_WithFourComponents_ReturnsInvalid
void test_cr_validate_four_components_invalid() {
    std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
    comps.push_back(std::make_unique<Normal>(100.0, 10.0));
    comps.push_back(std::make_unique<Normal>(200.0, 20.0));
    comps.push_back(std::make_unique<Normal>(300.0, 30.0));
    comps.push_back(std::make_unique<Normal>(400.0, 40.0));
    CompetingRisks cr(std::move(comps));
    auto model = std::make_unique<CompetingRisksModel>(gumbel_frame(15000.0, 4000.0, 30), cr);
    CompetingRiskAnalysis analysis(std::move(model));

    auto validation = analysis.validate();
    CHECK_TRUE(!validation.is_valid);
    bool has_msg = false;
    for (const auto& m : validation.validation_messages) {
        if (m.find("at most 3") != std::string::npos) has_msg = true;
    }
    CHECK_TRUE(has_msg);
}

// Transcribed from CompetingRiskAnalysisTests.cs:
// PopulateSamplerFromPosteriorApproximation_UsesSeedAndInitializesChains
void test_cr_populate_sampler_from_posterior_approximation() {
    auto model = make_competing_risks_model();
    std::vector<double> map_params;
    for (const auto& p : model->parameters()) map_params.push_back(p.value());
    const std::size_t d = map_params.size();
    std::vector<std::vector<double>> cov(d, std::vector<double>(d, 0.0));
    for (std::size_t i = 0; i < d; ++i) {
        double sd = std::max(1e-3, std::fabs(map_params[i]) * 1e-4);
        cov[i][i] = sd * sd;
    }

    InspectableSampler s1(static_cast<int>(d), 4, 20, 12345);
    InspectableSampler s2(static_cast<int>(d), 4, 20, 12345);

    CompetingRiskAnalysis::populate_sampler_from_posterior_approximation(*model, s1, map_params, cov);
    CompetingRiskAnalysis::populate_sampler_from_posterior_approximation(*model, s2, map_params, cov);

    CHECK_TRUE(s1.initialize == MCMCSampler::InitializationType::UserDefined);
    CHECK_EQ(static_cast<int>(s1.seeded_population_view().size()), 20);
    CHECK_EQ(s1.seeded_population_view().size(), s2.seeded_population_view().size());
    for (std::size_t i = 0; i < s1.seeded_population_view().size(); ++i) {
        CHECK_TRUE(std::isfinite(s1.seeded_population_view()[i].fitness));
        CHECK_EQ(s1.seeded_population_view()[i].values.size(), d);
        for (std::size_t j = 0; j < d; ++j) {
            CHECK_EQ(s1.seeded_population_view()[i].values[j],
                     s2.seeded_population_view()[i].values[j]);
        }
    }

    // Chains are seeded with the top NumberOfChains draws sorted descending by fitness.
    std::vector<ParameterSet> sorted_pop = s1.seeded_population_view();
    std::stable_sort(sorted_pop.begin(), sorted_pop.end(),
                     [](const ParameterSet& a, const ParameterSet& b) {
                         return a.fitness > b.fitness;
                     });
    CHECK_EQ(static_cast<int>(s1.seeded_chains_view().size()), 4);
    for (int c = 0; c < 4; ++c) {
        CHECK_EQ(s1.seeded_chains_view()[static_cast<std::size_t>(c)].size(),
                 static_cast<std::size_t>(1));
        for (std::size_t j = 0; j < d; ++j) {
            CHECK_EQ(s1.seeded_chains_view()[static_cast<std::size_t>(c)][0].values[j],
                     sorted_pop[static_cast<std::size_t>(c)].values[j]);
        }
    }

    // Mismatched covariance throws without mutating the sampler.
    InspectableSampler s3(static_cast<int>(d), 4, 20, 12345);
    std::vector<std::vector<double>> bad_cov(d - 1, std::vector<double>(d - 1, 0.0));
    CHECK_THROWS(
        CompetingRiskAnalysis::populate_sampler_from_posterior_approximation(*model, s3, map_params,
                                                                           bad_cov));
    CHECK_TRUE(s3.seeded_population_view().empty());
    CHECK_TRUE(s3.seeded_chains_view().empty());
}

// CompetingRiskAnalysis AIC/BIC use data_log_likelihood and RMSE returns NaN when n <= k.
void test_cr_aic_bic_data_likelihood_and_rmse_guard() {
    auto model = make_competing_risks_model();
    std::vector<double> map_vals;
    for (const auto& p : model->parameters()) map_vals.push_back(p.value());
    model->parameters()[0].set_prior_distribution(std::make_unique<Normal>(0.0, 100.0));

    CompetingRiskAnalysis analysis(std::move(model));
    std::vector<ParameterSet> output(10, ParameterSet(map_vals, 0.0));
    analysis.bayesian_analysis().set_output_length(10);
    analysis.bayesian_analysis().set_custom_mcmc_results(
        MCMCResults(ParameterSet(map_vals, 0.0), std::move(output), 0.10),
        /*skip_information_criteria=*/true);
    analysis.create_frequency_analysis_results();

    std::vector<double> mp = map_vals;
    double data_ll = analysis.competing_risks_distribution().data_log_likelihood(mp);
    double full_ll = analysis.competing_risks_distribution().log_likelihood(mp);
    CHECK_TRUE(std::fabs(data_ll - full_ll) > 1.0);
    int k = analysis.competing_risks_distribution().number_of_parameters();
    int n = analysis.competing_risks_distribution().data_frame().total_record_length();
    CHECK_NEAR(analysis.analysis_results()->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
    CHECK_NEAR(analysis.analysis_results()->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);

    // Tiny frame (n = 4 == k = 4 for two Gumbels) -> RMSE is NaN.
    auto tiny_model = std::make_unique<CompetingRisksModel>(
        gumbel_frame(15000.0, 4000.0, 4), std::vector<UDT>{UDT::Gumbel, UDT::Gumbel});
    std::vector<double> tiny_map;
    for (const auto& p : tiny_model->parameters()) tiny_map.push_back(p.value());
    CompetingRiskAnalysis tiny_analysis(std::move(tiny_model));
    std::vector<ParameterSet> tiny_out(5, ParameterSet(tiny_map, 0.0));
    tiny_analysis.bayesian_analysis().set_output_length(5);
    tiny_analysis.bayesian_analysis().set_custom_mcmc_results(
        MCMCResults(ParameterSet(tiny_map, 0.0), std::move(tiny_out), 0.10),
        /*skip_information_criteria=*/true);
    tiny_analysis.create_frequency_analysis_results();
    CHECK_TRUE(std::isnan(tiny_analysis.analysis_results()->rmse));
}

// Transcribed from MixtureAnalysisTests.cs: SetUpSampler_UsesIdentifiedKMinusOneCoordinates
void test_mixture_set_up_sampler_identified_k_minus_one() {
    auto model = make_mixture_model();
    MixtureModel* raw = model.get();
    MixtureAnalysis analysis(std::move(model));

    analysis.bayesian_analysis().set_up_sampler();
    CHECK_EQ(raw->number_of_parameters(), 6);
    CHECK_TRUE(analysis.bayesian_analysis().sampler() != nullptr);
    CHECK_EQ(analysis.bayesian_analysis().sampler()->number_of_parameters(), 5);
}

// Transcribed from MixtureAnalysisTests.cs:
// Legacy full-K AND identified K-1 vectors both build valid Mixture distributions, use actual
// output.size(), compute AIC/BIC with data_log_likelihood and k = K > 1 ? num_params - 1 : num_params,
// and return NaN RMSE when n <= number_of_parameters.
void test_mixture_k_minus_one_and_legacy_full_k_results_and_ic() {
    // 1. Legacy full-K (6 values) with output.size() = 6 != default output_length (10000).
    {
        auto model = make_mixture_model();
        std::vector<double> full_vals;
        for (const auto& p : model->parameters()) full_vals.push_back(p.value());
        std::vector<ParameterSet> out;
        for (int i = 0; i < 6; ++i) {
            std::vector<double> v = full_vals;
            out.emplace_back(v, model->log_likelihood(v));
        }
        MixtureAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(out[0], out, 0.10), /*skip_information_criteria=*/true);

        auto* dist = dynamic_cast<Mixture*>(analysis.get_distribution(0));
        CHECK_TRUE(dist != nullptr);
        double wsum = 0.0;
        for (double w : dist->weights()) wsum += w;
        CHECK_NEAR(wsum, 1.0, 1e-12);

        analysis.create_frequency_analysis_results();
        CHECK_TRUE(analysis.analysis_results() != nullptr);
        CHECK_EQ(analysis.analysis_results()->mode_curve.size(),
                 analysis.probability_ordinates().count());
        for (double v : analysis.analysis_results()->mode_curve) CHECK_TRUE(std::isfinite(v));
    }

    // 2. Identified K-1 (5 values) with informative prior -> AIC/BIC use k = 5 and data_log_likelihood.
    {
        auto model = make_mixture_model();
        std::vector<double> full_vals;
        for (const auto& p : model->parameters()) full_vals.push_back(p.value());
        std::vector<double> sampled_vals;
        for (std::size_t i = 0; i < full_vals.size(); ++i) {
            if (i != 1) sampled_vals.push_back(full_vals[i]);  // drop index K - 1 = 1
        }
        // Strongly informative prior on component-1 location (index 2 in full_vals) far from MAP.
        model->parameters()[2].set_prior_distribution(std::make_unique<Normal>(0.0, 100.0));

        std::vector<ParameterSet> out;
        for (int i = 0; i < 8; ++i) {
            std::vector<double> sv = sampled_vals;
            sv[0] = std::clamp(sampled_vals[0] + 0.005 * (i - 4), 0.1, 0.9);
            out.emplace_back(sv, model->sampling_log_likelihood(sv));
        }
        MixtureAnalysis analysis(std::move(model));
        analysis.bayesian_analysis().set_custom_mcmc_results(
            MCMCResults(ParameterSet(sampled_vals,
                                     analysis.mixture_distribution().sampling_log_likelihood(
                                         sampled_vals)),
                        out, 0.10),
            /*skip_information_criteria=*/true);

        auto* pe = dynamic_cast<Mixture*>(
            analysis.get_point_estimate_distribution(PointEstimateType::PosteriorMode));
        CHECK_TRUE(pe != nullptr);
        CHECK_NEAR(pe->weights()[0] + pe->weights()[1], 1.0, 1e-12);

        analysis.create_frequency_analysis_results();
        std::vector<double> phys_map =
            analysis.mixture_distribution().get_physical_parameters(sampled_vals);
        double data_ll = analysis.mixture_distribution().data_log_likelihood(phys_map);
        double full_ll = analysis.mixture_distribution().log_likelihood(phys_map);
        CHECK_TRUE(std::fabs(data_ll - full_ll) > 1.0);
        int k = analysis.mixture_distribution().number_of_parameters() - 1;  // 5, not 6
        int n = analysis.mixture_distribution().data_frame().total_record_length();
        CHECK_EQ(k, 5);
        CHECK_NEAR(analysis.analysis_results()->aic, GoodnessOfFit::aic(k, data_ll), 1e-10);
        CHECK_NEAR(analysis.analysis_results()->bic, GoodnessOfFit::bic(n, k, data_ll), 1e-10);
    }
}

}  // namespace

int main() {
    // Mixture
    test_mixture_constructor_initializes();
    test_mixture_null_model_throws();
    test_mixture_bayesian_has_correct_model();
    test_mixture_validate_valid();
    test_mixture_validate_gev_valid();
    test_mixture_clear_results();
    test_mixture_getters_null_when_unestimated();
    test_mixture_component_types();
    test_mixture_component_counts();
    test_mixture_probability_ordinates();
    test_mixture_bayesian_defaults();
    test_mixture_interface_accessible();
    test_mixture_set_up_sampler_identified_k_minus_one();
    test_mixture_k_minus_one_and_legacy_full_k_results_and_ic();

    // PointProcess
    test_pp_constructor_initializes();
    test_pp_null_model_throws();
    test_pp_bayesian_has_correct_model();
    test_pp_validate_valid();
    test_pp_clear_results();
    test_pp_getters_null_when_unestimated();
    test_pp_threshold_and_years_settable();
    test_pp_probability_ordinates_default();
    test_pp_bayesian_defaults();
    test_pp_interface_accessible();
    test_pp_seasonal_getters_annualize_parameters();
    test_pp_aic_bic_data_likelihood_and_rmse_guard();

    // CompetingRisk
    test_cr_constructor_initializes();
    test_cr_null_model_throws();
    test_cr_bayesian_has_correct_model();
    test_cr_validate_valid();
    test_cr_validate_gev_valid();
    test_cr_clear_results();
    test_cr_getters_null_when_unestimated();
    test_cr_component_counts();
    test_cr_probability_ordinates();
    test_cr_bayesian_defaults();
    test_cr_interface_accessible();
    test_cr_validate_four_components_invalid();
    test_cr_populate_sampler_from_posterior_approximation();
    test_cr_aic_bic_data_likelihood_and_rmse_guard();

    return chtest::summary("univariate_family_analyses");
}
