// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/Univariate/CompetingRiskAnalysis.cs @ 0d478ef
//
// Bayesian MCMC frequency-curve analysis over a CompetingRisksModel (multiple independent or
// dependent parent distributions whose observed extreme is the result of competing processes).
// Initializes the DEMCzs sampler from an inflated local approximation at a Differential Evolution
// MAP estimate, then preserves the configured sampler settings while assembling the Bayesian
// frequency curve + credible intervals into an UncertaintyAnalysisResults + point-estimate
// goodness-of-fit. The model is stationary (IsNonstationary => false), so there is NO chronology /
// nonstationary path here.
//
// The DROPPED surface mirrors the UnivariateAnalysis precedent (GUI/threading/serialization,
// no numerical content):
//   * both XML constructors (C# 54-106) + `ToXElement` (591) -- XElement (de)serialization.
//   * the `*_PropertyChanged` handlers (C# 221/239/264) -- INotifyPropertyChanged /
//     INotifyCollectionChanged binding cascades; the reprocess decisions they encode are
//     exercised HERE by calling the public reprocess methods directly.
//   * `CancellationTokenSource` + `CancelAnalysis` (396), `SafeProgressReporter`/`IProgress`,
//     the `_reprocessGate` semaphore, and the `AnalysisStarting`/`AnalysisCompleted` events.
//     `RaisePropertyChange` calls throughout.
//
// The C# `async Task RunAsync` ports to a synchronous `run()`; the `...Async` helpers port to
// synchronous methods (every `Parallel.For` becomes a serial loop -- independent writes).
//
// DEVIATIONS (documented; same as UnivariateAnalysis):
//   1. EXCEEDANCE <-> NON-EXCEEDANCE FLIP (C# 532/468).
//   2. OWNERSHIP. The analysis OWNS the model via `std::unique_ptr` (the ctor null-guard maps to
//      the C# ArgumentNullException); `BayesianAnalysis` holds a `ModelBase&` into it, so the
//      analysis is non-copyable / non-movable.
//   3. RESULT NULLABILITY. C# `UncertaintyAnalysisResults?` -> `std::optional`.
//   4. `get_distribution` / `get_point_estimate_distribution` return a NON-owning raw pointer;
//      the cloned distributions are OWNED by the analysis in `distribution_cache_`.
//   5. RUN ERROR REPORTING. With events dropped, `run()` lets exceptions propagate.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/analyses/support/analysis_base.hpp"
#include "corehydro/analyses/support/goodness_of_fit_guards.hpp"
#include "corehydro/analyses/support/i_univariate_analysis.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/estimation/maximum_a_posteriori.hpp"
#include "corehydro/models/univariate_distribution/competing_risks_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/probability_ordinates.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/uncertainty_analysis_results.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/differential_evolution.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::analyses {

class CompetingRiskAnalysis : public AnalysisBase, public IUnivariateAnalysis {
   public:
    using CompetingRisksModel = corehydro::models::CompetingRisksModel;
    using UnivariateDistributionBase = corehydro::numerics::distributions::UnivariateDistributionBase;
    using UncertaintyAnalysisResults = corehydro::numerics::distributions::UncertaintyAnalysisResults;
    using ProbabilityOrdinates = corehydro::numerics::data::ProbabilityOrdinates;
    using GoodnessOfFit = corehydro::numerics::data::GoodnessOfFit;
    using PointEstimateType = corehydro::estimation::PointEstimateType;

    // C# ctor `CompetingRiskAnalysis(CompetingRisksModel)` (C# 54). The C# `?? throw
    // ArgumentNullException` maps to the null-guard here (deviation 2).
    explicit CompetingRiskAnalysis(std::unique_ptr<CompetingRisksModel> competing_risks_distribution)
        : competing_risks_distribution_(require_non_null(std::move(competing_risks_distribution))),
          bayesian_analysis_(*competing_risks_distribution_),
          probability_ordinates_() {}

    ~CompetingRiskAnalysis() override = default;

    // Non-copyable / non-movable (deviation 2).
    CompetingRiskAnalysis(const CompetingRiskAnalysis&) = delete;
    CompetingRiskAnalysis& operator=(const CompetingRiskAnalysis&) = delete;
    CompetingRiskAnalysis(CompetingRiskAnalysis&&) = delete;
    CompetingRiskAnalysis& operator=(CompetingRiskAnalysis&&) = delete;

    // --- Members (C# properties) -----------------------------------------------------------

    // C# `CompetingRisksDistribution` (C# 127): the model being estimated.
    CompetingRisksModel& competing_risks_distribution() { return *competing_risks_distribution_; }
    const CompetingRisksModel& competing_risks_distribution() const {
        return *competing_risks_distribution_;
    }

    // C# `BayesianAnalysis` (C# 176). IBayesianAnalysis override.
    corehydro::estimation::BayesianAnalysis& bayesian_analysis() override { return bayesian_analysis_; }
    const corehydro::estimation::BayesianAnalysis& bayesian_analysis() const {
        return bayesian_analysis_;
    }

    // C# `ProbabilityOrdinates` (C# 152). IProbabilityOrdinates override.
    ProbabilityOrdinates& probability_ordinates() override { return probability_ordinates_; }
    const ProbabilityOrdinates& probability_ordinates() const { return probability_ordinates_; }

    // C# `AnalysisResults` (C# 207): the frequency-analysis results (null until estimated).
    // IBayesianAnalysis override (const pointer <=> nullable).
    const UncertaintyAnalysisResults* analysis_results() const override {
        return analysis_results_ ? &*analysis_results_ : nullptr;
    }

    // --- Lifecycle -------------------------------------------------------------------------

    // C# `ClearResults` (C# 293).
    void clear_results() {
        bayesian_analysis_.clear_results();
        analysis_results_.reset();
        distribution_cache_.clear();
        set_is_estimated(false);
    }

    // C# `ClearFrequencyAnalysisResults` (C# 306).
    void clear_frequency_analysis_results() { analysis_results_.reset(); }

    // C# `RunAsync` (C# 355), synchronous. Validate guard -> prepare input data
    // (ProcessThresholdSeries + ProcessQuantilePriors) -> set up + MAP-seed the sampler ->
    // BayesianAnalysis.estimate(set_up=false) -> IF estimated: create frequency results ->
    // IsEstimated mirrors the inner fit.
    void run() override {
        if (!validate().is_valid) {
            throw std::runtime_error(
                "Analysis is not valid. Please check the configuration before running the "
                "analysis.");
        }

        clear_results();

        // Prepare input data (C# 381-382).
        competing_risks_distribution_->data_frame().process_threshold_series();
        competing_risks_distribution_->process_quantile_priors();

        // Set up the default DEMCzs sampler, then replace only its initialization
        // population with an overdispersed local approximation at the posterior mode.
        bayesian_analysis_.set_up_sampler();
        auto* sampler = bayesian_analysis_.sampler();
        if (sampler != nullptr) {
            configure_map_initialization(*sampler);
        }

        // Run the Bayesian analysis without rebuilding the seeded sampler (C# `RunAsync(..., false)`).
        bayesian_analysis_.estimate(/*set_up=*/false);

        // Post-process.
        if (bayesian_analysis_.is_estimated()) {
            create_frequency_analysis_results();
        }

        // Mirror the inner fit's success state (C# 403).
        set_is_estimated(bayesian_analysis_.is_estimated());
    }

    // C# `internal static PopulateSamplerFromPosteriorApproximation` (C# 520-600): populates an
    // MCMC sampler from an inflated (1.5x) multivariate Normal approximation at the MAP mode,
    // retrying infeasible draws up to 20 times per population point and seeding the Markov chains
    // with the highest-fitness draws. Public here for direct deterministic testing (matching C#
    // `internal` + InternalsVisibleTo).
    static void populate_sampler_from_posterior_approximation(
        const CompetingRisksModel& model,
        corehydro::numerics::sampling::mcmc::MCMCSampler& sampler,
        const std::vector<double>& map_parameters,
        const std::vector<std::vector<double>>& map_covariance) {
        using MCMCSampler = corehydro::numerics::sampling::mcmc::MCMCSampler;
        using ParameterSet = corehydro::numerics::math::optimization::ParameterSet;
        using MultivariateNormal = corehydro::numerics::distributions::MultivariateNormal;
        using MersenneTwister = corehydro::numerics::sampling::MersenneTwister;

        const int parameter_count = static_cast<int>(map_parameters.size());
        bool cov_shape_ok = static_cast<int>(map_covariance.size()) == parameter_count;
        if (cov_shape_ok) {
            for (const auto& row : map_covariance) {
                if (static_cast<int>(row.size()) != parameter_count) {
                    cov_shape_ok = false;
                    break;
                }
            }
        }
        if (parameter_count != model.number_of_parameters() || !cov_shape_ok) {
            throw std::invalid_argument(
                "The MAP parameter and covariance dimensions must match the competing-risk "
                "model.");
        }

        sampler.clear_seed();
        sampler.reset();
        sampler.initialize = MCMCSampler::InitializationType::UserDefined;

        std::vector<std::vector<double>> inflated_covariance(
            static_cast<std::size_t>(parameter_count),
            std::vector<double>(static_cast<std::size_t>(parameter_count)));
        for (int row = 0; row < parameter_count; ++row) {
            for (int col = 0; col < parameter_count; ++col) {
                inflated_covariance[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] =
                    map_covariance[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] *
                    kMapCovarianceInflationFactor;
            }
        }

        MultivariateNormal proposal(map_parameters, inflated_covariance);
        MersenneTwister prng(static_cast<std::uint32_t>(sampler.prng_seed()));
        std::vector<ParameterSet> seeded_population;
        std::vector<ParameterSet> population;
        seeded_population.reserve(static_cast<std::size_t>(sampler.initial_iterations()));
        population.reserve(static_cast<std::size_t>(sampler.initial_iterations()));

        for (int population_index = 0; population_index < sampler.initial_iterations();
             ++population_index) {
            std::vector<double> proposal_parameters;
            double log_likelihood = -std::numeric_limits<double>::infinity();
            bool is_feasible = false;

            for (int attempt = 0; attempt <= kMaximumInitializationReplacementDraws; ++attempt) {
                try {
                    proposal_parameters = proposal.inverse_cdf(
                        corehydro::numerics::utilities::next_doubles(prng, 1, parameter_count)[0]);
                    log_likelihood = model.log_likelihood(proposal_parameters);
                    is_feasible = corehydro::numerics::is_finite(log_likelihood);
                } catch (...) {
                    is_feasible = false;
                }

                if (is_feasible) break;
            }

            if (!is_feasible) {
                throw std::runtime_error(
                    "Unable to generate a feasible competing-risk MAP initialization.");
            }

            ParameterSet parameter_set(proposal_parameters, log_likelihood);
            seeded_population.push_back(parameter_set.clone());
            population.push_back(std::move(parameter_set));
        }

        if (static_cast<int>(population.size()) < sampler.number_of_chains()) {
            throw std::out_of_range(
                "Initial population cannot be smaller than the number of Markov chains.");
        }

        sampler.seed_population(std::move(seeded_population));

        std::stable_sort(
            population.begin(), population.end(),
            [](const ParameterSet& left, const ParameterSet& right) {
                return left.fitness > right.fitness;
            });
        for (int chain_index = 0; chain_index < sampler.number_of_chains(); ++chain_index) {
            sampler.seed_chain(chain_index,
                               population[static_cast<std::size_t>(chain_index)].clone());
        }
    }

    // C# `GetDistribution(int)` (C# 403): clones the competing-risks distribution and applies the
    // posterior output sample. Null when unestimated. The clone is owned by the analysis
    // (deviation 4).
    UnivariateDistributionBase* get_distribution(int index) override {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return nullptr;

        std::unique_ptr<UnivariateDistributionBase> result =
            competing_risks_distribution_->competing_risks()->clone();
        result->set_parameters(
            bayesian_analysis_.results()->output[static_cast<std::size_t>(index)].values);
        UnivariateDistributionBase* raw = result.get();
        distribution_cache_.push_back(std::move(result));
        return raw;
    }

    // C# `GetPointEstimateDistribution()` (C# 417).
    UnivariateDistributionBase* get_point_estimate_distribution() override {
        return get_point_estimate_distribution(bayesian_analysis_.point_estimator());
    }

    // C# `GetPointEstimateDistribution(PointEstimateType)` (C# 421).
    UnivariateDistributionBase* get_point_estimate_distribution(
        PointEstimateType point_estimator) override {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return nullptr;

        const std::vector<double>& parms =
            point_estimator == PointEstimateType::PosteriorMean
                ? bayesian_analysis_.results()->posterior_mean.values
                : bayesian_analysis_.results()->map.values;

        std::unique_ptr<UnivariateDistributionBase> result =
            competing_risks_distribution_->competing_risks()->clone();
        result->set_parameters(parms);
        UnivariateDistributionBase* raw = result.get();
        distribution_cache_.push_back(std::move(result));
        return raw;
    }

    // --- Reprocess helpers (public, as in C#) ----------------------------------------------

    // C# `CreateFrequencyAnalysisResultsAsync` (C# 506), synchronous.
    void create_frequency_analysis_results() {
        analysis_results_.reset();
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return;

        const auto& results = *bayesian_analysis_.results();
        // Set model parameters to the MAP (C# 517).
        competing_risks_distribution_->set_parameter_values(results.map.values);

        // Build B sampled distributions, one per posterior output sample (C# 520-527).
        int b = bayesian_analysis_.output_length();
        std::vector<std::unique_ptr<UnivariateDistributionBase>> owned;
        owned.reserve(static_cast<std::size_t>(b));
        for (int idx = 0; idx < b; ++idx) {
            std::unique_ptr<UnivariateDistributionBase> d =
                competing_risks_distribution_->competing_risks()->clone();
            d->set_parameters(results.output[static_cast<std::size_t>(idx)].values);
            owned.push_back(std::move(d));
        }

        std::vector<const UnivariateDistributionBase*> sampled;
        sampled.reserve(owned.size());
        for (const auto& u : owned) sampled.push_back(u.get());

        // Exceedance -> non-exceedance FLIP (deviation 1; C# 532 `p => 1.0 - p`).
        std::vector<double> probabilities;
        probabilities.reserve(probability_ordinates_.count());
        for (double p : probability_ordinates_) probabilities.push_back(1.0 - p);

        double alpha = 1.0 - bayesian_analysis_.credible_interval_width();
        analysis_results_.emplace(*competing_risks_distribution_->competing_risks(), sampled,
                                  probabilities, alpha);

        update_point_estimate_results();
    }

    // C# `UpdatePointEstimateResultsAsync` (C# 445), synchronous.
    void update_point_estimate_results() {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results() ||
            !analysis_results_) {
            return;
        }

        const auto& results = *bayesian_analysis_.results();
        CompetingRisksModel& model = *competing_risks_distribution_;

        // Set the point estimator (C# 456-463).
        if (bayesian_analysis_.point_estimator() == PointEstimateType::PosteriorMean) {
            model.set_parameter_values(results.posterior_mean.values);
        } else {
            model.set_parameter_values(results.map.values);
        }

        // Mode curve on the non-exceedance grid (C# 466-468; deviation 1).
        analysis_results_->mode_curve.assign(probability_ordinates_.count(), 0.0);
        for (std::size_t i = 0; i < probability_ordinates_.count(); ++i) {
            analysis_results_->mode_curve[i] =
                model.competing_risks()->inverse_cdf(1.0 - probability_ordinates_[i]);
        }

        // AIC/BIC use the data likelihood at MAP and are comparable with MLE
        // criteria only when all active priors are flat.
        std::vector<double> map_values = results.map.values;
        double log_l = model.data_log_likelihood(map_values);
        int k = model.number_of_parameters();
        int n = model.data_frame().total_record_length();
        double aic = GoodnessOfFit::aic(k, log_l);
        double bic = GoodnessOfFit::bic(n, k, log_l);
        double dic = bayesian_analysis_.dic();

        // RMSE over Exact + Uncertain + Interval data. Undefined (NaN) when residual
        // degrees of freedom are not positive.
        const corehydro::models::DataFrame& df = model.data_frame();
        std::vector<double> values = df.exact_series().values_to_list();
        {
            std::vector<double> u = df.uncertain_series().values_to_list();
            values.insert(values.end(), u.begin(), u.end());
            std::vector<double> iv = df.interval_series().values_to_list();
            values.insert(values.end(), iv.begin(), iv.end());
        }
        std::vector<double> probs;
        probs.reserve(values.size());
        for (std::size_t i = 0; i < df.exact_series().count(); ++i)
            probs.push_back(df.exact_series()[i].plotting_position_complement());
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i)
            probs.push_back(df.uncertain_series()[i].plotting_position_complement());
        for (std::size_t i = 0; i < df.interval_series().count(); ++i)
            probs.push_back(df.interval_series()[i].plotting_position_complement());
        double rmse = GoodnessOfFitGuards::rmse_or_nan(values, probs, *model.competing_risks());

        analysis_results_->aic = aic;
        analysis_results_->bic = bic;
        analysis_results_->dic = dic;
        analysis_results_->rmse = rmse;
    }

    // C# `Validate` (C# 541).
    corehydro::models::ValidationResult validate() const override {
        corehydro::models::ValidationResult result;

        corehydro::models::ValidationResult dist_valid = competing_risks_distribution_->validate();
        if (!dist_valid.is_valid) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              dist_valid.validation_messages.begin(),
                                              dist_valid.validation_messages.end());
        }

        auto prob_valid = probability_ordinates_.validate();
        if (!prob_valid.is_valid) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              prob_valid.messages.begin(), prob_valid.messages.end());
        }

        auto bayes_valid = bayesian_analysis_.validate();
        if (!bayes_valid.first) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              bayes_valid.second.begin(), bayes_valid.second.end());
        }

        return result;
    }

   private:
    static constexpr double kMapCovarianceInflationFactor = 1.5;
    static constexpr int kMaximumInitializationReplacementDraws = 20;

    // C# `ConfigureMapInitializationAsync` (C# 448-501), synchronous. Runs DifferentialEvolution
    // MAP with the sampler's PRNG seed, obtains an initialization covariance matrix, and populates
    // the sampler via `populate_sampler_from_posterior_approximation`. Any failure falls back
    // cleanly to randomized initialization.
    void configure_map_initialization(corehydro::numerics::sampling::mcmc::MCMCSampler& sampler) {
        using MCMCSampler = corehydro::numerics::sampling::mcmc::MCMCSampler;
        using DifferentialEvolution =
            corehydro::numerics::math::optimization::DifferentialEvolution;
        using Matrix = corehydro::numerics::math::linalg::Matrix;

        sampler.initialize = MCMCSampler::InitializationType::UserDefined;

        try {
            corehydro::estimation::MaximumAPosteriori map(*competing_risks_distribution_);
            if (auto* de = dynamic_cast<DifferentialEvolution*>(&map.optimizer())) {
                de->prng_seed = sampler.prng_seed();
            }

            if (!map.estimate()) {
                throw std::runtime_error("Competing-risk MAP initialization failed.");
            }

            Matrix covariance(competing_risks_distribution_->number_of_parameters(),
                              competing_risks_distribution_->number_of_parameters());
            std::string covariance_diagnostic;
            if (!map.try_get_initialization_covariance_matrix(covariance, covariance_diagnostic)) {
                throw std::runtime_error(
                    covariance_diagnostic.empty()
                        ? "The competing-risk MAP covariance is unavailable."
                        : covariance_diagnostic);
            }

            populate_sampler_from_posterior_approximation(
                *competing_risks_distribution_, sampler, map.best_parameter_set().values,
                covariance.to_array());
        } catch (...) {
            sampler.clear_seed();
            sampler.reset();
            sampler.initialize = MCMCSampler::InitializationType::Randomize;
        }
    }

    // Null-guard helper for the ctor init list (C# `?? throw new ArgumentNullException`).
    static std::unique_ptr<CompetingRisksModel> require_non_null(
        std::unique_ptr<CompetingRisksModel> model) {
        if (model == nullptr) {
            throw std::invalid_argument("competingRisksDistribution");  // C# ArgumentNullException
        }
        return model;
    }

    // Owned model (deviation 2). Declared BEFORE bayesian_analysis_ so it is constructed first.
    std::unique_ptr<CompetingRisksModel> competing_risks_distribution_;
    corehydro::estimation::BayesianAnalysis bayesian_analysis_;
    ProbabilityOrdinates probability_ordinates_;

    // Result object (C# nullable -> optional; deviation 3).
    std::optional<UncertaintyAnalysisResults> analysis_results_;

    // Owns the distributions handed out by get_distribution / get_point_estimate_distribution
    // (deviation 4).
    std::vector<std::unique_ptr<UnivariateDistributionBase>> distribution_cache_;
};

}  // namespace corehydro::analyses
