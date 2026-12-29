// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/Univariate/MixtureAnalysis.cs @ 0d478ef
//
// Bayesian MCMC frequency-curve analysis over a MixtureModel (a finite mixture of 1-3 component
// distributions, optionally zero-inflated). Uses Expectation-Maximization to identify a reliable
// mixture basin and initializes the sampler from an inflated (1.5x) joint MVN approximation in
// the identified K-1 weight coordinates before assembling the Bayesian frequency curve + credible
// intervals into an UncertaintyAnalysisResults + point-estimate goodness-of-fit. The mixture
// model is stationary (IsNonstationary => false), so there is NO chronology / nonstationary path.
//
// The DROPPED surface mirrors the UnivariateAnalysis precedent (GUI/threading/serialization,
// no numerical content):
//   * both XML constructors (C# 75-116) + `ToXElement` (727) -- XElement (de)serialization.
//   * the `*_PropertyChanged` handlers (C# 232/250/276) -- INotifyPropertyChanged /
//     INotifyCollectionChanged binding cascades.
//   * `CancellationTokenSource` + `CancelAnalysis` (530), `SafeProgressReporter`/`IProgress`,
//     the `_reprocessGate` semaphore, and the `AnalysisStarting`/`AnalysisCompleted` events.
//     `RaisePropertyChange` calls throughout.
//
// The C# `async Task RunAsync` ports to a synchronous `run()`; the `...Async` helpers port to
// synchronous methods (every `Parallel.For` becomes a serial loop -- independent writes).
//
// DEVIATIONS (documented):
//   1. EXCEEDANCE <-> NON-EXCEEDANCE FLIP (C# 668/602).
//   2. OWNERSHIP. The analysis OWNS the model via `std::unique_ptr` (ctor null-guard <=> C#
//      ArgumentNullException); `BayesianAnalysis` holds a `ModelBase&` into it, so the analysis
//      is non-copyable / non-movable.
//   3. RESULT NULLABILITY. C# `UncertaintyAnalysisResults?` -> `std::optional`.
//   4. `get_distribution` / `get_point_estimate_distribution` return a NON-owning raw pointer;
//      cloned distributions are OWNED by the analysis in `distribution_cache_`.
//   5. RUN ERROR REPORTING. With events dropped, `run()` lets exceptions propagate.
//
//   6. IDENTIFIED K-1 EM-SEEDED INITIALIZATION (v2.0.1 @ 0d478ef). `run()` calls
//      `BayesianAnalysis.set_up_sampler()` (which samples K-1 identified weight coordinates when
//      K > 1), then `configure_em_seeded_initialization()` runs `ExpectationMaximization(...)`,
//      drops index K-1 via `get_identified_em_approximation()`, and calls
//      `populate_sampler_from_em_approximation()` (deterministic center on (0,0), 1.5x inflated
//      joint MVN draws, `sampling_log_likelihood` feasibility check with up to 20 retries, seeded
//      via `seed_population` / `seed_chain`). Any failure restores `Randomize` atomically via
//      `reset_sampler_to_randomized_initialization()`. Distribution reconstruction delegates to
//      `MixtureModel::create_distribution(...)` and point-estimate updates expand via
//      `MixtureModel::get_physical_parameters(...)`.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "corehydro/analyses/support/analysis_base.hpp"
#include "corehydro/analyses/support/goodness_of_fit_guards.hpp"
#include "corehydro/analyses/support/i_univariate_analysis.hpp"
#include "corehydro/estimation/bayesian_analysis.hpp"
#include "corehydro/models/univariate_distribution/mixture_model.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/probability_ordinates.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/uncertainty_analysis_results.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::analyses {

class MixtureAnalysis : public AnalysisBase, public IUnivariateAnalysis {
   public:
    using MixtureModel = corehydro::models::MixtureModel;
    using UnivariateDistributionBase = corehydro::numerics::distributions::UnivariateDistributionBase;
    using UncertaintyAnalysisResults = corehydro::numerics::distributions::UncertaintyAnalysisResults;
    using ProbabilityOrdinates = corehydro::numerics::data::ProbabilityOrdinates;
    using GoodnessOfFit = corehydro::numerics::data::GoodnessOfFit;
    using PointEstimateType = corehydro::estimation::PointEstimateType;

    // C# ctor `MixtureAnalysis(MixtureModel)` (C# 55). The C# `?? throw ArgumentNullException`
    // maps to the null-guard here (deviation 2).
    explicit MixtureAnalysis(std::unique_ptr<MixtureModel> mixture_distribution)
        : mixture_distribution_(require_non_null(std::move(mixture_distribution))),
          bayesian_analysis_(*mixture_distribution_),
          probability_ordinates_() {}

    ~MixtureAnalysis() override = default;

    // Non-copyable / non-movable (deviation 2).
    MixtureAnalysis(const MixtureAnalysis&) = delete;
    MixtureAnalysis& operator=(const MixtureAnalysis&) = delete;
    MixtureAnalysis(MixtureAnalysis&&) = delete;
    MixtureAnalysis& operator=(MixtureAnalysis&&) = delete;

    // --- Members (C# properties) -----------------------------------------------------------

    // C# `MixtureDistribution` (C# 137): the model being estimated.
    MixtureModel& mixture_distribution() { return *mixture_distribution_; }
    const MixtureModel& mixture_distribution() const { return *mixture_distribution_; }

    // C# `BayesianAnalysis` (C# 187). IBayesianAnalysis override.
    corehydro::estimation::BayesianAnalysis& bayesian_analysis() override { return bayesian_analysis_; }
    const corehydro::estimation::BayesianAnalysis& bayesian_analysis() const {
        return bayesian_analysis_;
    }

    // C# `ProbabilityOrdinates` (C# 162). IProbabilityOrdinates override.
    ProbabilityOrdinates& probability_ordinates() override { return probability_ordinates_; }
    const ProbabilityOrdinates& probability_ordinates() const { return probability_ordinates_; }

    // C# `AnalysisResults` (C# 218): the frequency-analysis results (null until estimated).
    // IBayesianAnalysis override (const pointer <=> nullable).
    const UncertaintyAnalysisResults* analysis_results() const override {
        return analysis_results_ ? &*analysis_results_ : nullptr;
    }

    // --- Lifecycle -------------------------------------------------------------------------

    // C# `ClearResults` (C# 305).
    void clear_results() {
        bayesian_analysis_.clear_results();
        analysis_results_.reset();
        distribution_cache_.clear();
        set_is_estimated(false);
    }

    // C# `ClearFrequencyAnalysisResults` (C# 318).
    void clear_frequency_analysis_results() { analysis_results_.reset(); }

    // C# `RunAsync` (C# 325), synchronous. Validate guard -> prepare input data
    // (ProcessThresholdSeries + ProcessQuantilePriors) -> set up + EM-seed the sampler ->
    // BayesianAnalysis.estimate(set_up=false) -> IF estimated: create frequency results ->
    // IsEstimated mirrors the inner fit. The EM-seed of the sampler (C# 366-486) is wired via
    // the X2 additive seeding hooks (see the file header, deviation 6).
    void run() override {
        if (!validate().is_valid) {
            throw std::runtime_error(
                "Analysis is not valid. Please check the configuration before running the "
                "analysis.");
        }

        clear_results();

        // Prepare input data (C# 363-364).
        mixture_distribution_->data_frame().process_threshold_series();
        mixture_distribution_->process_quantile_priors();

        // Set up the default DEMCzs sampler, then replace only its initialization
        // population with an overdispersed identified EM approximation.
        bayesian_analysis_.set_up_sampler();
        auto* sampler = bayesian_analysis_.sampler();
        if (sampler != nullptr) {
            configure_em_seeded_initialization(*sampler);
        }

        // Run the Bayesian analysis WITHOUT rebuilding the seeded sampler (C# `RunAsync(..., false)`).
        bayesian_analysis_.estimate(/*set_up=*/false);

        // Post-process.
        if (bayesian_analysis_.is_estimated()) {
            create_frequency_analysis_results();
        }

        // Mirror the inner fit's success state (C# 440).
        set_is_estimated(bayesian_analysis_.is_estimated());
    }

    // C# `internal static ResetSamplerToRandomizedInitialization` (C# 588-593): clears any failed
    // custom population/seed and restores randomized initialization atomically.
    static void reset_sampler_to_randomized_initialization(
        corehydro::numerics::sampling::mcmc::MCMCSampler& sampler) {
        sampler.clear_seed();
        sampler.reset();
        sampler.initialize =
            corehydro::numerics::sampling::mcmc::MCMCSampler::InitializationType::Randomize;
    }

    // C# `internal static PopulateSamplerFromEmApproximation` (C# 611-693): populates an MCMC
    // sampler from an inflated (1.5x) identified K-1 EM approximation. The first draw
    // (populationIndex == 0 && attempt == 0) is placed deterministically at center_parameters;
    // subsequent draws come from MultivariateNormal(center_parameters, 1.5 * covariance) and are
    // evaluated through model.sampling_log_likelihood(...) with up to 20 replacement draws.
    static void populate_sampler_from_em_approximation(
        const MixtureModel& model,
        corehydro::numerics::sampling::mcmc::MCMCSampler& sampler,
        const std::vector<double>& center_parameters,
        const std::vector<std::vector<double>>& covariance) {
        using MCMCSampler = corehydro::numerics::sampling::mcmc::MCMCSampler;
        using ParameterSet = corehydro::numerics::math::optimization::ParameterSet;
        using MultivariateNormal = corehydro::numerics::distributions::MultivariateNormal;
        using MersenneTwister = corehydro::numerics::sampling::MersenneTwister;

        const int parameter_count = static_cast<int>(center_parameters.size());
        bool cov_shape_ok = static_cast<int>(covariance.size()) == parameter_count;
        if (cov_shape_ok) {
            for (const auto& row : covariance) {
                if (static_cast<int>(row.size()) != parameter_count) {
                    cov_shape_ok = false;
                    break;
                }
            }
        }
        if (parameter_count != sampler.number_of_parameters() || !cov_shape_ok) {
            throw std::invalid_argument(
                "The center parameter and covariance dimensions must match the identified "
                "sampler.");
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
                    covariance[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] *
                    kInitializationCovarianceInflationFactor;
            }
        }

        MultivariateNormal proposal(center_parameters, inflated_covariance);
        MersenneTwister prng(static_cast<std::uint32_t>(sampler.prng_seed()));
        std::vector<ParameterSet> seeded_population;
        std::vector<ParameterSet> population;
        seeded_population.reserve(static_cast<std::size_t>(sampler.initial_iterations()));
        population.reserve(static_cast<std::size_t>(sampler.initial_iterations()));

        for (int population_index = 0; population_index < sampler.initial_iterations();
             ++population_index) {
            std::vector<double> proposal_parameters;
            double log_posterior = -std::numeric_limits<double>::infinity();
            bool is_feasible = false;

            for (int attempt = 0; attempt <= kMaximumInitializationReplacementDraws; ++attempt) {
                try {
                    proposal_parameters =
                        (population_index == 0 && attempt == 0)
                            ? center_parameters
                            : proposal.inverse_cdf(corehydro::numerics::utilities::next_doubles(
                                  prng, 1, parameter_count)[0]);
                    log_posterior = model.sampling_log_likelihood(proposal_parameters);
                    is_feasible = corehydro::numerics::is_finite(log_posterior);
                } catch (...) {
                    is_feasible = false;
                }

                if (is_feasible) break;
            }

            if (!is_feasible) {
                throw std::runtime_error(
                    "Unable to generate a feasible mixture EM initialization.");
            }

            ParameterSet parameter_set(proposal_parameters, log_posterior);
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

    // C# `GetDistribution(int)` (C# 703): delegates to MixtureModel::create_distribution so both
    // identified K-1 and legacy full-K vectors are reconstructed consistently. Null when
    // unestimated. The clone is owned by the analysis (deviation 4).
    UnivariateDistributionBase* get_distribution(int index) override {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return nullptr;

        std::unique_ptr<UnivariateDistributionBase> result =
            mixture_distribution_->create_distribution(
                bayesian_analysis_.results()->output[static_cast<std::size_t>(index)].values);
        UnivariateDistributionBase* raw = result.get();
        distribution_cache_.push_back(std::move(result));
        return raw;
    }

    // C# `GetPointEstimateDistribution()` (C# 716).
    UnivariateDistributionBase* get_point_estimate_distribution() override {
        return get_point_estimate_distribution(bayesian_analysis_.point_estimator());
    }

    // C# `GetPointEstimateDistribution(PointEstimateType)` (C# 720): delegates to
    // MixtureModel::create_distribution.
    UnivariateDistributionBase* get_point_estimate_distribution(
        PointEstimateType point_estimator) override {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return nullptr;

        const std::vector<double>& parms =
            point_estimator == PointEstimateType::PosteriorMean
                ? bayesian_analysis_.results()->posterior_mean.values
                : bayesian_analysis_.results()->map.values;

        std::unique_ptr<UnivariateDistributionBase> result =
            mixture_distribution_->create_distribution(parms);
        UnivariateDistributionBase* raw = result.get();
        distribution_cache_.push_back(std::move(result));
        return raw;
    }

    // --- Reprocess helpers (public, as in C#) ----------------------------------------------

    // C# `CreateFrequencyAnalysisResultsAsync` (C# 812), synchronous.
    void create_frequency_analysis_results() {
        analysis_results_.reset();
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results()) return;

        const auto& results = *bayesian_analysis_.results();
        // Expand and set model parameters to the MAP (C# 824-826).
        std::vector<double> map_parameters =
            mixture_distribution_->get_physical_parameters(results.map.values);
        mixture_distribution_->set_parameter_values(map_parameters);

        // Build sampled distributions over actual retained output count (C# 829-835).
        const std::size_t b = results.output.size();
        std::vector<std::unique_ptr<UnivariateDistributionBase>> owned;
        owned.reserve(b);
        for (std::size_t idx = 0; idx < b; ++idx) {
            owned.push_back(mixture_distribution_->create_distribution(results.output[idx].values));
        }

        std::vector<const UnivariateDistributionBase*> sampled;
        sampled.reserve(owned.size());
        for (const auto& u : owned) sampled.push_back(u.get());

        // Exceedance -> non-exceedance FLIP (deviation 1; C# 840 `p => 1.0 - p`).
        std::vector<double> probabilities;
        probabilities.reserve(probability_ordinates_.count());
        for (double p : probability_ordinates_) probabilities.push_back(1.0 - p);

        double alpha = 1.0 - bayesian_analysis_.credible_interval_width();
        analysis_results_.emplace(*mixture_distribution_->mixture(), sampled, probabilities, alpha);

        update_point_estimate_results();
    }

    // C# `UpdatePointEstimateResultsAsync` (C# 744), synchronous.
    void update_point_estimate_results() {
        if (!bayesian_analysis_.is_estimated() || !bayesian_analysis_.results() ||
            !analysis_results_) {
            return;
        }

        const auto& results = *bayesian_analysis_.results();
        MixtureModel& model = *mixture_distribution_;

        // Expand and set the point estimator (C# 753-764).
        std::vector<double> point_estimate_parameters =
            bayesian_analysis_.point_estimator() == PointEstimateType::PosteriorMean
                ? model.get_physical_parameters(results.posterior_mean.values)
                : model.get_physical_parameters(results.map.values);
        model.set_parameter_values(point_estimate_parameters);

        // Mode curve on the non-exceedance grid (C# 767-769; deviation 1).
        analysis_results_->mode_curve.assign(probability_ordinates_.count(), 0.0);
        for (std::size_t i = 0; i < probability_ordinates_.count(); ++i) {
            analysis_results_->mode_curve[i] =
                model.mixture()->inverse_cdf(1.0 - probability_ordinates_[i]);
        }

        // Information criteria: AIC/BIC use the data likelihood at MAP and identified
        // free-parameter count (K - 1 weights when K > 1).
        std::vector<double> map_parameters = model.get_physical_parameters(results.map.values);
        double log_l = model.data_log_likelihood(map_parameters);
        int k = model.mixture()->component_count() > 1 ? model.number_of_parameters() - 1
                                                       : model.number_of_parameters();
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
        double rmse = GoodnessOfFitGuards::rmse_or_nan(values, probs, *model.mixture());

        analysis_results_->aic = aic;
        analysis_results_->bic = bic;
        analysis_results_->dic = dic;
        analysis_results_->rmse = rmse;
    }

    // C# `Validate` (C# 677).
    corehydro::models::ValidationResult validate() const override {
        corehydro::models::ValidationResult result;

        corehydro::models::ValidationResult dist_valid = mixture_distribution_->validate();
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
    static constexpr double kInitializationCovarianceInflationFactor = 1.5;
    static constexpr int kMaximumInitializationReplacementDraws = 20;

    // C# `ConfigureEmSeededInitializationAsync` (C# 485-524), synchronous. Runs EM for a full-K
    // approximation, drops the derived final weight coordinate (index K-1 when K > 1), and seeds
    // the sampler. Any failure restores randomized initialization atomically.
    void configure_em_seeded_initialization(
        corehydro::numerics::sampling::mcmc::MCMCSampler& sampler) {
        using MCMCSampler = corehydro::numerics::sampling::mcmc::MCMCSampler;
        using Matrix = corehydro::numerics::math::linalg::Matrix;

        sampler.initialize = MCMCSampler::InitializationType::UserDefined;

        try {
            std::vector<double> em_parameters;
            Matrix em_covariance(0, 0);
            int em_iterations = 0;
            mixture_distribution_->expectation_maximization(em_parameters, em_covariance,
                                                            em_iterations);

            std::vector<double> sampled_parameters;
            std::vector<std::vector<double>> sampled_covariance;
            get_identified_em_approximation(*mixture_distribution_, em_parameters,
                                            em_covariance.to_array(), sampled_parameters,
                                            sampled_covariance);
            populate_sampler_from_em_approximation(*mixture_distribution_, sampler,
                                                   sampled_parameters, sampled_covariance);
        } catch (...) {
            reset_sampler_to_randomized_initialization(sampler);
        }
    }

    // C# `GetIdentifiedEmApproximation` (C# 535-577): drops index K-1 (derived final weight)
    // from the public full-K EM center and covariance when K > 1.
    static void get_identified_em_approximation(
        const MixtureModel& model, const std::vector<double>& public_parameters,
        const std::vector<std::vector<double>>& public_covariance,
        std::vector<double>& sampled_parameters,
        std::vector<std::vector<double>>& sampled_covariance) {
        const int public_count = model.number_of_parameters();
        bool cov_shape_ok = static_cast<int>(public_covariance.size()) == public_count;
        if (cov_shape_ok) {
            for (const auto& row : public_covariance) {
                if (static_cast<int>(row.size()) != public_count) {
                    cov_shape_ok = false;
                    break;
                }
            }
        }
        if (static_cast<int>(public_parameters.size()) != public_count || !cov_shape_ok) {
            throw std::invalid_argument(
                "The public EM center and covariance must match the mixture model dimensions.");
        }

        const int component_count =
            model.mixture() != nullptr ? model.mixture()->component_count() : 0;
        if (component_count <= 1) {
            sampled_parameters = public_parameters;
            sampled_covariance = public_covariance;
            return;
        }

        const int derived_weight_index = component_count - 1;
        const int sampled_count = public_count - 1;
        sampled_parameters.assign(static_cast<std::size_t>(sampled_count), 0.0);
        sampled_covariance.assign(
            static_cast<std::size_t>(sampled_count),
            std::vector<double>(static_cast<std::size_t>(sampled_count), 0.0));
        int sampled_row = 0;
        for (int public_row = 0; public_row < public_count; ++public_row) {
            if (public_row == derived_weight_index) continue;
            sampled_parameters[static_cast<std::size_t>(sampled_row)] =
                public_parameters[static_cast<std::size_t>(public_row)];
            int sampled_col = 0;
            for (int public_col = 0; public_col < public_count; ++public_col) {
                if (public_col == derived_weight_index) continue;
                sampled_covariance[static_cast<std::size_t>(sampled_row)]
                                  [static_cast<std::size_t>(sampled_col++)] =
                    public_covariance[static_cast<std::size_t>(public_row)]
                                     [static_cast<std::size_t>(public_col)];
            }
            ++sampled_row;
        }
    }

    // Null-guard helper for the ctor init list (C# `?? throw new ArgumentNullException`).
    static std::unique_ptr<MixtureModel> require_non_null(std::unique_ptr<MixtureModel> model) {
        if (model == nullptr) {
            throw std::invalid_argument("mixtureDistribution");  // C# ArgumentNullException
        }
        return model;
    }

    // Owned model (deviation 2). Declared BEFORE bayesian_analysis_ so it is constructed first.
    std::unique_ptr<MixtureModel> mixture_distribution_;
    corehydro::estimation::BayesianAnalysis bayesian_analysis_;
    ProbabilityOrdinates probability_ordinates_;

    // Result object (C# nullable -> optional; deviation 3).
    std::optional<UncertaintyAnalysisResults> analysis_results_;

    // Owns the distributions handed out by get_distribution / get_point_estimate_distribution
    // (deviation 4).
    std::vector<std::unique_ptr<UnivariateDistributionBase>> distribution_cache_;
};

}  // namespace corehydro::analyses
