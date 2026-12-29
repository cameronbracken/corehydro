// ported from: RMC-BestFit/src/RMC.BestFit/Estimation/BayesianAnalysis.cs @ 0d478ef --
// COMPUTATIONAL-CORE SUBSET (Phase 4, Task T9; updated for BestFit v2.0.1). BayesianAnalysis.cs
// is ~3090 LOC, with WPF/XML/async/GUI/report formatting; this port keeps: the `SamplerType`
// enum and `PointEstimateType` enum, the knob properties, the `SetDefaultSimulationOptions`/
// `SetDefaultAdvancedSimulationOptions` defaulting logic, `Validate`, `SetUpSampler` (including
// identified K-1 `MixtureModel` sampling via `MixtureModel::sampling_log_likelihood`), the
// synchronous compute core of `RunAsync`, shared-matrix WAIC + PSIS-LOO matching R `loo` 2.10.0
// / `posterior::gpdfit` 1.7.0 (Zhang-Stephens fixed-grid GPD fit, sample-size-dependent Pareto-k
// threshold, cached pointwise ELPD-LOO), deterministic serial DIC/WAIC/LOO reductions, posterior
// covariance/correlation matrices sized to stored coordinates, and the three diagnostics hooks.
//
// SCOPE DECISIONS (read before using this class):
//
//   1. SYNCHRONOUS ONLY. `estimate()` is the compute core of `RunAsync` with every
//      Task/async/SafeProgressReporter/CancellationTokenSource/`ParallelizeChains` concern
//      dropped (`mcmc_sampler.hpp` already omits `ParallelizeChains` for the same reason --
//      see that file's header). No `CancelSimulation`, no progress events.
//
//   2. KNOB SETTERS ARE PLAIN (no `ClearResults()` cascade). In C#, nearly every knob
//      property setter calls `ClearResults()` (which itself calls `SetUpSampler()`) AND,
//      for `Type`/`Model`, conditionally re-invokes `SetDefaultSimulationOptions()` /
//      `SetDefaultAdvancedSimulationOptions()` when the corresponding `UseXDefaults` flag is
//      set -- a property-changed-notification cascade that exists so a WPF-bound `Sampler`
//      is always kept in sync with whatever the user just typed into a settings panel. This
//      port has no notification system, so every knob setter here is a plain field write
//      (matching the brief: "Knob properties: plain getters/setters, mutation relaxed").
//      Consequence: `estimate()` below does NOT lazily reuse an existing `sampler_` (C#'s
//      `if (Sampler == null) SetUpSampler();`); it unconditionally calls `set_up_sampler()`
//      immediately before `sample()`, which is simpler than replicating the cascade and
//      strictly more correct (the sampler is always built from whatever knob values are
//      current at call time, never stale).
//
//   3. THE CTOR reproduces the C# ctor's NET EFFECT (`Model = model; Type = type;`, both of
//      which are property setters whose cascades -- because of point 2 -- would otherwise
//      run SetDefaultSimulationOptions/SetDefaultAdvancedSimulationOptions/SetUpSampler
//      multiple times before settling) directly: apply the simulation-option defaults for
//      the given (model, type) once each (when the corresponding `UseXDefaults` flag, true
//      by default, is set), then build the sampler once. This lands in the same final state
//      as the C# ctor without replaying its multi-step property cascade.
//
//   4. TASK T10 ADDITIONS (this port, extending the T9 slice above): `compute_dic()` /
//      `compute_waic()` / `compute_psis_loo()` (C# `ComputeDIC`/`ComputeWAIC`/
//      `ComputePSISLOO`, ~1384-1801) populate `DIC`/`WAIC`/`WAIC_pD`/`LOOIC`/`LOO_pD` (+
//      `LOOIC_SE`/`ParetoK` for fidelity with the C# method, though the brief only requires
//      the first five); `clear_results()` (C# `ClearResults`, 1364) resets them to NaN;
//      `point_estimate()` is a corehydro ADDITION centralizing the `PointEstimator ==
//      PosteriorMean ? Results.PosteriorMean : Results.MAP` ternary that ~15 consumer
//      Analysis classes (ARAnalysis.cs:444, UnivariateAnalysis.cs:620, etc.) each repeat
//      inline in C# -- BayesianAnalysis.cs itself never centralizes it, so there is no
//      single C# method this ports; `get_posterior_covariance_matrix()` /
//      `get_posterior_correlation_matrix()` (C# 2047/2071) reuse the already-ported
//      `corehydro::numerics::data::RunningCovarianceMatrix`. `estimate()` now calls the three
//      compute_* methods after building `Results`, mirroring `RunAsync`'s post-await block
//      (C# 1301-1304). See each method's doc comment below for numerics-fidelity notes.
//
//   5. PORTED (Diagnostics layer, D4 un-stub): `ComputeInfluenceDiagnostics` (1870),
//      `ComputePriorInfluenceDiagnostics` (1927), `ComputeLeverageDiagnostics` (1955) are
//      fully ported (no longer throwing stubs). `compute_influence_diagnostics()`,
//      `compute_prior_influence_diagnostics()`, and `compute_leverage_diagnostics()` build and
//      return the populated `InfluenceDiagnostics` / `PriorInfluenceDiagnostics` /
//      `LeverageDiagnostics` off the completed MCMC `Results`.
//
//   6. SKIPPED (WPF/GUI/async/XML, no compute-layer analogue): `INotifyPropertyChanged` /
//      `PropertyChanged` / `RaisePropertyChange`, the `RunAsync` async/Task/
//      SafeProgressReporter/parallel/`CancelSimulation` surface (see point 1), `Clone`,
//      `ToXElement`/the XElement ctors/`DeserializeFromXElement`, `GenerateReport`,
//      `ElapsedTime`, `SetCustomMCMCResults`'s XML paths, `ParameterNames`/
//      `NumberOfEstimatedParameters`/`ModelPropertiesToIgnore` (pure passthroughs to
//      `Model.Parameters` with no compute-path caller), `LastError` (exception-based error
//      reporting is used directly instead -- see `estimate()`).
//
// PRIORS-FROM-MODEL WIRING: `set_up_sampler()` builds `priors` by cloning each
// `model_.parameters()[i].prior_distribution()` into a fresh
// `std::shared_ptr<UnivariateDistributionBase>` (mirroring C#'s `Model.Parameters.Select(x =>
// (IUnivariateDistribution)x.PriorDistribution.Clone())`), and passes
// `[this](const std::vector<double>& p) { return model_.log_likelihood(p); }` as the
// sampler's `LogLikelihood` -- the POSTERIOR (data + prior), exactly matching `x =>
// Model.LogLikelihood(x)` and `mcmc_sampler.hpp`'s documented `LogLikelihood` contract (the
// closure must already include the prior).
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/diagnostics/influence_diagnostics.hpp"
#include "corehydro/diagnostics/leverage_diagnostics.hpp"
#include "corehydro/diagnostics/prior_influence_diagnostics.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/univariate_distribution/mixture_model.hpp"
#include "corehydro/numerics/data/running_covariance_matrix.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/sampling/mcmc/arwmh.hpp"
#include "corehydro/numerics/sampling/mcmc/base/mcmc_sampler.hpp"
#include "corehydro/numerics/sampling/mcmc/demcz.hpp"
#include "corehydro/numerics/sampling/mcmc/demczs.hpp"
#include "corehydro/numerics/sampling/mcmc/nuts.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_diagnostics.hpp"
#include "corehydro/numerics/sampling/mcmc/support/mcmc_results.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::estimation {

// The MCMC sampler type to use for estimating model parameters (C# `SamplerType`, C# 234-254 --
// exactly the 4 values ported through Phase 3, same order).
enum class SamplerType { DEMCz, DEMCzs, ARWMH, NUTS };

// The point estimator used to summarize the posterior (C# `PointEstimateType`, C# 867-876).
// The point-estimate COMPUTATION that consumes it is `point_estimate()` below (T10, see scope
// decision 4).
enum class PointEstimateType { PosteriorMean, PosteriorMode };

class BayesianAnalysis {
   public:
    using MCMCSampler = corehydro::numerics::sampling::mcmc::MCMCSampler;
    using MCMCResults = corehydro::numerics::sampling::mcmc::MCMCResults;
    using ParameterSet = corehydro::numerics::math::optimization::ParameterSet;

    // Constructs a new Bayesian analysis for `model` (held by reference; NOT owned -- mirrors
    // the C# ctor's `Model` property, which merely stores the passed-in reference; a C++
    // reference cannot be null, so the C# ArgumentNullException guard has no analogue). See
    // scope decision 3 for how this reproduces the C# ctor's net effect.
    explicit BayesianAnalysis(corehydro::models::ModelBase& model, SamplerType type = SamplerType::DEMCzs)
        : model_(model), type_(type) {
        if (use_simulation_defaults_) set_default_simulation_options();
        if (use_advanced_simulation_defaults_) set_default_advanced_simulation_options();
        set_up_sampler();
    }

    BayesianAnalysis(const BayesianAnalysis&) = delete;
    BayesianAnalysis& operator=(const BayesianAnalysis&) = delete;
    BayesianAnalysis(BayesianAnalysis&&) = delete;
    BayesianAnalysis& operator=(BayesianAnalysis&&) = delete;

    // --- Model / sampler access -----------------------------------------------------------

    corehydro::models::ModelBase& model() { return model_; }
    const corehydro::models::ModelBase& model() const { return model_; }

    // The MCMC sampler instance built by the most recent `set_up_sampler()` call (directly or
    // via `estimate()`). May be `nullptr` if the model has no parameters.
    MCMCSampler* sampler() { return sampler_.get(); }
    const MCMCSampler* sampler() const { return sampler_.get(); }

    // --- General settings (C# ~490-620) ---------------------------------------------------

    SamplerType type() const { return type_; }
    void set_type(SamplerType value) {
        if (type_ != value) {
            type_ = value;
            clear_results();
            if (use_simulation_defaults_) set_default_simulation_options();
            if (use_advanced_simulation_defaults_) set_default_advanced_simulation_options();
        }
    }

    int number_of_chains() const { return number_of_chains_; }
    void set_number_of_chains(int value) { number_of_chains_ = value; }

    int thinning_interval() const { return thinning_interval_; }
    void set_thinning_interval(int value) { thinning_interval_ = value; }

    int warmup_iterations() const { return warmup_iterations_; }
    void set_warmup_iterations(int value) { warmup_iterations_ = value; }

    int iterations() const { return iterations_; }
    void set_iterations(int value) { iterations_ = value; }

    int prng_seed() const { return prng_seed_; }
    void set_prng_seed(int value) { prng_seed_ = value; }

    int initial_iterations() const { return initial_iterations_; }
    void set_initial_iterations(int value) { initial_iterations_ = value; }

    bool use_simulation_defaults() const { return use_simulation_defaults_; }
    void set_use_simulation_defaults(bool value) { use_simulation_defaults_ = value; }

    // --- Advanced settings (sampler-specific; C# ~648-830) ---------------------------------

    bool use_advanced_simulation_defaults() const { return use_advanced_simulation_defaults_; }
    void set_use_advanced_simulation_defaults(bool value) { use_advanced_simulation_defaults_ = value; }

    // DEMCz / DEMCzs.
    double jump() const { return jump_; }
    void set_jump(double value) { jump_ = value; }

    double jump_threshold() const { return jump_threshold_; }
    void set_jump_threshold(double value) { jump_threshold_ = value; }

    double snooker_threshold() const { return snooker_threshold_; }
    void set_snooker_threshold(double value) { snooker_threshold_ = value; }

    double noise() const { return noise_; }
    void set_noise(double value) { noise_ = value; }

    // ARWMH.
    double scale() const { return scale_; }
    void set_scale(double value) { scale_ = value; }

    double beta() const { return beta_; }
    void set_beta(double value) { beta_ = value; }

    // NUTS.
    int max_tree_depth() const { return max_tree_depth_; }
    void set_max_tree_depth(int value) { max_tree_depth_ = value; }

    // --- Output settings (C# ~832-885) ------------------------------------------------------

    double credible_interval_width() const { return credible_interval_width_; }
    void set_credible_interval_width(double value) { credible_interval_width_ = value; }

    int output_length() const { return output_length_; }
    void set_output_length(int value) { output_length_ = value; }

    PointEstimateType point_estimator() const { return point_estimator_; }
    void set_point_estimator(PointEstimateType value) { point_estimator_ = value; }

    // --- Status ------------------------------------------------------------------------

    bool is_estimated() const { return is_estimated_; }

    const std::optional<MCMCResults>& results() const { return results_; }

    // Information criteria (Task T10; C# `DIC`/`WAIC`/`WAIC_pD`/`LOOIC`/`LOO_pD`/`LOOIC_SE`
    // properties, C# ~404-460). NaN before `estimate()` succeeds or after `clear_results()`.
    double dic() const { return dic_; }
    double waic() const { return waic_; }
    double waic_pd() const { return waic_pd_; }
    double looic() const { return looic_; }
    double loo_pd() const { return loo_pd_; }
    double looic_se() const { return looic_se_; }

    // Per-observation Pareto shape-parameter diagnostics from the most recent
    // `compute_psis_loo()` (C# `ParetoK`, C# 479). Empty before estimation / after
    // `clear_results()`.
    const std::vector<double>& pareto_k() const { return pareto_k_; }

    // Returns the posterior point estimate selected by `point_estimator()` (corehydro
    // ADDITION -- see header comment point 4: centralizes a ternary that ~15 C# consumer
    // Analysis classes each repeat inline). Throws `std::logic_error` if `estimate()` has
    // not yet produced `Results` (every C# call site guards on `IsEstimated`/`Results !=
    // null` before reading `PosteriorMean`/`MAP`; there is no null `ParameterSet` to fall
    // back to here).
    const ParameterSet& point_estimate() const {
        if (!results_) {
            throw std::logic_error(
                "BayesianAnalysis::point_estimate: estimate() has not produced Results yet.");
        }
        return point_estimator_ == PointEstimateType::PosteriorMean ? results_->posterior_mean
                                                                     : results_->map;
    }

    // --- Methods (C# ~938-1233) --------------------------------------------------------

    // Sets default simulation options based on the current model and credible interval width
    // (C# `SetDefaultSimulationOptions`, line 938). `Model == null` never applies here (see
    // ctor comment), so this omits that ternary branch but keeps the `d <= 0` clamp for
    // parity in case a model reports zero parameters.
    void set_default_simulation_options() {
        int d = model_.number_of_parameters();
        if (d <= 0) d = 1;

        if (type_ == SamplerType::DEMCz || type_ == SamplerType::DEMCzs) {
            // ter Braak & Vrugt (2008): N=4 suffices for DEMCzs, but 2d gives better
            // diversity for differential-evolution proposals.
            number_of_chains_ = std::max(4, std::min(20, 2 * d));
            thinning_interval_ = std::max(1, std::min(100, 10 * d));
        } else if (type_ == SamplerType::ARWMH) {
            number_of_chains_ = 4;
            thinning_interval_ = std::max(1, std::min(100, 10 * d));
        } else if (type_ == SamplerType::NUTS) {
            number_of_chains_ = 4;
            thinning_interval_ = 1;
        } else {
            number_of_chains_ = 4;
            thinning_interval_ = 20;
        }

        double ci = credible_interval_width_;
        if (ci <= 0.0 || ci >= 1.0) ci = 0.9;

        double alpha = (1.0 - ci) / 2.0;
        iterations_ = corehydro::numerics::sampling::mcmc::minimum_sample_size(ci, 0.01, 1.0 - alpha);
        // 50% warmup is the consensus default (Stan, PyMC, Hoffman & Gelman 2014).
        warmup_iterations_ = iterations_ / 2;

        prng_seed_ = 12345;
        initial_iterations_ = std::min(1000, std::max(100, d * 100));
    }

    // Sets default advanced (sampler-specific) simulation options (C#
    // `SetDefaultAdvancedSimulationOptions`, line 991).
    void set_default_advanced_simulation_options() {
        if (type_ == SamplerType::DEMCz || type_ == SamplerType::DEMCzs) {
            int d = model_.number_of_parameters();
            if (d <= 0) d = 1;

            jump_ = 2.38 / std::sqrt(2.0 * d);
            jump_threshold_ = 0.1;
            noise_ = 1e-12;
        }

        if (type_ == SamplerType::DEMCzs) {
            snooker_threshold_ = 0.1;
        }

        if (type_ == SamplerType::ARWMH) {
            int d = model_.number_of_parameters();
            if (d <= 0) d = 1;

            scale_ = 2.38 * 2.38 / d;
            beta_ = 0.05;
        }

        if (type_ == SamplerType::NUTS) {
            max_tree_depth_ = 10;
        }
    }

    // Validates the current knob configuration (C# `Validate`, line 1041). Returns
    // (is_valid, messages) -- messages include both warnings (do not affect is_valid) and
    // errors (each sets is_valid = false), transcribed in the same order as the C# source.
    std::pair<bool, std::vector<std::string>> validate() const {
        std::vector<std::string> messages;
        bool is_valid = true;

        // Warnings.
        if (!is_estimated_) {
            messages.emplace_back("Warning: The model has not been estimated.");
        }
        if (warmup_iterations_ > static_cast<int>(0.5 * iterations_)) {
            messages.emplace_back(
                "Warning: The number of warmup iterations exceeds half of the total iterations.");
        }
        if (iterations_ < 1000) {
            messages.emplace_back(
                "Warning: The number of iterations is below 1,000, which may reduce the accuracy of "
                "the posterior distribution.");
        }
        if (output_length_ < 1000) {
            messages.emplace_back(
                "Warning: The output length is below 1,000, which may reduce the accuracy of the "
                "posterior distribution.");
        }

        // Errors.
        if (number_of_chains_ < 4 || number_of_chains_ > 20) {
            messages.emplace_back("Error: The number of Markov chains must be between 4 and 20.");
            is_valid = false;
        }
        if (thinning_interval_ < 1 || thinning_interval_ > 100) {
            messages.emplace_back("Error: The thinning interval must be between 1 and 100.");
            is_valid = false;
        }
        if (warmup_iterations_ < 50 || warmup_iterations_ > 100000) {
            messages.emplace_back("Error: The number of warmup iterations must be between 50 and 100,000.");
            is_valid = false;
        }
        if (iterations_ < 100 || iterations_ > 1000000) {
            messages.emplace_back("Error: The number of iterations must be between 100 and 1,000,000.");
            is_valid = false;
        }
        if (prng_seed_ < 0) {
            messages.emplace_back("Error: The PRNG seed cannot be negative.");
            is_valid = false;
        }
        if (initial_iterations_ < number_of_chains_ || initial_iterations_ > 1000) {
            messages.emplace_back(
                "Error: The initial iterations must be at least equal to the number of chains and no "
                "more than 1,000.");
            is_valid = false;
        }
        if (credible_interval_width_ <= 0.0 || credible_interval_width_ >= 1.0) {
            messages.emplace_back(
                "Error: The credible interval width must be greater than 0 and less than 1 (for "
                "example, 0.90 for a 90 percent interval).");
            is_valid = false;
        }
        if (output_length_ < 100 || output_length_ > 1000000) {
            messages.emplace_back("Error: The output length must be between 100 and 1,000,000.");
            is_valid = false;
        }

        // DEMCz / DEMCzs sampler validation.
        if (type_ == SamplerType::DEMCz || type_ == SamplerType::DEMCzs) {
            if (jump_ <= 0.0 || jump_ >= 2.0) {
                messages.emplace_back("Error: The jump parameter must be greater than 0 and less than 2.");
                is_valid = false;
            }
            if (jump_threshold_ < 0.0 || jump_threshold_ > 1.0) {
                messages.emplace_back("Error: The jump threshold must be between 0 and 1.");
                is_valid = false;
            }
            if (noise_ < 0.0 || noise_ > 0.1) {
                messages.emplace_back("Error: The noise parameter should be small and between 0 and 0.1.");
                is_valid = false;
            }
        }

        // DEMCzs sampler validation.
        if (type_ == SamplerType::DEMCzs) {
            if (snooker_threshold_ < 0.0 || snooker_threshold_ > 0.5) {
                messages.emplace_back("Error: The snooker threshold must be between 0 and 0.5.");
                is_valid = false;
            }
        }

        // ARWMH sampler validation.
        if (type_ == SamplerType::ARWMH) {
            if (scale_ <= 0.0) {
                messages.emplace_back("Error: The scale parameter must be greater than 0.");
                is_valid = false;
            }
            if (beta_ < 0.0 || beta_ > 1.0) {
                messages.emplace_back("Error: The beta parameter must be between 0 and 1.");
                is_valid = false;
            }
        }

        // NUTS sampler validation.
        if (type_ == SamplerType::NUTS) {
            if (max_tree_depth_ < 1 || max_tree_depth_ > 15) {
                messages.emplace_back("Error: The maximum tree depth must be between 1 and 15.");
                is_valid = false;
            }
        }

        return {is_valid, messages};
    }

    // Builds the MCMC sampler from the model's cloned priors + posterior log-likelihood, then
    // applies every knob (C# `SetUpSampler`, line 1170). Always rebuilds `sampler_` from
    // scratch (see scope decision 2) using the CURRENT values of every knob field.
    void set_up_sampler() {
        if (model_.number_of_parameters() == 0) {
            sampler_.reset();
            return;
        }

        // Mixture models retain all K weights at their public configuration boundary, but
        // sample only the first K-1 weights. The omitted final-weight prior is evaluated
        // after MixtureModel derives the residual inside the posterior target (C# 1188-1204).
        const auto* mixture_model = dynamic_cast<const corehydro::models::MixtureModel*>(&model_);
        bool use_identified_mixture = mixture_model != nullptr &&
                                      mixture_model->mixture() != nullptr &&
                                      mixture_model->mixture()->component_count() > 1;
        int derived_weight_index =
            use_identified_mixture ? mixture_model->mixture()->component_count() - 1 : -1;

        std::vector<std::shared_ptr<corehydro::numerics::distributions::UnivariateDistributionBase>>
            priors;
        priors.reserve(static_cast<std::size_t>(
            use_identified_mixture ? model_.number_of_parameters() - 1
                                   : model_.number_of_parameters()));
        for (std::size_t idx = 0; idx < model_.parameters().size(); ++idx) {
            if (use_identified_mixture && static_cast<int>(idx) == derived_weight_index) continue;
            priors.push_back(
                std::shared_ptr<corehydro::numerics::distributions::UnivariateDistributionBase>(
                    model_.parameters()[idx].prior_distribution().clone()));
        }

        corehydro::numerics::sampling::mcmc::LogLikelihood posterior;
        if (use_identified_mixture) {
            posterior = [mixture_model](const std::vector<double>& p) {
                return mixture_model->sampling_log_likelihood(p);
            };
        } else {
            posterior = [this](const std::vector<double>& p) {
                std::vector<double> point = p;
                return model_.log_likelihood(point);
            };
        }

        switch (type_) {
            case SamplerType::DEMCz: {
                auto sampler =
                    std::make_unique<corehydro::numerics::sampling::mcmc::DEMCz>(priors, posterior);
                sampler->jump = jump_;
                sampler->jump_threshold = jump_threshold_;
                sampler->set_noise(noise_);
                sampler_ = std::move(sampler);
                break;
            }
            case SamplerType::DEMCzs: {
                auto sampler =
                    std::make_unique<corehydro::numerics::sampling::mcmc::DEMCzs>(priors, posterior);
                sampler->jump = jump_;
                sampler->jump_threshold = jump_threshold_;
                sampler->snooker_threshold = snooker_threshold_;
                sampler->set_noise(noise_);
                sampler_ = std::move(sampler);
                break;
            }
            case SamplerType::ARWMH: {
                auto sampler =
                    std::make_unique<corehydro::numerics::sampling::mcmc::ARWMH>(priors, posterior);
                sampler->scale = scale_;
                sampler->beta = beta_;
                sampler_ = std::move(sampler);
                break;
            }
            case SamplerType::NUTS: {
                // `NUTS`'s ctor takes an optional mass vector + step size ahead of
                // `max_tree_depth` (see nuts.hpp); pass the C# defaults for both (no BestFit
                // knob customizes them) and this analysis's `max_tree_depth_` knob.
                sampler_ = std::make_unique<corehydro::numerics::sampling::mcmc::NUTS>(
                    priors, posterior, std::nullopt, 0.1, max_tree_depth_);
                break;
            }
        }

        // Apply the general knobs (C# assigns these in this exact order: NumberOfChains,
        // ThinningInterval, WarmupIterations, Iterations, PRNGSeed, InitialIterations,
        // OutputLength).
        sampler_->set_number_of_chains(number_of_chains_);
        sampler_->set_thinning_interval(thinning_interval_);
        sampler_->set_warmup_iterations(warmup_iterations_);
        sampler_->set_iterations(iterations_);
        sampler_->set_prng_seed(prng_seed_);
        sampler_->set_initial_iterations(initial_iterations_);
        sampler_->output_length = output_length_;
    }

    // Runs the MCMC simulation synchronously: validates, (re)builds the sampler, samples,
    // then post-processes into `MCMCResults` (the compute core of C# `RunAsync`, line 1234 --
    // async/progress/cancellation machinery dropped, see scope decision 1). Throws
    // `std::invalid_argument` if `validate()` reports invalid (C# throws
    // `InvalidOperationException` from the same check). Returns `false` (without throwing) if
    // the model has no parameters, mirroring C#'s early return when `SetUpSampler` leaves
    // `Sampler == null`.
    // `set_up` mirrors the C# `RunAsync(progress, setUpSampler)` bool (C# line 484 passes
    // `false` from MixtureAnalysis). When `set_up == true` (default; every existing caller)
    // the sampler is rebuilt from the current knobs -- byte-identical to before. When `set_up
    // == false` the ALREADY-built, already-seeded `sampler_` is reused as-is (the mixture
    // EM-seed caller sets up + seeds via the MCMC hook, then runs with `set_up == false` so the
    // seed is not clobbered). ADDITIVE ONLY.
    bool estimate(bool set_up = true) {
        auto [valid, messages] = validate();
        (void)messages;
        if (!valid) {
            throw std::invalid_argument(
                "Bayesian Analysis is not valid. Please check the configuration before running the "
                "analysis.");
        }

        if (set_up) set_up_sampler();
        if (!sampler_) return false;

        is_estimated_ = false;
        results_.reset();
        pareto_k_.clear();
        pointwise_elpd_loo_.clear();

        sampler_->sample();
        results_.emplace(*sampler_, 1.0 - credible_interval_width_);
        // Post-Results information criteria (C# `RunAsync`'s post-await block, C# 1375-1381:
        // `Results = capturedResults; ComputeDIC(); ComputePredictiveInformationCriteria();`,
        // before `IsEstimated = true`).
        compute_dic();
        compute_predictive_information_criteria();
        is_estimated_ = true;
        return true;
    }

    // Injects externally-produced MCMC results (C# `SetCustomMCMCResults(MCMCResults, bool)`,
    // C# 1917-1929). Stores `results`, clears cached PSIS arrays, optionally recomputes
    // DIC/WAIC/LOOIC from one shared pointwise matrix, and flips `is_estimated_` true.
    void set_custom_mcmc_results(MCMCResults results, bool skip_information_criteria = false) {
        results_ = std::move(results);
        pareto_k_.clear();
        pointwise_elpd_loo_.clear();
        if (!skip_information_criteria) {
            compute_dic();
            compute_predictive_information_criteria();
        }
        is_estimated_ = true;
    }

    // Clears the analysis results and information criteria, then rebuilds the sampler from
    // the current knob values (C# `ClearResults`, C# 1445). `ElapsedTime`/`_parameterNames`
    // are not ported (see header comment points 1/6).
    void clear_results() {
        results_.reset();
        dic_ = kNaN;
        waic_ = kNaN;
        waic_pd_ = kNaN;
        looic_ = kNaN;
        loo_pd_ = kNaN;
        looic_se_ = kNaN;
        pareto_k_.clear();
        pointwise_elpd_loo_.clear();
        is_estimated_ = false;
        set_up_sampler();
    }

    // --- Information criteria (C# 1462-1865) -----------------------------------------------

    // Deviance Information Criterion (C# `ComputeDIC`, C# 1462-1486): DIC = 2*dicHat -
    // dicMu, where dicHat is the mean of -2*DataLogLikelihood over every posterior sample
    // summed sequentially in index order, and dicMu is -2*DataLogLikelihood at the posterior
    // mean. Stored K-1 mixture draws are expanded to public full-K vectors via
    // `get_model_parameter_values`.
    void compute_dic() {
        if (!results_ || results_->output.empty()) {
            dic_ = kNaN;
            return;
        }

        std::size_t n = results_->output.size();
        std::vector<double> deviances(n);
        for (std::size_t j = 0; j < n; ++j) {
            std::vector<double> parameters = get_model_parameter_values(results_->output[j].values);
            deviances[j] = -2.0 * model_.data_log_likelihood(parameters);
        }

        double dic_hat =
            std::accumulate(deviances.begin(), deviances.end(), 0.0) / static_cast<double>(n);
        std::vector<double> posterior_mean =
            get_model_parameter_values(results_->posterior_mean.values);
        double dic_mu = -2.0 * model_.data_log_likelihood(posterior_mean);
        dic_ = 2.0 * dic_hat - dic_mu;
    }

    // Computes WAIC and PSIS-LOO from one shared pointwise log-likelihood matrix
    // (C# `ComputePredictiveInformationCriteria`, C# 1496-1513).
    void compute_predictive_information_criteria() {
        auto pointwise_log_likelihood = build_pointwise_log_likelihood_matrix();
        if (!pointwise_log_likelihood || pointwise_log_likelihood->empty()) {
            waic_ = kNaN;
            waic_pd_ = kNaN;
            looic_ = kNaN;
            loo_pd_ = kNaN;
            looic_se_ = kNaN;
            pareto_k_.clear();
            pointwise_elpd_loo_.clear();
            return;
        }

        compute_waic(*pointwise_log_likelihood);
        compute_psis_loo(*pointwise_log_likelihood);
    }

    // Watanabe-Akaike Information Criterion (C# `ComputeWAIC`, C# 1566-1619): WAIC =
    // -2*lppd + 2*p_WAIC from the pointwise log-likelihood matrix (standalone entry point).
    void compute_waic() {
        auto pointwise_log_likelihood = build_pointwise_log_likelihood_matrix();
        if (!pointwise_log_likelihood || pointwise_log_likelihood->empty()) {
            waic_ = kNaN;
            waic_pd_ = kNaN;
            return;
        }
        compute_waic(*pointwise_log_likelihood);
    }

    // Leave-One-Out Information Criterion via Pareto-Smoothed Importance Sampling
    // (C# `ComputePSISLOO`, C# 1628-1707), matching R `loo` 2.10.0 and `posterior::gpdfit`
    // 1.7.0 for independent draws (`r_eff = 1`). Standalone wrapper evaluates a fresh
    // pointwise log-likelihood matrix; normal completion shares one matrix with `compute_waic`.
    void compute_psis_loo() const {
        auto pointwise_log_likelihood = build_pointwise_log_likelihood_matrix();
        if (!pointwise_log_likelihood || pointwise_log_likelihood->empty()) {
            looic_ = kNaN;
            loo_pd_ = kNaN;
            looic_se_ = kNaN;
            pareto_k_.clear();
            pointwise_elpd_loo_.clear();
            return;
        }
        compute_psis_loo(*pointwise_log_likelihood);
    }

    // --- Posterior summaries (C# 2116-2156) ------------------------------------------------

    // Posterior sample covariance matrix (C# `GetPosteriorCovarianceMatrix`, C# 2116-2128),
    // sized to `results_->output[0].values.size()` (stored sampler coordinates -- K-1 for
    // multi-component MixtureModel). `std::nullopt` when not estimated or fewer than 2 draws.
    std::optional<corehydro::numerics::math::linalg::Matrix> get_posterior_covariance_matrix() const {
        if (!is_estimated_ || !results_ || results_->output.size() < 2) return std::nullopt;

        int p = static_cast<int>(results_->output[0].values.size());
        corehydro::numerics::data::RunningCovarianceMatrix rcm(p);
        for (const auto& ps : results_->output) rcm.push(ps.values);
        return rcm.sample_covariance();
    }

    // Posterior sample correlation matrix (C# `GetPosteriorCorrelationMatrix`, C# 2140-2152),
    // sized to `results_->output[0].values.size()`.
    std::optional<corehydro::numerics::math::linalg::Matrix> get_posterior_correlation_matrix() const {
        if (!is_estimated_ || !results_ || results_->output.size() < 2) return std::nullopt;

        int p = static_cast<int>(results_->output[0].values.size());
        corehydro::numerics::data::RunningCovarianceMatrix rcm(p);
        for (const auto& ps : results_->output) rcm.push(ps.values);
        return rcm.sample_correlation();
    }

    // --- Influence diagnostics (C# 1966-2067) ----------------------------------------------

    // Computes PSIS-LOO influence diagnostics (C# `ComputeInfluenceDiagnostics`, C# 1966-2007).
    // Reuses cached `pareto_k_` and `pointwise_elpd_loo_` (lazily computing PSIS-LOO only if
    // absent, e.g. after `set_custom_mcmc_results(..., skip_information_criteria=true)`).
    // Expands stored K-1 mixture coordinates before fetching DataComponents metadata and
    // constructs sample-size-threshold diagnostics when at least 11 draws are retained (falling
    // back to the legacy fixed-threshold constructor for fewer than 11 draws).
    corehydro::diagnostics::InfluenceDiagnostics compute_influence_diagnostics() const {
        if (!is_estimated_ || !results_)
            throw std::invalid_argument(
                "Estimation must be completed before computing influence diagnostics.");

        if (pareto_k_.empty()) compute_psis_loo();
        if (pareto_k_.empty()) return corehydro::diagnostics::InfluenceDiagnostics();

        if (pointwise_elpd_loo_.empty()) compute_psis_loo();

        std::optional<std::vector<corehydro::models::DataComponent>> data_components;
        try {
            std::vector<double> first_params =
                get_model_parameter_values(results_->output[0].values);
            data_components = model_.pointwise_data_log_likelihood_components(first_params);
        } catch (const std::exception&) {
            // C# Debug.WriteLine then falls back to no metadata; silent guard here.
        }

        double diagnostic_threshold =
            compute_pareto_diagnostic_threshold(static_cast<int>(results_->output.size()));
        if (std::isnan(diagnostic_threshold)) {
            // Too few retained draws for the draw-count-specific limit; fall back to the
            // fixed 0.7 reliability limit.
            return corehydro::diagnostics::InfluenceDiagnostics(pareto_k_, pointwise_elpd_loo_,
                                                                std::move(data_components));
        }

        return corehydro::diagnostics::InfluenceDiagnostics(
            pareto_k_, pointwise_elpd_loo_, std::move(data_components), diagnostic_threshold);
    }

    // Computes prior influence diagnostics (C# BayesianAnalysis 2029): delegates to the
    // PriorInfluenceDiagnostics(IModel, MCMCResults, thinEvery) constructor at the estimator's
    // MCMC results. The C# InvalidOperationException maps to std::invalid_argument.
    corehydro::diagnostics::PriorInfluenceDiagnostics compute_prior_influence_diagnostics(
        int thin_every = 10) const {
        if (!is_estimated_ || !results_)
            throw std::invalid_argument(
                "Estimation must be completed before computing prior influence diagnostics.");
        return corehydro::diagnostics::PriorInfluenceDiagnostics(model_, *results_, thin_every);
    }

    // Computes leverage diagnostics at the MAP estimate using the Hessian of the full
    // posterior (C# BayesianAnalysis 2061). Delegates to the LeverageDiagnostics(IModel,
    // double[]) constructor at the MCMC MAP values (Results.MAP.Values); no optimization step
    // is performed. The C# InvalidOperationException maps to std::invalid_argument.
    corehydro::diagnostics::LeverageDiagnostics compute_leverage_diagnostics() const {
        if (!is_estimated_ || !results_)
            throw std::invalid_argument(
                "Estimation must be completed before computing leverage diagnostics.");
        return corehydro::diagnostics::LeverageDiagnostics(model_, results_->map.values);
    }

   private:
    static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
    static constexpr int kMinimumDrawsForParetoDiagnosticThreshold = 11;

    // Converts a stored result vector to the parameter vector required by the public model
    // (C# `GetModelParameterValues`, C# 1259-1271). Throws `std::runtime_error` (C#
    // InvalidOperationException) when a stored mixture vector has an unrecognized or infeasible
    // shape.
    std::vector<double> get_model_parameter_values(
        const std::vector<double>& stored_parameters) const {
        const auto* mixture_model = dynamic_cast<const corehydro::models::MixtureModel*>(&model_);
        if (mixture_model == nullptr) return stored_parameters;

        std::vector<double> physical_parameters;
        if (!mixture_model->try_get_physical_parameters(stored_parameters, physical_parameters)) {
            throw std::runtime_error(
                "The stored mixture result does not match the K-1 sampled or full-K public "
                "parameterization.");
        }
        return physical_parameters;
    }

    // Evaluates pointwise data log-likelihood once for every retained posterior draw
    // (C# `BuildPointwiseLogLikelihoodMatrix`, C# 1524-1553). Returns an observation-by-draw
    // matrix, or `std::nullopt` when results/output are unavailable. Throws `std::runtime_error`
    // if pointwise vector length changes across draws.
    std::optional<std::vector<std::vector<double>>> build_pointwise_log_likelihood_matrix() const {
        if (!results_ || results_->output.empty()) return std::nullopt;

        std::size_t draw_count = results_->output.size();
        std::vector<double> first_parameters =
            get_model_parameter_values(results_->output[0].values);
        std::vector<double> first_pointwise =
            model_.pointwise_data_log_likelihood(first_parameters);
        std::size_t observation_count = first_pointwise.size();

        std::vector<std::vector<double>> pointwise_log_likelihood(
            observation_count, std::vector<double>(draw_count));
        for (std::size_t obs = 0; obs < observation_count; ++obs) {
            pointwise_log_likelihood[obs][0] = first_pointwise[obs];
        }

        for (std::size_t draw = 1; draw < draw_count; ++draw) {
            std::vector<double> parameters =
                get_model_parameter_values(results_->output[draw].values);
            std::vector<double> values = model_.pointwise_data_log_likelihood(parameters);
            if (values.size() != observation_count) {
                throw std::runtime_error(
                    "Pointwise data log-likelihood length changed across posterior draws.");
            }
            for (std::size_t obs = 0; obs < observation_count; ++obs) {
                pointwise_log_likelihood[obs][draw] = values[obs];
            }
        }

        return pointwise_log_likelihood;
    }

    // Computes WAIC from a pre-built observation-by-draw pointwise log-likelihood matrix
    // (C# `ComputeWAIC(double[,])`, C# 1566-1619).
    void compute_waic(const std::vector<std::vector<double>>& pointwise_log_likelihood) {
        std::size_t observation_count = pointwise_log_likelihood.size();
        std::size_t draw_count = pointwise_log_likelihood[0].size();
        std::vector<double> pointwise_lppd_terms(observation_count);
        std::vector<double> pointwise_p_waic_terms(observation_count);

        const double kNegInf = -std::numeric_limits<double>::infinity();
        for (std::size_t obs = 0; obs < observation_count; ++obs) {
            double max_log_likelihood = kNegInf;
            double sum_log_likelihood = 0.0;
            double sum_log_likelihood_squared = 0.0;

            for (std::size_t draw = 0; draw < draw_count; ++draw) {
                double value = pointwise_log_likelihood[obs][draw];
                sum_log_likelihood += value;
                sum_log_likelihood_squared += value * value;
                if (value > max_log_likelihood) max_log_likelihood = value;
            }

            double sum_exponentials = 0.0;
            for (std::size_t draw = 0; draw < draw_count; ++draw) {
                sum_exponentials +=
                    std::exp(pointwise_log_likelihood[obs][draw] - max_log_likelihood);
            }

            double pointwise_lppd = max_log_likelihood + std::log(sum_exponentials) -
                                    std::log(static_cast<double>(draw_count));
            double mean_log_likelihood = sum_log_likelihood / static_cast<double>(draw_count);
            double pointwise_p_waic =
                draw_count > 1 ? (sum_log_likelihood_squared -
                                  static_cast<double>(draw_count) * mean_log_likelihood *
                                      mean_log_likelihood) /
                                     static_cast<double>(draw_count - 1)
                               : 0.0;

            if (pointwise_p_waic < 0.0) pointwise_p_waic = 0.0;

            pointwise_lppd_terms[obs] = pointwise_lppd;
            pointwise_p_waic_terms[obs] = pointwise_p_waic;
        }

        double total_lppd =
            std::accumulate(pointwise_lppd_terms.begin(), pointwise_lppd_terms.end(), 0.0);
        double total_p_waic =
            std::accumulate(pointwise_p_waic_terms.begin(), pointwise_p_waic_terms.end(), 0.0);

        waic_pd_ = total_p_waic;
        waic_ = -2.0 * total_lppd + 2.0 * total_p_waic;
    }

    // Computes PSIS-LOO from a pre-built observation-by-draw pointwise log-likelihood matrix
    // (C# `ComputePSISLOO(double[,])`, C# 1654-1707), matching R `loo` 2.10.0 and
    // `posterior::gpdfit` 1.7.0 for independent draws (`r_eff = 1`).
    void compute_psis_loo(const std::vector<std::vector<double>>& pointwise_log_likelihood) const {
        std::size_t observation_count = pointwise_log_likelihood.size();
        std::size_t draw_count = pointwise_log_likelihood[0].size();
        int tail_length = compute_pareto_tail_length(static_cast<int>(draw_count));
        std::vector<double> pareto_k(observation_count);
        std::vector<double> pointwise_elpd_loo(observation_count);
        std::vector<double> pointwise_lppd(observation_count);

        for (std::size_t obs = 0; obs < observation_count; ++obs) {
            const std::vector<double>& log_likelihoods = pointwise_log_likelihood[obs];
            std::vector<double> log_weights(draw_count);
            for (std::size_t draw = 0; draw < draw_count; ++draw) {
                log_weights[draw] = -log_likelihoods[draw];
            }

            pareto_k[obs] = pareto_smooth_weights(log_weights, tail_length);
            double log_weight_normalizer = corehydro::numerics::log_sum_exp(log_weights);
            std::vector<double> weighted_log_likelihoods(draw_count);
            for (std::size_t draw = 0; draw < draw_count; ++draw) {
                weighted_log_likelihoods[draw] =
                    log_weights[draw] - log_weight_normalizer + log_likelihoods[draw];
            }

            pointwise_elpd_loo[obs] = corehydro::numerics::log_sum_exp(weighted_log_likelihoods);
            pointwise_lppd[obs] = corehydro::numerics::log_sum_exp(log_likelihoods) -
                                  std::log(static_cast<double>(draw_count));
        }

        double total_elpd_loo =
            std::accumulate(pointwise_elpd_loo.begin(), pointwise_elpd_loo.end(), 0.0);
        double total_lppd =
            std::accumulate(pointwise_lppd.begin(), pointwise_lppd.end(), 0.0);
        double standard_error = kNaN;
        if (observation_count > 1) {
            double mean = total_elpd_loo / static_cast<double>(observation_count);
            double sum_squares = 0.0;
            for (double value : pointwise_elpd_loo) {
                double difference = value - mean;
                sum_squares += difference * difference;
            }
            double sample_variance = sum_squares / static_cast<double>(observation_count - 1);
            standard_error =
                2.0 * std::sqrt(static_cast<double>(observation_count) * sample_variance);
        }

        pareto_k_ = std::move(pareto_k);
        pointwise_elpd_loo_ = std::move(pointwise_elpd_loo);
        looic_ = -2.0 * total_elpd_loo;
        loo_pd_ = total_lppd - total_elpd_loo;
        looic_se_ = standard_error;
    }

    // Computes the generalized-Pareto tail length used by R `loo` for independent draws
    // (C# `ComputeParetoTailLength`, C# 1715-1725).
    static int compute_pareto_tail_length(int draw_count) {
        if (draw_count <= 1) return 0;

        int tail_length = static_cast<int>(std::ceil(
            std::min(0.2 * draw_count, 3.0 * std::sqrt(static_cast<double>(draw_count)))));
        return std::min(tail_length, draw_count - 1);
    }

    // Applies Pareto smoothing to log importance ratios in place (C# `ParetoSmoothWeights`,
    // C# 1740-1799). Matches the deterministic R `loo` 2.10.0 algorithm: ratios are shifted by
    // their maximum, the cutoff precedes the fitted tail, positive excesses are fit with the
    // Zhang-Stephens bounded fixed-grid estimator, expected order statistics replace the ordered
    // tail, and final ratios are truncated at the largest raw ratio.
    static double pareto_smooth_weights(std::vector<double>& log_weights, int tail_length) {
        std::size_t sample_count = log_weights.size();
        if (sample_count == 0) return kNaN;

        // Match C# Enumerable.Max(double[]): maximum over non-NaN entries, or NaN if all NaN.
        double raw_maximum = kNaN;
        bool have_non_nan = false;
        for (double w : log_weights) {
            if (std::isnan(w)) continue;
            if (!have_non_nan || w > raw_maximum) {
                raw_maximum = w;
                have_non_nan = true;
            }
        }
        for (std::size_t index = 0; index < sample_count; ++index) log_weights[index] -= raw_maximum;

        double pareto_k = std::numeric_limits<double>::infinity();
        if (tail_length >= 5 && tail_length < static_cast<int>(sample_count)) {
            std::vector<std::size_t> ordered_indices(sample_count);
            std::iota(ordered_indices.begin(), ordered_indices.end(), std::size_t{0});
            std::stable_sort(ordered_indices.begin(), ordered_indices.end(),
                             [&log_weights](std::size_t a, std::size_t b) {
                                 return corehydro::numerics::nan_safe_less(log_weights[a],
                                                                           log_weights[b]);
                             });
            std::vector<double> ordered_log_weights(sample_count);
            for (std::size_t idx = 0; idx < sample_count; ++idx) {
                ordered_log_weights[idx] = log_weights[ordered_indices[idx]];
            }

            std::size_t tail_len = static_cast<std::size_t>(tail_length);
            std::size_t tail_start = sample_count - tail_len;
            double smallest_tail = ordered_log_weights[tail_start];
            double largest_tail = ordered_log_weights[sample_count - 1];

            if (std::fabs(largest_tail - smallest_tail) >= 2.2204460492503131e-18) {
                double cutoff = ordered_log_weights[tail_start - 1];
                double exponential_cutoff = std::exp(cutoff);
                std::vector<double> excesses(tail_len);
                for (std::size_t tail_index = 0; tail_index < tail_len; ++tail_index) {
                    excesses[tail_index] =
                        std::exp(ordered_log_weights[tail_start + tail_index]) - exponential_cutoff;
                }

                auto [fitted_k, scale] = fit_generalized_pareto_tail(excesses);
                pareto_k = fitted_k;
                if (corehydro::numerics::is_finite(pareto_k)) {
                    for (std::size_t tail_index = 0; tail_index < tail_len; ++tail_index) {
                        double probability =
                            (static_cast<double>(tail_index) + 0.5) / static_cast<double>(tail_len);
                        double quantile = generalized_pareto_quantile(probability, scale, pareto_k);
                        ordered_log_weights[tail_start + tail_index] =
                            std::log(quantile + exponential_cutoff);
                    }

                    for (std::size_t tail_index = tail_start; tail_index < sample_count;
                         ++tail_index) {
                        log_weights[ordered_indices[tail_index]] = ordered_log_weights[tail_index];
                    }
                }
            }
        }

        for (std::size_t index = 0; index < sample_count; ++index) {
            if (log_weights[index] > 0.0) log_weights[index] = 0.0;
            log_weights[index] += raw_maximum;
        }

        return pareto_k;
    }

    // Fits a zero-location generalized Pareto distribution with the bounded fixed-grid
    // estimator (C# `FitGeneralizedParetoTail`, C# 1811-1869), matching `posterior::gpdfit`
    // 1.7.0 with weakly informative prior shrinkage enabled.
    static std::pair<double, double> fit_generalized_pareto_tail(
        const std::vector<double>& ordered_excesses) {
        int sample_count = static_cast<int>(ordered_excesses.size());
        int grid_count =
            30 + static_cast<int>(std::floor(std::sqrt(static_cast<double>(sample_count))));
        int quarter_index =
            static_cast<int>(std::floor(static_cast<double>(sample_count) / 4.0 + 0.5)) - 1;
        quarter_index = std::max(0, std::min(quarter_index, sample_count - 1));
        double reference_excess = ordered_excesses[static_cast<std::size_t>(quarter_index)];
        double maximum_excess = ordered_excesses[static_cast<std::size_t>(sample_count - 1)];

        // A degenerate tail (tied lower quartile or no positive excess) has no usable GPD fit.
        // Report the shape as +Inf, matching R loo so the observation is counted as unreliable.
        if (!(reference_excess > ordered_excesses[0]) || !(maximum_excess > 0.0)) {
            return {std::numeric_limits<double>::infinity(), kNaN};
        }

        constexpr double prior = 3.0;
        std::vector<double> theta(static_cast<std::size_t>(grid_count));
        std::vector<double> log_posterior(static_cast<std::size_t>(grid_count));
        for (int grid_index = 0; grid_index < grid_count; ++grid_index) {
            std::size_t gi = static_cast<std::size_t>(grid_index);
            double grid_position = static_cast<double>(grid_index) + 1.0;
            theta[gi] =
                1.0 / maximum_excess +
                (1.0 - std::sqrt(static_cast<double>(grid_count) / (grid_position - 0.5))) /
                    (prior * reference_excess);

            double shape_at_grid_point = 0.0;
            for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
                shape_at_grid_point += corehydro::numerics::log1p(
                    -theta[gi] * ordered_excesses[static_cast<std::size_t>(sample_index)]);
            }
            shape_at_grid_point /= static_cast<double>(sample_count);

            log_posterior[gi] = static_cast<double>(sample_count) *
                                (std::log(-theta[gi] / shape_at_grid_point) -
                                 shape_at_grid_point - 1.0);
        }

        double log_normalizer = corehydro::numerics::log_sum_exp(log_posterior);
        double theta_estimate = 0.0;
        for (int grid_index = 0; grid_index < grid_count; ++grid_index) {
            std::size_t gi = static_cast<std::size_t>(grid_index);
            theta_estimate += theta[gi] * std::exp(log_posterior[gi] - log_normalizer);
        }

        double shape_estimate = 0.0;
        for (int sample_index = 0; sample_index < sample_count; ++sample_index) {
            shape_estimate += corehydro::numerics::log1p(
                -theta_estimate * ordered_excesses[static_cast<std::size_t>(sample_index)]);
        }
        shape_estimate /= static_cast<double>(sample_count);
        double scale_estimate = -shape_estimate / theta_estimate;
        shape_estimate = (shape_estimate * static_cast<double>(sample_count) + 5.0) /
                         (static_cast<double>(sample_count) + 10.0);

        if (std::isnan(shape_estimate)) {
            return {std::numeric_limits<double>::infinity(), kNaN};
        }

        return {shape_estimate, scale_estimate};
    }

    // Evaluates the zero-location generalized-Pareto quantile function
    // (C# `GeneralizedParetoQuantile`, C# 1878-1888).
    static double generalized_pareto_quantile(double probability, double scale, double shape) {
        if (std::isnan(scale) || scale <= 0.0) return kNaN;

        double log_survival = corehydro::numerics::log1p(-probability);
        if (shape == 0.0) return -scale * log_survival;

        return scale * exponential_minus_one(-shape * log_survival) / shape;
    }

    // Evaluates exp(x) - 1 accurately near zero via a 5th-order Taylor polynomial
    // (C# `ExponentialMinusOne`, C# 1895-1906).
    static double exponential_minus_one(double value) {
        if (std::fabs(value) > 1e-5) return std::exp(value) - 1.0;

        double value_squared = value * value;
        return value + 0.5 * value_squared + value_squared * value / 6.0 +
               value_squared * value_squared / 24.0 +
               value_squared * value_squared * value / 120.0;
    }

    // Computes the sample-size-dependent Pareto-k reliability threshold used by R `loo`:
    // min(1 - 1 / log10(S), 0.7), or NaN when fewer than 11 draws are retained
    // (C# `ComputeParetoDiagnosticThreshold`, C# 2096-2102).
    static double compute_pareto_diagnostic_threshold(int draw_count) {
        if (draw_count <= kMinimumDrawsForParetoDiagnosticThreshold - 1) return kNaN;
        return std::min(1.0 - 1.0 / std::log10(static_cast<double>(draw_count)), 0.7);
    }

    corehydro::models::ModelBase& model_;
    SamplerType type_ = SamplerType::DEMCzs;

    // General settings.
    int number_of_chains_ = 4;
    int thinning_interval_ = 20;
    int warmup_iterations_ = 1500;
    int iterations_ = 3000;
    int prng_seed_ = 12345;
    int initial_iterations_ = 300;
    bool use_simulation_defaults_ = true;

    // Advanced settings.
    bool use_advanced_simulation_defaults_ = true;

    // DEMCz / DEMCzs.
    double jump_ = 1.0;
    double jump_threshold_ = 0.1;
    double snooker_threshold_ = 0.1;
    double noise_ = 1e-12;

    // ARWMH.
    double scale_ = 2.38 * 2.38;
    double beta_ = 0.05;

    // NUTS.
    int max_tree_depth_ = 10;

    // Output settings.
    double credible_interval_width_ = 0.9;
    int output_length_ = 10000;
    PointEstimateType point_estimator_ = PointEstimateType::PosteriorMean;

    bool is_estimated_ = false;

    std::unique_ptr<MCMCSampler> sampler_;
    std::optional<MCMCResults> results_;

    // Information criteria (C# fields backing the properties at C# ~404-489).
    // PSIS fields are mutable so `compute_influence_diagnostics() const` can lazily populate
    // them when `set_custom_mcmc_results(..., skip_information_criteria=true)` omitted them.
    double dic_ = kNaN;
    double waic_ = kNaN;
    double waic_pd_ = kNaN;
    mutable double looic_ = kNaN;
    mutable double loo_pd_ = kNaN;
    mutable double looic_se_ = kNaN;
    mutable std::vector<double> pareto_k_;
    mutable std::vector<double> pointwise_elpd_loo_;
};

}  // namespace corehydro::estimation
