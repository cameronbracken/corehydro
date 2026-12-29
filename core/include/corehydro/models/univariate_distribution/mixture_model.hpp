// ported from: src/RMC.BestFit/Models/UnivariateDistribution/MixtureModel.cs @ 0d478ef
//
// Mixture model for univariate distributions, with optional zero inflation (positive-hurdle
// atom at exact zero): a finite mixture of 1-3 component distributions wrapped around the
// ported Numerics `Mixture` (numerics/distributions/mixture.hpp), with Bayesian priors on
// parameters and a single quantile prior, a fixed zero-inflated atom from exact zeros with
// continuous components conditioned on positive values, and an internal Expectation-Maximization
// fitter (independent K-1 coordinates + NelderMead M-step + exact-only Numerics MLE fast path)
// for approximate MLE. Derives from `UnivariateDistributionModelBase` (DataFrame owner,
// Jeffreys toggle, IQuantilePriors state) and implements `ISimulatable<std::vector<double>>`
// (C# ISimulatable<double[]>) and `IUnivariateModel`.
//
// Nullability mapping:
//   - C# `Mixture?` is genuinely nullable ("Mixture = null" is a tested state), so the
//     wrapped distribution is a `std::unique_ptr<Mixture>` with nullptr == C# null;
//     `mixture()` returns the raw pointer (IUnivariateModel's `distribution()` convention).
//   - C# `DataFrame = null` maps to the base's never-set optional (see the base header).
//
// Full-K public contract vs K-1 estimation/sampling coordinates (BestFit v2.0.1):
//   - Public model methods (`log_likelihood`, `data_log_likelihood`, `prior_log_likelihood`,
//     `pointwise_*`, `set_parameter_values`) take the full-K public vector (K physical weights
//     for K > 1, 0 weights for K == 1) and NEVER mutate the caller's vector.
//   - `is_sampled_weight_vector_length`, `try_get_physical_parameters`, `get_physical_parameters`,
//     `sampling_log_likelihood`, and `create_distribution` bridge the identified K-1 sampling
//     coordinates (used by BayesianAnalysis, Diagnostics, and MixtureAnalysis) to the full-K
//     public vector, including the 1e-12 simplex-boundary clamp on the derived final weight.
//   - `expectation_maximization` runs internally in independent K-1 weight coordinates
//     (`expectation_maximization_independent`), computes the Hessian on the data log-likelihood,
//     and expands the result and covariance back to the public full-K coordinates via
//     `J * Sigma_u * J'`. Because the ported Numerics `Mixture` keeps `mle()` private and does
//     not expose `Iterations`, the exact-only fast path transcribes `Numerics::Mixture::MLE`
//     (including `MixtureLogWeights.Normalize`) verbatim inside `run_numerics_exact_em` to match
//     C# `model.MLE(...)` and `model.Iterations` bit-for-bit.
//
// Clone(): C# aliases the DataFrame into `new MixtureModel(DataFrame, Mixture!)`; the
// value-typed move-only C++ frame is DEEP-COPIED instead, and a model with no frame cannot be
// cloned (std::invalid_argument). Zero-inflation re-sync follows C# literally on the model's
// `is_zero_inflated_` flag and copies `default_parameter_initialization_error_` so cloning a
// valid zero-inflated log-family model does not retain a transient ctor-time error.
//
// SKIPPED (project-wide deferrals): the XElement ctor and ToXElement -- XML serialization;
// INotifyPropertyChanged / RaisePropertyChange / event (un)subscription; the
// [Category]/[DisplayName]/[Description]/[Browsable] attributes. The C#
// DataFrame_PropertyChanged handler ports as the explicit-invalidation
// data_frame_property_changed() override.
//
// EXCEPTION-TYPE MAPPING for THIS file: C# ArgumentNullException/ArgumentException ->
// std::invalid_argument; ArgumentOutOfRangeException -> std::out_of_range;
// InvalidOperationException -> std::runtime_error.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/estimation/numerical_diff.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/i_univariate_model.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/quantile_prior.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/support/subscript_formatter.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/univariate_distribution/base/univariate_distribution_model_base.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_factory.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/integration/integration.hpp"
#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"  // defines Matrix::inverse()
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models {

class MixtureModel : public UnivariateDistributionModelBase,
                     public ISimulatable<std::vector<double>>,
                     public IUnivariateModel {
   public:
    using DistributionBase = numerics::distributions::UnivariateDistributionBase;
    using DistributionType = numerics::distributions::UnivariateDistributionType;
    using Mixture = numerics::distributions::Mixture;
    using Matrix = numerics::math::linalg::Matrix;

    // --- Construction (C# region, lines 36-159) --------------------------------------------

    // C# parameterless ctor (line 42): default Normal-Normal mixture and a single quantile
    // prior.
    MixtureModel() {
        use_single_quantile_ = true;
        set_default_mixture({DistributionType::Normal, DistributionType::Normal});
    }

    // C# `MixtureModel(DataFrame, Mixture)` (line 53). The C# clones the passed
    // distribution; so does this (the argument stays untouched).
    MixtureModel(DataFrame data_frame, const Mixture& distribution) {
        use_single_quantile_ = true;
        set_mixture(clone_mixture(distribution));
        set_data_frame(std::move(data_frame));
    }

    // C# `MixtureModel(DataFrame, List<UnivariateDistributionBase>, bool)` (line 69): uses
    // the user-provided component distributions directly (ownership transfers) with equal
    // weights. Throws std::invalid_argument (C# ArgumentException) on an empty list --
    // AFTER the DataFrame/IsZeroInflated assignments, matching the C# statement order.
    MixtureModel(DataFrame data_frame,
                 std::vector<std::unique_ptr<DistributionBase>> distributions,
                 bool is_zero_inflated = false) {
        use_single_quantile_ = true;
        set_data_frame(std::move(data_frame));
        set_is_zero_inflated(is_zero_inflated);

        if (distributions.empty())
            throw std::invalid_argument("At least one component distribution is required.");

        std::size_t k = distributions.size();
        std::vector<double> weights(k, 1.0 / static_cast<double>(k));

        // Use the user-provided distributions directly.
        set_mixture(std::make_unique<Mixture>(std::move(weights), std::move(distributions)));
    }

    // C# `MixtureModel(DataFrame, List<UnivariateDistributionType>, bool)` (line 94):
    // component distribution types with equal initial weights.
    MixtureModel(DataFrame data_frame, const std::vector<DistributionType>& distribution_types,
                 bool is_zero_inflated = false) {
        use_single_quantile_ = true;
        set_data_frame(std::move(data_frame));
        set_is_zero_inflated(is_zero_inflated);
        set_default_mixture(distribution_types);
    }

    // SKIPPED: the XElement ctor (C# line 108) -- XML serialization is a project-wide
    // deferral.

    // Move-only, like the base (deep copies go through clone()).
    MixtureModel(MixtureModel&&) = default;
    MixtureModel& operator=(MixtureModel&&) = default;

    // --- Members (C# region, lines 161-341) ------------------------------------------------

    // C# `IsSupportedDistributionType` (line 190): the 15-family whitelist (the C#
    // _supportedDistributionTypes HashSet, line 166).
    static bool is_supported_distribution_type(DistributionType distribution_type) {
        switch (distribution_type) {
            case DistributionType::Exponential:
            case DistributionType::GammaDistribution:
            case DistributionType::GeneralizedExtremeValue:
            case DistributionType::GeneralizedLogistic:
            case DistributionType::GeneralizedNormal:
            case DistributionType::GeneralizedPareto:
            case DistributionType::Gumbel:
            case DistributionType::KappaFour:
            case DistributionType::LnNormal:
            case DistributionType::Logistic:
            case DistributionType::LogNormal:
            case DistributionType::LogPearsonTypeIII:
            case DistributionType::Normal:
            case DistributionType::PearsonTypeIII:
            case DistributionType::Weibull:
                return true;
            default:
                return false;
        }
    }

    // C# `DataFrame` override (line 201): store, reprocess thresholds at the model boundary,
    // sync the wrapped mixture's ZeroWeight from exact zeros only, then SetDefaultParameters
    // when UseDefaultFlatPriors.
    void set_data_frame(DataFrame data_frame) override {
        data_frame_ = std::move(data_frame);
        data_frame_->process_threshold_series();

        if (mixture_ != nullptr) {
            if (is_zero_inflated_) {
                mixture_->set_zero_weight(get_exact_zero_weight());
            } else {
                mixture_->set_zero_weight(0.0);
            }
        }

        if (use_default_flat_priors()) set_default_parameters();
    }

    // IUnivariateModel's data_frame() accessors.
    DataFrame& data_frame() override { return *data_frame_; }
    const DataFrame& data_frame() const override { return *data_frame_; }

    // C# `Mixture` property (line 244; nullable -- nullptr == C# null).
    bool has_mixture() const { return mixture_ != nullptr; }
    Mixture* mixture() { return mixture_.get(); }
    const Mixture* mixture() const { return mixture_.get(); }

    // C# setter (line 247): assign, sync IsZeroInflated/ZeroWeight onto the wrapped
    // distribution, then SetDefaultParameters + SetDefaultQuantilePriors (unconditionally).
    void set_mixture(std::unique_ptr<Mixture> mixture) {
        mixture_ = std::move(mixture);

        if (mixture_ != nullptr) {
            mixture_->set_is_zero_inflated(is_zero_inflated_);
            if (is_zero_inflated_) {
                mixture_->set_zero_weight(has_data_frame() ? get_exact_zero_weight() : 0.0);
            } else {
                mixture_->set_zero_weight(0.0);
            }
        }

        set_default_parameters();
        set_default_quantile_priors();
    }

    // C# `IUnivariateModel.Distribution` explicit implementation (line 271): the wrapped
    // mixture, or nullptr when not set. Non-owning.
    const DistributionBase* distribution() const override { return mixture_.get(); }

    // C# `IsNonstationary => false` (line 278): mixture component distributions are treated
    // as stationary within this model.
    bool is_nonstationary() const override { return false; }

    // C# `IsZeroInflated` (line 287): whether a fixed atom is assigned to exact observations
    // equal to zero. The setter propagates to the Numerics Mixture and resets defaults.
    bool is_zero_inflated() const { return is_zero_inflated_; }
    void set_is_zero_inflated(bool value) {
        if (is_zero_inflated_ == value) return;
        is_zero_inflated_ = value;

        if (mixture_ != nullptr) {
            mixture_->set_is_zero_inflated(is_zero_inflated_);
            if (is_zero_inflated_) {
                mixture_->set_zero_weight(has_data_frame() ? get_exact_zero_weight() : 0.0);
            } else {
                mixture_->set_zero_weight(0.0);
            }
        }

        if (use_default_flat_priors_) set_default_parameters();
    }

    // C# `UseSingleQuantile` override (line 324): the mixture model supports only a single
    // quantile prior; attempts to disable are ignored.
    bool use_single_quantile() const override { return true; }
    void set_use_single_quantile(bool value) override {
        // Mixture model is restricted to a single quantile prior.
        if (!value) return;

        if (!use_single_quantile_) {
            use_single_quantile_ = true;
            set_default_quantile_priors();
        }
    }

    // --- K-1 / full-K coordinate bridge (BestFit v2.0.1, C# lines 494-657) -----------------

    // C# `IsSampledWeightVectorLength(int length)` (line 494): true when K > 1 and `length`
    // matches the K-1 free-weight + component-parameter length. Always false for K <= 1.
    bool is_sampled_weight_vector_length(int length) const {
        if (mixture_ == nullptr || mixture_->component_count() <= 1) return false;

        int free_weight_count = get_free_weight_count(*mixture_);
        int distribution_parameter_count = total_component_parameter_count(*mixture_);
        return length == free_weight_count + distribution_parameter_count;
    }

    // C# `TryGetPhysicalParameters(IList<double>, out double[])` (line 530): expands a K-1
    // sampled vector or passes through a full-K public vector unchanged (never mutating the
    // caller). Consults `is_sampled_weight_vector_length` only to choose output shape after
    // expansion succeeds so single-component models without a populated DataFrame still accept
    // a length-D vector.
    bool try_get_physical_parameters(const std::vector<double>& parameters,
                                     std::vector<double>& physical_parameters) const {
        physical_parameters.clear();
        if (mixture_ == nullptr) return false;

        if (static_cast<int>(parameters.size()) == number_of_parameters()) {
            physical_parameters = parameters;
            return true;
        }

        std::vector<double> numerics_parameters;
        if (!try_expand_independent_parameters(parameters, numerics_parameters)) return false;

        if (is_sampled_weight_vector_length(static_cast<int>(parameters.size()))) {
            physical_parameters = std::move(numerics_parameters);
        } else {
            physical_parameters.assign(numerics_parameters.begin() + 1,
                                       numerics_parameters.end());
        }
        return true;
    }

    // C# `internal GetPhysicalParameters(IList<double>)` (line 557): throwing wrapper around
    // `try_get_physical_parameters`.
    std::vector<double> get_physical_parameters(const std::vector<double>& parameters) const {
        std::vector<double> physical_parameters;
        if (!try_get_physical_parameters(parameters, physical_parameters)) {
            throw std::out_of_range(
                "The stored mixture parameters do not match the K-1 sampled or full-K public "
                "parameterization.");
        }
        return physical_parameters;
    }

    // C# `internal SamplingLogLikelihood(double[])` (line 579): evaluates the full mixture
    // posterior from the identified K-1 sampling coordinates, inserting the derived final
    // weight before invoking `log_likelihood` so every weight prior remains active.
    double sampling_log_likelihood(const std::vector<double>& parameters) const {
        std::vector<double> numerics_parameters;
        if (!try_expand_independent_parameters(parameters, numerics_parameters))
            return -std::numeric_limits<double>::infinity();

        std::vector<double> public_parameters;
        if (mixture_->component_count() > 1) {
            public_parameters = std::move(numerics_parameters);
        } else {
            public_parameters.assign(numerics_parameters.begin() + 1,
                                     numerics_parameters.end());
        }
        return log_likelihood(public_parameters);
    }

    // C# `internal CreateDistribution(IList<double>)` (line 647): reconstructs a validated
    // Numerics Mixture from a K-1 stored or full-K public vector without mutating the caller.
    std::unique_ptr<Mixture> create_distribution(const std::vector<double>& parameters) const {
        std::vector<double> physical_parameters;
        std::unique_ptr<Mixture> distribution;
        if (!try_get_physical_parameters(parameters, physical_parameters) ||
            !try_create_distribution(physical_parameters, distribution)) {
            throw std::out_of_range(
                "The mixture proposal is outside the feasible physical simplex or contains "
                "invalid component parameters.");
        }
        return distribution;
    }

    // --- Methods (C# region, lines 344-2020) -----------------------------------------------

    // C# `SetDefaultMixture(IList<UnivariateDistributionType>)` (line 769): equal weights
    // (last weight closes the sum to exactly one), factory-constructed components.
    void set_default_mixture(const std::vector<DistributionType>& distribution_types) {
        if (distribution_types.empty())
            throw std::invalid_argument("At least one distribution type is required.");

        std::vector<double> weights;
        std::vector<std::unique_ptr<DistributionBase>> distributions;
        double w = 1.0 / static_cast<double>(distribution_types.size());
        double sum = 0.0;

        for (std::size_t i = 0; i < distribution_types.size(); ++i) {
            if (i != distribution_types.size() - 1) {
                sum += w;
                weights.push_back(w);
            } else {
                // Ensure exact sum of weights is one.
                weights.push_back(1.0 - sum);
            }

            // C# UnivariateDistributionFactory.CreateDistribution (no whitelist check here;
            // Validate() reports unsupported component types).
            distributions.push_back(
                numerics::distributions::create_distribution(distribution_types[i]));
        }

        set_mixture(std::make_unique<Mixture>(std::move(weights), std::move(distributions)));
    }

    // C# `SetDefaultParameters` override (line 803): validates sample constraints across all
    // components BEFORE clearing `parameters_` (deferring sample-validation errors to
    // `validate()` while preserving current editable parameters). Weight parameters carry
    // bounds `[0, component_mass]` and `Uniform(0, component_mass)` prior where
    // `component_mass = is_zero_inflated ? 1 - zero_weight : 1`; skipped when K == 1.
    void set_default_parameters() override {
        default_parameter_initialization_error_.clear();

        struct ComponentConstraints {
            std::vector<double> initials;
            std::vector<double> lowers;
            std::vector<double> uppers;
        };
        std::vector<ComponentConstraints> initialization_constraints;

        if (mixture_ != nullptr && has_data_frame() && data_frame().validate().is_valid &&
            mixture_->component_count() > 0) {
            std::vector<double> initialization_sample = get_component_initialization_sample();
            initialization_constraints.reserve(
                static_cast<std::size_t>(mixture_->component_count()));
            for (int i = 0; i < mixture_->component_count(); ++i) {
                ComponentConstraints c;
                if (!try_get_default_parameter_constraints(
                        mixture_->component(i), initialization_sample, c.initials, c.lowers,
                        c.uppers, default_parameter_initialization_error_)) {
                    // Keep the current editable parameters; Validate reports why automatic
                    // defaults are unavailable.
                    return;
                }
                initialization_constraints.push_back(std::move(c));
            }
        }

        parameters_.clear();

        if (mixture_ == nullptr || !has_data_frame() || !data_frame().validate().is_valid ||
            mixture_->component_count() == 0) {
            return;
        }

        int component_count = mixture_->component_count();
        int public_weight_count = get_public_weight_count(*mixture_);
        double component_mass = get_component_mass();
        double initial_weight = component_mass / static_cast<double>(component_count);
        for (int i = 0; i < public_weight_count; ++i) {
            parameters_.emplace_back(
                "", "Weight (w" + to_subscript(i + 1) + ")", initial_weight, 0.0, component_mass,
                std::make_unique<numerics::distributions::Uniform>(0.0, component_mass));
        }

        for (int i = 0; i < component_count; ++i) {
            const DistributionBase& component = mixture_->component(i);
            const ComponentConstraints& constraints =
                initialization_constraints[static_cast<std::size_t>(i)];
            std::vector<std::string> names = component.parameter_names();

            for (int j = 0; j < component.number_of_parameters(); ++j) {
                std::size_t sj = static_cast<std::size_t>(j);
                std::string name = sj < names.size() ? names[sj] : "";
                parameters_.emplace_back(
                    "D" + std::to_string(i + 1), std::move(name), constraints.initials[sj],
                    constraints.lowers[sj], constraints.uppers[sj],
                    std::make_unique<numerics::distributions::Uniform>(constraints.lowers[sj],
                                                                       constraints.uppers[sj]),
                    /*is_positive=*/constraints.lowers[sj] == numerics::kDoubleMachineEpsilon);
            }
        }
    }

    // C# `SetDefaultQuantilePriors` override (line 885): disabled -> clear both lists;
    // enabled -> exactly ONE LnNormal prior at alpha = 0.1 with mu = Round(InverseCDF(1 -
    // alpha), 2), sigma = Round(0.15 * mu, 2). Ends with ProcessQuantilePriors().
    void set_default_quantile_priors() override {
        if (mixture_ == nullptr) return;

        if (!enable_quantile_priors()) {
            quantile_priors_.clear();
            quantile_priors_true_.clear();
            return;
        }

        std::vector<QuantilePrior> priors;
        const std::size_t q_count = 1;  // mixture model uses single quantile prior

        if (quantile_priors_.size() >= 1) {
            priors = quantile_priors_;

            while (priors.size() > q_count) priors.pop_back();

            while (priors.size() < q_count) {
                priors.emplace_back(priors.back().alpha() / 10.0,
                                    std::make_unique<numerics::distributions::LnNormal>());
                double mu =
                    round_half_even_2(mixture_->inverse_cdf(1.0 - priors.back().alpha()));
                double sigma = round_half_even_2(mu * 0.15);
                priors.back().distribution().set_parameters({mu, sigma});
            }
        } else {
            for (std::size_t i = 1; i <= q_count; ++i) {
                priors.emplace_back(std::pow(10.0, -static_cast<double>(i)),
                                    std::make_unique<numerics::distributions::LnNormal>());
                double mu =
                    round_half_even_2(mixture_->inverse_cdf(1.0 - priors[i - 1].alpha()));
                double sigma = round_half_even_2(mu * 0.15);
                priors[i - 1].distribution().set_parameters({mu, sigma});
            }
        }

        quantile_priors_ = std::move(priors);
        process_quantile_priors();
    }

    // C# `ProcessQuantilePriors` override (line 946): the single prior is cloned through.
    void process_quantile_priors() override {
        quantile_priors_true_.clear();

        if (quantile_priors_.size() == 1) {
            quantile_priors_true_.push_back(quantile_priors_[0].clone());
            return;
        }

        if (!use_single_quantile() && mixture_ != nullptr &&
            static_cast<int>(quantile_priors_.size()) == mixture_->number_of_parameters()) {
            quantile_priors_true_.push_back(quantile_priors_[0].clone());

            for (std::size_t i = 1; i < quantile_priors_.size(); ++i) {
                double mu_diff = quantile_priors_[i].distribution().mean() -
                                 quantile_priors_[i - 1].distribution().mean();
                double sigma_diff = std::sqrt(quantile_priors_[i].distribution().variance() +
                                              quantile_priors_[i - 1].distribution().variance());

                auto gamma_dist = std::make_unique<numerics::distributions::GammaDistribution>();
                gamma_dist->set_parameters(
                    gamma_dist->parameters_from_moments({mu_diff, sigma_diff}));

                quantile_priors_true_.emplace_back(quantile_priors_[i].alpha(),
                                                   std::move(gamma_dist));
            }
        }
    }

    // C# `ExpectationMaximization(out parameters, out covariance, out iterations,
    // maxIterations = 1000, tolerance = 1E-8)` (line 1229): runs EM in the identified K-1
    // coordinate system (`expectation_maximization_independent`), then restores the public
    // full-K parameter vector and singular full-K covariance (`J * Sigma_u * J'`).
    void expectation_maximization(std::vector<double>& parameters, Matrix& covariance,
                                  int& iterations, int max_iterations = 1000,
                                  double tolerance = 1E-8) const {
        std::vector<double> estimation_parameters;
        Matrix estimation_covariance(0, 0);
        expectation_maximization_independent(estimation_parameters, estimation_covariance,
                                             iterations, max_iterations, tolerance);

        if (estimation_parameters.empty()) {
            parameters.clear();
            covariance = Matrix(0, 0);
            return;
        }

        parameters = to_full_parameter_vector(estimation_parameters);
        covariance = to_public_covariance(estimation_covariance, parameters);
    }

    // C# `LogLikelihood` override (line 1499): data likelihood (early -inf), plus prior,
    // then the finite collapse.
    double log_likelihood(std::vector<double>& parameters) const override {
        double data_log_lh = data_log_likelihood(parameters);
        if (!numerics::is_finite(data_log_lh)) return -std::numeric_limits<double>::infinity();

        double prior_log_lh = prior_log_likelihood(parameters);
        double log_lh = data_log_lh + prior_log_lh;

        return numerics::is_finite(log_lh) ? log_lh
                                           : -std::numeric_limits<double>::infinity();
    }

    // C# `DataLogLikelihood` override (line 1516): validates & constructs a working Mixture
    // without mutating `parameters`, then evaluates the full censored likelihood.
    double data_log_likelihood(std::vector<double>& parameters) const override {
        std::unique_ptr<Mixture> model;
        if (mixture_ == nullptr || !has_data_frame() ||
            !try_create_distribution(parameters, model)) {
            return -std::numeric_limits<double>::infinity();
        }
        return evaluate_data_log_likelihood(*model);
    }

    // C# `PointwiseDataLogLikelihood` override (line 1528): one entry per observation;
    // returns `count` entries of -inf when the model is unconfigured or the proposal is
    // invalid.
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::unique_ptr<Mixture> model;
        if (mixture_ == nullptr || !has_data_frame() ||
            !try_create_distribution(parameters, model)) {
            std::size_t count = 0;
            if (has_data_frame()) {
                count += data_frame().exact_series().count();
                count += data_frame().uncertain_series().count();
                count += data_frame().interval_series().count();
                count += data_frame().threshold_series().count();
            }
            return std::vector<double>(count, neg_inf);
        }

        std::vector<double> result;
        const DataFrame& df = data_frame();

        // Exact Data.
        for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
            const ExactData& data = df.exact_series()[i];
            double ll = (model->is_zero_inflated() && data.value() < 0.0)
                            ? neg_inf
                            : (!data.is_low_outlier()
                                   ? model->log_likelihood(data.value())
                                   : model->log_likelihood_left_censored(
                                         df.low_outlier_threshold(), 1));
            result.push_back(ll);
        }

        // Uncertain Data.
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i) {
            double probability =
                uncertain_observation_probability(*model, df.uncertain_series()[i].distribution());
            result.push_back(probability > 0.0 ? std::log(probability) : neg_inf);
        }

        // Interval Data.
        for (std::size_t i = 0; i < df.interval_series().count(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            result.push_back(
                model->log_likelihood_intervals(data.lower_value(), data.upper_value()));
        }

        // Threshold Data: combine left and right censored contributions for this threshold.
        for (std::size_t i = 0; i < df.threshold_series().count(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            double ll = 0.0;
            if (data.number_below() > 0)
                ll += model->log_likelihood_left_censored(data.value(), data.number_below());
            if (data.number_above() > 0)
                ll += model->log_likelihood_right_censored(data.value(), data.number_above());
            result.push_back(ll);
        }

        return result;
    }

    // C# `PointwiseDataLogLikelihoodComponents` override (line 1574).
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        std::vector<DataComponent> result;
        std::unique_ptr<Mixture> model;
        if (mixture_ == nullptr || !has_data_frame() ||
            !try_create_distribution(parameters, model)) {
            return result;
        }

        const double neg_inf = -std::numeric_limits<double>::infinity();
        int idx = 0;
        const DataFrame& df = data_frame();

        // Exact Data.
        for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
            const ExactData& data = df.exact_series()[i];
            double value = data.is_low_outlier() ? df.low_outlier_threshold() : data.value();
            double log_lh = (model->is_zero_inflated() && data.value() < 0.0)
                                ? neg_inf
                                : (!data.is_low_outlier()
                                       ? model->log_likelihood(data.value())
                                       : model->log_likelihood_left_censored(
                                             df.low_outlier_threshold(), 1));

            result.emplace_back(idx++, log_lh, value, DataComponentType::Exact, 1,
                                std::to_string(data.index()));
        }

        // Uncertain Data.
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i) {
            const UncertainData& data = df.uncertain_series()[i];
            double probability = uncertain_observation_probability(*model, data.distribution());
            double log_lh = probability > 0.0 ? std::log(probability) : neg_inf;
            result.emplace_back(idx++, log_lh, data.distribution().mean(),
                                DataComponentType::Uncertain, 1, std::to_string(data.index()));
        }

        // Interval Data.
        for (std::size_t i = 0; i < df.interval_series().count(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            double log_lh =
                model->log_likelihood_intervals(data.lower_value(), data.upper_value());
            double midpoint = (data.lower_value() + data.upper_value()) / 2.0;

            result.emplace_back(idx++, log_lh, midpoint, DataComponentType::Interval, 1,
                                std::to_string(data.index()));
        }

        // Threshold Data.
        for (std::size_t i = 0; i < df.threshold_series().count(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            double ll = 0.0;
            if (data.number_below() > 0)
                ll += model->log_likelihood_left_censored(data.value(), data.number_below());
            if (data.number_above() > 0)
                ll += model->log_likelihood_right_censored(data.value(), data.number_above());

            int total_count = data.number_below() + data.number_above();
            result.emplace_back(idx++, ll, data.value(), DataComponentType::LeftCensored,
                                total_count, "Threshold " + std::to_string(i + 1));
        }

        return result;
    }

    // C# `PriorLogLikelihood` override (line 1627): validates proposal via
    // `try_create_distribution`, evaluates parameter priors on the unmutated proposal, adds
    // Jeffreys 1/scale terms and single quantile prior, and clamps non-finite totals to -inf.
    double prior_log_likelihood(std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::unique_ptr<Mixture> model;
        if (mixture_ == nullptr || !try_create_distribution(parameters, model)) {
            return neg_inf;
        }
        if (parameters_.size() > parameters.size()) return neg_inf;

        double log_lh = 0.0;

        // Parameter Priors.
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            log_lh += parameters_[i].prior_distribution().log_pdf(parameters[i]);
        }

        // Jeffreys rule on scale parameters for each component.
        int component_count = model->component_count();
        if (use_jeffreys_rule_for_scale()) {
            for (int i = 0; i < component_count; ++i) {
                double scale;
                if (!try_get_jeffreys_scale_parameter(model->component(i), scale)) continue;

                if (scale <= 0.0) return neg_inf;
                log_lh -= std::log(scale);
            }
        }

        // Single quantile prior.
        if (enable_quantile_priors() && quantile_priors_true_.size() == 1) {
            double quantile = model->inverse_cdf(1.0 - quantile_priors_true_[0].alpha());
            log_lh += quantile_priors_true_[0].distribution().log_pdf(quantile);
        }

        return numerics::is_finite(log_lh) ? log_lh : neg_inf;
    }

    // C# `PointwisePriorLogLikelihood` override (line 1663).
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>& parameters) const override {
        std::vector<PriorComponent> result;
        std::unique_ptr<Mixture> model;
        if (mixture_ == nullptr || !try_create_distribution(parameters, model)) {
            return result;
        }
        if (parameters_.size() > parameters.size()) return result;

        // Parameter Priors.
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            double ll = parameters_[i].prior_distribution().log_pdf(parameters[i]);
            const std::string& param_name = parameters_[i].owner_name().empty()
                                                ? parameters_[i].name()
                                                : parameters_[i].owner_name();
            result.emplace_back("Parameter Prior: " + param_name, ll,
                                PriorComponentType::ParameterPrior);
        }

        // Jeffreys rule on scale parameters for each component.
        int component_count = model->component_count();
        if (use_jeffreys_rule_for_scale()) {
            for (int i = 0; i < component_count; ++i) {
                double scale;
                std::string scale_name;
                if (!try_get_jeffreys_scale_parameter(model->component(i), scale, scale_name))
                    continue;

                result.emplace_back("Jeffreys Scale: Component " + std::to_string(i + 1),
                                    scale > 0.0 ? -std::log(scale)
                                                : -std::numeric_limits<double>::infinity(),
                                    PriorComponentType::JeffreysScalePrior);
            }
        }

        // Single quantile prior.
        if (enable_quantile_priors() && quantile_priors_true_.size() == 1) {
            double quantile = model->inverse_cdf(1.0 - quantile_priors_true_[0].alpha());
            double ll = quantile_priors_true_[0].distribution().log_pdf(quantile);
            char alpha_buf[64];
            std::snprintf(alpha_buf, sizeof alpha_buf, "%.2f%%",
                          quantile_priors_true_[0].alpha() * 100.0);
            result.emplace_back(std::string("Quantile Prior: p=") + alpha_buf, ll,
                                PriorComponentType::QuantilePrior);
        }

        return result;
    }

    // C# `SetParameterValues` override (line 1707): validates length and proposal validity
    // before writing any parameter or updating the wrapped mixture.
    void set_parameter_values(const std::vector<double>& parameters) override {
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters()))
            throw std::invalid_argument("The length of the parameter list is incorrect.");
        std::unique_ptr<Mixture> candidate;
        if (!try_create_distribution(parameters, candidate))
            throw std::out_of_range("The mixture proposal contains invalid component parameters.");

        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters_[i].set_value(parameters[i]);

        mixture_->set_parameters(candidate->get_parameters());
    }

    // C# `Clone()` override (line 1724): deep, independent copy -- cloned Parameters and
    // QuantilePriors, the flag fields, zero-inflation re-sync, then ProcessQuantilePriors().
    MixtureModel clone() const {
        if (!has_data_frame())
            throw std::invalid_argument("dataFrame");  // C++ divergence: frame required
        if (mixture_ == nullptr)
            throw std::invalid_argument("mixture");

        std::vector<ModelParameter> parms;
        parms.reserve(parameters_.size());
        for (std::size_t i = 0; i < parameters_.size(); ++i)
            parms.push_back(parameters_[i].clone());

        std::vector<QuantilePrior> quants;
        quants.reserve(quantile_priors_.size());
        for (std::size_t i = 0; i < quantile_priors_.size(); ++i)
            quants.push_back(quantile_priors_[i].clone());

        MixtureModel result(data_frame().clone(), *mixture_);
        result.is_zero_inflated_ = is_zero_inflated_;
        result.use_default_flat_priors_ = use_default_flat_priors_;
        result.use_jeffreys_rule_for_scale_ = use_jeffreys_rule_for_scale_;
        result.enable_quantile_priors_ = enable_quantile_priors_;
        result.use_single_quantile_ = true;
        result.parameters_ = std::move(parms);
        result.quantile_priors_ = std::move(quants);
        result.default_parameter_initialization_error_ = default_parameter_initialization_error_;

        result.mixture_->set_is_zero_inflated(is_zero_inflated_);
        result.mixture_->set_zero_weight(is_zero_inflated_ ? mixture_->zero_weight() : 0.0);

        result.process_quantile_priors();
        return result;
    }

    // SKIPPED: ToXElement (C# line 1754) -- XML serialization is a project-wide deferral.

    // C# `Validate` override (line 1781).
    ValidationResult validate() const override {
        ValidationResult result;

        if (use_default_flat_priors() && !default_parameter_initialization_error_.empty()) {
            result.is_valid = false;
            result.validation_messages.push_back(default_parameter_initialization_error_);
        }

        // Data frame.
        if (!has_data_frame()) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: Data frame is null.");
            return result;
        }

        // Mixture distribution.
        if (mixture_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: Mixture distribution is null.");
            return result;
        }

        // Validate data frame.
        ValidationResult data_valid = data_frame().validate();
        if (!data_valid.is_valid) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              data_valid.validation_messages.begin(),
                                              data_valid.validation_messages.end());
        }

        if (mixture_->component_count() == 0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Mixture distribution has no component distributions.");
        }

        if (mixture_->component_count() < 1 || mixture_->component_count() > 3) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Mixture model currently supports 1 to 3 component distributions.");
        }

        // Validate uncertain-data ME bounds before likelihood evaluation.
        for (std::size_t i = 0; i < data_frame().uncertain_series().count(); ++i) {
            const UncertainData& data = data_frame().uncertain_series()[i];
            const DistributionBase& dist = data.distribution();
            double lower_probability = 1E-8;
            double upper_probability = 1.0 - 1E-8;
            double lower = dist.inverse_cdf(lower_probability);
            double upper = dist.inverse_cdf(upper_probability);
            double mass = upper_probability - lower_probability;

            if (!numerics::is_finite(lower) || !numerics::is_finite(upper) ||
                !numerics::is_finite(mass) || mass <= 0.0 || lower >= upper) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: Uncertain data at index " + std::to_string(data.index()) +
                    " has invalid measurement-error integration bounds at the 1E-8 "
                    "probability window.");
            }
        }

        // Component distribution type check.
        for (int i = 0; i < mixture_->component_count(); ++i) {
            if (!is_supported_distribution_type(mixture_->component(i).type())) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: Component distribution " + std::to_string(i + 1) +
                    " has an unsupported type.");
            }
        }

        // Zero-inflation checks.
        if (is_zero_inflated_) {
            if (mixture_->zero_weight() < 0.0 || mixture_->zero_weight() >= 1.0 ||
                std::isnan(mixture_->zero_weight()) || std::isinf(mixture_->zero_weight())) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: ZeroWeight must be in [0, 1) for a zero-inflated model.");
            }

            for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
                const ExactData& exact = data_frame().exact_series()[i];
                if (exact.value() < 0.0) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Zero-inflated mixtures do not permit negative exact "
                        "observations; index " +
                        std::to_string(exact.index()) + " has value " +
                        format_roundtrip(exact.value()) + ".");
                    break;
                }
            }

            for (int i = 0; i < mixture_->component_count(); ++i) {
                if (mixture_->weights()[static_cast<std::size_t>(i)] == 0.0) continue;
                double log_positive_mass = mixture_->component(i).log_ccdf(0.0);
                if (!numerics::is_finite(log_positive_mass)) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Component distribution " + std::to_string(i + 1) +
                        " must have finite, positive probability above zero.");
                }
            }
        } else if (mixture_->zero_weight() != 0.0) {
            result.validation_messages.push_back(
                "Warning: ZeroWeight is non-zero while IsZeroInflated is false. This "
                "will be reset to zero at runtime.");
        }

        // Check log distributions against data and retained ME support.
        for (int i = 0; i < mixture_->component_count(); ++i) {
            if (mixture_->weights()[static_cast<std::size_t>(i)] == 0.0) continue;
            const DistributionBase& dist = mixture_->component(i);

            if (dist.type() != DistributionType::LnNormal &&
                dist.type() != DistributionType::LogNormal &&
                dist.type() != DistributionType::LogPearsonTypeIII) {
                continue;
            }

            bool has_non_positive_exact = false;
            if (!is_zero_inflated_ && data_frame().exact_series().count() > 0) {
                for (std::size_t j = 0; j < data_frame().exact_series().count(); ++j) {
                    const ExactData& data = data_frame().exact_series()[j];
                    if (!data.is_low_outlier() && data.value() <= 0.0) {
                        has_non_positive_exact = true;
                        break;
                    }
                }
            }

            bool has_non_positive_uncertain = false;
            if (!is_zero_inflated_) {
                for (std::size_t j = 0; j < data_frame().uncertain_series().count(); ++j) {
                    const DistributionBase& me_dist =
                        data_frame().uncertain_series()[j].distribution();
                    double lower = me_dist.inverse_cdf(1E-8);
                    if (!numerics::is_finite(lower) || lower <= 0.0) {
                        has_non_positive_uncertain = true;
                        break;
                    }
                }
            }

            if (has_non_positive_exact || has_non_positive_uncertain) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: Component distribution " + std::to_string(i + 1) +
                    " is log-based but data include non-positive values or retained "
                    "uncertain support.");
            }
        }

        int expected_parameter_count =
            get_public_weight_count(*mixture_) + total_component_parameter_count(*mixture_);
        if (static_cast<int>(parameters_.size()) != expected_parameter_count) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Mixture parameter vector must contain all K physical weights and "
                "component parameters (" +
                std::to_string(expected_parameter_count) + " total).");
        }

        // Parameter priors.
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            ValidationResult valid = parameters_[i].validate();
            if (!valid.is_valid) {
                result.is_valid = false;
                result.validation_messages.insert(result.validation_messages.end(),
                                                  valid.validation_messages.begin(),
                                                  valid.validation_messages.end());
            }
        }

        // Quantile priors.
        for (std::size_t i = 0; i < quantile_priors_.size(); ++i) {
            ValidationResult valid = quantile_priors_[i].validate();
            if (!valid.is_valid) {
                result.is_valid = false;
                result.validation_messages.insert(result.validation_messages.end(),
                                                  valid.validation_messages.begin(),
                                                  valid.validation_messages.end());
            }

            if (i >= 1) {
                if (quantile_priors_[i].alpha() >= quantile_priors_[i - 1].alpha()) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Quantile priors must have strictly decreasing exceedance "
                        "probabilities (Alpha).");
                }

                if (quantile_priors_[i].distribution().mean() <=
                    quantile_priors_[i - 1].distribution().mean()) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Quantile prior means must increase with decreasing "
                        "exceedance probability.");
                }

                if (quantile_priors_[i].distribution().inverse_cdf(0.05) <=
                        quantile_priors_[i - 1].distribution().inverse_cdf(0.05) ||
                    quantile_priors_[i].distribution().inverse_cdf(0.95) <=
                        quantile_priors_[i - 1].distribution().inverse_cdf(0.95)) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Quantile prior 5 percent and 95 percent bounds must "
                        "increase with decreasing exceedance probability.");
                }
            }
        }

        return result;
    }

    // C# `GenerateRandomValues(int sampleSize, int seed = -1)` (line 2010, ISimulatable).
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");
        if (mixture_ == nullptr)
            throw std::runtime_error(
                "Mixture distribution cannot be null when generating random values.");

        return mixture_->generate_random_values(sample_size, seed);
    }

   protected:
    // C# `DataFrame_PropertyChanged` override (line 736).
    void data_frame_property_changed() override {
        if (!has_data_frame()) return;

        data_frame().process_threshold_series();

        if (mixture_ != nullptr) {
            if (is_zero_inflated_) {
                mixture_->set_zero_weight(get_exact_zero_weight());
            } else {
                mixture_->set_zero_weight(0.0);
            }
        }

        if (use_default_flat_priors()) set_default_parameters();
    }

   private:
    // C# `GetExactZeroWeight()` (line 350): exact annual records equal to 0.0 only.
    double get_exact_zero_weight() const {
        if (!has_data_frame() || data_frame().exact_series().count() == 0) return 0.0;
        std::size_t zero_count = 0;
        for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
            if (data_frame().exact_series()[i].value() == 0.0) ++zero_count;
        }
        return static_cast<double>(zero_count) /
               static_cast<double>(data_frame().exact_series().count());
    }

    // C# `GetComponentInitializationSample()` (line 361).
    std::vector<double> get_component_initialization_sample() const {
        std::vector<double> sample;
        sample.reserve(data_frame().exact_series().count());
        for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
            double v = data_frame().exact_series()[i].value();
            if (!is_zero_inflated_ || v > 0.0) sample.push_back(v);
        }
        return sample;
    }

    static int get_free_weight_count(const Mixture& mixture) {
        return std::max(0, mixture.component_count() - 1);
    }

    static int get_public_weight_count(const Mixture& mixture) {
        return mixture.component_count() > 1 ? mixture.component_count() : 0;
    }

    static int total_component_parameter_count(const Mixture& mixture) {
        int total = 0;
        for (int i = 0; i < mixture.component_count(); ++i)
            total += mixture.component(i).number_of_parameters();
        return total;
    }

    double get_component_mass() const {
        return is_zero_inflated_ ? 1.0 - mixture_->zero_weight() : 1.0;
    }

    // C# `TryExpandIndependentParameters` (line 413).
    bool try_expand_independent_parameters(const std::vector<double>& parameters,
                                           std::vector<double>& physical_parameters) const {
        physical_parameters.clear();
        if (mixture_ == nullptr) return false;

        int component_count = mixture_->component_count();
        int free_weight_count = get_free_weight_count(*mixture_);
        int distribution_parameter_count = total_component_parameter_count(*mixture_);
        if (static_cast<int>(parameters.size()) !=
            free_weight_count + distribution_parameter_count) {
            return false;
        }

        double component_mass = get_component_mass();
        if (!numerics::is_finite(component_mass) || component_mass <= 0.0) return false;

        std::vector<double> expanded(
            static_cast<std::size_t>(component_count + distribution_parameter_count), 0.0);
        double tracked_weight_sum = 0.0;
        for (int i = 0; i < free_weight_count; ++i) {
            double weight = parameters[static_cast<std::size_t>(i)];
            if (!numerics::is_finite(weight) || weight < 0.0) return false;
            expanded[static_cast<std::size_t>(i)] = weight;
            tracked_weight_sum += weight;
        }

        double final_weight = component_mass - tracked_weight_sum;
        if (!numerics::is_finite(final_weight)) return false;
        if (final_weight < 0.0) {
            if (final_weight < -1E-12 * std::max(1.0, component_mass)) return false;
            final_weight = 0.0;
        }
        expanded[static_cast<std::size_t>(component_count - 1)] = final_weight;

        for (int i = 0; i < distribution_parameter_count; ++i) {
            expanded[static_cast<std::size_t>(component_count + i)] =
                parameters[static_cast<std::size_t>(free_weight_count + i)];
        }
        physical_parameters = std::move(expanded);
        return true;
    }

    // C# `ToFullParameterVector` (line 596).
    std::vector<double> to_full_parameter_vector(const std::vector<double>& parameters) const {
        std::vector<double> physical_parameters;
        if (!try_expand_independent_parameters(parameters, physical_parameters)) {
            throw std::out_of_range(
                "The mixture estimation parameters are outside the feasible physical simplex.");
        }
        if (mixture_->component_count() > 1) return physical_parameters;
        return std::vector<double>(physical_parameters.begin() + 1, physical_parameters.end());
    }

    // Mirrors C# `Mixture.ValidateParameters(GetParameters, throwException: true)` (including
    // active-component positive-mass check under zero inflation).
    static bool is_mixture_valid(const Mixture& candidate) {
        if (!candidate.parameters_valid()) return false;
        if (candidate.is_zero_inflated()) {
            double zw = candidate.zero_weight();
            if (!numerics::is_finite(zw) || zw < 0.0 || zw >= 1.0) return false;
            for (int i = 0; i < candidate.component_count(); ++i) {
                if (candidate.weights()[static_cast<std::size_t>(i)] > 0.0) {
                    double log_mass = candidate.component(i).log_ccdf(0.0);
                    if (!numerics::is_finite(log_mass) || log_mass > 0.0) return false;
                }
            }
        }
        return true;
    }

    static void validate_mixture_parameters_or_throw(const Mixture& candidate) {
        if (!is_mixture_valid(candidate)) {
            throw std::out_of_range(
                "Mixture parameters are invalid or an active hurdle component lacks positive "
                "probability above zero.");
        }
    }

    // C# `TryCreateDistribution` (line 617).
    bool try_create_distribution(const std::vector<double>& parameters,
                                 std::unique_ptr<Mixture>& distribution) const {
        distribution.reset();
        if (mixture_ == nullptr) return false;

        int expected_parameter_count =
            get_public_weight_count(*mixture_) + total_component_parameter_count(*mixture_);
        if (static_cast<int>(parameters.size()) != expected_parameter_count) return false;

        try {
            std::unique_ptr<Mixture> candidate = clone_mixture(*mixture_);
            std::vector<double> parameter_copy = parameters;
            candidate->set_parameters_normalized(parameter_copy);
            if (!is_mixture_valid(*candidate)) return false;
            distribution = std::move(candidate);
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    // C# `UncertainObservationProbability` (line 665).
    static double uncertain_observation_probability(
        const Mixture& model, const DistributionBase& measurement_distribution) {
        constexpr double kLowerProbability = 1E-8;
        constexpr double kUpperProbability = 1.0 - 1E-8;
        double lower = measurement_distribution.inverse_cdf(kLowerProbability);
        double upper = measurement_distribution.inverse_cdf(kUpperProbability);
        double retained_mass = kUpperProbability - kLowerProbability;
        if (!numerics::is_finite(lower) || !numerics::is_finite(upper) ||
            !numerics::is_finite(retained_mass) || retained_mass <= 0.0 || lower >= upper) {
            return 0.0;
        }

        double probability = 0.0;
        if (model.is_zero_inflated() && lower <= 0.0 && upper >= 0.0) {
            probability += model.zero_weight() * measurement_distribution.pdf(0.0);
        }

        double integration_lower = model.is_zero_inflated() ? std::max(0.0, lower) : lower;
        if (integration_lower < upper) {
            probability += numerics::math::integration::Integration::gauss_legendre20(
                [&](double value) {
                    return measurement_distribution.pdf(value) * model.pdf(value);
                },
                integration_lower, upper);
        }

        probability /= retained_mass;
        return numerics::is_finite(probability) && probability > 0.0 ? probability : 0.0;
    }

    // C# `EvaluateDataLogLikelihood` (line 705).
    double evaluate_data_log_likelihood(const Mixture& model) const {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        const DataFrame& df = data_frame();
        double log_lh = 0.0;

        for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
            const ExactData& data = df.exact_series()[i];
            if (model.is_zero_inflated() && data.value() < 0.0) return neg_inf;
            log_lh += !data.is_low_outlier()
                          ? model.log_likelihood(data.value())
                          : model.log_likelihood_left_censored(df.low_outlier_threshold(), 1);
        }
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i) {
            double probability =
                uncertain_observation_probability(model, df.uncertain_series()[i].distribution());
            if (probability <= 0.0) return neg_inf;
            log_lh += std::log(probability);
        }
        for (std::size_t i = 0; i < df.interval_series().count(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            log_lh += model.log_likelihood_intervals(data.lower_value(), data.upper_value());
        }
        for (std::size_t i = 0; i < df.threshold_series().count(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            if (data.number_below() > 0)
                log_lh += model.log_likelihood_left_censored(data.value(), data.number_below());
            if (data.number_above() > 0)
                log_lh += model.log_likelihood_right_censored(data.value(), data.number_above());
        }
        return numerics::is_finite(log_lh) ? log_lh : neg_inf;
    }

    // --- Log-space EM helpers (C# lines 985-1218) ------------------------------------------

    static double component_log_density(const Mixture& model, int component_index, double value) {
        const DistributionBase& component = model.component(component_index);
        if (!model.is_zero_inflated()) return component.log_pdf(value);
        return value > 0.0 ? component.log_pdf(value) - component.log_ccdf(0.0)
                           : -std::numeric_limits<double>::infinity();
    }

    static double component_log_cdf(const Mixture& model, int component_index, double value) {
        const DistributionBase& component = model.component(component_index);
        if (!model.is_zero_inflated()) return component.log_cdf(value);
        if (value <= 0.0) return -std::numeric_limits<double>::infinity();
        return std::min(0.0,
                        component.log_likelihood_intervals(0.0, value) - component.log_ccdf(0.0));
    }

    static double component_log_ccdf(const Mixture& model, int component_index, double value) {
        const DistributionBase& component = model.component(component_index);
        if (!model.is_zero_inflated()) return component.log_ccdf(value);
        if (value < 0.0) return 0.0;
        return std::min(0.0, component.log_ccdf(value) - component.log_ccdf(0.0));
    }

    static double uncertain_component_probability(
        const Mixture& model, int component_index,
        const DistributionBase& measurement_distribution) {
        constexpr double kLowerProbability = 1E-8;
        constexpr double kUpperProbability = 1.0 - 1E-8;
        double lower = measurement_distribution.inverse_cdf(kLowerProbability);
        double upper = measurement_distribution.inverse_cdf(kUpperProbability);
        double retained_mass = kUpperProbability - kLowerProbability;
        if (!numerics::is_finite(lower) || !numerics::is_finite(upper) ||
            !numerics::is_finite(retained_mass) || retained_mass <= 0.0 || lower >= upper) {
            return 0.0;
        }

        double integration_lower = model.is_zero_inflated() ? std::max(0.0, lower) : lower;
        if (integration_lower >= upper) return 0.0;
        double probability =
            numerics::math::integration::Integration::gauss_legendre20(
                [&](double value) {
                    return measurement_distribution.pdf(value) *
                           std::exp(component_log_density(model, component_index, value));
                },
                integration_lower, upper) /
            retained_mass;
        return numerics::is_finite(probability) && probability > 0.0 ? probability : 0.0;
    }

    static double component_observation_log_probability(const Mixture& model,
                                                        const Data& observation,
                                                        int component_index,
                                                        double low_outlier_threshold) {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        if (const auto* exact = dynamic_cast<const ExactData*>(&observation)) {
            return !exact->is_low_outlier()
                       ? component_log_density(model, component_index, exact->value())
                       : component_log_cdf(model, component_index, low_outlier_threshold);
        }
        if (const auto* uncertain = dynamic_cast<const UncertainData*>(&observation)) {
            double prob = uncertain_component_probability(model, component_index,
                                                          uncertain->distribution());
            return prob > 0.0 ? std::log(prob) : neg_inf;
        }
        if (const auto* interval = dynamic_cast<const IntervalData*>(&observation)) {
            const DistributionBase& component = model.component(component_index);
            if (!model.is_zero_inflated())
                return component.log_likelihood_intervals(interval->lower_value(),
                                                          interval->upper_value());
            if (interval->upper_value() <= 0.0) return neg_inf;
            return std::min(0.0, component.log_likelihood_intervals(
                                     std::max(0.0, interval->lower_value()),
                                     interval->upper_value()) -
                                     component.log_ccdf(0.0));
        }
        if (const auto* threshold = dynamic_cast<const ThresholdData*>(&observation)) {
            if (threshold->number_below() == 1 && threshold->number_above() == 0)
                return component_log_cdf(model, component_index, threshold->value());
            if (threshold->number_below() == 0 && threshold->number_above() == 1)
                return component_log_ccdf(model, component_index, threshold->value());
        }
        return neg_inf;
    }

    static double atom_observation_log_probability(const Mixture& model, const Data& observation,
                                                   double low_outlier_threshold) {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        if (!model.is_zero_inflated() || model.zero_weight() <= 0.0) return neg_inf;
        double log_weight = std::log(model.zero_weight());
        if (const auto* exact = dynamic_cast<const ExactData*>(&observation)) {
            if (!exact->is_low_outlier()) return exact->value() == 0.0 ? log_weight : neg_inf;
            return low_outlier_threshold >= 0.0 ? log_weight : neg_inf;
        }
        if (const auto* uncertain = dynamic_cast<const UncertainData*>(&observation)) {
            constexpr double kLowerProbability = 1E-8;
            constexpr double kUpperProbability = 1.0 - 1E-8;
            double lower = uncertain->distribution().inverse_cdf(kLowerProbability);
            double upper = uncertain->distribution().inverse_cdf(kUpperProbability);
            double retained_mass = kUpperProbability - kLowerProbability;
            if (!numerics::is_finite(lower) || !numerics::is_finite(upper) ||
                !numerics::is_finite(retained_mass) || retained_mass <= 0.0 || lower >= upper ||
                lower > 0.0 || upper < 0.0) {
                return neg_inf;
            }
            double prob = model.zero_weight() * uncertain->distribution().pdf(0.0) / retained_mass;
            if (std::isnan(prob)) return prob;
            return prob > 0.0 ? std::log(prob) : neg_inf;
        }
        if (const auto* interval = dynamic_cast<const IntervalData*>(&observation)) {
            return interval->lower_value() < 0.0 && interval->upper_value() >= 0.0 ? log_weight
                                                                                   : neg_inf;
        }
        if (const auto* threshold = dynamic_cast<const ThresholdData*>(&observation)) {
            if (threshold->number_below() == 1 && threshold->number_above() == 0)
                return threshold->value() >= 0.0 ? log_weight : neg_inf;
            if (threshold->number_below() == 0 && threshold->number_above() == 1)
                return threshold->value() < 0.0 ? log_weight : neg_inf;
        }
        return neg_inf;
    }

    static std::runtime_error create_impossible_row_exception(int row_index, double value) {
        return std::runtime_error("Mixture EM row " + std::to_string(row_index) + " with value " +
                                  format_roundtrip(value) +
                                  " has zero or nonfinite total probability.");
    }

    static double expectation_step_observation_log_likelihood(
        const Mixture& model, const Data& observation, double low_outlier_threshold, int row_index,
        std::vector<std::vector<double>>& responsibilities) {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        const int component_count = model.component_count();
        const std::size_t row = static_cast<std::size_t>(row_index);

        double atom_log_probability =
            atom_observation_log_probability(model, observation, low_outlier_threshold);
        if (std::isnan(atom_log_probability) ||
            atom_log_probability == std::numeric_limits<double>::infinity()) {
            throw create_impossible_row_exception(row_index, observation.value());
        }

        double log_origin = atom_log_probability;
        for (int component_index = 0; component_index < component_count; ++component_index) {
            std::size_t k = static_cast<std::size_t>(component_index);
            if (model.weights()[k] == 0.0) {
                responsibilities[row][k] = neg_inf;
                continue;
            }
            double component_log_prob = component_observation_log_probability(
                model, observation, component_index, low_outlier_threshold);
            if (std::isnan(component_log_prob) ||
                component_log_prob == std::numeric_limits<double>::infinity()) {
                throw create_impossible_row_exception(row_index, observation.value());
            }
            responsibilities[row][k] = component_log_prob;
            if (model.weights()[k] > 0.0 && component_log_prob > log_origin)
                log_origin = component_log_prob;
        }

        if (!numerics::is_finite(log_origin))
            throw create_impossible_row_exception(row_index, observation.value());

        double centered_atom_log_prob = atom_log_probability - log_origin;
        double maximum_log_prob = centered_atom_log_prob;
        for (int component_index = 0; component_index < component_count; ++component_index) {
            std::size_t k = static_cast<std::size_t>(component_index);
            double centered_log_prob =
                model.weights()[k] > 0.0
                    ? std::log(model.weights()[k]) + (responsibilities[row][k] - log_origin)
                    : neg_inf;
            responsibilities[row][k] = centered_log_prob;
            if (centered_log_prob > maximum_log_prob) maximum_log_prob = centered_log_prob;
        }
        if (!numerics::is_finite(maximum_log_prob))
            throw create_impossible_row_exception(row_index, observation.value());

        double scaled_probability_sum = std::exp(centered_atom_log_prob - maximum_log_prob);
        for (int component_index = 0; component_index < component_count; ++component_index) {
            std::size_t k = static_cast<std::size_t>(component_index);
            scaled_probability_sum += std::exp(responsibilities[row][k] - maximum_log_prob);
        }
        if (!numerics::is_finite(scaled_probability_sum) || scaled_probability_sum <= 0.0)
            throw create_impossible_row_exception(row_index, observation.value());

        double row_log_prob = log_origin + (maximum_log_prob + std::log(scaled_probability_sum));
        if (!numerics::is_finite(row_log_prob))
            throw create_impossible_row_exception(row_index, observation.value());

        for (int component_index = 0; component_index < component_count; ++component_index) {
            std::size_t k = static_cast<std::size_t>(component_index);
            responsibilities[row][k] =
                std::exp(responsibilities[row][k] - maximum_log_prob) / scaled_probability_sum;
        }
        return row_log_prob;
    }

    // Verbatim port of Numerics `MixtureLogWeights.Normalize` (Mixture.cs @ 7e8e8d1, line 1600).
    static double normalize_mixture_log_weights(const std::vector<double>& log_densities,
                                                const std::vector<double>& weights,
                                                std::vector<double>& responsibilities) {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        const std::size_t count = weights.size();
        double maximum = neg_inf;
        for (std::size_t i = 0; i < count; ++i)
            if (weights[i] > 0.0) maximum = std::max(maximum, log_densities[i]);
        if (!numerics::is_finite(maximum)) return maximum;

        double weighted_maximum = neg_inf;
        for (std::size_t i = 0; i < count; ++i) {
            responsibilities[i] = weights[i] > 0.0
                                      ? (log_densities[i] - maximum) + std::log(weights[i])
                                      : neg_inf;
            weighted_maximum = std::max(weighted_maximum, responsibilities[i]);
        }
        double sum = 0.0;
        for (std::size_t i = 0; i < count; ++i)
            sum += std::exp(responsibilities[i] - weighted_maximum);
        double centered_log_row = weighted_maximum + std::log(sum);
        for (std::size_t i = 0; i < count; ++i)
            responsibilities[i] = std::exp(responsibilities[i] - centered_log_row);
        return maximum + centered_log_row;
    }

    // Exact-only EM fast path mirroring C# `Numerics.Distributions.Mixture.MLE` (Mixture.cs @
    // 7e8e8d1, lines 1046-1201) bit-for-bit, returning both the physical parameter vector and
    // the exact iteration count (`model.Iterations`).
    static void run_numerics_exact_em(const Mixture& source_model,
                                      const std::vector<double>& sample, int max_iterations,
                                      double tolerance, std::vector<double>& physical_result,
                                      int& iterations) {
        validate_mixture_parameters_or_throw(source_model);

        const int observation_count = static_cast<int>(sample.size());
        const int component_count = source_model.component_count();
        const int distribution_parameter_count = total_component_parameter_count(source_model);
        const double neg_inf = -std::numeric_limits<double>::infinity();

        bool all_positive_only = true;
        for (int k = 0; k < component_count; ++k) {
            DistributionType t = source_model.component(k).type();
            if (t != DistributionType::GammaDistribution && t != DistributionType::Weibull &&
                t != DistributionType::LnNormal && t != DistributionType::LogNormal &&
                t != DistributionType::LogPearsonTypeIII) {
                all_positive_only = false;
                break;
            }
        }
        if (all_positive_only) {
            for (int row_index = 0; row_index < observation_count; ++row_index) {
                if (sample[static_cast<std::size_t>(row_index)] < 0.0)
                    throw create_impossible_row_exception(
                        row_index, sample[static_cast<std::size_t>(row_index)]);
            }
        }

        if (source_model.is_zero_inflated()) {
            for (int row_index = 0; row_index < observation_count; ++row_index) {
                double val = sample[static_cast<std::size_t>(row_index)];
                if (val < 0.0) {
                    throw std::runtime_error("Mixture EM row " + std::to_string(row_index) +
                                             " has negative exact value " + format_roundtrip(val) +
                                             " in a zero-inflated model.");
                }
                if (val == 0.0 && source_model.zero_weight() == 0.0)
                    throw create_impossible_row_exception(row_index, val);
            }
        }

        std::vector<double> all_initials, all_lowers, all_uppers;
        source_model.get_parameter_constraints(sample, all_initials, all_lowers, all_uppers);
        std::vector<double> mle_weights(all_initials.begin(),
                                        all_initials.begin() + component_count);
        std::vector<double> mle_parameters(all_initials.begin() + component_count,
                                           all_initials.end());
        std::vector<double> lower_parameters(all_lowers.begin() + component_count,
                                             all_lowers.end());
        std::vector<double> upper_parameters(all_uppers.begin() + component_count,
                                             all_uppers.end());

        std::vector<std::vector<double>> responsibilities(
            static_cast<std::size_t>(observation_count),
            std::vector<double>(static_cast<std::size_t>(component_count), 0.0));
        double old_log_likelihood = std::numeric_limits<double>::lowest();
        double new_log_likelihood = std::numeric_limits<double>::lowest();

        auto e_step = [&](const std::vector<double>& params) -> double {
            std::unique_ptr<Mixture> dist = clone_mixture(source_model);
            dist->set_parameters(mle_weights, params);
            double log_lh = 0.0;
            std::vector<double> component_logs(static_cast<std::size_t>(component_count), 0.0);
            std::vector<double> row_responsibilities(static_cast<std::size_t>(component_count),
                                                     0.0);

            for (int row_index = 0; row_index < observation_count; ++row_index) {
                std::size_t row = static_cast<std::size_t>(row_index);
                double value = sample[row];
                if (source_model.is_zero_inflated() && value == 0.0) {
                    if (!numerics::is_finite(source_model.zero_weight()) ||
                        source_model.zero_weight() <= 0.0) {
                        throw create_impossible_row_exception(row_index, value);
                    }
                    for (int k = 0; k < component_count; ++k)
                        responsibilities[row][static_cast<std::size_t>(k)] = 0.0;
                    log_lh += std::log(source_model.zero_weight());
                    continue;
                }

                for (int k = 0; k < component_count; ++k) {
                    std::size_t sk = static_cast<std::size_t>(k);
                    if (mle_weights[sk] == 0.0) {
                        component_logs[sk] = neg_inf;
                        continue;
                    }
                    if (source_model.is_zero_inflated()) {
                        double log_mass = dist->component(k).log_ccdf(0.0);
                        if (!numerics::is_finite(log_mass) || log_mass > 0.0) {
                            throw std::runtime_error(
                                "active mixture component has no positive mass");
                        }
                        component_logs[sk] =
                            value > 0.0 ? dist->component(k).log_pdf(value) - log_mass : neg_inf;
                    } else {
                        component_logs[sk] = dist->component(k).log_pdf(value);
                    }
                }

                double row_log_prob = normalize_mixture_log_weights(component_logs, mle_weights,
                                                                    row_responsibilities);
                if (!numerics::is_finite(row_log_prob))
                    throw create_impossible_row_exception(row_index, value);

                responsibilities[row] = row_responsibilities;
                log_lh += row_log_prob;
            }
            return log_lh;
        };

        auto objective = [&](const std::vector<double>& params) -> double {
            std::unique_ptr<Mixture> dist = clone_mixture(source_model);
            dist->set_parameters(mle_weights, params);
            if (!is_mixture_valid(*dist)) return neg_inf;
            double ll = dist->log_likelihood(sample);
            return numerics::is_finite(ll) ? ll : neg_inf;
        };

        auto m_step = [&](const std::vector<double>& params) -> std::vector<double> {
            for (int k = 0; k < component_count; ++k) {
                std::size_t sk = static_cast<std::size_t>(k);
                double weight = 0.0;
                for (int row_index = 0; row_index < observation_count; ++row_index) {
                    std::size_t row = static_cast<std::size_t>(row_index);
                    if (!source_model.is_zero_inflated() || sample[row] > 0.0)
                        weight += responsibilities[row][sk];
                }
                mle_weights[sk] = weight;
            }

            double weight_sum = std::accumulate(mle_weights.begin(), mle_weights.end(), 0.0);
            double target =
                source_model.is_zero_inflated() ? 1.0 - source_model.zero_weight() : 1.0;
            if (!numerics::is_finite(weight_sum) || weight_sum <= 0.0) {
                throw std::runtime_error(
                    "Mixture EM cannot update component weights because no finite positive "
                    "responsibility mass is available.");
            }
            double scale = target / weight_sum;
            for (double& w : mle_weights) w *= scale;

            numerics::math::optimization::NelderMead solver(
                objective, distribution_parameter_count, params, lower_parameters,
                upper_parameters);
            solver.maximize();
            return solver.best_parameters();
        };

        for (iterations = 1; iterations <= max_iterations; ++iterations) {
            new_log_likelihood = e_step(mle_parameters);
            if (std::fabs((old_log_likelihood - new_log_likelihood) / old_log_likelihood) <
                tolerance) {
                break;
            }
            mle_parameters = m_step(mle_parameters);
            old_log_likelihood = new_log_likelihood;
        }

        physical_result = mle_weights;
        physical_result.insert(physical_result.end(), mle_parameters.begin(),
                               mle_parameters.end());
    }

    // C# `ExpectationMaximizationIndependent` (line 1257).
    void expectation_maximization_independent(std::vector<double>& parameters, Matrix& covariance,
                                              int& iterations, int max_iterations = 1000,
                                              double tolerance = 1E-8) const {
        parameters.clear();
        covariance = Matrix(0, 0);
        iterations = 0;

        if (mixture_ == nullptr || !has_data_frame()) return;

        std::unique_ptr<Mixture> model = clone_mixture(*mixture_);
        data_frame().create_full_time_series();
        const std::vector<std::unique_ptr<Data>>& observations = data_frame().full_time_series();
        const int observation_count = static_cast<int>(observations.size());
        const int component_count = model->component_count();
        const int free_weight_count = get_free_weight_count(*model);
        const int distribution_parameter_count = total_component_parameter_count(*model);
        if (observation_count == 0 || component_count == 0) return;

        const DataFrame& df = data_frame();
        for (std::size_t row_index = 0; row_index < df.exact_series().count(); ++row_index) {
            const ExactData& exact = df.exact_series()[row_index];
            if (model->is_zero_inflated() && exact.value() < 0.0) {
                throw std::runtime_error("Mixture EM row " + std::to_string(row_index) +
                                         " has negative exact value " +
                                         format_roundtrip(exact.value()) +
                                         " in a zero-inflated model.");
            }
            if (model->is_zero_inflated() && !exact.is_low_outlier() && exact.value() == 0.0 &&
                model->zero_weight() <= 0.0) {
                throw create_impossible_row_exception(static_cast<int>(row_index), exact.value());
            }
        }
        validate_mixture_parameters_or_throw(*model);

        std::vector<double> initialization_sample = get_component_initialization_sample();
        std::vector<double> all_initials, all_lowers, all_uppers;
        model->get_parameter_constraints(initialization_sample, all_initials, all_lowers,
                                         all_uppers);

        std::vector<double> mle_weights(all_initials.begin(),
                                        all_initials.begin() + component_count);
        std::vector<double> mle_parameters(all_initials.begin() + component_count,
                                           all_initials.end());
        std::vector<double> lower_bounds(all_lowers.begin() + component_count, all_lowers.end());
        std::vector<double> upper_bounds(all_uppers.begin() + component_count, all_uppers.end());
        std::vector<std::vector<double>> responsibilities(
            static_cast<std::size_t>(observation_count),
            std::vector<double>(static_cast<std::size_t>(component_count), 0.0));
        double old_log_likelihood = std::numeric_limits<double>::lowest();
        double new_log_likelihood = std::numeric_limits<double>::lowest();

        auto e_step = [&](const std::vector<double>& distribution_parameters) -> double {
            model->set_parameters(mle_weights, distribution_parameters);
            double log_lh = 0.0;
            for (int row_index = 0; row_index < observation_count; ++row_index) {
                log_lh += expectation_step_observation_log_likelihood(
                    *model, *observations[static_cast<std::size_t>(row_index)],
                    df.low_outlier_threshold(), row_index, responsibilities);
            }
            return log_lh;
        };

        auto objective = [&](const std::vector<double>& distribution_parameters) -> double {
            model->set_parameters(mle_weights, distribution_parameters);
            if (!is_mixture_valid(*model)) return -std::numeric_limits<double>::infinity();
            return evaluate_data_log_likelihood(*model);
        };

        auto m_step =
            [&](const std::vector<double>& distribution_parameters) -> std::vector<double> {
            for (int component_index = 0; component_index < component_count; ++component_index) {
                std::size_t k = static_cast<std::size_t>(component_index);
                double weight = 0.0;
                for (int row_index = 0; row_index < observation_count; ++row_index)
                    weight += responsibilities[static_cast<std::size_t>(row_index)][k];
                mle_weights[k] = weight;
            }

            double weight_sum = std::accumulate(mle_weights.begin(), mle_weights.end(), 0.0);
            double component_mass =
                model->is_zero_inflated() ? 1.0 - model->zero_weight() : 1.0;
            if (!numerics::is_finite(weight_sum) || weight_sum <= 0.0) {
                throw std::runtime_error(
                    "Mixture EM cannot update component weights because no finite positive "
                    "responsibility mass is available.");
            }
            double scale = component_mass / weight_sum;
            for (double& w : mle_weights) w *= scale;

            numerics::math::optimization::NelderMead solver(objective, distribution_parameter_count,
                                                            distribution_parameters, lower_bounds,
                                                            upper_bounds);
            solver.maximize();
            return solver.best_parameters();
        };

        bool all_exact_non_outlier = true;
        for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
            if (df.exact_series()[i].is_low_outlier()) {
                all_exact_non_outlier = false;
                break;
            }
        }
        bool use_numerics_exact_path = df.uncertain_series().count() == 0 &&
                                       df.interval_series().count() == 0 &&
                                       df.threshold_series().count() == 0 && all_exact_non_outlier;

        if (use_numerics_exact_path) {
            std::vector<double> exact_values;
            exact_values.reserve(df.exact_series().count());
            for (std::size_t i = 0; i < df.exact_series().count(); ++i)
                exact_values.push_back(df.exact_series()[i].value());
            std::vector<double> physical_result;
            run_numerics_exact_em(*model, exact_values, max_iterations, tolerance, physical_result,
                                  iterations);
            std::copy(physical_result.begin(), physical_result.begin() + component_count,
                      mle_weights.begin());
            std::copy(physical_result.begin() + component_count, physical_result.end(),
                      mle_parameters.begin());
        } else {
            for (iterations = 1; iterations <= max_iterations; ++iterations) {
                new_log_likelihood = e_step(mle_parameters);
                if (std::fabs((old_log_likelihood - new_log_likelihood) / old_log_likelihood) <
                    tolerance) {
                    break;
                }
                mle_parameters = m_step(mle_parameters);
                old_log_likelihood = new_log_likelihood;
            }
        }

        parameters.assign(mle_weights.begin(), mle_weights.begin() + free_weight_count);
        parameters.insert(parameters.end(), mle_parameters.begin(), mle_parameters.end());

        Matrix hessian = estimation::NumericalDiff::compute_hessian(
            objective, mle_parameters, static_cast<int>(mle_parameters.size()));
        Matrix fisher = (hessian * -1.0).inverse();
        covariance =
            Matrix(static_cast<int>(parameters.size()), static_cast<int>(parameters.size()));

        e_step(mle_parameters);
        double effective_responsibility_count = 0.0;
        for (int row_index = 0; row_index < observation_count; ++row_index) {
            for (int component_index = 0; component_index < component_count; ++component_index) {
                effective_responsibility_count +=
                    responsibilities[static_cast<std::size_t>(row_index)]
                                    [static_cast<std::size_t>(component_index)];
            }
        }
        if (!numerics::is_finite(effective_responsibility_count) ||
            effective_responsibility_count <= 0.0) {
            throw std::runtime_error(
                "Mixture EM cannot compute weight covariance because the effective responsibility "
                "count is not positive and finite.");
        }

        double component_mass = model->is_zero_inflated() ? 1.0 - model->zero_weight() : 1.0;
        for (int i = 0; i < free_weight_count; ++i) {
            double weight_i = mle_weights[static_cast<std::size_t>(i)];
            for (int j = 0; j < free_weight_count; ++j) {
                double weight_j = mle_weights[static_cast<std::size_t>(j)];
                covariance(i, j) = (i == j ? component_mass * weight_i - weight_i * weight_i
                                           : -weight_i * weight_j) /
                                   effective_responsibility_count;
            }
        }
        for (int i = 0; i < fisher.number_of_rows(); ++i) {
            for (int j = 0; j < fisher.number_of_columns(); ++j) {
                covariance(i + free_weight_count, j + free_weight_count) = fisher(i, j);
            }
        }
    }

    // C# `ToPublicCovariance` (line 1435): restores the singular full-K weight block via
    // `J * Sigma_u * J'` and copies the component Fisher covariance unchanged.
    Matrix to_public_covariance(const Matrix& estimation_covariance,
                                const std::vector<double>& public_parameters) const {
        if (mixture_ == nullptr) return Matrix(0, 0);

        int component_count = mixture_->component_count();
        int free_weight_count = get_free_weight_count(*mixture_);
        int public_weight_count = get_public_weight_count(*mixture_);
        int distribution_parameter_count = total_component_parameter_count(*mixture_);
        int estimation_count = free_weight_count + distribution_parameter_count;
        int public_count = public_weight_count + distribution_parameter_count;

        if (estimation_covariance.number_of_rows() != estimation_count ||
            estimation_covariance.number_of_columns() != estimation_count) {
            throw std::invalid_argument(
                "The estimation covariance dimensions do not match the mixture parameterization.");
        }
        if (static_cast<int>(public_parameters.size()) != public_count) {
            throw std::invalid_argument(
                "The public parameter vector dimensions do not match the mixture "
                "parameterization.");
        }

        if (component_count == 1) return estimation_covariance;

        Matrix public_covariance(public_count, public_count);
        for (int row = 0; row < component_count; ++row) {
            for (int column = 0; column < component_count; ++column) {
                double value = 0.0;
                for (int free_row = 0; free_row < free_weight_count; ++free_row) {
                    double row_jacobian =
                        row < free_weight_count ? (row == free_row ? 1.0 : 0.0) : -1.0;
                    for (int free_column = 0; free_column < free_weight_count; ++free_column) {
                        double column_jacobian =
                            column < free_weight_count ? (column == free_column ? 1.0 : 0.0) : -1.0;
                        value += row_jacobian * estimation_covariance(free_row, free_column) *
                                 column_jacobian;
                    }
                }
                public_covariance(row, column) = value;
            }
        }

        for (int i = 0; i < distribution_parameter_count; ++i) {
            for (int j = 0; j < distribution_parameter_count; ++j) {
                public_covariance(public_weight_count + i, public_weight_count + j) =
                    estimation_covariance(free_weight_count + i, free_weight_count + j);
            }
        }
        return public_covariance;
    }

    // C# `Mixture = (Mixture)distribution.Clone()`.
    static std::unique_ptr<Mixture> clone_mixture(const Mixture& distribution) {
        std::unique_ptr<DistributionBase> base = distribution.clone();
        return std::unique_ptr<Mixture>(static_cast<Mixture*>(base.release()));
    }

    // C# `Math.Round(value, 2)` (MidpointRounding.ToEven).
    static double round_half_even_2(double value) {
        return std::nearbyint(value * 100.0) / 100.0;
    }

    // Round-trip double formatting for diagnostic messages (C# `:R`).
    static std::string format_roundtrip(double value) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", value);
        return std::string(buf);
    }

    std::unique_ptr<Mixture> mixture_;                 // C# _mixture (line 195)
    std::string default_parameter_initialization_error_;  // C# _defaultParameterInitializationError
    bool is_zero_inflated_ = false;                    // C# _isZeroInflated (line 198)
};

}  // namespace corehydro::models
