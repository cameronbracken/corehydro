// ported from: RMC-BestFit/src/RMC.BestFit/Models/UnivariateDistribution/Base/
//              UnivariateDistributionModelBase.cs @ c2e6192
//
// Abstract base for univariate distribution models: a shared DataFrame input used for
// likelihood evaluation, the Jeffreys-rule-for-scale toggle, and the IQuantilePriors state
// (the pure-virtual surface comes from models/support/i_quantile_priors.hpp; this base
// supplies the backing state and accessors). Concrete models (UnivariateDistributionModel
// here; the Mixture / CompetingRisks / PointProcess siblings in M10-M12) derive from this and
// implement SetDefaultQuantilePriors / ProcessQuantilePriors plus the ModelBase likelihood
// surface.
//
// DATAFRAME OWNERSHIP AND NULLABILITY: the C# `_dataFrame` is a nullable reference; the C++
// DataFrame is a move-only value type, held here as `std::optional<DataFrame>` (empty ==
// C# null, e.g. after the parameterless model constructor). `data_frame()` is an unguarded
// deref like the other non-null-by-contract accessors (QuantilePrior::distribution());
// check `has_data_frame()` first on paths where the frame may be absent. There is no way to
// assign "null" through the setter -- the C# `DataFrame = null` state exists in C++ only as
// the never-set state.
//
// PROCESS-THRESHOLD-SERIES CADENCE (the M4 -> M8 contract; replaces the C# INPC plumbing).
// Reading of the C# event flow, documented here as M5 did for plotting positions:
//   1. Upstream, the DataFrame itself reprocesses thresholds on every series mutation (its
//      own CollectionChanged handlers run CalculatePlottingPositions, which calls
//      ProcessThresholdSeries first), so a frame handed to a model is already processed.
//   2. The concrete C# UnivariateDistribution.DataFrame setter (UnivariateDistribution.cs
//      line 289) calls `_dataFrame.ProcessThresholdSeries()` again at assignment, then --
//      when UseDefaultFlatPriors -- SetDefaultParameters(). (The C# BASE setter, lines
//      94-114, only subscribes and calls SetDefaultParameters; the reprocess-at-set-time
//      behavior comes from the concrete override, and the sibling models get it on
//      subsequent mutations via DataFrame_PropertyChanged.)
//   3. The likelihood entry points (LogLikelihood, DataLogLikelihood, the Pointwise*
//      variants, StationaryData_LogLikelihood) NEVER call ProcessThresholdSeries. The
//      C# guard tests rely on this: they overwrite threshold counts after model
//      construction, and the likelihood must not reprocess/overwrite them.
// Because the C++ DataFrame (M4) replaced INPC with explicit invalidation, this base calls
// process_threshold_series() exactly ONCE per model-boundary assignment, in
// set_data_frame(), and never before likelihood evaluation. Callers that mutate the held
// frame's series in place afterwards own the C# "event" obligation: call
// data_frame().process_threshold_series() themselves (or re-set the frame) -- mirroring the
// upstream once-per-mutation cadence. (Historical note: prior to BestFit v2.0.0's
// ThresholdData source/effective count split, ProcessThresholdSeries was NOT idempotent --
// a second call re-derived NumberAbove from an already-reduced NumberAbove rather than the
// original user input, so a caller invoking it twice could permanently lose the original
// exceedance count. That is fixed now: process_threshold_series() always recomputes from
// ThresholdData::source_number_above(), so calling it more than once, or re-processing
// after the series are further mutated, is harmless. This base still calls it only once at
// the model boundary, matching the C#'s own once-per-mutation event cadence, not because a
// second call would be unsafe.)
//
// The C# DataFrame_PropertyChanged handler (lines 234-249: ignore PlottingParameter /
// PlottingPosition changes, else ProcessThresholdSeries + SetDefaultParameters-if-flat)
// ports as the protected virtual data_frame_property_changed() below; with no events the
// only built-in trigger is set_data_frame(), whose effective body is identical. M9+ (the
// nonstationary path) overrides it for the full-time-series/trend side effects.
//
// The C# QuantilePrior_PropertyChanged handler (lines 265-270) re-ran ProcessQuantilePriors
// whenever any prior in the list changed; with no events the C++ setter
// set_quantile_priors() calls process_quantile_priors() after replacing the list (the
// setter's own C# side effect, line 170), and callers that mutate a stored QuantilePrior in
// place afterwards must call process_quantile_priors() themselves.
//
// SKIPPED (project-wide deferrals): INotifyPropertyChanged / RaisePropertyChange /
// event (un)subscription bodies, and the [Category]/[DisplayName]/[Description]/[Browsable]
// attributes (WPF display concerns).
//
// Task T14 (BestFit v2.0.0, commit 1abe795 "Guard composite Jeffreys scale priors") added
// the two `TryGetJeffreysScaleParameter` overloads below: the shared scale-parameter lookup
// for the Jeffreys 1/scale prior term, used by every concrete model that implements it
// (UnivariateDistributionModel, MixtureModel, CompetingRisksModel). Before this commit, each
// of those three call sites duplicated the same Gamma/Weibull-index-0-else-1 branch and
// indexed GetParameters (and, for the pointwise variants, ParameterNames) UNGUARDED --
// correct for every 2+-parameter supported family, but a genuine one-parameter family (e.g.
// Poisson, reachable through Mixture/CompetingRisks component lists, which are not
// constrained to the UnivariateDistributionModel 15-family whitelist) indexed one past the
// end: C# threw IndexOutOfRangeException. UnivariateDistributionModel's own copy of this
// logic happened to carry an accidental bounds check already (a Phase-4-retained deviation,
// now resolved -- see that file's header), so it degraded gracefully; MixtureModel's and
// CompetingRisksModel's copies had no such guard and hit genuine `std::vector::operator[]`
// undefined behavior on a one-parameter component -- confirmed empirically while adding this
// task's regression tests (`core/tests/test_mixture_model.cpp` /
// `test_competing_risks_model.cpp`): reverting this fix does not crash (no bounds-checked
// build was in use), it silently returns non-finite/NaN-tainted prior likelihoods instead.
// `try_get_jeffreys_scale_parameter` reports `false` instead of indexing out of range, and
// every caller `continue`s past (or, for the single scalar-likelihood caller, no-ops) an
// unavailable scale term.
#pragma once
#include <cctype>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/support/i_quantile_priors.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/quantile_prior.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"

namespace corehydro::models {

class UnivariateDistributionModelBase : public ModelBase, public IQuantilePriors {
   public:
    UnivariateDistributionModelBase() = default;
    ~UnivariateDistributionModelBase() override = default;

    // Move-only, like the DataFrame it owns (deep copies are a concrete-model Clone()
    // concern -- M9).
    UnivariateDistributionModelBase(const UnivariateDistributionModelBase&) = delete;
    UnivariateDistributionModelBase& operator=(const UnivariateDistributionModelBase&) = delete;
    UnivariateDistributionModelBase(UnivariateDistributionModelBase&&) = default;
    UnivariateDistributionModelBase& operator=(UnivariateDistributionModelBase&&) = default;

    // --- DataFrame (C# property, lines 94-114; nullability note in the header). ---
    bool has_data_frame() const { return data_frame_.has_value(); }
    DataFrame& data_frame() { return *data_frame_; }
    const DataFrame& data_frame() const { return *data_frame_; }

    // Assigns the input data frame (C# setter, plus the model-boundary
    // process_threshold_series() contract -- see the cadence note in the header). Mirrors
    // the C# order: store, reprocess thresholds, then SetDefaultParameters() when
    // UseDefaultFlatPriors (concrete setter, UnivariateDistribution.cs 275-319, minus the
    // nonstationary block deferred to M9).
    virtual void set_data_frame(DataFrame data_frame) {
        data_frame_ = std::move(data_frame);
        data_frame_->process_threshold_series();
        if (use_default_flat_priors()) set_default_parameters();
    }

    // --- UseJeffreysRuleForScale (C# lines 130-146; default true): prior on the scale
    // parameter sigma proportional to 1/sigma, the Jeffreys noninformative prior for a pure
    // scale parameter. Hoisted here (M8) from the Phase 4 UnivariateDistributionModel. ---
    bool use_jeffreys_rule_for_scale() const { return use_jeffreys_rule_for_scale_; }
    void set_use_jeffreys_rule_for_scale(bool value) { use_jeffreys_rule_for_scale_ = value; }

    // --- IQuantilePriors surface (state + accessors; C# lines 148-213). ---

    std::vector<QuantilePrior>& quantile_priors() override { return quantile_priors_; }
    const std::vector<QuantilePrior>& quantile_priors() const override { return quantile_priors_; }

    // C# setter (lines 151-173): replaces the list, rewires the (unported) INPC handlers,
    // and recomputes the processed priors for use in the likelihood.
    void set_quantile_priors(std::vector<QuantilePrior> quantile_priors) override {
        quantile_priors_ = std::move(quantile_priors);
        process_quantile_priors();
    }

    // C# EnableQuantilePriors (lines 181-198; default false). The setter resets the default
    // quantile priors on change, exactly like the C#.
    bool enable_quantile_priors() const override { return enable_quantile_priors_; }
    void set_enable_quantile_priors(bool enable_quantile_priors) override {
        if (enable_quantile_priors_ != enable_quantile_priors) {
            enable_quantile_priors_ = enable_quantile_priors;
            set_default_quantile_priors();
        }
    }

    // C# UseSingleQuantile (lines 200-213; default false).
    bool use_single_quantile() const override { return use_single_quantile_; }
    void set_use_single_quantile(bool use_single_quantile) override {
        if (use_single_quantile_ != use_single_quantile) {
            use_single_quantile_ = use_single_quantile;
            set_default_quantile_priors();
        }
    }

    // set_default_quantile_priors() / process_quantile_priors() stay pure virtual (C# lines
    // 272-275), declared on IQuantilePriors; concrete models implement them.

   protected:
    // C# DataFrame_PropertyChanged (lines 234-249): the explicit-invalidation equivalent for
    // callers/derived classes that mutate the held frame in place (see the cadence note; the
    // PlottingParameter/PlottingPosition filtering has no C++ trigger to filter). NEVER
    // called from the likelihood paths.
    virtual void data_frame_property_changed() {
        if (!data_frame_) return;
        data_frame_->process_threshold_series();
        if (use_default_flat_priors()) set_default_parameters();
    }

    // C# `TryGetJeffreysScaleParameter(distribution, out scale)` (T14, base file header):
    // Gamma/Weibull expose scale at parameter index 0; every other supported scale family
    // exposes it at index 1. Reports `false` -- instead of indexing out of range -- for a
    // single-parameter family with no applicable scale term.
    static bool try_get_jeffreys_scale_parameter(
        const numerics::distributions::UnivariateDistributionBase& distribution, double& scale) {
        std::size_t scale_index = jeffreys_scale_index(distribution);
        std::vector<double> parameter_values = distribution.get_parameters();

        if (scale_index >= parameter_values.size()) {
            scale = std::numeric_limits<double>::quiet_NaN();
            return false;
        }

        scale = parameter_values[scale_index];
        return true;
    }

    // C# `TryGetJeffreysScaleParameter(distribution, out scale, out scaleName)` (T14): the
    // pointwise-diagnostics overload, additionally reporting the scale parameter's name.
    // Reports `false` when either the scale value is unavailable (delegates to the two-out
    // overload) or the name at that index is missing/blank (C# string.IsNullOrWhiteSpace).
    static bool try_get_jeffreys_scale_parameter(
        const numerics::distributions::UnivariateDistributionBase& distribution, double& scale,
        std::string& scale_name) {
        if (!try_get_jeffreys_scale_parameter(distribution, scale)) {
            scale_name.clear();
            return false;
        }

        std::size_t scale_index = jeffreys_scale_index(distribution);
        std::vector<std::string> parameter_names = distribution.parameter_names();
        if (scale_index >= parameter_names.size() ||
            is_null_or_whitespace(parameter_names[scale_index])) {
            scale = std::numeric_limits<double>::quiet_NaN();
            scale_name.clear();
            return false;
        }

        scale_name = parameter_names[scale_index];
        return true;
    }

    // BestFit v2.0.1: shared sample-validation wrapper for SetDefaultParameters across
    // UnivariateDistributionModel, CompetingRisksModel, MixtureModel, and PointProcessModel
    // (C# UnivariateDistribution.TryGetDefaultParameterConstraints, line 582). Catches only
    // sample-argument validation failures (std::out_of_range / std::invalid_argument) and
    // defers them to Validate() via validation_error; other exceptions propagate.
    static bool try_get_default_parameter_constraints(
        const numerics::distributions::UnivariateDistributionBase& distribution,
        const std::vector<double>& sample, std::vector<double>& initials,
        std::vector<double>& lowers, std::vector<double>& uppers,
        std::string& validation_error) {
        validation_error.clear();
        const auto* mle =
            dynamic_cast<const numerics::distributions::IMaximumLikelihoodEstimation*>(&distribution);
        if (mle == nullptr) {
            throw std::runtime_error(
                "Distribution does not implement IMaximumLikelihoodEstimation for default "
                "parameter constraints.");
        }
        try {
            mle->get_parameter_constraints(sample, initials, lowers, uppers);
            return true;
        } catch (const std::out_of_range& ex) {
            initials.clear();
            lowers.clear();
            uppers.clear();
            validation_error = "Error: Automatic parameter initialization for " +
                               distribution_display_name(distribution.type()) + " failed. " +
                               ex.what();
            return false;
        } catch (const std::invalid_argument& ex) {
            initials.clear();
            lowers.clear();
            uppers.clear();
            validation_error = "Error: Automatic parameter initialization for " +
                               distribution_display_name(distribution.type()) + " failed. " +
                               ex.what();
            return false;
        }
    }

    static std::string distribution_display_name(
        numerics::distributions::UnivariateDistributionType type) {
        using T = numerics::distributions::UnivariateDistributionType;
        switch (type) {
            case T::Normal: return "Normal";
            case T::LogNormal: return "Log-Normal";
            case T::LnNormal: return "Ln-Normal";
            case T::Exponential: return "Exponential";
            case T::GammaDistribution: return "Gamma";
            case T::GeneralizedExtremeValue: return "Generalized Extreme Value";
            case T::GeneralizedLogistic: return "Generalized Logistic";
            case T::GeneralizedNormal: return "Generalized Normal";
            case T::GeneralizedPareto: return "Generalized Pareto";
            case T::Gumbel: return "Gumbel";
            case T::KappaFour: return "Kappa Four";
            case T::Logistic: return "Logistic";
            case T::LogPearsonTypeIII: return "Log-Pearson Type III";
            case T::PearsonTypeIII: return "Pearson Type III";
            case T::Weibull: return "Weibull";
            case T::Uniform: return "Uniform";
            case T::Triangular: return "Triangular";
            case T::Pert: return "PERT";
            case T::TruncatedNormal: return "Truncated Normal";
            case T::StudentT: return "Student's t";
            case T::Beta: return "Beta";
            case T::GeneralizedBeta: return "Generalized Beta";
            case T::Pareto: return "Pareto";
            case T::Rayleigh: return "Rayleigh";
            case T::Cauchy: return "Cauchy";
            case T::InverseGamma: return "Inverse Gamma";
            case T::ChiSquared: return "Chi-Squared";
            case T::InverseChiSquared: return "Inverse Chi-Squared";
            case T::Poisson: return "Poisson";
            case T::Binomial: return "Binomial";
            case T::Geometric: return "Geometric";
            case T::Bernoulli: return "Bernoulli";
            case T::UniformDiscrete: return "Uniform Discrete";
            case T::Deterministic: return "Deterministic";
            case T::Empirical: return "Empirical";
            case T::KernelDensity: return "Kernel Density";
            case T::Mixture: return "Mixture";
            case T::CompetingRisks: return "Competing Risks";
            default: return "Distribution";
        }
    }

    std::optional<DataFrame> data_frame_;          // C# _dataFrame (line 43)
    std::vector<QuantilePrior> quantile_priors_;   // C# _quantilePriors (line 48)
    std::vector<QuantilePrior> quantile_priors_true_;  // C# _quantilePriorsTrue (line 55)
    bool use_jeffreys_rule_for_scale_ = true;      // C# _useJeffreysRuleForScale (line 60)
    bool enable_quantile_priors_ = false;          // C# _enableQuantilePriors (line 65)
    bool use_single_quantile_ = false;             // C# _useSingleQuantile (line 70)

   private:
    // Shared by both TryGetJeffreysScaleParameter overloads (C# repeats the ternary inline
    // in each; hoisted here to avoid the duplication -- same 0-vs-1 result either way).
    static std::size_t jeffreys_scale_index(
        const numerics::distributions::UnivariateDistributionBase& distribution) {
        using DistributionType = numerics::distributions::UnivariateDistributionType;
        return (distribution.type() == DistributionType::GammaDistribution ||
                distribution.type() == DistributionType::Weibull)
                   ? 0
                   : 1;
    }

    // Mirrors C# `string.IsNullOrWhiteSpace`: true for an empty or all-whitespace string.
    static bool is_null_or_whitespace(const std::string& value) {
        for (char c : value) {
            if (!std::isspace(static_cast<unsigned char>(c))) return false;
        }
        return true;
    }
};

}  // namespace corehydro::models
