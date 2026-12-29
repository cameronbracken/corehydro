// ported from: RMC-BestFit/src/RMC.BestFit/Models/RatingCurve/RatingCurve.cs @ 0d478ef
//
// Stage-discharge rating curve model using the BaRatin matrix-of-controls framework in ADDITION
// mode (controls accumulate as stage rises), on top of ModelBase (the shared likelihood surface
// the Estimation layer optimizes/samples) and ISimulatable<std::vector<double>> (C#
// ISimulatable<double[]>):
//
//   Q(h) = sum_k alpha_k * (h - xi_k)^beta_k * 1{h > xi_k}   for k in 1..NumberOfSegments (1-3)
//
// where alpha_k = 10^(log10alpha_k) and xi_k = h_k is control k's activation stage (xi_1 = h1 is
// the main-channel cease-to-flow stage, fit directly; for k >= 2 the BaRatin continuity derivation
// collapses the "b" offset to the activation breakpoint, so xi_k = h_k). Parameter vector layout
// (length = 3*NumberOfSegments + 1):
//   1 seg: [h1, log10alpha1, beta1, sigma]
//   2 seg: [h1, log10alpha1, beta1, h2, log10alpha2, beta2, sigma]
//   3 seg: [h1, log10alpha1, beta1, h2, log10alpha2, beta2, h3, log10alpha3, beta3, sigma]
// Errors are modeled in log10-space with residual sigma; likelihood evaluations add the base-10
// change-of-variables Jacobian term `-log(Q_i ln 10)` per aligned pair so densities live on the
// discharge measure (BestFit v2.0.1). Uniform parameter priors are set in SetDefaultParameters;
// the optional Jeffreys 1/sigma scale prior (UseJeffreysRuleForScale, default true) is added on
// top in PriorLogLikelihood / PointwisePriorLogLikelihood.
//
// Structural mirroring: the class/member/method layout follows RatingCurve.cs. The property
// setters that invalidate the aligned-observations cache and re-run SetDefaultParameters() on
// change (StageData/DischargeData/NumberOfSegments, C# lines 169/196/223) preserve that effective
// behavior here; the never-mutate rule is RELAXED for these stateful model objects (per
// .claude/CLAUDE.md), matching the upstream mutable WPF-binding design.
//
// Deliberately NOT ported (documented; C# governs -- deviations noted in task-R1-report.md):
//   - XML: the XElement ctor (C#:118), ToXElement (C#:1063), and the UseJeffreysRuleForScale /
//     NumberOfSegments / UseDefaultFlatPriors XElement attributes -- project-wide non-port.
//   - INotifyPropertyChanged / RaisePropertyChange / Parameter_PropertyChanged: WPF data-binding
//     plumbing, ported as silent no-ops (parameters_ is a plain std::vector, no change
//     notification is threaded through it).
//   - StageData_CollectionChanged / DischargeData_CollectionChanged auto-retrain (C#:270/281):
//     the ported TimeSeries adapter raises no CollectionChanged event; in-place ordinate mutation
//     after construction does NOT auto-invalidate the aligned cache here. Reassigning the series
//     via set_stage_data / set_discharge_data DOES invalidate it (the reassignment path is ported).
//   - IModel Clone() (C#:1041): the C++ core has no virtual IModel::Clone (see model_base.hpp) and
//     no R1 fit path needs a clone, so it is omitted (T1/S4 precedent).
//   - SetParameterValues override (C#:461): the ModelBase base already throws on a wrong-length
//     vector; the C# null-guard is vacuous for a const std::vector& (no null), so the base body is
//     inherited unchanged.
//   - The RatingCurveAnalysis wrapper is a separate class, NOT in R1 scope.
//   - GetDataAlignmentCounts (v2.0.0 addition, C#:611): a GUI-only diagnostic (reports the stage
//     / discharge / date-aligned-pair counts for a properties panel), never consumed by the
//     likelihood/estimation surface. Not ported (matching the BivariateDistribution
//     GetSampleDataAlignmentCounts precedent in bivariate_distribution.hpp).
//
// Default-prior evolution: v2.0.0 widened per-segment coefficient bounds -5..5 -> -10..10 and
// lowered exponent bounds 0.5 -> 0, and extracted date-aligned stage/log-discharge helpers;
// v2.0.1 raised the default exponent lower bound 0 -> 0.1 (`kDefaultExponentLowerBound`,
// `Uniform(0.1, 5.0)`) so controls remain continuous at activation stages, added the cached
// discharge-space log-Jacobian terms `-log(Q_i) - log(ln 10)` to all three likelihood methods,
// and narrowed `validate()` positivity rejection to date-aligned discharges while emitting
// non-fatal warnings for unmatched stage/discharge records and non-positive exponent lower
// bounds.
//
// RNG deviation (documented): the seeded Predict(parameters, stage, seed) overload (C#:915) draws
// its stochastic noise from System.Random (a .NET LCG with no ported equivalent); this port
// substitutes the ported MersenneTwister. Same-seed reproducibility and different-seed divergence
// hold, but the exact seeded VALUES are not C#-reproducible (a P4 concern). GenerateRandomValues
// (C#:1172) and GenerateSyntheticData (C#:1243) use the ported MersenneTwister exactly as the C#
// does (bit-exact -- the C# already uses Numerics.Sampling.MersenneTwister there).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/support/subscript_formatter.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/functions/support/segmented_power_math.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models {

class RatingCurve : public ModelBase, public ISimulatable<std::vector<double>> {
   public:
    using TimeSeries = numerics::data::TimeSeries;

    // One date-aligned observation (C# tuple (DateTime Date, double Stage, double Discharge)).
    struct AlignedObservation {
        numerics::data::DateTime date;
        double stage;
        double discharge;
    };

    // Generated synthetic (stage, discharge) pair of series (C# tuple return, C#:1243).
    struct SyntheticData {
        TimeSeries stage_data;
        TimeSeries discharge_data;
    };

    // Minimum number of date-aligned (stage, discharge) pairs required to fit (C#:650).
    static constexpr int kMinimumAlignedObservations = 10;

    // Default lower bound of every control exponent beta_k and minimum of its default uniform
    // prior (BestFit v2.0.1, C#:659). An added control vanishes at its activation stage only
    // for beta > 0; legacy projects retain stored bounds and receive a validation warning when
    // a lower bound admits zero.
    static constexpr double kDefaultExponentLowerBound = 0.1;

    // --- Construction (C#:92-110). ---

    // Single-segment rating curve with default parameters (C#:92).
    RatingCurve() {
        number_of_segments_ = 1;
        set_default_parameters();
    }

    // Rating curve over a stage series + a discharge series (C#:104). Setting the series
    // invalidates the aligned caches and (per the C# setters) triggers SetDefaultParameters.
    RatingCurve(const TimeSeries& stage_data, const TimeSeries& discharge_data,
                int number_of_segments = 1) {
        stage_data_ = stage_data;
        discharge_data_ = discharge_data;
        invalidate_aligned_caches();
        number_of_segments_ = number_of_segments;
        set_default_parameters();
    }

    // --- Properties. ---

    bool has_stage_data() const { return stage_data_.has_value(); }
    const TimeSeries& stage_data() const { return *stage_data_; }
    void set_stage_data(const TimeSeries& value) {
        // C# unsubscribes/subscribes CollectionChanged here -> no-op in this port.
        stage_data_ = value;
        invalidate_aligned_caches();
        // RaisePropertyChange -> no-op.
        if (use_default_flat_priors()) set_default_parameters();
    }

    bool has_discharge_data() const { return discharge_data_.has_value(); }
    const TimeSeries& discharge_data() const { return *discharge_data_; }
    void set_discharge_data(const TimeSeries& value) {
        discharge_data_ = value;
        invalidate_aligned_caches();
        if (use_default_flat_priors()) set_default_parameters();
    }

    int number_of_segments() const { return number_of_segments_; }
    void set_number_of_segments(int value) {
        if (number_of_segments_ != value) {
            number_of_segments_ = value;
            // Rebuild the parameter list to match the new segment count (C#:237).
            set_default_parameters();
        }
    }

    bool use_jeffreys_rule_for_scale() const { return use_jeffreys_rule_for_scale_; }
    void set_use_jeffreys_rule_for_scale(bool value) {
        if (use_jeffreys_rule_for_scale_ != value) use_jeffreys_rule_for_scale_ = value;
    }

    // Convenience: current parameter values (C# Parameters.Select(x => x.Value).ToArray()).
    std::vector<double> parameter_values() const {
        std::vector<double> v;
        v.reserve(parameters_.size());
        for (const auto& p : parameters_) v.push_back(p.value());
        return v;
    }

    // --- SetDefaultParameters (C#:297, v2.0.0). ---
    void set_default_parameters() override {
        // Stage location/span and the log-space sigma upper bound, both via the extracted
        // helpers below (v2.0.0): date-aligned (stage, discharge>0) pairs are preferred over
        // raw StageData/DischargeData, since the likelihood only ever sees paired observations.
        auto [min_h, range_h] = get_default_prior_stage_scale();
        double sigma_ub = get_default_prior_sigma_upper_bound();

        // Zero-flow stage bounds for segment 1 (h1, the main-channel cease-to-flow stage).
        double h1_min = min_h - range_h;
        double h1_max = min_h + 0.1 * range_h;

        parameters_.clear();

        // Segment 1 location (h1).
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/std::string("Zero-Flow Stage (h") + to_subscript(1) + ")",
            /*value=*/min_h - 0.1 * range_h, /*lower_bound=*/h1_min, /*upper_bound=*/h1_max,
            std::make_unique<numerics::distributions::Uniform>(h1_min, h1_max));

        // Segment 1 coefficient log10(alpha1) and exponent beta1. v2.0.1 raised the default
        // exponent lower bound to kDefaultExponentLowerBound (0.1) so each control vanishes
        // continuously at its activation stage.
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/std::string("Coefficient (\xCE\xB1") + to_subscript(1) + ")",
            /*value=*/0.0, /*lower_bound=*/-10.0, /*upper_bound=*/10.0,
            std::make_unique<numerics::distributions::Uniform>(-10.0, 10.0));
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/std::string("Exponent (\xCE\xB2") + to_subscript(1) + ")",
            /*value=*/2.0, /*lower_bound=*/kDefaultExponentLowerBound, /*upper_bound=*/5.0,
            std::make_unique<numerics::distributions::Uniform>(kDefaultExponentLowerBound, 5.0));

        if (number_of_segments_ >= 2) {
            double h2_min = min_h + 0.2 * range_h;
            double h2_max = min_h + 0.7 * range_h;
            double h2_default = min_h + 0.45 * range_h;

            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Activation Stage (h") + to_subscript(2) + ")",
                /*value=*/h2_default, /*lower_bound=*/h2_min, /*upper_bound=*/h2_max,
                std::make_unique<numerics::distributions::Uniform>(h2_min, h2_max));
            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Coefficient (\xCE\xB1") + to_subscript(2) + ")",
                /*value=*/0.0, /*lower_bound=*/-10.0, /*upper_bound=*/10.0,
                std::make_unique<numerics::distributions::Uniform>(-10.0, 10.0));
            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Exponent (\xCE\xB2") + to_subscript(2) + ")",
                /*value=*/2.0, /*lower_bound=*/kDefaultExponentLowerBound, /*upper_bound=*/5.0,
                std::make_unique<numerics::distributions::Uniform>(kDefaultExponentLowerBound,
                                                                   5.0));
        }

        if (number_of_segments_ >= 3) {
            double h3_min = min_h + 0.5 * range_h;
            // v2.0.0: recomputed as `minH + rangeH` (was the raw `maxH`) -- equal to maxH
            // whenever rangeH == maxH - minH exactly (the ordinary case), but tracks the new
            // helper's floored/finite-guarded span in the degenerate case where maxH - minH
            // would otherwise be < 1.0 or non-finite.
            double h3_max = min_h + range_h;
            double h3_default = min_h + 0.75 * range_h;

            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Activation Stage (h") + to_subscript(3) + ")",
                /*value=*/h3_default, /*lower_bound=*/h3_min, /*upper_bound=*/h3_max,
                std::make_unique<numerics::distributions::Uniform>(h3_min, h3_max));
            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Coefficient (\xCE\xB1") + to_subscript(3) + ")",
                /*value=*/0.0, /*lower_bound=*/-10.0, /*upper_bound=*/10.0,
                std::make_unique<numerics::distributions::Uniform>(-10.0, 10.0));
            parameters_.emplace_back(
                /*owner_name=*/"",
                /*name=*/std::string("Exponent (\xCE\xB2") + to_subscript(3) + ")",
                /*value=*/2.0, /*lower_bound=*/kDefaultExponentLowerBound, /*upper_bound=*/5.0,
                std::make_unique<numerics::distributions::Uniform>(kDefaultExponentLowerBound,
                                                                   5.0));
        }

        // Scale parameter (log-space standard deviation).
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/"Scale (\xCF\x83)", /*value=*/sigma_ub / 3,
            /*lower_bound=*/numerics::kDoubleMachineEpsilon, /*upper_bound=*/sigma_ub,
            std::make_unique<numerics::distributions::Uniform>(numerics::kDoubleMachineEpsilon,
                                                               sigma_ub),
            /*is_positive=*/true);
    }

    // --- GetAlignedObservations (C#:498): date-inner-join, lazily cached. ---
    const std::vector<AlignedObservation>& get_aligned_observations() const {
        if (aligned_observations_cache_) return *aligned_observations_cache_;

        std::vector<AlignedObservation> result;
        if (!stage_data_ || !discharge_data_) {
            aligned_observations_cache_ = std::move(result);
            return *aligned_observations_cache_;
        }

        // C# keys a `Dictionary<DateTime, double>`; an ordered map keyed on the same dates gives
        // the same inner join (lookup only -- no iteration, so no ordering dependence).
        std::map<numerics::data::DateTime, double> discharge_by_date;
        for (int j = 0; j < discharge_data_->count(); ++j)
            discharge_by_date[(*discharge_data_)[j].index()] = (*discharge_data_)[j].value();

        for (int i = 0; i < stage_data_->count(); ++i) {
            numerics::data::DateTime idx = (*stage_data_)[i].index();
            auto it = discharge_by_date.find(idx);
            if (it != discharge_by_date.end())
                result.push_back({idx, (*stage_data_)[i].value(), it->second});
        }
        std::sort(result.begin(), result.end(),
                  [](const AlignedObservation& a, const AlignedObservation& b) {
                      return a.date < b.date;
                  });

        aligned_observations_cache_ = std::move(result);
        return *aligned_observations_cache_;
    }

    // --- DataLogLikelihood (C#:717): discharge-space log density = log10-space Gaussian
    // residual term plus base-10 change-of-variables Jacobian `-log(Q_i ln 10)` per aligned
    // pair (BestFit v2.0.1). ---
    double data_log_likelihood(std::vector<double>& parameters) const override {
        if (!stage_data_ || !discharge_data_) return -std::numeric_limits<double>::infinity();

        const auto& aligned = get_aligned_observations();
        if (static_cast<int>(aligned.size()) < kMinimumAlignedObservations)
            return -std::numeric_limits<double>::infinity();

        for (double v : parameters)
            if (std::isnan(v)) return -std::numeric_limits<double>::infinity();

        if (!validate_segment_ordering(parameters))
            return -std::numeric_limits<double>::infinity();

        double sigma = parameters.back();
        numerics::distributions::Normal norm_dist(0.0, sigma);
        const auto& jacobian = get_log_jacobian_terms();
        double log_lh = 0.0;

        for (std::size_t i = 0; i < aligned.size(); ++i) {
            if (jacobian[i] == -std::numeric_limits<double>::infinity())
                return -std::numeric_limits<double>::infinity();

            double pred_q = predict(parameters, aligned[i].stage);
            if (pred_q <= 0.0) return -std::numeric_limits<double>::infinity();

            double obs_log_q = std::log10(aligned[i].discharge);
            double pred_log_q = std::log10(pred_q);
            double residual = obs_log_q - pred_log_q;
            log_lh += norm_dist.log_pdf(residual) + jacobian[i];
        }
        return log_lh;
    }

    // --- PointwiseDataLogLikelihood (C#:776). ---
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        if (!stage_data_ || !discharge_data_) return {};

        const auto& aligned = get_aligned_observations();
        int n = static_cast<int>(aligned.size());
        if (n == 0) return {};

        for (double v : parameters)
            if (std::isnan(v))
                return std::vector<double>(static_cast<std::size_t>(n),
                                           -std::numeric_limits<double>::infinity());

        if (!validate_segment_ordering(parameters))
            return std::vector<double>(static_cast<std::size_t>(n),
                                       -std::numeric_limits<double>::infinity());

        double sigma = parameters.back();
        numerics::distributions::Normal norm_dist(0.0, sigma);
        const auto& jacobian = get_log_jacobian_terms();
        std::vector<double> result(static_cast<std::size_t>(n));

        for (int i = 0; i < n; ++i) {
            std::size_t idx = static_cast<std::size_t>(i);
            double pred_q = predict(parameters, aligned[idx].stage);
            if (pred_q <= 0.0 || jacobian[idx] == -std::numeric_limits<double>::infinity()) {
                result[idx] = -std::numeric_limits<double>::infinity();
                continue;
            }
            double obs_log_q = std::log10(aligned[idx].discharge);
            double pred_log_q = std::log10(pred_q);
            double residual = obs_log_q - pred_log_q;
            result[idx] = norm_dist.log_pdf(residual) + jacobian[idx];
        }
        return result;
    }

    // --- PointwiseDataLogLikelihoodComponents (C#:838). ---
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        if (!stage_data_ || !discharge_data_) return {};

        const auto& aligned = get_aligned_observations();
        int n = static_cast<int>(aligned.size());
        std::vector<DataComponent> result;
        result.reserve(static_cast<std::size_t>(n));
        if (n == 0) return result;

        for (double v : parameters) {
            if (std::isnan(v)) {
                for (int j = 0; j < n; ++j)
                    result.emplace_back(j, -std::numeric_limits<double>::infinity(),
                                        aligned[static_cast<std::size_t>(j)].stage,
                                        DataComponentType::Exact, 1, std::to_string(j));
                return result;
            }
        }

        if (!validate_segment_ordering(parameters)) {
            for (int i = 0; i < n; ++i)
                result.emplace_back(i, -std::numeric_limits<double>::infinity(),
                                    aligned[static_cast<std::size_t>(i)].stage,
                                    DataComponentType::Exact, 1, std::to_string(i));
            return result;
        }

        double sigma = parameters.back();
        numerics::distributions::Normal norm_dist(0.0, sigma);
        const auto& jacobian = get_log_jacobian_terms();

        for (int i = 0; i < n; ++i) {
            std::size_t idx = static_cast<std::size_t>(i);
            double stage = aligned[idx].stage;
            double pred_q = predict(parameters, stage);
            double log_lh;
            if (pred_q <= 0.0 || jacobian[idx] == -std::numeric_limits<double>::infinity()) {
                log_lh = -std::numeric_limits<double>::infinity();
            } else {
                double obs_log_q = std::log10(aligned[idx].discharge);
                double pred_log_q = std::log10(pred_q);
                double residual = obs_log_q - pred_log_q;
                log_lh = norm_dist.log_pdf(residual) + jacobian[idx];
            }
            result.emplace_back(i, log_lh, stage, DataComponentType::Exact, 1,
                                std::string("Stage=") + format_f2(stage));
        }
        return result;
    }

    // --- PriorLogLikelihood (C#:708): parameter priors + optional Jeffreys 1/sigma. ---
    double prior_log_likelihood(std::vector<double>& parameters) const override {
        if (parameters.size() < parameters_.size())
            return -std::numeric_limits<double>::infinity();

        double sigma = parameters.back();
        double log_lh = 0.0;
        for (std::size_t i = 0; i < parameters_.size(); ++i)
            log_lh += parameters_[i].prior_distribution().log_pdf(parameters[i]);

        if (use_jeffreys_rule_for_scale_)
            log_lh -= sigma > 0 ? std::log(sigma) : std::numeric_limits<double>::infinity();

        if (!numerics::is_finite(log_lh)) return -std::numeric_limits<double>::infinity();
        return log_lh;
    }

    // --- PointwisePriorLogLikelihood (C#:735). ---
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>& parameters) const override {
        std::vector<PriorComponent> result;
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            double ll = parameters_[i].prior_distribution().log_pdf(parameters[i]);
            const std::string& param_name = parameters_[i].owner_name().empty()
                                                ? parameters_[i].name()
                                                : parameters_[i].owner_name();
            result.emplace_back("Parameter Prior: " + param_name, ll,
                                PriorComponentType::ParameterPrior);
        }
        if (use_jeffreys_rule_for_scale_) {
            double sigma = parameters.back();
            double ll = sigma > 0 ? -std::log(sigma) : -std::numeric_limits<double>::infinity();
            result.emplace_back("Jeffreys Scale: \xCF\x83", ll,
                                PriorComponentType::JeffreysScalePrior);
        }
        return result;
    }

    // --- Predict (C#:820): addition-mode segment sum, real-space discharge. ---
    double predict(const std::vector<double>& parameters, double stage) const {
        return numerics::functions::support::segmented_power_addition(
            parameters, number_of_segments_, stage);
    }

    // --- Seeded Predict (C#:915): adds log10-space Normal(0, sigma) noise. MersenneTwister
    // substituted for System.Random (see header). ---
    double predict(const std::vector<double>& parameters, double stage, int seed) const {
        numerics::sampling::MersenneTwister prng(static_cast<std::uint32_t>(seed));
        double sigma = parameters.back();
        numerics::distributions::Normal err_dist(0.0, sigma);
        double log_q = std::log10(predict(parameters, stage));
        log_q += err_dist.inverse_cdf(prng.next_double());
        return std::pow(10, log_q);
    }

    // --- GetLog10Alpha (C#:861): indexer into the fit parameters. ---
    double get_log10_alpha(int segment_one_based, const std::vector<double>& parameters) const {
        if (segment_one_based < 1 || segment_one_based > number_of_segments_)
            throw std::out_of_range("Segment index must be between 1 and " +
                                    std::to_string(number_of_segments_) + ".");
        switch (segment_one_based) {
            case 1:
                return parameters[1];
            case 2:
                return parameters[4];
            case 3:
                return parameters[7];
            default:
                throw std::out_of_range("segment_one_based");
        }
    }

    // --- GetLocation (C#:893): xi_k offset (h1 fit; h_k activation stage for k >= 2). ---
    double get_location(int segment_one_based, const std::vector<double>& parameters) const {
        if (segment_one_based < 1 || segment_one_based > number_of_segments_)
            throw std::out_of_range("Segment index must be between 1 and " +
                                    std::to_string(number_of_segments_) + ".");
        switch (segment_one_based) {
            case 1:
                return parameters[0];
            case 2:
                return parameters[3];
            case 3:
                return parameters[6];
            default:
                return std::numeric_limits<double>::quiet_NaN();
        }
    }

    // --- Residuals (C#:975): log10-space residuals over the aligned observations. ---
    std::vector<double> residuals(const std::vector<double>& parameters) const {
        const auto& aligned = get_aligned_observations();
        std::vector<double> res(aligned.size());
        for (std::size_t i = 0; i < aligned.size(); ++i) {
            double pred_q = predict(parameters, aligned[i].stage);
            res[i] = pred_q <= 0 ? std::numeric_limits<double>::quiet_NaN()
                                 : std::log10(aligned[i].discharge) - std::log10(pred_q);
        }
        return res;
    }

    // --- FittedValues (C#:1005): log10-space fitted values over the aligned observations. ---
    std::vector<double> fitted_values(const std::vector<double>& parameters) const {
        const auto& aligned = get_aligned_observations();
        std::vector<double> fitted(aligned.size());
        for (std::size_t i = 0; i < aligned.size(); ++i) {
            double pred_q = predict(parameters, aligned[i].stage);
            fitted[i] = pred_q <= 0 ? std::numeric_limits<double>::quiet_NaN() : std::log10(pred_q);
        }
        return fitted;
    }

    // --- GenerateRatingTable (C#:1025): [i][0] stage, [i][1] discharge. ---
    std::vector<std::array<double, 2>> generate_rating_table(const std::vector<double>& parameters,
                                                             double min_stage, double max_stage,
                                                             int num_points = 100) const {
        std::vector<std::array<double, 2>> table(static_cast<std::size_t>(num_points));
        double step_size = (max_stage - min_stage) / (num_points - 1);
        for (int i = 0; i < num_points; ++i) {
            double stage = min_stage + i * step_size;
            table[static_cast<std::size_t>(i)][0] = stage;
            table[static_cast<std::size_t>(i)][1] = predict(parameters, stage);
        }
        return table;
    }

    // --- Validate (C#:1079). ---
    ValidationResult validate() const override {
        ValidationResult result;  // is_valid = true

        if (!stage_data_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Stage time series is missing. Please select a valid time series.");
        }
        if (!discharge_data_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Discharge time series is missing. Please select a valid time series.");
        }

        if (stage_data_ && discharge_data_) {
            // Validation must see in-place edits of either series, so the alignment is rebuilt.
            invalidate_aligned_caches();
            const auto& aligned = get_aligned_observations();
            int aligned_count = static_cast<int>(aligned.size());
            if (aligned_count < kMinimumAlignedObservations) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: Stage and discharge time series must share at least " +
                    std::to_string(kMinimumAlignedObservations) +
                    " common dates to fit a rating curve (found " + std::to_string(aligned_count) +
                    ").");
            }

            // Only date-aligned pairs enter the log-space likelihood, so only they must be
            // positive and finite (BestFit v2.0.1).
            int non_positive_aligned = 0;
            std::set<numerics::data::DateTime> aligned_dates;
            for (const auto& pair : aligned) {
                aligned_dates.insert(pair.date);
                if (!(pair.discharge > 0.0) || !numerics::is_finite(pair.discharge))
                    ++non_positive_aligned;
            }
            if (non_positive_aligned > 0) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: All date-aligned discharge values must be positive (log-space model "
                    "requires Q > 0); " +
                    std::to_string(non_positive_aligned) + " aligned value(s) are not.");
            }

            // Records without a partner date never enter the likelihood; report them instead of
            // rejecting the fit.
            int unmatched_discharge = 0;
            int unmatched_non_positive = 0;
            for (int j = 0; j < discharge_data_->count(); ++j) {
                if (aligned_dates.count((*discharge_data_)[j].index()) > 0) continue;
                ++unmatched_discharge;
                double v = (*discharge_data_)[j].value();
                if (!(v > 0.0) || !numerics::is_finite(v)) ++unmatched_non_positive;
            }
            int unmatched_stage = 0;
            for (int i = 0; i < stage_data_->count(); ++i) {
                if (aligned_dates.count((*stage_data_)[i].index()) == 0) ++unmatched_stage;
            }
            if (unmatched_discharge > 0 || unmatched_stage > 0) {
                std::string detail =
                    unmatched_non_positive > 0
                        ? ("; " + std::to_string(unmatched_non_positive) +
                           " of the ignored discharge record(s) are nonpositive")
                        : std::string();
                result.validation_messages.push_back(
                    "Warning: " + std::to_string(unmatched_stage) + " stage and " +
                    std::to_string(unmatched_discharge) +
                    " discharge record(s) are unmatched by date and are ignored by the "
                    "rating-curve likelihood" +
                    detail + ".");
            }
        }

        if (number_of_segments_ < 1 || number_of_segments_ > 3) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Number of segments must be between 1 and 3.");
        }

        int expected_params = number_of_segments_ * 3 + 1;
        if (static_cast<int>(parameters_.size()) != expected_params) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Expected " + std::to_string(expected_params) + " parameters but found " +
                std::to_string(parameters_.size()) + ".");
        }

        for (const auto& p : parameters_) {
            ValidationResult v = p.validate();
            if (!v.is_valid) {
                result.is_valid = false;
                for (const auto& m : v.validation_messages) result.validation_messages.push_back(m);
            }
        }

        if (!parameters_.empty()) {
            std::vector<double> param_values = parameter_values();
            if (!validate_segment_ordering(param_values)) {
                result.is_valid = false;
                // C# message uses Greek subscript glyphs; ASCII-normalized here (keeps the
                // "Segment ordering" token the tests key on). See task-R1-report.md.
                result.validation_messages.push_back(
                    "Error: Segment ordering invalid. Require h1 < h2 < h3.");
            }

            // An exponent bound that admits zero allows a curve that jumps by 10^a at its
            // activation stage; legacy projects keep their stored bounds, so warn rather than
            // reject (BestFit v2.0.1).
            for (int segment = 0; segment < number_of_segments_; ++segment) {
                std::size_t exponent_index = static_cast<std::size_t>(3 * segment + 2);
                if (exponent_index >= parameters_.size()) break;
                const auto& exponent = parameters_[exponent_index];
                if (!(exponent.lower_bound() > 0.0)) {
                    result.validation_messages.push_back(
                        "Warning: " + exponent.name() + " lower bound " +
                        format_g4(exponent.lower_bound()) +
                        " admits a zero exponent, for which the rating curve is not continuous at "
                        "its activation stage; set a positive lower bound (new analyses use " +
                        format_g4(kDefaultExponentLowerBound) + ").");
                }
            }
        }

        return result;
    }

    // --- GenerateRandomValues (C#:1172): ISimulatable entry point. Bit-exact MersenneTwister. ---
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");
        if (!stage_data_ || stage_data_->count() == 0)
            throw std::runtime_error(
                "StageData cannot be null or empty when generating random values.");
        if (parameters_.empty())
            throw std::runtime_error("Parameters must be set before generating random values.");

        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();
        numerics::distributions::Normal normal(0.0, 1.0);

        double sigma = parameters_.back().value();
        std::vector<double> param_values = parameter_values();

        std::vector<double> result(static_cast<std::size_t>(sample_size));
        for (int i = 0; i < sample_size; ++i) {
            int stage_index = rng.next(0, stage_data_->count());
            double stage = (*stage_data_)[stage_index].value();
            double pred_q = predict(param_values, stage);
            double log_q = std::log10(pred_q) + sigma * normal.inverse_cdf(rng.next_double());
            result[static_cast<std::size_t>(i)] = std::pow(10, log_q);
        }
        return result;
    }

    // --- GenerateSyntheticData (C#:1243): synthetic (stage, discharge) series with log-normal
    // error. Bit-exact MersenneTwister (as in the C#). ---
    SyntheticData generate_synthetic_data(int sample_size, double min_stage, double max_stage,
                                          int seed = -1) const {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");
        if (min_stage >= max_stage)
            throw std::out_of_range("Minimum stage must be less than maximum stage.");
        if (parameters_.empty())
            throw std::runtime_error("Parameters must be set before generating synthetic data.");

        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();

        double sigma = parameters_.back().value();
        numerics::distributions::Normal normal(0.0, sigma);
        std::vector<double> param_values = parameter_values();

        std::vector<std::pair<double, double>> pairs(static_cast<std::size_t>(sample_size));
        for (int i = 0; i < sample_size; ++i) {
            double stage = min_stage + rng.next_double() * (max_stage - min_stage);
            double pred_q = predict(param_values, stage);
            double log_q = std::log10(pred_q) + normal.inverse_cdf(rng.next_double());
            pairs[static_cast<std::size_t>(i)] = {stage, std::pow(10, log_q)};
        }

        std::sort(pairs.begin(), pairs.end(),
                  [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
                      return a.first < b.first;
                  });

        std::vector<double> sorted_stages(static_cast<std::size_t>(sample_size));
        std::vector<double> sorted_discharges(static_cast<std::size_t>(sample_size));
        for (int i = 0; i < sample_size; ++i) {
            sorted_stages[static_cast<std::size_t>(i)] = pairs[static_cast<std::size_t>(i)].first;
            sorted_discharges[static_cast<std::size_t>(i)] =
                pairs[static_cast<std::size_t>(i)].second;
        }

        // C# starts the index at DateTime(2000,1,1), and since P6 so does this port.
        const numerics::data::DateTime start(2000, 1, 1);
        return {TimeSeries(numerics::data::TimeInterval::OneDay, start, sorted_stages),
                TimeSeries(numerics::data::TimeInterval::OneDay, start, sorted_discharges)};
    }

   private:
    // Invalidates the aligned-observation and change-of-variables caches after any stage or
    // discharge data change (BestFit v2.0.1, C#:665).
    void invalidate_aligned_caches() const {
        aligned_observations_cache_.reset();
        log_jacobian_terms_cache_.reset();
    }

    // Cached base-10 change-of-variables terms `-log(Q_i ln 10)`, one per aligned pair in
    // get_aligned_observations() order (BestFit v2.0.1, C#:685). Non-positive or non-finite
    // aligned discharges yield `-infinity`.
    const std::vector<double>& get_log_jacobian_terms() const {
        const auto& aligned = get_aligned_observations();
        if (log_jacobian_terms_cache_ && log_jacobian_terms_cache_->size() == aligned.size())
            return *log_jacobian_terms_cache_;

        std::vector<double> terms(aligned.size());
        const double log_ln10 = std::log(std::log(10.0));
        for (std::size_t i = 0; i < aligned.size(); ++i) {
            double discharge = aligned[i].discharge;
            terms[i] = (discharge > 0.0 && numerics::is_finite(discharge))
                           ? (-std::log(discharge) - log_ln10)
                           : -std::numeric_limits<double>::infinity();
        }

        log_jacobian_terms_cache_ = std::move(terms);
        return *log_jacobian_terms_cache_;
    }

    // --- ValidateSegmentOrdering (C#:771): enforce h1 < h2 < h3 over the present segments. ---
    bool validate_segment_ordering(const std::vector<double>& parameters) const {
        if (number_of_segments_ == 1) return true;

        int expected_length = 3 * number_of_segments_ + 1;
        if (static_cast<int>(parameters.size()) < expected_length) return false;

        double h1 = parameters[0];
        double h2 = parameters[3];
        if (number_of_segments_ == 2) return h1 < h2;
        if (number_of_segments_ == 3) {
            double h3 = parameters[6];
            return h1 < h2 && h2 < h3;
        }
        return true;
    }

    // --- GetDefaultPriorStageScale (C#:441, v2.0.0). --------------------------------------
    // The stage location and span used to build the weakly-informative default priors in
    // SetDefaultParameters. Date-aligned (stage, discharge>0) pairs are preferred (the
    // likelihood only ever sees paired observations); falls back to all finite stage
    // observations so default construction stays robust while StageData exists but
    // DischargeData is not yet set (or no pair aligns).
    std::pair<double, double> get_default_prior_stage_scale() const {
        std::vector<double> stages = get_default_prior_stage_values();
        if (stages.empty()) return {0.0, 10.0};

        double min_stage = stages[0];
        double max_stage = stages[0];
        for (double s : stages) {
            if (s < min_stage) min_stage = s;
            if (s > max_stage) max_stage = s;
        }
        double span = max_stage - min_stage;

        if (!std::isfinite(min_stage)) min_stage = 0.0;
        if (!std::isfinite(span) || span < 1.0) span = 1.0;

        return {min_stage, span};
    }

    // --- GetDefaultPriorStageValues (C#:467, v2.0.0). --------------------------------------
    std::vector<double> get_default_prior_stage_values() const {
        std::vector<double> result;
        if (stage_data_ && discharge_data_) {
            for (const auto& obs : get_aligned_observations())
                if (std::isfinite(obs.stage) && std::isfinite(obs.discharge) && obs.discharge > 0)
                    result.push_back(obs.stage);
            if (!result.empty()) return result;
        }

        if (!stage_data_) return result;
        for (int i = 0; i < stage_data_->count(); ++i) {
            double v = (*stage_data_)[i].value();
            if (std::isfinite(v)) result.push_back(v);
        }
        return result;
    }

    // --- GetDefaultPriorSigmaUpperBound (C#:498, v2.0.0). ----------------------------------
    // Upper bound for the log-space residual-scale prior: 3 standard deviations of log10
    // discharge (aligned pairs preferred, see GetDefaultPriorLogDischarges), rounded up;
    // falls back to the constant default when there is not enough data to estimate a spread.
    double get_default_prior_sigma_upper_bound() const {
        constexpr double kDefaultSigmaUpperBound = 2.0;

        std::vector<double> log_q = get_default_prior_log_discharges();
        if (log_q.size() > 1) {
            double std_dev_log_q = numerics::data::standard_deviation(log_q);
            double sigma_upper_bound = std::ceil(std_dev_log_q * 3.0);
            if (std::isfinite(sigma_upper_bound) &&
                sigma_upper_bound > numerics::kDoubleMachineEpsilon)
                return sigma_upper_bound;
        }
        return kDefaultSigmaUpperBound;
    }

    // --- GetDefaultPriorLogDischarges (C#:522, v2.0.0). ------------------------------------
    std::vector<double> get_default_prior_log_discharges() const {
        std::vector<double> result;
        if (stage_data_ && discharge_data_) {
            for (const auto& obs : get_aligned_observations()) {
                if (!(std::isfinite(obs.stage) && std::isfinite(obs.discharge) && obs.discharge > 0))
                    continue;
                double log_q = std::log10(obs.discharge);
                if (std::isfinite(log_q)) result.push_back(log_q);
            }
            if (!result.empty()) return result;
        }

        if (!discharge_data_) return result;
        for (int i = 0; i < discharge_data_->count(); ++i) {
            double v = (*discharge_data_)[i].value();
            if (!(std::isfinite(v) && v > 0)) continue;
            double log_q = std::log10(v);
            if (std::isfinite(log_q)) result.push_back(log_q);
        }
        return result;
    }

    // Approximates C#'s $"Stage={stage:F2}" (fixed 2-decimal; not oracle-checked).
    static std::string format_f2(double value) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.2f", value);
        return std::string(buf);
    }

    // Approximates C#'s value.ToString("G4", CultureInfo.InvariantCulture).
    static std::string format_g4(double value) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.4g", value);
        return std::string(buf);
    }

    std::optional<TimeSeries> stage_data_;
    std::optional<TimeSeries> discharge_data_;
    int number_of_segments_ = 1;
    bool use_jeffreys_rule_for_scale_ = true;

    // Lazily-built, invalidated on series reassignment and in validate() (C#:160/169). Mutable
    // so const likelihood/validation methods can populate/invalidate them.
    mutable std::optional<std::vector<AlignedObservation>> aligned_observations_cache_;
    mutable std::optional<std::vector<double>> log_jacobian_terms_cache_;
};

}  // namespace corehydro::models
