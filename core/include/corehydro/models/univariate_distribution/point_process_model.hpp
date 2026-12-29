// ported from: src/RMC.BestFit/Models/UnivariateDistribution/PointProcessModel.cs @ 0d478ef
//
// Point-process model for peaks-over-threshold (POT) data: an underlying Poisson process for
// exceedance times and GEV (or seasonal two-GEV) models for magnitudes, wrapped around the
// ported Numerics `CompetingRisks` with GEV-only components. Supports censored, interval,
// threshold, and uncertain data, parameter priors, and optional quantile priors. Derives
// from `UnivariateDistributionModelBase` and implements `ISimulatable<std::vector<double>>`
// (C# ISimulatable<double[]>) and `IUnivariateModel`.
//
// Nullability mapping:
//   - C# `CompetingRisks? Distribution` is genuinely nullable, so the wrapped distribution
//     is a `std::unique_ptr<CompetingRisks>`; `distribution()` returns the raw pointer (it
//     doubles as the covariant IUnivariateModel::distribution() override).
//   - C# `DataFrame = null` maps to the base's never-set optional (see the base header).
//   - C# `CompetingRisks.CorrelationMatrix` is nullable (`double[,]?`); the ported C++
//     `CompetingRisks::correlation_matrix()` uses an empty matrix to mean "unset", so
//     `validate()` maps an empty matrix to `std::nullopt` before invoking
//     `correlation_matrix_utilities::try_validate(...)`.
//
// BestFit v2.0.1 updates:
//   - Seasonal `set_ams_data()` requires every exact observation to carry a valid date (no
//     Jan-1 substitution) and computes `pot_days_` in exact-series positional order via
//     elapsed-day `get_block_day(...)` (fixing the upstream `shift_dates_by_month` sort bug).
//   - Seasonal annualization fixes the Gumbel-limit sign (`xi_hat = xi + alpha * log(p)`)
//     and aligns the zero-shape threshold to `|kappa| < 1E-4` in both `set_parameter_values`
//     and `get_distribution`; continuous changepoint proposals are floored to ordered integer
//     days `1 <= k1 < k2 <= 366` via `try_get_effective_change_points(...)`.
//   - Seasonal non-exact observations (uncertain, interval, threshold) and seasonal single
//     quantile priors evaluate against the exposure-annualized `get_distribution(parameters)`;
//     three-quantile priors use `numerics::distributions::log_abs_quantile_jacobian(...)`.
//   - Empirical event rate (`lambda()` / `empirical_event_rate()`) counts exact POT events
//     only (`empirical_event_count()`); default `total_years` prefers stored
//     `DataFrame::point_process_observation_years()` over exact-series span inference and
//     tracks `is_total_years_inferred()`; `set_data_frame` preserves explicit exposure when
//     `!use_defaults()`; `clone()` preserves exposure flags and refreshes `lambda_`.
//   - Histogram-informed seasonal changepoint defaults (circular `[1,2,1]/4` smoothing,
//     chi^2 > 19.675 valley detection, broad fallback `[1, bit_decrement(251)]` /
//     `[200, bit_decrement(367)]`) and deferred `try_get_default_parameter_constraints` errors
//     with editable placeholder parameters on short/degenerate samples.
//   - Madsen Poisson-GPA simulation rewrite for `generate_random_values(sample_size, seed)`,
//     `generate_pot_time_series(sample_size, seed)`, and
//     `generate_pot_time_series(start_date, duration_years, seed)`, matching C# PRNG call
//     order bit-for-bit.
//
// Clone(): C# aliases the DataFrame into `new PointProcessModel(DataFrame, Distribution!)`;
// the value-typed move-only C++ frame is DEEP-COPIED instead, and a model with no frame or a
// null distribution cannot be cloned (std::invalid_argument).
//
// SKIPPED (project-wide deferrals): the XElement ctor and ToXElement -- XML serialization;
// INotifyPropertyChanged / RaisePropertyChange / event (un)subscription; the
// [Category]/[DisplayName]/[Description]/[Browsable] attributes. The C#
// DataFrame_PropertyChanged handler ports as the explicit-invalidation
// data_frame_property_changed() override.
//
// EXCEPTION-TYPE MAPPING for THIS file: C# ArgumentNullException/ArgumentException ->
// std::invalid_argument; ArgumentOutOfRangeException -> std::out_of_range;
// InvalidOperationException (and null distribution / IStandardError cast failures) ->
// std::runtime_error; OverflowException -> std::overflow_error.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/support/correlation_matrix_utilities.hpp"
#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/i_univariate_model.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/quantile_prior.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/support/subscript_formatter.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/univariate_distribution/base/univariate_distribution_model_base.hpp"
#include "corehydro/numerics/data/probability.hpp"
#include "corehydro/numerics/data/time_series/support/time_block_window.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/generalized_pareto.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/poisson.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/standard_error_extensions.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/integration/integration.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"
#include "corehydro/numerics/utilities/dotnet_sort.hpp"

namespace corehydro::models {

class PointProcessModel : public UnivariateDistributionModelBase,
                          public ISimulatable<std::vector<double>>,
                          public IUnivariateModel {
   public:
    using DistributionBase = numerics::distributions::UnivariateDistributionBase;
    using DistributionType = numerics::distributions::UnivariateDistributionType;
    using CompetingRisks = numerics::distributions::CompetingRisks;
    using GeneralizedExtremeValue = numerics::distributions::GeneralizedExtremeValue;
    using GeneralizedPareto = numerics::distributions::GeneralizedPareto;
    using TimeBlockWindow = numerics::data::TimeBlockWindow;

    // --- Construction (C# region, lines 42-137) ---------------------------------------------

    // C# parameterless ctor (line 48): default (non-seasonal) competing risks distribution via
    // SetDistribution() -- field assignment, no property-setter side effects.
    PointProcessModel() { set_distribution(); }

    // C# `PointProcessModel(DataFrame, CompetingRisks)` (line 59).
    PointProcessModel(DataFrame data_frame, const CompetingRisks& distribution) {
        set_distribution(clone_competing_risks(distribution));
        set_data_frame(std::move(data_frame));
    }

    // SKIPPED: the XElement ctor (C# line 75) -- XML serialization is a project-wide deferral.

    // Move-only, like the base (deep copies go through clone()).
    PointProcessModel(PointProcessModel&&) = default;
    PointProcessModel& operator=(PointProcessModel&&) = default;

    // --- Members (C# region, lines 139-468) ------------------------------------------------

    // C# `IsSupportedDistributionType` (line 158): GEV only.
    static bool is_supported_distribution_type(DistributionType distribution_type) {
        return distribution_type == DistributionType::GeneralizedExtremeValue;
    }

    // C# `DataFrame` override (line 183): preserves explicit `total_years_` when
    // `!use_defaults_` and refreshes `lambda_`.
    void set_data_frame(DataFrame data_frame) override {
        data_frame_ = std::move(data_frame);
        data_frame_->process_threshold_series();

        set_ams_data();
        if (use_defaults_)
            set_default_threshold_and_total_years(std::nullopt, true);
        else
            calculate_lambda();

        if (use_default_flat_priors()) set_default_parameters();
    }

    // IUnivariateModel's data_frame() accessors.
    DataFrame& data_frame() override { return *data_frame_; }
    const DataFrame& data_frame() const override { return *data_frame_; }

    // C# `Distribution` property (line 221; nullable -- nullptr == C# null).
    bool has_distribution() const { return distribution_ != nullptr; }
    CompetingRisks* distribution() { return distribution_.get(); }
    const CompetingRisks* distribution() const override { return distribution_.get(); }

    // C# setter (line 224): assign, then SetDefaultParameters + SetDefaultQuantilePriors.
    void set_distribution(std::unique_ptr<CompetingRisks> distribution) {
        distribution_ = std::move(distribution);
        set_default_parameters();
        set_default_quantile_priors();
    }

    // C# `IsNonstationary => false` (line 242).
    bool is_nonstationary() const override { return false; }

    // C# `AMSDataFrame` (line 247).
    const DataFrame& ams_data_frame() const { return ams_data_frame_; }

    // C# `POTDays` (line 252): one-based block day for each exact POT event.
    const std::vector<int>& pot_days() const { return pot_days_; }

    // C# `Lambda` (line 261): empirical exact POT events per year (alias of
    // `empirical_event_rate()`).
    double lambda() const { return lambda_; }

    // C# `EmpiricalEventCount` (line 270): exact observations treated as Poisson POT events.
    int empirical_event_count() const {
        return has_data_frame() ? static_cast<int>(data_frame().exact_series().count()) : 0;
    }

    // C# `EmpiricalEventRate` (line 276): exact events divided by `total_years()`.
    double empirical_event_rate() const { return lambda_; }

    // C# `FittedThresholdIntensity` (line 286): fitted total threshold intensity per year.
    double fitted_threshold_intensity() const {
        double total = 0.0, s1 = 0.0, s2 = 0.0, w1 = 0.0, w2 = 0.0;
        return try_get_fitted_intensities(total, s1, s2, w1, w2)
                   ? total
                   : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `FittedSeasonOneThresholdIntensity` (line 299).
    double fitted_season_one_threshold_intensity() const {
        double total = 0.0, first = 0.0, s2 = 0.0, w1 = 0.0, w2 = 0.0;
        return is_seasonal_ && try_get_fitted_intensities(total, first, s2, w1, w2)
                   ? first
                   : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `FittedSeasonTwoThresholdIntensity` (line 312).
    double fitted_season_two_threshold_intensity() const {
        double total = 0.0, s1 = 0.0, second = 0.0, w1 = 0.0, w2 = 0.0;
        return is_seasonal_ && try_get_fitted_intensities(total, s1, second, w1, w2)
                   ? second
                   : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `SeasonOneExposureWeight` (line 325).
    double season_one_exposure_weight() const {
        double total = 0.0, s1 = 0.0, s2 = 0.0, first_weight = 0.0, w2 = 0.0;
        return is_seasonal_ && try_get_fitted_intensities(total, s1, s2, first_weight, w2)
                   ? first_weight
                   : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `SeasonTwoExposureWeight` (line 338).
    double season_two_exposure_weight() const {
        double total = 0.0, s1 = 0.0, s2 = 0.0, w1 = 0.0, second_weight = 0.0;
        return is_seasonal_ && try_get_fitted_intensities(total, s1, s2, w1, second_weight)
                   ? second_weight
                   : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `IsTotalYearsInferred` (line 352).
    bool is_total_years_inferred() const { return is_total_years_inferred_; }

    // C# `Threshold` (line 361).
    double threshold() const { return threshold_; }
    void set_threshold(double value) {
        if (!almost_equals(threshold_, value)) {
            threshold_ = value;
        }
    }

    // C# `TotalYears` (line 381): setting TotalYears always marks exposure explicit and clears
    // `is_total_years_inferred_`, even when set to its current value.
    double total_years() const { return total_years_; }
    void set_total_years(double value) {
        total_years_ = value;
        total_years_explicit_ = true;
        is_total_years_inferred_ = false;
        calculate_lambda();
    }

    // C# `UseDefaults` (line 409).
    bool use_defaults() const { return use_defaults_; }
    void set_use_defaults(bool value) {
        if (use_defaults_ != value) {
            use_defaults_ = value;
            if (use_defaults_)
                set_default_threshold_and_total_years(std::nullopt, true);
            else
                total_years_explicit_ = numerics::is_finite(total_years_) && total_years_ > 0.0;
        }
    }

    // C# `IsSeasonal` (line 432).
    bool is_seasonal() const { return is_seasonal_; }
    void set_is_seasonal(bool value) {
        if (is_seasonal_ != value) {
            is_seasonal_ = value;
            set_distribution();
            set_ams_data();
            set_default_parameters();
        }
    }

    // C# `TimeBlock` (line 455).
    TimeBlockWindow time_block() const { return time_block_; }
    void set_time_block(TimeBlockWindow value) {
        if (time_block_ != value) {
            time_block_ = value;
            set_ams_data();
            if (use_default_flat_priors()) set_default_parameters();
        }
    }

    // C# `StartMonth` (line 478).
    int start_month() const { return start_month_; }
    void set_start_month(int value) {
        if (start_month_ != value) {
            start_month_ = value;
            set_ams_data();
            if (use_default_flat_priors()) set_default_parameters();
        }
    }

    // --- Methods (C# region, lines 494-3018) ------------------------------------------------

    // C# `SetDefaultThresholdAndTotalYears(double? peaksOverThreshold = null, bool
    // forceTotalYears = false)` (line 532): preserves stored
    // `DataFrame::point_process_observation_years()` when available; falls back to exact-series
    // `index_span()` (or 1.0 when empty) and sets `is_total_years_inferred_` accordingly.
    void set_default_threshold_and_total_years(
        std::optional<double> peaks_over_threshold = std::nullopt,
        bool force_total_years = false) {
        if (!has_data_frame()) return;

        if (data_frame().exact_series().count() > 0) {
            double exact_minimum = data_frame().exact_series().minimum_value();
            if (peaks_over_threshold.has_value() &&
                numerics::is_finite(*peaks_over_threshold) &&
                *peaks_over_threshold < exact_minimum) {
                set_threshold(*peaks_over_threshold);
            } else {
                set_threshold(bit_decrement(exact_minimum));
            }
        } else {
            std::vector<double> minima;

            if (data_frame().uncertain_series().count() > 0)
                minima.push_back(data_frame().uncertain_series().minimum_value());
            if (data_frame().interval_series().count() > 0)
                minima.push_back(data_frame().interval_series().minimum_value());

            if (!minima.empty())
                set_threshold(bit_decrement(*std::min_element(minima.begin(), minima.end())));
        }

        if (force_total_years || !total_years_explicit_) {
            bool has_source_exposure = has_stored_source_exposure();
            double inferred = has_source_exposure
                                  ? data_frame().point_process_observation_years()
                                  : (data_frame().exact_series().count() > 0
                                         ? static_cast<double>(
                                               data_frame().exact_series().index_span())
                                         : 1.0);

            if (!almost_equals(total_years_, inferred)) {
                total_years_ = inferred;
            }
            total_years_explicit_ = false;
            is_total_years_inferred_ = !has_source_exposure;
        }

        calculate_lambda();
    }

    // C# `CalculateLambda` (line 592): exact POT events per year only (non-exact observations
    // are not Poisson arrival events).
    void calculate_lambda() {
        lambda_ = (!has_data_frame() || !numerics::is_finite(total_years_) || total_years_ <= 0.0)
                      ? std::numeric_limits<double>::quiet_NaN()
                      : static_cast<double>(empirical_event_count()) / total_years_;
    }

    // C# `SetAMSData` (line 611): non-seasonal groups exact series by index (first-appearance
    // order); seasonal rejects undated exact observations and populates `pot_days_` in exact-
    // series positional order using elapsed-day `get_block_day(...)`.
    void set_ams_data() {
        ams_data_frame_ = DataFrame();
        pot_days_.clear();

        if (!has_data_frame() || data_frame().exact_series().count() == 0) {
            return;
        }

        if (is_seasonal_) {
            for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
                if (data_frame().exact_series()[i].date_time() == numerics::data::DateTime()) {
                    return;
                }
            }
        }

        try {
            if (!is_seasonal_) {
                std::vector<std::pair<int, double>> max_by_index;
                std::unordered_map<int, std::size_t> position;
                for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
                    const ExactData& item = data_frame().exact_series()[i];
                    auto found = position.find(item.index());
                    if (found == position.end()) {
                        position.emplace(item.index(), max_by_index.size());
                        max_by_index.emplace_back(item.index(), item.value());
                    } else if (item.value() > max_by_index[found->second].second) {
                        max_by_index[found->second].second = item.value();
                    }
                }
                for (const auto& item : max_by_index) {
                    ams_data_frame_.exact_series().add(ExactData(item.first, item.second));
                }
            } else {
                numerics::data::TimeSeries ts(numerics::data::TimeInterval::Irregular);
                for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
                    const ExactData& exact = data_frame().exact_series()[i];
                    ts.add(numerics::data::TimeSeries::Ordinate(exact.date_time(), exact.value()));
                }

                ams_data_frame_.create_block_series(ts, time_block_,
                                                    numerics::data::BlockFunctionType::Maximum,
                                                    numerics::data::SmoothingFunctionType::None,
                                                    start_month_);

                pot_days_.reserve(static_cast<std::size_t>(ts.count()));
                for (int i = 0; i < ts.count(); ++i) {
                    pot_days_.push_back(get_block_day(ts[i].index()));
                }
            }
        } catch (const std::exception&) {
            // C# swallows every exception here (Debug.WriteLine only); Validate() reports
            // any resulting empty AMS frame or invalid StartMonth.
        }
    }

    // C# `SetDistribution` (line 664).
    void set_distribution() {
        std::vector<std::unique_ptr<DistributionBase>> components;
        components.push_back(std::make_unique<GeneralizedExtremeValue>());
        if (is_seasonal_) components.push_back(std::make_unique<GeneralizedExtremeValue>());

        auto dist = std::make_unique<CompetingRisks>(std::move(components));
        dist->minimum_of_random_variables = false;
        dist->set_dependency(numerics::data::probability::DependencyType::Independent);
        distribution_ = std::move(dist);
    }

    // C# `SetDefaultParameters` override (line 690): validates AMS constraints via
    // `try_get_default_parameter_constraints` BEFORE clearing `parameters_` (retaining
    // editable parameters or creating editable placeholders on failure, reported by
    // `validate()`); populates histogram-informed or broad seasonal changepoint defaults when
    // `component_count() > 1`.
    void set_default_parameters() override {
        default_parameter_initialization_error_.clear();

        struct ComponentConstraints {
            std::vector<double> initials;
            std::vector<double> lowers;
            std::vector<double> uppers;
        };
        std::vector<ComponentConstraints> initialization_constraints;

        if (distribution_ != nullptr && has_data_frame() && data_frame().validate().is_valid &&
            distribution_->component_count() > 0) {
            std::vector<double> initialization_sample;
            initialization_sample.reserve(ams_data_frame_.exact_series().count());
            for (std::size_t i = 0; i < ams_data_frame_.exact_series().count(); ++i)
                initialization_sample.push_back(ams_data_frame_.exact_series()[i].value());

            initialization_constraints.reserve(
                static_cast<std::size_t>(distribution_->component_count()));
            for (int i = 0; i < distribution_->component_count(); ++i) {
                ComponentConstraints c;
                bool ok = true;
                // Numerics v2.2.0 `GeneralizedExtremeValue.GetParameterConstraints` validates
                // `ValidateSample(sample, 4)` before computing L-moment constraints
                // (GeneralizedExtremeValue.cs @ 7e8e8d1 line 538). Enforce that contract here
                // too in case the underlying GEV header has not yet added the call.
                if (distribution_->component(i).type() ==
                    DistributionType::GeneralizedExtremeValue) {
                    try {
                        numerics::distributions::distribution_numerics::validate_sample(
                            initialization_sample, 4);
                    } catch (const std::out_of_range& ex) {
                        default_parameter_initialization_error_ =
                            "Error: Automatic parameter initialization for " +
                            distribution_display_name(distribution_->component(i).type()) +
                            " failed. " + ex.what();
                        ok = false;
                    } catch (const std::invalid_argument& ex) {
                        default_parameter_initialization_error_ =
                            "Error: Automatic parameter initialization for " +
                            distribution_display_name(distribution_->component(i).type()) +
                            " failed. " + ex.what();
                        ok = false;
                    }
                }
                if (ok) {
                    ok = try_get_default_parameter_constraints(
                        distribution_->component(i), initialization_sample, c.initials, c.lowers,
                        c.uppers, default_parameter_initialization_error_);
                }
                if (!ok) {
                    if (parameters_.empty()) {
                        if (distribution_->component_count() > 1)
                            add_default_change_point_parameters();
                        for (int comp_idx = 0; comp_idx < distribution_->component_count();
                             ++comp_idx) {
                            const DistributionBase& dist = distribution_->component(comp_idx);
                            std::vector<std::string> names = dist.parameter_names();
                            std::vector<double> values = dist.get_parameters();
                            for (int j = 0; j < dist.number_of_parameters(); ++j) {
                                std::size_t sj = static_cast<std::size_t>(j);
                                ModelParameter mp;
                                mp.set_owner_name(
                                    is_seasonal_ ? "D" + std::to_string(comp_idx + 1) : "");
                                mp.set_name(sj < names.size() ? names[sj] : "");
                                mp.set_value(values[sj]);
                                parameters_.push_back(std::move(mp));
                            }
                        }
                    }
                    return;
                }
                initialization_constraints.push_back(std::move(c));
            }
        }

        parameters_.clear();

        if (distribution_ == nullptr || !has_data_frame() || !data_frame().validate().is_valid ||
            distribution_->component_count() == 0) {
            return;
        }

        if (distribution_->component_count() > 1) add_default_change_point_parameters();

        for (int i = 0; i < distribution_->component_count(); ++i) {
            const DistributionBase& gev = distribution_->component(i);
            const ComponentConstraints& constraints =
                initialization_constraints[static_cast<std::size_t>(i)];
            std::vector<std::string> names = gev.parameter_names();

            for (int j = 0; j < gev.number_of_parameters(); ++j) {
                std::size_t sj = static_cast<std::size_t>(j);
                std::string name = sj < names.size() ? names[sj] : "";
                parameters_.emplace_back(
                    is_seasonal_ ? "D" + std::to_string(i + 1) : "", std::move(name),
                    constraints.initials[sj], constraints.lowers[sj], constraints.uppers[sj],
                    std::make_unique<numerics::distributions::Uniform>(constraints.lowers[sj],
                                                                       constraints.uppers[sj]),
                    /*is_positive=*/constraints.lowers[sj] == numerics::kDoubleMachineEpsilon);
            }
        }
    }

    // C# `SetDefaultQuantilePriors` override (line 1042).
    void set_default_quantile_priors() override {
        if (distribution_ == nullptr) return;

        if (!enable_quantile_priors()) {
            quantile_priors_.clear();
            quantile_priors_true_.clear();
            return;
        }

        std::vector<QuantilePrior> priors;
        std::size_t q_count = 1;

        if (!use_single_quantile() && distribution_->component_count() == 1) {
            q_count = 3;
        }

        if (quantile_priors_.size() >= 1) {
            priors = quantile_priors_;

            while (priors.size() > q_count) priors.pop_back();

            while (priors.size() < q_count) {
                priors.emplace_back(priors.back().alpha() / 10.0,
                                    std::make_unique<numerics::distributions::LnNormal>());
                double mu =
                    round_half_even_2(distribution_->inverse_cdf(1.0 - priors.back().alpha()));
                double sigma = round_half_even_2(mu * 0.15);
                priors.back().distribution().set_parameters({mu, sigma});
            }
        } else {
            for (std::size_t i = 1; i <= q_count; ++i) {
                priors.emplace_back(std::pow(10.0, -static_cast<double>(i)),
                                    std::make_unique<numerics::distributions::LnNormal>());
                double mu =
                    round_half_even_2(distribution_->inverse_cdf(1.0 - priors[i - 1].alpha()));
                double sigma = round_half_even_2(mu * 0.15);
                priors[i - 1].distribution().set_parameters({mu, sigma});
            }
        }

        quantile_priors_ = std::move(priors);
        process_quantile_priors();
    }

    // C# `ProcessQuantilePriors` override (line 1113).
    void process_quantile_priors() override {
        quantile_priors_true_.clear();

        if (quantile_priors_.size() == 1) {
            quantile_priors_true_.push_back(quantile_priors_[0].clone());
            return;
        }

        if (!use_single_quantile() && distribution_ != nullptr &&
            distribution_->component_count() == 1 && quantile_priors_.size() == 3) {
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

    // C# `LogLikelihood` override (line 1156).
    double log_likelihood(std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();

        double data_log_lh = data_log_likelihood(parameters);
        if (!numerics::is_finite(data_log_lh) || data_log_lh <= neg_inf) return neg_inf;

        double prior_log_lh = prior_log_likelihood(parameters);
        if (!numerics::is_finite(prior_log_lh) || prior_log_lh <= neg_inf) return neg_inf;

        double log_lh = data_log_lh + prior_log_lh;
        return numerics::is_finite(log_lh) ? log_lh : neg_inf;
    }

    // C# `DataLogLikelihood` override (line 1171): Poisson-GEV point-process likelihood over
    // exact events (floored changepoints and `pot_days_` length guard in seasonal mode);
    // block-indexed non-exact records use the annualized distribution `get_distribution(...)`
    // in seasonal mode.
    double data_log_likelihood(std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();

        if (distribution_ == nullptr || !has_data_frame()) return neg_inf;

        std::unique_ptr<DistributionBase> model_owner = distribution_->clone();
        CompetingRisks& model = static_cast<CompetingRisks&>(*model_owner);
        double log_lh = 0.0;

        double u = threshold_;
        double n_y = total_years_;

        if (std::isnan(u) || std::isnan(n_y) || n_y <= 0.0) return neg_inf;

        int k1 = 0;
        int k2 = 0;
        double ny1 = 0.0;
        double ny2 = 0.0;

        if (!is_seasonal_) {
            model.set_parameters(parameters);
        } else {
            if (parameters.size() < 8) return neg_inf;

            if (!try_get_effective_change_points(parameters, k1, k2)) return neg_inf;

            ny1 = n_y * (k1 + (366.0 - k2)) / 366.0;
            ny2 = n_y * (k2 - k1) / 366.0;

            model.set_parameters(skip_first_two(parameters));
        }

        const DataFrame& df = data_frame();

        // Exact data contribution.
        if (!is_seasonal_) {
            const auto* gev =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(0));
            if (gev == nullptr) return neg_inf;

            double loc = gev->xi();
            double scl = gev->alpha();
            double shp = -gev->kappa();  // Convert to Coles parameterization

            if (scl <= 0.0) return neg_inf;

            if (std::fabs(shp) < 1E-4) {
                for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
                    double x = df.exact_series()[i].value();
                    log_lh += -std::log(scl) - (x - loc) / scl;
                }

                log_lh += -n_y * std::exp(-(u - loc) / scl);
            } else {
                for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
                    double x = df.exact_series()[i].value();
                    double z = 1.0 + shp * ((x - loc) / scl);
                    if (z <= 0.0) return neg_inf;

                    log_lh += -std::log(scl) - (1.0 + 1.0 / shp) * std::log(z);
                }

                double zu = 1.0 + shp * ((u - loc) / scl);
                if (zu <= 0.0) return neg_inf;

                log_lh += -n_y * std::pow(zu, -1.0 / shp);
            }
        } else {
            if (pot_days_.size() != df.exact_series().count()) return neg_inf;

            const auto* gev1 =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(0));
            const auto* gev2 =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(1));

            if (gev1 == nullptr || gev2 == nullptr) return neg_inf;

            double loc1 = gev1->xi();
            double scl1 = gev1->alpha();
            double shp1 = -gev1->kappa();

            double loc2 = gev2->xi();
            double scl2 = gev2->alpha();
            double shp2 = -gev2->kappa();

            if (scl1 <= 0.0 || scl2 <= 0.0) return neg_inf;

            for (std::size_t i = 0; i < pot_days_.size() && i < df.exact_series().count(); ++i) {
                double x = df.exact_series()[i].value();
                int day = pot_days_[i];

                if (is_season_one_day(day, k1, k2)) {
                    if (std::fabs(shp1) < 1E-4) {
                        log_lh += -std::log(scl1) - (x - loc1) / scl1;
                    } else {
                        double z = 1.0 + shp1 * ((x - loc1) / scl1);
                        if (z <= 0.0) return neg_inf;

                        log_lh += -std::log(scl1) - (1.0 + 1.0 / shp1) * std::log(z);
                    }
                } else {
                    if (std::fabs(shp2) < 1E-4) {
                        log_lh += -std::log(scl2) - (x - loc2) / scl2;
                    } else {
                        double z = 1.0 + shp2 * ((x - loc2) / scl2);
                        if (z <= 0.0) return neg_inf;

                        log_lh += -std::log(scl2) - (1.0 + 1.0 / shp2) * std::log(z);
                    }
                }
            }

            if (std::fabs(shp1) < 1E-4) {
                log_lh += -ny1 * std::exp(-(u - loc1) / scl1);
            } else {
                double zu1 = 1.0 + shp1 * ((u - loc1) / scl1);
                if (zu1 <= 0.0) return neg_inf;

                log_lh += -ny1 * std::pow(zu1, -1.0 / shp1);
            }

            if (std::fabs(shp2) < 1E-4) {
                log_lh += -ny2 * std::exp(-(u - loc2) / scl2);
            } else {
                double zu2 = 1.0 + shp2 * ((u - loc2) / scl2);
                if (zu2 <= 0.0) return neg_inf;

                log_lh += -ny2 * std::pow(zu2, -1.0 / shp2);
            }
        }

        std::unique_ptr<CompetingRisks> annualized_owner;
        if (is_seasonal_) annualized_owner = get_distribution(parameters);
        const CompetingRisks& annualized_model = is_seasonal_ ? *annualized_owner : model;

        // Uncertain Data.
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i) {
            const DistributionBase& dist = df.uncertain_series()[i].distribution();
            double lower_probability = 1E-8;
            double upper_probability = 1.0 - 1E-8;
            double a = dist.inverse_cdf(lower_probability);
            double b = dist.inverse_cdf(upper_probability);
            double mass = upper_probability - lower_probability;
            if (numerics::is_finite(a) && numerics::is_finite(b) &&
                numerics::is_finite(mass) && mass > 0.0 && a < b) {
                double ep = numerics::math::integration::Integration::gauss_legendre20(
                                [&](double q) { return dist.pdf(q) * annualized_model.pdf(q); },
                                a, b) /
                            mass;
                log_lh += ep > 0.0 ? std::log(ep) : neg_inf;
            } else {
                log_lh += neg_inf;
            }
        }

        // Interval Data.
        for (std::size_t i = 0; i < df.interval_series().count(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            log_lh +=
                annualized_model.log_likelihood_intervals(data.lower_value(), data.upper_value());
        }

        // Threshold Data.
        for (std::size_t i = 0; i < df.threshold_series().count(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            if (data.number_below() > 0)
                log_lh += annualized_model.log_likelihood_left_censored(data.value(),
                                                                        data.number_below());
            if (data.number_above() > 0)
                log_lh += annualized_model.log_likelihood_right_censored(data.value(),
                                                                         data.number_above());
        }
        return log_lh;
    }

    // C# `PointwiseDataLogLikelihood` override (line 1419).
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();

        if (distribution_ == nullptr || !has_data_frame()) return {};

        std::unique_ptr<DistributionBase> model_owner = distribution_->clone();
        CompetingRisks& model = static_cast<CompetingRisks&>(*model_owner);

        double u = threshold_;
        double n_y = total_years_;

        if (std::isnan(u) || std::isnan(n_y) || n_y <= 0.0) return {};

        std::vector<double> result;
        const DataFrame& df = data_frame();

        std::size_t n_exact = df.exact_series().count();
        std::size_t total_obs = n_exact + df.uncertain_series().count() +
                                df.interval_series().count() +
                                df.threshold_series().count();

        if (total_obs == 0) return {};

        int k1 = 0;
        int k2 = 0;
        double ny1 = 0.0;
        double ny2 = 0.0;

        if (!is_seasonal_) {
            model.set_parameters(parameters);
        } else {
            if (parameters.size() < 8) return {};

            if (!try_get_effective_change_points(parameters, k1, k2)) return {};

            ny1 = n_y * (k1 + (366.0 - k2)) / 366.0;
            ny2 = n_y * (k2 - k1) / 366.0;

            model.set_parameters(skip_first_two(parameters));
        }

        if (is_seasonal_ && pot_days_.size() != df.exact_series().count()) return {};

        double rate_term = 0.0;

        if (!is_seasonal_) {
            const auto* gev =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(0));
            if (gev == nullptr) return {};

            double loc = gev->xi();
            double scl = gev->alpha();
            double shp = -gev->kappa();

            if (scl <= 0.0) return {};

            if (std::fabs(shp) < 1E-4) {
                rate_term = -n_y * std::exp(-(u - loc) / scl);
            } else {
                double zu = 1.0 + shp * ((u - loc) / scl);
                if (zu <= 0.0) return {};

                rate_term = -n_y * std::pow(zu, -1.0 / shp);
            }
        } else {
            const auto* gev1 =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(0));
            const auto* gev2 =
                dynamic_cast<const GeneralizedExtremeValue*>(&model.component(1));

            if (gev1 == nullptr || gev2 == nullptr) return {};

            double loc1 = gev1->xi();
            double scl1 = gev1->alpha();
            double shp1 = -gev1->kappa();

            double loc2 = gev2->xi();
            double scl2 = gev2->alpha();
            double shp2 = -gev2->kappa();

            if (scl1 <= 0.0 || scl2 <= 0.0) return {};

            if (std::fabs(shp1) < 1E-4) {
                rate_term += -ny1 * std::exp(-(u - loc1) / scl1);
            } else {
                double zu1 = 1.0 + shp1 * ((u - loc1) / scl1);
                if (zu1 <= 0.0) return {};

                rate_term += -ny1 * std::pow(zu1, -1.0 / shp1);
            }

            if (std::fabs(shp2) < 1E-4) {
                rate_term += -ny2 * std::exp(-(u - loc2) / scl2);
            } else {
                double zu2 = 1.0 + shp2 * ((u - loc2) / scl2);
                if (zu2 <= 0.0) return {};

                rate_term += -ny2 * std::pow(zu2, -1.0 / shp2);
            }
        }

        double rate_per_exact = n_exact > 0 ? rate_term / static_cast<double>(n_exact) : 0.0;
        bool fallback_rate_applied = n_exact > 0;

        if (!is_seasonal_) {
            const auto& gev = static_cast<const GeneralizedExtremeValue&>(model.component(0));
            double loc = gev.xi();
            double scl = gev.alpha();
            double shp = -gev.kappa();

            for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
                double x = df.exact_series()[i].value();
                double ll;

                if (std::fabs(shp) < 1E-4) {
                    ll = -std::log(scl) - (x - loc) / scl;
                } else {
                    double z = 1.0 + shp * ((x - loc) / scl);
                    ll = z <= 0.0 ? neg_inf : -std::log(scl) - (1.0 + 1.0 / shp) * std::log(z);
                }
                result.push_back(ll + rate_per_exact);
            }
        } else {
            const auto& gev1 = static_cast<const GeneralizedExtremeValue&>(model.component(0));
            const auto& gev2 = static_cast<const GeneralizedExtremeValue&>(model.component(1));

            double loc1 = gev1.xi();
            double scl1 = gev1.alpha();
            double shp1 = -gev1.kappa();

            double loc2 = gev2.xi();
            double scl2 = gev2.alpha();
            double shp2 = -gev2.kappa();

            for (std::size_t i = 0; i < pot_days_.size() && i < df.exact_series().count(); ++i) {
                double x = df.exact_series()[i].value();
                int day = pot_days_[i];
                double ll;

                if (is_season_one_day(day, k1, k2)) {
                    if (std::fabs(shp1) < 1E-4) {
                        ll = -std::log(scl1) - (x - loc1) / scl1;
                    } else {
                        double z = 1.0 + shp1 * ((x - loc1) / scl1);
                        ll = z <= 0.0 ? neg_inf
                                      : -std::log(scl1) - (1.0 + 1.0 / shp1) * std::log(z);
                    }
                } else {
                    if (std::fabs(shp2) < 1E-4) {
                        ll = -std::log(scl2) - (x - loc2) / scl2;
                    } else {
                        double z = 1.0 + shp2 * ((x - loc2) / scl2);
                        ll = z <= 0.0 ? neg_inf
                                      : -std::log(scl2) - (1.0 + 1.0 / shp2) * std::log(z);
                    }
                }
                result.push_back(ll + rate_per_exact);
            }
        }

        std::unique_ptr<CompetingRisks> annualized_owner;
        if (is_seasonal_) annualized_owner = get_distribution(parameters);
        const CompetingRisks& annualized_model = is_seasonal_ ? *annualized_owner : model;

        // Uncertain Data.
        for (std::size_t i = 0; i < df.uncertain_series().count(); ++i) {
            const DistributionBase& dist = df.uncertain_series()[i].distribution();
            double lower_probability = 1E-8;
            double upper_probability = 1.0 - 1E-8;
            double a = dist.inverse_cdf(lower_probability);
            double b = dist.inverse_cdf(upper_probability);
            double mass = upper_probability - lower_probability;
            double ll;
            if (numerics::is_finite(a) && numerics::is_finite(b) &&
                numerics::is_finite(mass) && mass > 0.0 && a < b) {
                double ep = numerics::math::integration::Integration::gauss_legendre20(
                                [&](double q) { return dist.pdf(q) * annualized_model.pdf(q); },
                                a, b) /
                            mass;
                ll = ep > 0.0 ? std::log(ep) : neg_inf;
            } else {
                ll = neg_inf;
            }
            if (!fallback_rate_applied) {
                ll += rate_term;
                fallback_rate_applied = true;
            }
            result.push_back(ll);
        }

        // Interval Data.
        for (std::size_t i = 0; i < df.interval_series().count(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            double ll =
                annualized_model.log_likelihood_intervals(data.lower_value(), data.upper_value());
            if (!fallback_rate_applied) {
                ll += rate_term;
                fallback_rate_applied = true;
            }
            result.push_back(ll);
        }

        // Threshold Data.
        for (std::size_t i = 0; i < df.threshold_series().count(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            double ll = 0.0;
            if (data.number_below() > 0)
                ll += annualized_model.log_likelihood_left_censored(data.value(),
                                                                    data.number_below());
            if (data.number_above() > 0)
                ll += annualized_model.log_likelihood_right_censored(data.value(),
                                                                     data.number_above());
            if (!fallback_rate_applied) {
                ll += rate_term;
                fallback_rate_applied = true;
            }
            result.push_back(ll);
        }

        return result;
    }

    // C# `PointwiseDataLogLikelihoodComponents` override (line 1711).
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        if (distribution_ == nullptr || !has_data_frame()) return {};

        std::vector<double> log_liks = pointwise_data_log_likelihood(parameters);
        std::vector<DataComponent> result;
        result.reserve(log_liks.size());

        std::size_t idx = 0;
        const DataFrame& df = data_frame();

        for (std::size_t i = 0; i < df.exact_series().count() && idx < log_liks.size(); ++i) {
            const ExactData& data = df.exact_series()[i];
            result.emplace_back(static_cast<int>(idx), log_liks[idx], data.value(),
                                DataComponentType::Exact, 1, std::to_string(data.index()));
            ++idx;
        }

        for (std::size_t i = 0; i < df.uncertain_series().count() && idx < log_liks.size(); ++i) {
            const UncertainData& data = df.uncertain_series()[i];
            result.emplace_back(static_cast<int>(idx), log_liks[idx], data.distribution().mean(),
                                DataComponentType::Uncertain, 1, std::to_string(data.index()));
            ++idx;
        }

        for (std::size_t i = 0; i < df.interval_series().count() && idx < log_liks.size(); ++i) {
            const IntervalData& data = df.interval_series()[i];
            double midpoint = (data.lower_value() + data.upper_value()) / 2.0;
            result.emplace_back(static_cast<int>(idx), log_liks[idx], midpoint,
                                DataComponentType::Interval, 1, std::to_string(data.index()));
            ++idx;
        }

        for (std::size_t i = 0; i < df.threshold_series().count() && idx < log_liks.size(); ++i) {
            const ThresholdData& data = df.threshold_series()[i];
            int total_count = data.number_below() + data.number_above();
            result.emplace_back(static_cast<int>(idx), log_liks[idx], data.value(),
                                DataComponentType::LeftCensored, total_count,
                                "Threshold " + std::to_string(i + 1));
            ++idx;
        }

        return result;
    }

    // C# `PriorLogLikelihood` override (line 1760): seasonal single quantile prior evaluates
    // on the exposure-annualized distribution; multi-quantile Jacobian uses
    // `log_abs_quantile_jacobian(...)`.
    double prior_log_likelihood(std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();

        if (distribution_ == nullptr) return neg_inf;

        std::unique_ptr<DistributionBase> model_owner = distribution_->clone();
        CompetingRisks& model = static_cast<CompetingRisks&>(*model_owner);
        int k = model.component_count();
        double log_lh = 0.0;

        if (!is_seasonal_) {
            model.set_parameters(parameters);
        } else {
            model.set_parameters(skip_first_two(parameters));
        }

        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            log_lh += parameters_[i].prior_distribution().log_pdf(parameters[i]);
        }

        if (use_jeffreys_rule_for_scale()) {
            for (int j = 0; j < k; ++j) {
                double scale = model.component(j).get_parameters()[1];
                log_lh -= scale > 0.0 ? std::log(scale)
                                      : std::numeric_limits<double>::infinity();
            }
        }

        if (enable_quantile_priors() && use_single_quantile() &&
            quantile_priors_true_.size() == 1) {
            std::unique_ptr<CompetingRisks> annualized_owner;
            const CompetingRisks* quantile_model =
                get_quantile_prior_distribution(model, parameters, annualized_owner);
            if (quantile_model == nullptr) return neg_inf;
            log_lh += quantile_priors_true_[0].distribution().log_pdf(
                quantile_model->inverse_cdf(1.0 - quantile_priors_true_[0].alpha()));
        } else if (enable_quantile_priors() && !use_single_quantile() &&
                   distribution_ != nullptr && distribution_->component_count() == 1 &&
                   quantile_priors_true_.size() == 3) {
            log_lh += quantile_priors_true_[0].distribution().log_pdf(
                model.inverse_cdf(1.0 - quantile_priors_true_[0].alpha()));

            std::vector<double> p_vals(quantile_priors_true_.size());
            p_vals[0] = 1.0 - quantile_priors_true_[0].alpha();

            for (std::size_t i = 1; i < quantile_priors_true_.size(); ++i) {
                p_vals[i] = 1.0 - quantile_priors_true_[i].alpha();

                double q_curr = model.inverse_cdf(1.0 - quantile_priors_true_[i].alpha());
                double q_prev = model.inverse_cdf(1.0 - quantile_priors_true_[i - 1].alpha());
                double diff = q_curr - q_prev;

                log_lh += quantile_priors_true_[i].distribution().log_pdf(diff);
            }

            log_lh += component_log_abs_quantile_jacobian(model, p_vals);
        }

        return log_lh;
    }

    // C# `PointwisePriorLogLikelihood` override (line 1833).
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>& parameters) const override {
        const double neg_inf = -std::numeric_limits<double>::infinity();
        std::vector<PriorComponent> result;

        if (distribution_ == nullptr) return result;

        std::unique_ptr<DistributionBase> model_owner = distribution_->clone();
        CompetingRisks& model = static_cast<CompetingRisks&>(*model_owner);
        int k = model.component_count();

        if (!is_seasonal_) {
            model.set_parameters(parameters);
        } else {
            model.set_parameters(skip_first_two(parameters));
        }

        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            double ll = parameters_[i].prior_distribution().log_pdf(parameters[i]);
            const std::string& param_name = parameters_[i].owner_name().empty()
                                                ? parameters_[i].name()
                                                : parameters_[i].owner_name();
            result.emplace_back("Parameter Prior: " + param_name, ll,
                                PriorComponentType::ParameterPrior);
        }

        if (use_jeffreys_rule_for_scale()) {
            for (int j = 0; j < k; ++j) {
                double scale = model.component(j).get_parameters()[1];
                double ll = scale > 0.0 ? -std::log(scale) : neg_inf;
                std::string scale_name =
                    is_seasonal_ ? "D" + std::to_string(j + 1) + ".Scale" : "Scale";
                result.emplace_back("Jeffreys Scale: " + scale_name, ll,
                                    PriorComponentType::JeffreysScalePrior);
            }
        }

        if (enable_quantile_priors() && use_single_quantile() &&
            quantile_priors_true_.size() == 1) {
            std::unique_ptr<CompetingRisks> annualized_owner;
            const CompetingRisks* quantile_model =
                get_quantile_prior_distribution(model, parameters, annualized_owner);
            double ll = neg_inf;
            if (quantile_model != nullptr) {
                double quantile =
                    quantile_model->inverse_cdf(1.0 - quantile_priors_true_[0].alpha());
                ll = quantile_priors_true_[0].distribution().log_pdf(quantile);
            }
            result.emplace_back(
                "Quantile Prior: p=" + format_g4(quantile_priors_true_[0].alpha()), ll,
                PriorComponentType::QuantilePrior);
        } else if (enable_quantile_priors() && !use_single_quantile() &&
                   distribution_ != nullptr && distribution_->component_count() == 1 &&
                   quantile_priors_true_.size() == 3) {
            double q0 = model.inverse_cdf(1.0 - quantile_priors_true_[0].alpha());
            double ll0 = quantile_priors_true_[0].distribution().log_pdf(q0);
            result.emplace_back(
                "Quantile Prior: p=" + format_g4(quantile_priors_true_[0].alpha()), ll0,
                PriorComponentType::QuantilePrior);

            std::vector<double> p_vals(quantile_priors_true_.size());
            p_vals[0] = 1.0 - quantile_priors_true_[0].alpha();

            for (std::size_t i = 1; i < quantile_priors_true_.size(); ++i) {
                p_vals[i] = 1.0 - quantile_priors_true_[i].alpha();

                double q_curr = model.inverse_cdf(1.0 - quantile_priors_true_[i].alpha());
                double q_prev = model.inverse_cdf(1.0 - quantile_priors_true_[i - 1].alpha());
                double diff = q_curr - q_prev;

                double ll = quantile_priors_true_[i].distribution().log_pdf(diff);
                result.emplace_back(
                    "Quantile Prior: p=" + format_g4(quantile_priors_true_[i].alpha()) + " (diff)",
                    ll, PriorComponentType::QuantilePrior);
            }

            double jacobian_ll = component_log_abs_quantile_jacobian(model, p_vals);
            result.emplace_back("Quantile Jacobian", jacobian_ll, PriorComponentType::Jacobian);
        }

        return result;
    }

    // C# `SetParameterValues` override (line 1922).
    void set_parameter_values(const std::vector<double>& parameters) override {
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters()))
            throw std::invalid_argument("The length of the parameter list is incorrect.");

        for (std::size_t i = 0; i < parameters.size(); ++i)
            parameters_[i].set_value(parameters[i]);

        if (distribution_ == nullptr)
            throw std::runtime_error("Distribution is null.");

        if (!is_seasonal_) {
            distribution_->set_parameters(parameters);
        } else {
            int k1 = 0, k2 = 0;
            if (parameters.size() < 8 || !try_get_effective_change_points(parameters, k1, k2))
                throw std::out_of_range(
                    "Floored seasonal change points must satisfy 1 <= K1 < K2 <= 366.");
            distribution_->set_parameters(seasonal_transformed_parameters(parameters, k1, k2));
        }
    }

    // C# `GetDistribution(IList<double>)` (line 2036).
    std::unique_ptr<CompetingRisks> get_distribution(
        const std::vector<double>& parameters) const {
        if (distribution_ == nullptr)
            throw std::runtime_error("Distribution is null.");

        std::unique_ptr<DistributionBase> base = distribution_->clone();
        auto model =
            std::unique_ptr<CompetingRisks>(static_cast<CompetingRisks*>(base.release()));

        if (!is_seasonal_) {
            model->set_parameters(parameters);
        } else {
            int k1 = 0, k2 = 0;
            if (parameters.size() < 8 || !try_get_effective_change_points(parameters, k1, k2))
                throw std::out_of_range(
                    "Floored seasonal change points must satisfy 1 <= K1 < K2 <= 366.");
            model->set_parameters(seasonal_transformed_parameters(parameters, k1, k2));
        }
        return model;
    }

    // C# `Clone()` override (line 2123): preserves exposure flags and calls `set_ams_data()`,
    // `calculate_lambda()`, and `process_quantile_priors()`.
    PointProcessModel clone() const {
        if (!has_data_frame()) throw std::invalid_argument("dataFrame");
        if (distribution_ == nullptr) throw std::invalid_argument("distribution");

        std::vector<ModelParameter> parms;
        parms.reserve(parameters_.size());
        for (std::size_t i = 0; i < parameters_.size(); ++i)
            parms.push_back(parameters_[i].clone());

        std::vector<QuantilePrior> quants;
        quants.reserve(quantile_priors_.size());
        for (std::size_t i = 0; i < quantile_priors_.size(); ++i)
            quants.push_back(quantile_priors_[i].clone());

        PointProcessModel result(data_frame().clone(), *distribution_);
        result.threshold_ = threshold_;
        result.total_years_ = total_years_;
        result.total_years_explicit_ = total_years_explicit_;
        result.is_total_years_inferred_ = is_total_years_inferred_;
        result.use_defaults_ = use_defaults_;
        result.is_seasonal_ = is_seasonal_;
        result.time_block_ = time_block_;
        result.start_month_ = start_month_;
        result.use_default_flat_priors_ = use_default_flat_priors_;
        result.use_jeffreys_rule_for_scale_ = use_jeffreys_rule_for_scale_;
        result.enable_quantile_priors_ = enable_quantile_priors_;
        result.use_single_quantile_ = use_single_quantile_;
        result.parameters_ = std::move(parms);
        result.quantile_priors_ = std::move(quants);
        result.default_parameter_initialization_error_ = default_parameter_initialization_error_;

        result.set_ams_data();
        result.calculate_lambda();
        result.process_quantile_priors();
        return result;
    }

    // SKIPPED: ToXElement (C# line 2159) -- XML serialization is a project-wide deferral.

    // C# `Validate` override (line 2198).
    ValidationResult validate() const override {
        ValidationResult result;

        if (use_default_flat_priors() && !default_parameter_initialization_error_.empty()) {
            result.is_valid = false;
            result.validation_messages.push_back(default_parameter_initialization_error_);
        }

        // Data frame checks
        if (!has_data_frame()) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: Data frame is null.");
            return result;
        }

        // Validate data frame
        ValidationResult data_valid = data_frame().validate();
        if (!data_valid.is_valid) {
            result.is_valid = false;
            result.validation_messages.insert(result.validation_messages.end(),
                                              data_valid.validation_messages.begin(),
                                              data_valid.validation_messages.end());
        }

        // Distribution checks
        bool correlation_configuration_valid = true;
        if (distribution_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Competing risks distribution is null.");
        } else if (distribution_->component_count() == 0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Competing risks distribution has no component distributions.");
        }

        if (distribution_ != nullptr && distribution_->component_count() > 0) {
            bool matrix_required =
                distribution_->dependency() ==
                numerics::data::probability::DependencyType::CorrelationMatrix;
            std::optional<correlation_matrix_utilities::Matrix2D> corr_matrix;
            if (!distribution_->correlation_matrix().empty())
                corr_matrix = distribution_->correlation_matrix();
            std::string matrix_error;
            if (!correlation_matrix_utilities::try_validate(
                    corr_matrix, distribution_->component_count(), matrix_required,
                    matrix_error)) {
                correlation_configuration_valid = false;
                result.is_valid = false;
                result.validation_messages.push_back("Error: " + matrix_error);
            }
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

        // Component distribution type check (must all be GEV).
        if (distribution_ != nullptr) {
            for (int i = 0; i < distribution_->component_count(); ++i) {
                if (!is_supported_distribution_type(distribution_->component(i).type())) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Component distribution " + std::to_string(i + 1) +
                        " has an unsupported type but the point process model requires "
                        "Generalized Extreme Value (GEV) distributions.");
                }
            }
        }

        // Threshold / years / lambda
        if (std::isnan(threshold_) || !numerics::is_finite(threshold_)) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Threshold is not set or is not finite.");
        }

        if (std::isnan(total_years_) || !numerics::is_finite(total_years_) ||
            total_years_ <= 0.0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: TotalYears must be positive and finite.");
        } else if (is_total_years_inferred_) {
            result.validation_messages.push_back(
                "Warning: TotalYears was inferred from the first and last retained exact POT "
                "events. Leading or trailing zero-event years are not observable from the POT "
                "data; override TotalYears when source-record coverage is known.");
        }

        if (std::isnan(lambda_) || !numerics::is_finite(lambda_) || lambda_ <= 0.0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Lambda (average events per year) must be positive and finite.");
        }

        if (correlation_configuration_valid) {
            double fitted_intensity = fitted_threshold_intensity();
            if (!numerics::is_finite(fitted_intensity) || fitted_intensity <= 0.0) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: The fitted threshold intensity must be positive and finite.");
            }
        }

        // Seasonal-specific checks
        if (is_seasonal_) {
            std::vector<int> undated_indexes;
            for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
                const ExactData& data = data_frame().exact_series()[i];
                if (data.date_time() == numerics::data::DateTime()) {
                    undated_indexes.push_back(data.index());
                }
            }
            if (!undated_indexes.empty()) {
                result.is_valid = false;
                std::string joined;
                for (std::size_t i = 0; i < undated_indexes.size(); ++i) {
                    if (i > 0) joined += ", ";
                    joined += std::to_string(undated_indexes[i]);
                }
                result.validation_messages.push_back(
                    "Error: Every exact observation requires a valid date for seasonal "
                    "point-process fitting. Missing dates at indexes: " +
                    joined + ".");
            }

            if (start_month_ < 1 || start_month_ > 12) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: StartMonth must be between 1 and 12 for seasonal models.");
            }

            if (undated_indexes.empty() && ams_data_frame_.exact_series().count() == 0) {
                result.is_valid = false;
                result.validation_messages.push_back(
                    "Error: AMSDataFrame has no exact data for seasonal model.");
            }

            // Change points (if present)
            if (parameters_.size() >= 2 &&
                starts_with_ci(parameters_[0].name(), "Change Point") &&
                starts_with_ci(parameters_[1].name(), "Change Point")) {
                std::vector<double> values;
                values.reserve(parameters_.size());
                for (const auto& p : parameters_) values.push_back(p.value());
                int k1 = 0, k2 = 0;
                if (!try_get_effective_change_points(values, k1, k2)) {
                    result.is_valid = false;
                    result.validation_messages.push_back(
                        "Error: Floored seasonal change points K1 and K2 must satisfy "
                        "1 <= K1 < K2 <= 366.");
                }
            }
        }

        // Parameter priors
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            ValidationResult valid = parameters_[i].validate();
            if (!valid.is_valid) {
                result.is_valid = false;
                result.validation_messages.insert(result.validation_messages.end(),
                                                  valid.validation_messages.begin(),
                                                  valid.validation_messages.end());
            }
        }

        // Quantile priors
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

    // C# `GenerateRandomValues(int sampleSize, int seed = -1)` (line 2432, ISimulatable):
    // fixed-size POT magnitude sample from the Madsen Poisson-GPA process. Non-seasonal uses
    // empirical `lambda_`; seasonal uses exposure-weighted fitted seasonal intensities.
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");

        if (!is_seasonal_) return generate_non_seasonal_random_values(sample_size, seed);

        auto events = generate_fixed_poisson_gpa_events(sample_size, seed);
        std::vector<double> magnitudes;
        magnitudes.reserve(events.size());
        for (const auto& point : events) magnitudes.push_back(point.second);
        return magnitudes;
    }

    // C# `GeneratePOTTimeSeries(int sampleSize, int seed = -1)` (line 2504): fixed-size,
    // date-stamped POT sample from the Madsen Poisson-GPA process using leap-containing dummy
    // blocks starting at 2000 (or corresponding shifted-year block), sorted by date.
    numerics::data::TimeSeries generate_pot_time_series(int sample_size, int seed = -1) const {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");

        auto events = generate_fixed_poisson_gpa_events(sample_size, seed);
        numerics::utilities::dotnet_list_sort(
            events, [](const std::pair<numerics::data::DateTime, double>& left,
                       const std::pair<numerics::data::DateTime, double>& right) {
                return left.first.compare_to(right.first);
            });

        numerics::data::TimeSeries result(numerics::data::TimeInterval::OneDay);
        for (const auto& e : events)
            result.add(numerics::data::TimeSeries::Ordinate(e.first, e.second));
        return result;
    }

    // C# `GeneratePOTTimeSeries(DateTime startDate, double durationYears, int seed = -1)`
    // (line 2549): synthetic POT time series over a requested exposure duration using the
    // Madsen Poisson-GPA process (PRNG draw order matches C# bit-for-bit).
    numerics::data::TimeSeries generate_pot_time_series(
        const numerics::data::DateTime& start_date, double duration_years, int seed = -1) const {
        if (duration_years <= 0.0) throw std::out_of_range("Duration must be positive.");

        int k1 = 0, k2 = 0;
        double season_one_selection_probability = 1.0;
        double annual_event_rate = 0.0;
        std::vector<GeneralizedPareto> components = create_poisson_gpa_components(
            k1, k2, season_one_selection_probability, annual_event_rate);

        double total_days = duration_years * 365.25;
        if (!numerics::is_finite(total_days) || total_days <= 0.0)
            throw std::out_of_range("Duration must produce a positive finite date span.");

        numerics::data::DateTime end_date = start_date.add_days(total_days);
        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();

        int total_count = sample_poisson(duration_years * annual_event_rate, rng);
        std::vector<std::pair<numerics::data::DateTime, double>> events;
        events.reserve(static_cast<std::size_t>(total_count));
        for (int i = 0; i < total_count; ++i) {
            int component_index =
                is_seasonal_ && rng.next_double() >= season_one_selection_probability ? 1 : 0;
            numerics::data::DateTime event_date =
                sample_event_date(start_date, end_date, component_index, k1, k2, rng);
            double magnitude = components[static_cast<std::size_t>(component_index)].inverse_cdf(
                rng.next_double());
            events.emplace_back(event_date, magnitude);
        }

        numerics::utilities::dotnet_list_sort(
            events, [](const std::pair<numerics::data::DateTime, double>& a,
                       const std::pair<numerics::data::DateTime, double>& b) {
                return a.first.compare_to(b.first);
            });
        numerics::data::TimeSeries result(numerics::data::TimeInterval::OneDay);
        for (const auto& e : events)
            result.add(numerics::data::TimeSeries::Ordinate(e.first, e.second));

        return result;
    }

   protected:
    // C# `DataFrame_PropertyChanged` override (line 499).
    void data_frame_property_changed() override {
        if (!has_data_frame()) return;

        data_frame().process_threshold_series();
        set_ams_data();

        if (use_defaults_)
            set_default_threshold_and_total_years(std::nullopt, true);
        else
            calculate_lambda();

        if (use_default_flat_priors()) set_default_parameters();
    }

   private:
    struct ChangePointDefault {
        double value;
        double lower;
        double upper;
    };

    // C# `AddDefaultChangePointParameters()` (line 801).
    void add_default_change_point_parameters() {
        std::array<ChangePointDefault, 2> defaults = get_default_change_point_parameters();
        parameters_.emplace_back(
            "", "Change Point K" + to_subscript(1), defaults[0].value, defaults[0].lower,
            defaults[0].upper,
            std::make_unique<numerics::distributions::Uniform>(defaults[0].lower,
                                                               defaults[0].upper));
        parameters_.emplace_back(
            "", "Change Point K" + to_subscript(2), defaults[1].value, defaults[1].lower,
            defaults[1].upper,
            std::make_unique<numerics::distributions::Uniform>(defaults[1].lower,
                                                               defaults[1].upper));
    }

    // C# `GetDefaultChangePointParameters()` (line 834).
    std::array<ChangePointDefault, 2> get_default_change_point_parameters() const {
        const std::array<ChangePointDefault, 2> broad_defaults = {{
            {90.0, 1.0, bit_decrement(251.0)},
            {250.0, 200.0, bit_decrement(367.0)},
        }};

        if (!has_data_frame()) return broad_defaults;

        int first_month = time_block_ == TimeBlockWindow::CalendarYear ? 1 : start_month_;
        if (first_month < 1 || first_month > 12) return broad_defaults;

        std::array<double, 12> monthly_counts{};
        int dated_count = 0;
        for (std::size_t i = 0; i < data_frame().exact_series().count(); ++i) {
            const ExactData& obs = data_frame().exact_series()[i];
            if (obs.date_time() == numerics::data::DateTime()) continue;

            int block_month = (obs.date_time().month() - first_month + 12) % 12;
            monthly_counts[static_cast<std::size_t>(block_month)] += 1.0;
            ++dated_count;
        }

        if (dated_count < 10) return broad_defaults;

        std::array<int, 13> month_starts = get_block_month_starts(first_month);
        int first_valley = -1, second_valley = -1;
        if (is_effectively_flat(monthly_counts, month_starts) ||
            !try_find_seasonal_valleys(monthly_counts, first_valley, second_valley)) {
            return broad_defaults;
        }

        ChangePointDefault first_default{}, second_default{};
        if (!try_create_change_point_default(first_valley, month_starts, 1.0, 251.0,
                                             first_default) ||
            !try_create_change_point_default(second_valley, month_starts, 200.0, 367.0,
                                             second_default)) {
            return broad_defaults;
        }

        return {{first_default, second_default}};
    }

    // C# `IsEffectivelyFlat` (line 890): chi-square goodness-of-fit against uniform daily
    // exposure with fixed 95th-percentile df=11 cutoff 19.675.
    static bool is_effectively_flat(const std::array<double, 12>& monthly_counts,
                                    const std::array<int, 13>& month_starts) {
        double total = std::accumulate(monthly_counts.begin(), monthly_counts.end(), 0.0);
        if (total <= 0.0) return true;

        double statistic = 0.0;
        for (std::size_t i = 0; i < monthly_counts.size(); ++i) {
            double expected =
                total * static_cast<double>(month_starts[i + 1] - month_starts[i]) / 366.0;
            double difference = monthly_counts[i] - expected;
            statistic += difference * difference / expected;
        }
        return statistic <= 19.675;
    }

    // C# `TryFindSeasonalValleys` (line 918): circular [1,2,1]/4 smoothing, separated peaks
    // (3 <= sep <= 9, both above mean, unique maximum score pair), intervening valleys.
    static bool try_find_seasonal_valleys(const std::array<double, 12>& monthly_counts,
                                          int& first_valley, int& second_valley) {
        first_valley = -1;
        second_valley = -1;

        double minimum = *std::min_element(monthly_counts.begin(), monthly_counts.end());
        double maximum = *std::max_element(monthly_counts.begin(), monthly_counts.end());
        if (maximum <= minimum) return false;

        std::array<double, 12> smoothed{};
        for (int i = 0; i < 12; ++i) {
            int previous = (i + 11) % 12;
            int next = (i + 1) % 12;
            smoothed[static_cast<std::size_t>(i)] =
                (monthly_counts[static_cast<std::size_t>(previous)] +
                 2.0 * monthly_counts[static_cast<std::size_t>(i)] +
                 monthly_counts[static_cast<std::size_t>(next)]) /
                4.0;
        }

        std::vector<int> peaks;
        for (int i = 0; i < 12; ++i) {
            double curr = smoothed[static_cast<std::size_t>(i)];
            double previous = smoothed[static_cast<std::size_t>((i + 11) % 12)];
            double next = smoothed[static_cast<std::size_t>((i + 1) % 12)];
            if (curr >= previous && curr >= next && (curr > previous || curr > next)) {
                peaks.push_back(i);
            }
        }

        double mean = std::accumulate(smoothed.begin(), smoothed.end(), 0.0) / 12.0;
        int best_first_peak = -1;
        int best_second_peak = -1;
        double best_score = -std::numeric_limits<double>::infinity();
        int best_pair_count = 0;

        for (std::size_t i = 0; i < peaks.size(); ++i) {
            for (std::size_t j = i + 1; j < peaks.size(); ++j) {
                int separation = (peaks[j] - peaks[i] + 12) % 12;
                double p1 = smoothed[static_cast<std::size_t>(peaks[i])];
                double p2 = smoothed[static_cast<std::size_t>(peaks[j])];
                if (separation < 3 || separation > 9 || p1 <= mean || p2 <= mean) continue;

                double score = p1 + p2;
                if (score > best_score) {
                    best_score = score;
                    best_first_peak = peaks[i];
                    best_second_peak = peaks[j];
                    best_pair_count = 1;
                } else if (score == best_score) {
                    ++best_pair_count;
                }
            }
        }

        if (best_pair_count != 1) return false;

        int valley_a = find_circular_valley(smoothed, best_first_peak, best_second_peak);
        int valley_b = find_circular_valley(smoothed, best_second_peak, best_first_peak);
        double min_peak = std::min(smoothed[static_cast<std::size_t>(best_first_peak)],
                                   smoothed[static_cast<std::size_t>(best_second_peak)]);
        if (valley_a < 0 || valley_b < 0 ||
            smoothed[static_cast<std::size_t>(valley_a)] >= min_peak ||
            smoothed[static_cast<std::size_t>(valley_b)] >= min_peak) {
            return false;
        }

        first_valley = std::min(valley_a, valley_b);
        second_valley = std::max(valley_a, valley_b);
        return true;
    }

    // C# `FindCircularValley` (line 992).
    static int find_circular_valley(const std::array<double, 12>& values, int start_peak,
                                    int end_peak) {
        std::vector<int> candidates;
        double valley_value = std::numeric_limits<double>::infinity();
        for (int index = (start_peak + 1) % 12; index != end_peak; index = (index + 1) % 12) {
            double v = values[static_cast<std::size_t>(index)];
            if (v < valley_value) {
                valley_value = v;
                candidates.clear();
                candidates.push_back(index);
            } else if (v == valley_value) {
                candidates.push_back(index);
            }
        }
        return candidates.empty() ? -1 : candidates[(candidates.size() - 1) / 2];
    }

    // C# `GetBlockMonthStarts` (line 1018): leap-year (2000) block-month boundaries [1, 367].
    static std::array<int, 13> get_block_month_starts(int first_month) {
        std::array<int, 13> starts{};
        starts[0] = 1;
        for (int i = 0; i < 12; ++i) {
            int calendar_month = (first_month - 1 + i) % 12 + 1;
            starts[static_cast<std::size_t>(i + 1)] =
                starts[static_cast<std::size_t>(i)] +
                numerics::data::DateTime::days_in_month(2000, calendar_month);
        }
        return starts;
    }

    // C# `TryCreateChangePointDefault` (line 1040).
    static bool try_create_change_point_default(int valley_month,
                                                const std::array<int, 13>& month_starts,
                                                double base_lower, double base_upper_exclusive,
                                                ChangePointDefault& result) {
        double value =
            0.5 * static_cast<double>(month_starts[static_cast<std::size_t>(valley_month)] +
                                      month_starts[static_cast<std::size_t>(valley_month + 1)]);
        double lower = std::max(
            base_lower,
            static_cast<double>(month_starts[static_cast<std::size_t>(std::max(0, valley_month - 2))]));
        double upper_exclusive = std::min(
            base_upper_exclusive,
            static_cast<double>(
                month_starts[static_cast<std::size_t>(std::min(12, valley_month + 3))]));
        if (value < lower || value >= upper_exclusive || lower >= upper_exclusive) {
            result = {0.0, 0.0, 0.0};
            return false;
        }
        result = {value, lower, bit_decrement(upper_exclusive)};
        return true;
    }

    // C# `HasStoredSourceExposure()` (line 2630).
    bool has_stored_source_exposure() const {
        return has_data_frame() &&
               numerics::is_finite(data_frame().point_process_observation_years()) &&
               data_frame().point_process_observation_years() > 0.0;
    }

    // C# `TryGetEffectiveChangePoints` (line 2648): floors latent K1, K2 and requires
    // 1 <= K1 < K2 <= 366.
    static bool try_get_effective_change_points(const std::vector<double>& parameters, int& k1,
                                                int& k2) {
        k1 = 0;
        k2 = 0;
        if (parameters.size() < 2 || !numerics::is_finite(parameters[0]) ||
            !numerics::is_finite(parameters[1])) {
            return false;
        }

        double floored_k1 = std::floor(parameters[0]);
        double floored_k2 = std::floor(parameters[1]);
        if (floored_k1 < 1.0 || floored_k1 > 365.0 || floored_k2 < 2.0 || floored_k2 > 366.0)
            return false;

        k1 = static_cast<int>(floored_k1);
        k2 = static_cast<int>(floored_k2);
        return k1 < k2;
    }

    // C# `GetBlockDay(DateTime)` (line 2673): one-based elapsed day from block start.
    int get_block_day(const numerics::data::DateTime& date) const {
        bool shifted_year = time_block_ == TimeBlockWindow::WaterYear ||
                            time_block_ == TimeBlockWindow::CustomYear;
        int start_month = shifted_year ? start_month_ : 1;
        if (start_month < 1 || start_month > 12) return date.day_of_year();

        int start_year = date.month() >= start_month ? date.year() : date.year() - 1;
        numerics::data::DateTime block_start(start_year, start_month, 1);
        std::int64_t elapsed_days = (date.date().ticks() - block_start.date().ticks()) /
                                    numerics::data::DateTime::kTicksPerDay;
        return static_cast<int>(elapsed_days) + 1;
    }

    // C# `IsSeasonOneDay(int day, int k1, int k2)` (line 2693).
    static bool is_season_one_day(int day, int k1, int k2) { return day < k1 || day >= k2; }

    // C# `GetQuantilePriorDistribution` (line 2018).
    const CompetingRisks* get_quantile_prior_distribution(
        const CompetingRisks& model, const std::vector<double>& parameters,
        std::unique_ptr<CompetingRisks>& annualized_owner) const {
        if (!is_seasonal_) return &model;
        int k1 = 0, k2 = 0;
        if (parameters.size() < 8 || !try_get_effective_change_points(parameters, k1, k2))
            return nullptr;
        annualized_owner = get_distribution(parameters);
        return annualized_owner.get();
    }

    // C# `CalculateThresholdIntensity` (line 2705).
    static double calculate_threshold_intensity(const GeneralizedExtremeValue& distribution,
                                                double threshold) {
        double location = distribution.xi();
        double scale = distribution.alpha();
        double shape = -distribution.kappa();
        if (!numerics::is_finite(threshold) || !numerics::is_finite(location) ||
            !numerics::is_finite(scale) || !numerics::is_finite(shape) || scale <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (std::fabs(shape) < 1E-4) return std::exp(-(threshold - location) / scale);

        double support = 1.0 + shape * ((threshold - location) / scale);
        return support > 0.0 ? std::pow(support, -1.0 / shape)
                             : std::numeric_limits<double>::quiet_NaN();
    }

    // C# `TryGetFittedIntensities` (line 2733).
    bool try_get_fitted_intensities(double& total_intensity, double& season_one_intensity,
                                    double& season_two_intensity, double& season_one_weight,
                                    double& season_two_weight) const {
        total_intensity = std::numeric_limits<double>::quiet_NaN();
        season_one_intensity = std::numeric_limits<double>::quiet_NaN();
        season_two_intensity = 0.0;
        season_one_weight = 1.0;
        season_two_weight = 0.0;

        if (distribution_ == nullptr) return false;

        int required_components = is_seasonal_ ? 2 : 1;
        std::unique_ptr<CompetingRisks> process = clone_competing_risks(*distribution_);
        if (process->component_count() != required_components) return false;

        std::vector<double> parameters;
        parameters.reserve(parameters_.size());
        for (const auto& p : parameters_) parameters.push_back(p.value());

        if (is_seasonal_) {
            int k1 = 0, k2 = 0;
            if (static_cast<int>(parameters.size()) != process->number_of_parameters() + 2 ||
                !try_get_effective_change_points(parameters, k1, k2)) {
                return false;
            }
            season_one_weight = (k1 + 366.0 - k2) / 366.0;
            season_two_weight = (k2 - k1) / 366.0;
            process->set_parameters(skip_first_two(parameters));
        } else {
            if (static_cast<int>(parameters.size()) != process->number_of_parameters())
                return false;
            process->set_parameters(parameters);
        }

        const auto* first = dynamic_cast<const GeneralizedExtremeValue*>(&process->component(0));
        if (first == nullptr) return false;
        season_one_intensity = calculate_threshold_intensity(*first, threshold_);
        if (!numerics::is_finite(season_one_intensity) || season_one_intensity < 0.0)
            return false;

        if (is_seasonal_) {
            const auto* second =
                dynamic_cast<const GeneralizedExtremeValue*>(&process->component(1));
            if (second == nullptr) return false;
            season_two_intensity = calculate_threshold_intensity(*second, threshold_);
            if (!numerics::is_finite(season_two_intensity) || season_two_intensity < 0.0)
                return false;
        }

        total_intensity =
            season_one_weight * season_one_intensity + season_two_weight * season_two_intensity;
        return season_one_weight > 0.0 && season_two_weight >= 0.0 &&
               numerics::is_finite(total_intensity) && total_intensity >= 0.0;
    }

    // C# `GenerateNonSeasonalRandomValues` (line 2457).
    std::vector<double> generate_non_seasonal_random_values(int sample_size, int seed) const {
        int k1 = 0, k2 = 0;
        double p_s1 = 1.0, rate = 0.0;
        GeneralizedPareto gpa = create_poisson_gpa_components(k1, k2, p_s1, rate)[0];
        numerics::distributions::Poisson poisson(lambda_);
        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();
        std::vector<double> result(static_cast<std::size_t>(sample_size));
        int generated = 0;

        while (generated < sample_size) {
            int yearly_event_count = checked_poisson_count(poisson.inverse_cdf(rng.next_double()));
            int events_to_retain = std::min(yearly_event_count, sample_size - generated);
            for (int i = 0; i < events_to_retain; ++i) {
                result[static_cast<std::size_t>(generated)] = gpa.inverse_cdf(rng.next_double());
                ++generated;
            }
        }
        return result;
    }

    // C# `GenerateFixedPoissonGpaEvents` (line 2811).
    std::vector<std::pair<numerics::data::DateTime, double>> generate_fixed_poisson_gpa_events(
        int sample_size, int seed) const {
        int k1 = 0, k2 = 0;
        double season_one_selection_probability = 1.0;
        double annual_event_rate = 0.0;
        std::vector<GeneralizedPareto> components = create_poisson_gpa_components(
            k1, k2, season_one_selection_probability, annual_event_rate);
        numerics::distributions::Poisson poisson(annual_event_rate);
        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();

        bool shifted_year = time_block_ == TimeBlockWindow::WaterYear ||
                            time_block_ == TimeBlockWindow::CustomYear;
        int start_month = shifted_year ? start_month_ : 1;
        if (start_month < 1 || start_month > 12)
            throw std::runtime_error(
                "The point-process block start month must be between 1 and 12.");

        std::vector<std::pair<numerics::data::DateTime, double>> events;
        events.reserve(static_cast<std::size_t>(sample_size));
        int block_index = 0;
        while (static_cast<int>(events.size()) < sample_size) {
            if (block_index > 1999) {
                throw std::runtime_error(
                    "The requested POT sample exceeds the available dummy DateTime blocks.");
            }
            int dummy_leap_year = 2000 + 4 * block_index;
            int start_year = start_month <= 2 ? dummy_leap_year : dummy_leap_year - 1;
            numerics::data::DateTime block_start(start_year, start_month, 1);

            int yearly_event_count = checked_poisson_count(poisson.inverse_cdf(rng.next_double()));
            int events_to_retain =
                std::min(yearly_event_count, sample_size - static_cast<int>(events.size()));
            for (int i = 0; i < events_to_retain; ++i) {
                int component_index =
                    is_seasonal_ && rng.next_double() >= season_one_selection_probability ? 1 : 0;
                int day = 1;
                if (!is_seasonal_) {
                    day = 1 + std::min(static_cast<int>(rng.next_double() * 366.0), 365);
                } else if (component_index == 0) {
                    int first_segment_days = k1 - 1;
                    int season_one_days = k1 + 366 - k2;
                    int season_index = std::min(
                        static_cast<int>(rng.next_double() * season_one_days),
                        season_one_days - 1);
                    day = season_index < first_segment_days
                              ? season_index + 1
                              : k2 + season_index - first_segment_days;
                } else {
                    int season_two_days = k2 - k1;
                    day = k1 + std::min(static_cast<int>(rng.next_double() * season_two_days),
                                        season_two_days - 1);
                }

                numerics::data::DateTime date =
                    block_start.add_days(static_cast<double>(day - 1));
                double magnitude = components[static_cast<std::size_t>(component_index)]
                                       .inverse_cdf(rng.next_double());
                events.emplace_back(date, magnitude);
            }
            ++block_index;
        }
        return events;
    }

    // C# `CreatePoissonGpaComponents` (line 2886).
    std::vector<GeneralizedPareto> create_poisson_gpa_components(
        int& k1, int& k2, double& season_one_selection_probability,
        double& annual_event_rate) const {
        if (!numerics::is_finite(lambda_) || lambda_ <= 0.0)
            throw std::runtime_error(
                "The empirical point-process arrival rate must be positive and finite.");
        if (!numerics::is_finite(threshold_))
            throw std::runtime_error("The point-process threshold must be finite.");
        if (distribution_ == nullptr)
            throw std::runtime_error(
                "The point-process distribution and parameters must be configured.");

        k1 = 0;
        k2 = 0;
        season_one_selection_probability = 1.0;
        annual_event_rate = lambda_;
        int component_count = is_seasonal_ ? 2 : 1;
        int expected_parameter_count = is_seasonal_ ? 8 : 3;
        if (static_cast<int>(parameters_.size()) != expected_parameter_count ||
            distribution_->component_count() != component_count) {
            throw std::runtime_error(
                "The point-process component count does not match its parameter vector.");
        }

        double season_one_weight = 1.0;
        double season_two_weight = 0.0;
        if (is_seasonal_) {
            std::vector<double> values;
            values.reserve(parameters_.size());
            for (const auto& p : parameters_) values.push_back(p.value());
            if (!try_get_effective_change_points(values, k1, k2))
                throw std::runtime_error(
                    "Floored seasonal changepoints must satisfy 1 <= K1 < K2 <= 366.");
            season_one_weight = (k1 + 366.0 - k2) / 366.0;
            season_two_weight = (k2 - k1) / 366.0;
        }

        std::vector<GeneralizedExtremeValue> gevs;
        gevs.reserve(static_cast<std::size_t>(component_count));
        std::vector<double> component_rates(static_cast<std::size_t>(component_count), 0.0);

        for (int component_index = 0; component_index < component_count; ++component_index) {
            std::size_t parameter_index =
                static_cast<std::size_t>(is_seasonal_ ? 2 + 3 * component_index
                                                      : 3 * component_index);
            if (dynamic_cast<const GeneralizedExtremeValue*>(
                    &distribution_->component(component_index)) == nullptr) {
                throw std::runtime_error(
                    "Each point-process component must be a generalized extreme-value "
                    "distribution.");
            }

            GeneralizedExtremeValue gev(parameters_[parameter_index].value(),
                                        parameters_[parameter_index + 1].value(),
                                        parameters_[parameter_index + 2].value());
            if (!gev.parameters_valid())
                throw std::runtime_error(
                    "The fitted generalized extreme-value parameters are invalid.");
            gevs.push_back(gev);

            if (is_seasonal_) {
                double intensity = calculate_threshold_intensity(gev, threshold_);
                if (!numerics::is_finite(intensity) || intensity <= 0.0)
                    throw std::runtime_error(
                        "Each fitted seasonal threshold intensity must be positive and finite.");
                component_rates[static_cast<std::size_t>(component_index)] = intensity;
            } else {
                component_rates[static_cast<std::size_t>(component_index)] = lambda_;
            }
        }

        if (is_seasonal_) {
            double season_one_rate = season_one_weight * component_rates[0];
            double season_two_rate = season_two_weight * component_rates[1];
            annual_event_rate = season_one_rate + season_two_rate;
            if (!numerics::is_finite(annual_event_rate) || annual_event_rate <= 0.0)
                throw std::runtime_error(
                    "The fitted seasonal annual exceedance rate must be positive and finite.");
            season_one_selection_probability = season_one_rate / annual_event_rate;
        }

        std::vector<GeneralizedPareto> components;
        components.reserve(static_cast<std::size_t>(component_count));
        for (int component_index = 0; component_index < component_count; ++component_index) {
            const GeneralizedExtremeValue& gev = gevs[static_cast<std::size_t>(component_index)];
            double gpa_scale =
                gev.alpha() *
                std::pow(component_rates[static_cast<std::size_t>(component_index)], gev.kappa());
            GeneralizedPareto gpa(threshold_, gpa_scale, gev.kappa());
            if (!gpa.parameters_valid())
                throw std::runtime_error(
                    "The Madsen-converted generalized Pareto parameters are invalid.");
            components.push_back(std::move(gpa));
        }

        return components;
    }

    // C# `SampleEventDate` (line 2975).
    numerics::data::DateTime sample_event_date(const numerics::data::DateTime& start_date,
                                               const numerics::data::DateTime& end_date,
                                               int component_index, int k1, int k2,
                                               numerics::sampling::MersenneTwister& rng) const {
        double span_days = static_cast<double>(end_date.ticks() - start_date.ticks()) /
                           static_cast<double>(numerics::data::DateTime::kTicksPerDay);
        if (!is_seasonal_) return start_date.add_days(rng.next_double() * span_days);

        bool require_season_one = (component_index == 0);
        for (int attempt = 0; attempt < 1000000; ++attempt) {
            numerics::data::DateTime candidate = start_date.add_days(rng.next_double() * span_days);
            if (is_season_one_day(get_block_day(candidate), k1, k2) == require_season_one)
                return candidate;
        }
        throw std::runtime_error(
            "The requested seasonal component has no representable date in the simulation "
            "record.");
    }

    // C# `SamplePoisson(double mean, MersenneTwister rng)` (line 3008).
    static int sample_poisson(double mean, numerics::sampling::MersenneTwister& rng) {
        if (!numerics::is_finite(mean) || mean < 0.0 ||
            mean > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::out_of_range(
                "The Poisson mean must be finite, non-negative, and representable as an integer "
                "count.");
        }
        if (mean == 0.0) return 0;

        double probability = std::clamp(rng.next_double(), 1E-12, 1.0 - 1E-12);
        return checked_poisson_count(
            numerics::distributions::Poisson(mean).inverse_cdf(probability));
    }

    // C# `checked((int)value)` guard for Poisson quantiles.
    static int checked_poisson_count(double value) {
        if (!numerics::is_finite(value) || value < 0.0 ||
            value > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("Poisson event count exceeds integer range.");
        }
        return static_cast<int>(value);
    }

    // C# `Distribution = (CompetingRisks)distribution.Clone()`.
    static std::unique_ptr<CompetingRisks> clone_competing_risks(
        const CompetingRisks& distribution) {
        std::unique_ptr<DistributionBase> base = distribution.clone();
        return std::unique_ptr<CompetingRisks>(static_cast<CompetingRisks*>(base.release()));
    }

    static bool almost_equals(double a, double b, double epsilon = 1E-15) {
        return std::fabs(a - b) <= epsilon;
    }

    static double bit_decrement(double value) {
        return std::nextafter(value, -std::numeric_limits<double>::infinity());
    }

    static std::vector<double> skip_first_two(const std::vector<double>& parameters) {
        if (parameters.size() <= 2) return {};
        return std::vector<double>(parameters.begin() + 2, parameters.end());
    }

    // Seasonal exposure-annualization transform shared by `set_parameter_values` (C# line 1945)
    // and `get_distribution` (C# line 2051): Gumbel limit uses `xi + alpha * log(p)` with
    // cutoff `|kappa| < 1E-4` and floored integer changepoints `k1`, `k2`.
    static std::vector<double> seasonal_transformed_parameters(
        const std::vector<double>& parameters, int k1, int k2) {
        double xi1 = parameters[2];
        double alpha1 = parameters[3];
        double kappa1 = parameters[4];

        double xi2 = parameters[5];
        double alpha2 = parameters[6];
        double kappa2 = parameters[7];

        double p1 = (k1 + (366.0 - k2)) / 366.0;
        double p2 = (k2 - k1) / 366.0;

        double xi_hat1, alpha_hat1;
        if (std::fabs(kappa1) < 1E-4) {
            // Gumbel limit of xi + (alpha / kappa) * (1 - p^-kappa): xi_hat = xi + alpha * log(p).
            xi_hat1 = xi1 + alpha1 * std::log(p1);
            alpha_hat1 = alpha1;
        } else {
            double pow_term1 = std::pow(p1, -kappa1);
            if (std::isinf(pow_term1) || std::isnan(pow_term1)) {
                xi_hat1 = xi1;
                alpha_hat1 = alpha1;
            } else {
                xi_hat1 = xi1 + (alpha1 / kappa1) * (1.0 - pow_term1);
                alpha_hat1 = alpha1 * pow_term1;
            }
        }

        double xi_hat2, alpha_hat2;
        if (std::fabs(kappa2) < 1E-4) {
            xi_hat2 = xi2 + alpha2 * std::log(p2);
            alpha_hat2 = alpha2;
        } else {
            double pow_term2 = std::pow(p2, -kappa2);
            if (std::isinf(pow_term2) || std::isnan(pow_term2)) {
                xi_hat2 = xi2;
                alpha_hat2 = alpha2;
            } else {
                xi_hat2 = xi2 + (alpha2 / kappa2) * (1.0 - pow_term2);
                alpha_hat2 = alpha2 * pow_term2;
            }
        }

        return {xi_hat1, alpha_hat1, kappa1, xi_hat2, alpha_hat2, kappa2};
    }

    // C# `((IStandardError)model.Distributions[0]).LogAbsQuantileJacobian(pVals)`.
    static double component_log_abs_quantile_jacobian(const CompetingRisks& model,
                                                      const std::vector<double>& p_vals) {
        const auto* std_err =
            dynamic_cast<const numerics::distributions::IStandardError*>(&model.component(0));
        if (std_err == nullptr)
            throw std::runtime_error(
                "Component distribution does not support the quantile Jacobian.");
        return numerics::distributions::log_abs_quantile_jacobian(*std_err, p_vals);
    }

    static double round_half_even_2(double value) {
        return std::nearbyint(value * 100.0) / 100.0;
    }

    static bool starts_with_ci(const std::string& text, const std::string& prefix) {
        if (text.size() < prefix.size()) return false;
        for (std::size_t i = 0; i < prefix.size(); ++i) {
            char a = text[i], b = prefix[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) return false;
        }
        return true;
    }

    static std::string format_g4(double value) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.4g", value);
        return std::string(buf);
    }

    std::unique_ptr<CompetingRisks> distribution_;  // C# _distribution
    DataFrame ams_data_frame_;                      // C# _amsDataFrame
    std::vector<int> pot_days_;                     // C# _potDays
    bool is_seasonal_ = false;                      // C# _isSeasonal
    TimeBlockWindow time_block_ = TimeBlockWindow::WaterYear;  // C# _timeBlock
    int start_month_ = 10;                          // C# _startMonth
    double threshold_ = std::numeric_limits<double>::quiet_NaN();    // C# _threshold
    double total_years_ = std::numeric_limits<double>::quiet_NaN();  // C# _totalYears
    bool use_defaults_ = true;                      // C# _useDefaults
    double lambda_ = std::numeric_limits<double>::quiet_NaN();  // C# _lambda
    bool is_total_years_inferred_ = true;           // C# _isTotalYearsInferred
    std::string default_parameter_initialization_error_;  // C# _defaultParameterInitializationError
    bool total_years_explicit_ = false;             // C# _totalYearsExplicit
};

}  // namespace corehydro::models
