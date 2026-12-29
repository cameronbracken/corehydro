// ported from: src/RMC.BestFit/Diagnostics/InfluenceDiagnostics.cs @ 0d478ef
//
// Provides influence diagnostics for individual observations in a Bayesian analysis. The key
// diagnostic is the Pareto-k value from Pareto-smoothed importance-sampling leave-one-out
// cross-validation (PSIS-LOO). For Bayesian results with S retained draws, the reliability
// limit is min(1 - 1 / log10(S), 0.7); public constructors retain the historical fixed
// category thresholds (0.5 / 0.7 / 1.0) for compatibility. A Pareto k that could not be
// estimated (NaN or +Inf) is counted as exceeding every limit so it is never reported as
// reliable; NaN is excluded from the mean and maximum rollups while +Inf propagates through
// them, matching C#. This class is a LIGHT wrapper: it does NOT recompute the Pareto-k /
// elpd_loo values -- those are produced upstream in `bayesian_analysis.hpp`
// (`compute_psis_loo()`) and passed into the constructor. See the C# class remarks for
// references (Vehtari, Gelman & Gabry 2017; Vehtari et al. 2022).
//
// C++ mapping notes (structural mirroring):
//   - The nested C# `readonly struct ObservationInfluence` ports as a getter-only value class
//     with non-`const` members (same rationale as data_component.hpp / leverage_diagnostics.hpp:
//     `const` members would delete copy/move assignment that `std::vector` sorting/erase needs).
//   - The C# optional `string? Name` ports as `std::optional<std::string>`.
//   - `int topN = int.MaxValue` ports as `int top_n = INT_MAX`.
//   - The C# `internal InfluenceDiagnostics(paretoK, elpdLoo, dataComponents,
//     diagnosticThreshold)` constructor ports as public so `corehydro::estimation::BayesianAnalysis`
//     (and C++ unit tests) can construct sample-size-threshold diagnostics directly.
//   - Because C++ cannot overload `get_problematic_observations()` alongside
//     `get_problematic_observations(double threshold = 0.7)` without ambiguity on a 0-arg call,
//     the parameterless overload uses the active reliability limit (`diagnostic_threshold_` when
//     sample-size-dependent, else 0.7) and the 1-arg overload takes a required `double threshold`.
//   - The C# reliability-summary strings use the Unicode "GREATER-THAN OR EQUAL TO" glyph in
//     the legacy branches; this port uses the ASCII ">=" (portability rule: no non-keyboard
//     Unicode in the core). The upstream tests only assert the leading keyword substrings and
//     formatted threshold values, which are preserved verbatim.
//
// SKIPPED (deliberate): the `XElement` constructors on InfluenceDiagnostics / ObservationInfluence
// (C# 166 / 541) and `ToXElement()` on both (C# 441 / 672) -- XML, there is no XElement port in
// this core. `ObservationInfluence.ToString()` (C# 696) -- presentation-only (`:G4`/`:F3`/`:F2`
// + Category name assembly), not oracle-checked and not called by any compute path; skipped.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/models/support/data_component.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::diagnostics {

// Categorizes a Pareto-k diagnostic relative to the active reliability boundaries (C# `enum
// ParetoKCategory`, C# 709).
enum class ParetoKCategory {
    Good,     // k < active reliability limit (0.5 legacy, or diagnostic_threshold)
    OK,       // active reliability limit <= k < 0.7
    Bad,      // 0.7 <= k < 1.0
    VeryBad,  // k >= 1.0 (or NaN)
};

class InfluenceDiagnostics {
   public:
    // ------------------------------------------------------------------------------------
    // Nested value type (C# `public readonly struct ObservationInfluence`, C# 486)
    // ------------------------------------------------------------------------------------

    // Represents influence diagnostics for a single observation. The legacy public constructor
    // (C# 502) defaults `value` to NaN, `data_type` to Exact, `count` to 1, `name` to none; the
    // Bayesian sample-size-threshold constructor (C# 521) stores the active reliability limit.
    class ObservationInfluence {
       public:
        ObservationInfluence(
            int index, double pareto_k, double elpd_loo,
            double value = std::numeric_limits<double>::quiet_NaN(),
            corehydro::models::DataComponentType data_type = corehydro::models::DataComponentType::Exact,
            int count = 1, std::optional<std::string> name = std::nullopt)
            : ObservationInfluence(index, pareto_k, elpd_loo, kLegacyGoodThreshold, false, value,
                                   data_type, count, std::move(name)) {}

        ObservationInfluence(
            int index, double pareto_k, double elpd_loo, double diagnostic_threshold,
            bool uses_sample_size_diagnostic_threshold,
            double value = std::numeric_limits<double>::quiet_NaN(),
            corehydro::models::DataComponentType data_type = corehydro::models::DataComponentType::Exact,
            int count = 1, std::optional<std::string> name = std::nullopt)
            : index_(index),
              pareto_k_(pareto_k),
              elpd_loo_(elpd_loo),
              value_(value),
              data_type_(data_type),
              count_(count),
              name_(std::move(name)),
              diagnostic_threshold_(diagnostic_threshold),
              uses_sample_size_diagnostic_threshold_(uses_sample_size_diagnostic_threshold) {}

        int index() const { return index_; }
        double pareto_k() const { return pareto_k_; }
        double elpd_loo() const { return elpd_loo_; }
        double value() const { return value_; }
        corehydro::models::DataComponentType data_type() const { return data_type_; }
        int count() const { return count_; }
        const std::optional<std::string>& name() const { return name_; }

        // The diagnostic category using the stored draw-count limit or legacy fixed thresholds
        // (C# `Category`, C# 653). Comparisons are ported verbatim (NaN falls through to VeryBad).
        ParetoKCategory category() const {
            double good_threshold = uses_sample_size_diagnostic_threshold_ ? diagnostic_threshold_
                                                                           : kLegacyGoodThreshold;
            if (pareto_k_ < good_threshold) return ParetoKCategory::Good;
            if (pareto_k_ < 0.7) return ParetoKCategory::OK;
            if (pareto_k_ < 1.0) return ParetoKCategory::Bad;
            return ParetoKCategory::VeryBad;
        }

       private:
        static constexpr double kLegacyGoodThreshold = 0.5;

        int index_;
        double pareto_k_;
        double elpd_loo_;
        double value_;
        corehydro::models::DataComponentType data_type_;
        int count_;
        std::optional<std::string> name_;
        double diagnostic_threshold_ = kLegacyGoodThreshold;
        bool uses_sample_size_diagnostic_threshold_ = false;
    };

    // ------------------------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------------------------

    // Creates an empty influence diagnostics instance (C# 65): empty observations, rollups NaN.
    InfluenceDiagnostics()
        : mean_pareto_k_(std::numeric_limits<double>::quiet_NaN()),
          max_pareto_k_(std::numeric_limits<double>::quiet_NaN()) {}

    // Creates influence diagnostics from computed observation metrics (C# 77). C#'s
    // ArgumentNullException guard has no analogue (C++ vectors are never null).
    explicit InfluenceDiagnostics(std::vector<ObservationInfluence> observations)
        : observations_(std::move(observations)) {
        compute_summary_statistics();
    }

    // Creates influence diagnostics from PSIS-LOO results using the legacy fixed thresholds
    // (C# 91). Throws std::invalid_argument (C# ArgumentException) when the array lengths don't
    // match, or when the optional data components' count doesn't match. `data_components` ==
    // nullopt mirrors the C# `List<DataComponent>? dataComponents = null`.
    InfluenceDiagnostics(const std::vector<double>& pareto_k, const std::vector<double>& elpd_loo,
                         std::optional<std::vector<corehydro::models::DataComponent>> data_components =
                             std::nullopt)
        : InfluenceDiagnostics(pareto_k, elpd_loo, std::move(data_components),
                               kLegacyDiagnosticThreshold, false) {}

    // Creates Bayesian influence diagnostics with a sample-size-dependent Pareto-k threshold
    // (C# internal ctor, C# 105). Clamps `diagnostic_threshold` to `std::min(threshold, 0.7)`
    // and throws `std::invalid_argument` if `diagnostic_threshold` is NaN.
    InfluenceDiagnostics(const std::vector<double>& pareto_k, const std::vector<double>& elpd_loo,
                         std::optional<std::vector<corehydro::models::DataComponent>> data_components,
                         double diagnostic_threshold)
        : InfluenceDiagnostics(pareto_k, elpd_loo, std::move(data_components), diagnostic_threshold,
                               true) {}

    // ------------------------------------------------------------------------------------
    // Properties (C# 196-263)
    // ------------------------------------------------------------------------------------

    const std::vector<ObservationInfluence>& observations() const { return observations_; }
    int count() const { return static_cast<int>(observations_.size()); }
    double mean_pareto_k() const { return mean_pareto_k_; }
    double max_pareto_k() const { return max_pareto_k_; }
    int count_pareto_k_above_05() const { return count_pareto_k_above_05_; }
    int count_pareto_k_above_07() const { return count_pareto_k_above_07_; }
    int count_pareto_k_above_10() const { return count_pareto_k_above_10_; }

    // Active Pareto-k reliability threshold and whether it came from posterior draw count
    // (read-only accessors for the private C# `_diagnosticThreshold` /
    // `_usesSampleSizeDiagnosticThreshold` fields, which C# tests inspect via ToXElement).
    double diagnostic_threshold() const { return diagnostic_threshold_; }
    bool uses_sample_size_diagnostic_threshold() const {
        return uses_sample_size_diagnostic_threshold_;
    }

    // Proportion of observations with Pareto k >= 0.7 (C# 251). Empty -> 0.
    double proportion_problematic() const {
        return count() > 0 ? static_cast<double>(count_pareto_k_above_07_) / count() : 0.0;
    }

    // Whether the PSIS-LOO estimates satisfy the active Pareto-k reliability limit (C# 261):
    // draw-count-specific threshold checks `count_above_diagnostic_threshold == 0`; legacy
    // constructors retain `< 1% above 0.7 and 0 above 1.0`.
    bool is_reliable() const {
        return uses_sample_size_diagnostic_threshold_
                   ? count_pareto_k_above_diagnostic_threshold_ == 0
                   : proportion_problematic() < 0.01 && count_pareto_k_above_10_ == 0;
    }

    // ------------------------------------------------------------------------------------
    // Methods (C# 335-434)
    // ------------------------------------------------------------------------------------

    // Observations sorted by descending Pareto k, truncated to `top_n` (C# 335). Uses
    // NaN-safe ordering matching C#'s `OrderByDescending(o => o.ParetoK)` (NaN sorts last).
    std::vector<ObservationInfluence> get_most_influential_observations(int top_n = INT_MAX) const {
        if (observations_.empty()) return {};

        std::vector<ObservationInfluence> sorted = observations_;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const ObservationInfluence& a, const ObservationInfluence& b) {
                             return corehydro::numerics::nan_safe_greater(a.pareto_k(),
                                                                          b.pareto_k());
                         });
        int take = std::min(top_n, static_cast<int>(sorted.size()));
        if (take < 0) take = 0;
        sorted.erase(sorted.begin() + take, sorted.end());
        return sorted;
    }

    // Observations with Pareto k >= the instance's active reliability limit (draw-count limit
    // for Bayesian diagnostics, otherwise 0.7), including NaN sorted as +Inf (C# 355).
    std::vector<ObservationInfluence> get_problematic_observations() const {
        return get_problematic_observations(uses_sample_size_diagnostic_threshold_
                                                ? diagnostic_threshold_
                                                : kLegacyDiagnosticThreshold);
    }

    // Observations with Pareto k >= threshold (including NaN), sorted by descending Pareto k
    // with NaN ordered as +Inf (C# 370).
    std::vector<ObservationInfluence> get_problematic_observations(double threshold) const {
        if (observations_.empty()) return {};

        std::vector<ObservationInfluence> result;
        for (const auto& o : observations_) {
            if (std::isnan(o.pareto_k()) || o.pareto_k() >= threshold) result.push_back(o);
        }
        std::stable_sort(result.begin(), result.end(),
                         [](const ObservationInfluence& a, const ObservationInfluence& b) {
                             double ka = std::isnan(a.pareto_k())
                                             ? std::numeric_limits<double>::infinity()
                                             : a.pareto_k();
                             double kb = std::isnan(b.pareto_k())
                                             ? std::numeric_limits<double>::infinity()
                                             : b.pareto_k();
                             return ka > kb;
                         });
        return result;
    }

    // Reliability category as a human-readable string (C# 385). Pure string assembly, no side
    // effects; leading keywords and formatted sample-size threshold match C# verbatim (ASCII
    // ">=" replaces the Unicode glyph in legacy branches).
    std::string get_reliability_summary() const {
        if (count() == 0) return "No observations available for diagnostics.";

        if (uses_sample_size_diagnostic_threshold_) {
            if (count_pareto_k_above_10_ > 0) {
                return "UNRELIABLE: " + std::to_string(count_pareto_k_above_10_) +
                       " observation(s) have Pareto k >= 1.0. "
                       "The corresponding PSIS estimates do not have a finite-mean guarantee.";
            }

            char thresh_buf[64];
            std::snprintf(thresh_buf, sizeof thresh_buf, "%.3f", diagnostic_threshold_);

            if (count_pareto_k_above_diagnostic_threshold_ > 0) {
                return "CAUTION: " + std::to_string(count_pareto_k_above_diagnostic_threshold_) +
                       " observation(s) have Pareto k >= " + std::string(thresh_buf) +
                       ", the reliability limit for this posterior sample size.";
            }

            return "GOOD: All observations have Pareto k < " + std::string(thresh_buf) +
                   ", the reliability limit for this posterior sample size.";
        }

        if (count_pareto_k_above_10_ > 0) {
            return "UNRELIABLE: " + std::to_string(count_pareto_k_above_10_) +
                   " observation(s) have Pareto k >= 1.0. The PSIS-LOO estimates are unreliable. "
                   "Consider using exact LOO-CV or WAIC.";
        }

        if (proportion_problematic() >= 0.01) {
            return "CAUTION: " + std::to_string(count_pareto_k_above_07_) +
                   " observation(s) have Pareto k >= 0.7. PSIS-LOO estimates may be biased. "
                   "Consider using exact LOO-CV for problematic points.";
        }

        if (count_pareto_k_above_05_ > 0) {
            return "OK: " + std::to_string(count_pareto_k_above_05_) +
                   " observation(s) have moderate influence (0.5 <= k < 0.7). PSIS-LOO estimates "
                   "should be reasonably accurate.";
        }

        return "GOOD: All observations have Pareto k < 0.5. PSIS-LOO estimates are reliable.";
    }

    // The observation at the given index (C# `this[int]`, C# 434).
    const ObservationInfluence& operator[](int index) const {
        return observations_[static_cast<std::size_t>(index)];
    }

   private:
    static constexpr double kLegacyDiagnosticThreshold = 0.7;

    // Shared initializing constructor (C# 121).
    InfluenceDiagnostics(const std::vector<double>& pareto_k, const std::vector<double>& elpd_loo,
                         std::optional<std::vector<corehydro::models::DataComponent>> data_components,
                         double diagnostic_threshold, bool uses_sample_size_diagnostic_threshold) {
        if (pareto_k.size() != elpd_loo.size())
            throw std::invalid_argument("Array lengths must match.");
        if (data_components.has_value() && data_components->size() != pareto_k.size())
            throw std::invalid_argument("DataComponents count must match array lengths.");
        if (std::isnan(diagnostic_threshold))
            throw std::invalid_argument("Diagnostic threshold cannot be NaN.");

        diagnostic_threshold_ = std::min(diagnostic_threshold, kLegacyDiagnosticThreshold);
        uses_sample_size_diagnostic_threshold_ = uses_sample_size_diagnostic_threshold;
        std::size_t observation_count = pareto_k.size();
        observations_.reserve(observation_count);
        for (std::size_t i = 0; i < observation_count; ++i) {
            if (data_components.has_value()) {
                const corehydro::models::DataComponent& dc = (*data_components)[i];
                observations_.emplace_back(static_cast<int>(i), pareto_k[i], elpd_loo[i],
                                           diagnostic_threshold_,
                                           uses_sample_size_diagnostic_threshold_, dc.value(),
                                           dc.type(), dc.count(), dc.name());
            } else {
                observations_.emplace_back(static_cast<int>(i), pareto_k[i], elpd_loo[i],
                                           diagnostic_threshold_,
                                           uses_sample_size_diagnostic_threshold_);
            }
        }
        compute_summary_statistics();
    }

    // Computes summary statistics from the observation data (C# 272). NaN Pareto-k values count
    // above every threshold (never reliable) while contributing nothing to the mean or maximum;
    // +Inf values propagate through mean/max and count above every threshold, matching C#.
    void compute_summary_statistics() {
        if (observations_.empty()) {
            mean_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
            max_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
            count_pareto_k_above_05_ = 0;
            count_pareto_k_above_07_ = 0;
            count_pareto_k_above_10_ = 0;
            count_pareto_k_above_diagnostic_threshold_ = 0;
            return;
        }

        double sum = 0.0;
        double max = -std::numeric_limits<double>::infinity();
        int count05 = 0, count07 = 0, count10 = 0, count_diagnostic = 0;
        int valid_count = 0;

        for (const auto& o : observations_) {
            double k = o.pareto_k();
            if (std::isnan(k)) {
                // A tail fit that produced no estimate is an unreliable pointwise unit:
                // it exceeds every limit but contributes nothing to the mean or maximum.
                ++count05;
                ++count07;
                ++count10;
                ++count_diagnostic;
                continue;
            }

            sum += k;
            ++valid_count;
            if (k > max) max = k;
            if (k >= 0.5) ++count05;
            if (k >= 0.7) ++count07;
            if (k >= 1.0) ++count10;
            if (k >= diagnostic_threshold_) ++count_diagnostic;
        }

        if (valid_count == 0) {
            mean_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
            max_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
        } else {
            mean_pareto_k_ = sum / valid_count;
            max_pareto_k_ = max;
        }
        count_pareto_k_above_05_ = count05;
        count_pareto_k_above_07_ = count07;
        count_pareto_k_above_10_ = count10;
        count_pareto_k_above_diagnostic_threshold_ = count_diagnostic;
    }

    // ------------------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------------------
    std::vector<ObservationInfluence> observations_;
    double mean_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
    double max_pareto_k_ = std::numeric_limits<double>::quiet_NaN();
    int count_pareto_k_above_05_ = 0;
    int count_pareto_k_above_07_ = 0;
    int count_pareto_k_above_10_ = 0;
    double diagnostic_threshold_ = kLegacyDiagnosticThreshold;
    bool uses_sample_size_diagnostic_threshold_ = false;
    int count_pareto_k_above_diagnostic_threshold_ = 0;
};

}  // namespace corehydro::diagnostics
