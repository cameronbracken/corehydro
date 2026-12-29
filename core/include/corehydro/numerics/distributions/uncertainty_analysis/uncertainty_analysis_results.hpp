// ported from: Numerics/Distributions/Univariate/Uncertainty Analysis/UncertaintyAnalysisResults.cs @ f97fb00
//
// Result container every univariate uncertainty analysis assembles: the mode/point-estimate
// curve, the mean (predictive) curve, the confidence-interval band, the recorded parameter sets,
// and the fit scalars (AIC/BIC/DIC/RMSE/ERL). A HYBRID -- both a plain result DTO (empty ctor,
// initializing AIC/BIC/DIC/RMSE/ERL to NaN) and a "compute ctor" that derives its own curves
// from a parent distribution plus a fixed array of sampled distributions. The Process* methods
// are transcribed formula-for-formula and chunk-order-for-chunk-order (ReductionChunks = 64)
// from the C# so downstream analyses reproduce identical numbers.
//
// v2.3.0 sync (@ f97fb00):
//  * Default ctor initializes AIC/BIC/DIC/RMSE/ERL to NaN (matching the ensemble ctor).
//  * Fixed 64-chunk reduction order in compute_mean_curve (matching C# ReductionChunks = 64).
//  * Fixed log-transform minY/maxY initialization to include knot 0 (quantiles[0]).
//  * Added weighted process_mean_curve(sampled, probabilities, weights, min_prob, max_prob).
//
// DEVIATIONS from the C# source, all deliberate:
//  * Persistence DROPPED (~270 lines): ToByteArray / FromByteArray / FromByteArrayLegacy
//    (System.Text.Json + BinaryFormatter) and ToXElement / FromXElement (XElement) with their JSON
//    converter wiring. Out of scope for this numerical port -- GUI/on-disk serialization with no
//    numerical content; nothing downstream in the ported layers consumes them.
//  * Threading REMOVED: every C# Parallel.For / Tools.ParallelAdd reduction (the CI quantile scan,
//    the min/max scan and CDF sum in the mean curve, the parameter-set capture) becomes a plain
//    serial loop. The reductions are order-independent sums / independent writes, so the serial
//    form is numerically identical to the parallel one.
//  * The C# `using Numerics.Sampling.MCMC` is unused; no dependency on MCMCResults is introduced.
//  * Parent is taken by const reference (never null) instead of a nullable pointer arg, so the C#
//    ArgumentNullException(parentDistribution) guard is structurally unreachable and omitted; the
//    empty-sampled / empty-probabilities / alpha-range guards are preserved as std::invalid_argument
//    / std::out_of_range throws. The C#-null-dist NaN filtering in ProcessConfidenceIntervals is
//    preserved (a caller may still pass a null pointer in the array).
//  * Sampled distributions are passed as a non-owning std::vector<const UnivariateDistributionBase*>,
//    mirroring the C# UnivariateDistributionBase[] of polymorphic dists the array does not own.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/interpolation/linear.hpp"
#include "corehydro/numerics/data/interpolation/transform.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

class UncertaintyAnalysisResults {
   public:
    static constexpr std::size_t kReductionChunks = 64;

    // Construct an empty instance (plain result DTO; AIC/BIC/DIC/RMSE/ERL start as NaN).
    UncertaintyAnalysisResults()
        : aic(std::numeric_limits<double>::quiet_NaN()),
          bic(std::numeric_limits<double>::quiet_NaN()),
          dic(std::numeric_limits<double>::quiet_NaN()),
          rmse(std::numeric_limits<double>::quiet_NaN()),
          erl(std::numeric_limits<double>::quiet_NaN()) {}

    // Constructs a new instance with computed uncertainty metrics.
    //   parentDistribution  -- the parent (mode/point estimate) distribution.
    //   sampledDistributions -- array of sampled distributions from posterior or bootstrap
    //                           (non-owning; entries may be null, mirroring the C# array).
    //   probabilities       -- array of NON-exceedance probabilities for quantile estimation.
    //   alpha               -- confidence level (default 0.1 for the 90% CI).
    //   minProbability      -- minimum probability for mean-curve range (default 0.001).
    //   maxProbability      -- maximum probability for mean-curve range (default 1 - 1e-9).
    //   recordParameterSets -- if true, stores all parameter sets from the sampled distributions.
    UncertaintyAnalysisResults(
        const UnivariateDistributionBase& parentDistribution,
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions,
        const std::vector<double>& probabilities, double alpha = 0.1,
        double minProbability = 0.001, double maxProbability = 1.0 - 1e-9,
        bool recordParameterSets = false) {
        validate_sampled_distributions(sampledDistributions);
        if (probabilities.empty())
            throw std::invalid_argument("Probabilities cannot be null or empty.");

        process_mode_curve(parentDistribution, probabilities);
        process_confidence_intervals(sampledDistributions, probabilities, alpha);
        process_mean_curve(sampledDistributions, probabilities, minProbability, maxProbability);

        if (recordParameterSets) process_parameter_sets(sampledDistributions);

        // Set default values
        aic = std::numeric_limits<double>::quiet_NaN();
        bic = std::numeric_limits<double>::quiet_NaN();
        dic = std::numeric_limits<double>::quiet_NaN();
        rmse = std::numeric_limits<double>::quiet_NaN();
        erl = std::numeric_limits<double>::quiet_NaN();
    }

    // --- Fields (mirror the C# get/set properties; relaxed-mutation OK for this result object) ---

    // The parent probability distribution (non-owning by default; set_owned_parent_distribution
    // keeps an owned clone alive when callers like BootstrapAnalysis return by value).
    const UnivariateDistributionBase* parent_distribution = nullptr;

    void set_owned_parent_distribution(std::unique_ptr<UnivariateDistributionBase> parent) {
        owned_parent_ = std::shared_ptr<const UnivariateDistributionBase>(std::move(parent));
        parent_distribution = owned_parent_.get();
    }

    // The array of parameter sets.
    std::vector<math::optimization::ParameterSet> parameter_sets;

    // The confidence intervals, [p][2] (lower, upper) per probability.
    std::vector<std::array<double, 2>> confidence_intervals;

    // The mode (or computed) curve from the parent distribution.
    std::vector<double> mode_curve;

    // The mean (or predictive) curve.
    std::vector<double> mean_curve;

    // Akaike information criteria (AIC) of the fit.
    double aic = std::numeric_limits<double>::quiet_NaN();
    // Bayesian information criteria (BIC) of the fit.
    double bic = std::numeric_limits<double>::quiet_NaN();
    // Deviance Information Criterion (DIC) of the fit.
    double dic = std::numeric_limits<double>::quiet_NaN();
    // Root Mean Square Error (RMSE) of the fit.
    double rmse = std::numeric_limits<double>::quiet_NaN();
    // Effective Record Length (ERL).
    double erl = std::numeric_limits<double>::quiet_NaN();

    // --- Process* methods (public, mirroring the C# layout) ---

    // Process and set the parent distribution and computed curve (mode / plug-in / point estimate).
    void process_mode_curve(const UnivariateDistributionBase& parentDistribution,
                            const std::vector<double>& probabilities) {
        if (probabilities.empty())
            throw std::invalid_argument("Probabilities cannot be null or empty.");

        parent_distribution = &parentDistribution;
        mode_curve = parent_distribution->inverse_cdf(probabilities);
    }

    // Process and set the confidence intervals from a list of sampled distributions. alpha default
    // 0.1 -> 90% confidence intervals.
    void process_confidence_intervals(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions,
        const std::vector<double>& probabilities, double alpha = 0.1) {
        validate_sampled_distributions(sampledDistributions);
        if (probabilities.empty())
            throw std::invalid_argument("Probabilities cannot be null or empty.");
        if (alpha <= 0.0 || alpha >= 1.0)
            throw std::out_of_range("Alpha must be between 0 and 1.");

        std::size_t B = sampledDistributions.size();
        std::size_t p = probabilities.size();
        double lowerCI = alpha / 2.0;
        double upperCI = 1.0 - alpha / 2.0;
        confidence_intervals.assign(p, {0.0, 0.0});

        // Loop over probabilities and record percentiles (C# Parallel.For -> serial loop).
        for (std::size_t i = 0; i < p; ++i) {
            std::vector<double> x_values(B);
            for (std::size_t idx = 0; idx < B; ++idx) {
                x_values[idx] = sampledDistributions[idx] != nullptr
                                    ? sampledDistributions[idx]->inverse_cdf(probabilities[i])
                                    : std::numeric_limits<double>::quiet_NaN();
            }

            // Filter non-finite values from failed or invalid fits and sort.
            std::vector<double> valid_values;
            valid_values.reserve(B);
            for (std::size_t j = 0; j < B; ++j)
                if (std::isfinite(x_values[j])) valid_values.push_back(x_values[j]);
            if (valid_values.empty())
                throw std::runtime_error(
                    "No finite sampled quantiles are available for the requested probability.");
            std::sort(valid_values.begin(), valid_values.end());

            confidence_intervals[i][0] = data::percentile(valid_values, lowerCI, true);
            confidence_intervals[i][1] = data::percentile(valid_values, upperCI, true);
        }
    }

    // Computes the mean (predictive) curve by averaging CDFs across all sampled distributions,
    // using a log-spaced quantile grid for efficient coverage across wide ranges.
    void process_mean_curve(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions,
        const std::vector<double>& probabilities, double minProbability = 0.001,
        double maxProbability = 1.0 - 1e-9) {
        validate_sampled_distributions(sampledDistributions);
        if (probabilities.empty())
            throw std::invalid_argument("Probabilities cannot be null or empty.");

        mean_curve = compute_mean_curve(sampledDistributions, nullptr, probabilities,
                                        minProbability, maxProbability);
    }

    // Computes the weighted mean (predictive) curve by averaging the CDFs of the sampled
    // distributions with the given non-negative finite weights (which need not sum to 1).
    // When every non-null distribution carries the same weight, delegates to the unweighted path
    // for bitwise identity. Zero-weight distributions are excluded from both the range and sums.
    void process_mean_curve(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions,
        const std::vector<double>& probabilities, const std::vector<double>& weights,
        double minProbability = 0.001, double maxProbability = 1.0 - 1e-9) {
        validate_sampled_distributions(sampledDistributions);
        if (probabilities.empty())
            throw std::invalid_argument("Probabilities cannot be null or empty.");
        if (weights.size() != sampledDistributions.size())
            throw std::invalid_argument(
                "There must be exactly one weight per sampled distribution.");

        bool uniform = true;
        bool any_positive = false;
        bool seen = false;
        double common = 0.0;
        double sum = 0.0;
        for (std::size_t j = 0; j < weights.size(); ++j) {
            if (!is_finite(weights[j]) || weights[j] < 0.0)
                throw std::out_of_range("Each weight must be finite and non-negative.");
            if (sampledDistributions[j] == nullptr) continue;
            if (weights[j] > 0.0) any_positive = true;
            sum += weights[j];
            if (!seen) {
                common = weights[j];
                seen = true;
            } else if (weights[j] != common) {
                uniform = false;
            }
        }
        if (!any_positive)
            throw std::invalid_argument(
                "At least one non-null sampled distribution must have a positive weight.");
        if (std::isinf(sum))
            throw std::out_of_range("The total weight must be finite.");

        mean_curve = compute_mean_curve(sampledDistributions, uniform ? nullptr : &weights,
                                        probabilities, minProbability, maxProbability);
    }

    // Processes and stores the parameter sets from all sampled distributions.
    void process_parameter_sets(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions) {
        if (sampledDistributions.empty())
            throw std::invalid_argument("Sampled distributions cannot be null or empty.");

        std::size_t B = sampledDistributions.size();
        std::size_t number_of_parameters =
            parent_distribution != nullptr
                ? static_cast<std::size_t>(parent_distribution->number_of_parameters())
                : 0;
        if (number_of_parameters == 0) {
            for (const auto* distribution : sampledDistributions) {
                if (distribution != nullptr) {
                    number_of_parameters =
                        static_cast<std::size_t>(distribution->number_of_parameters());
                    break;
                }
            }
        }
        if (number_of_parameters == 0)
            throw std::invalid_argument(
                "Every sampled distribution is null; the parameter count is unknown.");
        parameter_sets.assign(B, math::optimization::ParameterSet());
        for (std::size_t idx = 0; idx < B; ++idx) {
            if (sampledDistributions[idx] != nullptr) {
                parameter_sets[idx] = math::optimization::ParameterSet(
                    sampledDistributions[idx]->get_parameters(),
                    std::numeric_limits<double>::quiet_NaN());
            } else {
                parameter_sets[idx] = math::optimization::ParameterSet(
                    std::vector<double>(number_of_parameters,
                                        std::numeric_limits<double>::quiet_NaN()),
                    std::numeric_limits<double>::quiet_NaN());
            }
        }
    }

   private:
    std::shared_ptr<const UnivariateDistributionBase> owned_parent_;

    static std::vector<double> compute_mean_curve(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions,
        const std::vector<double>* weights, const std::vector<double>& probabilities,
        double minProbability, double maxProbability) {
        const std::size_t B = sampledDistributions.size();

        double minX = std::numeric_limits<double>::max();
        double maxX = std::numeric_limits<double>::lowest();
        for (std::size_t j = 0; j < B; ++j) {
            if (sampledDistributions[j] == nullptr) continue;
            if (weights != nullptr && (*weights)[j] == 0.0) continue;
            const double innerMin = sampledDistributions[j]->inverse_cdf(minProbability);
            const double innerMax = sampledDistributions[j]->inverse_cdf(maxProbability);
            if (innerMin < minX) minX = innerMin;
            if (innerMax > maxX) maxX = innerMax;
        }

        const double shift = minX <= 0.0 ? std::fabs(minX) + 1.0 : 0.0;
        const double min_val = minX + shift;
        const double max_val = maxX + shift;
        const int order = static_cast<int>(std::floor(std::log10(max_val) - std::log10(min_val)));
        const int bins = std::max(200, std::min(1000, 100 * order));

        std::vector<double> quantiles(static_cast<std::size_t>(bins));
        const double delta = (std::log10(max_val) - std::log10(min_val)) / (bins - 1);
        for (int i = 0; i < bins; ++i) {
            const double logX = std::log10(min_val) + i * delta;
            quantiles[static_cast<std::size_t>(i)] = std::pow(10.0, logX) - shift;
        }

        const std::size_t chunk_count = std::min(kReductionChunks, B);
        std::vector<std::vector<double>> chunk_sums(
            chunk_count, std::vector<double>(static_cast<std::size_t>(bins), 0.0));
        std::vector<std::size_t> chunk_valid(chunk_count, 0);
        std::vector<double> chunk_weights(chunk_count, 0.0);

        for (std::size_t c = 0; c < chunk_count; ++c) {
            auto& accumulator = chunk_sums[c];
            const std::size_t start = c * B / chunk_count;
            const std::size_t end = (c + 1) * B / chunk_count;
            std::size_t valid = 0;
            double weight_sum = 0.0;
            for (std::size_t j = start; j < end; ++j) {
                const auto* dist = sampledDistributions[j];
                if (dist == nullptr) continue;
                if (weights == nullptr) {
                    ++valid;
                    for (int i = 0; i < bins; ++i) {
                        accumulator[static_cast<std::size_t>(i)] +=
                            dist->cdf(quantiles[static_cast<std::size_t>(i)]);
                    }
                } else {
                    const double weight = (*weights)[j];
                    if (weight == 0.0) continue;
                    ++valid;
                    weight_sum += weight;
                    for (int i = 0; i < bins; ++i) {
                        accumulator[static_cast<std::size_t>(i)] +=
                            weight * dist->cdf(quantiles[static_cast<std::size_t>(i)]);
                    }
                }
            }
            chunk_valid[c] = valid;
            chunk_weights[c] = weight_sum;
        }

        std::size_t valid_distributions = 0;
        for (std::size_t c = 0; c < chunk_count; ++c) valid_distributions += chunk_valid[c];
        if (valid_distributions == 0)
            throw std::runtime_error("At least one sampled distribution must be non-null.");

        double total_weight = 0.0;
        if (weights != nullptr) {
            for (std::size_t c = 0; c < chunk_count; ++c) total_weight += chunk_weights[c];
        }

        std::vector<double> expected(static_cast<std::size_t>(bins));
        for (int i = 0; i < bins; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            double total = 0.0;
            for (std::size_t c = 0; c < chunk_count; ++c) total += chunk_sums[c][ui];
            expected[ui] = weights == nullptr
                               ? total / static_cast<double>(valid_distributions)
                               : total / total_weight;
        }

        // Build monotonic interpolation points; minY/maxY include knot 0.
        std::vector<double> y_vals{quantiles[0]};
        std::vector<double> x_vals{expected[0]};
        double minY = quantiles[0];
        double maxY = quantiles[0];

        for (int i = 1; i < bins; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            if (expected[ui] > x_vals.back()) {
                minY = std::min(minY, quantiles[ui]);
                maxY = std::max(maxY, quantiles[ui]);
                y_vals.push_back(quantiles[ui]);
                x_vals.push_back(expected[ui]);
            }
        }

        const bool useLogTransform =
            minY > 0.0 && (std::log10(maxY) - std::log10(minY)) > 1.0;

        data::Linear linint(x_vals, y_vals);
        linint.x_transform = data::Transform::NormalZ;
        linint.y_transform =
            useLogTransform ? data::Transform::Logarithmic : data::Transform::None;
        return linint.interpolate(probabilities);
    }

    static void validate_sampled_distributions(
        const std::vector<const UnivariateDistributionBase*>& sampledDistributions) {
        if (sampledDistributions.empty())
            throw std::invalid_argument("Sampled distributions cannot be null or empty.");
        for (const auto* distribution : sampledDistributions)
            if (distribution != nullptr) return;
        throw std::runtime_error("At least one sampled distribution must be non-null.");
    }
};

}  // namespace corehydro::numerics::distributions
