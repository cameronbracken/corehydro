// ported from: RMC-BestFit/src/RMC.BestFit/Estimation/ProfileLikelihoodWarmStartCache.cs @ 0d478ef
//
// Supplies deterministic successful warm starts for likelihood-profile evaluations.
// Each successful profile evaluation contributes its optimized parameter vector at the fixed
// coordinate. Later coordinates try those vectors in nearest-coordinate order, so an
// order-dependent optimizer failure can retry another known successful start without relaxing
// the profile optimizer's convergence requirement.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace corehydro::estimation {

class ProfileLikelihoodWarmStartCache {
   public:
    struct EvaluationResult {
        double difference;
        std::vector<double> parameters;
    };

    using Evaluator = std::function<EvaluationResult(const std::vector<double>&)>;

    // Initializes the cache with the full parameter vector at the estimated coordinate.
    // The supplied vector is copied so caller mutation cannot change later profile warm starts.
    ProfileLikelihoodWarmStartCache(double estimated_value,
                                    const std::vector<double>& estimated_parameters) {
        record_successful_start(estimated_value, estimated_parameters);
    }

    // Evaluates a profile coordinate using successful warm starts in deterministic
    // nearest-first order (by |start.fixed_value - fixed_value|, then by start.fixed_value).
    // A failed attempt remains excluded from the cache; the first successful result is
    // recorded at `fixed_value` (replacing any exact-coordinate entry).
    double evaluate(double fixed_value, const Evaluator& evaluator) {
        if (!evaluator) {
            throw std::invalid_argument("Profile warm-start evaluator cannot be null.");
        }

        std::vector<std::size_t> order(successful_starts_.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const double dist_a = std::fabs(successful_starts_[a].fixed_value - fixed_value);
            const double dist_b = std::fabs(successful_starts_[b].fixed_value - fixed_value);
            if (dist_a != dist_b) return dist_a < dist_b;
            return successful_starts_[a].fixed_value < successful_starts_[b].fixed_value;
        });

        std::optional<std::string> first_failure;
        for (std::size_t index : order) {
            try {
                EvaluationResult result = evaluator(successful_starts_[index].parameters);
                record_successful_start(fixed_value, result.parameters);
                return result.difference;
            } catch (const std::exception& exception) {
                if (!first_failure.has_value()) {
                    first_failure = exception.what();
                }
            }
        }

        std::ostringstream oss;
        oss << "Unable to profile parameter at fixed value " << fixed_value
            << " from any successful warm start.";
        if (first_failure.has_value() && !first_failure->empty()) {
            oss << " First failure: " << *first_failure;
        }
        throw std::runtime_error(oss.str());
    }

    std::size_t size() const { return successful_starts_.size(); }

   private:
    struct CachedStart {
        double fixed_value;
        std::vector<double> parameters;
    };

    // Adds or replaces a successful warm start at one fixed coordinate. Exact coordinate
    // replacement bounds cache growth when a root finder revisits a profile coordinate.
    void record_successful_start(double fixed_value, const std::vector<double>& parameters) {
        std::vector<double> copied_parameters = parameters;
        for (auto& start : successful_starts_) {
            if (start.fixed_value == fixed_value) {
                start.parameters = std::move(copied_parameters);
                return;
            }
        }
        successful_starts_.push_back(CachedStart{fixed_value, std::move(copied_parameters)});
    }

    std::vector<CachedStart> successful_starts_;
};

}  // namespace corehydro::estimation
