// ported from: RMC-BestFit/src/RMC.BestFit/Estimation/ProfileLikelihoodIntervalBracketer.cs @ 0d478ef
//
// Finds finite, model-constrained threshold crossings for likelihood-profile intervals.
// Probes outward from an estimated parameter value without evaluating a nonfinite model bound.
// Once two finite profile evaluations straddle the threshold, verifies that finite bracket
// with `rootfinding::bracket` and solves it with `rootfinding::solve` using their defaults.
// A finite model bound is returned unchanged when its finite profile value does not cross the
// threshold; unavailable bounds instead back off via bisection and fail explicitly if no
// finite threshold-crossing bracket exists.
#pragma once
#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>

#include "corehydro/numerics/math/rootfinding/brent.hpp"

namespace corehydro::estimation {

class ProfileLikelihoodIntervalBracketer {
   public:
    // Finds one side of a likelihood-profile threshold crossing.
    // Returns the finite threshold crossing, or the finite model bound when no crossing
    // occurs before it.
    static double find_threshold_crossing(const std::function<double(double)>& profile_difference,
                                          double estimate, double model_bound, bool is_lower) {
        if (!profile_difference) {
            throw std::invalid_argument("profile_difference cannot be null.");
        }

        if (!std::isfinite(estimate)) {
            throw std::out_of_range("The estimated parameter value must be finite.");
        }

        if (std::isfinite(model_bound) && (is_lower ? model_bound > estimate : model_bound < estimate)) {
            throw std::out_of_range(
                "The model bound must lie on the requested side of the estimated parameter value.");
        }

        if (model_bound == estimate) return estimate;

        double estimate_difference = evaluate_finite_profile_difference(profile_difference, estimate);
        if (estimate_difference == 0.0) return estimate;

        double distance_to_finite_bound =
            std::isfinite(model_bound) ? std::fabs(model_bound - estimate)
                                       : std::numeric_limits<double>::infinity();
        double step = get_initial_probe_step(estimate, distance_to_finite_bound);
        double last_finite_value = estimate;
        double last_finite_difference = estimate_difference;

        for (int probe = 0; probe < kMaximumFiniteProbeCount; ++probe) {
            double candidate = is_lower ? estimate - step : estimate + step;
            if (!std::isfinite(candidate)) break;

            bool reached_finite_bound = false;
            if (std::isfinite(model_bound)) {
                if (is_lower && candidate < model_bound) {
                    candidate = model_bound;
                    reached_finite_bound = true;
                } else if (!is_lower && candidate > model_bound) {
                    candidate = model_bound;
                    reached_finite_bound = true;
                }
            }

            double candidate_difference = 0.0;
            try {
                candidate_difference =
                    evaluate_finite_profile_difference(profile_difference, candidate);
            } catch (const std::runtime_error& exception) {
                return back_off_from_unavailable_probe(profile_difference, last_finite_value,
                                                       last_finite_difference, candidate,
                                                       model_bound, is_lower, exception.what());
            }

            if (candidate_difference == 0.0) return candidate;

            if (have_opposite_signs(last_finite_difference, candidate_difference)) {
                return solve_finite_bracket(profile_difference, last_finite_value,
                                            last_finite_difference, candidate,
                                            candidate_difference, model_bound, is_lower);
            }

            if (reached_finite_bound) return model_bound;

            last_finite_value = candidate;
            last_finite_difference = candidate_difference;
            step *= kProbeExpansionFactor;
        }

        throw std::runtime_error(
            "A finite likelihood-profile threshold-crossing bracket could not be found within the "
            "model bounds.");
    }

   private:
    static constexpr int kMaximumFiniteProbeCount = 64;
    static constexpr double kProbeExpansionFactor = 1.6;

    // Evaluates a profile difference and rejects unavailable or nonfinite objective values.
    static double evaluate_finite_profile_difference(
        const std::function<double(double)>& profile_difference, double value) {
        try {
            double difference = profile_difference(value);
            if (!std::isfinite(difference)) {
                throw std::runtime_error("The profile evaluation did not return a finite value.");
            }
            return difference;
        } catch (const std::runtime_error&) {
            throw;
        } catch (const std::exception& exception) {
            throw std::runtime_error(
                std::string("The profile evaluation could not be completed: ") + exception.what());
        }
    }

    // Backs off from an unavailable outward probe via bisection to recover a finite
    // threshold-crossing bracket.
    static double back_off_from_unavailable_probe(
        const std::function<double(double)>& profile_difference, double last_finite_value,
        double last_finite_difference, double unavailable_value, double model_bound, bool is_lower,
        const std::string& unavailable_message) {
        for (int probe = 0; probe < kMaximumFiniteProbeCount; ++probe) {
            double midpoint = 0.5 * last_finite_value + 0.5 * unavailable_value;
            if (!std::isfinite(midpoint) || midpoint == last_finite_value ||
                midpoint == unavailable_value) {
                break;
            }

            double midpoint_difference = 0.0;
            try {
                midpoint_difference =
                    evaluate_finite_profile_difference(profile_difference, midpoint);
            } catch (const std::runtime_error&) {
                unavailable_value = midpoint;
                continue;
            }

            if (midpoint_difference == 0.0) return midpoint;

            if (have_opposite_signs(last_finite_difference, midpoint_difference)) {
                return solve_finite_bracket(profile_difference, last_finite_value,
                                            last_finite_difference, midpoint, midpoint_difference,
                                            model_bound, is_lower);
            }

            last_finite_value = midpoint;
            last_finite_difference = midpoint_difference;
        }

        std::string message =
            "A finite likelihood-profile threshold-crossing bracket could not be found within the "
            "model bounds.";
        if (!unavailable_message.empty()) {
            message += " Cause: " + unavailable_message;
        }
        throw std::runtime_error(message);
    }

    // Gets the first finite outward probe magnitude.
    static double get_initial_probe_step(double estimate, double distance_to_finite_bound) {
        double scale = std::max(1.0, std::fabs(estimate) * 0.1);
        return std::isfinite(distance_to_finite_bound)
                   ? std::min(scale, distance_to_finite_bound * 0.5)
                   : scale;
    }

    // Determines whether two finite values straddle zero without risking product underflow.
    static bool have_opposite_signs(double first, double second) {
        return (first < 0.0 && second > 0.0) || (first > 0.0 && second < 0.0);
    }

    // Verifies and solves a finite threshold-crossing bracket using Brent's bracket and solver.
    static double solve_finite_bracket(const std::function<double(double)>& profile_difference,
                                       double estimate, double estimate_difference,
                                       double candidate, double candidate_difference,
                                       double model_bound, bool is_lower) {
        double lower = is_lower ? candidate : estimate;
        double upper = is_lower ? estimate : candidate;
        double lower_difference = is_lower ? candidate_difference : estimate_difference;
        double upper_difference = is_lower ? estimate_difference : candidate_difference;
        const double initial_lower = lower;
        const double initial_upper = upper;

        auto finite_bracket_difference = [&](double value) -> double {
            if (value == initial_lower) return lower_difference;
            if (value == initial_upper) return upper_difference;

            if (!std::isfinite(value) || value < initial_lower || value > initial_upper) {
                throw std::runtime_error(
                    "Brent attempted to evaluate the likelihood profile outside its finite "
                    "model-constrained bracket.");
            }

            return evaluate_finite_profile_difference(profile_difference, value);
        };

        double f1 = 0.0;
        double f2 = 0.0;
        bool bracketed = corehydro::numerics::math::rootfinding::bracket(
            finite_bracket_difference, lower, upper, f1, f2);
        if (!bracketed || !std::isfinite(lower) || !std::isfinite(upper) ||
            (std::isfinite(model_bound) &&
             (is_lower ? lower < model_bound : upper > model_bound))) {
            throw std::runtime_error(
                "A finite likelihood-profile threshold-crossing bracket could not be retained "
                "within the model bounds.");
        }

        double root =
            corehydro::numerics::math::rootfinding::solve(finite_bracket_difference, lower, upper);
        if (!std::isfinite(root) ||
            (std::isfinite(model_bound) &&
             (is_lower ? (root < model_bound || root > estimate)
                       : (root > model_bound || root < estimate)))) {
            throw std::runtime_error(
                "Brent did not return a finite likelihood-profile threshold crossing within the "
                "model bounds.");
        }

        return root;
    }
};

}  // namespace corehydro::estimation
