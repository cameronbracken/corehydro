// ported from: Numerics/Mathematics/Integration/TrapezoidalRule.cs @ f97fb00
//
// Trapezoidal rule integration by repeated refinement: `Next()` doubles the number of
// trapezoidal panels each call (identical helper to SimpsonsRule's, duplicated rather than
// shared since the two C# classes duplicate it too), with no Simpson/Richardson correction
// applied to the successive estimates. Iteration continues until `EvaluateConvergence` (both
// absolute and relative tolerance) is satisfied, `MaxFunctionEvaluations` is hit, or
// `MaxIterations` is exhausted.
#pragma once
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "corehydro/numerics/math/integration/support/integration_status.hpp"
#include "corehydro/numerics/math/integration/support/integrator.hpp"

namespace corehydro::numerics::math::integration {

/// A class for Trapezoidal rule integration. Integration steps are refined until convergence.
class TrapezoidalRule : public Integrator {
   public:
    /// Constructs a new trapezoidal rule class. `function` is the function to integrate, `min`
    /// and `max` the bounds the integral is computed under.
    TrapezoidalRule(std::function<double(double)> function, double min, double max) {
        if (!function) throw std::invalid_argument("The function cannot be null.");
        if (max <= min)
            throw std::out_of_range(
                "The maximum value cannot be less than or equal to the minimum value.");
        function_ = std::move(function);
        a_ = min;
        b_ = max;
    }

    /// The unidimensional function to integrate.
    const std::function<double(double)>& function() const { return function_; }

    /// The minimum value under which the integral must be computed.
    double min() const { return a_; }

    /// The maximum value under which the integral must be computed.
    double max() const { return b_; }

    /// Evaluates the integral.
    void integrate() override {
        clear_results();
        validate();

        // The latest refinement, reported on every exit that does not converge.
        double best = std::numeric_limits<double>::quiet_NaN();
        try {
            double s0 = 0.0, s1 = 0.0;
            for (int i = 0; i < max_iterations; i++) {
                s0 = next();
                best = s0;

                // Check function evaluations
                if (function_evaluations_ >= max_function_evaluations) {
                    result_ = best;
                    update_status(IntegrationStatus::MaximumFunctionEvaluationsReached);
                    return;
                }

                // Check convergence
                if (i > 2) {
                    if (evaluate_convergence(s1, s0) || (s0 == 0.0 && s1 == 0.0)) {
                        result_ = s0;
                        update_status(IntegrationStatus::Success);
                        return;
                    }
                }
                s1 = s0;
            }
            // Reaching this point means the maximum number of steps were reached before converging.
            result_ = best;
            update_status(IntegrationStatus::MaximumIterationsReached);
        } catch (...) {
            result_ = best;
            update_status(IntegrationStatus::Failure, std::current_exception());
        }
    }

   private:
    double a_ = 0.0, b_ = 0.0, s_ = 0.0;
    std::function<double(double)> function_;

    /// Returns the value of the integral at the nth step of refinement.
    double next() {
        iterations_++;
        if (iterations_ == 1) {
            s_ = 0.5 * (b_ - a_) * (function_(a_) + function_(b_));
            function_evaluations_ += 2;
        } else {
            int it = 1;
            for (int j = 1; j < iterations_ - 1; j++) it <<= 1;
            double tnm = it;
            double del = (b_ - a_) / tnm;
            double x = a_ + 0.5 * del;
            double sum = 0.0;
            for (int j = 0; j < it; j++, x += del) {
                sum += function_(x);
                function_evaluations_ += 1;
            }
            s_ = 0.5 * (s_ + (b_ - a_) * sum / tnm);
        }
        return s_;
    }
};

}  // namespace corehydro::numerics::math::integration
