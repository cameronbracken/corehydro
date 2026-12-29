// ported from: Numerics/Mathematics/Optimization/Local/BrentSearch.cs @ f97fb00
//
// Brent's method for 1D optimization on a bounded interval, combining golden-section search with
// successive parabolic interpolation. As of v2.3.0 (@ f97fb00), Optimize() is a faithful port of
// SciPy's `_minimize_scalar_bounded` (`scipy.optimize.minimize_scalar(method='bounded')`), after
// Brent (1973) and Forsythe, Malcolm, and Moler (1977), and BrentSearch derives directly from the
// ported `Optimizer` base class (carrying `iterations()`, `function_evaluations()`, `status()`,
// `best_parameter_set()`, `parameter_set_trace()`, `hessian()`, `max_function_evaluations`,
// `report_failure`, `record_traces`, and `compute_hessian`) while preserving all legacy standalone
// accessors (`best_parameter()`, `best_fitness()`, `lower_bound()`, `upper_bound()`, `bracket()`)
// used by `Powell`, `BoxCox`, `YeoJohnson`, `optimizer_adapters.hpp`, `optimizer_runner.hpp`, and
// distribution mode/copula estimators.
//
// Constructor sets `absolute_tolerance = 3.0 * (kDoubleMachineEpsilon * 1E-3)` so the absolute
// step-tolerance term `absolute_tolerance / 3.0` is `kDoubleMachineEpsilon * 1E-3` (~1.1E-19).
// `parameter_lower_bounds()` / `parameter_upper_bounds()` expose `{lower_bound_}` / `{upper_bound_}`
// so end-of-run finite-difference Hessian probes stay inside the declared interval.
#pragma once
#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

class BrentSearch : public Optimizer {
   public:
    using Objective = std::function<double(double)>;

    // Construct a new Brent optimization method.
    // lower_bound / upper_bound: the inclusive interval containing the optimal point.
    BrentSearch(Objective objective, double lower_bound, double upper_bound)
        : Optimizer(
              [obj = std::move(objective)](std::vector<double>& x) { return obj(x[0]); }, 1),
          lower_bound_(lower_bound),
          upper_bound_(upper_bound),
          lower_bounds_{lower_bound},
          upper_bounds_{upper_bound} {
        if (upper_bound < lower_bound)
            throw ArgumentException("The upper bound cannot be less than the lower bound.");
        absolute_tolerance = 3.0 * (corehydro::numerics::kDoubleMachineEpsilon * 1E-3);
    }

    // The parameter that produced the best fitness seen across all evaluations (legacy accessor;
    // equivalent to `best_parameter_set().values[0]`).
    double best_parameter() const {
        return best_parameter_set_.values.empty() ? 0.0 : best_parameter_set_.values[0];
    }

    // The fitness at best_parameter(), in the internal sign convention (function_scale * objective;
    // legacy accessor equivalent to `best_parameter_set().fitness`).
    double best_fitness() const { return best_parameter_set_.fitness; }

    // The lower bound (inclusive) of the interval containing the optimal point.
    double lower_bound() const { return lower_bound_; }

    // The upper bound (inclusive) of the interval containing the optimal point.
    double upper_bound() const { return upper_bound_; }

    // Bracket the objective function minimum. Steps from the lower bound and expands geometrically
    // (multiplying the step by `k` after every unsuccessful trial) downhill until the function
    // turns back up, then replaces [lower_bound_, upper_bound_] with the bracketing interval.
    // Calls the raw objective directly (no function-scale flip, no best-tracking), matching C#.
    // Failed searches leave lower_bound()/upper_bound() unchanged and route through update_status().
    void bracket(double s = 1E-2, double k = 2.0) {
        if (!corehydro::numerics::is_finite(s) || s == 0.0)
            throw ArgumentException("The starting step size must be finite and nonzero.");
        if (!corehydro::numerics::is_finite(k) || k <= 1.0)
            throw ArgumentException("The expansion factor must be finite and greater than one.");

        double a = lower_bound_, b = a + s;
        if (!corehydro::numerics::is_finite(a) || !corehydro::numerics::is_finite(b)) {
            update_status(OptimizationStatus::Failure,
                          std::make_exception_ptr(std::runtime_error(
                              "The initial bracketing coordinates must be finite.")));
            return;
        }

        std::vector<double> point{a};
        double fa = objective_function_(point);
        point[0] = b;
        double fb = objective_function_(point);
        if (std::isnan(fa) || std::isnan(fb)) {
            update_status(OptimizationStatus::Failure,
                          std::make_exception_ptr(std::runtime_error(
                              "The objective function returned NaN while initializing the bracket.")));
            return;
        }

        if (fb > fa) {
            double temp = a;
            a = b;
            b = temp;
            fb = fa;
            s *= -1.0;
        }

        for (int iteration = 0; iteration < max_iterations; ++iteration) {
            double c = b + s;
            if (!corehydro::numerics::is_finite(c)) {
                update_status(OptimizationStatus::Failure,
                              std::make_exception_ptr(std::runtime_error(
                                  "The bracketing search exceeded the finite range of "
                                  "double-precision coordinates.")));
                return;
            }

            point[0] = c;
            double fc = objective_function_(point);
            if (std::isnan(fc)) {
                update_status(OptimizationStatus::Failure,
                              std::make_exception_ptr(std::runtime_error(
                                  "The objective function returned NaN while expanding the bracket.")));
                return;
            }

            if (fc >= fb) {
                lower_bound_ = std::min(a, c);
                upper_bound_ = std::max(a, c);
                lower_bounds_[0] = lower_bound_;
                upper_bounds_[0] = upper_bound_;
                return;
            }

            a = b;
            b = c;
            fb = fc;
            s *= k;
            if (!corehydro::numerics::is_finite(s)) {
                update_status(OptimizationStatus::Failure,
                              std::make_exception_ptr(std::runtime_error(
                                  "The geometric bracketing step exceeded the finite range of "
                                  "double precision.")));
                return;
            }
        }

        update_status(OptimizationStatus::MaximumIterationsReached);
    }

   protected:
    const std::vector<double>& parameter_lower_bounds() const override { return lower_bounds_; }
    const std::vector<double>& parameter_upper_bounds() const override { return upper_bounds_; }

    void optimize() override {
        bool cancel = false;
        double rel_tol = relative_tolerance;
        double abs_tol = absolute_tolerance;
        double golden_mean = 0.5 * (3.0 - std::sqrt(5.0));
        double a = lower_bound_, b = upper_bound_;
        // fulc, nfc and xf are the third best, second best and best points so far,
        // with values ffulc, fnfc and fx.
        double fulc = a + golden_mean * (b - a);
        double nfc = fulc, xf = fulc;
        double rat = 0.0, e = 0.0;
        double x = xf;
        // One trial buffer for the search: evaluate copies any point it keeps.
        std::vector<double> point{x};
        double fx = evaluate(point, cancel);
        if (cancel) return;
        double ffulc = fx, fnfc = fx;
        double xm = 0.5 * (a + b);
        double tol1 = rel_tol * std::fabs(xf) + abs_tol / 3.0;
        double tol2 = 2.0 * tol1;

        while (std::fabs(xf - xm) > (tol2 - 0.5 * (b - a))) {
            bool golden = true;
            // Check for a parabolic fit.
            if (std::fabs(e) > tol1) {
                golden = false;
                double r = (xf - nfc) * (fx - ffulc);
                double q = (xf - fulc) * (fx - fnfc);
                double p = (xf - fulc) * q - (xf - nfc) * r;
                q = 2.0 * (q - r);
                if (q > 0.0) p = -p;
                q = std::fabs(q);
                r = e;
                e = rat;

                // Check for acceptability of the parabola.
                if (std::fabs(p) < std::fabs(0.5 * q * r) && p > q * (a - xf) && p < q * (b - xf)) {
                    rat = (p + 0.0) / q;
                    x = xf + rat;
                    if ((x - a) < tol2 || (b - x) < tol2) {
                        // A step of tol1 toward the midpoint, upward when x is at the midpoint.
                        rat = corehydro::numerics::sign(tol1, xm - xf);
                    }
                } else {
                    golden = true;
                }
            }

            if (golden) {
                // Golden-section step into the larger of the two segments.
                e = xf >= xm ? a - xf : b - xf;
                rat = golden_mean * e;
            }

            // The step is at least tol1 long, and upward when rat is zero.
            x = xf + corehydro::numerics::sign(std::max(std::fabs(rat), tol1), rat);
            point[0] = x;
            double fu = evaluate(point, cancel);
            iterations_ += 1;
            if (cancel) return;

            if (fu <= fx) {
                if (x >= xf)
                    a = xf;
                else
                    b = xf;
                fulc = nfc;
                ffulc = fnfc;
                nfc = xf;
                fnfc = fx;
                xf = x;
                fx = fu;
            } else {
                if (x < xf)
                    a = x;
                else
                    b = x;
                if (fu <= fnfc || nfc == xf) {
                    fulc = nfc;
                    ffulc = fnfc;
                    nfc = x;
                    fnfc = fu;
                } else if (fu <= ffulc || fulc == xf || fulc == nfc) {
                    fulc = x;
                    ffulc = fu;
                }
            }

            xm = 0.5 * (a + b);
            tol1 = rel_tol * std::fabs(xf) + abs_tol / 3.0;
            tol2 = 2.0 * tol1;

            if (iterations_ >= max_iterations) {
                update_status(OptimizationStatus::MaximumIterationsReached);
                return;
            }
        }

        update_status(OptimizationStatus::Success);
    }

   private:
    double lower_bound_;
    double upper_bound_;
    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;
};

}  // namespace corehydro::numerics::math::optimization
