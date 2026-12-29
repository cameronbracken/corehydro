// ported from: Numerics/Mathematics/Root Finding/Bisection.cs @ f97fb00
//
// The bisection method for root finding (Press et al., "Numerical Recipes", 3rd ed., 2017).
// C# `Bisection.Solve` takes a `firstGuess` (validated within bounds, then reset to the
// bracket endpoint where f < 0 per Numerical Recipes rtbis) AND a bracket.
#pragma once
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace corehydro::numerics::math::rootfinding {

inline double bisection_solve(const std::function<double(double)>& f, double first_guess,
                              double lower_bound, double upper_bound, double tolerance = 1E-8,
                              int max_iterations = 1000, bool report_failure = true) {
    // Define variables
    double root = first_guess;
    bool solution_found = false;
    double xl = lower_bound;
    double xh = upper_bound;
    double fl = f(xl);
    double fmid = f(xh);
    double dx, xmid;

    // validate inputs
    if (upper_bound < lower_bound)
        throw std::out_of_range("The upper bound (b) cannot be less than the lower bound (a).");
    if (root < lower_bound || root > upper_bound)
        throw std::out_of_range("The first guess must be between the upper and lower bound.");
    // A NaN at one bound (a function undefined at the edge of its domain) is tolerated: the other
    // bound sets the orientation. NaN at both bounds cannot be bracketed.
    if (std::isnan(fl) && std::isnan(fmid))
        throw std::invalid_argument(
            "Bisection method failed because the function is NaN at both bounds.");
    if (fl * fmid >= 0.0)
        throw std::invalid_argument("Bisection method failed because the root is not bracketed.");

    // Orient the search so that f>0 lies at X+DX, starting from the bracket endpoint where f<0
    // (Numerical Recipes rtbis); the first guess does not affect the search.
    bool lower_is_negative = std::isnan(fl) ? fmid > 0.0 : fl < 0.0;
    if (lower_is_negative) {
        root = xl;
        dx = xh - xl;
    } else {
        root = xh;
        dx = xl - xh;
    }

    // Bisection loop
    for (int i = 1; i <= max_iterations; ++i) {
        dx *= 0.5;
        xmid = root + dx;
        fmid = f(xmid);
        if (std::isnan(fmid)) {
            if (report_failure)
                throw std::invalid_argument(
                    "Bisection method failed because the function returned NaN.");
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (fmid <= 0.0) root = xmid;
        // check if the solution meets required tolerance
        if (std::fabs(dx) <= tolerance || fmid == 0.0) {
            // a solution has been achieved, so exit loop
            solution_found = true;
            break;
        }
    }

    // return results of solver
    if (!solution_found && report_failure)
        throw std::invalid_argument("Bisection method failed to find root.");
    return root;
}

}  // namespace corehydro::numerics::math::rootfinding
