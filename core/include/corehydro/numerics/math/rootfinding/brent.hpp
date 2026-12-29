// ported from: Numerics/Mathematics/Root Finding/Brent.cs @ f97fb00
//
// Brent's method for root finding -- literal port of SciPy's brentq.c (Brent 1973;
// Virtanen et al. 2020), matching Numerics.Mathematics.RootFinding.Brent at f97fb00.
#pragma once
#include <cmath>
#include <functional>
#include <stdexcept>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::rootfinding {

// Fortran-style sign transfer: |a| if b >= 0 else -|a|  (mirrors Tools.Sign).
inline double sign(double a, double b) {
    return b >= 0 ? (a >= 0 ? a : -a) : (a >= 0 ? -a : a);
}

// The ported defaults, named rather than left as bare literals in the signature. A caller that
// must pass `tolerance` positionally in order to reach `max_iterations` would otherwise have to
// write `1E-8` itself -- a second copy of a value that belongs here, in the ported routine, so
// that a change to the C# default lands in exactly one place. support/callback/math.hpp's
// root_find arm is that caller, and the promise not to restate these is a documented one on both
// packages' `root_find()` help pages.
inline constexpr double kDefaultTolerance = 1E-8;
inline constexpr int kDefaultMaxIterations = 1000;

// Smallest relative tolerance accepted by solve (4 * 2^-52, SciPy brentq default rtol).
inline constexpr double kMinimumRelativeTolerance = 8.8817841970012523E-16;

inline double solve(const std::function<double(double)>& f, double lower_bound,
                    double upper_bound, double absolute_tolerance, double relative_tolerance,
                    int max_iterations = kDefaultMaxIterations, bool report_failure = true) {
    // validate inputs
    if (upper_bound < lower_bound) {
        throw std::out_of_range("The upper bound (b) cannot be less than the lower bound (a).");
    }
    if (!(absolute_tolerance >= 0.0)) {
        throw std::out_of_range("The absolute tolerance must be non-negative.");
    }
    if (!(relative_tolerance >= kMinimumRelativeTolerance)) {
        throw std::out_of_range(
            "The relative tolerance must be at least 4 times the machine epsilon "
            "(8.881784197001252E-16).");
    }

    double xpre = lower_bound, xcur = upper_bound;
    double xblk = 0.0, fpre, fcur, fblk = 0.0, spre = 0.0, scur = 0.0, sbis;
    // The tolerance is 2 * delta.
    double delta;
    double stry, dpre, dblk;

    fpre = f(xpre);
    fcur = f(xcur);
    if (fpre == 0.0) return xpre;
    if (fcur == 0.0) return xcur;
    // brentq.c rejects equal sign bits; this test agrees with it for every non-NaN pair and
    // lets a NaN at a bound through.
    if ((fpre > 0.0 && fcur > 0.0) || (fpre < 0.0 && fcur < 0.0)) {
        throw std::invalid_argument("Brent's method failed because the root is not bracketed.");
    }

    for (int i = 0; i < max_iterations; ++i) {
        if (fpre != 0.0 && fcur != 0.0 && std::signbit(fpre) != std::signbit(fcur)) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (std::fabs(fblk) < std::fabs(fcur)) {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;

            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }

        delta = (absolute_tolerance + relative_tolerance * std::fabs(xcur)) / 2.0;
        sbis = (xblk - xcur) / 2.0;
        if (fcur == 0.0 || std::fabs(sbis) < delta) {
            return xcur;
        }

        if (std::fabs(spre) > delta && std::fabs(fcur) < std::fabs(fpre)) {
            if (xpre == xblk) {
                // Interpolate.
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                // Extrapolate.
                dpre = (fpre - fcur) / (xpre - xcur);
                dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            double bisection_bound = 3.0 * std::fabs(sbis) - delta;
            if (2.0 * std::fabs(stry) <
                (std::fabs(spre) < bisection_bound ? std::fabs(spre) : bisection_bound)) {
                // Good short step.
                spre = scur;
                scur = stry;
            } else {
                // Bisect.
                spre = sbis;
                scur = sbis;
            }
        } else {
            // Bisect.
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if (std::fabs(scur) > delta)
            xcur += scur;
        else
            xcur += (sbis > 0.0 ? delta : -delta);

        fcur = f(xcur);
    }

    if (report_failure) {
        throw std::invalid_argument("Brent's method failed to find root.");
    }
    return xcur;
}

inline double solve(const std::function<double(double)>& f, double lower_bound,
                    double upper_bound, double tolerance = kDefaultTolerance,
                    int max_iterations = kDefaultMaxIterations, bool report_failure = true) {
    return solve(f, lower_bound, upper_bound, tolerance, kMinimumRelativeTolerance, max_iterations,
                 report_failure);
}

// Bracket the root by expanding outward (mirrors Brent.Bracket @ f97fb00).
inline bool bracket(const std::function<double(double)>& f, double& lower_bound,
                    double& upper_bound, double& f1, double& f2, int max_iterations = 10) {
    constexpr double kFactor = 1.6;
    if (lower_bound == upper_bound) throw std::invalid_argument("Bad initial range in bracket.");
    f1 = f(lower_bound);
    f2 = f(upper_bound);

    for (int j = 0; j < max_iterations; ++j) {
        if (f1 * f2 < 0.0) return true;
        if (std::fabs(f1) < std::fabs(f2)) {
            lower_bound += kFactor * (lower_bound - upper_bound);
            f1 = f(lower_bound);
        } else {
            upper_bound += kFactor * (upper_bound - lower_bound);
            f2 = f(upper_bound);
        }
    }
    // Test the endpoint produced by the final step as well.
    return f1 * f2 < 0.0;
}

}  // namespace corehydro::numerics::math::rootfinding
