// ported from: Numerics/Mathematics/Differentiation/NumericalDerivative.cs @ f97fb00
//
// Ports the scalar finite-difference helpers (CalculateStepSize, ForwardDifference,
// BackwardDifference, CentralDifference, Derivative, RiddersMethod with its 0.1*(1+|x|)
// default initial step and 30-halving non-finite fallback) plus the bound-aware adaptive-step
// Gradient and Hessian overloads (with IsStopRequest propagation on cancellation and
// Optimizer evaluation/iteration budget stops). NOT ported: both Jacobian overloads and
// SecondDerivative*.
//
// `lowerBounds`/`upperBounds` are nullable `double[]` in C#, defaulting to null
// (unbounded). This port represents "unbounded" as an empty vector (`{}`) rather than a
// pointer/optional, since AvailableLeft/AvailableRight/ClampInPlace only ever check
// null-ness, never index through a partially-null array -- an empty vector is a direct,
// unambiguous stand-in.
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::differentiation {

using ScalarFunction = std::function<double(const std::vector<double>&)>;

// Exception indicating a caller-requested cancellation (mirroring C#'s
// System.OperationCanceledException). Propagated out of gradient()/hessian() rather than
// triggering step-size backtracking.
class OperationCanceledException : public std::runtime_error {
   public:
    explicit OperationCanceledException(const std::string& message = "The operation was canceled.")
        : std::runtime_error(message) {}
};

namespace detail {

// Determines whether a caught std::exception is a request to stop rather than a failed
// evaluation: OperationCanceledException or an Optimizer evaluation/iteration budget stop.
// Optimizer's ArgumentException lives in optimizer.hpp (which includes this header), so budget
// stops are recognized without a circular include via their exact Optimizer.UpdateStatus messages.
inline bool is_stop_request(const std::exception& ex) {
    if (dynamic_cast<const OperationCanceledException*>(&ex) != nullptr) return true;
    const std::string_view msg(ex.what());
    return msg == "The maximum number of function evaluations has been reached." ||
           msg == "The maximum number of iterations has been reached.";
}

inline constexpr int kRiddersFallbackHalvings = 30;

inline double ridders_tableau(const std::function<double(double)>& f, double point, double hh,
                              double& err, bool& finite) {
    constexpr int kNtab = 10;
    constexpr double kCon = 1.4;
    const double con2 = kCon * kCon;
    const double big = std::numeric_limits<double>::max();
    constexpr double kSafe = 2.0;

    double ans = 0.0;
    double a[kNtab][kNtab] = {};

    a[0][0] = (f(point + hh) - f(point - hh)) / (2.0 * hh);
    finite = corehydro::numerics::is_finite(a[0][0]);
    err = big;

    for (int i = 1; i < kNtab; ++i) {
        hh /= kCon;
        a[0][i] = (f(point + hh) - f(point - hh)) / (2.0 * hh);
        finite = finite && corehydro::numerics::is_finite(a[0][i]);

        double fac = con2;
        for (int j = 1; j <= i; ++j) {
            a[j][i] = (a[j - 1][i] * fac - a[j - 1][i - 1]) / (fac - 1.0);
            fac *= con2;

            double errt = std::max(std::fabs(a[j][i] - a[j - 1][i]),
                                   std::fabs(a[j][i] - a[j - 1][i - 1]));
            if (errt <= err) {
                err = errt;
                ans = a[j][i];
            }
        }

        if (std::fabs(a[i][i] - a[i - 1][i - 1]) >= kSafe * err) break;
    }

    return ans;
}

// Clamps every element of v to [lower_bounds[k], upper_bounds[k]] in place. Either bound
// vector may be empty (unbounded on that side), mirroring the C# nullable `double[]` args.
inline void clamp_in_place(std::vector<double>& v, const std::vector<double>& lower_bounds,
                            const std::vector<double>& upper_bounds) {
    if (lower_bounds.empty() && upper_bounds.empty()) return;
    for (std::size_t k = 0; k < v.size(); ++k) {
        if (!lower_bounds.empty() && v[k] < lower_bounds[k]) v[k] = lower_bounds[k];
        if (!upper_bounds.empty() && v[k] > upper_bounds[k]) v[k] = upper_bounds[k];
    }
}

// Distance from theta[j] to its lower bound, or +infinity if unbounded.
inline double available_left(const std::vector<double>& theta, int j, const std::vector<double>& lower_bounds) {
    return lower_bounds.empty() ? std::numeric_limits<double>::infinity()
                                 : theta[static_cast<std::size_t>(j)] - lower_bounds[static_cast<std::size_t>(j)];
}

// Distance from theta[j] to its upper bound, or +infinity if unbounded.
inline double available_right(const std::vector<double>& theta, int j, const std::vector<double>& upper_bounds) {
    return upper_bounds.empty() ? std::numeric_limits<double>::infinity()
                                 : upper_bounds[static_cast<std::size_t>(j)] - theta[static_cast<std::size_t>(j)];
}

}  // namespace detail

// Calculates the optimal finite-difference step size h = eps^(1/(1+order)) * (1 + |x|)
// (C# NumericalDerivative.CalculateStepSize, line 1161). For first derivatives
// h ~ eps^(1/2); the (1 + |x|) term scales the step to the magnitude of the input.
inline double calculate_step_size(double x, int order = 1) {
    // Machine epsilon for double precision: approximately 2.22e-16
    // For first derivatives: eps^(1/2) ~ 1.5e-8
    // For second derivatives: eps^(1/3) ~ 6.1e-6
    return std::pow(corehydro::numerics::kDoubleMachineEpsilon, 1.0 / (1.0 + order)) *
           (1.0 + std::fabs(x));
}

// Forward-difference first derivative f'(x) ~ [f(x+h) - f(x)] / h.
inline double forward_difference(const std::function<double(double)>& f, double point,
                                 double step_size = -1) {
    double h = step_size <= 0 ? calculate_step_size(point) : step_size;
    return (f(point + h) - f(point)) / h;
}

// Backward-difference first derivative f'(x) ~ [f(x) - f(x-h)] / h.
inline double backward_difference(const std::function<double(double)>& f, double point,
                                  double step_size = -1) {
    double h = step_size <= 0 ? calculate_step_size(point) : step_size;
    return (f(point) - f(point - h)) / h;
}

// Central-difference first derivative f'(x) ~ [f(x+h) - f(x-h)] / (2h) (C#
// NumericalDerivative.CentralDifference). Second-order accurate, O(h^2).
// stepSize <= 0 selects the adaptive step from calculate_step_size.
inline double central_difference(const std::function<double(double)>& f, double point,
                                  double step_size = -1) {
    double h = step_size <= 0 ? calculate_step_size(point) : step_size;
    return (f(point + h) - f(point - h)) / (2.0 * h);
}

// First derivative of a function -- alias for central_difference (C#
// NumericalDerivative.Derivative).
inline double derivative(const std::function<double(double)>& f, double point,
                          double step_size = -1) {
    return central_difference(f, point, step_size);
}

// Computes the derivative of a function using Ridders' method of polynomial extrapolation
// (C# NumericalDerivative.RiddersMethod @ f97fb00). When step_size <= 0, uses the large
// initial step 0.1 * (1 + |point|) and halves up to 30 times if any tableau central difference
// is non-finite.
inline double ridders_method(const std::function<double(double)>& f, double point, double& err,
                             double step_size = -1) {
    if (!(step_size <= 0.0)) {
        bool finite = false;
        return detail::ridders_tableau(f, point, step_size, err, finite);
    }

    double hh = 0.1 * (1.0 + std::fabs(point));
    bool finite = false;
    double ans = detail::ridders_tableau(f, point, hh, err, finite);
    for (int k = 0; !finite && k < detail::kRiddersFallbackHalvings; ++k) {
        hh *= 0.5;
        double retry_err = 0.0;
        double retry = detail::ridders_tableau(f, point, hh, retry_err, finite);
        if (finite) {
            err = retry_err;
            return retry;
        }
    }
    return ans;
}

// Computes the gradient of a scalar function f: R^p -> R at theta, with adaptive
// bound-aware steps: central differences when there's room on both sides of theta[j],
// falling back to a one-sided (forward/backward) difference near a bound, halving the step
// and retrying (up to maxBacktrack times) on a non-finite evaluation or a bound-clamped
// step too small to resolve. A component that never succeeds is set to 0. Throws if
// f(theta) itself is not finite.
inline std::vector<double> gradient(const ScalarFunction& f, const std::vector<double>& theta,
                                     const std::vector<double>& lower_bounds = {},
                                     const std::vector<double>& upper_bounds = {}, double rel_step = 1e-5,
                                     double abs_step = 1e-7, int max_backtrack = 5) {
    int p = static_cast<int>(theta.size());
    std::vector<double> grad(static_cast<std::size_t>(p), 0.0);
    std::vector<double> theta0 = theta;
    double f0 = f(theta0);
    if (!corehydro::numerics::is_finite(f0)) throw std::domain_error("f(theta) is not finite.");

    for (int j = 0; j < p; ++j) {
        bool success = false;
        double scale = std::fabs(theta0[static_cast<std::size_t>(j)]) + 1.0;
        double hj = std::max(abs_step, rel_step * scale);

        for (int backtrack = 0; backtrack <= max_backtrack && !success; ++backtrack) {
            double room_left = detail::available_left(theta0, j, lower_bounds);
            double room_right = detail::available_right(theta0, j, upper_bounds);

            bool can_central = room_left >= hj && room_right >= hj;
            bool use_forward = !can_central && room_right >= hj;
            bool use_backward = !can_central && !use_forward && room_left >= hj;

            try {
                if (can_central) {
                    std::vector<double> theta_plus = theta0, theta_minus = theta0;
                    theta_plus[static_cast<std::size_t>(j)] += hj;
                    theta_minus[static_cast<std::size_t>(j)] -= hj;
                    detail::clamp_in_place(theta_plus, lower_bounds, upper_bounds);
                    detail::clamp_in_place(theta_minus, lower_bounds, upper_bounds);

                    double actual_step =
                        theta_plus[static_cast<std::size_t>(j)] - theta_minus[static_cast<std::size_t>(j)];
                    if (std::fabs(actual_step) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    double f_plus = f(theta_plus);
                    double f_minus = f(theta_minus);
                    if (!corehydro::numerics::is_finite(f_plus) || !corehydro::numerics::is_finite(f_minus)) {
                        hj *= 0.5;
                        continue;
                    }

                    grad[static_cast<std::size_t>(j)] = (f_plus - f_minus) / actual_step;
                    success = true;
                } else if (use_forward) {
                    std::vector<double> theta_plus = theta0;
                    theta_plus[static_cast<std::size_t>(j)] += hj;
                    detail::clamp_in_place(theta_plus, lower_bounds, upper_bounds);

                    double actual_step = theta_plus[static_cast<std::size_t>(j)] - theta0[static_cast<std::size_t>(j)];
                    if (std::fabs(actual_step) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    double f_plus = f(theta_plus);
                    if (!corehydro::numerics::is_finite(f_plus)) {
                        hj *= 0.5;
                        continue;
                    }

                    grad[static_cast<std::size_t>(j)] = (f_plus - f0) / actual_step;
                    success = true;
                } else if (use_backward) {
                    std::vector<double> theta_minus = theta0;
                    theta_minus[static_cast<std::size_t>(j)] -= hj;
                    detail::clamp_in_place(theta_minus, lower_bounds, upper_bounds);

                    double actual_step = theta0[static_cast<std::size_t>(j)] - theta_minus[static_cast<std::size_t>(j)];
                    if (std::fabs(actual_step) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    double f_minus = f(theta_minus);
                    if (!corehydro::numerics::is_finite(f_minus)) {
                        hj *= 0.5;
                        continue;
                    }

                    grad[static_cast<std::size_t>(j)] = (f0 - f_minus) / actual_step;
                    success = true;
                } else {
                    hj *= 0.5;
                }
            } catch (const std::exception& ex) {
                if (detail::is_stop_request(ex)) throw;
                hj *= 0.5;
            } catch (...) {
                throw;
            }
        }
        if (!success) grad[static_cast<std::size_t>(j)] = 0.0;
    }
    return grad;
}

// Computes the p x p symmetric Hessian matrix of a scalar function f: R^p -> R at theta,
// with the same adaptive bound-aware stepping strategy as gradient(). Diagonal elements use
// three-point formulas (central/forward/backward); off-diagonal (mixed partial) elements
// use a central four-point stencil when both parameters have room on both sides, otherwise
// a one-sided (forward-forward or backward-backward) three-point stencil. A component that
// never succeeds is set to 0. Final pass averages H[i,j]/H[j,i] to enforce exact symmetry.
// Throws if f(theta) itself is not finite.
inline std::vector<std::vector<double>> hessian(const ScalarFunction& f, const std::vector<double>& theta,
                                                  const std::vector<double>& lower_bounds = {},
                                                  const std::vector<double>& upper_bounds = {},
                                                  double rel_step = 1e-4, double abs_step = 1e-6,
                                                  int max_backtrack = 6) {
    int p = static_cast<int>(theta.size());
    std::vector<std::vector<double>> h(static_cast<std::size_t>(p), std::vector<double>(static_cast<std::size_t>(p), 0.0));
    std::vector<double> x0 = theta;
    double f0 = f(x0);
    if (!corehydro::numerics::is_finite(f0)) throw std::domain_error("f(theta) is not finite.");

    // Diagonal elements: d2f/dtheta_j^2.
    for (int j = 0; j < p; ++j) {
        bool success = false;
        double scale = std::fabs(x0[static_cast<std::size_t>(j)]) + 1.0;
        double hj = std::max(abs_step, rel_step * scale);

        for (int backtrack = 0; backtrack <= max_backtrack && !success; ++backtrack) {
            double room_left = detail::available_left(x0, j, lower_bounds);
            double room_right = detail::available_right(x0, j, upper_bounds);

            bool can_central = room_left >= hj && room_right >= hj;
            bool can_forward = room_right >= 2.0 * hj;
            bool can_backward = room_left >= 2.0 * hj;

            try {
                if (can_central) {
                    std::vector<double> x_plus = x0, x_minus = x0;
                    x_plus[static_cast<std::size_t>(j)] += hj;
                    x_minus[static_cast<std::size_t>(j)] -= hj;
                    detail::clamp_in_place(x_plus, lower_bounds, upper_bounds);
                    detail::clamp_in_place(x_minus, lower_bounds, upper_bounds);

                    double f_plus = f(x_plus);
                    double f_minus = f(x_minus);
                    if (!corehydro::numerics::is_finite(f_plus) || !corehydro::numerics::is_finite(f_minus)) {
                        hj *= 0.5;
                        continue;
                    }

                    double actual_step = x_plus[static_cast<std::size_t>(j)] - x_minus[static_cast<std::size_t>(j)];
                    if (std::fabs(actual_step) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    double h_eff = 0.5 * actual_step;
                    h[static_cast<std::size_t>(j)][static_cast<std::size_t>(j)] =
                        (f_plus - 2.0 * f0 + f_minus) / (h_eff * h_eff);
                    success = true;
                } else if (can_forward) {
                    std::vector<double> x1 = x0, x2 = x0;
                    x1[static_cast<std::size_t>(j)] += hj;
                    x2[static_cast<std::size_t>(j)] += 2.0 * hj;
                    detail::clamp_in_place(x1, lower_bounds, upper_bounds);
                    detail::clamp_in_place(x2, lower_bounds, upper_bounds);

                    double f1 = f(x1);
                    double f2 = f(x2);
                    if (!corehydro::numerics::is_finite(f1) || !corehydro::numerics::is_finite(f2)) {
                        hj *= 0.5;
                        continue;
                    }

                    double h_eff = x1[static_cast<std::size_t>(j)] - x0[static_cast<std::size_t>(j)];
                    if (std::fabs(h_eff) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    h[static_cast<std::size_t>(j)][static_cast<std::size_t>(j)] = (f0 - 2.0 * f1 + f2) / (h_eff * h_eff);
                    success = true;
                } else if (can_backward) {
                    std::vector<double> x1 = x0, x2 = x0;
                    x1[static_cast<std::size_t>(j)] -= hj;
                    x2[static_cast<std::size_t>(j)] -= 2.0 * hj;
                    detail::clamp_in_place(x1, lower_bounds, upper_bounds);
                    detail::clamp_in_place(x2, lower_bounds, upper_bounds);

                    double f1 = f(x1);
                    double f2 = f(x2);
                    if (!corehydro::numerics::is_finite(f1) || !corehydro::numerics::is_finite(f2)) {
                        hj *= 0.5;
                        continue;
                    }

                    double h_eff = x0[static_cast<std::size_t>(j)] - x1[static_cast<std::size_t>(j)];
                    if (std::fabs(h_eff) < 1e-16 * scale) {
                        hj *= 0.5;
                        continue;
                    }

                    h[static_cast<std::size_t>(j)][static_cast<std::size_t>(j)] = (f2 - 2.0 * f1 + f0) / (h_eff * h_eff);
                    success = true;
                } else {
                    hj *= 0.5;
                }
            } catch (const std::exception& ex) {
                if (detail::is_stop_request(ex)) throw;
                hj *= 0.5;
            } catch (...) {
                throw;
            }
        }
        if (!success) h[static_cast<std::size_t>(j)][static_cast<std::size_t>(j)] = 0.0;
    }

    // Off-diagonal elements: mixed partials d2f/(dtheta_i dtheta_j), i < j.
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j) {
            bool success = false;
            double scale_i = std::fabs(x0[static_cast<std::size_t>(i)]) + 1.0;
            double scale_j = std::fabs(x0[static_cast<std::size_t>(j)]) + 1.0;
            double hi = std::max(abs_step, rel_step * scale_i);
            double hj = std::max(abs_step, rel_step * scale_j);

            for (int backtrack = 0; backtrack <= max_backtrack && !success; ++backtrack) {
                double left_i = detail::available_left(x0, i, lower_bounds);
                double right_i = detail::available_right(x0, i, upper_bounds);
                double left_j = detail::available_left(x0, j, lower_bounds);
                double right_j = detail::available_right(x0, j, upper_bounds);

                bool central_i = left_i >= hi && right_i >= hi;
                bool central_j = left_j >= hj && right_j >= hj;

                try {
                    if (central_i && central_j) {
                        // Central 4-point stencil.
                        std::vector<double> x_pp = x0, x_pm = x0, x_mp = x0, x_mm = x0;
                        x_pp[static_cast<std::size_t>(i)] += hi;
                        x_pp[static_cast<std::size_t>(j)] += hj;
                        x_pm[static_cast<std::size_t>(i)] += hi;
                        x_pm[static_cast<std::size_t>(j)] -= hj;
                        x_mp[static_cast<std::size_t>(i)] -= hi;
                        x_mp[static_cast<std::size_t>(j)] += hj;
                        x_mm[static_cast<std::size_t>(i)] -= hi;
                        x_mm[static_cast<std::size_t>(j)] -= hj;

                        detail::clamp_in_place(x_pp, lower_bounds, upper_bounds);
                        detail::clamp_in_place(x_pm, lower_bounds, upper_bounds);
                        detail::clamp_in_place(x_mp, lower_bounds, upper_bounds);
                        detail::clamp_in_place(x_mm, lower_bounds, upper_bounds);

                        double f_pp = f(x_pp);
                        double f_pm = f(x_pm);
                        double f_mp = f(x_mp);
                        double f_mm = f(x_mm);
                        if (!corehydro::numerics::is_finite(f_pp) || !corehydro::numerics::is_finite(f_pm) ||
                            !corehydro::numerics::is_finite(f_mp) || !corehydro::numerics::is_finite(f_mm)) {
                            hi *= 0.5;
                            hj *= 0.5;
                            continue;
                        }

                        double actual_step_i = x_pp[static_cast<std::size_t>(i)] - x_mm[static_cast<std::size_t>(i)];
                        double actual_step_j = x_pp[static_cast<std::size_t>(j)] - x_mm[static_cast<std::size_t>(j)];
                        if (std::fabs(actual_step_i) < 1e-16 * scale_i || std::fabs(actual_step_j) < 1e-16 * scale_j) {
                            hi *= 0.5;
                            hj *= 0.5;
                            continue;
                        }

                        double mixed = (f_pp - f_pm - f_mp + f_mm) / (actual_step_i * actual_step_j);
                        h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = mixed;
                        h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = mixed;
                        success = true;
                    } else {
                        bool forward_forward = right_i >= hi && right_j >= hj;
                        bool backward_backward = left_i >= hi && left_j >= hj;

                        if (forward_forward) {
                            std::vector<double> x_i = x0, x_j = x0, x_ij = x0;
                            x_i[static_cast<std::size_t>(i)] += hi;
                            x_j[static_cast<std::size_t>(j)] += hj;
                            x_ij[static_cast<std::size_t>(i)] += hi;
                            x_ij[static_cast<std::size_t>(j)] += hj;

                            detail::clamp_in_place(x_i, lower_bounds, upper_bounds);
                            detail::clamp_in_place(x_j, lower_bounds, upper_bounds);
                            detail::clamp_in_place(x_ij, lower_bounds, upper_bounds);

                            double f_i = f(x_i);
                            double f_j = f(x_j);
                            double f_ij = f(x_ij);
                            if (!corehydro::numerics::is_finite(f_i) || !corehydro::numerics::is_finite(f_j) ||
                                !corehydro::numerics::is_finite(f_ij)) {
                                hi *= 0.5;
                                hj *= 0.5;
                                continue;
                            }

                            double actual_step_i = x_i[static_cast<std::size_t>(i)] - x0[static_cast<std::size_t>(i)];
                            double actual_step_j = x_j[static_cast<std::size_t>(j)] - x0[static_cast<std::size_t>(j)];
                            if (std::fabs(actual_step_i) < 1e-16 * scale_i ||
                                std::fabs(actual_step_j) < 1e-16 * scale_j) {
                                hi *= 0.5;
                                hj *= 0.5;
                                continue;
                            }

                            double mixed = (f_ij - f_i - f_j + f0) / (actual_step_i * actual_step_j);
                            h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = mixed;
                            h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = mixed;
                            success = true;
                        } else if (backward_backward) {
                            std::vector<double> x_i = x0, x_j = x0, x_ij = x0;
                            x_i[static_cast<std::size_t>(i)] -= hi;
                            x_j[static_cast<std::size_t>(j)] -= hj;
                            x_ij[static_cast<std::size_t>(i)] -= hi;
                            x_ij[static_cast<std::size_t>(j)] -= hj;

                            detail::clamp_in_place(x_i, lower_bounds, upper_bounds);
                            detail::clamp_in_place(x_j, lower_bounds, upper_bounds);
                            detail::clamp_in_place(x_ij, lower_bounds, upper_bounds);

                            double f_i = f(x_i);
                            double f_j = f(x_j);
                            double f_ij = f(x_ij);
                            if (!corehydro::numerics::is_finite(f_i) || !corehydro::numerics::is_finite(f_j) ||
                                !corehydro::numerics::is_finite(f_ij)) {
                                hi *= 0.5;
                                hj *= 0.5;
                                continue;
                            }

                            double actual_step_i = x0[static_cast<std::size_t>(i)] - x_i[static_cast<std::size_t>(i)];
                            double actual_step_j = x0[static_cast<std::size_t>(j)] - x_j[static_cast<std::size_t>(j)];
                            if (std::fabs(actual_step_i) < 1e-16 * scale_i ||
                                std::fabs(actual_step_j) < 1e-16 * scale_j) {
                                hi *= 0.5;
                                hj *= 0.5;
                                continue;
                            }

                            double mixed = (f_ij - f_i - f_j + f0) / (actual_step_i * actual_step_j);
                            h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = mixed;
                            h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = mixed;
                            success = true;
                        } else {
                            hi *= 0.5;
                            hj *= 0.5;
                        }
                    }
                } catch (const std::exception& ex) {
                    if (detail::is_stop_request(ex)) throw;
                    hi *= 0.5;
                    hj *= 0.5;
                } catch (...) {
                    throw;
                }
            }

            if (!success) {
                h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 0.0;
                h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = 0.0;
            }
        }
    }

    // Final symmetry enforcement: average the upper/lower triangular parts to reduce
    // finite-difference noise.
    for (int i = 0; i < p; ++i) {
        for (int j = i + 1; j < p; ++j) {
            double average = 0.5 * (h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +
                                     h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]);
            h[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = average;
            h[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = average;
        }
    }

    return h;
}

}  // namespace corehydro::numerics::math::differentiation
