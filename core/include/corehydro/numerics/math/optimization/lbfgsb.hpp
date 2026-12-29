// ported from: Numerics/Mathematics/Optimization/Local/LBFGSB.cs @ f97fb00
//
// Limited-memory BFGS algorithm for bound-constrained optimization (L-BFGS-B): minimizes a smooth
// function subject to simple box bounds l <= x <= u (where each bound may be infinite) using the
// compact limited-memory representation, generalized Cauchy point, L-BFGS-B 3.0 projected subspace
// minimization, and More-Thuente strong-Wolfe line search.
//
// Third-party notice:
// Upstream Numerics/Mathematics/Optimization/Local/LBFGSB.cs is a C# translation of SciPy's C
// translation (scipy/optimize/__lbfgsb.c, SciPy 1.17.1) of the L-BFGS-B 3.0 Fortran subroutines
// by Ciyou Zhu, Richard Byrd, Peihuang Lu, Jorge Nocedal, and Jose Luis Morales (New BSD License).
//
// Copyright (C) 2024 SciPy developers
//
// Redistribution and use in source and binary forms, with or without modification, are permitted
// provided that the following conditions are met:
//   a. Redistributions of source code must retain the above copyright notice, this list of
//      conditions and the following disclaimer.
//   b. Redistributions in binary form must reproduce the above copyright notice, this list of
//      conditions and the following disclaimer in the documentation and/or other materials
//      provided with the distribution.
//   c. Names of the SciPy Developers may not be used to endorse or promote products derived from
//      this software without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
// IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
// FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
//
// References:
// - R. H. Byrd, P. Lu, J. Nocedal, and C. Zhu (1995), SIAM J. Sci. Comput. 16(5), 1190-1208.
// - C. Zhu, R. H. Byrd, P. Lu, and J. Nocedal (1997), ACM TOMS 23(4), 550-560.
// - J. L. Morales and J. Nocedal (2011), ACM TOMS 38(1), article 7.
// - J. J. More and D. J. Thuente (1994), ACM TOMS 20(3), 286-307.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/differentiation/numerical_derivative.hpp"
#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

class LBFGSB : public Optimizer {
   public:
    // Optional analytic gradient callback. Empty (the default) means finite differences.
    using GradientFunction = std::function<std::vector<double>(const std::vector<double>&)>;

    // Construct a new L-BFGS-B optimization method.
    // initial_values outside [lower_bounds, upper_bounds] are projected onto the box at start.
    // Use -inf / +inf for unbounded coordinates.
    LBFGSB(Objective objective_function, int number_of_parameters,
           std::vector<double> initial_values, std::vector<double> lower_bounds,
           std::vector<double> upper_bounds, GradientFunction gradient_function = nullptr)
        : Optimizer(std::move(objective_function), number_of_parameters) {
        if (static_cast<int>(initial_values.size()) != number_of_parameters ||
            static_cast<int>(lower_bounds.size()) != number_of_parameters ||
            static_cast<int>(upper_bounds.size()) != number_of_parameters) {
            throw ArgumentException(
                "The initial values and lower and upper bounds must be the same length as the "
                "number of parameters.");
        }
        for (int j = 0; j < number_of_parameters; ++j) {
            std::size_t uj = static_cast<std::size_t>(j);
            if (std::isnan(lower_bounds[uj]) || std::isnan(upper_bounds[uj]))
                throw ArgumentException("The bounds cannot be NaN.");
            if (upper_bounds[uj] < lower_bounds[uj])
                throw ArgumentException("The upper bound cannot be less than the lower bound.");
            if (!is_finite(initial_values[uj]))
                throw ArgumentException("The initial values must be finite.");
        }
        initial_values_ = std::move(initial_values);
        lower_bounds_ = std::move(lower_bounds);
        upper_bounds_ = std::move(upper_bounds);
        gradient = std::move(gradient_function);
    }

    // An array of initial values to evaluate.
    const std::vector<double>& initial_values() const { return initial_values_; }

    // An array of lower bounds (inclusive). Negative infinity means no lower bound.
    const std::vector<double>& lower_bounds() const { return lower_bounds_; }

    // An array of upper bounds (inclusive). Positive infinity means no upper bound.
    const std::vector<double>& upper_bounds() const { return upper_bounds_; }

    // The function for evaluating the gradient of the objective function.
    GradientFunction gradient;

    // The number of correction pairs kept in the limited-memory matrix. Default = 10.
    int memory_size = 10;

    // The maximum number of function evaluations in one line search. Default = 20.
    int max_line_search_steps = 20;

   protected:
    const std::vector<double>& parameter_lower_bounds() const override { return lower_bounds_; }
    const std::vector<double>& parameter_upper_bounds() const override { return upper_bounds_; }

    void validate() override {
        Optimizer::validate();
        if (memory_size < 1)
            throw ArgumentException("The memory size must be at least one.");
        if (max_line_search_steps < 1)
            throw ArgumentException("The maximum number of line search steps must be at least one.");
    }

    void optimize() override {
        const int n = number_of_parameters_;
        const int m = memory_size;
        const double pgtol = absolute_tolerance;
        const double tol = relative_tolerance;
        const auto& l = lower_bounds_;
        const auto& u = upper_bounds_;

        std::vector<int> nbd(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            bool has_lower = !(std::isinf(l[ui]) && l[ui] < 0.0);
            bool has_upper = !(std::isinf(u[ui]) && u[ui] > 0.0);
            nbd[ui] = (has_lower && has_upper) ? 2 : (has_lower ? 1 : (has_upper ? 3 : 0));
        }

        std::vector<double> ws(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0);
        std::vector<double> wy(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0);
        std::vector<double> sy(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
        std::vector<double> ss(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
        std::vector<double> wt(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
        std::vector<double> wn(4U * static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
        std::vector<double> snd(4U * static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
        std::vector<double> z(static_cast<std::size_t>(n), 0.0);
        std::vector<double> r(static_cast<std::size_t>(n), 0.0);
        std::vector<double> d(static_cast<std::size_t>(n), 0.0);
        std::vector<double> t(static_cast<std::size_t>(n), 0.0);
        std::vector<double> xp(static_cast<std::size_t>(n), 0.0);
        std::vector<double> wa(8U * static_cast<std::size_t>(m), 0.0);
        std::vector<int> index(static_cast<std::size_t>(n), 0);
        std::vector<int> iwhere(static_cast<std::size_t>(n), 0);
        std::vector<int> indx2(static_cast<std::size_t>(n), 0);

        std::vector<double> x = initial_values_;
        bool cnstnd = false, boxed = true;
        active(n, l, u, nbd, x, iwhere, cnstnd, boxed);

        int col = 0, head = 0, iupdat = 0, itail = 0, iter = 0, nfree = n, nenter = 0, ileave = 0;
        bool updatd = false;
        double theta = 1.0;

        bool cancel = false;
        double f = evaluate_objective(x, cancel);
        if (cancel) return;
        if (!is_finite(f))
            throw ArgumentException("The initial objective value must be finite.");
        std::vector<double> g;
        bool g_finite = evaluate_gradient(x, g, cancel);
        if (cancel) return;
        if (!g_finite)
            throw ArgumentException("The gradient must contain only finite values.");

        double sbgnrm = projected_gradient_norm(n, l, u, nbd, x, g);
        if (sbgnrm <= pgtol) {
            finish(x, f, OptimizationStatus::Success);
            return;
        }

        MoreThuenteSearch search;
        while (true) {
            bool wrk = false;
            if (!cnstnd && col > 0) {
                z = x;
                wrk = updatd;
            } else {
                // Compute the generalized Cauchy point.
                if (cauchy(n, x, l, u, nbd, g, indx2, iwhere, t, d, z, m, wy, ws, sy, wt, theta,
                           col, head, wa, sbgnrm) != 0) {
                    // A singular triangular system; refresh the memory.
                    reset_memory(col, head, theta, iupdat, updatd);
                    continue;
                }
                free_variables(n, nfree, index, nenter, ileave, indx2, iwhere, wrk, updatd, cnstnd,
                               iter);
            }

            if (nfree != 0 && col != 0) {
                // Subspace minimization over the free variables.
                int info = 0;
                if (wrk)
                    info = form_k(n, nfree, index, nenter, ileave, indx2, iupdat, updatd, wn, snd,
                                  m, ws, wy, sy, theta, col, head);
                if (info == 0)
                    info = reduced_gradient(n, m, x, g, ws, wy, sy, wt, z, r, wa, index, theta, col,
                                            head, nfree, cnstnd);
                if (info == 0)
                    info = subspace_minimization(n, m, nfree, index, l, u, nbd, z, r, xp, ws, wy,
                                                 theta, x, g, col, head, wa, wn);
                if (info != 0) {
                    reset_memory(col, head, theta, iupdat, updatd);
                    continue;
                }
            }

            for (int i = 0; i < n; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                d[ui] = z[ui] - x[ui];
            }

            double fold = 0.0, gd = 0.0, gdold = 0.0, stp = 0.0, dtd = 0.0;
            bool accepted = line_search(n, l, u, nbd, x, f, fold, gd, gdold, g, d, r, t, z, stp,
                                        dtd, iter, boxed, cnstnd, search, cancel);
            if (cancel) return;
            if (!accepted) {
                x = t;
                g = r;
                f = fold;
                if (col == 0) {
                    ++iter;
                    iterations_ = iter;
                    finish(x, f, OptimizationStatus::LineSearchFailed);
                    return;
                }
                reset_memory(col, head, theta, iupdat, updatd);
                continue;
            }

            ++iter;
            iterations_ = iter;
            sbgnrm = projected_gradient_norm(n, l, u, nbd, x, g);
            if (iter >= max_iterations) {
                best_parameter_set_ = ParameterSet(x, f);
                update_status(OptimizationStatus::MaximumIterationsReached);
                return;
            }

            // Termination tests.
            if (sbgnrm <= pgtol ||
                fold - f <= tol * std::max(std::max(std::fabs(fold), std::fabs(f)), 1.0)) {
                finish(x, f, OptimizationStatus::Success);
                return;
            }

            // Form the correction pair s = stp * d and y = g_new - g_old.
            for (int i = 0; i < n; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                r[ui] = g[ui] - r[ui];
            }
            double rr = linalg::CrossProductKernel::dot(r, 0, r, 0, n);
            double dr = 0.0, ddum = 0.0;
            if (stp == 1.0) {
                dr = gd - gdold;
                ddum = -gdold;
            } else {
                dr = (gd - gdold) * stp;
                for (int i = 0; i < n; ++i) d[static_cast<std::size_t>(i)] *= stp;
                ddum = -gdold * stp;
            }
            if (dr <= kEpsilon * ddum) {
                // Skip the update when the curvature is not sufficiently positive.
                updatd = false;
                continue;
            }

            updatd = true;
            ++iupdat;
            update_corrections(n, m, ws, wy, sy, ss, d, r, itail, iupdat, col, head, theta, rr, dr,
                               stp, dtd);
            if (form_t(m, wt, sy, ss, col, theta) != 0)
                reset_memory(col, head, theta, iupdat, updatd);
        }
    }

   private:
    static constexpr double kEpsilon = 2.220446049250313e-016;
    static constexpr double kFtol = 1e-3;
    static constexpr double kGtol = 0.9;
    static constexpr double kXtol = 0.1;

    std::vector<double> initial_values_;
    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;

    // Overlap-safe double block copy mirroring C# Array.Copy.
    static void copy_doubles(const std::vector<double>& src, int src_off,
                             std::vector<double>& dst, int dst_off, int len) {
        if (len <= 0) return;
        std::memmove(dst.data() + dst_off, src.data() + src_off,
                     static_cast<std::size_t>(len) * sizeof(double));
    }

    void finish(const std::vector<double>& x, double f, OptimizationStatus status) {
        best_parameter_set_ = ParameterSet(x, f);
        update_status(status);
    }

    static void reset_memory(int& col, int& head, double& theta, int& iupdat, bool& updatd) {
        col = 0;
        head = 0;
        theta = 1.0;
        iupdat = 0;
        updatd = false;
    }

    double evaluate_objective(std::vector<double>& x, bool& cancel) {
        ParameterSet incumbent = best_parameter_set_;
        double f = evaluate(x, cancel);
        if (!is_finite(f)) best_parameter_set_ = std::move(incumbent);
        return f;
    }

    // Evaluates the gradient in minimization coordinates. Returns false when a component is
    // non-finite (mirroring C# returning null), true otherwise.
    bool evaluate_gradient(const std::vector<double>& x, std::vector<double>& g_out, bool& cancel) {
        std::vector<double> g;
        if (gradient) {
            std::vector<double> x_copy = x;
            g = gradient(x_copy);
            if (static_cast<int>(g.size()) != number_of_parameters_)
                throw ArgumentException("The gradient must contain one value per parameter.");
            for (double& val : g) val *= static_cast<double>(function_scale_);
        } else {
            bool stopped = cancel;
            // Finite differences may request more probes after cancellation; do not spend beyond
            // the budget.
            g = differentiation::gradient(
                [this, &stopped](const std::vector<double>& p) {
                    if (stopped) return std::numeric_limits<double>::quiet_NaN();
                    std::vector<double> trial = p;
                    return evaluate_objective(trial, stopped);
                },
                x, lower_bounds_, upper_bounds_);
            cancel = stopped;
            if (cancel) {
                g_out = std::move(g);
                return true;
            }
        }
        for (double val : g) {
            if (!is_finite(val)) return false;
        }
        g_out = std::move(g);
        return true;
    }

    // Projects the start onto the box and classifies the variables (reference routine `active`).
    static void active(int n, const std::vector<double>& l, const std::vector<double>& u,
                       const std::vector<int>& nbd, std::vector<double>& x,
                       std::vector<int>& iwhere, bool& cnstnd, bool& boxed) {
        cnstnd = false;
        boxed = true;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (nbd[ui] > 0) {
                if (nbd[ui] <= 2 && x[ui] <= l[ui]) {
                    if (x[ui] < l[ui]) x[ui] = l[ui];
                } else if (nbd[ui] >= 2 && x[ui] >= u[ui]) {
                    if (x[ui] > u[ui]) x[ui] = u[ui];
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (nbd[ui] != 2) boxed = false;
            if (nbd[ui] == 0) {
                iwhere[ui] = -1;
            } else {
                cnstnd = true;
                iwhere[ui] = (nbd[ui] == 2 && u[ui] - l[ui] <= 0.0) ? 3 : 0;
            }
        }
    }

    // Returns the infinity norm of the projected gradient (reference routine `projgr`).
    static double projected_gradient_norm(int n, const std::vector<double>& l,
                                          const std::vector<double>& u,
                                          const std::vector<int>& nbd,
                                          const std::vector<double>& x,
                                          const std::vector<double>& g) {
        double norm = 0.0;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            double gi = g[ui];
            if (nbd[ui] != 0) {
                if (gi < 0.0) {
                    if (nbd[ui] >= 2) gi = std::max(x[ui] - u[ui], gi);
                } else {
                    if (nbd[ui] <= 2) gi = std::min(x[ui] - l[ui], gi);
                }
            }
            norm = std::max(norm, std::fabs(gi));
        }
        return norm;
    }

    // Product of the middle matrix of the compact L-BFGS formula with a 2*col vector (`bmv`).
    static int bmv(int m, const std::vector<double>& sy, const std::vector<double>& wt, int col,
                   const std::vector<double>& v, int vo, std::vector<double>& p, int po) {
        if (col == 0) return 0;
        // Solve [ D^(1/2)  O ; -L D^(-1/2)  J ] [p1; p2] = [v1; v2].
        p[static_cast<std::size_t>(po + col)] = v[static_cast<std::size_t>(vo + col)];
        for (int i = 1; i < col; ++i) {
            double sum = 0.0;
            for (int k = 0; k <= i - 1; ++k) {
                sum += sy[static_cast<std::size_t>(i + m * k)] *
                       v[static_cast<std::size_t>(vo + k)] /
                       sy[static_cast<std::size_t>(k + m * k)];
            }
            p[static_cast<std::size_t>(po + col + i)] =
                v[static_cast<std::size_t>(vo + col + i)] + sum;
        }
        if (triangular_solve(wt, 0, m, col, p, po + col, true) != 0) return 1;
        for (int i = 0; i < col; ++i) {
            p[static_cast<std::size_t>(po + i)] =
                v[static_cast<std::size_t>(vo + i)] /
                std::sqrt(sy[static_cast<std::size_t>(i + m * i)]);
        }

        // Solve [ -D^(1/2)  D^(-1/2) L' ; 0  J' ] [p1; p2] = [p1; p2].
        if (triangular_solve(wt, 0, m, col, p, po + col, false) != 0) return 1;
        for (int i = 0; i < col; ++i) {
            p[static_cast<std::size_t>(po + i)] =
                -p[static_cast<std::size_t>(po + i)] /
                std::sqrt(sy[static_cast<std::size_t>(i + m * i)]);
        }
        for (int i = 0; i < col; ++i) {
            double sum = 0.0;
            for (int k = i + 1; k < col; ++k) {
                sum += sy[static_cast<std::size_t>(k + m * i)] *
                       p[static_cast<std::size_t>(po + col + k)] /
                       sy[static_cast<std::size_t>(i + m * i)];
            }
            p[static_cast<std::size_t>(po + i)] += sum;
        }
        return 0;
    }

    // Generalized Cauchy point along the projected steepest-descent path (`cauchy`).
    static int cauchy(int n, const std::vector<double>& x, const std::vector<double>& l,
                      const std::vector<double>& u, const std::vector<int>& nbd,
                      const std::vector<double>& g, std::vector<int>& iorder,
                      std::vector<int>& iwhere, std::vector<double>& t, std::vector<double>& d,
                      std::vector<double>& xcp, int m, const std::vector<double>& wy,
                      const std::vector<double>& ws, const std::vector<double>& sy,
                      const std::vector<double>& wt, double theta, int col, int head,
                      std::vector<double>& wa, double sbgnrm) {
        // Work vectors in wa: p = [0, 2m), c = [2m, 4m), wbp = [4m, 6m), v = [6m, 8m).
        const int p_off = 0, c_off = 2 * m, wbp_off = 4 * m, v_off = 6 * m;
        if (sbgnrm <= 0.0) {
            xcp = x;
            return 0;
        }
        bool bnded = true;
        int nfree = n, nbreak = -1, ibkmin = 0, col2 = 2 * col;
        double bkmin = 0.0, f1 = 0.0, tl = 0.0, tu = 0.0;
        for (int i = 0; i < col2; ++i) wa[static_cast<std::size_t>(p_off + i)] = 0.0;

        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            double neggi = -g[ui];
            if (iwhere[ui] != 3 && iwhere[ui] != -1) {
                if (nbd[ui] <= 2) tl = x[ui] - l[ui];
                if (nbd[ui] >= 2) tu = u[ui] - x[ui];
                bool xlower = nbd[ui] <= 2 && tl <= 0.0;
                bool xupper = nbd[ui] >= 2 && tu <= 0.0;
                iwhere[ui] = 0;
                if (xlower) {
                    if (neggi <= 0.0) iwhere[ui] = 1;
                } else if (xupper) {
                    if (neggi >= 0.0) iwhere[ui] = 2;
                } else {
                    if (std::fabs(neggi) <= 0.0) iwhere[ui] = -3;
                }
            }
            int pointr = head;
            if (iwhere[ui] != 0 && iwhere[ui] != -1) {
                d[ui] = 0.0;
            } else {
                d[ui] = neggi;
                f1 -= neggi * neggi;
                // p = W'd.
                for (int j = 0; j < col; ++j) {
                    wa[static_cast<std::size_t>(p_off + j)] +=
                        wy[static_cast<std::size_t>(i + n * pointr)] * neggi;
                    wa[static_cast<std::size_t>(p_off + col + j)] +=
                        ws[static_cast<std::size_t>(i + n * pointr)] * neggi;
                    pointr = (pointr + 1) % m;
                }
                if (nbd[ui] <= 2 && nbd[ui] != 0 && neggi < 0.0) {
                    // x(i) + d(i) is bounded; record the breakpoint.
                    ++nbreak;
                    iorder[static_cast<std::size_t>(nbreak)] = i;
                    t[static_cast<std::size_t>(nbreak)] = tl / (-neggi);
                    if (nbreak == 0 || t[static_cast<std::size_t>(nbreak)] < bkmin) {
                        bkmin = t[static_cast<std::size_t>(nbreak)];
                        ibkmin = nbreak;
                    }
                } else if (nbd[ui] >= 2 && neggi > 0.0) {
                    ++nbreak;
                    iorder[static_cast<std::size_t>(nbreak)] = i;
                    t[static_cast<std::size_t>(nbreak)] = tu / neggi;
                    if (nbreak == 0 || t[static_cast<std::size_t>(nbreak)] < bkmin) {
                        bkmin = t[static_cast<std::size_t>(nbreak)];
                        ibkmin = nbreak;
                    }
                } else {
                    // x(i) + d(i) is not bounded.
                    --nfree;
                    iorder[static_cast<std::size_t>(nfree)] = i;
                    if (std::fabs(neggi) > 0.0) bnded = false;
                }
            }
        }

        if (theta != 1.0) {
            for (int j = 0; j < col; ++j)
                wa[static_cast<std::size_t>(p_off + col + j)] *= theta;
        }
        xcp = x;
        if (nbreak == -1 && nfree == n) return 0;

        for (int j = 0; j < col2; ++j) wa[static_cast<std::size_t>(c_off + j)] = 0.0;
        double f2 = -theta * f1;
        double f2_org = f2;
        if (col > 0) {
            if (bmv(m, sy, wt, col, wa, p_off, wa, v_off) != 0) return 1;
            f2 -= linalg::CrossProductKernel::dot(wa, v_off, wa, p_off, col2);
        }
        double dtm = -f1 / f2;
        double tsum = 0.0;

        if (nbreak != -1) {
            int nleft = nbreak, iter = 0;
            double tj = 0.0;
            while (true) {
                double tj0 = tj;
                int ibp = 0;
                if (iter == 0) {
                    tj = bkmin;
                    ibp = iorder[static_cast<std::size_t>(ibkmin)];
                } else {
                    if (iter == 1 && ibkmin != nbreak) {
                        t[static_cast<std::size_t>(ibkmin)] = t[static_cast<std::size_t>(nbreak)];
                        iorder[static_cast<std::size_t>(ibkmin)] =
                            iorder[static_cast<std::size_t>(nbreak)];
                    }
                    heap_sort(nleft, t, iorder, iter - 1);
                    tj = t[static_cast<std::size_t>(nleft)];
                    ibp = iorder[static_cast<std::size_t>(nleft)];
                }
                double dt = tj - tj0;

                if (dtm < dt) break;

                tsum += dt;
                --nleft;
                ++iter;
                std::size_t uibp = static_cast<std::size_t>(ibp);
                double dibp = d[uibp];
                d[uibp] = 0.0;
                double zibp = 0.0;
                if (dibp > 0.0) {
                    zibp = u[uibp] - x[uibp];
                    xcp[uibp] = u[uibp];
                    iwhere[uibp] = 2;
                } else {
                    zibp = l[uibp] - x[uibp];
                    xcp[uibp] = l[uibp];
                    iwhere[uibp] = 1;
                }
                if (nleft == -1 && nbreak == n) {
                    dtm = dt;
                    if (col > 0) linalg::CrossProductKernel::axpy(dtm, wa, p_off, wa, c_off, col2);
                    return 0;
                }

                double dibp2 = dibp * dibp;
                f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp;
                f2 -= theta * dibp2;
                if (col > 0) {
                    linalg::CrossProductKernel::axpy(dt, wa, p_off, wa, c_off, col2);
                    int pointr = head;
                    for (int j = 0; j < col; ++j) {
                        wa[static_cast<std::size_t>(wbp_off + j)] =
                            wy[static_cast<std::size_t>(ibp + n * pointr)];
                        wa[static_cast<std::size_t>(wbp_off + col + j)] =
                            theta * ws[static_cast<std::size_t>(ibp + n * pointr)];
                        pointr = (pointr + 1) % m;
                    }
                    if (bmv(m, sy, wt, col, wa, wbp_off, wa, v_off) != 0) return 1;
                    double wmc = linalg::CrossProductKernel::dot(wa, c_off, wa, v_off, col2);
                    double wmp = linalg::CrossProductKernel::dot(wa, p_off, wa, v_off, col2);
                    double wmw = linalg::CrossProductKernel::dot(wa, wbp_off, wa, v_off, col2);
                    linalg::CrossProductKernel::axpy(-dibp, wa, wbp_off, wa, p_off, col2);
                    f1 += dibp * wmc;
                    f2 = f2 + dibp * 2.0 * wmp - dibp2 * wmw;
                }
                f2 = std::max(kEpsilon * f2_org, f2);
                if (nleft >= 0) {
                    dtm = -f1 / f2;
                } else if (bnded) {
                    dtm = 0.0;
                    break;
                } else {
                    dtm = -f1 / f2;
                    break;
                }
            }
        }

        if (dtm <= 0.0) dtm = 0.0;
        tsum += dtm;
        linalg::CrossProductKernel::axpy(tsum, d, 0, xcp, 0, n);
        if (col > 0) linalg::CrossProductKernel::axpy(dtm, wa, p_off, wa, c_off, col2);
        return 0;
    }

    // Computes the reduced gradient r = -Z'B(xcp - x) - Z'g (`cmprlb`).
    static int reduced_gradient(int n, int m, const std::vector<double>& x,
                                const std::vector<double>& g, const std::vector<double>& ws,
                                const std::vector<double>& wy, const std::vector<double>& sy,
                                const std::vector<double>& wt, const std::vector<double>& z,
                                std::vector<double>& r, std::vector<double>& wa,
                                const std::vector<int>& index, double theta, int col, int head,
                                int nfree, bool cnstnd) {
        if (!cnstnd && col > 0) {
            for (int i = 0; i < n; ++i)
                r[static_cast<std::size_t>(i)] = -g[static_cast<std::size_t>(i)];
            return 0;
        }
        for (int i = 0; i < nfree; ++i) {
            std::size_t k = static_cast<std::size_t>(index[static_cast<std::size_t>(i)]);
            r[static_cast<std::size_t>(i)] = -theta * (z[k] - x[k]) - g[k];
        }
        if (bmv(m, sy, wt, col, wa, 2 * m, wa, 0) != 0) return -8;
        int pointr = head;
        for (int j = 0; j < col; ++j) {
            double a1 = wa[static_cast<std::size_t>(j)];
            double a2 = theta * wa[static_cast<std::size_t>(col + j)];
            for (int i = 0; i < nfree; ++i) {
                int k = index[static_cast<std::size_t>(i)];
                r[static_cast<std::size_t>(i)] +=
                    wy[static_cast<std::size_t>(k + n * pointr)] * a1 +
                    ws[static_cast<std::size_t>(k + n * pointr)] * a2;
            }
            pointr = (pointr + 1) % m;
        }
        return 0;
    }

    // Forms and factors the matrix of the subspace problem (`formk`).
    static int form_k(int n, int nsub, const std::vector<int>& ind, int nenter, int ileave,
                      const std::vector<int>& indx2, int iupdat, bool updatd,
                      std::vector<double>& wn, std::vector<double>& wn1, int m,
                      const std::vector<double>& ws, const std::vector<double>& wy,
                      const std::vector<double>& sy, double theta, int col, int head) {
        const int m2 = 2 * m;
        int upcl = 0;
        if (updatd) {
            if (iupdat > m) {
                // Shift the old part of wn1.
                for (int jy = 0; jy < m - 1; ++jy) {
                    int js = m + jy;
                    int len = m - (jy + 1);
                    copy_doubles(wn1, (jy + 1) + m2 * (jy + 1), wn1, jy + m2 * jy, len);
                    copy_doubles(wn1, (js + 1) + m2 * (js + 1), wn1, js + m2 * js, len);
                    copy_doubles(wn1, (m + 1) + m2 * (jy + 1), wn1, m + m2 * jy, m - 1);
                }
            }

            // Put the new rows in blocks (1,1), (2,1), and (2,2).
            int iy = col - 1, isr = m + col - 1;
            int ipntr = head + col - 1;
            if (ipntr >= m) ipntr -= m;
            int jpntr = head;
            for (int jy = 0; jy < col; ++jy) {
                int js = m + jy;
                double temp1 = 0.0, temp2 = 0.0, temp3 = 0.0;
                for (int k = 0; k < nsub; ++k) {
                    int k1 = ind[static_cast<std::size_t>(k)];
                    temp1 += wy[static_cast<std::size_t>(k1 + n * ipntr)] *
                             wy[static_cast<std::size_t>(k1 + n * jpntr)];
                }
                for (int k = nsub; k < n; ++k) {
                    int k1 = ind[static_cast<std::size_t>(k)];
                    temp2 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                             ws[static_cast<std::size_t>(k1 + n * jpntr)];
                    temp3 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                             wy[static_cast<std::size_t>(k1 + n * jpntr)];
                }
                wn1[static_cast<std::size_t>(iy + m2 * jy)] = temp1;
                wn1[static_cast<std::size_t>(isr + m2 * js)] = temp2;
                wn1[static_cast<std::size_t>(isr + m2 * jy)] = temp3;
                jpntr = (jpntr + 1) % m;
            }

            // Put the new column in block (2,1).
            int jyc = col - 1;
            jpntr = head + col - 1;
            if (jpntr >= m) jpntr -= m;
            ipntr = head;
            for (int i = 0; i < col; ++i) {
                int ist = m + i;
                double temp3 = 0.0;
                for (int k = 0; k < nsub; ++k) {
                    int k1 = ind[static_cast<std::size_t>(k)];
                    temp3 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                             wy[static_cast<std::size_t>(k1 + n * jpntr)];
                }
                ipntr = (ipntr + 1) % m;
                wn1[static_cast<std::size_t>(ist + m2 * jyc)] = temp3;
            }
            upcl = col - 1;
        } else {
            upcl = col;
        }

        // Modify the old parts in blocks (1,1) and (2,2) for the changes in the free set.
        {
            int ipntr = head;
            for (int iy = 0; iy < upcl; ++iy) {
                int isr = m + iy;
                int jpntr = head;
                for (int jy = 0; jy <= iy; ++jy) {
                    int js = m + jy;
                    double temp1 = 0.0, temp2 = 0.0, temp3 = 0.0, temp4 = 0.0;
                    for (int k = 0; k < nenter; ++k) {
                        int k1 = indx2[static_cast<std::size_t>(k)];
                        temp1 += wy[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 wy[static_cast<std::size_t>(k1 + n * jpntr)];
                        temp2 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 ws[static_cast<std::size_t>(k1 + n * jpntr)];
                    }
                    for (int k = ileave; k < n; ++k) {
                        int k1 = indx2[static_cast<std::size_t>(k)];
                        temp3 += wy[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 wy[static_cast<std::size_t>(k1 + n * jpntr)];
                        temp4 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 ws[static_cast<std::size_t>(k1 + n * jpntr)];
                    }
                    wn1[static_cast<std::size_t>(iy + m2 * jy)] =
                        wn1[static_cast<std::size_t>(iy + m2 * jy)] + temp1 - temp3;
                    wn1[static_cast<std::size_t>(isr + m2 * js)] =
                        wn1[static_cast<std::size_t>(isr + m2 * js)] - temp2 + temp4;
                    jpntr = (jpntr + 1) % m;
                }
                ipntr = (ipntr + 1) % m;
            }

            // Modify the old parts in block (2,1).
            ipntr = head;
            for (int isr = m; isr < m + upcl; ++isr) {
                int jpntr = head;
                for (int jy = 0; jy < upcl; ++jy) {
                    double temp1 = 0.0, temp3 = 0.0;
                    for (int k = 0; k < nenter; ++k) {
                        int k1 = indx2[static_cast<std::size_t>(k)];
                        temp1 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 wy[static_cast<std::size_t>(k1 + n * jpntr)];
                    }
                    for (int k = ileave; k < n; ++k) {
                        int k1 = indx2[static_cast<std::size_t>(k)];
                        temp3 += ws[static_cast<std::size_t>(k1 + n * ipntr)] *
                                 wy[static_cast<std::size_t>(k1 + n * jpntr)];
                    }
                    if (isr <= jy + m)
                        wn1[static_cast<std::size_t>(isr + m2 * jy)] =
                            wn1[static_cast<std::size_t>(isr + m2 * jy)] + temp1 - temp3;
                    else
                        wn1[static_cast<std::size_t>(isr + m2 * jy)] =
                            wn1[static_cast<std::size_t>(isr + m2 * jy)] - temp1 + temp3;
                    jpntr = (jpntr + 1) % m;
                }
                ipntr = (ipntr + 1) % m;
            }
        }

        // Form the upper triangle of wn.
        for (int iy = 0; iy < col; ++iy) {
            int isr = col + iy, is1 = m + iy;
            for (int jy = 0; jy <= iy; ++jy) {
                int js = col + jy, js1 = m + jy;
                wn[static_cast<std::size_t>(jy + m2 * iy)] =
                    wn1[static_cast<std::size_t>(iy + m2 * jy)] / theta;
                wn[static_cast<std::size_t>(js + m2 * isr)] =
                    wn1[static_cast<std::size_t>(is1 + m2 * js1)] * theta;
            }
            for (int jy = 0; jy < iy; ++jy)
                wn[static_cast<std::size_t>(jy + m2 * isr)] =
                    -wn1[static_cast<std::size_t>(is1 + m2 * jy)];
            for (int jy = iy; jy < col; ++jy)
                wn[static_cast<std::size_t>(jy + m2 * isr)] =
                    wn1[static_cast<std::size_t>(is1 + m2 * jy)];
            wn[static_cast<std::size_t>(iy + m2 * iy)] +=
                sy[static_cast<std::size_t>(iy + m * iy)];
        }

        // Factor the upper triangle of wn.
        if (cholesky(wn, 0, m2, col) != 0) return -1;
        int col2 = 2 * col;
        for (int js = col; js < col2; ++js) triangular_solve(wn, 0, m2, col, wn, m2 * js, true);
        for (int isr = col; isr < col2; ++isr) {
            for (int js = isr; js < col2; ++js) {
                wn[static_cast<std::size_t>(isr + m2 * js)] +=
                    linalg::CrossProductKernel::dot(wn, m2 * isr, wn, m2 * js, col);
            }
        }
        if (cholesky(wn, col + m2 * col, m2, col) != 0) return -2;
        return 0;
    }

    // Forms and factors T = theta * S'S + L D^(-1) L' (`formt`).
    static int form_t(int m, std::vector<double>& wt, const std::vector<double>& sy,
                      const std::vector<double>& ss, int col, double theta) {
        for (int j = 0; j < col; ++j)
            wt[static_cast<std::size_t>(m * j)] = theta * ss[static_cast<std::size_t>(m * j)];
        for (int i = 1; i < col; ++i) {
            for (int j = i; j < col; ++j) {
                int k1 = std::min(i, j);
                double sum = 0.0;
                for (int k = 0; k < k1; ++k) {
                    sum += sy[static_cast<std::size_t>(i + m * k)] *
                           sy[static_cast<std::size_t>(j + m * k)] /
                           sy[static_cast<std::size_t>(k + m * k)];
                }
                wt[static_cast<std::size_t>(i + m * j)] =
                    sum + theta * ss[static_cast<std::size_t>(i + m * j)];
            }
        }
        return cholesky(wt, 0, m, col) != 0 ? -3 : 0;
    }

    // Builds the free/active sets at the Cauchy point (`freev`).
    static void free_variables(int n, int& nfree, std::vector<int>& idx, int& nenter, int& ileave,
                               std::vector<int>& idx2, const std::vector<int>& iwhere, bool& wrk,
                               bool updatd, bool cnstnd, int iter) {
        nenter = 0;
        ileave = n;
        if (iter > 0 && cnstnd) {
            for (int i = 0; i < nfree; ++i) {
                int k = idx[static_cast<std::size_t>(i)];
                if (iwhere[static_cast<std::size_t>(k)] > 0) {
                    --ileave;
                    idx2[static_cast<std::size_t>(ileave)] = k;
                }
            }
            for (int i = nfree; i < n; ++i) {
                int k = idx[static_cast<std::size_t>(i)];
                if (iwhere[static_cast<std::size_t>(k)] <= 0) {
                    idx2[static_cast<std::size_t>(nenter)] = k;
                    ++nenter;
                }
            }
        }
        wrk = ileave < n || nenter > 0 || updatd;

        // Free variables first, then active ones in reverse order.
        nfree = 0;
        int iact = n;
        for (int i = 0; i < n; ++i) {
            if (iwhere[static_cast<std::size_t>(i)] <= 0) {
                idx[static_cast<std::size_t>(nfree)] = i;
                ++nfree;
            } else {
                --iact;
                idx[static_cast<std::size_t>(iact)] = i;
            }
        }
    }

    // Moves the least breakpoint to position n of a binary heap (`hpsolb`).
    static void heap_sort(int n, std::vector<double>& t, std::vector<int>& iorder, int iheap) {
        if (iheap == 0) {
            for (int k = 2; k <= n + 1; ++k) {
                double value = t[static_cast<std::size_t>(k - 1)];
                int indxin = iorder[static_cast<std::size_t>(k - 1)];
                int i = k;
                while (i > 1) {
                    int j = i / 2;
                    if (value < t[static_cast<std::size_t>(j - 1)]) {
                        t[static_cast<std::size_t>(i - 1)] = t[static_cast<std::size_t>(j - 1)];
                        iorder[static_cast<std::size_t>(i - 1)] =
                            iorder[static_cast<std::size_t>(j - 1)];
                        i = j;
                    } else {
                        break;
                    }
                }
                t[static_cast<std::size_t>(i - 1)] = value;
                iorder[static_cast<std::size_t>(i - 1)] = indxin;
            }
        }
        if (n > 0) {
            int i = 1;
            double out_value = t[0];
            int indxout = iorder[0];
            double value = t[static_cast<std::size_t>(n)];
            int indxin = iorder[static_cast<std::size_t>(n)];
            while (true) {
                int j = i + i;
                if (j > n) break;
                if (t[static_cast<std::size_t>(j)] < t[static_cast<std::size_t>(j - 1)]) ++j;
                if (t[static_cast<std::size_t>(j - 1)] < value) {
                    t[static_cast<std::size_t>(i - 1)] = t[static_cast<std::size_t>(j - 1)];
                    iorder[static_cast<std::size_t>(i - 1)] =
                        iorder[static_cast<std::size_t>(j - 1)];
                    i = j;
                } else {
                    break;
                }
            }
            t[static_cast<std::size_t>(i - 1)] = value;
            iorder[static_cast<std::size_t>(i - 1)] = indxin;
            t[static_cast<std::size_t>(n)] = out_value;
            iorder[static_cast<std::size_t>(n)] = indxout;
        }
    }

    // Adds the newest correction pair to the limited-memory matrices (`matupd`).
    static void update_corrections(int n, int m, std::vector<double>& ws, std::vector<double>& wy,
                                   std::vector<double>& sy, std::vector<double>& ss,
                                   const std::vector<double>& d, const std::vector<double>& r,
                                   int& itail, int iupdat, int& col, int& head, double& theta,
                                   double rr, double dr, double stp, double dtd) {
        if (iupdat <= m) {
            col = iupdat;
            itail = (head + iupdat - 1) % m;
        } else {
            itail = (itail + 1) % m;
            head = (head + 1) % m;
        }
        copy_doubles(d, 0, ws, itail * n, n);
        copy_doubles(r, 0, wy, itail * n, n);
        theta = rr / dr;

        if (iupdat > m) {
            for (int j = 1; j < col; ++j) {
                copy_doubles(ss, 1 + m * j, ss, m * (j - 1), j);
                copy_doubles(sy, j + m * j, sy, (j - 1) + m * (j - 1), col - j);
            }
        }

        int pointr = head;
        for (int j = 0; j < col - 1; ++j) {
            sy[static_cast<std::size_t>(col - 1 + m * j)] =
                linalg::CrossProductKernel::dot(d, 0, wy, pointr * n, n);
            ss[static_cast<std::size_t>(j + m * (col - 1))] =
                linalg::CrossProductKernel::dot(ws, pointr * n, d, 0, n);
            pointr = (pointr + 1) % m;
        }
        ss[static_cast<std::size_t>((col - 1) + m * (col - 1))] =
            (stp == 1.0) ? dtd : (stp * stp * dtd);
        sy[static_cast<std::size_t>((col - 1) + m * (col - 1))] = dr;
    }

    // Minimizes the model over the free variables and projects onto the box (`subsm`).
    static int subspace_minimization(int n, int m, int nsub, const std::vector<int>& ind,
                                     const std::vector<double>& l, const std::vector<double>& u,
                                     const std::vector<int>& nbd, std::vector<double>& x,
                                     std::vector<double>& d, std::vector<double>& xp,
                                     const std::vector<double>& ws, const std::vector<double>& wy,
                                     double theta, const std::vector<double>& xx,
                                     const std::vector<double>& gg, int col, int head,
                                     std::vector<double>& wv, const std::vector<double>& wn) {
        if (nsub <= 0) return 0;

        // Compute wv = W'Zd.
        int pointr = head;
        for (int i = 0; i < col; ++i) {
            double temp1 = 0.0, temp2 = 0.0;
            for (int j = 0; j < nsub; ++j) {
                int k = ind[static_cast<std::size_t>(j)];
                temp1 += wy[static_cast<std::size_t>(k + n * pointr)] *
                         d[static_cast<std::size_t>(j)];
                temp2 += ws[static_cast<std::size_t>(k + n * pointr)] *
                         d[static_cast<std::size_t>(j)];
            }
            wv[static_cast<std::size_t>(i)] = temp1;
            wv[static_cast<std::size_t>(col + i)] = theta * temp2;
            pointr = (pointr + 1) % m;
        }

        // Compute wv := K^(-1) wv.
        const int m2 = 2 * m, col2 = 2 * col;
        if (triangular_solve(wn, 0, m2, col2, wv, 0, true) != 0) return 1;
        for (int i = 0; i < col; ++i)
            wv[static_cast<std::size_t>(i)] = -wv[static_cast<std::size_t>(i)];
        if (triangular_solve(wn, 0, m2, col2, wv, 0, false) != 0) return 1;

        // Compute d = (1/theta)d + (1/theta^2)Z'W wv.
        pointr = head;
        for (int jy = 0; jy < col; ++jy) {
            int js = col + jy;
            for (int i = 0; i < nsub; ++i) {
                int k = ind[static_cast<std::size_t>(i)];
                d[static_cast<std::size_t>(i)] +=
                    wy[static_cast<std::size_t>(k + n * pointr)] *
                        wv[static_cast<std::size_t>(jy)] / theta +
                    ws[static_cast<std::size_t>(k + n * pointr)] *
                        wv[static_cast<std::size_t>(js)];
            }
            pointr = (pointr + 1) % m;
        }
        double scale = 1.0 / theta;
        for (int i = 0; i < nsub; ++i) d[static_cast<std::size_t>(i)] *= scale;

        // Project the subspace minimizer onto the box.
        bool projected = false;
        xp = x;
        for (int i = 0; i < nsub; ++i) {
            std::size_t k = static_cast<std::size_t>(ind[static_cast<std::size_t>(i)]);
            double dk = d[static_cast<std::size_t>(i)], xk = x[k];
            if (nbd[k] == 0) {
                x[k] = xk + dk;
            } else if (nbd[k] == 1) {
                x[k] = std::max(l[k], xk + dk);
                if (x[k] == l[k]) projected = true;
            } else if (nbd[k] == 2) {
                xk = std::max(l[k], xk + dk);
                x[k] = std::min(u[k], xk);
                if (x[k] == l[k] || x[k] == u[k]) projected = true;
            } else {
                x[k] = std::min(u[k], xk + dk);
                if (x[k] == u[k]) projected = true;
            }
        }
        if (!projected) return 0;

        // Keep the projected point when it gives a descent direction.
        double ddp = 0.0;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            ddp += (x[ui] - xx[ui]) * gg[ui];
        }
        if (!(ddp > 0.0)) return 0;

        // Otherwise truncate the subspace step at the first bound.
        x = xp;
        double alpha = 1.0, temp = 1.0;
        int ibd = 0;
        for (int i = 0; i < nsub; ++i) {
            std::size_t k = static_cast<std::size_t>(ind[static_cast<std::size_t>(i)]);
            double dk = d[static_cast<std::size_t>(i)];
            if (nbd[k] == 0) continue;
            if (dk < 0.0 && nbd[k] <= 2) {
                double t2 = l[k] - x[k];
                if (t2 >= 0.0)
                    temp = 0.0;
                else if (dk * alpha < t2)
                    temp = t2 / dk;
            } else if (dk > 0.0 && nbd[k] >= 2) {
                double t2 = u[k] - x[k];
                if (t2 <= 0.0)
                    temp = 0.0;
                else if (dk * alpha > t2)
                    temp = t2 / dk;
            }
            if (temp < alpha) {
                alpha = temp;
                ibd = i;
            }
        }
        if (alpha < 1.0) {
            double dk = d[static_cast<std::size_t>(ibd)];
            std::size_t k = static_cast<std::size_t>(ind[static_cast<std::size_t>(ibd)]);
            if (dk > 0.0) {
                x[k] = u[k];
                d[static_cast<std::size_t>(ibd)] = 0.0;
            } else if (dk < 0.0) {
                x[k] = l[k];
                d[static_cast<std::size_t>(ibd)] = 0.0;
            }
        }
        for (int i = 0; i < nsub; ++i) {
            x[static_cast<std::size_t>(ind[static_cast<std::size_t>(i)])] +=
                alpha * d[static_cast<std::size_t>(i)];
        }
        return 0;
    }

    // Factors the leading n-by-n block of a column-major symmetric matrix as U'U in its upper
    // triangle.
    static int cholesky(std::vector<double>& a, int offset, int lda, int n) {
        for (int j = 0; j < n; ++j) {
            int cj = offset + lda * j;
            double ajj = a[static_cast<std::size_t>(cj + j)] -
                         linalg::CrossProductKernel::dot(a, cj, a, cj, j);
            if (!(ajj > 0.0)) {
                a[static_cast<std::size_t>(cj + j)] = ajj;
                return j + 1;
            }
            ajj = std::sqrt(ajj);
            a[static_cast<std::size_t>(cj + j)] = ajj;
            for (int i = j + 1; i < n; ++i) {
                int ci = offset + lda * i;
                a[static_cast<std::size_t>(ci + j)] =
                    (a[static_cast<std::size_t>(ci + j)] -
                     linalg::CrossProductKernel::dot(a, cj, a, ci, j)) /
                    ajj;
            }
        }
        return 0;
    }

    // Solves U'x = b or Ux = b in place for the upper triangular leading n-by-n block of a
    // column-major matrix.
    static int triangular_solve(const std::vector<double>& a, int offset, int lda, int n,
                                std::vector<double>& b, int bo, bool transpose) {
        for (int i = 0; i < n; ++i) {
            if (a[static_cast<std::size_t>(offset + i + lda * i)] == 0.0) return i + 1;
        }
        if (transpose) {
            for (int i = 0; i < n; ++i) {
                int ci = offset + lda * i;
                b[static_cast<std::size_t>(bo + i)] =
                    (b[static_cast<std::size_t>(bo + i)] -
                     linalg::CrossProductKernel::dot(a, ci, b, bo, i)) /
                    a[static_cast<std::size_t>(ci + i)];
            }
        } else {
            for (int i = n - 1; i >= 0; --i) {
                double sum = b[static_cast<std::size_t>(bo + i)];
                for (int k = i + 1; k < n; ++k) {
                    sum -= a[static_cast<std::size_t>(offset + i + lda * k)] *
                           b[static_cast<std::size_t>(bo + k)];
                }
                b[static_cast<std::size_t>(bo + i)] =
                    sum / a[static_cast<std::size_t>(offset + i + lda * i)];
            }
        }
        return 0;
    }

    enum class MoreThuenteStatus { Evaluate, Converged, Warning, Error };

    // More-Thuente line search with safeguarded cubic and quadratic steps (MINPACK-2 dcsrch/dcstep).
    class MoreThuenteSearch {
       public:
        MoreThuenteStatus start(double f, double g, double stp, double ftol, double gtol,
                                double xtol, double stpmin, double stpmax) {
            if (stp < stpmin || stp > stpmax || g >= 0.0 || ftol < 0.0 || gtol < 0.0 ||
                xtol < 0.0 || stpmin < 0.0 || stpmax < stpmin) {
                return MoreThuenteStatus::Error;
            }
            ftol_ = ftol;
            gtol_ = gtol;
            xtol_ = xtol;
            stpmin_ = stpmin;
            stpmax_ = stpmax;
            brackt_ = false;
            stage_ = 1;
            finit_ = f;
            ginit_ = g;
            gtest_ = ftol * ginit_;
            width_ = stpmax - stpmin;
            width1_ = width_ / 0.5;
            stx_ = 0.0;
            fx_ = finit_;
            gx_ = ginit_;
            sty_ = 0.0;
            fy_ = finit_;
            gy_ = ginit_;
            stmin_ = 0.0;
            stmax_ = stp + 4.0 * stp;
            return MoreThuenteStatus::Evaluate;
        }

        MoreThuenteStatus next(double f, double g, double& stp) {
            constexpr double kXtrapl = 1.1;
            constexpr double kXtrapu = 4.0;
            double ftest = finit_ + stp * gtest_;
            if (stage_ == 1 && f <= ftest && g >= 0.0) stage_ = 2;

            MoreThuenteStatus status = MoreThuenteStatus::Evaluate;
            if (brackt_ && (stp <= stmin_ || stp >= stmax_)) status = MoreThuenteStatus::Warning;
            if (brackt_ && stmax_ - stmin_ <= xtol_ * stmax_) status = MoreThuenteStatus::Warning;
            if (stp == stpmax_ && f <= ftest && g <= gtest_) status = MoreThuenteStatus::Warning;
            if (stp == stpmin_ && (f > ftest || g >= gtest_)) status = MoreThuenteStatus::Warning;
            if (f <= ftest && std::fabs(g) <= gtol_ * (-ginit_))
                status = MoreThuenteStatus::Converged;
            if (status != MoreThuenteStatus::Evaluate) return status;

            if (stage_ == 1 && f <= fx_ && f > ftest) {
                double fm = f - stp * gtest_;
                double fxm = fx_ - stx_ * gtest_;
                double fym = fy_ - sty_ * gtest_;
                double gm = g - gtest_;
                double gxm = gx_ - gtest_;
                double gym = gy_ - gtest_;
                step(stx_, fxm, gxm, sty_, fym, gym, stp, fm, gm, brackt_, stmin_, stmax_);
                fx_ = fxm + stx_ * gtest_;
                fy_ = fym + sty_ * gtest_;
                gx_ = gxm + gtest_;
                gy_ = gym + gtest_;
            } else {
                step(stx_, fx_, gx_, sty_, fy_, gy_, stp, f, g, brackt_, stmin_, stmax_);
            }

            if (brackt_) {
                if (std::fabs(sty_ - stx_) >= 0.66 * width1_) stp = stx_ + 0.5 * (sty_ - stx_);
                width1_ = width_;
                width_ = std::fabs(sty_ - stx_);
            }

            if (brackt_) {
                stmin_ = std::min(stx_, sty_);
                stmax_ = std::max(stx_, sty_);
            } else {
                stmin_ = stp + kXtrapl * (stp - stx_);
                stmax_ = stp + kXtrapu * (stp - stx_);
            }
            stp = std::max(stp, stpmin_);
            stp = std::min(stp, stpmax_);

            if (brackt_ &&
                (stp <= stmin_ || stp >= stmax_ || stmax_ - stmin_ <= xtol_ * stmax_)) {
                stp = stx_;
            }
            return MoreThuenteStatus::Evaluate;
        }

       private:
        bool brackt_ = false;
        int stage_ = 1;
        double ginit_ = 0.0, gtest_ = 0.0, gx_ = 0.0, gy_ = 0.0;
        double finit_ = 0.0, fx_ = 0.0, fy_ = 0.0;
        double stx_ = 0.0, sty_ = 0.0, stmin_ = 0.0, stmax_ = 0.0;
        double width_ = 0.0, width1_ = 0.0;
        double ftol_ = 0.0, gtol_ = 0.0, xtol_ = 0.0, stpmin_ = 0.0, stpmax_ = 0.0;

        static void step(double& stx, double& fx, double& dx, double& sty, double& fy, double& dy,
                         double& stp, double fp, double dp, bool& brackt, double stpmin,
                         double stpmax) {
            double sgnd = dp * (dx / std::fabs(dx));
            double stpf = 0.0;
            if (fp > fx) {
                double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
                double s = std::max(std::fabs(theta), std::max(std::fabs(dx), std::fabs(dp)));
                double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
                if (stp < stx) gamma = -gamma;
                double p = (gamma - dx) + theta;
                double q = ((gamma - dx) + gamma) + dp;
                double r = p / q;
                double stpc = stx + r * (stp - stx);
                double stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
                stpf = std::fabs(stpc - stx) < std::fabs(stpq - stx) ? stpc
                                                                     : stpc + (stpq - stpc) / 2.0;
                brackt = true;
            } else if (sgnd < 0.0) {
                double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
                double s = std::max(std::fabs(theta), std::max(std::fabs(dx), std::fabs(dp)));
                double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
                if (stp > stx) gamma = -gamma;
                double p = (gamma - dp) + theta;
                double q = ((gamma - dp) + gamma) + dx;
                double r = p / q;
                double stpc = stp + r * (stx - stp);
                double stpq = stp + (dp / (dp - dx)) * (stx - stp);
                stpf = std::fabs(stpc - stp) > std::fabs(stpq - stp) ? stpc : stpq;
                brackt = true;
            } else if (std::fabs(dp) < std::fabs(dx)) {
                double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
                double s = std::max(std::fabs(theta), std::max(std::fabs(dx), std::fabs(dp)));
                double gamma =
                    s * std::sqrt(std::max(0.0, (theta / s) * (theta / s) - (dx / s) * (dp / s)));
                if (stp > stx) gamma = -gamma;
                double p = (gamma - dp) + theta;
                double q = (gamma + (dx - dp)) + gamma;
                double r = p / q;
                double stpc = 0.0;
                if (r < 0.0 && gamma != 0.0)
                    stpc = stp + r * (stx - stp);
                else if (stp > stx)
                    stpc = stpmax;
                else
                    stpc = stpmin;
                double stpq = stp + (dp / (dp - dx)) * (stx - stp);
                if (brackt) {
                    stpf = std::fabs(stpc - stp) < std::fabs(stpq - stp) ? stpc : stpq;
                    if (stp > stx)
                        stpf = std::min(stp + 0.66 * (sty - stp), stpf);
                    else
                        stpf = std::max(stp + 0.66 * (sty - stp), stpf);
                } else {
                    stpf = std::fabs(stpc - stp) > std::fabs(stpq - stp) ? stpc : stpq;
                    stpf = std::min(stpmax, stpf);
                    stpf = std::max(stpmin, stpf);
                }
            } else {
                if (brackt) {
                    double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
                    double s = std::max(std::fabs(theta), std::max(std::fabs(dy), std::fabs(dp)));
                    double gamma = s * std::sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s));
                    if (stp > sty) gamma = -gamma;
                    double p = (gamma - dp) + theta;
                    double q = ((gamma - dp) + gamma) + dy;
                    double r = p / q;
                    stpf = stp + r * (sty - stp);
                } else if (stp > stx) {
                    stpf = stpmax;
                } else {
                    stpf = stpmin;
                }
            }

            if (fp > fx) {
                sty = stp;
                fy = fp;
                dy = dp;
            } else {
                if (sgnd < 0.0) {
                    sty = stx;
                    fy = fx;
                    dy = dx;
                }
                stx = stp;
                fx = fp;
                dx = dp;
            }
            stp = stpf;
        }
    };

    // Searches along d with More-Thuente line search (`lnsrlb`).
    bool line_search(int n, const std::vector<double>& l, const std::vector<double>& u,
                     const std::vector<int>& nbd, std::vector<double>& x, double& f, double& fold,
                     double& gd, double& gdold, std::vector<double>& g,
                     const std::vector<double>& d, std::vector<double>& r, std::vector<double>& t,
                     const std::vector<double>& z, double& stp, double& dtd, int iter, bool boxed,
                     bool cnstnd, MoreThuenteSearch& search, bool& cancel) {
        double dnorm = std::sqrt(linalg::CrossProductKernel::dot(d, 0, d, 0, n));
        dtd = dnorm * dnorm;

        double stpmx = 1.0e+10;
        if (cnstnd) {
            if (iter == 0) {
                stpmx = 1.0;
            } else {
                for (int i = 0; i < n; ++i) {
                    std::size_t ui = static_cast<std::size_t>(i);
                    double a1 = d[ui];
                    if (nbd[ui] == 0) continue;
                    if (a1 < 0.0 && nbd[ui] <= 2) {
                        double a2 = l[ui] - x[ui];
                        if (a2 >= 0.0)
                            stpmx = 0.0;
                        else if (a1 * stpmx < a2)
                            stpmx = a2 / a1;
                    } else if (a1 > 0.0 && nbd[ui] >= 2) {
                        double a2 = u[ui] - x[ui];
                        if (a2 <= 0.0)
                            stpmx = 0.0;
                        else if (a1 * stpmx > a2)
                            stpmx = a2 / a1;
                    }
                }
            }
        }
        stp = (iter == 0 && !boxed) ? std::min(1.0 / dnorm, stpmx) : 1.0;

        t = x;
        r = g;
        fold = f;
        gd = linalg::CrossProductKernel::dot(g, 0, d, 0, n);
        gdold = gd;
        if (!(gd < 0.0)) return false;

        MoreThuenteStatus status = search.start(f, gd, stp, kFtol, kGtol, kXtol, 0.0, stpmx);
        int ifun = 0;
        std::vector<double> g_new;
        bool has_g_new = false;
        while (true) {
            if (status == MoreThuenteStatus::Converged || status == MoreThuenteStatus::Warning) {
                if (has_g_new) g = std::move(g_new);
                return true;
            }
            if (status == MoreThuenteStatus::Error) return false;

            ++ifun;
            if (ifun - 1 >= max_line_search_steps) return false;
            if (stp == 1.0) {
                x = z;
            } else {
                for (int i = 0; i < n; ++i) {
                    std::size_t ui = static_cast<std::size_t>(i);
                    x[ui] = stp * d[ui] + t[ui];
                    if (nbd[ui] == 1 || nbd[ui] == 2) x[ui] = std::max(x[ui], l[ui]);
                    if (nbd[ui] == 2 || nbd[ui] == 3) x[ui] = std::min(x[ui], u[ui]);
                }
            }

            f = evaluate_objective(x, cancel);
            if (cancel) return false;
            std::vector<double> trial;
            bool trial_ok = is_finite(f) ? evaluate_gradient(x, trial, cancel) : false;
            if (cancel) return false;
            if (!trial_ok) {
                // A non-finite objective or gradient: restart with half the step as maximum.
                stp *= 0.5;
                status = search.start(fold, gdold, stp, kFtol, kGtol, kXtol, 0.0, stp);
                continue;
            }
            g_new = std::move(trial);
            has_g_new = true;
            gd = linalg::CrossProductKernel::dot(g_new, 0, d, 0, n);
            status = search.next(f, gd, stp);
        }
    }
};

}  // namespace corehydro::numerics::math::optimization
