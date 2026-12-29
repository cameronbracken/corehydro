// ported from: Numerics/Mathematics/Optimization/Global/CMAES.cs @ f97fb00
//
// The Covariance Matrix Adaptation Evolution Strategy (CMA-ES) with active rank-mu updates
// (Hansen 2023, Table 1 and Sect. B.3), IPOP restarts (Auger & Hansen 2005), pycma periodic
// linear-quadratic box-bound transformation, coordinate std cap at 1/3, and lazy symmetric
// eigendecomposition of B^T C B via EigenValueDecomposition (Jacobi).
//
// References:
// - Hansen, N. (2023). The CMA Evolution Strategy: A Tutorial. arXiv:1604.00772v2.
// - Hansen, N., and Ostermeier, A. (2001). Evolutionary Computation, 9(2), 159-195.
// - Auger, A., and Hansen, N. (2005). IEEE CEC 2005, 2, 1769-1776.
// - Hansen, N., Akimoto, Y., Baudis, P., et al. CMA-ES/pycma BoxConstraintsLinQuadTransformation.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/linalg/eigenvalue_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer_polish.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

class CMAES : public Optimizer {
   public:
    // Construct a new CMA-ES optimization method that starts from the center of the bounds.
    CMAES(Objective objective_function, int number_of_parameters,
          std::vector<double> lower_bounds, std::vector<double> upper_bounds)
        : Optimizer(std::move(objective_function), number_of_parameters) {
        if (static_cast<int>(lower_bounds.size()) != number_of_parameters ||
            static_cast<int>(upper_bounds.size()) != number_of_parameters) {
            throw ArgumentException(
                "The lower and upper bounds must be the same length as the number of parameters.");
        }
        for (int i = 0; i < number_of_parameters; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (upper_bounds[ui] <= lower_bounds[ui]) {
                throw ArgumentException(
                    "The upper bound cannot be less than or equal to the lower bound.");
            }
        }
        lower_bounds_ = std::move(lower_bounds);
        upper_bounds_ = std::move(upper_bounds);
        // The default evaluation budget bounds the restart sequence (Auger and Hansen, 2005).
        max_function_evaluations =
            number_of_parameters > std::numeric_limits<int>::max() / 10000
                ? std::numeric_limits<int>::max()
                : 10000 * number_of_parameters;
        population_size =
            4 + static_cast<int>(std::floor(3.0 * std::log(static_cast<double>(number_of_parameters_))));
    }

    // Construct a new CMA-ES optimization method that starts from the given point.
    CMAES(Objective objective_function, int number_of_parameters,
          std::vector<double> initial_values, std::vector<double> lower_bounds,
          std::vector<double> upper_bounds)
        : CMAES(std::move(objective_function), number_of_parameters, std::move(lower_bounds),
                std::move(upper_bounds)) {
        if (static_cast<int>(initial_values.size()) != number_of_parameters) {
            throw ArgumentException(
                "The initial values must be the same length as the number of parameters.");
        }
        for (int i = 0; i < number_of_parameters; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (initial_values[ui] < lower_bounds_[ui] || initial_values[ui] > upper_bounds_[ui]) {
                throw ArgumentException(
                    "The initial values must be between the lower and upper bounds.");
            }
        }
        initial_values_ = std::move(initial_values);
    }

    // An array of lower bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& lower_bounds() const { return lower_bounds_; }

    // An array of upper bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& upper_bounds() const { return upper_bounds_; }

    // The initial mean of the first run, or std::nullopt to start from the center of the bounds.
    const std::optional<std::vector<double>>& initial_values() const { return initial_values_; }

    // The number of restarts performed in the last optimization.
    int restarts_performed() const { return restarts_performed_; }

    // The termination criterion, population size, and evaluations of each run in the last
    // optimization, as "criterion|lambda|evaluations".
    const std::vector<std::string>& run_terminations() const { return run_terminations_; }

    // The population size lambda of the first run, at least 2. Default = 4 + floor(3 ln n).
    // Each IPOP restart doubles it.
    int population_size = 4;

    // The initial step size sigma in unit-cube coordinates. Default = 0.3.
    double initial_step_size = 0.3;

    // The maximum number of IPOP restarts after the first run. Default = 9.
    int restarts = 9;

    // Determines whether the best point is refined by a local search when the restarts end.
    // Default = false.
    bool polish = false;

    // The local method used to polish: BFGS, NelderMead, or Powell. Default = NelderMead.
    LocalMethod polish_method = LocalMethod::NelderMead;

    // The pseudo random number generator (PRNG) seed. Default = 12345.
    int prng_seed = 12345;

    // Maps a genotype coordinate into [0, 1] with pycma's periodic linear-quadratic map.
    static double transform(double y) {
        constexpr double a = 0.05;
        if (y < -2.0 * a - 0.5 || y > 1.0 + 2.0 * a + 0.5) {
            constexpr double r = 2.0 * (1.0 + 2.0 * a);
            constexpr double s = -2.0 * a - 0.5;
            y -= r * std::floor((y - s) / r);
        }
        if (y > 1.0 + a) y -= 2.0 * (y - 1.0 - a);
        if (y < -a) y += 2.0 * (-a - y);
        if (y < a)
            y = (y + a) * (y + a) / (4.0 * a);
        else if (y > 1.0 - a)
            y = 1.0 - (y - 1.0 - a) * (y - 1.0 - a) / (4.0 * a);
        return y;
    }

    // Inverts transform(double) on [0, 1], returning the genotype in [-0.05, 1.05].
    static double inverse_transform(double u) {
        constexpr double a = 0.05;
        if (u < a) return std::sqrt(4.0 * a * u) - a;
        if (u > 1.0 - a) return 1.0 + a - std::sqrt(4.0 * a * (1.0 - u));
        return u;
    }

   protected:
    const std::vector<double>& parameter_lower_bounds() const override { return lower_bounds_; }
    const std::vector<double>& parameter_upper_bounds() const override { return upper_bounds_; }

    // After a run has converged, reaching the iteration or evaluation limit during a later
    // restart ends the optimization with Success and the best point found so far.
    void update_status(OptimizationStatus status, std::exception_ptr exception = nullptr) override {
        if (converged_ && (status == OptimizationStatus::MaximumIterationsReached ||
                           status == OptimizationStatus::MaximumFunctionEvaluationsReached)) {
            status = OptimizationStatus::Success;
        }
        Optimizer::update_status(status, exception);
    }

    void optimize() override {
        if (population_size < 2)
            throw ArgumentException("The population size must be at least 2.");
        if (!(initial_step_size > 0.0) || std::isinf(initial_step_size))
            throw ArgumentException("The initial step size must be positive and finite.");
        if (restarts < 0)
            throw ArgumentException("The number of restarts cannot be negative.");
        if (polish) validate_polish_method(polish_method);

        const int D = number_of_parameters_;
        converged_ = false;
        restarts_performed_ = 0;
        run_terminations_.clear();
        sampling::MersenneTwister prng(static_cast<std::uint32_t>(prng_seed));

        // Initial genotype mean in the unit cube.
        std::vector<double> mean(static_cast<std::size_t>(D));
        for (int j = 0; j < D; ++j) {
            std::size_t uj = static_cast<std::size_t>(j);
            mean[uj] = !initial_values_.has_value()
                           ? 0.5
                           : inverse_transform(((*initial_values_)[uj] - lower_bounds_[uj]) /
                                               (upper_bounds_[uj] - lower_bounds_[uj]));
        }

        int lambda = population_size;
        for (int run = 0;; ++run) {
            int fe0 = function_evaluations_;
            Termination reason = run_once(lambda, mean, prng);
            run_terminations_.push_back(std::string(termination_name(reason)) + "|" +
                                        std::to_string(lambda) + "|" +
                                        std::to_string(function_evaluations_ - fe0));
            if (reason == Termination::Budget) return;
            if (reason != Termination::TolXUp) converged_ = true;
            if (run >= restarts) break;

            // IPOP restart: double the population and draw a new mean uniformly in the box.
            restarts_performed_ += 1;
            if (lambda > std::numeric_limits<int>::max() / 2) break;
            lambda *= 2;
            for (int j = 0; j < D; ++j)
                mean[static_cast<std::size_t>(j)] = inverse_transform(prng.next_double());
        }

        if (converged_ && polish && !polish_best_parameter_set(polish_method)) return;
        if (converged_) {
            update_status(OptimizationStatus::Success);
        } else {
            update_status(OptimizationStatus::Failure,
                          std::make_exception_ptr(std::runtime_error(
                              "Every CMA-ES run ended on TolXUp: the step size diverged.")));
        }
    }

   private:
    static constexpr double kMaxStd = 1.0 / 3.0;

    enum class Termination {
        TolFun,
        TolX,
        EqualFunValues,
        NoEffectAxis,
        NoEffectCoord,
        ConditionCov,
        Stagnation,
        TolXUp,
        Budget
    };

    static const char* termination_name(Termination t) {
        switch (t) {
            case Termination::TolFun: return "TolFun";
            case Termination::TolX: return "TolX";
            case Termination::EqualFunValues: return "EqualFunValues";
            case Termination::NoEffectAxis: return "NoEffectAxis";
            case Termination::NoEffectCoord: return "NoEffectCoord";
            case Termination::ConditionCov: return "ConditionCov";
            case Termination::Stagnation: return "Stagnation";
            case Termination::TolXUp: return "TolXUp";
            case Termination::Budget: return "Budget";
        }
        return "Budget";
    }

    // In-place median of values[0..count-1], mirroring C# Statistics.MedianInPlace.
    static double median_in_place(std::vector<double>& values, int count) {
        std::sort(values.begin(), values.begin() + count, corehydro::numerics::nan_safe_less);
        if (std::isnan(values[0])) return std::numeric_limits<double>::quiet_NaN();
        if (count % 2 == 1) return values[static_cast<std::size_t>(count / 2)];
        double lo = values[static_cast<std::size_t>(count / 2 - 1)];
        double hi = values[static_cast<std::size_t>(count / 2)];
        double mid = 0.5 * (lo + hi);
        if (std::isinf(mid) && !std::isinf(lo) && !std::isinf(hi)) mid = 0.5 * lo + 0.5 * hi;
        return mid;
    }

    // Updates B and D from C by decomposing B^T C B with cyclic Jacobi.
    static bool decompose(const std::vector<double>& C, std::vector<double>& B,
                          std::vector<double>& Dd, int n) {
        const std::size_t un = static_cast<std::size_t>(n);
        std::vector<double> CB(un * un, 0.0);
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            for (int j = 0; j < n; ++j) {
                std::size_t uj = static_cast<std::size_t>(j);
                double s = 0.0;
                for (int k = 0; k < n; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    s += C[ui * un + uk] * B[uk * un + uj];
                }
                CB[ui * un + uj] = s;
            }
        }
        linalg::Matrix M(n, n);
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            for (int j = i; j < n; ++j) {
                std::size_t uj = static_cast<std::size_t>(j);
                double s = 0.0;
                for (int k = 0; k < n; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    s += B[uk * un + ui] * CB[uk * un + uj];
                }
                M(i, j) = s;
                M(j, i) = s;
            }
        }
        linalg::EigenValueDecomposition evd(M);
        const auto& V = evd.eigen_vectors();
        const auto& evals = evd.eigen_values();
        for (int i = 0; i < n; ++i) {
            if (!(evals[i] > 0.0)) return false;
        }
        std::vector<double> Bn(un * un, 0.0);
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            for (int j = 0; j < n; ++j) {
                std::size_t uj = static_cast<std::size_t>(j);
                double s = 0.0;
                for (int k = 0; k < n; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    s += B[ui * un + uk] * V(k, j);
                }
                Bn[ui * un + uj] = s;
            }
        }
        B = std::move(Bn);
        for (int i = 0; i < n; ++i) Dd[static_cast<std::size_t>(i)] = std::sqrt(evals[i]);
        return true;
    }

    // Performs one CMA-ES run from the given genotype mean (Hansen 2023 Fig. 6, Table 1, Sect. B.3).
    Termination run_once(int lambda, const std::vector<double>& initial_mean,
                         sampling::MersenneTwister& prng) {
        const int n = number_of_parameters_;
        const std::size_t un = static_cast<std::size_t>(n);
        const std::size_t ulambda = static_cast<std::size_t>(lambda);
        bool cancel = false;

        // Strategy parameters (Table 1).
        std::vector<double> w(ulambda);
        double sum_pos = 0.0, sum_pos2 = 0.0, sum_neg = 0.0, sum_neg2 = 0.0;
        for (int i = 0; i < lambda; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            w[ui] = std::log((lambda + 1) / 2.0) - std::log(static_cast<double>(i + 1));
            if (w[ui] > 0.0) {
                sum_pos += w[ui];
                sum_pos2 += w[ui] * w[ui];
            } else if (w[ui] < 0.0) {
                sum_neg -= w[ui];
                sum_neg2 += w[ui] * w[ui];
            }
        }
        const int mu = lambda / 2;
        const double mueff = sum_pos * sum_pos / sum_pos2;
        const double mueff_neg = sum_neg2 > 0.0 ? sum_neg * sum_neg / sum_neg2 : 0.0;
        const double c1 = 2.0 / ((n + 1.3) * (n + 1.3) + mueff);
        const double cmu = std::min(
            1.0 - c1, 2.0 * (0.25 + mueff + 1.0 / mueff - 2.0) / ((n + 2.0) * (n + 2.0) + mueff));
        const double alpha_mu = 1.0 + c1 / cmu;
        const double alpha_mueff = 1.0 + 2.0 * mueff_neg / (mueff + 2.0);
        const double alpha_pos_def = (1.0 - c1 - cmu) / (n * cmu);
        const double neg_scale = std::min(alpha_mu, std::min(alpha_mueff, alpha_pos_def));
        double sum_w = 0.0;
        for (int i = 0; i < lambda; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            w[ui] = w[ui] >= 0.0 ? w[ui] / sum_pos : neg_scale * w[ui] / sum_neg;
            sum_w += w[ui];
        }
        const double cs = (mueff + 2.0) / (n + mueff + 5.0);
        const double ds =
            1.0 + 2.0 * std::max(0.0, std::sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs;
        const double cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n);
        const double chi_n = std::sqrt(static_cast<double>(n)) *
                             (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
        const double hs_threshold = (1.4 + 2.0 / (n + 1.0)) * chi_n;
        const double sqrt_cs_mueff = std::sqrt(cs * (2.0 - cs) * mueff);
        const double sqrt_cc_mueff = std::sqrt(cc * (2.0 - cc) * mueff);
        const double lazy_gap = static_cast<double>(lambda) / (c1 + cmu) / n / 10.0;

        // Termination settings (Sect. B.3).
        const double sigma0 = initial_step_size;
        const double tol_x = 1E-12 * sigma0;
        const int hist_length = 10 + static_cast<int>(std::ceil(30.0 * n / lambda));
        const double stag_min = 120.0 + 30.0 * n / lambda;

        // State.
        std::vector<double> m = initial_mean;
        double sigma = sigma0;
        std::vector<double> C(un * un, 0.0);
        std::vector<double> B(un * un, 0.0);
        std::vector<double> Dd(un, 1.0);
        for (std::size_t j = 0; j < un; ++j) {
            C[j * un + j] = 1.0;
            B[j * un + j] = 1.0;
        }
        std::vector<double> ps(un, 0.0);
        std::vector<double> pc(un, 0.0);
        double cs_decay = 1.0;

        // Sample buffers.
        std::vector<std::vector<double>> Z(ulambda, std::vector<double>(un, 0.0));
        std::vector<std::vector<double>> Y(ulambda, std::vector<double>(un, 0.0));
        std::vector<double> x(un, 0.0);
        std::vector<double> fit(ulambda, 0.0);
        std::vector<int> idx(ulambda, 0);
        std::vector<double> bdz(un, 0.0);
        std::vector<double> yw(un, 0.0);
        std::vector<double> zw(un, 0.0);
        std::vector<double> wc(ulambda, 0.0);
        std::vector<double> scale(un, 1.0);
        std::vector<double> best_hist(static_cast<std::size_t>(hist_length), 0.0);
        std::vector<double> stag_best;
        std::vector<double> stag_median;
        std::vector<double> scratch(16, 0.0);
        int gen = 0;
        int eigen_eval = function_evaluations_;

        while (true) {
            if (iterations_ >= max_iterations) {
                update_status(OptimizationStatus::MaximumIterationsReached);
                return Termination::Budget;
            }

            // Sample and evaluate the population (Eq. 38-40).
            for (int k = 0; k < lambda; ++k) {
                std::size_t uk = static_cast<std::size_t>(k);
                auto& z = Z[uk];
                auto& y = Y[uk];
                for (std::size_t j = 0; j < un; ++j) {
                    z[j] = distributions::Normal::standard_z(prng.next_double());
                    bdz[j] = Dd[j] * z[j];
                }
                for (std::size_t j = 0; j < un; ++j) {
                    double s = 0.0;
                    for (std::size_t l = 0; l < un; ++l) s += B[j * un + l] * bdz[l];
                    y[j] = s;
                    x[j] = lower_bounds_[j] +
                           (upper_bounds_[j] - lower_bounds_[j]) * transform(m[j] + sigma * s);
                    if (x[j] < lower_bounds_[j])
                        x[j] = lower_bounds_[j];
                    else if (x[j] > upper_bounds_[j])
                        x[j] = upper_bounds_[j];
                }
                fit[uk] = evaluate(x, cancel);
                if (cancel) return Termination::Budget;
            }
            gen += 1;
            iterations_ += 1;

            for (int k = 0; k < lambda; ++k) idx[static_cast<std::size_t>(k)] = k;
            std::sort(idx.begin(), idx.end(), [&fit](int a, int b) {
                double fa = fit[static_cast<std::size_t>(a)];
                double fb = fit[static_cast<std::size_t>(b)];
                if (fa < fb) return true;
                if (fa > fb) return false;
                return a < b;
            });

            // Recombination (Eq. 41-42).
            std::fill(yw.begin(), yw.end(), 0.0);
            std::fill(zw.begin(), zw.end(), 0.0);
            for (int i = 0; i < mu; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                std::size_t id = static_cast<std::size_t>(idx[ui]);
                const auto& y = Y[id];
                const auto& z = Z[id];
                for (std::size_t j = 0; j < un; ++j) {
                    yw[j] += w[ui] * y[j];
                    zw[j] += w[ui] * z[j];
                }
            }
            for (std::size_t j = 0; j < un; ++j) m[j] += sigma * yw[j];

            // Step-size path (Eq. 43), using C^(-1/2) <y>_w = B <z>_w.
            double norm_ps2 = 0.0;
            for (std::size_t j = 0; j < un; ++j) {
                double s = 0.0;
                for (std::size_t l = 0; l < un; ++l) s += B[j * un + l] * zw[l];
                ps[j] = (1.0 - cs) * ps[j] + sqrt_cs_mueff * s;
                norm_ps2 += ps[j] * ps[j];
            }
            double norm_ps = std::sqrt(norm_ps2);
            cs_decay *= (1.0 - cs) * (1.0 - cs);
            bool hsig = norm_ps / std::sqrt(1.0 - cs_decay) < hs_threshold;

            // Covariance path (Eq. 45).
            for (std::size_t j = 0; j < un; ++j)
                pc[j] = (1.0 - cc) * pc[j] + (hsig ? sqrt_cc_mueff * yw[j] : 0.0);

            // Covariance matrix update (Eq. 46-47).
            for (int i = 0; i < lambda; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                wc[ui] = w[ui];
                if (w[ui] < 0.0) {
                    const auto& z = Z[static_cast<std::size_t>(idx[ui])];
                    double z2 = 0.0;
                    for (std::size_t j = 0; j < un; ++j) z2 += z[j] * z[j];
                    wc[ui] = w[ui] * static_cast<double>(n) / z2;
                }
            }
            double delta = hsig ? 0.0 : cc * (2.0 - cc);
            double decay = 1.0 + c1 * delta - c1 - cmu * sum_w;
            for (std::size_t j = 0; j < un; ++j) {
                for (std::size_t l = j; l < un; ++l) {
                    double s = 0.0;
                    for (int i = 0; i < lambda; ++i) {
                        std::size_t ui = static_cast<std::size_t>(i);
                        const auto& y = Y[static_cast<std::size_t>(idx[ui])];
                        s += wc[ui] * y[j] * y[l];
                    }
                    double v = decay * C[j * un + l] + c1 * pc[j] * pc[l] + cmu * s;
                    C[j * un + l] = v;
                    C[l * un + j] = v;
                }
            }

            // Step-size update (Eq. 44).
            sigma *= std::exp(cs / ds * (norm_ps / chi_n - 1.0));

            // Cap coordinate standard deviations at 1/3 of bound range (pycma maxstd_boundrange).
            bool capped = false;
            for (std::size_t j = 0; j < un; ++j) {
                double sd = sigma * std::sqrt(C[j * un + j]);
                scale[j] = sd > kMaxStd ? kMaxStd / sd : 1.0;
                capped = capped || (sd > kMaxStd);
            }
            if (capped) {
                for (std::size_t j = 0; j < un; ++j) {
                    pc[j] *= scale[j];
                    for (std::size_t l = 0; l < un; ++l) C[j * un + l] *= scale[j] * scale[l];
                }
            }

            // Lazy eigendecomposition (Sect. B.2), and immediately after a cap.
            bool condition_stop = false;
            if (capped || static_cast<double>(function_evaluations_ - eigen_eval) > lazy_gap) {
                eigen_eval = function_evaluations_;
                condition_stop = !decompose(C, B, Dd, n);
            }

            // Termination criteria (Sect. B.3).
            double f_best = fit[static_cast<std::size_t>(idx[0])];
            double f_median = fit[static_cast<std::size_t>(idx[static_cast<std::size_t>(lambda / 2)])];
            best_hist[static_cast<std::size_t>((gen - 1) % hist_length)] = f_best;
            stag_best.push_back(f_best);
            stag_median.push_back(f_median);

            if (gen >= hist_length) {
                double h_min = std::numeric_limits<double>::infinity();
                double h_max = -std::numeric_limits<double>::infinity();
                for (int i = 0; i < hist_length; ++i) {
                    h_min = std::min(h_min, best_hist[static_cast<std::size_t>(i)]);
                    h_max = std::max(h_max, best_hist[static_cast<std::size_t>(i)]);
                }
                if (h_max - h_min == 0.0) return Termination::EqualFunValues;
                h_min = std::min(h_min, fit[static_cast<std::size_t>(idx[0])]);
                h_max = std::max(h_max, fit[static_cast<std::size_t>(idx[ulambda - 1])]);
                if (h_max - h_min < absolute_tolerance + relative_tolerance * std::fabs(f_best))
                    return Termination::TolFun;
            }

            bool small_x = true;
            for (std::size_t j = 0; j < un && small_x; ++j)
                small_x = sigma * std::sqrt(C[j * un + j]) < tol_x && sigma * std::fabs(pc[j]) < tol_x;
            if (small_x) return Termination::TolX;

            std::size_t axis = static_cast<std::size_t>((gen - 1) % n);
            bool no_effect = true;
            for (std::size_t j = 0; j < un && no_effect; ++j)
                no_effect = m[j] == m[j] + 0.1 * sigma * Dd[axis] * B[j * un + axis];
            if (no_effect) return Termination::NoEffectAxis;

            for (std::size_t j = 0; j < un; ++j) {
                if (m[j] == m[j] + 0.2 * sigma * std::sqrt(C[j * un + j]))
                    return Termination::NoEffectCoord;
            }

            double d_min = std::numeric_limits<double>::infinity();
            double d_max = 0.0;
            for (std::size_t j = 0; j < un; ++j) {
                d_min = std::min(d_min, Dd[j]);
                d_max = std::max(d_max, Dd[j]);
            }
            if (condition_stop || d_max * d_max > 1E14 * d_min * d_min)
                return Termination::ConditionCov;

            if (static_cast<double>(stag_best.size()) >= stag_min) {
                int window = static_cast<int>(std::min(
                    20000.0, std::max(stag_min, 0.2 * static_cast<double>(stag_best.size()))));
                int part = std::max(1, static_cast<int>(0.3 * window));
                if (static_cast<int>(scratch.size()) < part)
                    scratch.resize(static_cast<std::size_t>(2 * part));
                std::size_t start = stag_best.size() - static_cast<std::size_t>(window);
                std::size_t upart = static_cast<std::size_t>(part);
                std::copy_n(stag_best.begin() + static_cast<std::ptrdiff_t>(stag_best.size() - upart),
                            upart, scratch.begin());
                double recent_best = median_in_place(scratch, part);
                std::copy_n(stag_best.begin() + static_cast<std::ptrdiff_t>(start), upart,
                            scratch.begin());
                if (!(recent_best < median_in_place(scratch, part))) {
                    std::copy_n(
                        stag_median.begin() + static_cast<std::ptrdiff_t>(stag_median.size() - upart),
                        upart, scratch.begin());
                    double recent_median = median_in_place(scratch, part);
                    std::copy_n(stag_median.begin() + static_cast<std::ptrdiff_t>(start), upart,
                                scratch.begin());
                    if (!(recent_median < median_in_place(scratch, part)))
                        return Termination::Stagnation;
                }
            }

            if (sigma * d_max > 1E4 * sigma0) return Termination::TolXUp;
        }
    }

    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;
    std::optional<std::vector<double>> initial_values_;
    int restarts_performed_ = 0;
    std::vector<std::string> run_terminations_;
    bool converged_ = false;
};

}  // namespace corehydro::numerics::math::optimization
