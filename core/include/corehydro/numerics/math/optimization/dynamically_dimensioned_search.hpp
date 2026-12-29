// ported from: Numerics/Mathematics/Optimization/Global/DynamicallyDimensionedSearch.cs @ f97fb00
//
// Dynamically Dimensioned Search (DDS) global optimizer (Tolson & Shoemaker, 2007): a greedy,
// single-solution search scaled to a planned evaluation budget `m`, starting global and becoming
// local as budget is spent by perturbing each coordinate with probability P(i) = 1 - ln(i)/ln(m)
// using Gaussian perturbations and fully reflective boundaries.
//
// Reference:
// - Tolson, B. A., and C. A. Shoemaker (2007), "Dynamically dimensioned search algorithm for
//   computationally efficient watershed model calibration", Water Resources Research, 43, W01413,
//   doi:10.1029/2005WR004723.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer_polish.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"

namespace corehydro::numerics::math::optimization {

class DynamicallyDimensionedSearch : public Optimizer {
   public:
    // Construct a new DDS optimization method that starts from the best of M = max(5, floor(0.005*m))
    // uniform random solutions.
    DynamicallyDimensionedSearch(Objective objective_function, int number_of_parameters,
                                 std::vector<double> lower_bounds,
                                 std::vector<double> upper_bounds)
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
    }

    // Construct a new DDS optimization method that starts from a given point within the bounds.
    DynamicallyDimensionedSearch(Objective objective_function, int number_of_parameters,
                                 std::vector<double> initial_values,
                                 std::vector<double> lower_bounds,
                                 std::vector<double> upper_bounds)
        : DynamicallyDimensionedSearch(std::move(objective_function), number_of_parameters,
                                       std::move(lower_bounds), std::move(upper_bounds)) {
        if (static_cast<int>(initial_values.size()) != number_of_parameters) {
            throw ArgumentException(
                "The initial values must be the same length as the number of parameters.");
        }
        for (int i = 0; i < number_of_parameters; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (std::isnan(initial_values[ui]) || initial_values[ui] < lower_bounds_[ui] ||
                initial_values[ui] > upper_bounds_[ui]) {
                throw ArgumentException(
                    "The initial values must be between the upper and lower bounds.");
            }
        }
        initial_values_ = std::move(initial_values);
    }

    // An array of lower bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& lower_bounds() const { return lower_bounds_; }

    // An array of upper bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& upper_bounds() const { return upper_bounds_; }

    // The initial solution, or std::nullopt when starting from the best of a uniform random sample.
    const std::optional<std::vector<double>>& initial_values() const { return initial_values_; }

    // Determines whether the best point is refined by a local search when the global search ends.
    // Default = false.
    bool polish = false;

    // The local method used to polish: BFGS, NelderMead, or Powell. Default = NelderMead.
    LocalMethod polish_method = LocalMethod::NelderMead;

    // The pseudo random number generator (PRNG) seed. Default = 12345.
    int prng_seed = 12345;

    // The planned number of objective function evaluations m, including initial evaluations.
    // Must be at least 10. Default = 1000.
    int evaluation_budget = 1000;

    // The neighborhood perturbation size r in (0, 1]. Default = 0.2 (Tolson and Shoemaker, 2007).
    double perturbation_size = 0.2;

    // Applies the reflecting boundary rule of Step 4 in Figure 1 of Tolson and Shoemaker (2007).
    static double reflect(double value, double lower_bound, double upper_bound) {
        if (value < lower_bound) {
            value = lower_bound + (lower_bound - value);
            if (value > upper_bound) value = lower_bound;
        } else if (value > upper_bound) {
            value = upper_bound - (value - upper_bound);
            if (value < lower_bound) value = upper_bound;
        }
        return value;
    }

   protected:
    const std::vector<double>& parameter_lower_bounds() const override { return lower_bounds_; }
    const std::vector<double>& parameter_upper_bounds() const override { return upper_bounds_; }

    void optimize() override {
        if (polish) validate_polish_method(polish_method);
        if (evaluation_budget < 10)
            throw ArgumentException("The evaluation budget must be at least 10.");
        if (std::isnan(perturbation_size) || perturbation_size <= 0.0 || perturbation_size > 1.0)
            throw ArgumentException(
                "The perturbation size must be greater than 0 and less than or equal to 1.");

        const int D = number_of_parameters_;
        const std::size_t uD = static_cast<std::size_t>(D);
        const int m = evaluation_budget;
        bool cancel = false;
        sampling::MersenneTwister prng(static_cast<std::uint32_t>(prng_seed));
        std::vector<double> x_best(uD, 0.0);
        std::vector<double> x_new(uD, 0.0);
        double f_best = std::numeric_limits<double>::infinity();
        int count = 0;

        // Steps 1 and 2. Start from the initial solution, or the best of M uniform random points.
        if (initial_values_.has_value()) {
            x_best = *initial_values_;
            f_best = evaluate(x_best, cancel);
            count = 1;
            if (cancel) return;
        } else {
            int M = std::max(5, static_cast<int>(std::floor(0.005 * m)));
            for (int i = 0; i < M; ++i) {
                for (std::size_t j = 0; j < uD; ++j)
                    x_new[j] = lower_bounds_[j] +
                               (upper_bounds_[j] - lower_bounds_[j]) * prng.next_double();
                double fitness = evaluate(x_new, cancel);
                count += 1;
                if (cancel) return;
                if (i == 0 || fitness <= f_best) {
                    f_best = fitness;
                    x_best = x_new;
                }
            }
        }

        // Each variable's perturbation standard deviation, and the neighborhood selection flags.
        std::vector<double> sigma(uD);
        for (std::size_t j = 0; j < uD; ++j)
            sigma[j] = perturbation_size * (upper_bounds_[j] - lower_bounds_[j]);
        std::vector<bool> selected(uD, false);
        const double log_m = std::log(static_cast<double>(m));

        while (count < m) {
            if (iterations_ >= max_iterations) {
                if (polish && !polish_best_parameter_set(polish_method)) return;
                update_status(OptimizationStatus::MaximumIterationsReached);
                return;
            }

            // Step 3. Select the neighborhood with probability P(i) = 1 - ln(i) / ln(m).
            double P = 1.0 - std::log(static_cast<double>(count)) / log_m;
            int J = 0;
            for (std::size_t j = 0; j < uD; ++j) {
                selected[j] = prng.next_double() < P;
                if (selected[j]) J += 1;
            }
            if (J == 0) selected[static_cast<std::size_t>(prng.next(0, D))] = true;

            // Step 4. Perturb selected variables of the best solution, reflecting at the bounds.
            for (std::size_t j = 0; j < uD; ++j) {
                if (!selected[j]) {
                    x_new[j] = x_best[j];
                    continue;
                }
                x_new[j] = reflect(
                    x_best[j] + sigma[j] * distributions::Normal::standard_z(prng.next_double()),
                    lower_bounds_[j], upper_bounds_[j]);
            }

            // Step 5. Greedy acceptance.
            double fitness = evaluate(x_new, cancel);
            count += 1;
            iterations_ += 1;
            if (cancel) return;
            if (fitness <= f_best) {
                f_best = fitness;
                x_best = x_new;
            }
        }

        // Step 6. The planned budget is spent, which is the natural end of the search.
        if (polish && !polish_best_parameter_set(polish_method)) return;
        update_status(OptimizationStatus::Success);
    }

   private:
    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;
    std::optional<std::vector<double>> initial_values_;
};

}  // namespace corehydro::numerics::math::optimization
