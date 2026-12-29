// ported from: Numerics/Mathematics/Optimization/Global/SimulatedAnnealing.cs @ f97fb00
//
// The adaptive simulated annealing global optimizer (Corana et al., "Minimizing Multimodal
// Functions of Continuous Variables with 'Simulated Annealing' Algorithm", 1987). Each outer
// iteration cools the temperature once, then runs TemperatureCycles x UpdateCycles sweeps of
// single-coordinate random moves accepted by the Metropolis criterion, adapting the per-coordinate
// step size toward a 50% acceptance rate after every temperature cycle.
//
// v2.3.0 sync (@ f97fb00):
// - Implements the `tolerance_steps` (default 20) convergence check: stops with
//   `OptimizationStatus::Success` when best fitness has converged (via `check_convergence`) over
//   the last `tolerance_steps` successive temperature reductions.
// - Adds `polish` (default `true`!) and `polish_method` (default `LocalMethod::NelderMead`),
//   refining the best point on both convergence and `max_iterations` exits.
// - Builds coordinate proposals in place (`xp[m] = x[m] + (m == k ? 1.0 : 0.0) * v[k] * step`)
//   matching C#'s allocation-free inner loop.
//
// Transcription hazards:
//
// 1. The out-of-bounds `continue` skips the proposal WITHOUT evaluating it -- so a rejected-by-
//    bounds move costs no function evaluation and, critically, consumes no further PRNG draw for
//    that coordinate. Moving the bounds check after the evaluation, or repairing the parameter
//    instead of skipping it, would change both the evaluation count and the random stream.
//
// 2. The Metropolis test short-circuits: `df < 0 || prng.NextDouble() < Math.Exp(-df / T)`. An
//    improving move therefore does NOT consume a uniform draw. C++'s `||` short-circuits
//    identically, so the expression is transcribed verbatim rather than split into statements.
//
// 3. At the end of every outer iteration the current point is RESET to the best point found so
//    far (`x = BestParameterSet.Values; fx = BestParameterSet.Fitness;`), which is what makes
//    this "adaptive" rather than a plain annealing walk.
//
// 4. Corana step-size update. `rate = (double)acceptances[j] / UpdateCycles` deliberately divides
//    by UpdateCycles and not by UpdateCycles * D, so the "rate" can exceed 1; the acceptance
//    counters are then zeroed after every temperature cycle. Both are preserved as written.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer_polish.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"

namespace corehydro::numerics::math::optimization {

class SimulatedAnnealing : public Optimizer {
   public:
    // Construct a new simulated annealing optimization method.
    //   objective_function:   the objective function to evaluate.
    //   number_of_parameters: the number of parameters in the objective function.
    //   lower_bounds:         an array of lower bounds (inclusive) of the interval containing the
    //                         optimal point.
    //   upper_bounds:         an array of upper bounds (inclusive) of the interval containing the
    //                         optimal point.
    SimulatedAnnealing(Objective objective_function, int number_of_parameters,
                       std::vector<double> lower_bounds, std::vector<double> upper_bounds)
        : Optimizer(std::move(objective_function), number_of_parameters),
          lower_bounds_(std::move(lower_bounds)),
          upper_bounds_(std::move(upper_bounds)) {
        // Check if the length of the lower and upper bounds equal the number of parameters
        if (static_cast<int>(lower_bounds_.size()) != number_of_parameters_ ||
            static_cast<int>(upper_bounds_.size()) != number_of_parameters_) {
            throw ArgumentException(
                "The lower and upper bounds must be the same length as the number of parameters.");
        }
        // Check if the lower bounds are less than the upper bounds
        for (std::size_t i = 0; i < lower_bounds_.size(); ++i) {
            if (upper_bounds_[i] <= lower_bounds_[i])
                throw ArgumentException("The upper bound cannot be less than or equal to the lower bound.");
        }
    }

    // An array of lower bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& lower_bounds() const { return lower_bounds_; }

    // An array of upper bounds (inclusive) of the interval containing the optimal point.
    const std::vector<double>& upper_bounds() const { return upper_bounds_; }

    // Determines whether the best point is refined by a local search when the global search ends.
    // Default = true.
    bool polish = true;

    // The local method used to polish: BFGS, NelderMead, or Powell. Default = NelderMead.
    LocalMethod polish_method = LocalMethod::NelderMead;

    // The pseudo random number generator (PRNG) seed.
    int prng_seed = 12345;

    // The initial temperature at the start of the algorithm. Default = 10.
    double initial_temperature = 10;

    // The minimum temperature allowable. The temperature will be held constant when it reaches
    // this point.
    double min_temperature = 0.1;

    // The cooling rate for the annealing schedule. Default = 0.95.
    double cooling_rate = 0.95;

    // The number of cycles before updating the step size. Default = 10.
    // (C#'s doc comment says 10; the initializer says 4. Both are transcribed as-is.)
    int update_cycles = 4;

    // The number of cycles before reducing the temperature. 10.
    int temperature_cycles = 10;

    // The number of successive temperature reductions to test for termination. Default = 20.
    // The search stops with Success when best fitness has converged over this many successive
    // temperature reductions, and then polishes if `polish` is true.
    int tolerance_steps = 20;

   protected:
    const std::vector<double>& parameter_lower_bounds() const override { return lower_bounds_; }
    const std::vector<double>& parameter_upper_bounds() const override { return upper_bounds_; }

    void optimize() override {
        if (polish) validate_polish_method(polish_method);
        int i, j, k, D = number_of_parameters_;

        // Validate. (The initial-temperature check compares against 1 while its message says
        // "greater than 0"; transcribed as written.)
        if (initial_temperature < 1)
            throw ArgumentException("The initial temperature must be greater than 0.");
        if (update_cycles < 4)
            throw ArgumentException(
                "The number of cycles before updating the step size must be at least 4.");
        if (temperature_cycles < 4)
            throw ArgumentException(
                "The number of cycles before reducing the temperature must be at least 4.");
        if (tolerance_steps < 4)
            throw ArgumentException("The number of tolerance steps must be greater than 3.");

        // Setup variables
        double T = initial_temperature;
        bool cancel = false;
        auto x = linalg::Vector(D);
        auto xp = linalg::Vector(D);
        std::vector<double> trial(static_cast<std::size_t>(D));
        std::vector<double> fitness;
        sampling::MersenneTwister prng(static_cast<std::uint32_t>(prng_seed));

        // Initial evaluation
        for (j = 0; j < D; j++)
            x[j] = 0.5 * (lower_bounds_[static_cast<std::size_t>(j)] +
                          upper_bounds_[static_cast<std::size_t>(j)]);
        std::vector<double> xa = x.to_array();
        double fx = evaluate(xa, cancel);
        double fxp, df;

        // variables for corona update
        std::vector<int> acceptances(static_cast<std::size_t>(D), 0);
        std::vector<double> v(static_cast<std::size_t>(D));
        std::vector<double> c(static_cast<std::size_t>(D));
        for (j = 0; j < D; ++j) {
            v[static_cast<std::size_t>(j)] = 1.0 / initial_temperature;
            c[static_cast<std::size_t>(j)] = 2.0;
        }

        // Perform adaptive simulated annealing
        while (iterations_ < max_iterations) {
            // Reduce temperature
            T *= cooling_rate;
            T = std::max(min_temperature, T);

            for (i = 1; i <= temperature_cycles; i++) {
                for (j = 1; j <= update_cycles; j++) {
                    // Perform a cycle of random moves, each along one coordinate direction.
                    // Accept or reject each point according to the Metropolis criterion.
                    // Record the optimum point reached so far.
                    for (k = 0; k < D; k++) {
                        std::size_t kk = static_cast<std::size_t>(k);

                        // Create the proposal x + e_k * v[k] * u in place, element by element.
                        double step = prng.next_double() * 2.0 - 1.0;
                        for (int m = 0; m < D; ++m)
                            xp[m] = x[m] + (m == k ? 1.0 : 0.0) * v[kk] * step;

                        // If XP is out of bounds, continue (see transcription hazard 1)
                        if (xp[k] < lower_bounds_[kk] || xp[k] > upper_bounds_[kk]) continue;

                        // Evaluate proposal vector (the objective gets its own copy)
                        for (int m = 0; m < D; ++m) trial[static_cast<std::size_t>(m)] = xp[m];
                        fxp = evaluate(trial, cancel);
                        if (cancel) return;
                        df = fxp - fx;

                        // Metropolis rule (short-circuiting -- see transcription hazard 2)
                        if (df < 0 || prng.next_double() < std::exp(-df / T)) {
                            // Accept proposal
                            acceptances[kk] += 1;
                            x = xp;
                            fx = fxp;
                        }
                    }
                }

                // Do Corana et al. update
                // Goal is to keep the acceptance rate near 50%
                for (j = 0; j < D; j++) {
                    std::size_t jj = static_cast<std::size_t>(j);
                    // Get acceptance rate
                    double rate = static_cast<double>(acceptances[jj]) / update_cycles;
                    if (rate > 0.6) {
                        v[jj] *= 1.0 + c[jj] * (rate - 0.6) / 0.4;
                    } else if (rate < 0.4) {
                        v[jj] /= 1.0 + c[jj] * (0.4 - rate) / 0.4;
                    }
                }
                std::fill(acceptances.begin(), acceptances.end(), 0);
            }

            iterations_ += 1;

            // Stop when the best value has not changed, within the tolerances, over the last
            // tolerance_steps temperature reductions, then polish the best point.
            fitness.push_back(best_parameter_set_.fitness);
            if (static_cast<int>(fitness.size()) > tolerance_steps) {
                bool stalled = true;
                for (int u = 1; u <= tolerance_steps && stalled; ++u) {
                    stalled = check_convergence(
                        fitness[fitness.size() - 1 - static_cast<std::size_t>(u)],
                        best_parameter_set_.fitness);
                }
                if (stalled) {
                    if (polish && !polish_best_parameter_set(polish_method)) return;
                    update_status(OptimizationStatus::Success);
                    return;
                }
            }

            // Set current point to the optimum.
            x = linalg::Vector(best_parameter_set_.values);
            fx = best_parameter_set_.fitness;
        }

        // Reaching this point means the maximum iterations were reached.
        if (polish && !polish_best_parameter_set(polish_method)) return;
        update_status(OptimizationStatus::MaximumIterationsReached);
    }

   private:
    std::vector<double> lower_bounds_;
    std::vector<double> upper_bounds_;
};

}  // namespace corehydro::numerics::math::optimization
