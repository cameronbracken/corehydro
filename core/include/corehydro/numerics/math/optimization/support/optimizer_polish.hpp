// ported from: Numerics/Mathematics/Optimization/Support/Optimizer.cs @ f97fb00
//   (Optimizer.PolishBestParameterSet)
//
// Out-of-class inline definition of `Optimizer::polish_best_parameter_set(LocalMethod)`.
// Lives in a separate header included by global optimizers that support polishing
// (DifferentialEvolution, ParticleSwarm, ShuffledComplexEvolution, SimulatedAnnealing,
// CMAES, DynamicallyDimensionedSearch) to avoid circular `#include` between `optimizer.hpp`
// and the concrete local optimizer headers (`bfgs.hpp`, `powell.hpp`, `nelder_mead_solver.hpp`).
#pragma once
#include <memory>
#include <vector>

#include "corehydro/numerics/math/optimization/bfgs.hpp"
#include "corehydro/numerics/math/optimization/powell.hpp"
#include "corehydro/numerics/math/optimization/support/nelder_mead_solver.hpp"
#include "corehydro/numerics/math/optimization/support/optimizer.hpp"

namespace corehydro::numerics::math::optimization {

inline bool Optimizer::polish_best_parameter_set(LocalMethod method) {
    validate_polish_method(method);
    const long long remaining = static_cast<long long>(max_function_evaluations) -
                                static_cast<long long>(function_evaluations_);
    if (remaining < 10) return function_evaluations_ < max_function_evaluations;

    const auto& lower = parameter_lower_bounds();
    const auto& upper = parameter_upper_bounds();
    if (best_parameter_set_.values.empty() ||
        static_cast<int>(lower.size()) != number_of_parameters_ ||
        static_cast<int>(upper.size()) != number_of_parameters_) {
        return function_evaluations_ < max_function_evaluations;
    }

    std::vector<double> start(static_cast<std::size_t>(number_of_parameters_));
    for (int i = 0; i < number_of_parameters_; ++i) {
        std::size_t ui = static_cast<std::size_t>(i);
        start[ui] = repair_parameter(best_parameter_set_.values[ui], lower[ui], upper[ui]);
    }

    bool local_cancel = false;
    Objective objective = [this, &local_cancel](std::vector<double>& x) {
        return evaluate(x, local_cancel);
    };

    std::unique_ptr<Optimizer> solver;
    if (method == LocalMethod::BFGS) {
        solver = std::make_unique<BFGS>(objective, number_of_parameters_, start, lower, upper);
    } else if (method == LocalMethod::NelderMead) {
        solver = std::make_unique<NelderMeadSolver>(objective, number_of_parameters_, start, lower,
                                                    upper);
    } else {
        solver = std::make_unique<Powell>(objective, number_of_parameters_, start, lower, upper);
    }
    solver->relative_tolerance = relative_tolerance;
    solver->absolute_tolerance = absolute_tolerance;
    solver->max_function_evaluations = static_cast<int>(remaining);
    solver->record_traces = false;
    solver->compute_hessian = false;
    // An exception from the objective propagates as it would from the global search; reaching the
    // local limits never throws and leaves the global search's status unchanged.
    solver->report_failure = report_failure;
    solver->minimize();
    return !local_cancel && function_evaluations_ < max_function_evaluations;
}

}  // namespace corehydro::numerics::math::optimization
