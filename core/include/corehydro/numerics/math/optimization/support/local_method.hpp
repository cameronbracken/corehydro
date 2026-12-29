// ported from: Numerics/Mathematics/Optimization/Support/LocalMethod.cs @ f97fb00
//
// The enumeration of local optimization methods for use in global optimizers. All six
// C# members are ported in the C# declaration order; MultiStart and MLSL construct the
// BFGS / NelderMead / Powell / LBFGSB branches (ADAM and GradientDescent throw
// "Unsupported local method" there, exactly as upstream). Optimizer::polish_best_parameter_set
// supports BFGS, NelderMead, and Powell.
#pragma once

namespace corehydro::numerics::math::optimization {

enum class LocalMethod {
    // The Adaptive Movement (Adam) optimization algorithm.
    ADAM,
    // The Broyden-Fletcher-Goldfarb-Shanno (BFGS) algorithm.
    BFGS,
    // The Gradient Descent algorithm.
    GradientDescent,
    // The Nelder-Mead downhill simplex algorithm.
    NelderMead,
    // The Powell optimization algorithm.
    Powell,
    // The limited-memory BFGS algorithm for bound-constrained optimization (L-BFGS-B).
    // Supported as the local search of MultiStart and MLSL.
    LBFGSB
};

}  // namespace corehydro::numerics::math::optimization
