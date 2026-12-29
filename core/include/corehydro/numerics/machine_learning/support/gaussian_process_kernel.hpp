// ported from: Numerics/Machine Learning/Support/GaussianProcessKernel.cs @ f97fb00
//
// Stationary covariance functions and mean functions for GaussianProcessRegression, plus the
// internal CovarianceForm enum (adding Spherical for Kriging).
#pragma once

namespace corehydro::numerics::machine_learning {

// Stationary covariance functions for GaussianProcessRegression.
//
// Each covariance is k(x, x') = sigma_f^2 * rho(r) with scaled distance
// r = sqrt(sum_j (x_j - x'_j)^2 / ell_j^2), where length scales ell_j are shared or set per
// feature (automatic relevance determination). Forms match Rasmussen & Williams (2006) Section 4.2
// and scikit-learn's RBF / Matern kernels.
enum class GaussianProcessKernel {
    // Squared exponential (RBF): rho(r) = exp(-r^2 / 2). Infinitely differentiable.
    SquaredExponential,

    // Matern with nu = 3/2: rho(r) = (1 + sqrt(3) * r) * exp(-sqrt(3) * r). Once differentiable.
    Matern32,

    // Matern with nu = 5/2: rho(r) = (1 + sqrt(5) * r + 5 * r^2 / 3) * exp(-sqrt(5) * r).
    // Twice differentiable.
    Matern52,

    // Exponential (Matern with nu = 1/2): rho(r) = exp(-r). Continuous, not differentiable.
    Exponential
};

// Mean functions for GaussianProcessRegression.
//
// A nonzero mean is a linear combination of basis functions whose coefficients are estimated by
// generalized least squares for the current covariance, as in universal kriging.
enum class GaussianProcessMean {
    // Zero mean.
    Zero,

    // Unknown constant mean, estimated by generalized least squares.
    Constant,

    // Mean linear in the features, beta_0 + sum_j beta_j * x_j, estimated by GLS.
    Linear
};

namespace detail {

// Covariance forms used internally, including Spherical (available only to Kriging).
enum class CovarianceForm {
    SquaredExponential,
    Matern32,
    Matern52,
    Exponential,
    Spherical
};

}  // namespace detail

}  // namespace corehydro::numerics::machine_learning
