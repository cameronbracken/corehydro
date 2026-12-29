// ported from: RMC-BestFit/src/RMC.BestFit/Estimation/CovarianceComputationStatus.cs @ 0d478ef
//
// Describes the outcome of the most recent covariance computation on an estimator.
// Distinguishes a usable covariance matrix from numerical failure and records when
// positive-definite regularization changed the computed matrix.
#pragma once

namespace corehydro::estimation {

enum class CovarianceComputationStatus {
    // No covariance computation has been attempted for the current estimator state.
    NotComputed = 0,

    // A finite covariance matrix with positive diagonal variances was computed.
    Available = 1,

    // A usable covariance matrix was produced after positive-definite regularization.
    Regularized = 2,

    // Covariance computation failed or produced a non-finite or degenerate result.
    Failed = 3,
};

}  // namespace corehydro::estimation
