// ported from: Numerics/Machine Learning/Support/VariogramModel.cs @ f97fb00
//
// Isotropic variogram models and kriging variants for Kriging.
#pragma once

namespace corehydro::numerics::machine_learning {

// Isotropic variogram models for Kriging.
//
// Each model has semivariance gamma(h) = c0 + c * (1 - rho(h)) for h > 0 and gamma(0) = 0, with
// nugget c0, partial sill c, and range parameter a (following gstat::vgm conventions; Isaaks &
// Srivastava 1989 practical ranges are 3a for Exponential and sqrt(3) * a for Gaussian).
enum class VariogramModel {
    // Spherical: rho(h) = 1 - 1.5 * (h/a) + 0.5 * (h/a)^3 for h < a and 0 beyond.
    // Valid in up to three dimensions.
    Spherical,

    // Exponential: rho(h) = exp(-h / a).
    Exponential,

    // Gaussian: rho(h) = exp(-(h / a)^2).
    Gaussian
};

// Kriging variants, distinguished by their treatment of the mean.
enum class KrigingType {
    // Simple kriging: the mean is a known constant.
    Simple,

    // Ordinary kriging: the mean is an unknown constant.
    Ordinary,

    // Universal kriging: the mean is an unknown linear function of the coordinates.
    Universal
};

}  // namespace corehydro::numerics::machine_learning
