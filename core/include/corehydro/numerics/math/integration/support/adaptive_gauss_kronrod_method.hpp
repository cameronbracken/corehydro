// ported from: Numerics/Mathematics/Integration/Support/AdaptiveGaussKronrodMethod.cs @ f97fb00
//
// Adaptive strategies available to AdaptiveGaussKronrod:
//   - LocalBisection (default): recursive local bisection accepting an interval when its
//     Kronrod-Gauss difference meets the tolerance scaled by its share of the range.
//   - Qags: QUADPACK QAGS (DQAGSE + Wynn epsilon DQELG), suited to endpoint singularities and
//     integrands where local bisection fails to converge.
#pragma once

namespace corehydro::numerics::math::integration {

enum class AdaptiveGaussKronrodMethod {
    LocalBisection,
    Qags
};

}  // namespace corehydro::numerics::math::integration
