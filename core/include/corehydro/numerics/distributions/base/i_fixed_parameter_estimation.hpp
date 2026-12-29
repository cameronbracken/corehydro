// ported from: Numerics/Distributions/Univariate/Parameter Estimation/IFixedParameterEstimation.cs @ f97fb00
//
// Capability interface: distribution parameter estimation with some parameters held at known
// values (finite entry = fixed parameter; NaN = parameter to estimate). Extends IEstimation so
// families supporting fixed-parameter fits remain queryable as IEstimation as well.
#pragma once
#include <vector>

#include "corehydro/numerics/distributions/base/i_estimation.hpp"

namespace corehydro::numerics::distributions {

class IFixedParameterEstimation : public IEstimation {
   public:
    ~IFixedParameterEstimation() override = default;
    using IEstimation::estimate;
    virtual void estimate(const std::vector<double>& sample, ParameterEstimationMethod method,
                          const std::vector<double>& fixed_parameters) = 0;
};

}  // namespace corehydro::numerics::distributions
