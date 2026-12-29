// ported from: RMC-BestFit/src/RMC.BestFit/Analyses/Support/GoodnessOfFitGuards.cs @ 0d478ef
//
// Shared guard that reports RMSE for a fitted univariate distribution only when the residual
// degrees of freedom are positive (`values.size() > distribution.number_of_parameters()`).
// Otherwise returns quiet NaN instead of throwing `std::out_of_range` out of
// `GoodnessOfFit::rmse`. Mismatched vector lengths still propagate `std::invalid_argument`
// when `values.size() > distribution.number_of_parameters()`.
#pragma once

#include <limits>
#include <vector>

#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"

namespace corehydro::analyses {

struct GoodnessOfFitGuards {
    static double rmse_or_nan(
        const std::vector<double>& values,
        const std::vector<double>& plotting_positions,
        const corehydro::numerics::distributions::UnivariateDistributionBase& distribution) {
        return static_cast<int>(values.size()) > distribution.number_of_parameters()
                   ? corehydro::numerics::data::GoodnessOfFit::rmse(values, plotting_positions,
                                                                    distribution)
                   : std::numeric_limits<double>::quiet_NaN();
    }
};

}  // namespace corehydro::analyses
