// ported from: Numerics/Functions/UnivariateFunctionExtensions.cs @ f97fb00
//
// Vector overloads of the IUnivariateFunction members: function and inverse_function. Each calls
// the scalar member once per element in order, matching the scalar bits identically.
#pragma once

#include <cstddef>
#include <vector>

#include "corehydro/numerics/functions/i_univariate_function.hpp"

namespace corehydro::numerics::functions {

// Returns the function evaluated at each x-value.
inline std::vector<double> function(const IUnivariateFunction& fn, const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) result[i] = fn.function(x[i]);
    return result;
}

// Returns the inverse function evaluated at each y-value.
inline std::vector<double> inverse_function(const IUnivariateFunction& fn,
                                            const std::vector<double>& y) {
    std::vector<double> result(y.size());
    for (std::size_t i = 0; i < y.size(); ++i) result[i] = fn.inverse_function(y[i]);
    return result;
}

}  // namespace corehydro::numerics::functions
