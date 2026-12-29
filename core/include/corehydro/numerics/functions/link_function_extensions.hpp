// ported from: Numerics/Functions/Link Functions/LinkFunctionExtensions.cs @ f97fb00
//
// Vector overloads of the ILinkFunction members: link, inverse_link, and d_link. Each calls the
// scalar member once per element in order, matching the scalar bits identically.
#pragma once

#include <cstddef>
#include <vector>

#include "corehydro/numerics/functions/i_link_function.hpp"

namespace corehydro::numerics::functions {

// Evaluates the link function at each real-space value.
inline std::vector<double> link(const ILinkFunction& fn, const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) result[i] = fn.link(x[i]);
    return result;
}

// Evaluates the inverse link function at each link-space value.
inline std::vector<double> inverse_link(const ILinkFunction& fn, const std::vector<double>& eta) {
    std::vector<double> result(eta.size());
    for (std::size_t i = 0; i < eta.size(); ++i) result[i] = fn.inverse_link(eta[i]);
    return result;
}

// Evaluates the derivative of the link function at each real-space value.
inline std::vector<double> d_link(const ILinkFunction& fn, const std::vector<double>& x) {
    std::vector<double> result(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) result[i] = fn.d_link(x[i]);
    return result;
}

}  // namespace corehydro::numerics::functions
