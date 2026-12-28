// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `probability` group's `joint` dispatch arm. `numerics/data/probability.hpp` offers
// two families: `joint_probability(probabilities, DependencyType)` over a plain probability
// vector, and the indicator form `joint_probability(probabilities, indicators,
// correlation_matrix*, DependencyType)` -- which, given a non-null correlation matrix and the
// default CorrelationMatrix dependency, routes to `joint_probability_hpcm` (Haden Smith's
// modification of Pandey's Product of Conditional Marginals). `indicators` present in `data`
// selects the second form; `correlation` present too (in addition to `indicators`) supplies the
// matrix that exercises the HPCM path. There is no `*_exceedance_*` family in the ported header.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/probability.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

inline ToolboxResult run_probability(const std::string& method,
                                     const std::vector<std::vector<double>>& data,
                                     const JsonValue& options) {
    namespace nd = numerics::data::probability;
    const std::vector<double>& p = data_at(data, 0, "probability", method);
    if (method == "union_single_factor") {
        return scalar(nd::union_single_factor(p, options.at("rho").as_double(),
                                              options.value_or("relative_tolerance", 1e-8)));
    }
    if (method == "single_factor_conditional") {
        std::vector<double> conditional(p.size());
        nd::single_factor_conditional_probabilities(
            p, options.at("rho").as_double(), options.at("z").as_double(), conditional);
        ToolboxResult r;
        r.values = std::move(conditional);
        return r;
    }
    if (method != "joint") throw std::runtime_error("unknown probability method: " + method);

    std::string dep = options.value_or("dependency", "independent");
    nd::DependencyType type;
    if (dep == "independent") type = nd::DependencyType::Independent;
    else if (dep == "positive") type = nd::DependencyType::PerfectlyPositive;
    else if (dep == "negative") type = nd::DependencyType::PerfectlyNegative;
    else if (dep == "correlation") type = nd::DependencyType::CorrelationMatrix;
    else
        throw std::runtime_error("unknown dependency '" + dep +
                                 "'; expected independent, positive, negative, or correlation");

    // C# JointProbability falls through to `return double.NaN` when dependency is
    // CorrelationMatrix and no correlation matrix reaches it -- both the plain overload (no
    // indicators at all, below) and the indicator overload with a null correlationMatrix
    // (further down) share that fallthrough. Neither throws; the R/Python wrappers reject
    // `dependency = "correlation"` unless both an indicator vector and a correlation matrix are
    // supplied, so this NaN is unreachable through the user-facing verb.
    if (data.size() < 2) {
        return scalar(nd::joint_probability(p, type));
    }

    // Indicator form: data[1] is the 0/1 indicator vector, data[2] the flattened correlation
    // matrix when there is one.
    const std::vector<double>& ind_d = data[1];
    std::vector<int> indicators(ind_d.size());
    for (std::size_t i = 0; i < ind_d.size(); ++i) {
        if (!std::isfinite(ind_d[i]) ||
            ind_d[i] < static_cast<double>(std::numeric_limits<int>::min()) ||
            ind_d[i] > static_cast<double>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("probability indicators must be finite integers");
        indicators[i] = static_cast<int>(ind_d[i]);
    }
    if (data.size() < 3) return scalar(nd::joint_probability(p, indicators, nullptr, type));

    std::size_t n = p.size();
    if (data[2].size() != n * n)
        throw std::runtime_error("the correlation matrix must be " + std::to_string(n) + " by " +
                                 std::to_string(n));
    nd::Matrix2D c(n, std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) c[i][j] = data[2][i * n + j];
    return scalar(nd::joint_probability(p, indicators, &c, type));
}

}  // namespace corehydro::numerics::support::detail
