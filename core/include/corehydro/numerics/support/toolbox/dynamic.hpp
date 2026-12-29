// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `dynamic` group's dispatch arms over the discrete knapsack solver
// (numerics/math/optimization/dynamic/knapsack.hpp) and the multi-objective Pareto-front
// utilities (numerics/math/optimization/multi_objective/pareto_front.hpp).
//
// Data layout conventions:
//   knapsack_01               data = [weights, values]; options = {capacity}
//                             -> values = [max_value, idx0, idx1, ...],
//                                names  = ["max_value", "item_0", "item_1", ...]
//   knapsack_multi            data = [weights_flat, values];
//                             options = {capacities, rows?, cols?}
//                             -> values = [max_value, idx0, idx1, ...],
//                                names  = ["max_value", "item_0", "item_1", ...]
//   pareto_dominates          data = [a, b]; options = {minimize?} -> scalar 1.0/0.0
//   pareto_front              data = [points_flat]; options = {rows, cols, minimize?}
//                             -> 0-based non-dominated row indices (ascending)
//   pareto_non_dominated_sort data = [points_flat]; options = {rows, cols, minimize?}
//                             -> 0-based front rank per row (length rows)
//   pareto_crowding_distance  data = [points_flat, front_indices?];
//                             options = {rows, cols, minimize?}
//                             -> crowding distances (length rows, or front_indices.size())
//   pareto_hypervolume        data = [points_flat, reference_point];
//                             options = {rows, cols, minimize?} -> scalar hypervolume
//   pareto_gd / pareto_igd    data = [approx_flat, reference_flat];
//                             options = {rows, ref_rows, cols} -> scalar GD / IGD
//
// ParetoFront itself assumes minimization on every objective. When `options.minimize` is
// omitted (or true / all-true), coordinates pass through untouched for exact C# parity; when
// an objective has minimize == false, that coordinate (and the matching reference coordinate
// for hypervolume) is negated before calling ParetoFront.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/math/optimization/dynamic/knapsack.hpp"
#include "corehydro/numerics/math/optimization/multi_objective/pareto_front.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

namespace dynopt = corehydro::numerics::math::optimization;

// Validates that a double carried across the toolbox boundary represents an exact 32-bit int.
// Negative values are allowed here so underlying solvers emit their own canonical errors.
inline int dynamic_int(const std::string& method, const char* what, double v) {
    if (!std::isfinite(v) || std::floor(v) != v ||
        v < static_cast<double>(std::numeric_limits<int>::min()) ||
        v > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("toolbox method 'dynamic." + method + "' needs an integer for " +
                                 what + "; got " + std::to_string(v));
    }
    return static_cast<int>(v);
}

inline std::vector<int> dynamic_int_vector(const std::string& method, const char* what,
                                           const std::vector<double>& values) {
    std::vector<int> out;
    out.reserve(values.size());
    for (double v : values) out.push_back(dynamic_int(method, what, v));
    return out;
}

inline ToolboxResult knapsack_result(double max_value, const std::vector<int>& selected) {
    ToolboxResult r;
    r.values.reserve(1 + selected.size());
    r.names.reserve(1 + selected.size());
    r.values.push_back(max_value);
    r.names.push_back("max_value");
    for (std::size_t i = 0; i < selected.size(); ++i) {
        r.values.push_back(static_cast<double>(selected[i]));
        r.names.push_back("item_" + std::to_string(i));
    }
    return r;
}

// Reassembles a row-major flat vector into a 2D rows x cols point matrix.
inline std::vector<std::vector<double>> flat_to_points(const std::string& method,
                                                       const std::vector<double>& flat, int rows,
                                                       int cols) {
    if (rows < 0 || cols < 0) {
        throw std::invalid_argument("toolbox method 'dynamic." + method +
                                    "' matrix dimensions must be non-negative");
    }
    const std::size_t ur = static_cast<std::size_t>(rows);
    const std::size_t uc = static_cast<std::size_t>(cols);
    if ((uc != 0 && ur > flat.size() / uc) || ur * uc != flat.size()) {
        throw std::runtime_error("toolbox method 'dynamic." + method + "' point data holds " +
                                 std::to_string(flat.size()) + " values, expected " +
                                 std::to_string(rows) + " x " + std::to_string(cols));
    }
    std::vector<std::vector<double>> pts(ur, std::vector<double>(uc));
    for (std::size_t i = 0; i < ur; ++i)
        for (std::size_t j = 0; j < uc; ++j) pts[i][j] = flat[i * uc + j];
    return pts;
}

// Parses optional `options.minimize` (scalar bool or bool array of length `cols`, default true).
inline std::vector<bool> parse_minimize_option(const std::string& method, const JsonValue& options,
                                               std::size_t cols) {
    if (!options.contains("minimize") || options.at("minimize").is_null())
        return std::vector<bool>(cols, true);
    const JsonValue& m = options.at("minimize");
    if (m.type() == JsonValue::Type::Boolean) return std::vector<bool>(cols, m.as_bool());
    if (m.type() == JsonValue::Type::Array) {
        const auto& items = m.items();
        if (items.size() != cols) {
            throw std::invalid_argument("toolbox method 'dynamic." + method +
                                        "' option 'minimize' must have length " +
                                        std::to_string(cols) + ", got " +
                                        std::to_string(items.size()));
        }
        std::vector<bool> out(cols);
        for (std::size_t j = 0; j < cols; ++j) out[j] = items[j].as_bool();
        return out;
    }
    throw std::invalid_argument("toolbox method 'dynamic." + method +
                                "' option 'minimize' must be a boolean or array of booleans");
}

inline void apply_minimize_vec(std::vector<double>& v, const std::vector<bool>& minimize) {
    for (std::size_t j = 0; j < v.size() && j < minimize.size(); ++j)
        if (!minimize[j]) v[j] = -v[j];
}

inline void apply_minimize_pts(std::vector<std::vector<double>>& pts,
                               const std::vector<bool>& minimize) {
    for (auto& row : pts) apply_minimize_vec(row, minimize);
}

inline ToolboxResult run_dynamic(const std::string& method,
                                 const std::vector<std::vector<double>>& data,
                                 const JsonValue& options) {
    if (method == "knapsack_01") {
        const std::vector<double>& w_raw = data_at(data, 0, "dynamic", method);
        const std::vector<double>& values = data_at(data, 1, "dynamic", method);
        if (!options.contains("capacity"))
            throw std::runtime_error("toolbox method 'dynamic.knapsack_01' needs a 'capacity' option");
        int capacity = dynamic_int(method, "capacity", options.at("capacity").as_double());
        std::vector<int> weights = dynamic_int_vector(method, "weight", w_raw);
        std::vector<int> selected;
        double max_value = dynopt::Knapsack::solve(values, weights, capacity, selected);
        return knapsack_result(max_value, selected);
    }

    if (method == "knapsack_multi") {
        const std::vector<double>& w_raw = data_at(data, 0, "dynamic", method);
        const std::vector<double>& values = data_at(data, 1, "dynamic", method);
        if (!options.contains("capacities"))
            throw std::runtime_error(
                "toolbox method 'dynamic.knapsack_multi' needs a 'capacities' option");
        std::vector<int> capacities;
        for (const JsonValue& c : options.at("capacities").items())
            capacities.push_back(dynamic_int(method, "capacity", c.as_double()));

        int rows = options.contains("rows") && !options.at("rows").is_null()
                       ? options.at("rows").as_int()
                       : static_cast<int>(values.size());
        int cols = options.contains("cols") && !options.at("cols").is_null()
                       ? options.at("cols").as_int()
                       : static_cast<int>(capacities.size());
        if (rows < 0 || cols < 0)
            throw std::invalid_argument(
                "toolbox method 'dynamic.knapsack_multi' dimensions must be non-negative");
        const std::size_t ur = static_cast<std::size_t>(rows);
        const std::size_t uc = static_cast<std::size_t>(cols);
        if ((uc != 0 && ur > w_raw.size() / uc) || ur * uc != w_raw.size()) {
            throw std::runtime_error("toolbox method 'dynamic.knapsack_multi' weight data holds " +
                                     std::to_string(w_raw.size()) + " values, expected " +
                                     std::to_string(rows) + " x " + std::to_string(cols));
        }
        std::vector<std::vector<int>> weights(ur, std::vector<int>(uc));
        for (std::size_t i = 0; i < ur; ++i)
            for (std::size_t j = 0; j < uc; ++j)
                weights[i][j] = dynamic_int(method, "weight", w_raw[i * uc + j]);
        std::vector<int> selected;
        double max_value = dynopt::Knapsack::solve(values, weights, capacities, selected);
        return knapsack_result(max_value, selected);
    }

    if (method == "pareto_dominates") {
        std::vector<double> a = data_at(data, 0, "dynamic", method);
        std::vector<double> b = data_at(data, 1, "dynamic", method);
        if (a.size() == b.size()) {
            std::vector<bool> minimize = parse_minimize_option(method, options, a.size());
            apply_minimize_vec(a, minimize);
            apply_minimize_vec(b, minimize);
        }
        return scalar(dynopt::ParetoFront::dominates(a, b) ? 1.0 : 0.0);
    }

    if (method == "pareto_front" || method == "pareto_non_dominated_sort" ||
        method == "pareto_crowding_distance" || method == "pareto_hypervolume") {
        if (!options.contains("rows") || !options.contains("cols"))
            throw std::runtime_error("toolbox method 'dynamic." + method +
                                     "' needs 'rows' and 'cols' options");
        int rows = options.at("rows").as_int();
        int cols = options.at("cols").as_int();
        const std::vector<double>& flat = data_at(data, 0, "dynamic", method);
        std::vector<std::vector<double>> pts = flat_to_points(method, flat, rows, cols);
        std::vector<bool> minimize =
            parse_minimize_option(method, options, static_cast<std::size_t>(cols));
        apply_minimize_pts(pts, minimize);

        if (method == "pareto_front") {
            std::vector<int> indices = dynopt::ParetoFront::non_dominated_indices(pts);
            ToolboxResult r;
            r.values.reserve(indices.size());
            for (int idx : indices) r.values.push_back(static_cast<double>(idx));
            return r;
        }

        if (method == "pareto_non_dominated_sort") {
            std::vector<std::vector<int>> fronts = dynopt::ParetoFront::non_dominated_sort(pts);
            ToolboxResult r;
            r.values.assign(static_cast<std::size_t>(rows), 0.0);
            for (std::size_t rank = 0; rank < fronts.size(); ++rank)
                for (int idx : fronts[rank])
                    r.values[static_cast<std::size_t>(idx)] = static_cast<double>(rank);
            return r;
        }

        if (method == "pareto_crowding_distance") {
            ToolboxResult r;
            if (data.size() > 1) {
                std::vector<int> front_indices =
                    dynamic_int_vector(method, "front_index", data[1]);
                r.values = dynopt::ParetoFront::crowding_distance(pts, front_indices);
            } else {
                r.values = dynopt::ParetoFront::crowding_distance(pts);
            }
            return r;
        }

        // pareto_hypervolume
        std::vector<double> ref = data_at(data, 1, "dynamic", method);
        apply_minimize_vec(ref, minimize);
        return scalar(dynopt::ParetoFront::hypervolume(pts, ref));
    }

    if (method == "pareto_gd" || method == "pareto_igd") {
        if (!options.contains("rows") || !options.contains("ref_rows") || !options.contains("cols"))
            throw std::runtime_error("toolbox method 'dynamic." + method +
                                     "' needs 'rows', 'ref_rows', and 'cols' options");
        int rows = options.at("rows").as_int();
        int ref_rows = options.at("ref_rows").as_int();
        int cols = options.at("cols").as_int();
        const std::vector<double>& approx_flat = data_at(data, 0, "dynamic", method);
        const std::vector<double>& ref_flat = data_at(data, 1, "dynamic", method);
        std::vector<std::vector<double>> approx = flat_to_points(method, approx_flat, rows, cols);
        std::vector<std::vector<double>> ref = flat_to_points(method, ref_flat, ref_rows, cols);
        if (method == "pareto_gd")
            return scalar(dynopt::ParetoFront::generational_distance(approx, ref));
        return scalar(dynopt::ParetoFront::inverted_generational_distance(approx, ref));
    }

    throw std::runtime_error("unknown dynamic method: " + method);
}

}  // namespace corehydro::numerics::support::detail
