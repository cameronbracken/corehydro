// ported from: Numerics/Mathematics/Optimization/Dynamic/Knapsack.cs @ f97fb00
//
// Exact 0/1 knapsack solver by dynamic programming over integer weights, in both
// single-constraint and multi-constraint (multidimensional) forms.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

class Knapsack {
   public:
    // The largest decision table, in entries, the solver will allocate.
    static constexpr std::int64_t kMaxTableEntries = 1LL << 30;

    // Solves the single-constraint 0/1 knapsack problem exactly.
    // An item is selected only when it strictly increases the value (ties leave the later item
    // out, and non-positive values are never selected). `selected_items` receives the indices in
    // increasing order.
    static double solve(const std::vector<double>& values, const std::vector<int>& weights,
                        int capacity, std::vector<int>& selected_items) {
        const int n = validate_values(values, static_cast<int>(weights.size()));
        if (capacity < 0) throw std::out_of_range("The capacity must be non-negative.");
        for (int i = 0; i < n; ++i) {
            if (weights[static_cast<std::size_t>(i)] < 0)
                throw std::invalid_argument("The weight of item " + std::to_string(i) +
                                            " is negative.");
        }

        const std::int64_t table_width = static_cast<std::int64_t>(capacity) + 1;
        const std::int64_t n_scale = std::max<std::int64_t>(n, 1);
        if (table_width > kMaxTableEntries / n_scale)
            throw std::invalid_argument(
                "The decision table n * (W + 1) is too large for the exact solver.");
        const std::size_t width = static_cast<std::size_t>(table_width);

        std::vector<double> best(width, 0.0);
        std::vector<std::uint8_t> keep(static_cast<std::size_t>(n) * width, 0);
        for (int i = 0; i < n; ++i) {
            int w = weights[static_cast<std::size_t>(i)];
            double v = values[static_cast<std::size_t>(i)];
            if (w > capacity || !(v > 0.0)) continue;
            std::size_t row = static_cast<std::size_t>(i) * width;
            for (int c = capacity; c >= w; --c) {
                std::size_t uc = static_cast<std::size_t>(c);
                double candidate = best[static_cast<std::size_t>(c - w)] + v;
                if (candidate > best[uc]) {
                    best[uc] = candidate;
                    keep[row + uc] = 1;
                }
            }
        }

        selected_items.clear();
        int remaining = capacity;
        for (int i = n - 1; i >= 0; --i) {
            std::size_t idx =
                static_cast<std::size_t>(i) * width + static_cast<std::size_t>(remaining);
            if (keep[idx] != 0) {
                selected_items.push_back(i);
                remaining -= weights[static_cast<std::size_t>(i)];
            }
        }
        std::reverse(selected_items.begin(), selected_items.end());
        return best[static_cast<std::size_t>(capacity)];
    }

    // Solves the multi-constraint (multidimensional) 0/1 knapsack problem exactly.
    // `weights[i][k]` is the non-negative integer weight of item i against constraint k.
    static double solve(const std::vector<double>& values,
                        const std::vector<std::vector<int>>& weights,
                        const std::vector<int>& capacities, std::vector<int>& selected_items) {
        const int n = validate_values(values, static_cast<int>(weights.size()));
        const int m = static_cast<int>(capacities.size());
        if (m < 1) throw std::invalid_argument("At least one constraint is required.");
        for (int i = 0; i < n; ++i) {
            if (static_cast<int>(weights[static_cast<std::size_t>(i)].size()) != m)
                throw std::invalid_argument("The weights must have one column per constraint.");
        }

        std::vector<int> radix(static_cast<std::size_t>(m), 0);
        std::vector<int> stride(static_cast<std::size_t>(m), 0);
        std::int64_t size = 1;
        const std::int64_t n_scale = std::max<std::int64_t>(n, 1);
        for (int k = 0; k < m; ++k) {
            int cap_k = capacities[static_cast<std::size_t>(k)];
            if (cap_k < 0)
                throw std::invalid_argument("The capacity of constraint " + std::to_string(k) +
                                            " is negative.");
            std::int64_t digit_count = static_cast<std::int64_t>(cap_k) + 1;
            std::int64_t scaled = size * n_scale;
            if (digit_count > kMaxTableEntries / scaled)
                throw std::invalid_argument(
                    "The state space n * prod(W_k + 1) is too large for the exact solver.");
            radix[static_cast<std::size_t>(k)] = static_cast<int>(digit_count);
            stride[static_cast<std::size_t>(k)] = static_cast<int>(size);
            size *= digit_count;
        }
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < m; ++k) {
                if (weights[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] < 0)
                    throw std::invalid_argument("The weight of item " + std::to_string(i) +
                                                " against constraint " + std::to_string(k) +
                                                " is negative.");
            }
        }

        const int P = static_cast<int>(size);
        const std::size_t uP = static_cast<std::size_t>(P);
        std::vector<double> best(uP, 0.0);
        std::vector<std::uint8_t> keep(static_cast<std::size_t>(n) * uP, 0);
        std::vector<int> digits(static_cast<std::size_t>(m), 0);

        for (int i = 0; i < n; ++i) {
            double v = values[static_cast<std::size_t>(i)];
            if (!(v > 0.0)) continue;
            const auto& wi = weights[static_cast<std::size_t>(i)];
            int offset = 0;
            bool fits = true;
            for (int k = 0; k < m; ++k) {
                std::size_t uk = static_cast<std::size_t>(k);
                if (wi[uk] > capacities[uk]) {
                    fits = false;
                    break;
                }
                offset += wi[uk] * stride[uk];
            }
            if (!fits) continue;

            for (int k = 0; k < m; ++k)
                digits[static_cast<std::size_t>(k)] = radix[static_cast<std::size_t>(k)] - 1;
            std::size_t row = static_cast<std::size_t>(i) * uP;
            for (int idx = P - 1; idx >= 0; --idx) {
                bool room = true;
                for (int k = 0; k < m; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    if (digits[uk] < wi[uk]) {
                        room = false;
                        break;
                    }
                }
                if (room) {
                    std::size_t uidx = static_cast<std::size_t>(idx);
                    double candidate = best[static_cast<std::size_t>(idx - offset)] + v;
                    if (candidate > best[uidx]) {
                        best[uidx] = candidate;
                        keep[row + uidx] = 1;
                    }
                }
                for (int k = 0; k < m; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    if (digits[uk] > 0) {
                        --digits[uk];
                        break;
                    }
                    digits[uk] = radix[uk] - 1;
                }
            }
        }

        selected_items.clear();
        int state = P - 1;
        for (int i = n - 1; i >= 0; --i) {
            std::size_t idx =
                static_cast<std::size_t>(i) * uP + static_cast<std::size_t>(state);
            if (keep[idx] != 0) {
                selected_items.push_back(i);
                const auto& wi = weights[static_cast<std::size_t>(i)];
                for (int k = 0; k < m; ++k) {
                    std::size_t uk = static_cast<std::size_t>(k);
                    state -= wi[uk] * stride[uk];
                }
            }
        }
        std::reverse(selected_items.begin(), selected_items.end());
        return best[static_cast<std::size_t>(P - 1)];
    }

   private:
    static int validate_values(const std::vector<double>& values, int count) {
        if (static_cast<int>(values.size()) != count)
            throw std::invalid_argument(
                "The values and weights must have one entry per item.");
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (!is_finite(values[i]))
                throw std::invalid_argument("The value of item " + std::to_string(i) +
                                            " is not finite.");
        }
        return static_cast<int>(values.size());
    }
};

}  // namespace corehydro::numerics::math::optimization
