// Standalone tests for Numerics v2.3.0 (f97fb00) Dynamic & Multi-Objective Optimization:
//   - Dijkstra / Network double-precision accumulation, negative-weight rejection, CSR ShortestDistances
//   - IndexedMinHeap double weights & weight_of/min_node
//   - DynamicProgramming (deterministic, stochastic, simulate, steady-state value iteration)
//   - Knapsack (1D & multi-constraint, brute-force, numpy oracle, tie-breaking, table-size guard)
//   - ParetoFront (dominates, non_dominated_sort/indices 1D-5D, crowding_distance, hypervolume 1D-5D,
//                  generational_distance, inverted_generational_distance; pymoo/moocore oracles)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/math/optimization/dynamic/dijkstra.hpp"
#include "corehydro/numerics/math/optimization/dynamic/dynamic_programming.hpp"
#include "corehydro/numerics/math/optimization/dynamic/indexed_min_heap.hpp"
#include "corehydro/numerics/math/optimization/dynamic/knapsack.hpp"
#include "corehydro/numerics/math/optimization/dynamic/network.hpp"
#include "corehydro/numerics/math/optimization/multi_objective/pareto_front.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"

using namespace corehydro::numerics::math::optimization;
using corehydro::numerics::sampling::MersenneTwister;

namespace {

// ---- Dijkstra / Network v2.3.0 ------------------------------------------------------------

void test_dijkstra_and_network_v230() {
    // Double-precision accumulation on ten 0.1f edges rounds once at WriteTable to 1.0f.
    std::vector<Edge> chain;
    for (int i = 0; i < 10; ++i) chain.emplace_back(i, i + 1, 0.1f, i);
    auto table = dijkstra::solve(chain, 10, 11);
    CHECK_EQ(table[0][2], static_cast<float>(10.0 * static_cast<double>(0.1f)));
    CHECK_EQ(table[1][2], static_cast<float>(9.0 * static_cast<double>(0.1f)));

    // Negative weight throws std::out_of_range in all Dijkstra and Network solvers.
    std::vector<Edge> neg_edges = {{0, 1, -1.0f, 0}, {1, 2, 1.0f, 1}};
    auto expect_oor = [](const auto& fn) {
        bool caught = false;
        try {
            fn();
        } catch (const std::out_of_range&) {
            caught = true;
        }
        CHECK_TRUE(caught);
    };
    expect_oor([&]() { (void)dijkstra::solve(neg_edges, 2, 3); });
    expect_oor([&]() { (void)dijkstra::solve(neg_edges, std::vector<int>{2}, 3); });
    expect_oor([&]() { (void)dijkstra::solve_nearest(neg_edges, std::vector<int>{2}, 3); });

    Network neg_net(neg_edges, {2});
    expect_oor([&]() { (void)neg_net.solve(2); });
    expect_oor([&]() { (void)neg_net.solve(std::vector<int>{2}); });
    expect_oor([&]() { (void)neg_net.solve_nearest(); });
    expect_oor([&]() { (void)neg_net.get_path({}, 0); });
    // Custom non-negative overlay succeeds even if constructor had negative weights.
    auto ok_overlay = neg_net.solve(std::vector<float>{2.0f, 3.0f});
    CHECK_EQ(ok_overlay[0][2], 5.0f);
    expect_oor([&]() { (void)neg_net.solve(std::vector<float>{2.0f, -0.5f}); });

    // CSR ShortestDistances: multi-source, limit, predecessors, nearest_source, duplicates.
    // Graph: 0 -> 1 (1.5), 1 -> 2 (2.0), 2 -> 3 (4.0), 4 -> 3 (1.0), 3 -> 2 (0.5).
    std::vector<int> row_start = {0, 1, 2, 3, 4, 5};
    std::vector<int> to_node = {1, 2, 3, 2, 3};
    std::vector<double> weight = {1.5, 2.0, 4.0, 0.5, 1.0};
    std::vector<int> preds(5), nearest(5);
    auto dists = dijkstra::shortest_distances(5, row_start, to_node, weight, {0, 4, 0},
                                              std::numeric_limits<double>::infinity(), &preds,
                                              &nearest);
    CHECK_NEAR(dists[0], 0.0, 1E-15);
    CHECK_NEAR(dists[1], 1.5, 1E-15);
    CHECK_NEAR(dists[2], 1.5, 1E-15);  // via 4 -> 3 -> 2 (1.0 + 0.5)
    CHECK_NEAR(dists[3], 1.0, 1E-15);  // via 4 -> 3
    CHECK_NEAR(dists[4], 0.0, 1E-15);
    CHECK_EQ(preds[0], -1);
    CHECK_EQ(preds[1], 0);
    CHECK_EQ(preds[2], 3);
    CHECK_EQ(preds[3], 4);
    CHECK_EQ(nearest[2], 4);
    CHECK_EQ(nearest[1], 0);

    // Distance limit cuts off node 2 (dist 1.5 > 1.2).
    auto limited = dijkstra::shortest_distances(5, row_start, to_node, weight, {0, 4}, 1.2);
    CHECK_NEAR(limited[3], 1.0, 1E-15);
    CHECK_TRUE(std::isinf(limited[1]));
    CHECK_TRUE(std::isinf(limited[2]));

    // Empty sources -> all unreachable; NaN or negative weight rejected.
    auto empty_src = dijkstra::shortest_distances(5, row_start, to_node, weight, {});
    for (double d : empty_src) CHECK_TRUE(std::isinf(d));
    auto nan_w = weight;
    nan_w[0] = std::numeric_limits<double>::quiet_NaN();
    expect_oor([&]() { (void)dijkstra::shortest_distances(5, row_start, to_node, nan_w, {0}); });
    auto neg_w = weight;
    neg_w[0] = -0.1;
    expect_oor([&]() { (void)dijkstra::shortest_distances(5, row_start, to_node, neg_w, {0}); });
}

// ---- DynamicProgramming -------------------------------------------------------------------

struct RandDetProblem {
    int T, S, A;
    std::vector<double> cost;
    std::vector<int> next;
    std::vector<double> terminal;

    RandDetProblem(int seed, int t_n, int s_n, int a_n)
        : T(t_n), S(s_n), A(a_n), cost(static_cast<std::size_t>(t_n * s_n * a_n)),
          next(static_cast<std::size_t>(t_n * s_n * a_n)),
          terminal(static_cast<std::size_t>(s_n)) {
        MersenneTwister rng(seed);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < S; ++s) {
                for (int a = 0; a < A; ++a) {
                    std::size_t idx = static_cast<std::size_t>((t * S + s) * A + a);
                    double u = rng.next_double();
                    cost[idx] = u < 0.1
                                    ? std::numeric_limits<double>::quiet_NaN()
                                    : (u < 0.15 ? std::numeric_limits<double>::infinity()
                                                : rng.next_double() * 10.0 - 3.0);
                    next[idx] = rng.next_double() < 0.05 ? -1 : rng.next(0, S);
                }
            }
        }
        for (int s = 0; s < S; ++s) {
            terminal[static_cast<std::size_t>(s)] =
                rng.next_double() < 0.1 ? std::numeric_limits<double>::infinity()
                                        : rng.next_double() * 5.0;
        }
    }

    double brute_force(int t, int s, double gamma, bool maximize, int& first_decision) const {
        first_decision = -1;
        double worst = maximize ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::infinity();
        if (t == T) {
            double tv = terminal[static_cast<std::size_t>(s)];
            return std::isinf(tv) ? worst : tv;
        }
        double best = worst;
        for (int a = 0; a < A; ++a) {
            std::size_t idx = static_cast<std::size_t>((t * S + s) * A + a);
            double c = cost[idx];
            int ns = next[idx];
            if (std::isnan(c) || std::isinf(c) || ns < 0) continue;
            int unused = -1;
            double rest = brute_force(t + 1, ns, gamma, maximize, unused);
            if (std::isinf(rest)) continue;
            double v = c + gamma * rest;
            if (first_decision < 0 || (maximize ? v > best : v < best)) {
                best = v;
                first_decision = a;
            }
        }
        return best;
    }
};

void test_dynamic_programming_v230() {
    // 1. Deterministic DP matches brute-force across seeds, min/max, gamma = 1.0 & 0.9.
    for (int seed = 1; seed <= 4; ++seed) {
        RandDetProblem p(seed, 4, 4, 3);
        for (bool maximize : {false, true}) {
            for (double gamma : {1.0, 0.9}) {
                DynamicProgramming dp(
                    p.T, p.S, p.A,
                    [&](int t, int s, int a) {
                        return p.cost[static_cast<std::size_t>((t * p.S + s) * p.A + a)];
                    },
                    [&](int t, int s, int a) {
                        return p.next[static_cast<std::size_t>((t * p.S + s) * p.A + a)];
                    });
                dp.maximize = maximize;
                dp.set_discount_factor(gamma);
                dp.terminal_value = p.terminal;
                dp.solve();
                CHECK_TRUE(dp.is_solved());
                for (int t = 0; t < p.T; ++t) {
                    for (int s = 0; s < p.S; ++s) {
                        int expected_a = -1;
                        double expected_v = p.brute_force(t, s, gamma, maximize, expected_a);
                        double actual_v =
                            dp.value()[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)];
                        int actual_a =
                            dp.policy()[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)];
                        if (std::isinf(expected_v)) {
                            CHECK_TRUE(std::isinf(actual_v) &&
                                       ((expected_v > 0) == (actual_v > 0)));
                        } else {
                            CHECK_NEAR(actual_v, expected_v, 1E-14);
                        }
                        CHECK_EQ(actual_a, expected_a);
                    }
                }
                // Simulate from any feasible initial state reproduces value[0][s] exactly.
                for (int s = 0; s < p.S; ++s) {
                    if (dp.policy()[0][static_cast<std::size_t>(s)] >= 0) {
                        auto path = dp.simulate(s);
                        CHECK_EQ(static_cast<int>(path.states().size()), p.T + 1);
                        CHECK_EQ(static_cast<int>(path.decisions().size()), p.T);
                        CHECK_EQ(path.total_value(), dp.value()[0][static_cast<std::size_t>(s)]);
                    }
                }
            }
        }
    }

    // 2. Stochastic DP + outcome simulation + RNG simulation + steady-state value iteration.
    // Two-state MDP with known closed-form discounted steady-state:
    // state 0: a=0 stays at 0 (cost 1), a=1 goes to 1 w.p. 0.5 / 0 w.p. 0.5 (cost 2)
    // state 1: a=0 stays at 1 (cost 0), a=1 goes to 0 w.p. 1.0 (cost 3)
    // Optimal infinite-horizon policy with gamma=0.9:
    // V(1) = 0 (always a=0); V(0) with a=0 is 1/(1-0.9)=10, with a=1 is 2 + 0.45*V(0) => 2/0.55=40/11.
    // So optimal policy at state 0 is a=1, V*(0) = 40/11, V*(1) = 0.
    TransitionDistribution trans = [](int, int s, int a, std::vector<int>& next,
                                      std::vector<double>& probs) -> int {
        if (s == 0 && a == 0) {
            next[0] = 0;
            probs[0] = 1.0;
            return 1;
        }
        if (s == 0 && a == 1) {
            next[0] = 0;
            probs[0] = 0.5;
            next[1] = 1;
            probs[1] = 0.5;
            return 2;
        }
        if (s == 1 && a == 0) {
            next[0] = 1;
            probs[0] = 1.0;
            return 1;
        }
        next[0] = 0;
        probs[0] = 1.0;
        return 1;
    };
    auto stage_cost = [](int, int s, int a) -> double {
        if (s == 0) return a == 0 ? 1.0 : 2.0;
        return a == 0 ? 0.0 : 3.0;
    };
    DynamicProgramming sdp(5, 2, 2, stage_cost, trans, 2);
    sdp.set_discount_factor(0.9);
    CHECK_TRUE(sdp.is_stochastic());
    CHECK_TRUE(sdp.solve_steady_state(1E-12, 10000));
    CHECK_TRUE(sdp.steady_state_converged());
    CHECK_NEAR(sdp.steady_state_value()[0], 40.0 / 11.0, 1E-10);
    CHECK_NEAR(sdp.steady_state_value()[1], 0.0, 1E-12);
    CHECK_EQ(sdp.steady_state_policy()[0], 1);
    CHECK_EQ(sdp.steady_state_policy()[1], 0);

    // Finite-horizon solve + deterministic outcome path + stochastic RNG path.
    sdp.solve();
    CHECK_THROWS(sdp.simulate(0));  // stochastic requires rng or outcomes
    auto path_out = sdp.simulate(0, std::vector<int>{1, 0, 0, 0, 0});
    CHECK_EQ(path_out.states()[0], 0);
    CHECK_EQ(path_out.states()[1], 1);
    MersenneTwister rng(42);
    auto path_rng = sdp.simulate(0, rng);
    CHECK_EQ(static_cast<int>(path_rng.states().size()), 6);

    // Validation guards.
    CHECK_THROWS(sdp.set_discount_factor(0.0));
    CHECK_THROWS(sdp.set_discount_factor(1.1));
    CHECK_THROWS(DynamicProgramming(0, 1, 1, stage_cost, [](int, int, int) { return 0; }));
}

// ---- Knapsack -----------------------------------------------------------------------------

double brute_force_knapsack(const std::vector<double>& values,
                            const std::vector<std::vector<int>>& weights,
                            const std::vector<int>& capacities, std::vector<int>& best_items) {
    int n = static_cast<int>(values.size());
    int m = static_cast<int>(capacities.size());
    double best_val = 0.0;
    best_items.clear();
    for (int mask = 0; mask < (1 << n); ++mask) {
        bool fits = true;
        for (int k = 0; k < m && fits; ++k) {
            int w = 0;
            for (int i = 0; i < n; ++i)
                if ((mask >> i) & 1)
                    w += weights[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)];
            if (w > capacities[static_cast<std::size_t>(k)]) fits = false;
        }
        if (!fits) continue;
        double v = 0.0;
        std::vector<int> items;
        for (int i = 0; i < n; ++i) {
            if ((mask >> i) & 1) {
                v += values[static_cast<std::size_t>(i)];
                items.push_back(i);
            }
        }
        if (v > best_val) {
            best_val = v;
            best_items = std::move(items);
        }
    }
    return best_val;
}

void test_knapsack_v230() {
    // 1. Numpy oracle (n = 30, W = 400).
    std::vector<double> values(30);
    std::vector<int> weights(30);
    for (int i = 0; i < 30; ++i) {
        weights[static_cast<std::size_t>(i)] = 1 + (53 * i) % 197;
        values[static_cast<std::size_t>(i)] = 1.0 + (37 * i) % 101 + 0.001 * i;
    }
    std::vector<int> selected;
    double val = Knapsack::solve(values, weights, 400, selected);
    CHECK_NEAR(val, 682.1410000000001, 1E-12);
    CHECK_EQ(selected, (std::vector<int>{0, 4, 5, 8, 15, 16, 19, 23, 24, 27}));

    // 2. Random 1D & multi-constraint instances match brute force.
    MersenneTwister rng(2024);
    for (int trial = 0; trial < 20; ++trial) {
        int n = rng.next(1, 10);
        int m = 1 + trial % 3;
        std::vector<double> vals(static_cast<std::size_t>(n));
        std::vector<std::vector<int>> w2(static_cast<std::size_t>(n),
                                         std::vector<int>(static_cast<std::size_t>(m)));
        std::vector<int> caps(static_cast<std::size_t>(m));
        for (int i = 0; i < n; ++i) {
            vals[static_cast<std::size_t>(i)] = rng.next_double() * 10.0 - 1.0;
            for (int k = 0; k < m; ++k)
                w2[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = rng.next(0, 7);
        }
        for (int k = 0; k < m; ++k) caps[static_cast<std::size_t>(k)] = rng.next(0, 15);
        std::vector<int> exp_items, act_items;
        double exp_val = brute_force_knapsack(vals, w2, caps, exp_items);
        double act_val = Knapsack::solve(vals, w2, caps, act_items);
        CHECK_NEAR(act_val, exp_val, 1E-12);
        CHECK_EQ(act_items, exp_items);
        if (m == 1) {
            std::vector<int> w1(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) w1[static_cast<std::size_t>(i)] = w2[static_cast<std::size_t>(i)][0];
            std::vector<int> s1;
            double v1 = Knapsack::solve(vals, w1, caps[0], s1);
            CHECK_NEAR(v1, exp_val, 1E-12);
            CHECK_EQ(s1, exp_items);
        }
    }

    // 3. Edge cases & tie-breaking & table-size guard.
    CHECK_EQ(Knapsack::solve({4.0, 4.0}, std::vector<int>{3, 3}, 5, selected), 4.0);
    CHECK_EQ(selected, (std::vector<int>{0}));
    CHECK_EQ(Knapsack::solve({2.0, 0.0, -1.0, 7.0}, std::vector<int>{0, 0, 0, 4}, 4, selected),
             9.0);
    CHECK_EQ(selected, (std::vector<int>{0, 3}));
    CHECK_EQ(Knapsack::solve({}, std::vector<int>{}, 100, selected), 0.0);
    CHECK_TRUE(selected.empty());

    // Overflow / table-size guard rejects INT_MAX capacity even on empty items.
    CHECK_THROWS(Knapsack::solve({1.0}, std::vector<int>{1}, std::numeric_limits<int>::max(),
                                 selected));
    CHECK_THROWS(Knapsack::solve({}, std::vector<int>{}, std::numeric_limits<int>::max(),
                                 selected));
    CHECK_THROWS(Knapsack::solve({1.0}, std::vector<std::vector<int>>{{1, 1, 1}},
                                 std::vector<int>{5000, 5000, 5000}, selected));
    CHECK_THROWS(Knapsack::solve({1.0}, std::vector<int>{1}, -1, selected));
}

// ---- ParetoFront --------------------------------------------------------------------------

void test_pareto_front_v230() {
    // Dominance
    CHECK_TRUE(ParetoFront::dominates({1.0, 2.0}, {2.0, 3.0}));
    CHECK_TRUE(ParetoFront::dominates({1.0, 2.0}, {1.0, 3.0}));
    CHECK_TRUE(!ParetoFront::dominates({1.0, 2.0}, {1.0, 2.0}));
    CHECK_TRUE(!ParetoFront::dominates({1.0, 3.0}, {2.0, 2.0}));
    CHECK_TRUE(ParetoFront::dominates({1.0, 1.0}, {1.0, std::numeric_limits<double>::infinity()}));
    CHECK_THROWS(ParetoFront::dominates({}, {}));
    CHECK_THROWS(ParetoFront::dominates({1.0}, {1.0, 2.0}));
    CHECK_THROWS(ParetoFront::dominates({std::numeric_limits<double>::quiet_NaN()}, {1.0}));

    // Pymoo NonDominatedSort oracles (2D, 3D, 4D)
    const std::vector<std::vector<double>> sort2 = {
        {0.8, 1.0}, {0.9, 0.5}, {0.6, 0.2}, {0.1, 0.2}, {0.7, 0.9}, {0.4, 0.9}, {0.5, 0.6},
        {0.4, 0.3}, {0.4, 0.3}, {0.6, 0.8}, {0.9, 0.9}, {0.0, 0.5}, {0.7, 0.0}, {0.9, 0.1},
        {0.4, 0.3}, {0.1, 0.7}, {0.4, 0.4}, {0.2, 0.9}, {0.4, 0.4}, {0.6, 1.0}};
    const std::vector<std::vector<int>> sort2_exp = {{3, 11, 12}, {2, 7, 8, 13, 14, 15},
                                                     {16, 17, 18}, {1, 5, 6}, {9}, {4, 19},
                                                     {0, 10}};
    CHECK_EQ(ParetoFront::non_dominated_sort(sort2), sort2_exp);
    CHECK_EQ(ParetoFront::non_dominated_indices(sort2), sort2_exp[0]);

    const std::vector<std::vector<double>> sort3 = {
        {0.2, 0.2, 0.8}, {0.9, 0.1, 0.8}, {1.0, 0.6, 0.1}, {0.6, 0.8, 0.5}, {0.2, 0.0, 0.6},
        {0.3, 0.3, 1.0}, {0.4, 0.3, 0.2}, {0.8, 0.6, 0.3}, {0.5, 0.2, 0.0}, {0.9, 0.0, 0.3},
        {0.2, 0.5, 0.7}, {0.4, 0.2, 0.8}, {0.4, 0.7, 0.9}, {0.5, 0.6, 0.2}, {0.8, 0.7, 0.1},
        {0.9, 0.1, 0.6}, {0.9, 0.4, 0.5}, {0.0, 1.0, 0.3}, {0.8, 1.0, 0.9}, {0.8, 0.9, 0.0},
        {0.5, 0.5, 0.5}, {0.5, 0.9, 0.1}, {1.0, 0.7, 0.7}, {0.2, 0.9, 0.2}, {0.1, 0.8, 0.2}};
    const std::vector<std::vector<int>> sort3_exp = {
        {4, 6, 8, 9, 17, 24},
        {0, 2, 10, 13, 14, 15, 16, 19, 20, 21, 23},
        {1, 3, 5, 7, 11},
        {12, 22},
        {18}};
    CHECK_EQ(ParetoFront::non_dominated_sort(sort3), sort3_exp);
    CHECK_EQ(ParetoFront::non_dominated_indices(sort3), sort3_exp[0]);

    const std::vector<std::vector<double>> sort4 = {
        {0.1, 0.6, 1.0, 0.9}, {0.9, 0.7, 0.3, 0.7}, {0.7, 0.2, 0.1, 0.2}, {0.9, 0.3, 0.5, 0.6},
        {0.1, 0.5, 0.9, 0.9}, {0.9, 0.9, 0.9, 0.6}, {0.7, 0.3, 0.8, 1.0}, {0.6, 0.5, 0.4, 0.9},
        {0.1, 0.5, 0.8, 0.6}, {0.8, 0.1, 0.5, 0.9}, {0.0, 0.5, 0.5, 0.6}, {0.8, 0.0, 0.8, 0.2},
        {0.5, 0.3, 0.9, 0.7}, {0.6, 0.9, 0.7, 0.4}, {0.1, 0.1, 0.2, 0.0}, {0.0, 0.3, 0.4, 0.1},
        {0.3, 0.6, 0.0, 0.3}, {0.7, 0.1, 0.7, 0.4}, {0.1, 0.2, 0.6, 0.4}, {0.9, 0.9, 0.8, 0.2}};
    const std::vector<std::vector<int>> sort4_exp = {
        {2, 11, 14, 15, 16}, {1, 3, 7, 9, 10, 17, 18, 19}, {6, 8, 12, 13}, {4, 5}, {0}};
    CHECK_EQ(ParetoFront::non_dominated_sort(sort4), sort4_exp);
    CHECK_EQ(ParetoFront::non_dominated_indices(sort4), sort4_exp[0]);

    // 1D non-dominated sort with ties.
    auto fronts1 = ParetoFront::non_dominated_sort({{2.0}, {1.0}, {2.0}, {3.0}, {1.0}});
    CHECK_EQ(fronts1, (std::vector<std::vector<int>>{{1, 4}, {0, 2}, {3}}));

    // Crowding distance: pymoo oracles (Zdt1Sub and CrowdTies).
    const std::vector<std::vector<double>> zdt1_sub = {
        {0.0, 1.0},       {0.102041, 0.680562}, {0.204082, 0.548246}, {0.306122, 0.446717},
        {0.408163, 0.361123}, {0.510204, 0.285714}, {0.612245, 0.217539}, {0.714286, 0.154846},
        {0.816327, 0.096492}, {0.918367, 0.041685}};
    const std::vector<double> zdt1_cd_exp = {
        std::numeric_limits<double>::infinity(), 0.693627202606867,  0.4662384593450485,
        0.417484135349285,                       0.3902290506422208, 0.37205235508804513,
        0.35878323167872767,                     0.3485350356262814, 0.3403049197468997,
        std::numeric_limits<double>::infinity()};
    auto cd = ParetoFront::crowding_distance(zdt1_sub);
    CHECK_EQ(cd.size(), zdt1_cd_exp.size());
    for (std::size_t i = 0; i < cd.size(); ++i) {
        if (std::isinf(zdt1_cd_exp[i]))
            CHECK_TRUE(std::isinf(cd[i]) && cd[i] > 0.0);
        else
            CHECK_NEAR(cd[i], zdt1_cd_exp[i], 1E-12);
    }

    const std::vector<std::vector<double>> crowd_ties = {
        {0.9, 0.3, 0.9}, {0.6, 0.1, 0.7}, {0.5, 0.8, 1.0}, {0.3, 0.3, 0.0},
        {0.2, 0.2, 0.5}, {0.2, 0.2, 0.9}, {0.3, 0.4, 0.3}, {0.7, 0.5, 0.1}};
    const std::vector<double> ties_exp = {
        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(), 0.38571428571428557,
        0.9714285714285715,                      1.3};
    auto cd_ties = ParetoFront::crowding_distance(crowd_ties);
    for (std::size_t i = 0; i < cd_ties.size(); ++i) {
        if (std::isinf(ties_exp[i]))
            CHECK_TRUE(std::isinf(cd_ties[i]) && cd_ties[i] > 0.0);
        else
            CHECK_NEAR(cd_ties[i], ties_exp[i], 1E-12);
    }

    // Indexed crowding_distance validates only referenced rows.
    auto cd_idx = ParetoFront::crowding_distance(
        {{std::numeric_limits<double>::infinity(), 0.0}, {0.0, 1.0}, {0.5, 0.5}, {1.0, 0.0}},
        {1, 2, 3});
    CHECK_TRUE(std::isinf(cd_idx[0]));
    CHECK_NEAR(cd_idx[1], 2.0, 1E-12);
    CHECK_TRUE(std::isinf(cd_idx[2]));

    // Hypervolume: 1D, 2D, 3D, 4D, 5D pymoo/moocore oracles!
    CHECK_NEAR(ParetoFront::hypervolume({{0.3}, {0.7}, {0.1}}, {1.0}), 0.9, 1E-14);
    CHECK_EQ(ParetoFront::hypervolume({}, {1.0, 1.0}), 0.0);

    const std::vector<std::vector<double>> hv2 = {
        {0.79, 0.094}, {0.265, 0.95}, {0.422, 0.963}, {0.947, 0.574}, {0.048, 0.988},
        {0.309, 0.563}, {0.777, 0.463}, {0.998, 0.496}, {0.121, 0.105}, {0.419, 0.664},
        {0.107, 0.411}, {0.341, 0.993}, {0.091, 0.935}, {0.051, 0.404}, {0.371, 0.969},
        {0.275, 0.243}, {0.899, 0.257}, {0.124, 0.467}, {0.668, 0.674}, {0.415, 0.923},
        {0.626, 0.726}, {0.134, 0.513}, {0.944, 0.98},  {0.947, 0.823}, {0.329, 0.87},
        {0.28, 0.07},   {0.757, 0.661}, {0.679, 0.274}, {0.838, 0.97},  {0.471, 0.235}};
    CHECK_NEAR(ParetoFront::hypervolume(hv2, {1.1, 1.1}), 1.0518610000000002, 1E-12);

    const std::vector<std::vector<double>> hv3 = {
        {0.099, 0.001, 0.241}, {0.811, 0.495, 0.462}, {0.248, 0.099, 0.479},
        {0.852, 0.07, 0.298},  {0.281, 0.623, 0.923}, {0.002, 0.091, 0.493},
        {0.641, 0.713, 0.749}, {0.276, 0.31, 0.672},  {0.45, 0.494, 0.177},
        {0.127, 0.789, 0.717}, {0.517, 0.41, 0.39},   {0.981, 0.556, 0.321},
        {0.626, 0.017, 0.84},  {0.093, 0.681, 0.452}, {0.963, 0.088, 0.56},
        {0.386, 0.65, 0.307},  {0.727, 0.111, 0.679}, {0.75, 0.21, 0.916},
        {0.913, 0.501, 0.251}, {0.049, 0.034, 0.2},   {0.985, 0.077, 0.741},
        {0.908, 0.16, 0.999},  {0.499, 0.961, 0.895}, {0.84, 0.693, 0.747},
        {0.21, 0.625, 0.88},   {0.12, 0.184, 0.144},  {0.607, 0.944, 0.945},
        {0.937, 0.211, 0.446}, {0.128, 0.221, 0.658}, {0.646, 0.238, 0.431}};
    CHECK_NEAR(ParetoFront::hypervolume(hv3, {1.1, 1.1, 1.1}), 1.1157605880000003, 1E-12);

    const std::vector<std::vector<double>> hv4 = {
        {0.699, 0.504, 0.274, 0.635}, {0.285, 0.147, 0.775, 0.552},
        {0.357, 0.222, 0.953, 0.765}, {0.695, 0.099, 0.142, 0.812},
        {0.181, 0.962, 0.204, 0.063}, {0.63, 0.151, 0.619, 0.986},
        {0.794, 0.466, 0.531, 0.029}, {0.75, 0.894, 0.26, 0.392},
        {0.39, 0.068, 0.454, 0.723},  {0.324, 0.113, 0.334, 0.3},
        {0.808, 0.185, 0.923, 0.131}, {0.829, 0.615, 0.89, 0.412},
        {0.222, 0.47, 0.721, 0.196},  {0.436, 0.164, 0.334, 0.007},
        {0.574, 0.277, 0.9, 0.096},   {0.901, 0.866, 0.811, 0.187},
        {0.106, 0.675, 0.588, 0.587}, {0.644, 0.587, 0.767, 0.605},
        {0.168, 0.966, 0.816, 0.665}, {0.778, 0.699, 0.805, 0.622},
        {0.788, 0.944, 0.753, 0.595}, {0.314, 0.373, 0.97, 0.046},
        {0.719, 0.956, 0.304, 0.492}, {0.09, 0.803, 0.525, 0.744},
        {0.426, 0.043, 0.809, 0.077}};
    CHECK_NEAR(ParetoFront::hypervolume(hv4, {1.1, 1.1, 1.1, 1.1}), 0.7270534687860003, 1E-12);

    const std::vector<std::vector<double>> hv5 = {
        {0.377, 0.868, 0.718, 0.865, 0.485}, {0.335, 0.779, 0.865, 0.162, 0.365},
        {0.495, 0.359, 0.336, 0.584, 0.01},  {0.106, 0.537, 0.746, 0.283, 0.534},
        {0.324, 0.943, 0.033, 0.947, 0.761}, {0.57, 0.82, 0.905, 0.518, 0.063},
        {0.672, 0.378, 0.655, 0.529, 0.357}, {0.391, 0.176, 0.158, 0.581, 0.684},
        {0.966, 0.227, 0.303, 0.495, 0.989}, {0.373, 0.257, 0.443, 0.273, 0.944},
        {0.218, 0.693, 0.639, 0.254, 0.448}, {0.877, 0.064, 0.18, 0.722, 0.489},
        {0.607, 0.03, 0.835, 0.348, 0.856},  {0.965, 0.965, 0.401, 0.549, 0.721},
        {0.328, 0.466, 0.267, 0.45, 0.706},  {0.606, 0.17, 0.895, 0.779, 0.641},
        {0.714, 0.715, 0.264, 0.055, 0.437}, {0.913, 0.22, 0.758, 0.969, 0.53},
        {0.822, 0.26, 0.854, 0.471, 0.302},  {0.061, 0.458, 0.078, 0.539, 0.354}};
    CHECK_NEAR(ParetoFront::hypervolume(hv5, {1.0, 1.0, 1.0, 1.0, 1.0}), 0.23682475882153303,
               1E-12);

    // Generational distance & Inverted generational distance: pymoo Dtlz2 oracle.
    const std::vector<std::vector<double>> dtlz2_front3 = {
        {0.0, 0.0, 1.0},          {0.0, 0.196116, 0.980581}, {0.0, 0.447214, 0.894427},
        {0.0, 0.707107, 0.707107}, {0.0, 0.894427, 0.447214}, {0.0, 0.980581, 0.196116},
        {0.0, 1.0, 0.0},          {0.196116, 0.0, 0.980581}, {0.235702, 0.235702, 0.942809},
        {0.267261, 0.534522, 0.801784}, {0.267261, 0.801784, 0.534522},
        {0.235702, 0.942809, 0.235702}, {0.196116, 0.980581, 0.0}, {0.447214, 0.0, 0.894427},
        {0.534522, 0.267261, 0.801784}, {0.57735, 0.57735, 0.57735},
        {0.534522, 0.801784, 0.267261}, {0.447214, 0.894427, 0.0}, {0.707107, 0.0, 0.707107},
        {0.801784, 0.267261, 0.534522}, {0.801784, 0.534522, 0.267261},
        {0.707107, 0.707107, 0.0},      {0.894427, 0.0, 0.447214},
        {0.942809, 0.235702, 0.235702}, {0.894427, 0.447214, 0.0},
        {0.980581, 0.0, 0.196116},      {0.980581, 0.196116, 0.0}, {1.0, 0.0, 0.0}};
    const std::vector<std::vector<double>> approx_dtlz2 = {
        {0.0, 0.0, 1.082167},       {0.0, 0.725633, 0.725633}, {0.0, 1.02022, 0.0},
        {0.29214, 0.58428, 0.876421}, {0.19954, 0.997701, 0.0}, {0.633373, 0.633373, 0.633373},
        {0.774058, 0.0, 0.774058},  {0.732211, 0.732211, 0.0}, {0.97115, 0.485576, 0.0},
        {1.042548, 0.0, 0.0}};
    CHECK_NEAR(ParetoFront::generational_distance(approx_dtlz2, dtlz2_front3),
               0.05946817146001222, 1E-12);
    CHECK_NEAR(ParetoFront::inverted_generational_distance(approx_dtlz2, dtlz2_front3),
               0.2116873790149823, 1E-12);
    CHECK_NEAR(ParetoFront::hypervolume(dtlz2_front3, {1.1, 1.1, 1.1}), 0.6884866769400563, 1E-12);
}

}  // namespace

int main() {
    test_dijkstra_and_network_v230();
    test_dynamic_programming_v230();
    test_knapsack_v230();
    test_pareto_front_v230();
    return chtest::summary("numerics_v230_dynamic_pareto");
}
