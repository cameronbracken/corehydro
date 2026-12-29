// ported from: Numerics/Mathematics/Optimization/Dynamic/DynamicProgramming.cs @ f97fb00
//
// Discrete dynamic programming over integer states and decisions: finite-horizon backward
// recursion with deterministic or stochastic (Markov) transitions, forward simulation, and
// value iteration for stationary infinite-horizon problems. Serial execution (the C#
// `UseParallel` flag is retained as a no-op setting for API parity; states within a stage are
// independent so serial and parallel results are identical).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::optimization {

// Writes the outcome distribution of a stochastic stage transition into caller-owned buffers.
// Signature: (stage, state, decision, next_states, probabilities) -> outcome_count.
// Zero or a negative return value marks the decision infeasible.
using TransitionDistribution =
    std::function<int(int, int, int, std::vector<int>&, std::vector<double>&)>;

// The state and decision path of a forward simulation of a dynamic programming policy.
class DynamicProgrammingPath {
   public:
    DynamicProgrammingPath(std::vector<int> states, std::vector<int> decisions,
                           std::vector<double> stage_values, double total_value)
        : states_(std::move(states)),
          decisions_(std::move(decisions)),
          stage_values_(std::move(stage_values)),
          total_value_(total_value) {}

    // Visited states: element t is the state at the start of stage t, and the last element is
    // the terminal state (length T + 1).
    const std::vector<int>& states() const { return states_; }

    // Decision taken at each stage (length T).
    const std::vector<int>& decisions() const { return decisions_; }

    // Undiscounted stage cost or reward of each decision (length T).
    const std::vector<double>& stage_values() const { return stage_values_; }

    // Discounted total value accumulated backward from the terminal value.
    double total_value() const { return total_value_; }

   private:
    std::vector<int> states_;
    std::vector<int> decisions_;
    std::vector<double> stage_values_;
    double total_value_ = 0.0;
};

// Discrete finite-horizon and infinite-horizon dynamic programming solver.
class DynamicProgramming {
   public:
    // Constructs a deterministic dynamic programming problem.
    DynamicProgramming(int stages, int states, int decisions,
                       std::function<double(int, int, int)> stage_value,
                       std::function<int(int, int, int)> transition)
        : stage_value_(std::move(stage_value)),
          transition_(std::move(transition)),
          stages_(stages),
          states_(states),
          decisions_(decisions),
          max_outcomes_(1) {
        validate_dimensions(stages, states, decisions);
        if (!stage_value_) throw std::invalid_argument("The stage value function cannot be null.");
        if (!transition_) throw std::invalid_argument("The transition function cannot be null.");
    }

    // Constructs a stochastic dynamic programming problem.
    DynamicProgramming(int stages, int states, int decisions,
                       std::function<double(int, int, int)> stage_value,
                       TransitionDistribution transition, int max_outcomes)
        : stage_value_(std::move(stage_value)),
          distribution_(std::move(transition)),
          stages_(stages),
          states_(states),
          decisions_(decisions),
          max_outcomes_(max_outcomes) {
        validate_dimensions(stages, states, decisions);
        if (max_outcomes < 1)
            throw std::out_of_range("The maximum number of outcomes must be at least 1.");
        if (!stage_value_) throw std::invalid_argument("The stage value function cannot be null.");
        if (!distribution_) throw std::invalid_argument("The transition function cannot be null.");
    }

    int stages() const { return stages_; }
    int states() const { return states_; }
    int decisions() const { return decisions_; }
    int max_outcomes() const { return max_outcomes_; }
    bool is_stochastic() const { return static_cast<bool>(distribution_); }

    // Whether stage values are rewards to maximize (default false = minimize costs).
    bool maximize = false;

    // Retained for API parity; C++ core executes serially with identical results.
    bool use_parallel = false;

    // Discount factor gamma in (0, 1]. Default = 1.0.
    double discount_factor() const { return discount_factor_; }
    void set_discount_factor(double value) {
        if (!(value > 0.0 && value <= 1.0))
            throw std::out_of_range("The discount factor must be in (0, 1].");
        discount_factor_ = value;
    }

    // Optional terminal value V_T(s), one per state; nullopt means zero.
    std::optional<std::vector<double>> terminal_value;

    bool is_solved() const { return is_solved_; }
    const std::vector<std::vector<double>>& value() const { return value_; }
    const std::vector<std::vector<int>>& policy() const { return policy_; }
    const std::vector<double>& steady_state_value() const { return steady_state_value_; }
    const std::vector<int>& steady_state_policy() const { return steady_state_policy_; }
    int steady_state_iterations() const { return steady_state_iterations_; }
    bool steady_state_converged() const { return steady_state_converged_; }

    // Solves the finite-horizon problem by backward recursion.
    void solve() {
        const int T = stages_;
        const int S = states_;
        std::vector<std::vector<double>> val(
            static_cast<std::size_t>(T + 1),
            std::vector<double>(static_cast<std::size_t>(S), 0.0));
        std::vector<std::vector<int>> pol(
            static_cast<std::size_t>(T),
            std::vector<int>(static_cast<std::size_t>(S), -1));

        std::vector<double> next = initial_value();
        val[static_cast<std::size_t>(T)] = next;

        std::vector<double> current(static_cast<std::size_t>(S), 0.0);
        std::vector<int> buf_states(static_cast<std::size_t>(max_outcomes_), 0);
        std::vector<double> buf_probs(static_cast<std::size_t>(max_outcomes_), 0.0);

        for (int t = T - 1; t >= 0; --t) {
            for (int s = 0; s < S; ++s) {
                int decision = -1;
                current[static_cast<std::size_t>(s)] =
                    solve_state(t, s, next, buf_states, buf_probs, decision);
                pol[static_cast<std::size_t>(t)][static_cast<std::size_t>(s)] = decision;
            }
            val[static_cast<std::size_t>(t)] = current;
            std::swap(next, current);
        }

        value_ = std::move(val);
        policy_ = std::move(pol);
        is_solved_ = true;
    }

    // Simulates the optimal policy of a deterministic problem forward from an initial state.
    DynamicProgrammingPath simulate(int initial_state) const {
        if (is_stochastic())
            throw std::runtime_error(
                "A stochastic problem needs a random number generator or an outcome sequence to "
                "simulate.");
        return simulate_core(initial_state, nullptr, nullptr);
    }

    // Simulates the optimal policy forward, sampling each transition outcome with `random`.
    DynamicProgrammingPath simulate(int initial_state, sampling::MersenneTwister& random) const {
        return simulate_core(initial_state, &random, nullptr);
    }

    // Simulates the optimal policy forward along a given sequence of outcome indices.
    DynamicProgrammingPath simulate(int initial_state, const std::vector<int>& outcomes) const {
        if (static_cast<int>(outcomes.size()) != stages_)
            throw std::invalid_argument("The outcome sequence must have one entry per stage.");
        return simulate_core(initial_state, nullptr, &outcomes);
    }

    // Solves the stationary infinite-horizon problem by value iteration.
    bool solve_steady_state(double tolerance = 1E-8, int max_iterations = 10000) {
        if (!(tolerance > 0.0) || std::isinf(tolerance))
            throw std::out_of_range("The tolerance must be positive and finite.");
        if (max_iterations < 1)
            throw std::out_of_range("The maximum number of iterations must be at least 1.");

        const int S = states_;
        const int A = decisions_;
        const int K = max_outcomes_;

        // Cache the stationary model evaluated at stage 0.
        std::vector<double> cost(static_cast<std::size_t>(S) * static_cast<std::size_t>(A), 0.0);
        std::vector<int> count(static_cast<std::size_t>(S) * static_cast<std::size_t>(A), 0);
        std::vector<int> next_states(
            static_cast<std::size_t>(S) * static_cast<std::size_t>(A) *
                static_cast<std::size_t>(K),
            0);
        std::vector<double> probabilities(
            static_cast<std::size_t>(S) * static_cast<std::size_t>(A) *
                static_cast<std::size_t>(K),
            0.0);
        std::vector<int> buffer_states(static_cast<std::size_t>(K), 0);
        std::vector<double> buffer_probs(static_cast<std::size_t>(K), 0.0);

        for (int s = 0; s < S; ++s) {
            for (int a = 0; a < A; ++a) {
                std::size_t sa = static_cast<std::size_t>(s) * static_cast<std::size_t>(A) +
                                 static_cast<std::size_t>(a);
                double c = stage_value_(0, s, a);
                cost[sa] = c;
                if (!is_finite(c)) continue;
                int n = outcomes(0, s, a, buffer_states, buffer_probs);
                count[sa] = n;
                std::size_t offset = sa * static_cast<std::size_t>(K);
                for (int k = 0; k < n; ++k) {
                    next_states[offset + static_cast<std::size_t>(k)] =
                        buffer_states[static_cast<std::size_t>(k)];
                    probabilities[offset + static_cast<std::size_t>(k)] =
                        buffer_probs[static_cast<std::size_t>(k)];
                }
            }
        }

        std::vector<double> v = initial_value();
        std::vector<double> v_new(static_cast<std::size_t>(S), 0.0);
        std::vector<int> pol(static_cast<std::size_t>(S), -1);
        const bool max_mode = maximize;
        const double gamma = discount_factor_;
        const double worst_val = worst();
        bool converged = false;
        int iteration = 0;

        while (iteration < max_iterations) {
            ++iteration;
            double delta = 0.0;
            for (int s = 0; s < S; ++s) {
                double best = worst_val;
                int best_decision = -1;
                for (int a = 0; a < A; ++a) {
                    std::size_t sa = static_cast<std::size_t>(s) * static_cast<std::size_t>(A) +
                                     static_cast<std::size_t>(a);
                    int n = count[sa];
                    if (n <= 0) continue;
                    double expected = 0.0;
                    std::size_t offset = sa * static_cast<std::size_t>(K);
                    for (int k = 0; k < n; ++k) {
                        double p = probabilities[offset + static_cast<std::size_t>(k)];
                        if (p == 0.0) continue;
                        expected +=
                            p * v[static_cast<std::size_t>(
                                    next_states[offset + static_cast<std::size_t>(k)])];
                    }
                    double candidate = cost[sa] + gamma * expected;
                    if (!is_finite(candidate)) continue;
                    if (best_decision < 0 || (max_mode ? candidate > best : candidate < best)) {
                        best = candidate;
                        best_decision = a;
                    }
                }
                std::size_t us = static_cast<std::size_t>(s);
                v_new[us] = best;
                pol[us] = best_decision;
                double old = v[us];
                if (best != old) {
                    double d = std::fabs(best - old);
                    if (!(d <= delta))
                        delta = std::isnan(d) ? std::numeric_limits<double>::infinity() : d;
                }
            }
            std::swap(v, v_new);
            if (delta <= tolerance) {
                converged = true;
                break;
            }
        }

        steady_state_value_ = std::move(v);
        steady_state_policy_ = std::move(pol);
        steady_state_iterations_ = iteration;
        steady_state_converged_ = converged;
        return converged;
    }

   private:
    static constexpr double kProbabilitySumTolerance = 1E-8;

    std::function<double(int, int, int)> stage_value_;
    std::function<int(int, int, int)> transition_;
    TransitionDistribution distribution_;
    int stages_ = 0;
    int states_ = 0;
    int decisions_ = 0;
    int max_outcomes_ = 1;
    double discount_factor_ = 1.0;

    bool is_solved_ = false;
    std::vector<std::vector<double>> value_;
    std::vector<std::vector<int>> policy_;
    std::vector<double> steady_state_value_;
    std::vector<int> steady_state_policy_;
    int steady_state_iterations_ = 0;
    bool steady_state_converged_ = false;

    double worst() const {
        return maximize ? -std::numeric_limits<double>::infinity()
                        : std::numeric_limits<double>::infinity();
    }

    static void validate_dimensions(int stages, int states, int decisions) {
        if (stages < 1) throw std::out_of_range("The number of stages must be at least 1.");
        if (states < 1) throw std::out_of_range("The number of states must be at least 1.");
        if (decisions < 1) throw std::out_of_range("The number of decisions must be at least 1.");
    }

    std::vector<double> initial_value() const {
        std::vector<double> v(static_cast<std::size_t>(states_), 0.0);
        if (!terminal_value.has_value()) return v;
        if (static_cast<int>(terminal_value->size()) != states_)
            throw std::invalid_argument("The terminal value must have one entry per state.");
        double worst_val = worst();
        for (int s = 0; s < states_; ++s) {
            std::size_t us = static_cast<std::size_t>(s);
            v[us] = is_finite((*terminal_value)[us]) ? (*terminal_value)[us] : worst_val;
        }
        return v;
    }

    int outcomes(int t, int s, int a, std::vector<int>& next_states,
                 std::vector<double>& probabilities) const {
        if (transition_) {
            int ns = transition_(t, s, a);
            if (ns == -1) return 0;
            if (ns < 0 || ns >= states_)
                throw std::runtime_error("The transition from state " + std::to_string(s) +
                                         " with decision " + std::to_string(a) + " at stage " +
                                         std::to_string(t) + " returned state " +
                                         std::to_string(ns) + ", outside 0.." +
                                         std::to_string(states_ - 1) + ".");
            next_states[0] = ns;
            probabilities[0] = 1.0;
            return 1;
        }

        int n = distribution_(t, s, a, next_states, probabilities);
        if (n <= 0) return 0;
        if (n > max_outcomes_)
            throw std::runtime_error("The transition from state " + std::to_string(s) +
                                     " with decision " + std::to_string(a) + " at stage " +
                                     std::to_string(t) + " wrote " + std::to_string(n) +
                                     " outcomes, more than the maximum of " +
                                     std::to_string(max_outcomes_) + ".");
        double sum = 0.0;
        for (int k = 0; k < n; ++k) {
            double p = probabilities[static_cast<std::size_t>(k)];
            int ns = next_states[static_cast<std::size_t>(k)];
            if (!(p >= 0.0) || std::isinf(p))
                throw std::runtime_error("The transition from state " + std::to_string(s) +
                                         " with decision " + std::to_string(a) + " at stage " +
                                         std::to_string(t) + " returned an invalid probability.");
            if (ns < 0 || ns >= states_)
                throw std::runtime_error("The transition from state " + std::to_string(s) +
                                         " with decision " + std::to_string(a) + " at stage " +
                                         std::to_string(t) + " returned state " +
                                         std::to_string(ns) + ", outside 0.." +
                                         std::to_string(states_ - 1) + ".");
            sum += p;
        }
        if (std::fabs(sum - 1.0) > kProbabilitySumTolerance)
            throw std::runtime_error("The outcome probabilities of the transition from state " +
                                     std::to_string(s) + " with decision " + std::to_string(a) +
                                     " at stage " + std::to_string(t) + " do not sum to 1.");
        return n;
    }

    double expected_value(int t, int s, int a, const std::vector<double>& next,
                          std::vector<int>& next_states,
                          std::vector<double>& probabilities) const {
        int n = outcomes(t, s, a, next_states, probabilities);
        if (n == 0) return std::numeric_limits<double>::quiet_NaN();
        if (transition_) return next[static_cast<std::size_t>(next_states[0])];
        double expected = 0.0;
        for (int k = 0; k < n; ++k) {
            double p = probabilities[static_cast<std::size_t>(k)];
            if (p == 0.0) continue;
            expected += p * next[static_cast<std::size_t>(next_states[static_cast<std::size_t>(k)])];
        }
        return expected;
    }

    double solve_state(int t, int s, const std::vector<double>& next,
                       std::vector<int>& buf_states, std::vector<double>& buf_probs,
                       int& best_decision) const {
        const bool max_mode = maximize;
        const double gamma = discount_factor_;
        double best = worst();
        best_decision = -1;
        for (int a = 0; a < decisions_; ++a) {
            double c = stage_value_(t, s, a);
            if (!is_finite(c)) continue;
            double expected = 0.0;
            if (transition_) {
                int ns = transition_(t, s, a);
                if (ns == -1) continue;
                if (ns < 0 || ns >= states_)
                    throw std::runtime_error("The transition from state " + std::to_string(s) +
                                             " with decision " + std::to_string(a) + " at stage " +
                                             std::to_string(t) + " returned state " +
                                             std::to_string(ns) + ", outside 0.." +
                                             std::to_string(states_ - 1) + ".");
                expected = next[static_cast<std::size_t>(ns)];
            } else {
                expected = expected_value(t, s, a, next, buf_states, buf_probs);
            }
            double candidate = c + gamma * expected;
            if (!is_finite(candidate)) continue;
            if (best_decision < 0 || (max_mode ? candidate > best : candidate < best)) {
                best = candidate;
                best_decision = a;
            }
        }
        return best;
    }

    DynamicProgrammingPath simulate_core(int initial_state, sampling::MersenneTwister* random,
                                         const std::vector<int>* outcome_seq) const {
        if (!is_solved_) throw std::runtime_error("Call solve before simulate.");
        if (initial_state < 0 || initial_state >= states_)
            throw std::out_of_range("The initial state must be in 0.." +
                                    std::to_string(states_ - 1) + ".");

        const int T = stages_;
        std::vector<int> path_states(static_cast<std::size_t>(T + 1), 0);
        std::vector<int> path_decisions(static_cast<std::size_t>(T), 0);
        std::vector<double> path_stage_values(static_cast<std::size_t>(T), 0.0);
        std::vector<int> next_states(static_cast<std::size_t>(max_outcomes_), 0);
        std::vector<double> probabilities(static_cast<std::size_t>(max_outcomes_), 0.0);

        int s = initial_state;
        for (int t = 0; t < T; ++t) {
            std::size_t ut = static_cast<std::size_t>(t);
            path_states[ut] = s;
            int a = policy_[ut][static_cast<std::size_t>(s)];
            if (a < 0)
                throw std::runtime_error("State " + std::to_string(s) +
                                         " has no feasible decision at stage " +
                                         std::to_string(t) + ".");
            path_decisions[ut] = a;
            path_stage_values[ut] = stage_value_(t, s, a);
            int n = outcomes(t, s, a, next_states, probabilities);
            int k = 0;
            if (outcome_seq != nullptr) {
                k = (*outcome_seq)[ut];
                if (k < 0 || k >= n)
                    throw std::out_of_range("The outcome index " + std::to_string(k) +
                                            " at stage " + std::to_string(t) + " is outside 0.." +
                                            std::to_string(n - 1) + ".");
            } else if (random != nullptr) {
                double u = random->next_double();
                double cumulative = 0.0;
                k = -1;
                for (int j = 0; j < n; ++j) {
                    double pj = probabilities[static_cast<std::size_t>(j)];
                    if (pj == 0.0) continue;
                    k = j;
                    cumulative += pj;
                    if (u < cumulative) break;
                }
            } else {
                k = 0;
            }
            s = next_states[static_cast<std::size_t>(k)];
        }
        path_states[static_cast<std::size_t>(T)] = s;

        double total = value_[static_cast<std::size_t>(T)][static_cast<std::size_t>(s)];
        for (int t = T - 1; t >= 0; --t)
            total = path_stage_values[static_cast<std::size_t>(t)] + discount_factor_ * total;
        return DynamicProgrammingPath(std::move(path_states), std::move(path_decisions),
                                      std::move(path_stage_values), total);
    }
};

}  // namespace corehydro::numerics::math::optimization
