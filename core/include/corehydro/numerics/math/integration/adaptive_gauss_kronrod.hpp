// ported from: Numerics/Mathematics/Integration/AdaptiveGaussKronrod.cs @ f97fb00
//
// Adaptive Gauss-Kronrod quadrature over the 10-point Gauss / 21-point Kronrod nested rule
// (G10K21), supporting both recursive LocalBisection (default) and QUADPACK QAGS (DQAGSE +
// Wynn epsilon DQELG + DQK21 error estimation).
//
// The free `integrate(...)` below is a corehydro addition with no C# counterpart, kept from the
// minimal port so its callers (VonMises::CDF and MultipleGrubbsBeckTest) do not change.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/integration/support/adaptive_gauss_kronrod_method.hpp"
#include "corehydro/numerics/math/integration/support/integration_status.hpp"
#include "corehydro/numerics/math/integration/support/integrator.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::math::integration {

/// A class that performs adaptive Gauss-Kronrod integration.
class AdaptiveGaussKronrod : public Integrator {
   public:
    using Recorder = std::function<void(double, double, double)>;

    /// Constructs a new adaptive Gauss-Kronrod rule. `function` is the function to integrate,
    /// `min` and `max` the finite bounds the integral is computed under.
    AdaptiveGaussKronrod(std::function<double(double)> function, double min, double max) {
        if (!is_finite(min)) throw std::out_of_range("The minimum value must be finite.");
        if (!is_finite(max)) throw std::out_of_range("The maximum value must be finite.");
        if (max <= min)
            throw std::out_of_range(
                "The maximum value cannot be less than or equal to the minimum value.");
        if (!function) throw std::invalid_argument("The function cannot be null.");
        function_ = std::move(function);
        a_ = min;
        b_ = max;
    }

   private:
    double a_ = 0.0, b_ = 0.0, squared_error_ = 0.0;
    int forced_acceptances_ = 0;
    std::function<double(double)> function_;
    AdaptiveGaussKronrodMethod method_ = AdaptiveGaussKronrodMethod::LocalBisection;

    // QUADPACK machine constants: d1mach(4) = 2^-52, d1mach(1) and d1mach(2).
    static constexpr double kEpmach = 2.220446049250313E-16;
    static constexpr double kUflow = 2.2250738585072014E-308;
    static constexpr double kOflow = std::numeric_limits<double>::max();

    // Maximum number of elements of the epsilon table (QUADPACK limexp).
    static constexpr int kEpsilonLimit = 50;

    // 10-point Gauss weights (symmetric, positive half).
    static constexpr double kWGauss[5] = {
        0.066671344308688137593568809893332,
        0.149451349150580593145776339657697,
        0.219086362515982043995534934228163,
        0.269266719309996355091226921569469,
        0.295524224714752870173892994651338
    };

    // 21-point Kronrod nodes (symmetric, positive half including 0).
    static constexpr double kXKronrod[11] = {
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
        0.000000000000000000000000000000000
    };

    // 21-point Kronrod weights.
    static constexpr double kWKronrod[11] = {
        0.011694638867371874278064396062192,
        0.032558162307964727478818972459390,
        0.054755896574351996031381300244580,
        0.075039674810919952767043140916190,
        0.093125454583697605535065465083366,
        0.109387158802297641899210590325805,
        0.123491976262065851077958109831074,
        0.134709217311473325928054001771707,
        0.142775938577060080797094273138717,
        0.147739104901338491374841515972068,
        0.149445554002916905664936468389821
    };

    struct Estimate {
        double area = 0.0;
        double error = 0.0;
        double abs_area = 0.0;
        double asc_area = 0.0;

        bool finite() const { return is_finite(area) && is_finite(error); }
    };

    struct RuleSums {
        double gauss = 0.0;
        double kronrod = 0.0;
        double abs_sum = 0.0;
    };

    struct QueueEntry {
        double error = 0.0;
        int sequence = 0;
        int slot = 0;
    };

    struct Outcome {
        double result = 0.0;
        double error = 0.0;
        int intervals = 0;
        bool limit_reached = false;
        bool not_converged = false;
    };

    // QAGS working storage.
    std::vector<double> scratch_;
    std::vector<double> intervals_;
    std::vector<int> slots_;
    std::vector<QueueEntry> queue_;
    std::vector<QueueEntry> skipped_;
    std::vector<double> values_;
    int capacity_ = 0;
    int count_ = 0;
    int sequence_counter_ = 0;
    int heap_count_ = 0;
    int skipped_count_ = 0;
    std::vector<double> epsilon_table_;
    std::vector<double> last_results_;
    bool budget_exhausted_ = false;

    double& lower_of(int s) { return intervals_[static_cast<std::size_t>(4 * s)]; }
    double& upper_of(int s) { return intervals_[static_cast<std::size_t>(4 * s + 1)]; }
    double& area_of(int s) { return intervals_[static_cast<std::size_t>(4 * s + 2)]; }
    double& error_of(int s) { return intervals_[static_cast<std::size_t>(4 * s + 3)]; }
    int& level_of(int s) { return slots_[static_cast<std::size_t>(2 * s)]; }
    int& sequence_of(int s) { return slots_[static_cast<std::size_t>(2 * s + 1)]; }
    int top_slot() const { return queue_[0].slot; }

   public:
    /// The unidimensional function to integrate.
    const std::function<double(double)>& function() const { return function_; }

    /// Gets or sets the adaptive strategy. Default = LocalBisection.
    AdaptiveGaussKronrodMethod method() const { return method_; }
    void set_method(AdaptiveGaussKronrodMethod value) { method_ = value; }

    /// The minimum value under which the integral must be computed.
    double min() const { return a_; }

    /// The maximum value under which the integral must be computed.
    double max() const { return b_; }

    /// The minimum recursion depth. Default = 0.
    int min_depth = 0;

    /// The maximum recursion depth. Default = 100.
    int max_depth = 100;

    /// Returns an approximate measure of the standard error of the integration.
    double standard_error() const { return standard_error_; }

    Recorder recorder;

    /// Evaluates the integral.
    void integrate() override {
        if (method_ != AdaptiveGaussKronrodMethod::Qags) {
            integrate_local();
            return;
        }
        standard_error_ = 0.0;
        clear_results();
        validate();
        Recorder rec = recorder;

        try {
            Outcome outcome = qags(a_, b_, interval_limit(), rec);
            result_ = outcome.result;
            standard_error_ = outcome.error;
            status_ = status_of(outcome.limit_reached, outcome.not_converged);
        } catch (...) {
            status_ = IntegrationStatus::Failure;
            if (report_failure) throw;
        }
    }

    /// Evaluates the integral over user-provided stratification bins.
    void integrate(const std::vector<sampling::StratificationBin>& bins) {
        if (method_ != AdaptiveGaussKronrodMethod::Qags) {
            integrate_local(bins);
            return;
        }
        standard_error_ = 0.0;
        clear_results();
        validate();
        Recorder rec = recorder;

        try {
            int limit = interval_limit();
            int used = 0;
            bool limit_reached = false, not_converged = false;
            double mu = 0.0, squared_error = 0.0;
            for (std::size_t i = 0; i < bins.size(); ++i) {
                int bin_limit =
                    std::max(1, limit - used - static_cast<int>(bins.size() - 1 - i));
                Outcome outcome =
                    qags(bins[i].lower_bound(), bins[i].upper_bound(), bin_limit, rec);
                mu += outcome.result;
                squared_error += outcome.error * outcome.error;
                used += outcome.intervals;
                limit_reached = limit_reached || outcome.limit_reached;
                not_converged = not_converged || outcome.not_converged;
            }

            result_ = mu;
            standard_error_ = std::sqrt(squared_error);
            status_ = status_of(limit_reached, not_converged);
        } catch (...) {
            status_ = IntegrationStatus::Failure;
            if (report_failure) throw;
        }
    }

   protected:
    void validate() override {
        if (method_ != AdaptiveGaussKronrodMethod::Qags) {
            Integrator::validate();
            return;
        }
        if (min_iterations < 1)
            throw std::out_of_range(
                "The minimum number of iterations must be greater than or equal to 1.");
        if (min_function_evaluations < 1)
            throw std::out_of_range(
                "The minimum number of function evaluations must be greater than or equal to 1.");
        if (max_iterations < 1)
            throw std::out_of_range("The maximum number of iterations must be greater than 1.");
        if (max_function_evaluations < 1)
            throw std::out_of_range(
                "The maximum number of function evaluations must be greater than 1.");
        if (!(relative_tolerance >= 0.0 && relative_tolerance <= 1.0))
            throw std::out_of_range("The relative tolerance must be between 0 and 1.");
        if (!(absolute_tolerance >= 0.0 && absolute_tolerance <= 1.0))
            throw std::out_of_range("The absolute tolerance must be between 0 and 1.");
        if (absolute_tolerance == 0.0 && relative_tolerance < std::max(50.0 * kEpmach, 5E-29))
            throw std::out_of_range(
                "When the absolute tolerance is zero, the relative tolerance must be at least "
                "max(50 eps, 5E-29).");
    }

   private:
    double standard_error_ = 0.0;

    struct Eval {
        double kronrod = 0.0;
        double gauss = 0.0;
        std::array<double, 21>* nodes = nullptr;
        std::array<double, 21>* values = nullptr;
    };
    std::vector<std::unique_ptr<std::array<double, 21>>> node_pool_;
    std::vector<std::unique_ptr<std::array<double, 21>>> value_pool_;

    static constexpr std::array<double, 21> capture_weights() {
        std::array<double, 21> weights{};
        weights[0] = kWKronrod[10];
        for (int i = 0; i < 10; ++i) {
            weights[2 * i + 1] = kWKronrod[i];
            weights[2 * i + 2] = kWKronrod[i];
        }
        return weights;
    }

    std::array<double, 21>& rent(
        std::vector<std::unique_ptr<std::array<double, 21>>>& pool, int slot) {
        if (slot >= static_cast<int>(pool.size())) pool.resize(static_cast<std::size_t>(slot + 1));
        auto& entry = pool[static_cast<std::size_t>(slot)];
        if (!entry) entry = std::make_unique<std::array<double, 21>>();
        return *entry;
    }

    void integrate_local() {
        squared_error_ = 0.0;
        forced_acceptances_ = 0;
        standard_error_ = 0.0;
        clear_results();
        validate();
        Recorder record = recorder;

        try {
            Eval whole = evaluate_gauss_kronrod(a_, b_, 0, static_cast<bool>(record));
            result_ = adaptive_gk(a_, b_, max_depth, whole, a_, b_, 0, record);
            standard_error_ = std::sqrt(squared_error_);

            if (function_evaluations_ >= max_function_evaluations) {
                status_ = IntegrationStatus::MaximumFunctionEvaluationsReached;
            } else if (forced_acceptances_ > 0) {
                status_ = IntegrationStatus::MaximumIterationsReached;
            } else {
                status_ = IntegrationStatus::Success;
            }
        } catch (...) {
            status_ = IntegrationStatus::Failure;
            if (report_failure) throw;
        }
    }

    void integrate_local(const std::vector<sampling::StratificationBin>& bins) {
        squared_error_ = 0.0;
        forced_acceptances_ = 0;
        standard_error_ = 0.0;
        clear_results();
        validate();
        Recorder record = recorder;

        try {
            double mu = 0.0;
            for (std::size_t i = 0; i < bins.size(); ++i) {
                double bin_a = bins[i].lower_bound();
                double bin_b = bins[i].upper_bound();
                Eval whole = evaluate_gauss_kronrod(bin_a, bin_b, 0, static_cast<bool>(record));
                mu += adaptive_gk(bin_a, bin_b, max_depth, whole, bin_a, bin_b, 0, record);
            }

            result_ = mu;
            standard_error_ = std::sqrt(squared_error_);

            if (function_evaluations_ >= max_function_evaluations) {
                status_ = IntegrationStatus::MaximumFunctionEvaluationsReached;
            } else if (forced_acceptances_ > 0) {
                status_ = IntegrationStatus::MaximumIterationsReached;
            } else {
                status_ = IntegrationStatus::Success;
            }
        } catch (...) {
            status_ = IntegrationStatus::Failure;
            if (report_failure) throw;
        }
    }

    Eval evaluate_gauss_kronrod(double a, double b, int slot, bool capture) {
        double center = 0.5 * (a + b);
        double half_length = 0.5 * (b - a);

        double result_gauss = 0.0;
        double result_kronrod = 0.0;
        std::array<double, 21>* nodes = capture ? &rent(node_pool_, slot) : nullptr;
        std::array<double, 21>* values = capture ? &rent(value_pool_, slot) : nullptr;

        double f0 = function_(center);
        result_kronrod += kWKronrod[10] * f0;
        function_evaluations_++;
        if (nodes) {
            (*nodes)[0] = center;
            (*values)[0] = f0;
        }

        for (int i = 0; i < 10; ++i) {
            double abscissa = half_length * kXKronrod[i];
            double fval1 = function_(center - abscissa);
            double fval2 = function_(center + abscissa);
            double fsum = fval1 + fval2;

            result_kronrod += kWKronrod[i] * fsum;
            if (i % 2 == 1) {
                int gauss_index = i / 2;
                result_gauss += kWGauss[gauss_index] * fsum;
            }

            function_evaluations_ += 2;
            if (nodes) {
                (*nodes)[static_cast<std::size_t>(2 * i + 1)] = center - abscissa;
                (*nodes)[static_cast<std::size_t>(2 * i + 2)] = center + abscissa;
                (*values)[static_cast<std::size_t>(2 * i + 1)] = fval1;
                (*values)[static_cast<std::size_t>(2 * i + 2)] = fval2;
            }
        }

        result_gauss *= half_length;
        result_kronrod *= half_length;

        return {result_kronrod, result_gauss, nodes, values};
    }

    double adaptive_gk(double a, double b, int depth, const Eval& whole, double a0, double b0,
                       int level, const Recorder& record) {
        double error = std::fabs(whole.kronrod - whole.gauss);
        double tolerance_scaled = relative_tolerance * std::fabs(b - a) / std::fabs(b0 - a0);

        bool absolute_tolerance_reached = error <= absolute_tolerance;
        bool relative_tolerance_reached = error <= tolerance_scaled * std::fabs(whole.kronrod);

        if (depth <= 0 || std::fabs(a - b) <= kDoubleMachineEpsilon ||
            function_evaluations_ >= max_function_evaluations ||
            (function_evaluations_ >= min_function_evaluations && depth <= max_depth - min_depth &&
             (absolute_tolerance_reached || relative_tolerance_reached))) {
            if (!is_finite(whole.kronrod))
                throw std::runtime_error(
                    "The integrand produced a NaN or infinite estimate on an accepted interval, "
                    "so the integral cannot be finite.");

            if (!absolute_tolerance_reached && !relative_tolerance_reached) forced_acceptances_++;

            squared_error_ += error * error;
            if (record && whole.nodes && whole.values) {
                constexpr auto weights = capture_weights();
                double half_length = 0.5 * (b - a);
                for (int j = 0; j < 21; ++j)
                    record((*whole.nodes)[static_cast<std::size_t>(j)],
                           weights[static_cast<std::size_t>(j)] * half_length,
                           (*whole.values)[static_cast<std::size_t>(j)]);
            }
            return whole.kronrod;
        } else {
            double m = (a + b) / 2.0;
            Eval left = evaluate_gauss_kronrod(a, m, 2 * level + 1, static_cast<bool>(record));
            Eval right = evaluate_gauss_kronrod(m, b, 2 * level + 2, static_cast<bool>(record));
            double left_result = adaptive_gk(a, m, depth - 1, left, a0, b0, level + 1, record);
            double right_result = adaptive_gk(m, b, depth - 1, right, a0, b0, level + 1, record);
            return left_result + right_result;
        }
    }

    int interval_limit() const { return std::max(1, (max_function_evaluations / 21 + 1) / 2); }

    IntegrationStatus status_of(bool limit_reached, bool not_converged) const {
        if (limit_reached || function_evaluations_ >= max_function_evaluations)
            return IntegrationStatus::MaximumFunctionEvaluationsReached;
        if (not_converged) return IntegrationStatus::MaximumIterationsReached;
        return IntegrationStatus::Success;
    }

    Outcome qags(double lower, double upper, int limit, const Recorder& recorder_cb) {
        count_ = 0;
        heap_count_ = 0;
        skipped_count_ = 0;
        sequence_counter_ = 0;
        budget_exhausted_ = false;
        bool record = static_cast<bool>(recorder_cb);
        if (scratch_.empty()) scratch_.assign(42, 0.0);
        double epsabs = absolute_tolerance, epsrel = relative_tolerance;

        // First approximation: the whole range, or the uniform MinDepth partition of it.
        int split = std::max(0, std::min(std::min(min_depth, max_depth), 30));
        while (split > 0 && (1 << split) > limit) split--;

        double result = 0.0, abserr = 0.0, defabs = 0.0, resabs = 0.0;
        double sum_area = 0.0, sum_error = 0.0, sum_abs = 0.0, sum_asc = 0.0;
        bool root_tested = false;
        if (split == 0) {
            Estimate root = kronrod21(lower, upper, 0);
            if (root.finite()) {
                result = root.area;
                abserr = root.error;
                defabs = root.abs_area;
                resabs = root.asc_area;
                double root_bound = std::max(epsabs, epsrel * std::fabs(result));
                bool root_converged = function_evaluations_ >= min_function_evaluations &&
                                      ((abserr <= root_bound && abserr != resabs) || abserr == 0.0);
                bool root_roundoff = abserr <= 100.0 * kEpmach * defabs && abserr > root_bound;
                if (root_converged || root_roundoff || limit == 1) {
                    if (record) report_interval(recorder_cb, lower, upper, scratch_, 0);
                    return Outcome{result, abserr, 1, !root_converged && !root_roundoff,
                                   !root_converged && root_roundoff};
                }
                place_finite(allocate(), lower, upper, 0, root, 0, record, sum_area, sum_error);
                root_tested = true;
            } else {
                int slot = allocate();
                store(slot, lower, upper, 0, root, 0, record);
                resolve(slot, lower, upper, 0, limit, record, sum_area, sum_error, sum_abs,
                        sum_asc);
                result = sum_area;
                abserr = sum_error;
                defabs = sum_abs;
                resabs = sum_asc;
            }
        } else {
            partition(lower, upper, 0, split, limit, record, sum_area, sum_error, sum_abs, sum_asc);
            result = sum_area;
            abserr = sum_error;
            defabs = sum_abs;
            resabs = sum_asc;
        }

        if (budget_exhausted_) return composite(sum_error, 1, false, recorder_cb);

        double dres = std::fabs(result);
        double errbnd = std::max(epsabs, epsrel * dres);
        int ier = 0;
        if (!root_tested) {
            bool converged = function_evaluations_ >= min_function_evaluations &&
                             ((abserr <= errbnd && abserr != resabs) || abserr == 0.0);
            if (converged) return composite(abserr, 0, false, recorder_cb);
            if (abserr <= 100.0 * kEpmach * defabs && abserr > errbnd) ier = 2;
            if (count_ >= limit) ier = 1;
            if (ier != 0) return composite(abserr, ier, false, recorder_cb);
        }

        // Initialization.
        double first_sum = result, second_sum = 0.0;
        bool table_ready = false;
        double area = result;
        double errsum = abserr;
        abserr = kOflow;
        int nres = 0;
        int numrl2 = 2;
        int ktmin = 0;
        bool extrap = false, noext = false;
        int iroff1 = 0, iroff2 = 0, iroff3 = 0, ierro = 0;
        int ksgn = dres >= (1.0 - 50.0 * kEpmach) * defabs ? 1 : -1;
        double small = 0.0, erlarg = 0.0, ertest = 0.0, correc = 0.0;
        double retired_error = 0.0;
        bool retired = false, forced = false;
        int bisections = 0;
        double small_start = 0.375 * std::fabs(upper - lower);
        if (!root_tested) {
            double widest = 0.0;
            for (int k = 0; k < count_; ++k) widest = std::max(widest, width_of(k));
            small = 0.75 * widest;
            erlarg = errsum;
            ertest = errbnd;
            numrl2 = 1;
            bisections = 1;
        }

        while (true) {
            while (heap_count_ > 0 && !can_bisect(top_slot())) {
                int s = pop_top();
                retired_error += error_of(s);
                retired = true;
            }
            if (heap_count_ == 0) {
                if (skipped_count_ > 0) {
                    restore_skipped();
                    continue;
                }
                forced = true;
                break;
            }
            if (retired && errsum - retired_error <= errbnd &&
                function_evaluations_ >= min_function_evaluations) {
                forced = true;
                break;
            }

            int maxerr = pop_top();
            double errmax = error_of(maxerr);
            double a1 = lower_of(maxerr);
            double b2 = upper_of(maxerr);
            double b1 = 0.5 * (a1 + b2);
            double a2 = b1;
            double erlast = errmax;
            int level = level_of(maxerr) + 1;
            Estimate left, right;
            bisect(a1, b2, left, right);
            bisections++;
            iterations_++;

            double area12 = 0.0, erro12 = 0.0;
            if (left.finite() && right.finite()) {
                area12 = left.area + right.area;
                erro12 = left.error + right.error;
                errsum = errsum + erro12 - errmax;
                area = area + area12 - area_of(maxerr);
                if (left.asc_area != left.error && right.asc_area != right.error &&
                    function_evaluations_ >= min_function_evaluations) {
                    if (!(std::fabs(area_of(maxerr) - area12) > 1E-5 * std::fabs(area12) ||
                          erro12 < 0.99 * errmax)) {
                        if (extrap)
                            iroff2++;
                        else
                            iroff1++;
                    }
                    if (count_ + 1 > 10 && erro12 > errmax) iroff3++;
                }

                int last = allocate();
                if (right.error > left.error) {
                    store(last, a1, b1, level, left, 0, record);
                    store(maxerr, a2, b2, level, right, 21, record);
                } else {
                    store(last, a2, b2, level, right, 21, record);
                    store(maxerr, a1, b1, level, left, 0, record);
                }
                push(last);
                push(maxerr);
            } else {
                double old_area = area_of(maxerr);
                double half_area = 0.0, half_error = 0.0, half_abs = 0.0, half_asc = 0.0;
                int last = allocate();
                if (left.finite())
                    place_finite(maxerr, a1, b1, level, left, 0, record, half_area, half_error);
                else
                    store(maxerr, a1, b1, level, left, 0, record);
                if (right.finite())
                    place_finite(last, a2, b2, level, right, 21, record, half_area, half_error);
                else
                    store(last, a2, b2, level, right, 21, record);
                if (!left.finite())
                    resolve(maxerr, a1, b1, level, limit, record, half_area, half_error, half_abs,
                            half_asc);
                if (!right.finite())
                    resolve(last, a2, b2, level, limit, record, half_area, half_error, half_abs,
                            half_asc);
                area12 = half_area;
                erro12 = half_error;
                errsum = errsum + erro12 - errmax;
                area = area + area12 - old_area;
                if (budget_exhausted_) return composite(errsum, 1, false, recorder_cb);
            }

            errbnd = std::max(epsabs, epsrel * std::fabs(area));

            if (iroff1 + iroff2 >= 10 || iroff3 >= 20) ier = 2;
            if (iroff2 >= 5) ierro = 3;
            if (count_ >= limit) ier = 1;

            bool minimum_met = function_evaluations_ >= min_function_evaluations;
            if (errsum <= errbnd && minimum_met) return composite(errsum, 0, false, recorder_cb);
            if (ier != 0) break;
            if (bisections == 1) {
                small = small_start;
                erlarg = errsum;
                ertest = errbnd;
                second_sum = area;
                continue;
            }
            if (noext) continue;
            erlarg -= erlast;
            if (std::fabs(b1 - a1) > small) erlarg += erro12;
            if (!extrap) {
                if (heap_count_ == 0 || width_of(top_slot()) > small) continue;
                extrap = true;
                skip_top();
            }

            bool do_extrapolate = true;
            if (ierro != 3 && erlarg > ertest) {
                while (heap_count_ > 0) {
                    if (width_of(top_slot()) > small) {
                        do_extrapolate = false;
                        break;
                    }
                    skip_top();
                }
            }
            if (!do_extrapolate) continue;

            if (!table_ready) {
                if (epsilon_table_.empty()) {
                    epsilon_table_.assign(static_cast<std::size_t>(kEpsilonLimit + 2), 0.0);
                    last_results_.assign(3, 0.0);
                }
                epsilon_table_[0] = first_sum;
                epsilon_table_[1] = second_sum;
                std::fill(last_results_.begin(), last_results_.end(), 0.0);
                table_ready = true;
            }
            numrl2++;
            if (numrl2 < 1 || numrl2 > static_cast<int>(epsilon_table_.size())) {
                throw std::out_of_range("AdaptiveGaussKronrod: epsilon table index out of range");
            }
            epsilon_table_[static_cast<std::size_t>(numrl2 - 1)] = area;

            if (numrl2 >= 3) {
                double reseps = 0.0, abseps = 0.0;
                extrapolate(numrl2, reseps, abseps, nres);
                ktmin++;
                if (ktmin > 5 && abserr < 1E-3 * errsum) ier = 5;
                if (abseps < abserr) {
                    ktmin = 0;
                    abserr = abseps;
                    result = reseps;
                    correc = erlarg;
                    ertest = std::max(epsabs, epsrel * std::fabs(reseps));
                    if (abserr <= ertest && minimum_met) break;
                }
            }

            if (numrl2 == 1) noext = true;
            if (ier == 5) break;
            restore_skipped();
            extrap = false;
            small *= 0.5;
            erlarg = errsum;
        }

        // Set final result and error estimate (DQAGSE label 100).
        if (abserr == kOflow) return composite(errsum, ier, forced, recorder_cb);
        if (ier + ierro != 0) {
            if (ierro == 3) abserr += correc;
            if (ier == 0) ier = 3;
            if (result != 0.0 && area != 0.0) {
                if (abserr / std::fabs(result) > errsum / std::fabs(area))
                    return composite(errsum, ier, forced, recorder_cb);
            } else if (abserr > errsum) {
                return composite(errsum, ier, forced, recorder_cb);
            } else if (area == 0.0) {
                return finish(result, abserr, ier, forced, recorder_cb);
            }
        }

        // Test on divergence (DQAGSE label 110).
        if (!(ksgn == -1 && std::max(std::fabs(result), std::fabs(area)) <= defabs * 0.01)) {
            if (0.01 > result / area || result / area > 100.0 || errsum > std::fabs(area)) ier = 6;
        }
        return finish(result, abserr, ier, forced, recorder_cb);
    }

    Outcome composite(double error, int ier, bool forced, const Recorder& recorder_cb) {
        double sum = 0.0;
        for (int k = 0; k < count_; ++k) sum += area_of(k);
        return finish(sum, error, ier, forced, recorder_cb);
    }

    Outcome finish(double result, double error, int ier, bool forced,
                   const Recorder& recorder_cb) {
        if (ier > 2) ier--;
        if (recorder_cb) report_partition(recorder_cb);
        return Outcome{result, error, count_, ier == 1, forced || ier > 1};
    }

    Estimate kronrod21(double lower, double upper, int offset) {
        double half_length = 0.5 * (upper - lower);
        RuleSums sums = evaluate_nodes(0.5 * (lower + upper), half_length, offset);
        return rule_estimate(half_length, offset, sums);
    }

    void bisect(double lower, double upper, Estimate& left, Estimate& right) {
        double mid = 0.5 * (lower + upper);
        double left_half = 0.5 * (mid - lower), right_half = 0.5 * (upper - mid);
        RuleSums left_sums = evaluate_nodes(0.5 * (lower + mid), left_half, 0);
        RuleSums right_sums = evaluate_nodes(0.5 * (mid + upper), right_half, 21);
        left = rule_estimate(left_half, 0, left_sums);
        right = rule_estimate(right_half, 21, right_sums);
    }

    RuleSums evaluate_nodes(double center, double half_length, int offset) {
        double fc = function_(center);
        function_evaluations_++;
        scratch_[static_cast<std::size_t>(offset)] = fc;
        double result_gauss = 0.0;
        double result_kronrod = kWKronrod[10] * fc;
        double result_abs = std::fabs(result_kronrod);
        for (int i = 1; i < 10; i += 2) {
            double abscissa = half_length * kXKronrod[i];
            double fval1 = function_(center - abscissa);
            double fval2 = function_(center + abscissa);
            function_evaluations_ += 2;
            scratch_[static_cast<std::size_t>(offset + 2 * i + 1)] = fval1;
            scratch_[static_cast<std::size_t>(offset + 2 * i + 2)] = fval2;
            double fsum = fval1 + fval2;
            result_gauss += kWGauss[i >> 1] * fsum;
            result_kronrod += kWKronrod[i] * fsum;
            result_abs += kWKronrod[i] * (std::fabs(fval1) + std::fabs(fval2));
        }
        for (int i = 0; i < 10; i += 2) {
            double abscissa = half_length * kXKronrod[i];
            double fval1 = function_(center - abscissa);
            double fval2 = function_(center + abscissa);
            function_evaluations_ += 2;
            scratch_[static_cast<std::size_t>(offset + 2 * i + 1)] = fval1;
            scratch_[static_cast<std::size_t>(offset + 2 * i + 2)] = fval2;
            result_kronrod += kWKronrod[i] * (fval1 + fval2);
            result_abs += kWKronrod[i] * (std::fabs(fval1) + std::fabs(fval2));
        }
        return RuleSums{result_gauss, result_kronrod, result_abs};
    }

    Estimate rule_estimate(double half_length, int offset, const RuleSums& sums) const {
        double result_kronrod = sums.kronrod;
        double mean = result_kronrod * 0.5;
        double result_asc =
            kWKronrod[10] * std::fabs(scratch_[static_cast<std::size_t>(offset)] - mean);
        for (int i = 0; i < 10; ++i) {
            result_asc +=
                kWKronrod[i] *
                (std::fabs(scratch_[static_cast<std::size_t>(offset + 2 * i + 1)] - mean) +
                 std::fabs(scratch_[static_cast<std::size_t>(offset + 2 * i + 2)] - mean));
        }

        double result_gauss = sums.gauss, result_abs = sums.abs_sum;
        double abs_half_length = std::fabs(half_length);
        Estimate estimate;
        estimate.area = result_kronrod * half_length;
        estimate.abs_area = result_abs * abs_half_length;
        estimate.asc_area = result_asc * abs_half_length;

        double error = std::fabs((result_kronrod - result_gauss) * half_length);
        if (estimate.asc_area != 0.0 && error != 0.0) {
            double q = 200.0 * error / estimate.asc_area;
            error = estimate.asc_area * (q < 1.0 ? q * std::sqrt(q) : 1.0);
        }
        if (estimate.abs_area > kUflow / (50.0 * kEpmach))
            error = std::max(50.0 * kEpmach * estimate.abs_area, error);
        estimate.error = error;
        return estimate;
    }

    void partition(double lower, double upper, int level, int depth, int limit, bool record,
                   double& sum_area, double& sum_error, double& sum_abs, double& sum_asc) {
        if (level < depth && can_bisect(lower, upper, level)) {
            double mid = 0.5 * (lower + upper);
            partition(lower, mid, level + 1, depth, limit, record, sum_area, sum_error, sum_abs,
                      sum_asc);
            partition(mid, upper, level + 1, depth, limit, record, sum_area, sum_error, sum_abs,
                      sum_asc);
            return;
        }
        Estimate estimate = kronrod21(lower, upper, 0);
        int slot = allocate();
        if (estimate.finite()) {
            place_finite(slot, lower, upper, level, estimate, 0, record, sum_area, sum_error);
            sum_abs += estimate.abs_area;
            sum_asc += estimate.asc_area;
        } else {
            store(slot, lower, upper, level, estimate, 0, record);
            resolve(slot, lower, upper, level, limit, record, sum_area, sum_error, sum_abs,
                    sum_asc);
        }
    }

    void resolve(int slot, double lower, double upper, int level, int limit, bool record,
                 double& sum_area, double& sum_error, double& sum_abs, double& sum_asc) {
        if (budget_exhausted_) return;
        if (!can_bisect(lower, upper, level))
            throw std::runtime_error(
                "The integrand produced a NaN or infinite estimate on an interval that cannot be "
                "bisected further, so the integral cannot be finite.");

        if (count_ >= limit) {
            budget_exhausted_ = true;
            sum_area += area_of(slot);
            sum_error += error_of(slot);
            return;
        }

        double mid = 0.5 * (lower + upper);
        Estimate left, right;
        bisect(lower, upper, left, right);
        iterations_++;
        int other = allocate();
        if (left.finite()) {
            place_finite(slot, lower, mid, level + 1, left, 0, record, sum_area, sum_error);
            sum_abs += left.abs_area;
            sum_asc += left.asc_area;
        }
        if (right.finite()) {
            place_finite(other, mid, upper, level + 1, right, 21, record, sum_area, sum_error);
            sum_abs += right.abs_area;
            sum_asc += right.asc_area;
        }
        if (!left.finite()) store(slot, lower, mid, level + 1, left, 0, record);
        if (!right.finite()) store(other, mid, upper, level + 1, right, 21, record);
        if (!left.finite())
            resolve(slot, lower, mid, level + 1, limit, record, sum_area, sum_error, sum_abs,
                    sum_asc);
        if (!right.finite())
            resolve(other, mid, upper, level + 1, limit, record, sum_area, sum_error, sum_abs,
                    sum_asc);
    }

    void place_finite(int slot, double lower, double upper, int level, const Estimate& estimate,
                      int offset, bool record, double& sum_area, double& sum_error) {
        store(slot, lower, upper, level, estimate, offset, record);
        push(slot);
        sum_area += estimate.area;
        sum_error += estimate.error;
    }

    bool can_bisect(int slot) {
        return can_bisect(lower_of(slot), upper_of(slot), level_of(slot));
    }

    bool can_bisect(double lower, double upper, int level) const {
        if (level >= max_depth) return false;
        double mid = 0.5 * (lower + upper);
        return std::max(std::fabs(lower), std::fabs(upper)) >
               (1.0 + 100.0 * kEpmach) * (std::fabs(mid) + 1000.0 * kUflow);
    }

    double width_of(int slot) { return std::fabs(upper_of(slot) - lower_of(slot)); }

    int allocate() {
        if (count_ == capacity_) {
            capacity_ = std::max(16, 2 * capacity_);
            intervals_.resize(static_cast<std::size_t>(4 * capacity_));
            slots_.resize(static_cast<std::size_t>(2 * capacity_));
            queue_.resize(static_cast<std::size_t>(capacity_));
            skipped_.resize(static_cast<std::size_t>(capacity_));
        }
        return count_++;
    }

    void store(int slot, double lower, double upper, int level, const Estimate& estimate,
               int offset, bool record) {
        lower_of(slot) = lower;
        upper_of(slot) = upper;
        area_of(slot) = estimate.area;
        error_of(slot) = estimate.error;
        level_of(slot) = level;
        sequence_of(slot) = ++sequence_counter_;
        if (record) {
            if (static_cast<int>(values_.size()) < 21 * capacity_)
                values_.resize(static_cast<std::size_t>(21 * capacity_));
            std::copy_n(scratch_.begin() + offset, 21, values_.begin() + 21 * slot);
        }
    }

    static bool precedes(const QueueEntry& a, const QueueEntry& b) {
        return a.error > b.error || (a.error == b.error && a.sequence > b.sequence);
    }

    void push(int slot) { push(QueueEntry{error_of(slot), sequence_of(slot), slot}); }

    void push(const QueueEntry& entry) {
        int k = heap_count_++;
        while (k > 0) {
            int parent = (k - 1) >> 1;
            if (!precedes(entry, queue_[static_cast<std::size_t>(parent)])) break;
            queue_[static_cast<std::size_t>(k)] = queue_[static_cast<std::size_t>(parent)];
            k = parent;
        }
        queue_[static_cast<std::size_t>(k)] = entry;
    }

    QueueEntry pop_entry() {
        QueueEntry top = queue_[0];
        QueueEntry moved = queue_[static_cast<std::size_t>(--heap_count_)];
        int k = 0;
        while (true) {
            int child = 2 * k + 1;
            if (child >= heap_count_) break;
            if (child + 1 < heap_count_ &&
                precedes(queue_[static_cast<std::size_t>(child + 1)],
                         queue_[static_cast<std::size_t>(child)]))
                child++;
            if (!precedes(queue_[static_cast<std::size_t>(child)], moved)) break;
            queue_[static_cast<std::size_t>(k)] = queue_[static_cast<std::size_t>(child)];
            k = child;
        }
        if (heap_count_ > 0) queue_[static_cast<std::size_t>(k)] = moved;
        return top;
    }

    int pop_top() { return pop_entry().slot; }

    void skip_top() {
        QueueEntry entry = pop_entry();
        skipped_[static_cast<std::size_t>(skipped_count_++)] = entry;
    }

    void restore_skipped() {
        for (int i = 0; i < skipped_count_; ++i) push(skipped_[static_cast<std::size_t>(i)]);
        skipped_count_ = 0;
    }

    void extrapolate(int& n, double& result, double& abserr, int& nres) {
        auto& epstab = epsilon_table_;
        auto& res3la = last_results_;
        if (n < 1 || n + 1 >= static_cast<int>(epstab.size())) {
            throw std::out_of_range("AdaptiveGaussKronrod: epsilon table index out of range");
        }
        nres++;
        abserr = kOflow;
        result = epstab[static_cast<std::size_t>(n - 1)];

        epstab[static_cast<std::size_t>(n + 1)] = epstab[static_cast<std::size_t>(n - 1)];
        int newelm = (n - 1) / 2;
        epstab[static_cast<std::size_t>(n - 1)] = kOflow;
        int num = n;
        int k1 = n;
        for (int i = 1; i <= newelm; ++i) {
            int k2 = k1 - 1;
            int k3 = k1 - 2;
            double res = epstab[static_cast<std::size_t>(k1 + 1)];
            double e0 = epstab[static_cast<std::size_t>(k3 - 1)];
            double e1 = epstab[static_cast<std::size_t>(k2 - 1)];
            double e2 = res;
            double e1abs = std::fabs(e1);
            double delta2 = e2 - e1;
            double err2 = std::fabs(delta2);
            double tol2 = std::max(std::fabs(e2), e1abs) * kEpmach;
            double delta3 = e1 - e0;
            double err3 = std::fabs(delta3);
            double tol3 = std::max(e1abs, std::fabs(e0)) * kEpmach;
            if (err2 <= tol2 && err3 <= tol3) {
                result = res;
                abserr = std::max(err2 + err3, 5.0 * kEpmach * std::fabs(result));
                return;
            }

            double e3 = epstab[static_cast<std::size_t>(k1 - 1)];
            epstab[static_cast<std::size_t>(k1 - 1)] = e1;
            double delta1 = e1 - e3;
            double err1 = std::fabs(delta1);
            double tol1 = std::max(e1abs, std::fabs(e3)) * kEpmach;

            if (err1 <= tol1 || err2 <= tol2 || err3 <= tol3) {
                n = i + i - 1;
                break;
            }
            double ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3;
            double epsinf = std::fabs(ss * e1);
            if (epsinf <= 1E-4) {
                n = i + i - 1;
                break;
            }

            res = e1 + 1.0 / ss;
            epstab[static_cast<std::size_t>(k1 - 1)] = res;
            k1 -= 2;
            double error = err2 + std::fabs(res - e2) + err3;
            if (error <= abserr) {
                abserr = error;
                result = res;
            }
        }

        if (n == kEpsilonLimit) n = 2 * (kEpsilonLimit / 2) - 1;
        int ib = num % 2 == 0 ? 2 : 1;
        int ie = newelm + 1;
        for (int i = 1; i <= ie; ++i) {
            int ib2 = ib + 2;
            epstab[static_cast<std::size_t>(ib - 1)] = epstab[static_cast<std::size_t>(ib2 - 1)];
            ib = ib2;
        }
        if (num != n) {
            int indx = num - n + 1;
            for (int i = 1; i <= n; ++i) {
                epstab[static_cast<std::size_t>(i - 1)] =
                    epstab[static_cast<std::size_t>(indx - 1)];
                indx++;
            }
        }

        if (nres < 4) {
            res3la[static_cast<std::size_t>(nres - 1)] = result;
            abserr = kOflow;
        } else {
            abserr = std::fabs(result - res3la[2]) + std::fabs(result - res3la[1]) +
                     std::fabs(result - res3la[0]);
            res3la[0] = res3la[1];
            res3la[1] = res3la[2];
            res3la[2] = result;
        }
        abserr = std::max(abserr, 5.0 * kEpmach * std::fabs(result));
    }

    void report_partition(const Recorder& recorder_cb) {
        std::vector<int> order(static_cast<std::size_t>(count_));
        for (int k = 0; k < count_; ++k) order[static_cast<std::size_t>(k)] = k;
        std::sort(order.begin(), order.end(),
                  [&](int lhs, int rhs) { return lower_of(lhs) < lower_of(rhs); });
        for (int k = 0; k < count_; ++k) {
            int slot = order[static_cast<std::size_t>(k)];
            report_interval(recorder_cb, lower_of(slot), upper_of(slot), values_, 21 * slot);
        }
    }

    static void report_interval(const Recorder& recorder_cb, double lower, double upper,
                                const std::vector<double>& vals, int offset) {
        constexpr auto weights = capture_weights();
        double center = 0.5 * (lower + upper);
        double half_length = 0.5 * (upper - lower);
        recorder_cb(center, weights[0] * half_length, vals[static_cast<std::size_t>(offset)]);
        for (int i = 0; i < 10; ++i) {
            double abscissa = half_length * kXKronrod[i];
            recorder_cb(center - abscissa,
                        weights[static_cast<std::size_t>(2 * i + 1)] * half_length,
                        vals[static_cast<std::size_t>(offset + 2 * i + 1)]);
            recorder_cb(center + abscissa,
                        weights[static_cast<std::size_t>(2 * i + 2)] * half_length,
                        vals[static_cast<std::size_t>(offset + 2 * i + 2)]);
        }
    }
};

/// corehydro addition, no C# counterpart. Integrates `f` over [a, b] with the adaptive G10K21 rule
/// and returns the result, for the two ported callers that predate the class (VonMises::CDF and
/// MultipleGrubbsBeckTest). Every default matches the C# Integrator base-class default.
inline double integrate(const std::function<double(double)>& f, double a, double b,
                        double abs_tol = 1e-8, double rel_tol = 1e-8, int max_depth = 100,
                        int max_evals = 10000000) {
    AdaptiveGaussKronrod agk(f, a, b);
    agk.absolute_tolerance = abs_tol;
    agk.relative_tolerance = rel_tol;
    agk.max_depth = max_depth;
    agk.max_function_evaluations = max_evals;
    agk.integrate();
    return agk.result();
}

}  // namespace corehydro::numerics::math::integration
