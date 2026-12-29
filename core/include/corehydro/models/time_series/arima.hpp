// ported from: RMC-BestFit/src/RMC.BestFit/Models/TimeSeries/ARIMA.cs @ 0d478ef
//
// v2.0.1 (0d478ef):
//   - Default training window switched to default_training_window::steps(N, d, max(p,q), k) =
//     max(d + max(p,q) + k + 10, floor(0.8 * N)), refreshed on P/D/Q/IncludeIntercept changes and
//     reported via default_training_window::exceeds_series_message().
//   - Atomic transform state: automatic Box-Cox / Yeo-Johnson lambda is fitted ONLY on the
//     training prefix [0 .. effectiveTrainingSteps - 1], full transformed_time_series_ is kept,
//     transform_lambda() exposes the effective exponent, and set_transform_parameters(lambda1,
//     lambda2) rejects non-finite lambda1, ignores lambda2, and marks manual state.
//   - Per-observation log-Jacobian terms in pointwise_data_log_likelihood() and
//     pointwise_data_log_likelihood_components().
//   - Non-finite or non-positive scale (sigma <= 0 || !is_finite(sigma)) returns -inf across all
//     five likelihood and prior methods; empty conditional sum (residuals.size() <= max_order)
//     returns -inf; validate() requires trainingDifferenceCount > maxOrder; Jeffreys component
//     classified as JeffreysScalePrior.
//   - predict() / predict_components() throw std::out_of_range on forecast_steps < 0, run on
//     modelSteps = totalSteps - d, align components at raw slots t + d, and reconstruct levels via
//     time_series_prediction_integrator::reconstruct_conditional_levels().
//   - generate_random_series() added (throws on time_steps < 1, clamps forecast steps to >= 0);
//     generate_random_values() generates modelSampleSize = max(0, sampleSize - d) differences,
//     integrates from observed (or zero) transformed anchors, and inverse-transforms once;
//     clone() added.
//
// AutoRegressive Integrated Moving Average ARIMA(p,d,q) time-series model:
//   W(t) = (1-B)^d Y(t)  (d successive first-differences of the transformed series)
//   W(t) = mu + phi_1*(W(t-1) - mu) + ... + phi_p*(W(t-p) - mu)
//                + eps(t) + theta_1*eps(t-1) + ... + theta_q*eps(t-q),  eps(t) ~ N(0, sigma^2)
// on top of ModelBase (the shared likelihood surface the Estimation layer optimizes/samples) and
// ISimulatable<std::vector<double>> (C# ISimulatable<double[]>).
//
// Deliberately NOT ported (project-wide non-ports):
//   - XML (ToXElement / the XElement ctor): project-wide non-port.
//   - INotifyPropertyChanged / RaisePropertyChange / Parameter_PropertyChanged /
//     TimeSeries_CollectionChanged: WPF data-binding plumbing, ported as silent no-ops.
//   - The C# catch (ArithmeticException) around FitLambda: the ported fit_lambda never throws.
//
// RNG deviation (documented): C# Predict() draws its stochastic-forecast noise from System.Random
// (a .NET LCG with no ported equivalent); this port substitutes the ported MersenneTwister.
// GenerateRandomValues uses the ported MersenneTwister exactly as the C# does (bit-exact).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/model_parameter.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/support/subscript_formatter.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/time_series/default_training_window.hpp"
#include "corehydro/models/time_series/time_series_prediction_integrator.hpp"
#include "corehydro/models/time_series/transform_type.hpp"
#include "corehydro/numerics/data/box_cox.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/data/yeo_johnson.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models {

class ARIMA : public ModelBase, public ISimulatable<std::vector<double>> {
   public:
    using TimeSeries = numerics::data::TimeSeries;

    // Prediction decomposition (C# tuple (double[] Y, InterceptPart, ARPart, MAPart)).
    struct PredictResult {
        std::vector<double> y;
        std::vector<double> intercept_part;
        std::vector<double> ar_part;
        std::vector<double> ma_part;
    };

    // --- Construction (ARIMA.cs:46-70). ---

    // Empty ARIMA(1,0,0) model with default orders and intercept (C#:46).
    ARIMA() {
        p_order_ = 1;
        d_order_ = 0;
        q_order_ = 0;
        include_intercept_ = true;
        set_default_parameters();
    }

    // ARIMA model over the given time series (C#:63). Setting the series triggers the same
    // SetDefaultTrainingSteps/SetTrainingData/SetDefaultParameters cascade as the C# setter.
    explicit ARIMA(const TimeSeries& time_series, int p_order = 1, int d_order = 0, int q_order = 0,
                   bool include_intercept = true) {
        p_order_ = p_order;
        d_order_ = d_order;
        q_order_ = q_order;
        include_intercept_ = include_intercept;
        set_time_series(time_series);
    }

    // --- Properties. ---

    bool has_time_series() const { return time_series_.has_value(); }
    const TimeSeries& time_series() const { return *time_series_; }
    void set_time_series(const TimeSeries& value) {
        // C# unsubscribes/subscribes CollectionChanged here -> no-op in this port.
        use_persisted_transform_lambda_ = false;
        time_series_ = value;
        reset_default_training_steps_for_new_time_series();
        set_training_data();
        // RaisePropertyChange -> no-op.
        if (use_default_flat_priors()) set_default_parameters();
    }

    int p_order() const { return p_order_; }
    void set_p_order(int value) {
        if (p_order_ != value) {
            p_order_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    int d_order() const { return d_order_; }
    void set_d_order(int value) {
        if (d_order_ != value) {
            d_order_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    int q_order() const { return q_order_; }
    void set_q_order(int value) {
        if (q_order_ != value) {
            q_order_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    bool include_intercept() const { return include_intercept_; }
    void set_include_intercept(bool value) {
        if (include_intercept_ != value) {
            include_intercept_ = value;
            bool window_changed = refresh_default_training_window();
            if (window_changed) set_training_data();
            set_default_parameters();
        }
    }

    Transform transform_type() const { return transform_type_; }
    void set_transform_type(Transform value) {
        if (transform_type_ != value) {
            transform_type_ = value;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
            set_training_data();
            if (use_default_flat_priors()) set_default_parameters();
        }
    }

    // Transformed training series used for calibration (C# TrainingTimeSeries).
    bool has_training_time_series() const { return training_time_series_.has_value(); }
    const TimeSeries& training_time_series() const { return *training_time_series_; }

    // Effective Box-Cox or Yeo-Johnson transformation exponent (C# TransformLambda).
    double transform_lambda() const { return lambda_; }

    // Differenced series after transformation (C# DifferencedSeries, ARIMA.cs:291).
    bool has_differenced_series() const { return diff_series_.has_value(); }
    const TimeSeries& differenced_series() const { return *diff_series_; }

    int training_time_steps() const { return training_time_steps_; }
    void set_training_time_steps(int value) {
        if (training_time_steps_ != value) {
            training_time_steps_ = value;
            set_training_data();
            if (use_default_flat_priors()) set_default_parameters();
        }
    }

    bool use_default_training_steps() const { return use_default_training_steps_; }
    void set_use_default_training_steps(bool value) {
        if (use_default_training_steps_ != value) {
            use_default_training_steps_ = value;
            if (use_default_training_steps_ && time_series_) set_default_training_steps();
        }
    }

    // Number of steps reserved for out-of-sample forecasting (C#:345).
    int forecasting_time_steps() const {
        return time_series_ ? time_series_->count() - training_time_steps_ : 0;
    }

    bool use_jeffreys_rule_for_scale() const { return use_jeffreys_rule_for_scale_; }
    void set_use_jeffreys_rule_for_scale(bool value) {
        if (use_jeffreys_rule_for_scale_ != value) use_jeffreys_rule_for_scale_ = value;
    }

    // Sets the transform parameters manually (C# SetTransformParameters).
    // lambda2 is ignored (compatibility parameter; single-parameter transforms).
    void set_transform_parameters(double lambda1 = 0, double /*lambda2*/ = 0) {
        if (!numerics::is_finite(lambda1))
            throw std::out_of_range("The transformation exponent must be finite.");

        use_persisted_transform_lambda_ = false;
        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
        } else {
            lambda_ = lambda1;
            transform_lambda_is_manual_ = true;
        }

        set_training_data();
        if (use_default_flat_priors()) set_default_parameters();
    }

    // Convenience: current parameter values (C# Parameters.Select(x => x.Value).ToArray()).
    std::vector<double> parameter_values() const {
        std::vector<double> v;
        v.reserve(parameters_.size());
        for (const auto& p : parameters_) v.push_back(p.value());
        return v;
    }

    // --- SetDefaultParameters (C#:517). Data-driven bounds from _diffSeries when non-empty. ---
    void set_default_parameters() override {
        parameters_.clear();  // C# `_parameters = new List<>()`; PropertyChanged unsub -> no-op.

        double mean = 0, sigma = 1, min = -10, max = 10, sigma_ub = 10;

        if (diff_series_ && diff_series_->count() > 0) {
            mean = diff_series_->mean_value();
            sigma = diff_series_->standard_deviation();

            double sign = (mean > 0) - (mean < 0);
            double temp_min = sign * std::pow(10.0, std::floor(std::log10(std::fabs(mean)) - 1.0));
            double temp_max = sign * std::pow(10.0, std::ceil(std::log10(std::fabs(mean)) + 1.0));
            min = std::min(temp_min, temp_max);
            max = std::max(temp_min, temp_max);

            if (std::isnan(min) || std::isinf(min)) min = -1000;
            if (std::isnan(max) || std::isinf(max)) max = 1000;
            if (min >= max) {
                min = mean - 100;
                max = mean + 100;
            }

            sigma_ub = std::pow(10.0, std::ceil(std::log10(sigma) + 1.0));
            if (std::isnan(sigma_ub) || std::isinf(sigma_ub)) sigma_ub = 100;
        }

        if (include_intercept_) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/"Intercept (\xCE\xBC)", /*value=*/mean,
                /*lower_bound=*/min, /*upper_bound=*/max,
                std::make_unique<numerics::distributions::Uniform>(min, max));
        }

        for (int i = 1; i <= p_order_; ++i) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("AR (\xCF\x86") + to_subscript(i) + ")",
                /*value=*/0.0, /*lower_bound=*/-2.0, /*upper_bound=*/2.0,
                std::make_unique<numerics::distributions::Uniform>(-2.0, 2.0));
        }

        for (int i = 1; i <= q_order_; ++i) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("MA (\xCE\xB8") + to_subscript(i) + ")",
                /*value=*/0.0, /*lower_bound=*/-2.0, /*upper_bound=*/2.0,
                std::make_unique<numerics::distributions::Uniform>(-2.0, 2.0));
        }

        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/"Scale (\xCF\x83)", /*value=*/sigma,
            /*lower_bound=*/numerics::kDoubleMachineEpsilon, /*upper_bound=*/sigma_ub,
            std::make_unique<numerics::distributions::Uniform>(numerics::kDoubleMachineEpsilon,
                                                               sigma_ub),
            /*is_positive=*/true);
    }

    // --- SetParameterValues (C#:600): count-check then write each value. ---
    // The base ModelBase::set_parameter_values body is byte-for-byte the C# body; not overridden.

    // --- Residuals: ARMA recursion on _diffSeries, warm-up res/eps=0 for t<maxOrder. ---
    std::vector<double> residuals(const std::vector<double>& parameters) const {
        if (!diff_series_) return {};
        int effective = std::min(training_time_steps_ - d_order_, diff_series_->count());
        if (effective < 0) effective = 0;
        std::vector<double> res(static_cast<std::size_t>(effective), 0.0);
        std::vector<double> epsilon(static_cast<std::size_t>(effective), 0.0);
        int max_order = std::max(p_order_, q_order_);

        int k = 0;
        double mu = include_intercept_ ? parameters[static_cast<std::size_t>(k++)] : 0.0;
        std::vector<double> phi(static_cast<std::size_t>(p_order_));
        for (int i = 0; i < p_order_; ++i) phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        std::vector<double> theta(static_cast<std::size_t>(q_order_));
        for (int i = 0; i < q_order_; ++i) theta[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];

        for (int t = 0; t < effective; ++t) {
            if (t < max_order) {
                res[static_cast<std::size_t>(t)] = 0.0;
                epsilon[static_cast<std::size_t>(t)] = 0.0;
            } else {
                double prediction = mu;
                for (int p = 1; p <= p_order_; ++p)
                    prediction += phi[static_cast<std::size_t>(p - 1)] *
                                  ((*diff_series_)[t - p].value() - mu);
                for (int q = 1; q <= std::min(t, q_order_); ++q)
                    prediction += theta[static_cast<std::size_t>(q - 1)] *
                                  epsilon[static_cast<std::size_t>(t - q)];
                epsilon[static_cast<std::size_t>(t)] = (*diff_series_)[t].value() - prediction;
                res[static_cast<std::size_t>(t)] = epsilon[static_cast<std::size_t>(t)];
            }
        }
        return res;
    }

    // --- DataLogLikelihood (C#:667): conditional Gaussian from t = maxOrder + logJacobian. ---
    double data_log_likelihood(std::vector<double>& parameters) const override {
        if (!diff_series_ || diff_series_->count() == 0)
            return -std::numeric_limits<double>::infinity();

        for (double v : parameters)
            if (std::isnan(v)) return -std::numeric_limits<double>::infinity();

        std::vector<double> res = residuals(parameters);
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return -std::numeric_limits<double>::infinity();
        numerics::distributions::Normal norm(0.0, sigma);
        double log_lh = 0.0;
        int max_order = std::max(p_order_, q_order_);

        // An empty conditional sum means no model step is evaluated; invalid rather than 0.0.
        if (static_cast<int>(res.size()) <= max_order)
            return -std::numeric_limits<double>::infinity();

        for (int t = max_order; t < static_cast<int>(res.size()); ++t)
            log_lh += norm.log_pdf(res[static_cast<std::size_t>(t)]);
        return log_lh + log_jacobian_;
    }

    // --- PointwiseDataLogLikelihood. ---
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        if (!diff_series_ || diff_series_->count() == 0) return {};

        int effective = std::min(training_time_steps_ - d_order_, diff_series_->count());
        int max_order = std::max(p_order_, q_order_);
        int n = effective - max_order;
        if (n <= 0) return {};

        for (double v : parameters)
            if (std::isnan(v))
                return std::vector<double>(static_cast<std::size_t>(n),
                                           -std::numeric_limits<double>::infinity());

        std::vector<double> res = residuals(parameters);
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return std::vector<double>(static_cast<std::size_t>(n),
                                       -std::numeric_limits<double>::infinity());
        numerics::distributions::Normal norm(0.0, sigma);
        std::vector<double> result(static_cast<std::size_t>(n));

        std::vector<double> jacobian_terms = get_log_jacobian_terms(n);
        int idx = 0;
        for (int t = max_order; t < static_cast<int>(res.size()); ++t)
            result[static_cast<std::size_t>(idx++)] =
                norm.log_pdf(res[static_cast<std::size_t>(t)]) +
                jacobian_terms[static_cast<std::size_t>(t - max_order)];
        return result;
    }

    // --- PointwiseDataLogLikelihoodComponents. ---
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        if (!diff_series_ || diff_series_->count() == 0) return {};

        int effective = std::min(training_time_steps_ - d_order_, diff_series_->count());
        int max_order = std::max(p_order_, q_order_);
        int n = effective - max_order;
        if (n <= 0) return {};

        std::vector<DataComponent> result;
        result.reserve(static_cast<std::size_t>(n));
        std::vector<double> response = diff_series_->values_to_array();

        for (double v : parameters) {
            if (std::isnan(v)) {
                for (int j = 0; j < n; ++j) {
                    int t_idx = max_order + j;
                    double value = t_idx < static_cast<int>(response.size())
                                       ? response[static_cast<std::size_t>(t_idx)]
                                       : 0.0;
                    result.emplace_back(j, -std::numeric_limits<double>::infinity(), value,
                                        DataComponentType::Exact, 1,
                                        std::string("t=") + std::to_string(t_idx));
                }
                return result;
            }
        }

        std::vector<double> res = residuals(parameters);
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0) {
            for (int j = 0; j < n; ++j) {
                int t_idx = max_order + j;
                double value = t_idx < static_cast<int>(response.size())
                                   ? response[static_cast<std::size_t>(t_idx)]
                                   : 0.0;
                result.emplace_back(j, -std::numeric_limits<double>::infinity(), value,
                                    DataComponentType::Exact, 1,
                                    std::string("t=") + std::to_string(t_idx));
            }
            return result;
        }
        numerics::distributions::Normal norm(0.0, sigma);
        std::vector<double> jacobian_terms = get_log_jacobian_terms(n);

        int idx = 0;
        for (int t = max_order; t < static_cast<int>(res.size()); ++t) {
            double log_lh = norm.log_pdf(res[static_cast<std::size_t>(t)]) +
                            jacobian_terms[static_cast<std::size_t>(t - max_order)];
            double value = t < static_cast<int>(response.size())
                               ? response[static_cast<std::size_t>(t)]
                               : 0.0;
            result.emplace_back(idx++, log_lh, value, DataComponentType::Exact, 1,
                                std::string("t=") + std::to_string(t));
        }
        return result;
    }

    // --- PriorLogLikelihood: parameter priors + optional Jeffreys 1/sigma. ---
    double prior_log_likelihood(std::vector<double>& parameters) const override {
        if (parameters.size() < parameters_.size() || parameters.empty())
            return -std::numeric_limits<double>::infinity();

        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return -std::numeric_limits<double>::infinity();
        double log_lh = 0.0;
        for (std::size_t i = 0; i < parameters_.size(); ++i)
            log_lh += parameters_[i].prior_distribution().log_pdf(parameters[i]);

        if (use_jeffreys_rule_for_scale_)
            log_lh -= sigma > 0 ? std::log(sigma) : std::numeric_limits<double>::infinity();

        if (!numerics::is_finite(log_lh)) return -std::numeric_limits<double>::infinity();
        return log_lh;
    }

    // --- PointwisePriorLogLikelihood. ---
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>& parameters) const override {
        std::vector<PriorComponent> result;
        double sigma =
            parameters.empty() ? std::numeric_limits<double>::quiet_NaN() : parameters.back();
        bool is_valid_scale = numerics::is_finite(sigma) && sigma > 0;

        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            double ll = (i == parameters_.size() - 1 && !is_valid_scale)
                            ? -std::numeric_limits<double>::infinity()
                            : parameters_[i].prior_distribution().log_pdf(parameters[i]);
            const std::string& param_name = parameters_[i].owner_name().empty()
                                                ? parameters_[i].name()
                                                : parameters_[i].owner_name();
            result.emplace_back("Parameter Prior: " + param_name, ll,
                                PriorComponentType::ParameterPrior);
        }
        if (use_jeffreys_rule_for_scale_) {
            double ll = is_valid_scale ? -std::log(sigma) : -std::numeric_limits<double>::infinity();
            result.emplace_back("Jeffreys' rule for \xCF\x83", ll,
                                PriorComponentType::JeffreysScalePrior);
        }
        return result;
    }

    // --- Predict: runs the ARMA recursion on modelSteps = totalSteps - d, aligns components to
    //     raw slots t + d, reconstructs levels via TimeSeriesPredictionIntegrator, then
    //     inverse-transforms once back to the original scale. ---
    PredictResult predict_components(const std::vector<double>& parameters, int forecast_steps = 0,
                                     int seed = -1) const {
        if (forecast_steps < 0)
            throw std::out_of_range("Forecast steps must be zero or positive.");
        if (!time_series_) throw std::runtime_error("TimeSeries must be set.");

        int total_steps = training_time_steps_ + forecast_steps;
        int model_steps = total_steps - d_order_;
        int training_model_steps = training_time_steps_ - d_order_;
        if (total_steps < 0 || model_steps < 0)
            throw std::out_of_range("Training steps must be at least the differencing order.");

        std::vector<double> model_y(static_cast<std::size_t>(model_steps), 0.0);
        std::vector<double> intercept_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> ar_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> ma_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> epsilon(static_cast<std::size_t>(model_steps), 0.0);

        int k = 0;
        double mu = include_intercept_ ? parameters[static_cast<std::size_t>(k++)] : 0.0;
        std::vector<double> phi(static_cast<std::size_t>(p_order_));
        for (int i = 0; i < p_order_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        std::vector<double> theta(static_cast<std::size_t>(q_order_));
        for (int i = 0; i < q_order_; ++i)
            theta[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        double sigma = parameters[static_cast<std::size_t>(k)];

        // C# uses System.Random here (no ported equivalent); ported MersenneTwister substituted.
        std::optional<numerics::sampling::MersenneTwister> prng;
        std::optional<numerics::distributions::Normal> err_dist;
        if (seed >= 0) {
            prng.emplace(static_cast<std::uint32_t>(seed));
            err_dist.emplace(0.0, sigma);
        }

        int max_order = std::max(p_order_, q_order_);

        for (int t = 0; t < model_steps; ++t) {
            int raw_index = t + d_order_;
            intercept_part[static_cast<std::size_t>(raw_index)] = mu;

            double ar = 0.0;
            double ma = 0.0;
            if (t >= max_order) {
                for (int p = 1; p <= p_order_; ++p) {
                    if (diff_series_ && t - p < training_model_steps &&
                        t - p < diff_series_->count()) {
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              ((*diff_series_)[t - p].value() - mu);
                    } else {
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              (model_y[static_cast<std::size_t>(t - p)] - mu);
                    }
                }
                for (int q = 1; q <= std::min(t, q_order_); ++q)
                    ma += theta[static_cast<std::size_t>(q - 1)] *
                          epsilon[static_cast<std::size_t>(t - q)];
            }
            ar_part[static_cast<std::size_t>(raw_index)] = ar;
            ma_part[static_cast<std::size_t>(raw_index)] = ma;

            if (t < max_order && diff_series_ && t < diff_series_->count()) {
                model_y[static_cast<std::size_t>(t)] = (*diff_series_)[t].value();
                epsilon[static_cast<std::size_t>(t)] = 0.0;
            } else {
                model_y[static_cast<std::size_t>(t)] = mu + ar + ma;
            }

            if (diff_series_ && t >= max_order && t < training_model_steps &&
                t < diff_series_->count()) {
                epsilon[static_cast<std::size_t>(t)] =
                    (*diff_series_)[t].value() - model_y[static_cast<std::size_t>(t)];
            }

            if (prng && t >= max_order) {
                double mt = model_y[static_cast<std::size_t>(t)];
                double error = err_dist->inverse_cdf(prng->next_double());
                model_y[static_cast<std::size_t>(t)] += error;
                if (t >= training_model_steps)
                    epsilon[static_cast<std::size_t>(t)] =
                        model_y[static_cast<std::size_t>(t)] - mt;
            }
        }

        // Model step k maps to raw slot k + d. Fitted levels condition on the observed state at
        // raw slot k + d - 1; the first forecast starts from the final training state and later
        // forecasts recurse from generated states.
        std::vector<double> y =
            d_order_ > 0
                ? time_series_prediction_integrator::reconstruct_conditional_levels(
                      model_y, training_time_series_ ? *training_time_series_ : TimeSeries(),
                      training_time_steps_, d_order_)
                : std::move(model_y);

        // Step B -- inverse transform back to the original scale.
        if (transform_type_ == Transform::Logarithmic || transform_type_ == Transform::BoxCox) {
            for (int t = 0; t < total_steps; ++t)
                y[static_cast<std::size_t>(t)] =
                    numerics::data::BoxCox::inverse_transform(y[static_cast<std::size_t>(t)], lambda_);
        } else if (transform_type_ == Transform::YeoJohnson) {
            for (int t = 0; t < total_steps; ++t)
                y[static_cast<std::size_t>(t)] = numerics::data::YeoJohnson::inverse_transform(
                    y[static_cast<std::size_t>(t)], lambda_);
        }

        return {std::move(y), std::move(intercept_part), std::move(ar_part), std::move(ma_part)};
    }

    // Predict with the current parameter values, returning Y only.
    std::vector<double> predict(int forecast_steps = 0, int seed = -1) const {
        if (forecast_steps < 0)
            throw std::out_of_range("Forecast steps must be zero or positive.");
        return predict_components(parameter_values(), forecast_steps, seed).y;
    }

    // Generates a random date-stamped time series using current parameter values (C#
    // GenerateRandomSeries). Requests shorter than training_time_steps_ clamp forecast steps to 0
    // and return the leading time_steps values.
    TimeSeries generate_random_series(int time_steps, int seed = 12345) const {
        if (time_steps < 1)
            throw std::out_of_range("Time steps must be at least one.");
        if (!time_series_) throw std::runtime_error("TimeSeries must be set.");

        numerics::data::DateTime start_date = time_series_->start_date();
        numerics::data::DateTime end_date = start_date;
        for (int i = 0; i < time_steps - 1; ++i)
            end_date = TimeSeries::add_time_interval(end_date, time_series_->time_interval());

        TimeSeries result(time_series_->time_interval(), start_date, end_date);
        std::vector<double> params = parameter_values();
        PredictResult prediction =
            predict_components(params, std::max(0, time_steps - training_time_steps_), seed);

        for (int i = 0; i < time_steps; ++i)
            result[i].set_value(prediction.y[static_cast<std::size_t>(i)]);
        return result;
    }

    // Deep copy preserving manual/persisted transform_lambda, training window, and parameters
    // (C# Clone). Cloned parameters are assigned last so attaching the series does not clobber
    // customized parameter values, bounds, or priors.
    ARIMA clone() const {
        std::vector<ModelParameter> parms;
        parms.reserve(parameters_.size());
        for (const auto& p : parameters_) parms.push_back(p.clone());

        ARIMA result;
        result.p_order_ = p_order_;
        result.d_order_ = d_order_;
        result.q_order_ = q_order_;
        result.include_intercept_ = include_intercept_;
        result.use_default_flat_priors_ = use_default_flat_priors_;
        result.use_jeffreys_rule_for_scale_ = use_jeffreys_rule_for_scale_;
        result.transform_type_ = transform_type_;
        result.lambda_ = lambda_;
        result.transform_lambda_is_manual_ = transform_lambda_is_manual_;
        result.training_time_steps_ = training_time_steps_;
        result.use_default_training_steps_ = use_default_training_steps_;

        if (time_series_) result.set_time_series(time_series_->clone());
        result.training_time_steps_ = training_time_steps_;
        result.use_default_training_steps_ = use_default_training_steps_;
        result.lambda_ = lambda_;
        result.transform_lambda_is_manual_ = transform_lambda_is_manual_;
        result.use_persisted_transform_lambda_ = true;
        result.set_training_data();
        result.use_persisted_transform_lambda_ = false;
        result.parameters_ = std::move(parms);
        return result;
    }

    // --- IsStationary (C#:1105). POrder >= 2 uses the conservative sum-abs test. ---
    bool is_stationary() const {
        if (p_order_ == 0 || parameters_.empty()) return true;

        int k = include_intercept_ ? 1 : 0;
        if (static_cast<int>(parameters_.size()) <= k) return true;

        std::vector<double> phi(static_cast<std::size_t>(p_order_));
        for (int i = 0; i < p_order_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(k + i)].value();

        if (p_order_ == 1) return std::fabs(phi[0]) < 1.0;

        double sum_abs_phi = 0.0;
        for (int i = 0; i < p_order_; ++i) sum_abs_phi += std::fabs(phi[static_cast<std::size_t>(i)]);
        return sum_abs_phi < 1.0;
    }

    // --- IsInvertible (C#:1131). QOrder >= 2 uses the conservative sum-abs test. ---
    bool is_invertible() const {
        if (q_order_ == 0 || parameters_.empty()) return true;

        int k = include_intercept_ ? 1 : 0;
        k += p_order_;
        if (static_cast<int>(parameters_.size()) <= k) return true;

        std::vector<double> theta(static_cast<std::size_t>(q_order_));
        for (int i = 0; i < q_order_; ++i)
            theta[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(k + i)].value();

        if (q_order_ == 1) return std::fabs(theta[0]) < 1.0;

        double sum_abs_theta = 0.0;
        for (int i = 0; i < q_order_; ++i)
            sum_abs_theta += std::fabs(theta[static_cast<std::size_t>(i)]);
        return sum_abs_theta < 1.0;
    }

    // --- Validate (C#:1155). ---
    ValidationResult validate() const override {
        ValidationResult result;  // is_valid = true

        if (!time_series_) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: Time series is null.");
            return result;
        }

        if (time_series_->count() < 10) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Time series must have at least 10 observations.");
        }
        if (time_series_->time_interval() == numerics::data::TimeInterval::Irregular) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Time series analysis requires a regular time interval. Resample or "
                "convert the series to a regular interval before estimating.");
        }
        if (p_order_ < 0 || p_order_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: AR order (p) must be between 0 and 10.");
        }
        if (d_order_ < 0 || d_order_ > 2) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Differencing order (d) must be between 0 and 2.");
        }
        if (q_order_ < 0 || q_order_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: MA order (q) must be between 0 and 10.");
        }
        if (p_order_ == 0 && q_order_ == 0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: At least one of AR order (p) or MA order (q) must be greater than 0.");
        }
        if (training_time_steps_ > time_series_->count()) {
            result.is_valid = false;
            result.validation_messages.push_back(default_training_window::exceeds_series_message(
                use_default_training_steps_, time_series_->count(), d_order_,
                std::max(p_order_, q_order_), expected_parameter_count()));
        }

        int max_order = std::max(p_order_, q_order_);
        if (time_series_->count() <= max_order + d_order_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Time series length (" + std::to_string(time_series_->count()) +
                ") must exceed max order + differencing (" + std::to_string(max_order + d_order_) +
                ").");
        }

        int effective_raw_training_steps = std::min(training_time_steps_, time_series_->count());
        int training_difference_count = std::max(0, effective_raw_training_steps - d_order_);
        if (training_difference_count <= max_order) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The raw training window provides " +
                std::to_string(training_difference_count) +
                " differenced model steps, which must exceed the conditional AR/MA order (" +
                std::to_string(max_order) + ").");
        }

        if (d_order_ > 0 && training_time_steps_ > time_series_->count() - d_order_) {
            result.validation_messages.push_back(
                "Warning: TrainingTimeSteps (" + std::to_string(training_time_steps_) +
                ") exceeds the differenced series length (" +
                std::to_string(time_series_->count() - d_order_) +
                "). Effective training will use " +
                std::to_string(time_series_->count() - d_order_) + " time steps.");
        }

        for (const auto& p : parameters_) {
            ValidationResult v = p.validate();
            if (!v.is_valid) {
                result.is_valid = false;
                for (const auto& m : v.validation_messages) result.validation_messages.push_back(m);
            }
        }
        if (p_order_ > 0 && !is_stationary()) {
            // C# message uses Greek/em-dash glyphs; ASCII-normalized here (keeps the "Warning" /
            // "stationarity" tokens the tests key on). See task-T2-report.md.
            result.validation_messages.push_back(
                "Warning: AR parameters do not satisfy the sum-of-absolute-values stationarity "
                "sufficient condition (sum|phi_i| < 1). The model may still be stationary - this "
                "check is conservative for orders >= 3 - but forecasts may be unstable if it is "
                "not.");
        }
        if (q_order_ > 0 && !is_invertible()) {
            result.validation_messages.push_back(
                "Warning: MA parameters do not satisfy the sum-of-absolute-values invertibility "
                "sufficient condition (sum|theta_i| < 1). The model may still be invertible - this "
                "check is conservative for orders >= 2 - but uniqueness of the MA representation is "
                "not guaranteed if it is not.");
        }
        if (transform_fit_validation_message_) {
            result.is_valid = false;
            result.validation_messages.push_back(*transform_fit_validation_message_);
        }
        return result;
    }

    // --- GenerateRandomValues (C#:1242): ISimulatable entry point. Bit-exact MersenneTwister. ---
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0)
            throw std::out_of_range("Sample size must be positive.");

        numerics::sampling::MersenneTwister rng =
            seed >= 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                      : numerics::sampling::MersenneTwister();

        int param_index = 0;
        double intercept = 0.0;
        if (include_intercept_) {
            intercept = parameters_[static_cast<std::size_t>(param_index)].value();
            param_index++;
        }
        std::vector<double> phi(static_cast<std::size_t>(p_order_));
        for (int i = 0; i < p_order_; ++i)
            phi[static_cast<std::size_t>(i)] =
                parameters_[static_cast<std::size_t>(param_index + i)].value();
        param_index += p_order_;

        std::vector<double> theta(static_cast<std::size_t>(q_order_));
        for (int i = 0; i < q_order_; ++i)
            theta[static_cast<std::size_t>(i)] =
                parameters_[static_cast<std::size_t>(param_index + i)].value();
        param_index += q_order_;

        double sigma = parameters_[static_cast<std::size_t>(param_index)].value();
        numerics::distributions::Normal normal(0.0, sigma);

        int model_sample_size = std::max(0, sample_size - d_order_);
        std::vector<double> series(static_cast<std::size_t>(model_sample_size));
        std::vector<double> epsilon(static_cast<std::size_t>(model_sample_size));

        for (int t = 0; t < model_sample_size; ++t)
            epsilon[static_cast<std::size_t>(t)] = normal.inverse_cdf(rng.next_double());

        int max_order = std::max(p_order_, q_order_);
        for (int t = 0; t < std::min(max_order, model_sample_size); ++t)
            series[static_cast<std::size_t>(t)] = intercept + epsilon[static_cast<std::size_t>(t)];

        for (int t = max_order; t < model_sample_size; ++t) {
            double value = intercept;
            for (int j = 0; j < p_order_; ++j)
                value += phi[static_cast<std::size_t>(j)] *
                         (series[static_cast<std::size_t>(t - 1 - j)] - intercept);
            value += epsilon[static_cast<std::size_t>(t)];
            for (int j = 0; j < q_order_; ++j)
                value += theta[static_cast<std::size_t>(j)] *
                         epsilon[static_cast<std::size_t>(t - 1 - j)];
            series[static_cast<std::size_t>(t)] = value;
        }

        std::vector<double> transformed_levels =
            d_order_ > 0 ? integrate_generated_differences(series, sample_size) : std::move(series);
        return inverse_transform_generated_series(std::move(transformed_levels));
    }

   private:
    // Reconstructs transformed levels from generated highest-order differences using observed
    // transformed anchors when data are attached and zero transformed anchors otherwise.
    std::vector<double> integrate_generated_differences(const std::vector<double>& differences,
                                                        int sample_size) const {
        int anchor_count = std::min(d_order_, sample_size);
        std::vector<double> anchors(static_cast<std::size_t>(anchor_count), 0.0);
        if (training_time_series_ && training_time_series_->count() > 0) {
            if (training_time_series_->count() < anchor_count) {
                throw std::runtime_error("At least " + std::to_string(anchor_count) +
                                         " transformed observations are required as generation "
                                         "anchors.");
            }
            for (int i = 0; i < anchor_count; ++i)
                anchors[static_cast<std::size_t>(i)] = (*training_time_series_)[i].value();
        }

        if (sample_size <= d_order_) return anchors;

        std::vector<double> initial_values(static_cast<std::size_t>(d_order_), 0.0);
        std::vector<double> working_anchors = anchors;
        initial_values[0] = working_anchors[0];
        int working_count = d_order_;
        for (int level = 1; level < d_order_; ++level) {
            for (int i = 0; i < working_count - 1; ++i)
                working_anchors[static_cast<std::size_t>(i)] =
                    working_anchors[static_cast<std::size_t>(i + 1)] -
                    working_anchors[static_cast<std::size_t>(i)];
            --working_count;
            initial_values[static_cast<std::size_t>(level)] = working_anchors[0];
        }

        std::vector<double> current = differences;
        for (int level = d_order_ - 1; level >= 0; --level) {
            std::vector<double> integrated(current.size() + 1);
            integrated[0] = initial_values[static_cast<std::size_t>(level)];
            for (std::size_t i = 0; i < current.size(); ++i)
                integrated[i + 1] = integrated[i] + current[i];
            current = std::move(integrated);
        }
        return current;
    }

    // Converts a completed transformed-level simulation to the raw response scale.
    std::vector<double> inverse_transform_generated_series(std::vector<double> values) const {
        if (transform_type_ == Transform::None) return values;
        for (double& v : values) {
            v = transform_type_ == Transform::YeoJohnson
                    ? numerics::data::YeoJohnson::inverse_transform(v, lambda_)
                    : numerics::data::BoxCox::inverse_transform(v, lambda_);
        }
        return values;
    }

    // Computes one log-Jacobian term per raw observation in the likelihood window.
    std::vector<double> compute_log_jacobian_terms(const std::vector<double>& values) const {
        std::vector<double> terms(values.size());
        std::vector<double> single(1);
        for (std::size_t i = 0; i < values.size(); ++i) {
            single[0] = values[i];
            terms[i] = transform_type_ == Transform::YeoJohnson
                           ? numerics::data::YeoJohnson::log_jacobian(single, lambda_)
                           : numerics::data::BoxCox::log_jacobian(single, lambda_);
        }
        return terms;
    }

    // Gets per-observation log-Jacobian terms aligned with the evaluated model steps.
    std::vector<double> get_log_jacobian_terms(int count) const {
        if (log_jacobian_terms_ && static_cast<int>(log_jacobian_terms_->size()) == count)
            return *log_jacobian_terms_;

        std::vector<double> terms(static_cast<std::size_t>(std::max(0, count)), 0.0);
        if (count > 0 && log_jacobian_ != 0.0)
            std::fill(terms.begin(), terms.end(), log_jacobian_ / count);
        return terms;
    }

    void reset_default_training_steps_for_new_time_series() {
        use_default_training_steps_ = true;
        if (!time_series_ || time_series_->count() == 0) {
            training_time_steps_ = 0;
            return;
        }
        set_default_training_steps();
    }

    void set_default_training_steps() {
        if (!time_series_ || time_series_->count() == 0) return;
        set_training_time_steps(default_training_window::steps(
            time_series_->count(), d_order_, std::max(p_order_, q_order_),
            expected_parameter_count()));
    }

    bool refresh_default_training_window() {
        if (!use_default_training_steps_ || !time_series_ || time_series_->count() == 0)
            return false;
        int steps = default_training_window::steps(
            time_series_->count(), d_order_, std::max(p_order_, q_order_),
            expected_parameter_count());
        if (steps == training_time_steps_) return false;
        training_time_steps_ = steps;
        return true;
    }

    int expected_parameter_count() const {
        return (include_intercept_ ? 1 : 0) + p_order_ + q_order_ + 1;
    }

    // --- Difference: d successive first-differences; clones ordinates (drops index 0 each pass). ---
    static TimeSeries difference(const TimeSeries& series, int order) {
        if (order <= 0) return series;
        TimeSeries result = series;
        for (int d = 0; d < order; ++d) {
            TimeSeries diffed(result.time_interval());
            for (int i = 1; i < result.count(); ++i) {
                TimeSeries::Ordinate ord = result[i];
                ord.set_value(result[i].value() - result[i - 1].value());
                diffed.add(ord);
            }
            result = std::move(diffed);
        }
        return result;
    }

    // --- SetTrainingData: atomic transform state + training-prefix lambda fit + differencing. ---
    void set_training_data() {
        transform_fit_validation_message_.reset();
        log_jacobian_ = 0;
        log_jacobian_terms_.reset();
        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
        }
        if (!time_series_) {
            transformed_time_series_.reset();
            training_time_series_.reset();
            diff_series_.reset();
            return;
        }

        TimeSeries transformed(time_series_->time_interval());
        TimeSeries training(time_series_->time_interval());
        TimeSeries empty_diff(time_series_->time_interval());
        int effective = std::min(training_time_steps_, time_series_->count());

        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
        } else if (effective <= 0) {
            lambda_ = 0;
            transformed_time_series_ = std::move(transformed);
            training_time_series_ = std::move(training);
            diff_series_ = std::move(empty_diff);
            return;
        } else if (!transform_lambda_is_manual_ && !use_persisted_transform_lambda_) {
            std::vector<double> fitting_values =
                subset(time_series_->values_to_array(), 0, effective - 1);
            lambda_ = transform_type_ == Transform::BoxCox
                          ? numerics::data::BoxCox::fit_lambda(fitting_values)
                          : numerics::data::YeoJohnson::fit_lambda(fitting_values);
            if (!numerics::is_finite(lambda_)) {
                lambda_ = 0;
                std::string transform_name =
                    transform_type_ == Transform::BoxCox ? "Box-Cox" : "Yeo-Johnson";
                transform_fit_validation_message_ =
                    "Error: " + transform_name +
                    " lambda estimation failed. Select a different transform or revise the "
                    "time-series data.";
                transformed_time_series_ = std::move(transformed);
                training_time_series_ = std::move(training);
                diff_series_ = std::move(empty_diff);
                return;
            }
        }

        for (int i = 0; i < time_series_->count(); ++i) {
            TimeSeries::Ordinate ordinate = (*time_series_)[i].clone();
            if (transform_type_ == Transform::Logarithmic || transform_type_ == Transform::BoxCox)
                ordinate.set_value(numerics::data::BoxCox::transform(ordinate.value(), lambda_));
            else if (transform_type_ == Transform::YeoJohnson)
                ordinate.set_value(
                    numerics::data::YeoJohnson::transform(ordinate.value(), lambda_));
            transformed.add(ordinate);
        }

        for (int i = 0; i < effective; ++i) training.add(transformed[i].clone());

        transformed_time_series_ = std::move(transformed);
        training_time_series_ = std::move(training);
        diff_series_ = difference(*training_time_series_, d_order_);

        int max_order = std::max(p_order_, q_order_);
        int start_idx = std::max(0, d_order_ + max_order);
        int end_idx = effective - 1;
        if (transform_type_ != Transform::None && end_idx >= start_idx) {
            std::vector<double> likelihood_values =
                subset(time_series_->values_to_array(), start_idx, end_idx);
            log_jacobian_ = transform_type_ == Transform::YeoJohnson
                                ? numerics::data::YeoJohnson::log_jacobian(likelihood_values, lambda_)
                                : numerics::data::BoxCox::log_jacobian(likelihood_values, lambda_);
            log_jacobian_terms_ = compute_log_jacobian_terms(likelihood_values);
        }
    }

    // Numerics ExtensionMethods.Subset(start, end): inclusive slice, clamped to bounds.
    static std::vector<double> subset(const std::vector<double>& v, int start, int end) {
        std::vector<double> out;
        if (start < 0) start = 0;
        if (end >= static_cast<int>(v.size())) end = static_cast<int>(v.size()) - 1;
        for (int i = start; i <= end; ++i) out.push_back(v[static_cast<std::size_t>(i)]);
        return out;
    }

    std::optional<TimeSeries> time_series_;
    std::optional<TimeSeries> transformed_time_series_;
    std::optional<TimeSeries> training_time_series_;
    std::optional<TimeSeries> diff_series_;
    int p_order_ = 1;
    int d_order_ = 0;
    int q_order_ = 0;
    bool include_intercept_ = true;

    Transform transform_type_ = Transform::None;
    double lambda_ = 0;
    bool transform_lambda_is_manual_ = false;
    bool use_persisted_transform_lambda_ = false;
    double log_jacobian_ = 0;
    std::optional<std::vector<double>> log_jacobian_terms_;
    std::optional<std::string> transform_fit_validation_message_;

    int training_time_steps_ = 0;
    bool use_default_training_steps_ = true;
    bool use_jeffreys_rule_for_scale_ = true;
};

}  // namespace corehydro::models
