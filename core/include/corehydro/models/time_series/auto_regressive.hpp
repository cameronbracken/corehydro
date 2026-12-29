// ported from: RMC-BestFit/src/RMC.BestFit/Models/TimeSeries/AutoRegressive.cs @ 0d478ef
//
// v2.0.1 (0d478ef):
//   - Default training window switched to default_training_window::steps(N, 0, p, k) =
//     max(p + k + 10, floor(0.8 * N)), refreshed on Order / IncludeIntercept changes and
//     reported via default_training_window::exceeds_series_message().
//   - Atomic transform state: automatic Box-Cox / Yeo-Johnson lambda is fitted ONLY on the
//     training prefix [0 .. effectiveTrainingSteps - 1], full transformed_time_series_ is kept,
//     transform_lambda() exposes the effective exponent, and set_transform_parameters(lambda1,
//     lambda2) rejects non-finite lambda1, ignores lambda2, and marks manual state.
//   - Per-observation log-Jacobian terms in pointwise_data_log_likelihood() and
//     pointwise_data_log_likelihood_components() (exact change-of-variables attribution).
//   - Non-finite or non-positive scale (sigma <= 0 || !is_finite(sigma)) returns -inf across all
//     five likelihood and prior methods; Jeffreys component classified as JeffreysScalePrior.
//   - predict() / predict_components() throw std::out_of_range on forecast_steps < 0;
//     generate_random_series() added (throws on time_steps < 1, clamps forecast steps to >= 0);
//     generate_random_values() applies inverse_transform_generated_series(); clone() added.
//
// Autoregressive AR(p) time-series model:
//   Y(t) = mu + phi_1*(Y(t-1) - mu) + ... + phi_p*(Y(t-p) - mu) + eps(t),  eps(t) ~ N(0, sigma^2)
// on top of ModelBase (the shared likelihood surface the Estimation layer optimizes/samples) and
// ISimulatable<std::vector<double>> (C# ISimulatable<double[]>). Supports None/Logarithmic/
// Box-Cox/Yeo-Johnson data transforms, a training/forecasting split, and the optional Jeffreys
// (1/sigma) scale prior.
//
// Deliberately NOT ported (project-wide non-ports):
//   - XML (ToXElement / the XElement ctor): project-wide non-port.
//   - INotifyPropertyChanged / RaisePropertyChange / Parameter_PropertyChanged /
//     TimeSeries_CollectionChanged: WPF data-binding plumbing, ported as silent no-ops.
//   - The C# catch (ArithmeticException) around FitLambda: the ported fit_lambda never throws,
//     returning NaN instead, so only the !is_finite(lambda_) branch is reachable here.
//
// RNG deviation (documented): C# Predict() draws its stochastic-forecast noise from
// System.Random (a .NET LCG with no ported equivalent); this port substitutes the ported
// MersenneTwister. Same-seed reproducibility and different-seed divergence hold, but the exact
// seeded forecast VALUES are not C#-reproducible. GenerateRandomValues uses the ported
// MersenneTwister exactly as the C# does (bit-exact).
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
#include "corehydro/models/time_series/transform_type.hpp"
#include "corehydro/numerics/data/box_cox.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/data/yeo_johnson.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models {

class AutoRegressive : public ModelBase, public ISimulatable<std::vector<double>> {
   public:
    using TimeSeries = numerics::data::TimeSeries;

    // Prediction decomposition (C# tuple (double[] Y, double[] InterceptPart, double[] ARPart)).
    struct PredictResult {
        std::vector<double> y;
        std::vector<double> intercept_part;
        std::vector<double> ar_part;
    };

    // --- Construction (AutoRegressive.cs:44-62). ---

    // Empty AR(1) model with default order 1 and intercept (C#:44).
    AutoRegressive() {
        order_ = 1;
        include_intercept_ = true;
        set_default_parameters();
    }

    // AR model over the given time series (C#:57). Setting the series triggers the same
    // SetDefaultTrainingSteps/SetTrainingData/SetDefaultParameters cascade as the C# setter.
    explicit AutoRegressive(const TimeSeries& time_series, int order = 1,
                            bool include_intercept = true) {
        order_ = order;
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

    int order() const { return order_; }
    void set_order(int value) {
        if (order_ != value) {
            order_ = value;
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

    // Number of steps reserved for out-of-sample forecasting (C#:280).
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

    // --- SetDefaultParameters (C#:404). ---
    void set_default_parameters() override {
        parameters_.clear();  // C# `_parameters = new List<>()`; PropertyChanged unsub -> no-op.

        double mean = 0, sigma = 1, min = -10, max = 10, sigma_ub = 10;

        if (training_time_series_ && training_time_series_->count() > order_) {
            mean = training_time_series_->mean_value();
            sigma = training_time_series_->standard_deviation();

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

        for (int i = 1; i <= order_; ++i) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("AR (\xCF\x86") + to_subscript(i) + ")",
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

    // --- Residuals (C#:493): mean-centered AR recursion, warm-up res[t]=0 for t < Order. ---
    std::vector<double> residuals(const std::vector<double>& parameters) const {
        if (!training_time_series_) return {};
        int effective = std::min(training_time_steps_, training_time_series_->count());
        if (effective < 0) effective = 0;
        std::vector<double> res(static_cast<std::size_t>(effective), 0.0);

        int k = 0;
        double mu = include_intercept_ ? parameters[static_cast<std::size_t>(k++)] : 0.0;
        std::vector<double> phi(static_cast<std::size_t>(order_));
        for (int i = 0; i < order_; ++i) phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];

        for (int t = 0; t < effective; ++t) {
            if (t < order_) {
                res[static_cast<std::size_t>(t)] = 0.0;
            } else {
                double prediction = mu;
                for (int p = 1; p <= order_; ++p)
                    prediction += phi[static_cast<std::size_t>(p - 1)] *
                                  ((*training_time_series_)[t - p].value() - mu);
                res[static_cast<std::size_t>(t)] = (*training_time_series_)[t].value() - prediction;
            }
        }
        return res;
    }

    // --- DataLogLikelihood (C#:528): conditional Gaussian starting at t = Order + logJacobian. ---
    double data_log_likelihood(std::vector<double>& parameters) const override {
        if (!training_time_series_ || training_time_series_->count() <= order_)
            return -std::numeric_limits<double>::infinity();

        for (double v : parameters)
            if (std::isnan(v)) return -std::numeric_limits<double>::infinity();

        std::vector<double> res = residuals(parameters);
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return -std::numeric_limits<double>::infinity();
        numerics::distributions::Normal norm(0.0, sigma);
        double log_lh = 0.0;
        for (int t = order_; t < static_cast<int>(res.size()); ++t)
            log_lh += norm.log_pdf(res[static_cast<std::size_t>(t)]);
        return log_lh + log_jacobian_;
    }

    // --- PointwiseDataLogLikelihood. ---
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        if (!training_time_series_ || training_time_series_->count() <= order_) return {};

        int effective = std::min(training_time_steps_, training_time_series_->count());
        int n = effective - order_;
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
        for (int t = order_; t < static_cast<int>(res.size()); ++t)
            result[static_cast<std::size_t>(idx++)] =
                norm.log_pdf(res[static_cast<std::size_t>(t)]) +
                jacobian_terms[static_cast<std::size_t>(t - order_)];
        return result;
    }

    // --- PointwiseDataLogLikelihoodComponents. ---
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        if (!training_time_series_ || training_time_series_->count() <= order_) return {};

        int effective = std::min(training_time_steps_, training_time_series_->count());
        int n = effective - order_;
        if (n <= 0) return {};

        std::vector<DataComponent> result;
        result.reserve(static_cast<std::size_t>(n));
        std::vector<double> response = training_time_series_->values_to_array();

        for (double v : parameters) {
            if (std::isnan(v)) {
                for (int j = 0; j < n; ++j) {
                    int t_idx = order_ + j;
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
                int t_idx = order_ + j;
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
        for (int t = order_; t < static_cast<int>(res.size()); ++t) {
            double log_lh = norm.log_pdf(res[static_cast<std::size_t>(t)]) +
                            jacobian_terms[static_cast<std::size_t>(t - order_)];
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

    // --- Predict. Returns Y + component decomposition. ---
    PredictResult predict_components(const std::vector<double>& parameters, int forecast_steps = 0,
                                     int seed = -1) const {
        if (forecast_steps < 0)
            throw std::out_of_range("Forecast steps must be zero or positive.");
        if (!time_series_) throw std::runtime_error("TimeSeries must be set.");

        int total_steps = training_time_steps_ + forecast_steps;
        if (total_steps < 0) total_steps = 0;

        std::vector<double> y(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> intercept_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> ar_part(static_cast<std::size_t>(total_steps), 0.0);

        int k = 0;
        double mu = include_intercept_ ? parameters[static_cast<std::size_t>(k++)] : 0.0;
        std::vector<double> phi(static_cast<std::size_t>(order_));
        for (int i = 0; i < order_; ++i) phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        double sigma = parameters[static_cast<std::size_t>(k)];

        // C# uses System.Random here (no ported equivalent); ported MersenneTwister substituted.
        std::optional<numerics::sampling::MersenneTwister> prng;
        std::optional<numerics::distributions::Normal> err_dist;
        if (seed >= 0) {
            prng.emplace(static_cast<std::uint32_t>(seed));
            err_dist.emplace(0.0, sigma);
        }

        for (int t = 0; t < total_steps; ++t) {
            intercept_part[static_cast<std::size_t>(t)] = mu;

            double ar = 0.0;
            if (t >= order_) {
                for (int p = 1; p <= order_; ++p) {
                    if (training_time_series_ && t - p < training_time_steps_ &&
                        t - p < training_time_series_->count()) {
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              ((*training_time_series_)[t - p].value() - mu);
                    } else {
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              (y[static_cast<std::size_t>(t - p)] - mu);
                    }
                }
            }
            ar_part[static_cast<std::size_t>(t)] = ar;

            if (t < order_ && training_time_series_ && t < training_time_series_->count()) {
                y[static_cast<std::size_t>(t)] = (*training_time_series_)[t].value();
            } else {
                y[static_cast<std::size_t>(t)] = mu + ar;
                if (prng && t >= order_)
                    y[static_cast<std::size_t>(t)] += err_dist->inverse_cdf(prng->next_double());
            }
        }

        if (transform_type_ == Transform::Logarithmic || transform_type_ == Transform::BoxCox) {
            for (int t = 0; t < total_steps; ++t)
                y[static_cast<std::size_t>(t)] =
                    numerics::data::BoxCox::inverse_transform(y[static_cast<std::size_t>(t)], lambda_);
        } else if (transform_type_ == Transform::YeoJohnson) {
            for (int t = 0; t < total_steps; ++t)
                y[static_cast<std::size_t>(t)] = numerics::data::YeoJohnson::inverse_transform(
                    y[static_cast<std::size_t>(t)], lambda_);
        }

        return {std::move(y), std::move(intercept_part), std::move(ar_part)};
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
    AutoRegressive clone() const {
        std::vector<ModelParameter> parms;
        parms.reserve(parameters_.size());
        for (const auto& p : parameters_) parms.push_back(p.clone());

        AutoRegressive result;
        result.order_ = order_;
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

    // --- IsStationary (C#:859). ---
    bool is_stationary() const {
        if (parameters_.empty()) return true;

        int k = include_intercept_ ? 1 : 0;
        if (static_cast<int>(parameters_.size()) <= k) return true;

        std::vector<double> phi(static_cast<std::size_t>(order_));
        for (int i = 0; i < order_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(k + i)].value();

        if (order_ == 1) return std::fabs(phi[0]) < 1.0;
        if (order_ == 2)
            return phi[0] + phi[1] < 1.0 && phi[1] - phi[0] < 1.0 && std::fabs(phi[1]) < 1.0;

        double sum_abs_phi = 0.0;
        for (int i = 0; i < order_; ++i) sum_abs_phi += std::fabs(phi[static_cast<std::size_t>(i)]);
        return sum_abs_phi < 1.0;
    }

    // --- Validate (C#:885). ---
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
        if (order_ < 1 || order_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: AR order must be between 1 and 10.");
        }
        if (training_time_steps_ < number_of_parameters()) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Training time steps (" + std::to_string(training_time_steps_) +
                ") must be at least equal to the number of parameters (" +
                std::to_string(number_of_parameters()) + ").");
        }
        if (training_time_steps_ > time_series_->count()) {
            result.is_valid = false;
            result.validation_messages.push_back(default_training_window::exceeds_series_message(
                use_default_training_steps_, time_series_->count(), 0, order_,
                expected_parameter_count()));
        }
        if (time_series_->count() <= order_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Time series length (" + std::to_string(time_series_->count()) +
                ") must exceed AR order (" + std::to_string(order_) + ").");
        }

        for (const auto& p : parameters_) {
            ValidationResult v = p.validate();
            if (!v.is_valid) {
                result.is_valid = false;
                for (const auto& m : v.validation_messages) result.validation_messages.push_back(m);
            }
        }
        if (!is_stationary()) {
            // C# message uses Greek/em-dash glyphs; ASCII-normalized here (keeps the "Warning" /
            // "stationarity" tokens the tests key on). See task-T1-report.md.
            result.validation_messages.push_back(
                "Warning: AR parameters do not satisfy the sum-of-absolute-values stationarity "
                "sufficient condition (sum|phi_i| < 1). The model may still be stationary - this "
                "check is conservative for orders >= 3 - but forecasts may be unstable if it is "
                "not.");
        }
        if (transform_fit_validation_message_) {
            result.is_valid = false;
            result.validation_messages.push_back(*transform_fit_validation_message_);
        }
        return result;
    }

    // --- GenerateRandomValues (C#:949): ISimulatable entry point. Bit-exact MersenneTwister. ---
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0)
            throw std::out_of_range("Sample size must be positive.");

        int param_index = 0;
        double mu = 0.0;
        if (include_intercept_) {
            mu = parameters_[static_cast<std::size_t>(param_index)].value();
            param_index++;
        }
        std::vector<double> phi(static_cast<std::size_t>(order_));
        for (int i = 0; i < order_; ++i) {
            phi[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(param_index)].value();
            param_index++;
        }
        double sigma = parameters_[static_cast<std::size_t>(param_index)].value();

        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();
        numerics::distributions::Normal normal(0.0, sigma);

        if (sample_size < 0)
            throw std::out_of_range("Sample size must be non-negative.");
        std::vector<double> series(static_cast<std::size_t>(sample_size));
        const int init_steps = std::min(order_, sample_size);
        for (int i = 0; i < init_steps; ++i)
            series[static_cast<std::size_t>(i)] = mu + normal.inverse_cdf(rng.next_double());

        for (int t = order_; t < sample_size; ++t) {
            double value = mu;
            for (int j = 0; j < order_; ++j)
                value += phi[static_cast<std::size_t>(j)] *
                         (series[static_cast<std::size_t>(t - 1 - j)] - mu);
            value += normal.inverse_cdf(rng.next_double());
            series[static_cast<std::size_t>(t)] = value;
        }
        return inverse_transform_generated_series(std::move(series));
    }

   private:
    // Converts a completed model-scale simulation to the raw response scale.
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
            time_series_->count(), 0, order_, expected_parameter_count()));
    }

    bool refresh_default_training_window() {
        if (!use_default_training_steps_ || !time_series_ || time_series_->count() == 0)
            return false;
        int steps = default_training_window::steps(time_series_->count(), 0, order_,
                                                   expected_parameter_count());
        if (steps == training_time_steps_) return false;
        training_time_steps_ = steps;
        return true;
    }

    int expected_parameter_count() const {
        return (include_intercept_ ? 1 : 0) + order_ + 1;
    }

    // --- SetTrainingData: atomic transform state + training-prefix lambda fit. ---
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
            return;
        }

        TimeSeries transformed(time_series_->time_interval());
        TimeSeries training(time_series_->time_interval());
        int effective = std::min(training_time_steps_, time_series_->count());

        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
        } else if (effective <= 0) {
            lambda_ = 0;
            transformed_time_series_ = std::move(transformed);
            training_time_series_ = std::move(training);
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

        if (transform_type_ != Transform::None && effective > order_) {
            std::vector<double> likelihood_values =
                subset(time_series_->values_to_array(), order_, effective - 1);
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
    int order_ = 1;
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
