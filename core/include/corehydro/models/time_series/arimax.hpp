// ported from: upstream/RMC-BestFit/src/RMC.BestFit/Models/TimeSeries/ARIMAX.cs @ 0d478ef
//
// v2.0.1 (0d478ef):
//   - Default training window switched to default_training_window::steps(N, d, K, k) =
//     max(d + K + k + 10, floor(0.8 * N)) where K = conditional_order() =
//     has_covariates() ? max(q, p + b) : max(p, q); refreshed on structural/covariate changes
//     and reported via default_training_window::exceeds_series_message().
//   - Exact-date level-covariate alignment: difference_with_later_timestamps() preserves the
//     later raw date at every differencing step, rebuild_training_covariate_alignment() /
//     build_prediction_covariate_positions() / build_generation_covariate_positions() pair
//     covariates strictly by DateTime (rejecting missing or duplicate timestamps and appending
//     the migration hint once when any timestamp is missing).
//   - Atomic transform state & training-prefix isolation: automatic Box-Cox / Yeo-Johnson lambda
//     is fitted ONLY on the raw training prefix [0 .. effectiveRawTrainingSteps - 1],
//     training_time_series_ is sliced to max(0, effectiveRawTrainingSteps - d),
//     set_default_parameters() reads training_time_series_ (not diff_series_), transform_lambda()
//     exposes the effective exponent, set_transform_parameters(lambda1, lambda2) rejects
//     non-finite lambda1 and ignores lambda2, and refresh_log_jacobian_window() maintains exact
//     per-observation log-Jacobian terms from raw index d + K.
//   - Non-finite or non-positive scale (sigma <= 0 || !is_finite(sigma)) returns -inf across all
//     five likelihood and prior methods; empty/null series or insufficient training window
//     (residuals.size() <= K) now returns -inf (was 0.0 in v2.0.0); validate() enforces
//     trainingDifferenceCount > K.
//   - set_covariates(covariates, bool reset_parameters = true) overload; clone() preserves
//     transform_lambda, training window, covariates (reset_parameters = false), and custom
//     parameters_; set_use_default_flat_priors() rebuilds defaults when turned on.
//   - predict() / predict_components() throw std::out_of_range on forecast_steps < 0, run on
//     modelSteps = totalSteps - d, align components at raw slots t + d, and reconstruct levels via
//     time_series_prediction_integrator::reconstruct_conditional_levels().
//   - generate_random_series() added (throws on time_steps < 1, clamps forecast steps to >= 0);
//     generate_random_values() generates purely on model scale (fixing the v2.0.0 double-transform
//     bug), integrates from observed/zero anchors, and inverse-transforms once at the end.
//
// AutoRegressive Integrated Moving Average with eXogenous variables (ARIMAX). Extends ARIMA with:
//   - an INLINE polynomial trend        gamma1*t + gamma2*t^2 + gamma3*t^3   (Trend enum),
//   - an INLINE Fourier seasonality     psi1*sin(2*pi*t/S) + psi2*cos(2*pi*t/S),
//   - INLINE exogenous covariate regression  sum_i sum_{lag=0..b} beta_{i,lag}*X_i(date(t - lag)).
// Built on ModelBase and ISimulatable<std::vector<double>>.
//
// THE COVARIATE FORECAST-TAIL EXTENSION landed in P6, un-gated by the ported TimeSeries
// container. The nested CovariateExtensionMethod enum (None/BlockBootstrap/KNN) drives real
// covariate resampling in both predict_components() and generate_random_values() (unchanged in
// v2.0.1).
//
// Deliberately NOT ported (project-wide non-ports):
//   - XML (ToXElement / the XElement ctor): project-wide non-port.
//   - INotifyPropertyChanged / RaisePropertyChange / Parameter_PropertyChanged /
//     TimeSeries_CollectionChanged / covariate collection/ordinate event handlers: WPF
//     data-binding plumbing (series are returned by const reference here, so in-place external
//     mutation cannot occur behind ARIMAX's back).
//   - The C# catch (ArithmeticException) around FitLambda: the ported fit_lambda never throws.
//
// RNG deviation (documented): C# Predict() draws its stochastic-forecast noise from System.Random
// (a .NET LCG with no ported equivalent); this port substitutes the ported MersenneTwister.
// GenerateRandomValues uses the ported MersenneTwister exactly as the C# does (bit-exact).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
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

class ARIMAX : public ModelBase, public ISimulatable<std::vector<double>> {
   public:
    using TimeSeries = numerics::data::TimeSeries;

    // Trend types for the deterministic polynomial trend (ARIMAX.cs:158).
    enum class Trend { None, Linear, Quadratic, Cubic };

    // Methods for extending covariate data beyond available observations (ARIMAX.cs:175). All
    // three arms are live as of P6 -- see the file header for the three ways Predict and
    // GenerateRandomValues apply them differently.
    enum class CovariateExtensionMethod { None, BlockBootstrap, KNN };

    // Prediction decomposition (C# tuple (Y, InterceptPart, TrendPart, SeasonalityPart,
    // CovariatePart, ARPart, MAPart)).
    struct PredictResult {
        std::vector<double> y;
        std::vector<double> intercept_part;
        std::vector<double> trend_part;
        std::vector<double> seasonality_part;
        std::vector<double> covariate_part;
        std::vector<double> ar_part;
        std::vector<double> ma_part;
    };

    // --- Construction (ARIMAX.cs:48-65). ---

    // Empty ARIMAX with default AR(1) order and intercept (C#:51).
    ARIMAX() { set_default_parameters(); }

    // ARIMAX over the given time series (C#:60). Setting the series triggers the same
    // InferSeasonalPeriod/SetDefaultTrainingSteps/SetTrainingData cascade as the C# setter, then
    // the ctor body re-runs SetTrainingData()/SetDefaultParameters().
    explicit ARIMAX(const TimeSeries& time_series) {
        set_time_series(time_series);
        set_training_data();
        set_default_parameters();
    }

    // --- Properties. ---

    bool has_time_series() const { return time_series_.has_value(); }
    const TimeSeries& time_series() const { return *time_series_; }
    void set_time_series(const TimeSeries& value) {
        // C# unsubscribes/subscribes CollectionChanged here -> no-op in this port.
        use_persisted_transform_lambda_ = false;
        time_series_ = value;
        seasonal_period_ = infer_seasonal_period();  // C# UpdateSeasonalPeriod().
        reset_default_training_steps_for_new_time_series();
        set_training_data();
        // RaisePropertyChange -> no-op.
        if (use_default_flat_priors()) set_default_parameters();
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

    // Transformed + differenced training series used for calibration (C# TrainingTimeSeries).
    bool has_training_time_series() const { return training_time_series_.has_value(); }
    const TimeSeries& training_time_series() const { return *training_time_series_; }

    // Effective Box-Cox or Yeo-Johnson transformation exponent (C# TransformLambda).
    double transform_lambda() const { return lambda_; }

    // Differenced (full transformed length) series (C# DifferencedSeries).
    bool has_differenced_series() const { return diff_series_.has_value(); }
    const TimeSeries& differenced_series() const { return *diff_series_; }

    // Exogenous regression covariates (C# Covariates / HasCovariates).
    bool has_covariates() const { return covariates_.has_value() && !covariates_->empty(); }
    const std::vector<TimeSeries>& covariates() const { return *covariates_; }

    CovariateExtensionMethod covariate_extension() const { return covariate_extension_; }
    void set_covariate_extension(CovariateExtensionMethod value) {
        if (covariate_extension_ != value) covariate_extension_ = value;
    }

    // Seasonal period inferred from the time-series interval (C# SeasonalPeriod).
    int seasonal_period() const { return seasonal_period_; }

    bool include_intercept() const { return include_intercept_; }
    void set_include_intercept(bool value) {
        if (include_intercept_ != value) {
            include_intercept_ = value;
            bool window_changed = refresh_default_training_window();
            if (window_changed) set_training_data();
            set_default_parameters();
        }
    }

    bool include_seasonality() const { return include_seasonality_; }
    void set_include_seasonality(bool value) {
        if (include_seasonality_ != value) {
            include_seasonality_ = value;
            bool window_changed = refresh_default_training_window();
            if (window_changed) set_training_data();
            set_default_parameters();
        }
    }

    Trend trend_type() const { return trend_type_; }
    void set_trend_type(Trend value) {
        if (trend_type_ != value) {
            trend_type_ = value;
            bool window_changed = refresh_default_training_window();
            if (window_changed) set_training_data();
            set_default_parameters();
        }
    }

    int ar_order_p() const { return ar_order_p_; }
    void set_ar_order_p(int value) {
        if (ar_order_p_ != value) {
            ar_order_p_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    int diff_order_d() const { return diff_order_d_; }
    void set_diff_order_d(int value) {
        if (diff_order_d_ != value) {
            diff_order_d_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    int ma_order_q() const { return ma_order_q_; }
    void set_ma_order_q(int value) {
        if (ma_order_q_ != value) {
            ma_order_q_ = value;
            refresh_default_training_window();
            set_training_data();
            set_default_parameters();
        }
    }

    int x_order_b() const { return x_order_b_; }
    void set_x_order_b(int value) {
        if (x_order_b_ != value) {
            x_order_b_ = value;
            bool window_changed = refresh_default_training_window();
            if (window_changed) {
                set_training_data();
            } else {
                rebuild_training_covariate_alignment();
                refresh_log_jacobian_window();
            }
            set_default_parameters();
        }
    }

    bool use_jeffreys_rule_for_scale() const { return use_jeffreys_rule_for_scale_; }
    void set_use_jeffreys_rule_for_scale(bool value) {
        if (use_jeffreys_rule_for_scale_ != value) use_jeffreys_rule_for_scale_ = value;
    }

    // Rebuilds default parameters when turning flat priors back on (mirrors C# ARIMAX override).
    void set_use_default_flat_priors(bool value) {
        if (use_default_flat_priors_ != value) {
            use_default_flat_priors_ = value;
            if (use_default_flat_priors_) set_default_parameters();
        }
    }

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

    // Number of steps reserved for out-of-sample forecasting.
    int forecasting_time_steps() const {
        return time_series_ ? time_series_->count() - training_time_steps_ : 0;
    }

    // Sets the list of exogenous covariate time series (C# SetCovariates(covariates, resetParameters)).
    // reset_parameters = true recomputes the default window (if active) and rebuilds default
    // parameters; reset_parameters = false preserves the window and existing parameters when the
    // parameter count matches the implied layout.
    void set_covariates(const std::vector<TimeSeries>& covariates, bool reset_parameters = true) {
        covariates_ = covariates;
        if (reset_parameters && refresh_default_training_window()) {
            set_training_data();
        } else {
            rebuild_training_covariate_alignment();
            refresh_log_jacobian_window();
        }
        if (reset_parameters || number_of_parameters() != get_expected_parameter_count())
            set_default_parameters();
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

    // --- SetDefaultParameters: data-driven bounds from _trainingTimeSeries (training prefix
    //     only; holdout values in _diffSeries must not influence calibration). ---
    void set_default_parameters() override {
        int n_steps = 0;
        double mean = 0, min = -10, max = 10;
        double range = max - min;
        double delta1 = 0, delta2 = 0, delta3 = 0;
        double sigma = 1;
        double sigma_lb = numerics::kDoubleMachineEpsilon;
        double sigma_ub = 10;

        if (training_time_series_ && training_time_series_->count() > 0) {
            n_steps = training_time_series_->count();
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

            range = max - min;

            delta1 =
                (training_time_series_->last().value() - training_time_series_->first().value()) /
                n_steps;
            delta2 = delta1 / n_steps;
            delta3 = delta2 / n_steps;
            delta1 = std::pow(10.0, std::floor(std::log10(std::fabs(delta1)) + 1.0));
            delta2 = std::pow(10.0, std::floor(std::log10(std::fabs(delta2)) + 1.0));
            delta3 = std::pow(10.0, std::floor(std::log10(std::fabs(delta3)) + 1.0));

            sigma_ub = std::pow(10.0, std::ceil(std::log10(sigma) + 1.0));
            if (std::isnan(sigma_ub) || std::isinf(sigma_ub)) sigma_ub = 100;
        }

        parameters_.clear();

        // Initial estimates for the trend parameters via polynomial regression.
        double intercept_init = mean;
        double gamma1_init = 0, gamma2_init = 0, gamma3_init = 0;

        if (trend_type_ != Trend::None && training_time_series_ &&
            training_time_series_->count() > 1) {
            int n = training_time_series_->count();
            std::vector<double> y(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i)
                y[static_cast<std::size_t>(i)] = (*training_time_series_)[i].value();

            if (trend_type_ == Trend::Linear) {
                double sum_t = 0, sum_t2 = 0, sum_y = 0, sum_ty = 0;
                for (int t = 0; t < n; ++t) {
                    sum_t += t;
                    sum_t2 += static_cast<double>(t) * t;
                    sum_y += y[static_cast<std::size_t>(t)];
                    sum_ty += t * y[static_cast<std::size_t>(t)];
                }
                double denom = n * sum_t2 - sum_t * sum_t;
                if (std::fabs(denom) > 1e-10) {
                    gamma1_init = (n * sum_ty - sum_t * sum_y) / denom;
                    intercept_init = (sum_y - gamma1_init * sum_t) / n;
                }
            } else if (trend_type_ == Trend::Quadratic) {
                double s0 = n, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
                double sy = 0, sty = 0, st2y = 0;
                for (int t = 0; t < n; ++t) {
                    double t2 = static_cast<double>(t) * t;
                    s1 += t;
                    s2 += t2;
                    s3 += t * t2;
                    s4 += t2 * t2;
                    sy += y[static_cast<std::size_t>(t)];
                    sty += t * y[static_cast<std::size_t>(t)];
                    st2y += t2 * y[static_cast<std::size_t>(t)];
                }
                double det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s2 * s3) +
                             s2 * (s1 * s3 - s2 * s2);
                if (std::fabs(det) > 1e-10) {
                    intercept_init = (sy * (s2 * s4 - s3 * s3) - s1 * (sty * s4 - st2y * s3) +
                                      s2 * (sty * s3 - st2y * s2)) /
                                     det;
                }
            } else if (trend_type_ == Trend::Cubic) {
                intercept_init = y[0];
            }
        }

        // Intercept.
        if (include_intercept_) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/"Intercept (\xCE\xBC)", /*value=*/intercept_init,
                /*lower_bound=*/min, /*upper_bound=*/max,
                std::make_unique<numerics::distributions::Uniform>(min, max));
        }

        // Trend parameters.
        if (trend_type_ == Trend::Linear) {
            add_trend_param("Trend (\xCE\xB3)", gamma1_init, delta1);
        } else if (trend_type_ == Trend::Quadratic) {
            add_trend_param(std::string("Trend (\xCE\xB3") + to_subscript(1) + ")", gamma1_init, delta1);
            add_trend_param(std::string("Trend (\xCE\xB3") + to_subscript(2) + ")", gamma2_init, delta2);
        } else if (trend_type_ == Trend::Cubic) {
            add_trend_param(std::string("Trend (\xCE\xB3") + to_subscript(1) + ")", gamma1_init, delta1);
            add_trend_param(std::string("Trend (\xCE\xB3") + to_subscript(2) + ")", gamma2_init, delta2);
            add_trend_param(std::string("Trend (\xCE\xB3") + to_subscript(3) + ")", gamma3_init, delta3);
        }

        // Seasonality parameters -- Fourier series (ARIMAX.cs:963).
        if (include_seasonality_) {
            double amplitude = range / 4;
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("Seasonality Sin (\xCF\x88") + to_subscript(1) + ")",
                /*value=*/0.0, /*lower_bound=*/-amplitude, /*upper_bound=*/amplitude,
                std::make_unique<numerics::distributions::Uniform>(-amplitude, amplitude));
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("Seasonality Cos (\xCF\x88") + to_subscript(2) + ")",
                /*value=*/0.0, /*lower_bound=*/-amplitude, /*upper_bound=*/amplitude,
                std::make_unique<numerics::distributions::Uniform>(-amplitude, amplitude));
        }

        // Covariate parameters (ARIMAX.cs:987).
        if (covariates_ && !covariates_->empty()) {
            for (int i = 1; i <= static_cast<int>(covariates_->size()); ++i) {
                if (x_order_b_ == 0) {
                    add_covariate_param(std::string("Covariate (\xCE\xB2") + to_subscript(i) + ")");
                } else {
                    for (int j = 0; j <= x_order_b_; ++j) {
                        std::string lag_label = j == 0 ? "" : (",-" + std::to_string(j));
                        add_covariate_param(std::string("Covariate (\xCE\xB2") + to_subscript(i) +
                                            lag_label + ")");
                    }
                }
            }
        }

        // AR parameters.
        for (int i = 1; i <= ar_order_p_; ++i) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("AR (\xCF\x86") + to_subscript(i) + ")",
                /*value=*/0.0, /*lower_bound=*/-2.0, /*upper_bound=*/2.0,
                std::make_unique<numerics::distributions::Uniform>(-2.0, 2.0));
        }

        // MA parameters.
        for (int i = 1; i <= ma_order_q_; ++i) {
            parameters_.emplace_back(
                /*owner_name=*/"", /*name=*/std::string("MA (\xCE\xB8") + to_subscript(i) + ")",
                /*value=*/0.0, /*lower_bound=*/-2.0, /*upper_bound=*/2.0,
                std::make_unique<numerics::distributions::Uniform>(-2.0, 2.0));
        }

        // Scale (standard error) parameter.
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/"Scale (\xCF\x83)", /*value=*/sigma,
            /*lower_bound=*/sigma_lb, /*upper_bound=*/sigma_ub,
            std::make_unique<numerics::distributions::Uniform>(sigma_lb, sigma_ub),
            /*is_positive=*/true);
    }

    // --- SetParameterValues (C#:1070): the base ModelBase body is byte-for-byte the C# body. ---

    // --- Residuals: the mean-function heart driving the likelihood. ---
    std::vector<double> residuals(const std::vector<double>& parameters) const {
        if (!training_time_series_) return {};
        const TimeSeries& training_series = *training_time_series_;
        int effective = training_series.count();

        std::vector<double> y(static_cast<std::size_t>(effective), 0.0);
        std::vector<double> mean(static_cast<std::size_t>(effective), 0.0);
        std::vector<double> epsilon(static_cast<std::size_t>(effective), 0.0);
        std::vector<double> res(static_cast<std::size_t>(effective), 0.0);
        int max_order = conditional_order();

        if (!covariate_alignment_validation_messages_.empty()) {
            std::fill(res.begin(), res.end(), std::numeric_limits<double>::quiet_NaN());
            return res;
        }

        int k = 0;
        double mu = 0;
        std::vector<double> gamma;
        std::vector<double> psi;
        std::vector<std::vector<double>> beta;  // [covariate][lag]
        std::vector<double> phi(static_cast<std::size_t>(ar_order_p_));
        std::vector<double> theta(static_cast<std::size_t>(ma_order_q_));

        if (include_intercept_) mu = parameters[static_cast<std::size_t>(k++)];
        extract_trend(parameters, k, gamma);
        if (include_seasonality_)
            psi = {parameters[static_cast<std::size_t>(k++)], parameters[static_cast<std::size_t>(k++)]};
        extract_beta(parameters, k, beta);
        for (int i = 0; i < ar_order_p_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        for (int i = 0; i < ma_order_q_; ++i)
            theta[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];

        for (int t = 0; t < effective; ++t) {
            mean[static_cast<std::size_t>(t)] = mu;
            mean[static_cast<std::size_t>(t)] += trend_value(gamma, t);
            mean[static_cast<std::size_t>(t)] += seasonality_value(psi, t);

            // Level covariates are matched to the raw-response date represented by this
            // transformed/differenced model step. Covariates are never differenced.
            if (!beta.empty() && has_covariates() && training_covariate_positions_) {
                for (int i = 0; i < static_cast<int>(covariates_->size()); ++i) {
                    for (int lag = 0; lag <= x_order_b_ && lag <= t; ++lag) {
                        int position = training_covariate_positions_->at(i, t, lag);
                        mean[static_cast<std::size_t>(t)] +=
                            beta[static_cast<std::size_t>(i)][static_cast<std::size_t>(lag)] *
                            (*covariates_)[static_cast<std::size_t>(i)][position].value();
                    }
                }
            }

            // AR component (mean-centered on the FULL mean function).
            double ar = 0;
            if (t >= ar_order_p_) {
                for (int p = 1; p <= ar_order_p_; ++p)
                    ar += phi[static_cast<std::size_t>(p - 1)] *
                          (training_series[t - p].value() - mean[static_cast<std::size_t>(t - p)]);
            }

            // MA component.
            double ma = 0;
            for (int q = 1; q <= std::min(t, ma_order_q_); ++q)
                ma += theta[static_cast<std::size_t>(q - 1)] *
                      epsilon[static_cast<std::size_t>(t - q)];

            if (t < max_order) {
                y[static_cast<std::size_t>(t)] = training_series[t].value();
            } else {
                y[static_cast<std::size_t>(t)] = mean[static_cast<std::size_t>(t)] + ar + ma;
            }

            epsilon[static_cast<std::size_t>(t)] =
                training_series[t].value() - y[static_cast<std::size_t>(t)];
            res[static_cast<std::size_t>(t)] = epsilon[static_cast<std::size_t>(t)];
        }
        return res;
    }

    // --- DataLogLikelihood: conditional Gaussian from t = conditional_order() + logJacobian.
    //     Empty/null series or misaligned covariates return -inf (v2.0.1). ---
    double data_log_likelihood(std::vector<double>& parameters) const override {
        if (!covariate_alignment_validation_messages_.empty())
            return -std::numeric_limits<double>::infinity();

        for (double v : parameters)
            if (std::isnan(v)) return -std::numeric_limits<double>::infinity();

        if (parameters.empty()) return -std::numeric_limits<double>::infinity();
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return -std::numeric_limits<double>::infinity();
        numerics::distributions::Normal norm(0.0, sigma);
        std::vector<double> res = residuals(parameters);
        int max_order = conditional_order();

        // An empty conditional sum means no model step is evaluated; invalid rather than 0.0.
        if (static_cast<int>(res.size()) <= max_order)
            return -std::numeric_limits<double>::infinity();

        double log_lh = 0.0;
        for (int t = max_order; t < static_cast<int>(res.size()); ++t)
            log_lh += norm.log_pdf(res[static_cast<std::size_t>(t)]);
        return log_lh + log_jacobian_;
    }

    // --- PointwiseDataLogLikelihood. ---
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        int max_order = conditional_order();
        int effective = training_time_series_ ? training_time_series_->count() : 0;
        int n = effective - max_order;
        if (n <= 0) return {};

        if (!covariate_alignment_validation_messages_.empty())
            return std::vector<double>(static_cast<std::size_t>(n),
                                       -std::numeric_limits<double>::infinity());

        for (double v : parameters)
            if (std::isnan(v))
                return std::vector<double>(static_cast<std::size_t>(n),
                                           -std::numeric_limits<double>::infinity());

        if (parameters.empty())
            return std::vector<double>(static_cast<std::size_t>(n),
                                       -std::numeric_limits<double>::infinity());
        double sigma = parameters.back();
        if (!numerics::is_finite(sigma) || sigma <= 0)
            return std::vector<double>(static_cast<std::size_t>(n),
                                       -std::numeric_limits<double>::infinity());
        numerics::distributions::Normal norm(0.0, sigma);
        std::vector<double> res = residuals(parameters);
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
        int max_order = conditional_order();
        int effective = training_time_series_ ? training_time_series_->count() : 0;
        int n = effective - max_order;
        if (n <= 0) return {};

        std::vector<DataComponent> result;
        result.reserve(static_cast<std::size_t>(n));
        std::vector<double> response =
            training_time_series_ ? training_time_series_->values_to_array() : std::vector<double>{};

        if (!covariate_alignment_validation_messages_.empty()) {
            for (int j = 0; j < n; ++j) {
                int model_index = max_order + j;
                double value = model_index < static_cast<int>(response.size())
                                   ? response[static_cast<std::size_t>(model_index)]
                                   : 0.0;
                result.emplace_back(j, -std::numeric_limits<double>::infinity(), value,
                                    DataComponentType::Exact, 1,
                                    std::string("t=") + std::to_string(model_index));
            }
            return result;
        }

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

        double sigma =
            parameters.empty() ? std::numeric_limits<double>::quiet_NaN() : parameters.back();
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
        std::vector<double> res = residuals(parameters);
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
            result.emplace_back("Jeffreys Scale: \xCF\x83", ll,
                                PriorComponentType::JeffreysScalePrior);
        }
        return result;
    }

    // C# `AppendTail` (line 799): clone the observed covariate and append the resampled tail,
    // walking the dates forward at the series' own interval.
    static TimeSeries append_tail(const TimeSeries& observed, const TimeSeries& tail) {
        TimeSeries extended = observed.clone();
        numerics::data::DateTime next =
            extended.count() > 0
                ? TimeSeries::add_time_interval(extended[extended.count() - 1].index(),
                                                extended.time_interval())
                : observed.start_date();
        for (int j = 0; j < tail.count(); ++j) {
            extended.add(TimeSeries::Ordinate(next, tail[j].value()));
            next = TimeSeries::add_time_interval(next, extended.time_interval());
        }
        return extended;
    }

    // C# `AppendConstantTail` (line 819): the deterministic counterpart, used when no seed was
    // given so a "deterministic forecast" does not depend on one arbitrary resampled path.
    static TimeSeries append_constant_tail(const TimeSeries& observed, double constant,
                                           int tail_length) {
        TimeSeries extended = observed.clone();
        numerics::data::DateTime next =
            extended.count() > 0
                ? TimeSeries::add_time_interval(extended[extended.count() - 1].index(),
                                                extended.time_interval())
                : observed.start_date();
        for (int j = 0; j < tail_length; ++j) {
            extended.add(TimeSeries::Ordinate(next, constant));
            next = TimeSeries::add_time_interval(next, extended.time_interval());
        }
        return extended;
    }

    // --- Predict: runs the ARMA recursion on modelSteps = totalSteps - d with exact-date level
    //     covariates, aligns components to raw slots t + d, reconstructs levels via
    //     TimeSeriesPredictionIntegrator, then inverse-transforms once back to the original scale. ---
    PredictResult predict_components(
        const std::vector<double>& parameters, int forecast_steps = 0, int seed = -1,
        const std::vector<TimeSeries>* forecast_covariates = nullptr) const {
        if (forecast_steps < 0)
            throw std::out_of_range("Forecast steps must be zero or positive.");

        int total_steps = training_time_steps_ + forecast_steps;
        int model_steps = total_steps - diff_order_d_;
        int training_model_steps = training_time_steps_ - diff_order_d_;
        if (total_steps < 0 || model_steps < 0)
            throw std::out_of_range("Training steps must be at least the differencing order.");

        std::vector<double> model_y(static_cast<std::size_t>(model_steps), 0.0);
        std::vector<double> intercept_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> trend_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> seasonality_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> covariate_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> ar_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> ma_part(static_cast<std::size_t>(total_steps), 0.0);
        std::vector<double> mean(static_cast<std::size_t>(model_steps), 0.0);
        std::vector<double> epsilon(static_cast<std::size_t>(model_steps), 0.0);

        int max_order = conditional_order();

        // C# uses System.Random here (no ported equivalent); ported MersenneTwister substituted.
        std::optional<numerics::sampling::MersenneTwister> prng;
        std::optional<numerics::distributions::Normal> err_dist;
        if (seed >= 0) {
            prng.emplace(static_cast<std::uint32_t>(seed));
            err_dist.emplace(0.0, parameters.back());
        }

        const std::vector<TimeSeries>* use_covariates = has_covariates() ? &*covariates_ : nullptr;
        std::vector<TimeSeries> extended_covariates;
        if (forecast_steps > 0 && has_covariates()) {
            if (forecast_covariates != nullptr) {
                extended_covariates.reserve(covariates_->size());
                for (std::size_t i = 0; i < covariates_->size(); ++i) {
                    TimeSeries combined = (*covariates_)[i].clone();
                    for (int j = 0; j < (*forecast_covariates)[i].count(); ++j)
                        combined.add((*forecast_covariates)[i][j].clone());
                    extended_covariates.push_back(std::move(combined));
                }
                use_covariates = &extended_covariates;
            } else {
                bool deterministic = seed < 0;
                int resample_seed = seed >= 0 ? seed + 1000 : 12345;
                switch (covariate_extension_) {
                    case CovariateExtensionMethod::None: {
                        int required_length = training_time_steps_ + forecast_steps;
                        for (std::size_t i = 0; i < covariates_->size(); ++i) {
                            if ((*covariates_)[i].count() < required_length)
                                throw std::runtime_error(
                                    "Covariate " + std::to_string(i) + " has " +
                                    std::to_string((*covariates_)[i].count()) +
                                    " observations but " + std::to_string(required_length) +
                                    " are required for " + std::to_string(forecast_steps) +
                                    " forecast steps. Either provide forecastCovariates or set "
                                    "CovariateExtension to BlockBootstrap or KNN.");
                        }
                        break;
                    }
                    case CovariateExtensionMethod::BlockBootstrap: {
                        for (std::size_t i = 0; i < covariates_->size(); ++i) {
                            const TimeSeries& cov = (*covariates_)[i];
                            if (deterministic) {
                                extended_covariates.push_back(
                                    append_constant_tail(cov, cov.mean_value(), forecast_steps));
                            } else {
                                int block_size = std::max(1, std::min(10, cov.count() / 4));
                                extended_covariates.push_back(append_tail(
                                    cov, cov.resample_with_block_bootstrap(
                                             forecast_steps, block_size,
                                             resample_seed + static_cast<int>(i))));
                            }
                        }
                        use_covariates = &extended_covariates;
                        break;
                    }
                    case CovariateExtensionMethod::KNN: {
                        for (std::size_t i = 0; i < covariates_->size(); ++i) {
                            const TimeSeries& cov = (*covariates_)[i];
                            if (deterministic) {
                                extended_covariates.push_back(
                                    append_constant_tail(cov, cov.mean_value(), forecast_steps));
                            } else {
                                int knn = std::max(3, cov.count() / 10);
                                extended_covariates.push_back(append_tail(
                                    cov, cov.resample_with_knn(
                                             forecast_steps, knn,
                                             resample_seed + static_cast<int>(i))));
                            }
                        }
                        use_covariates = &extended_covariates;
                        break;
                    }
                }
            }
        }

        std::optional<CovariatePositionTable> prediction_covariate_positions;
        if (use_covariates && !use_covariates->empty()) {
            prediction_covariate_positions =
                build_prediction_covariate_positions(*use_covariates, model_steps);
        }

        int k = 0;
        double mu = 0;
        std::vector<double> gamma;
        std::vector<double> psi;
        std::vector<std::vector<double>> beta;
        std::vector<double> phi(static_cast<std::size_t>(ar_order_p_));
        std::vector<double> theta(static_cast<std::size_t>(ma_order_q_));

        if (include_intercept_) mu = parameters[static_cast<std::size_t>(k++)];
        extract_trend(parameters, k, gamma);
        if (include_seasonality_)
            psi = {parameters[static_cast<std::size_t>(k++)], parameters[static_cast<std::size_t>(k++)]};
        if (use_covariates && !use_covariates->empty()) {
            beta.assign(use_covariates->size(),
                        std::vector<double>(static_cast<std::size_t>(x_order_b_ + 1), 0.0));
            for (std::size_t i = 0; i < use_covariates->size(); ++i)
                for (int j = 0; j <= x_order_b_; ++j)
                    beta[i][static_cast<std::size_t>(j)] = parameters[static_cast<std::size_t>(k++)];
        }
        for (int i = 0; i < ar_order_p_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];
        for (int i = 0; i < ma_order_q_; ++i)
            theta[static_cast<std::size_t>(i)] = parameters[static_cast<std::size_t>(k++)];

        for (int t = 0; t < model_steps; ++t) {
            int raw_index = t + diff_order_d_;

            mean[static_cast<std::size_t>(t)] = mu;
            intercept_part[static_cast<std::size_t>(raw_index)] = mu;

            double trend = trend_value(gamma, t);
            mean[static_cast<std::size_t>(t)] += trend;
            trend_part[static_cast<std::size_t>(raw_index)] = trend;

            double seasonality = seasonality_value(psi, t);
            mean[static_cast<std::size_t>(t)] += seasonality;
            seasonality_part[static_cast<std::size_t>(raw_index)] = seasonality;

            double covariate = 0;
            if (!beta.empty() && use_covariates && prediction_covariate_positions) {
                for (int i = 0; i < static_cast<int>(use_covariates->size()); ++i) {
                    for (int lag = 0; lag <= x_order_b_ && lag <= t; ++lag) {
                        int position = prediction_covariate_positions->at(i, t, lag);
                        covariate +=
                            beta[static_cast<std::size_t>(i)][static_cast<std::size_t>(lag)] *
                            (*use_covariates)[static_cast<std::size_t>(i)][position].value();
                    }
                }
            }
            mean[static_cast<std::size_t>(t)] += covariate;
            covariate_part[static_cast<std::size_t>(raw_index)] = covariate;

            double ar = 0;
            if (t >= ar_order_p_) {
                for (int p = 1; p <= ar_order_p_; ++p) {
                    if (diff_series_ && t - p < training_model_steps && t - p < diff_series_->count())
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              ((*diff_series_)[t - p].value() - mean[static_cast<std::size_t>(t - p)]);
                    else
                        ar += phi[static_cast<std::size_t>(p - 1)] *
                              (model_y[static_cast<std::size_t>(t - p)] -
                               mean[static_cast<std::size_t>(t - p)]);
                }
            }
            ar_part[static_cast<std::size_t>(raw_index)] = ar;

            double ma = 0;
            for (int q = 1; q <= std::min(t, ma_order_q_); ++q)
                ma += theta[static_cast<std::size_t>(q - 1)] *
                      epsilon[static_cast<std::size_t>(t - q)];
            ma_part[static_cast<std::size_t>(raw_index)] = ma;

            if (t < max_order && diff_series_ && t < diff_series_->count()) {
                model_y[static_cast<std::size_t>(t)] = (*diff_series_)[t].value();
            } else {
                model_y[static_cast<std::size_t>(t)] = mean[static_cast<std::size_t>(t)] + ar + ma;
            }

            if (diff_series_ && t < training_model_steps && t < diff_series_->count())
                epsilon[static_cast<std::size_t>(t)] =
                    (*diff_series_)[t].value() - model_y[static_cast<std::size_t>(t)];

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
            diff_order_d_ > 0
                ? time_series_prediction_integrator::reconstruct_conditional_levels(
                      model_y,
                      transformed_time_series_ ? *transformed_time_series_ : TimeSeries(),
                      training_time_steps_, diff_order_d_)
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

        return {std::move(y),
                std::move(intercept_part),
                std::move(trend_part),
                std::move(seasonality_part),
                std::move(covariate_part),
                std::move(ar_part),
                std::move(ma_part)};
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
        if (!time_series_)
            throw std::runtime_error("TimeSeries must be set before generating random series.");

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

    // Deep copy preserving transform_lambda, training window, covariates (reset_parameters =
    // false), and custom parameters_ (C# Clone).
    ARIMAX clone() const {
        std::vector<ModelParameter> parms;
        parms.reserve(parameters_.size());
        for (const auto& p : parameters_) parms.push_back(p.clone());

        ARIMAX result;
        result.transform_type_ = transform_type_;
        result.include_intercept_ = include_intercept_;
        result.include_seasonality_ = include_seasonality_;
        result.trend_type_ = trend_type_;
        result.ar_order_p_ = ar_order_p_;
        result.diff_order_d_ = diff_order_d_;
        result.ma_order_q_ = ma_order_q_;
        result.x_order_b_ = x_order_b_;
        result.use_default_flat_priors_ = use_default_flat_priors_;
        result.use_jeffreys_rule_for_scale_ = use_jeffreys_rule_for_scale_;
        result.training_time_steps_ = training_time_steps_;
        result.use_default_training_steps_ = use_default_training_steps_;
        result.lambda_ = lambda_;
        result.transform_lambda_is_manual_ = transform_lambda_is_manual_;
        result.covariate_extension_ = covariate_extension_;

        if (time_series_) result.set_time_series(time_series_->clone());
        result.training_time_steps_ = training_time_steps_;
        result.use_default_training_steps_ = use_default_training_steps_;
        result.lambda_ = lambda_;
        result.transform_lambda_is_manual_ = transform_lambda_is_manual_;
        result.use_persisted_transform_lambda_ = true;
        result.set_training_data();
        result.use_persisted_transform_lambda_ = false;
        if (covariates_) {
            std::vector<TimeSeries> cloned_covs;
            cloned_covs.reserve(covariates_->size());
            for (const auto& c : *covariates_) cloned_covs.push_back(c.clone());
            result.set_covariates(cloned_covs, /*reset_parameters=*/false);
        }

        // Assign the cloned parameters last so attaching the series and covariates above does
        // not replace the source's values, bounds, and priors.
        result.parameters_ = std::move(parms);
        return result;
    }

    // --- GenerateRandomValues: ISimulatable entry point + explicit-covariate overload. ---
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        return generate_random_values_impl(sample_size, seed, nullptr);
    }

    std::vector<double> generate_random_values(
        int sample_size, int seed, const std::vector<TimeSeries>& generate_covariates) const {
        return generate_random_values_impl(sample_size, seed, &generate_covariates);
    }

    // --- Validate (C#:1879). Includes the AR/MA sum-abs warnings via the start-index helpers. ---
    ValidationResult validate() const override {
        ValidationResult result;  // is_valid = true

        if (!time_series_) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: Time series data is null.");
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
                use_default_training_steps_, time_series_->count(), diff_order_d_,
                conditional_order(), get_expected_parameter_count()));
        }

        int effective_raw_training_steps = std::min(training_time_steps_, time_series_->count());
        int training_difference_count = std::max(0, effective_raw_training_steps - diff_order_d_);
        int cond_order = conditional_order();
        if (training_difference_count <= cond_order) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The raw training window provides " +
                std::to_string(training_difference_count) +
                " differenced model steps, which must exceed the conditioning order (" +
                std::to_string(cond_order) +
                "): max(q, p + b) with covariates, max(p, q) without.");
        }
        if (ar_order_p_ < 0 || ar_order_p_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: AR order (p) must be between 0 and 10.");
        }
        if (diff_order_d_ < 0 || diff_order_d_ > 2) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Differencing order (d) must be 0, 1, or 2.");
        }
        if (ma_order_q_ < 0 || ma_order_q_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back("Error: MA order (q) must be between 0 and 10.");
        }
        if (x_order_b_ < 0 || x_order_b_ > 10) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Exogenous lag order (b) must be between 0 and 10.");
        }
        if (ar_order_p_ == 0 && ma_order_q_ == 0 && !include_intercept_ &&
            trend_type_ == Trend::None && !include_seasonality_ &&
            (!covariates_ || covariates_->empty())) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Model must have at least one component (AR, MA, intercept, trend, "
                "seasonality, or covariates).");
        }
        if (diff_order_d_ > 0 && trend_type_ != Trend::None) {
            result.validation_messages.push_back(
                "Warning: Using both differencing and trend parameters is typically redundant.");
        }
        if (diff_order_d_ > 0 && include_seasonality_) {
            result.validation_messages.push_back(
                "Warning: Using both differencing and Fourier seasonality can cause parameter "
                "identification issues.");
        }
        if (has_covariates()) {
            if (!covariate_alignment_validation_messages_.empty()) {
                result.is_valid = false;
                result.validation_messages.insert(
                    result.validation_messages.end(),
                    covariate_alignment_validation_messages_.begin(),
                    covariate_alignment_validation_messages_.end());
            }
        }
        for (const auto& p : parameters_) {
            ValidationResult v = p.validate();
            if (!v.is_valid) {
                result.is_valid = false;
                for (const auto& m : v.validation_messages) result.validation_messages.push_back(m);
            }
        }
        if ((transform_type_ == Transform::Logarithmic || transform_type_ == Transform::BoxCox) &&
            time_series_->count() > 0 && time_series_->min_value() <= 0) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Log-based transformations require all time series values to be strictly "
                "positive. Use Yeo-Johnson for series with non-positive values.");
        }

        // AR stationarity warning (sum-abs; conservative). C# formats the sum to 3 decimals; the
        // ASCII-normalized message keeps the "stationarity" token the tests key on.
        if (ar_order_p_ > 0) {
            int ar_start = get_ar_parameter_start_index();
            if (ar_start >= 0 && ar_start + ar_order_p_ <= number_of_parameters()) {
                double sum_abs_ar = 0;
                for (int i = 0; i < ar_order_p_; ++i)
                    sum_abs_ar += std::fabs(parameters_[static_cast<std::size_t>(ar_start + i)].value());
                if (sum_abs_ar >= 1.0)
                    result.validation_messages.push_back(
                        "Warning: AR coefficients may violate stationarity (sum of absolute "
                        "values = " + format3(sum_abs_ar) + " >= 1). Consider checking "
                        "characteristic equation roots.");
            }
        }
        // MA invertibility warning (sum-abs; conservative).
        if (ma_order_q_ > 0) {
            int ma_start = get_ma_parameter_start_index();
            if (ma_start >= 0 && ma_start + ma_order_q_ <= number_of_parameters()) {
                double sum_abs_ma = 0;
                for (int i = 0; i < ma_order_q_; ++i)
                    sum_abs_ma += std::fabs(parameters_[static_cast<std::size_t>(ma_start + i)].value());
                if (sum_abs_ma >= 1.0)
                    result.validation_messages.push_back(
                        "Warning: MA coefficients may violate invertibility (sum of absolute "
                        "values = " + format3(sum_abs_ma) + " >= 1). Consider checking "
                        "characteristic equation roots.");
            }
        }
        if (transform_fit_validation_message_) {
            result.is_valid = false;
            result.validation_messages.push_back(*transform_fit_validation_message_);
        }
        return result;
    }

    // --- GetARParameterStartIndex: the flat index where AR parameters begin. ---
    int get_ar_parameter_start_index() const {
        int idx = 0;
        if (include_intercept_) idx++;
        if (trend_type_ == Trend::Linear) idx += 1;
        else if (trend_type_ == Trend::Quadratic) idx += 2;
        else if (trend_type_ == Trend::Cubic) idx += 3;
        if (include_seasonality_) idx += 2;
        if (has_covariates())
            idx += static_cast<int>(covariates_->size()) * (x_order_b_ + 1);
        return idx;
    }

    // --- GetMAParameterStartIndex. ---
    int get_ma_parameter_start_index() const {
        return get_ar_parameter_start_index() + ar_order_p_;
    }

   private:
    static constexpr const char* kCovariateDateAlignmentHint =
        "Warning: Covariates are paired with the response by date. RMC-BestFit 2.0.0 paired them "
        "by position, so a covariate that worked there can fail this check; give each covariate a "
        "value at every response date in the training window, plus the b preceding dates when the "
        "exogenous lag order b is above 0.";

    // Flat 3D lookup table [covariate_index, model_index, lag] -> ordinate position in covariate.
    struct CovariatePositionTable {
        int n_covariates = 0;
        int n_steps = 0;
        int n_lags = 0;
        std::vector<int> data;

        CovariatePositionTable() = default;
        CovariatePositionTable(int c, int s, int l, int init = -1)
            : n_covariates(c),
              n_steps(s),
              n_lags(l),
              data(static_cast<std::size_t>(c) * static_cast<std::size_t>(s) *
                       static_cast<std::size_t>(l),
                   init) {}

        int& at(int c, int s, int l) {
            return data[(static_cast<std::size_t>(c) * static_cast<std::size_t>(n_steps) +
                         static_cast<std::size_t>(s)) *
                            static_cast<std::size_t>(n_lags) +
                        static_cast<std::size_t>(l)];
        }
        int at(int c, int s, int l) const {
            return data[(static_cast<std::size_t>(c) * static_cast<std::size_t>(n_steps) +
                         static_cast<std::size_t>(s)) *
                            static_cast<std::size_t>(n_lags) +
                        static_cast<std::size_t>(l)];
        }
    };

    // Conditioning order K = max(q, p + b) with covariates, max(p, q) without.
    int conditional_order() const {
        return has_covariates() ? std::max(ma_order_q_, ar_order_p_ + x_order_b_)
                                : std::max(ar_order_p_, ma_order_q_);
    }

    int get_expected_parameter_count() const {
        return get_ma_parameter_start_index() + ma_order_q_ + 1;
    }

    // Shared body of generate_random_values (with optional explicit covariates).
    std::vector<double> generate_random_values_impl(
        int sample_size, int seed, const std::vector<TimeSeries>* generate_covariates) const {
        if (sample_size <= 0) throw std::out_of_range("Sample size must be positive.");

        if (diff_order_d_ > 0 && sample_size <= diff_order_d_)
            return inverse_transform_generated_series(get_generation_anchors(sample_size));

        numerics::sampling::MersenneTwister rng =
            seed >= 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                      : numerics::sampling::MersenneTwister();

        int k = 0;
        double mu = 0;
        std::vector<double> gamma;
        std::vector<double> psi;
        std::vector<std::vector<double>> beta;

        if (include_intercept_) mu = parameters_[static_cast<std::size_t>(k++)].value();
        if (trend_type_ == Trend::Linear) {
            gamma = {parameters_[static_cast<std::size_t>(k++)].value()};
        } else if (trend_type_ == Trend::Quadratic) {
            gamma = {parameters_[static_cast<std::size_t>(k++)].value(),
                     parameters_[static_cast<std::size_t>(k++)].value()};
        } else if (trend_type_ == Trend::Cubic) {
            gamma = {parameters_[static_cast<std::size_t>(k++)].value(),
                     parameters_[static_cast<std::size_t>(k++)].value(),
                     parameters_[static_cast<std::size_t>(k++)].value()};
        }
        if (include_seasonality_)
            psi = {parameters_[static_cast<std::size_t>(k++)].value(),
                   parameters_[static_cast<std::size_t>(k++)].value()};

        const std::vector<TimeSeries>* use_covariates = nullptr;
        std::vector<TimeSeries> extended_covariates;
        if (has_covariates()) {
            beta.assign(covariates_->size(),
                        std::vector<double>(static_cast<std::size_t>(x_order_b_ + 1), 0.0));
            for (std::size_t i = 0; i < covariates_->size(); ++i)
                for (int j = 0; j <= x_order_b_; ++j)
                    beta[i][static_cast<std::size_t>(j)] =
                        parameters_[static_cast<std::size_t>(k++)].value();

            if (generate_covariates != nullptr) {
                use_covariates = generate_covariates;
            } else if (sample_size > (*covariates_)[0].count()) {
                int resample_seed = seed > 0 ? seed + 2000 : 54321;
                switch (covariate_extension_) {
                    case CovariateExtensionMethod::None:
                        throw std::runtime_error(
                            "Covariates have " + std::to_string((*covariates_)[0].count()) +
                            " observations but " + std::to_string(sample_size) +
                            " are required. Either provide generateCovariates or set "
                            "CovariateExtension to BlockBootstrap or KNN.");
                    case CovariateExtensionMethod::BlockBootstrap:
                        for (std::size_t i = 0; i < covariates_->size(); ++i) {
                            const TimeSeries& cov = (*covariates_)[i];
                            int block_size = std::max(1, std::min(10, cov.count() / 4));
                            int tail_size = sample_size - cov.count();
                            extended_covariates.push_back(append_tail(
                                cov, cov.resample_with_block_bootstrap(
                                         tail_size, block_size,
                                         resample_seed + static_cast<int>(i))));
                        }
                        use_covariates = &extended_covariates;
                        break;
                    case CovariateExtensionMethod::KNN:
                        for (std::size_t i = 0; i < covariates_->size(); ++i) {
                            const TimeSeries& cov = (*covariates_)[i];
                            int knn = std::max(3, cov.count() / 10);
                            int tail_size = sample_size - cov.count();
                            extended_covariates.push_back(append_tail(
                                cov, cov.resample_with_knn(tail_size, knn,
                                                           resample_seed + static_cast<int>(i))));
                        }
                        use_covariates = &extended_covariates;
                        break;
                }
            } else {
                use_covariates = &*covariates_;
            }

            if (use_covariates == nullptr)
                throw std::runtime_error("Unsupported covariate extension method.");
            if (use_covariates->size() != covariates_->size()) {
                throw std::runtime_error("Generation requires " +
                                         std::to_string(covariates_->size()) +
                                         " covariate series but " +
                                         std::to_string(use_covariates->size()) +
                                         " were supplied.");
            }
        }

        std::vector<double> phi(static_cast<std::size_t>(ar_order_p_));
        for (int i = 0; i < ar_order_p_; ++i)
            phi[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(k++)].value();
        std::vector<double> theta(static_cast<std::size_t>(ma_order_q_));
        for (int i = 0; i < ma_order_q_; ++i)
            theta[static_cast<std::size_t>(i)] = parameters_[static_cast<std::size_t>(k++)].value();

        double sigma = parameters_[static_cast<std::size_t>(k)].value();
        numerics::distributions::Normal normal(0.0, sigma);

        int model_sample_size = std::max(0, sample_size - diff_order_d_);
        std::optional<CovariatePositionTable> generation_covariate_positions;
        if (!beta.empty() && use_covariates != nullptr) {
            generation_covariate_positions =
                build_generation_covariate_positions(*use_covariates, model_sample_size);
        }

        // All recursion arrays remain on the transformed/differenced model scale.
        std::vector<double> series(static_cast<std::size_t>(model_sample_size), 0.0);
        std::vector<double> mean(static_cast<std::size_t>(model_sample_size), 0.0);
        std::vector<double> epsilon(static_cast<std::size_t>(model_sample_size), 0.0);

        std::vector<double> noise(static_cast<std::size_t>(model_sample_size));
        for (int t = 0; t < model_sample_size; ++t)
            noise[static_cast<std::size_t>(t)] = normal.inverse_cdf(rng.next_double());

        for (int t = 0; t < model_sample_size; ++t) {
            mean[static_cast<std::size_t>(t)] = mu;
            mean[static_cast<std::size_t>(t)] += trend_value(gamma, t);
            mean[static_cast<std::size_t>(t)] += seasonality_value(psi, t);
            if (!beta.empty() && use_covariates != nullptr && generation_covariate_positions) {
                for (int i = 0; i < static_cast<int>(use_covariates->size()); ++i) {
                    for (int lag = 0; lag <= x_order_b_ && lag <= t; ++lag) {
                        int position = generation_covariate_positions->at(i, t, lag);
                        mean[static_cast<std::size_t>(t)] +=
                            beta[static_cast<std::size_t>(i)][static_cast<std::size_t>(lag)] *
                            (*use_covariates)[static_cast<std::size_t>(i)][position].value();
                    }
                }
            }
        }

        for (int t = 0; t < model_sample_size; ++t) {
            double ar = 0;
            if (t >= ar_order_p_) {
                for (int p = 1; p <= ar_order_p_; ++p)
                    ar += phi[static_cast<std::size_t>(p - 1)] *
                          (series[static_cast<std::size_t>(t - p)] -
                           mean[static_cast<std::size_t>(t - p)]);
            }
            double ma = 0;
            for (int q = 1; q <= std::min(t, ma_order_q_); ++q)
                ma += theta[static_cast<std::size_t>(q - 1)] *
                      epsilon[static_cast<std::size_t>(t - q)];

            double deterministic = mean[static_cast<std::size_t>(t)] + ar + ma;
            series[static_cast<std::size_t>(t)] = deterministic + noise[static_cast<std::size_t>(t)];
            epsilon[static_cast<std::size_t>(t)] =
                series[static_cast<std::size_t>(t)] - deterministic;
        }

        std::vector<double> transformed_levels =
            diff_order_d_ > 0 ? integrate_generated_differences(series) : std::move(series);
        return inverse_transform_generated_series(std::move(transformed_levels));
    }

    // Builds exact-date level-covariate map for every prediction model step.
    CovariatePositionTable build_prediction_covariate_positions(
        const std::vector<TimeSeries>& covariates, int model_steps) const {
        CovariatePositionTable result(static_cast<int>(covariates.size()), model_steps,
                                      x_order_b_ + 1, -1);
        for (int covariate_index = 0; covariate_index < static_cast<int>(covariates.size());
             ++covariate_index) {
            const TimeSeries& covariate = covariates[static_cast<std::size_t>(covariate_index)];
            std::map<numerics::data::DateTime, std::vector<int>> positions_by_date;
            for (int position = 0; position < covariate.count(); ++position)
                positions_by_date[covariate[position].index()].push_back(position);

            for (int model_index = 0; model_index < model_steps; ++model_index) {
                for (int lag = 0; lag <= x_order_b_ && lag <= model_index; ++lag) {
                    int raw_index = diff_order_d_ + model_index - lag;
                    numerics::data::DateTime required_date = get_prediction_response_date(raw_index);
                    auto it = positions_by_date.find(required_date);
                    if (it == positions_by_date.end()) {
                        throw std::runtime_error("Covariate " +
                                                 std::to_string(covariate_index + 1) +
                                                 " is missing required timestamp " +
                                                 required_date.to_iso_string() +
                                                 " for raw response index " +
                                                 std::to_string(raw_index) + ".");
                    }
                    if (it->second.size() != 1) {
                        throw std::runtime_error("Covariate " +
                                                 std::to_string(covariate_index + 1) +
                                                 " contains duplicate required timestamp " +
                                                 required_date.to_iso_string() +
                                                 " for raw response index " +
                                                 std::to_string(raw_index) + ".");
                    }
                    result.at(covariate_index, model_index, lag) = it->second[0];
                }
            }
        }
        return result;
    }

    numerics::data::DateTime get_prediction_response_date(int raw_index) const {
        if (!time_series_ || time_series_->count() == 0) {
            throw std::runtime_error(
                "TimeSeries must contain at least one timestamp before prediction.");
        }
        if (raw_index < time_series_->count()) return (*time_series_)[raw_index].index();

        numerics::data::DateTime date = (*time_series_)[time_series_->count() - 1].index();
        for (int index = time_series_->count(); index <= raw_index; ++index)
            date = TimeSeries::add_time_interval(date, time_series_->time_interval());
        return date;
    }

    // Builds exact-date level-covariate map for every generated model step.
    CovariatePositionTable build_generation_covariate_positions(
        const std::vector<TimeSeries>& covariates, int model_steps) const {
        CovariatePositionTable result(static_cast<int>(covariates.size()), model_steps,
                                      x_order_b_ + 1, -1);
        for (int covariate_index = 0; covariate_index < static_cast<int>(covariates.size());
             ++covariate_index) {
            const TimeSeries& covariate = covariates[static_cast<std::size_t>(covariate_index)];
            std::map<numerics::data::DateTime, std::vector<int>> positions_by_date;
            for (int position = 0; position < covariate.count(); ++position)
                positions_by_date[covariate[position].index()].push_back(position);

            for (int model_index = 0; model_index < model_steps; ++model_index) {
                for (int lag = 0; lag <= x_order_b_ && lag <= model_index; ++lag) {
                    int raw_index = diff_order_d_ + model_index - lag;
                    numerics::data::DateTime required_date =
                        get_generation_response_date(covariates, raw_index);
                    auto it = positions_by_date.find(required_date);
                    if (it == positions_by_date.end()) {
                        throw std::runtime_error("Covariate " +
                                                 std::to_string(covariate_index + 1) +
                                                 " is missing required timestamp " +
                                                 required_date.to_iso_string() +
                                                 " for raw response index " +
                                                 std::to_string(raw_index) + ".");
                    }
                    if (it->second.size() != 1) {
                        throw std::runtime_error("Covariate " +
                                                 std::to_string(covariate_index + 1) +
                                                 " contains duplicate required timestamp " +
                                                 required_date.to_iso_string() +
                                                 " for raw response index " +
                                                 std::to_string(raw_index) + ".");
                    }
                    result.at(covariate_index, model_index, lag) = it->second[0];
                }
            }
        }
        return result;
    }

    numerics::data::DateTime get_generation_response_date(
        const std::vector<TimeSeries>& covariates, int raw_index) const {
        if (time_series_ && time_series_->count() > 0) {
            if (raw_index < time_series_->count()) return (*time_series_)[raw_index].index();

            numerics::data::DateTime date = (*time_series_)[time_series_->count() - 1].index();
            for (int index = time_series_->count(); index <= raw_index; ++index)
                date = TimeSeries::add_time_interval(date, time_series_->time_interval());
            return date;
        }

        if (covariates.empty() || covariates[0].count() <= raw_index) {
            throw std::runtime_error(
                "No response or covariate timestamp is available for raw response index " +
                std::to_string(raw_index) + ".");
        }
        return covariates[0][raw_index].index();
    }

    // Gets observed transformed generation anchors when data are attached and zero anchors
    // otherwise.
    std::vector<double> get_generation_anchors(int anchor_count) const {
        std::vector<double> anchors(static_cast<std::size_t>(anchor_count), 0.0);
        if (!time_series_ || time_series_->count() == 0) return anchors;
        if (!transformed_time_series_ || transformed_time_series_->count() < anchor_count) {
            throw std::runtime_error("At least " + std::to_string(anchor_count) +
                                     " transformed observations are required as generation "
                                     "anchors.");
        }
        for (int i = 0; i < anchor_count; ++i)
            anchors[static_cast<std::size_t>(i)] = (*transformed_time_series_)[i].value();
        return anchors;
    }

    // Reconstructs transformed levels from generated highest-order differences.
    std::vector<double> integrate_generated_differences(
        const std::vector<double>& differences) const {
        std::vector<double> working_anchors = get_generation_anchors(diff_order_d_);
        std::vector<double> initial_values(static_cast<std::size_t>(diff_order_d_), 0.0);
        initial_values[0] = working_anchors[0];
        int working_count = diff_order_d_;
        for (int level = 1; level < diff_order_d_; ++level) {
            for (int i = 0; i < working_count - 1; ++i)
                working_anchors[static_cast<std::size_t>(i)] =
                    working_anchors[static_cast<std::size_t>(i + 1)] -
                    working_anchors[static_cast<std::size_t>(i)];
            --working_count;
            initial_values[static_cast<std::size_t>(level)] = working_anchors[0];
        }

        std::vector<double> current = differences;
        for (int level = diff_order_d_ - 1; level >= 0; --level) {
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
    // Helper: adds a trend ModelParameter with symmetric [-delta, delta] bounds.
    void add_trend_param(const std::string& name, double value, double delta) {
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/name, /*value=*/value, /*lower_bound=*/-delta,
            /*upper_bound=*/delta,
            std::make_unique<numerics::distributions::Uniform>(-delta, delta));
    }

    // Helper: adds a covariate ModelParameter with [-10, 10] bounds (ARIMAX.cs:997).
    void add_covariate_param(const std::string& name) {
        parameters_.emplace_back(
            /*owner_name=*/"", /*name=*/name, /*value=*/0.0, /*lower_bound=*/-10.0,
            /*upper_bound=*/10.0, std::make_unique<numerics::distributions::Uniform>(-10.0, 10.0));
    }

    // Extracts the trend coefficient vector, advancing k (mirrors the C# per-Trend blocks).
    void extract_trend(const std::vector<double>& parameters, int& k, std::vector<double>& gamma) const {
        if (trend_type_ == Trend::Linear) {
            gamma = {parameters[static_cast<std::size_t>(k++)]};
        } else if (trend_type_ == Trend::Quadratic) {
            gamma = {parameters[static_cast<std::size_t>(k++)], parameters[static_cast<std::size_t>(k++)]};
        } else if (trend_type_ == Trend::Cubic) {
            gamma = {parameters[static_cast<std::size_t>(k++)], parameters[static_cast<std::size_t>(k++)],
                     parameters[static_cast<std::size_t>(k++)]};
        }
    }

    // Extracts the beta[covariate][lag] matrix, advancing k (mirrors the C# double loop).
    void extract_beta(const std::vector<double>& parameters, int& k,
                      std::vector<std::vector<double>>& beta) const {
        if (covariates_ && !covariates_->empty()) {
            beta.assign(covariates_->size(),
                        std::vector<double>(static_cast<std::size_t>(x_order_b_ + 1), 0.0));
            for (std::size_t i = 0; i < covariates_->size(); ++i)
                for (int j = 0; j <= x_order_b_; ++j)
                    beta[i][static_cast<std::size_t>(j)] = parameters[static_cast<std::size_t>(k++)];
        }
    }

    // Inline polynomial trend value at t (ARIMAX.cs:1321).
    double trend_value(const std::vector<double>& gamma, int t) const {
        if (gamma.empty()) return 0.0;
        double td = t;
        if (trend_type_ == Trend::Linear) return gamma[0] * td;
        if (trend_type_ == Trend::Quadratic) return gamma[0] * td + gamma[1] * td * td;
        if (trend_type_ == Trend::Cubic)
            return gamma[0] * td + gamma[1] * td * td + gamma[2] * td * td * td;
        return 0.0;
    }

    // Inline Fourier seasonality value at t (ARIMAX.cs:1332). Uses kPi -- NEVER M_PI.
    double seasonality_value(const std::vector<double>& psi, int t) const {
        if (psi.empty()) return 0.0;
        double angle = 2.0 * numerics::kPi * t / seasonal_period_;
        return psi[0] * std::sin(angle) + psi[1] * std::cos(angle);
    }

    // --- InferSeasonalPeriod (C#:725): seasonal cycle length from the time interval. ---
    int infer_seasonal_period() const {
        if (!time_series_) return 12;
        switch (time_series_->time_interval()) {
            case numerics::data::TimeInterval::OneMinute: return 1440;
            case numerics::data::TimeInterval::FiveMinute: return 288;
            case numerics::data::TimeInterval::FifteenMinute: return 96;
            case numerics::data::TimeInterval::ThirtyMinute: return 48;
            case numerics::data::TimeInterval::OneHour: return 24;
            case numerics::data::TimeInterval::SixHour: return 4;
            case numerics::data::TimeInterval::TwelveHour: return 2;
            case numerics::data::TimeInterval::OneDay: return 365;
            case numerics::data::TimeInterval::SevenDay: return 52;
            case numerics::data::TimeInterval::OneMonth: return 12;
            case numerics::data::TimeInterval::OneQuarter: return 4;
            // v2.0.0 (ARIMAX.cs:880): annual records infer a DECADAL cycle. Was 1, which
            // collapsed the Fourier pair (sin(2*pi*t) == 0, cos(2*pi*t) == 1 at integer t).
            case numerics::data::TimeInterval::OneYear: return 10;
            default: return 12;
        }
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
            time_series_->count(), diff_order_d_, conditional_order(),
            get_expected_parameter_count()));
    }

    bool refresh_default_training_window() {
        if (!use_default_training_steps_ || !time_series_ || time_series_->count() == 0)
            return false;
        int steps = default_training_window::steps(
            time_series_->count(), diff_order_d_, conditional_order(),
            get_expected_parameter_count());
        if (steps == training_time_steps_) return false;
        training_time_steps_ = steps;
        return true;
    }

    // --- SetTrainingData: atomic transform state, training-prefix lambda fit, date-preserving
    //     differencing, training prefix slice, Jacobian window, and exact-date covariate map. ---
    void set_training_data() {
        transform_fit_validation_message_.reset();
        log_jacobian_ = 0;
        log_jacobian_terms_.reset();
        training_covariate_positions_.reset();
        covariate_alignment_validation_messages_.clear();
        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
        }
        if (!time_series_) {
            transformed_time_series_.reset();
            diff_series_.reset();
            training_time_series_.reset();
            return;
        }

        TimeSeries transformed(time_series_->time_interval());
        TimeSeries empty_diff(time_series_->time_interval());
        TimeSeries empty_training(time_series_->time_interval());
        int effective_raw_training_steps = std::min(training_time_steps_, time_series_->count());

        if (transform_type_ == Transform::None || transform_type_ == Transform::Logarithmic) {
            lambda_ = 0;
            transform_lambda_is_manual_ = false;
            use_persisted_transform_lambda_ = false;
        } else if (effective_raw_training_steps <= 0) {
            lambda_ = 0;
            transformed_time_series_ = std::move(transformed);
            diff_series_ = std::move(empty_diff);
            training_time_series_ = std::move(empty_training);
            return;
        } else if (!transform_lambda_is_manual_ && !use_persisted_transform_lambda_) {
            std::vector<double> fitting_values =
                subset(time_series_->values_to_array(), 0, effective_raw_training_steps - 1);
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
                diff_series_ = std::move(empty_diff);
                training_time_series_ = std::move(empty_training);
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
        transformed_time_series_ = std::move(transformed);

        diff_series_ =
            difference_with_later_timestamps(*transformed_time_series_, diff_order_d_);

        int effective_training_steps =
            std::min(std::max(0, effective_raw_training_steps - diff_order_d_),
                     diff_series_->count());
        TimeSeries tts(diff_series_->time_interval());
        for (int i = 0; i < effective_training_steps; ++i) tts.add((*diff_series_)[i].clone());
        training_time_series_ = std::move(tts);

        refresh_log_jacobian_window();
        rebuild_training_covariate_alignment();
    }

    // Recomputes the transform log-Jacobian over raw indices [d + K .. effectiveRawTrainingSteps - 1].
    void refresh_log_jacobian_window() {
        log_jacobian_ = 0;
        log_jacobian_terms_.reset();
        if (!time_series_ || transform_type_ == Transform::None ||
            transform_fit_validation_message_.has_value())
            return;

        int effective_raw_training_steps = std::min(training_time_steps_, time_series_->count());
        int start_raw_idx = diff_order_d_ + conditional_order();
        int end_raw_idx = effective_raw_training_steps - 1;
        if (end_raw_idx < start_raw_idx) return;

        std::vector<double> raw_subset =
            subset(time_series_->values_to_array(), start_raw_idx, end_raw_idx);
        log_jacobian_ = transform_type_ == Transform::YeoJohnson
                            ? numerics::data::YeoJohnson::log_jacobian(raw_subset, lambda_)
                            : numerics::data::BoxCox::log_jacobian(raw_subset, lambda_);
        log_jacobian_terms_ = compute_log_jacobian_terms(raw_subset);
    }

    // Differences a series while assigning each result the timestamp of its later raw value.
    static TimeSeries difference_with_later_timestamps(const TimeSeries& series, int order) {
        if (order < 0) throw std::out_of_range("Differencing order cannot be negative.");

        TimeSeries result = series.clone();
        for (int difference = 0; difference < order; ++difference) {
            TimeSeries next(result.time_interval());
            for (int i = 1; i < result.count(); ++i) {
                TimeSeries::Ordinate ordinate = result[i].clone();
                ordinate.set_value(result[i].value() - result[i - 1].value());
                next.add(ordinate);
            }
            result = std::move(next);
        }
        return result;
    }

    // Rebuilds the exact-date map from transformed/differenced training model steps to level
    // covariates and populates covariate_alignment_validation_messages_.
    void rebuild_training_covariate_alignment() {
        training_covariate_positions_.reset();
        covariate_alignment_validation_messages_.clear();

        if (!time_series_ || !training_time_series_ || training_time_series_->count() == 0 ||
            !has_covariates() || x_order_b_ < 0)
            return;

        int training_count = training_time_series_->count();
        CovariatePositionTable positions(static_cast<int>(covariates_->size()), training_count,
                                         x_order_b_ + 1, -1);
        bool any_missing_timestamp = false;

        for (int covariate_index = 0; covariate_index < static_cast<int>(covariates_->size());
             ++covariate_index) {
            const TimeSeries& covariate = (*covariates_)[static_cast<std::size_t>(covariate_index)];
            std::map<numerics::data::DateTime, std::vector<int>> positions_by_date;
            for (int position = 0; position < covariate.count(); ++position)
                positions_by_date[covariate[position].index()].push_back(position);

            std::set<numerics::data::DateTime> reported_missing;
            std::set<numerics::data::DateTime> reported_duplicate;
            for (int model_index = 0; model_index < training_count; ++model_index) {
                for (int lag = 0; lag <= x_order_b_; ++lag) {
                    positions.at(covariate_index, model_index, lag) = -1;
                    if (lag > model_index) continue;

                    numerics::data::DateTime required_date =
                        (*training_time_series_)[model_index - lag].index();
                    int raw_index = diff_order_d_ + model_index - lag;
                    auto it = positions_by_date.find(required_date);
                    if (it == positions_by_date.end()) {
                        any_missing_timestamp = true;
                        if (reported_missing.insert(required_date).second) {
                            covariate_alignment_validation_messages_.push_back(
                                "Error: Covariate " + std::to_string(covariate_index + 1) +
                                " is missing required timestamp " + required_date.to_iso_string() +
                                " for raw response index " + std::to_string(raw_index) + ".");
                        }
                        continue;
                    }

                    if (it->second.size() != 1) {
                        if (reported_duplicate.insert(required_date).second) {
                            covariate_alignment_validation_messages_.push_back(
                                "Error: Covariate " + std::to_string(covariate_index + 1) +
                                " contains duplicate required timestamp " +
                                required_date.to_iso_string() + " for raw response index " +
                                std::to_string(raw_index) + ".");
                        }
                        continue;
                    }

                    positions.at(covariate_index, model_index, lag) = it->second[0];
                }
            }
        }

        if (any_missing_timestamp)
            covariate_alignment_validation_messages_.push_back(kCovariateDateAlignmentHint);

        training_covariate_positions_ = std::move(positions);
    }

    // Numerics ExtensionMethods.Subset(start, end): inclusive slice, clamped to bounds.
    static std::vector<double> subset(const std::vector<double>& v, int start, int end) {
        std::vector<double> out;
        if (start < 0) start = 0;
        if (end >= static_cast<int>(v.size())) end = static_cast<int>(v.size()) - 1;
        for (int i = start; i <= end; ++i) out.push_back(v[static_cast<std::size_t>(i)]);
        return out;
    }

    // Formats a double to 3 decimals (mirrors the C# "{value:F3}" in the Validate warnings).
    static std::string format3(double v) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.3f", v);
        return buf;
    }

    std::optional<TimeSeries> time_series_;
    std::optional<TimeSeries> transformed_time_series_;
    std::optional<TimeSeries> diff_series_;
    std::optional<TimeSeries> training_time_series_;
    std::optional<std::vector<TimeSeries>> covariates_;

    Transform transform_type_ = Transform::None;
    double lambda_ = 0;
    bool transform_lambda_is_manual_ = false;
    bool use_persisted_transform_lambda_ = false;
    double log_jacobian_ = 0;
    std::optional<std::vector<double>> log_jacobian_terms_;
    std::optional<std::string> transform_fit_validation_message_;
    bool include_intercept_ = true;
    bool include_seasonality_ = false;
    int seasonal_period_ = 12;
    Trend trend_type_ = Trend::None;
    int ar_order_p_ = 1;
    int diff_order_d_ = 0;
    int ma_order_q_ = 0;
    int x_order_b_ = 0;
    bool use_jeffreys_rule_for_scale_ = true;
    int training_time_steps_ = 0;
    bool use_default_training_steps_ = true;
    CovariateExtensionMethod covariate_extension_ = CovariateExtensionMethod::BlockBootstrap;
    std::optional<CovariatePositionTable> training_covariate_positions_;
    std::vector<std::string> covariate_alignment_validation_messages_;
};

}  // namespace corehydro::models
