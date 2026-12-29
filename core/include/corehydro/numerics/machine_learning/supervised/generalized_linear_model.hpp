// ported from: Numerics/Machine Learning/Supervised/GeneralizedLinearModel.cs @ f97fb00
//
// Generalized linear regression: a linear predictor `eta = X * beta` mapped to the response scale
// by a link function, fitted by iteratively reweighted least squares (Fisher scoring) refined by
// a local optimizer, keeping whichever achieves the higher log-likelihood.
//
// SEVERED: `Summary()`. It builds roughly 35 lines of formatted `StringBuilder` text using
// .NET-specific numeric formats (`N5`, `E2`, `N4`), significance stars, and the `Y.Header` model
// name. It is presentation only, with no numeric surface, and joins the Bulletin17C GMM report
// text as a documented severance (see upstream/CLAUDE.md). `parameter_names()` is NOT severed --
// it is a real public member the summary merely reads, and it ships (accepting optional
// predictor_names because this port's Matrix has no Header property, otherwise defaulting to the
// C# UTF-8 Greek beta-subscript names).
//
// Transcription notes (v2.3.0 @ f97fb00):
//
// 1. The optimizer objective returns `double.MaxValue` -- NOT infinity -- for a non-finite
//    log-likelihood, and returns the NEGATED log-likelihood because the optimizers minimize.
// 2. IRLS Fisher scoring (`try_fisher_scoring`, up to 100 iterations, deviance tol 1e-12) centers
//    the optimizer's initial point and wide bounds (`width = max(1, 10|b|) + 100*se`). In
//    `train()`, `_fisher_scoring_estimate` is kept if its `log_likelihood_kernel >=` the
//    optimizer's. When Fisher scoring fails to converge (e.g. complete separation), the optimizer
//    falls back to the family-specific initial values and bounds.
// 3. The analytical gradient callback passed to gradient-based optimizers is transcribed verbatim
//    from C# (`(y - mu) * dMu/dEta`, omitting `/ V(mu)` -- a documented open upstream issue) so
//    oracle parity holds.
// 4. For the Normal (`Identity`) family, `compute_diagnostics()` evaluates the log-likelihood (and
//    AIC/AICc/BIC) at the MLE variance `sigma = sqrt(sse / n)`, while `standard_error()` keeps
//    the divisor `n - p`.
// 5. `covariance()` is true inverse Fisher information `(X'WX)^-1 * dispersion` (with dispersion
//    `standard_error^2` for Normal and `1.0` otherwise) when `use_robust_se()` is false, or the
//    HC0 score sandwich `bread * sum(x x' u^2) * bread` with `u = (y - mu) * (dMu/dEta) / V(mu)`
//    when true. `parameter_standard_errors()` is always `sqrt(diag(covariance))`.
// 6. `predict_intervals(x, alpha)` forms link-scale intervals `eta +/- z * se(eta)` and maps them
//    through `inverse_link`, ordered `[min, mean, max]`.
// 7. The Poisson branch of `compute_diagnostics()` calls `log_factorial((int)round(y))`, silently
//    rounding non-integer responses and throwing for negative ones.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/functions/i_link_function.hpp"
#include "corehydro/numerics/functions/link_function_factory.hpp"
#include "corehydro/numerics/functions/link_function_type.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/lu_decomposition.hpp"  // Matrix::inverse()
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/optimization/adam.hpp"
#include "corehydro/numerics/math/optimization/bfgs.hpp"
#include "corehydro/numerics/math/optimization/gradient_descent.hpp"
#include "corehydro/numerics/math/optimization/powell.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/math/optimization/support/nelder_mead_solver.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

class GeneralizedLinearModel {
   public:
    // Constructs a generalized linear model with a link chosen by type.
    GeneralizedLinearModel(const math::linalg::Matrix& x, const math::linalg::Vector& y,
                           bool has_intercept = true,
                           functions::LinkFunctionType link_type =
                               functions::LinkFunctionType::Identity,
                           const std::vector<std::string>& predictor_names = {})
        : GeneralizedLinearModel(x, y, functions::LinkFunctionFactory::create(link_type),
                                 has_intercept, link_type, predictor_names) {}

    // Constructs a generalized linear model with a custom link function.
    GeneralizedLinearModel(const math::linalg::Matrix& x, const math::linalg::Vector& y,
                           std::unique_ptr<functions::ILinkFunction> link_function,
                           bool has_intercept = true,
                           functions::LinkFunctionType link_type =
                               functions::LinkFunctionType::Identity,
                           const std::vector<std::string>& predictor_names = {})
        : y_(y),
          x_(has_intercept ? add_intercept_column(x) : x),
          has_intercept_(has_intercept),
          link_type_(link_type),
          link_function_(std::move(link_function)) {
        if (y.length() != x.number_of_rows())
            throw std::invalid_argument("X and Y must have the same number of rows.");
        if (y.length() <= 2)
            throw std::runtime_error("There must be at least three data points.");
        if (x.number_of_columns() > y.length())
            throw std::runtime_error(
                "A regression of the requested order requires at least " +
                std::to_string(x.number_of_columns()) + " data points. Only " +
                std::to_string(y.length()) + " data points have been provided.");

        degrees_of_freedom_ = x_.number_of_rows() - x_.number_of_columns();
        rows_.resize(static_cast<std::size_t>(x_.number_of_rows()));
        for (int i = 0; i < x_.number_of_rows(); i++)
            rows_[static_cast<std::size_t>(i)] = x_.row(i);

        // Set parameter names from unaugmented `x` (optional `predictor_names` stands in for
        // C# `x.Header`, since this port's Matrix carries no header), prepending "Intercept"
        // when `has_intercept` is true.
        parameter_names_.clear();
        if (has_intercept) parameter_names_.push_back("Intercept");
        if (static_cast<int>(predictor_names.size()) == x.number_of_columns()) {
            parameter_names_.insert(parameter_names_.end(), predictor_names.begin(),
                                    predictor_names.end());
        } else {
            for (int i = 1; i <= x.number_of_columns(); i++)
                parameter_names_.push_back("\xce\xb2" + std::to_string(i));  // UTF-8 beta + i
        }

        set_optimizer();
    }

    // Determines if the linear model has an intercept.
    bool has_intercept() const { return has_intercept_; }

    // The vector of response values.
    const math::linalg::Vector& y() const { return y_; }

    // The matrix of predictor values (with the intercept column, if any).
    const math::linalg::Matrix& x() const { return x_; }

    // The estimated parameter values.
    const std::vector<double>& parameters() const { return parameters_; }

    // The estimated parameter names.
    const std::vector<std::string>& parameter_names() const { return parameter_names_; }

    // The estimated parameter standard errors.
    const std::vector<double>& parameter_standard_errors() const {
        return parameter_standard_errors_;
    }

    // The estimated parameter z-scores.
    const std::vector<double>& parameter_z_scores() const { return parameter_z_scores_; }

    // The estimated parameter p-values.
    const std::vector<double>& parameter_p_values() const { return parameter_p_values_; }

    // The estimated parameter covariance matrix.
    const math::linalg::Matrix& covariance() const { return covariance_; }

    // The residuals of the fitted model.
    const std::vector<double>& residuals() const { return residuals_; }

    // The model standard error.
    double standard_error() const { return standard_error_; }

    // The data sample size.
    int sample_size() const { return y_.length(); }

    // The model degrees of freedom.
    int degrees_of_freedom() const { return degrees_of_freedom_; }

    // The Akaike information criterion.
    double aic() const { return aic_; }

    // The Akaike information criterion corrected for small sample sizes.
    double aicc() const { return aicc_; }

    // The Bayesian information criterion.
    double bic() const { return bic_; }

    // Determines whether to estimate robust (sandwich) standard errors.
    bool use_robust_se() const { return use_robust_se_; }
    void set_use_robust_se(bool value) { use_robust_se_ = value; }

    // The optimizer used to train the model. Default = Nelder-Mead.
    math::optimization::Optimizer& optimizer() { return *optimizer_; }
    const math::optimization::Optimizer& optimizer() const { return *optimizer_; }

    // The link function type.
    functions::LinkFunctionType link_type() const { return link_type_; }

    // The link function instance used by this model.
    const functions::ILinkFunction& link_function() const { return *link_function_; }

    // Sets up the local optimizer. Called by the constructor with the default method.
    void set_optimizer(math::optimization::LocalMethod method =
                           math::optimization::LocalMethod::NelderMead) {
        int n = x_.number_of_rows();
        int p = x_.number_of_columns();

        // Transcription note 1: the objective is the NEGATED log-likelihood, and a non-finite
        // value becomes double.MaxValue rather than infinity.
        auto log_likelihood = [this](std::vector<double>& beta) {
            double log_lh = log_likelihood_kernel(beta);
            if (!is_finite(log_lh)) return std::numeric_limits<double>::max();
            return -log_lh;
        };
        // Transcription note 3: keep the upstream analytical gradient verbatim
        // (`(y - mu) * dMu/dEta`, omitting `/ V(mu)`) for oracle parity.
        auto gradient = [this](const std::vector<double>& beta) {
            int rows = x_.number_of_rows();
            int cols = x_.number_of_columns();
            std::vector<double> g(static_cast<std::size_t>(cols), 0.0);
            for (int i = 0; i < rows; i++) {
                const std::vector<double>& xi = rows_[static_cast<std::size_t>(i)];
                double eta = dot(xi, beta);
                double mu = link_function_->inverse_link(eta);
                double d_mu_d_eta = inverse_link_derivative(eta);
                double grad_term = (y_[i] - mu) * d_mu_d_eta;
                for (int j = 0; j < cols; j++)
                    g[static_cast<std::size_t>(j)] -= xi[static_cast<std::size_t>(j)] * grad_term;
            }
            return g;
        };

        // Set the parameter constraints.
        std::vector<double> initial(static_cast<std::size_t>(p), 0.0);
        std::vector<double> lower(static_cast<std::size_t>(p), 0.0);
        std::vector<double> upper(static_cast<std::size_t>(p), 0.0);

        fisher_scoring_estimate_.reset();
        std::vector<double> start;
        std::vector<double> start_se;
        if (try_fisher_scoring(start, start_se)) {
            // Center the search on the maximum likelihood estimate with bounds far wider than its
            // sampling uncertainty, so the bounds never bind at the optimum.
            fisher_scoring_estimate_ = start;
            for (int i = 0; i < p; i++) {
                std::size_t ui = static_cast<std::size_t>(i);
                double width = std::max(1.0, 10.0 * std::fabs(start[ui])) + 100.0 * start_se[ui];
                initial[ui] = start[ui];
                lower[ui] = start[ui] - width;
                upper[ui] = start[ui] + width;
            }
        } else if (link_type_ == functions::LinkFunctionType::Identity) {
            double min = data::minimum(y_.to_array());
            double max = data::maximum(y_.to_array());
            double range = std::max(max - min, 1e-6);
            double slope = range / std::max(n, 1);
            for (int i = 0; i < p; i++) {
                initial[static_cast<std::size_t>(i)] = 0.0;
                lower[static_cast<std::size_t>(i)] = -slope * 100;
                upper[static_cast<std::size_t>(i)] = slope * 100;
            }
            if (has_intercept_) {
                initial[0] = (min + max) / 2.0;
                lower[0] = std::min(initial[0] / 100, initial[0] * 100);
                upper[0] = std::max(initial[0] / 100, initial[0] * 100);
            }
        } else if (link_type_ == functions::LinkFunctionType::Log) {
            std::vector<double> log_y = y_.to_array();
            for (double& v : log_y) v = std::log(std::max(v, 1e-6));
            double min = data::minimum(log_y);
            double max = data::maximum(log_y);
            double range = std::max(max - min, 1e-6);
            double slope = range / std::max(n, 1);
            for (int i = 0; i < p; i++) {
                initial[static_cast<std::size_t>(i)] = 0.0;
                lower[static_cast<std::size_t>(i)] = -slope * 100;
                upper[static_cast<std::size_t>(i)] = slope * 100;
            }
            if (has_intercept_) {
                initial[0] = (min + max) / 2.0;
                lower[0] = std::min(initial[0] / 100, initial[0] * 100);
                upper[0] = std::max(initial[0] / 100, initial[0] * 100);
            }
        } else if (link_type_ == functions::LinkFunctionType::Logit) {
            std::fill(lower.begin(), lower.end(), -10.0);
            std::fill(upper.begin(), upper.end(), 10.0);
            if (has_intercept_) {
                double sum = 0.0;
                for (int i = 0; i < y_.length(); i++) sum += y_[i];
                // Log-odds of the observed ratio.
                initial[0] = std::log((sum + 0.5) / (y_.length() - sum + 0.5));
            }
        } else if (link_type_ == functions::LinkFunctionType::Probit) {
            std::fill(lower.begin(), lower.end(), -6.0);
            std::fill(upper.begin(), upper.end(), 6.0);
            if (has_intercept_) {
                double sum = 0.0;
                for (int i = 0; i < y_.length(); i++) sum += y_[i];
                double rate = (sum + 0.5) / (y_.length() + 1.0);  // Additive smoothing
                initial[0] = distributions::Normal::standard_z(rate);
            }
        } else if (link_type_ == functions::LinkFunctionType::ComplementaryLogLog) {
            std::fill(lower.begin(), lower.end(), -10.0);
            std::fill(upper.begin(), upper.end(), 10.0);
            if (has_intercept_) {
                double prob = data::mean(y_.to_array());
                initial[0] = std::log(-std::log(1 - prob));
            }
        }

        // Set the optimizer.
        namespace opt = math::optimization;
        switch (method) {
            case opt::LocalMethod::ADAM:
                optimizer_ = std::make_unique<opt::ADAM>(log_likelihood, p, initial, lower, upper,
                                                          0.001, gradient);
                break;
            case opt::LocalMethod::BFGS:
                optimizer_ =
                    std::make_unique<opt::BFGS>(log_likelihood, p, initial, lower, upper, gradient);
                break;
            case opt::LocalMethod::GradientDescent:
                optimizer_ = std::make_unique<opt::GradientDescent>(log_likelihood, p, initial,
                                                                     lower, upper, 0.001, gradient);
                break;
            case opt::LocalMethod::NelderMead:
                // See support/nelder_mead_solver.hpp: NelderMead is a standalone class in this
                // port, so it reaches an `Optimizer` reference through the shared adapter.
                optimizer_ = std::make_unique<opt::NelderMeadSolver>(log_likelihood, p, initial,
                                                                      lower, upper);
                break;
            case opt::LocalMethod::Powell:
                optimizer_ = std::make_unique<opt::Powell>(log_likelihood, p, initial, lower, upper);
                break;
            default:
                throw std::out_of_range("Unknown local method.");
        }
    }

    // Trains the generalized linear model.
    void train() {
        if (optimizer_ == nullptr) throw std::invalid_argument("The optimizer is null.");
        optimizer_->minimize();
        parameters_ = optimizer_->best_parameter_set().values;
        if (fisher_scoring_estimate_.has_value() &&
            log_likelihood_kernel(*fisher_scoring_estimate_) >= log_likelihood_kernel(parameters_)) {
            parameters_ = *fisher_scoring_estimate_;
        }
        compute_diagnostics();
    }

    // Returns the mean prediction for each row of `x`.
    std::vector<double> predict(const math::linalg::Matrix& x) const {
        math::linalg::Matrix xp = prepare_design_matrix(x);
        int n = xp.number_of_rows();
        std::vector<double> result(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; i++)
            result[static_cast<std::size_t>(i)] =
                link_function_->inverse_link(dot(xp.row(i), parameters_));
        return result;
    }

    // Returns the mean prediction with a confidence interval for the mean response as an n-by-3
    // matrix with columns: lower, mean, upper. Intervals are formed on the link scale and mapped
    // through the inverse link (ordered [min, mean, max]).
    math::linalg::Matrix predict_intervals(const math::linalg::Matrix& x,
                                            double alpha = 0.1) const {
        math::linalg::Matrix xp = prepare_design_matrix(x);
        double z = distributions::Normal::standard_z(1.0 - alpha / 2.0);
        math::linalg::Matrix result(xp.number_of_rows(), 3);
        for (int i = 0; i < xp.number_of_rows(); i++) {
            std::vector<double> xi = xp.row(i);
            double eta = dot(xi, parameters_);
            double se = std::sqrt(dot(xi, covariance_.multiply(math::linalg::Vector(xi)).to_array()));
            double a = link_function_->inverse_link(eta - z * se);
            double b = link_function_->inverse_link(eta + z * se);
            result(i, 0) = std::min(a, b);
            result(i, 1) = link_function_->inverse_link(eta);
            result(i, 2) = std::max(a, b);
        }
        return result;
    }

   private:
    static double dot(const std::vector<double>& a, const std::vector<double>& b) {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
        return s;
    }

    // Adds an intercept column to the covariate matrix.
    static math::linalg::Matrix add_intercept_column(const math::linalg::Matrix& x) {
        math::linalg::Matrix result(x.number_of_rows(), x.number_of_columns() + 1);
        for (int i = 0; i < x.number_of_rows(); i++) {
            result(i, 0) = 1.0;
            for (int j = 0; j < x.number_of_columns(); j++) result(i, j + 1) = x(i, j);
        }
        return result;
    }

    // Prepares the design matrix for prediction, adding an intercept column if needed.
    math::linalg::Matrix prepare_design_matrix(const math::linalg::Matrix& x) const {
        int expected = static_cast<int>(parameters_.size());
        if (x.number_of_columns() == expected) return x;
        if (has_intercept_ && x.number_of_columns() == expected - 1)
            return add_intercept_column(x);
        throw std::invalid_argument(
            "Expected " + std::to_string(expected) + " columns" +
            (has_intercept_ ? " (or " + std::to_string(expected - 1) + " without intercept)" : "") +
            ", but got " + std::to_string(x.number_of_columns()) + ".");
    }

    // The distribution-family-specific per-observation log-likelihood (transcription note 2).
    double log_likelihood_term(double mu, double y) const {
        switch (link_type_) {
            // Normal family (identity link).
            case functions::LinkFunctionType::Identity: {
                double resid = y - mu;
                return -0.5 * resid * resid;
            }
            // Poisson family (log link).
            case functions::LinkFunctionType::Log:
                return y * std::log(mu) - mu;
            // Binomial family (logit, probit, or complementary log-log link).
            case functions::LinkFunctionType::Logit:
            case functions::LinkFunctionType::Probit:
            case functions::LinkFunctionType::ComplementaryLogLog:
                return y * std::log(mu) + (1 - y) * std::log(1 - mu);
            default:
                throw std::out_of_range("Unsupported link function type.");
        }
    }

    // Computes the inverse-link derivative dmu/deta at the given link-space value.
    double inverse_link_derivative(double eta) const {
        double mu = link_function_->inverse_link(eta);
        double d_eta_d_mu = link_function_->d_link(mu);
        return 1.0 / d_eta_d_mu;
    }

    // Returns the family variance function V(mu) for the model's link type.
    double family_variance(double mu) const {
        switch (link_type_) {
            case functions::LinkFunctionType::Identity:
                return 1.0;
            case functions::LinkFunctionType::Log:
                return mu;
            default:
                return mu * (1.0 - mu);
        }
    }

    // Returns the Fisher information X'WX at the given parameters.
    math::linalg::Matrix fisher_information(const std::vector<double>& beta) const {
        int n = x_.number_of_rows();
        int p = x_.number_of_columns();
        math::linalg::Matrix info(p, p);
        for (int i = 0; i < n; i++) {
            const std::vector<double>& xi = rows_[static_cast<std::size_t>(i)];
            double eta = dot(xi, beta);
            double d_mu = inverse_link_derivative(eta);
            double w = d_mu * d_mu / family_variance(link_function_->inverse_link(eta));
            for (int a = 0; a < p; a++)
                for (int b = 0; b < p; b++)
                    info(a, b) += w * xi[static_cast<std::size_t>(a)] *
                                  xi[static_cast<std::size_t>(b)];
        }
        return info;
    }

    // Returns the log-likelihood kernel (without constants) at the given parameters.
    double log_likelihood_kernel(const std::vector<double>& beta) const {
        double log_lh = 0.0;
        for (int i = 0; i < x_.number_of_rows(); i++) {
            double mu =
                link_function_->inverse_link(dot(rows_[static_cast<std::size_t>(i)], beta));
            log_lh += log_likelihood_term(mu, y_[i]);
        }
        return log_lh;
    }

    // Computes the maximum likelihood estimate by iteratively reweighted least squares
    // (Fisher scoring), matching `GeneralizedLinearModel.TryFisherScoring`.
    bool try_fisher_scoring(std::vector<double>& beta, std::vector<double>& standard_errors) const {
        int n = x_.number_of_rows();
        int p = x_.number_of_columns();
        beta.assign(static_cast<std::size_t>(p), 0.0);
        standard_errors.assign(static_cast<std::size_t>(p), 0.0);
        std::vector<double> eta(static_cast<std::size_t>(n), 0.0);
        for (int i = 0; i < n; i++) {
            double mu0 = link_type_ == functions::LinkFunctionType::Identity
                             ? y_[i]
                             : (link_type_ == functions::LinkFunctionType::Log ? y_[i] + 0.1
                                                                               : (y_[i] + 0.5) / 2.0);
            eta[static_cast<std::size_t>(i)] = link_function_->link(mu0);
        }
        double deviance = std::numeric_limits<double>::max();
        bool converged = false;
        try {
            for (int iteration = 0; iteration < 100; iteration++) {
                math::linalg::Matrix xtwx(p, p);
                math::linalg::Vector xtwz(p);
                for (int i = 0; i < n; i++) {
                    double eta_i = eta[static_cast<std::size_t>(i)];
                    double mu = link_function_->inverse_link(eta_i);
                    double d_mu = inverse_link_derivative(eta_i);
                    double w = d_mu * d_mu / family_variance(mu);
                    double z = eta_i + (y_[i] - mu) / d_mu;
                    for (int a = 0; a < p; a++) {
                        double wx = w * x_(i, a);
                        xtwz[a] += wx * z;
                        for (int b = 0; b < p; b++) xtwx(a, b) += wx * x_(i, b);
                    }
                }
                std::vector<double> next =
                    math::linalg::CholeskyDecomposition(xtwx).solve(xtwz).to_array();
                for (int i = 0; i < n; i++)
                    eta[static_cast<std::size_t>(i)] =
                        dot(rows_[static_cast<std::size_t>(i)], next);
                double new_deviance = -2.0 * log_likelihood_kernel(next);
                beta = std::move(next);
                if (!is_finite(new_deviance)) return false;
                if (std::fabs(new_deviance - deviance) <= 1e-12 * (std::fabs(new_deviance) + 0.1)) {
                    converged = true;
                    break;
                }
                deviance = new_deviance;
            }
            if (!converged) return false;
            for (double b : beta)
                if (!is_finite(b)) return false;
            math::linalg::Matrix cov = fisher_information(beta).inverse();
            for (int a = 0; a < p; a++)
                standard_errors[static_cast<std::size_t>(a)] = std::sqrt(cov(a, a));
            for (double se : standard_errors)
                if (!is_finite(se)) return false;
            return true;
        } catch (const std::exception&) {
            return false;
        }
    }

    // Computes the model diagnostics.
    void compute_diagnostics() {
        int n = x_.number_of_rows();
        int p = x_.number_of_columns();

        residuals_.assign(static_cast<std::size_t>(n), 0.0);
        std::vector<double> mu = predict(x_);
        double sse = 0.0;
        for (int i = 0; i < n; i++) {
            residuals_[static_cast<std::size_t>(i)] = y_[i] - mu[static_cast<std::size_t>(i)];
            sse += sqr(residuals_[static_cast<std::size_t>(i)]);
        }
        standard_error_ = std::sqrt(sse / (n - p));

        // Compute the log-likelihood WITH its family constant.
        double log_lik = 0.0;
        switch (link_type_) {
            case functions::LinkFunctionType::Identity: {
                // Normal log-likelihood at the maximum likelihood variance sse / n, as
                // statsmodels GLM uses (transcription note 4).
                double sigma = std::sqrt(sse / n);
                log_lik = -n * 0.5 * std::log(2.0 * kPi) - n * std::log(sigma) -
                          sse / (2.0 * sigma * sigma);
                break;
            }
            case functions::LinkFunctionType::Log:
                for (int i = 0; i < n; i++) {
                    double y = y_[i];
                    double m = mu[static_cast<std::size_t>(i)];
                    // Transcription note 7: a non-integer response is silently rounded.
                    log_lik += y * std::log(m) - m -
                               math::special::factorial::log_factorial(
                                   static_cast<int>(std::round(y)));
                }
                break;
            case functions::LinkFunctionType::Logit:
            case functions::LinkFunctionType::Probit:
            case functions::LinkFunctionType::ComplementaryLogLog:
                for (int i = 0; i < n; i++) {
                    double y = y_[i];
                    double m = mu[static_cast<std::size_t>(i)];
                    log_lik += y * std::log(m) + (1.0 - y) * std::log(1.0 - m);
                }
                break;
            default:
                throw std::runtime_error("Unknown link function.");
        }

        aic_ = data::GoodnessOfFit::aic(p, log_lik);
        aicc_ = data::GoodnessOfFit::aicc(n, p, log_lik);
        bic_ = data::GoodnessOfFit::bic(n, p, log_lik);

        // Inverse Fisher information (X'WX)^-1 with W = (dmu/deta)^2 / V(mu).
        math::linalg::Matrix bread = fisher_information(parameters_).inverse();
        if (!use_robust_se_) {
            // Dispersion: residual variance for the Normal family, one otherwise.
            double dispersion = link_type_ == functions::LinkFunctionType::Identity
                                    ? standard_error_ * standard_error_
                                    : 1.0;
            covariance_ = bread.multiply(dispersion);
        } else {
            // HC0 sandwich: bread * sum(x x' u^2) * bread with score
            // u = (y - mu) * (dmu/deta) / V(mu).
            math::linalg::Matrix meat(p, p);
            for (int i = 0; i < n; i++) {
                const std::vector<double>& xi = rows_[static_cast<std::size_t>(i)];
                double eta = dot(xi, parameters_);
                double u = residuals_[static_cast<std::size_t>(i)] * inverse_link_derivative(eta) /
                           family_variance(mu[static_cast<std::size_t>(i)]);
                for (int a = 0; a < p; a++)
                    for (int b = 0; b < p; b++)
                        meat(a, b) += u * u * xi[static_cast<std::size_t>(a)] *
                                      xi[static_cast<std::size_t>(b)];
            }
            covariance_ = bread.multiply(meat).multiply(bread);
        }

        std::vector<double> cov_diag = covariance_.diagonal();
        parameter_standard_errors_.assign(static_cast<std::size_t>(p), 0.0);
        for (int i = 0; i < p; i++)
            parameter_standard_errors_[static_cast<std::size_t>(i)] =
                std::sqrt(cov_diag[static_cast<std::size_t>(i)]);
        parameter_z_scores_.assign(static_cast<std::size_t>(p), 0.0);
        parameter_p_values_.assign(static_cast<std::size_t>(p), 0.0);
        for (int i = 0; i < p; i++) {
            double z = parameters_[static_cast<std::size_t>(i)] /
                       parameter_standard_errors_[static_cast<std::size_t>(i)];
            parameter_z_scores_[static_cast<std::size_t>(i)] = z;
            parameter_p_values_[static_cast<std::size_t>(i)] =
                2.0 * (1.0 - distributions::Normal::standard_cdf(std::fabs(z)));
        }
    }

    math::linalg::Vector y_;
    math::linalg::Matrix x_;
    std::vector<std::vector<double>> rows_;
    std::optional<std::vector<double>> fisher_scoring_estimate_;
    bool has_intercept_ = true;
    functions::LinkFunctionType link_type_ = functions::LinkFunctionType::Identity;
    std::unique_ptr<functions::ILinkFunction> link_function_;
    std::vector<double> parameters_;
    std::vector<std::string> parameter_names_;
    std::vector<double> parameter_standard_errors_;
    std::vector<double> parameter_z_scores_;
    std::vector<double> parameter_p_values_;
    math::linalg::Matrix covariance_{0, 0};
    std::vector<double> residuals_;
    double standard_error_ = 0.0;
    int degrees_of_freedom_ = 0;
    double aic_ = 0.0;
    double aicc_ = 0.0;
    double bic_ = 0.0;
    bool use_robust_se_ = false;
    std::unique_ptr<math::optimization::Optimizer> optimizer_;
};

}  // namespace corehydro::numerics::machine_learning
