// ported from: Numerics/Data/Regression/LinearRegression.cs @ f97fb00
//
// Linear regression Y = alpha + beta*X + e, e ~ N(0, sigma), fitted by singular value
// decomposition (SVD).
//
// v2.3.0 sync (@ f97fb00):
//   - Copies predictor header names from the caller's `x` (via optional `predictor_names`
//     parameter since linalg::Matrix has no Header property) BEFORE intercept augmentation,
//     falling back to "beta1" (UTF-8 \xCE\xB2 + i) as in C# LinearRegression.cs:54-65.
//   - Populates `parameter_t_stats` (`parameters_[j] / parameter_standard_errors_[j]`) in
//     `fit_svd()`.
//   - Fixes `prediction_intervals` to include leverage `x0' * cov * x0`:
//     `StudentT(mu, s * sqrt(1.0 + leverage), degrees_of_freedom_)`.
//   - Adds `summary()` using `2.0 * StudentT(df).ccdf(fabs(tval))` for coefficient p-values
//     and the one-sided nested F-test via `beta::incomplete` (avoiding a circular include
//     with `hypothesis_tests.hpp`, which already includes this header).
#pragma once
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/singular_value_decomposition.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::data::regression {

class LinearRegression {
   public:
    using Matrix = math::linalg::Matrix;
    using Vector = math::linalg::Vector;

    // Estimates the model Y = alpha + beta*X + e, where e ~ N(0, sigma).
    // `x` is the matrix of predictor values, `y` the response vector; `has_intercept`
    // determines if an intercept should be estimated (default true).
    // Optional `predictor_names` (length equal to `x.number_of_columns()`) mirrors C#'s
    // `x.Header` read prior to intercept augmentation; `response_name` mirrors `y.Header`.
    LinearRegression(const Matrix& x, const Vector& y, bool has_intercept = true,
                     const std::vector<std::string>& predictor_names = {},
                     const std::string& response_name = "Y Data")
        : has_intercept_(has_intercept),
          y_(y),
          x_(has_intercept ? add_intercept_column(x) : x),
          response_name_(response_name.empty() ? "Y Data" : response_name) {
        if (y.length() != x.number_of_rows())
            throw std::invalid_argument("X and Y must have the same number of rows.");
        if (y.length() <= 2) throw std::domain_error("There must be at least three data points.");
        if (x.number_of_columns() > y.length())
            throw std::domain_error(
                "A regression of the requested order requires at least " +
                std::to_string(x.number_of_columns()) + " data points. Only " +
                std::to_string(y.length()) + " data points have been provided.");

        // Set parameter names from caller's unaugmented `x` (before intercept column).
        if (has_intercept_) parameter_names_.push_back("Intercept");
        if (static_cast<int>(predictor_names.size()) == x.number_of_columns()) {
            parameter_names_.insert(parameter_names_.end(), predictor_names.begin(),
                                    predictor_names.end());
        } else {
            for (int i = 1; i <= x.number_of_columns(); ++i)
                parameter_names_.push_back("\xCE\xB2" + std::to_string(i));
        }

        // Estimate the linear model.
        fit_svd();
    }

    // Determines if the linear model has an intercept.
    bool has_intercept() const { return has_intercept_; }

    // The vector of response values.
    const Vector& y() const { return y_; }

    // The matrix of predictor values (with the intercept column when HasIntercept).
    const Matrix& x() const { return x_; }

    // The list of estimated parameter values.
    const std::vector<double>& parameters() const { return parameters_; }

    // The list of estimated parameter names.
    const std::vector<std::string>& parameter_names() const { return parameter_names_; }

    // The list of the estimated parameter standard errors.
    const std::vector<double>& parameter_standard_errors() const {
        return parameter_standard_errors_;
    }

    // The list of the estimated parameter t-statistics (`parameters_[j] / se[j]`).
    const std::vector<double>& parameter_t_stats() const { return parameter_t_stats_; }

    // The estimated parameter covariance matrix (unscaled -- multiply by StandardError^2
    // for the coefficient covariance, exactly as the C# stores it).
    const Matrix& covariance() const { return covariance_; }

    // The residuals of the fitted linear model.
    const std::vector<double>& residuals() const { return residuals_; }

    // The model standard error.
    double standard_error() const { return standard_error_; }

    // The data sample size.
    int sample_size() const { return y_.length(); }

    // The model degrees of freedom.
    int degrees_of_freedom() const { return degrees_of_freedom_; }

    // The coefficient of determination (R-squared).
    double r_squared() const { return r_squared_; }

    // Adjusted R-squared.
    double adj_r_squared() const { return adj_r_squared_; }

    // Provides an R-style summary output table as a vector of strings (mirrors Summary()).
    std::vector<std::string> summary() const {
        std::vector<std::string> text;
        text.push_back("");
        text.push_back("Model for predicting " + response_name_ + ":");
        text.push_back("Parameters:");
        {
            std::ostringstream oss;
            oss << std::left << std::setw(15) << "" << std::right << std::setw(12) << "Estimate"
                << std::setw(12) << "Std. Error" << std::setw(12) << "t value" << std::setw(12)
                << "Pr(>|t|)";
            text.push_back(oss.str());
        }
        const distributions::StudentT tdist(static_cast<double>(degrees_of_freedom_));
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            const std::string name = parameter_names_[i].size() < 15
                                         ? parameter_names_[i]
                                         : parameter_names_[i].substr(0, 14);
            const double tval = parameters_[i] / parameter_standard_errors_[i];
            const double pval = 2.0 * tdist.ccdf(std::fabs(tval));
            const std::string pval_str = format_pvalue(pval);
            const char* sig = pval < 1e-3   ? " ***"
                              : pval < 1e-2 ? " **"
                              : pval < 0.05 ? " *"
                              : pval < 0.1  ? " ."
                                            : "  ";
            std::ostringstream oss;
            oss << std::left << std::setw(15) << name << std::right << std::fixed
                << std::setprecision(5) << std::setw(12) << parameters_[i] << std::setw(12)
                << parameter_standard_errors_[i] << std::setprecision(3) << std::setw(12) << tval
                << std::setw(12) << pval_str << std::left << std::setw(2) << sig;
            text.push_back(oss.str());
        }
        text.push_back("---");
        text.push_back("Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1");
        text.push_back("");

        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4)
                << "Residual standard error: " << standard_error_ << " on " << degrees_of_freedom_
                << " degrees of freedom";
            text.push_back(oss.str());
        }
        {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(4) << "Multiple R-squared: " << r_squared_
                << ",  Adjusted R-squared: " << adj_r_squared_;
            text.push_back(oss.str());
        }

        // Overall F-test comparing intercept-only model to fitted model.
        Matrix intercept_only(y_.length(), 1, std::vector<double>(static_cast<std::size_t>(y_.length()), 1.0));
        LinearRegression lm_null(intercept_only, y_, false);
        const double sse_r =
            lm_null.standard_error() * lm_null.standard_error() * lm_null.degrees_of_freedom();
        const double sse_f = standard_error_ * standard_error_ * degrees_of_freedom_;
        const int df_r = lm_null.degrees_of_freedom();
        const int df_f = degrees_of_freedom_;
        double f_stat = std::numeric_limits<double>::quiet_NaN();
        double f_p = std::numeric_limits<double>::quiet_NaN();
        if (df_r > df_f && df_f > 0) {
            const int df_num = df_r - df_f;
            f_stat = ((sse_r - sse_f) / static_cast<double>(df_num)) /
                     (sse_f / static_cast<double>(df_f));
            if (std::isnan(f_stat))
                f_p = std::numeric_limits<double>::quiet_NaN();
            else if (f_stat <= 0.0)
                f_p = 1.0;
            else
                f_p = math::special::beta::incomplete(
                    0.5 * static_cast<double>(df_f), 0.5 * static_cast<double>(df_num),
                    static_cast<double>(df_f) /
                        (static_cast<double>(df_f) + static_cast<double>(df_num) * f_stat));
        }
        {
            const int num_df =
                has_intercept_ ? static_cast<int>(parameters_.size()) - 1
                               : static_cast<int>(parameters_.size());
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1) << "F-statistic: " << f_stat << ", on "
                << num_df << " and " << degrees_of_freedom_
                << " DF, p-value: " << format_pvalue(f_p);
            text.push_back(oss.str());
        }
        text.push_back("");

        // Residuals five-number summary.
        text.push_back("Residuals:");
        {
            std::ostringstream oss;
            oss << std::right << std::setw(10) << "Min" << std::setw(10) << "1Q" << std::setw(10)
                << "Median" << std::setw(10) << "3Q" << std::setw(10) << "Max";
            text.push_back(oss.str());
        }
        const auto res = data::five_number_summary(residuals_);
        {
            std::ostringstream oss;
            oss << std::right << std::fixed << std::setprecision(4) << std::setw(10) << res[0]
                << std::setw(10) << res[1] << std::setw(10) << res[2] << std::setw(10) << res[3]
                << std::setw(10) << res[4];
            text.push_back(oss.str());
        }
        text.push_back("");
        return text;
    }

    // Returns the predicted Y values given the X-values.
    std::vector<double> predict(const Matrix& x) const {
        Matrix xp = prepare_design_matrix(x);
        std::vector<double> result(static_cast<std::size_t>(xp.number_of_rows()));
        for (int i = 0; i < xp.number_of_rows(); i++) {
            std::vector<double> row(static_cast<std::size_t>(xp.number_of_columns()));
            for (int j = 0; j < xp.number_of_columns(); j++)
                row[static_cast<std::size_t>(j)] = xp(i, j);
            result[static_cast<std::size_t>(i)] = numerics::sum_product(parameters_, row);
        }
        return result;
    }

    // Returns the prediction intervals for Y in a matrix with columns: lower, upper, mean.
    // Includes leverage x0' * (X'X)^(-1) * x0 (v2.3.0), matching R's predict(..., interval =
    // "prediction"). `alpha` is the significance level; default 0.1 yields 90% intervals.
    Matrix prediction_intervals(const Matrix& x, double alpha = 0.1) const {
        Matrix xp = prepare_design_matrix(x);
        const double percentiles[2] = {alpha / 2.0, 1.0 - alpha / 2.0};
        Matrix result(xp.number_of_rows(), 3);  // lower, upper, mean
        for (int i = 0; i < xp.number_of_rows(); i++) {
            std::vector<double> row(static_cast<std::size_t>(xp.number_of_columns()));
            for (int j = 0; j < xp.number_of_columns(); j++)
                row[static_cast<std::size_t>(j)] = xp(i, j);
            const double mu = numerics::sum_product(parameters_, row);
            // Leverage x0' (X'X)^-1 x0.
            double leverage = 0.0;
            for (int j = 0; j < xp.number_of_columns(); j++)
                for (int k = 0; k < xp.number_of_columns(); k++)
                    leverage += xp(i, j) * covariance_(j, k) * xp(i, k);
            const double s = standard_error_;
            const double n = static_cast<double>(degrees_of_freedom_);
            distributions::StudentT t(mu, s * std::sqrt(1.0 + leverage), n);
            result(i, 0) = t.inverse_cdf(percentiles[0]);
            result(i, 1) = t.inverse_cdf(percentiles[1]);
            result(i, 2) = mu;
        }
        return result;
    }

   private:
    static std::string format_pvalue(double pval) {
        if (pval < 1e-15) return "< 1E-15";
        std::ostringstream oss;
        if (pval > 1e-4) {
            oss << std::fixed << std::setprecision(4) << pval;
        } else {
            oss << std::scientific << std::uppercase << std::setprecision(2) << pval;
        }
        return oss.str();
    }

    // Estimate the model using Singular Value Decomposition (C# FitSVD).
    void fit_svd() {
        double mean_y = data::mean(y_.to_array());
        int i, j, k, n = x_.number_of_rows(), m = x_.number_of_columns();
        double sse = 0.0, sst = 0.0, sum = 0.0;
        degrees_of_freedom_ = n - m;
        residuals_.assign(static_cast<std::size_t>(n), 0.0);
        covariance_ = Matrix(m);

        // Estimate coefficients
        math::linalg::SingularValueDecomposition svd(x_);
        double tol = 1E-12;
        double thresh = (tol > 0.0 ? tol * svd.w()[0] : -1.0);
        Vector betas = svd.solve(y_, thresh);  // vector of fitted coefficients

        // Estimate uncertainty in the coefficients
        for (i = 0; i < n; i++) {
            sum = 0.0;
            for (j = 0; j < m; j++) sum += x_(i, j) * betas[j];
            residuals_[static_cast<std::size_t>(i)] = y_[i] - sum;
            sse += numerics::sqr(residuals_[static_cast<std::size_t>(i)]);
            sst += numerics::sqr(y_[i] - mean_y);
        }
        for (i = 0; i < m; i++) {
            for (j = 0; j < i + 1; j++) {
                sum = 0.0;
                for (k = 0; k < m; k++)
                    if (svd.w()[k] > svd.threshold())
                        sum += svd.v()(i, k) * svd.v()(j, k) / numerics::sqr(svd.w()[k]);
                covariance_(j, i) = covariance_(i, j) = sum;
            }
        }
        double se = std::sqrt(sse / degrees_of_freedom_);

        // Set the output
        parameters_ = betas.to_array();
        parameter_standard_errors_.clear();
        for (j = 0; j < m; j++)
            parameter_standard_errors_.push_back(std::sqrt(covariance_(j, j)) * se);
        parameter_t_stats_.clear();
        for (j = 0; j < m; j++)
            parameter_t_stats_.push_back(parameters_[static_cast<std::size_t>(j)] /
                                         parameter_standard_errors_[static_cast<std::size_t>(j)]);
        standard_error_ = se;
        r_squared_ = 1 - sse / sst;
        adj_r_squared_ = 1 - (1 - r_squared_) * (n - 1) / degrees_of_freedom_;
    }

    // Prepares the design matrix for prediction by adding an intercept column if needed.
    Matrix prepare_design_matrix(const Matrix& x) const {
        int expected = static_cast<int>(parameters_.size());
        if (x.number_of_columns() == expected) return x;
        if (has_intercept_ && x.number_of_columns() == expected - 1) return add_intercept_column(x);
        throw std::invalid_argument(
            "Expected " + std::to_string(expected) + " columns" +
            (has_intercept_ ? " (or " + std::to_string(expected - 1) + " without intercept)"
                            : "") +
            ", but got " + std::to_string(x.number_of_columns()) + ".");
    }

    // Helper method to add an intercept column to the covariate matrix.
    static Matrix add_intercept_column(const Matrix& x) {
        Matrix result(x.number_of_rows(), x.number_of_columns() + 1);
        for (int i = 0; i < x.number_of_rows(); i++) {
            result(i, 0) = 1.0;
            for (int j = 0; j < x.number_of_columns(); j++) result(i, j + 1) = x(i, j);
        }
        return result;
    }

    bool has_intercept_;
    Vector y_;
    Matrix x_;
    std::string response_name_;
    std::vector<std::string> parameter_names_;
    std::vector<double> parameters_;
    std::vector<double> parameter_standard_errors_;
    std::vector<double> parameter_t_stats_;
    Matrix covariance_{0, 0};
    std::vector<double> residuals_;
    double standard_error_ = 0.0;
    int degrees_of_freedom_ = 0;
    double r_squared_ = 0.0;
    double adj_r_squared_ = 0.0;
};

}  // namespace corehydro::numerics::data::regression
