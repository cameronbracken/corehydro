// ported from: Numerics/Machine Learning/Supervised/ElasticNetRegression.cs @ f97fb00
//
// Elastic net regression for a Gaussian response, fitted along a penalty path by glmnet
// covariance-update coordinate descent with active-set sweeps and lazy cached cross products
// via CrossProductKernel, plus k-fold cross-validation for penalty selection (lambda_min and
// lambda_one_standard_error).
//
// Serial C++17 port matching the C# glmnet iteration, prefetch ranking, full-gram threshold,
// and seeded Fisher-Yates fold assignment without Parallel.For.
//
// References:
//   Friedman, J., Hastie, T., and Tibshirani, R. (2010). Regularization paths for generalized
//   linear models via coordinate descent. Journal of Statistical Software, 33(1), 1-22.
//   Zou, H., and Hastie, T. (2005). Regularization and variable selection via the elastic net.
//   JRSS-B, 67(2), 301-320.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

class ElasticNetRegression {
   public:
    // Constructs an elastic net regression over an n-by-p predictor Matrix and Vector response.
    ElasticNetRegression(const math::linalg::Matrix& x, const math::linalg::Vector& y)
        : ElasticNetRegression(x, y.to_array()) {}

    // Constructs an elastic net regression over an n-by-p predictor Matrix and response vector.
    ElasticNetRegression(const math::linalg::Matrix& x, const std::vector<double>& y)
        : x_(x), y_(y) {
        const int n = x_.number_of_rows();
        const int p = x_.number_of_columns();
        if (static_cast<int>(y_.size()) != n)
            throw std::invalid_argument("X and Y must have the same number of rows.");
        if (n < 2) throw std::invalid_argument("There must be at least two observations.");
        if (p < 1) throw std::invalid_argument("There must be at least one predictor.");
        for (int i = 0; i < n; ++i) {
            if (!is_finite(y_[static_cast<std::size_t>(i)]))
                throw std::invalid_argument("The response must be finite.");
            for (int j = 0; j < p; ++j) {
                if (!is_finite(x_(i, j)))
                    throw std::invalid_argument("The predictors must be finite.");
            }
        }
    }

    // The n-by-p matrix of predictor values.
    const math::linalg::Matrix& x() const { return x_; }

    // The response vector of length n.
    const std::vector<double>& y() const { return y_; }

    // The number of observations, n.
    int sample_size() const { return static_cast<int>(y_.size()); }

    // The number of predictors, p.
    int number_of_predictors() const { return x_.number_of_columns(); }

    // Elastic net mixing parameter alpha in [0, 1] (1 = lasso, 0 = ridge). Default = 1.
    double alpha() const { return alpha_; }
    void set_alpha(double value) { alpha_ = value; }

    // Number of penalties on the default path. Default = 100. Ignored when user_lambdas is set.
    int number_of_lambdas() const { return number_of_lambdas_; }
    void set_number_of_lambdas(int value) { number_of_lambdas_ = value; }

    // Ratio lambda_min / lambda_max of the default path. NaN (default) uses 1e-4 when n >= p
    // and 1e-2 when n < p.
    double lambda_min_ratio() const { return lambda_min_ratio_; }
    void set_lambda_min_ratio(double value) { lambda_min_ratio_ = value; }

    // Optional user-supplied penalty sequence (sorted decreasing; no early stopping).
    const std::optional<std::vector<double>>& user_lambdas() const { return user_lambdas_; }
    void set_user_lambdas(std::vector<double> values) { user_lambdas_ = std::move(values); }
    void set_user_lambdas(std::nullopt_t) { user_lambdas_.reset(); }
    void clear_user_lambdas() { user_lambdas_.reset(); }

    // Whether predictors are standardized to unit population variance before fitting.
    // Coefficients are always reported on the original scale. Default = true.
    bool standardize() const { return standardize_; }
    void set_standardize(bool value) { standardize_ = value; }

    // Whether an unpenalized intercept is fitted. Default = true.
    bool has_intercept() const { return has_intercept_; }
    void set_has_intercept(bool value) { has_intercept_ = value; }

    // Convergence threshold for coordinate descent. Default = 1e-7.
    double tolerance() const { return tolerance_; }
    void set_tolerance(double value) { tolerance_ = value; }

    // Maximum total number of coordinate-descent sweeps over all penalties. Default = 100,000.
    int max_iterations() const { return max_iterations_; }
    void set_max_iterations(int value) { max_iterations_ = value; }

    // Optional nonnegative penalty factors v_j, one per predictor (rescaled to sum to p).
    const std::optional<std::vector<double>>& penalty_factors() const { return penalty_factors_; }
    void set_penalty_factors(std::vector<double> values) { penalty_factors_ = std::move(values); }
    void set_penalty_factors(std::nullopt_t) { penalty_factors_.reset(); }
    void clear_penalty_factors() { penalty_factors_.reset(); }

    // Whether the path has been fitted.
    bool is_fitted() const { return is_fitted_; }

    // Whether coordinate descent converged at every penalty on the path.
    bool converged() const { return converged_; }

    // Total number of coordinate-descent sweeps used to fit the path.
    int iterations() const { return iterations_; }

    // Penalties lambda of the fitted path, in decreasing order.
    const std::vector<double>& lambdas() const { return lambdas_; }

    // Intercept at each penalty.
    const std::vector<double>& intercepts() const { return intercepts_; }

    // Coefficients on the original scale, indexed (penalty, predictor).
    const math::linalg::Matrix& coefficients() const { return coefficients_; }

    // Fraction of null deviance explained at each penalty.
    const std::vector<double>& deviance_ratio() const { return deviance_ratio_; }

    // Number of nonzero coefficients at each penalty.
    const std::vector<int>& nonzero_count() const { return nonzero_count_; }

    // Whether cross-validation has been run on the current path.
    bool is_cross_validated() const { return is_cross_validated_; }

    // Fold label of each observation used in the last cross-validation (empty if none).
    const std::vector<int>& fold_ids() const { return fold_ids_; }

    // Cross-validated mean squared prediction error at each penalty (empty if none).
    const std::vector<double>& cross_validation_error() const { return cross_validation_error_; }

    // Standard error of the cross-validated error at each penalty (empty if none).
    const std::vector<double>& cross_validation_standard_error() const {
        return cross_validation_standard_error_;
    }

    // Index of lambda_min (-1 if not cross-validated).
    int lambda_min_index() const { return lambda_min_index_; }

    // Index of lambda_1se (-1 if not cross-validated).
    int lambda_one_standard_error_index() const { return lambda_one_standard_error_index_; }

    // Penalty lambda_min. Throws if cross-validation has not been run on the current path.
    double lambda_min() const {
        if (!is_cross_validated_) throw std::runtime_error("Cross-validation must be run first.");
        if (lambda_min_index_ < 0 ||
            static_cast<std::size_t>(lambda_min_index_) >= lambdas_.size()) {
            throw std::out_of_range("ElasticNetRegression: lambda_min index is out of range.");
        }
        return lambdas_[static_cast<std::size_t>(lambda_min_index_)];
    }

    // Penalty lambda_1se. Throws if cross-validation has not been run on the current path.
    double lambda_one_standard_error() const {
        if (!is_cross_validated_) throw std::runtime_error("Cross-validation must be run first.");
        if (lambda_one_standard_error_index_ < 0 ||
            static_cast<std::size_t>(lambda_one_standard_error_index_) >= lambdas_.size()) {
            throw std::out_of_range(
                "ElasticNetRegression: lambda_one_standard_error index is out of range.");
        }
        return lambdas_[static_cast<std::size_t>(lambda_one_standard_error_index_)];
    }

    // Fits the coefficient path.
    void fit() {
        validate();
        const int n = sample_size();
        std::vector<int> order(static_cast<std::size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        ColumnCache cache(x_, y_, order, {0, n}, has_intercept_);
        PathSolver solver(*this, cache, -1);
        std::optional<std::vector<double>> sorted_user;
        if (user_lambdas_.has_value()) sorted_user = sort_descending(*user_lambdas_);
        solver.run(sorted_user ? &(*sorted_user) : nullptr);

        const int m = solver.path_length;
        const int p = number_of_predictors();
        lambdas_.assign(static_cast<std::size_t>(m), 0.0);
        intercepts_.assign(static_cast<std::size_t>(m), 0.0);
        coefficients_ = math::linalg::Matrix(m, p);
        deviance_ratio_.assign(static_cast<std::size_t>(m), 0.0);
        nonzero_count_.assign(static_cast<std::size_t>(m), 0);

        for (int k = 0; k < m; ++k) {
            const std::size_t uk = static_cast<std::size_t>(k);
            lambdas_[uk] = solver.lambda[uk];
            intercepts_[uk] = solver.intercept[uk];
            deviance_ratio_[uk] = solver.rsq[uk];
            int nz = 0;
            for (int j = 0; j < p; ++j) {
                const double b = solver.beta[static_cast<std::size_t>(k * p + j)];
                coefficients_(k, j) = b;
                if (b != 0.0) ++nz;
            }
            nonzero_count_[uk] = nz;
        }
        if (!user_lambdas_.has_value() && m >= 3)
            lambdas_[0] = std::exp(2.0 * std::log(lambdas_[1]) - std::log(lambdas_[2]));
        iterations_ = solver.passes;
        converged_ = solver.converged;
        is_fitted_ = true;

        // Cross-validation results belong to the previous path.
        is_cross_validated_ = false;
        lambda_min_index_ = -1;
        lambda_one_standard_error_index_ = -1;
        fold_ids_.clear();
        cross_validation_error_.clear();
        cross_validation_standard_error_.clear();
    }

    // Runs k-fold cross-validation over the fitted penalty path, fitting first if needed.
    void cross_validate(int folds = 10, int seed = 12345) {
        const int n = sample_size();
        if (folds < 3 || folds > n)
            throw std::out_of_range("The number of folds must be between 3 and n.");
        std::vector<int> ids(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) ids[static_cast<std::size_t>(i)] = (i % folds) + 1;
        sampling::MersenneTwister rng(static_cast<std::uint32_t>(seed));
        for (int i = n - 1; i > 0; --i) {
            const int k = rng.next(i + 1);
            std::swap(ids[static_cast<std::size_t>(i)], ids[static_cast<std::size_t>(k)]);
        }
        cross_validate(ids);
    }

    // Runs cross-validation with user-supplied fold labels, fitting first if needed.
    void cross_validate(const std::vector<int>& fold_ids) {
        const int n = sample_size();
        if (static_cast<int>(fold_ids.size()) != n)
            throw std::invalid_argument("There must be one fold label per observation.");
        std::vector<int> labels = fold_ids;
        std::sort(labels.begin(), labels.end());
        labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
        const int k_folds = static_cast<int>(labels.size());
        if (k_folds < 3) throw std::invalid_argument("There must be at least three folds.");
        if (!is_fitted_) fit();

        // Sort the rows by fold so that each fold is a contiguous segment.
        std::unordered_map<int, int> label_index;
        label_index.reserve(static_cast<std::size_t>(k_folds));
        for (int s = 0; s < k_folds; ++s) label_index[labels[static_cast<std::size_t>(s)]] = s;
        std::vector<int> counts(static_cast<std::size_t>(k_folds), 0);
        for (int f : fold_ids) ++counts[static_cast<std::size_t>(label_index[f])];
        std::vector<int> segments(static_cast<std::size_t>(k_folds + 1), 0);
        for (int s = 0; s < k_folds; ++s) {
            segments[static_cast<std::size_t>(s + 1)] =
                segments[static_cast<std::size_t>(s)] + counts[static_cast<std::size_t>(s)];
        }
        std::vector<int> next = segments;
        std::vector<int> order(static_cast<std::size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            const int s = label_index[fold_ids[static_cast<std::size_t>(i)]];
            order[static_cast<std::size_t>(next[static_cast<std::size_t>(s)]++)] = i;
        }

        ColumnCache cache(x_, y_, order, segments, has_intercept_);
        const std::vector<double> lambdas = lambdas_;
        if (lambdas.empty()) {
            throw std::out_of_range("ElasticNetRegression: fitted penalty path is empty.");
        }
        const int m = static_cast<int>(lambdas.size());
        std::vector<std::vector<double>> fold_error(static_cast<std::size_t>(k_folds));
        // Folds run in order so cached cross-product batches and results are reproducible.
        for (int f = 0; f < k_folds; ++f) {
            PathSolver solver(*this, cache, f);
            solver.run(&lambdas);
            fold_error[static_cast<std::size_t>(f)] = cache.holdout_error(f, solver, m);
        }

        // Fold-size weighted mean and standard error, as in cv.glmnet.
        std::vector<double> cvm(static_cast<std::size_t>(m), 0.0);
        std::vector<double> cvsd(static_cast<std::size_t>(m), 0.0);
        for (int k = 0; k < m; ++k) {
            const std::size_t uk = static_cast<std::size_t>(k);
            double sw = 0.0;
            double s = 0.0;
            for (int f = 0; f < k_folds; ++f) {
                const std::size_t uf = static_cast<std::size_t>(f);
                sw += counts[uf];
                s += counts[uf] * fold_error[uf][uk];
            }
            cvm[uk] = s / sw;
            double v = 0.0;
            for (int f = 0; f < k_folds; ++f) {
                const std::size_t uf = static_cast<std::size_t>(f);
                const double d = fold_error[uf][uk] - cvm[uk];
                v += counts[uf] * d * d;
            }
            cvsd[uk] = std::sqrt(v / sw / (k_folds - 1));
        }

        int imin = 0;
        for (int k = 1; k < m; ++k) {
            if (cvm[static_cast<std::size_t>(k)] < cvm[static_cast<std::size_t>(imin)]) imin = k;
        }
        const double limit =
            cvm[static_cast<std::size_t>(imin)] + cvsd[static_cast<std::size_t>(imin)];
        int i1se = 0;
        while (i1se < m && cvm[static_cast<std::size_t>(i1se)] > limit) ++i1se;

        fold_ids_ = fold_ids;
        cross_validation_error_ = std::move(cvm);
        cross_validation_standard_error_ = std::move(cvsd);
        lambda_min_index_ = imin;
        lambda_one_standard_error_index_ = i1se;
        is_cross_validated_ = true;
    }

    // Returns the p coefficients (without the intercept) at a penalty index on the path.
    std::vector<double> get_coefficients(int index) const {
        check_index(index);
        const int p = number_of_predictors();
        std::vector<double> b(static_cast<std::size_t>(p));
        for (int j = 0; j < p; ++j) b[static_cast<std::size_t>(j)] = coefficients_(index, j);
        return b;
    }

    // Returns the sorted indexes of predictors with nonzero coefficients at a penalty index.
    std::vector<int> selected_variables(int index) const {
        check_index(index);
        std::vector<int> selected;
        const int p = number_of_predictors();
        for (int j = 0; j < p; ++j) {
            if (coefficients_(index, j) != 0.0) selected.push_back(j);
        }
        return selected;
    }

    // Predicts the response for an m-by-p Matrix of predictors at a penalty index on the path.
    std::vector<double> predict(const math::linalg::Matrix& x, int index) const {
        check_index(index);
        const int p = number_of_predictors();
        if (x.number_of_columns() != p)
            throw std::invalid_argument(
                "The number of columns must equal the number of predictors.");
        const int m = x.number_of_rows();
        std::vector<double> result(static_cast<std::size_t>(m), 0.0);
        const double intercept = intercepts_[static_cast<std::size_t>(index)];
        for (int i = 0; i < m; ++i) {
            double s = intercept;
            for (int j = 0; j < p; ++j) s += coefficients_(index, j) * x(i, j);
            result[static_cast<std::size_t>(i)] = s;
        }
        return result;
    }

    // Predicts the response for a single observation of length p at a penalty index on the path.
    double predict(const std::vector<double>& x, int index) const {
        check_index(index);
        const int p = number_of_predictors();
        if (static_cast<int>(x.size()) != p)
            throw std::invalid_argument("The length must equal the number of predictors.");
        double s = intercepts_[static_cast<std::size_t>(index)];
        for (int j = 0; j < p; ++j)
            s += coefficients_(index, j) * x[static_cast<std::size_t>(j)];
        return s;
    }

   private:
    static constexpr double kBig = 9.9e35;
    static constexpr double kMinimumRatio = 1e-6;
    static constexpr double kMinimumDevianceChange = 1e-5;
    static constexpr double kMaximumDevianceRatio = 0.999;
    static constexpr int kMinimumPathLength = 5;
    // Up to this many multiply-adds, all inner products are computed in a single pass.
    static constexpr long long kFullGramBudget = 1LL << 25;

    void check_index(int index) const {
        if (!is_fitted_) throw std::runtime_error("The path must be fitted first.");
        if (index < 0 || index >= static_cast<int>(lambdas_.size()))
            throw std::out_of_range("The index must be on the fitted path.");
    }

    void validate() const {
        const int p = number_of_predictors();
        if (std::isnan(alpha_) || alpha_ < 0.0 || alpha_ > 1.0)
            throw std::invalid_argument("Alpha must be between 0 and 1.");
        if (!(tolerance_ > 0.0))
            throw std::invalid_argument("The tolerance must be positive.");
        if (max_iterations_ < 1)
            throw std::invalid_argument("The maximum iterations must be positive.");
        if (!user_lambdas_.has_value()) {
            if (number_of_lambdas_ < 2)
                throw std::invalid_argument("The path must have at least two penalties.");
            if (!std::isnan(lambda_min_ratio_) &&
                !(lambda_min_ratio_ > 0.0 && lambda_min_ratio_ < 1.0)) {
                throw std::invalid_argument("The penalty ratio must be between 0 and 1.");
            }
        } else {
            if (user_lambdas_->empty())
                throw std::invalid_argument("The penalty sequence must not be empty.");
            for (double l : *user_lambdas_) {
                if (!(l >= 0.0) || std::isinf(l))
                    throw std::invalid_argument("The penalties must be finite and nonnegative.");
            }
        }
        if (penalty_factors_.has_value()) {
            if (static_cast<int>(penalty_factors_->size()) != p)
                throw std::invalid_argument("There must be one penalty factor per predictor.");
            double max_pf = -std::numeric_limits<double>::infinity();
            for (double v : *penalty_factors_) {
                if (!is_finite(v))
                    throw std::invalid_argument("The penalty factors must be finite.");
                if (v > max_pf) max_pf = v;
            }
            if (max_pf <= 0.0)
                throw std::invalid_argument("At least one penalty factor must be positive.");
        }
    }

    static std::vector<double> sort_descending(const std::vector<double>& values) {
        std::vector<double> copy = values;
        std::sort(copy.begin(), copy.end(), std::greater<double>());
        return copy;
    }

    struct PathSolver;

    // Column-major, shifted copy of the data with lazily computed per-segment cross products.
    struct ColumnCache {
        ColumnCache(const math::linalg::Matrix& x, const std::vector<double>& y,
                    const std::vector<int>& order, const std::vector<int>& segs, bool do_shift)
            : n(static_cast<int>(y.size())),
              p(x.number_of_columns()),
              s(static_cast<int>(segs.size()) - 1),
              segments(segs),
              data(static_cast<std::size_t>(n) * static_cast<std::size_t>(p + 1), 0.0),
              shift(static_cast<std::size_t>(p + 1), 0.0),
              sum(static_cast<std::size_t>(s) * static_cast<std::size_t>(p + 1), 0.0),
              sum_squares(static_cast<std::size_t>(s) * static_cast<std::size_t>(p + 1), 0.0),
              minimum(static_cast<std::size_t>(s) * static_cast<std::size_t>(p), 0.0),
              maximum(static_cast<std::size_t>(s) * static_cast<std::size_t>(p), 0.0),
              columns(static_cast<std::size_t>(p + 1)) {
            for (int c = 0; c <= p; ++c) {
                double mean = 0.0;
                if (do_shift) {
                    double acc = 0.0;
                    if (c < p) {
                        for (int i = 0; i < n; ++i) acc += x(i, c);
                    } else {
                        for (int i = 0; i < n; ++i) acc += y[static_cast<std::size_t>(i)];
                    }
                    mean = acc / n;
                }
                shift[static_cast<std::size_t>(c)] = mean;
                const std::size_t col_off =
                    static_cast<std::size_t>(c) * static_cast<std::size_t>(n);
                if (c < p) {
                    for (int r = 0; r < n; ++r) {
                        data[col_off + static_cast<std::size_t>(r)] =
                            x(order[static_cast<std::size_t>(r)], c) - mean;
                    }
                } else {
                    for (int r = 0; r < n; ++r) {
                        data[col_off + static_cast<std::size_t>(r)] =
                            y[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])] - mean;
                    }
                }
                for (int seg = 0; seg < s; ++seg) {
                    const int r0 = segments[static_cast<std::size_t>(seg)];
                    const int r1 = segments[static_cast<std::size_t>(seg + 1)];
                    double s1 = 0.0;
                    double s2 = 0.0;
                    double lo = std::numeric_limits<double>::infinity();
                    double hi = -std::numeric_limits<double>::infinity();
                    for (int r = r0; r < r1; ++r) {
                        const double v = data[col_off + static_cast<std::size_t>(r)];
                        s1 += v;
                        s2 += v * v;
                        if (v < lo) lo = v;
                        if (v > hi) hi = v;
                    }
                    const std::size_t idx = static_cast<std::size_t>(seg) *
                                                static_cast<std::size_t>(p + 1) +
                                            static_cast<std::size_t>(c);
                    sum[idx] = s1;
                    sum_squares[idx] = s2;
                    if (c < p) {
                        const std::size_t pidx = static_cast<std::size_t>(seg) *
                                                     static_cast<std::size_t>(p) +
                                                 static_cast<std::size_t>(c);
                        minimum[pidx] = lo;
                        maximum[pidx] = hi;
                    }
                }
            }

            // Small problems compute every inner product in one pass; larger ones on demand.
            const long long work =
                static_cast<long long>(n) * static_cast<long long>(p + 1) *
                static_cast<long long>(p + 1);
            if (work <= kFullGramBudget) {
                std::vector<int> all(static_cast<std::size_t>(p + 1));
                std::iota(all.begin(), all.end(), 0);
                ensure(all);
            } else {
                ensure({p});
            }
        }

        bool is_constant(int c, int excluded) const {
            double lo = std::numeric_limits<double>::infinity();
            double hi = -std::numeric_limits<double>::infinity();
            for (int seg = 0; seg < s; ++seg) {
                if (seg == excluded ||
                    segments[static_cast<std::size_t>(seg + 1)] ==
                        segments[static_cast<std::size_t>(seg)]) {
                    continue;
                }
                const std::size_t pidx =
                    static_cast<std::size_t>(seg) * static_cast<std::size_t>(p) +
                    static_cast<std::size_t>(c);
                lo = std::min(lo, minimum[pidx]);
                hi = std::max(hi, maximum[pidx]);
            }
            return !(hi > lo);
        }

        void ensure(const std::vector<int>& request) {
            std::vector<int> right;
            std::vector<bool> seen(static_cast<std::size_t>(p + 1), false);
            for (int k : request) {
                const std::size_t uk = static_cast<std::size_t>(k);
                if (!columns[uk].empty() || seen[uk]) continue;
                seen[uk] = true;
                right.push_back(k);
            }
            if (right.empty()) return;

            std::vector<int> left;
            for (int j = 0; j <= p; ++j) {
                if (columns[static_cast<std::size_t>(j)].empty()) left.push_back(j);
            }
            const int l_len = static_cast<int>(left.size());
            const int r_len = static_cast<int>(right.size());
            std::vector<std::vector<double>> results(
                static_cast<std::size_t>(s),
                std::vector<double>(static_cast<std::size_t>(l_len) *
                                        static_cast<std::size_t>(r_len),
                                    0.0));
            const bool symmetric = (r_len == l_len) && (right == left);
            math::linalg::CrossProductKernel::compute(data, n, left, right, segments, results,
                                                      symmetric);
            for (int r = 0; r < r_len; ++r) {
                const int k = right[static_cast<std::size_t>(r)];
                std::vector<std::vector<double>> col(static_cast<std::size_t>(s));
                for (int seg = 0; seg < s; ++seg) {
                    const std::size_t useg = static_cast<std::size_t>(seg);
                    std::vector<double> c(static_cast<std::size_t>(p + 1), 0.0);
                    for (int l = 0; l < l_len; ++l) {
                        c[static_cast<std::size_t>(left[static_cast<std::size_t>(l)])] =
                            results[useg][static_cast<std::size_t>(r * l_len + l)];
                    }
                    for (int j = 0; j <= p; ++j) {
                        const std::size_t uj = static_cast<std::size_t>(j);
                        if (!columns[uj].empty())
                            c[uj] = columns[uj][useg][static_cast<std::size_t>(k)];
                    }
                    col[useg] = std::move(c);
                }
                columns[static_cast<std::size_t>(k)] = std::move(col);
                ++cached_count;
            }
        }

        std::vector<double> holdout_error(int f, const PathSolver& solver, int m) const {
            const int r0 = segments[static_cast<std::size_t>(f)];
            const int len = segments[static_cast<std::size_t>(f + 1)] - r0;
            std::vector<double> error(static_cast<std::size_t>(m),
                                      std::numeric_limits<double>::quiet_NaN());
            const int limit = std::min(m, solver.path_length);
            std::vector<double> r(static_cast<std::size_t>(len));
            for (int k = 0; k < limit; ++k) {
                const std::size_t uk = static_cast<std::size_t>(k);
                double c0 = shift[static_cast<std::size_t>(p)] - solver.intercept[uk];
                for (int j = 0; j < p; ++j) {
                    c0 -= solver.beta[static_cast<std::size_t>(k * p + j)] *
                          shift[static_cast<std::size_t>(j)];
                }
                std::copy_n(data.begin() + static_cast<std::ptrdiff_t>(p * n + r0), len, r.begin());
                for (int i = 0; i < len; ++i) r[static_cast<std::size_t>(i)] += c0;
                for (int j = 0; j < p; ++j) {
                    const double b = solver.beta[static_cast<std::size_t>(k * p + j)];
                    if (b != 0.0)
                        math::linalg::CrossProductKernel::axpy(-b, data, j * n + r0, r, 0, len);
                }
                error[uk] = math::linalg::CrossProductKernel::dot(r, 0, r, 0, len) / len;
            }
            return error;
        }

        int n = 0;
        int p = 0;
        int s = 0;
        std::vector<int> segments;
        std::vector<double> data;
        std::vector<double> shift;
        std::vector<double> sum;
        std::vector<double> sum_squares;
        std::vector<double> minimum;
        std::vector<double> maximum;
        std::vector<std::vector<std::vector<double>>> columns;
        int cached_count = 0;
    };

    // Covariance-update coordinate descent along a penalty path for one training set.
    struct PathSolver {
        PathSolver(const ElasticNetRegression& m, ColumnCache& c, int excl)
            : model(m),
              cache(c),
              excluded(excl),
              p(c.p),
              ju(static_cast<std::size_t>(p), false),
              xs(static_cast<std::size_t>(p), 0.0),
              xv(static_cast<std::size_t>(p), 0.0),
              mx(static_cast<std::size_t>(p), 0.0),
              g(static_cast<std::size_t>(p), 0.0),
              a(static_cast<std::size_t>(p), 0.0),
              vp(static_cast<std::size_t>(p), 0.0),
              da(static_cast<std::size_t>(p), 0.0),
              work(static_cast<std::size_t>(p), 0.0),
              mm(static_cast<std::size_t>(p), -1),
              ia(static_cast<std::size_t>(p), 0),
              active_c(static_cast<std::size_t>(p)) {
            double nt_acc = 0.0;
            for (int seg = 0; seg < cache.s; ++seg) {
                if (seg != excluded) {
                    nt_acc += cache.segments[static_cast<std::size_t>(seg + 1)] -
                              cache.segments[static_cast<std::size_t>(seg)];
                }
            }
            nt = nt_acc;
            const bool intr = model.has_intercept_;
            const bool isd = model.standardize_;

            std::vector<double> y_col = training_column(p);
            const double sy = training_sum(p);
            my = intr ? sy / nt : 0.0;
            const double vy = training_sum_squares(p) / nt - my * my;
            if (!(vy > 0.0))
                throw std::invalid_argument(
                    "The response is constant; the Gaussian elastic net cannot be standardized.");
            ys = std::sqrt(vy);

            for (int j = 0; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                ju[uj] = !cache.is_constant(j, excluded);
                if (!ju[uj]) {
                    xs[uj] = 1.0;
                    continue;
                }
                const double sj = training_sum(j);
                const double mean = sj / nt;
                mx[uj] = intr ? mean : 0.0;
                const double ss = training_sum_squares(j) / nt;
                const double vc = ss - mean * mean;
                xs[uj] = isd ? std::sqrt(vc) : 1.0;
                xv[uj] = (ss - mx[uj] * mx[uj]) / (xs[uj] * xs[uj]);
                g[uj] = (y_col[uj] / nt - mx[uj] * my) / (xs[uj] * ys);
            }

            double pf_sum = 0.0;
            for (int j = 0; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                vp[uj] = model.penalty_factors_.has_value()
                             ? std::max(0.0, (*model.penalty_factors_)[uj])
                             : 1.0;
                pf_sum += vp[uj];
            }
            for (int j = 0; j < p; ++j) vp[static_cast<std::size_t>(j)] *= p / pf_sum;
        }

        std::vector<double> training_column(int k) const {
            const auto& col = cache.columns[static_cast<std::size_t>(k)];
            std::vector<double> t(static_cast<std::size_t>(cache.p + 1), 0.0);
            for (int seg = 0; seg < cache.s; ++seg) {
                if (seg == excluded) continue;
                const std::vector<double>& c = col[static_cast<std::size_t>(seg)];
                for (std::size_t j = 0; j < t.size(); ++j) t[j] += c[j];
            }
            return t;
        }

        double training_sum(int c) const {
            double t = 0.0;
            for (int seg = 0; seg < cache.s; ++seg) {
                if (seg != excluded) {
                    t += cache.sum[static_cast<std::size_t>(seg) *
                                       static_cast<std::size_t>(cache.p + 1) +
                                   static_cast<std::size_t>(c)];
                }
            }
            return t;
        }

        double training_sum_squares(int c) const {
            double t = 0.0;
            for (int seg = 0; seg < cache.s; ++seg) {
                if (seg != excluded) {
                    t += cache.sum_squares[static_cast<std::size_t>(seg) *
                                               static_cast<std::size_t>(cache.p + 1) +
                                           static_cast<std::size_t>(c)];
                }
            }
            return t;
        }

        void activate(int k) {
            if (cache.columns[static_cast<std::size_t>(k)].empty()) prefetch(k);
            std::vector<double> t = training_column(k);
            std::vector<double> c(static_cast<std::size_t>(p), 0.0);
            const std::size_t uk = static_cast<std::size_t>(k);
            for (int j = 0; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                if (!ju[uj]) continue;
                if (j == k) {
                    c[uj] = xv[uj];
                } else if (mm[uj] >= 0) {
                    c[uj] = active_c[static_cast<std::size_t>(mm[uj])][uk];
                } else {
                    c[uj] = (t[uj] / nt - mx[uj] * mx[uk]) / (xs[uj] * xs[uk]);
                }
            }
            active_c[static_cast<std::size_t>(nin)] = std::move(c);
            mm[uk] = nin;
            ia[static_cast<std::size_t>(nin)] = k;
            ++nin;
        }

        void prefetch(int k) {
            const int batch = std::max(16, cache.cached_count);
            std::vector<int> candidates;
            std::vector<double> score(static_cast<std::size_t>(p), 0.0);
            for (int j = 0; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                if (j != k && ju[uj] && mm[uj] < 0 && cache.columns[uj].empty()) {
                    candidates.push_back(j);
                    score[uj] = vp[uj] > 0.0 ? std::fabs(g[uj]) / vp[uj]
                                             : std::numeric_limits<double>::infinity();
                }
            }
            std::sort(candidates.begin(), candidates.end(), [&](int x_idx, int y_idx) {
                const int cmp = compare_double_total(score[static_cast<std::size_t>(y_idx)],
                                                     score[static_cast<std::size_t>(x_idx)]);
                if (cmp != 0) return cmp < 0;
                return x_idx < y_idx;
            });
            std::vector<int> request;
            const int take = std::min(batch - 1, static_cast<int>(candidates.size()));
            request.reserve(static_cast<std::size_t>(1 + take));
            request.push_back(k);
            for (int i = 0; i < take; ++i) request.push_back(candidates[static_cast<std::size_t>(i)]);
            cache.ensure(request);
        }

        double update(int k, double ab, double dem) {
            const std::size_t uk = static_cast<std::size_t>(k);
            const double ak = a[uk];
            const double u = g[uk] + ak * xv[uk];
            const double v = std::fabs(u) - vp[uk] * ab;
            double anew = 0.0;
            if (v > 0.0)
                anew = clamp((u >= 0.0 ? v : -v) / (xv[uk] + vp[uk] * dem), -kBig, kBig);
            a[uk] = anew;
            return anew - ak;
        }

        bool full_sweep(double ab, double dem) {
            ++passes;
            dlx = 0.0;
            for (int k = 0; k < p; ++k) {
                const std::size_t uk = static_cast<std::size_t>(k);
                if (!ju[uk]) continue;
                const double ak = a[uk];
                const double del = update(k, ab, dem);
                if (a[uk] == ak) continue;
                if (mm[uk] < 0) activate(k);
                dlx = std::max(dlx, xv[uk] * del * del);
                rsq_state += del * (2.0 * g[uk] - del * xv[uk]);
                math::linalg::CrossProductKernel::axpy(
                    -del, active_c[static_cast<std::size_t>(mm[uk])], 0, g, 0, p);
            }
            return dlx < model.tolerance_;
        }

        // Returns false if max_iterations is exceeded.
        bool partial_fit(double ab, double dem) {
            warm = true;
            for (int l = 0; l < nin; ++l)
                da[static_cast<std::size_t>(l)] =
                    a[static_cast<std::size_t>(ia[static_cast<std::size_t>(l)])];
            while (true) {
                ++passes;
                dlx = 0.0;
                for (int l = 0; l < nin; ++l) {
                    const std::size_t ul = static_cast<std::size_t>(l);
                    const int k = ia[ul];
                    const std::size_t uk = static_cast<std::size_t>(k);
                    const double ak = a[uk];
                    const double del = update(k, ab, dem);
                    if (a[uk] == ak) continue;
                    dlx = std::max(dlx, xv[uk] * del * del);
                    rsq_state += del * (2.0 * g[uk] - del * xv[uk]);
                    const std::vector<double>& c = active_c[ul];
                    for (int i = 0; i < nin; ++i) {
                        const std::size_t ui =
                            static_cast<std::size_t>(ia[static_cast<std::size_t>(i)]);
                        g[ui] -= c[ui] * del;
                    }
                }
                if (dlx < model.tolerance_) break;
                if (passes > model.max_iterations_) return false;
            }
            for (int l = 0; l < nin; ++l) {
                const std::size_t ul = static_cast<std::size_t>(l);
                da[ul] -= a[static_cast<std::size_t>(ia[ul])];
            }
            std::fill(work.begin(), work.end(), 0.0);
            for (int l = 0; l < nin; ++l) {
                const std::size_t ul = static_cast<std::size_t>(l);
                if (da[ul] != 0.0)
                    math::linalg::CrossProductKernel::axpy(da[ul], active_c[ul], 0, work, 0, p);
            }
            for (int j = 0; j < p; ++j) {
                const std::size_t uj = static_cast<std::size_t>(j);
                if (mm[uj] < 0) g[uj] += work[uj];
            }
            return true;
        }

        // Returns false if max_iterations is exceeded.
        bool fit_point(double ab, double dem) {
            if (warm && !partial_fit(ab, dem)) return false;
            while (true) {
                if (full_sweep(ab, dem)) return true;
                if (passes > model.max_iterations_) return false;
                if (!partial_fit(ab, dem)) return false;
            }
        }

        void run(const std::vector<double>* user_lams) {
            const double beta_mix = model.alpha_;
            const double omb = 1.0 - beta_mix;
            const bool is_user = (user_lams != nullptr);
            const int nlam = is_user ? static_cast<int>(user_lams->size()) : model.number_of_lambdas_;
            double alf = 1.0;
            if (!is_user) {
                const double ratio = std::isnan(model.lambda_min_ratio_)
                                         ? (cache.n < p ? 1e-2 : 1e-4)
                                         : model.lambda_min_ratio_;
                alf = std::pow(std::max(kMinimumRatio, ratio), 1.0 / (nlam - 1.0));
            }
            lambda.assign(static_cast<std::size_t>(nlam), 0.0);
            intercept.assign(static_cast<std::size_t>(nlam), 0.0);
            rsq.assign(static_cast<std::size_t>(nlam), 0.0);
            beta.assign(static_cast<std::size_t>(nlam) * static_cast<std::size_t>(p), 0.0);
            const int mnl = std::min(kMinimumPathLength, nlam);
            double alm = 0.0;
            for (int m = 0; m < nlam; ++m) {
                double alm0 = alm;
                if (is_user) {
                    alm = (*user_lams)[static_cast<std::size_t>(m)] / ys;
                } else if (m > 1) {
                    alm *= alf;
                } else if (m == 0) {
                    alm = kBig;
                } else {
                    alm0 = 0.0;
                    for (int j = 0; j < p; ++j) {
                        const std::size_t uj = static_cast<std::size_t>(j);
                        if (ju[uj] && vp[uj] > 0.0) alm0 = std::max(alm0, std::fabs(g[uj]) / vp[uj]);
                    }
                    alm0 /= std::max(beta_mix, 1e-3);
                    alm = alm0 * alf;
                }
                const double rsq0 = rsq_state;
                if (!fit_point(alm * beta_mix, alm * omb)) {
                    converged = false;
                    break;
                }

                // Store the point on the original scale.
                double b0 = cache.shift[static_cast<std::size_t>(p)] + my;
                for (int l = 0; l < nin; ++l) {
                    const int k = ia[static_cast<std::size_t>(l)];
                    const std::size_t uk = static_cast<std::size_t>(k);
                    const double b = a[uk] * ys / xs[uk];
                    beta[static_cast<std::size_t>(m * p + k)] = b;
                    b0 -= b * (cache.shift[uk] + mx[uk]);
                }
                const std::size_t um = static_cast<std::size_t>(m);
                intercept[um] = model.has_intercept_ ? b0 : 0.0;
                lambda[um] = alm * ys;
                rsq[um] = rsq_state;
                path_length = m + 1;

                if (path_length < mnl || is_user) continue;
                const double change = (rsq_state == 0.0)
                                          ? std::numeric_limits<double>::infinity()
                                          : (rsq_state - rsq0) / rsq_state;
                if (change < kMinimumDevianceChange || rsq_state > kMaximumDevianceRatio) break;
            }
            if (!is_user && path_length > 0 && path_length < 3) {
                double lmax = 0.0;
                for (int j = 0; j < p; ++j) {
                    const std::size_t uj = static_cast<std::size_t>(j);
                    if (ju[uj] && vp[uj] > 0.0) lmax = std::max(lmax, std::fabs(g[uj]) / vp[uj]);
                }
                lambda[0] =
                    path_length > 1 ? lambda[1] / alf : lmax / std::max(beta_mix, 1e-3) * ys;
            }
        }

        const ElasticNetRegression& model;
        ColumnCache& cache;
        int excluded = -1;
        int p = 0;
        double nt = 0.0;
        double my = 0.0;
        double ys = 0.0;
        std::vector<bool> ju;
        std::vector<double> xs, xv, mx, g, a, vp, da, work;
        std::vector<int> mm, ia;
        std::vector<std::vector<double>> active_c;
        int nin = 0;
        double rsq_state = 0.0;
        double dlx = 0.0;
        bool warm = false;

        int path_length = 0;
        int passes = 0;
        bool converged = true;
        std::vector<double> lambda;
        std::vector<double> intercept;
        std::vector<double> rsq;
        std::vector<double> beta;
    };

    math::linalg::Matrix x_;
    std::vector<double> y_;
    double alpha_ = 1.0;
    int number_of_lambdas_ = 100;
    double lambda_min_ratio_ = std::numeric_limits<double>::quiet_NaN();
    std::optional<std::vector<double>> user_lambdas_;
    bool standardize_ = true;
    bool has_intercept_ = true;
    double tolerance_ = 1e-7;
    int max_iterations_ = 100000;
    std::optional<std::vector<double>> penalty_factors_;

    bool is_fitted_ = false;
    bool converged_ = false;
    int iterations_ = 0;
    std::vector<double> lambdas_;
    std::vector<double> intercepts_;
    math::linalg::Matrix coefficients_{0, 0};
    std::vector<double> deviance_ratio_;
    std::vector<int> nonzero_count_;

    bool is_cross_validated_ = false;
    std::vector<int> fold_ids_;
    std::vector<double> cross_validation_error_;
    std::vector<double> cross_validation_standard_error_;
    int lambda_min_index_ = -1;
    int lambda_one_standard_error_index_ = -1;
};

}  // namespace corehydro::numerics::machine_learning
