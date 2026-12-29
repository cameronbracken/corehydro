// ported from: Numerics/Machine Learning/Unsupervised/PrincipalComponentAnalysis.cs @ f97fb00
//
// Principal component analysis (PCA) on the sample covariance or sample correlation basis.
//
// Forms S directly from the first-row-shifted row-major data via CrossProductKernel::row_major_gram,
// corrects for the column means as S = (sum x_tilde x_tilde^T - n * d * d^T) / (n - 1), and
// decomposes S by Householder tridiagonalization and implicit QL via
// EigenValueDecomposition::decompose_tridiagonal.
//
// Sign convention (matching scikit-learn PCA and C# PrincipalComponentAnalysis): each principal
// axis is oriented so that its element with the largest absolute value is positive (the first
// such element on ties).
//
// References:
//   Jolliffe, I. T. (2002). Principal Component Analysis, 2nd ed. Springer, New York.
//   Wilkinson, J. H., and Reinsch, C. (1971). Handbook for Automatic Computation, Volume II:
//   Linear Algebra. Springer, Berlin.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"
#include "corehydro/numerics/math/linalg/eigenvalue_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

// The basis on which principal components are computed.
enum class PrincipalComponentBasis {
    // Components of the sample covariance matrix. The data are centered but not scaled.
    Covariance,

    // Components of the sample correlation matrix. The data are centered and scaled to unit
    // sample standard deviation (n - 1 divisor).
    Correlation
};

class PrincipalComponentAnalysis {
   public:
    // Creates a new principal component analysis over an n-by-p data matrix (observations in rows,
    // variables in columns). `number_of_components <= 0` retains min(n, p) components.
    explicit PrincipalComponentAnalysis(
        const math::linalg::Matrix& x,
        PrincipalComponentBasis basis = PrincipalComponentBasis::Covariance,
        int number_of_components = 0)
        : number_of_samples_(x.number_of_rows()),
          number_of_features_(x.number_of_columns()),
          basis_(basis) {
        if (number_of_samples_ < 2)
            throw std::invalid_argument("There must be at least two rows of data.");
        if (number_of_features_ < 1)
            throw std::invalid_argument("There must be at least one column of data.");
        int max_components = std::min(number_of_samples_, number_of_features_);
        if (number_of_components > max_components)
            throw std::out_of_range("The number of components cannot exceed min(n, p).");
        number_of_components_ = number_of_components <= 0 ? max_components : number_of_components;
        data_.resize(static_cast<std::size_t>(number_of_samples_) *
                     static_cast<std::size_t>(number_of_features_));
        for (int r = 0; r < number_of_samples_; ++r) {
            const std::size_t row_off =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(number_of_features_);
            for (int c = 0; c < number_of_features_; ++c)
                data_[row_off + static_cast<std::size_t>(c)] = x(r, c);
        }
    }

    // The number of observations (rows), n.
    int number_of_samples() const { return number_of_samples_; }

    // The number of variables (columns), p.
    int number_of_features() const { return number_of_features_; }

    // The number of retained components, k.
    int number_of_components() const { return number_of_components_; }

    // The covariance or correlation basis.
    PrincipalComponentBasis basis() const { return basis_; }

    // Determines whether the analysis has been trained.
    bool is_trained() const { return is_trained_; }

    // The column means of the training data, of length p.
    const std::vector<double>& means() const { return means_; }

    // The column scales applied after centering, of length p: sample standard deviations (n - 1
    // divisor) on the correlation basis, and ones on the covariance basis.
    const std::vector<double>& scales() const { return scales_; }

    // The k-by-p matrix of principal axes. Row i is the unit-length direction of component i.
    const math::linalg::Matrix& components() const { return components_; }

    // The p-by-k matrix of loadings, L(j, i) = V(j, i) * sqrt(lambda_i).
    const math::linalg::Matrix& loadings() const { return loadings_; }

    // The variance explained by each retained component, lambda_1 >= ... >= lambda_k (n - 1
    // divisor).
    const std::vector<double>& explained_variance() const { return explained_variance_; }

    // The fraction of total variance explained by each retained component.
    const std::vector<double>& explained_variance_ratio() const {
        return explained_variance_ratio_;
    }

    // The cumulative fraction of total variance explained by the first i + 1 components.
    const std::vector<double>& cumulative_explained_variance_ratio() const {
        return cumulative_explained_variance_ratio_;
    }

    // The singular values of the centered (and scaled) data matrix, sqrt((n - 1) * lambda_i).
    const std::vector<double>& singular_values() const { return singular_values_; }

    // The total variance (trace of the covariance or correlation matrix).
    double total_variance() const { return total_variance_; }

    // The n-by-k matrix of component scores of the training data (computed lazily on first
    // access).
    const math::linalg::Matrix& scores() const {
        if (!is_trained_) throw std::runtime_error("The analysis must be trained first.");
        if (!scores_.has_value()) {
            scores_ = transform_flat(data_, number_of_samples_);
        }
        return *scores_;
    }

    // Computes the principal components of the data.
    void train() {
        const int n = number_of_samples_;
        const int p = number_of_features_;
        const int k = number_of_components_;
        const std::size_t up = static_cast<std::size_t>(p);
        const bool scale = (basis_ == PrincipalComponentBasis::Correlation);

        // Cross product of the data shifted by their first row, with column sums of shifted data.
        std::vector<double> shifts(up);
        for (int c = 0; c < p; ++c) shifts[static_cast<std::size_t>(c)] = data_[static_cast<std::size_t>(c)];
        std::vector<double> sums(up, 0.0);
        std::vector<double> s(up * up, 0.0);
        math::linalg::CrossProductKernel::row_major_gram(data_, n, p, shifts, sums, s);
        for (int c = 0; c < p; ++c) {
            if (!is_finite(sums[static_cast<std::size_t>(c)]))
                throw std::invalid_argument("The data must be finite.");
        }

        // Covariance corrected for the column means: S_ab = (sum x_tilde_a x_tilde_b - n*d_a*d_b) / (n - 1).
        std::vector<double> means(up, 0.0);
        std::vector<double> d(up, 0.0);
        for (int c = 0; c < p; ++c) {
            std::size_t uc = static_cast<std::size_t>(c);
            d[uc] = sums[uc] / n;
            means[uc] = shifts[uc] + d[uc];
        }
        // Form each entry once from the lower triangle and mirror so S is exactly symmetric.
        for (int a = 0; a < p; ++a) {
            std::size_t ua = static_cast<std::size_t>(a);
            for (int b = 0; b <= a; ++b) {
                std::size_t ub = static_cast<std::size_t>(b);
                // Prevent FMA contraction of (S - n * d_a * d_b) to preserve C# bit parity.
                volatile double corr = static_cast<double>(n) * d[ua] * d[ub];
                double v = (s[ua * up + ub] - corr) / (n - 1);
                s[ua * up + ub] = v;
                s[ub * up + ua] = v;
            }
        }

        std::vector<double> scales(up, 1.0);
        if (scale) {
            for (int c = 0; c < p; ++c) {
                std::size_t uc = static_cast<std::size_t>(c);
                double v = s[uc * up + uc];
                if (!(v > 0.0))
                    throw std::invalid_argument(
                        "A constant column cannot be scaled to unit variance on the correlation "
                        "basis.");
                scales[uc] = std::sqrt(v);
            }
            for (int a = 0; a < p; ++a) {
                std::size_t ua = static_cast<std::size_t>(a);
                for (int b = 0; b < p; ++b) {
                    std::size_t ub = static_cast<std::size_t>(b);
                    s[ua * up + ub] = (a == b) ? 1.0 : s[ua * up + ub] / (scales[ua] * scales[ub]);
                }
            }
        }

        double total = 0.0;
        for (int a = 0; a < p; ++a) {
            std::size_t ua = static_cast<std::size_t>(a);
            total += s[ua * up + ua];
        }

        std::vector<double> eigenvalues;
        std::vector<double> axes;
        math::linalg::EigenValueDecomposition::decompose_tridiagonal(s, p, eigenvalues, axes);

        components_ = math::linalg::Matrix(k, p);
        loadings_ = math::linalg::Matrix(p, k);
        explained_variance_.assign(static_cast<std::size_t>(k), 0.0);
        explained_variance_ratio_.assign(static_cast<std::size_t>(k), 0.0);
        cumulative_explained_variance_ratio_.assign(static_cast<std::size_t>(k), 0.0);
        singular_values_.assign(static_cast<std::size_t>(k), 0.0);
        double cumulative = 0.0;
        for (int i = 0; i < k; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            std::size_t o = ui * up;
            int imax = 0;
            double amax = -1.0;
            for (int j = 0; j < p; ++j) {
                double a = std::fabs(axes[o + static_cast<std::size_t>(j)]);
                if (a > amax) {
                    amax = a;
                    imax = j;
                }
            }
            double sign = axes[o + static_cast<std::size_t>(imax)] < 0.0 ? -1.0 : 1.0;
            // Round-off can leave eigenvalues of a singular matrix slightly negative.
            double lambda = std::max(0.0, eigenvalues[ui]);
            double root = std::sqrt(lambda);
            for (int j = 0; j < p; ++j) {
                double v = sign * axes[o + static_cast<std::size_t>(j)];
                components_(i, j) = v;
                loadings_(j, i) = v * root;
            }
            explained_variance_[ui] = lambda;
            explained_variance_ratio_[ui] = total > 0.0 ? lambda / total : 0.0;
            cumulative += explained_variance_ratio_[ui];
            cumulative_explained_variance_ratio_[ui] = cumulative;
            singular_values_[ui] = std::sqrt(lambda * (n - 1));
        }

        means_ = std::move(means);
        scales_ = std::move(scales);
        total_variance_ = total;
        scores_.reset();
        is_trained_ = true;
    }

    // Projects an m-by-p matrix of observations onto the retained principal components (m-by-k).
    math::linalg::Matrix transform(const math::linalg::Matrix& x) const {
        if (!is_trained_) throw std::runtime_error("The analysis must be trained first.");
        const int m = x.number_of_rows();
        const int p = number_of_features_;
        if (x.number_of_columns() != p)
            throw std::invalid_argument("The number of columns must equal the number of features.");
        std::vector<double> flat(static_cast<std::size_t>(m) * static_cast<std::size_t>(p));
        for (int r = 0; r < m; ++r) {
            const std::size_t off =
                static_cast<std::size_t>(r) * static_cast<std::size_t>(p);
            for (int c = 0; c < p; ++c) flat[off + static_cast<std::size_t>(c)] = x(r, c);
        }
        return transform_flat(flat, m);
    }

    // Projects a single observation of length p onto the k retained principal components.
    std::vector<double> transform(const std::vector<double>& x) const {
        if (!is_trained_) throw std::runtime_error("The analysis must be trained first.");
        if (static_cast<int>(x.size()) != number_of_features_)
            throw std::invalid_argument("The number of columns must equal the number of features.");
        math::linalg::Matrix t = transform_flat(x, 1);
        std::vector<double> result(static_cast<std::size_t>(number_of_components_));
        for (int i = 0; i < number_of_components_; ++i)
            result[static_cast<std::size_t>(i)] = t(0, i);
        return result;
    }

    // Maps an m-by-k matrix of component scores back to the original variable space (m-by-p):
    // X_hat = T * V_k^T * diag(scales) + means.
    math::linalg::Matrix inverse_transform(const math::linalg::Matrix& scores) const {
        if (!is_trained_) throw std::runtime_error("The analysis must be trained first.");
        const int m = scores.number_of_rows();
        const int p = number_of_features_;
        const int k = number_of_components_;
        if (scores.number_of_columns() != k)
            throw std::invalid_argument(
                "The number of columns must equal the number of components.");
        math::linalg::Matrix result(m, p);
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < p; ++j) {
                double s = 0.0;
                for (int i = 0; i < k; ++i) s += scores(r, i) * components_(i, j);
                result(r, j) =
                    s * scales_[static_cast<std::size_t>(j)] + means_[static_cast<std::size_t>(j)];
            }
        }
        return result;
    }

    // Maps a single vector of k component scores back to the original p-dimensional space.
    std::vector<double> inverse_transform(const std::vector<double>& scores) const {
        if (!is_trained_) throw std::runtime_error("The analysis must be trained first.");
        const int p = number_of_features_;
        const int k = number_of_components_;
        if (static_cast<int>(scores.size()) != k)
            throw std::invalid_argument(
                "The number of columns must equal the number of components.");
        std::vector<double> result(static_cast<std::size_t>(p), 0.0);
        for (int j = 0; j < p; ++j) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += scores[static_cast<std::size_t>(i)] * components_(i, j);
            result[static_cast<std::size_t>(j)] =
                s * scales_[static_cast<std::size_t>(j)] + means_[static_cast<std::size_t>(j)];
        }
        return result;
    }

   private:
    math::linalg::Matrix transform_flat(const std::vector<double>& x, int m) const {
        const int p = number_of_features_;
        const int k = number_of_components_;
        std::vector<double> axes(static_cast<std::size_t>(k) * static_cast<std::size_t>(p));
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < p; ++j) {
                axes[static_cast<std::size_t>(i * p + j)] =
                    components_(i, j) / scales_[static_cast<std::size_t>(j)];
            }
        }
        math::linalg::Matrix result(m, k);
        std::vector<double> row(static_cast<std::size_t>(p));
        for (int r = 0; r < m; ++r) {
            const std::size_t off = static_cast<std::size_t>(r) * static_cast<std::size_t>(p);
            for (int j = 0; j < p; ++j)
                row[static_cast<std::size_t>(j)] =
                    x[off + static_cast<std::size_t>(j)] - means_[static_cast<std::size_t>(j)];
            for (int i = 0; i < k; ++i)
                result(r, i) = math::linalg::CrossProductKernel::dot(row, 0, axes, i * p, p);
        }
        return result;
    }

    int number_of_samples_ = 0;
    int number_of_features_ = 0;
    int number_of_components_ = 0;
    PrincipalComponentBasis basis_ = PrincipalComponentBasis::Covariance;
    std::vector<double> data_;
    bool is_trained_ = false;
    std::vector<double> means_;
    std::vector<double> scales_;
    math::linalg::Matrix components_{0, 0};
    math::linalg::Matrix loadings_{0, 0};
    std::vector<double> explained_variance_;
    std::vector<double> explained_variance_ratio_;
    std::vector<double> cumulative_explained_variance_ratio_;
    std::vector<double> singular_values_;
    double total_variance_ = 0.0;
    mutable std::optional<math::linalg::Matrix> scores_;
};

}  // namespace corehydro::numerics::machine_learning
