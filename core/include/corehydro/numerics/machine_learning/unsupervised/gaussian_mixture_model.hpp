// ported from: Numerics/Machine Learning/Unsupervised/GaussianMixtureModel.cs @ f97fb00
//
// Gaussian mixture model fitted by EM, initialized from k-means. Generalizes k-means clustering
// by carrying a full covariance per component rather than only a center.
//
// Reference (upstream's): https://en.wikipedia.org/wiki/EM_algorithm_and_GMM_model
//
// Six transcription notes, each on something a "cleanup" would silently change:
//
// 1. `oldLogLH` STARTS AT `double.MinValue`, not negative infinity, and the convergence test is
//    `Math.Abs((oldLogLH - newLogLH) / oldLogLH) < Tolerance`. With `lowest()` the first
//    iteration's ratio is essentially 1 and the test cannot fire; with `-infinity` the expression
//    would be `inf / -inf = NaN`, every comparison would be false, and the loop would run to
//    `MaxIterations` every time. Use `std::numeric_limits<double>::lowest()`.
// 2. `LogLikelihood` records every E-step, including the last iteration of a capped run.
// 3. The positive-definite covariance repair is assigned back to the component covariance.
// 4. The E-step's argmax that sets `Labels[i]` runs over the UNNORMALIZED log values with `idx`
//    seeded at -1 and a strict `>`, so an all-NaN row would leave a label of -1, and ties go to
//    the lowest component index. The normalization then OVERWRITES `LikelihoodMatrix` in place
//    with the responsibilities the M-step reads.
// 5. Both the initialization and the M-step floor each covariance diagonal at `1e-6 * colVar`,
//    where `colVar` is the POPULATION variance of the whole column, computed once per fit in
//    `column_variances()` and reused by every component. In `m_step()`, all `means_[k][d]` are
//    updated BEFORE computing `sigmas_[k](d, j)` (Bishop 2006, Section 9.2.2).
// 6. `Sigmas[k]` starts as an all-zero `Matrix(Dimension)` and the initialization only fills it
//    when the k-means cluster has MORE THAN ONE member, so a singleton cluster reaches the first
//    E-step carrying only the floored diagonal.
//
// The `float[]` constructor overload is not ported, for the same reason as in k_means.hpp.
#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/machine_learning/unsupervised/k_means.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/matrix_regularization.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

class GaussianMixtureModel {
   public:
    // Creates a new Gaussian mixture model over a single predictor column.
    GaussianMixtureModel(const std::vector<double>& x, int k)
        : GaussianMixtureModel(math::linalg::Matrix(x), k) {}

    // Creates a new Gaussian mixture model.
    GaussianMixtureModel(const math::linalg::Matrix& x, int k)
        : k_(k), x_(x), dimension_(x.number_of_columns()) {
        if (k < 1 || k > x.number_of_rows())
            throw std::out_of_range("k must be between 1 and the number of observations.");
        means_.assign(static_cast<std::size_t>(k),
                      std::vector<double>(static_cast<std::size_t>(dimension_), 0.0));
        sigmas_.assign(static_cast<std::size_t>(k), math::linalg::Matrix(dimension_));
        labels_.assign(static_cast<std::size_t>(x.number_of_rows()), 0);
    }

    // The number of clusters.
    int k() const { return k_; }

    // The matrix of predictor values.
    const math::linalg::Matrix& x() const { return x_; }

    // The dimensionality (number of features) of the data space.
    int dimension() const { return dimension_; }

    // The cluster means, k rows by `dimension` columns.
    const std::vector<std::vector<double>>& means() const { return means_; }

    // The cluster covariance matrices, one per component.
    const std::vector<math::linalg::Matrix>& sigmas() const { return sigmas_; }

    // The cluster label assigned to each data point.
    const std::vector<int>& labels() const { return labels_; }

    // The mixing weights.
    const std::vector<double>& weights() const { return weights_; }

    // The responsibility of each data point (row) for each cluster (column), after the last
    // E-step's normalization.
    const std::vector<std::vector<double>>& likelihood_matrix() const {
        return likelihood_matrix_;
    }

    // The full normalized total log-likelihood from the latest E-step.
    double log_likelihood() const { return log_likelihood_; }

    // The maximum iterations in the clustering algorithm. Default = 1,000.
    int max_iterations() const { return max_iterations_; }
    void set_max_iterations(int value) { max_iterations_ = value; }

    // The relative tolerance for convergence. Default = 1E-8.
    double tolerance() const { return tolerance_; }
    void set_tolerance(double value) { tolerance_ = value; }

    // The number of iterations required to find the clusters.
    int iterations() const { return iterations_; }

    // Estimates the Gaussian mixture model. A `seed` of zero or less clock-seeds the generator.
    void train(int seed = -1, bool k_means_plus_plus = true) {
        // 1. Initialize clusters from k-means.
        KMeans k_means(x_, k_);
        k_means.train(seed, k_means_plus_plus);
        means_ = k_means.means();

        // Give equal weight to each cluster and initialize the covariance matrix from cluster
        // data variance. Using actual data variance (instead of a tiny constant like 1e-10)
        // prevents the first E-step from computing likelihoods from near-degenerate Gaussians,
        // which can cause numerical overflow or underflow.
        weights_.assign(static_cast<std::size_t>(k_), 0.0);
        likelihood_matrix_.assign(static_cast<std::size_t>(x_.number_of_rows()),
                                  std::vector<double>(static_cast<std::size_t>(k_), 0.0));
        sigmas_.assign(static_cast<std::size_t>(k_), math::linalg::Matrix(dimension_));
        column_variances_ = column_variances();
        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            weights_[ks] = 1.0 / k_;
            sigmas_[ks] = math::linalg::Matrix(dimension_);

            // Compute within-cluster covariance from the k-means labels.
            int cluster_count = 0;
            for (int i = 0; i < x_.number_of_rows(); i++)
                if (k_means.labels()[static_cast<std::size_t>(i)] == k) cluster_count++;

            if (cluster_count > 1) {
                for (int d = 0; d < dimension_; d++) {
                    for (int j = 0; j < dimension_; j++) {
                        double sum = 0;
                        for (int i = 0; i < x_.number_of_rows(); i++) {
                            if (k_means.labels()[static_cast<std::size_t>(i)] == k) {
                                volatile double prod =
                                    (x_(i, d) - means_[ks][static_cast<std::size_t>(d)]) *
                                    (x_(i, j) - means_[ks][static_cast<std::size_t>(j)]);
                                sum += prod;
                            }
                        }
                        sigmas_[ks](d, j) = sum / cluster_count;
                    }
                }
            }

            // Ensure positive-definite: floor the diagonal at a fraction of the overall data
            // variance (see transcription note 5).
            for (int d = 0; d < dimension_; d++)
                sigmas_[ks](d, d) =
                    std::max(sigmas_[ks](d, d), 1e-6 * column_variances_[static_cast<std::size_t>(d)]);
        }

        // 2. Optimize clusters.
        double old_log_lh = std::numeric_limits<double>::lowest();
        double new_log_lh = std::numeric_limits<double>::lowest();
        for (iterations_ = 1; iterations_ <= max_iterations_; iterations_++) {
            // Perform the expectation step and retain every evaluated value.
            new_log_lh = e_step();
            log_likelihood_ = new_log_lh;

            // Check convergence (see transcription note 1).
            if (std::fabs((old_log_lh - new_log_lh) / old_log_lh) < tolerance_) {
                break;
            }

            // Perform the maximization step.
            m_step();

            // Update log-likelihood state.
            old_log_lh = new_log_lh;
        }
    }

   private:
    // The expectation step. Returns the log-likelihood.
    double e_step() {
        int n = x_.number_of_rows();
        std::vector<double> log_det(static_cast<std::size_t>(k_), 0.0);
        std::vector<math::linalg::CholeskyDecomposition> factors;
        factors.reserve(static_cast<std::size_t>(k_));
        std::vector<double> log_weights(static_cast<std::size_t>(k_), 0.0);

        // Decompose each covariance once.
        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            try {
                factors.emplace_back(sigmas_[ks]);
            } catch (const std::exception& e) {
                throw std::runtime_error("Gaussian mixture component " +
                                         std::to_string(k + 1) +
                                         " covariance could not be factorized: " + e.what());
            }
            log_det[ks] = factors[ks].log_determinant();
            log_weights[ks] = std::log(weights_[ks]);
        }

        double log_lh = 0.0;
        math::linalg::Vector residual(dimension_);
        for (int i = 0; i < n; i++) {
            std::size_t is = static_cast<std::size_t>(i);
            for (int k = 0; k < k_; k++) {
                std::size_t ks = static_cast<std::size_t>(k);
                for (int d = 0; d < dimension_; d++)
                    residual[d] = x_(i, d) - means_[ks][static_cast<std::size_t>(d)];
                math::linalg::Vector v = factors[ks].forward(residual);
                double sum = 0.0;
                for (int d = 0; d < dimension_; d++) {
                    volatile double sq = sqr(v[d]);
                    sum += sq;
                }
                likelihood_matrix_[is][ks] = -0.5 * (sum + log_det[ks]) + log_weights[ks];
            }

            // Get the maximum likelihood and its index (see transcription note 4).
            double max = std::numeric_limits<double>::lowest();
            int idx = -1;
            for (int k = 0; k < k_; k++) {
                if (likelihood_matrix_[is][static_cast<std::size_t>(k)] > max) {
                    max = likelihood_matrix_[is][static_cast<std::size_t>(k)];
                    idx = k;
                }
            }
            // Update labels given the likelihoods.
            labels_[is] = idx;

            // log-sum-exp trick begins here.
            double total = 0.0;
            for (int k = 0; k < k_; k++)
                total += std::exp(likelihood_matrix_[is][static_cast<std::size_t>(k)] - max);
            double tmp = max + std::log(total);
            for (int k = 0; k < k_; k++)
                likelihood_matrix_[is][static_cast<std::size_t>(k)] =
                    std::exp(likelihood_matrix_[is][static_cast<std::size_t>(k)] - tmp);
            log_lh += tmp;
        }
        return log_lh - 0.5 * dimension_ * n * std::log(2.0 * corehydro::numerics::kPi);
    }

    // Returns the population variance of each column of `x_`, used to floor the component
    // covariance diagonals.
    std::vector<double> column_variances() const {
        int n = x_.number_of_rows();
        std::vector<double> result(static_cast<std::size_t>(dimension_), 0.0);
        for (int d = 0; d < dimension_; d++) {
            double col_var = 0.0;
            double col_mean = 0.0;
            for (int i = 0; i < n; i++) col_mean += x_(i, d);
            col_mean /= n;
            for (int i = 0; i < n; i++) col_var += (x_(i, d) - col_mean) * (x_(i, d) - col_mean);
            col_var /= n;
            result[static_cast<std::size_t>(d)] = col_var;
        }
        return result;
    }

    // The maximization step. Updates ALL means_[k][d] before computing sigmas_[k](d, j),
    // matching Bishop (2006), Section 9.2.2 and GaussianMixtureModel.cs @ f97fb00.
    void m_step() {
        const std::vector<double>& col_var =
            column_variances_.empty() ? (column_variances_ = column_variances()) : column_variances_;
        int n = x_.number_of_rows();
        std::vector<double> wgts(static_cast<std::size_t>(k_), 0.0);
        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            double wgt = 0.0;
            for (int i = 0; i < n; i++) wgt += likelihood_matrix_[static_cast<std::size_t>(i)][ks];
            wgts[ks] = wgt;
            weights_[ks] = wgt / n;
        }

        // Compute all centroids first.
        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            double wgt = wgts[ks];
            // A component with no responsibility keeps its previous parameters; updating it would
            // divide by zero and spread NaN through the model.
            if (wgt <= 0.0) continue;
            for (int d = 0; d < dimension_; d++) {
                double sum = 0.0;
                for (int i = 0; i < n; i++) {
                    volatile double prod = likelihood_matrix_[static_cast<std::size_t>(i)][ks] *
                                           x_(i, d);
                    sum += prod;
                }
                means_[ks][static_cast<std::size_t>(d)] = sum / wgt;
            }
        }

        // Compute all covariances using the updated centroids.
        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            double wgt = wgts[ks];
            if (wgt <= 0.0) continue;
            for (int d = 0; d < dimension_; d++) {
                double mean_d = means_[ks][static_cast<std::size_t>(d)];
                for (int j = 0; j < dimension_; j++) {
                    double mean_j = means_[ks][static_cast<std::size_t>(j)];
                    double sum = 0.0;
                    for (int i = 0; i < n; i++) {
                        volatile double prod =
                            likelihood_matrix_[static_cast<std::size_t>(i)][ks] *
                            (x_(i, d) - mean_d) * (x_(i, j) - mean_j);
                        sum += prod;
                    }
                    sigmas_[ks](d, j) = sum / wgt;
                }
            }
        }

        for (int k = 0; k < k_; k++) {
            std::size_t ks = static_cast<std::size_t>(k);
            if (wgts[ks] <= 0.0) continue;

            // Floor the diagonal at a fraction of the overall data variance to prevent component
            // collapse. When a component captures very few points, its covariance can become
            // singular, causing Cholesky decomposition in the E-step to fail. This mirrors
            // sklearn's reg_covar parameter.
            for (int d = 0; d < dimension_; d++)
                sigmas_[ks](d, d) =
                    std::max(sigmas_[ks](d, d), 1e-6 * col_var[static_cast<std::size_t>(d)]);

            sigmas_[ks] =
                math::linalg::MatrixRegularization::make_symmetric_positive_definite(sigmas_[ks]);
        }
    }

    int k_;
    math::linalg::Matrix x_;
    int dimension_;
    std::vector<std::vector<double>> means_;
    std::vector<math::linalg::Matrix> sigmas_;
    std::vector<int> labels_;
    std::vector<double> weights_;
    std::vector<std::vector<double>> likelihood_matrix_;
    std::vector<double> column_variances_;
    double log_likelihood_ = 0.0;
    int max_iterations_ = 1000;
    double tolerance_ = 1e-8;
    int iterations_ = 0;
};

}  // namespace corehydro::numerics::machine_learning
