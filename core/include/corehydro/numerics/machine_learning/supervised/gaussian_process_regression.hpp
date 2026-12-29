// ported from: Numerics/Machine Learning/Supervised/GaussianProcessRegression.cs @ f97fb00
//
// Exact Gaussian process regression with stationary covariance functions (SquaredExponential,
// Matern32, Matern52, Exponential; plus internal Spherical for Kriging) and GLS mean functions
// (Zero, Constant, Linear).
//
// Hyperparameters are estimated by maximizing the (concentrated/profiled where applicable) log
// marginal likelihood using L-BFGS-B with analytic gradients and optional seeded MersenneTwister
// restarts. Covariance factorization uses CholeskyKernel with CholeskyDecomposition::try_cholesky
// diagonal-jitter fallback. Leave-one-out cross-validation uses Dubrule's (1983) closed form.
//
// Serial C++17 port matching the C# formulas, chunked gradient summation order, and PRNG draw
// sequence without Parallel.For or .NET SIMD intrinsics.
//
// References:
//   Rasmussen, C. E., and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning.
//   MIT Press. Algorithm 2.1, eqs. 2.29-2.30, 5.9, and 5.12.
//   Dubrule, O. (1983). Cross validation of kriging in a unique neighborhood. Mathematical
//   Geology, 15(6), 687-699.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/machine_learning/support/gaussian_process_kernel.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/cholesky_kernel.hpp"
#include "corehydro/numerics/math/linalg/cross_product_kernel.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/math/optimization/lbfgsb.hpp"
#include "corehydro/numerics/math/optimization/support/optimization_status.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::machine_learning {

class Kriging;

class GaussianProcessRegression {
   public:
    using DistanceFunction =
        std::function<double(const std::vector<double>&, const std::vector<double>&)>;

    struct PredictionResult {
        std::vector<double> mean;
        std::vector<double> variance;
    };

    // Creates a Gaussian process regression model for a single feature.
    GaussianProcessRegression(const std::vector<double>& x, const std::vector<double>& y,
                              GaussianProcessKernel kernel = GaussianProcessKernel::Matern52,
                              GaussianProcessMean mean = GaussianProcessMean::Constant)
        : GaussianProcessRegression(x, static_cast<int>(x.size()), 1, y, to_covariance_form(kernel),
                                    mean, nullptr, false) {}

    // Creates a Gaussian process regression model from a Matrix and Vector.
    GaussianProcessRegression(const math::linalg::Matrix& x, const math::linalg::Vector& y,
                              GaussianProcessKernel kernel = GaussianProcessKernel::Matern52,
                              GaussianProcessMean mean = GaussianProcessMean::Constant)
        : GaussianProcessRegression(flatten(x), x.number_of_rows(), x.number_of_columns(),
                                    y.to_array(), to_covariance_form(kernel), mean, nullptr,
                                    false) {}

    // Creates a Gaussian process regression model from a Matrix and response vector.
    GaussianProcessRegression(const math::linalg::Matrix& x, const std::vector<double>& y,
                              GaussianProcessKernel kernel = GaussianProcessKernel::Matern52,
                              GaussianProcessMean mean = GaussianProcessMean::Constant)
        : GaussianProcessRegression(flatten(x), x.number_of_rows(), x.number_of_columns(), y,
                                    to_covariance_form(kernel), mean, nullptr, false) {}

    // Gets the covariance function.
    GaussianProcessKernel kernel() const { return kernel_; }

    // Gets the mean function.
    GaussianProcessMean mean_function() const { return mean_function_; }

    // Gets the number of training observations.
    int sample_size() const { return n_; }

    // Gets the number of features.
    int number_of_features() const { return d_; }

    // Gets or sets whether each feature has its own length scale (ARD). Default = true.
    bool use_ard() const { return use_ard_; }
    void set_use_ard(bool value) { use_ard_ = value; }

    // Gets or sets the number of random optimizer restarts (in addition to the 2 data-based
    // starts). Default = 0.
    int number_of_restarts() const { return number_of_restarts_; }
    void set_number_of_restarts(int value) { number_of_restarts_ = value; }

    // Gets or sets the Mersenne Twister seed for restarts. Default = 12345.
    int prng_seed() const { return prng_seed_; }
    void set_prng_seed(int value) { prng_seed_ = value; }

    // Gets or sets the maximum number of L-BFGS-B iterations per start. Default = 200.
    int max_iterations() const { return max_iterations_; }
    void set_max_iterations(int value) { max_iterations_ = value; }

    // Gets or sets the projected-gradient stopping tolerance. Default = 1e-5.
    double tolerance() const { return tolerance_; }
    void set_tolerance(double value) { tolerance_ = value; }

    // Gets the signal variance sigma_f^2.
    double signal_variance() const { return sf2_; }

    // Gets the length scales (one per feature with ARD, otherwise one shared value).
    std::vector<double> length_scales() const { return ell_; }

    // Gets the noise (nugget) variance sigma_n^2.
    double noise_variance() const { return sn2_; }

    // Gets the diagonal jitter added to make K positive-definite (0 when none was needed).
    double jitter() const { return fit_ != nullptr ? fit_->jitter : 0.0; }

    // Gets the GLS mean coefficients: empty for Zero, [beta_0] for Constant,
    // [beta_0, beta_1, ..., beta_d] for Linear.
    std::vector<double> mean_coefficients() const {
        return fit_ == nullptr ? std::vector<double>{} : fit_->beta;
    }

    // Gets the log marginal likelihood at the current hyperparameters.
    double log_marginal_likelihood() const { return log_marginal_likelihood_; }

    // Gets the status of the best optimizer run of the last train().
    math::optimization::OptimizationStatus status() const { return status_; }

    // Gets whether hyperparameters have been set by training or set_hyperparameters().
    bool is_trained() const { return fit_ != nullptr; }

    // Estimates all hyperparameters, including the noise variance, by maximizing the log
    // marginal likelihood.
    void train() { train_core(true, 0.0); }

    // Estimates the signal variance and length scales by maximizing the log marginal likelihood
    // with the noise variance held fixed. Zero gives an interpolating model.
    void train(double noise_variance) {
        if (!is_finite(noise_variance) || noise_variance < 0.0)
            throw std::out_of_range("The noise variance must be non-negative and finite.");
        train_core(false, noise_variance);
    }

    // Sets the hyperparameters without optimization and conditions the model on training data.
    void set_hyperparameters(double signal_variance, const std::vector<double>& length_scales,
                             double noise_variance) {
        if (!is_finite(signal_variance) || signal_variance <= 0.0)
            throw std::out_of_range("The signal variance must be positive and finite.");
        if (!is_finite(noise_variance) || noise_variance < 0.0)
            throw std::out_of_range("The noise variance must be non-negative and finite.");
        if (length_scales.size() != 1U && static_cast<int>(length_scales.size()) != d_)
            throw std::out_of_range("There must be one length scale or one per feature.");
        if (distance_ && length_scales.size() != 1U)
            throw std::out_of_range("A model with a custom distance has one length scale.");
        for (double ell : length_scales) {
            if (!is_finite(ell) || ell <= 0.0)
                throw std::out_of_range("The length scales must be positive and finite.");
        }
        use_ard_ = (static_cast<int>(length_scales.size()) == d_ && d_ > 1);
        sf2_ = signal_variance;
        ell_ = length_scales;
        if (!use_ard_ && ell_.size() != 1U) ell_ = {ell_[0]};
        sn2_ = noise_variance;
        std::unique_ptr<Workspace> w =
            fit_ != nullptr ? std::move(fit_) : std::make_unique<Workspace>(n_, d_, p_);
        condition(std::move(w));
        status_ = math::optimization::OptimizationStatus::None;
    }

    // Evaluates the log marginal likelihood, and optionally its analytic gradient, at
    // theta = (ln sigma_f^2, ln ell_1, ..., ln ell_q, ln sigma_n^2) without mutating the model.
    // Returns NaN when the covariance matrix is not numerically positive-definite.
    double evaluate_log_marginal_likelihood(const std::vector<double>& theta,
                                            std::vector<double>* gradient = nullptr) const {
        if (distance_)
            throw std::runtime_error("The likelihood gradient requires the Euclidean distance.");
        const int q = use_ard_ ? d_ : 1;
        if (static_cast<int>(theta.size()) != q + 2)
            throw std::invalid_argument("The hyperparameter vector has the wrong length.");
        if (gradient != nullptr && static_cast<int>(gradient->size()) != q + 2)
            throw std::invalid_argument("The gradient must have the same length as theta.");
        Workspace w(n_, d_, p_);
        Hyperparameters hp = Hyperparameters::from_theta(theta, q);
        if (!evaluate(w, hp, false)) return std::numeric_limits<double>::quiet_NaN();
        if (gradient != nullptr) compute_gradient(w, hp, *gradient);
        return w.log_likelihood;
    }

    // Returns the predictive mean for a single-feature model.
    std::vector<double> predict(const std::vector<double>& x) const {
        return predict_core(x, static_cast<int>(x.size()), 1, false, false).mean;
    }

    // Returns the predictive mean for a Matrix of prediction points (one row per point).
    std::vector<double> predict(const math::linalg::Matrix& x) const {
        return predict_core(flatten(x), x.number_of_rows(), x.number_of_columns(), false, false)
            .mean;
    }

    // Returns the predictive mean with a central prediction interval as an m-by-3 Matrix with
    // columns: lower, mean, upper.
    math::linalg::Matrix predict(const math::linalg::Matrix& x, double alpha,
                                 bool include_noise = false) const {
        return predict_intervals(x, alpha, include_noise);
    }

    // Returns the predictive mean with a central prediction interval as an m-by-3 Matrix with
    // columns: lower, mean, upper. Default alpha = 0.1 gives 90% intervals.
    math::linalg::Matrix predict_intervals(const math::linalg::Matrix& x, double alpha = 0.1,
                                           bool include_noise = false) const {
        if (!(alpha > 0.0 && alpha < 1.0))
            throw std::out_of_range("Alpha must be between 0 and 1.");
        PredictionResult pred = predict_with_variance(x, include_noise);
        const double z = distributions::Normal::standard_z(1.0 - alpha / 2.0);
        const int m = static_cast<int>(pred.mean.size());
        math::linalg::Matrix result(m, 3);
        for (int i = 0; i < m; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            double se = std::sqrt(pred.variance[ui]);
            result(i, 0) = pred.mean[ui] - z * se;
            result(i, 1) = pred.mean[ui];
            result(i, 2) = pred.mean[ui] + z * se;
        }
        return result;
    }

    // Returns the predictive mean and variance for a Matrix of prediction points.
    PredictionResult predict_with_variance(const math::linalg::Matrix& x,
                                           bool include_noise = false) const {
        return predict_core(flatten(x), x.number_of_rows(), x.number_of_columns(), true,
                            include_noise);
    }

    // Returns the predictive mean and variance for a single-feature model.
    PredictionResult predict_with_variance(const std::vector<double>& x,
                                           bool include_noise = false) const {
        return predict_core(x, static_cast<int>(x.size()), 1, true, include_noise);
    }

    // Returns the closed-form Dubrule (1983) leave-one-out predictive mean and variance of each
    // training response (re-estimating GLS mean coefficients for each left-out point).
    PredictionResult leave_one_out() const {
        if (fit_ == nullptr)
            throw std::runtime_error("The model must be trained before cross-validation.");
        Workspace& w = *fit_;
        const int n = n_;
        const int p = p_;
        if (!w.has_inverse_factor) {
            math::linalg::CholeskyKernel::invert_factor(w.l, n, w.t);
            w.has_inverse_factor = true;
        }
        PredictionResult result;
        result.mean.resize(static_cast<std::size_t>(n));
        result.variance.resize(static_cast<std::size_t>(n));
        std::vector<double> h(static_cast<std::size_t>(p));
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            const int ti = i * n + i;
            double qii = math::linalg::CrossProductKernel::dot(w.t, ti, w.t, ti, n - i);
            if (p > 0) {
                for (int a = 0; a < p; ++a) {
                    h[static_cast<std::size_t>(a)] =
                        math::linalg::CrossProductKernel::dot(w.t, ti, w.g, a * n + i, n - i);
                }
                math::linalg::CholeskyKernel::solve_lower_rows(w.a, 0, p, p, h, 0, 1, nullptr);
                qii -= math::linalg::CrossProductKernel::dot(h, 0, h, 0, p);
            }
            result.variance[ui] = 1.0 / qii;
            result.mean[ui] = y_[ui] - w.alpha[ui] / qii;
        }
        return result;
    }

   private:
    friend class Kriging;

    static constexpr double kLn10 = 2.302585092994046;
    // Reference L-BFGS-B relative-reduction stopping tolerance: 1e7 * 2^-52.
    static constexpr double kLikelihoodRelativeTolerance = 2.220446049250313e-9;

    struct Hyperparameters {
        double signal_variance = 0.0;
        std::vector<double> length_scales;
        double noise_variance = 0.0;

        static Hyperparameters from_theta(const std::vector<double>& theta, int q) {
            Hyperparameters h;
            h.signal_variance = std::exp(theta[0]);
            h.length_scales.resize(static_cast<std::size_t>(q));
            for (int k = 0; k < q; ++k)
                h.length_scales[static_cast<std::size_t>(k)] =
                    std::exp(theta[static_cast<std::size_t>(1 + k)]);
            h.noise_variance = std::exp(theta[static_cast<std::size_t>(q + 1)]);
            return h;
        }
    };

    struct Workspace {
        Workspace(int n, int d, int p)
            : l(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0),
              diagonal(static_cast<std::size_t>(n), 0.0),
              scaled(static_cast<std::size_t>(n) * static_cast<std::size_t>(d), 0.0),
              g(static_cast<std::size_t>(p) * static_cast<std::size_t>(n), 0.0),
              a(static_cast<std::size_t>(p) * static_cast<std::size_t>(p), 0.0),
              beta(static_cast<std::size_t>(p), 0.0),
              alpha(static_cast<std::size_t>(n), 0.0) {}

        std::vector<double> l;
        std::vector<double> t;
        std::vector<double> diagonal;
        std::vector<double> scaled;
        std::vector<double> g;
        std::vector<double> a;
        std::vector<double> beta;
        std::vector<double> alpha;
        double log_likelihood = 0.0;
        double quadratic = 0.0;
        double half_log_determinant = 0.0;
        double jitter = 0.0;
        bool inverted = false;
        bool has_inverse_factor = false;
    };

    // Internal constructor used by public constructors and Kriging.
    GaussianProcessRegression(std::vector<double> x, int n, int d, std::vector<double> y,
                              detail::CovarianceForm form, GaussianProcessMean mean,
                              DistanceFunction distance, bool exact_nugget)
        : n_(n),
          d_(d),
          p_(0),
          form_(form),
          distance_(std::move(distance)),
          exact_nugget_(exact_nugget),
          kernel_(form == detail::CovarianceForm::Spherical
                      ? GaussianProcessKernel::Exponential
                      : static_cast<GaussianProcessKernel>(form)),
          mean_function_(mean) {
        if (!is_valid_mean(mean))
            throw std::out_of_range("The mean function is not a defined value.");
        if (n < 1 || d < 1)
            throw std::invalid_argument("There must be at least one observation and one feature.");
        if (static_cast<int>(y.size()) != n)
            throw std::invalid_argument(
                "The y vector must be the same length as the number of rows in x.");
        if (x.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(d))
            throw std::invalid_argument("The feature matrix dimensions are inconsistent.");
        for (double v : x) {
            if (!is_finite(v)) throw std::invalid_argument("The features must be finite.");
        }
        for (double v : y) {
            if (!is_finite(v)) throw std::invalid_argument("The response values must be finite.");
        }

        x_ = std::move(x);
        y_ = std::move(y);
        p_ = (mean == GaussianProcessMean::Zero)
                 ? 0
                 : (mean == GaussianProcessMean::Constant ? 1 : d + 1);
        basis_.assign(static_cast<std::size_t>(p_) * static_cast<std::size_t>(n_), 0.0);
        for (int i = 0; i < n_; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            if (p_ > 0) basis_[ui] = 1.0;
            if (p_ > 1) {
                for (int j = 0; j < d_; ++j) {
                    basis_[static_cast<std::size_t>((j + 1) * n_ + i)] =
                        x_[static_cast<std::size_t>(i * d_ + j)];
                }
            }
        }
        if (distance_) {
            rows_.resize(static_cast<std::size_t>(n_));
            for (int i = 0; i < n_; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                rows_[ui].assign(x_.begin() + static_cast<std::ptrdiff_t>(i * d_),
                                 x_.begin() + static_cast<std::ptrdiff_t>((i + 1) * d_));
            }
        }
    }

    static bool is_valid_kernel(GaussianProcessKernel kernel) {
        return kernel == GaussianProcessKernel::SquaredExponential ||
               kernel == GaussianProcessKernel::Matern32 ||
               kernel == GaussianProcessKernel::Matern52 ||
               kernel == GaussianProcessKernel::Exponential;
    }

    static bool is_valid_mean(GaussianProcessMean mean) {
        return mean == GaussianProcessMean::Zero || mean == GaussianProcessMean::Constant ||
               mean == GaussianProcessMean::Linear;
    }

    static detail::CovarianceForm to_covariance_form(GaussianProcessKernel kernel) {
        if (!is_valid_kernel(kernel))
            throw std::out_of_range("The kernel is not a defined value.");
        return static_cast<detail::CovarianceForm>(kernel);
    }

    static std::vector<double> flatten(const math::linalg::Matrix& x) {
        const int n = x.number_of_rows();
        const int d = x.number_of_columns();
        std::vector<double> flat(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
        for (int i = 0; i < n; ++i) {
            const std::size_t off = static_cast<std::size_t>(i) * static_cast<std::size_t>(d);
            for (int j = 0; j < d; ++j) flat[off + static_cast<std::size_t>(j)] = x(i, j);
        }
        return flat;
    }

    void train_core(bool estimate_noise, double fixed_noise) {
        if (distance_) throw std::runtime_error("Training requires the Euclidean distance.");
        if (number_of_restarts_ < 0)
            throw std::runtime_error("The number of restarts cannot be negative.");
        const int q = use_ard_ ? d_ : 1;
        // With estimated or zero noise, K = sigma^2 * (R + g*I) and sigma^2 is profiled out in
        // closed form; the optimizer works on (ln ell, ln g). Fixed positive noise keeps
        // (ln sigma_f^2, ln ell).
        const bool profiled = estimate_noise || (fixed_noise == 0.0);
        const int o = profiled ? 0 : 1;
        const int m = o + q + (estimate_noise ? 1 : 0);

        // Data-based scales for starting values and bounds.
        double scale = p_ > 0 ? data::population_variance(y_) : sum_product(y_, y_) / n_;
        if (!(scale > 0.0) || !is_finite(scale)) scale = 1.0;
        const double ln_scale = std::log(scale);

        std::vector<double> start(static_cast<std::size_t>(m), 0.0);
        std::vector<double> second(static_cast<std::size_t>(m), 0.0);
        std::vector<double> lower(static_cast<std::size_t>(m), 0.0);
        std::vector<double> upper(static_cast<std::size_t>(m), 0.0);
        std::vector<double> restart_lower(static_cast<std::size_t>(m), 0.0);
        std::vector<double> restart_upper(static_cast<std::size_t>(m), 0.0);

        if (!profiled) {
            start[0] = ln_scale;
            lower[0] = ln_scale - 6.0 * kLn10;
            upper[0] = ln_scale + 6.0 * kLn10;
            restart_lower[0] = ln_scale - 2.0 * kLn10;
            restart_upper[0] = ln_scale + 2.0 * kLn10;
        }
        for (int k = 0; k < q; ++k) {
            double range = 0.0;
            const int j_begin = use_ard_ ? k : 0;
            const int j_end = use_ard_ ? k + 1 : d_;
            for (int j = j_begin; j < j_end; ++j) {
                double lo = std::numeric_limits<double>::infinity();
                double hi = -std::numeric_limits<double>::infinity();
                for (int i = 0; i < n_; ++i) {
                    double xv = x_[static_cast<std::size_t>(i * d_ + j)];
                    lo = std::min(lo, xv);
                    hi = std::max(hi, xv);
                }
                range = std::max(range, hi - lo);
            }
            if (!(range > 0.0)) range = 1.0;
            const double ln = std::log(range);
            const std::size_t idx = static_cast<std::size_t>(o + k);
            start[idx] = ln - std::log(2.0);
            second[idx] = ln;
            lower[idx] = ln - 3.0 * kLn10;
            upper[idx] = ln + 3.0 * kLn10;
            restart_lower[idx] = ln - kLn10;
            restart_upper[idx] = ln + kLn10;
        }
        if (estimate_noise) {
            const std::size_t last = static_cast<std::size_t>(m - 1);
            start[last] = -2.0 * kLn10;
            lower[last] = -10.0 * kLn10;
            upper[last] = 2.0 * kLn10;
            restart_lower[last] = -6.0 * kLn10;
            restart_upper[last] = 0.0;
        }

        // Evaluations overwrite the workspace, so the model is untrained until conditioned again.
        std::unique_ptr<Workspace> w =
            fit_ != nullptr ? std::move(fit_) : std::make_unique<Workspace>(n_, d_, p_);
        fit_.reset();
        log_marginal_likelihood_ = std::numeric_limits<double>::quiet_NaN();

        std::vector<double> cache(static_cast<std::size_t>(m), 0.0);
        bool cached = false;
        double profiled_variance = std::numeric_limits<double>::quiet_NaN();

        auto expand = [&](const std::vector<double>& v) -> Hyperparameters {
            Hyperparameters h;
            h.signal_variance = profiled ? 1.0 : std::exp(v[0]);
            h.length_scales.resize(static_cast<std::size_t>(q));
            for (int k = 0; k < q; ++k)
                h.length_scales[static_cast<std::size_t>(k)] =
                    std::exp(v[static_cast<std::size_t>(o + k)]);
            h.noise_variance = estimate_noise
                                   ? std::exp(v[static_cast<std::size_t>(m - 1)])
                                   : (profiled ? 0.0 : fixed_noise);
            return h;
        };

        auto eval_point = [&](const std::vector<double>& v) -> bool {
            cache = v;
            cached = evaluate(*w, expand(v), true);
            if (cached && profiled) {
                profiled_variance = w->quadratic / n_;
                w->log_likelihood =
                    -0.5 * n_ * (std::log(profiled_variance) + 1.0 + std::log(2.0 * kPi)) -
                    w->half_log_determinant;
                cached = (profiled_variance > 0.0) && is_finite(w->log_likelihood);
            }
            return cached;
        };

        auto objective = [&](std::vector<double>& v) -> double {
            return eval_point(v) ? -w->log_likelihood : std::numeric_limits<double>::quiet_NaN();
        };

        auto gradient = [&](const std::vector<double>& v) -> std::vector<double> {
            bool same = cached;
            for (int i = 0; i < m && same; ++i)
                same = (cache[static_cast<std::size_t>(i)] == v[static_cast<std::size_t>(i)]);
            if (!same) eval_point(v);
            std::vector<double> full(static_cast<std::size_t>(q + 2),
                                     std::numeric_limits<double>::quiet_NaN());
            if (cached) {
                if (profiled) {
                    const double s = 1.0 / std::sqrt(profiled_variance);
                    for (int i = 0; i < n_; ++i) w->alpha[static_cast<std::size_t>(i)] *= s;
                }
                compute_gradient(*w, expand(v), full);
                cached = false;
            }
            std::vector<double> g(static_cast<std::size_t>(m), 0.0);
            if (!profiled) g[0] = -full[0];
            for (int k = 0; k < q; ++k)
                g[static_cast<std::size_t>(o + k)] = -full[static_cast<std::size_t>(1 + k)];
            if (estimate_noise)
                g[static_cast<std::size_t>(m - 1)] = -full[static_cast<std::size_t>(q + 1)];
            return g;
        };

        std::optional<std::vector<double>> best;
        double best_value = std::numeric_limits<double>::infinity();
        math::optimization::OptimizationStatus best_status =
            math::optimization::OptimizationStatus::None;
        sampling::MersenneTwister prng(static_cast<std::uint32_t>(prng_seed_));
        std::vector<double> values(static_cast<std::size_t>(m), 0.0);

        for (int s = 0; s < number_of_restarts_ + 2; ++s) {
            if (s == 0) {
                values = start;
            } else if (s == 1) {
                values = start;
                for (int k = 0; k < q; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(o + k);
                    values[idx] = second[idx];
                }
            } else {
                for (int k = 0; k < m; ++k) {
                    const std::size_t uk = static_cast<std::size_t>(k);
                    values[uk] =
                        restart_lower[uk] + (restart_upper[uk] - restart_lower[uk]) * prng.next_double();
                }
            }
            math::optimization::LBFGSB solver(objective, m, values, lower, upper, gradient);
            solver.absolute_tolerance = tolerance_;
            solver.relative_tolerance = kLikelihoodRelativeTolerance;
            solver.max_iterations = max_iterations_;
            solver.record_traces = false;
            solver.compute_hessian = false;
            solver.report_failure = false;
            cached = false;
            solver.minimize();
            const math::optimization::ParameterSet& result = solver.best_parameter_set();
            const double run_best = (!result.values.empty() && is_finite(result.fitness))
                                        ? result.fitness
                                        : std::numeric_limits<double>::infinity();
            if (run_best < best_value) {
                best_value = run_best;
                best = result.values;
                best_status = solver.status();
            }
        }

        if (!best.has_value())
            throw std::runtime_error(
                "The log marginal likelihood could not be evaluated at any optimizer start.");

        Hyperparameters final_hp = expand(*best);
        double signal = final_hp.signal_variance;
        if (profiled) {
            if (!eval_point(*best))
                throw std::runtime_error(
                    "The log marginal likelihood could not be evaluated at the optimum.");
            signal = profiled_variance;
        }
        sf2_ = signal;
        ell_ = std::move(final_hp.length_scales);
        sn2_ = profiled ? final_hp.noise_variance * signal : final_hp.noise_variance;
        condition(std::move(w));
        status_ = best_status;
    }

    void condition(std::unique_ptr<Workspace> w) {
        Hyperparameters hp;
        hp.signal_variance = sf2_;
        hp.length_scales = ell_;
        hp.noise_variance = sn2_;
        fit_.reset();
        log_marginal_likelihood_ = std::numeric_limits<double>::quiet_NaN();
        if (!evaluate(*w, hp, false))
            throw std::runtime_error(
                "The covariance matrix is not positive-definite even with jitter, or the mean "
                "basis is rank deficient.");
        log_marginal_likelihood_ = w->log_likelihood;
        fit_ = std::move(w);
    }

    bool evaluate(Workspace& w, const Hyperparameters& hp, bool strict) const {
        const int n = n_;
        w.inverted = false;
        w.has_inverse_factor = false;
        w.jitter = 0.0;
        build_covariance(w, hp);
        const double tol = math::linalg::CholeskyDecomposition::default_relative_tolerance(n);
        int failed_row = -1;
        double failed_pivot = std::numeric_limits<double>::quiet_NaN();
        if (!math::linalg::CholeskyKernel::try_factor(w.l, 0, n, n, tol, &w.diagonal, failed_row,
                                                      failed_pivot)) {
            if (strict) return false;
            build_covariance(w, hp);
            math::linalg::Matrix k(n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j)
                    k(i, j) = k(j, i) = w.l[static_cast<std::size_t>(i * n + j)];
            }
            std::optional<math::linalg::CholeskyDecomposition> chol;
            double jitter = 0.0;
            if (!math::linalg::CholeskyDecomposition::try_cholesky(k, chol, jitter) ||
                !chol.has_value()) {
                return false;
            }
            const math::linalg::Matrix& lower = chol->l();
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j <= i; ++j)
                    w.l[static_cast<std::size_t>(i * n + j)] = lower(i, j);
            }
            w.jitter = jitter;
        }
        return solve(w);
    }

    bool solve(Workspace& w) const {
        const int n = n_;
        const int p = p_;
        std::vector<double>& z = w.alpha;
        std::copy_n(y_.begin(), n, z.begin());
        math::linalg::CholeskyKernel::solve_lower_rows(w.l, 0, n, n, z, 0, 1, nullptr);
        if (p > 0) {
            std::copy_n(basis_.begin(), p * n, w.g.begin());
            math::linalg::CholeskyKernel::solve_lower_rows(w.l, 0, n, n, w.g, 0, p, nullptr);
            std::vector<double> rhs(static_cast<std::size_t>(p), 0.0);
            for (int a = 0; a < p; ++a) {
                rhs[static_cast<std::size_t>(a)] =
                    math::linalg::CrossProductKernel::dot(w.g, a * n, z, 0, n);
                for (int b = 0; b <= a; ++b) {
                    w.a[static_cast<std::size_t>(a * p + b)] =
                        math::linalg::CrossProductKernel::dot(w.g, a * n, w.g, b * n, n);
                }
            }
            int failed_row = -1;
            double failed_pivot = std::numeric_limits<double>::quiet_NaN();
            if (!math::linalg::CholeskyKernel::try_factor(
                    w.a, 0, p, p,
                    math::linalg::CholeskyDecomposition::default_relative_tolerance(p), nullptr,
                    failed_row, failed_pivot)) {
                return false;
            }
            math::linalg::CholeskyKernel::solve_lower_rows(w.a, 0, p, p, rhs, 0, 1, nullptr);
            math::linalg::CholeskyKernel::solve_upper(w.a, 0, p, p, rhs, 0);
            std::copy_n(rhs.begin(), p, w.beta.begin());
            for (int a = 0; a < p; ++a) {
                math::linalg::CrossProductKernel::axpy(-rhs[static_cast<std::size_t>(a)], w.g,
                                                       a * n, z, 0, n);
            }
        }
        const double quad = math::linalg::CrossProductKernel::dot(z, 0, z, 0, n);
        double log_det = 0.0;
        for (int i = 0; i < n; ++i)
            log_det += std::log(w.l[static_cast<std::size_t>(i * n + i)]);
        math::linalg::CholeskyKernel::solve_upper(w.l, 0, n, n, z, 0);
        w.quadratic = quad;
        w.half_log_determinant = log_det;
        w.log_likelihood = -0.5 * quad - log_det - 0.5 * n * std::log(2.0 * kPi);
        return is_finite(w.log_likelihood);
    }

    void build_covariance(Workspace& w, const Hyperparameters& hp) const {
        const int n = n_;
        if (!distance_) scale_features(x_, n, hp.length_scales, w.scaled);
        covariance_rows(w, hp, 0, n);
    }

    void covariance_rows(Workspace& w, const Hyperparameters& hp, int r0, int r1) const {
        const int n = n_;
        const int d = d_;
        std::vector<double>& l = w.l;
        const std::vector<double>& xs = w.scaled;
        const double sf2 = hp.signal_variance;
        for (int a = r0; a < r1; ++a) {
            const int ra = a * n;
            if (!distance_) {
                const int xa = a * d;
                for (int b = 0; b < a; ++b) {
                    const int xb = b * d;
                    double r2 = 0.0;
                    for (int j = 0; j < d; ++j) {
                        double diff = xs[static_cast<std::size_t>(xa + j)] -
                                      xs[static_cast<std::size_t>(xb + j)];
                        r2 += diff * diff;
                    }
                    l[static_cast<std::size_t>(ra + b)] = sf2 * correlation(form_, r2);
                }
            } else {
                const double ell = hp.length_scales[0];
                for (int b = 0; b < a; ++b) {
                    const double r =
                        distance_(rows_[static_cast<std::size_t>(a)],
                                  rows_[static_cast<std::size_t>(b)]) /
                        ell;
                    l[static_cast<std::size_t>(ra + b)] = sf2 * correlation(form_, r * r);
                }
            }
            l[static_cast<std::size_t>(ra + a)] = sf2 + hp.noise_variance;
        }
    }

    void scale_features(const std::vector<double>& x, int rows, const std::vector<double>& ell,
                        std::vector<double>& scaled) const {
        const int d = d_;
        const bool shared = (ell.size() == 1U);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < d; ++j) {
                scaled[static_cast<std::size_t>(i * d + j)] =
                    x[static_cast<std::size_t>(i * d + j)] /
                    ell[shared ? 0U : static_cast<std::size_t>(j)];
            }
        }
    }

    static double correlation(detail::CovarianceForm form, double r2) {
        switch (form) {
            case detail::CovarianceForm::SquaredExponential:
                return std::exp(-0.5 * r2);
            case detail::CovarianceForm::Matern32: {
                double r = std::sqrt(3.0 * r2);
                return (1.0 + r) * std::exp(-r);
            }
            case detail::CovarianceForm::Matern52: {
                double r = std::sqrt(5.0 * r2);
                return (1.0 + r + 5.0 * r2 / 3.0) * std::exp(-r);
            }
            case detail::CovarianceForm::Exponential:
                return std::exp(-std::sqrt(r2));
            case detail::CovarianceForm::Spherical:
            default: {
                double r = std::sqrt(r2);
                return r >= 1.0 ? 0.0 : 1.0 - r * (1.5 - 0.5 * r2);
            }
        }
    }

    static double derivative_factor(detail::CovarianceForm form, double r2) {
        switch (form) {
            case detail::CovarianceForm::SquaredExponential:
                return 1.0;
            case detail::CovarianceForm::Matern32:
                return 3.0 / (1.0 + std::sqrt(3.0 * r2));
            case detail::CovarianceForm::Matern52: {
                double r = std::sqrt(5.0 * r2);
                return (5.0 / 3.0) * (1.0 + r) / (1.0 + r + 5.0 * r2 / 3.0);
            }
            default:
                return 1.0 / std::sqrt(r2);
        }
    }

    void compute_gradient(Workspace& w, const Hyperparameters& hp,
                          std::vector<double>& gradient) const {
        const int n = n_;
        const int q = static_cast<int>(hp.length_scales.size());
        math::linalg::CholeskyKernel::invert(w.l, n, w.t, w.diagonal);
        w.inverted = true;
        w.has_inverse_factor = true;
        const std::vector<double>& alpha = w.alpha;
        const double sf2 = hp.signal_variance;
        const bool ard = (q > 1);
        const int width = q + 1;
        constexpr int kRowsPerChunk = 32;
        const int chunks = (n + kRowsPerChunk - 1) / kRowsPerChunk;
        std::vector<double> partial(
            static_cast<std::size_t>(chunks) * static_cast<std::size_t>(width), 0.0);
        for (int c = 0; c < chunks; ++c) {
            gradient_rows(w, sf2, ard, c * kRowsPerChunk,
                          std::min(n, c * kRowsPerChunk + kRowsPerChunk), partial, c * width);
        }
        std::fill(gradient.begin(), gradient.end(), 0.0);
        for (int c = 0; c < chunks; ++c) {
            for (int k = 0; k < width; ++k) {
                gradient[static_cast<std::size_t>(k)] +=
                    partial[static_cast<std::size_t>(c * width + k)];
            }
        }
        double diagonal = 0.0;
        for (int a = 0; a < n; ++a) {
            std::size_t ua = static_cast<std::size_t>(a);
            diagonal += alpha[ua] * alpha[ua] - w.diagonal[ua];
        }
        gradient[0] += 0.5 * diagonal * sf2;
        gradient[static_cast<std::size_t>(q + 1)] = 0.5 * diagonal * hp.noise_variance;
    }

    void gradient_rows(const Workspace& w, double sf2, bool ard, int r0, int r1,
                       std::vector<double>& partial, int o) const {
        const int n = n_;
        const int d = d_;
        const std::vector<double>& l = w.l;
        const std::vector<double>& alpha = w.alpha;
        const std::vector<double>& xs = w.scaled;
        double gs = 0.0;
        for (int a = r0; a < r1; ++a) {
            const int xa = a * d;
            const double aa = alpha[static_cast<std::size_t>(a)];
            for (int b = 0; b < a; ++b) {
                const int xb = b * d;
                const double wab =
                    aa * alpha[static_cast<std::size_t>(b)] - l[static_cast<std::size_t>(b * n + a)];
                double r2 = 0.0;
                for (int j = 0; j < d; ++j) {
                    double diff = xs[static_cast<std::size_t>(xa + j)] -
                                  xs[static_cast<std::size_t>(xb + j)];
                    r2 += diff * diff;
                }
                const double k = sf2 * correlation(form_, r2);
                gs += wab * k;
                if (r2 <= 0.0) continue;
                const double factor = wab * k * derivative_factor(form_, r2);
                if (ard) {
                    for (int j = 0; j < d; ++j) {
                        double diff = xs[static_cast<std::size_t>(xa + j)] -
                                      xs[static_cast<std::size_t>(xb + j)];
                        partial[static_cast<std::size_t>(o + 1 + j)] += factor * diff * diff;
                    }
                } else {
                    partial[static_cast<std::size_t>(o + 1)] += factor * r2;
                }
            }
        }
        partial[static_cast<std::size_t>(o)] = gs;
    }

    PredictionResult predict_core(const std::vector<double>& x, int m, int d, bool with_variance,
                                  bool include_noise) const {
        if (fit_ == nullptr)
            throw std::runtime_error("The model must be trained before predicting.");
        const Workspace& w = *fit_;
        if (d != d_)
            throw std::invalid_argument(
                "The prediction points must have the same number of features as the training "
                "data.");
        for (double v : x) {
            if (!is_finite(v))
                throw std::invalid_argument("The prediction points must be finite.");
        }
        const int n = n_;
        const int p = p_;
        PredictionResult result;
        result.mean.assign(static_cast<std::size_t>(m), 0.0);
        if (with_variance) result.variance.assign(static_cast<std::size_t>(m), 0.0);
        const double sf2 = sf2_;
        const double noise = sn2_ + w.jitter;
        const double prior = sf2 + ((include_noise || exact_nugget_) ? noise : 0.0);
        constexpr int kBlockSize = 1024;
        const int block = std::min(m, kBlockSize);
        std::vector<double> kstar(
            static_cast<std::size_t>(block) * static_cast<std::size_t>(n), 0.0);
        std::vector<double> scaled(
            static_cast<std::size_t>(block) * static_cast<std::size_t>(d_), 0.0);
        std::vector<double> basis(static_cast<std::size_t>(p), 0.0);
        std::vector<double> u(static_cast<std::size_t>(p), 0.0);

        for (int start = 0; start < m; start += kBlockSize) {
            const int count = std::min(kBlockSize, m - start);
            cross_covariance(x, start, count, scaled, kstar, noise);
            for (int i = 0; i < count; ++i) {
                double mu = math::linalg::CrossProductKernel::dot(kstar, i * n, w.alpha, 0, n);
                for (int a = 0; a < p; ++a) {
                    const double ba =
                        (a == 0) ? 1.0 : x[static_cast<std::size_t>((start + i) * d + a - 1)];
                    mu += w.beta[static_cast<std::size_t>(a)] * ba;
                }
                result.mean[static_cast<std::size_t>(start + i)] = mu;
            }
            if (!with_variance) continue;
            math::linalg::CholeskyKernel::solve_lower_rows(w.l, 0, n, n, kstar, 0, count, nullptr);
            for (int i = 0; i < count; ++i) {
                const int vi = i * n;
                double v = prior - math::linalg::CrossProductKernel::dot(kstar, vi, kstar, vi, n);
                if (p > 0) {
                    for (int a = 0; a < p; ++a) {
                        const double ba =
                            (a == 0) ? 1.0 : x[static_cast<std::size_t>((start + i) * d + a - 1)];
                        u[static_cast<std::size_t>(a)] =
                            ba - math::linalg::CrossProductKernel::dot(w.g, a * n, kstar, vi, n);
                    }
                    std::copy_n(u.begin(), p, basis.begin());
                    math::linalg::CholeskyKernel::solve_lower_rows(w.a, 0, p, p, basis, 0, 1,
                                                                   nullptr);
                    v += math::linalg::CrossProductKernel::dot(basis, 0, basis, 0, p);
                }
                result.variance[static_cast<std::size_t>(start + i)] = std::max(v, 0.0);
            }
        }
        return result;
    }

    static void add_squared_differences(const std::vector<double>& src, int offset, double c,
                                        std::vector<double>& acc, int acc_offset, int length) {
        for (int k = 0; k < length; ++k) {
            double diff = src[static_cast<std::size_t>(offset + k)] - c;
            // Separate multiply and add matching the scalar loop in GaussianProcessRegression.cs.
            volatile double sq = diff * diff;
            acc[static_cast<std::size_t>(acc_offset + k)] += sq;
        }
    }

    void cross_covariance(const std::vector<double>& x, int start, int count,
                          std::vector<double>& scaled, std::vector<double>& kstar,
                          double noise) const {
        const int n = n_;
        const int d = d_;
        std::vector<double> transposed;
        const bool use_euclidean = !distance_;
        if (use_euclidean) {
            const bool shared = (ell_.size() == 1U);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < d; ++j) {
                    scaled[static_cast<std::size_t>(i * d + j)] =
                        x[static_cast<std::size_t>((start + i) * d + j)] /
                        ell_[shared ? 0U : static_cast<std::size_t>(j)];
                }
            }
            const std::vector<double>& xs = fit_->scaled;
            transposed.resize(static_cast<std::size_t>(d) * static_cast<std::size_t>(n));
            for (int b = 0; b < n; ++b) {
                for (int j = 0; j < d; ++j) {
                    transposed[static_cast<std::size_t>(j * n + b)] =
                        xs[static_cast<std::size_t>(b * d + j)];
                }
            }
        }
        std::vector<double> local(static_cast<std::size_t>(d));
        for (int i = 0; i < count; ++i) {
            const int ki = i * n;
            if (use_euclidean) {
                std::fill_n(kstar.begin() + static_cast<std::ptrdiff_t>(ki), n, 0.0);
                for (int j = 0; j < d; ++j) {
                    add_squared_differences(transposed, j * n,
                                            scaled[static_cast<std::size_t>(i * d + j)], kstar, ki,
                                            n);
                }
            } else {
                for (int j = 0; j < d; ++j) {
                    local[static_cast<std::size_t>(j)] =
                        x[static_cast<std::size_t>((start + i) * d + j)];
                }
                for (int b = 0; b < n; ++b) {
                    const double r = distance_(local, rows_[static_cast<std::size_t>(b)]) / ell_[0];
                    kstar[static_cast<std::size_t>(ki + b)] = r * r;
                }
            }
            for (int b = 0; b < n; ++b) {
                const double r2 = kstar[static_cast<std::size_t>(ki + b)];
                double k = sf2_ * correlation(form_, r2);
                if (exact_nugget_ && r2 == 0.0) k += noise;
                kstar[static_cast<std::size_t>(ki + b)] = k;
            }
        }
    }

    int n_ = 0;
    int d_ = 0;
    int p_ = 0;
    std::vector<double> x_;
    std::vector<double> y_;
    std::vector<double> basis_;
    std::vector<std::vector<double>> rows_;
    detail::CovarianceForm form_ = detail::CovarianceForm::Matern52;
    DistanceFunction distance_;
    bool exact_nugget_ = false;
    mutable std::unique_ptr<Workspace> fit_;

    GaussianProcessKernel kernel_ = GaussianProcessKernel::Matern52;
    GaussianProcessMean mean_function_ = GaussianProcessMean::Constant;
    bool use_ard_ = true;
    int number_of_restarts_ = 0;
    int prng_seed_ = 12345;
    int max_iterations_ = 200;
    double tolerance_ = 1e-5;
    std::vector<double> ell_;
    double sf2_ = 0.0;
    double sn2_ = 0.0;
    double log_marginal_likelihood_ = std::numeric_limits<double>::quiet_NaN();
    math::optimization::OptimizationStatus status_ = math::optimization::OptimizationStatus::None;
};

}  // namespace corehydro::numerics::machine_learning
