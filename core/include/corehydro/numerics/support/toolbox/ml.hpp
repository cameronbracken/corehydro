// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `ml` group's dispatch arms over the ported Machine Learning layer
// (numerics/machine_learning/, a port of the C# `Numerics.MachineLearning` namespace): the eight
// supervised learners (DecisionTree, RandomForest, KNearestNeighbors, NaiveBayes,
// GeneralizedLinearModel, GaussianProcessRegression, Kriging, ElasticNetRegression) and the four
// unsupervised ones (KMeans, GaussianMixtureModel, JenksNaturalBreaks,
// PrincipalComponentAnalysis).
//
// DATA LAYOUT, identical to the `regression` group's and assumed in exactly one place (the
// `build_*` helpers below):
//   data[0]  the training predictor matrix, flattened ROW-MAJOR
//   data[1]  the response vector (EMPTY for kmeans/gmm; optional newdata for pca_transform /
//            pca_inverse_transform when data.size() == 2)
//   data[2]  the optional new-data matrix, flattened row-major (also accepted by pca_transform
//            and pca_inverse_transform when data.size() >= 3)
// with `rows`, `columns` and `predict_rows` in `options`. The binding layer transposes on the way
// in, because R is column-major and numpy is row-major and there is no matrix type in common.
// `jenks_*`, `kriging_semivariance`, and `kriging_covariance` are the one-dimensional exceptions:
// they read `data[0]` as a plain vector (values for Jenks; lag distances h for variograms).
//
// EVERY METHOD RE-TRAINS. There is no fitted-object cache here, exactly as the `regression`
// group's `fit`/`covariance`/`residuals` each rebuild their `LinearRegression`. Seeded training
// is deterministic, so two calls agree; the cost is only visible for `random_forest_predict`,
// whose one call already returns everything a caller needs (all four interval columns).
//
// Methods, their options and their result shapes:
//
//   kmeans_means              dims {k, p}           options: k, seed, kmeans_plus_plus, max_iterations
//   kmeans_labels             n values (0-based)    same
//   kmeans_iterations         scalar                same
//   gmm_means                 dims {k, p}           options: the kmeans set plus tolerance
//   gmm_weights               k values              same
//   gmm_labels                n values (0-based)    same
//   gmm_sigmas                dims {k * p, p}       same (component c occupies rows c*p .. c*p+p-1)
//   gmm_log_likelihood        scalar                same
//   gmm_iterations            scalar                same
//   jenks_breaks              k values              options: n_clusters, is_data_sorted
//   jenks_gvf                 scalar                same
//   jenks_clusters            dims {k, 8}, named    same
//   pca_summary               flat named result     options: basis, n_components (alias number_of_components)
//   pca_components            dims {k, p}           same
//   pca_loadings              dims {p, k}           same (NOTE: p rows by k columns, L = V * sqrt(lambda))
//   pca_scores                dims {n, k}           same
//   pca_transform             dims {n_test, k}      same plus predict_rows; newdata in data[1] or data[2]
//   pca_inverse_transform     dims {n_test, p}      same plus predict_rows; scores (n_test x k) in data[1] or data[2]
//   decision_tree_predict     n_test values         options: seed, is_regression, features,
//                                                            minimum_split_size, max_depth
//   random_forest_predict     dims {n_test, 4}      the tree set plus number_of_trees, alpha
//                             names lower/median/upper/mean
//   knn_predict               n_test values         options: k, is_regression
//   knn_neighbors             dims {n_test, k}      options: k
//   knn_bootstrap_predict     n_test values         options: k, is_regression, seed
//   knn_prediction_intervals  dims {n_test, 4}      options: k, seed, realizations, alpha
//   naive_bayes_means         dims {c, p}           (no options)
//   naive_bayes_sds           dims {c, p}           (no options)
//   naive_bayes_priors        c values              (no options)
//   naive_bayes_classes       c values              (no options)
//   naive_bayes_predict       n_test values         (no options)
//   glm_fit                   named flat result     options: intercept, link, local_method, robust_se
//   glm_covariance            dims {p, p}           same
//   glm_residuals             n values              same
//   glm_predict               n_test values         same
//   glm_predict_intervals     dims {n_test, 3}      same plus alpha; names lower/mean/upper
//   gpr_fit                   named flat result     options: kernel, mean, use_ard, number_of_restarts
//                                                            (alias restarts), seed (alias prng_seed),
//                                                            max_iterations, tolerance, noise_variance,
//                                                            signal_variance, length_scales (alias length_scale)
//   gpr_predict               n_test values         same plus predict_rows
//   gpr_predict_with_variance dims {n_test, 2}      same plus predict_rows, include_noise; names mean/variance
//   gpr_predict_intervals     dims {n_test, 3}      same plus predict_rows, alpha (0.05), include_noise;
//                                                   names lower/mean/upper
//   gpr_loo                   dims {n, 2}           same; names mean/variance
//   kriging_semivariance      m values              data[0] = lags h; options: model, nugget, partial_sill, range
//   kriging_covariance        m values              same
//   kriging_fit               named flat result     options: model, nugget, partial_sill, range, type, mean
//   kriging_predict           n_test values         same plus predict_rows
//   kriging_predict_with_variance  dims {n_test, 2} same plus predict_rows; names mean/variance
//   kriging_cross_validate    dims {n, 2}           same; names mean/variance
//   elastic_net_fit           named flat result     options: alpha, number_of_lambdas (alias n_lambdas),
//                                                            lambda_min_ratio, lambdas (alias user_lambdas),
//                                                            lambda, standardize, has_intercept (alias intercept),
//                                                            tolerance, max_iterations, penalty_factors, lambda_index
//   elastic_net_path          dims {m, 4}, named    same (names: lambda, intercept, deviance_ratio, nonzero_count)
//   elastic_net_coefficients  dims {m, p}           same
//   elastic_net_predict       n_test values         same plus predict_rows, lambda_index or s (lambda_min/lambda_1se),
//                                                   folds, seed, fold_ids
//   elastic_net_cv            named flat result     same plus folds, seed, fold_ids
//   elastic_net_cv_curve      dims {m, 6}, named    same plus folds, seed, fold_ids
//                                                   (names: lambda, cvm, cvsd, intercept, deviance_ratio, nonzero_count)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/functions/link_function_type.hpp"
#include "corehydro/numerics/machine_learning/supervised/decision_tree.hpp"
#include "corehydro/numerics/machine_learning/supervised/elastic_net_regression.hpp"
#include "corehydro/numerics/machine_learning/supervised/gaussian_process_regression.hpp"
#include "corehydro/numerics/machine_learning/supervised/generalized_linear_model.hpp"
#include "corehydro/numerics/machine_learning/supervised/k_nearest_neighbors.hpp"
#include "corehydro/numerics/machine_learning/supervised/kriging.hpp"
#include "corehydro/numerics/machine_learning/supervised/naive_bayes.hpp"
#include "corehydro/numerics/machine_learning/supervised/random_forest.hpp"
#include "corehydro/numerics/machine_learning/support/gaussian_process_kernel.hpp"
#include "corehydro/numerics/machine_learning/support/variogram_model.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/gaussian_mixture_model.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/jenks_natural_breaks.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/k_means.hpp"
#include "corehydro/numerics/machine_learning/unsupervised/principal_component_analysis.hpp"
#include "corehydro/numerics/math/optimization/support/local_method.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

namespace mlns = corehydro::numerics::machine_learning;

// Builds the training predictor matrix from data[0] plus the `rows`/`columns` options.
inline math::linalg::Matrix build_ml_x(const std::vector<std::vector<double>>& data,
                                       const JsonValue& options, const std::string& method) {
    const std::vector<double>& flat = data_at(data, 0, "ml", method);
    int rows = options.value_or("rows", 0);
    int cols = options.value_or("columns", 1);
    if (rows <= 0) rows = cols > 0 ? static_cast<int>(flat.size()) / cols : 0;
    if (flat.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols))
        throw std::runtime_error("ml predictors hold " + std::to_string(flat.size()) +
                                 " values, expected rows * columns = " +
                                 std::to_string(rows * cols));
    return math::linalg::Matrix(rows, cols, flat);
}

// Builds the new-data matrix from data[2] plus `predict_rows` and the same `columns`.
inline math::linalg::Matrix build_ml_newdata(const std::vector<std::vector<double>>& data,
                                             const JsonValue& options,
                                             const std::string& method) {
    const std::vector<double>& flat = data_at(data, 2, "ml", method);
    int cols = options.value_or("columns", 1);
    int rows = options.value_or("predict_rows", 0);
    if (rows <= 0) rows = cols > 0 ? static_cast<int>(flat.size()) / cols : 0;
    if (flat.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols))
        throw std::runtime_error("ml new data holds " + std::to_string(flat.size()) +
                                 " values, expected predict_rows * columns = " +
                                 std::to_string(rows * cols));
    return math::linalg::Matrix(rows, cols, flat);
}

// Flattens a k-by-p vector-of-rows into a ToolboxResult with dims.
inline ToolboxResult ml_matrix_result(const std::vector<std::vector<double>>& m) {
    ToolboxResult r;
    int rows = static_cast<int>(m.size());
    int cols = rows > 0 ? static_cast<int>(m[0].size()) : 0;
    for (const std::vector<double>& row : m)
        for (double v : row) r.values.push_back(v);
    r.dims = {rows, cols};
    return r;
}

// Flattens a Matrix into a ToolboxResult with dims.
inline ToolboxResult ml_matrix_result(const math::linalg::Matrix& m) {
    ToolboxResult r;
    for (int i = 0; i < m.number_of_rows(); ++i)
        for (int j = 0; j < m.number_of_columns(); ++j) r.values.push_back(m(i, j));
    r.dims = {m.number_of_rows(), m.number_of_columns()};
    return r;
}

inline ToolboxResult ml_vector_result(const std::vector<double>& v) {
    ToolboxResult r;
    r.values = v;
    return r;
}

inline ToolboxResult ml_vector_result(const std::vector<int>& v) {
    ToolboxResult r;
    r.values.reserve(v.size());
    for (int x : v) r.values.push_back(static_cast<double>(x));
    return r;
}

// Resolves the `local_method` option to the ported LocalMethod enum.
//
// DELIBERATELY SEPARATE from optimizer_runner.hpp's `parse_local_method`, and it accepts MORE:
// that one is shared by `mlsl` and `multi_start`, which construct only BFGS / NelderMead /
// Powell (ADAM and GradientDescent throw "Unsupported local method" inside both, so rejecting
// them by name there is clearer than surfacing the inner message).
// `GeneralizedLinearModel.SetOptimizer` constructs all FIVE. The asymmetry is upstream's, so the
// two option surfaces genuinely differ and one shared parser would have to be wrong for one of
// them.
inline math::optimization::LocalMethod parse_glm_local_method(const std::string& s) {
    namespace opt = math::optimization;
    if (s == "nelder_mead") return opt::LocalMethod::NelderMead;
    if (s == "bfgs") return opt::LocalMethod::BFGS;
    if (s == "powell") return opt::LocalMethod::Powell;
    if (s == "adam") return opt::LocalMethod::ADAM;
    if (s == "gradient_descent") return opt::LocalMethod::GradientDescent;
    throw std::runtime_error("unknown local method '" + s +
                             "'; expected nelder_mead, bfgs, powell, adam, or gradient_descent");
}

// Resolves the `link` option to the ported LinkFunctionType enum. Only the five families
// GeneralizedLinearModel implements a log-likelihood for are accepted; the other two
// LinkFunctionType members (yeo_johnson, fisher_z) have no GLM family and would throw from
// inside the objective on the first evaluation, so they are rejected here by name instead.
inline functions::LinkFunctionType parse_glm_link(const std::string& s) {
    using functions::LinkFunctionType;
    if (s == "identity") return LinkFunctionType::Identity;
    if (s == "log") return LinkFunctionType::Log;
    if (s == "logit") return LinkFunctionType::Logit;
    if (s == "probit") return LinkFunctionType::Probit;
    if (s == "complementary_log_log") return LinkFunctionType::ComplementaryLogLog;
    throw std::runtime_error(
        "unknown glm link '" + s +
        "'; expected identity, log, logit, probit, or complementary_log_log");
}

// Normalizes an ML enum token by lowercasing ASCII letters and dropping '_' / '-' / spaces so
// both snake_case and C# PascalCase spellings resolve through one parser.
inline std::string normalize_ml_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '_' || c == '-' || c == ' ') continue;
        out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    return out;
}

inline mlns::GaussianProcessKernel parse_gpr_kernel(const std::string& s) {
    const std::string k = normalize_ml_token(s);
    if (k == "squaredexponential" || k == "rbf" || k == "se")
        return mlns::GaussianProcessKernel::SquaredExponential;
    if (k == "matern32") return mlns::GaussianProcessKernel::Matern32;
    if (k == "matern52") return mlns::GaussianProcessKernel::Matern52;
    if (k == "exponential" || k == "matern12") return mlns::GaussianProcessKernel::Exponential;
    throw std::runtime_error(
        "unknown gpr kernel '" + s +
        "'; expected squared_exponential, matern32, matern52, or exponential");
}

inline mlns::GaussianProcessMean parse_gpr_mean(const std::string& s) {
    const std::string k = normalize_ml_token(s);
    if (k == "zero") return mlns::GaussianProcessMean::Zero;
    if (k == "constant") return mlns::GaussianProcessMean::Constant;
    if (k == "linear") return mlns::GaussianProcessMean::Linear;
    throw std::runtime_error("unknown gpr mean '" + s + "'; expected zero, constant, or linear");
}

inline mlns::VariogramModel parse_variogram_model(const std::string& s) {
    const std::string k = normalize_ml_token(s);
    if (k == "spherical") return mlns::VariogramModel::Spherical;
    if (k == "exponential") return mlns::VariogramModel::Exponential;
    if (k == "gaussian") return mlns::VariogramModel::Gaussian;
    throw std::runtime_error("unknown variogram model '" + s +
                             "'; expected spherical, exponential, or gaussian");
}

inline mlns::KrigingType parse_kriging_type(const std::string& s) {
    const std::string k = normalize_ml_token(s);
    if (k == "simple") return mlns::KrigingType::Simple;
    if (k == "ordinary") return mlns::KrigingType::Ordinary;
    if (k == "universal") return mlns::KrigingType::Universal;
    throw std::runtime_error("unknown kriging type '" + s +
                             "'; expected simple, ordinary, or universal");
}

inline mlns::PrincipalComponentBasis parse_pca_basis(const std::string& s) {
    const std::string k = normalize_ml_token(s);
    if (k == "covariance" || k == "cov") return mlns::PrincipalComponentBasis::Covariance;
    if (k == "correlation" || k == "cor" || k == "corr")
        return mlns::PrincipalComponentBasis::Correlation;
    throw std::runtime_error("unknown pca basis '" + s + "'; expected covariance or correlation");
}

// Packs a PredictionResult {mean, variance} as an n-by-2 row-major ToolboxResult.
inline ToolboxResult ml_prediction_result(
    const mlns::GaussianProcessRegression::PredictionResult& pred) {
    ToolboxResult r;
    const int n = static_cast<int>(pred.mean.size());
    r.values.reserve(static_cast<std::size_t>(n) * 2U);
    for (int i = 0; i < n; ++i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        r.values.push_back(pred.mean[ui]);
        r.values.push_back(pred.variance[ui]);
    }
    r.names = {"mean", "variance"};
    r.dims = {n, 2};
    return r;
}

// Builds a row-major Matrix from a flat vector with an explicit column count and optional rows.
inline math::linalg::Matrix build_ml_matrix_from_flat(const std::vector<double>& flat, int rows,
                                                      int cols, const std::string& label) {
    if (cols <= 0) throw std::invalid_argument(label + ": column count must be positive");
    if (rows <= 0) rows = static_cast<int>(flat.size()) / cols;
    if (rows < 0 ||
        flat.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols)) {
        throw std::runtime_error(label + " holds " + std::to_string(flat.size()) +
                                 " values, expected rows * columns = " +
                                 std::to_string(rows) + " * " + std::to_string(cols));
    }
    return math::linalg::Matrix(rows, cols, flat);
}

// Builds and trains (or conditions with fixed hyperparameters) a GaussianProcessRegression model.
inline mlns::GaussianProcessRegression build_and_train_gpr(const math::linalg::Matrix& x,
                                                           const math::linalg::Vector& y,
                                                           const JsonValue& options) {
    const mlns::GaussianProcessKernel kernel =
        parse_gpr_kernel(options.value_or("kernel", "matern52"));
    const mlns::GaussianProcessMean mean = parse_gpr_mean(options.value_or("mean", "constant"));
    mlns::GaussianProcessRegression gpr(x, y, kernel, mean);
    gpr.set_use_ard(options.value_or("use_ard", true));
    if (options.contains("number_of_restarts") && !options.at("number_of_restarts").is_null()) {
        gpr.set_number_of_restarts(options.at("number_of_restarts").as_int());
    } else if (options.contains("restarts") && !options.at("restarts").is_null()) {
        gpr.set_number_of_restarts(options.at("restarts").as_int());
    }
    if (options.contains("seed") && !options.at("seed").is_null()) {
        gpr.set_prng_seed(options.at("seed").as_int());
    } else if (options.contains("prng_seed") && !options.at("prng_seed").is_null()) {
        gpr.set_prng_seed(options.at("prng_seed").as_int());
    }
    gpr.set_max_iterations(options.value_or("max_iterations", 200));
    gpr.set_tolerance(options.value_or("tolerance", 1e-5));

    const bool has_sf2 =
        options.contains("signal_variance") && !options.at("signal_variance").is_null();
    const std::string ell_key =
        (options.contains("length_scales") && !options.at("length_scales").is_null())
            ? "length_scales"
            : ((options.contains("length_scale") && !options.at("length_scale").is_null())
                   ? "length_scale"
                   : "");
    const bool has_ell = !ell_key.empty();
    const bool has_sn2 =
        options.contains("noise_variance") && !options.at("noise_variance").is_null();

    if (has_sf2 != has_ell) {
        throw std::invalid_argument(
            "gpr fixed hyperparameters require both 'signal_variance' and 'length_scales'");
    }
    if (has_sf2 && has_ell) {
        std::vector<double> ell;
        const JsonValue& ell_val = options.at(ell_key);
        if (ell_val.type() == JsonValue::Type::Number) {
            ell = {ell_val.as_double()};
        } else {
            ell = ell_val.as_double_vector();
        }
        gpr.set_hyperparameters(options.at("signal_variance").as_double(), ell,
                                has_sn2 ? options.at("noise_variance").as_double() : 0.0);
    } else if (has_sn2) {
        gpr.train(options.at("noise_variance").as_double());
    } else {
        gpr.train();
    }
    return gpr;
}

inline double require_kriging_option(const JsonValue& options, const char* key,
                                     const std::string& method) {
    if (!options.contains(key) || options.at(key).is_null()) {
        throw std::runtime_error("toolbox method 'ml." + method + "' requires a '" + key +
                                 "' option");
    }
    return options.at(key).as_double();
}

inline mlns::Kriging build_kriging(const math::linalg::Matrix& x, const math::linalg::Vector& y,
                                   const JsonValue& options, const std::string& method) {
    const mlns::VariogramModel model =
        parse_variogram_model(options.value_or("model", "spherical"));
    const double nugget = options.value_or("nugget", 0.0);
    const double partial_sill = require_kriging_option(options, "partial_sill", method);
    const double range = require_kriging_option(options, "range", method);
    const mlns::KrigingType type = parse_kriging_type(options.value_or("type", "ordinary"));
    const double mean = options.value_or("mean", 0.0);
    return mlns::Kriging(x, y, model, nugget, partial_sill, range, type, mean);
}

inline mlns::ElasticNetRegression build_elastic_net(const math::linalg::Matrix& x,
                                                    const math::linalg::Vector& y,
                                                    const JsonValue& options) {
    mlns::ElasticNetRegression model(x, y);
    model.set_alpha(options.value_or("alpha", 1.0));
    if (options.contains("number_of_lambdas") && !options.at("number_of_lambdas").is_null()) {
        model.set_number_of_lambdas(options.at("number_of_lambdas").as_int());
    } else if (options.contains("n_lambdas") && !options.at("n_lambdas").is_null()) {
        model.set_number_of_lambdas(options.at("n_lambdas").as_int());
    }
    if (options.contains("lambda_min_ratio") && !options.at("lambda_min_ratio").is_null()) {
        model.set_lambda_min_ratio(options.at("lambda_min_ratio").as_double());
    }

    const bool has_single_lambda = options.contains("lambda") && !options.at("lambda").is_null();
    const std::string lambdas_key =
        (options.contains("lambdas") && !options.at("lambdas").is_null())
            ? "lambdas"
            : ((options.contains("user_lambdas") && !options.at("user_lambdas").is_null())
                   ? "user_lambdas"
                   : "");
    if (has_single_lambda && !lambdas_key.empty()) {
        throw std::invalid_argument(
            "elastic_net: specify either 'lambda' or 'lambdas', not both");
    }
    if (has_single_lambda) {
        model.set_user_lambdas({options.at("lambda").as_double()});
    } else if (!lambdas_key.empty()) {
        model.set_user_lambdas(options.at(lambdas_key).as_double_vector());
    }

    model.set_standardize(options.value_or("standardize", true));
    if (options.contains("has_intercept") && !options.at("has_intercept").is_null()) {
        model.set_has_intercept(options.at("has_intercept").as_bool());
    } else {
        model.set_has_intercept(options.value_or("intercept", true));
    }
    model.set_tolerance(options.value_or("tolerance", 1e-7));
    model.set_max_iterations(options.value_or("max_iterations", 100000));
    if (options.contains("penalty_factors") && !options.at("penalty_factors").is_null()) {
        model.set_penalty_factors(options.at("penalty_factors").as_double_vector());
    }
    return model;
}

inline void run_elastic_net_cv(mlns::ElasticNetRegression& model, const JsonValue& options) {
    if (options.contains("fold_ids") && !options.at("fold_ids").is_null()) {
        const auto& items = options.at("fold_ids").items();
        std::vector<int> fold_ids;
        fold_ids.reserve(items.size());
        for (const JsonValue& item : items) fold_ids.push_back(item.as_int());
        model.cross_validate(fold_ids);
    } else {
        model.cross_validate(options.value_or("folds", 10), options.value_or("seed", 12345));
    }
}

inline ToolboxResult run_ml(const std::string& method,
                            const std::vector<std::vector<double>>& data,
                            const JsonValue& options) {
    // --- Unsupervised: Jenks natural breaks (a one-dimensional classifier) ---------------
    if (method == "jenks_breaks" || method == "jenks_gvf" || method == "jenks_clusters") {
        const std::vector<double>& x = data_at(data, 0, "ml", method);
        int n_clusters = options.value_or("n_clusters", 2);
        bool is_sorted = options.value_or("is_data_sorted", false);
        mlns::JenksNaturalBreaks jenks(x, n_clusters, is_sorted);
        if (method == "jenks_breaks") return ml_vector_result(jenks.breaks());
        if (method == "jenks_gvf") return scalar(jenks.goodness_of_variance_fit());
        ToolboxResult r;
        for (const mlns::JenksCluster& c : jenks.clusters()) {
            r.values.push_back(static_cast<double>(c.start_index()));
            r.values.push_back(static_cast<double>(c.end_index()));
            r.values.push_back(static_cast<double>(c.count()));
            r.values.push_back(c.min_value());
            r.values.push_back(c.max_value());
            r.values.push_back(c.sum());
            r.values.push_back(c.average());
            r.values.push_back(c.variance());
        }
        r.names = {"start_index", "end_index", "count", "min",
                   "max",         "sum",       "average", "variance"};
        r.dims = {static_cast<int>(jenks.clusters().size()), 8};
        return r;
    }

    // --- Unsupervised: k-means ------------------------------------------------------------
    if (method == "kmeans_means" || method == "kmeans_labels" || method == "kmeans_iterations") {
        mlns::KMeans k_means(build_ml_x(data, options, method), options.value_or("k", 2));
        k_means.set_max_iterations(options.value_or("max_iterations", 1000));
        k_means.train(options.value_or("seed", -1), options.value_or("kmeans_plus_plus", true));
        if (method == "kmeans_means") return ml_matrix_result(k_means.means());
        if (method == "kmeans_labels") return ml_vector_result(k_means.labels());
        return scalar(static_cast<double>(k_means.iterations()));
    }

    // --- Unsupervised: Gaussian mixture model ---------------------------------------------
    if (method == "gmm_means" || method == "gmm_weights" || method == "gmm_labels" ||
        method == "gmm_sigmas" || method == "gmm_log_likelihood" || method == "gmm_iterations") {
        mlns::GaussianMixtureModel gmm(build_ml_x(data, options, method),
                                       options.value_or("k", 2));
        gmm.set_max_iterations(options.value_or("max_iterations", 1000));
        gmm.set_tolerance(options.value_or("tolerance", 1e-8));
        gmm.train(options.value_or("seed", -1), options.value_or("kmeans_plus_plus", true));
        if (method == "gmm_means") return ml_matrix_result(gmm.means());
        if (method == "gmm_weights") return ml_vector_result(gmm.weights());
        if (method == "gmm_labels") return ml_vector_result(gmm.labels());
        if (method == "gmm_log_likelihood") return scalar(gmm.log_likelihood());
        if (method == "gmm_iterations") return scalar(static_cast<double>(gmm.iterations()));
        // gmm_sigmas: the k covariance matrices stacked vertically.
        ToolboxResult r;
        int p = gmm.dimension();
        for (const math::linalg::Matrix& s : gmm.sigmas())
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < p; ++j) r.values.push_back(s(i, j));
        r.dims = {gmm.k() * p, p};
        return r;
    }

    // --- Unsupervised: principal component analysis ---------------------------------------
    if (method == "pca_summary" || method == "pca_components" || method == "pca_loadings" ||
        method == "pca_scores" || method == "pca_transform" ||
        method == "pca_inverse_transform") {
        const mlns::PrincipalComponentBasis basis =
            parse_pca_basis(options.value_or("basis", "covariance"));
        int n_components = 0;
        if (options.contains("n_components") && !options.at("n_components").is_null()) {
            n_components = options.at("n_components").as_int();
        } else if (options.contains("number_of_components") &&
                   !options.at("number_of_components").is_null()) {
            n_components = options.at("number_of_components").as_int();
        }
        mlns::PrincipalComponentAnalysis pca(build_ml_x(data, options, method), basis,
                                             n_components);
        pca.train();
        if (method == "pca_components") return ml_matrix_result(pca.components());
        if (method == "pca_loadings") return ml_matrix_result(pca.loadings());
        if (method == "pca_scores") return ml_matrix_result(pca.scores());
        if (method == "pca_transform" || method == "pca_inverse_transform") {
            if (data.size() < 2) {
                throw std::runtime_error("toolbox method 'ml." + method +
                                         "' needs new data in data[1] (2 vectors) or data[2] (3 "
                                         "vectors), got " +
                                         std::to_string(data.size()));
            }
            const std::vector<double>& flat = data.size() >= 3 ? data[2] : data[1];
            const int predict_rows = options.value_or("predict_rows", 0);
            if (method == "pca_transform") {
                math::linalg::Matrix nd = build_ml_matrix_from_flat(
                    flat, predict_rows, pca.number_of_features(), "ml pca_transform new data");
                return ml_matrix_result(pca.transform(nd));
            }
            math::linalg::Matrix scores = build_ml_matrix_from_flat(
                flat, predict_rows, pca.number_of_components(),
                "ml pca_inverse_transform scores");
            return ml_matrix_result(pca.inverse_transform(scores));
        }
        // pca_summary
        ToolboxResult r;
        const int k = pca.number_of_components();
        const int p = pca.number_of_features();
        r.values.push_back(static_cast<double>(pca.number_of_samples()));
        r.names.push_back("n_samples");
        r.values.push_back(static_cast<double>(p));
        r.names.push_back("n_features");
        r.values.push_back(static_cast<double>(k));
        r.names.push_back("n_components");
        r.values.push_back(pca.total_variance());
        r.names.push_back("total_variance");
        for (int i = 0; i < k; ++i) {
            r.values.push_back(pca.explained_variance()[static_cast<std::size_t>(i)]);
            r.names.push_back("explained_variance_" + std::to_string(i));
        }
        for (int i = 0; i < k; ++i) {
            r.values.push_back(pca.explained_variance_ratio()[static_cast<std::size_t>(i)]);
            r.names.push_back("explained_variance_ratio_" + std::to_string(i));
        }
        for (int i = 0; i < k; ++i) {
            r.values.push_back(
                pca.cumulative_explained_variance_ratio()[static_cast<std::size_t>(i)]);
            r.names.push_back("cumulative_variance_ratio_" + std::to_string(i));
        }
        for (int i = 0; i < k; ++i) {
            r.values.push_back(pca.singular_values()[static_cast<std::size_t>(i)]);
            r.names.push_back("singular_values_" + std::to_string(i));
        }
        for (int j = 0; j < p; ++j) {
            r.values.push_back(pca.means()[static_cast<std::size_t>(j)]);
            r.names.push_back("means_" + std::to_string(j));
        }
        for (int j = 0; j < p; ++j) {
            r.values.push_back(pca.scales()[static_cast<std::size_t>(j)]);
            r.names.push_back("scales_" + std::to_string(j));
        }
        return r;
    }

    // --- Variogram evaluation: lag distances h in data[0] only ----------------------------
    if (method == "kriging_semivariance" || method == "kriging_covariance") {
        const std::vector<double>& lags = data_at(data, 0, "ml", method);
        const mlns::VariogramModel model =
            parse_variogram_model(options.value_or("model", "spherical"));
        const double nugget = options.value_or("nugget", 0.0);
        const double partial_sill = require_kriging_option(options, "partial_sill", method);
        const double range = require_kriging_option(options, "range", method);
        mlns::Kriging krig(math::linalg::Matrix(1, 1, {0.0}), std::vector<double>{0.0}, model,
                           nugget, partial_sill, range, mlns::KrigingType::Simple, 0.0);
        std::vector<double> out;
        out.reserve(lags.size());
        for (double h : lags) {
            out.push_back(method == "kriging_semivariance" ? krig.semivariance(h)
                                                           : krig.covariance(h));
        }
        return ml_vector_result(out);
    }

    // --- Supervised: they all take a response in data[1] -----------------------------------
    //
    // The method name is validated BEFORE the training data is read, so an unknown method reports
    // itself rather than surfacing "ml method 'bogus' needs 2 data vector(s)" from `data_at` --
    // the same single-dispatch discipline models/data_frame_runner.hpp adopted after the P4
    // whole-branch review (finding C7).
    static const std::vector<std::string> kSupervised = {
        "decision_tree_predict",         "random_forest_predict",
        "knn_predict",                   "knn_neighbors",
        "knn_bootstrap_predict",         "knn_prediction_intervals",
        "naive_bayes_means",             "naive_bayes_sds",
        "naive_bayes_priors",            "naive_bayes_classes",
        "naive_bayes_predict",           "glm_fit",
        "glm_covariance",                "glm_residuals",
        "glm_predict",                   "glm_predict_intervals",
        "gpr_fit",                       "gpr_predict",
        "gpr_predict_with_variance",     "gpr_predict_intervals",
        "gpr_loo",                       "kriging_fit",
        "kriging_predict",               "kriging_predict_with_variance",
        "kriging_cross_validate",        "elastic_net_fit",
        "elastic_net_path",              "elastic_net_coefficients",
        "elastic_net_predict",           "elastic_net_cv",
        "elastic_net_cv_curve"};
    if (std::find(kSupervised.begin(), kSupervised.end(), method) == kSupervised.end())
        throw std::runtime_error("unknown ml method: " + method);

    math::linalg::Matrix x = build_ml_x(data, options, method);
    math::linalg::Vector y(data_at(data, 1, "ml", method));

    if (method == "decision_tree_predict") {
        mlns::DecisionTree tree(x, y, options.value_or("seed", -1));
        tree.set_is_regression(options.value_or("is_regression", true));
        if (options.contains("features")) tree.set_features(options.at("features").as_int());
        tree.set_minimum_split_size(options.value_or("minimum_split_size", 2));
        tree.set_max_depth(options.value_or("max_depth", 100));
        tree.train();
        math::linalg::Matrix nd = build_ml_newdata(data, options, method);
        std::optional<std::vector<double>> p = tree.predict(nd);
        if (!p.has_value())
            throw std::runtime_error("ml decision_tree_predict: the new data has " +
                                     std::to_string(nd.number_of_columns()) +
                                     " columns, expected " + std::to_string(tree.dimensions()));
        return ml_vector_result(*p);
    }

    if (method == "random_forest_predict") {
        mlns::RandomForest rf(x, y, options.value_or("seed", -1));
        rf.set_is_regression(options.value_or("is_regression", true));
        if (options.contains("features")) rf.set_features(options.at("features").as_int());
        rf.set_minimum_split_size(options.value_or("minimum_split_size", 2));
        rf.set_max_depth(options.value_or("max_depth", 100));
        rf.set_number_of_trees(options.value_or("number_of_trees", 1000));
        rf.train();
        std::optional<math::linalg::Matrix> p =
            rf.predict(build_ml_newdata(data, options, method), options.value_or("alpha", 0.1));
        if (!p.has_value())
            throw std::runtime_error(
                "ml random_forest_predict: the new data column count does not match the training "
                "matrix");
        ToolboxResult r = ml_matrix_result(*p);
        r.names = {"lower", "median", "upper", "mean"};
        return r;
    }

    if (method == "knn_predict" || method == "knn_neighbors" ||
        method == "knn_bootstrap_predict" || method == "knn_prediction_intervals") {
        mlns::KNearestNeighbors knn(x, y, options.value_or("k", 1));
        knn.set_is_regression(options.value_or("is_regression", true));
        math::linalg::Matrix nd = build_ml_newdata(data, options, method);
        if (method == "knn_neighbors") {
            std::optional<std::vector<int>> n = knn.get_neighbors(nd);
            if (!n.has_value()) throw std::runtime_error("ml knn_neighbors: invalid new data");
            ToolboxResult r = ml_vector_result(*n);
            r.dims = {nd.number_of_rows(), knn.k()};
            return r;
        }
        if (method == "knn_prediction_intervals") {
            math::linalg::Matrix pi =
                knn.prediction_intervals(nd, options.value_or("seed", -1),
                                          options.value_or("realizations", 1000),
                                          options.value_or("alpha", 0.1));
            ToolboxResult r = ml_matrix_result(pi);
            r.names = {"lower", "median", "upper", "mean"};
            return r;
        }
        std::optional<std::vector<double>> p =
            method == "knn_predict" ? knn.predict(nd)
                                     : knn.bootstrap_predict(nd, options.value_or("seed", -1));
        if (!p.has_value())
            throw std::runtime_error("ml " + method + ": the new data has " +
                                     std::to_string(nd.number_of_columns()) +
                                     " columns, expected " +
                                     std::to_string(knn.number_of_features()));
        return ml_vector_result(*p);
    }

    if (method == "naive_bayes_means" || method == "naive_bayes_sds" ||
        method == "naive_bayes_priors" || method == "naive_bayes_classes" ||
        method == "naive_bayes_predict") {
        mlns::NaiveBayes nb(x, y);
        if (method == "naive_bayes_classes") return ml_vector_result(nb.classes());
        nb.train();
        if (method == "naive_bayes_means") return ml_matrix_result(nb.means());
        if (method == "naive_bayes_sds") return ml_matrix_result(nb.standard_deviations());
        if (method == "naive_bayes_priors") return ml_vector_result(nb.priors());
        std::optional<std::vector<double>> p = nb.predict(build_ml_newdata(data, options, method));
        if (!p.has_value())
            throw std::runtime_error(
                "ml naive_bayes_predict: the new data column count does not match the training "
                "matrix");
        return ml_vector_result(*p);
    }

    if (method == "glm_fit" || method == "glm_covariance" || method == "glm_residuals" ||
        method == "glm_predict" || method == "glm_predict_intervals") {
        mlns::GeneralizedLinearModel model(
            x, y, options.value_or("intercept", true),
            parse_glm_link(options.value_or("link", "identity")));
        model.set_use_robust_se(options.value_or("robust_se", false));
        if (options.contains("local_method"))
            model.set_optimizer(parse_glm_local_method(options.at("local_method").as_string()));
        model.train();

        if (method == "glm_covariance") return ml_matrix_result(model.covariance());
        if (method == "glm_residuals") return ml_vector_result(model.residuals());
        if (method == "glm_predict")
            return ml_vector_result(model.predict(build_ml_newdata(data, options, method)));
        if (method == "glm_predict_intervals") {
            ToolboxResult r = ml_matrix_result(model.predict_intervals(
                build_ml_newdata(data, options, method), options.value_or("alpha", 0.1)));
            r.names = {"lower", "mean", "upper"};
            return r;
        }
        // glm_fit: the same flat named shape the `regression` group's `fit` returns.
        ToolboxResult r;
        const std::vector<double>& beta = model.parameters();
        for (std::size_t i = 0; i < beta.size(); ++i) {
            r.values.push_back(beta[i]);
            r.names.push_back("beta_" + std::to_string(i + 1));
        }
        for (std::size_t i = 0; i < beta.size(); ++i) {
            r.values.push_back(model.parameter_standard_errors()[i]);
            r.names.push_back("se_" + std::to_string(i + 1));
        }
        for (std::size_t i = 0; i < beta.size(); ++i) {
            r.values.push_back(model.parameter_z_scores()[i]);
            r.names.push_back("z_" + std::to_string(i + 1));
        }
        for (std::size_t i = 0; i < beta.size(); ++i) {
            r.values.push_back(model.parameter_p_values()[i]);
            r.names.push_back("p_" + std::to_string(i + 1));
        }
        r.values.push_back(model.standard_error());                          r.names.push_back("sigma");
        r.values.push_back(static_cast<double>(model.degrees_of_freedom())); r.names.push_back("df");
        r.values.push_back(static_cast<double>(model.sample_size()));        r.names.push_back("n");
        r.values.push_back(model.aic());                                     r.names.push_back("aic");
        r.values.push_back(model.aicc());                                    r.names.push_back("aicc");
        r.values.push_back(model.bic());                                     r.names.push_back("bic");
        return r;
    }

    if (method == "gpr_fit" || method == "gpr_predict" || method == "gpr_predict_with_variance" ||
        method == "gpr_predict_intervals" || method == "gpr_loo") {
        mlns::GaussianProcessRegression gpr = build_and_train_gpr(x, y, options);
        if (method == "gpr_fit") {
            ToolboxResult r;
            const std::vector<double> ell = gpr.length_scales();
            const std::vector<double> beta = gpr.mean_coefficients();
            r.values.push_back(gpr.log_marginal_likelihood());
            r.names.push_back("log_marginal_likelihood");
            r.values.push_back(gpr.signal_variance());
            r.names.push_back("signal_variance");
            r.values.push_back(gpr.noise_variance());
            r.names.push_back("noise_variance");
            r.values.push_back(gpr.jitter());
            r.names.push_back("jitter");
            r.values.push_back(static_cast<double>(ell.size()));
            r.names.push_back("n_length_scales");
            for (std::size_t i = 0; i < ell.size(); ++i) {
                r.values.push_back(ell[i]);
                r.names.push_back("length_scale_" + std::to_string(i));
            }
            r.values.push_back(static_cast<double>(beta.size()));
            r.names.push_back("n_mean_coefficients");
            for (std::size_t i = 0; i < beta.size(); ++i) {
                r.values.push_back(beta[i]);
                r.names.push_back("mean_coef_" + std::to_string(i));
            }
            return r;
        }
        if (method == "gpr_loo") return ml_prediction_result(gpr.leave_one_out());
        math::linalg::Matrix nd = build_ml_newdata(data, options, method);
        if (method == "gpr_predict") return ml_vector_result(gpr.predict(nd));
        const bool include_noise = options.value_or("include_noise", false);
        if (method == "gpr_predict_with_variance")
            return ml_prediction_result(gpr.predict_with_variance(nd, include_noise));
        // gpr_predict_intervals
        ToolboxResult r = ml_matrix_result(
            gpr.predict_intervals(nd, options.value_or("alpha", 0.05), include_noise));
        r.names = {"lower", "mean", "upper"};
        return r;
    }

    if (method == "kriging_fit" || method == "kriging_predict" ||
        method == "kriging_predict_with_variance" || method == "kriging_cross_validate") {
        mlns::Kriging krig = build_kriging(x, y, options, method);
        if (method == "kriging_fit") {
            ToolboxResult r;
            const std::vector<double> trend = krig.trend_coefficients();
            r.values.push_back(krig.nugget());
            r.names.push_back("nugget");
            r.values.push_back(krig.partial_sill());
            r.names.push_back("partial_sill");
            r.values.push_back(krig.sill());
            r.names.push_back("sill");
            r.values.push_back(krig.range());
            r.names.push_back("range");
            r.values.push_back(krig.known_mean());
            r.names.push_back("known_mean");
            r.values.push_back(static_cast<double>(krig.sample_size()));
            r.names.push_back("n");
            r.values.push_back(static_cast<double>(krig.number_of_dimensions()));
            r.names.push_back("dimensions");
            r.values.push_back(static_cast<double>(trend.size()));
            r.names.push_back("n_trend_coefficients");
            for (std::size_t i = 0; i < trend.size(); ++i) {
                r.values.push_back(trend[i]);
                r.names.push_back("trend_" + std::to_string(i));
            }
            return r;
        }
        if (method == "kriging_cross_validate")
            return ml_prediction_result(krig.cross_validate());
        math::linalg::Matrix nd = build_ml_newdata(data, options, method);
        if (method == "kriging_predict") return ml_vector_result(krig.predict(nd));
        return ml_prediction_result(krig.predict_with_variance(nd));
    }

    if (method == "elastic_net_fit" || method == "elastic_net_path" ||
        method == "elastic_net_coefficients" || method == "elastic_net_predict" ||
        method == "elastic_net_cv" || method == "elastic_net_cv_curve") {
        mlns::ElasticNetRegression model = build_elastic_net(x, y, options);
        model.fit();
        const int m = static_cast<int>(model.lambdas().size());
        const int p = model.number_of_predictors();

        if (method == "elastic_net_coefficients") return ml_matrix_result(model.coefficients());

        if (method == "elastic_net_path") {
            ToolboxResult r;
            r.values.reserve(static_cast<std::size_t>(m) * 4U);
            for (int k = 0; k < m; ++k) {
                const std::size_t uk = static_cast<std::size_t>(k);
                r.values.push_back(model.lambdas()[uk]);
                r.values.push_back(model.intercepts()[uk]);
                r.values.push_back(model.deviance_ratio()[uk]);
                r.values.push_back(static_cast<double>(model.nonzero_count()[uk]));
            }
            r.names = {"lambda", "intercept", "deviance_ratio", "nonzero_count"};
            r.dims = {m, 4};
            return r;
        }

        if (method == "elastic_net_fit") {
            const int idx = options.value_or("lambda_index", m - 1);
            const std::vector<double> coefs = model.get_coefficients(idx);
            const std::size_t uidx = static_cast<std::size_t>(idx);
            ToolboxResult r;
            r.values.push_back(static_cast<double>(m));
            r.names.push_back("path_length");
            r.values.push_back(static_cast<double>(model.sample_size()));
            r.names.push_back("n");
            r.values.push_back(static_cast<double>(p));
            r.names.push_back("p");
            r.values.push_back(model.alpha());
            r.names.push_back("alpha");
            r.values.push_back(static_cast<double>(model.iterations()));
            r.names.push_back("iterations");
            r.values.push_back(model.converged() ? 1.0 : 0.0);
            r.names.push_back("converged");
            r.values.push_back(static_cast<double>(idx));
            r.names.push_back("lambda_index");
            r.values.push_back(model.lambdas()[uidx]);
            r.names.push_back("lambda");
            r.values.push_back(model.intercepts()[uidx]);
            r.names.push_back("intercept");
            r.values.push_back(model.deviance_ratio()[uidx]);
            r.names.push_back("deviance_ratio");
            r.values.push_back(static_cast<double>(model.nonzero_count()[uidx]));
            r.names.push_back("nonzero_count");
            for (int j = 0; j < p; ++j) {
                r.values.push_back(coefs[static_cast<std::size_t>(j)]);
                r.names.push_back("coef_" + std::to_string(j));
            }
            return r;
        }

        if (method == "elastic_net_predict") {
            math::linalg::Matrix nd = build_ml_newdata(data, options, method);
            int idx = m - 1;
            if (options.contains("s") && !options.at("s").is_null()) {
                const std::string sel = normalize_ml_token(options.at("s").as_string());
                run_elastic_net_cv(model, options);
                if (sel == "lambdamin" || sel == "min") {
                    idx = model.lambda_min_index();
                } else if (sel == "lambda1se" || sel == "1se" ||
                           sel == "lambdaonestandarderror") {
                    idx = model.lambda_one_standard_error_index();
                } else {
                    throw std::runtime_error(
                        "unknown elastic_net selection '" + options.at("s").as_string() +
                        "'; expected lambda_min or lambda_1se");
                }
            } else if (options.contains("lambda_index") && !options.at("lambda_index").is_null()) {
                idx = options.at("lambda_index").as_int();
            }
            return ml_vector_result(model.predict(nd, idx));
        }

        // elastic_net_cv / elastic_net_cv_curve
        run_elastic_net_cv(model, options);
        const std::vector<double>& cvm = model.cross_validation_error();
        const std::vector<double>& cvsd = model.cross_validation_standard_error();

        if (method == "elastic_net_cv_curve") {
            ToolboxResult r;
            r.values.reserve(static_cast<std::size_t>(m) * 6U);
            for (int k = 0; k < m; ++k) {
                const std::size_t uk = static_cast<std::size_t>(k);
                r.values.push_back(model.lambdas()[uk]);
                r.values.push_back(cvm[uk]);
                r.values.push_back(cvsd[uk]);
                r.values.push_back(model.intercepts()[uk]);
                r.values.push_back(model.deviance_ratio()[uk]);
                r.values.push_back(static_cast<double>(model.nonzero_count()[uk]));
            }
            r.names = {"lambda", "cvm", "cvsd", "intercept", "deviance_ratio", "nonzero_count"};
            r.dims = {m, 6};
            return r;
        }

        // elastic_net_cv
        const int imin = model.lambda_min_index();
        const int i1se = model.lambda_one_standard_error_index();
        const std::size_t umin = static_cast<std::size_t>(imin);
        const std::size_t u1se = static_cast<std::size_t>(i1se);
        ToolboxResult r;
        r.values.push_back(static_cast<double>(m));
        r.names.push_back("path_length");
        r.values.push_back(static_cast<double>(p));
        r.names.push_back("n_predictors");
        r.values.push_back(static_cast<double>(model.iterations()));
        r.names.push_back("iterations");
        r.values.push_back(model.converged() ? 1.0 : 0.0);
        r.names.push_back("converged");
        r.values.push_back(static_cast<double>(imin));
        r.names.push_back("lambda_min_index");
        r.values.push_back(static_cast<double>(i1se));
        r.names.push_back("lambda_1se_index");
        r.values.push_back(model.lambda_min());
        r.names.push_back("lambda_min");
        r.values.push_back(model.lambda_one_standard_error());
        r.names.push_back("lambda_1se");
        r.values.push_back(cvm[umin]);
        r.names.push_back("cvm_min");
        r.values.push_back(cvsd[umin]);
        r.names.push_back("cvsd_min");
        r.values.push_back(cvm[u1se]);
        r.names.push_back("cvm_1se");
        r.values.push_back(cvsd[u1se]);
        r.names.push_back("cvsd_1se");
        r.values.push_back(model.intercepts()[umin]);
        r.names.push_back("intercept_min");
        for (int j = 0; j < p; ++j) {
            r.values.push_back(model.coefficients()(imin, j));
            r.names.push_back("coef_min_" + std::to_string(j));
        }
        r.values.push_back(model.intercepts()[u1se]);
        r.names.push_back("intercept_1se");
        for (int j = 0; j < p; ++j) {
            r.values.push_back(model.coefficients()(i1se, j));
            r.names.push_back("coef_1se_" + std::to_string(j));
        }
        for (int k = 0; k < m; ++k) {
            r.values.push_back(cvm[static_cast<std::size_t>(k)]);
            r.names.push_back("cv_mse_" + std::to_string(k));
        }
        for (int k = 0; k < m; ++k) {
            r.values.push_back(cvsd[static_cast<std::size_t>(k)]);
            r.names.push_back("cv_se_" + std::to_string(k));
        }
        return r;
    }

    throw std::runtime_error("unknown ml method: " + method);
}

}  // namespace corehydro::numerics::support::detail
