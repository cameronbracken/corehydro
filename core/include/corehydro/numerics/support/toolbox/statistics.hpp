// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `statistics` group's dispatch arm: the running/summary accumulator (with its
// "resume from a prior state" path), product moments, L-moments (4-moment default or arbitrary
// `nmom`), ranks, median, percentiles (Type 7 and unweighted/weighted plotting-position),
// weighted plotting positions, Wilson score interval, Kish effective sample size, column-wise
// finite matrix statistics (means, variances, standard deviations, percentiles, L-moments),
// global sensitivity indices, and running covariance. Includes toolbox/common.hpp, which
// defines the shared ToolboxResult/data_at/scalar helpers used here.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/global_sensitivity.hpp"
#include "corehydro/numerics/data/plotting_positions.hpp"
#include "corehydro/numerics/data/running_covariance_matrix.hpp"
#include "corehydro/numerics/data/running_statistics.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

// Accepts both snake_case ("kaplan_meier") and C# PascalCase ("KaplanMeier").
inline numerics::data::plotting_positions::PlottingPositionType parse_plotting_position_token(
    const std::string& s) {
    using PP = numerics::data::plotting_positions::PlottingPositionType;
    std::string k;
    for (char c : s) {
        if (c != '_' && c != '-')
            k.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    if (k == "weibull") return PP::Weibull;
    if (k == "median") return PP::Median;
    if (k == "blom") return PP::Blom;
    if (k == "cunnane") return PP::Cunnane;
    if (k == "gringorten") return PP::Gringorten;
    if (k == "hazen") return PP::Hazen;
    if (k == "kaplanmeier") return PP::KaplanMeier;
    throw std::runtime_error("unknown plotting position '" + s +
                             "'; expected weibull, median, blom, cunnane, gringorten, hazen, "
                             "or kaplan_meier");
}

inline bool sorted_option(const JsonValue& options) {
    if (options.contains("sorted") && !options.at("sorted").is_null())
        return options.at("sorted").as_bool();
    return options.value_or("data_is_sorted", false);
}

inline ToolboxResult pack_column_vector_result(const std::vector<double>& stats,
                                               const std::vector<int>& excluded,
                                               bool include_excluded) {
    ToolboxResult r;
    if (!include_excluded) {
        r.values = stats;
        return r;
    }
    r.dims = {2, static_cast<int>(stats.size())};
    r.values.reserve(stats.size() * 2);
    r.values.insert(r.values.end(), stats.begin(), stats.end());
    for (int e : excluded) r.values.push_back(static_cast<double>(e));
    return r;
}

inline ToolboxResult pack_column_matrix_result(const std::vector<std::vector<double>>& mat,
                                               const std::vector<int>& excluded, int cols,
                                               bool include_excluded) {
    ToolboxResult r;
    int rows_out = static_cast<int>(mat.size()) + (include_excluded ? 1 : 0);
    r.dims = {rows_out, cols};
    r.values.reserve(static_cast<std::size_t>(rows_out) * static_cast<std::size_t>(cols));
    for (const auto& row : mat) r.values.insert(r.values.end(), row.begin(), row.end());
    if (include_excluded) {
        for (int e : excluded) r.values.push_back(static_cast<double>(e));
    }
    return r;
}

// Flattens a Matrix row-major into a plain vector<double> -- the shape run_running_covariance
// below needs to pack a mean vector and several size x size matrices into one ToolboxResult, and
// the shape the "state" option unpacks them back out of on the next call.
inline std::vector<double> flatten_matrix(const math::linalg::Matrix& m) {
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(m.number_of_rows() * m.number_of_columns()));
    for (int i = 0; i < m.number_of_rows(); ++i)
        for (int j = 0; j < m.number_of_columns(); ++j) out.push_back(m(i, j));
    return out;
}

inline ToolboxResult run_statistics(const std::string& method,
                                    const std::vector<std::vector<double>>& data,
                                    const JsonValue& options) {
    namespace nd = numerics::data;

    // Scalar-only method taking no data vectors.
    if (method == "wilson_score_interval") {
        double successes = options.at("successes").as_double();
        double trials = options.at("trials").as_double();
        double confidence_level = options.value_or("confidence_level", 0.95);
        auto [lo, hi] = nd::wilson_score_interval(successes, trials, confidence_level);
        ToolboxResult r;
        r.values = {lo, hi};
        r.names = {"lower", "upper"};
        return r;
    }

    const std::vector<double>& x = data_at(data, 0, "statistics", method);

    if (method == "summary" || method == "running") {
        // "running" seeds the accumulator from a prior state carried in the options; "summary"
        // is the same call with no prior state. One code path, so a chunked run and a one-shot
        // run can never disagree.
        nd::RunningStatistics rs;
        if (method == "running" && options.contains("state")) {
            const JsonValue& s = options.at("state");
            rs = nd::RunningStatistics::from_state(
                s.at("n").as_int(), s.at("m1").as_double(), s.at("m2").as_double(),
                s.at("m3").as_double(), s.at("m4").as_double(), s.at("minimum").as_double(),
                s.at("maximum").as_double());
        }
        rs.push(x);
        ToolboxResult r;
        r.values = {static_cast<double>(rs.count()), rs.minimum(), rs.maximum(), rs.mean(),
                    rs.variance(), rs.standard_deviation(), rs.coefficient_of_variation(),
                    rs.skewness(), rs.kurtosis(), rs.m1_state(), rs.m2_state(), rs.m3_state(),
                    rs.m4_state()};
        r.names = {"n", "minimum", "maximum", "mean", "variance", "sd", "cv", "skewness",
                   "kurtosis", "m1", "m2", "m3", "m4"};
        return r;
    }
    if (method == "product_moments") {
        ToolboxResult r;
        r.values = nd::product_moments(x);
        r.names = {"mean", "sd", "skewness", "kurtosis"};
        return r;
    }
    if (method == "l_moments") {
        ToolboxResult r;
        if (options.contains("nmom") && !options.at("nmom").is_null()) {
            int nmom = options.at("nmom").as_int();
            r.values = nd::linear_moments(x, nmom);
            r.names.reserve(static_cast<std::size_t>(nmom));
            for (int k = 0; k < nmom; ++k) {
                if (k == 0)
                    r.names.push_back("l1");
                else if (k == 1)
                    r.names.push_back("l2");
                else
                    r.names.push_back("t" + std::to_string(k + 1));
            }
            return r;
        }
        r.values = nd::linear_moments(x);
        r.names = {"l1", "l2", "t3", "t4"};
        return r;
    }
    if (method == "median") {
        return scalar(nd::median(x, sorted_option(options)));
    }
    if (method == "effective_sample_size") {
        return scalar(nd::effective_sample_size(x));
    }
    if (method == "ranks") {
        ToolboxResult r;
        r.values = nd::ranks_in_place(x);
        return r;
    }
    if (method == "percentile") {
        ToolboxResult r;
        bool sorted = sorted_option(options);
        const std::vector<double>& probs = data_at(data, 1, "statistics", method);
        if (data.size() > 2) {
            r.values = nd::percentile(x, probs, data[2], sorted);
        } else {
            for (double p : probs) r.values.push_back(nd::percentile(x, p, sorted));
        }
        return r;
    }
    if (method == "weighted_mean" || method == "weighted_variance" || method == "weighted_sd" ||
        method == "weighted_skewness" || method == "weighted_kurtosis") {
        const std::vector<double>& w = data_at(data, 1, "statistics", method);
        if (method == "weighted_mean") return scalar(nd::mean(x, w));
        std::string wt_str = options.value_or("weight_type", "frequency");
        for (char& c : wt_str)
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        nd::WeightType wt = nd::WeightType::Frequency;
        if (wt_str == "frequency")
            wt = nd::WeightType::Frequency;
        else if (wt_str == "reliability")
            wt = nd::WeightType::Reliability;
        else
            throw std::invalid_argument("unknown weight_type '" + wt_str +
                                        "'; expected frequency or reliability");
        if (method == "weighted_variance") return scalar(nd::variance(x, w, wt));
        if (method == "weighted_sd") return scalar(nd::standard_deviation(x, w, wt));
        if (method == "weighted_skewness") return scalar(nd::skewness(x, w, wt));
        return scalar(nd::kurtosis(x, w, wt));
    }
    if (method == "plotting_position_percentile") {
        if (!options.contains("plotting_position") || options.at("plotting_position").is_null())
            throw std::runtime_error(
                "toolbox method 'statistics.plotting_position_percentile' needs a "
                "'plotting_position' option");
        auto pp_type = parse_plotting_position_token(options.at("plotting_position").as_string());
        const std::vector<double>& probs = data_at(data, 1, "statistics", method);
        bool sorted = sorted_option(options);
        ToolboxResult r;
        if (data.size() > 2)
            r.values = nd::percentile(x, probs, data[2], pp_type, sorted);
        else
            r.values = nd::percentile(x, probs, pp_type, sorted);
        return r;
    }
    if (method == "weighted_plotting_positions") {
        const bool has_pp =
            options.contains("plotting_position") && !options.at("plotting_position").is_null();
        const bool has_alpha = options.contains("alpha") && !options.at("alpha").is_null();
        if (has_pp && has_alpha)
            throw std::invalid_argument(
                "toolbox method 'statistics.weighted_plotting_positions' accepts either "
                "'plotting_position' or 'alpha', not both");
        ToolboxResult r;
        if (has_alpha) {
            r.values = nd::plotting_positions::function(x, options.at("alpha").as_double());
        } else {
            auto pp_type =
                has_pp ? parse_plotting_position_token(options.at("plotting_position").as_string())
                       : nd::plotting_positions::PlottingPositionType::Weibull;
            r.values = nd::plotting_positions::function(x, pp_type);
        }
        return r;
    }
    if (method == "column_means" || method == "column_variances" ||
        method == "column_standard_deviations" || method == "column_percentiles" ||
        method == "column_linear_moments") {
        if (!options.contains("rows") || !options.contains("cols"))
            throw std::runtime_error("toolbox method 'statistics." + method +
                                     "' needs 'rows' and 'cols' options");
        int rows = options.at("rows").as_int();
        int cols = options.at("cols").as_int();
        if (rows < 0 || cols < 0)
            throw std::invalid_argument("toolbox method 'statistics." + method +
                                        "' matrix dimensions must be non-negative");
        const std::size_t ur = static_cast<std::size_t>(rows);
        const std::size_t uc = static_cast<std::size_t>(cols);
        bool include_excluded = options.value_or("include_excluded", false);
        std::vector<int> excluded;

        if (method == "column_means")
            return pack_column_vector_result(nd::column_means(x, ur, uc, excluded), excluded,
                                             include_excluded);
        if (method == "column_variances")
            return pack_column_vector_result(nd::column_variances(x, ur, uc, excluded), excluded,
                                             include_excluded);
        if (method == "column_standard_deviations")
            return pack_column_vector_result(nd::column_standard_deviations(x, ur, uc, excluded),
                                             excluded, include_excluded);
        if (method == "column_percentiles") {
            std::vector<double> probs;
            if (data.size() > 1) {
                probs = data[1];
            } else if (options.contains("p") && !options.at("p").is_null()) {
                const JsonValue& pv = options.at("p");
                if (pv.type() == JsonValue::Type::Array)
                    probs = pv.as_double_vector();
                else
                    probs = {pv.as_double()};
            } else {
                throw std::runtime_error(
                    "toolbox method 'statistics.column_percentiles' needs probabilities in "
                    "data[1] or options.p");
            }
            std::vector<std::vector<double>> mat;
            if (options.contains("plotting_position") &&
                !options.at("plotting_position").is_null()) {
                auto pp_type =
                    parse_plotting_position_token(options.at("plotting_position").as_string());
                mat = nd::column_percentiles(x, ur, uc, probs, pp_type, excluded);
            } else {
                mat = nd::column_percentiles(x, ur, uc, probs, excluded);
            }
            return pack_column_matrix_result(mat, excluded, cols, include_excluded);
        }

        // column_linear_moments
        std::vector<std::vector<double>> mat;
        if (options.contains("nmom") && !options.at("nmom").is_null()) {
            int nmom = options.at("nmom").as_int();
            if (nmom < 1) throw std::out_of_range("The number of L-moments must be at least 1.");
            if (nmom == 4) {
                mat = nd::column_linear_moments(x, ur, uc, excluded);
            } else {
                mat = nd::detail::finite_column_statistics(
                    x, ur, uc, static_cast<std::size_t>(nmom),
                    [nmom](const std::vector<double>& col) {
                        return nd::linear_moments(col, nmom);
                    },
                    excluded);
            }
        } else {
            mat = nd::column_linear_moments(x, ur, uc, excluded);
        }
        return pack_column_matrix_result(mat, excluded, cols, include_excluded);
    }
    if (method == "first_order_sobol" || method == "pawn" || method == "pawn_median" ||
        method == "borgonovo_delta") {
        const std::vector<double>& y = data_at(data, 1, "statistics", method);
        if (method == "first_order_sobol") {
            return scalar(nd::global_sensitivity::first_order_sobol(
                x, y, options.value_or("bins", 20)));
        }
        if (method == "pawn") {
            ToolboxResult r;
            r.values = nd::global_sensitivity::pawn(x, y, options.value_or("bins", 20));
            return r;
        }
        if (method == "pawn_median") {
            return scalar(nd::global_sensitivity::pawn_median(
                x, y, options.value_or("bins", 20)));
        }
        return scalar(nd::global_sensitivity::borgonovo_delta(
            x, y, options.value_or("x_bins", 20), options.value_or("y_bins", 20)));
    }
    if (method == "running_covariance") {
        // data holds one vector per variable (column), all the same length (the number of new
        // observations to push); this is the transpose of RunningCovarianceMatrix::push()'s
        // one-row-at-a-time C# shape, chosen so a caller's existing "list of series" convention
        // (every other multi-series toolbox method) carries over unchanged.
        if (data.empty())
            throw std::runtime_error("toolbox method 'statistics.running_covariance' needs at "
                                     "least one data vector (one per variable)");
        int size = static_cast<int>(data.size());
        int num_rows = static_cast<int>(data[0].size());
        for (const auto& col : data)
            if (static_cast<int>(col.size()) != num_rows)
                throw std::runtime_error("toolbox method 'statistics.running_covariance' needs "
                                         "every data vector to have the same length");

        nd::RunningCovarianceMatrix rcm(size);
        if (options.contains("state")) {
            const JsonValue& s = options.at("state");
            math::linalg::Matrix mean(size, 1, s.at("mean").as_double_vector());
            math::linalg::Matrix cov(size, size, s.at("covariance").as_double_vector());
            rcm = nd::RunningCovarianceMatrix::from_state(s.at("n").as_int(), mean, cov);
        }
        for (int i = 0; i < num_rows; ++i) {
            std::vector<double> row(static_cast<std::size_t>(size));
            for (int j = 0; j < size; ++j)
                row[static_cast<std::size_t>(j)] = data[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            rcm.push(row);
        }

        // Packed as [n, mean(size), covariance(size*size), sample_covariance(size*size),
        // sample_correlation(size*size), population_covariance(size*size),
        // population_correlation(size*size)], every matrix block flattened row-major (dims =
        // {size, size} describes each block's shape). Only n/mean/covariance are needed to
        // resume via "state"; the other four blocks are derived and returned for convenience.
        ToolboxResult r;
        r.values.push_back(static_cast<double>(rcm.n()));
        for (auto v : {rcm.mean(), rcm.covariance(), rcm.sample_covariance(), rcm.sample_correlation(),
                       rcm.population_covariance(), rcm.population_correlation()}) {
            std::vector<double> flat = flatten_matrix(v);
            r.values.insert(r.values.end(), flat.begin(), flat.end());
        }
        // No names: a single "n" label for one value out of 1 + size + 5*size^2 would invite a
        // future label-based lookup to silently read only position 0. The blocked layout is
        // documented above and addressed positionally (mirroring "spectra.autocorrelation",
        // the other dims-shaped result), not by name.
        r.dims = {size, size};
        return r;
    }
    throw std::runtime_error("unknown statistics method: " + method);
}

}  // namespace corehydro::numerics::support::detail
