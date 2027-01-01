// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `sampling` group's dispatch arm: `sobol` (the quasi-random low-discrepancy
// SobolSequence) and `stratify` (Stratify::XValues over one StratificationOptions). Includes
// toolbox/common.hpp, which defines the shared ToolboxResult/data_at/scalar helpers used here.
//
// Sobol's direction-numbers file (new-joe-kuo-6.21201) ships with each package under a
// language-specific location (R: inst/extdata, resolved with system.file(); Python:
// corehydropy's own data/ package directory, resolved with importlib.resources); path
// resolution is therefore a wrapper concern, not a core one -- the resolved path crosses in
// `options.path`, required even when `dimension == 1` (where SobolSequence never reads it).
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/sobol.hpp"
#include "corehydro/numerics/sampling/stratification_bin.hpp"
#include "corehydro/numerics/sampling/stratification_options.hpp"
#include "corehydro/numerics/sampling/stratify.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

inline numerics::sampling::Stratify::ImportanceDistribution parse_importance_distribution(
    const std::string& s) {
    using ID = numerics::sampling::Stratify::ImportanceDistribution;
    std::string k;
    for (char c : s) {
        if (c != '_' && c != '-')
            k.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    if (k == "uniform") return ID::Uniform;
    if (k == "normal") return ID::Normal;
    if (k == "gumbel") return ID::Gumbel;
    if (k == "log10uniform") return ID::Log10Uniform;
    throw std::invalid_argument("unknown importance distribution '" + s +
                                "'; expected uniform, normal, gumbel, or log10_uniform");
}

inline ToolboxResult pack_stratification_bins(
    const std::vector<numerics::sampling::StratificationBin>& bins) {
    ToolboxResult r;
    r.values.reserve(bins.size() * 4);
    for (const auto& b : bins) {
        r.values.push_back(b.lower_bound());
        r.values.push_back(b.upper_bound());
        r.values.push_back(b.midpoint());
        r.values.push_back(b.weight);
    }
    r.names = {"lower", "upper", "midpoint", "weight"};
    r.dims = {static_cast<int>(bins.size()), 4};
    return r;
}

inline std::vector<numerics::sampling::StratificationOptions> parse_stratification_options(
    const JsonValue& options, bool default_is_probability) {
    namespace ns = numerics::sampling;
    if (options.contains("options") && !options.at("options").is_null()) {
        std::vector<ns::StratificationOptions> list;
        for (const JsonValue& item : options.at("options").items()) {
            list.emplace_back(item.at("lower").as_double(), item.at("upper").as_double(),
                              item.at("bins").as_int(),
                              item.value_or("probability", default_is_probability));
        }
        return list;
    }
    return {ns::StratificationOptions(options.at("lower").as_double(),
                                      options.at("upper").as_double(),
                                      options.at("bins").as_int(),
                                      options.value_or("probability", default_is_probability))};
}

inline ToolboxResult run_sampling(const std::string& method,
                                  const std::vector<std::vector<double>>& data,
                                  const JsonValue& options) {
    namespace ns = numerics::sampling;
    (void)data;
    if (method == "sobol") {
        int dimension = options.value_or("dimension", 1);
        int n = options.value_or("n", 1);
        int skip = options.value_or("skip", 0);
        if (n < 0)
            throw std::out_of_range("sampling.sobol 'n' must be non-negative");
        if (skip < 0)
            throw std::out_of_range("sampling.sobol 'skip' must be non-negative");
        std::unique_ptr<ns::SobolSequence> sobol = options.contains("seed")
            ? std::make_unique<ns::SobolSequence>(dimension, options.at("path").as_string(),
                                                  options.at("seed").as_int())
            : std::make_unique<ns::SobolSequence>(dimension, options.at("path").as_string());
        ToolboxResult r;
        if (skip > 0) sobol->skip_to(skip);
        for (int i = 0; i < n; ++i) {
            std::vector<double> pt = sobol->next_double();
            r.values.insert(r.values.end(), pt.begin(), pt.end());
        }
        r.dims = {n, dimension};
        return r;
    }
    if (method == "stratify") {
        auto opts_list = parse_stratification_options(options, false);
        bool log_scale = options.value_or("logarithmic", false);
        auto bins = opts_list.size() == 1 ? ns::Stratify::XValues(opts_list[0], log_scale)
                                          : ns::Stratify::XValues(opts_list, log_scale);
        return pack_stratification_bins(bins);
    }
    if (method == "stratify_probabilities" || method == "stratify_exceedance_probabilities") {
        auto opts_list = parse_stratification_options(options, true);
        auto dist_type =
            parse_importance_distribution(options.value_or("importance", "uniform"));
        bool exhaustive = options.value_or("exhaustive", true);
        std::vector<ns::StratificationBin> bins;
        if (method == "stratify_probabilities") {
            bins = opts_list.size() == 1
                       ? ns::Stratify::Probabilities(opts_list[0], dist_type, exhaustive)
                       : ns::Stratify::Probabilities(opts_list, dist_type, exhaustive);
        } else {
            bins = opts_list.size() == 1
                       ? ns::Stratify::ExceedanceProbabilities(opts_list[0], dist_type, exhaustive)
                       : ns::Stratify::ExceedanceProbabilities(opts_list, dist_type, exhaustive);
        }
        return pack_stratification_bins(bins);
    }
    if (method == "mersenne_twister") {
        int n = options.value_or("n", 1);
        if (n < 0)
            throw std::out_of_range("sampling.mersenne_twister 'n' must be non-negative");
        ns::MersenneTwister rng = options.contains("seed") && !options.at("seed").is_null()
            ? ns::MersenneTwister(static_cast<std::uint32_t>(options.at("seed").as_int()))
            : ns::MersenneTwister();
        std::string kind = options.value_or("kind", "double");
        ToolboxResult r;
        r.values.reserve(static_cast<std::size_t>(n));
        if (kind == "double") {
            for (int i = 0; i < n; ++i) r.values.push_back(rng.next_double());
        } else if (kind == "int") {
            for (int i = 0; i < n; ++i) r.values.push_back(static_cast<double>(rng.next()));
        } else {
            throw std::invalid_argument("sampling.mersenne_twister 'kind' must be 'double' or 'int'");
        }
        return r;
    }
    throw std::runtime_error("unknown sampling method: " + method);
}

}  // namespace corehydro::numerics::support::detail
