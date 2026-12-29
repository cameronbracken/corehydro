// corehydro ADDITION -- toolbox group header, no upstream C# counterpart.
//
// Holds the `regional` group's dispatch arms over the ported Hosking-Wallis Regional Frequency
// Analysis layer (numerics/distributions/regional/, a port of the C#
// `Numerics.Distributions.Regional` namespace added in Numerics v2.3.0): RegionalData,
// RegionalGrowthCurve, and RegionalHomogeneityTest.
//
// DATA LAYOUT:
//   Default (`from_moments` false / omitted):
//     data[0 .. K-1]  one raw sample vector per site (NaN entries mark missing years and are
//                     omitted by RegionalData::from_samples; each site needs >= 4 finite values
//                     and positive sample mean).
//   Precomputed site L-moments (`from_moments: true`):
//     data[0]         record lengths n (length K, finite integers >= 1)
//     data[1]         site means l1 / index floods (length K)
//     data[2]         site L-CV values t = l2 / l1 (length K, positive)
//     data[3]         site L-skewness tau3 (length K)
//     data[4]         site L-kurtosis tau4 (length K)
//     data[5]         optional site tau5 (length K; omit or leave empty for NaN)
//   Direct regional growth-curve evaluation (empty `data` for `regional_growth_parameters`,
//   `regional_growth_factors`, or single-site `regional_site_quantiles` with `site_mean`):
//     options provides `l_cv`, `tau3`, and optional `tau4` directly instead of site `data`.
//
// Methods, their options, and their result shapes:
//
//   regional_summary             flat named result   options: from_moments, names, weights,
//                                                             significance (0.10 or 0.05)
//   regional_sites               dims {K, 7}, named  options: from_moments, names
//                                names: n, l1, l2, t, t3, t4, discordancy
//   regional_growth_parameters   flat named result   options: family, plus RegionalData options
//                                                             (and optional weights) OR l_cv/tau3/tau4
//   regional_growth_factors      m values            same plus probabilities
//   regional_site_quantiles      dims {K, m} OR      same plus probabilities and optional site_mean
//                                m values            (alias index_flood) for single-site scaling
//   regional_homogeneity         flat named result   options: from_moments, names, simulations (500),
//                                                             seed (12345), critical_value (1.64)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/regional/regional_data.hpp"
#include "corehydro/numerics/distributions/regional/regional_growth_curve.hpp"
#include "corehydro/numerics/distributions/regional/regional_homogeneity_test.hpp"
#include "corehydro/numerics/support/toolbox/common.hpp"

namespace corehydro::numerics::support::detail {

namespace regns = corehydro::numerics::distributions::regional;

// Normalizes a token by lowercasing ASCII letters and dropping '_' / '-' / spaces so both
// C# PascalCase names ("GeneralizedExtremeValue") and snake_case / short names ("gev",
// "generalized_extreme_value") resolve through one table.
inline std::string normalize_regional_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '_' || c == '-' || c == ' ') continue;
        out.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    return out;
}

// Resolves a regional growth curve family token to the ported UnivariateDistributionType enum.
// Accepts both C# names and Hosking-Wallis abbreviations for the six supported families.
inline distributions::UnivariateDistributionType parse_regional_family(const std::string& s) {
    using distributions::UnivariateDistributionType;
    const std::string k = normalize_regional_token(s);
    if (k == "glo" || k == "generalizedlogistic")
        return UnivariateDistributionType::GeneralizedLogistic;
    if (k == "gev" || k == "generalizedextremevalue")
        return UnivariateDistributionType::GeneralizedExtremeValue;
    if (k == "gno" || k == "generalizednormal")
        return UnivariateDistributionType::GeneralizedNormal;
    if (k == "pe3" || k == "pearsontypeiii" || k == "pearsontype3" || k == "pearson3" ||
        k == "pearsoniii")
        return UnivariateDistributionType::PearsonTypeIII;
    if (k == "gpa" || k == "generalizedpareto")
        return UnivariateDistributionType::GeneralizedPareto;
    if (k == "kap" || k == "kappa" || k == "kappafour" || k == "kappa4")
        return UnivariateDistributionType::KappaFour;
    throw std::runtime_error(
        "unknown regional growth curve family '" + s +
        "'; expected glo, gev, gno, pe3, gpa, or kappa_four (or their full C# names)");
}

// ASCII parameter names matching each supported growth curve family's GetParameters() order.
inline std::vector<std::string> regional_growth_parameter_names(
    distributions::UnivariateDistributionType type) {
    using distributions::UnivariateDistributionType;
    switch (type) {
        case UnivariateDistributionType::PearsonTypeIII:
            return {"mean", "sd", "skew"};
        case UnivariateDistributionType::KappaFour:
            return {"location", "scale", "shape_k", "shape_h"};
        case UnivariateDistributionType::GeneralizedLogistic:
        case UnivariateDistributionType::GeneralizedExtremeValue:
        case UnivariateDistributionType::GeneralizedNormal:
        case UnivariateDistributionType::GeneralizedPareto:
        default:
            return {"location", "scale", "shape"};
    }
}

// Builds RegionalData from either raw per-site samples (default) or precomputed site L-moments
// (`from_moments: true`, data = [n, l1, t (l_cv), t3, t4 (, t5)]).
inline regns::RegionalData build_regional_data(const std::vector<std::vector<double>>& data,
                                               const JsonValue& options,
                                               const std::string& method) {
    const bool from_moments = options.value_or("from_moments", false);
    std::vector<std::string> site_names;
    const bool has_names = options.contains("names") && !options.at("names").is_null();
    if (has_names) {
        const auto& items = options.at("names").items();
        site_names.reserve(items.size());
        for (const JsonValue& item : items) site_names.push_back(item.as_string());
    }

    if (!from_moments) {
        return regns::RegionalData::from_samples(data, site_names);
    }

    const std::vector<double>& n_raw = data_at(data, 0, "regional", method);
    const std::vector<double>& mean = data_at(data, 1, "regional", method);
    const std::vector<double>& l_cv = data_at(data, 2, "regional", method);
    const std::vector<double>& tau3 = data_at(data, 3, "regional", method);
    const std::vector<double>& tau4 = data_at(data, 4, "regional", method);
    const std::vector<double> tau5 =
        (data.size() >= 6 && !data[5].empty()) ? data[5] : std::vector<double>{};

    std::vector<int> record_lengths;
    record_lengths.reserve(n_raw.size());
    for (double v : n_raw) {
        if (!std::isfinite(v) || std::floor(v) != v ||
            v < static_cast<double>(std::numeric_limits<int>::min()) ||
            v > static_cast<double>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("regional record lengths must be finite integers.");
        }
        record_lengths.push_back(static_cast<int>(v));
    }

    if (!has_names) {
        site_names.reserve(record_lengths.size());
        for (std::size_t i = 0; i < record_lengths.size(); ++i)
            site_names.push_back(std::to_string(i + 1));
    }

    return regns::RegionalData(site_names, record_lengths, mean, l_cv, tau3, tau4, tau5);
}

// Builds a RegionalGrowthCurve either from RegionalData (with optional custom `weights`) or
// directly from scalar regional L-moment ratios (`l_cv`, `tau3`, optional `tau4`) in `options`.
inline regns::RegionalGrowthCurve build_regional_growth_curve(
    const std::optional<regns::RegionalData>& rd, const JsonValue& options,
    const std::string& method) {
    if (!options.contains("family") || options.at("family").is_null())
        throw std::runtime_error("toolbox method 'regional." + method +
                                 "' requires a 'family' option");
    const distributions::UnivariateDistributionType family =
        parse_regional_family(options.at("family").as_string());

    if (rd.has_value()) {
        if (options.contains("weights") && !options.at("weights").is_null()) {
            const std::vector<double> avg =
                rd->regional_average(options.at("weights").as_double_vector());
            return regns::RegionalGrowthCurve(family, avg[1], avg[2], avg[3]);
        }
        return regns::RegionalGrowthCurve(family, *rd);
    }

    if (!options.contains("l_cv") || options.at("l_cv").is_null() || !options.contains("tau3") ||
        options.at("tau3").is_null()) {
        throw std::runtime_error("toolbox method 'regional." + method +
                                 "' requires site data or both 'l_cv' and 'tau3' options");
    }
    const double l_cv = options.at("l_cv").as_double();
    const double tau3 = options.at("tau3").as_double();
    const double tau4 = options.value_or("tau4", std::numeric_limits<double>::quiet_NaN());
    return regns::RegionalGrowthCurve(family, l_cv, tau3, tau4);
}

inline ToolboxResult run_regional(const std::string& method,
                                  const std::vector<std::vector<double>>& data,
                                  const JsonValue& options) {
    static const std::vector<std::string> kMethods = {
        "regional_summary",         "regional_sites",          "regional_growth_parameters",
        "regional_growth_factors",  "regional_site_quantiles", "regional_homogeneity"};
    if (std::find(kMethods.begin(), kMethods.end(), method) == kMethods.end())
        throw std::runtime_error("unknown regional method: " + method);

    if (method == "regional_summary") {
        regns::RegionalData rd = build_regional_data(data, options, method);
        const std::vector<double> avg =
            (options.contains("weights") && !options.at("weights").is_null())
                ? rd.regional_average(options.at("weights").as_double_vector())
                : rd.regional_average();
        long long total_n = 0;
        for (int n : rd.record_lengths()) total_n += static_cast<long long>(n);
        const double significance = options.value_or("significance", 0.10);
        const double crit =
            regns::RegionalData::discordancy_critical_value(rd.site_count(), significance);

        ToolboxResult r;
        r.values = {static_cast<double>(rd.site_count()),
                    static_cast<double>(total_n),
                    avg[0],
                    avg[1],
                    avg[1],
                    avg[2],
                    avg[3],
                    avg[4],
                    crit};
        r.names = {"n_sites",      "total_n",     "regional_l1",
                   "regional_l2",  "regional_t",  "regional_t3",
                   "regional_t4",  "regional_t5", "discordancy_critical_value"};
        return r;
    }

    if (method == "regional_sites") {
        regns::RegionalData rd = build_regional_data(data, options, method);
        const std::vector<double> disc = rd.discordancy();
        const int k_sites = rd.site_count();
        ToolboxResult r;
        r.values.reserve(static_cast<std::size_t>(k_sites) * 7U);
        for (int i = 0; i < k_sites; ++i) {
            const std::size_t ui = static_cast<std::size_t>(i);
            const double l1 = rd.mean()[ui];
            const double t = rd.l_cv()[ui];
            r.values.push_back(static_cast<double>(rd.record_lengths()[ui]));
            r.values.push_back(l1);
            r.values.push_back(l1 * t);
            r.values.push_back(t);
            r.values.push_back(rd.tau3()[ui]);
            r.values.push_back(rd.tau4()[ui]);
            r.values.push_back(disc[ui]);
        }
        r.names = {"n", "l1", "l2", "t", "t3", "t4", "discordancy"};
        r.dims = {k_sites, 7};
        return r;
    }

    if (method == "regional_growth_parameters" || method == "regional_growth_factors" ||
        method == "regional_site_quantiles") {
        std::optional<regns::RegionalData> rd;
        if (!data.empty()) rd.emplace(build_regional_data(data, options, method));
        regns::RegionalGrowthCurve curve = build_regional_growth_curve(rd, options, method);

        if (method == "regional_growth_parameters") {
            ToolboxResult r;
            r.values = curve.parameters();
            r.names = regional_growth_parameter_names(curve.distribution_type());
            return r;
        }

        if (!options.contains("probabilities") || options.at("probabilities").is_null())
            throw std::runtime_error("toolbox method 'regional." + method +
                                     "' requires a 'probabilities' option");
        const std::vector<double> probs = options.at("probabilities").as_double_vector();

        if (method == "regional_growth_factors") {
            ToolboxResult r;
            r.values = curve.growth_factors(probs);
            return r;
        }

        // regional_site_quantiles
        const bool has_site_mean =
            options.contains("site_mean") && !options.at("site_mean").is_null();
        const bool has_index_flood =
            options.contains("index_flood") && !options.at("index_flood").is_null();
        if (has_site_mean || has_index_flood) {
            const double index_flood = has_site_mean ? options.at("site_mean").as_double()
                                                     : options.at("index_flood").as_double();
            ToolboxResult r;
            r.values = curve.site_quantiles(index_flood, probs);
            return r;
        }
        if (!rd.has_value()) {
            throw std::runtime_error(
                "toolbox method 'regional.regional_site_quantiles' requires site data or a "
                "'site_mean' option");
        }
        const math::linalg::Matrix2D q = curve.site_quantiles(*rd, probs);
        ToolboxResult r;
        const int rows = static_cast<int>(q.size());
        const int cols = rows > 0 ? static_cast<int>(q[0].size()) : static_cast<int>(probs.size());
        r.values.reserve(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
        for (const std::vector<double>& row : q) {
            for (double v : row) r.values.push_back(v);
        }
        r.dims = {rows, cols};
        return r;
    }

    // regional_homogeneity
    regns::RegionalData rd = build_regional_data(data, options, method);
    const int simulations = options.value_or("simulations", 500);
    const int seed = options.value_or("seed", 12345);
    const double critical_value = options.value_or("critical_value", 1.64);
    regns::RegionalHomogeneityTest test(rd, simulations, seed);
    const std::vector<distributions::UnivariateDistributionType> accepted =
        test.acceptable_distributions(critical_value);
    auto is_accepted = [&](distributions::UnivariateDistributionType t) -> double {
        return std::find(accepted.begin(), accepted.end(), t) != accepted.end() ? 1.0 : 0.0;
    };

    const std::vector<double>& h = test.heterogeneity();
    const std::vector<double>& obs_v = test.observed_dispersion();
    const std::vector<double>& sim_mean_v = test.simulated_dispersion_mean();
    const std::vector<double>& sim_sd_v = test.simulated_dispersion_standard_deviation();
    const std::vector<double>& kappa = test.kappa_parameters();
    const std::vector<double>& dist_t4 = test.distribution_tau4();

    using distributions::UnivariateDistributionType;
    ToolboxResult r;
    auto push = [&](const char* key, double val) {
        r.names.emplace_back(key);
        r.values.push_back(val);
    };
    push("h1", h[0]);
    push("h2", h[1]);
    push("h3", h[2]);
    push("observed_v1", obs_v[0]);
    push("observed_v2", obs_v[1]);
    push("observed_v3", obs_v[2]);
    push("sim_mean_v1", sim_mean_v[0]);
    push("sim_mean_v2", sim_mean_v[1]);
    push("sim_mean_v3", sim_mean_v[2]);
    push("sim_sd_v1", sim_sd_v[0]);
    push("sim_sd_v2", sim_sd_v[1]);
    push("sim_sd_v3", sim_sd_v[2]);
    push("kappa_xi", kappa[0]);
    push("kappa_alpha", kappa[1]);
    push("kappa_k", kappa[2]);
    push("kappa_h", kappa[3]);
    push("is_glo_parent", test.is_generalized_logistic_parent() ? 1.0 : 0.0);
    push("nonpositive_mean_simulations", static_cast<double>(test.nonpositive_mean_simulations()));
    push("tau4_bias", test.tau4_bias());
    push("tau4_sd", test.tau4_standard_deviation());
    push("z_glo", test.get_z(UnivariateDistributionType::GeneralizedLogistic));
    push("z_gev", test.get_z(UnivariateDistributionType::GeneralizedExtremeValue));
    push("z_gno", test.get_z(UnivariateDistributionType::GeneralizedNormal));
    push("z_pe3", test.get_z(UnivariateDistributionType::PearsonTypeIII));
    push("z_gpa", test.get_z(UnivariateDistributionType::GeneralizedPareto));
    push("tau4_glo", dist_t4[0]);
    push("tau4_gev", dist_t4[1]);
    push("tau4_gno", dist_t4[2]);
    push("tau4_pe3", dist_t4[3]);
    push("tau4_gpa", dist_t4[4]);
    push("acceptable_glo", is_accepted(UnivariateDistributionType::GeneralizedLogistic));
    push("acceptable_gev", is_accepted(UnivariateDistributionType::GeneralizedExtremeValue));
    push("acceptable_gno", is_accepted(UnivariateDistributionType::GeneralizedNormal));
    push("acceptable_pe3", is_accepted(UnivariateDistributionType::PearsonTypeIII));
    push("acceptable_gpa", is_accepted(UnivariateDistributionType::GeneralizedPareto));
    return r;
}

}  // namespace corehydro::numerics::support::detail
