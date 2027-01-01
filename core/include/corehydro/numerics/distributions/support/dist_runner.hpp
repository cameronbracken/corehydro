// corehydro ADDITION -- no upstream C# counterpart (sibling of estimation/support/fit_runner.hpp).
//
// The single place a distribution method is dispatched in this repo. Three callers drive it and
// none owns any evaluation logic: the cpp11 glue (corehydror/src/dist_spec.cpp), the pybind11
// glue (corehydropy/src/bindings/dist_spec.cpp), and the C++ fixture runner (core/tests/
// test_fixtures.cpp). Each serializes its native construct to the dist_spec.hpp grammar and calls
// run_dist/run_copula/run_mvdist, so a fixture case and a user's dist_pdf() call are the same
// code path.
//
// The dotnet oracle emitter (tools/oracle_emitter/Program.cs) reads the same GRAMMAR but is C#
// and cannot call these functions: it has its own dispatch against the real Numerics objects.
// Where a transform is needed on the way in, it is re-transcribed there rather than shared --
// CopulaPlottingPositions (Program.cs:1329) is its own transcription of the transform this runner
// gets from support::plotting_positions (dist_spec.hpp:248). That duplication is deliberate: an
// oracle that ran the code under test would prove nothing.
//
// Stateless by construction: one call builds the object, evaluates once, and drops it. A seeded
// draw therefore returns the WHOLE vector in one call (method "random", args [n, seed]) so a
// rebuild can never split an RNG stream, which is exactly why the pre-phase-3 glue carried the
// bespoke *_seq entry points this replaces.
#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/models/json_lite.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/support/dist_spec.hpp"

namespace corehydro::numerics::distributions::support {

// Flat result surface every binding and every fixture assertion reads. `values` holds whatever
// the method returns, in method order; `names` labels them when the method returns a named set
// (moments, tail dependence); `spec` carries a child object back when the method returns a
// distribution (MultivariateNormal marginal/conditional) and is empty otherwise.
struct DistResult {
    std::vector<double> values;
    std::vector<std::string> names;
    std::string spec;
};

namespace detail {

inline std::vector<double> arg_numbers(const JsonValue& args) {
    return args.as_double_vector();
}

inline double arg_at(const JsonValue& args, std::size_t i, const char* method) {
    const auto& v = args.items();
    if (i >= v.size())
        throw std::runtime_error(std::string("distribution method '") + method + "' needs " +
                                 std::to_string(i + 1) + " argument(s)");
    return v[i].as_double();
}

inline int arg_int(const JsonValue& args, std::size_t i, const char* method) {
    const auto& v = args.items();
    if (i >= v.size())
        throw std::runtime_error(std::string("distribution method '") + method + "' needs " +
                                 std::to_string(i + 1) + " argument(s)");
    return v[i].as_int();
}

inline int double_to_int(double v, const char* method) {
    if (!std::isfinite(v) ||
        v < static_cast<double>(std::numeric_limits<int>::min()) ||
        v > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("distribution method '") + method +
                                    "': integer argument out of range");
    }
    return static_cast<int>(v);
}

inline std::vector<double> arg_numbers_allow_nonfinite(const JsonValue& arr) {
    const auto& items = arr.items();
    std::vector<double> out;
    out.reserve(items.size());
    for (const JsonValue& v : items) {
        if (v.is_null()) {
            out.push_back(std::numeric_limits<double>::quiet_NaN());
        } else if (v.type() == JsonValue::Type::String) {
            const std::string& s = v.as_string();
            if (s == "nan" || s == "NaN")
                out.push_back(std::numeric_limits<double>::quiet_NaN());
            else if (s == "inf" || s == "+inf" || s == "Infinity")
                out.push_back(std::numeric_limits<double>::infinity());
            else if (s == "-inf" || s == "-Infinity")
                out.push_back(-std::numeric_limits<double>::infinity());
            else
                throw std::invalid_argument("invalid numeric entry '" + s + "'");
        } else {
            out.push_back(v.as_double());
        }
    }
    return out;
}

}  // namespace detail

// Evaluates `method` against the univariate distribution described by `spec_json`.
//
// Methods, with their args and the length of `values`:
//   pdf / log_pdf / cdf / quantile / inverse_ccdf
//                                    args = the evaluation vector, values = same length
//   parameter_set_quantiles          args = {"parameter_sets": [[...], ...], "probabilities": [...]}
//                                           or [[[...], ...], [...]],
//                                    values = M*K row-major quantiles followed by M valid flags
//                                             (1.0 or 0.0)
//   moments                          args = [],        values = 8, names set
//   mean median mode sd skewness kurtosis minimum maximum
//                                    args = [],        values = 1
//   random                           args = [n, seed], values = n  (seed <= 0 means clock)
//   log_likelihood                   args = the sample, values = 1
//   parameters                       args = [],        values = the flat parameter vector
//   parameters_valid                 args = [],        values = 1 (1.0 or 0.0)
//   parameter_covariance             args = [sample_size],              values = p*p, row-major
//   quantile_variance                args = [probability, sample_size], values = 1
//   quantile_gradient                args = [probability],              values = p
//   linear_moments                   always throws: no composite implements it upstream
//
// The three standard-error methods are the IStandardError surface, reached by capability cast
// exactly as `fit`/`linear_moment` reach IEstimation/ILinearMomentEstimation elsewhere -- a
// family that does not implement the mixin gets a throw naming it, not a NaN. They return the
// whole matrix/vector for the same reason `parameters` and `random` do: the caller indexes.
// The estimation method is fixed at MaximumLikelihood, which is the only one any implementer
// reaches today (GeneralizedNormal, the sole IStandardError distribution in the port, throws
// for every method on parameter_covariance/quantile_variance because C# does); if a family
// that distinguishes the branches is ever bound here, the method joins the args.
inline DistResult run_dist_values(const std::string& spec_json, const std::string& method,
                                  const std::vector<double>& args) {
    JsonValue spec = models::spec::parse_json(spec_json);
    std::unique_ptr<UnivariateDistributionBase> d = build_univariate(spec);
    DistResult r;
    if (method == "pdf" || method == "log_pdf" || method == "cdf" || method == "quantile" ||
        method == "inverse_ccdf") {
        r.values.reserve(args.size());
        for (double x : args) {
            if (method == "pdf") r.values.push_back(d->pdf(x));
            else if (method == "log_pdf") r.values.push_back(d->log_pdf(x));
            else if (method == "cdf") r.values.push_back(d->cdf(x));
            else if (method == "quantile") r.values.push_back(d->inverse_cdf(x));
            else r.values.push_back(d->inverse_ccdf(x));
        }
        return r;
    }
    if (method == "log_likelihood") {
        r.values = {d->log_likelihood(args)};
        return r;
    }
    throw std::runtime_error("unknown distribution vector method: " + method);
}

inline DistResult run_dist(const std::string& spec_json, const std::string& method,
                           const std::string& args_json) {
    JsonValue spec = models::spec::parse_json(spec_json);
    JsonValue args = models::spec::parse_json(args_json);
    std::unique_ptr<UnivariateDistributionBase> d = build_univariate(spec);
    DistResult r;

    if (method == "pdf" || method == "log_pdf" || method == "cdf" || method == "quantile" ||
        method == "inverse_ccdf") {
        for (double x : detail::arg_numbers(args)) {
            if (method == "pdf") r.values.push_back(d->pdf(x));
            else if (method == "log_pdf") r.values.push_back(d->log_pdf(x));
            else if (method == "cdf") r.values.push_back(d->cdf(x));
            else if (method == "quantile") r.values.push_back(d->inverse_cdf(x));
            else r.values.push_back(d->inverse_ccdf(x));
        }
        return r;
    }
    if (method == "parameter_set_quantiles") {
        const JsonValue* ps_json = nullptr;
        const JsonValue* prob_json = nullptr;
        if (args.type() == JsonValue::Type::Object) {
            ps_json = &args.at("parameter_sets");
            prob_json = &args.at("probabilities");
        } else if (args.type() == JsonValue::Type::Array && args.items().size() == 2) {
            ps_json = &args.items()[0];
            prob_json = &args.items()[1];
        } else {
            throw std::invalid_argument(
                "distribution method 'parameter_set_quantiles' expects "
                "{\"parameter_sets\": [[...], ...], \"probabilities\": [...]} or "
                "[[[...], ...], [...]]");
        }
        std::vector<std::vector<double>> parameter_sets;
        const auto& ps_rows = ps_json->items();
        parameter_sets.reserve(ps_rows.size());
        for (const JsonValue& row : ps_rows)
            parameter_sets.push_back(detail::arg_numbers_allow_nonfinite(row));
        std::vector<double> probabilities = prob_json->as_double_vector();
        std::vector<bool> valid_flags;
        std::vector<std::vector<double>> quantiles =
            d->parameter_set_quantiles(parameter_sets, probabilities, valid_flags);
        const std::size_t m = quantiles.size();
        const std::size_t k = probabilities.size();
        r.values.reserve(m * k + m);
        for (const auto& row : quantiles)
            for (double v : row) r.values.push_back(v);
        for (bool ok : valid_flags) r.values.push_back(ok ? 1.0 : 0.0);
        return r;
    }
    if (method == "parameter_names") {
        r.names = d->parameter_names();
        return r;
    }
    if (method == "parameter_names_short_form") {
        r.names = d->parameter_names_short_form();
        return r;
    }
    if (method == "moments") {
        r.values = {d->mean(),     d->median(),   d->mode(),    d->standard_deviation(),
                    d->skewness(), d->kurtosis(), d->minimum(), d->maximum()};
        r.names = {"mean", "median", "mode", "sd", "skewness", "kurtosis", "minimum", "maximum"};
        return r;
    }
    if (method == "mean") { r.values = {d->mean()}; return r; }
    if (method == "median") { r.values = {d->median()}; return r; }
    if (method == "mode") { r.values = {d->mode()}; return r; }
    if (method == "sd") { r.values = {d->standard_deviation()}; return r; }
    if (method == "skewness") { r.values = {d->skewness()}; return r; }
    if (method == "kurtosis") { r.values = {d->kurtosis()}; return r; }
    if (method == "minimum") { r.values = {d->minimum()}; return r; }
    if (method == "maximum") { r.values = {d->maximum()}; return r; }
    if (method == "random") {
        int n = detail::arg_int(args, 0, "random");
        int seed = detail::arg_int(args, 1, "random");
        r.values = d->generate_random_values(n, seed);
        return r;
    }
    if (method == "log_likelihood") {
        r.values = {d->log_likelihood(detail::arg_numbers(args))};
        return r;
    }
    if (method == "parameters") {
        r.values = d->get_parameters();
        return r;
    }
    if (method == "parameters_valid") {
        r.values = {d->parameters_valid() ? 1.0 : 0.0};
        return r;
    }
    if (method == "parameter_covariance" || method == "quantile_variance" ||
        method == "quantile_gradient") {
        const auto* se = dynamic_cast<const IStandardError*>(d.get());
        if (se == nullptr)
            throw std::runtime_error("'" + method + "' needs a distribution implementing "
                                     "IStandardError; '" + spec_family(spec) + "' does not");
        auto parse_est = [](const JsonValue& arr, std::size_t idx) {
            const auto& items = arr.items();
            if (idx >= items.size() || items[idx].is_null())
                return ParameterEstimationMethod::MaximumLikelihood;
            std::string tok = items[idx].as_string();
            for (char& c : tok)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (tok == "mle" || tok == "maximumlikelihood" || tok == "maximum_likelihood")
                return ParameterEstimationMethod::MaximumLikelihood;
            if (tok == "mom" || tok == "moments" || tok == "methodofmoments" ||
                tok == "method_of_moments")
                return ParameterEstimationMethod::MethodOfMoments;
            if (tok == "lmom" || tok == "lmoments" || tok == "methodoflinearmoments" ||
                tok == "method_of_linear_moments")
                return ParameterEstimationMethod::MethodOfLinearMoments;
            throw std::invalid_argument("unknown estimation method '" + items[idx].as_string() +
                                        "'; expected mle, mom, or lmom");
        };
        if (method == "parameter_covariance") {
            auto cov = se->parameter_covariance(
                detail::arg_int(args, 0, "parameter_covariance"), parse_est(args, 1));
            for (const auto& row : cov)
                for (double v : row) r.values.push_back(v);
            return r;
        }
        if (method == "quantile_variance") {
            r.values = {se->quantile_variance(
                detail::arg_at(args, 0, "quantile_variance"),
                detail::arg_int(args, 1, "quantile_variance"), parse_est(args, 2))};
            return r;
        }
        r.values = se->quantile_gradient(detail::arg_at(args, 0, "quantile_gradient"));
        return r;
    }
    if (method == "linear_moments")
        throw std::runtime_error("linear moments are not available for '" + spec_family(spec) +
                                 "'; no composite distribution implements ILinearMomentEstimation "
                                 "upstream");
    throw std::runtime_error("unknown distribution method: " + method);
}

// Evaluates `method` against the copula described by `spec_json`.
//
//   pdf / log_pdf / cdf              args = all u then all v, values = n (one per pair)
//   inverse_cdf                      args = [u, v],       values = 2
//   tail_dependence                  args = [],           values = 2, names {lower, upper}
//   exceedance_or / exceedance_and   args = [u, v],       values = 1
//   theta / df                       args = [],           values = 1
//   bounds                           args = [],           values = 2, names {minimum, maximum}
//   parameters                       args = [],           values = the copula parameter vector
//   parameters_valid                 args = [],           values = 1
//   random                           args = [n, seed],    values = 2n (all x, then all y)
//   log_likelihood_pseudo / _ifm / _full
//                                    args = x then y,     values = 1
//   marginal_x_parameters / marginal_y_parameters
//                                    args = [],           values = that marginal's parameters
//
// pdf / log_pdf / cdf take the same split-at-the-halfway-point layout the three log-likelihood
// methods use, so one call evaluates a whole vector of pairs; args = [u, v] is that layout with
// n = 1 and is unchanged.
//
// `log_likelihood_pseudo` transforms x and y to their plotting positions before evaluating:
// BivariateCopula::PseudoLogLikelihood is defined on values already on (0, 1) and does not rank
// internally, so its caller passes the raw paired observations here exactly as it does for the
// IFM and full log-likelihoods (see support::plotting_positions).
inline DistResult run_copula(const std::string& spec_json, const std::string& method,
                             const std::string& args_json) {
    JsonValue spec = models::spec::parse_json(spec_json);
    JsonValue args = models::spec::parse_json(args_json);
    std::unique_ptr<copulas::BivariateCopula> c = build_copula(spec);
    DistResult r;

    auto split_xy = [&]() {
        std::vector<double> all = detail::arg_numbers(args);
        if (all.size() % 2 != 0)
            throw std::runtime_error("copula method '" + method +
                                     "' needs an even number of arguments (x then y)");
        std::size_t h = all.size() / 2;
        return std::make_pair(std::vector<double>(all.begin(), all.begin() + h),
                              std::vector<double>(all.begin() + h, all.end()));
    };

    if (method == "pdf" || method == "log_pdf" || method == "cdf" ||
        method == "conditional_cdf") {
        auto uv = split_xy();
        if (uv.first.empty())
            throw std::runtime_error("copula method '" + method + "' needs at least one (u, v) pair");
        for (std::size_t i = 0; i < uv.first.size(); ++i) {
            if (method == "pdf") r.values.push_back(c->pdf(uv.first[i], uv.second[i]));
            else if (method == "log_pdf") r.values.push_back(c->log_pdf(uv.first[i], uv.second[i]));
            else if (method == "cdf") r.values.push_back(c->cdf(uv.first[i], uv.second[i]));
            else r.values.push_back(c->conditional_cdf(uv.first[i], uv.second[i]));
        }
        return r;
    }
    if (method == "inverse_cdf") {
        std::array<double, 2> uv = c->inverse_cdf(detail::arg_at(args, 0, "inverse_cdf"),
                                                  detail::arg_at(args, 1, "inverse_cdf"));
        r.values = {uv[0], uv[1]};
        return r;
    }
    if (method == "inverse_conditional_cdf") {
        auto ut = split_xy();
        if (ut.first.empty())
            throw std::runtime_error("copula method 'inverse_conditional_cdf' needs at least one (u, t) pair");
        for (std::size_t i = 0; i < ut.first.size(); ++i)
            r.values.push_back(c->inverse_conditional_cdf(ut.first[i], ut.second[i]));
        return r;
    }
    if (method == "tail_dependence") {
        r.values = {c->lower_tail_dependence(), c->upper_tail_dependence()};
        r.names = {"lower", "upper"};
        return r;
    }
    if (method == "exceedance_or") {
        auto uv = split_xy();
        if (uv.first.empty())
            throw std::runtime_error("copula method 'exceedance_or' needs at least one (u, v) pair");
        for (std::size_t i = 0; i < uv.first.size(); ++i)
            r.values.push_back(c->or_joint_exceedance_probability(uv.first[i], uv.second[i]));
        return r;
    }
    if (method == "exceedance_and") {
        auto uv = split_xy();
        if (uv.first.empty())
            throw std::runtime_error("copula method 'exceedance_and' needs at least one (u, v) pair");
        for (std::size_t i = 0; i < uv.first.size(); ++i)
            r.values.push_back(c->and_joint_exceedance_probability(uv.first[i], uv.second[i]));
        return r;
    }
    if (method == "theta") { r.values = {c->theta()}; return r; }
    if (method == "df") {
        std::vector<double> p = c->get_copula_parameters();
        if (p.size() < 2)
            throw std::runtime_error("copula '" + spec_family(spec) +
                                     "' has no degrees-of-freedom parameter");
        r.values = {p[1]};
        return r;
    }
    if (method == "bounds") {
        r.values = {c->theta_minimum(), c->theta_maximum()};
        r.names = {"minimum", "maximum"};
        return r;
    }
    if (method == "parameters") { r.values = c->get_copula_parameters(); return r; }
    if (method == "parameters_valid") { r.values = {c->parameters_valid() ? 1.0 : 0.0}; return r; }
    if (method == "random") {
        int n = detail::arg_int(args, 0, "random");
        int seed = detail::arg_int(args, 1, "random");
        auto m = c->generate_random_values(n, seed);
        for (const auto& row : m) r.values.push_back(row[0]);
        for (const auto& row : m) r.values.push_back(row[1]);
        return r;
    }
    if (method == "log_likelihood_pseudo" || method == "log_likelihood_ifm" ||
        method == "log_likelihood_full") {
        auto xy = split_xy();
        if (method == "log_likelihood_pseudo")
            r.values = {c->pseudo_log_likelihood(plotting_positions(xy.first),
                                                 plotting_positions(xy.second))};
        else if (method == "log_likelihood_ifm")
            r.values = {c->ifm_log_likelihood(xy.first, xy.second)};
        else
            r.values = {c->log_likelihood(xy.first, xy.second)};
        return r;
    }
    if (method == "marginal_x_parameters" || method == "marginal_y_parameters") {
        const auto& m = method == "marginal_x_parameters" ? c->marginal_distribution_x
                                                          : c->marginal_distribution_y;
        if (!m) throw std::runtime_error("copula method '" + method + "': no marginal is attached");
        r.values = m->get_parameters();
        return r;
    }
    throw std::runtime_error("unknown copula method: " + method);
}

// Serializes a MultivariateNormal back into the grammar so `DistResult::spec` round-trips
// (the marginal/conditional methods below hand a child spec back rather than a C++ object, so
// they compose without anything crossing the language boundary).
//
// The four Genz-integrator keys are copied through from `parent`, the spec the child was derived
// from. Without that the child clock-seeds its own integrator and its CDF above dimension two is
// irreproducible, in one language and between them -- the exact failure the `seed` key closes for
// the parent. They are read from the parent SPEC rather than from the parent object because
// MultivariateNormal exposes getters for three of the four but none for the seed.
inline std::string mvn_spec_string(const MultivariateNormal& m, const JsonValue& parent) {
    std::string out = R"({"family":"MultivariateNormal","mean":[)";
    const std::vector<double>& mu = m.mean();
    for (std::size_t i = 0; i < mu.size(); ++i) {
        if (i) out += ",";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", mu[i]);
        out += buf;
    }
    out += R"(],"covariance":[)";
    for (int i = 0; i < m.dimension(); ++i) {
        if (i) out += ",";
        out += "[";
        for (int j = 0; j < m.dimension(); ++j) {
            if (j) out += ",";
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", m.covariance(i, j));
            out += buf;
        }
        out += "]";
    }
    out += "]";
    if (m.decomposition() == la::DecompositionMethod::SingularValue)
        out += R"(,"decomposition":"SingularValue")";
    auto copy_int = [&](const char* key) {
        if (!parent.contains(key) || parent.at(key).is_null()) return;
        char buf[64];
        std::snprintf(buf, sizeof(buf), ",\"%s\":%d", key, parent.at(key).as_int());
        out += buf;
    };
    auto copy_double = [&](const char* key) {
        if (!parent.contains(key) || parent.at(key).is_null()) return;
        char buf[80];
        std::snprintf(buf, sizeof(buf), ",\"%s\":%.17g", key, parent.at(key).as_double());
        out += buf;
    };
    copy_int("seed");
    copy_int("max_evaluations");
    copy_double("abs_error");
    copy_double("rel_error");
    out += "}";
    return out;
}

// Evaluates `method` against the multivariate distribution described by `spec_json`.
//
//   pdf / log_pdf / cdf     args = the point,            values = 1
//   mahalanobis             args = the point,            values = 1
//   dimension               args = [],                   values = 1
//   mean / variance / sd    args = [],                   values = dimension
//   median / mode           args = [],                   values = dimension
//   covariance              args = [],                   values = dimension^2, row-major
//   inverse_cdf             args = probabilities,        values = dimension
//   random                  args = [n, seed],            values = n * dimension, row-major
//   random_lhs              args = [n, seed],            values = n * dimension, row-major
//   interval                args = lower then upper,     values = 1        (MultivariateNormal)
//   marginal                args = 0-based indices,      spec = the child (MultivariateNormal)
//   conditional             args = indices then values,  spec = the child (MultivariateNormal)
//     both children inherit the parent's Genz-integrator settings (seed, max_evaluations,
//     abs_error, rel_error), so a seeded parent yields a seeded child -- see mvn_spec_string.
//   degrees_of_freedom      args = [],                   values = 1        (MultivariateStudentT)
//   alpha                   args = [],                   values = dimension        (Dirichlet)
//   alpha_sum               args = [],                   values = 1                (Dirichlet)
//   number_of_trials        args = [],                   values = 1               (Multinomial)
//   categorical_indices     args = {"uniforms": [...], "cumulative_weights"?: [...],
//                                   "inclusive"?: false}
//                                  or [[cw...], [u...], inclusive?] or [u...],
//                           values = len(uniforms) 0-based indices                (Multinomial)
//   parameters_valid        args = [],                   values = 1
//
// `median` and `mode` are MultivariateNormal and MultivariateStudentT (both return the centre)
// plus Dirichlet's `mode`; no other family defines them upstream. `inverse_cdf` is the
// Cholesky map upstream implements, NOT a true multivariate quantile: it turns a vector of
// independent uniforms into one point. MultivariateNormal takes `dimension` probabilities;
// MultivariateStudentT takes `dimension + 1` (the last drives the chi-squared mixing variable)
// and still returns `dimension` values.
//
// `cdf` on Dirichlet or Multinomial and `pdf` on BivariateEmpirical are upstream stubs; both
// surface here as a throw naming the family, not a NaN.
inline DistResult run_mvdist(const std::string& spec_json, const std::string& method,
                             const std::string& args_json) {
    JsonValue spec = models::spec::parse_json(spec_json);
    JsonValue args = models::spec::parse_json(args_json);
    std::string family = spec_family(spec);
    std::unique_ptr<MultivariateDistribution> d = build_multivariate(spec);
    DistResult r;

    auto* mvn = dynamic_cast<MultivariateNormal*>(d.get());

    if (method == "cdf" && (family == "Dirichlet" || family == "Multinomial"))
        throw std::runtime_error("cdf is not implemented for '" + family + "' upstream");
    if (method == "pdf" && family == "BivariateEmpirical")
        throw std::runtime_error("pdf is not implemented for 'BivariateEmpirical' upstream "
                                 "(it returns NaN)");
    if ((method == "marginal" || method == "conditional" || method == "interval") && !mvn)
        throw std::runtime_error("'" + method + "' is available for MultivariateNormal only; '" +
                                 family + "' has no such member upstream");

    if (method == "pdf") { r.values = {d->pdf(detail::arg_numbers(args))}; return r; }
    if (method == "log_pdf") { r.values = {d->log_pdf(detail::arg_numbers(args))}; return r; }
    if (method == "cdf") { r.values = {d->cdf(detail::arg_numbers(args))}; return r; }
    if (method == "dimension") { r.values = {static_cast<double>(d->dimension())}; return r; }
    if (method == "parameters_valid") { r.values = {d->parameters_valid() ? 1.0 : 0.0}; return r; }
    if (method == "decomposition") {
        if (!mvn) throw std::runtime_error("'decomposition' is available for MultivariateNormal only");
        r.values = {mvn->decomposition() == la::DecompositionMethod::SingularValue ? 1.0 : 0.0};
        return r;
    }
    if (method == "marginal") {
        std::vector<int> idx;
        for (double v : detail::arg_numbers(args))
            idx.push_back(detail::double_to_int(v, "marginal"));
        MultivariateNormal child = mvn->marginal(idx);
        r.spec = mvn_spec_string(child, spec);
        return r;
    }
    if (method == "conditional") {
        std::vector<double> all = detail::arg_numbers(args);
        if (all.size() % 2 != 0)
            throw std::runtime_error("'conditional' needs indices then the same number of values");
        std::size_t h = all.size() / 2;
        std::vector<int> idx;
        for (std::size_t i = 0; i < h; ++i)
            idx.push_back(detail::double_to_int(all[i], "conditional"));
        std::vector<double> vals(all.begin() + h, all.end());
        MultivariateNormal child = mvn->conditional(idx, vals);
        r.spec = mvn_spec_string(child, spec);
        return r;
    }
    if (method == "interval") {
        std::vector<double> all = detail::arg_numbers(args);
        if (all.size() % 2 != 0)
            throw std::runtime_error("'interval' needs a lower vector then an upper vector");
        std::size_t h = all.size() / 2;
        r.values = {mvn->interval(std::vector<double>(all.begin(), all.begin() + h),
                                  std::vector<double>(all.begin() + h, all.end()))};
        return r;
    }
    // The remaining methods have no shared base signature: MultivariateNormal and
    // MultivariateStudentT carry the accessors, Dirichlet and Multinomial carry their own, and
    // BivariateEmpirical carries none. One branch per concrete type, dynamic_cast up front.
    auto* mvt = dynamic_cast<MultivariateStudentT*>(d.get());
    auto* dir = dynamic_cast<Dirichlet*>(d.get());
    auto* mn = dynamic_cast<Multinomial*>(d.get());

    auto flatten = [&r](const std::vector<std::vector<double>>& m) {
        for (const auto& row : m)
            for (double v : row) r.values.push_back(v);
    };
    auto no_such = [&](const char* what) -> DistResult {
        throw std::runtime_error(std::string("'") + what + "' is not available for '" + family +
                                 "' upstream");
    };

    if (method == "mahalanobis") {
        if (mvn) r.values = {mvn->mahalanobis(detail::arg_numbers(args))};
        else if (mvt) r.values = {mvt->mahalanobis(detail::arg_numbers(args))};
        else return no_such("mahalanobis");
        return r;
    }
    if (method == "mean") {
        if (mvn) r.values = mvn->mean();
        else if (mvt) r.values = mvt->mean();
        else if (dir) r.values = dir->mean();
        else if (mn) r.values = mn->mean();
        else return no_such("mean");
        return r;
    }
    if (method == "variance") {
        if (mvn) r.values = mvn->variance();
        else if (mvt) r.values = mvt->variance();
        else if (dir) r.values = dir->variance();
        else if (mn) r.values = mn->variance();
        else return no_such("variance");
        return r;
    }
    if (method == "sd") {
        if (mvn) r.values = mvn->standard_deviation();
        else if (mvt) r.values = mvt->standard_deviation();
        else return no_such("sd");
        return r;
    }
    if (method == "median") {
        if (mvn) r.values = mvn->median();
        else if (mvt) r.values = mvt->median();
        else return no_such("median");
        return r;
    }
    if (method == "mode") {
        if (mvn) r.values = mvn->mode();
        else if (mvt) r.values = mvt->mode();
        else if (dir) r.values = dir->mode();
        else return no_such("mode");
        return r;
    }
    if (method == "inverse_cdf") {
        if (mvn) r.values = mvn->inverse_cdf(detail::arg_numbers(args));
        else if (mvt) r.values = mvt->inverse_cdf(detail::arg_numbers(args));
        else return no_such("inverse_cdf");
        return r;
    }
    if (method == "degrees_of_freedom") {
        if (!mvt) return no_such("degrees_of_freedom");
        r.values = {mvt->degrees_of_freedom()};
        return r;
    }
    if (method == "alpha") {
        if (!dir) return no_such("alpha");
        r.values = dir->alpha();
        return r;
    }
    if (method == "alpha_sum") {
        if (!dir) return no_such("alpha_sum");
        r.values = {dir->alpha_sum()};
        return r;
    }
    if (method == "number_of_trials") {
        if (!mn) return no_such("number_of_trials");
        r.values = {static_cast<double>(mn->number_of_trials())};
        return r;
    }
    if (method == "categorical_indices") {
        if (!mn) return no_such("categorical_indices");
        auto default_cumulative = [&]() {
            const std::vector<double>& p = mn->probabilities();
            std::vector<double> cum(p.size());
            double acc = 0.0;
            for (std::size_t i = 0; i < p.size(); ++i) {
                acc += p[i];
                cum[i] = acc;
            }
            return cum;
        };
        std::vector<double> cumulative_weights;
        std::vector<double> uniforms;
        bool inclusive = false;
        if (args.type() == JsonValue::Type::Object) {
            uniforms = args.at("uniforms").as_double_vector();
            inclusive = args.value_or("inclusive", false);
            if (args.contains("cumulative_weights") && !args.at("cumulative_weights").is_null())
                cumulative_weights = args.at("cumulative_weights").as_double_vector();
            else
                cumulative_weights = default_cumulative();
        } else if (args.type() == JsonValue::Type::Array) {
            const auto& items = args.items();
            if (!items.empty() && items[0].type() == JsonValue::Type::Array) {
                if (items.size() < 2 || items.size() > 3)
                    throw std::invalid_argument(
                        "multivariate method 'categorical_indices' nested-array args must be "
                        "[cumulative_weights, uniforms] or [cumulative_weights, uniforms, "
                        "inclusive]");
                cumulative_weights = items[0].as_double_vector();
                uniforms = items[1].as_double_vector();
                if (items.size() == 3) {
                    inclusive = items[2].type() == JsonValue::Type::Boolean
                                    ? items[2].as_bool()
                                    : (items[2].as_double() != 0.0);
                }
            } else {
                cumulative_weights = default_cumulative();
                uniforms = detail::arg_numbers(args);
            }
        } else {
            throw std::invalid_argument(
                "multivariate method 'categorical_indices' expects a JSON object or array");
        }
        std::vector<int> indices =
            Multinomial::categorical_indices(cumulative_weights, uniforms, inclusive);
        r.values.reserve(indices.size());
        for (int idx : indices) r.values.push_back(static_cast<double>(idx));
        return r;
    }
    if (method == "covariance") {
        int n = d->dimension();
        if (mvn || mvt || dir || mn) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    r.values.push_back(mvn   ? mvn->covariance(i, j)
                                       : mvt ? mvt->covariance(i, j)
                                       : dir ? dir->covariance(i, j)
                                             : mn->covariance(i, j));
            return r;
        }
        return no_such("covariance");
    }
    if (method == "random" || method == "random_lhs") {
        int n = detail::arg_int(args, 0, method.c_str());
        int seed = detail::arg_int(args, 1, method.c_str());
        if (method == "random_lhs") {
            if (mvn) flatten(mvn->latin_hypercube_random_values(n, seed));
            else if (mvt) flatten(mvt->latin_hypercube_random_values(n, seed));
            else return no_such("random_lhs");
        } else {
            if (mvn) flatten(mvn->generate_random_values(n, seed));
            else if (mvt) flatten(mvt->generate_random_values(n, seed));
            else if (dir) flatten(dir->generate_random_values(n, seed));
            else if (mn) flatten(mn->generate_random_values(n, seed));
            else return no_such("random");
        }
        return r;
    }
    throw std::runtime_error("unknown multivariate method: " + method);
}

}  // namespace corehydro::numerics::distributions::support
