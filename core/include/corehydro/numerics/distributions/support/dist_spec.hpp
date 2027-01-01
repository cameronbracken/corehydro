// corehydro ADDITION -- no upstream C# counterpart (sibling of models/model_spec.hpp and
// estimation/support/fit_runner.hpp).
//
// The one place a distribution object is built from a spec. The grammar is the fixture
// `construct` schema promoted to a first-class contract, so a fixture case, an oracle replay,
// and a user's dist_mixture() call build the identical object:
//
//   {"family": "Normal", "parameters": [0, 1]}
//   {"family": "GeneralizedPareto", "fit": {"data": [...], "method": "mle",
//    "fixed_location": 100.0}}
//   {"family": "GeneralizedPareto", "fit": {"data": [...], "method": "mle",
//    "fixed_parameters": [100.0, null, null]}}
//   {"family": "TruncatedDistribution", "base": <spec>, "bounds": [lo, hi]}
//   {"family": "Mixture", "components": [<spec>...], "weights": [...],
//    "zero_inflated": false, "zero_weight": 0.0}
//   {"family": "CompetingRisks", "components": [<spec>...],
//    "minimum_of_random_variables": true, "dependency": "Independent", "correlation": [[...]]}
//   {"family": "Empirical", "x": [...], "p": [...], "p_transform": "NormalZ",
//    "p_descending": false}
//   {"family": "KernelDensity", "data": [...], "kernel": "Gaussian", "bandwidth": h,
//    "bounded_by_data": true}
//
// MultivariateNormal and MultivariateStudentT specs accept four optional integrator settings
// beside their location/dispersion parameters -- "seed", "max_evaluations", "abs_error" and
// "rel_error". They configure the Genz/Genz-Bretz quasi-Monte-Carlo integrator behind the CDF
// (MVNDST for MultivariateNormal dim >= 3, MVTDST for MultivariateStudentT dim >= 2). The default
// seed is 12345; an explicit seed lets callers decorrelate numerical errors across instances.
//
// `target`/`params` are accepted as aliases of `family`/`parameters` because every fixture file
// spells them that way; renaming keys across the pinned corpus would buy nothing.
//
// An optional "set_parameters" array is applied after construction, serving the fixture arms
// that assert a value after a SetParameters round trip.
#pragma once

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/models/json_lite.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_fixed_parameter_estimation.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_factory.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/copulas/base/bivariate_copula_estimation.hpp"
#include "corehydro/numerics/distributions/copulas/base/copula_factory.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/kernel_density.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/distributions/multivariate/base/multivariate_distribution.hpp"
#include "corehydro/numerics/distributions/multivariate/bivariate_empirical.hpp"
#include "corehydro/numerics/distributions/multivariate/dirichlet.hpp"
#include "corehydro/numerics/distributions/multivariate/multinomial.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_student_t.hpp"
#include "corehydro/numerics/distributions/truncated_distribution.hpp"

namespace corehydro::numerics::distributions::support {

using models::spec::JsonValue;

// Same alias competing_risks.hpp uses (competing_risks.hpp:92): CompetingRisks::correlation_matrix
// / set_correlation_matrix are spelled in terms of it.
namespace prob = corehydro::numerics::data::probability;

// "family" with "target" accepted as an alias.
inline std::string spec_family(const JsonValue& s) {
    if (s.contains("family")) return s.at("family").as_string();
    if (s.contains("target")) return s.at("target").as_string();
    throw std::runtime_error("distribution spec: missing required key 'family'");
}

// "parameters" with "params" accepted as an alias; empty when neither is present.
inline std::vector<double> spec_parameters(const JsonValue& s) {
    if (s.contains("parameters") && !s.at("parameters").is_null())
        return s.at("parameters").as_double_vector();
    if (s.contains("params") && !s.at("params").is_null())
        return s.at("params").as_double_vector();
    return {};
}

std::unique_ptr<UnivariateDistributionBase> build_univariate(const JsonValue& spec);

namespace detail {

// Lifted verbatim from core/tests/test_fixtures.cpp:967 (`static prob::DependencyType
// parse_dependency(const std::string&)`), placed in this namespace so it is the single
// spelling both the fixture runner and this shared builder use.
inline prob::DependencyType parse_dependency(const std::string& d) {
    if (d == "Independent") return prob::DependencyType::Independent;
    if (d == "PerfectlyPositive") return prob::DependencyType::PerfectlyPositive;
    if (d == "PerfectlyNegative") return prob::DependencyType::PerfectlyNegative;
    if (d == "CorrelationMatrix") return prob::DependencyType::CorrelationMatrix;
    throw std::runtime_error("unknown dependency type: " + d);
}

inline EmpiricalTransform parse_empirical_transform(const std::string& t) {
    if (t == "None") return EmpiricalTransform::None;
    if (t == "NormalZ") return EmpiricalTransform::NormalZ;
    throw std::runtime_error("unknown p_transform '" + t + "'; expected None or NormalZ");
}

inline KernelType parse_kernel_type(const std::string& k) {
    if (k == "Epanechnikov") return KernelType::Epanechnikov;
    if (k == "Gaussian") return KernelType::Gaussian;
    if (k == "Triangular") return KernelType::Triangular;
    if (k == "Uniform") return KernelType::Uniform;
    throw std::runtime_error("unknown kernel '" + k +
                             "'; expected Gaussian, Epanechnikov, Triangular or Uniform");
}

inline ParameterEstimationMethod parse_estimation_method(const std::string& m) {
    if (m == "mle" || m == "MaximumLikelihood")
        return ParameterEstimationMethod::MaximumLikelihood;
    if (m == "lmom" || m == "lmoments" || m == "MethodOfLinearMoments")
        return ParameterEstimationMethod::MethodOfLinearMoments;
    if (m == "mom" || m == "moments" || m == "MethodOfMoments")
        return ParameterEstimationMethod::MethodOfMoments;
    throw std::runtime_error("unknown estimation method '" + m +
                             "'; expected mle, lmom or mom");
}

inline std::vector<double> parse_fixed_parameters(const JsonValue& arr) {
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
                throw std::invalid_argument("invalid fixed_parameters entry '" + s +
                                            "'; expected a number or null");
        } else {
            out.push_back(v.as_double());
        }
    }
    return out;
}

inline std::unique_ptr<UnivariateDistributionBase> build_flat(const std::string& family,
                                                              const JsonValue& spec) {
    std::unique_ptr<UnivariateDistributionBase> d;
    try {
        d = create_distribution(family);
    } catch (const std::exception&) {
        throw std::runtime_error("unknown distribution family '" + family + "'");
    }
    std::vector<double> p = spec_parameters(spec);
    const bool has_fit = spec.contains("fit") && !spec.at("fit").is_null();
    if (has_fit && !p.empty())
        throw std::invalid_argument("distribution '" + family +
                                    "' spec cannot carry both 'parameters' and 'fit'");
    if (has_fit) {
        const JsonValue& fit = spec.at("fit");
        std::vector<double> data = fit.at("data").as_double_vector();
        ParameterEstimationMethod pe_method =
            parse_estimation_method(fit.value_or("method", "mle"));
        const bool fit_has_fp =
            fit.contains("fixed_parameters") && !fit.at("fixed_parameters").is_null();
        const bool top_has_fp =
            spec.contains("fixed_parameters") && !spec.at("fixed_parameters").is_null();
        const bool fit_has_fl =
            fit.contains("fixed_location") && !fit.at("fixed_location").is_null();
        const bool top_has_fl =
            spec.contains("fixed_location") && !spec.at("fixed_location").is_null();
        const bool has_fp = fit_has_fp || top_has_fp;
        const bool has_fl = fit_has_fl || top_has_fl;
        if (has_fp && has_fl)
            throw std::invalid_argument(
                "distribution fit: specify either 'fixed_parameters' or 'fixed_location', not "
                "both");
        if (has_fp || has_fl) {
            auto* fest = dynamic_cast<IFixedParameterEstimation*>(d.get());
            if (fest == nullptr)
                throw std::runtime_error("distribution '" + family +
                                         "' does not implement IFixedParameterEstimation");
            std::vector<double> fixed;
            if (has_fp) {
                fixed = parse_fixed_parameters(fit_has_fp ? fit.at("fixed_parameters")
                                                          : spec.at("fixed_parameters"));
            } else {
                double loc = (fit_has_fl ? fit.at("fixed_location") : spec.at("fixed_location"))
                                 .as_double();
                fixed.assign(static_cast<std::size_t>(d->number_of_parameters()),
                             std::numeric_limits<double>::quiet_NaN());
                if (!fixed.empty()) fixed[0] = loc;
            }
            fest->estimate(data, pe_method, fixed);
        } else {
            auto* est = dynamic_cast<IEstimation*>(d.get());
            if (est == nullptr)
                throw std::runtime_error("distribution '" + family +
                                         "' does not implement IEstimation");
            est->estimate(data, pe_method);
        }
        return d;
    }
    if (!p.empty()) {
        if (static_cast<int>(p.size()) != d->number_of_parameters())
            throw std::invalid_argument(
                "distribution '" + family + "' expects " +
                std::to_string(d->number_of_parameters()) + " parameters; got " +
                std::to_string(p.size()));
        d->set_parameters(p);
    }
    return d;
}

}  // namespace detail

// Builds any univariate distribution, flat or composite, nested to any depth.
inline std::unique_ptr<UnivariateDistributionBase> build_univariate(const JsonValue& spec) {
    std::string family = spec_family(spec);
    std::unique_ptr<UnivariateDistributionBase> out;

    if (family == "TruncatedDistribution") {
        std::unique_ptr<UnivariateDistributionBase> base = build_univariate(spec.at("base"));
        const std::vector<double> b = spec.at("bounds").as_double_vector();
        if (b.size() != 2)
            throw std::runtime_error("TruncatedDistribution: 'bounds' needs exactly two values");
        out = std::make_unique<TruncatedDistribution>(std::move(base), b[0], b[1]);
    } else if (family == "Mixture") {
        std::vector<double> weights = spec.at("weights").as_double_vector();
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        for (const JsonValue& c : spec.at("components").items())
            comps.push_back(build_univariate(c));
        auto mix = std::make_unique<Mixture>(std::move(weights), std::move(comps));
        // IsZeroInflated before ZeroWeight, matching the C# Clone() initializer order: both
        // setters renormalize the component weights as a side effect.
        mix->set_is_zero_inflated(spec.value_or("zero_inflated", false));
        mix->set_zero_weight(spec.value_or("zero_weight", 0.0));
        out = std::move(mix);
    } else if (family == "CompetingRisks") {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        for (const JsonValue& c : spec.at("components").items())
            comps.push_back(build_univariate(c));
        auto cr = std::make_unique<CompetingRisks>(std::move(comps));
        cr->minimum_of_random_variables = spec.value_or("minimum_of_random_variables", true);
        if (spec.contains("dependency"))
            cr->set_dependency(detail::parse_dependency(spec.at("dependency").as_string()));
        if (spec.contains("correlation")) {
            prob::Matrix2D corr;
            for (const JsonValue& row : spec.at("correlation").items())
                corr.push_back(row.as_double_vector());
            cr->set_correlation_matrix(std::move(corr));
        }
        out = std::move(cr);
    } else if (family == "Empirical") {
        std::vector<double> x = spec.at("x").as_double_vector();
        std::vector<double> p = spec.at("p").as_double_vector();
        EmpiricalTransform pt = EmpiricalTransform::NormalZ;
        if (spec.contains("p_transform"))
            pt = detail::parse_empirical_transform(spec.at("p_transform").as_string());
        bool p_desc = spec.value_or("p_descending", false);
        bool strict_x = spec.value_or("strict_x", false);
        bool strict_p = spec.value_or("strict_p", true);
        auto order_x = data::SortOrder::Ascending;
        auto order_y = p_desc ? data::SortOrder::Descending : data::SortOrder::Ascending;
        auto empirical = std::make_unique<EmpiricalDistribution>(
            std::move(x), std::move(p), strict_x, order_x, strict_p, order_y, true, pt);
        if (spec.contains("extrapolation")) {
            const std::string& policy = spec.at("extrapolation").as_string();
            using data::paired_data::ExtrapolationSides;
            if (policy == "none" || policy == "None")
                empirical->set_extrapolation(ExtrapolationSides::None);
            else if (policy == "below" || policy == "Below")
                empirical->set_extrapolation(ExtrapolationSides::Below);
            else if (policy == "above" || policy == "Above")
                empirical->set_extrapolation(ExtrapolationSides::Above);
            else if (policy == "both" || policy == "Both")
                empirical->set_extrapolation(ExtrapolationSides::Both);
            else
                throw std::runtime_error("unknown empirical extrapolation policy: " + policy);
        }
        out = std::move(empirical);
    } else if (family == "KernelDensity") {
        std::vector<double> data = spec.at("data").as_double_vector();
        KernelType kt = KernelType::Gaussian;
        if (spec.contains("kernel")) kt = detail::parse_kernel_type(spec.at("kernel").as_string());
        std::unique_ptr<KernelDensity> kde;
        if (spec.contains("bandwidth"))
            kde = std::make_unique<KernelDensity>(std::move(data), kt,
                                                  spec.at("bandwidth").as_double());
        else
            kde = std::make_unique<KernelDensity>(std::move(data), kt);
        if (spec.contains("bounded_by_data"))
            kde->set_bounded_by_data(spec.at("bounded_by_data").as_bool());
        out = std::move(kde);
    } else {
        out = detail::build_flat(family, spec);
    }

    if (spec.contains("set_parameters")) {
        std::vector<double> sp = spec.at("set_parameters").as_double_vector();
        if (static_cast<int>(sp.size()) != out->number_of_parameters())
            throw std::invalid_argument(
                "distribution '" + family + "' expects " +
                std::to_string(out->number_of_parameters()) + " parameters in set_parameters; got " +
                std::to_string(sp.size()));
        out->set_parameters(sp);
    }
    return out;
}

}  // namespace corehydro::numerics::distributions::support

// corehydro ADDITION, placed in the vendored `copulas` namespace (not `support`) so
// build_copula below can call it unqualified as `copulas::set_theta_from_tau`. SetThetaFromTau
// is a member of each concrete Archimedean class in the C# source, not part of
// IBivariateCopula/IArchimedeanCopula, so it cannot be called through the BivariateCopula base
// pointer. Lifted from the fixture runner's `set_theta_from_tau_dispatch`
// (test_fixtures.cpp:1588-1605) -- the exact branch set: Clayton, AliMikhailHaq, Gumbel (Joe
// has no SetThetaFromTau in the C# source). Returns false rather than throwing for any other
// family, so the caller composes its own error message naming the family.
namespace corehydro::numerics::distributions::copulas {

inline bool set_theta_from_tau(BivariateCopula& copula, const std::vector<double>& x,
                               const std::vector<double>& y) {
    if (auto* c = dynamic_cast<ClaytonCopula*>(&copula)) {
        c->set_theta_from_tau(x, y);
        return true;
    }
    if (auto* c = dynamic_cast<AMHCopula*>(&copula)) {
        c->set_theta_from_tau(x, y);
        return true;
    }
    if (auto* c = dynamic_cast<GumbelCopula*>(&copula)) {
        c->set_theta_from_tau(x, y);
        return true;
    }
    if (auto* c = dynamic_cast<FrankCopula*>(&copula)) {
        c->set_theta_from_tau(x, y);
        return true;
    }
    if (auto* c = dynamic_cast<JoeCopula*>(&copula)) {
        c->set_theta_from_tau(x, y);
        return true;
    }
    return false;
}

}  // namespace corehydro::numerics::distributions::copulas

namespace corehydro::numerics::distributions::support {

// Lifted from the fixture runner's `build_multivariate`'s local `parse_transform` lambda
// (test_fixtures.cpp:1366-1375). Same accepted strings as BivariateEmpirical's transform
// grammar.
inline corehydro::numerics::data::Transform parse_bivariate_transform(const std::string& t) {
    using corehydro::numerics::data::Transform;
    if (t == "None") return Transform::None;
    if (t == "Logarithmic") return Transform::Logarithmic;
    if (t == "NormalZ") return Transform::NormalZ;
    throw std::runtime_error("unknown transform '" + t + "'; expected None, Logarithmic or NormalZ");
}

// The Weibull plotting positions of a sample, rank / (n + 1), over the ported
// Statistics::RanksInPlace (ties take the average rank of their run). This is the transform the
// pseudo-likelihood surface is defined on: BivariateCopula::PseudoLogLikelihood takes values
// already on (0, 1) and does NOT rank internally, and the C# BivariateCopulaEstimation.MPL
// carries the same contract in its own remarks ("sample data ... should be the plotting
// positions of the data"). Doing it here rather than in each binding keeps R, Python, the
// fixture runner and the oracle emitter on one implementation.
//
// It is idempotent on values that are already plotting positions of a distinct-valued sample,
// so a caller that pre-transformed (every `mpl` fixture case does) is unaffected.
inline std::vector<double> plotting_positions(const std::vector<double>& sample) {
    std::vector<double> pp = corehydro::numerics::data::ranks_in_place(sample);
    const double denominator = static_cast<double>(pp.size()) + 1.0;
    for (double& v : pp) v /= denominator;
    return pp;
}

// MLE-fits a marginal to its own sample when, and only when, its spec named a family without
// parameters. IFM (BivariateCopulaEstimation's `ifm`) optimizes theta ALONE and takes the
// marginals as already fitted, so a bare family left default-constructed would have theta
// optimized against a standard Normal(0, 1) instead of against the data -- a wrong answer with
// no error. Full MLE re-estimates the marginals itself, so the pre-fit only supplies the
// starting object there; MPL ignores the marginals and `tau` does not use them.
inline bool is_composite_family(const std::string& family) {
    return family == "TruncatedDistribution" || family == "Mixture" ||
           family == "CompetingRisks" || family == "Empirical" || family == "KernelDensity";
}

inline void prefit_marginal(UnivariateDistributionBase* marginal, const JsonValue& margin_spec,
                            const std::vector<double>& sample, const char* which) {
    if (marginal == nullptr) return;
    if (!spec_parameters(margin_spec).empty() ||
        (margin_spec.contains("fit") && !margin_spec.at("fit").is_null()) ||
        is_composite_family(spec_family(margin_spec)))
        return;  // already parameterized (flat parameters, fit spec, or composite); used as given
    auto* est = dynamic_cast<IEstimation*>(marginal);
    if (est == nullptr)
        throw std::runtime_error(std::string("copula fit: ") + which + " names '" +
                                 spec_family(margin_spec) +
                                 "' without parameters, but that family does not implement "
                                 "IEstimation, so it cannot be fitted to the sample");
    est->estimate(sample, ParameterEstimationMethod::MaximumLikelihood);
}

// A copula spec is either parameterized ({"theta": x, "df"?: y}) or fitted
// ({"fit": {"x", "y", "method", "margin_x"?, "margin_y"?}}). Marginals attach in both forms.
// In the fit form a marginal that names a family with no parameters is MLE-fitted to its own
// sample first (x for margin_x, y for margin_y) -- see prefit_marginal above.
//
// "x" and "y" are always the raw paired observations, for every method: the "mpl" arm converts
// them to plotting positions itself (see plotting_positions above).
inline std::unique_ptr<copulas::BivariateCopula> build_copula(const JsonValue& spec) {
    std::string family = spec_family(spec);
    std::unique_ptr<copulas::BivariateCopula> c;
    try {
        c = copulas::create_copula(family);
    } catch (const std::exception&) {
        throw std::runtime_error("unknown copula family '" + family +
                                 "'; expected AliMikhailHaq, Clayton, Frank, Gumbel, Joe, "
                                 "Normal, StudentT or Independence");
    }

    auto attach = [&](const JsonValue& holder) {
        if (holder.contains("margin_x"))
            c->marginal_distribution_x =
                std::shared_ptr<UnivariateDistributionBase>(build_univariate(holder.at("margin_x")));
        if (holder.contains("margin_y"))
            c->marginal_distribution_y =
                std::shared_ptr<UnivariateDistributionBase>(build_univariate(holder.at("margin_y")));
    };

    if (spec.contains("fit")) {
        const JsonValue& fit = spec.at("fit");
        attach(fit);
        std::vector<double> x = fit.at("x").as_double_vector();
        std::vector<double> y = fit.at("y").as_double_vector();
        std::string method = fit.value_or("method", "mpl");
        if (method == "ifm" || method == "mle") {
            if (fit.contains("margin_x"))
                prefit_marginal(c->marginal_distribution_x.get(), fit.at("margin_x"), x, "margin_x");
            if (fit.contains("margin_y"))
                prefit_marginal(c->marginal_distribution_y.get(), fit.at("margin_y"), y, "margin_y");
        }
        if (method == "tau") {
            // Only three concrete copulas implement SetThetaFromTau upstream.
            if (!copulas::set_theta_from_tau(*c, x, y))
                throw std::runtime_error("method 'tau' is not available for '" + family +
                                         "'; upstream implements SetThetaFromTau for Clayton, "
                                         "Gumbel, Frank, Joe and AliMikhailHaq only");
        } else if (method == "mpl") {
            // Pseudo-likelihood is defined on the plotting positions, not on the data scale --
            // see plotting_positions above. Ranking here means a caller passes raw paired
            // observations for every method.
            copulas::estimate(*c, plotting_positions(x), plotting_positions(y),
                              copulas::CopulaEstimationMethod::PseudoLikelihood);
        } else if (method == "ifm") {
            copulas::estimate(*c, x, y, copulas::CopulaEstimationMethod::InferenceFromMargins);
        } else if (method == "mle") {
            copulas::estimate(*c, x, y, copulas::CopulaEstimationMethod::FullLikelihood);
        } else {
            throw std::runtime_error("unknown copula fit method '" + method +
                                     "'; expected mpl, ifm, mle or tau");
        }
        return c;
    }

    std::vector<double> params;
    if (spec.contains("theta")) params.push_back(spec.at("theta").as_double());
    if (spec.contains("df")) params.push_back(spec.at("df").as_double());
    if (!params.empty()) {
        if (static_cast<int>(params.size()) != c->number_of_copula_parameters())
            throw std::invalid_argument(
                "copula '" + family + "' expects " +
                std::to_string(c->number_of_copula_parameters()) + " parameter(s); got " +
                std::to_string(params.size()));
        c->set_copula_parameters(params);
    }
    attach(spec);
    return c;
}

inline std::unique_ptr<MultivariateDistribution> build_multivariate(const JsonValue& spec) {
    std::string family = spec_family(spec);
    auto rows = [](const JsonValue& m) {
        std::vector<std::vector<double>> out;
        for (const JsonValue& row : m.items()) out.push_back(row.as_double_vector());
        return out;
    };
    if (family == "MultivariateNormal") {
        std::vector<double> mean = spec.at("mean").as_double_vector();
        la::DecompositionMethod decomposition = la::DecompositionMethod::Cholesky;
        if (spec.contains("decomposition")) {
            std::string value = spec.at("decomposition").as_string();
            if (value == "SingularValue" || value == "singular_value" || value == "svd")
                decomposition = la::DecompositionMethod::SingularValue;
            else if (value != "Cholesky" && value != "cholesky")
                throw std::runtime_error("unknown decomposition '" + value +
                                         "'; expected Cholesky or SingularValue");
        }
        std::unique_ptr<MultivariateNormal> m =
            spec.contains("covariance")
                ? std::make_unique<MultivariateNormal>(std::move(mean), rows(spec.at("covariance")),
                                                       decomposition)
                : std::make_unique<MultivariateNormal>(std::move(mean), decomposition);
        // The four Genz-integrator settings, applied AFTER construction because
        // set_parameters resets max_evaluations to its 1000 x dimension default. An absent key
        // leaves the ported default untouched. `seed` is what makes a dimension >= 3 CDF
        // reproducible at all: MVNDST draws from the instance's own Mersenne Twister, which
        // clock-seeds otherwise.
        if (spec.contains("seed") && !spec.at("seed").is_null())
            m->set_mvnuni_seed(spec.at("seed").as_int());
        if (spec.contains("max_evaluations") && !spec.at("max_evaluations").is_null())
            m->set_max_evaluations(spec.at("max_evaluations").as_int());
        if (spec.contains("abs_error") && !spec.at("abs_error").is_null())
            m->set_absolute_error(spec.at("abs_error").as_double());
        if (spec.contains("rel_error") && !spec.at("rel_error").is_null())
            m->set_relative_error(spec.at("rel_error").as_double());
        return m;
    }
    if (family == "MultivariateStudentT") {
        double df = spec.at("df").as_double();
        std::vector<double> loc = spec.at("location").as_double_vector();
        std::unique_ptr<MultivariateStudentT> m =
            (!spec.contains("scale") || spec.at("scale").is_null())
                ? std::make_unique<MultivariateStudentT>(df, std::move(loc))
                : std::make_unique<MultivariateStudentT>(df, std::move(loc), rows(spec.at("scale")));
        // The four Genz-Bretz MVTDST integrator settings, applied after construction to mirror
        // MultivariateNormal above. Absent keys leave the ported defaults untouched.
        if (spec.contains("seed") && !spec.at("seed").is_null())
            m->set_mvnuni_seed(spec.at("seed").as_int());
        if (spec.contains("max_evaluations") && !spec.at("max_evaluations").is_null())
            m->set_max_evaluations(spec.at("max_evaluations").as_int());
        if (spec.contains("abs_error") && !spec.at("abs_error").is_null())
            m->set_absolute_error(spec.at("abs_error").as_double());
        if (spec.contains("rel_error") && !spec.at("rel_error").is_null())
            m->set_relative_error(spec.at("rel_error").as_double());
        return m;
    }
    if (family == "Dirichlet") return std::make_unique<Dirichlet>(spec.at("alpha").as_double_vector());
    if (family == "Multinomial")
        return std::make_unique<Multinomial>(spec.at("trials").as_int(),
                                             spec.at("probabilities").as_double_vector());
    if (family == "BivariateEmpirical") {
        auto tf = [&](const char* key) {
            return parse_bivariate_transform(spec.value_or(key, "None"));
        };
        return std::make_unique<BivariateEmpirical>(
            spec.at("x1").as_double_vector(), spec.at("x2").as_double_vector(),
            rows(spec.at("p")), tf("x1_transform"), tf("x2_transform"), tf("p_transform"));
    }
    throw std::runtime_error("unknown multivariate family '" + family +
                             "'; expected MultivariateNormal, MultivariateStudentT, Dirichlet, "
                             "Multinomial or BivariateEmpirical");
}

}  // namespace corehydro::numerics::distributions::support
