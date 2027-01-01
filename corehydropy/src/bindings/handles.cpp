// Stateful pybind11 handles for corehydropy._core: direct C++ object bindings for hot loops,
// non-finite arguments (+/-inf, NaN), and zero-JSON evaluation of UnivariateDistributionBase,
// MersenneTwister, BootstrapAnalysis, UncertaintyAnalysisResults, MultivariateNormal, and
// MultivariateStudentT, plus Poisson GEV <-> GPD parameter conversions.
// Core headers are vendored under ../corehydro_core/include (a symlink into core/; regenerate
// real files with tools/materialize_core.py).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/models/json_lite.hpp"
#include "corehydro/numerics/data/interpolation/transform.hpp"
#include "corehydro/numerics/distributions/base/i_bootstrappable.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_fixed_parameter_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_linear_moment_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_standard_error.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_factory.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/generalized_pareto.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_student_t.hpp"
#include "corehydro/numerics/distributions/support/dist_spec.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/uncertainty_analysis_results.hpp"
#include "corehydro/numerics/math/optimization/support/parameter_set.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "bindings.hpp"

namespace py = pybind11;
namespace dist = corehydro::numerics::distributions;
namespace supp = corehydro::numerics::distributions::support;
namespace samp = corehydro::numerics::sampling;
namespace num = corehydro::numerics;

namespace {

dist::ParameterEstimationMethod parse_est_method(const std::string& m) {
    std::string k;
    k.reserve(m.size());
    for (char c : m) {
        if (c != '_' && c != '-' && c != ' ')
            k.push_back(static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c));
    }
    if (k == "mle" || k == "maximumlikelihood")
        return dist::ParameterEstimationMethod::MaximumLikelihood;
    if (k == "mom" || k == "moments" || k == "methodofmoments")
        return dist::ParameterEstimationMethod::MethodOfMoments;
    if (k == "lmom" || k == "lmoments" || k == "methodoflinearmoments")
        return dist::ParameterEstimationMethod::MethodOfLinearMoments;
    throw py::value_error("unknown estimation method '" + m +
                          "' (expected 'mle', 'mom', or 'lmom')");
}

class DistributionHandle {
   public:
    explicit DistributionHandle(std::unique_ptr<dist::UnivariateDistributionBase> ptr,
                                std::string fam = "")
        : dist_(std::move(ptr)), family_(std::move(fam)) {}

    static std::shared_ptr<DistributionHandle> from_family(const std::string& family,
                                                           const std::vector<double>& params) {
        auto d = dist::create_distribution(family);
        if (!params.empty()) d->set_parameters(params);
        return std::make_shared<DistributionHandle>(std::move(d), family);
    }

    static std::shared_ptr<DistributionHandle> from_spec(const std::string& spec_json) {
        auto spec = corehydro::models::spec::parse_json(spec_json);
        std::string fam = supp::spec_family(spec);
        auto d = supp::build_univariate(spec);
        return std::make_shared<DistributionHandle>(std::move(d), std::move(fam));
    }

    static std::shared_ptr<DistributionHandle> empirical(
        const std::vector<double>& x, const std::vector<double>& p,
        const std::string& p_transform = "NormalZ", bool p_descending = false) {
        using dist::EmpiricalTransform;
        EmpiricalTransform t = EmpiricalTransform::NormalZ;
        if (p_transform == "None" || p_transform == "none")
            t = EmpiricalTransform::None;
        else if (p_transform == "NormalZ" || p_transform == "normal_z" || p_transform == "Normal")
            t = EmpiricalTransform::NormalZ;
        else
            throw py::value_error("unknown empirical transform '" + p_transform + "'");
        auto d = std::make_unique<dist::EmpiricalDistribution>(x, p, t, p_descending);
        return std::make_shared<DistributionHandle>(std::move(d), "Empirical");
    }

    dist::UnivariateDistributionBase* raw() const { return dist_.get(); }
    const std::string& family() const { return family_; }
    std::vector<double> parameters() const { return dist_->get_parameters(); }
    void set_parameters(const std::vector<double>& p) { dist_->set_parameters(p); }
    bool parameters_valid() const { return dist_->parameters_valid(); }
    std::vector<std::string> parameter_names() const { return dist_->parameter_names(); }
    std::vector<std::string> parameter_names_short_form() const {
        return dist_->parameter_names_short_form();
    }

    double mean() const { return dist_->mean(); }
    double median() const { return dist_->median(); }
    double mode() const { return dist_->mode(); }
    double standard_deviation() const { return dist_->standard_deviation(); }
    double skewness() const { return dist_->skewness(); }
    double kurtosis() const { return dist_->kurtosis(); }
    double minimum() const { return dist_->minimum(); }
    double maximum() const { return dist_->maximum(); }

    double pdf(double x) const { return dist_->pdf(x); }
    std::vector<double> pdf_v(const std::vector<double>& xs) const { return dist_->pdf(xs); }
    double log_pdf(double x) const { return dist_->log_pdf(x); }
    std::vector<double> log_pdf_v(const std::vector<double>& xs) const {
        return dist_->log_pdf(xs);
    }
    double cdf(double x) const { return dist_->cdf(x); }
    std::vector<double> cdf_v(const std::vector<double>& xs) const { return dist_->cdf(xs); }
    double ccdf(double x) const { return dist_->ccdf(x); }
    std::vector<double> ccdf_v(const std::vector<double>& xs) const { return dist_->ccdf(xs); }
    double log_cdf(double x) const { return dist_->log_cdf(x); }
    std::vector<double> log_cdf_v(const std::vector<double>& xs) const {
        return dist_->log_cdf(xs);
    }
    double log_ccdf(double x) const { return dist_->log_ccdf(x); }
    std::vector<double> log_ccdf_v(const std::vector<double>& xs) const {
        return dist_->log_ccdf(xs);
    }
    double inverse_cdf(double p) const { return dist_->inverse_cdf(p); }
    std::vector<double> inverse_cdf_v(const std::vector<double>& ps) const {
        return dist_->inverse_cdf(ps);
    }
    double inverse_ccdf(double p) const { return dist_->inverse_ccdf(p); }
    std::vector<double> inverse_ccdf_v(const std::vector<double>& ps) const {
        return dist_->inverse_ccdf(ps);
    }

    std::vector<double> generate_random_values(int n, int seed = -1) const {
        return dist_->generate_random_values(n, seed);
    }
    double log_likelihood(const std::vector<double>& sample) const {
        return dist_->log_likelihood(sample);
    }

    void estimate(const std::vector<double>& sample, const std::string& method = "mle") {
        auto* est = dynamic_cast<dist::IEstimation*>(dist_.get());
        if (est == nullptr)
            throw py::value_error("distribution '" + family_ + "' does not support estimation");
        est->estimate(sample, parse_est_method(method));
    }

    void estimate_fixed(const std::vector<double>& sample, const std::string& method,
                        const std::vector<std::optional<double>>& fixed_params) {
        auto* est = dynamic_cast<dist::IFixedParameterEstimation*>(dist_.get());
        if (est == nullptr)
            throw py::value_error("distribution '" + family_ +
                                  "' does not support fixed-parameter estimation");
        std::vector<double> fp;
        fp.reserve(fixed_params.size());
        for (const auto& v : fixed_params)
            fp.push_back(v.has_value() ? *v : std::numeric_limits<double>::quiet_NaN());
        est->estimate(sample, parse_est_method(method), fp);
    }

    std::vector<double> linear_moments_from_parameters(const std::vector<double>& params) const {
        auto* lm = dynamic_cast<const dist::ILinearMomentEstimation*>(dist_.get());
        if (lm == nullptr)
            throw py::value_error("distribution '" + family_ + "' has no L-moments");
        return lm->linear_moments_from_parameters(params);
    }

    std::vector<double> parameters_from_linear_moments(const std::vector<double>& moments) const {
        auto* lm = dynamic_cast<const dist::ILinearMomentEstimation*>(dist_.get());
        if (lm == nullptr)
            throw py::value_error("distribution '" + family_ + "' has no L-moments");
        return lm->parameters_from_linear_moments(moments);
    }

    bool has_standard_error() const {
        return dynamic_cast<const dist::IStandardError*>(dist_.get()) != nullptr;
    }

    std::vector<std::vector<double>> parameter_covariance(int sample_size,
                                                          const std::string& method = "mle") const {
        const auto* se = dynamic_cast<const dist::IStandardError*>(dist_.get());
        if (se == nullptr)
            throw std::runtime_error("distribution '" + family_ +
                                     "' does not implement IStandardError");
        return se->parameter_covariance(sample_size, parse_est_method(method));
    }

    double quantile_variance(double probability, int sample_size,
                             const std::string& method = "mle") const {
        const auto* se = dynamic_cast<const dist::IStandardError*>(dist_.get());
        if (se == nullptr)
            throw std::runtime_error("distribution '" + family_ +
                                     "' does not implement IStandardError");
        return se->quantile_variance(probability, sample_size, parse_est_method(method));
    }

    std::vector<double> quantile_gradient(double probability) const {
        const auto* se = dynamic_cast<const dist::IStandardError*>(dist_.get());
        if (se == nullptr)
            throw std::runtime_error("distribution '" + family_ +
                                     "' does not implement IStandardError");
        return se->quantile_gradient(probability);
    }

    py::tuple parameter_set_quantiles(const std::vector<std::vector<double>>& parameter_sets,
                                      const std::vector<double>& probabilities) const {
        std::vector<bool> valid;
        auto q = dist_->parameter_set_quantiles(parameter_sets, probabilities, valid);
        return py::make_tuple(q, valid);
    }

    std::shared_ptr<DistributionHandle> clone() const {
        return std::make_shared<DistributionHandle>(dist_->clone(), family_);
    }

   private:
    std::unique_ptr<dist::UnivariateDistributionBase> dist_;
    std::string family_;
};

class UncertaintyAnalysisResultsHandle {
   public:
    UncertaintyAnalysisResultsHandle() = default;
    explicit UncertaintyAnalysisResultsHandle(dist::UncertaintyAnalysisResults r)
        : results_(std::move(r)) {}

    void process_mode_curve(const std::shared_ptr<DistributionHandle>& parent,
                            const std::vector<double>& probs) {
        if (!parent) throw py::value_error("parent distribution cannot be None");
        results_.process_mode_curve(*parent->raw(), probs);
    }

    void process_confidence_intervals(
        const std::vector<std::shared_ptr<DistributionHandle>>& sampled,
        const std::vector<double>& probs, double alpha = 0.1) {
        std::vector<const dist::UnivariateDistributionBase*> view;
        view.reserve(sampled.size());
        for (const auto& h : sampled) view.push_back(h ? h->raw() : nullptr);
        results_.process_confidence_intervals(view, probs, alpha);
    }

    void process_mean_curve(const std::vector<std::shared_ptr<DistributionHandle>>& sampled,
                            const std::vector<double>& probs, double min_prob = 0.001,
                            double max_prob = 1.0 - 1e-9) {
        std::vector<const dist::UnivariateDistributionBase*> view;
        view.reserve(sampled.size());
        for (const auto& h : sampled) view.push_back(h ? h->raw() : nullptr);
        results_.process_mean_curve(view, probs, min_prob, max_prob);
    }

    void process_mean_curve_weighted(
        const std::vector<std::shared_ptr<DistributionHandle>>& sampled,
        const std::vector<double>& probs, const std::vector<double>& weights,
        double min_prob = 0.001, double max_prob = 1.0 - 1e-9) {
        std::vector<const dist::UnivariateDistributionBase*> view;
        view.reserve(sampled.size());
        for (const auto& h : sampled) view.push_back(h ? h->raw() : nullptr);
        results_.process_mean_curve(view, probs, weights, min_prob, max_prob);
    }

    const std::vector<double>& mode_curve() const { return results_.mode_curve; }
    const std::vector<double>& mean_curve() const { return results_.mean_curve; }
    std::vector<std::vector<double>> confidence_intervals() const {
        std::vector<std::vector<double>> out;
        out.reserve(results_.confidence_intervals.size());
        for (const auto& pair : results_.confidence_intervals)
            out.push_back({pair[0], pair[1]});
        return out;
    }

   private:
    dist::UncertaintyAnalysisResults results_;
};

class BootstrapAnalysisHandle {
   public:
    BootstrapAnalysisHandle(const std::shared_ptr<DistributionHandle>& parent,
                            const std::string& estimation_method, int sample_size,
                            int replications = 10000, int seed = 12345)
        : family_(parent ? parent->family() : ""),
          ba_(*require_parent(parent), parse_est_method(estimation_method), sample_size,
              replications, seed) {}

    std::vector<std::shared_ptr<DistributionHandle>> distributions() {
        auto raw_list = ba_.distributions();
        std::vector<std::shared_ptr<DistributionHandle>> out;
        out.reserve(raw_list.size());
        for (auto& d : raw_list) {
            if (d)
                out.push_back(std::make_shared<DistributionHandle>(std::move(d), family_));
            else
                out.push_back(nullptr);
        }
        return out;
    }

    std::vector<std::shared_ptr<DistributionHandle>> distributions_from_parameters(
        const std::vector<std::vector<double>>& param_sets) {
        std::vector<num::math::optimization::ParameterSet> sets;
        sets.reserve(param_sets.size());
        for (const auto& p : param_sets) sets.emplace_back(p, 0.0);
        auto raw_list = ba_.distributions(sets);
        std::vector<std::shared_ptr<DistributionHandle>> out;
        out.reserve(raw_list.size());
        for (auto& d : raw_list) {
            if (d)
                out.push_back(std::make_shared<DistributionHandle>(std::move(d), family_));
            else
                out.push_back(nullptr);
        }
        return out;
    }

    std::vector<std::vector<double>> parameters(
        const std::optional<std::vector<std::shared_ptr<DistributionHandle>>>& dists =
            std::nullopt) {
        if (!dists.has_value()) return ba_.parameters(nullptr);
        auto view = to_view(*dists);
        return ba_.parameters(&view);
    }

    std::vector<std::vector<double>> quantiles(
        const std::vector<double>& probs,
        const std::optional<std::vector<std::shared_ptr<DistributionHandle>>>& dists =
            std::nullopt) {
        if (!dists.has_value()) return ba_.quantiles(probs);
        auto view = to_view(*dists);
        return ba_.quantiles(probs, &view);
    }

    UncertaintyAnalysisResultsHandle estimate(
        const std::vector<double>& probs, double alpha = 0.1,
        bool record_parameter_sets = true,
        const std::optional<std::vector<std::shared_ptr<DistributionHandle>>>& dists =
            std::nullopt) {
        if (!dists.has_value()) {
            return UncertaintyAnalysisResultsHandle(
                ba_.estimate(probs, alpha, nullptr, record_parameter_sets));
        }
        auto view = to_view(*dists);
        return UncertaintyAnalysisResultsHandle(
            ba_.estimate(probs, alpha, &view, record_parameter_sets));
    }

    int failed_replications() const { return ba_.failed_replications(); }
    int sample_size() const { return ba_.sample_size(); }
    int replications() const { return ba_.replications(); }
    int prng_seed() const { return ba_.prng_seed(); }

   private:
    static const dist::UnivariateDistributionBase* require_parent(
        const std::shared_ptr<DistributionHandle>& p) {
        if (!p || !p->raw()) throw py::value_error("parent distribution cannot be None");
        return p->raw();
    }

    static std::vector<const dist::UnivariateDistributionBase*> to_view(
        const std::vector<std::shared_ptr<DistributionHandle>>& handles) {
        std::vector<const dist::UnivariateDistributionBase*> view;
        view.reserve(handles.size());
        for (const auto& h : handles) view.push_back(h ? h->raw() : nullptr);
        return view;
    }

    std::string family_;
    num::BootstrapAnalysis ba_;
};

class MersenneTwisterHandle {
   public:
    explicit MersenneTwisterHandle(std::optional<int> seed = std::nullopt)
        : rng_(seed.has_value()
                   ? samp::MersenneTwister(static_cast<std::uint32_t>(*seed))
                   : samp::MersenneTwister()) {}

    double next_double() { return rng_.next_double(); }
    int next_int() { return rng_.next(); }
    std::uint32_t gen_rand_int32() { return rng_.gen_rand_int32(); }
    std::vector<std::uint32_t> gen_rand_int32s(int n) {
        if (n < 0) throw py::value_error("n must be non-negative");
        std::vector<std::uint32_t> out;
        out.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) out.push_back(rng_.gen_rand_int32());
        return out;
    }
    std::vector<double> next_doubles(int n) {
        if (n < 0) throw py::value_error("n must be non-negative");
        std::vector<double> out;
        out.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) out.push_back(rng_.next_double());
        return out;
    }
    std::vector<int> next_ints(int n) {
        if (n < 0) throw py::value_error("n must be non-negative");
        std::vector<int> out;
        out.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) out.push_back(rng_.next());
        return out;
    }

   private:
    samp::MersenneTwister rng_;
};

class MultivariateNormalHandle {
   public:
    MultivariateNormalHandle(std::vector<double> mean,
                             std::vector<std::vector<double>> covariance)
        : mvn_(std::move(mean), std::move(covariance)) {}

    explicit MultivariateNormalHandle(dist::MultivariateNormal mvn) : mvn_(std::move(mvn)) {}

    int dimension() const { return mvn_.dimension(); }
    const std::vector<double>& mean() const { return mvn_.mean(); }
    std::vector<std::vector<double>> covariance() const { return mvn_.covariance(); }
    double pdf(const std::vector<double>& x) const { return mvn_.pdf(x); }
    double log_pdf(const std::vector<double>& x) const { return mvn_.log_pdf(x); }
    double cdf(const std::vector<double>& x) const { return mvn_.cdf(x); }
    std::vector<std::vector<double>> generate_random_values(int n, int seed = -1) const {
        return mvn_.generate_random_values(n, seed);
    }
    std::vector<std::vector<double>> latin_hypercube_random_values(int n, int seed = -1) const {
        return mvn_.latin_hypercube_random_values(n, seed);
    }
    MultivariateNormalHandle marginal(const std::vector<int>& indices) const {
        return MultivariateNormalHandle(mvn_.marginal(indices));
    }
    MultivariateNormalHandle conditional(const std::vector<int>& obs_indices,
                                         const std::vector<double>& obs_values) const {
        return MultivariateNormalHandle(mvn_.conditional(obs_indices, obs_values));
    }

   private:
    dist::MultivariateNormal mvn_;
};

class MultivariateStudentTHandle {
   public:
    MultivariateStudentTHandle(double df, std::vector<double> mean,
                               std::vector<std::vector<double>> scale)
        : mvt_(df, std::move(mean), std::move(scale)) {}

    int dimension() const { return mvt_.dimension(); }
    double degrees_of_freedom() const { return mvt_.degrees_of_freedom(); }
    const std::vector<double>& location() const { return mvt_.location(); }
    std::vector<std::vector<double>> scale_matrix() const { return mvt_.scale_matrix(); }
    double pdf(const std::vector<double>& x) const { return mvt_.pdf(x); }
    double log_pdf(const std::vector<double>& x) const { return mvt_.log_pdf(x); }
    double cdf(const std::vector<double>& x) const { return mvt_.cdf(x); }
    std::vector<std::vector<double>> generate_random_values(int n, int seed = -1) const {
        return mvt_.generate_random_values(n, seed);
    }
    std::vector<std::vector<double>> latin_hypercube_random_values(int n, int seed = -1) const {
        return mvt_.latin_hypercube_random_values(n, seed);
    }

   private:
    dist::MultivariateStudentT mvt_;
};

}  // namespace

void register_handles(py::module_& m) {
    m.def(
        "poisson_gpd_to_gev",
        [](double rate, double location, double scale, double shape) {
            auto g = dist::GeneralizedExtremeValue::from_poisson_generalized_pareto(
                rate, location, scale, shape);
            return g.get_parameters();
        },
        py::arg("rate"), py::arg("location"), py::arg("scale"), py::arg("shape"));

    m.def(
        "poisson_gev_to_gpd",
        [](double rate, double location, double scale, double shape) {
            auto g = dist::GeneralizedPareto::from_poisson_generalized_extreme_value(
                rate, location, scale, shape);
            return g.get_parameters();
        },
        py::arg("rate"), py::arg("location"), py::arg("scale"), py::arg("shape"));

    m.def("gamma_max", []() { return num::math::special::kGammaMax; });

    py::class_<MersenneTwisterHandle>(m, "MersenneTwisterHandle")
        .def(py::init<std::optional<int>>(), py::arg("seed") = std::nullopt)
        .def("next_double", &MersenneTwisterHandle::next_double)
        .def("next_int", &MersenneTwisterHandle::next_int)
        .def("gen_rand_int32", &MersenneTwisterHandle::gen_rand_int32)
        .def("gen_rand_int32s", &MersenneTwisterHandle::gen_rand_int32s, py::arg("n"))
        .def("next_doubles", &MersenneTwisterHandle::next_doubles, py::arg("n"))
        .def("next_ints", &MersenneTwisterHandle::next_ints, py::arg("n"));

    py::class_<DistributionHandle, std::shared_ptr<DistributionHandle>>(m, "DistributionHandle")
        .def_static("from_family", &DistributionHandle::from_family, py::arg("family"),
                    py::arg("params") = std::vector<double>{})
        .def_static("from_spec", &DistributionHandle::from_spec, py::arg("spec_json"))
        .def_static("empirical", &DistributionHandle::empirical, py::arg("x"), py::arg("p"),
                    py::arg("p_transform") = "NormalZ", py::arg("p_descending") = false)
        .def_property_readonly("family", &DistributionHandle::family)
        .def_property_readonly("parameters", &DistributionHandle::parameters)
        .def("set_parameters", &DistributionHandle::set_parameters, py::arg("params"))
        .def_property_readonly("parameters_valid", &DistributionHandle::parameters_valid)
        .def_property_readonly("parameter_names", &DistributionHandle::parameter_names)
        .def_property_readonly("parameter_names_short_form",
                               &DistributionHandle::parameter_names_short_form)
        .def_property_readonly("mean", &DistributionHandle::mean)
        .def_property_readonly("median", &DistributionHandle::median)
        .def_property_readonly("mode", &DistributionHandle::mode)
        .def_property_readonly("standard_deviation", &DistributionHandle::standard_deviation)
        .def_property_readonly("skewness", &DistributionHandle::skewness)
        .def_property_readonly("kurtosis", &DistributionHandle::kurtosis)
        .def_property_readonly("minimum", &DistributionHandle::minimum)
        .def_property_readonly("maximum", &DistributionHandle::maximum)
        .def("pdf", &DistributionHandle::pdf, py::arg("x"))
        .def("pdf_v", &DistributionHandle::pdf_v, py::arg("xs"))
        .def("log_pdf", &DistributionHandle::log_pdf, py::arg("x"))
        .def("log_pdf_v", &DistributionHandle::log_pdf_v, py::arg("xs"))
        .def("cdf", &DistributionHandle::cdf, py::arg("x"))
        .def("cdf_v", &DistributionHandle::cdf_v, py::arg("xs"))
        .def("ccdf", &DistributionHandle::ccdf, py::arg("x"))
        .def("ccdf_v", &DistributionHandle::ccdf_v, py::arg("xs"))
        .def("log_cdf", &DistributionHandle::log_cdf, py::arg("x"))
        .def("log_cdf_v", &DistributionHandle::log_cdf_v, py::arg("xs"))
        .def("log_ccdf", &DistributionHandle::log_ccdf, py::arg("x"))
        .def("log_ccdf_v", &DistributionHandle::log_ccdf_v, py::arg("xs"))
        .def("inverse_cdf", &DistributionHandle::inverse_cdf, py::arg("p"))
        .def("inverse_cdf_v", &DistributionHandle::inverse_cdf_v, py::arg("ps"))
        .def("inverse_ccdf", &DistributionHandle::inverse_ccdf, py::arg("p"))
        .def("inverse_ccdf_v", &DistributionHandle::inverse_ccdf_v, py::arg("ps"))
        .def("generate_random_values", &DistributionHandle::generate_random_values, py::arg("n"),
             py::arg("seed") = -1)
        .def("log_likelihood", &DistributionHandle::log_likelihood, py::arg("sample"))
        .def("estimate", &DistributionHandle::estimate, py::arg("sample"),
             py::arg("method") = "mle")
        .def("estimate_fixed", &DistributionHandle::estimate_fixed, py::arg("sample"),
             py::arg("method"), py::arg("fixed_params"))
        .def("linear_moments_from_parameters",
             &DistributionHandle::linear_moments_from_parameters, py::arg("params"))
        .def("parameters_from_linear_moments",
             &DistributionHandle::parameters_from_linear_moments, py::arg("moments"))
        .def_property_readonly("has_standard_error", &DistributionHandle::has_standard_error)
        .def("parameter_covariance", &DistributionHandle::parameter_covariance,
             py::arg("sample_size"), py::arg("method") = "mle")
        .def("quantile_variance", &DistributionHandle::quantile_variance, py::arg("probability"),
             py::arg("sample_size"), py::arg("method") = "mle")
        .def("quantile_gradient", &DistributionHandle::quantile_gradient, py::arg("probability"))
        .def("parameter_set_quantiles", &DistributionHandle::parameter_set_quantiles,
             py::arg("parameter_sets"), py::arg("probabilities"))
        .def("clone", &DistributionHandle::clone);

    py::class_<UncertaintyAnalysisResultsHandle>(m, "UncertaintyAnalysisResultsHandle")
        .def(py::init<>())
        .def("process_mode_curve", &UncertaintyAnalysisResultsHandle::process_mode_curve,
             py::arg("parent"), py::arg("probs"))
        .def("process_confidence_intervals",
             &UncertaintyAnalysisResultsHandle::process_confidence_intervals, py::arg("sampled"),
             py::arg("probs"), py::arg("alpha") = 0.1)
        .def("process_mean_curve", &UncertaintyAnalysisResultsHandle::process_mean_curve,
             py::arg("sampled"), py::arg("probs"), py::arg("min_prob") = 0.001,
             py::arg("max_prob") = 1.0 - 1e-9)
        .def("process_mean_curve_weighted",
             &UncertaintyAnalysisResultsHandle::process_mean_curve_weighted, py::arg("sampled"),
             py::arg("probs"), py::arg("weights"), py::arg("min_prob") = 0.001,
             py::arg("max_prob") = 1.0 - 1e-9)
        .def_property_readonly("mode_curve", &UncertaintyAnalysisResultsHandle::mode_curve)
        .def_property_readonly("mean_curve", &UncertaintyAnalysisResultsHandle::mean_curve)
        .def_property_readonly("confidence_intervals",
                               &UncertaintyAnalysisResultsHandle::confidence_intervals);

    py::class_<BootstrapAnalysisHandle>(m, "BootstrapAnalysisHandle")
        .def(py::init<const std::shared_ptr<DistributionHandle>&, const std::string&, int, int,
                      int>(),
             py::arg("parent"), py::arg("estimation_method"), py::arg("sample_size"),
             py::arg("replications") = 10000, py::arg("seed") = 12345)
        .def("distributions", &BootstrapAnalysisHandle::distributions)
        .def("distributions_from_parameters",
             &BootstrapAnalysisHandle::distributions_from_parameters, py::arg("param_sets"))
        .def("parameters", &BootstrapAnalysisHandle::parameters, py::arg("dists") = std::nullopt)
        .def("quantiles", &BootstrapAnalysisHandle::quantiles, py::arg("probs"),
             py::arg("dists") = std::nullopt)
        .def("estimate", &BootstrapAnalysisHandle::estimate, py::arg("probs"),
             py::arg("alpha") = 0.1, py::arg("record_parameter_sets") = true,
             py::arg("dists") = std::nullopt)
        .def_property_readonly("failed_replications",
                               &BootstrapAnalysisHandle::failed_replications)
        .def_property_readonly("sample_size", &BootstrapAnalysisHandle::sample_size)
        .def_property_readonly("replications", &BootstrapAnalysisHandle::replications)
        .def_property_readonly("prng_seed", &BootstrapAnalysisHandle::prng_seed);

    py::class_<MultivariateNormalHandle>(m, "MultivariateNormalHandle")
        .def(py::init<std::vector<double>, std::vector<std::vector<double>>>(), py::arg("mean"),
             py::arg("covariance"))
        .def_property_readonly("dimension", &MultivariateNormalHandle::dimension)
        .def_property_readonly("mean", &MultivariateNormalHandle::mean)
        .def_property_readonly("covariance", &MultivariateNormalHandle::covariance)
        .def("pdf", &MultivariateNormalHandle::pdf, py::arg("x"))
        .def("log_pdf", &MultivariateNormalHandle::log_pdf, py::arg("x"))
        .def("cdf", &MultivariateNormalHandle::cdf, py::arg("x"))
        .def("generate_random_values", &MultivariateNormalHandle::generate_random_values,
             py::arg("n"), py::arg("seed") = -1)
        .def("latin_hypercube_random_values",
             &MultivariateNormalHandle::latin_hypercube_random_values, py::arg("n"),
             py::arg("seed") = -1)
        .def("marginal", &MultivariateNormalHandle::marginal, py::arg("indices"))
        .def("conditional", &MultivariateNormalHandle::conditional, py::arg("obs_indices"),
             py::arg("obs_values"));

    py::class_<MultivariateStudentTHandle>(m, "MultivariateStudentTHandle")
        .def(py::init<double, std::vector<double>, std::vector<std::vector<double>>>(),
             py::arg("df"), py::arg("mean"), py::arg("scale"))
        .def_property_readonly("dimension", &MultivariateStudentTHandle::dimension)
        .def_property_readonly("degrees_of_freedom",
                               &MultivariateStudentTHandle::degrees_of_freedom)
        .def_property_readonly("location", &MultivariateStudentTHandle::location)
        .def_property_readonly("scale_matrix", &MultivariateStudentTHandle::scale_matrix)
        .def("pdf", &MultivariateStudentTHandle::pdf, py::arg("x"))
        .def("log_pdf", &MultivariateStudentTHandle::log_pdf, py::arg("x"))
        .def("cdf", &MultivariateStudentTHandle::cdf, py::arg("x"))
        .def("generate_random_values", &MultivariateStudentTHandle::generate_random_values,
             py::arg("n"), py::arg("seed") = -1)
        .def("latin_hypercube_random_values",
             &MultivariateStudentTHandle::latin_hypercube_random_values, py::arg("n"),
             py::arg("seed") = -1);
}
