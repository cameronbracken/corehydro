// ported from: RMC-BestFit/src/RMC.BestFit/Models/SpatialExtremes/SpatialGEV.cs @ 0d478ef
//
// Spatial Generalized Extreme Value (GEV) model following Renard's Bayesian Hierarchical Model
// framework. Four levels assembled from the earlier Phase-7a leaves:
//   Level 1 (Data):    Y_ij | theta_j ~ GEV(xi_j, alpha_j, kappa_j) via the ported
//                      GeneralizedExtremeValue leaf, with optional Gaussian-copula spatial
//                      dependence marginalized over each row's observed-site subset.
//   Level 2 (Process): per-parameter spatial trends (GeneralLinearFunction, log-link default for
//                      location + scale) and latent GP spatial errors (SpatialRegressionErrors).
//   Level 3 (Priors):  Uniform hyperparameter priors seeded from at-site data moments (using
//                      log-space spread for latent error bounds under log links).
//
// Canonical hierarchical decomposition (BestFit v2.0.1):
//   - data_log_likelihood holds ONLY the observation log likelihood (weighted observed-site GEV
//     log densities plus observed-site copula log density for rows with >= 2 observed sites).
//   - prior_log_likelihood overrides ModelBase::prior_log_likelihood to sum the independent
//     parameter priors (Level 3) and the Gaussian-process densities of enabled latent spatial
//     errors (Level 2).
//   - Canonical identities hold:
//       log_likelihood == data_log_likelihood + prior_log_likelihood
//       data_log_likelihood == sum(pointwise_data_log_likelihood)
//       prior_log_likelihood == sum(pointwise_prior_log_likelihood)  (when all terms are finite)
//
// SIMPLIFICATIONS vs. the C# (documented; not behavior changes):
//   - Thread-local clones: the C# clones trend/copula/error models per LL evaluation because it
//     runs parallel MCMC chains. The C++ core is single-threaded by design, so the "thread-safe"
//     / parallel remarks port as plain per-call clones keeping const evaluations side-effect free.
//   - pointwise_prior_log_likelihood: the C# mutates `this` (SetParameterValues -> evaluate ->
//     restore). This port computes the same quantity WITHOUT mutating `this`, using flat
//     parameters_ priors and cloned error models.
//   - generate_random_values: stays const per the ISimulatable contract; mirrors the C#
//     SetParameterValues(Parameters) step on local clones so dependent copula simulation always
//     has a populated correlation matrix matching the current flat Parameters list without
//     mutating `this`.
//
// Marshaling order (oracle-visible, C# SetParameterValues): the flat parameter vector is consumed
// as:
//   copula -> location -> scale -> shape -> location-errors -> scale-errors -> shape-errors,
// each block present only when its gate (Use* && non-null child) is on. parameters_ is assembled
// in this order in set_default_parameters() / rebuild_parameter_list(), and set_parameter_values()
// distributes the incoming vector to the child models in the same order.
//
// Aliasing note: in C# the flat Parameters list holds *references* to the child models'
// ModelParameter objects. std::vector<ModelParameter> holds values, so this port stores VALUE
// COPIES in parameters_ and keeps them in sync across set_parameter_values(), clone(),
// create_resampled_model(), and create_reduced_model().
//
// Deliberately NOT ported (project-wide conventions): the XElement ctor / ToXElement()
// (XML serialization) and INotifyPropertyChanged / PropertyChanged plumbing. The C#
// ArgumentNullException null-guards on data/coordinates/trends/rowIndices are vacuous here
// (by-value / const-ref parameters cannot be null); all dimension/range guards are ported.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/models/spatial_extremes/copula_models/gaussian_copula.hpp"
#include "corehydro/models/spatial_extremes/copula_models/spatial_regression_errors.hpp"
#include "corehydro/models/spatial_extremes/spatial_correlation/correlation_function_type.hpp"
#include "corehydro/models/spatial_extremes/spatial_distance_metric.hpp"
#include "corehydro/models/spatial_extremes/spatial_distances.hpp"
#include "corehydro/models/support/data_component.hpp"
#include "corehydro/models/support/model_base.hpp"
#include "corehydro/models/support/prior_component.hpp"
#include "corehydro/models/support/simulatable.hpp"
#include "corehydro/models/support/validation_result.hpp"
#include "corehydro/models/trend_functions/general_linear_function.hpp"
#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::models::spatial_extremes {

class SpatialGEV : public ModelBase, public ISimulatable<std::vector<double>> {
   public:
    using Grid = std::vector<std::vector<double>>;

    // Constructs a new spatial GEV model. `at_site_data` is [observations][sites] (row-major),
    // `coordinates` is [sites][2] as (X,Y) or (Lat,Lon). The C# null guards on data / coordinates
    // / trend models are vacuous (by-value parameters); the sites-vs-coordinates dimension guard
    // is ported (C# ArgumentException -> std::invalid_argument).
    SpatialGEV(Grid at_site_data, Grid coordinates,
               trend_functions::GeneralLinearFunction location,
               trend_functions::GeneralLinearFunction scale,
               trend_functions::GeneralLinearFunction shape)
        : at_site_data_(std::move(at_site_data)),
          coordinates_(std::move(coordinates)),
          location_(std::move(location)),
          scale_(std::move(scale)),
          shape_(std::move(shape)) {
        int data_sites = at_site_data_.empty() ? 0 : static_cast<int>(at_site_data_[0].size());
        if (data_sites != static_cast<int>(coordinates_.size())) {
            throw std::invalid_argument(
                "Number of sites in data must match number of coordinates.");
        }

        // Options default (C# ctor 90-95).
        use_copula_dependence_ = false;
        use_location_errors_ = false;
        use_scale_errors_ = false;
        use_shape_errors_ = false;
        use_log_link_for_location_ = true;  // Default to log-link for location.
        use_log_link_for_scale_ = true;     // Default to log-link for scale.

        // Initialize weights to 1.0 (equal weighting).
        site_weights_.assign(static_cast<std::size_t>(sites()), 1.0);

        set_default_parameters();
    }

    // Move-only: the copula / error children are held via unique_ptr (move-only S2/S3 types).
    // Deep copies go through clone().
    SpatialGEV(SpatialGEV&&) = default;
    SpatialGEV& operator=(SpatialGEV&&) = default;
    SpatialGEV(const SpatialGEV&) = delete;
    SpatialGEV& operator=(const SpatialGEV&) = delete;
    ~SpatialGEV() override = default;

    // --- Members (C# properties). ---
    const Grid& at_site_data() const { return at_site_data_; }
    const Grid& coordinates() const { return coordinates_; }

    // Number of sites (columns in the data matrix).
    int sites() const {
        return at_site_data_.empty() ? 0 : static_cast<int>(at_site_data_[0].size());
    }
    // Number of observations (rows in the data matrix).
    int observations() const { return static_cast<int>(at_site_data_.size()); }

    trend_functions::GeneralLinearFunction& location() { return location_; }
    const trend_functions::GeneralLinearFunction& location() const { return location_; }
    trend_functions::GeneralLinearFunction& scale() { return scale_; }
    const trend_functions::GeneralLinearFunction& scale() const { return scale_; }
    trend_functions::GeneralLinearFunction& shape() { return shape_; }
    const trend_functions::GeneralLinearFunction& shape() const { return shape_; }

    // Nullable copula / error children (nullptr == C# null).
    GaussianCopula* spatial_dependence() { return spatial_dependence_.get(); }
    const GaussianCopula* spatial_dependence() const { return spatial_dependence_.get(); }
    void set_spatial_dependence(GaussianCopula copula) {
        spatial_dependence_ = std::make_unique<GaussianCopula>(std::move(copula));
    }

    SpatialRegressionErrors* location_errors() { return location_errors_.get(); }
    const SpatialRegressionErrors* location_errors() const { return location_errors_.get(); }
    void set_location_errors(SpatialRegressionErrors errors) {
        location_errors_ = std::make_unique<SpatialRegressionErrors>(std::move(errors));
    }
    SpatialRegressionErrors* scale_errors() { return scale_errors_.get(); }
    const SpatialRegressionErrors* scale_errors() const { return scale_errors_.get(); }
    void set_scale_errors(SpatialRegressionErrors errors) {
        scale_errors_ = std::make_unique<SpatialRegressionErrors>(std::move(errors));
    }
    SpatialRegressionErrors* shape_errors() { return shape_errors_.get(); }
    const SpatialRegressionErrors* shape_errors() const { return shape_errors_.get(); }
    void set_shape_errors(SpatialRegressionErrors errors) {
        shape_errors_ = std::make_unique<SpatialRegressionErrors>(std::move(errors));
    }

    // Option flags.
    bool use_copula_dependence() const { return use_copula_dependence_; }
    void set_use_copula_dependence(bool v) { use_copula_dependence_ = v; }
    bool use_location_errors() const { return use_location_errors_; }
    void set_use_location_errors(bool v) { use_location_errors_ = v; }
    bool use_scale_errors() const { return use_scale_errors_; }
    void set_use_scale_errors(bool v) { use_scale_errors_ = v; }
    bool use_shape_errors() const { return use_shape_errors_; }
    void set_use_shape_errors(bool v) { use_shape_errors_ = v; }
    bool use_log_link_for_location() const { return use_log_link_for_location_; }
    void set_use_log_link_for_location(bool v) { use_log_link_for_location_ = v; }
    bool use_log_link_for_scale() const { return use_log_link_for_scale_; }
    void set_use_log_link_for_scale(bool v) { use_log_link_for_scale_ = v; }

    // Distance metric of the spatial network (C# DistanceMetric): Cartesian (default) or
    // Geodesic. Validates coordinates before changing the metric; throws std::invalid_argument
    // without modifying state if coordinates are invalid for the requested metric.
    SpatialDistanceMetric distance_metric() const { return distance_metric_; }
    void set_distance_metric(SpatialDistanceMetric value) {
        if (distance_metric_ == value) return;
        SpatialDistances::validate_coordinates(coordinates_, value, "value");
        distance_metric_ = value;
    }

    // Site-specific weights for weighted likelihood (mutable + const; tests write in place).
    std::vector<double>& site_weights() { return site_weights_; }
    const std::vector<double>& site_weights() const { return site_weights_; }
    void set_site_weights(std::vector<double> w) { site_weights_ = std::move(w); }

    // --- SetDefaultParameters (C# 318-504). Computes method-of-moments hyperparameter seeds
    // from at-site data (mean -> location, std -> scale, 0 -> shape) and assembles the flat
    // parameter list in marshaling order. ---
    void set_default_parameters() override {
        // Method-of-moments style estimates from at-site data (per-site mean / std, count
        // weighted). Cheaper than per-site MLE, adequate to seed the sampler (C# remark).
        double nt = 0;
        double sum_loc = 0, sum_scl = 0, sum_shp = 0;
        std::vector<double> loc_list, scl_list, shp_list;

        for (int j = 0; j < sites(); ++j) {
            std::vector<double> site_data;
            for (int i = 0; i < observations(); ++i) {
                double v = at_site_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                if (!std::isnan(v)) site_data.push_back(v);
            }
            if (!site_data.empty()) {
                nt += static_cast<double>(site_data.size());
                double mean = 0.0;
                for (double v : site_data) mean += v;
                mean /= static_cast<double>(site_data.size());
                double sum_sq = 0.0;
                for (double v : site_data) sum_sq += (v - mean) * (v - mean);
                double std_dev =
                    site_data.size() > 1
                        ? std::sqrt(sum_sq / static_cast<double>(site_data.size() - 1))
                        : std::max(std::fabs(mean), 1e-3);
                double shape_est = 0.0;  // Weak default near 0; MCMC explores [-0.5, 0.5].

                sum_loc += mean * static_cast<double>(site_data.size());
                sum_scl += std_dev * static_cast<double>(site_data.size());
                sum_shp += shape_est * static_cast<double>(site_data.size());

                loc_list.push_back(mean);
                scl_list.push_back(std_dev);
                shp_list.push_back(shape_est);
            }
        }

        double avg_loc = nt > 0 ? sum_loc / nt : 0.0;
        double avg_scl = nt > 0 ? std::max(sum_scl / nt, 1e-3) : 1.0;
        double avg_shp = nt > 0 ? sum_shp / nt : 0.0;

        std::vector<ModelParameter>& location_params = location_.parameters();
        std::vector<ModelParameter>& scale_params = scale_.parameters();
        std::vector<ModelParameter>& shape_params = shape_.parameters();

        // Location intercept.
        if (use_log_link_for_location_) {
            location_params[0].set_value(std::log(std::max(avg_loc, 0.01)));
            location_params[0].set_lower_bound(std::log(0.01));
            location_params[0].set_upper_bound(std::ceil(std::log(std::fabs(avg_loc)) + 3.0));
        } else {
            location_params[0].set_value(avg_loc);
            double range = std::pow(10, std::ceil(std::log10(std::fabs(avg_loc)) + 1));
            location_params[0].set_lower_bound(-range);
            location_params[0].set_upper_bound(range);
        }
        location_params[0].set_prior_distribution(
            std::make_unique<numerics::distributions::Uniform>(
                location_params[0].lower_bound(), location_params[0].upper_bound()));

        // Scale intercept.
        if (use_log_link_for_scale_) {
            scale_params[0].set_value(std::log(std::max(avg_scl, 0.01)));
            scale_params[0].set_lower_bound(std::log(0.01));
            scale_params[0].set_upper_bound(std::ceil(std::log(std::fabs(avg_scl)) + 3.0));
        } else {
            scale_params[0].set_value(avg_scl);
            scale_params[0].set_lower_bound(numerics::kDoubleMachineEpsilon);
            scale_params[0].set_upper_bound(
                std::pow(10, std::ceil(std::log10(std::fabs(avg_scl)) + 1)));
        }
        scale_params[0].set_prior_distribution(std::make_unique<numerics::distributions::Uniform>(
            scale_params[0].lower_bound(), scale_params[0].upper_bound()));

        // Shape intercept.
        shape_params[0].set_value(avg_shp);
        shape_params[0].set_lower_bound(-0.5);
        shape_params[0].set_upper_bound(0.5);
        shape_params[0].set_prior_distribution(
            std::make_unique<numerics::distributions::Uniform>(-0.5, 0.5));

        // Assemble the flat parameter list in marshaling order (value copies; see header note).
        parameters_.clear();

        if (use_copula_dependence_ && spatial_dependence_ != nullptr)
            append_params(spatial_dependence_->parameters());

        append_params(location_params);
        append_params(scale_params);
        append_params(shape_params);

        // Add spatial error parameters if enabled. The latent-error bound is three times the
        // spread of the site statistics in the space in which the error acts: log space under a
        // log link, raw units under an identity link.
        if (use_location_errors_ && location_errors_ != nullptr) {
            double loc_spread = use_log_link_for_location_
                                    ? log_space_spread(loc_list)
                                    : numerics::data::maximum(loc_list) - avg_loc;
            double max_loc_error = std::ceil(loc_spread * 3.0);
            location_errors_->set_default_parameters(std::max(max_loc_error, 1.0));
            append_params(location_errors_->parameters());
        }
        if (use_scale_errors_ && scale_errors_ != nullptr) {
            double scl_spread = use_log_link_for_scale_
                                    ? log_space_spread(scl_list)
                                    : numerics::data::maximum(scl_list) - avg_scl;
            double max_scl_error = std::ceil(scl_spread * 3.0);
            scale_errors_->set_default_parameters(std::max(max_scl_error, 1.0));
            append_params(scale_errors_->parameters());
        }
        if (use_shape_errors_ && shape_errors_ != nullptr) {
            double max_shp_error = std::ceil((numerics::data::maximum(shp_list) - avg_shp) * 3.0);
            shape_errors_->set_default_parameters(std::max(max_shp_error, 0.5));
            append_params(shape_errors_->parameters());
        }
    }

    // --- SetParameterValues (C# 507-569). Distributes the incoming vector to the child models
    // in marshaling order AND syncs the flat parameters_ values (see header aliasing note). ---
    void set_parameter_values(const std::vector<double>& parameters) override {
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters())) {
            throw std::invalid_argument(
                "Expected " + std::to_string(number_of_parameters()) + " parameters but got " +
                std::to_string(parameters.size()) + ".");
        }

        int index = 0;

        if (use_copula_dependence_ && spatial_dependence_ != nullptr) {
            std::vector<double> cop_params;
            for (int i = 0; i < spatial_dependence_->number_of_parameters(); ++i)
                cop_params.push_back(parameters[static_cast<std::size_t>(index++)]);
            spatial_dependence_->set_parameter_values(cop_params);
        }

        index = set_child_values(location_, parameters, index);
        index = set_child_values(scale_, parameters, index);
        index = set_child_values(shape_, parameters, index);

        if (use_location_errors_ && location_errors_ != nullptr)
            index = set_error_values(*location_errors_, parameters, index);
        if (use_scale_errors_ && scale_errors_ != nullptr)
            index = set_error_values(*scale_errors_, parameters, index);
        if (use_shape_errors_ && shape_errors_ != nullptr)
            index = set_error_values(*shape_errors_, parameters, index);

        // Sync the flat list values (priors/bounds already match from set_default_parameters).
        for (std::size_t i = 0; i < parameters_.size(); ++i) parameters_[i].set_value(parameters[i]);
    }

    // --- GetGEVParameters (C# 576-597): assemble (xi, alpha, kappa) for a site from the
    // current member state. ---
    std::vector<double> get_gev_parameters(int site_index) const {
        if (site_index < 0 || site_index >= sites())
            throw std::out_of_range("site index out of range");
        return gev_parameters_local(site_index, location_, scale_, shape_, location_errors_.get(),
                                    scale_errors_.get(), shape_errors_.get());
    }

    // --- DataLogLikelihood (C# DataLogLikelihood): observation log likelihood only. The
    // Gaussian-process densities of the latent location, scale, and shape errors belong to
    // prior_log_likelihood() so the canonical identities hold. ---
    double data_log_likelihood(std::vector<double>& parameters) const override {
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters()))
            return -std::numeric_limits<double>::infinity();
        return compute_log_likelihood_internal(parameters);
    }

    // --- PriorLogLikelihood (C# PriorLogLikelihood): independent parameter priors (Level 3)
    // plus the Gaussian-process log densities of enabled latent spatial-error vectors (Level 2).
    // Side-effect free: evaluates each enabled error model on a local clone. ---
    double prior_log_likelihood(std::vector<double>& parameters) const override {
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters()))
            return -std::numeric_limits<double>::infinity();

        double parameter_priors = ModelBase::prior_log_likelihood(parameters);
        if (!numerics::is_finite(parameter_priors))
            return -std::numeric_limits<double>::infinity();

        double process_log_density = compute_spatial_error_log_density(parameters);
        if (!numerics::is_finite(process_log_density))
            return -std::numeric_limits<double>::infinity();

        return parameter_priors + process_log_density;
    }

    // --- PointwiseDataLogLikelihood: one value per observation (row/year across observed sites),
    // including the observed-site copula density when >= 2 sites are observed. Sums to
    // data_log_likelihood(). ---
    std::vector<double> pointwise_data_log_likelihood(
        const std::vector<double>& parameters) const override {
        std::vector<double> result(static_cast<std::size_t>(observations()),
                                   -std::numeric_limits<double>::infinity());
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters())) return result;

        std::vector<double> weights = site_weights_snapshot();
        auto loc = location_;
        auto scl = scale_;
        auto shp = shape_;
        std::optional<GaussianCopula> cop;
        std::optional<SpatialRegressionErrors> le, se, she;
        distribute_locals(parameters, loc, scl, shp, cop, le, se, she);
        SpatialRegressionErrors* lep = le ? &*le : nullptr;
        SpatialRegressionErrors* sep = se ? &*se : nullptr;
        SpatialRegressionErrors* shp_ep = she ? &*she : nullptr;

        numerics::distributions::GeneralizedExtremeValue local_gev;

        // Cache GEV parameters per site.
        std::vector<std::vector<double>> gev_cache(static_cast<std::size_t>(sites()));
        for (int j = 0; j < sites(); ++j)
            gev_cache[static_cast<std::size_t>(j)] =
                gev_parameters_local(j, loc, scl, shp, lep, sep, shp_ep);

        const bool use_copula = use_copula_dependence_ && cop.has_value();
        std::vector<int> observed_sites;
        if (use_copula) observed_sites.reserve(static_cast<std::size_t>(sites()));

        for (int i = 0; i < observations(); ++i) {
            double obs_log_lh = 0.0;
            std::vector<double> z(static_cast<std::size_t>(sites()), 0.0);
            bool valid = true;
            if (use_copula) observed_sites.clear();

            for (int j = 0; j < sites(); ++j) {
                double x =
                    at_site_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                if (std::isnan(x)) continue;
                const std::vector<double>& gp = gev_cache[static_cast<std::size_t>(j)];
                if (!is_valid_site_parameter_set(gp)) {
                    valid = false;
                    break;
                }
                local_gev.set_parameters(gp);
                double marg = local_gev.log_pdf(x);
                if (!numerics::is_finite(marg)) {
                    valid = false;
                    break;
                }
                obs_log_lh += weights[static_cast<std::size_t>(j)] * marg;
                if (use_copula) {
                    double u = local_gev.cdf(x);
                    z[static_cast<std::size_t>(j)] =
                        numerics::distributions::Normal::standard_z(u);
                    observed_sites.push_back(j);
                }
            }

            if (!valid) {
                result[static_cast<std::size_t>(i)] = -std::numeric_limits<double>::infinity();
                continue;
            }
            if (use_copula && observed_sites.size() >= 2) {
                double cop_log_lh = cop->log_pdf(z, observed_sites);
                if (!numerics::is_finite(cop_log_lh)) {
                    result[static_cast<std::size_t>(i)] =
                        -std::numeric_limits<double>::infinity();
                    continue;
                }
                obs_log_lh += cop_log_lh;
            }
            result[static_cast<std::size_t>(i)] = obs_log_lh;
        }
        return result;
    }

    // --- PointwiseDataLogLikelihoodComponents (C# 1093-1120). ---
    std::vector<DataComponent> pointwise_data_log_likelihood_components(
        const std::vector<double>& parameters) const override {
        std::vector<double> log_liks = pointwise_data_log_likelihood(parameters);
        std::vector<DataComponent> result;
        result.reserve(log_liks.size());
        for (std::size_t i = 0; i < log_liks.size(); ++i) {
            double value = 0.0;
            for (int j = 0; j < sites(); ++j) {
                double x = at_site_data_[i][static_cast<std::size_t>(j)];
                if (!std::isnan(x)) {
                    value = x;
                    break;
                }
            }
            result.emplace_back(static_cast<int>(i), log_liks[i], value,
                                DataComponentType::Exact, sites(),
                                "Obs " + std::to_string(i + 1));
        }
        return result;
    }

    // --- PointwisePriorLogLikelihood: emits per-parameter priors AND one SpatialError component
    // per enabled latent error process (when finite). Sums to prior_log_likelihood() whenever
    // every process density is finite. Computed WITHOUT mutating `this`. ---
    std::vector<PriorComponent> pointwise_prior_log_likelihood(
        const std::vector<double>& parameters) const override {
        std::vector<PriorComponent> result;
        if (parameters.size() != static_cast<std::size_t>(number_of_parameters())) return result;

        // Parameter priors from the flat list (priors value-copied at set_default_parameters).
        for (std::size_t i = 0; i < parameters_.size(); ++i) {
            double ll = parameters_[i].prior_distribution().log_pdf(parameters[i]);
            const std::string& param_name = parameters_[i].owner_name().empty()
                                                ? parameters_[i].name()
                                                : parameters_[i].owner_name();
            result.emplace_back("Parameter Prior: " + param_name, ll,
                                PriorComponentType::ParameterPrior);
        }

        // Spatial error priors (Gaussian process priors), from cloned error models set to the
        // supplied parameter slots.
        auto loc = location_;
        auto scl = scale_;
        auto shp = shape_;
        std::optional<GaussianCopula> cop;
        std::optional<SpatialRegressionErrors> le, se, she;
        distribute_locals(parameters, loc, scl, shp, cop, le, se, she);

        if (le) {
            double v = le->log_pdf();
            if (numerics::is_finite(v))
                result.emplace_back("Spatial Error: Location", v,
                                    PriorComponentType::SpatialError);
        }
        if (se) {
            double v = se->log_pdf();
            if (numerics::is_finite(v))
                result.emplace_back("Spatial Error: Scale", v, PriorComponentType::SpatialError);
        }
        if (she) {
            double v = she->log_pdf();
            if (numerics::is_finite(v))
                result.emplace_back("Spatial Error: Shape", v, PriorComponentType::SpatialError);
        }
        return result;
    }

    // --- PDF / CDF / InverseCDF at a site (C# 1217-1246). ---
    double pdf(double x, int site_index) const {
        numerics::distributions::GeneralizedExtremeValue gev;
        gev.set_parameters(get_gev_parameters(site_index));
        return gev.pdf(x);
    }
    double cdf(double x, int site_index) const {
        numerics::distributions::GeneralizedExtremeValue gev;
        gev.set_parameters(get_gev_parameters(site_index));
        return gev.cdf(x);
    }
    double inverse_cdf(double probability, int site_index) const {
        numerics::distributions::GeneralizedExtremeValue gev;
        gev.set_parameters(get_gev_parameters(site_index));
        return gev.inverse_cdf(probability);
    }

    // --- Validate (C# 1311-1371). ---
    ValidationResult validate() const override {
        ValidationResult result;
        if (sites() < 2) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: At least 2 sites are required for spatial modeling.");
        }
        if (use_copula_dependence_ && spatial_dependence_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Copula dependence enabled but SpatialDependence is null.");
        }
        if (use_location_errors_ && location_errors_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Location errors enabled but LocationErrors is null.");
        }
        if (use_scale_errors_ && scale_errors_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Scale errors enabled but ScaleErrors is null.");
        }
        if (use_shape_errors_ && shape_errors_ == nullptr) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Shape errors enabled but ShapeErrors is null.");
        }
        if (site_weights_.size() != static_cast<std::size_t>(sites())) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: Site weights must be specified for all sites.");
        }
        if (use_copula_dependence_ && spatial_dependence_ != nullptr &&
            spatial_dependence_->distance_metric() != distance_metric_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The copula uses the " +
                metric_name(spatial_dependence_->distance_metric()) +
                " distance metric but the model uses " + metric_name(distance_metric_) + ".");
        }
        if (use_location_errors_ && location_errors_ != nullptr &&
            location_errors_->distance_metric() != distance_metric_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The location errors use the " +
                metric_name(location_errors_->distance_metric()) +
                " distance metric but the model uses " + metric_name(distance_metric_) + ".");
        }
        if (use_scale_errors_ && scale_errors_ != nullptr &&
            scale_errors_->distance_metric() != distance_metric_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The scale errors use the " +
                metric_name(scale_errors_->distance_metric()) +
                " distance metric but the model uses " + metric_name(distance_metric_) + ".");
        }
        if (use_shape_errors_ && shape_errors_ != nullptr &&
            shape_errors_->distance_metric() != distance_metric_) {
            result.is_valid = false;
            result.validation_messages.push_back(
                "Error: The shape errors use the " +
                metric_name(shape_errors_->distance_metric()) +
                " distance metric but the model uses " + metric_name(distance_metric_) + ".");
        }
        return result;
    }

    // --- ComputeIntersiteCorrelation (C# 1454-1494): Pearson correlation from pairwise-complete
    // observations. ---
    Grid compute_intersite_correlation() const {
        int n = sites();
        Grid corr(static_cast<std::size_t>(n), std::vector<double>(static_cast<std::size_t>(n), 0.0));
        for (int i = 0; i < n; ++i) {
            corr[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
            for (int j = i + 1; j < n; ++j) {
                std::vector<double> pairs_i, pairs_j;
                for (int t = 0; t < observations(); ++t) {
                    double xi = at_site_data_[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)];
                    double xj = at_site_data_[static_cast<std::size_t>(t)][static_cast<std::size_t>(j)];
                    if (!std::isnan(xi) && !std::isnan(xj)) {
                        pairs_i.push_back(xi);
                        pairs_j.push_back(xj);
                    }
                }
                double c = 0.0;
                if (pairs_i.size() >= 2) c = numerics::data::pearson(pairs_i, pairs_j);
                corr[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = c;
                corr[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = c;
            }
        }
        return corr;
    }

    // --- ComputeEffectiveSampleSize (C# 1506-1531). Empty matrix == C# null (compute from data). ---
    double compute_effective_sample_size(const Grid& correlation_matrix = {}) const {
        const Grid corr = correlation_matrix.empty() ? compute_intersite_correlation()
                                                     : correlation_matrix;
        double avg_corr = average_abs_offdiagonal(corr);
        double nominal_n = static_cast<double>(observations()) * static_cast<double>(sites());
        return nominal_n / (1.0 + (sites() - 1) * avg_corr);
    }

    // --- ComputeVarianceInflationFactor (C# 1628-1650). ---
    double compute_variance_inflation_factor(const Grid& correlation_matrix = {}) const {
        const Grid corr = correlation_matrix.empty() ? compute_intersite_correlation()
                                                     : correlation_matrix;
        double avg_corr = average_abs_offdiagonal(corr);
        return 1.0 + (sites() - 1) * avg_corr;
    }

    // --- ComputeCorrelationHeuristicSiteWeights (C# ComputeCorrelationHeuristicSiteWeights):
    // heuristic relative down-weighting of sites correlated with the rest of the network. ---
    void compute_correlation_heuristic_site_weights(const Grid& correlation_matrix = {}) {
        const Grid corr = correlation_matrix.empty() ? compute_intersite_correlation()
                                                     : correlation_matrix;
        if (static_cast<int>(corr.size()) != sites() ||
            (!corr.empty() && static_cast<int>(corr[0].size()) != sites())) {
            throw std::invalid_argument("Correlation matrix must be Sites x Sites.");
        }

        std::vector<double> weights(static_cast<std::size_t>(sites()), 0.0);
        double sum_weights = 0.0;
        for (int j = 0; j < sites(); ++j) {
            double sum_corr = 0.0;
            int count = 0;
            for (int k = 0; k < sites(); ++k) {
                if (k != j) {
                    sum_corr += std::fabs(
                        corr[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]);
                    ++count;
                }
            }
            double avg_corr = count > 0 ? sum_corr / count : 0.0;
            weights[static_cast<std::size_t>(j)] = 1.0 / (1.0 + (sites() - 1) * avg_corr);
            sum_weights += weights[static_cast<std::size_t>(j)];
        }
        for (int j = 0; j < sites(); ++j)
            weights[static_cast<std::size_t>(j)] =
                weights[static_cast<std::size_t>(j)] * sites() / sum_weights;
        site_weights_ = weights;
    }

    // --- ComputeEffectiveSampleSizeWeights: kept forwarding alias for
    // compute_correlation_heuristic_site_weights (mirrors C# [Obsolete] alias). ---
    void compute_effective_sample_size_weights(const Grid& correlation_matrix = {}) {
        compute_correlation_heuristic_site_weights(correlation_matrix);
    }

    // --- ConfigureForProperCoverage: the recommended Bayesian configuration. Components adopt
    // the model's distance_metric(). ---
    void configure_for_proper_coverage(
        CorrelationFunctionType correlation_type = CorrelationFunctionType::Exponential,
        bool include_scale_errors = false, bool include_shape_errors = false,
        bool use_weighted_likelihood = false) {
        use_copula_dependence_ = true;
        set_spatial_dependence(GaussianCopula(coordinates_, correlation_type, distance_metric_));

        use_location_errors_ = true;
        set_location_errors(
            SpatialRegressionErrors(coordinates_, correlation_type, 10, distance_metric_));

        if (include_scale_errors) {
            use_scale_errors_ = true;
            set_scale_errors(
                SpatialRegressionErrors(coordinates_, correlation_type, 10, distance_metric_));
        }
        if (include_shape_errors) {
            use_shape_errors_ = true;
            set_shape_errors(
                SpatialRegressionErrors(coordinates_, correlation_type, 10, distance_metric_));
        }

        if (use_weighted_likelihood) {
            compute_correlation_heuristic_site_weights();
        } else {
            for (int i = 0; i < sites(); ++i) site_weights_[static_cast<std::size_t>(i)] = 1.0;
        }

        set_default_parameters();
    }

    // --- PredictAtUngauged (C# 1674-1716): trend + kriged spatial errors at a new coordinate.
    // Returns (GEVParams [xi, alpha, kappa], ErrorVariances [var_xi, var_alpha, var_kappa]). ---
    std::pair<std::vector<double>, std::vector<double>> predict_at_ungauged(
        const std::vector<double>& coordinates,
        const std::vector<double>& covariates = {}) const {
        if (coordinates.size() != 2)
            throw std::invalid_argument("Coordinates must be a 2-element array [X, Y].");

        double loc_trend = location_.predict_with_covariates(covariates);
        double scl_trend = scale_.predict_with_covariates(covariates);
        double shp_trend = shape_.predict_with_covariates(covariates);

        double loc_err = 0, scl_err = 0, shp_err = 0;
        double loc_err_var = 0, scl_err_var = 0, shp_err_var = 0;

        if (use_location_errors_ && location_errors_ != nullptr) {
            auto [mean, variance] = location_errors_->get_kriging_prediction(coordinates);
            loc_err = mean;
            loc_err_var = variance;
        }
        if (use_scale_errors_ && scale_errors_ != nullptr) {
            auto [mean, variance] = scale_errors_->get_kriging_prediction(coordinates);
            scl_err = mean;
            scl_err_var = variance;
        }
        if (use_shape_errors_ && shape_errors_ != nullptr) {
            auto [mean, variance] = shape_errors_->get_kriging_prediction(coordinates);
            shp_err = mean;
            shp_err_var = variance;
        }

        double xi = use_log_link_for_location_ ? std::exp(loc_trend + loc_err)
                                               : loc_trend + loc_err;
        double alpha = use_log_link_for_scale_
                           ? std::exp(scl_trend + scl_err)
                           : std::max(scl_trend + scl_err, numerics::kDoubleMachineEpsilon);
        double kappa = shp_trend + shp_err;

        return {{xi, alpha, kappa}, {loc_err_var, scl_err_var, shp_err_var}};
    }

    // --- GetGEVAtUngauged (C# 1724-1728). ---
    numerics::distributions::GeneralizedExtremeValue get_gev_at_ungauged(
        const std::vector<double>& coordinates,
        const std::vector<double>& covariates = {}) const {
        auto [gev_params, err_var] = predict_at_ungauged(coordinates, covariates);
        return numerics::distributions::GeneralizedExtremeValue(gev_params[0], gev_params[1],
                                                                gev_params[2]);
    }

    // --- GenerateRandomValues (C# GenerateRandomValues): seeded per-site GEV sampling. The
    // returned array groups samples by site (site-0 samples, then site-1, ...); length =
    // sample_size * sites(). When copula dependence is enabled, draws correlated standard-normal
    // vectors via the Cholesky factor of the fitted copula correlation matrix so sample i of
    // every site belongs to the same simulated event; otherwise simulates sites independently.
    // Const per the ISimulatable contract (distributes current parameters_ into local clones). ---
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        if (sample_size <= 0)
            throw std::out_of_range("Sample size must be positive.");
        if (parameters_.empty())
            throw std::runtime_error("Parameters must be set before generating random values.");
        if (sites() <= 0) throw std::runtime_error("At least one site must be defined.");

        numerics::sampling::MersenneTwister rng =
            seed > 0 ? numerics::sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                     : numerics::sampling::MersenneTwister();

        std::vector<double> param_values;
        param_values.reserve(parameters_.size());
        for (const ModelParameter& p : parameters_) param_values.push_back(p.value());
        if (param_values.size() != canonical_parameter_count()) {
            throw std::runtime_error(
                "Model parameters are out of sync with enabled components; call "
                "set_default_parameters().");
        }

        auto loc = location_;
        auto scl = scale_;
        auto shp = shape_;
        std::optional<GaussianCopula> cop;
        std::optional<SpatialRegressionErrors> le, se, she;
        distribute_locals(param_values, loc, scl, shp, cop, le, se, she);
        const SpatialRegressionErrors* lep = le ? &*le : nullptr;
        const SpatialRegressionErrors* sep = se ? &*se : nullptr;
        const SpatialRegressionErrors* shp_ep = she ? &*she : nullptr;

        if (use_copula_dependence_ && cop.has_value()) {
            return generate_dependent_random_values(sample_size, rng, *cop, loc, scl, shp, lep,
                                                    sep, shp_ep);
        }

        std::vector<double> result(static_cast<std::size_t>(sample_size) *
                                   static_cast<std::size_t>(sites()));
        std::size_t result_index = 0;
        for (int s = 0; s < sites(); ++s) {
            std::vector<double> gp = gev_parameters_local(s, loc, scl, shp, lep, sep, shp_ep);
            numerics::distributions::GeneralizedExtremeValue gev(gp[0], gp[1], gp[2]);
            for (int i = 0; i < sample_size; ++i)
                result[result_index++] = gev.inverse_cdf(rng.next_double());
        }
        return result;
    }

    // --- Clone (C# Clone): deep, independent copy reproducing components, flags, weights,
    // distance metric, parameter structure, values, bounds, and priors without re-running
    // set_default_parameters() over the final values. ---
    SpatialGEV clone() const { return clone_with_data(at_site_data_); }

    // --- CreateResampledModel (C# CreateResampledModel): bootstrap replicate model with the
    // same network, components, flags, weights, distance metric, and parameter settings, over
    // the supplied observation row indices (rows may repeat). ---
    SpatialGEV create_resampled_model(const std::vector<int>& row_indices) const {
        if (row_indices.empty()) {
            throw std::invalid_argument("At least one row is required.");
        }
        Grid data(row_indices.size(), std::vector<double>(static_cast<std::size_t>(sites()), 0.0));
        for (std::size_t i = 0; i < row_indices.size(); ++i) {
            const int source = row_indices[i];
            if (source < 0 || source >= observations()) {
                throw std::invalid_argument("Row index " + std::to_string(source) +
                                            " is outside the observation range.");
            }
            for (int j = 0; j < sites(); ++j) {
                data[i][static_cast<std::size_t>(j)] =
                    at_site_data_[static_cast<std::size_t>(source)][static_cast<std::size_t>(j)];
            }
        }
        return clone_with_data(data);
    }

    // --- CreateReducedModel (C# CreateReducedModel): leave-one-site-out training model dropping
    // `excluded_site` from the data columns, coordinates, covariate rows, site weights, copula
    // dimension, and latent error blocks while preserving flags, link settings, distance metric,
    // and every remaining parameter's value, bounds, and prior. ---
    SpatialGEV create_reduced_model(int excluded_site) const {
        if (excluded_site < 0 || excluded_site >= sites()) {
            throw std::out_of_range("excluded_site");
        }
        if (sites() < 2) {
            throw std::runtime_error("At least two sites are required to leave one out.");
        }

        const int kept = sites() - 1;
        Grid data(static_cast<std::size_t>(observations()),
                  std::vector<double>(static_cast<std::size_t>(kept), 0.0));
        Grid coords(static_cast<std::size_t>(kept), std::vector<double>(2, 0.0));
        std::vector<double> weights(static_cast<std::size_t>(kept), 0.0);
        for (int j = 0, r = 0; j < sites(); ++j) {
            if (j == excluded_site) continue;
            for (int i = 0; i < observations(); ++i) {
                data[static_cast<std::size_t>(i)][static_cast<std::size_t>(r)] =
                    at_site_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
            }
            coords[static_cast<std::size_t>(r)][0] =
                coordinates_[static_cast<std::size_t>(j)][0];
            coords[static_cast<std::size_t>(r)][1] =
                coordinates_[static_cast<std::size_t>(j)][1];
            weights[static_cast<std::size_t>(r)] = site_weights_[static_cast<std::size_t>(j)];
            ++r;
        }

        SpatialGEV reduced(std::move(data), coords,
                           reduce_trend_model(location_, excluded_site),
                           reduce_trend_model(scale_, excluded_site),
                           reduce_trend_model(shape_, excluded_site));
        reduced.use_copula_dependence_ = use_copula_dependence_;
        reduced.use_location_errors_ = use_location_errors_;
        reduced.use_scale_errors_ = use_scale_errors_;
        reduced.use_shape_errors_ = use_shape_errors_;
        reduced.use_log_link_for_location_ = use_log_link_for_location_;
        reduced.use_log_link_for_scale_ = use_log_link_for_scale_;
        reduced.site_weights_ = std::move(weights);
        reduced.distance_metric_ = distance_metric_;

        // Read authoritative parameter settings (values, bounds, priors) from the flat
        // parameters_ list for enabled blocks when in canonical sync (mirroring C#'s
        // reference-aliased Parameters), falling back to each component's own parameters
        // for attached-but-disabled components.
        const bool use_flat = (parameters_.size() == canonical_parameter_count());
        std::size_t flat_idx = 0;

        if (spatial_dependence_ != nullptr) {
            if (use_copula_dependence_ && use_flat) {
                std::size_t n =
                    static_cast<std::size_t>(spatial_dependence_->number_of_parameters());
                reduced.spatial_dependence_ = std::make_unique<GaussianCopula>(
                    reduce_copula(*spatial_dependence_, coords, parameters_, flat_idx));
                flat_idx += n;
            } else {
                reduced.spatial_dependence_ = std::make_unique<GaussianCopula>(
                    reduce_copula(*spatial_dependence_, coords, spatial_dependence_->parameters(),
                                  0));
            }
        }

        // Restore source trend parameter settings (constructor's SetDefaultParameters assigned
        // data-derived intercepts to the reduced trend models).
        if (use_flat) {
            copy_parameter_settings_slice(parameters_, flat_idx, reduced.location_.parameters());
            flat_idx += reduced.location_.parameters().size();
            copy_parameter_settings_slice(parameters_, flat_idx, reduced.scale_.parameters());
            flat_idx += reduced.scale_.parameters().size();
            copy_parameter_settings_slice(parameters_, flat_idx, reduced.shape_.parameters());
            flat_idx += reduced.shape_.parameters().size();
        } else {
            copy_parameter_settings(location_.parameters(), reduced.location_.parameters());
            copy_parameter_settings(scale_.parameters(), reduced.scale_.parameters());
            copy_parameter_settings(shape_.parameters(), reduced.shape_.parameters());
        }

        if (location_errors_ != nullptr) {
            if (use_location_errors_ && use_flat) {
                std::size_t n =
                    static_cast<std::size_t>(location_errors_->number_of_parameters());
                reduced.location_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*location_errors_, coords, excluded_site, parameters_,
                                  flat_idx));
                flat_idx += n;
            } else {
                reduced.location_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*location_errors_, coords, excluded_site,
                                  location_errors_->parameters(), 0));
            }
        }
        if (scale_errors_ != nullptr) {
            if (use_scale_errors_ && use_flat) {
                std::size_t n = static_cast<std::size_t>(scale_errors_->number_of_parameters());
                reduced.scale_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*scale_errors_, coords, excluded_site, parameters_, flat_idx));
                flat_idx += n;
            } else {
                reduced.scale_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*scale_errors_, coords, excluded_site,
                                  scale_errors_->parameters(), 0));
            }
        }
        if (shape_errors_ != nullptr) {
            if (use_shape_errors_ && use_flat) {
                std::size_t n = static_cast<std::size_t>(shape_errors_->number_of_parameters());
                reduced.shape_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*shape_errors_, coords, excluded_site, parameters_, flat_idx));
                flat_idx += n;
            } else {
                reduced.shape_errors_ = std::make_unique<SpatialRegressionErrors>(
                    reduce_errors(*shape_errors_, coords, excluded_site,
                                  shape_errors_->parameters(), 0));
            }
        }

        reduced.rebuild_parameter_list();
        return reduced;
    }

   private:
    // Appends value copies of a child model's parameters to the flat list.
    void append_params(const std::vector<ModelParameter>& src) {
        for (const ModelParameter& p : src) parameters_.push_back(p);
    }

    // Rebuilds the flat parameter list from attached components in canonical order without
    // modifying any parameter value, bound, or prior (C# RebuildParameterList).
    void rebuild_parameter_list() {
        parameters_.clear();
        if (use_copula_dependence_ && spatial_dependence_ != nullptr)
            append_params(spatial_dependence_->parameters());
        append_params(location_.parameters());
        append_params(scale_.parameters());
        append_params(shape_.parameters());
        if (use_location_errors_ && location_errors_ != nullptr)
            append_params(location_errors_->parameters());
        if (use_scale_errors_ && scale_errors_ != nullptr)
            append_params(scale_errors_->parameters());
        if (use_shape_errors_ && shape_errors_ != nullptr)
            append_params(shape_errors_->parameters());
    }

    // Number of parameters expected across currently enabled blocks in canonical order.
    std::size_t canonical_parameter_count() const {
        std::size_t count = static_cast<std::size_t>(location_.number_of_parameters() +
                                                     scale_.number_of_parameters() +
                                                     shape_.number_of_parameters());
        if (use_copula_dependence_ && spatial_dependence_ != nullptr)
            count += static_cast<std::size_t>(spatial_dependence_->number_of_parameters());
        if (use_location_errors_ && location_errors_ != nullptr)
            count += static_cast<std::size_t>(location_errors_->number_of_parameters());
        if (use_scale_errors_ && scale_errors_ != nullptr)
            count += static_cast<std::size_t>(scale_errors_->number_of_parameters());
        if (use_shape_errors_ && shape_errors_ != nullptr)
            count += static_cast<std::size_t>(shape_errors_->number_of_parameters());
        return count;
    }

    // Builds a copy of this model over `data` (C# CloneWithData).
    SpatialGEV clone_with_data(const Grid& data) const {
        SpatialGEV c(data, coordinates_, clone_trend(location_), clone_trend(scale_),
                     clone_trend(shape_));
        c.use_copula_dependence_ = use_copula_dependence_;
        c.use_location_errors_ = use_location_errors_;
        c.use_scale_errors_ = use_scale_errors_;
        c.use_shape_errors_ = use_shape_errors_;
        c.use_log_link_for_location_ = use_log_link_for_location_;
        c.use_log_link_for_scale_ = use_log_link_for_scale_;
        c.site_weights_ = site_weights_;
        c.distance_metric_ = distance_metric_;

        if (spatial_dependence_ != nullptr)
            c.spatial_dependence_ = std::make_unique<GaussianCopula>(spatial_dependence_->clone());
        if (location_errors_ != nullptr)
            c.location_errors_ =
                std::make_unique<SpatialRegressionErrors>(location_errors_->clone());
        if (scale_errors_ != nullptr)
            c.scale_errors_ = std::make_unique<SpatialRegressionErrors>(scale_errors_->clone());
        if (shape_errors_ != nullptr)
            c.shape_errors_ = std::make_unique<SpatialRegressionErrors>(shape_errors_->clone());

        c.rebuild_parameter_list();
        if (c.parameters_.size() == parameters_.size()) {
            copy_parameter_settings(parameters_, c.parameters_);
            c.sync_children_from_parameters();
        }
        return c;
    }

    // Syncs value, bounds, and prior from parameters_ back into enabled child components (and
    // refreshes copula/error internal state). Mirrors C#'s reference-aliased Parameters list.
    void sync_children_from_parameters() {
        std::size_t index = 0;
        if (use_copula_dependence_ && spatial_dependence_ != nullptr) {
            std::size_t n = spatial_dependence_->parameters().size();
            copy_parameter_settings_slice(parameters_, index, spatial_dependence_->parameters());
            std::vector<double> vals;
            vals.reserve(n);
            for (std::size_t i = 0; i < n; ++i) vals.push_back(parameters_[index + i].value());
            spatial_dependence_->set_parameter_values(vals);
            index += n;
        }
        copy_parameter_settings_slice(parameters_, index, location_.parameters());
        index += location_.parameters().size();
        copy_parameter_settings_slice(parameters_, index, scale_.parameters());
        index += scale_.parameters().size();
        copy_parameter_settings_slice(parameters_, index, shape_.parameters());
        index += shape_.parameters().size();

        auto sync_errors = [&](SpatialRegressionErrors& err) {
            std::size_t n = err.parameters().size();
            copy_parameter_settings_slice(parameters_, index, err.parameters());
            std::vector<double> vals;
            vals.reserve(n);
            for (std::size_t i = 0; i < n; ++i) vals.push_back(parameters_[index + i].value());
            err.set_parameter_values(vals);
            index += n;
        };
        if (use_location_errors_ && location_errors_ != nullptr) sync_errors(*location_errors_);
        if (use_scale_errors_ && scale_errors_ != nullptr) sync_errors(*scale_errors_);
        if (use_shape_errors_ && shape_errors_ != nullptr) sync_errors(*shape_errors_);
    }

    static void copy_parameter_settings(const ModelParameter& source, ModelParameter& target) {
        target.set_value(source.value());
        target.set_lower_bound(source.lower_bound());
        target.set_upper_bound(source.upper_bound());
        target.set_prior_distribution(source.prior_distribution().clone());
    }

    static void copy_parameter_settings(const std::vector<ModelParameter>& source,
                                        std::vector<ModelParameter>& target) {
        for (std::size_t i = 0; i < source.size() && i < target.size(); ++i) {
            copy_parameter_settings(source[i], target[i]);
        }
    }

    static void copy_parameter_settings_slice(const std::vector<ModelParameter>& source,
                                              std::size_t offset,
                                              std::vector<ModelParameter>& target) {
        for (std::size_t i = 0; i < target.size() && (offset + i) < source.size(); ++i) {
            copy_parameter_settings(source[offset + i], target[i]);
        }
    }

    // Clones a trend model without the excluded site's covariate row (C# ReduceTrendModel).
    static trend_functions::GeneralLinearFunction reduce_trend_model(
        const trend_functions::GeneralLinearFunction& trend, int excluded_site) {
        trend_functions::GeneralLinearFunction reduced = trend;
        if (trend.covariates().has_value()) {
            const numerics::math::linalg::Matrix& cov = *trend.covariates();
            const int rows = cov.number_of_rows();
            const int cols = cov.number_of_columns();
            numerics::math::linalg::Matrix reduced_cov(rows - 1, cols);
            for (int j = 0, r = 0; j < rows; ++j) {
                if (j == excluded_site) continue;
                for (int k = 0; k < cols; ++k) reduced_cov(r, k) = cov(j, k);
                ++r;
            }
            reduced.set_covariates(std::move(reduced_cov));
            copy_parameter_settings(trend.parameters(), reduced.parameters());
        }
        return reduced;
    }

    // Builds the copula of the reduced network with source correlation parameters (C# ReduceCopula).
    static GaussianCopula reduce_copula(const GaussianCopula& copula, const Grid& coordinates,
                                        const std::vector<ModelParameter>& src_params,
                                        std::size_t offset) {
        GaussianCopula reduced(coordinates, copula.correlation_function().type(),
                               copula.distance_metric());
        copy_parameter_settings_slice(src_params, offset, reduced.parameters());
        std::vector<double> vals;
        vals.reserve(reduced.parameters().size());
        for (const ModelParameter& p : reduced.parameters()) vals.push_back(p.value());
        reduced.set_parameter_values(vals);
        return reduced;
    }

    // Builds the latent-error model of the reduced network (C# ReduceErrors).
    static SpatialRegressionErrors reduce_errors(const SpatialRegressionErrors& errors,
                                                 const Grid& coordinates, int excluded_site,
                                                 const std::vector<ModelParameter>& src_params,
                                                 std::size_t offset) {
        SpatialRegressionErrors reduced(coordinates, errors.correlation_function().type(),
                                        src_params[offset].upper_bound(),
                                        errors.distance_metric());
        const int hyperparameters = errors.number_of_parameters() - errors.sites();
        for (int i = 0; i < hyperparameters; ++i) {
            copy_parameter_settings(src_params[offset + static_cast<std::size_t>(i)],
                                    reduced.parameters()[static_cast<std::size_t>(i)]);
        }
        auto reduced_err_params = reduced.error_parameters();
        for (int j = 0, r = 0; j < errors.sites(); ++j) {
            if (j == excluded_site) continue;
            copy_parameter_settings(
                src_params[offset + static_cast<std::size_t>(hyperparameters + j)],
                *reduced_err_params[static_cast<std::size_t>(r)]);
            ++r;
        }
        std::vector<double> vals;
        vals.reserve(reduced.parameters().size());
        for (const ModelParameter& p : reduced.parameters()) vals.push_back(p.value());
        reduced.set_parameter_values(vals);
        return reduced;
    }

    // Spread of positive finite site statistics in log space: max(log) - mean(log), >= 0
    // (C# LogSpaceSpread).
    static double log_space_spread(const std::vector<double>& values) {
        std::vector<double> logs;
        for (double value : values) {
            if (value > 0.0 && numerics::is_finite(value)) logs.push_back(std::log(value));
        }
        if (logs.empty()) return 0.0;
        double sum = 0.0;
        double max_val = logs[0];
        for (double v : logs) {
            sum += v;
            if (v > max_val) max_val = v;
        }
        const double mean = sum / static_cast<double>(logs.size());
        return std::max(max_val - mean, 0.0);
    }

    // Returns true iff [xi, alpha, kappa] are all finite with alpha > 0 (C# IsValidSiteParameterSet).
    static bool is_valid_site_parameter_set(const std::vector<double>& gev_params) {
        return numerics::is_finite(gev_params[0]) && numerics::is_finite(gev_params[1]) &&
               gev_params[1] > 0.0 && numerics::is_finite(gev_params[2]);
    }

    static std::string metric_name(SpatialDistanceMetric metric) {
        return metric == SpatialDistanceMetric::Geodesic ? "Geodesic" : "Cartesian";
    }

    // Evaluates the Gaussian-process log densities of enabled latent spatial-error vectors
    // (C# ComputeSpatialErrorLogDensity).
    double compute_spatial_error_log_density(const std::vector<double>& parameters) const {
        const bool any_errors = (use_location_errors_ && location_errors_ != nullptr) ||
                                (use_scale_errors_ && scale_errors_ != nullptr) ||
                                (use_shape_errors_ && shape_errors_ != nullptr);
        if (!any_errors) return 0.0;

        int index = 0;
        if (use_copula_dependence_ && spatial_dependence_ != nullptr)
            index += spatial_dependence_->number_of_parameters();
        index += location_.number_of_parameters() + scale_.number_of_parameters() +
                 shape_.number_of_parameters();

        double total = 0.0;
        if (use_location_errors_ && location_errors_ != nullptr) {
            total += evaluate_error_model_log_density(*location_errors_, parameters, index);
            if (!numerics::is_finite(total)) return -std::numeric_limits<double>::infinity();
        }
        if (use_scale_errors_ && scale_errors_ != nullptr) {
            total += evaluate_error_model_log_density(*scale_errors_, parameters, index);
            if (!numerics::is_finite(total)) return -std::numeric_limits<double>::infinity();
        }
        if (use_shape_errors_ && shape_errors_ != nullptr) {
            total += evaluate_error_model_log_density(*shape_errors_, parameters, index);
            if (!numerics::is_finite(total)) return -std::numeric_limits<double>::infinity();
        }
        return total;
    }

    // Evaluates the GP log density of one latent error model on a local clone
    // (C# EvaluateErrorModelLogDensity).
    static double evaluate_error_model_log_density(const SpatialRegressionErrors& errors,
                                                   const std::vector<double>& parameters,
                                                   int& index) {
        SpatialRegressionErrors local = errors.clone();
        std::vector<double> values;
        values.reserve(static_cast<std::size_t>(local.number_of_parameters()));
        for (int i = 0; i < local.number_of_parameters(); ++i)
            values.push_back(parameters[static_cast<std::size_t>(index++)]);
        local.set_parameter_values(values);
        return local.log_pdf();
    }

    // Simulates spatially dependent rows through the Gaussian copula (C# GenerateDependentRandomValues).
    std::vector<double> generate_dependent_random_values(
        int sample_size, numerics::sampling::MersenneTwister& rng, const GaussianCopula& copula,
        const trend_functions::GeneralLinearFunction& loc,
        const trend_functions::GeneralLinearFunction& scl,
        const trend_functions::GeneralLinearFunction& shp, const SpatialRegressionErrors* lep,
        const SpatialRegressionErrors* sep, const SpatialRegressionErrors* shp_ep) const {
        std::optional<GaussianCopula::Matrix2D> correlation = copula.get_correlation_matrix();
        if (!correlation.has_value()) {
            throw std::runtime_error(
                "The copula parameters must be set before simulating dependent values.");
        }

        numerics::math::linalg::Matrix l(0);
        try {
            numerics::math::linalg::Matrix corr_matrix(*correlation);
            numerics::math::linalg::CholeskyDecomposition cholesky(corr_matrix);
            l = cholesky.l();
        } catch (const std::exception&) {
            throw std::runtime_error(
                "The fitted copula correlation matrix is not positive definite; dependent "
                "simulation is unavailable.");
        }

        const int n_sites = sites();
        std::vector<numerics::distributions::GeneralizedExtremeValue> distributions;
        distributions.reserve(static_cast<std::size_t>(n_sites));
        for (int s = 0; s < n_sites; ++s) {
            std::vector<double> gp = gev_parameters_local(s, loc, scl, shp, lep, sep, shp_ep);
            distributions.emplace_back(gp[0], gp[1], gp[2]);
        }

        std::vector<double> result(static_cast<std::size_t>(sample_size) *
                                   static_cast<std::size_t>(n_sites));
        std::vector<double> z(static_cast<std::size_t>(n_sites), 0.0);
        for (int i = 0; i < sample_size; ++i) {
            for (int s = 0; s < n_sites; ++s) {
                z[static_cast<std::size_t>(s)] =
                    numerics::distributions::Normal::standard_z(rng.next_double());
            }
            for (int s = 0; s < n_sites; ++s) {
                double w = 0.0;
                for (int k = 0; k <= s; ++k) {
                    w += l(s, k) * z[static_cast<std::size_t>(k)];
                }
                const double u = numerics::distributions::Normal::standard_cdf(w);
                result[static_cast<std::size_t>(s) * static_cast<std::size_t>(sample_size) +
                       static_cast<std::size_t>(i)] =
                    distributions[static_cast<std::size_t>(s)].inverse_cdf(u);
            }
        }
        return result;
    }

    // Distributes a slice of `parameters` to a trend child; returns the advanced index.
    static int set_child_values(trend_functions::GeneralLinearFunction& child,
                                const std::vector<double>& parameters, int index) {
        std::vector<double> vals;
        for (int i = 0; i < child.number_of_parameters(); ++i)
            vals.push_back(parameters[static_cast<std::size_t>(index++)]);
        child.set_parameter_values(vals);
        return index;
    }
    static int set_error_values(SpatialRegressionErrors& child,
                                const std::vector<double>& parameters, int index) {
        std::vector<double> vals;
        for (int i = 0; i < child.number_of_parameters(); ++i)
            vals.push_back(parameters[static_cast<std::size_t>(index++)]);
        child.set_parameter_values(vals);
        return index;
    }

    // Deep-copies a trend model via its polymorphic clone(), downcast back to the concrete type
    // (SpatialGEV only ever stores GeneralLinearFunction trends).
    static trend_functions::GeneralLinearFunction clone_trend(
        const trend_functions::GeneralLinearFunction& src) {
        return src;  // value copy = deep copy (ModelParameter deep-copies its prior)
    }

    // GetGEVParametersLocal (C# 611-631): assemble (xi, alpha, kappa) from the supplied trend /
    // error models, honoring the link functions and error gates.
    std::vector<double> gev_parameters_local(
        int site_index, const trend_functions::GeneralLinearFunction& loc,
        const trend_functions::GeneralLinearFunction& scl,
        const trend_functions::GeneralLinearFunction& shp, const SpatialRegressionErrors* loc_err,
        const SpatialRegressionErrors* scl_err, const SpatialRegressionErrors* shp_err) const {
        double loc_trend = loc.predict(site_index);
        double loc_error =
            (use_location_errors_ && loc_err != nullptr) ? loc_err->get_error(site_index) : 0.0;
        double xi = use_log_link_for_location_ ? std::exp(loc_trend + loc_error)
                                               : loc_trend + loc_error;

        double scl_trend = scl.predict(site_index);
        double scl_error =
            (use_scale_errors_ && scl_err != nullptr) ? scl_err->get_error(site_index) : 0.0;
        double alpha = use_log_link_for_scale_
                           ? std::exp(scl_trend + scl_error)
                           : std::max(scl_trend + scl_error, numerics::kDoubleMachineEpsilon);

        double kappa = shp.predict(site_index);
        if (use_shape_errors_ && shp_err != nullptr) kappa += shp_err->get_error(site_index);

        return {xi, alpha, kappa};
    }

    // Snapshots SiteWeights once per LL evaluation (C# localSiteWeights).
    std::vector<double> site_weights_snapshot() const {
        return site_weights_.empty()
                   ? std::vector<double>(static_cast<std::size_t>(sites()), 0.0)
                   : site_weights_;
    }

    // Clones trend/copula/error children into locals and distributes `parameters` to them in
    // marshaling order (the shared body of ComputeLogLikelihoodInternal / PointwiseData* and the
    // spatial-error half of PointwisePrior*).
    void distribute_locals(const std::vector<double>& parameters,
                           trend_functions::GeneralLinearFunction& loc,
                           trend_functions::GeneralLinearFunction& scl,
                           trend_functions::GeneralLinearFunction& shp,
                           std::optional<GaussianCopula>& cop,
                           std::optional<SpatialRegressionErrors>& le,
                           std::optional<SpatialRegressionErrors>& se,
                           std::optional<SpatialRegressionErrors>& she) const {
        if (use_copula_dependence_ && spatial_dependence_ != nullptr)
            cop = spatial_dependence_->clone();
        if (use_location_errors_ && location_errors_ != nullptr) le = location_errors_->clone();
        if (use_scale_errors_ && scale_errors_ != nullptr) se = scale_errors_->clone();
        if (use_shape_errors_ && shape_errors_ != nullptr) she = shape_errors_->clone();

        int index = 0;
        if (cop) {
            std::vector<double> cp;
            for (int i = 0; i < cop->number_of_parameters(); ++i)
                cp.push_back(parameters[static_cast<std::size_t>(index++)]);
            cop->set_parameter_values(cp);
        }
        index = set_child_values(loc, parameters, index);
        index = set_child_values(scl, parameters, index);
        index = set_child_values(shp, parameters, index);
        if (le) index = set_error_values(*le, parameters, index);
        if (se) index = set_error_values(*se, parameters, index);
        if (she) index = set_error_values(*she, parameters, index);
    }

    // ComputeLogLikelihoodInternal: observation log likelihood on cloned locals (weighted
    // observed-site GEV log densities plus observed-site copula log density for rows with >= 2
    // observed sites). Latent spatial-error GP densities belong to prior_log_likelihood().
    double compute_log_likelihood_internal(const std::vector<double>& parameters) const {
        std::vector<double> weights = site_weights_snapshot();
        auto loc = location_;
        auto scl = scale_;
        auto shp = shape_;
        std::optional<GaussianCopula> cop;
        std::optional<SpatialRegressionErrors> le, se, she;
        distribute_locals(parameters, loc, scl, shp, cop, le, se, she);
        SpatialRegressionErrors* lep = le ? &*le : nullptr;
        SpatialRegressionErrors* sep = se ? &*se : nullptr;
        SpatialRegressionErrors* shp_ep = she ? &*she : nullptr;

        numerics::distributions::GeneralizedExtremeValue local_gev;
        double log_lh = 0.0;
        const double neg_inf = -std::numeric_limits<double>::infinity();
        const bool use_copula = use_copula_dependence_ && cop.has_value();
        std::vector<int> observed_sites;
        if (use_copula) observed_sites.reserve(static_cast<std::size_t>(sites()));

        for (int i = 0; i < observations(); ++i) {
            std::vector<double> z(static_cast<std::size_t>(sites()), 0.0);
            if (use_copula) observed_sites.clear();
            for (int j = 0; j < sites(); ++j) {
                double x =
                    at_site_data_[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
                if (std::isnan(x)) continue;
                std::vector<double> gp = gev_parameters_local(j, loc, scl, shp, lep, sep, shp_ep);
                if (!is_valid_site_parameter_set(gp)) return neg_inf;
                local_gev.set_parameters(gp);
                double marg = local_gev.log_pdf(x);
                if (!numerics::is_finite(marg)) return neg_inf;
                log_lh += weights[static_cast<std::size_t>(j)] * marg;
                if (use_copula) {
                    double u = local_gev.cdf(x);
                    z[static_cast<std::size_t>(j)] =
                        numerics::distributions::Normal::standard_z(u);
                    observed_sites.push_back(j);
                }
            }
            if (use_copula && observed_sites.size() >= 2) {
                double cop_log_lh = cop->log_pdf(z, observed_sites);
                if (!numerics::is_finite(cop_log_lh)) return neg_inf;
                log_lh += cop_log_lh;
            }
        }

        // Gaussian-process densities of latent spatial errors are prior structure (Level 2) and
        // are evaluated by prior_log_likelihood().
        return log_lh;
    }

    // Average absolute off-diagonal correlation (upper triangle), C# ComputeEffectiveSampleSize /
    // ComputeVarianceInflationFactor share this.
    double average_abs_offdiagonal(const Grid& corr) const {
        double sum_corr = 0.0;
        int count = 0;
        for (int i = 0; i < sites(); ++i)
            for (int j = i + 1; j < sites(); ++j) {
                sum_corr += std::fabs(
                    corr[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]);
                ++count;
            }
        return count > 0 ? sum_corr / count : 0.0;
    }

    Grid at_site_data_;
    Grid coordinates_;
    trend_functions::GeneralLinearFunction location_;
    trend_functions::GeneralLinearFunction scale_;
    trend_functions::GeneralLinearFunction shape_;
    std::unique_ptr<GaussianCopula> spatial_dependence_;
    std::unique_ptr<SpatialRegressionErrors> location_errors_;
    std::unique_ptr<SpatialRegressionErrors> scale_errors_;
    std::unique_ptr<SpatialRegressionErrors> shape_errors_;
    bool use_copula_dependence_ = false;
    bool use_location_errors_ = false;
    bool use_scale_errors_ = false;
    bool use_shape_errors_ = false;
    bool use_log_link_for_location_ = true;
    bool use_log_link_for_scale_ = true;
    SpatialDistanceMetric distance_metric_ = SpatialDistanceMetric::Cartesian;
    std::vector<double> site_weights_;
};

}  // namespace corehydro::models::spatial_extremes
