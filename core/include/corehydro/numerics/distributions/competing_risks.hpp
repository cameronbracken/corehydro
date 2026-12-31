// ported from: Numerics/Distributions/Univariate/CompetingRisks.cs @ f97fb00
//
// Competing risks (series / parallel system) distribution.
// v2.3.0 sync (@ f97fb00): null-component guard in constructors and set_parameters,
// skip zero-parameter (table-backed) components in set_parameters(vector<double>),
// combine_support_bounds for minimum()/maximum(), log_cdf()/log_ccdf()/ccdf() using
// corehydro::numerics::log1mexp, and base vector overloads.
// Constructor: CompetingRisks(vector of component unique_ptrs).
// Two modes via minimum_of_random_variables (default true, mirrors C#):
//   true  -> min-of-components: CDF = Union   = 1 - prod Si(x) = 1 - prod(1-Fi(x))
//   false -> max-of-components: CDF = Product = prod Fi(x)
// PDF (min-rule, Independent): f(x) = [sum h_i(x)] * S(x) where h_i=f_i/S_i, S=prod S_i
// PDF (max-rule, Independent): f(x) = [sum f_i/F_i] * prod F_i
// LogPDF (Independent): numerically stable log-space versions using log-sum-exp.
// PDF/LogPDF for any non-Independent dependency: central-difference numerical derivative
//   of cdf() (mirrors C# NumericalDerivative.Derivative -- narrow port of just
//   CentralDifference + CalculateStepSize(order=1), see numerical_derivative() below).
// InverseCDF: Brent root-finding on CDF(y) - p = 0; bracket from per-component quantiles.
//   On solve failure, falls back to bisection on [minimum, maximum].
// Moments use the shared log-density integration kernel.
// Mode: BrentSearch maximizing the PDF over [InverseCDF(0.001), InverseCDF(0.999)]
//   (CompetingRisks.cs line 241), replacing an earlier ternary search.
// IEstimation: MLE via Nelder-Mead on total log-likelihood (mirrors C# MLE()); initial
//   values from per-component estimate() if available, else sample statistics.
//   Only MaximumLikelihood is supported; others throw (mirrors C# Estimate()).
//
// DEPENDENCY MODES (this task): all four Probability.DependencyType modes are now
// supported -- `dependency` (mirrors the C# `Dependency` property) plus
// `correlation_matrix()`/`set_correlation_matrix()` (mirrors `CorrelationMatrix`, whose
// setter side effect -- invalidating the lazily-cached MVN -- is preserved). CDF/PDF for
// Independent and PerfectlyPositive route through probability::union_probability /
// probability::joint_probability (the 2-arg dependency-dispatch overloads, no
// correlation matrix needed). PerfectlyNegative and CorrelationMatrix lazily build a
// MultivariateNormal via create_multivariate_normal() (mirrors C#
// CreateMultivariateNormal()) purely to hold a mu/sigma-validated covariance matrix, then
// route through probability::union_pcm / probability::joint_probability(..., &cov) (the
// HPCM engine). See probability.hpp's header comment for the full trace showing this path
// is deterministic (no RNG) regardless of component count. Only 2- and 3-component
// configurations are fixture-covered (see fixtures/distributions/univariate/
// competing_risks.json); the algorithm itself is a verbatim, dimension-general port.
// GenerateRandomValues: ported override (C# line 1095) -- per-component inverse-CDF draws,
//   min/max per sample (see the method comment; GenerateRandomValuesWithDependency is not
//   ported, no ported caller).
// type() returns UnivariateDistributionType::CompetingRisks (mirrors C#).
// Not wired into the flat factory (composite-only, like Mixture).
//
// X5 ADDITIVE PORT (CompetingRisks.cs XTransform/ProbabilityTransform/CreateEmpiricalCDF @ 2a0357a):
// the CompositeAnalysis aggregation builds a CompetingRisks per posterior realisation, sets
// XTransform = Logarithmic / ProbabilityTransform = NormalZ, and calls CreateEmpiricalCDF() so the
// InverseCDF the UncertaintyAnalysisResults reads is the fast piecewise empirical curve. These are
// NEW methods/fields only -- existing behaviour and all existing fixtures stay byte-green because
// empirical_cdf_created_ defaults false (the pre-existing root-find/bisection path is unchanged
// until CreateEmpiricalCDF() is explicitly called).
//
// v2.1.4 (this task): `Dependency` gained a side-effecting setter (invalidates the cached
// MVN when the dependency mode actually changes) -- `dependency` is now a private field
// with `dependency()`/`set_dependency()` accessors instead of the plain public field the
// prior (no-side-effect) C# auto-property justified. `PerfectlyNegative`'s
// create_multivariate_normal() branch no longer zeroes the public correlation_matrix() as
// a side effect (RESOLVED, see docs/upstream-csharp-issues.md). The flat set_parameters()
// now throws on a flattened-length mismatch (mirrors the new C# `ArgumentException`) and a
// new public validate_parameters(parameters, throw_exception) mirrors C#
// ValidateParameters's throwException contract for the empty-Distributions case (not
// reachable via any current call site, since this class always holds >= 1 component once
// constructed -- ported for structural fidelity per the task brief).
#pragma once
#include <string>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

#include "corehydro/numerics/data/interpolation/transform.hpp"
#include "corehydro/numerics/data/probability.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/i_estimation.hpp"
#include "corehydro/numerics/distributions/base/i_maximum_likelihood_estimation.hpp"
#include "corehydro/numerics/distributions/base/distribution_moment_integration.hpp"
#include "corehydro/numerics/distributions/base/distribution_snapshot.hpp"
#include "corehydro/numerics/distributions/base/parameter_estimation_method.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_type.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/multivariate/multivariate_normal.hpp"
#include "corehydro/numerics/math/linalg/cholesky_decomposition.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/optimization/brent_search.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/sampling/stratify.hpp"
#include "corehydro/numerics/sampling/stratification_options.hpp"
#include "corehydro/numerics/tools.hpp"

namespace corehydro::numerics::distributions {

namespace prob = corehydro::numerics::data::probability;

class CompetingRisks : public UnivariateDistributionBase,
                       public IEstimation,
                       public IMaximumLikelihoodEstimation {
   public:
    using UnivariateDistributionBase::pdf;
    using UnivariateDistributionBase::cdf;
    using UnivariateDistributionBase::ccdf;
    using UnivariateDistributionBase::log_pdf;
    using UnivariateDistributionBase::log_cdf;
    using UnivariateDistributionBase::log_ccdf;
    using UnivariateDistributionBase::inverse_cdf;
    using UnivariateDistributionBase::inverse_ccdf;

    // Construct from already-created component unique_ptrs (takes ownership).
    explicit CompetingRisks(
        std::vector<std::unique_ptr<UnivariateDistributionBase>> components)
        : components_(std::move(components)) {
        throw_if_null_component(components_);
        validate_and_set();
    }

    // Convenience: construct by cloning components from raw pointers.
    explicit CompetingRisks(const std::vector<UnivariateDistributionBase*>& components) {
        for (const auto* c : components) {
            if (c == nullptr)
                throw std::out_of_range("There must be at least one non-null distribution.");
        }
        components_.reserve(components.size());
        for (auto* c : components) components_.push_back(c->clone());
        validate_and_set();
    }

    // Whether the composite is min-of-components (true, default) or max-of-components (false).
    // Mirrors C# MinimumOfRandomVariables property.
    bool minimum_of_random_variables = true;

    // The dependency between the marginal distributions. v2.1.4: Dependency gained a
    // side-effecting setter (changing the mode invalidates the cached MVN), so this is now
    // a private field with accessors rather than the plain public field the prior
    // no-side-effect C# auto-property justified. Mirrors C# `Dependency { get; set; }`.
    prob::DependencyType dependency() const { return dependency_; }
    void set_dependency(prob::DependencyType value) {
        if (dependency_ != value) {
            dependency_ = value;
            mvn_created_ = false;
            moments_computed_ = false;
            empirical_cdf_created_ = false;
        }
    }

    // X5: the x-value / probability transforms the empirical CDF interpolates in (mirrors C#
    // XTransform / ProbabilityTransform; defaults None / NormalZ). Plain public fields, matching
    // the C# auto-properties and the convention above.
    data::Transform x_transform = data::Transform::None;
    data::Transform probability_transform = data::Transform::NormalZ;

    // The correlation matrix used for modeling dependency between the marginal
    // distributions. Only used when dependency == CorrelationMatrix. Mirrors C#
    // CorrelationMatrix property.
    const prob::Matrix2D& correlation_matrix() const { return correlation_matrix_; }
    void set_correlation_matrix(prob::Matrix2D m) {
        correlation_matrix_ = std::move(m);
        mvn_created_ = false;
        moments_computed_ = false;
        empirical_cdf_created_ = false;
    }

    // Seed for MultivariateNormal's quadrature randomizer (MVNUNI) used by dependent branches.
    // Mirrors C# CompetingRisks.PRNGSeed (CompetingRisks.cs:190-200 @ f97fb00).
    int prng_seed() const { return prng_seed_; }
    void set_prng_seed(int value) {
        if (prng_seed_ == value) return;
        prng_seed_ = value;
        mvn_created_ = false;
        empirical_cdf_created_ = false;
    }

    // Accessors.
    int component_count() const { return static_cast<int>(components_.size()); }
    const UnivariateDistributionBase& component(int i) const { return *components_[i]; }

    // --- Identity / parameters ---
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::CompetingRisks;
    }

    bool is_continuous() const override {
        for (const auto& c : components_)
            if (!c || !c->is_continuous()) return false;
        return true;
    }

    void capture_snapshot_state(
        std::vector<std::uint64_t>& scalar_bits,
        std::vector<const UnivariateDistributionBase*>& children) const override {
        scalar_bits.push_back(minimum_of_random_variables ? 1ULL : 0ULL);
        scalar_bits.push_back(static_cast<std::uint64_t>(dependency_));
        scalar_bits.push_back(static_cast<std::uint64_t>(static_cast<std::int64_t>(prng_seed_)));
        scalar_bits.push_back(static_cast<std::uint64_t>(x_transform));
        scalar_bits.push_back(static_cast<std::uint64_t>(probability_transform));
        if (correlation_matrix_.empty()) {
            scalar_bits.push_back(0ULL);
        } else {
            const std::size_t rows = correlation_matrix_.size();
            const std::size_t cols = correlation_matrix_[0].size();
            scalar_bits.push_back(1ULL);
            scalar_bits.push_back(static_cast<std::uint64_t>(rows));
            scalar_bits.push_back(static_cast<std::uint64_t>(cols));
            for (const auto& row : correlation_matrix_) {
                scalar_bits.push_back(static_cast<std::uint64_t>(row.size()));
                for (double v : row) scalar_bits.push_back(double_to_bits(v));
            }
        }
        for (const auto& c : components_) children.push_back(c.get());
    }

    // Sum of each component's NumberOfParameters (mirrors C#).
    int number_of_parameters() const override {
        int sum = 0;
        for (const auto& c : components_) sum += c->number_of_parameters();
        return sum;
    }

    // [p0_0, p0_1, ..., p1_0, p1_1, ...] (mirrors C# GetParameters).
    std::vector<double> get_parameters() const override {
        std::vector<double> result;
        for (const auto& c : components_) {
            auto p = c->get_parameters();
            result.insert(result.end(), p.begin(), p.end());
        }
        return result;
    }

    void set_parameters(const std::vector<double>& parameters) override {
        if (components_.empty()) {
            parameters_valid_ = false;
            return;
        }
        throw_if_null_component(components_);
        std::vector<std::size_t> counts(components_.size());
        std::size_t total = 0;
        for (std::size_t i = 0; i < components_.size(); ++i) {
            counts[i] = components_[i]->get_parameters().size();
            total += counts[i];
        }
        if (parameters.size() != total) {
            throw std::invalid_argument("The length of the parameter array is invalid.");
        }
        std::size_t t = 0;
        for (std::size_t i = 0; i < components_.size(); ++i) {
            if (counts[i] == 0) continue;
            std::vector<double> p(parameters.begin() + static_cast<std::ptrdiff_t>(t),
                                  parameters.begin() + static_cast<std::ptrdiff_t>(t + counts[i]));
            components_[i]->set_parameters(p);
            t += counts[i];
        }
        parameters_valid_ = validate_components();
        moments_computed_ = false;
        mvn_created_ = false;
        empirical_cdf_created_ = false;
    }

    // Validates the flat parameter vector: returns nullopt if valid, else an error
    // message. Mirrors C# `ValidateParameters(IList<double>, bool throwException)` --
    // note the `parameters` argument itself is not consulted beyond its role in the
    // caller's length check (matches C#: only Distributions.Count and each component's
    // ParametersValid matter here). Not reachable via any current call site (this class
    // always holds >= 1 component once constructed), ported for structural fidelity.
    std::optional<std::string> validate_parameters(const std::vector<double>& /*parameters*/,
                                                     bool throw_exception) const {
        if (components_.empty()) {
            if (throw_exception) throw std::out_of_range("There must be at least 1 distribution.");
            return "There must be at least 1 distribution.";
        }
        for (const auto& c : components_) {
            if (!c->parameters_valid()) {
                if (throw_exception)
                    throw std::out_of_range("One of the distributions have invalid parameters.");
                return "One of the distributions have invalid parameters.";
            }
        }
        return std::nullopt;
    }

    // --- Moments / support ---
    double mean() const override {
        refresh_cached_configuration();
        if (!moments_computed_) compute_moments();
        return u_[0];
    }
    double median() const override { return inverse_cdf(0.5); }
    double mode() const override {
        // Mirrors C# Mode (CompetingRisks.cs line 241): BrentSearch maximizing the PDF over
        // [InverseCDF(0.001), InverseCDF(0.999)], returning BestParameterSet.Values[0].
        // This used to ternary-search the same interval, which lands ~2e-8 away.
        double a = inverse_cdf(0.001);
        double b = inverse_cdf(0.999);
        math::optimization::BrentSearch brent([this](double x) { return pdf(x); }, a, b);
        brent.maximize();
        return brent.best_parameter();
    }
    double standard_deviation() const override {
        refresh_cached_configuration();
        if (!moments_computed_) compute_moments();
        return u_[1];
    }
    double skewness() const override {
        refresh_cached_configuration();
        if (!moments_computed_) compute_moments();
        return u_[2];
    }
    double kurtosis() const override {
        refresh_cached_configuration();
        if (!moments_computed_) compute_moments();
        return u_[3];
    }
    double minimum() const override { return combine_support_bounds(false); }
    double maximum() const override { return combine_support_bounds(true); }

    // --- Distribution functions ---
    // Mirrors C# CompetingRisks.PDF(double) @ f97fb00.
    double pdf(double x) const override { return std::exp(log_pdf(x)); }

    // Mirrors C# CompetingRisks.LogPDF(double) @ f97fb00: validates live components, returns
    // NaN for NaN, -Inf outside support or at +/-Inf, uses support-bounded finite-difference
    // DependentDensity for non-Independent modes, and exact log-space sum + endpoint tail
    // expansion for Independent mode.
    double log_pdf(double x) const override {
        validate_evaluation();
        if (std::isnan(x)) return kNaN;
        const double min_val = minimum();
        if (x < min_val) return -kInf;
        const double max_val = maximum();
        if (x > max_val || std::isinf(x)) return -kInf;
        if (components_.size() == 1) return components_[0]->log_pdf(x);
        if (dependency_ != prob::DependencyType::Independent) {
            const double density = dependent_density(x, min_val, max_val);
            if (x > min_val && x < max_val)
                return density > kMinDensity ? std::log(density) : -kInf;
            return std::log(density);
        }

        // Sum f_i times the other factors without dividing by possibly zero tails.
        double total = -kInf;
        for (std::size_t i = 0; i < components_.size(); ++i) {
            double product = 0.0;
            for (std::size_t j = 0; j < components_.size(); ++j) {
                if (j != i) {
                    product += minimum_of_random_variables ? components_[j]->log_ccdf(x)
                                                           : components_[j]->log_cdf(x);
                }
            }
            const double log_density = components_[i]->log_pdf(x);
            if (product == -kInf) {
                if (log_density == kInf) return independent_endpoint_log_density(x);
                continue;
            }
            const double term = log_density + product;
            total = distribution_numerics::log_sum(total, term);
        }
        return total;
    }

    double log_cdf(double x) const override {
        validate_evaluation();
        if (dependency_ != prob::DependencyType::Independent) return std::log(cdf(x));
        if (!minimum_of_random_variables) {
            double sum = 0.0;
            for (const auto& c : components_) sum += c->log_cdf(x);
            return sum;
        }
        double union_val = -kInf, preceding_survival = 0.0;
        for (const auto& c : components_) {
            union_val = distribution_numerics::log_sum(union_val,
                                                       preceding_survival + c->log_cdf(x));
            preceding_survival += c->log_ccdf(x);
        }
        return union_val;
    }

    double log_ccdf(double x) const override {
        validate_evaluation();
        if (dependency_ != prob::DependencyType::Independent)
            return corehydro::numerics::log1mexp(std::log(cdf(x)));
        if (minimum_of_random_variables) {
            double sum = 0.0;
            for (const auto& c : components_) sum += c->log_ccdf(x);
            return sum;
        }
        double union_val = -kInf, preceding_cdf = 0.0;
        for (const auto& c : components_) {
            union_val = distribution_numerics::log_sum(union_val,
                                                       preceding_cdf + c->log_ccdf(x));
            preceding_cdf += c->log_cdf(x);
        }
        return union_val;
    }

    double ccdf(double x) const override { return std::exp(log_ccdf(x)); }

    double cdf(double x) const override {
        validate_evaluation();
        if (dependency_ == prob::DependencyType::Independent) return std::exp(log_cdf(x));
        refresh_cached_configuration();
        if (x < minimum()) return 0.0;
        if (x > maximum()) return 1.0;
        if (components_.size() == 1) return components_[0]->cdf(x);
        std::size_t n = components_.size();
        std::vector<int> ind(n, 1);
        std::vector<double> cdf_vals(n);
        for (std::size_t i = 0; i < n; ++i) cdf_vals[i] = components_[i]->cdf(x);

        bool correlated = dependency_ == prob::DependencyType::PerfectlyNegative ||
                           dependency_ == prob::DependencyType::CorrelationMatrix;
        double p;
        if (minimum_of_random_variables) {
            if (correlated) {
                if (!mvn_created_) create_multivariate_normal();
                prob::Matrix2D cov = mvn_->covariance();
                p = prob::union_pcm(cdf_vals, cov);
            } else {
                p = prob::union_probability(cdf_vals, dependency_);
            }
        } else {
            if (correlated) {
                if (!mvn_created_) create_multivariate_normal();
                prob::Matrix2D cov = mvn_->covariance();
                p = prob::joint_probability(cdf_vals, ind, &cov);
            } else {
                p = prob::joint_probability(cdf_vals, dependency_);
            }
        }
        return p < 0.0 ? 0.0 : p > 1.0 ? 1.0 : p;
    }

    // Mirrors C# InverseCDF: validates probability (including NaN), validates live components,
    // refreshes cached configuration, then solves via empirical CDF or Brent root finding.
    double inverse_cdf(double probability) const override {
        if (!(probability >= 0.0 && probability <= 1.0))
            throw std::out_of_range("Probability must be between 0 and 1.");
        validate_evaluation();
        refresh_cached_configuration();
        if (probability == 0.0) return minimum();
        if (probability == 1.0) return maximum();
        if (!parameters_valid_) validate_parameters(get_parameters(), true);
        if (components_.size() == 1) return components_[0]->inverse_cdf(probability);

        // X5: once CreateEmpiricalCDF() has been called (composite aggregation path), read the
        // fast piecewise empirical curve, mirroring C# `if (_empiricalCDFCreated) x =
        // _empiricalCDF.InverseCDF(probability)`.
        if (empirical_cdf_created_) {
            double xe = empirical_cdf_->inverse_cdf(probability);
            double mn0 = minimum(), mx0 = maximum();
            return xe < mn0 ? mn0 : xe > mx0 ? mx0 : xe;
        }

        // Build bracket from per-component InverseCDF values (mirrors C#).
        double minX = kInf, maxX = -kInf;
        for (const auto& c : components_) {
            double q = c->inverse_cdf(probability);
            minX = std::min(minX, q);
            maxX = std::max(maxX, q);
        }
        if (minX >= maxX) maxX = minX + 1.0;

        double x = 0.0;
        try {
            auto fn = [this, probability](double y) { return probability - cdf(y); };
            // Expand bracket if not straddling zero (mirrors C# Brent.Bracket).
            int expand_attempts = 0;
            while (fn(minX) * fn(maxX) > 0.0 && expand_attempts++ < 200) {
                double mid = 0.5 * (minX + maxX);
                double half_range = 1.5 * (maxX - minX);
                minX = mid - half_range;
                maxX = mid + half_range;
            }
            x = math::rootfinding::solve(fn, minX, maxX, 1E-6, 100, true);
        } catch (...) {
            // Bisection fallback (mirrors C# fall-back to EmpiricalDistribution;
            // we bisect instead -- noted in the header comment).
            double lo = minimum(), hi = maximum();
            if (std::isinf(lo)) lo = minX - 50.0;
            if (std::isinf(hi)) hi = maxX + 50.0;
            for (int i = 0; i < 200; ++i) {
                double mid = 0.5 * (lo + hi);
                if (cdf(mid) < probability) lo = mid; else hi = mid;
            }
            x = 0.5 * (lo + hi);
        }
        double mn = minimum(), mx = maximum();
        return x < mn ? mn : x > mx ? mx : x;
    }

    // --- Estimation (IEstimation) ---
    // Mirrors C# Estimate: only MaximumLikelihood supported.
    void estimate(const std::vector<double>& sample,
                  ParameterEstimationMethod method) override {
        if (method != ParameterEstimationMethod::MaximumLikelihood)
            throw std::runtime_error("CompetingRisks only supports MaximumLikelihood estimation");
        set_parameters(mle(sample));
    }

    // Mirrors C# GenerateRandomValues(int sampleSize, int seed = -1) (CompetingRisks.cs:1399):
    // delegates to generate_random_values_with_dependency() so all dependency modes are honored.
    std::vector<double> generate_random_values(int sample_size, int seed = -1) const override {
        return generate_random_values_with_dependency(sample_size, seed);
    }

    std::vector<double> generate_random_values_with_dependency(
        int sample_size, int seed = -1) const {
        if (sample_size < 0)
            throw std::out_of_range("Sample size must be non-negative.");
        std::vector<double> sample(static_cast<std::size_t>(sample_size));
        if (dependency_ == prob::DependencyType::Independent) {
            sampling::MersenneTwister rnd =
                seed > 0 ? sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                         : sampling::MersenneTwister();
            for (int i = 0; i < sample_size; ++i) {
                double x_min = std::numeric_limits<double>::max();
                double x_max = std::numeric_limits<double>::lowest();
                for (std::size_t j = 0; j < components_.size(); ++j) {
                    const double x = components_[j]->inverse_cdf(rnd.next_double());
                    if (x < x_min) x_min = x;
                    if (x > x_max) x_max = x;
                }
                sample[static_cast<std::size_t>(i)] =
                    minimum_of_random_variables ? x_min : x_max;
            }
            return sample;
        }
        if (dependency_ == prob::DependencyType::PerfectlyPositive) {
            sampling::MersenneTwister random =
                seed > 0 ? sampling::MersenneTwister(static_cast<std::uint32_t>(seed))
                         : sampling::MersenneTwister();
            for (int i = 0; i < sample_size; ++i) {
                const double probability = random.next_double();
                double minimum = std::numeric_limits<double>::max();
                double maximum = std::numeric_limits<double>::lowest();
                for (const auto& component : components_) {
                    const double value = component->inverse_cdf(probability);
                    minimum = std::min(minimum, value);
                    maximum = std::max(maximum, value);
                }
                sample[static_cast<std::size_t>(i)] =
                    minimum_of_random_variables ? minimum : maximum;
            }
            return sample;
        }
        if (!mvn_created_) create_multivariate_normal();
        const auto normal_samples = mvn_->generate_random_values(sample_size, seed);
        for (int i = 0; i < sample_size; ++i) {
            double minimum = std::numeric_limits<double>::max();
            double maximum = std::numeric_limits<double>::lowest();
            for (std::size_t j = 0; j < components_.size(); ++j) {
                const double probability = Normal::standard_cdf(
                    normal_samples[static_cast<std::size_t>(i)][j]);
                const double value = components_[j]->inverse_cdf(probability);
                minimum = std::min(minimum, value);
                maximum = std::max(maximum, value);
            }
            sample[static_cast<std::size_t>(i)] =
                minimum_of_random_variables ? minimum : maximum;
        }
        return sample;
    }

    void get_parameter_constraints(const std::vector<double>& sample,
                                   std::vector<double>& initials,
                                   std::vector<double>& lowers,
                                   std::vector<double>& uppers) const override {
        distribution_numerics::validate_sample(sample);
        initials.clear();
        lowers.clear();
        uppers.clear();
        for (const auto& component : components_) {
            const auto* mle_component =
                dynamic_cast<const IMaximumLikelihoodEstimation*>(component.get());
            if (mle_component == nullptr)
                throw std::runtime_error(
                    "CompetingRisks component does not provide maximum-likelihood constraints");
            std::vector<double> component_initials, component_lowers, component_uppers;
            mle_component->get_parameter_constraints(
                sample, component_initials, component_lowers, component_uppers);
            initials.insert(initials.end(), component_initials.begin(), component_initials.end());
            lowers.insert(lowers.end(), component_lowers.begin(), component_lowers.end());
            uppers.insert(uppers.end(), component_uppers.begin(), component_uppers.end());
        }
    }

    // --- Parameter display names (X1; C# CompetingRisks.cs ParameterNames /
    // ParameterNamesShortForm). BOTH are OVERRIDDEN dynamically in C# (148-180): they are NOT the
    // ParametersToString col-0 single "Distributions" entry, but a per-component list built as
    // "D{i+1} {sub}" over every component's own names (long form) / short form (C# 148-180). ---
    std::vector<std::string> parameter_names() const override {
        std::vector<std::string> result;
        for (int i = 0; i < component_count(); ++i) {
            std::vector<std::string> sub = component(i).parameter_names();
            for (const std::string& s : sub)
                result.push_back("D" + std::to_string(i + 1) + " " + s);
        }
        return result;
    }
    std::vector<std::string> parameter_names_short_form() const override {
        std::vector<std::string> result;
        for (int i = 0; i < component_count(); ++i) {
            std::vector<std::string> sub = component(i).parameter_names_short_form();
            for (const std::string& s : sub)
                result.push_back("D" + std::to_string(i + 1) + " " + s);
        }
        return result;
    }

    // X5: builds the piecewise EmpiricalDistribution backing the composite InverseCDF (mirrors C#
    // CompetingRisks.CreateEmpiricalCDF, CompetingRisks.cs:1050). Verbatim port: per-component
    // 1e-16/1-1e-16 quantile range, positive shift, a log10-spread bin count, then a Stratify grid
    // whose LowerBounds seed strictly-increasing (x, CDF(x)) pairs, capped by maxX. The backing
    // EmpiricalDistribution carries this XTransform / ProbabilityTransform.
    void create_empirical_cdf() {
        refresh_cached_configuration();
        double min_p = 1E-16;
        double max_p = 1.0 - 1E-16;
        double minX = kInf, maxX = -kInf;
        for (const auto& c : components_) {
            minX = std::min(minX, c->inverse_cdf(min_p));
            maxX = std::max(maxX, c->inverse_cdf(max_p));
        }
        double shift = 0.0;
        if (minX <= 0.0) shift = std::fabs(minX) + 1.0;
        double mn = minX + shift;
        double mx = maxX + shift;
        int order = static_cast<int>(std::floor(std::log10(mx) - std::log10(mn)));
        int binN = std::max(200, 100 * order) - 1;

        auto bins = sampling::Stratify::XValues(
            sampling::StratificationOptions(minX, maxX, binN, false),
            true);
        std::vector<double> x_values, p_values;
        double x = bins.front().lower_bound();
        double p = cdf(bins.front().lower_bound());
        x_values.push_back(x);
        p_values.push_back(p);
        for (std::size_t i = 1; i < bins.size(); ++i) {
            x = bins[i].lower_bound();
            p = cdf(x);
            if (x > x_values.back() && p > p_values.back()) {
                x_values.push_back(x);
                p_values.push_back(p);
            }
        }
        x = maxX;
        p = cdf(x);
        if (x > x_values.back() && p > p_values.back()) {
            x_values.push_back(x);
            p_values.push_back(p);
        }

        auto ecdf = std::make_unique<EmpiricalDistribution>(
            x_values, p_values,
            probability_transform == data::Transform::NormalZ ? EmpiricalTransform::NormalZ
                                                              : EmpiricalTransform::None);
        ecdf->set_x_transform(x_transform);
        empirical_cdf_ = std::move(ecdf);
        empirical_cdf_created_ = true;
        moments_computed_ = false;
    }

    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> cloned;
        cloned.reserve(components_.size());
        for (const auto& c : components_) cloned.push_back(c->clone());
        auto cr = std::make_unique<CompetingRisks>(std::move(cloned));
        cr->minimum_of_random_variables = minimum_of_random_variables;
        cr->set_dependency(dependency_);
        cr->x_transform = x_transform;
        cr->probability_transform = probability_transform;
        cr->set_prng_seed(prng_seed_);
        // Mirrors C# Clone(): `if (CorrelationMatrix != null) cr.CorrelationMatrix = ...`.
        if (!correlation_matrix_.empty()) cr->set_correlation_matrix(correlation_matrix_);
        return cr;
    }

   private:
    std::vector<std::unique_ptr<UnivariateDistributionBase>> components_;

    // Backing field for dependency()/set_dependency() (v2.1.4 -- see the accessor comment).
    prob::DependencyType dependency_ = prob::DependencyType::Independent;
    int prng_seed_ = MultivariateNormal::kDefaultMvnuniSeed;

    // X5: lazily-built empirical CDF backing (mirrors C# _empiricalCDF / _empiricalCDFCreated).
    std::unique_ptr<EmpiricalDistribution> empirical_cdf_;
    bool empirical_cdf_created_ = false;

    // Lazy moment cache.
    mutable bool moments_computed_ = false;
    mutable double u_[4] = {kNaN, kNaN, kNaN, kNaN};  // [mean, sd, skewness, kurtosis]
    mutable std::optional<DistributionSnapshot> configuration_snapshot_;

    void refresh_cached_configuration() const {
        if (configuration_snapshot_ && configuration_snapshot_->matches(this)) return;
        moments_computed_ = false;
        const_cast<CompetingRisks*>(this)->empirical_cdf_created_ = false;
        mvn_created_ = false;
        configuration_snapshot_ = DistributionSnapshot::try_capture(this);
    }

    // User-supplied correlation matrix (CorrelationMatrix dependency mode) and the lazily-
    // built MultivariateNormal cache (mirrors C# _correlationMatrix/_mvnCreated/_mvn).
    // `mutable` because create_multivariate_normal() is called lazily from const cdf().
    mutable prob::Matrix2D correlation_matrix_;
    mutable bool mvn_created_ = false;
    mutable std::unique_ptr<MultivariateNormal> mvn_;

    // Soft interior density floor (mirrors C# LogPDF 1E-300 threshold).
    static constexpr double kMinDensity = 1E-300;

    static void throw_if_null_component(
        const std::vector<std::unique_ptr<UnivariateDistributionBase>>& components) {
        for (const auto& c : components) {
            if (!c)
                throw std::out_of_range("There must be at least one non-null distribution.");
        }
    }

    double combine_support_bounds(bool upper) const {
        if (components_.empty())
            throw std::runtime_error("CompetingRisks: there are no component distributions.");
        double value = upper ? components_[0]->maximum() : components_[0]->minimum();
        if (minimum_of_random_variables) {
            if (std::isnan(value)) return value;
            for (std::size_t i = 1; i < components_.size(); ++i) {
                double bound = upper ? components_[i]->maximum() : components_[i]->minimum();
                if (bound < value)
                    value = bound;
                else if (std::isnan(bound))
                    return bound;
            }
            return value;
        }
        std::size_t k = 1;
        while (std::isnan(value)) {
            if (k == components_.size()) return value;
            value = upper ? components_[k]->maximum() : components_[k]->minimum();
            ++k;
        }
        for (; k < components_.size(); ++k) {
            double bound = upper ? components_[k]->maximum() : components_[k]->minimum();
            if (bound > value) value = bound;
        }
        return value;
    }

    void validate_and_set() {
        parameters_valid_ = !components_.empty() && validate_components();
        moments_computed_ = false;
    }

    void validate_evaluation() const {
        if (!parameters_valid_ || components_.empty() || !validate_components())
            validate_parameters(get_parameters(), true);
    }

    // Combines one-sided endpoint tail expansions for independent products of zero tails and
    // infinite densities (mirrors CompetingRisks.IndependentEndpointLogDensity @ f97fb00).
    double independent_endpoint_log_density(double x) const {
        double power = 0.0, log_power = 0.0, log_coefficient = 0.0;
        const bool lower = !minimum_of_random_variables;
        for (const auto& c : components_) {
            const double log_tail = lower ? c->log_cdf(x) : c->log_ccdf(x);
            if (log_tail != -kInf) {
                log_coefficient += log_tail;
                continue;
            }
            double component_power = 0.0, component_log_power = 0.0, component_coefficient = 0.0;
            if (!c->try_endpoint_tail_expansion(lower, component_power, component_log_power,
                                                component_coefficient)) {
                throw std::runtime_error(
                    "The independent endpoint density limit is unavailable for this component family.");
            }
            power += component_power;
            log_power += component_log_power;
            log_coefficient += component_coefficient;
        }
        if (power > 1.0 || (power == 1.0 && log_power < 0.0)) return -kInf;
        if (power < 1.0 || log_power > 0.0) return kInf;
        return log_coefficient;
    }

    // Numerically differentiates the dependent CDF with a support-bounded stencil
    // (mirrors CompetingRisks.DependentDensity @ f97fb00).
    double dependent_density(double x, double minimum_val, double maximum_val) const {
        double scale = kInf;
        for (const auto& c : components_) {
            const double width = c->inverse_cdf(0.75) - c->inverse_cdf(0.25);
            if (width > 0.0 && std::isfinite(width)) scale = std::min(scale, width);
        }
        if (!std::isfinite(scale)) scale = std::max(1.0, std::fabs(x));
        const double step = std::pow(kDoubleMachineEpsilon, 1.0 / 3.0) * scale;
        const double left = std::max(minimum_val, x - step);
        const double right = std::min(maximum_val, x + step);
        if (!(right > left)) {
            throw std::runtime_error(
                "The dependent density cannot be resolved at this floating-point scale.");
        }
        const double density = (cdf(right) - cdf(left)) / (right - left);
        if (!std::isfinite(density) ||
            (density < 0.0 && (x == minimum_val || x == maximum_val))) {
            throw std::runtime_error(
                "Numerical differentiation of the dependent CDF did not produce a nonnegative finite density.");
        }
        return density;
    }

    // Validates the user-supplied correlation matrix used by the Gaussian copula
    // (mirrors CompetingRisks.ValidateCorrelationMatrix @ f97fb00).
    void validate_correlation_matrix() const {
        const std::size_t dimension = components_.size();
        if (correlation_matrix_.empty()) {
            throw std::invalid_argument(
                "A correlation-matrix dependency requires a correlation matrix.");
        }
        if (correlation_matrix_.size() != dimension) {
            throw std::invalid_argument(
                "The correlation matrix dimensions must match the number of distributions.");
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            if (correlation_matrix_[i].size() != dimension) {
                throw std::invalid_argument(
                    "The correlation matrix dimensions must match the number of distributions.");
            }
        }
        for (std::size_t i = 0; i < dimension; ++i) {
            if (std::fabs(correlation_matrix_[i][i] - 1.0) > 1E-12) {
                throw std::invalid_argument(
                    "The correlation matrix must have unit diagonal entries.");
            }
            for (std::size_t j = 0; j < dimension; ++j) {
                const double value = correlation_matrix_[i][j];
                if (!std::isfinite(value) || value < -1.0 || value > 1.0) {
                    throw std::invalid_argument(
                        "The correlation matrix must contain finite values between -1 and 1.");
                }
                if (j > i && std::fabs(value - correlation_matrix_[j][i]) > 1E-12) {
                    throw std::invalid_argument("The correlation matrix must be symmetric.");
                }
            }
        }
        try {
            const math::linalg::Matrix corr_matrix(correlation_matrix_);
            math::linalg::CholeskyDecomposition cholesky(corr_matrix);
            if (!cholesky.is_positive_definite()) {
                throw std::invalid_argument(
                    "The correlation matrix must be positive definite.");
            }
        } catch (const std::invalid_argument&) {
            throw;
        } catch (const std::exception&) {
            throw std::invalid_argument(
                "The correlation matrix must be positive definite.");
        }
    }

    // Lazily builds the MultivariateNormal instance used to hold the correlation matrix
    // for PerfectlyNegative/CorrelationMatrix dependency (mirrors CreateMultivariateNormal @ f97fb00).
    void create_multivariate_normal() const {
        const int D = component_count();
        std::vector<double> mu(static_cast<std::size_t>(D), 0.0);
        prob::Matrix2D sigma(static_cast<std::size_t>(D),
                             std::vector<double>(static_cast<std::size_t>(D), 0.0));
        if (dependency_ == prob::DependencyType::PerfectlyNegative) {
            const double rho = -1.0 / (D - 1.0) + std::sqrt(kDoubleMachineEpsilon);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    sigma[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                        (i == j) ? 1.0 : rho;
        } else {
            validate_correlation_matrix();
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j)
                    sigma[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                        correlation_matrix_[static_cast<std::size_t>(i)]
                                           [static_cast<std::size_t>(j)];
        }
        mvn_ = std::make_unique<MultivariateNormal>(std::move(mu), std::move(sigma));
        mvn_->set_mvnuni_seed(prng_seed_);
        mvn_created_ = true;
    }

    bool validate_components() const {
        for (const auto& c : components_)
            if (!c->parameters_valid()) return false;
        return true;
    }

    void compute_moments() const {
        const double center = inverse_cdf(0.5);
        const double scale = inverse_cdf(0.75) - inverse_cdf(0.25);
        auto mom = distribution_moment_integration::compute(
            [this](double x) { return log_pdf(x); }, minimum(), maximum(), center, scale);
        u_[0] = mom[0];
        u_[1] = mom[1];
        u_[2] = mom[2];
        u_[3] = mom[3];
        moments_computed_ = true;
    }

    // Nelder-Mead MLE. Mirrors C# MLE() method.
    std::vector<double> mle(const std::vector<double>& sample) const {
        int Np = number_of_parameters();

        std::vector<double> initials, lowers, uppers;
        get_parameter_constraints(sample, initials, lowers, uppers);

        // Nelder-Mead on total log-likelihood over all component parameters.
        auto log_lh_fn = [this, &sample](const std::vector<double>& x) -> double {
            auto dist_clone = static_cast<CompetingRisks*>(this->clone().release());
            std::unique_ptr<CompetingRisks> dc(dist_clone);
            dc->set_parameters(x);
            double lh = dc->log_likelihood(sample);
            if (std::isnan(lh) || std::isinf(lh)) return -std::numeric_limits<double>::infinity();
            return lh;
        };
        math::optimization::NelderMead solver(log_lh_fn, Np, initials, lowers, uppers);
        solver.maximize();
        return solver.best_parameters();
    }
};

}  // namespace corehydro::numerics::distributions
