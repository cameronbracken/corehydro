// Regression tests for v0.1.6 PR 2: Missed Numerics v2.3.0 baseline-drift
// distribution parity fixes across CompetingRisks, Mixture, DistributionNumerics,
// UnivariateDistributionBase, KernelDensity, DistributionSnapshot, and
// inverse_cdf() parameter-validity guards.
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/distribution_snapshot.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/deterministic.hpp"
#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/gumbel.hpp"
#include "corehydro/numerics/distributions/kernel_density.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/log_normal.hpp"
#include "corehydro/numerics/distributions/log_pearson_type_iii.hpp"
#include "corehydro/numerics/distributions/logistic.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/truncated_distribution.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/distributions/weibull.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
namespace dn = corehydro::numerics::distributions::distribution_numerics;
namespace prob = corehydro::numerics::data::probability;

#define CHECK_THROWS_AS(expr, ExType)                                                     \
    do {                                                                                  \
        bool _threw_expected = false;                                                     \
        try {                                                                             \
            (void)(expr);                                                                 \
        } catch (const ExType&) {                                                         \
            _threw_expected = true;                                                       \
        } catch (...) {                                                                   \
        }                                                                                 \
        if (_threw_expected) {                                                            \
            ::chtest::report_pass();                                                      \
        } else {                                                                          \
            ::chtest::report_fail(__FILE__, __LINE__,                                     \
                                  std::string(#expr) + " did not throw " + #ExType);      \
        }                                                                                 \
    } while (0)

// 1a. CompetingRisks::generate_random_values delegates to generate_random_values_with_dependency
static void test_competing_risks_rng_dependency() {
    std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
    comps.push_back(std::make_unique<Normal>(0.0, 1.0));
    comps.push_back(std::make_unique<Normal>(0.0, 1.0));
    CompetingRisks cr(std::move(comps));

    const auto indep = cr.generate_random_values(50, 42);

    // PerfectlyPositive: min(X1, X2) with identical marginals shares one u -> equals Normal(0, 1).
    cr.set_dependency(prob::DependencyType::PerfectlyPositive);
    const auto pp = cr.generate_random_values(50, 42);
    const auto pp_direct = cr.generate_random_values_with_dependency(50, 42);
    const auto single_normal = Normal(0.0, 1.0).generate_random_values(50, 42);
    CHECK_EQ(pp.size(), 50u);
    bool differs_from_indep = false;
    for (std::size_t i = 0; i < 50; ++i) {
        CHECK_EQ(pp[i], pp_direct[i]);
        CHECK_NEAR(pp[i], single_normal[i], 1e-15);
        if (std::fabs(pp[i] - indep[i]) > 1e-12) differs_from_indep = true;
    }
    CHECK_TRUE(differs_from_indep);

    // CorrelationMatrix: must delegate to Gaussian-copula sampling.
    cr.set_dependency(prob::DependencyType::CorrelationMatrix);
    cr.set_correlation_matrix({{1.0, 0.8}, {0.8, 1.0}});
    const auto corr = cr.generate_random_values(50, 123);
    const auto corr_direct = cr.generate_random_values_with_dependency(50, 123);
    CHECK_EQ(corr.size(), 50u);
    for (std::size_t i = 0; i < 50; ++i) {
        CHECK_EQ(corr[i], corr_direct[i]);
    }

    // PerfectlyNegative: must delegate identically.
    cr.set_dependency(prob::DependencyType::PerfectlyNegative);
    const auto pn = cr.generate_random_values(50, 77);
    const auto pn_direct = cr.generate_random_values_with_dependency(50, 77);
    for (std::size_t i = 0; i < 50; ++i) {
        CHECK_EQ(pn[i], pn_direct[i]);
    }
}

// 1b. CompetingRisks::pdf / log_pdf v2.3.0 parity (support, NaN, Inf, exact log-space, endpoint tail, dependent)
static void test_competing_risks_pdf_and_log_pdf() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Outside support, NaN, +/-Inf
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Weibull>(2.0, 2.0));
        comps.push_back(std::make_unique<Weibull>(3.0, 2.0));
        CompetingRisks cr(std::move(comps));

        CHECK_TRUE(std::isnan(cr.log_pdf(nan)));
        CHECK_TRUE(std::isnan(cr.pdf(nan)));
        CHECK_TRUE(cr.log_pdf(-1.0) == -inf);
        CHECK_EQ(cr.pdf(-1.0), 0.0);
        CHECK_TRUE(cr.log_pdf(inf) == -inf);
        CHECK_EQ(cr.pdf(inf), 0.0);
        CHECK_TRUE(cr.log_pdf(-inf) == -inf);
        CHECK_EQ(cr.pdf(-inf), 0.0);

        // Dependent mode: support-bounded stencil at boundary x = 0 and interior x = 1.
        cr.set_dependency(prob::DependencyType::CorrelationMatrix);
        cr.set_correlation_matrix({{1.0, 0.5}, {0.5, 1.0}});
        CHECK_EQ(cr.pdf(-0.5), 0.0);
        CHECK_TRUE(cr.log_pdf(-0.5) == -inf);
        const double dep_pdf = cr.pdf(1.0);
        const double dep_log_pdf = cr.log_pdf(1.0);
        CHECK_TRUE(std::isfinite(dep_pdf) && dep_pdf > 0.0);
        CHECK_NEAR(std::exp(dep_log_pdf), dep_pdf, 1e-12);
        const double bnd_pdf = cr.pdf(0.0);
        CHECK_TRUE(std::isfinite(bnd_pdf) && bnd_pdf >= 0.0);
    }

    // Exact log-space independent log_pdf in far tail (no -745 floor!)
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        CompetingRisks cr(std::move(comps));
        // For min of two iid N(0,1), f(x) = 2 * phi(x) * S(x)
        // log f(40) = log(2) + log_pdf_N(40) + log_ccdf_N(40) (~ -1600, far below -745).
        const Normal n01(0.0, 1.0);
        const double expected = std::log(2.0) + n01.log_pdf(40.0) + n01.log_ccdf(40.0);
        const double actual = cr.log_pdf(40.0);
        CHECK_TRUE(std::isfinite(actual));
        CHECK_TRUE(actual < -1000.0);
        CHECK_NEAR(actual, expected, 1e-10);
    }

    // IndependentEndpointLogDensity via DistributionEndpointTail:
    // max(Weibull(1, 0.5), Weibull(1, 0.5)) at x = 0:
    // F(x) ~ x^0.5 => F^2(x) ~ x^1 => density limit at 0 is 1 (log_pdf = 0).
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Weibull>(1.0, 0.5));
        comps.push_back(std::make_unique<Weibull>(1.0, 0.5));
        CompetingRisks cr(std::move(comps));
        cr.minimum_of_random_variables = false;
        CHECK_NEAR(cr.log_pdf(0.0), 0.0, 1e-12);
        CHECK_NEAR(cr.pdf(0.0), 1.0, 1e-12);
    }
    // power > 1 -> log_pdf = -Inf, pdf = 0
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Weibull>(1.0, 0.8));
        comps.push_back(std::make_unique<Weibull>(1.0, 0.8));
        CompetingRisks cr(std::move(comps));
        cr.minimum_of_random_variables = false;
        CHECK_TRUE(cr.log_pdf(0.0) == -inf);
        CHECK_EQ(cr.pdf(0.0), 0.0);
    }
    // power < 1 -> log_pdf = +Inf
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Weibull>(1.0, 0.4));
        comps.push_back(std::make_unique<Weibull>(1.0, 0.4));
        CompetingRisks cr(std::move(comps));
        cr.minimum_of_random_variables = false;
        CHECK_TRUE(cr.log_pdf(0.0) == inf);
    }
}

// 1c. CompetingRisks::validate_correlation_matrix and PRNGSeed
static void test_competing_risks_correlation_validation_and_seed() {
    auto make_cr = []() {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(1.0, 1.0));
        CompetingRisks cr(std::move(comps));
        cr.set_dependency(prob::DependencyType::CorrelationMatrix);
        return cr;
    };

    // Missing matrix
    {
        auto cr = make_cr();
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Wrong dimensions
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Non-unit diagonal
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{0.99, 0.2}, {0.2, 1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Out-of-range / NaN entry
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{1.0, 1.2}, {1.2, 1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
        cr.set_correlation_matrix({{1.0, std::numeric_limits<double>::quiet_NaN()},
                                   {std::numeric_limits<double>::quiet_NaN(), 1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Asymmetric matrix
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{1.0, 0.5}, {0.3, 1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Not positive definite (singular 2x2)
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{1.0, 1.0}, {1.0, 1.0}});
        CHECK_THROWS_AS(cr.cdf(0.5), std::invalid_argument);
    }
    // Valid matrix + PRNGSeed preservation through clone
    {
        auto cr = make_cr();
        cr.set_correlation_matrix({{1.0, 0.4}, {0.4, 1.0}});
        CHECK_EQ(cr.prng_seed(), MultivariateNormal::kDefaultMvnuniSeed);
        cr.set_prng_seed(9876);
        CHECK_EQ(cr.prng_seed(), 9876);
        auto cloned = cr.clone();
        auto* cr_clone = dynamic_cast<CompetingRisks*>(cloned.get());
        CHECK_TRUE(cr_clone != nullptr);
        CHECK_EQ(cr_clone->prng_seed(), 9876);
        CHECK_NEAR(cr.cdf(0.5), cr_clone->cdf(0.5), 1e-15);
    }
}

// 1d + 2a. CompetingRisks & Mixture create_empirical_cdf persistence and invalidation
static void test_empirical_cdf_persistence_and_invalidation() {
    // Mixture: create_empirical_cdf persists across inverse_cdf, and all 3 set_parameters invalidate it.
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(8.0, 1.0));
        Mixture mix({0.5, 0.5}, std::move(comps));
        const double exact_q = mix.inverse_cdf(0.25);

        // With Transform::None on probability, linear interpolation of the empirical table
        // differs slightly from the exact Brent root, proving the empirical table stays active.
        mix.probability_transform = data::Transform::None;
        mix.create_empirical_cdf();
        const double emp_q1 = mix.inverse_cdf(0.25);
        const double emp_q2 = mix.inverse_cdf(0.25);
        CHECK_EQ(emp_q1, emp_q2);
        CHECK_TRUE(std::fabs(emp_q1 - exact_q) > 1e-10);
        CHECK_NEAR(emp_q1, exact_q, 1e-2);

        // Overload 1: set_parameters(vector<double>) must invalidate empirical_cdf_created_.
        mix.set_parameters({0.5, 0.5, 0.0, 1.0, 8.0, 1.0});
        CHECK_NEAR(mix.inverse_cdf(0.25), exact_q, 1e-12);

        // Overload 2: set_parameters(weights, parameters) must invalidate empirical_cdf_created_.
        mix.create_empirical_cdf();
        CHECK_TRUE(std::fabs(mix.inverse_cdf(0.25) - exact_q) > 1e-10);
        mix.set_parameters({0.5, 0.5}, {0.0, 1.0, 8.0, 1.0});
        CHECK_NEAR(mix.inverse_cdf(0.25), exact_q, 1e-12);

        // Overload 3: set_parameters_normalized(parameters&) must invalidate empirical_cdf_created_.
        mix.create_empirical_cdf();
        CHECK_TRUE(std::fabs(mix.inverse_cdf(0.25) - exact_q) > 1e-10);
        std::vector<double> norm_params = {0.5, 0.5, 0.0, 1.0, 8.0, 1.0};
        mix.set_parameters_normalized(norm_params);
        CHECK_NEAR(mix.inverse_cdf(0.25), exact_q, 1e-12);
    }

    // CompetingRisks: create_empirical_cdf calls refresh_cached_configuration() cleanly so
    // the next inverse_cdf() uses the empirical table instead of wiping it out.
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(5.0, 1.0));
        CompetingRisks cr(std::move(comps));
        const double exact_q = cr.inverse_cdf(0.25);

        cr.probability_transform = data::Transform::None;
        cr.create_empirical_cdf();
        const double emp_q1 = cr.inverse_cdf(0.25);
        const double emp_q2 = cr.inverse_cdf(0.25);
        CHECK_EQ(emp_q1, emp_q2);
        CHECK_TRUE(std::fabs(emp_q1 - exact_q) > 1e-10);
        CHECK_NEAR(emp_q1, exact_q, 1e-2);

        // Flipping minimum_of_random_variables invalidates the snapshot and empirical cache.
        cr.minimum_of_random_variables = false;
        const double max_q = cr.inverse_cdf(0.25);
        CHECK_TRUE(max_q > 3.0);
    }
}

// 2b. Mixture inverse_cdf NaN/invalid guards, zero-inflated hurdle RNG, and log_interval_probability
static void test_mixture_hurdle_rng_and_intervals() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // NaN probability throws
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(2.0, 1.0));
        Mixture mix({0.5, 0.5}, std::move(comps));
        CHECK_THROWS_AS(mix.inverse_cdf(nan), std::out_of_range);
        CHECK_THROWS_AS(mix.inverse_cdf(-0.1), std::out_of_range);
        CHECK_THROWS_AS(mix.inverse_cdf(1.1), std::out_of_range);

        // Invalid weights throw
        mix.set_parameters({0.2, 0.2, 0.0, 1.0, 2.0, 1.0});
        CHECK_TRUE(!mix.parameters_valid());
        CHECK_THROWS_AS(mix.inverse_cdf(0.5), std::out_of_range);
    }

    // Zero-inflated hurdle RNG: Normal(0, 1) conditioned on > 0 must NEVER draw negative values.
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(2.0, 1.0));
        Mixture mix({0.5, 0.5}, std::move(comps));
        mix.set_is_zero_inflated(true);
        mix.set_zero_weight(0.3);

        const auto draws = mix.generate_random_values(500, 42);
        int zero_count = 0;
        for (double v : draws) {
            CHECK_TRUE(std::isfinite(v));
            CHECK_TRUE(v >= 0.0);
            if (v == 0.0) ++zero_count;
        }
        CHECK_TRUE(zero_count > 100 && zero_count < 200);

        // Deterministic seeded reproducibility
        const auto draws2 = mix.generate_random_values(500, 42);
        for (std::size_t i = 0; i < draws.size(); ++i) CHECK_EQ(draws[i], draws2[i]);

        // LogIntervalProbability / log_likelihood_intervals hurdle atom convention on (lower, upper]
        CHECK_NEAR(mix.log_likelihood_intervals(-1.0, 0.0), std::log(0.3), 1e-12);
        CHECK_TRUE(mix.log_likelihood_intervals(-2.0, -1.0) == -inf);

        // (0, 1] excludes zero atom
        const Normal n0(0.0, 1.0);
        const Normal n2(2.0, 1.0);
        const double expected_pos = dn::log_sum(
            std::log(0.35) + n0.log_likelihood_intervals(0.0, 1.0) - n0.log_ccdf(0.0),
            std::log(0.35) + n2.log_likelihood_intervals(0.0, 1.0) - n2.log_ccdf(0.0));
        CHECK_NEAR(mix.log_likelihood_intervals(0.0, 1.0), expected_pos, 1e-12);
        CHECK_NEAR(mix.log_interval_probability(0.0, 1.0), expected_pos, 1e-12);

        // (-1, 1] includes zero atom + (0, 1]
        const double expected_straddle = dn::log_sum(std::log(0.3), expected_pos);
        CHECK_NEAR(mix.log_likelihood_intervals(-1.0, 1.0), expected_straddle, 1e-12);
    }

    // Weight-sum rounding routed to lastActiveComponent (never emits spurious 0.0)
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(100.0, 1.0));
        comps.push_back(std::make_unique<Normal>(100.0, 1.0));
        comps.push_back(std::make_unique<Normal>(100.0, 1.0));
        Mixture mix({0.333333333, 0.333333333, 0.333333333}, std::move(comps));
        const auto draws = mix.generate_random_values(200, 7);
        for (double v : draws) CHECK_TRUE(v > 50.0);
    }
}

// 3a. distribution_numerics::log_abs_determinant (column equilibration, underflow, Bareiss)
static void test_log_abs_determinant_equilibration_and_bareiss() {
    const double inf = std::numeric_limits<double>::infinity();
    int sign = 0;

    // Ill-scaled columns: det = 1e-200 * 2e200 - 1e200 * 1e-200 = 1.0
    {
        math::linalg::Matrix2D m = {{1e-200, 1e200}, {1e-200, 2e200}};
        const double log_det = dn::log_abs_determinant(m, sign);
        CHECK_EQ(sign, 1);
        CHECK_NEAR(log_det, 0.0, 1e-12);
    }

    // Row equilibration underflow: a[0][1] = 1e-300 / 1e300 underflows to 0 -> triggers Bareiss.
    // Exact det = 1e300 * 1e-300 - 1e-300 * 1e-300 = 1 - 1e-600 => log(|det|) = 0, sign = +1.
    {
        math::linalg::Matrix2D m = {{1e300, 1e-300}, {1e-300, 1e-300}};
        const double log_det = dn::log_abs_determinant(m, sign);
        CHECK_EQ(sign, 1);
        CHECK_NEAR(log_det, 0.0, 1e-12);
    }

    // Exactly singular 3x3 matrix (rank 2) -> Bareiss detects exact singularity.
    {
        math::linalg::Matrix2D m = {
            {1.0, 2.0, 3.0},
            {4.0, 5.0, 6.0},
            {7.0, 8.0, 9.0}};
        const double log_det = dn::log_abs_determinant(m, sign);
        CHECK_EQ(sign, 0);
        CHECK_TRUE(log_det == -inf);
    }

    // Near-singular (non-singular) 3x3 with small pivot < 1e-10 -> Bareiss preserves exact tiny det.
    // det([[1, 0, 0], [1, 1, 1], [1, 1, 1 + 2^-45]]) = 2^-45
    {
        const double eps = std::ldexp(1.0, -45);
        math::linalg::Matrix2D m = {
            {1.0, 0.0, 0.0},
            {1.0, 1.0, 1.0},
            {1.0, 1.0, 1.0 + eps}};
        const double log_det = dn::log_abs_determinant(m, sign);
        CHECK_EQ(sign, 1);
        CHECK_NEAR(log_det, -45.0 * std::log(2.0), 1e-12);
    }

    // Negative determinant through Bareiss (swapped rows)
    {
        const double eps = std::ldexp(1.0, -45);
        math::linalg::Matrix2D m = {
            {1.0, 0.0, 0.0},
            {1.0, 1.0, 1.0 + eps},
            {1.0, 1.0, 1.0}};
        const double log_det = dn::log_abs_determinant(m, sign);
        CHECK_EQ(sign, -1);
        CHECK_NEAR(log_det, -45.0 * std::log(2.0), 1e-12);
    }

    // NaN entry throws
    {
        math::linalg::Matrix2D m = {{1.0, std::numeric_limits<double>::quiet_NaN()}, {0.0, 1.0}};
        CHECK_THROWS_AS(dn::log_abs_determinant(m, sign), std::runtime_error);
    }
}

// 3b + 4. is_continuous & log_likelihood_intervals far-tail fallback for Mixture/CompetingRisks/Truncated
static void test_is_continuous_and_interval_fallback() {
    // Continuous Mixture
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(2.0, 1.0));
        Mixture mix({0.4, 0.6}, std::move(comps));
        CHECK_TRUE(mix.is_continuous());
        CHECK_TRUE(dn::is_continuous(mix));

        // Far-tail interval where standard CDF subtraction would collapse
        const double far_ll = mix.log_likelihood_intervals(35.0, 36.0);
        CHECK_TRUE(std::isfinite(far_ll) && far_ll < -500.0);

        // Truncated continuous mixture is continuous
        TruncatedDistribution trunc_mix(mix, -10.0, 10.0);
        CHECK_TRUE(trunc_mix.is_continuous());

        // Zero-inflated mixture is NOT continuous
        mix.set_is_zero_inflated(true);
        mix.set_zero_weight(0.2);
        CHECK_TRUE(!mix.is_continuous());
        TruncatedDistribution trunc_zi(mix, 0.0, 10.0);
        CHECK_TRUE(!trunc_zi.is_continuous());
    }

    // Mixture with Deterministic component is NOT continuous
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Deterministic>(5.0));
        Mixture mix({0.5, 0.5}, std::move(comps));
        CHECK_TRUE(!mix.is_continuous());
    }

    // Continuous CompetingRisks -> is_continuous() == true and far-tail Gauss-Legendre fallback works
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(1.0, 1.0));
        CompetingRisks cr(std::move(comps));
        CHECK_TRUE(cr.is_continuous());
        CHECK_TRUE(dn::is_continuous(cr));

        // On (1e-17, 2e-17], both log_cdf and log_ccdf collapse to identical values,
        // so log_likelihood_intervals MUST invoke collapsed_continuous_log_interval().
        CHECK_EQ(cr.log_cdf(1e-17), cr.log_cdf(2e-17));
        CHECK_EQ(cr.log_ccdf(1e-17), cr.log_ccdf(2e-17));
        const double collapsed = cr.log_likelihood_intervals(1e-17, 2e-17);
        CHECK_TRUE(std::isfinite(collapsed));
        CHECK_NEAR(collapsed, cr.log_pdf(1.5e-17) + std::log(1e-17), 1e-10);
    }

    // CompetingRisks with Deterministic component is NOT continuous
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Deterministic>(5.0));
        CompetingRisks cr(std::move(comps));
        CHECK_TRUE(!cr.is_continuous());
    }
}

// 5. KernelDensity::bandwidth_rule for N = 2, 3
static void test_kernel_density_small_n_bandwidth() {
    // N = 3: sample {1000, 1001, 1002} has sample sd = 1.0.
    KernelDensity kd3({1000.0, 1001.0, 1002.0});
    const double expected3 = 1.0 * std::pow(4.0 / (3.0 * 3.0), 0.2);
    CHECK_NEAR(kd3.bandwidth(), expected3, 1e-12);

    // N = 2: sample {1000, 1002} has sample sd = sqrt(2).
    KernelDensity kd2({1000.0, 1002.0});
    const double expected2 = std::sqrt(2.0) * std::pow(4.0 / (3.0 * 2.0), 0.2);
    CHECK_NEAR(kd2.bandwidth(), expected2, 1e-12);
}

// 6. DistributionSnapshot full state capture
static void test_distribution_snapshot_full_state() {
    // CompetingRisks: minimum_of_random_variables flip invalidates snapshot AND cached moments
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        CompetingRisks cr(std::move(comps));

        const auto snap1 = DistributionSnapshot::try_capture(&cr);
        CHECK_TRUE(snap1.has_value());
        CHECK_TRUE(snap1->matches(&cr));
        const double mean_min = cr.mean();
        CHECK_TRUE(mean_min < -0.5);

        cr.minimum_of_random_variables = false;
        CHECK_TRUE(!snap1->matches(&cr));
        const double mean_max = cr.mean();
        CHECK_TRUE(mean_max > 0.5);
        CHECK_NEAR(mean_min, -mean_max, 1e-6);

        // PRNGSeed change invalidates snapshot
        const auto snap2 = DistributionSnapshot::try_capture(&cr);
        CHECK_TRUE(snap2->matches(&cr));
        cr.set_prng_seed(54321);
        CHECK_TRUE(!snap2->matches(&cr));

        // Dependency and correlation matrix changes invalidate snapshot
        const auto snap3 = DistributionSnapshot::try_capture(&cr);
        cr.set_dependency(prob::DependencyType::CorrelationMatrix);
        CHECK_TRUE(!snap3->matches(&cr));
        cr.set_correlation_matrix({{1.0, 0.2}, {0.2, 1.0}});
        const auto snap4 = DistributionSnapshot::try_capture(&cr);
        CHECK_TRUE(snap4->matches(&cr));
        cr.set_correlation_matrix({{1.0, 0.6}, {0.6, 1.0}});
        CHECK_TRUE(!snap4->matches(&cr));
    }

    // LogNormal / LogPearsonTypeIII base change invalidates snapshot
    {
        LogNormal ln(2.0, 0.5);
        const auto snap = DistributionSnapshot::try_capture(&ln);
        CHECK_TRUE(snap.has_value() && snap->matches(&ln));
        ln.set_base(std::exp(1.0));
        CHECK_TRUE(!snap->matches(&ln));

        LogPearsonTypeIII lp3(2.0, 0.5, 0.3);
        const auto snap_lp3 = DistributionSnapshot::try_capture(&lp3);
        CHECK_TRUE(snap_lp3.has_value() && snap_lp3->matches(&lp3));
        lp3.set_base(std::exp(1.0));
        CHECK_TRUE(!snap_lp3->matches(&lp3));
    }

    // Mixture transforms & zero-inflation invalidation
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(1.0, 1.0));
        comps.push_back(std::make_unique<Normal>(3.0, 1.0));
        Mixture mix({0.5, 0.5}, std::move(comps));
        const auto snap = DistributionSnapshot::try_capture(&mix);
        CHECK_TRUE(snap->matches(&mix));
        mix.x_transform = data::Transform::Logarithmic;
        CHECK_TRUE(!snap->matches(&mix));

        const auto snap2 = DistributionSnapshot::try_capture(&mix);
        mix.set_is_zero_inflated(true);
        CHECK_TRUE(!snap2->matches(&mix));
    }

    // TruncatedDistribution distinguishes itself from bare base and tracks base non-param state
    {
        LogNormal ln(2.0, 0.5);
        TruncatedDistribution td(ln, 1.0, 1000.0);
        const auto snap_td = DistributionSnapshot::try_capture(&td);
        CHECK_TRUE(snap_td.has_value() && snap_td->matches(&td));
        CHECK_TRUE(!snap_td->matches(&ln));

        // Mutating base's logarithm base invalidates TruncatedDistribution's cached state
        const double cdf_base10 = td.cdf(100.0);
        dynamic_cast<LogNormal&>(td.base_distribution()).set_base(std::exp(1.0));
        CHECK_TRUE(!snap_td->matches(&td));
        const double cdf_base_e = td.cdf(100.0);
        CHECK_TRUE(std::fabs(cdf_base10 - cdf_base_e) > 1e-3);
    }
}

// 7. All 7 inverse_cdf() invalid-parameter throws
static void test_all_seven_inverse_cdf_invalid_parameter_guards() {
    // 1. Exponential (scale <= 0)
    {
        Exponential d(0.0, -1.0);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
    }
    // 2. GeneralizedLogistic (scale <= 0; throws even at 0.0 / 0.5 / 1.0 per C# order)
    {
        GeneralizedLogistic d(0.0, -1.0, 0.1);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
        CHECK_THROWS_AS(d.inverse_cdf(0.0), std::out_of_range);
        CHECK_THROWS_AS(d.inverse_cdf(1.0), std::out_of_range);
    }
    // 3. Gumbel (scale <= 0)
    {
        Gumbel d(0.0, -1.0);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
    }
    // 4. LnNormal (mean <= 0)
    {
        LnNormal d(-5.0, 1.0);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
    }
    // 5. LogNormal (sigma <= 0)
    {
        LogNormal d(1.0, -0.5);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
    }
    // 6. Logistic (scale <= 0)
    {
        Logistic d(0.0, -1.0);
        CHECK_TRUE(!d.parameters_valid());
        CHECK_THROWS_AS(d.inverse_cdf(0.5), std::out_of_range);
    }
    // 7. CompetingRisks (invalid component + NaN probability)
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> comps;
        comps.push_back(std::make_unique<Normal>(0.0, 1.0));
        comps.push_back(std::make_unique<Exponential>(0.0, -1.0));
        CompetingRisks cr(std::move(comps));
        CHECK_TRUE(!cr.parameters_valid());
        CHECK_THROWS_AS(cr.inverse_cdf(0.5), std::out_of_range);
        CHECK_THROWS_AS(cr.inverse_cdf(std::numeric_limits<double>::quiet_NaN()),
                        std::out_of_range);
    }
}

int main() {
    test_competing_risks_rng_dependency();
    test_competing_risks_pdf_and_log_pdf();
    test_competing_risks_correlation_validation_and_seed();
    test_empirical_cdf_persistence_and_invalidation();
    test_mixture_hurdle_rng_and_intervals();
    test_log_abs_determinant_equilibration_and_bareiss();
    test_is_continuous_and_interval_fallback();
    test_kernel_density_small_n_bandwidth();
    test_distribution_snapshot_full_state();
    test_all_seven_inverse_cdf_invalid_parameter_guards();
    return chtest::summary("test_v016_dist_parity");
}
