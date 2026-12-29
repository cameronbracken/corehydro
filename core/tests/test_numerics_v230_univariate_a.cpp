// Comprehensive unit & oracle test suite for Numerics v2.3.0 (f97fb00) Wave 3A:
// Base headers, UncertaintyAnalysisResults, BootstrapAnalysis, and the first 26
// concrete univariate distributions.
//
// Reference values are curated directly from upstream/Numerics/Test_Numerics/Distributions/Univariate/
// @ f97fb00 (SciPy / mpmath / exact-rational / R lmomco oracles).

#include "check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/distributions/base/distribution_mode_search.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/distribution_snapshot.hpp"
#include "corehydro/numerics/distributions/base/gamma_distribution_numerics.hpp"
#include "corehydro/numerics/distributions/base/i_fixed_parameter_estimation.hpp"
#include "corehydro/numerics/distributions/base/kappa_expected_information.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_base.hpp"
#include "corehydro/numerics/distributions/base/univariate_distribution_factory.hpp"
#include "corehydro/numerics/distributions/bernoulli.hpp"
#include "corehydro/numerics/distributions/beta_distribution.hpp"
#include "corehydro/numerics/distributions/binomial.hpp"
#include "corehydro/numerics/distributions/cauchy.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/deterministic.hpp"
#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_beta.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/generalized_normal.hpp"
#include "corehydro/numerics/distributions/generalized_pareto.hpp"
#include "corehydro/numerics/distributions/geometric.hpp"
#include "corehydro/numerics/distributions/gumbel.hpp"
#include "corehydro/numerics/distributions/inverse_chi_squared.hpp"
#include "corehydro/numerics/distributions/inverse_gamma.hpp"
#include "corehydro/numerics/distributions/kappa_four.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/log_normal.hpp"
#include "corehydro/numerics/distributions/logistic.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/pareto.hpp"
#include "corehydro/numerics/distributions/poisson.hpp"
#include "corehydro/numerics/distributions/rayleigh.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/uncertainty_analysis_results.hpp"
#include "corehydro/numerics/distributions/weibull.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/math/special/erf.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
namespace special = corehydro::numerics::math::special;
namespace rf = corehydro::numerics::math::rootfinding;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kDenormMin = std::numeric_limits<double>::denorm_min();

std::int64_t double_to_bits(double v) {
    std::int64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    return bits;
}

double bits_to_double(std::uint64_t u) {
    double v = 0.0;
    std::memcpy(&v, &u, sizeof(double));
    return v;
}

std::int64_t ulp_distance(double a, double b) {
    if (a == b) return 0;
    auto to_ordered = [](double x) -> std::int64_t {
        std::int64_t bits = double_to_bits(x);
        return bits < 0 ? (std::numeric_limits<std::int64_t>::min() - bits) : bits;
    };
    const std::int64_t oa = to_ordered(a);
    const std::int64_t ob = to_ordered(b);
    return oa > ob ? (oa - ob) : (ob - oa);
}

#define check_bitwise(actual, expected)                                                  \
    do {                                                                                 \
        const double _ba = (actual);                                                     \
        const double _be = (expected);                                                   \
        if (double_to_bits(_ba) == double_to_bits(_be)) {                                \
            ::chtest::report_pass();                                                     \
        } else {                                                                         \
            char _buf[256];                                                              \
            std::snprintf(_buf, sizeof(_buf), "%s (%.17g) != %s (%.17g) [ulp=%lld]",     \
                          #actual, _ba, #expected, _be,                                  \
                          static_cast<long long>(ulp_distance(_ba, _be)));               \
            ::chtest::report_fail(__FILE__, __LINE__, _buf);                             \
        }                                                                                \
    } while (0)

void check_bitwise_vec(const std::vector<double>& actual, const std::vector<double>& expected) {
    CHECK_EQ(actual.size(), expected.size());
    const std::size_t n = std::min(actual.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        CHECK_EQ(double_to_bits(actual[i]), double_to_bits(expected[i]));
    }
}

void check_moments(const std::array<double, 4>& expected, const std::vector<double>& actual,
                   double tol) {
    CHECK_EQ(actual.size(), std::size_t{4});
    for (std::size_t k = 0; k < 4; ++k) {
        CHECK_NEAR(actual[k], expected[k], tol * std::max(1.0, std::fabs(expected[k])));
    }
}

// Non-IEstimation IBootstrappable stub used to test BootstrapAnalysis::require_estimation.
class NonEstimatableBootstrappable final : public UnivariateDistributionBase,
                                           public IBootstrappable {
   public:
    explicit NonEstimatableBootstrappable(double loc = 0.0) : loc_(loc) {
        parameters_valid_ = std::isfinite(loc_);
    }
    UnivariateDistributionType type() const override {
        return UnivariateDistributionType::Deterministic;
    }
    int number_of_parameters() const override { return 1; }
    std::vector<double> get_parameters() const override { return {loc_}; }
    void set_parameters(const std::vector<double>& p) override {
        if (p.size() != 1) throw std::invalid_argument("1 param");
        loc_ = p[0];
        parameters_valid_ = std::isfinite(loc_);
    }
    double mean() const override { return loc_; }
    double standard_deviation() const override { return 1.0; }
    double skewness() const override { return 0.0; }
    double kurtosis() const override { return 3.0; }
    double minimum() const override { return -kInf; }
    double maximum() const override { return kInf; }
    double median() const override { return loc_; }
    double mode() const override { return loc_; }
    double pdf(double x) const override { return Normal(loc_, 1.0).pdf(x); }
    double cdf(double x) const override { return Normal(loc_, 1.0).cdf(x); }
    double inverse_cdf(double p) const override { return Normal(loc_, 1.0).inverse_cdf(p); }
    std::unique_ptr<UnivariateDistributionBase> clone() const override {
        return std::make_unique<NonEstimatableBootstrappable>(loc_);
    }
    std::unique_ptr<UnivariateDistributionBase> bootstrap(ParameterEstimationMethod, int,
                                                          int = -1) const override {
        return clone();
    }

   private:
    double loc_;
};

// Closed-form erf-based truncated Normal moments (mirrors Test_Normal.cs).
std::array<double, 4> erf_conditional_moments(double mu, double sigma, double a, double b) {
    const double alpha = (a - mu) / sigma;
    const double beta = (b - mu) / sigma;
    const double phi_a_cdf = 0.5 * (1.0 + special::erf::function(alpha / kSqrt2));
    const double phi_b_cdf = 0.5 * (1.0 + special::erf::function(beta / kSqrt2));
    const double Z = phi_b_cdf - phi_a_cdf;
    const double phi_a = std::exp(-0.5 * alpha * alpha) / kSqrt2PI;
    const double phi_b = std::exp(-0.5 * beta * beta) / kSqrt2PI;
    const double lam = (phi_a - phi_b) / Z;
    const double del = (alpha * phi_a - beta * phi_b) / Z;
    const double tau = ((alpha * alpha + 2.0) * phi_a - (beta * beta + 2.0) * phi_b) / Z;
    const double kap =
        (alpha * alpha * alpha * phi_a - beta * beta * beta * phi_b) / Z;
    return {mu + sigma * lam, sigma * sigma * (1.0 + del), sigma * sigma * sigma * tau,
            sigma * sigma * sigma * sigma * (3.0 + kap + 3.0 * del)};
}

// ============================================================================
// 1. Base headers: DistributionModeSearch, MinModeMaxConstraints,
//    UnivariateDistributionBase (list overloads, inverse_ccdf, parameter_set_quantiles)
// ============================================================================

void test_distribution_mode_search() {
    // Unimodal smooth density: Normal(2.3, 0.7) over [-2, 7]
    {
        Normal n(2.3, 0.7);
        const double lower = -2.0;
        const double upper = 7.0;
        const int count = 65;
        std::vector<double> grid(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const double x = lower + (upper - lower) * static_cast<double>(i) / (count - 1);
            grid[static_cast<std::size_t>(i)] = n.pdf(x);
        }
        const double mode =
            distribution_numerics::grid_mode([&](double x) { return n.pdf(x); }, lower, upper,
                                             grid, false);
        CHECK_NEAR(mode, 2.3, 1e-6);
    }

    // Multimodal density where a narrower taller peak sits between coarse grid points.
    {
        auto pdf = [](double x) {
            const double d1 = x - 0.0;
            const double d2 = (x - 6.07) / 0.12;
            return 0.95 * std::exp(-0.5 * d1 * d1) + 1.05 * std::exp(-0.5 * d2 * d2);
        };
        const double lower = -2.0;
        const double upper = 8.0;
        const int count = 51;  // step = 0.2 -> grid hits 0.0 exactly, brackets 6.07 at [6.0, 6.2]
        std::vector<double> grid(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const double x = lower + (upper - lower) * static_cast<double>(i) / (count - 1);
            grid[static_cast<std::size_t>(i)] = pdf(x);
        }
        const double mode =
            distribution_numerics::grid_mode(pdf, lower, upper, grid, false);
        CHECK_NEAR(mode, 6.07, 1e-6);

        // exact_grid = true reuses grid_density[i] without calling pdf(x_grid) and gives same mode.
        const double mode_exact =
            distribution_numerics::grid_mode(pdf, lower, upper, grid, true);
        CHECK_NEAR(mode_exact, 6.07, 1e-6);
    }

    // Boundary peak: Exponential(0.0, 1.0) on [0, 10]
    {
        Exponential e(0.0, 1.0);
        const int count = 41;
        std::vector<double> grid(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            grid[static_cast<std::size_t>(i)] = e.pdf(10.0 * i / (count - 1));
        }
        const double mode =
            distribution_numerics::grid_mode([&](double x) { return e.pdf(x); }, 0.0, 10.0, grid,
                                             false);
        CHECK_NEAR(mode, 0.0, 1e-6);
    }

    // No valid grid peaks (all NaN) falls back to midpoint.
    CHECK_NEAR(distribution_numerics::grid_mode([](double) { return 1.0; }, 2.0, 6.0,
                                                {kNaN, kNaN, kNaN}, false),
               4.0, 1e-15);
}

void test_min_mode_max_constraints() {
    // Triangular moment mode: 3 * mean - min - max
    auto mid_mode = [](double mean_val, double min_val, double max_val) {
        return 3.0 * mean_val - min_val - max_val;
    };

    // Normal positive sample -> legacy constraints (-10^(ceil(log10|min|)+1), ..., 10^(ceil(log10|max|)+1)).
    {
        std::vector<double> s = {10.0, 12.0, 15.0, 18.0, 20.0};
        auto [start, lb, ub] = distribution_numerics::min_mode_max_constraints(s, mid_mode);
        CHECK_EQ(start.size(), std::size_t{3});
        CHECK_EQ(lb.size(), std::size_t{3});
        CHECK_EQ(ub.size(), std::size_t{3});
        CHECK_TRUE(lb[0] < start[0] && start[0] <= ub[0]);
        CHECK_TRUE(lb[1] <= start[1] && start[1] <= ub[1]);
        CHECK_TRUE(lb[2] <= start[2] && start[2] < ub[2]);
        CHECK_EQ(ub[0], 10.0);
        CHECK_EQ(lb[2], 20.0);
        CHECK_EQ(lb[0], -100.0);
        CHECK_EQ(ub[2], 1000.0);
    }

    // Sample with min == 0 -> legacy gives lower[0] = -0 == upper[0], so robust fallback kicks in.
    {
        std::vector<double> s = {0.0, 1.0, 2.0, 8.0};
        auto [start, lb, ub] = distribution_numerics::min_mode_max_constraints(s, mid_mode);
        CHECK_TRUE(std::isfinite(start[0]) && std::isfinite(start[1]) && std::isfinite(start[2]));
        CHECK_TRUE(lb[0] < start[0] && start[0] <= ub[0]);
        CHECK_TRUE(lb[1] <= start[1] && start[1] <= ub[1]);
        CHECK_TRUE(lb[2] <= start[2] && start[2] < ub[2]);
        CHECK_EQ(lb[0], -100.0);
        CHECK_EQ(ub[2], 100.0);
    }

    // Sample where moment mode falls outside [min, max] -> robust fallback clamps mode into [min, max].
    {
        std::vector<double> s = {0.0, 0.0, 0.0, 0.0, 10.0};  // mean = 2 -> 3*2 - 0 - 10 = -4 < 0
        auto [start, lb, ub] = distribution_numerics::min_mode_max_constraints(s, mid_mode);
        CHECK_EQ(start[1], 0.0);
        CHECK_TRUE(lb[0] < 0.0 && ub[2] > 10.0);
    }
}

void test_base_list_overloads_and_parameter_set_quantiles() {
    // SciPy list-form oracles from Test_UnivariateListOverloads.cs
    {
        GeneralizedExtremeValue gev(100.0, 20.0, 0.1);
        auto ccdf = gev.ccdf(std::vector<double>{-5.0, 0.0, 10.0, 50.0, 200.0});
        std::vector<double> exp_ccdf = {1.0, 1.0, 1.0, 0.9999097769613546,
                                        0.0009760858180243385};
        for (std::size_t i = 0; i < exp_ccdf.size(); ++i)
            CHECK_NEAR(ccdf[i], exp_ccdf[i], 1e-12 * exp_ccdf[i]);

        auto log_ccdf = gev.log_ccdf(std::vector<double>{50.0, 100.0, 150.0, 300.0});
        std::vector<double> exp_lccdf = {-9.022710898854306e-5, -0.45867514538708193,
                                         -2.9048453515334502};
        for (std::size_t i = 0; i < 3; ++i)
            CHECK_NEAR(log_ccdf[i], exp_lccdf[i], 1e-12 * std::fabs(exp_lccdf[i]));
        CHECK_TRUE(std::isinf(log_ccdf[3]) && log_ccdf[3] < 0.0);

        auto log_cdf = gev.log_cdf(std::vector<double>{50.0, 100.0, 150.0, 300.0});
        std::vector<double> exp_lcdf = {-9.313225746154785, -1.0, -0.056313514709472684, 0.0};
        for (std::size_t i = 0; i < 4; ++i)
            CHECK_NEAR(log_cdf[i], exp_lcdf[i],
                       1e-12 * std::max(1.0, std::fabs(exp_lcdf[i])));

        GeneralizedPareto gpa(0.0, 10.0, -0.1);
        auto gpa_ccdf = gpa.ccdf(std::vector<double>{0.0, 5.0, 20.0, 60.0});
        std::vector<double> exp_gpa = {1.0, 0.6139132535407594, 0.1615055828898457,
                                       0.009094947017729279};
        for (std::size_t i = 0; i < 4; ++i)
            CHECK_NEAR(gpa_ccdf[i], exp_gpa[i], 1e-12 * exp_gpa[i]);

        Normal norm(0.0, 1.0);
        auto log_pdf = norm.log_pdf(std::vector<double>{-30.0, 0.0, 1.5, 40.0});
        std::vector<double> exp_lpdf = {-450.91893853320465, -0.9189385332046727,
                                        -2.0439385332046727, -800.9189385332047};
        for (std::size_t i = 0; i < 4; ++i)
            CHECK_NEAR(log_pdf[i], exp_lpdf[i], 1e-12 * std::fabs(exp_lpdf[i]));

        // Empty lists return empty; invalid parameters throw.
        CHECK_TRUE(norm.ccdf(std::vector<double>{}).empty());
        CHECK_TRUE(norm.log_pdf(std::vector<double>{}).empty());
        CHECK_TRUE(norm.log_cdf(std::vector<double>{}).empty());
        CHECK_TRUE(norm.log_ccdf(std::vector<double>{}).empty());
        CHECK_TRUE(norm.inverse_ccdf(std::vector<double>{}).empty());

        GeneralizedExtremeValue bad_gev(100.0, -1.0, 0.1);
        CHECK_THROWS(bad_gev.ccdf(std::vector<double>{150.0}));
        CHECK_THROWS(bad_gev.log_ccdf(std::vector<double>{150.0}));
    }

    // ParameterSetQuantiles: Normal (with sigma==0 invalid row), GEV (override), KappaFour
    {
        std::vector<double> probs = {0.01, 0.1, 0.5, 0.9, 0.99};

        Normal norm(10.0, 2.0);
        std::vector<std::vector<double>> n_rows = {
            {0.0, 1.0}, {10.0, 2.5}, {5.0, 0.0}, {5.0, -1.0}, {kNaN, 1.0}};
        std::vector<bool> valid;
        auto q = norm.parameter_set_quantiles(n_rows, probs, valid);
        CHECK_EQ(valid.size(), std::size_t{5});
        CHECK_TRUE(valid[0] && valid[1] && !valid[2] && !valid[3] && !valid[4]);
        CHECK_EQ(norm.mu(), 10.0);
        CHECK_EQ(norm.sigma(), 2.0);
        for (std::size_t j = 0; j < probs.size(); ++j) {
            check_bitwise(q[0][j], Normal(0.0, 1.0).inverse_cdf(probs[j]));
            check_bitwise(q[1][j], Normal(10.0, 2.5).inverse_cdf(probs[j]));
            CHECK_TRUE(std::isnan(q[2][j]));
        }

        // GEV specialized override matches per-row scalar InverseCDF bit for bit.
        GeneralizedExtremeValue gev(100.0, 20.0, 0.1);
        std::vector<std::vector<double>> g_rows = {
            {100.0, 20.0, -0.2}, {50.0, 10.0, 0.0}, {50.0, 10.0, 1e-12},
            {50.0, 10.0, 0.25},  {10.0, -2.0, 0.1}, {10.0, 0.0, 0.1}};
        std::vector<bool> g_valid;
        auto gq = gev.parameter_set_quantiles(g_rows, probs, g_valid);
        CHECK_TRUE(g_valid[0] && g_valid[1] && g_valid[2] && g_valid[3] && !g_valid[4] &&
                   !g_valid[5]);
        for (std::size_t r = 0; r < 4; ++r) {
            GeneralizedExtremeValue row_gev(g_rows[r][0], g_rows[r][1], g_rows[r][2]);
            for (std::size_t j = 0; j < probs.size(); ++j) {
                check_bitwise(gq[r][j], row_gev.inverse_cdf(probs[j]));
            }
        }
        CHECK_EQ(gev.xi(), 100.0);

        // KappaFour with invalid row
        KappaFour k4(100.0, 10.0, 0.1, -0.2);
        std::vector<std::vector<double>> k_rows = {
            {100.0, 10.0, 0.1, -0.2}, {100.0, -10.0, 0.1, 0.2}};
        std::vector<bool> k_valid;
        auto kq = k4.parameter_set_quantiles(k_rows, probs, k_valid);
        CHECK_TRUE(k_valid[0] && !k_valid[1]);
        for (std::size_t j = 0; j < probs.size(); ++j)
            check_bitwise(kq[0][j], k4.inverse_cdf(probs[j]));

        // Empty inputs & wrong column count
        std::vector<bool> empty_valid;
        auto none = norm.parameter_set_quantiles({}, probs, empty_valid);
        CHECK_TRUE(none.empty());
        CHECK_TRUE(empty_valid.empty());

        std::vector<bool> noprobs_valid;
        auto noprobs =
            norm.parameter_set_quantiles({{0.0, 1.0}, {0.0, -1.0}}, {}, noprobs_valid);
        CHECK_EQ(noprobs.size(), std::size_t{2});
        CHECK_TRUE(noprobs[0].empty());
        CHECK_TRUE(noprobs_valid[0] && !noprobs_valid[1]);

        CHECK_THROWS(gev.parameter_set_quantiles({{1.0, 2.0}}, probs, empty_valid));
    }
}

// ============================================================================
// 2. UncertaintyAnalysisResults & BootstrapAnalysis
// ============================================================================

void test_uncertainty_analysis_and_bootstrap() {
    const std::vector<double> probs = {0.001, 0.01, 0.05, 0.1,  0.2,  0.5,
                                       0.8,   0.9,  0.95, 0.99, 0.999};

    // Default ctor leaves metrics NaN.
    {
        UncertaintyAnalysisResults empty;
        CHECK_TRUE(std::isnan(empty.aic));
        CHECK_TRUE(std::isnan(empty.bic));
        CHECK_TRUE(std::isnan(empty.dic));
        CHECK_TRUE(std::isnan(empty.rmse));
        CHECK_TRUE(std::isnan(empty.erl));
    }

    // Continuous 200-member GEV ensemble matches Test_UncertaintyAnalysisResults.cs within 6 ULP
    // and matches BootstrapAnalysis::estimate bit for bit.
    {
        std::vector<GeneralizedExtremeValue> storage;
        storage.reserve(200);
        std::vector<const UnivariateDistributionBase*> ensemble;
        ensemble.reserve(200);
        for (int i = 0; i < 200; ++i) {
            storage.emplace_back(100.0 + 0.25 * i, 20.0 + (i % 7), -0.1 + 0.002 * (i % 11));
        }
        for (const auto& d : storage) ensemble.push_back(&d);

        UncertaintyAnalysisResults results(storage[0], ensemble, probs);
        const std::vector<double> expected = {
            67.76741657334799,  79.37171905272966,  92.21957589160193,  100.28024357759736,
            111.17585685628735, 134.94639370381734, 165.01121449164725, 185.73194847192553,
            206.81303931152775, 259.98118501394435, 350.6624427152344};
        CHECK_EQ(results.mean_curve.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK_TRUE(ulp_distance(results.mean_curve[i], expected[i]) <= 6);
        }

        BootstrapAnalysis boot(Normal(100.0, 20.0), ParameterEstimationMethod::MethodOfMoments, 50,
                               100);
        auto boot_res = boot.estimate(probs, 0.1, &ensemble, false);
        check_bitwise_vec(boot_res.mean_curve, results.mean_curve);
        CHECK_TRUE(std::isnan(boot_res.aic));
        CHECK_TRUE(std::isnan(boot_res.bic));
        CHECK_TRUE(std::isnan(boot_res.dic));
        CHECK_TRUE(std::isnan(boot_res.rmse));
        CHECK_TRUE(std::isnan(boot_res.erl));
    }

    // Discrete 200-member Poisson ensemble: minY = quantiles[0] fix yields 0.8669780960321666 at p=0.05
    // and matches BootstrapAnalysis::estimate bit for bit.
    {
        std::vector<Poisson> storage;
        storage.reserve(200);
        std::vector<const UnivariateDistributionBase*> ensemble;
        ensemble.reserve(200);
        for (int i = 0; i < 200; ++i) {
            storage.emplace_back(3.0 + 4.0 * static_cast<double>(i) / 199.0);
        }
        for (const auto& d : storage) ensemble.push_back(&d);

        Poisson parent(5.0);
        UncertaintyAnalysisResults results(parent, ensemble, probs);
        BootstrapAnalysis boot(Normal(100.0, 20.0), ParameterEstimationMethod::MethodOfMoments, 50,
                               100);
        auto boot_res = boot.estimate(probs, 0.1, &ensemble, false);
        check_bitwise_vec(boot_res.mean_curve, results.mean_curve);
        CHECK_NEAR(results.mean_curve[2], 0.8669780960321666, 1e-12);
        for (std::size_t i = 1; i < probs.size(); ++i)
            CHECK_TRUE(results.mean_curve[i] >= results.mean_curve[i - 1]);
    }

    // Weighted ProcessMeanCurve (mirrors Test_UncertaintyAnalysisWeightedMeanCurve.cs)
    {
        const std::vector<double> wp = {0.01, 0.1, 0.5, 0.9, 0.99, 0.999};
        GeneralizedExtremeValue b0(100.0, 20.0, -0.1);
        GeneralizedExtremeValue b1(110.0, 25.0, 0.0);
        GeneralizedExtremeValue b2(95.0, 15.0, 0.1);
        GeneralizedExtremeValue b3(105.0, 30.0, -0.2);
        std::vector<const UnivariateDistributionBase*> branches = {&b0, &b1, &b2, &b3};

        UncertaintyAnalysisResults unweighted;
        unweighted.process_mean_curve(branches, wp);

        // Uniform weights -> bitwise identical to unweighted.
        for (double c : {1.0, 0.25, 1.0 / 3.0, 7.5}) {
            UncertaintyAnalysisResults weighted;
            weighted.process_mean_curve(branches, wp, std::vector<double>{c, c, c, c});
            check_bitwise_vec(weighted.mean_curve, unweighted.mean_curve);
        }

        // Null member skipped regardless of its weight.
        std::vector<const UnivariateDistributionBase*> with_null = {&b0, nullptr, &b1, &b2};
        UncertaintyAnalysisResults un_null;
        un_null.process_mean_curve(with_null, wp);
        UncertaintyAnalysisResults w_null;
        w_null.process_mean_curve(with_null, wp, std::vector<double>{2.0, 9.0, 2.0, 2.0});
        check_bitwise_vec(w_null.mean_curve, un_null.mean_curve);

        // Integer weights {2, 1} == replicated {a, a, b} bit for bit.
        GeneralizedExtremeValue ga(100.0, 20.0, -0.1);
        GeneralizedExtremeValue gb(120.0, 10.0, 0.05);
        UncertaintyAnalysisResults w_int;
        w_int.process_mean_curve({&ga, &gb}, wp, std::vector<double>{2.0, 1.0});
        UncertaintyAnalysisResults r_int;
        r_int.process_mean_curve({&ga, &ga, &gb}, wp);
        check_bitwise_vec(w_int.mean_curve, r_int.mean_curve);

        // Scaling every weight leaves curve unchanged.
        UncertaintyAnalysisResults w1, w10;
        w1.process_mean_curve(branches, wp, std::vector<double>{0.5, 0.2, 0.2, 0.1});
        w10.process_mean_curve(branches, wp, std::vector<double>{5.0, 2.0, 2.0, 1.0});
        for (std::size_t i = 0; i < wp.size(); ++i)
            CHECK_NEAR(w10.mean_curve[i], w1.mean_curve[i], 1e-12 * std::fabs(w1.mean_curve[i]));

        // Zero weight drops outlier from range and sum.
        GeneralizedExtremeValue outlier(1000.0, 5.0, 0.0);
        UncertaintyAnalysisResults w_out, w_drop;
        w_out.process_mean_curve({&b0, &outlier, &b1, &b2}, wp,
                                 std::vector<double>{0.5, 0.0, 0.3, 0.2});
        w_drop.process_mean_curve({&b0, &b1, &b2}, wp, std::vector<double>{0.5, 0.3, 0.2});
        for (std::size_t i = 0; i < wp.size(); ++i)
            CHECK_NEAR(w_out.mean_curve[i], w_drop.mean_curve[i],
                       1e-12 * std::fabs(w_drop.mean_curve[i]));

        // Single unit weight among zeros == that member alone bitwise.
        UncertaintyAnalysisResults w_one, alone;
        w_one.process_mean_curve(branches, wp, std::vector<double>{0.0, 1.0, 0.0, 0.0});
        alone.process_mean_curve({&b1}, wp);
        check_bitwise_vec(w_one.mean_curve, alone.mean_curve);

        // Invalid weights refused, leaving mean_curve untouched.
        UncertaintyAnalysisResults guard;
        CHECK_THROWS(guard.process_mean_curve(branches, wp, std::vector<double>{1.0, 1.0}));
        CHECK_THROWS(
            guard.process_mean_curve(branches, wp, std::vector<double>{1.0, -1.0, 1.0, 1.0}));
        CHECK_THROWS(
            guard.process_mean_curve(branches, wp, std::vector<double>{1.0, kNaN, 1.0, 1.0}));
        CHECK_THROWS(
            guard.process_mean_curve(branches, wp, std::vector<double>{1.0, kInf, 1.0, 1.0}));
        CHECK_THROWS(
            guard.process_mean_curve(branches, wp, std::vector<double>{0.0, 0.0, 0.0, 0.0}));
        CHECK_THROWS(
            guard.process_mean_curve(branches, {}, std::vector<double>{1.0, 1.0, 1.0, 1.0}));
        const double dmax = std::numeric_limits<double>::max();
        CHECK_THROWS(
            guard.process_mean_curve(branches, wp, std::vector<double>{dmax, dmax, 1.0, 1.0}));
        CHECK_THROWS(guard.process_mean_curve({nullptr, nullptr}, wp,
                                              std::vector<double>{1.0, 2.0}));
        CHECK_THROWS(
            guard.process_mean_curve({&b0, nullptr}, wp, std::vector<double>{0.0, 2.0}));
        CHECK_TRUE(guard.mean_curve.empty());
    }

    // BootstrapAnalysis::require_estimation throws std::logic_error on non-IEstimation stub.
    {
        NonEstimatableBootstrappable stub(3.0);
        BootstrapAnalysis boot(stub, ParameterEstimationMethod::MaximumLikelihood, 12, 100);
        std::vector<double> sample = {2.1, 3.4, 2.8, 4.0, 3.1, 2.5, 3.7, 2.9, 3.3, 2.2, 3.9, 3.0};
        CHECK_THROWS_MSG(boot.bca_quantile_ci(sample, {0.1, 0.5, 0.9}), "IEstimation");
        CHECK_THROWS_MSG(boot.bootstrap_t_quantile_ci({0.1, 0.5, 0.9}), "IEstimation");
    }
}

// ============================================================================
// 3. Normal
// ============================================================================

void test_normal() {
    // Closed-form MLE
    {
        Normal norm;
        auto p = norm.mle({1.0, 2.0, 3.0, 4.0, 5.5});
        CHECK_NEAR(p[0], 3.1, 1e-15);
        CHECK_NEAR(p[1], 1.5620499351813308, 1e-15);

        norm.estimate({1.0, 2.0, 3.0, 4.0, 5.5}, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(norm.mu(), 3.1, 1e-15);
        CHECK_NEAR(norm.sigma(), 1.5620499351813308, 1e-15);

        // Large common offset does not cancel dispersion.
        auto po = norm.mle({1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0, 1e9 + 5.5});
        CHECK_NEAR(po[0], 1000000003.1, 1e-15 * 1e9);
        CHECK_NEAR(po[1], 1.562049935181331, 1e-12);

        // Invalid samples rejected.
        CHECK_THROWS(norm.mle({1.0, 2.0, 3.0}));
        CHECK_THROWS(norm.mle({2.0, 2.0, 2.0, 2.0}));
        CHECK_THROWS(norm.mle({1.0, 2.0, kNaN, 4.0}));
        CHECK_THROWS(norm.mle({1.0, 2.0, kInf, 4.0}));
    }

    // StandardZ endpoints (asymmetric contract matching Normal.cs @ f97fb00)
    {
        CHECK_NEAR(Normal::standard_z(0.0), -38.467405617144346, 1e-12);
        check_bitwise(Normal::standard_z(kDenormMin), Normal::standard_z(0.0));
        CHECK_TRUE(std::isinf(Normal::standard_z(1.0)) && Normal::standard_z(1.0) > 0.0);
        CHECK_NEAR(Normal::standard_z(1.0 - std::pow(2.0, -53)), 8.209536151601387, 1e-12);

        // Static vector overloads
        auto cdfs = Normal::standard_cdf(std::vector<double>{-5.0, 0.0, 5.0});
        CHECK_EQ(cdfs.size(), std::size_t{3});
        for (std::size_t i = 0; i < 3; ++i) {
            const double z = (i == 0 ? -5.0 : i == 1 ? 0.0 : 5.0);
            check_bitwise(cdfs[i], Normal::standard_cdf(z));
        }
        auto zs = Normal::standard_z(std::vector<double>{0.01, 0.5, 0.99});
        CHECK_EQ(zs.size(), std::size_t{3});
        check_bitwise(zs[1], Normal::standard_z(0.5));

        // Far-tail StandardCDF (50-digit mpmath/Decimal exact values)
        CHECK_NEAR(Normal::standard_cdf(-8.0), 6.220960574271785e-16, 1e-29);
        CHECK_NEAR(Normal::standard_cdf(-30.0), 4.90671392714818718e-198,
                   4.90671392714818718e-198 * 1e-15);
    }

    // ConditionalMoments: infinite limits, upper tail, lower tail, invalid intervals, same-bits
    {
        Normal stdn(0.0, 1.0);
        check_moments({-0.7978845608028654, 1.0, -1.5957691216057308, 3.0},
                      stdn.conditional_moments(-kInf, 0.0), 1e-15);
        check_moments({0.7978845608028654, 1.0, 1.5957691216057308, 3.0},
                      stdn.conditional_moments(0.0, kInf), 1e-15);
        check_moments({0.0, 1.0, 0.0, 3.0}, stdn.conditional_moments(-kInf, kInf), 1e-15);
        check_moments({5.1865039671258421156, 26.932519835629210578, 140.03560711239773712,
                       729.11055539761789619},
                      stdn.conditional_moments(5.0, kInf), 1e-13);

        // Upper & lower tails
        check_moments({8.1211889929797971226, 65.967859202478959388, 535.97037693355651102,
                       4355.5936971380993874},
                      stdn.conditional_moments(8.0, 9.0), 1e-13);
        check_moments({30.033259667433607515, 901.99779002300608895, 27090.000220024984343,
                       813604.0043907705208},
                      stdn.conditional_moments(30.0, 31.0), 1e-12);
        check_moments({-8.1211889929797971226, 65.967859202478959388, -535.97037693355651102,
                       4355.5936971380993874},
                      stdn.conditional_moments(-9.0, -8.0), 1e-13);
        check_moments({-30.033259667433607515, 901.99779002300608895, -27090.000220024984343,
                       813604.0043907705208},
                      stdn.conditional_moments(-31.0, -30.0), 1e-12);

        // Invalid intervals return NaN
        for (double m : stdn.conditional_moments(1.0, 1.0)) CHECK_TRUE(std::isnan(m));
        for (double m : stdn.conditional_moments(2.0, -2.0)) CHECK_TRUE(std::isnan(m));

        // Central finite intervals match erf-based expression (0 ULP without FMA, <=2 ULP with FMA).
        for (double mu : {0.0, 3.7, -120.25}) {
            for (double sigma : {1.0, 0.35, 42.0}) {
                const double a = mu - 1.0 * sigma;
                const double b = mu + 2.0 * sigma;
                auto expected = erf_conditional_moments(mu, sigma, a, b);
                auto actual = Normal(mu, sigma).conditional_moments(a, b);
                for (std::size_t k = 0; k < 4; ++k) CHECK_TRUE(ulp_distance(actual[k], expected[k]) <= 2);
            }
        }
    }
}

// ============================================================================
// 4. GeneralizedExtremeValue
// ============================================================================

void test_generalized_extreme_value() {
    // PELGEV + Newton refinement exact root grid (mpmath 50 digits)
    {
        struct Case {
            double t3;
            double k;
        };
        const Case cases[] = {
            {-0.999, 10.949387972183680871}, {-0.99, 7.5831530320736617664},
            {-0.9, 4.1055902133998764511},   {-0.85, 3.4680027529558994851},
            {-0.7, 2.3489840323468421931},   {-0.6, 1.8713722836967761566},
            {-0.8, 3.0084904219595737341},   {-0.5, 1.4946403940688676395},
            {-0.2, 0.68084783782142647358},  {0.0, 0.28377552616996779592},
            {0.1, 0.11189497450865134315},   {0.1699, 3.8904229635559562514e-5},
            {0.3, -0.19281434131450358283},  {0.5, -0.45744624399490275071},
            {0.6, -0.57791882116241275303},  {0.7, -0.69173389648592054131},
            {0.8, -0.79962394689806202906},  {0.95, -0.95167113080354617872},
            {0.999, -0.99904421373046579835}};
        GeneralizedExtremeValue gev;
        for (const auto& c : cases) {
            auto p = gev.parameters_from_linear_moments({0.0, 1.0, c.t3});
            CHECK_NEAR(p[2], c.k, c.t3 < -0.8 ? 4e-14 * c.k : 3e-14);
        }

        // Gumbel limit
        const double t3_gumbel = 0.16992500144231236291;
        auto pg = gev.parameters_from_linear_moments({10.0, 2.0, t3_gumbel});
        CHECK_NEAR(pg[2], 0.0, 1e-14);
        CHECK_NEAR(pg[1], 2.0 / std::log(2.0), 5e-14);
        CHECK_NEAR(pg[0], 10.0 - 0.57721566490153286061 * 2.0 / std::log(2.0), 5e-14);

        // Round-trip via cancellation-free LinearMomentsFromParameters
        struct Rt {
            double xi, alpha, k, l1, l2, t3;
        };
        const Rt rts[] = {
            {1000.0, 200.0, -0.1, 1137.2574042386387111, 153.39836423353711137,
             0.23582477228781528172},
            {10.0, 2.0, 0.3, 10.683528691291485424, 1.1233198171466950048,
             -0.0089961072644468849217},
            {0.0, 1.0, 0.8, 0.085770286274696606868, 0.49555533522784088599,
             -0.25241290490184556669},
            {5.0, 1.5, -0.5, 7.3173615527165480819, 2.2025232711764534254,
             0.53465397595792068585}};
        for (const auto& c : rts) {
            auto lm = gev.linear_moments_from_parameters({c.xi, c.alpha, c.k});
            CHECK_NEAR(lm[0], c.l1, 1e-13 * std::max(1.0, std::fabs(c.l1)));
            CHECK_NEAR(lm[1], c.l2, 1e-13 * c.l2);
            CHECK_NEAR(lm[2], c.t3, 1e-14);
            auto back = gev.parameters_from_linear_moments(lm);
            CHECK_NEAR(back[2], c.k, 1e-13);
            CHECK_NEAR(back[1], c.alpha, 1e-12 * c.alpha);
            CHECK_NEAR(back[0], c.xi, 1e-12 * c.alpha);
        }

        // Invalid L-moments rejected
        CHECK_THROWS(gev.parameters_from_linear_moments({0.0, 1.0}));
        CHECK_THROWS(gev.parameters_from_linear_moments({0.0, 0.0, 0.1}));
        CHECK_THROWS(gev.parameters_from_linear_moments({0.0, -1.0, 0.1}));
        CHECK_THROWS(gev.parameters_from_linear_moments({0.0, 1.0, 1.0}));
        CHECK_THROWS(gev.parameters_from_linear_moments({0.0, 1.0, -1.0}));
        CHECK_THROWS(gev.parameters_from_linear_moments({kNaN, 1.0, 0.1}));
    }

    // SolveForKappa Brent branches + ParametersFromMoments round-trip
    {
        GeneralizedExtremeValue gev;
        const double skews[] = {-2.5, -5.0, -10.0, 4.0, 5.0, 7.0, 9.0};
        const double kappas[] = {1.1585142783230908,   1.7430590358305955,   2.382554224931509,
                                 -0.21549801240424302, -0.23952844567736997, -0.26724241387319125,
                                 -0.2825237373052092};
        for (std::size_t i = 0; i < 7; ++i) {
            const double k = gev.solve_for_kappa(skews[i]);
            CHECK_NEAR(k, kappas[i], 1e-7);
            CHECK_NEAR(GeneralizedExtremeValue(0.0, 1.0, k).skewness(), skews[i],
                       1e-6 * std::fabs(skews[i]));
        }
        CHECK_TRUE(std::isnan(gev.solve_for_kappa(10.0)));

        for (double skew : {-3.0, 6.0}) {
            auto mom =
                gev.moments_from_parameters(gev.parameters_from_moments({100.0, 20.0, skew, 0.0}));
            CHECK_NEAR(mom[0], 100.0, 1e-6);
            CHECK_NEAR(mom[1], 20.0, 1e-6);
            CHECK_NEAR(mom[2], skew, 1e-6);
        }
    }

    // FromPoissonGeneralizedPareto: 12 exact IEEE-754 reference cases
    {
        const std::uint64_t cases[12][6] = {
            {0x4024000000000000ULL, 0x3FE0000000000000ULL, 0x3FD0000000000000ULL,
             0x0000000000000000ULL, 0x3FF135D8DDDAAA8BULL, 0x3FD0000000000000ULL},
            {0x4024000000000000ULL, 0x3FE0000000000000ULL, 0x3FD0000000000000ULL,
             0xBD619799812DEA11ULL, 0x3FF135D8DDDAB060ULL, 0x3FD0000000001441ULL},
            {0x4024000000000000ULL, 0x3FE0000000000000ULL, 0x3FD0000000000000ULL,
             0x3D619799812DEA11ULL, 0x3FF135D8DDDAA4B6ULL, 0x3FCFFFFFFFFFD77EULL},
            {0x3FF0000000000000ULL, 0x4000000000000000ULL, 0x3FF8000000000000ULL,
             0xBFC999999999999AULL, 0x4000000000000000ULL, 0x3FF8000000000000ULL},
            {0x3FD3333333333333ULL, 0x4000000000000000ULL, 0x3FF8000000000000ULL,
             0xBFC999999999999AULL, 0x3FD9480F24FC70A8ULL, 0x3FF2DD33F50C9F3CULL},
            {0x400D99999999999AULL, 0x4024000000000000ULL, 0x4000000000000000ULL,
             0xBFC3333333333333ULL, 0x4029C83B9AE8D2E5ULL, 0x40037823C3587E89ULL},
            {0x400D99999999999AULL, 0x4024000000000000ULL, 0x4000000000000000ULL,
             0x3FC3333333333333ULL, 0x4028C07726EF563AULL, 0x3FFA4C3DD1473222ULL},
            {0x406F400000000000ULL, 0x0000000000000000ULL, 0x3FE999999999999AULL,
             0xBFDCCCCCCCCCCCCDULL, 0x40338CDC795D1DFAULL, 0x402331F9A06D67C8ULL},
            {0x3EB0C6F7A0B5ED8DULL, 0x3FF0000000000000ULL, 0x3FF0000000000000ULL,
             0xBFB999999999999AULL, 0xC019F3D40B1599D0ULL, 0x3FD0137987DD704CULL},
            {0x412E848000000000ULL, 0x3FF0000000000000ULL, 0x3FF0000000000000ULL,
             0x3FD999999999999AULL, 0x400BEB9DEE006F16ULL, 0x3F704E74CC73EE86ULL},
            {0x4029000000000000ULL, 0x4008000000000000ULL, 0x3FE6666666666666ULL,
             0xBD719799812DEA11ULL, 0x401312713A107C92ULL, 0x3FE666666666A49BULL},
            {0x4029000000000000ULL, 0x4008000000000000ULL, 0x3FE6666666666666ULL,
             0xBD819799812DEA11ULL, 0x401312713A108664ULL, 0x3FE666666666E2D0ULL}};
        for (int i = 0; i < 12; ++i) {
            const double rate = bits_to_double(cases[i][0]);
            const double loc = bits_to_double(cases[i][1]);
            const double scale = bits_to_double(cases[i][2]);
            const double shape = bits_to_double(cases[i][3]);
            const double exp_xi = bits_to_double(cases[i][4]);
            const double exp_alpha = bits_to_double(cases[i][5]);
            auto gev =
                GeneralizedExtremeValue::from_poisson_generalized_pareto(rate, loc, scale, shape);
            CHECK_TRUE(ulp_distance(gev.xi(), exp_xi) <= 2);
            CHECK_TRUE(ulp_distance(gev.alpha(), exp_alpha) <= 2);
            check_bitwise(gev.kappa(), shape);
        }

        // Far-tail InverseCCDF stays finite at q = 1e-300 where 1 - q rounds to 1.
        GeneralizedExtremeValue g_tail(100.0, 20.0, -0.1);
        const double q_surv = g_tail.inverse_ccdf(1e-300);
        CHECK_TRUE(std::isfinite(q_surv) && q_surv > 1e30);
    }
}

// ============================================================================
// 5. GeneralizedPareto & IFixedParameterEstimation
// ============================================================================

void test_generalized_pareto() {
    // FromPoissonGeneralizedExtremeValue round-trip with GEV::FromPoissonGeneralizedPareto
    {
        auto gev = GeneralizedExtremeValue::from_poisson_generalized_pareto(3.7, 10.0, 2.0, -0.15);
        auto gpa = GeneralizedPareto::from_poisson_generalized_extreme_value(
            3.7, gev.xi(), gev.alpha(), gev.kappa());
        CHECK_NEAR(gpa.xi(), 10.0, 1e-13);
        CHECK_NEAR(gpa.alpha(), 2.0, 1e-13);
        check_bitwise(gpa.kappa(), -0.15);

        CHECK_THROWS(
            GeneralizedPareto::from_poisson_generalized_extreme_value(0.0, 1.0, 1.0, 0.1));
        CHECK_THROWS(
            GeneralizedPareto::from_poisson_generalized_extreme_value(2.0, 1.0, 0.0, 0.1));
        CHECK_THROWS(
            GeneralizedPareto::from_poisson_generalized_extreme_value(2.0, 1.0, 1.0, kNaN));
        CHECK_THROWS(
            GeneralizedPareto::from_poisson_generalized_extreme_value(1e300, 1.0, 1.0, 5.0));
    }

    // Known-location MLE + IFixedParameterEstimation (SciPy oracle)
    {
        const std::vector<double> excesses = {1.2, 0.4,  3.9, 2.2, 0.15, 5.6,  1.05,
                                              0.8, 7.3,  2.9, 0.33, 1.7, 4.4,  0.62,
                                              2.5, 11.2, 0.09, 1.33, 3.1, 0.95};
        GeneralizedPareto gpa;
        auto p = gpa.mle(excesses, 0.0);
        CHECK_EQ(p[0], 0.0);
        CHECK_NEAR(p[1], 2.388710825197821, 1e-3 * 2.388710825197821);
        CHECK_NEAR(p[2], -0.07721168825622311, 1e-3);
        CHECK_NEAR(GeneralizedPareto(p[0], p[1], p[2]).log_likelihood(excesses),
                   -38.959310020261206, 1e-6);

        // IFixedParameterEstimation 3-arg estimate matches mle(sample, location) bit for bit.
        IFixedParameterEstimation* fpe = &gpa;
        fpe->estimate(excesses, ParameterEstimationMethod::MaximumLikelihood, {0.0, kNaN, kNaN});
        check_bitwise(gpa.xi(), p[0]);
        check_bitwise(gpa.alpha(), p[1]);
        check_bitwise(gpa.kappa(), p[2]);

        // Unconstrained 3-arg estimate ({NaN, NaN, NaN}) matches 2-arg estimate bit for bit.
        GeneralizedPareto g_uncon1, g_uncon2;
        g_uncon1.estimate(excesses, ParameterEstimationMethod::MaximumLikelihood);
        g_uncon2.estimate(excesses, ParameterEstimationMethod::MaximumLikelihood,
                          {kNaN, kNaN, kNaN});
        check_bitwise(g_uncon2.xi(), g_uncon1.xi());
        check_bitwise(g_uncon2.alpha(), g_uncon1.alpha());
        check_bitwise(g_uncon2.kappa(), g_uncon1.kappa());

        // Tight clusters & boundary samples succeed and beat exponential start.
        const std::vector<std::vector<double>> boundary_samples = {
            {1.0, 3.0},
            {0.0, 0.0, 0.5, 2.0, 4.5, 0.0, 1.25},
            {5.0, 5.1, 5.2, 5.3, 9.0, 9.1, 9.2, 9.3}};
        for (const auto& s : boundary_samples) {
            auto bp = gpa.mle(s, 0.0);
            GeneralizedPareto fitted(bp[0], bp[1], bp[2]);
            CHECK_TRUE(fitted.parameters_valid());
            const double ll = fitted.log_likelihood(s);
            CHECK_TRUE(std::isfinite(ll));
            const double mean_e = data::mean(s);
            CHECK_TRUE(ll >= GeneralizedPareto(0.0, mean_e, 0.0).log_likelihood(s) - 1e-9);
        }

        // Invalid arguments rejected
        CHECK_THROWS(gpa.mle({1.0, 2.0}, kNaN));
        CHECK_THROWS(gpa.mle({1.0}, 0.0));
        CHECK_THROWS(gpa.mle({1.0, -0.5}, 0.0));
        CHECK_THROWS(gpa.mle({5.0, 5.0, 5.0}, 0.0));
        CHECK_THROWS(gpa.mle({0.0, 1e-300, 2e-300}, 0.0));
        CHECK_THROWS(gpa.estimate(excesses, ParameterEstimationMethod::MaximumLikelihood,
                                  {kNaN, 2.0, kNaN}));
    }

    // DirectMethodOfMoments continuous through kappa = 0 + SolveForKappa low/negative skew
    {
        GeneralizedPareto gpa;
        struct MomCase {
            double mean, sd, skew, ek, ea, ex;
        };
        const MomCase mcases[] = {
            {12.0, 2.0, 2.0, 0.0, 2.0, 10.0},
            {11.999999999998, 1.999999999996, 1.999999999994, 1.0000148857165327e-12, 2.0, 10.0},
            {12.000000000002, 2.000000000004, 2.000000000006, -1.0000148857115326e-12,
             1.9999999999999998, 10.0},
            {11.999800019998, 1.999600069988002, 1.9994001499570127, 0.00010000000000000334, 2.0,
             10.0},
            {11.818181818181818, 1.6597653257732305, 1.5167701592450753, 0.10000000000000002, 2.0,
             10.0},
            {12.5, 3.2274861218395143, 4.6475800154489, -0.2, 2.0, 10.0},
            {11.0, 0.5773502691896257, 0.0, 1.0, 1.9999999999999998, 10.0},
            {10.666666666666666, 0.29814239699997197, -0.6388765649999399, 2.0, 2.0, 10.0}};
        for (const auto& c : mcases) {
            auto p = gpa.direct_method_of_moments({c.mean, c.sd, c.skew});
            CHECK_NEAR(p[2], c.ek, 2e-15);
            CHECK_NEAR(p[1], c.ea, 2e-15 * c.ea);
            CHECK_NEAR(p[0], c.ex, 2e-15 * c.ex);
        }

        // ParametersFromMoments
        auto pfm = gpa.parameters_from_moments({5.0, 2.0, 1.5, 9.0});
        CHECK_NEAR(pfm[0], 2.8012552638060155, 1e-7);
        CHECK_NEAR(pfm[1], 2.428095363983795, 1e-7);
        CHECK_NEAR(pfm[2], 0.10430980186759424, 1e-7);

        // Low/negative skew SolveForKappa
        CHECK_NEAR(gpa.solve_for_kappa(0.5), 0.544487317258348, 1e-7);
        CHECK_NEAR(gpa.solve_for_kappa(0.0), 1.0, 1e-7);
        CHECK_NEAR(gpa.solve_for_kappa(-1.0), 2.8424436304492624, 1e-7);
        CHECK_NEAR(gpa.solve_for_kappa(-5.0), 30.247749902892412, 1e-6);
        CHECK_NEAR(GeneralizedPareto(0.0, 1.0, gpa.solve_for_kappa(-9.9)).skewness(), -9.9, 1e-6);
        CHECK_TRUE(std::isnan(gpa.solve_for_kappa(-10.0)));

        // Far-tail InverseCCDF stays finite at q = 1e-300.
        GeneralizedPareto g_surv(10.0, 2.0, -0.2);
        const double q_surv = g_surv.inverse_ccdf(1e-300);
        CHECK_TRUE(std::isfinite(q_surv) && q_surv > 1e50);
        CHECK_TRUE(std::isinf(g_surv.inverse_cdf(1.0 - 1e-300)));
    }
}

// ============================================================================
// 6. GammaDistribution
// ============================================================================

void test_gamma_distribution() {
    // Mode for kappa <= 1 is 0.0
    CHECK_EQ(GammaDistribution(10.0, 2.0).mode(), 10.0);
    CHECK_EQ(GammaDistribution(10.0, 1.0).mode(), 0.0);
    CHECK_EQ(GammaDistribution(10.0, 0.5).mode(), 0.0);

    // MLE_NR: theta = mean / kappa, solves profile equation, independent of prior kappa_
    {
        auto sample = GammaDistribution(2.0, 4.0).generate_random_values(300, 12345);
        const double mean = data::mean(sample);
        double lnsum = 0.0;
        for (double x : sample) lnsum += std::log(x);
        const double s = std::log(mean) - lnsum / static_cast<double>(sample.size());

        GammaDistribution nr(2.0, 4.0);
        nr.mle_nr(sample);
        CHECK_NEAR(nr.theta(), mean / nr.kappa(), 1e-12 * nr.theta());
        CHECK_NEAR(std::log(nr.kappa()) - special::digamma(nr.kappa()), s, 1e-10);

        GammaDistribution other(10.0, 0.5);
        other.mle_nr(sample);
        CHECK_NEAR(other.theta(), nr.theta(), 1e-12 * nr.theta());
        CHECK_NEAR(other.kappa(), nr.kappa(), 1e-12 * nr.kappa());

        GammaDistribution mle;
        mle.estimate(sample, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(mle.kappa(), nr.kappa(), 1e-3 * mle.kappa());
        CHECK_NEAR(mle.theta(), nr.theta(), 1e-3 * mle.theta());
    }

    // LinearMomentsFromParameters at large shape (beyond kappa ~ 171)
    {
        struct LCase {
            double shape;
            double l2;
        };
        const LCase lcases[] = {
            {0.5, 0.6366197723675814},      {10.0, 3.5239410400390625},
            {171.0, 14.744690070861031},    {171.5, 14.766262369935228},
            {172.0, 14.787803199723196},    {1000.0, 35.67802229170864},
            {1e6, 1128.3790260481255}};
        for (const auto& c : lcases) {
            GammaDistribution g(2.0, c.shape);
            auto lm = g.linear_moments_from_parameters({2.0, c.shape});
            CHECK_NEAR(lm[0], 2.0 * c.shape, 1e-15 * 2.0 * c.shape);
            CHECK_NEAR(lm[1], c.l2, 2e-15 * c.l2);
            CHECK_TRUE(lm[2] > 0.0 && lm[2] < 1.0);
            CHECK_TRUE(lm[3] > 0.0 && lm[3] < 1.0);
        }
    }

    // FrequencyFactorKp and PartialKp smooth through zero skew (no absC < 1e-4 snap)
    {
        for (double p : {1e-6, 0.01, 0.5, 0.99}) {
            const double z = Normal::standard_z(p);
            check_bitwise(GammaDistribution::frequency_factor_kp(0.0, p), z);
            CHECK_NEAR(GammaDistribution::partial_kp(0.0, p), (z * z - 1.0) / 6.0, 1e-15);
            for (double c : {1e-12, -1e-12, 1e-8, -1e-8, 5e-5, -5e-5}) {
                CHECK_NEAR(GammaDistribution::frequency_factor_kp(c, p),
                           z + c * (z * z - 1.0) / 6.0,
                           1e-8 * (1.0 + std::fabs(z)));
            }
            CHECK_TRUE(GammaDistribution::frequency_factor_kp(5e-5, p) != z);
        }
        // Endpoints near zero skew
        for (double c : {0.0, 1e-12, -1e-12, 5e-5, -5e-5}) {
            CHECK_TRUE(std::isinf(GammaDistribution::frequency_factor_kp(c, 1.0)) &&
                       GammaDistribution::frequency_factor_kp(c, 1.0) > 0.0);
            check_bitwise(GammaDistribution::frequency_factor_kp(c, 0.0), Normal::standard_z(0.0));
        }
    }

    // Large-shape CDF / CCDF / LogCCDF via Gamma.LowerIncomplete / UpperIncomplete
    {
        GammaDistribution g(2.0, 3.5);
        check_bitwise(g.cdf(5.0), special::lower_incomplete(3.5, 2.5));
        check_bitwise(g.ccdf(5.0), special::upper_incomplete(3.5, 2.5));
        CHECK_THROWS(GammaDistribution(2.0, -1.0).cdf(1.0));
    }
}

// ============================================================================
// 7. Deterministic, Gumbel, Bernoulli, Cauchy, Geometric, Logistic, LogNormal
// ============================================================================

void test_deterministic_gumbel_bernoulli_cauchy_geometric_logistic_lognormal() {
    // Deterministic
    {
        Deterministic d(7.0);
        CHECK_EQ(d.standard_deviation(), 0.0);
        CHECK_EQ(d.variance(), 0.0);
        CHECK_EQ(d.mean(), 7.0);
        CHECK_TRUE(d.parameters_valid());
        CHECK_THROWS(d.inverse_cdf(kNaN));
        for (double bad : {kNaN, kInf, -kInf}) {
            d.set_value(bad);
            CHECK_TRUE(!d.parameters_valid());
            CHECK_THROWS(d.pdf(0.0));
            CHECK_THROWS(d.cdf(0.0));
            CHECK_THROWS(d.inverse_cdf(0.5));
            d.set_value(3.0);
            CHECK_TRUE(d.parameters_valid());
            CHECK_EQ(d.cdf(3.0), 1.0);
            CHECK_EQ(d.inverse_cdf(0.5), 3.0);
        }
    }

    // Gumbel
    {
        Gumbel g(10.0, 2.0);
        CHECK_NEAR(g.skewness(), 1.1395470994046486, 1e-15);
        CHECK_NEAR(std::exp(g.log_ccdf(20.0)), g.ccdf(20.0), 1e-14);
    }

    // Bernoulli
    {
        Bernoulli b(0.3);
        CHECK_THROWS(b.inverse_cdf(kNaN));
        b.set_parameters({2.0});
        CHECK_TRUE(!b.parameters_valid());
        CHECK_THROWS(b.pdf(0.0));
        CHECK_THROWS(b.cdf(0.0));
        CHECK_THROWS(b.inverse_cdf(0.5));
    }

    // Cauchy
    {
        Cauchy c;
        CHECK_NEAR(c.inverse_cdf(1e-20), -3.183098861837907e19, 1e5);
        CHECK_NEAR(c.inverse_cdf(1.0 - 1e-12), 318316927901.77966, 1e-3);
        CHECK_EQ(c.inverse_cdf(0.5), 0.0);
        CHECK_NEAR(c.cdf(-1e10), 3.1830988618379065e-11, 1e-25);
        CHECK_NEAR(c.ccdf(1e10), 3.1830988618379065e-11, 1e-25);
        CHECK_THROWS(c.inverse_cdf(kNaN));

        Cauchy c2(100.0, 12.0);
        CHECK_NEAR(c2.cdf(90.0), 0.27885793837630446, 1e-15);
        CHECK_NEAR(c2.ccdf(130.0), 0.12111894159084341, 1e-15);
        c2.set_parameters(kNaN, 12.0);
        CHECK_TRUE(!c2.parameters_valid());
        c2.set_parameters(5.0, 12.0);
        CHECK_TRUE(c2.parameters_valid());
    }

    // Geometric
    {
        Geometric g(0.3);
        CHECK_EQ(g.pdf(2.5), 0.0);
        CHECK_NEAR(g.pdf(3.0), 0.1029, 1e-12);
        CHECK_TRUE(std::isnan(g.pdf(kNaN)));
        CHECK_NEAR(g.cdf(2.7), 0.657, 1e-15);
        CHECK_THROWS(g.inverse_cdf(kNaN));

        Geometric g1(1.0);
        CHECK_EQ(g1.median(), 0.0);
        CHECK_EQ(g1.inverse_cdf(0.3), 0.0);
        CHECK_EQ(g1.inverse_cdf(0.9), 0.0);
        CHECK_EQ(g1.cdf(0.0), 1.0);
    }

    // Logistic (ILinearMomentEstimation)
    {
        Logistic lo(5.0, 2.0);
        ILinearMomentEstimation* lme = &lo;
        auto lm = lme->linear_moments_from_parameters(lo.get_parameters());
        CHECK_EQ(lm[0], 5.0);
        CHECK_EQ(lm[1], 2.0);
        CHECK_EQ(lm[2], 0.0);
        CHECK_EQ(lm[3], 1.0 / 6.0);
        auto params = lme->parameters_from_linear_moments(lm);
        CHECK_EQ(params[0], 5.0);
        CHECK_EQ(params[1], 2.0);
        CHECK_THROWS(lme->linear_moments_from_parameters({5.0, -1.0}));

        auto sample = lo.generate_random_values(50000, 12345);
        auto sm = data::linear_moments(sample);
        Logistic fit;
        fit.estimate(sample, ParameterEstimationMethod::MethodOfLinearMoments);
        CHECK_EQ(fit.xi(), sm[0]);
        CHECK_EQ(fit.alpha(), sm[1]);
    }

    // LogNormal (cached base logarithms)
    {
        LogNormal ln(1.5, 0.3);
        for (double b : {10.0, std::exp(1.0), 2.0, 1.0000001, 1e300, 10.0}) {
            if (b != ln.base()) ln.set_base(b);
            auto cloned_base = ln.clone();
            const auto* cloned = dynamic_cast<const LogNormal*>(cloned_base.get());
            CHECK_TRUE(cloned != nullptr);
            const LogNormal* dists[2] = {&ln, cloned};
            for (const LogNormal* dist : dists) {
                for (double x : {kDenormMin, 1e-300, 1e-3, 0.5, 1.0, 31.6, 1e4, 1e300}) {
                    const double log_x = std::log(x);
                    const double log_b = std::log(dist->base());
                    const double z =
                        distribution_numerics::standardize(log_x / log_b, dist->mu(), dist->sigma());
                    const double expected = -0.5 * z * z - std::log(dist->sigma()) - kLogSqrt2PI -
                                            std::log(log_b) - log_x;
                    check_bitwise(dist->log_pdf(x), expected);
                }
            }
        }
        std::vector<bool> v;
        (void)ln.parameter_set_quantiles({{1.0, 0.2}, {1.0, 0.0}}, {0.5}, v);
        CHECK_TRUE(v[0] && !v[1]);
    }
}

// ============================================================================
// 8. Binomial, BetaDistribution, GeneralizedBeta
// ============================================================================

void test_binomial_beta_generalized_beta() {
    // Binomial exact 16x9 median grid (including odd n, p = 0.5)
    {
        const int trials[16] = {1,  2,  3,  5,  7,  10,  11,  16,
                                30, 35, 39, 99, 100, 101, 1000, 1001};
        const double probs[9] = {0.01, 0.1, 0.25, 1.0 / 3.0, 0.45, 0.5, 0.55, 0.9, 0.99};
        const int medians[16][9] = {
            {0, 0, 0, 0, 0, 0, 1, 1, 1},             {0, 0, 0, 1, 1, 1, 1, 2, 2},
            {0, 0, 1, 1, 1, 1, 2, 3, 3},             {0, 0, 1, 2, 2, 2, 3, 5, 5},
            {0, 1, 2, 2, 3, 3, 4, 6, 7},             {0, 1, 2, 3, 4, 5, 6, 9, 10},
            {0, 1, 3, 4, 5, 5, 6, 10, 11},           {0, 1, 4, 5, 7, 8, 9, 15, 16},
            {0, 3, 7, 10, 13, 15, 17, 27, 30},       {0, 3, 9, 12, 16, 17, 19, 32, 35},
            {0, 4, 10, 13, 18, 19, 21, 35, 39},      {1, 10, 25, 33, 45, 49, 54, 89, 98},
            {1, 10, 25, 33, 45, 50, 55, 90, 99},     {1, 10, 25, 34, 45, 50, 56, 91, 100},
            {10, 100, 250, 333, 450, 500, 550, 900, 990},
            {10, 100, 250, 334, 450, 500, 551, 901, 991}};
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 9; ++j)
                CHECK_EQ(Binomial(probs[j], trials[i]).median(), static_cast<double>(medians[i][j]));

        // Large n = 1100
        Binomial b1100(0.5, 1100);
        CHECK_NEAR(b1100.pdf(550), 0.02405165776823181, 1e-12);
        CHECK_NEAR(b1100.log_pdf(550), -3.72755135473426, 1e-11);
        CHECK_NEAR(b1100.log_pdf(0), -762.4618986159398, 1e-9);
        CHECK_NEAR(b1100.log_pdf(1100), -762.4618986159398, 1e-9);

        // Non-integer & NaN
        Binomial b10(0.3, 10);
        CHECK_EQ(b10.pdf(2.5), 0.0);
        CHECK_TRUE(std::isinf(b10.log_pdf(2.5)) && b10.log_pdf(2.5) < 0.0);
        check_bitwise(b10.cdf(2.5), b10.cdf(2.0));
        CHECK_THROWS(b10.inverse_cdf(kNaN));

        // Static array LogPDF & CDF
        const std::vector<double> vp = {0.3, 0.5, 0.01, 0.9, 0.123, 0.6, 0.6, 1e-3};
        const std::vector<int> vn = {10, 1, 500, 40, 1000, 25, 25, 20000};
        const std::vector<double> vk = {3, 1, 2, 35, 100, 0, 25, 15};
        const std::vector<double> exp_l = {-1.3211512777668886,  -0.6931471805599453,
                                           -2.4813406134061355,  -1.8035711447058922,
                                           -5.767262876665994,   -22.907268296853875,
                                           -12.770640594149768,  -2.9635377164075183};
        const std::vector<double> exp_c = {0.6496107184000001,     1.0,
                                           0.12338577435358183,    0.37098230346579864,
                                           0.013360206641529525,   1.1258999068426256e-10,
                                           1.0,                    0.15638396191370524};
        auto al = Binomial::log_pdf(vp, vn, vk);
        auto ac = Binomial::cdf(vp, vn, vk);
        for (std::size_t i = 0; i < vk.size(); ++i) {
            CHECK_NEAR(al[i], exp_l[i],
                       std::max(1e-14, 1e-15 * special::factorial::log_factorial(vn[i])));
            CHECK_NEAR(ac[i], exp_c[i],
                       std::max(1e-13, 1e-16 * static_cast<double>(vn[i])) * exp_c[i]);
            Binomial bi(vp[i], vn[i]);
            check_bitwise(al[i], bi.log_pdf(vk[i]));
            check_bitwise(ac[i], bi.cdf(vk[i]));
        }
        CHECK_THROWS(Binomial::log_pdf({0.5, 0.5}, {1, 1}, {0.0}));
        CHECK_THROWS(Binomial::cdf({1.5}, {1}, {0.0}));
        CHECK_THROWS(Binomial::cdf({0.5}, {0}, {0.0}));
    }

    // BetaDistribution
    {
        CHECK_NEAR(BetaDistribution(9.0, 1.0).pdf(1.0), 9.0, 1e-12);
        CHECK_NEAR(BetaDistribution(1.0, 3.0).pdf(0.0), 3.0, 1e-13);
        CHECK_NEAR(BetaDistribution(1.0, 1.0).pdf(0.0), 1.0, 1e-14);
        CHECK_NEAR(BetaDistribution(1.0, 1.0).pdf(1.0), 1.0, 1e-14);
        CHECK_TRUE(std::isinf(BetaDistribution(0.5, 0.5).pdf(0.0)));

        BetaDistribution large(1000.0, 1000.0);
        CHECK_NEAR(large.pdf(0.5), 35.678022291708641, 35.678022291708641 * 1e-12);
        CHECK_NEAR(large.log_pdf(0.5), 3.574534877131522, 1e-12);

        BetaDistribution b(2.0, 3.0);
        const double x = 1.0 - 1e-12;
        CHECK_NEAR(b.ccdf(x), 3.9997345452279445e-36, 3.9997345452279445e-36 * 1e-12);
        CHECK_NEAR(b.log_ccdf(x), -81.50683535256094, 1e-12);
        CHECK_THROWS(b.inverse_cdf(kNaN));

        BetaDistribution b_low(0.3, 0.4);
        CHECK_NEAR(b_low.ccdf(4.159739860874255e-20), 0.999999, 1e-15);
        CHECK_NEAR(b_low.ccdf(1.93e-13), 0.9999000121244137, 1e-15);

        // Shapes just below integers
        CHECK_NEAR(BetaDistribution(0.9999999999999998, 1.5).cdf(0.01673689415961626),
                   0.025000000000000012, 1e-15);
        CHECK_NEAR(BetaDistribution(0.49999999999999994, 1.4999999999999998).cdf(0.3),
                   0.6607459491435457, 1e-14);
    }

    // GeneralizedBeta
    {
        CHECK_NEAR(GeneralizedBeta(9.0, 1.0).pdf(1.0), 9.0, 1e-12);
        GeneralizedBeta shifted(1000.0, 1000.0, 2.0, 5.0);
        CHECK_NEAR(shifted.pdf(3.5), 11.892674097236214, 11.892674097236214 * 1e-12);
        CHECK_NEAR(shifted.log_pdf(3.5), 2.4759225884634124, 1e-12);
        CHECK_EQ(shifted.pdf(2.0), 0.0);

        GeneralizedBeta gb(2.0, 3.0, 10.0, 20.0);
        CHECK_NEAR(gb.ccdf(19.99999), 3.9999969995457065e-18, 3.9999969995457065e-18 * 1e-10);
        CHECK_EQ(gb.ccdf(10.0), 1.0);
        CHECK_EQ(gb.ccdf(20.0), 0.0);
        CHECK_THROWS(gb.inverse_cdf(kNaN));

        GeneralizedBeta gb_low(0.3, 0.4, 0.0, 1.0);
        CHECK_NEAR(gb_low.ccdf(4.159739860874255e-20), 0.999999, 1e-15);
    }
}

// ============================================================================
// 9. ChiSquared, InverseChiSquared, InverseGamma
// ============================================================================

void test_chi_and_inverse_gamma_family() {
    // ChiSquared
    {
        CHECK_TRUE(std::isinf(ChiSquared(1).pdf(0.0)));
        CHECK_EQ(ChiSquared(2).pdf(0.0), 0.5);
        CHECK_EQ(ChiSquared(3).pdf(0.0), 0.0);
        for (int v : {1, 2, 3, 10}) CHECK_EQ(ChiSquared(v).pdf(kInf), 0.0);

        ChiSquared c10(10);
        CHECK_NEAR(c10.ccdf(200.0), 1.6139305336977317e-37, 1.6139305336977317e-37 * 1e-12);
        CHECK_NEAR(c10.log_ccdf(200.0), -84.71697591169848, 1e-12);
        CHECK_NEAR(c10.ccdf(5.0), 0.8911780189141513, 1e-14);
        CHECK_NEAR(c10.log_cdf(5.0), -2.2180419329269676, 1e-13);
        CHECK_NEAR(c10.log_cdf(1e-3), -42.792420704678904, 1e-12);
        CHECK_THROWS(c10.inverse_cdf(kNaN));
    }

    // InverseChiSquared
    {
        InverseChiSquared ix400(400.0, 1.0);
        CHECK_NEAR(ix400.pdf(1.0), 5.6395455371841644, 5.6395455371841644 * 1e-12);
        CHECK_NEAR(ix400.log_pdf(1.0), 1.7298034837498983, 1e-12);

        InverseChiSquared ix10(10.0, 2.0);
        CHECK_NEAR(ix10.pdf(1.5), 0.4655267677511873, 1e-14);
        CHECK_EQ(ix10.pdf(0.0), 0.0);
        CHECK_EQ(ix10.pdf(kInf), 0.0);
        CHECK_THROWS(ix10.inverse_cdf(kNaN));

        InverseChiSquared ix4(4.0, 1.0);
        CHECK_NEAR(ix4.ccdf(1e6), 1.9999973333353387e-12, 1.9999973333353387e-12 * 1e-12);
        CHECK_NEAR(ix4.log_cdf(0.01), -194.6966950919409, 1e-11);
    }

    // InverseGamma
    {
        CHECK_EQ(InverseGamma(0.42, 2.4).pdf(0.0), 0.0);

        InverseGamma ig(1000.0, 200.0);
        CHECK_NEAR(ig.pdf(5.0), 1.1279091074368329, 1.1279091074368329 * 1e-12);
        CHECK_NEAR(ig.log_pdf(5.0), 0.12036557131579806, 1e-12);

        InverseGamma ig3(0.5, 2.0);
        CHECK_EQ(ig3.pdf(1e-300), 0.0);
        CHECK_NEAR(ig3.log_pdf(1e-300), -5e299, 1e285);
        CHECK_EQ(ig3.pdf(kInf), 0.0);

        InverseGamma ig1(1.0, 2.0);
        CHECK_NEAR(ig1.ccdf(1e6), 4.999996666667916e-13, 4.999996666667916e-13 * 1e-12);
        CHECK_NEAR(ig1.log_ccdf(1e6), -28.32416896315513, 1e-12);
        CHECK_NEAR(InverseGamma(2.0, 3.0).log_cdf(1e-3), -1985.4903422616424, 1e-9);
        CHECK_THROWS(ig1.inverse_cdf(kNaN));
    }
}

// ============================================================================
// 10. Poisson, Rayleigh, Pareto
// ============================================================================

void test_poisson_rayleigh_pareto() {
    // Poisson
    {
        Poisson p(3.5);
        CHECK_EQ(p.pdf(2.5), 0.0);
        CHECK_TRUE(std::isinf(p.log_pdf(2.5)) && p.log_pdf(2.5) < 0.0);
        check_bitwise(p.cdf(2.5), p.cdf(2.0));
        CHECK_EQ(p.pdf(kInf), 0.0);
        CHECK_EQ(p.cdf(kInf), 1.0);
        CHECK_EQ(p.ccdf(kInf), 0.0);
        CHECK_THROWS(p.inverse_cdf(kNaN));

        CHECK_NEAR(p.log_pdf(1000.0), -4662.865209992796, 4662.865209992796 * 1e-14);
        CHECK_NEAR(p.ccdf(30.0), 3.028074579820694e-19, 3.028074579820694e-19 * 1e-12);
        CHECK_NEAR(p.log_ccdf(30.0), -42.641189801555306, 42.641189801555306 * 1e-13);
        CHECK_NEAR(p.log_ccdf(200.0), -620.2124583665938, 620.2124583665938 * 1e-13);

        // Large-rate CDF (mpmath 60 digits)
        struct PCase {
            double lam, k, exp_v;
        };
        const PCase cdf_cases[] = {
            {1e5, 1e5, 0.5008410430993401},        {1e6, 1e6, 0.5002659614862837},
            {1e7, 1e7, 0.500084104416326},         {1e8, 1e8, 0.5000265961519927},
            {1e5, 99000.0, 0.0007742008294447389}, {1e5, 101500.0, 0.9999988978481349},
            {1e6, 1003000.0, 0.9986464098708987},  {1e7, 9985000.0, 1.0456666897991976e-6},
            {3e9, 3e9, 0.5000048557708024},        {3e9, 3e9 + 2e5, 0.999869620764168}};
        for (const auto& c : cdf_cases)
            CHECK_NEAR(Poisson(c.lam).cdf(c.k), c.exp_v, c.exp_v * 1e-12);

        // Large-rate & huge-rate PDF / InverseCDF
        const PCase pdf_cases[] = {{1e5, 1e5, 0.0012615652097053006},
                                   {1e5, 99000.0, 8.4012719339368129e-6},
                                   {1e6, 1e6, 0.00039894224715624403},
                                   {1e7, 10003000.0, 8.0432571048805763e-5},
                                   {1e8, 1e8, 3.9894228006898078e-5},
                                   {3e9, 3e9, 7.28365620374487e-6},
                                   {3e9, 3e9 + 5e4, 4.801653207235253e-6}};
        for (const auto& c : pdf_cases)
            CHECK_NEAR(Poisson(c.lam).pdf(c.k), c.exp_v, c.exp_v * 1e-12);

        Poisson p5(1e5), p7(1e7), p9(3e9);
        CHECK_EQ(p5.inverse_cdf(1e-10), 97995.0);
        CHECK_EQ(p5.inverse_cdf(0.05), 99480.0);
        CHECK_EQ(p5.inverse_cdf(0.5), 100000.0);
        CHECK_EQ(p5.inverse_cdf(0.999), 100979.0);
        CHECK_EQ(p7.inverse_cdf(1e-10), 9979890.0);
        CHECK_EQ(p7.inverse_cdf(0.5), 10000000.0);
        CHECK_EQ(p9.inverse_cdf(1e-10), 2999651582.0);
        CHECK_EQ(p9.inverse_cdf(0.05), 2999909908.0);
        CHECK_EQ(p9.inverse_cdf(0.5), 3000000000.0);
        CHECK_EQ(p9.inverse_cdf(0.999), 3000169260.0);
        CHECK_EQ(p9.median(), 3e9);

        // Estimation & Bootstrap
        const std::vector<double> counts = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3};
        Poisson pfit;
        pfit.estimate(counts, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(pfit.lambda(), 3.9, 1e-15);
        pfit.estimate(counts, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(pfit.lambda(), 3.9, 1e-15);
        CHECK_THROWS(pfit.estimate({1.0, 2.5}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(pfit.estimate({0.0, 0.0}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(pfit.estimate(counts, ParameterEstimationMethod::MethodOfLinearMoments));

        auto pboot = Poisson(6.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 500, 12345);
        CHECK_TRUE(pboot->parameters_valid());
        CHECK_NEAR(dynamic_cast<Poisson*>(pboot.get())->lambda(), 6.0, 0.5);

        // Static array InverseCDF / LogPDF / CDF (SciPy exact integer table)
        const std::vector<double> rates = {0.1, 1.0, 3.7, 25.0, 150.0, 1000.0, 2e5};
        const std::vector<double> ps = {1e-10, 0.01, 0.3, 0.5, 0.9, 0.999999};
        const double exp_q[42] = {0,      0,      0,      0,      0,      4,      0,
                                  0,      0,      1,      2,      9,      0,      0,
                                  3,      4,      6,      16,     1,      14,     22,
                                  25,     32,     52,     79,     122,    143,    150,
                                  166,    212,    806,    927,    983,    1000,   1041,
                                  1154,   197162, 198960, 199765, 200000, 200573, 202129};
        std::vector<double> vr, vp;
        for (double r : rates)
            for (double q : ps) {
                vr.push_back(r);
                vp.push_back(q);
            }
        auto aq = Poisson::inverse_cdf(vr, vp);
        for (std::size_t i = 0; i < 42; ++i) {
            CHECK_EQ(aq[i], exp_q[i]);
            check_bitwise(aq[i], Poisson(vr[i]).inverse_cdf(vp[i]));
        }
        auto al = Poisson::log_pdf({3.5, 1e5}, {4.0, 99000.0});
        check_bitwise(al[0], Poisson(3.5).log_pdf(4.0));
        check_bitwise(al[1], Poisson(1e5).log_pdf(99000.0));
        auto ac = Poisson::cdf({3.5, 1e5}, {4.0, 99000.0});
        check_bitwise(ac[0], Poisson(3.5).cdf(4.0));
        check_bitwise(ac[1], Poisson(1e5).cdf(99000.0));
        CHECK_THROWS(Poisson::inverse_cdf({1.0, 2.0}, {0.5}));
        CHECK_THROWS(Poisson::log_pdf({0.0}, {1.0}));
        CHECK_THROWS(Poisson::inverse_cdf({1.0}, {kNaN}));
    }

    // Rayleigh
    {
        Rayleigh r2(2.0);
        CHECK_NEAR(r2.pdf(0.5), 0.12115415430954302, 0.12115415430954302 * 1e-14);
        CHECK_NEAR(r2.cdf(0.5), 0.030766765523655912, 0.030766765523655912 * 1e-14);
        CHECK_NEAR(r2.inverse_cdf(0.99), 6.069708517540585, 6.069708517540585 * 1e-14);

        Rayleigh r1(1.0);
        CHECK_NEAR(r1.cdf(1e-10), 5.0000000000000005e-21, 5e-21 * 1e-14);
        CHECK_NEAR(r1.inverse_cdf(1e-20), 1.414213562373095e-10, 1.414213562373095e-10 * 1e-14);
        CHECK_NEAR(r1.log_pdf(50.0), -1246.0879769945718, 1246.0879769945718 * 1e-15);
        CHECK_EQ(r1.log_ccdf(50.0), -1250.0);
        CHECK_NEAR(r1.ccdf(30.0), 3.693883068487256e-196, 3.693883068487256e-196 * 1e-13);

        Rayleigh rhuge(1e200);
        CHECK_NEAR(rhuge.pdf(1e200), 6.0653065971263344e-201, 6.0653065971263344e-201 * 1e-14);
        CHECK_NEAR(rhuge.cdf(1e200), 0.3934693402873666, 0.3934693402873666 * 1e-14);

        const std::vector<double> data = {1.2, 0.4, 2.5, 3.1, 0.9, 1.7, 2.2};
        Rayleigh rf;
        rf.estimate(data, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(rf.sigma(), 1.3873031101602713, 1.3873031101602713 * 1e-13);
        rf.estimate(data, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(rf.sigma(), 1.3678021042334836, 1.3678021042334836 * 1e-14);
        // Single positive observation accepted
        rf.estimate({2.0}, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(rf.sigma(), 2.0 / std::sqrt(kPi / 2.0), 1e-15);
        CHECK_THROWS(rf.estimate({}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(rf.estimate({0.0, 0.0}, ParameterEstimationMethod::MethodOfMoments));
        CHECK_THROWS(rf.estimate({-1.0, 2.0}, ParameterEstimationMethod::MethodOfMoments));

        auto rboot = Rayleigh(3.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 500, 12345);
        CHECK_TRUE(rboot->parameters_valid());
        CHECK_NEAR(dynamic_cast<Rayleigh*>(rboot.get())->sigma(), 3.0, 0.3);
    }

    // Pareto
    {
        Pareto p(0.42, 3.0);
        CHECK_NEAR(p.log_pdf(1.4), -2.849778360930911, 2.849778360930911 * 1e-14);
        CHECK_NEAR(p.ccdf(1.4), 0.027, 0.027 * 1e-13);

        Pareto q(1.0, 2.0);
        CHECK_NEAR(q.ccdf(1e10), 1e-20, 1e-20 * 1e-14);
        CHECK_NEAR(q.log_ccdf(1e10), -46.051701859880914, 46.051701859880914 * 1e-15);
        const double exp_lpdf_huge = std::log(2.0) - 3.0 * std::log(1e200);
        CHECK_NEAR(q.log_pdf(1e200), exp_lpdf_huge, std::fabs(exp_lpdf_huge) * 1e-14);
        CHECK_NEAR(q.cdf(1.0 + 1e-12), 2.0001778011616815e-12, 2.0001778011616815e-12 * 1e-14);
        CHECK_NEAR(Pareto(1e5, 0.5).cdf(1e5 + 1e-7), 5.0000380724631e-13,
                   5.0000380724631e-13 * 1e-12);

        const std::vector<double> pdata = {1.2, 3.4, 1.05, 2.2, 7.9, 1.6, 2.8, 1.33};
        Pareto pfit;
        pfit.estimate(pdata, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_EQ(pfit.xm(), 1.05);
        CHECK_NEAR(pfit.alpha(), 1.402355408973135, 1.402355408973135 * 1e-14);
        CHECK_THROWS(pfit.estimate(pdata, ParameterEstimationMethod::MethodOfMoments));
        CHECK_THROWS(pfit.estimate({2.0, 2.0, 2.0}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(pfit.estimate({2.0}, ParameterEstimationMethod::MaximumLikelihood));

        auto pboot = Pareto(2.0, 3.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        CHECK_TRUE(pboot->parameters_valid());
        auto* pb = dynamic_cast<Pareto*>(pboot.get());
        CHECK_TRUE(pb->xm() >= 2.0 && pb->xm() < 2.1);
        CHECK_NEAR(pb->alpha(), 3.0, 1.0);

        Pareto bad(1.0, 2.0);
        bad.set_parameters(-1.0, 2.0);
        CHECK_THROWS(bad.inverse_cdf(0.0));
        CHECK_THROWS(bad.inverse_cdf(1.0));
    }
}

// ============================================================================
// 11. KappaFour & Smoke Tests (Exponential, Weibull, LnNormal, GenLogistic, GenNormal)
// ============================================================================

void test_kappa_four_and_remaining() {
    // KappaFour
    {
        KappaFour k4(100.0, 10.0, 0.1, 0.2);
        CHECK_THROWS(k4.inverse_cdf(kNaN));

        // Compensated lower-endpoint failure cache & recomputation
        double unused = 0.0;
        CHECK_TRUE(!distribution_numerics::KappaFourBoundary::try_lower_endpoint(0.0, 1.0, 2.0,
                                                                                 1e-300, unused));
        KappaFour kf(0.0, 1.0, 2.0, 1e-300);
        const double first = kf.minimum();
        check_bitwise(kf.minimum(), first);
        kf.set_parameters({0.0, 1.0, 0.1, 1e-300});
        double comp = 0.0;
        CHECK_TRUE(distribution_numerics::KappaFourBoundary::try_lower_endpoint(0.0, 1.0, 0.1,
                                                                                1e-300, comp));
        check_bitwise(kf.minimum(), comp);
        kf.set_parameters({0.0, 1.0, 2.0, 1e-300});
        check_bitwise(kf.minimum(), first);

        // Continuity across |kappa| = 1e-3 and |h| = 1e-3 integration switch (12 mpmath cases)
        struct KCase {
            double k, h, l1, l2, t3, t4;
        };
        const KCase kcases[] = {
            {1.0001e-3, 0.5, 11.611806369381824, 1.1652130285604996, 0.2566167063892183,
             0.15274541345776865},
            {0.9999e-3, 0.5, 11.611806748811835, 1.1652133189146059, 0.25661681157679006,
             0.1527454765504469},
            {-1.0001e-3, -0.3, 10.841733433984263, 1.5484856166284047, 0.11614608171186738,
             0.1539005969063767},
            {-0.9999e-3, -0.3, 10.841732999219193, 1.5484854037514884, 0.11614593481821361,
             0.1539005580784055},
            {0.1, 1.0001e-3, 10.974030955066072, 1.2736241449291492, 0.10745707129714385,
             0.1289016707921116},
            {0.1, 0.9999e-3, 10.974030745864114, 1.273624256512736, 0.10745702942238328,
             0.12890167578315836},
            {-0.2, -1.0001e-3, 11.64136560448079, 1.7315869564248136, 0.3049652393972515,
             0.21800793124654994},
            {-0.2, -0.9999e-3, 11.641365790779878, 1.731586877120042, 0.30496526492759024,
             0.21800793510072788},
            {1.0001e-3, 1.0001e-3, 11.153455189286937, 1.3845148644476606, 0.16946425165295032,
             0.1501168358775242},
            {-1.0001e-3, -1.0001e-3, 11.155411613302801, 1.3880765113072797, 0.17038661393273602,
             0.15063364195259785},
            {0.3, 0.01, 10.695153466140328, 1.1164247518990507, -0.006343883233203591,
             0.10549200453289603},
            {-0.5, 20.0, 25.09910570460915, 1.1562480487707685, 0.9161754131378103,
             0.8118370212481122}};
        for (const auto& c : kcases) {
            KappaFour d(10.0, 2.0, c.k, c.h);
            auto lm = d.linear_moments_from_parameters({10.0, 2.0, c.k, c.h});
            CHECK_NEAR(lm[0], c.l1, 1e-14 * c.l1);
            CHECK_NEAR(lm[1], c.l2, 1e-14 * c.l2);
            CHECK_NEAR(lm[2], c.t3, 5e-14);
            CHECK_NEAR(lm[3], c.t4, 5e-14);
        }
    }

    // Smoke tests for Exponential, Weibull, LnNormal, GeneralizedLogistic, GeneralizedNormal
    {
        Exponential ex(0.0, 2.0);
        CHECK_NEAR(std::exp(ex.log_cdf(1.5)), ex.cdf(1.5), 1e-15);
        CHECK_NEAR(ex.inverse_ccdf(0.25), ex.inverse_cdf(0.75), 1e-14);

        Weibull wb(10.0, 2.0);
        CHECK_NEAR(std::exp(wb.log_cdf(5.0)), wb.cdf(5.0), 1e-15);
        CHECK_NEAR(wb.inverse_ccdf(0.1), wb.inverse_cdf(0.9), 1e-13);

        LnNormal lnn(2.0, 0.5);
        CHECK_NEAR(std::exp(lnn.log_pdf(5.0)), lnn.pdf(5.0), 1e-15);

        GeneralizedLogistic glo(10.0, 2.0, -0.1);
        CHECK_TRUE(glo.parameters_valid());
        CHECK_NEAR(glo.cdf(glo.inverse_cdf(0.7)), 0.7, 1e-13);

        GeneralizedNormal gno(10.0, 2.0, -0.1);
        CHECK_TRUE(gno.parameters_valid());
        CHECK_NEAR(gno.cdf(gno.inverse_cdf(0.7)), 0.7, 1e-13);
    }
}

}  // namespace

int main() {
    test_distribution_mode_search();
    test_min_mode_max_constraints();
    test_base_list_overloads_and_parameter_set_quantiles();
    test_uncertainty_analysis_and_bootstrap();
    test_normal();
    test_generalized_extreme_value();
    test_generalized_pareto();
    test_gamma_distribution();
    test_deterministic_gumbel_bernoulli_cauchy_geometric_logistic_lognormal();
    test_binomial_beta_generalized_beta();
    test_chi_and_inverse_gamma_family();
    test_poisson_rayleigh_pareto();
    test_kappa_four_and_remaining();
    return ::chtest::summary("test_numerics_v230_univariate_a");
}
