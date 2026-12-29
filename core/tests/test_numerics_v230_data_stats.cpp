// Standalone tests for Numerics v2.3.0 (f97fb00) updates across Numerics/Data/Statistics
// and Numerics/Data/Regression (Slice 2A):
//   - plotting_positions.hpp
//   - statistics.hpp
//   - correlation.hpp
//   - goodness_of_fit.hpp
//   - hypothesis_tests.hpp
//   - regression/linear_regression.hpp
//   - box_cox.hpp & yeo_johnson.hpp
//   - histogram.hpp
//   - running_statistics.hpp & running_covariance_matrix.hpp
//   - global_sensitivity.hpp
//   - autocorrelation.hpp
//
// Oracle values are curated directly from upstream/Numerics/Test_Numerics/Data/ @ f97fb00.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/data/autocorrelation.hpp"
#include "corehydro/numerics/data/box_cox.hpp"
#include "corehydro/numerics/data/correlation.hpp"
#include "corehydro/numerics/data/global_sensitivity.hpp"
#include "corehydro/numerics/data/goodness_of_fit.hpp"
#include "corehydro/numerics/data/histogram.hpp"
#include "corehydro/numerics/data/hypothesis_tests.hpp"
#include "corehydro/numerics/data/plotting_positions.hpp"
#include "corehydro/numerics/data/regression/linear_regression.hpp"
#include "corehydro/numerics/data/running_covariance_matrix.hpp"
#include "corehydro/numerics/data/running_statistics.hpp"
#include "corehydro/numerics/data/statistics.hpp"
#include "corehydro/numerics/data/yeo_johnson.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/math/linalg/matrix.hpp"
#include "corehydro/numerics/math/linalg/vector.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"

namespace bfdata = corehydro::numerics::data;
namespace pp = corehydro::numerics::data::plotting_positions;
namespace ht = corehydro::numerics::data::hypothesis_tests;
namespace gs = corehydro::numerics::data::global_sensitivity;
namespace reg = corehydro::numerics::data::regression;
namespace dist = corehydro::numerics::distributions;
namespace linalg = corehydro::numerics::math::linalg;
using corehydro::numerics::sampling::MersenneTwister;

namespace {

std::uint64_t double_to_bits(double x) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

double bits_to_double(std::uint64_t bits) {
    double x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}

// ---- 1. PlottingPositions -------------------------------------------------------------------

void test_plotting_positions_v230() {
    using PT = pp::PlottingPositionType;

    // Small samples n = 1, 2
    CHECK_EQ(pp::weibull(1), std::vector<double>{0.5});
    {
        auto w2 = pp::weibull(2);
        CHECK_EQ(w2.size(), std::size_t{2});
        CHECK_EQ(w2[0], 1.0 / 3.0);
        CHECK_EQ(w2[1], 2.0 / 3.0);
    }
    CHECK_EQ(pp::hazen(1), std::vector<double>{0.5});
    CHECK_EQ(pp::hazen(2), (std::vector<double>{0.25, 0.75}));
    CHECK_EQ(pp::kaplan_meier(1), std::vector<double>{1.0});
    CHECK_EQ(pp::kaplan_meier(2), (std::vector<double>{0.5, 1.0}));
    CHECK_EQ(pp::function(1, PT::Gringorten), std::vector<double>{0.5});
    CHECK_EQ(pp::function(2, 1.0), (std::vector<double>{0.0, 1.0}));

    CHECK_THROWS(pp::function(0, 0.4));
    CHECK_THROWS(pp::kaplan_meier(0));
    CHECK_THROWS(pp::function(5, std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(pp::function(1, 1.0));

    // Alpha lookup table + refusals
    const std::pair<PT, double> formulas[] = {
        {PT::Weibull, 0.0},   {PT::Median, 0.3175},    {PT::Blom, 0.375},
        {PT::Cunnane, 0.4},   {PT::Gringorten, 0.44},  {PT::Hazen, 0.5},
    };
    for (const auto& [kind, expected_alpha] : formulas) {
        CHECK_EQ(double_to_bits(pp::alpha(kind)), double_to_bits(expected_alpha));
    }
    CHECK_THROWS(pp::alpha(PT::KaplanMeier));
    CHECK_THROWS(pp::alpha(static_cast<PT>(42)));

    // Unit weights match unweighted bit-for-bit across all formulas including KaplanMeier.
    const PT all_types[] = {PT::Weibull,    PT::Median, PT::Blom,       PT::Cunnane,
                            PT::Gringorten, PT::Hazen,  PT::KaplanMeier};
    for (int n : {1, 3, 10, 50}) {
        std::vector<double> ones(static_cast<std::size_t>(n), 1.0);
        for (PT kind : all_types) {
            auto weighted = pp::function(ones, kind);
            auto plain = pp::function(n, kind);
            CHECK_EQ(weighted.size(), plain.size());
            for (std::size_t i = 0; i < plain.size(); ++i)
                CHECK_EQ(double_to_bits(weighted[i]), double_to_bits(plain[i]));
        }
    }

    // Hand-computed weighted values
    CHECK_EQ(pp::function(std::vector<double>{1.0, 2.0, 1.0}, 0.5),
             (std::vector<double>{0.125, 0.5, 0.875}));
    {
        auto w = pp::function(std::vector<double>{1.0, 0.0, 3.0}, 0.0);
        CHECK_NEAR(w[0], 3.0 / 16.0, 1e-15);
        CHECK_EQ(w[0], w[1]);
        CHECK_NEAR(w[2], 0.75, 1e-15);
    }
    CHECK_EQ(pp::function(std::vector<double>{0.25, 0.5, 0.25}, 0.5),
             (std::vector<double>{0.125, 0.5, 0.875}));
    CHECK_EQ(pp::function(std::vector<double>{2.0, 2.0, 0.0}, 0.5),
             (std::vector<double>{0.25, 0.75, 1.0}));
    CHECK_NEAR(pp::function(std::vector<double>{3.0}, 0.44)[0], 0.5, 1e-15);
    CHECK_EQ(pp::function(std::vector<double>{1.0, 3.0, 0.0, 4.0}, PT::KaplanMeier),
             (std::vector<double>{0.125, 0.5, 0.5, 1.0}));
    CHECK_EQ(pp::function(std::vector<double>{2.5}, PT::KaplanMeier)[0], 1.0);

    // Weighted refusals
    const double kMax = std::numeric_limits<double>::max();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double kInf = std::numeric_limits<double>::infinity();
    CHECK_THROWS(pp::function(std::vector<double>{}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{0.0, 0.0}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, -1.0}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, kNaN}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, kInf}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{kMax, kMax}, 0.5));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, 1.0}, 0.5000001));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, 1.0}, -0.1));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, 1.0}, kNaN));
    CHECK_THROWS(pp::function(std::vector<double>{}, PT::KaplanMeier));
    CHECK_THROWS(pp::function(std::vector<double>{0.0, 0.0}, PT::KaplanMeier));
    CHECK_THROWS(pp::function(std::vector<double>{kMax, kMax}, PT::KaplanMeier));
    CHECK_THROWS(pp::function(std::vector<double>{1.0, 2.0}, static_cast<PT>(42)));
}

// ---- 2. Statistics --------------------------------------------------------------------------

void test_statistics_variance_min_max_kurtosis_ranks_v230() {
    // Chan-Golub-LeVeque large-offset & outlier-first exact rational oracles
    {
        constexpr int n = 28317;
        std::vector<double> x(n), y(n), w(n);
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i)] = 1e6 + (i % 997) * 1e-6;
            y[static_cast<std::size_t>(i)] = 2e6 - (i % 991) * 1e-6;
            w[static_cast<std::size_t>(i)] = (i % 3) + 1;
        }
        CHECK_NEAR(bfdata::variance(x), 8.309342647272428e-08, 1e-12 * 8.309342647272428e-08);
        CHECK_NEAR(bfdata::population_variance(x), 8.309049207195891e-08,
                   1e-12 * 8.309049207195891e-08);
        CHECK_NEAR(bfdata::standard_deviation(x), std::sqrt(8.309342647272428e-08),
                   1e-12 * std::sqrt(8.309342647272428e-08));
        CHECK_NEAR(bfdata::covariance(x, y), -4.473168504528379e-08,
                   1e-12 * 4.473168504528379e-08);
        CHECK_NEAR(bfdata::population_covariance(x, y), -4.473010536929251e-08,
                   1e-12 * 4.473010536929251e-08);
        CHECK_NEAR(bfdata::variance(x, w), 8.308913029845813e-08, 1e-12 * 8.308913029845813e-08);

        std::vector<double> outlier(10000);
        outlier[0] = 1e8;
        for (int i = 1; i < 10000; ++i)
            outlier[static_cast<std::size_t>(i)] = 1e6 + ((i - 1) % 1009) * 1e-3;
        CHECK_NEAR(bfdata::variance(outlier), 980099990103.5946, 2e-14 * 980099990103.5946);
    }

    // minimum / maximum with infinities
    const double kInf = std::numeric_limits<double>::infinity();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    CHECK_EQ(bfdata::minimum({kInf, kInf}), kInf);
    CHECK_EQ(bfdata::maximum({kInf, kInf}), kInf);
    CHECK_EQ(bfdata::minimum({-kInf}), -kInf);
    CHECK_EQ(bfdata::maximum({-kInf}), -kInf);
    CHECK_EQ(bfdata::minimum({kInf, -1.0}), -1.0);
    CHECK_TRUE(std::isnan(bfdata::minimum({})));
    CHECK_TRUE(std::isnan(bfdata::maximum({1.0, kNaN})));

    // kurtosis at n >= 1293 (SciPy 1.17.1 exact values)
    for (const auto& [n, expected] :
         std::vector<std::pair<int, double>>{{1293, -1.0083652175929907},
                                             {2000, -1.0059360738984824}}) {
        std::vector<double> data(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            data[static_cast<std::size_t>(i)] = std::sin(i * 0.7) + (i % 7);
        CHECK_NEAR(bfdata::kurtosis(data), expected, 1e-12);
    }

    // ranks_in_place exact equality (infinities tied, near-ties NOT tied)
    {
        std::vector<double> infs{kInf, kInf, 1.0};
        std::vector<double> expected_inf{2.5, 2.5, 1.0};
        CHECK_EQ(bfdata::ranks_in_place(infs), expected_inf);
        std::vector<double> inf_ties;
        CHECK_EQ(bfdata::ranks_in_place(infs, inf_ties), expected_inf);
        CHECK_EQ(inf_ties, (std::vector<double>{0.0, 0.0, 1.0}));

        std::vector<double> near_tie{1.0, 1.0000000000000002, 3.0, 1.0};
        std::vector<double> expected_near{1.5, 3.0, 4.0, 1.5};
        CHECK_EQ(bfdata::ranks_in_place(near_tie), expected_near);
        std::vector<double> near_ties;
        CHECK_EQ(bfdata::ranks_in_place(near_tie, near_ties), expected_near);
        CHECK_EQ(near_ties, (std::vector<double>{0.0, 1.0, 0.0, 0.0}));
    }
}

void test_statistics_lmoments_median_wilson_ess_v230() {
    // LinearMoments(data, nmom) against exact rational oracles
    {
        const std::vector<double> small{10.5, 12.3, 11.8, 15.2, 13.7,
                                        14.1, 16.8, 12.9, 11.2, 14.5};
        const std::vector<double> exp_small{13.3,
                                            1.16,
                                            0.06752873563218392,
                                            0.09995894909688034,
                                            0.10296934865900396,
                                            0.1307471264367814};
        const std::vector<double> tol_small{1e-14, 1e-14, 1e-14, 1e-14, 1e-13, 1e-12};
        auto actual = bfdata::linear_moments(small, 6);
        CHECK_EQ(actual.size(), std::size_t{6});
        for (std::size_t j = 0; j < 6; ++j) CHECK_NEAR(actual[j], exp_small[j], tol_small[j]);

        const std::vector<double> skewed{
            4865.5, 1203.2, 2857.6, 3313.4, 4127.6, 4252.0,  3423.6, 2036.1, 3378.9, 5313.4,
            2511.6, 1780.8, 2340.7, 5604.9, 2068.4, 3727.2,  2150.0, 829.8,  2325.6, 3338.6,
            1574.5, 12000.0, 3189.4, 2370.2, 2625.4, 5201.9, 2754.7, 1153.2, 4450.0, 5614.7};
        const std::vector<double> exp_skewed{3412.7633333333333, 1032.017816091954,
                                             0.2762114202754707, 0.24966756546615443,
                                             0.15736743996068578};
        auto actual_sk = bfdata::linear_moments(skewed, 5);
        CHECK_NEAR(actual_sk[0], exp_skewed[0], 1e-15 * exp_skewed[0]);
        CHECK_NEAR(actual_sk[1], exp_skewed[1], 1e-15 * exp_skewed[1]);
        for (std::size_t j = 2; j < 5; ++j) CHECK_NEAR(actual_sk[j], exp_skewed[j], 1e-13);

        // Linear data 1..101: L1 = 51, L2 = 17, T3..T8 = 0
        std::vector<double> lin(101);
        for (int i = 0; i < 101; ++i) lin[static_cast<std::size_t>(i)] = 101 - i;
        auto m8 = bfdata::linear_moments(lin, 8);
        CHECK_NEAR(m8[0], 51.0, 1e-13);
        CHECK_NEAR(m8[1], 17.0, 1e-13);
        for (std::size_t j = 2; j < 8; ++j) CHECK_NEAR(m8[j], 0.0, 1e-11);

        // Bitwise agreement of first 4 with 1-arg linear_moments
        auto m4 = bfdata::linear_moments(skewed);
        for (std::size_t j = 0; j < 4; ++j)
            CHECK_EQ(double_to_bits(m4[j]), double_to_bits(actual_sk[j]));

        // Edge cases
        auto short_m = bfdata::linear_moments({1.0, 2.0, 3.0, 4.0}, 5);
        CHECK_EQ(short_m.size(), std::size_t{5});
        for (double v : short_m) CHECK_TRUE(std::isnan(v));
        CHECK_EQ(bfdata::linear_moments({7.0}, 1)[0], 7.0);
        auto pair_m = bfdata::linear_moments({1.0, 3.0}, 2);
        CHECK_EQ(pair_m[0], 2.0);
        CHECK_EQ(pair_m[1], 1.0);
        CHECK_THROWS(bfdata::linear_moments(small, 0));
    }

    // LinearCoefficientOfVariation (R samlmu fixture)
    {
        const std::vector<double> data{1953, 1939, 1677, 1692, 2051, 2371, 2022, 1521,
                                       1448, 1825, 1363, 1760, 1672, 1603, 1244, 1521,
                                       1783, 1560, 1357, 1673, 1625, 1425, 1688, 1577,
                                       1736, 1640, 1584, 1293, 1277, 1742, 1491};
        auto lm = bfdata::linear_moments(data);
        double lcv = bfdata::linear_coefficient_of_variation(data);
        CHECK_EQ(lcv, lm[1] / lm[0]);
        CHECK_NEAR(lcv, 0.083840379812050572, 1e-15);
        CHECK_TRUE(std::isnan(bfdata::linear_coefficient_of_variation({1.0, 2.0, 3.0})));
    }

    // Median + MedianInPlace (overflow safety, subnormals, NaN, midpoint vs Type 7)
    {
        const double a = 0.4453871940548014;
        const double b = 2.443080064681565;
        std::vector<double> pair{b, 10.0, a, -1.0};
        CHECK_EQ(bfdata::median(pair), 1.4442336293681832);
        CHECK_EQ(bfdata::percentile(pair, 0.5), 1.4442336293681834);
        CHECK_EQ(bfdata::median({-1.0, a, b, 10.0}, true), 1.4442336293681832);
        CHECK_EQ(bfdata::median({7.0}), 7.0);

        const double kMax = std::numeric_limits<double>::max();
        const double kDenorm = std::numeric_limits<double>::denorm_min();
        const double kInf = std::numeric_limits<double>::infinity();
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        CHECK_EQ(bfdata::median({1e308, 1e308}), 1e308);
        CHECK_EQ(bfdata::median({kMax, kMax}), kMax);
        CHECK_EQ(bfdata::median({-kMax, -kMax}), -kMax);
        CHECK_EQ(bfdata::median({kMax, 1.6e308, -1.0, 1e308}), 1.3e308);
        CHECK_EQ(bfdata::median({kDenorm, kDenorm}), kDenorm);
        CHECK_EQ(bfdata::median({1.0, kInf}), kInf);
        CHECK_TRUE(std::isnan(bfdata::median({-kInf, kInf})));
        CHECK_TRUE(std::isnan(bfdata::median({1.0, kNaN, 3.0})));
        CHECK_TRUE(std::isnan(bfdata::median({1.0, 2.0, 3.0, kNaN}, true)));
        CHECK_THROWS(bfdata::median({}));

        std::vector<double> buf{5.0, 1.0, 4.0, 2.0, 99.0};
        CHECK_EQ(bfdata::median_in_place(buf, 4), 3.0);
        CHECK_EQ(buf[4], 99.0);
        std::vector<double> buf_nan{4.0, 1.0, 3.0, 2.0, kNaN};
        CHECK_EQ(bfdata::median_in_place(buf_nan, 4), 2.5);
    }

    // Wilson score interval (SciPy 1.18 exact oracles)
    {
        struct Case {
            double s, n, level, lo, hi;
        };
        const Case cases[] = {
            {5, 20, 0.9, 0.12737716852035774, 0.4322017501601245},
            {0, 10, 0.95, 0.0, 0.27753279986288926},
            {10, 10, 0.95, 0.7224672001371109, 1.0},
            {37, 120, 0.99, 0.21219370709039861, 0.42455728939891313},
        };
        for (const auto& c : cases) {
            auto [lo, hi] = bfdata::wilson_score_interval(c.s, c.n, c.level);
            CHECK_NEAR(lo, c.lo, 1e-12);
            CHECK_NEAR(hi, c.hi, 1e-12);
        }
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();
        CHECK_THROWS(bfdata::wilson_score_interval(1, 0, 0.9));
        CHECK_THROWS(bfdata::wilson_score_interval(1, kInf, 0.9));
        CHECK_THROWS(bfdata::wilson_score_interval(-1, 10, 0.9));
        CHECK_THROWS(bfdata::wilson_score_interval(11, 10, 0.9));
        CHECK_THROWS(bfdata::wilson_score_interval(kNaN, 10, 0.9));
        CHECK_THROWS(bfdata::wilson_score_interval(1, 10, 0.0));
        CHECK_THROWS(bfdata::wilson_score_interval(1, 10, 1.0));
        CHECK_THROWS(bfdata::wilson_score_interval(1, 10, kNaN));
    }

    // Kish effective sample size (including bitwise uniform20 hex oracle)
    {
        CHECK_EQ(double_to_bits(bfdata::effective_sample_size({1.0, 1.0, 2.0})),
                 std::uint64_t{0x4005555555555555ULL});
        CHECK_EQ(bfdata::effective_sample_size({0.37}), 1.0);
        CHECK_EQ(bfdata::effective_sample_size({0.25, 0.25, 0.25, 0.25, 0.25}), 5.0);
        CHECK_EQ(bfdata::effective_sample_size({0.0, 3.0, 0.0, 3.0, 0.0}), 2.0);
        CHECK_EQ(bfdata::effective_sample_size({1.0, 2.0, 3.0, 4.0}), 100.0 / 30.0);
        CHECK_EQ(bfdata::effective_sample_size({8.0, 16.0, 24.0, 32.0}), 100.0 / 30.0);

        const std::uint64_t u20_bits[20] = {
            0x3FEA976A5444CF09ULL, 0x3FD719C00C69D052ULL, 0x3FE67CD723E2D66FULL,
            0x3FEB8617D56B2397ULL, 0x3FE485AC3CCAD327ULL, 0x3FE18C310005D984ULL,
            0x3FE864DF1E625883ULL, 0x3FE6EC0C23E2FD2AULL, 0x3FDDE617C5F0A6D0ULL,
            0x3FE25195683983EEULL, 0x3FE7E1DF6E1BB3F9ULL, 0x3FB045B999E88F78ULL,
            0x3FE4B33563000434ULL, 0x3FE78DC7B5972E73ULL, 0x3FD98543D1B42CD8ULL,
            0x3FE03AD6DB9AC0E9ULL, 0x3FCD46B7B0152A58ULL, 0x3FE4CE6406D938D0ULL,
            0x3FEF14C2BCBB8FE5ULL, 0x3FD31E1D7C71E7F8ULL};
        std::vector<double> u20(20);
        for (std::size_t i = 0; i < 20; ++i) u20[i] = bits_to_double(u20_bits[i]);
        CHECK_EQ(double_to_bits(bfdata::effective_sample_size(u20)),
                 std::uint64_t{0x403177139D037EEDULL});

        CHECK_TRUE(std::isnan(bfdata::effective_sample_size({})));
        CHECK_TRUE(std::isnan(bfdata::effective_sample_size(std::vector<double>(10, 1e-200))));
        CHECK_THROWS(bfdata::effective_sample_size({0.0, 0.0, 0.0}));
        CHECK_THROWS(bfdata::effective_sample_size({1.0, -0.5}));
        CHECK_THROWS(bfdata::effective_sample_size({1.0, std::numeric_limits<double>::quiet_NaN()}));
        CHECK_THROWS(bfdata::effective_sample_size({1.0, std::numeric_limits<double>::infinity()}));
    }
}

void test_statistics_percentiles_and_columns_v230() {
    using PT = pp::PlottingPositionType;

    // Plotting-position percentiles (unweighted): R quantile types 6/5/4 + Gringorten + Median
    const std::vector<double> sample{3, 1, 4, 1, 5, 9, 2, 6};
    const std::vector<double> ks{0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0};
    const std::vector<double> type6{1.0, 1.0, 1.25, 3.5, 5.75, 9.0, 9.0};
    const std::vector<double> type5{1.0, 1.0, 1.5, 3.5, 5.5, 8.1, 9.0};
    const std::vector<double> type4{1.0, 1.0, 1.0, 3.0, 5.0, 6.6, 9.0};
    for (std::size_t i = 0; i < ks.size(); ++i) {
        CHECK_NEAR(bfdata::percentile(sample, ks[i], PT::Weibull), type6[i], 1e-12);
        CHECK_NEAR(bfdata::percentile(sample, ks[i], PT::Hazen), type5[i], 1e-12);
        CHECK_NEAR(bfdata::percentile(sample, ks[i], PT::KaplanMeier), type4[i], 1e-12);
    }
    CHECK_NEAR(bfdata::percentile(sample, 0.5, PT::Gringorten), 3.5, 1e-12);
    CHECK_NEAR(bfdata::percentile(sample, 0.9, PT::Gringorten), 8.244, 1e-12);
    CHECK_NEAR(bfdata::percentile(sample, 0.25, PT::Median), 1.40875, 1e-12);

    // Weibull weight clamping at n = 11, k = 1 - 1/6 and exact order stats at n = 4
    {
        std::vector<double> x11(11);
        for (int i = 0; i < 11; ++i) x11[static_cast<std::size_t>(i)] = i + 1;
        CHECK_EQ(bfdata::percentile(x11, 1.0 - 1.0 / 6.0, PT::Weibull, true), 10.0);
        CHECK_EQ(bfdata::percentile(x11, 1.0 - 1.0 / 6.0, PT::Weibull), 10.0);

        const std::vector<double> four{2.5, 7.25, 11.0, 19.75};
        const std::vector<double> k4{0.2, 0.4, 0.6, 0.8};
        for (std::size_t i = 0; i < 4; ++i)
            CHECK_EQ(bfdata::percentile(four, k4[i], PT::Weibull, true), four[i]);
    }

    // Stable sort preserves -0.0 / +0.0 order in Percentile
    {
        const std::vector<double> zeros{-0.0, 0.0, -0.0};
        CHECK_EQ(double_to_bits(bfdata::percentile(zeros, 0.0)), double_to_bits(-0.0));
        CHECK_EQ(double_to_bits(bfdata::percentile(zeros, 1.0)), double_to_bits(-0.0));
        CHECK_EQ(double_to_bits(bfdata::percentile({0.0, -0.0}, 0.0)), double_to_bits(0.0));
        CHECK_EQ(double_to_bits(bfdata::percentile({0.0, -0.0}, 1.0)), double_to_bits(-0.0));
    }

    // Weighted plotting-position percentiles (scalar + vector)
    {
        const std::vector<double> x{1, 2, 3, 4};
        const std::vector<double> unit{1, 1, 1, 1};
        CHECK_NEAR(bfdata::percentile(x, 0.5, unit, PT::Hazen, true), 2.5, 1e-15);
        CHECK_NEAR(bfdata::percentile(x, 0.25, unit, PT::Hazen, true), 1.5, 1e-15);
        CHECK_EQ(bfdata::percentile(x, 0.1, unit, PT::Hazen, true), 1.0);
        CHECK_EQ(bfdata::percentile(x, 0.9, unit, PT::Hazen, true), 4.0);
        CHECK_NEAR(bfdata::percentile({20.0, 10.0}, 0.5, {3.0, 1.0}, PT::Hazen), 17.5, 1e-14);
        CHECK_NEAR(bfdata::percentile({1.0, 2.0, 3.0}, 0.5, {1.0, 0.0, 1.0}, PT::Hazen, true), 2.0,
                   1e-15);

        const std::vector<double> unordered_k{0.5, 0.1, 0.25, 1.0, 0.0, 0.9, 0.5};
        const std::vector<double> exp_k{2.5, 1.0, 1.5, 4.0, 1.0, 4.0, 2.5};
        auto vec_res = bfdata::percentile(x, unordered_k, unit, PT::Hazen, true);
        CHECK_EQ(vec_res.size(), exp_k.size());
        for (std::size_t j = 0; j < exp_k.size(); ++j) {
            CHECK_NEAR(vec_res[j], exp_k[j], 1e-15);
            CHECK_EQ(double_to_bits(vec_res[j]),
                     double_to_bits(bfdata::percentile(x, unordered_k[j], unit, PT::Hazen, true)));
        }
        CHECK_EQ(bfdata::percentile(x, std::vector<double>{}, unit, PT::Hazen).size(),
                 std::size_t{0});
        CHECK_THROWS(bfdata::percentile(x, 0.5, {1.0, -1.0, 1.0, 1.0}, PT::Hazen));
        CHECK_THROWS(bfdata::percentile({1.0, std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0},
                                        0.5, unit, PT::Hazen));
        CHECK_THROWS(bfdata::percentile(x, 0.5, unit, static_cast<PT>(99)));
    }

    // Column statistics: ColumnMeans, ColumnVariances, ColumnStandardDeviations,
    // ColumnLinearMoments, ColumnPercentiles (Type 7 & plotting-position)
    {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();
        const std::vector<std::vector<double>> m_means = {
            {3, kNaN, kNaN, kNaN},
            {1, 3, kNaN, kInf},
            {4, 1, 7, kNaN},
            {1, -kInf, kNaN, kNaN},
            {5, 4, kNaN, -kInf},
        };
        std::vector<int> excl;
        auto cm = bfdata::column_means(m_means, excl);
        CHECK_NEAR(cm[0], 2.8, 1e-14);
        CHECK_NEAR(cm[1], 8.0 / 3.0, 1e-14);
        CHECK_EQ(cm[2], 7.0);
        CHECK_TRUE(std::isnan(cm[3]));
        CHECK_EQ(excl, (std::vector<int>{0, 2, 4, 5}));

        // Empty 0 x 3 matrix via flat overload
        std::vector<int> empty_excl;
        auto cm0 = bfdata::column_means(std::vector<double>{}, 0, 3, empty_excl);
        CHECK_EQ(cm0.size(), std::size_t{3});
        CHECK_TRUE(std::isnan(cm0[0]));
        CHECK_EQ(empty_excl, (std::vector<int>{0, 0, 0}));

        // ColumnVariances, ColumnStandardDeviations, ColumnLinearMoments
        const std::vector<std::vector<double>> disp_data = {
            {3.2, 101.5, 0.25}, {1.7, 99.25, kNaN},  {4.4, 100.75, 0.5},  {2.9, 98.5, 0.125},
            {5.1, 102.0, kInf}, {3.8, 100.0, 0.75},  {2.2, 101.25, 0.375}, {4.9, 99.75, 1.5},
        };
        auto cv = bfdata::column_variances(disp_data, excl);
        auto csd = bfdata::column_standard_deviations(disp_data);
        const double exp_var[3] = {1.5421428571428573, 1.4464285714285714, 0.24791666666666667};
        const double exp_sd[3] = {1.2418304462135148, 1.2026755886059097, 0.4979123082096552};
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK_NEAR(cv[j], exp_var[j], 2e-16 * exp_var[j]);
            CHECK_NEAR(csd[j], exp_sd[j], 2e-16 * exp_sd[j]);
        }
        CHECK_EQ(excl, (std::vector<int>{0, 0, 2}));

        auto clm = bfdata::column_linear_moments(disp_data, excl);
        CHECK_EQ(clm.size(), std::size_t{4});
        const double exp_lm[4][3] = {
            {3.525, 100.375, 0.5833333333333334},
            {0.7571428571428571, 0.7321428571428571, 0.2833333333333333},
            {-0.05188679245283026, -0.06097560975609756, 0.4264705882352941},
            {-0.04716981132075484, 0.012195121951219513, 0.3382352941176471},
        };
        for (std::size_t r = 0; r < 4; ++r)
            for (std::size_t j = 0; j < 3; ++j)
                CHECK_NEAR(clm[r][j], exp_lm[r][j],
                           1e-13 * std::max(1.0, std::fabs(exp_lm[r][j])));

        // ColumnPercentiles (Type 7)
        const std::vector<std::vector<double>> cp_data = {
            {3, kNaN, kNaN, kNaN}, {1, 3, kNaN, kInf},     {4, 1, 7, kNaN},
            {1, -kInf, kNaN, kNaN}, {5, 4, kNaN, -kInf},   {9, 1, kNaN, kNaN},
            {2, 5, kNaN, kNaN},    {6, 9, kNaN, kNaN},     {kNaN, 2, kNaN, kNaN},
            {kInf, 6, kNaN, kNaN},
        };
        const std::vector<double> k5{0.0, 0.25, 0.5, 0.9, 1.0};
        const std::vector<double> exp_cp{1.0, 1.75, 3.5, 6.9, 9.0};
        auto cp_res = bfdata::column_percentiles(cp_data, k5, excl);
        for (std::size_t i = 0; i < exp_cp.size(); ++i) {
            CHECK_NEAR(cp_res[i][0], exp_cp[i], 1e-12);
            CHECK_EQ(double_to_bits(cp_res[i][0]), double_to_bits(cp_res[i][1]));
            CHECK_EQ(cp_res[i][2], 7.0);
            CHECK_TRUE(std::isnan(cp_res[i][3]));
        }
        CHECK_EQ(excl, (std::vector<int>{2, 2, 9, 10}));

        // ColumnPercentiles (plotting-position: Weibull, Hazen, KaplanMeier)
        const std::vector<std::vector<double>> cpp_data = {
            {3, 1.5}, {1, 2.5}, {4, 0.5},  {1, 7.0},
            {5, kNaN}, {9, 3.0}, {2, -kInf}, {6, 4.0},
        };
        const std::vector<double> k6{0.0, 0.1, 0.25, 0.5, 0.9, 1.0};
        auto cp_w = bfdata::column_percentiles(cpp_data, k6, PT::Weibull, excl);
        CHECK_EQ(excl, (std::vector<int>{0, 2}));
        const double exp_w0[6] = {1.0, 1.0, 1.25, 3.5, 9.0, 9.0};
        const double exp_w1[6] = {0.5, 0.5, 1.25, 2.75, 7.0, 7.0};
        for (std::size_t i = 0; i < 6; ++i) {
            CHECK_NEAR(cp_w[i][0], exp_w0[i], 1e-12);
            CHECK_NEAR(cp_w[i][1], exp_w1[i], 1e-12);
        }
        CHECK_THROWS(bfdata::column_percentiles(std::vector<double>{}, 2, 0, k6, static_cast<PT>(99)));
    }
}

// ---- 3. Correlation -------------------------------------------------------------------------

void test_correlation_v230() {
    // Pearson large offset (1D + matrix)
    {
        constexpr int n = 500;
        std::vector<double> x(n), y(n);
        for (int i = 0; i < n; ++i) {
            x[static_cast<std::size_t>(i)] = 1e9 + (i % 10) * 0.1;
            y[static_cast<std::size_t>(i)] = 2e9 - (i % 7) * 0.3 + (i % 10) * 0.05;
        }
        const double exact = 0.22979238343446176;
        const double tol = 2.0 * 2.7755575615628914e-17;
        CHECK_NEAR(bfdata::pearson(x, y), exact, tol);

        for (int p : {2, 9}) {
            std::vector<std::vector<double>> cols(static_cast<std::size_t>(p),
                                                  std::vector<double>(n));
            cols[0] = x;
            cols[1] = y;
            for (int j = 2; j < p; ++j)
                for (int i = 0; i < n; ++i)
                    cols[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] =
                        1e6 * j + ((i * j) % 13) * 0.25;
            auto r = bfdata::pearson_matrix(cols);
            CHECK_NEAR(r[0][1], exact, tol);
            CHECK_EQ(r[0][1], r[1][0]);
            CHECK_NEAR(r[0][0], 1.0, 1e-15);
        }
    }

    // Kendall's tau: NaN propagation, infinities, extreme values, Knight vs PairLoop bit-exact
    {
        const double kNaN = std::numeric_limits<double>::quiet_NaN();
        const double kInf = std::numeric_limits<double>::infinity();
        CHECK_TRUE(std::isnan(bfdata::kendalls_tau({1.0, kNaN, 3.0}, {1.0, 2.0, 3.0})));
        CHECK_TRUE(std::isnan(bfdata::kendalls_tau({1.0, 2.0, 3.0}, {1.0, 2.0, kNaN})));
        CHECK_NEAR(bfdata::kendalls_tau({-kInf, 0.0, kInf}, {-1e308, 0.0, 1e308}), 1.0, 1e-15);
        CHECK_NEAR(bfdata::kendalls_tau({-kInf, 0.0, kInf}, {1e308, 0.0, -1e308}), -1.0, 1e-15);
        CHECK_NEAR(bfdata::kendalls_tau({1.0, 2.0, kInf, 4.0}, {1.0, 2.0, 3.0, 0.0}),
                   1.0 / 3.0, 1e-15);
        CHECK_NEAR(bfdata::kendalls_tau({1e-170, 2e-170, 3e-170}, {1e-170, 2e-170, 3e-170}), 1.0,
                   1e-15);
        CHECK_TRUE(std::isnan(bfdata::kendalls_tau({5.0, 5.0, 5.0}, {1.0, 2.0, 3.0})));

        // Large n = 70,000 Knight path (exceeds int32 pair count n*(n-1)/2 > 2^31)
        {
            constexpr int n70k = 70000;
            std::vector<double> lx(n70k), ly(n70k);
            for (int i = 0; i < n70k; ++i) {
                lx[static_cast<std::size_t>(i)] =
                    static_cast<double>((static_cast<std::int64_t>(7919) * i) % 70001) / 70001.0;
                ly[static_cast<std::size_t>(i)] =
                    lx[static_cast<std::size_t>(i)] +
                    static_cast<double>((static_cast<std::int64_t>(104729) * i) % 70003) / 70003.0;
            }
            CHECK_NEAR(bfdata::kendalls_tau(lx, ly), 0.5005251658697164, 1e-14);
        }

        MersenneTwister rng(12345U);
        for (int n : {48, 49, 100, 257}) {
            for (int scenario = 0; scenario < 6; ++scenario) {
                std::vector<double> x(static_cast<std::size_t>(n));
                std::vector<double> y(static_cast<std::size_t>(n));
                for (int i = 0; i < n; ++i) {
                    const double u = rng.next_double();
                    const double v = rng.next_double();
                    const std::size_t idx = static_cast<std::size_t>(i);
                    switch (scenario) {
                        case 0: x[idx] = u; y[idx] = u + v; break;
                        case 1: x[idx] = std::floor(10.0 * u); y[idx] = std::floor(5.0 * v); break;
                        case 2: x[idx] = std::floor(2.0 * u); y[idx] = std::floor(3.0 * (u + v)); break;
                        case 3: x[idx] = u < 0.5 ? 0.0 : -0.0; y[idx] = v < 0.3 ? -0.0 : v; break;
                        case 4: x[idx] = 7.0; y[idx] = v; break;
                        default: x[idx] = 1e6 * (u - 0.5); y[idx] = -std::round(x[idx] * 10.0) / 10.0 + 1e-3 * v; break;
                    }
                }
                const double fast = bfdata::kendalls_tau(x, y);
                const double pairs = bfdata::detail::kendalls_tau_pairs(x, y);
                if (std::isnan(pairs)) {
                    CHECK_TRUE(std::isnan(fast));
                } else {
                    CHECK_EQ(double_to_bits(fast), double_to_bits(pairs));
                }
            }
        }
    }
}

// ---- 4. GoodnessOfFit -----------------------------------------------------------------------

void test_goodness_of_fit_v230() {
    using bfdata::GoodnessOfFit;

    // PBIAS Moriasi sign flip: 100 * sum(O - M) / sum(O)
    {
        const std::vector<double> obs{2.5, 0.0, 2.1, 1.4, 3.2, 2.8, 1.9, 0.5};
        const std::vector<double> mod{3.0, -0.5, 2.0, 1.5, 3.0, 2.9, 2.1, 0.8};
        // sum(O) = 14.4, sum(M) = 14.8 => 100 * (14.4 - 14.8) / 14.4 = -2.7777777777...
        CHECK_NEAR(GoodnessOfFit::pbias(obs, mod), -2.7777777777777777, 1e-12);
        // Underprediction (M < O) -> positive PBIAS
        CHECK_NEAR(GoodnessOfFit::pbias({10.0, 20.0}, {8.0, 16.0}), 20.0, 1e-12);
    }

    // KS and AD unsorted by default vs data_is_sorted = true
    {
        dist::Normal norm(100.0, 15.0);
        std::vector<double> sorted(30);
        for (int i = 1; i <= 30; ++i)
            sorted[static_cast<std::size_t>(i - 1)] = norm.inverse_cdf(i / 31.0);
        std::vector<double> reversed(sorted.rbegin(), sorted.rend());
        const double first_before = reversed[0];

        CHECK_EQ(double_to_bits(GoodnessOfFit::kolmogorov_smirnov(reversed, norm)),
                 double_to_bits(GoodnessOfFit::kolmogorov_smirnov(sorted, norm, true)));
        CHECK_EQ(double_to_bits(GoodnessOfFit::anderson_darling(reversed, norm)),
                 double_to_bits(GoodnessOfFit::anderson_darling(sorted, norm, true)));
        CHECK_EQ(reversed[0], first_before);  // input not mutated
    }

    // ColumnKolmogorovSmirnovUniform and ColumnAndersonDarlingUniform (mpmath oracles)
    {
        const std::vector<std::vector<double>> u = {
            {0.005265, 0.300166, 0.215309}, {0.225207, 0.303032, 0.278426},
            {0.25487, 0.445076, 0.504548},  {0.467935, 0.821228, 0.775686},
            {0.553497, 0.897214, 0.792662}, {0.622179, 0.98896, 0.797069},
            {0.625095, 0.9955, 0.873553},
        };
        const double exp_ks[3] = {0.37490500000000004, 0.3926565714285714, 0.34711457142857144};
        const double exp_ad[3] = {1.0562773559099412, 2.6612933600570794, 0.8797609734630033};
        auto d = GoodnessOfFit::column_kolmogorov_smirnov_uniform(u);
        auto a = GoodnessOfFit::column_anderson_darling_uniform(u);
        const dist::Uniform unif(0.0, 1.0);
        for (std::size_t j = 0; j < 3; ++j) {
            CHECK_NEAR(d[j], exp_ks[j], 1e-15);
            CHECK_NEAR(a[j], exp_ad[j], 1e-14);
            std::vector<double> col(7);
            for (std::size_t i = 0; i < 7; ++i) col[i] = u[i][j];
            CHECK_EQ(double_to_bits(d[j]),
                     double_to_bits(GoodnessOfFit::kolmogorov_smirnov(col, unif)));
            CHECK_EQ(double_to_bits(a[j]),
                     double_to_bits(GoodnessOfFit::anderson_darling(col, unif)));
        }

        CHECK_EQ(GoodnessOfFit::column_anderson_darling_uniform(
                     std::vector<std::vector<double>>{{0.0}, {0.5}})[0],
                 std::numeric_limits<double>::infinity());
        CHECK_EQ(GoodnessOfFit::column_kolmogorov_smirnov_uniform(std::vector<double>{}, 3, 0).size(),
                 std::size_t{0});
        CHECK_THROWS(GoodnessOfFit::column_anderson_darling_uniform(std::vector<double>{}, 0, 2));
        CHECK_THROWS(GoodnessOfFit::column_kolmogorov_smirnov_uniform(
            std::vector<std::vector<double>>{{0.5}, {0.25}}));
        CHECK_THROWS(GoodnessOfFit::column_kolmogorov_smirnov_uniform(
            std::vector<std::vector<double>>{{0.5}, {std::numeric_limits<double>::quiet_NaN()}}));
        CHECK_THROWS(GoodnessOfFit::column_anderson_darling_uniform(
            std::vector<std::vector<double>>{{-0.1}, {0.5}}));
        CHECK_THROWS(GoodnessOfFit::column_anderson_darling_uniform(
            std::vector<std::vector<double>>{{0.5}, {1.5}}));
    }
}

// ---- 5. HypothesisTests ---------------------------------------------------------------------

void test_hypothesis_tests_v230() {
    // FtestModels (one-sided, df_numerator = df_restricted - df_full)
    {
        double f = 0.0, p = 0.0;
        ht::f_test_models(100.0, 40.0, 9, 7, f, p);
        CHECK_NEAR(f, 5.25, 1e-12);
        CHECK_NEAR(p, 0.04047715405015526, 1e-14);

        ht::f_test_models(1224.32, 720.27, 49, 48, f, p);
        CHECK_NEAR(p, 5.134738187407378e-07, 5.134738187407378e-07 * 1e-8);

        ht::f_test_models(40.0, 40.0, 9, 7, f, p);
        CHECK_EQ(f, 0.0);
        CHECK_EQ(p, 1.0);

        ht::f_test_models(30.0, 40.0, 9, 7, f, p);
        CHECK_TRUE(f < 0.0);
        CHECK_EQ(p, 1.0);

        ht::f_test_models(std::numeric_limits<double>::quiet_NaN(), 40.0, 9, 7, f, p);
        CHECK_TRUE(std::isnan(p));

        CHECK_THROWS(ht::f_test_models(100.0, 40.0, 7, 9, f, p));
        CHECK_THROWS(ht::f_test_models(100.0, 40.0, 7, 7, f, p));
        CHECK_THROWS(ht::f_test_models(100.0, 40.0, 7, 0, f, p));
    }

    // JarqueBeraTest (raw central moments; SciPy 1.17.1 exact values)
    {
        const std::vector<double> data126{
            -17.82175266, -2.33394663, 4.66366786,  6.77181741,  48.09893105,  -28.26940615,
            -9.98265593,  -0.87518792, 14.97758789, -0.54200675, 8.80374205,   -3.40846222,
            -3.35109891,  -12.98362149, -1.42481547, 18.5800533, 10.86238267,  -13.65904345,
            1.76995771,   13.91485418, 10.8528196,  -11.69442361, -11.6048953, 5.89082943,
            -13.20258835, 3.93329214,  2.62990935,  -4.00680666, 18.4215721,   0.14773234,
            10.20778973,  -7.41284797, 8.42081407,  35.41116192, 59.37166512,  9.36721778,
            22.37395361,  22.9971476,  13.47067667, -18.98066759, -22.84094314, 16.7108515,
            18.72618308,  29.97227498, -16.078326,  -0.26901107, -0.05773469,  14.44571902,
            -7.23727541,  18.87940528, -10.55665291, -0.40463948, 1.1599797,   -9.47746043,
            -8.83651712,  -0.1277879,  -7.43500345, 18.02267959, 10.38996171,  6.73008507,
            -0.78965999,  -6.63662283, -0.26534812, -18.26597299, 10.68284417, 4.14715065,
            -22.73605154, 0.38107214,  17.99480125, 4.67217999,  -7.55979566,  -5.02964486,
            10.07853161,  -10.20580542, -3.83664015, -3.13645528, -4.30412819, 12.06651361,
            16.46249676,  -0.77303738, 10.72787315, 12.09162065, 8.22959713,   5.86544228,
            -11.14598952, 9.55434186,  -4.24740884, -2.84574008, -7.08625811,  0.80619592,
            12.92545548,  -3.22668772, -25.39204102, 9.92546076, -3.16982112,  18.60432604,
            -14.00214643, 1.17374306,  -13.04390662, 24.21704845, 3.82716675,  -5.17619789,
            -8.06288031,  4.1033081,   -13.36564786, -15.91238602, -25.39452748, 18.80121063,
            7.80923857,   -6.8516946,  6.54494797,  26.80612853, 4.65921504,   23.73597901,
            44.15782916,  2.64243694,  -24.27815428, 40.02096079, 6.5730404,   25.71086816,
            28.14206721,  55.47192889, -14.9762203, -10.03718017, 38.03084527, 7.20256442};
        CHECK_NEAR(ht::jarque_bera_test(data126), 3.443778022828376e-05,
                   3.443778022828376e-05 * 1e-8);
        CHECK_NEAR(ht::jarque_bera_test({4, 5, 5, 6, 9, 12, 13, 14, 14, 19, 22, 24, 25}),
                   0.605310412198013, 1e-12);
        CHECK_NEAR(ht::jarque_bera_test({2.1, 3.5, 1.2, 8.9, 4.4, 5.0, 3.3, 2.8, 7.7, 6.1, 0.9, 4.2}),
                   0.6910990901340825, 1e-12);
    }

    // MannWhitneyTest odd product (5 x 17; SciPy 1.17.1 exact value)
    {
        const std::vector<double> s1{1.1, 2.3, 3.2, 4.8, 5.0};
        const std::vector<double> s2{2.0, 3.5, 4.1, 5.5, 6.2, 7.7, 8.1, 9.4, 10.3,
                                     11.0, 12.5, 13.1, 14.2, 15.6, 16.0, 17.3, 18.9};
        CHECK_NEAR(ht::mann_whitney_test(s1, s2), 0.00687292391731027,
                   0.00687292391731027 * 1e-6);
    }

    // EqualVarianceTtest single-value sample (both orders; SciPy 1.17.1)
    CHECK_NEAR(ht::equal_variance_t_test({1.0}, {1.0, 2.0, 3.0}), 0.47776703213290644, 1e-12);
    CHECK_NEAR(ht::equal_variance_t_test({1.0, 2.0, 3.0}, {1.0}), 0.47776703213290644, 1e-12);

    // T-tests & LinearTrendTest use 2.0 * StudentT(df).ccdf(|t|)
    {
        const std::vector<double> t_idx{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        const std::vector<double> y{2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.3};
        CHECK_NEAR(ht::linear_trend_test(t_idx, y), 8.7635426585689750e-14, 1e-13);

        const std::vector<double> a{10.0, 10.001, 9.999, 10.0005};
        const std::vector<double> c{15.0, 15.0011, 14.9992, 15.0008};
        CHECK_NEAR(ht::paired_t_test(a, c), 4.744656587997517e-15, 1e-14);
    }

    // TwoSampleKolmogorovSmirnov (SciPy 1.17.1 exact rationals + randomized)
    {
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({1.0, 2.0, 3.0}, {2.0, 3.0, 4.0}), 1.0 / 3.0);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({0.0, 1.0, 1.0}, {1.0, 1.0, 1.0}), 1.0 / 3.0);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({1.0, 1.0, 2.0, 2.0, 3.0},
                                                   {1.0, 2.0, 2.0, 2.0, 5.0, 6.0}),
                 1.0 / 3.0);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({1.0, 1.0, 2.0},
                                                   {1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0}),
                 11.0 / 21.0);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({-3.2, -1.0, 0.0, 0.4, 2.2, 2.2, 7.5},
                                                   {-1.0, 0.4, 0.4, 1.9, 3.3}),
                 0.22857142857142856);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({0.5},
                                                   {0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.5, 0.6, 0.7}),
                 0.7);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({7.0, 7.0}, {7.0, 7.0, 7.0}), 0.0);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov({2.0, 2.0}, {5.0, 5.0, 5.0}), 1.0);

        std::vector<double> a(40), b(31);
        for (std::size_t i = 0; i < 40; ++i) a[i] = static_cast<double>((i * 7) % 23) / 4.0;
        for (std::size_t i = 0; i < 31; ++i) b[i] = static_cast<double>((i * 5) % 17) / 3.0 + 0.5;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov(a, b), 0.12419354838709677);
        CHECK_EQ(ht::two_sample_kolmogorov_smirnov(a, b), ht::two_sample_kolmogorov_smirnov(b, a));

        CHECK_THROWS(ht::two_sample_kolmogorov_smirnov({}, {1.0, 2.0}));
        CHECK_THROWS(ht::two_sample_kolmogorov_smirnov({1.0, 2.0}, {2.0, 1.0}));
        CHECK_THROWS(ht::two_sample_kolmogorov_smirnov(
            {1.0, std::numeric_limits<double>::quiet_NaN()}, {1.0, 2.0}));
        CHECK_THROWS(ht::two_sample_kolmogorov_smirnov(
            {1.0, 2.0}, {1.0, std::numeric_limits<double>::infinity()}));
    }

    // HartiganDip & HartiganDipTest (R diptest 0.77.2 exact values)
    {
        CHECK_EQ(ht::hartigan_dip({}), 0.0);
        CHECK_EQ(ht::hartigan_dip({5.0}), 0.5);
        CHECK_EQ(ht::hartigan_dip({1.0, 2.0}), 0.25);
        CHECK_EQ(ht::hartigan_dip({4.0, 1.0, 3.0, 2.0}), 0.125);
        CHECK_NEAR(ht::hartigan_dip({3.0, 3.0, 3.0, 3.0, 3.0}), 0.1, 1e-15);
        CHECK_NEAR(ht::hartigan_dip({1, 1, 1, 2, 2, 5, 5, 5, 5, 9}), 0.1875, 1e-15);
        CHECK_NEAR(ht::hartigan_dip({0.5, 1.5, 1.5, 2, 2, 2, 2.5, 3, 7, 7.5, 8, 8, 8.5, 9, 9}),
                   0.15555555555555556, 1e-15);
        CHECK_NEAR(ht::hartigan_dip({1, 0.5, -1, 0.5, -0.5, -1, 1, 1, -1, 0.5, 2.5, 1, -0.5, 0.5,
                                     -1.5, 0.5, -2, 2.5, -1, 1}),
                   0.125, 1e-15);
        CHECK_NEAR(
            ht::hartigan_dip({-0.2600038160874425, -0.16285100167438976, -0.90087458650539542,
                              -0.23135597425869309, 0.86195506130218913, 0.3763467681724586,
                              -0.17715607751019694, -0.085177164177269976, -0.43612827351821809,
                              1.4237823458859504, 3.416678901465473, 3.8604758569957012,
                              3.6775664316148138, 3.0153586596756199, 2.0927864607817059,
                              1.2240458252098512, 3.6884804177102644, 2.4817555475005166,
                              1.5391226578204371, 3.8898272439175168}),
            0.086314958296960093, 1e-15);

        const std::vector<double> bimodal{
            -2.1, -1.7, -1.5, -1.2, -1.1, -0.9, -0.6, -0.4, -0.3, -0.1, 0.2, 0.4, 0.6, 0.9, 1.3,
            4.1,  4.4,  4.6,  4.8,  5.0,  5.1,  5.3,  5.6,  5.9,  6.2,  6.5, 6.8, 7.0, 7.4, 8.0};
        CHECK_NEAR(ht::hartigan_dip(bimodal), 0.10710382513661201, 1e-15);
        const double p_dip = ht::hartigan_dip_test(bimodal);
        CHECK_NEAR(p_dip, 0.0048, 0.006);
        CHECK_EQ(p_dip, ht::hartigan_dip_test(bimodal));

        std::vector<double> quantiles(40);
        for (int i = 0; i < 40; ++i)
            quantiles[static_cast<std::size_t>(i)] = dist::Normal::standard_z((i + 0.5) / 40.0);
        CHECK_NEAR(ht::hartigan_dip(quantiles), 1.0 / 80.0, 1e-15);
        CHECK_EQ(ht::hartigan_dip_test(quantiles, 200), 1.0);
        CHECK_EQ(ht::hartigan_dip_test({1.0, 2.0, 5.0}), 1.0);
        CHECK_EQ(ht::hartigan_dip_test({3.0, 3.0, 3.0, 3.0, 3.0, 3.0}, 100), 1.0);

        CHECK_THROWS(ht::hartigan_dip({1.0, std::numeric_limits<double>::quiet_NaN(), 3.0}));
        CHECK_THROWS(ht::hartigan_dip({1.0, std::numeric_limits<double>::infinity(), 3.0}));
        CHECK_THROWS(ht::hartigan_dip_test(bimodal, 0));
    }

    // UnimodalityTest parametric bootstrap overload
    {
        const std::vector<double> unimodal{4.5, 5.2, 5.1, 4.9, 5.0, 5.3, 5.4, 4.8, 4.7, 5.2,
                                           5.1, 4.6, 5.0, 5.3, 5.1, 4.9, 5.2, 5.0, 4.8, 5.3,
                                           4.9, 5.1, 5.2, 4.8, 5.0, 5.1, 5.2, 4.7, 5.3, 5.0};
        const std::vector<double> bimodal{3.8, 3.9, 4.0, 3.9, 4.0, 4.1, 4.0, 3.8, 3.9, 4.0,
                                          4.1, 4.0, 3.9, 4.0, 4.0, 4.3, 4.4, 4.4, 4.5, 4.4,
                                          4.3, 4.4, 4.5, 4.4, 4.3, 4.4, 4.4, 4.5, 4.4, 4.3};
        const double p_uni = ht::unimodality_test(unimodal, 39);
        CHECK_EQ(p_uni, ht::unimodality_test(unimodal, 39));
        CHECK_TRUE(p_uni > 0.2);
        CHECK_NEAR(ht::unimodality_test(bimodal, 39), 1.0 / 40.0, 1e-15);
        CHECK_NEAR(ht::unimodality_test(unimodal), 0.4142441, 1e-4);
        CHECK_THROWS(ht::unimodality_test(unimodal, 0));
        CHECK_THROWS(ht::unimodality_test({1.0, 2.0, 3.0}, 39));
    }
}

// ---- 6. LinearRegression --------------------------------------------------------------------

void test_linear_regression_v230() {
    const linalg::Matrix x(10, 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    const linalg::Vector y({2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.3});
    reg::LinearRegression lm(x, y, true, {"xvar"}, "yvar");

    // ParameterTStats and ParameterNames (R 4.4.3)
    CHECK_EQ(lm.parameter_t_stats().size(), std::size_t{2});
    CHECK_NEAR(lm.parameter_t_stats()[0], -0.16507636548263524, 1e-9);
    CHECK_NEAR(lm.parameter_t_stats()[1], 103.07900051329966, 1e-7);
    CHECK_EQ(lm.parameter_t_stats()[1], lm.parameters()[1] / lm.parameter_standard_errors()[1]);
    CHECK_EQ(lm.parameter_names(), (std::vector<std::string>{"Intercept", "xvar"}));

    reg::LinearRegression no_intercept(x, y, false, {"xvar"});
    CHECK_EQ(no_intercept.parameter_names(), (std::vector<std::string>{"xvar"}));
    reg::LinearRegression unnamed(linalg::Matrix(5, 1, {1, 2, 3, 4, 5}),
                                  linalg::Vector({1.1, 1.9, 3.2, 3.9, 5.1}));
    CHECK_EQ(unnamed.parameter_names(),
             (std::vector<std::string>{"Intercept", std::string("\xCE\xB2" "1")}));

    // PredictionIntervals with leverage (R 4.4.3 predict(..., interval = "prediction", level = 0.95))
    auto pi = lm.prediction_intervals(linalg::Matrix(2, 1, {5.5, 15.0}), 0.05);
    CHECK_NEAR(pi(0, 0), 10.621058435825319, 1e-9);
    CHECK_NEAR(pi(0, 1), 11.478941564174683, 1e-9);
    CHECK_NEAR(pi(0, 2), 11.050000000000001, 1e-9);
    CHECK_NEAR(pi(1, 0), 29.565130247455052, 1e-9);
    CHECK_NEAR(pi(1, 1), 30.776687934363132, 1e-9);
    CHECK_NEAR(pi(1, 2), 30.170909090909092, 1e-9);

    // Summary executes cleanly and contains expected fields
    auto lines = lm.summary();
    CHECK_TRUE(lines.size() > 10);
    bool saw_xvar = false;
    bool saw_fstat = false;
    for (const auto& line : lines) {
        if (line.find("xvar") != std::string::npos) saw_xvar = true;
        if (line.find("F-statistic: 10625.3") != std::string::npos) saw_fstat = true;
    }
    CHECK_TRUE(saw_xvar);
    CHECK_TRUE(saw_fstat);
}

// ---- 7. BoxCox & YeoJohnson -----------------------------------------------------------------

void test_box_cox_and_yeo_johnson_v230() {
    using bfdata::BoxCox;
    using bfdata::YeoJohnson;

    const std::vector<double> sample{1,  3,  59, 1, 6,  4,  9, 13, 5, 84, 35, 8,
                                     31, 34, 9,  1, 35, 66, 1, 65, 4, 68, 46};

    // BoxCox full normal constant (SciPy 1.17.1)
    CHECK_NEAR(BoxCox::log_likelihood(sample, 0.25), -97.16918601907129, 1e-10);

    // BoxCox::try_fit_lambda
    double lambda = 0.0;
    CHECK_TRUE(BoxCox::try_fit_lambda(sample, lambda));
    CHECK_EQ(double_to_bits(lambda), double_to_bits(BoxCox::fit_lambda(sample)));
    CHECK_NEAR(lambda, 0.1314482, 1e-6);
    for (const auto& bad : std::vector<std::vector<double>>{
             {}, {2.0}, {3.0, 3.0, 3.0}, {1.0, -2.0, 4.0},
             {1.0, std::numeric_limits<double>::quiet_NaN(), 4.0}}) {
        CHECK_TRUE(!BoxCox::try_fit_lambda(bad, lambda));
        CHECK_TRUE(std::isnan(lambda));
    }

    // BoxCox::derivative (NumPy + finite differences + domain NaNs)
    const double xs[5] = {0.5, 1.2, 2.0, 3.3, 4.1};
    const double exp_d[5] = {1.23114441, 0.94677248, 0.8122524, 0.69894953, 0.6548847};
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(BoxCox::derivative(xs[i], 0.7), exp_d[i], 1e-8);
        CHECK_NEAR(BoxCox::derivative(xs[i], 0.0), 1.0 / xs[i], 1e-15);
        for (double lam : {-2.5, -0.4, 0.3, 1.0, 2.0}) {
            const double h = 1e-6 * xs[i];
            const double fd =
                (BoxCox::transform(xs[i] + h, lam) - BoxCox::transform(xs[i] - h, lam)) / (2.0 * h);
            CHECK_NEAR(BoxCox::derivative(xs[i], lam), fd, 1e-6 * std::fabs(fd));
        }
    }
    CHECK_TRUE(std::isnan(BoxCox::derivative(0.0, 0.5)));
    CHECK_TRUE(std::isnan(BoxCox::derivative(-1.0, 0.5)));
    CHECK_TRUE(std::isnan(BoxCox::derivative(2.0, 5.5)));

    // YeoJohnson full normal constant (SciPy 1.17.1)
    CHECK_NEAR(YeoJohnson::log_likelihood({-1.5, -0.3, 0.2, 0.8, 1.4, 2.2, 3.9, 5.1}, 0.7),
               -16.78847767213403, 1e-10);
}

// ---- 8. Histogram ---------------------------------------------------------------------------

void test_histogram_v230() {
    bfdata::Histogram odd({0.0, 10.0, 10.0});
    CHECK_EQ(odd.number_of_bins(), 4);
    CHECK_NEAR(odd.median(), 8.75, 1e-12);

    bfdata::Histogram even({0.0, 0.0, 10.0, 10.0});
    CHECK_EQ(even.number_of_bins(), 5);
    CHECK_NEAR(even.median(), 1.0, 1e-12);
}

// ---- 9. RunningStatistics & RunningCovarianceMatrix -----------------------------------------

void test_running_statistics_and_covariance_v230() {
    // PopulationVariance / PopulationStandardDeviation at n == 1
    bfdata::RunningStatistics one({5.0});
    CHECK_EQ(one.population_variance(), 0.0);
    CHECK_EQ(one.population_standard_deviation(), 0.0);
    CHECK_EQ(one.population_variance(), bfdata::population_variance({5.0}));
    CHECK_TRUE(std::isnan(one.variance()));

    bfdata::RunningStatistics empty;
    CHECK_TRUE(std::isnan(empty.population_variance()));
    CHECK_TRUE(std::isnan(empty.population_standard_deviation()));

    // Combine with total > 2,097,151 (3,000,000 total via O(1) from_state or direct push)
    {
        // Two-point constant groups: 1,500,000 zeros and 1,500,000 threes have exact m2=m3=m4=0.
        auto a = bfdata::RunningStatistics::from_state(1500000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        auto b = bfdata::RunningStatistics::from_state(1500000, 3.0, 0.0, 0.0, 0.0, 3.0, 3.0);
        auto c = bfdata::RunningStatistics::combine(a, b);
        const double n = 3000000.0;
        CHECK_EQ(c.count(), std::int64_t{3000000});
        CHECK_NEAR(c.mean(), 1.5, 1e-12);
        CHECK_NEAR(c.population_variance(), 2.25, 1e-12);
        CHECK_NEAR(c.population_skewness(), 0.0, 1e-12);
        CHECK_NEAR(c.population_kurtosis(), -2.0, 1e-9);
        const double g2 =
            (n * n - 1.0) / ((n - 2.0) * (n - 3.0)) * (-2.0 + 6.0 / (n + 1.0));
        CHECK_NEAR(c.kurtosis(), g2, 1e-9);
    }

    // Clear resets bit-for-bit to a fresh instance
    {
        bfdata::RunningStatistics rs({100.0, -3.0, 7.5, 42.0, 1e6});
        rs.clear();
        CHECK_EQ(rs.count(), std::int64_t{0});
        CHECK_TRUE(std::isnan(rs.mean()));
        CHECK_TRUE(std::isnan(rs.minimum()));
        CHECK_TRUE(std::isnan(rs.maximum()));
        CHECK_TRUE(std::isnan(rs.variance()));

        const std::vector<double> vals{1.25, 3.5, -2.75, 8.125, 4.0, 0.3};
        rs.push(vals);
        bfdata::RunningStatistics fresh(vals);
        CHECK_EQ(rs.count(), fresh.count());
        CHECK_EQ(double_to_bits(rs.mean()), double_to_bits(fresh.mean()));
        CHECK_EQ(double_to_bits(rs.variance()), double_to_bits(fresh.variance()));
        CHECK_EQ(double_to_bits(rs.skewness()), double_to_bits(fresh.skewness()));
        CHECK_EQ(double_to_bits(rs.kurtosis()), double_to_bits(fresh.kurtosis()));
    }

    // RunningCovarianceMatrix identity prior + length check after n += 1
    {
        bfdata::RunningCovarianceMatrix rcm(2);
        rcm.push({1.0, 2.0});
        rcm.push({2.0, 1.0});
        rcm.push({4.0, 5.0});
        rcm.push({3.0, 3.0});
        auto sc = rcm.sample_covariance();
        CHECK_NEAR(sc(0, 0) - 1.0 / 3.0, 5.0 / 3.0, 1e-14);
        CHECK_NEAR(sc(0, 1), 5.5 / 3.0, 1e-14);
        CHECK_NEAR(sc(1, 0), 5.5 / 3.0, 1e-14);
        CHECK_NEAR(sc(1, 1) - 1.0 / 3.0, 8.75 / 3.0, 1e-14);

        const int n_before = rcm.n();
        CHECK_THROWS(rcm.push({1.0, 2.0, 3.0}));
        CHECK_EQ(rcm.n(), n_before + 1);
    }
}

// ---- 10. GlobalSensitivity ------------------------------------------------------------------

void test_global_sensitivity_v230() {
    // Tied outputs in BorgonovoDelta
    std::vector<double> x(200), constant(200, 3.0), parity(200);
    for (int i = 0; i < 200; ++i) {
        x[static_cast<std::size_t>(i)] = static_cast<double>(i);
        parity[static_cast<std::size_t>(i)] = static_cast<double>(i % 2);
    }
    CHECK_EQ(gs::borgonovo_delta(x, constant), 0.0);
    CHECK_NEAR(gs::borgonovo_delta(x, parity), 0.0, 1e-15);

    // PAWN matches TwoSampleKolmogorovSmirnov per bin bit-for-bit
    MersenneTwister rng(77U);
    std::vector<double> sx(200), sy(200);
    for (std::size_t i = 0; i < 200; ++i) {
        sx[i] = rng.next_double();
        sy[i] = std::sin(3.0 * sx[i]) + 0.3 * rng.next_double();
    }
    const int bins = 10;
    auto pawn_vals = gs::pawn(sx, sy, bins);
    auto order = gs::detail::sort_indices_by(sx);
    std::vector<double> sorted_y(sy);
    std::sort(sorted_y.begin(), sorted_y.end());
    for (int b = 0; b < bins; ++b) {
        const std::size_t start = static_cast<std::size_t>(b) * 200 / bins;
        const std::size_t end = static_cast<std::size_t>(b + 1) * 200 / bins;
        std::vector<double> bin_y;
        for (std::size_t i = start; i < end; ++i) bin_y.push_back(sy[order[i]]);
        std::sort(bin_y.begin(), bin_y.end());
        CHECK_EQ(double_to_bits(pawn_vals[static_cast<std::size_t>(b)]),
                 double_to_bits(ht::two_sample_kolmogorov_smirnov(bin_y, sorted_y)));
    }
}

// ---- 11. Autocorrelation --------------------------------------------------------------------

void test_autocorrelation_v230() {
    using AC = bfdata::Autocorrelation;
    using Type = AC::Type;

    // 10-point uncentered exact rational oracles
    {
        const std::vector<double> sample{0.3, -1.2, 0.8, 0.5, -0.7, 1.1, -0.4, -0.9, 0.6, 0.2};
        const double exp_cov[4] = {0.549, -0.254, -0.15, 0.288};
        const double exp_acf[4] = {1.0, -0.46265938069216755, -0.273224043715847,
                                   0.5245901639344263};
        const double exp_pacf[3] = {-0.46265938069216755, -0.6199886020642927,
                                    0.06813084015755634};
        auto c = AC::function(sample, 3, Type::Covariance, false);
        auto r = AC::function(sample, 3, Type::Correlation, false);
        auto p = AC::function(sample, 3, Type::Partial, false);
        CHECK_TRUE(c.has_value() && r.has_value() && p.has_value());
        for (std::size_t k = 0; k <= 3; ++k) {
            CHECK_EQ((*c)[k][0], static_cast<double>(k));
            CHECK_NEAR((*c)[k][1], exp_cov[k], 1e-15);
            CHECK_NEAR((*r)[k][1], exp_acf[k], 1e-15);
        }
        for (std::size_t k = 0; k < 3; ++k) {
            CHECK_EQ((*p)[k][0], static_cast<double>(k + 1));
            CHECK_NEAR((*p)[k][1], exp_pacf[k], 1e-14);
        }

        // Default 3-arg matches centered = true bit-for-bit
        auto def_acf = AC::function(sample, 3);
        auto cen_acf = AC::function(sample, 3, Type::Correlation, true);
        for (std::size_t k = 0; k <= 3; ++k)
            CHECK_EQ(double_to_bits((*def_acf)[k][1]), double_to_bits((*cen_acf)[k][1]));
    }

    // 200-point uncentered exact ratios to lag 20 (4-lag-blocked sweep)
    {
        constexpr int n = 200;
        constexpr int lag_max = 20;
        std::vector<double> x(n);
        for (int t = 0; t < n; ++t)
            x[static_cast<std::size_t>(t)] =
                ((t * 37) % 101 - 50) / 10.0 + 0.3 * ((t * 53) % 17 - 8) / 7.0;
        const double exact[21] = {
            1.0,                 -0.3787176557080698,  -0.1830780409782735,
            0.46746662717808185, -0.4772807834319895,  0.1338066896813549,
            0.055205326588923714, -0.4526233763951284, 0.5690599179503525,
            -0.23206700297672522, -0.32468748660343033, 0.7943325964057234,
            -0.400576463671353,  -0.10203088730921354, 0.32548062290471713,
            -0.4542297178755157, 0.23414858498380062,  -0.034700514748903295,
            -0.4042519183294049, 0.6732011249496646,   -0.2785445052303177};
        std::vector<double> sums(lag_max + 1, 0.0);
        for (int lag = 0; lag <= lag_max; ++lag)
            for (int t = lag; t < n; ++t) {
                volatile double prod =
                    x[static_cast<std::size_t>(t)] * x[static_cast<std::size_t>(t - lag)];
                sums[static_cast<std::size_t>(lag)] += prod;
            }
        auto acf = AC::function(x, lag_max, Type::Correlation, false);
        auto acvf = AC::function(x, lag_max, Type::Covariance, false);
        CHECK_TRUE(acf.has_value() && acvf.has_value());
        for (std::size_t k = 0; k <= lag_max; ++k) {
            CHECK_NEAR((*acf)[k][1], exact[k], 2e-15);
            CHECK_EQ(double_to_bits((*acf)[k][1]), double_to_bits(sums[k] / sums[0]));
            CHECK_EQ(double_to_bits((*acvf)[k][1]), double_to_bits(sums[k] / n));
        }

        CHECK_TRUE(!AC::function(std::vector<double>(10, 0.0), 3, Type::Correlation, false).has_value());
        CHECK_TRUE(!AC::function(std::vector<double>{1.0}, 1, Type::Correlation, false).has_value());
    }

    // lag_max >= n gives zero for lags >= n
    {
        const std::vector<double> d{1.0, -2.0, 3.0, -1.0, 2.0};
        for (bool centered : {true, false}) {
            for (Type type : {Type::Covariance, Type::Correlation}) {
                auto full = AC::function(d, 10, type, centered);
                auto ref = AC::function(d, 4, type, centered);
                CHECK_TRUE(full.has_value() && ref.has_value());
                CHECK_EQ(full->size(), std::size_t{11});
                for (std::size_t lag = 0; lag <= 10; ++lag) {
                    CHECK_EQ((*full)[lag][0], static_cast<double>(lag));
                    CHECK_NEAR((*full)[lag][1], lag <= 4 ? (*ref)[lag][1] : 0.0, 1e-15);
                }
            }
        }
    }
}

}  // namespace

int main() {
    test_plotting_positions_v230();
    test_statistics_variance_min_max_kurtosis_ranks_v230();
    test_statistics_lmoments_median_wilson_ess_v230();
    test_statistics_percentiles_and_columns_v230();
    test_correlation_v230();
    test_goodness_of_fit_v230();
    test_hypothesis_tests_v230();
    test_linear_regression_v230();
    test_box_cox_and_yeo_johnson_v230();
    test_histogram_v230();
    test_running_statistics_and_covariance_v230();
    test_global_sensitivity_v230();
    test_autocorrelation_v230();
    return chtest::summary("numerics_v230_data_stats");
}
