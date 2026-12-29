// Comprehensive unit & oracle test suite for Numerics v2.3.0 (f97fb00) Wave 3B:
// Hosking-Wallis Regional Frequency Analysis (RegionalData, RegionalGrowthCurve,
// RegionalHomogeneityTest).
//
// Reference values curated directly from:
//   - upstream/Numerics/Test_Numerics/Distributions/Regional/Test_RegionalFrequencyAnalysis.cs
//   - upstream/Numerics/Test_Numerics/Distributions/Regional/Test_RegionalLmomRFAOracle.cs
// (Hosking LMOMENTS CASCADES.DAT/CASCADES.OUT, R lmomRFA 3.8 full-precision oracles,
// exact rational sample L-moments, and Hosking-Wallis Table 3.1 critical values).

#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/regional/regional_data.hpp"
#include "corehydro/numerics/distributions/regional/regional_growth_curve.hpp"
#include "corehydro/numerics/distributions/regional/regional_homogeneity_test.hpp"
#include "corehydro/numerics/tools.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
using namespace corehydro::numerics::distributions::regional;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

const std::vector<std::string> kCascadesNames = {
    "350304", "351433", "351862", "351897", "352997", "353445", "353770",
    "356907", "357169", "357331", "357354", "358466", "450945", "451233",
    "453284", "454764", "454769", "457773", "458773",
};

const std::vector<int> kCascadesN = {
    98, 59, 90, 61, 65, 86, 78, 72, 67, 99, 49, 61, 69, 73, 70, 66, 59, 74, 82,
};

const std::vector<double> kCascadesMean = {
    19.685, 62.580, 40.852, 46.045, 45.021, 31.042, 80.143, 41.305, 30.585, 32.932,
    17.560, 69.518, 47.653, 102.501, 52.413, 79.696, 44.643, 58.655, 39.024,
};

const std::vector<double> kCascadesLCV = {
    0.1209, 0.0915, 0.1124, 0.1032, 0.0967, 0.1328, 0.1008, 0.1143, 0.1107, 0.1179,
    0.1308, 0.1119, 0.1018, 0.1025, 0.1054, 0.1174, 0.1115, 0.1003, 0.1046,
};

const std::vector<double> kCascadesT3 = {
    0.0488, 0.0105, 0.0614, 0.0417, -0.0134, -0.0176, 0.0943, 0.0555, 0.0478, 0.0492,
    0.0940, -0.0429, 0.0435, 0.0182, -0.0224, 0.0124, -0.0346, 0.0446, 0.0128,
};

const std::vector<double> kCascadesT4 = {
    0.1433, 0.1569, 0.1541, 0.1429, 0.1568, 0.1206, 0.1967, 0.1210, 0.1371, 0.0900,
    0.1273, 0.0927, 0.1446, 0.1047, 0.1664, 0.1317, 0.1032, 0.1450, 0.1583,
};

const std::vector<double> kCascadesT5 = {
    -0.0004, 0.0020, -0.0058, -0.0022, 0.0173, 0.0235, 0.0856, 0.0487, 0.0316, 0.0225,
    0.0352, -0.0061, -0.0056, -0.0221, 0.0035, -0.0176, 0.0083, -0.0379, 0.0443,
};

const std::vector<double> kProbabilities = {
    0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9, 0.95, 0.99, 0.999,
};

RegionalData make_cascades() {
    return RegionalData(kCascadesNames, kCascadesN, kCascadesMean, kCascadesLCV, kCascadesT3,
                        kCascadesT4, kCascadesT5);
}

void check_close_vec(const std::vector<double>& expected, const std::vector<double>& actual,
                     double tol) {
    CHECK_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size() && i < actual.size(); ++i)
        CHECK_NEAR(actual[i], expected[i], tol);
}

void test_discordancy_and_averages() {
    RegionalData data = make_cascades();

    // Full-precision lmomRFA discordancy oracle (Test_RegionalLmomRFAOracle).
    const std::vector<double> d_oracle = {
        0.59749915864725933, 1.01792414800512110, 0.37895603475368045, 0.22849269297693847,
        0.93079346376093008, 2.63353718463120812, 2.12016691716794448, 0.45067562007606365,
        0.11105346937902152, 1.61498444279377740, 2.07758982464012609, 1.52107887661495744,
        0.31444153391228996, 1.29739409494191915, 1.57707124936012222, 0.28545596939310147,
        1.03911449809153256, 0.42795699746744864, 0.37581382338655661,
    };
    auto d = data.discordancy();
    check_close_vec(d_oracle, d, 1E-13);
    double sum = 0.0;
    for (double v : d) sum += v;
    CHECK_NEAR(sum / static_cast<double>(d.size()), 1.0, 1E-12);

    // Full-precision lmomRFA regional average oracle.
    const std::vector<double> r_oracle = {
        1.0, 0.110298476052249628, 0.027859216255442670, 0.136613062409288832,
        0.012227939042089986,
    };
    check_close_vec(r_oracle, data.regional_average(), 1E-15);

    // Weights and missing tau5.
    RegionalData small({"a", "b"}, {10, 30}, {1.0, 2.0}, {0.1, 0.2}, {0.0, 0.1}, {0.1, 0.2},
                       {kNaN, 0.05});
    auto r = small.regional_average();
    CHECK_NEAR(r[1], 0.175, 1E-15);
    CHECK_NEAR(r[2], 0.075, 1E-15);
    CHECK_NEAR(r[3], 0.175, 1E-15);
    CHECK_NEAR(r[4], 0.05, 1E-15);

    auto eq = small.regional_average({1.0, 1.0});
    CHECK_NEAR(eq[1], 0.15, 1E-15);

    CHECK_THROWS(small.regional_average({0.0, 0.0}));
    CHECK_THROWS(small.regional_average({1.0}));
    CHECK_THROWS(small.regional_average({-1.0, 2.0}));

    // Critical value table (Hosking & Wallis Table 3.1 + lmomRFA 5%).
    CHECK_EQ(RegionalData::discordancy_critical_value(3), 3.0);
    CHECK_NEAR(RegionalData::discordancy_critical_value(5), 1.333, 1E-12);
    CHECK_NEAR(RegionalData::discordancy_critical_value(8), 2.1401, 1E-12);
    CHECK_NEAR(RegionalData::discordancy_critical_value(14), 2.9709, 1E-12);
    CHECK_EQ(RegionalData::discordancy_critical_value(15), 3.0);
    CHECK_EQ(RegionalData::discordancy_critical_value(500), 3.0);
    CHECK_NEAR(RegionalData::discordancy_critical_value(5, 0.05), 1.3333, 1E-12);
    CHECK_NEAR(RegionalData::discordancy_critical_value(18, 0.05), 3.9816, 1E-12);
    CHECK_EQ(RegionalData::discordancy_critical_value(19, 0.05), 4.0);
    CHECK_THROWS(RegionalData::discordancy_critical_value(0));
    CHECK_THROWS(RegionalData::discordancy_critical_value(10, 0.01));

    // Edge cases: <= 3 sites => all 1; singular coplanar SSCP => all NaN.
    RegionalData three({"a", "b", "c"}, {10, 10, 10}, {1, 1, 1}, {0.1, 0.2, 0.3}, {0.0, 0.1, 0.0},
                       {0.1, 0.2, 0.1});
    auto d3 = three.discordancy();
    CHECK_EQ(d3.size(), 3U);
    CHECK_EQ(d3[0], 1.0);
    CHECK_EQ(d3[1], 1.0);
    CHECK_EQ(d3[2], 1.0);

    RegionalData flat({"a", "b", "c", "d", "e"}, {10, 10, 10, 10, 10}, {1, 1, 1, 1, 1},
                      {0.1, 0.2, 0.3, 0.4, 0.5}, {0.0, 0.1, 0.2, 0.3, 0.4},
                      {0.1, 0.1, 0.1, 0.1, 0.1});
    for (double v : flat.discordancy()) CHECK_TRUE(std::isnan(v));
}

void test_from_samples_and_validation() {
    std::vector<double> a = {12.1, 15.3, 9.8, 22.4, 18.0, 13.7, 11.2, 25.9, 16.4, 14.8};
    std::vector<double> b = {3.2, kNaN, 4.1, 2.7, 5.6, 3.9, 4.4, 6.8, 3.1, 4.9};
    RegionalData data = RegionalData::from_samples({a, b}, {"A", "B"});

    CHECK_EQ(data.record_lengths()[0], 10);
    CHECK_EQ(data.record_lengths()[1], 9);
    CHECK_NEAR(data.mean()[0], 15.96, 1E-13);
    CHECK_NEAR(data.l_cv()[0], 2.9044444444444444444 / 15.96, 1E-14);
    CHECK_NEAR(data.tau3()[0], 0.23297628156082631982, 1E-13);
    CHECK_NEAR(data.tau4()[0], 0.18297081648267570226, 1E-13);
    CHECK_NEAR(data.tau5()[0], 0.045524100994644223412, 1E-13);
    CHECK_NEAR(data.mean()[1], 4.3, 1E-13);
    CHECK_NEAR(data.l_cv()[1], 0.77222222222222222222 / 4.3, 1E-14);
    CHECK_NEAR(data.tau3()[1], 0.20041109969167523124, 1E-13);
    CHECK_NEAR(data.tau4()[1], 0.13669064748201438849, 1E-13);
    CHECK_NEAR(data.tau5()[1], 0.099691675231243576567, 1E-13);
    CHECK_NEAR(data.site_linear_moments(0)[1], 2.9044444444444444444, 1E-13);
    CHECK_EQ(data.names()[1], std::string("B"));

    RegionalData unnamed = RegionalData::from_samples({a, {1.0, 2.0, 3.0, 4.0}});
    CHECK_EQ(unnamed.names()[1], std::string("2"));
    CHECK_TRUE(std::isnan(unnamed.tau5()[1]));

    // Invalid inputs refused.
    CHECK_THROWS(RegionalData::from_samples({}));
    CHECK_THROWS(RegionalData::from_samples({{1, 2, 3}}));
    CHECK_THROWS(RegionalData::from_samples({{1, 2, 3, kInf}}));
    CHECK_THROWS(RegionalData::from_samples({{-1, -2, -3, -4}}));
    CHECK_THROWS(RegionalData::from_samples({{2, 2, 2, 2, 2}}));
    CHECK_THROWS(RegionalData({"a"}, {10, 20}, {1}, {0.1}, {0}, {0.1}));
    CHECK_THROWS(RegionalData({"a"}, {0}, {1}, {0.1}, {0}, {0.1}));
    CHECK_THROWS(RegionalData({"a"}, {10}, {1}, {kNaN}, {0}, {0.1}));
    CHECK_THROWS(RegionalData({"a"}, {10}, {1}, {0.0}, {0}, {0.1}));
    CHECK_THROWS(RegionalData({"a"}, {10}, {1}, {-0.1}, {0}, {0.1}));
    CHECK_THROWS(RegionalData({"a"}, {10}, {1}, {0.1}, {0}, {0.1}, {kInf}));
    CHECK_THROWS(make_cascades().site_linear_moments(19));

    RegionalData missing_t5({"a"}, {10}, {1}, {0.1}, {0}, {0.1}, {kNaN});
    CHECK_TRUE(std::isnan(missing_t5.tau5()[0]));
}

void test_growth_curves_lmomrfa_oracle() {
    RegionalData data = make_cascades();

    auto check_curve = [&](UnivariateDistributionType type, const std::vector<double>& params,
                           const std::vector<double>& quantiles, double tol) {
        RegionalGrowthCurve curve(type, data);
        check_close_vec(params, curve.parameters(), tol);
        check_close_vec(quantiles, curve.growth_factors(kProbabilities), tol);
    };

    check_curve(UnivariateDistributionType::GeneralizedNormal,
                {0.994428518099721548, 0.195234211244999262, -0.057028459675727901},
                {0.56908430067329852, 0.61605675454949282, 0.68789834690449880,
                 0.75315010246273062, 0.83399614278899281, 0.99442851809972155,
                 1.25400111753404175, 1.33110405131376042, 1.48011669195602691,
                 1.65417491123852312},
                1E-14);

    check_curve(UnivariateDistributionType::GeneralizedLogistic,
                {0.99494733433507043, 0.11015771274682390, -0.02785921625544267},
                {0.51982018103957073, 0.58865687628584218, 0.68354154082723417,
                 0.76016525938926971, 0.84514765017425775, 0.99494733433507043,
                 1.24455009527781346, 1.33297462242296283, 1.53496340358443484,
                 1.83390778341806593},
                1E-14);

    check_curve(UnivariateDistributionType::GeneralizedPareto,
                {0.68106274295613911, 0.60329646341548082, 0.89158353278404956},
                {0.68709899010102815, 0.69314185137525364, 0.71131087668915594,
                 0.74173218816171504, 0.80313850668522790, 0.99298674742566884,
                 1.27086691838290600, 1.31090426287912765, 1.34657187413656976,
                 1.35628906598506282},
                1E-14);

    check_curve(UnivariateDistributionType::PearsonTypeIII,
                {1.0, 0.19567766921853608, 0.17099074266633735},
                {0.56951806585921938, 0.61628821001212408, 0.68792659045791149,
                 0.75308342841179599, 0.83389887651363814, 0.99442591026948657,
                 1.25407989914629736, 1.33108783514689488, 1.47965468202921890,
                 1.65263235514281082},
                2E-8);

    check_curve(UnivariateDistributionType::GeneralizedExtremeValue,
                {0.92703876194538626, 0.18950153059337960, 0.23436548603407070},
                {0.57907063326659935, 0.62245166191219403, 0.68994078595869635,
                 0.75248377099772756, 0.83163654704531309, 0.99359411810614284,
                 1.25844654258915822, 1.33252166489173152, 1.46050602855695866,
                 1.57540738683961035},
                2E-7);

    // Exact GEV shape (mpmath 40 digits).
    RegionalGrowthCurve gev(UnivariateDistributionType::GeneralizedExtremeValue, data);
    check_close_vec({0.92703874998556148, 0.1895015154841016, 0.23436534939759429},
                    gev.parameters(), 1E-13);

    // Site quantiles.
    RegionalGrowthCurve gno(UnivariateDistributionType::GeneralizedNormal, data);
    CHECK_NEAR(gno.get_distribution()->mean(), 1.0, 1E-9);
    CHECK_TRUE(gno.data().has_value());
    CHECK_EQ(gno.growth_factor(0.99), gno.growth_factors({0.99})[0]);
    check_close_vec({19.575325378793018, 29.136097081154389},
                    gno.site_quantiles(kCascadesMean[0], {0.5, 0.99}), 1E-12);

    auto q = gev.growth_factors(kProbabilities);
    auto all = gev.site_quantiles(data, kProbabilities);
    auto one = gev.site_quantiles(kCascadesMean[13], kProbabilities);
    for (std::size_t j = 0; j < kProbabilities.size(); ++j) {
        CHECK_NEAR(all[13][j], kCascadesMean[13] * q[j], 1E-12);
        CHECK_NEAR(one[j], all[13][j], 1E-12);
    }

    // All 6 supported families fit from ratios.
    auto r = data.regional_average();
    const UnivariateDistributionType supported[6] = {
        UnivariateDistributionType::GeneralizedLogistic,
        UnivariateDistributionType::GeneralizedExtremeValue,
        UnivariateDistributionType::GeneralizedNormal,
        UnivariateDistributionType::PearsonTypeIII,
        UnivariateDistributionType::GeneralizedPareto,
        UnivariateDistributionType::KappaFour,
    };
    for (auto type : supported) {
        RegionalGrowthCurve curve(type, r[1], r[2], r[3]);
        CHECK_NEAR(curve.get_distribution()->mean(), 1.0, 1E-6);
        CHECK_TRUE(curve.growth_factor(0.99) > curve.growth_factor(0.5));
    }

    // Invalid growth curve inputs.
    CHECK_THROWS(RegionalGrowthCurve(UnivariateDistributionType::Normal, 0.1, 0.0));
    CHECK_THROWS(RegionalGrowthCurve(UnivariateDistributionType::GeneralizedNormal, -0.1, 0.0));
    CHECK_THROWS(RegionalGrowthCurve(UnivariateDistributionType::KappaFour, 0.1, 0.0));
    CHECK_THROWS(gno.site_quantiles(0.0, kProbabilities));
    CHECK_THROWS(gno.growth_factor(1.5));
}

void test_homogeneity_test_cascades() {
    RegionalData data = make_cascades();
    RegionalHomogeneityTest test(data, 500, 12345);

    CHECK_TRUE(!test.is_generalized_logistic_parent());
    check_close_vec({0.95416196659736985, 0.15327105718357470, 0.12359467971070576,
                     -0.29549146940618615},
                    test.kappa_parameters(), 1E-11);
    check_close_vec({0.010438443057687518, 0.033922991896402549, 0.040468294227217538},
                    test.observed_dispersion(), 1E-15);
    CHECK_EQ(test.discordancy_critical_value(), 3.0);
    CHECK_EQ(test.nonpositive_mean_simulations(), 0);

    // Candidate tau4 against lmomRFA + mpmath.
    const std::vector<double> r_tau4 = {
        0.1673134466086395877, 0.1109982218873324378, 0.1232115397472264701,
        0.1228309348996898392, 0.0063128052202939267,
    };
    const auto& tau4 = test.distribution_tau4();
    CHECK_NEAR(tau4[0], r_tau4[0], 1E-15);
    CHECK_NEAR(tau4[1], r_tau4[1], 2E-8);
    CHECK_NEAR(tau4[1], 0.1109982343661195, 1E-13);
    CHECK_NEAR(tau4[2], r_tau4[2], 2E-11);
    CHECK_NEAR(tau4[3], r_tau4[3], 1E-11);
    CHECK_NEAR(tau4[4], r_tau4[4], 1E-15);

    // Monte Carlo H, Vbar, Vsd, Z within tolerance of CASCADES.OUT and lmomRFA.
    const double h_ref[3] = {0.62, -1.49, -2.37};
    const double vbar_ref[3] = {0.0095, 0.0447, 0.0578};
    const double vsd_ref[3] = {0.0016, 0.0072, 0.0073};
    for (int j = 0; j < 3; ++j) {
        CHECK_NEAR(test.heterogeneity()[static_cast<std::size_t>(j)], h_ref[j],
                   0.3 + 0.1 * std::fabs(h_ref[j]));
        CHECK_NEAR(test.simulated_dispersion_mean()[static_cast<std::size_t>(j)], vbar_ref[j],
                   0.1 * vbar_ref[j]);
        CHECK_NEAR(test.simulated_dispersion_standard_deviation()[static_cast<std::size_t>(j)],
                   vsd_ref[j], 0.2 * vsd_ref[j]);
    }
    const double z_ref[5] = {3.46, -2.94, -1.51, -1.60, -14.75};
    for (int d = 0; d < 5; ++d) {
        CHECK_NEAR(test.z()[static_cast<std::size_t>(d)], z_ref[d],
                   0.3 + 0.1 * std::fabs(z_ref[d]));
    }
    CHECK_EQ(test.get_z(UnivariateDistributionType::GeneralizedNormal), test.z()[2]);

    auto accepted = test.acceptable_distributions();
    CHECK_EQ(accepted.size(), 2U);
    CHECK_TRUE(
        (accepted[0] == UnivariateDistributionType::GeneralizedNormal &&
         accepted[1] == UnivariateDistributionType::PearsonTypeIII) ||
        (accepted[0] == UnivariateDistributionType::PearsonTypeIII &&
         accepted[1] == UnivariateDistributionType::GeneralizedNormal));

    // Seed determinism & seed sensitivity.
    RegionalHomogeneityTest t1(data, 100, 777, 1);
    RegionalHomogeneityTest t2(data, 100, 777, 8);
    CHECK_EQ(t1.heterogeneity(), t2.heterogeneity());
    CHECK_EQ(t1.z(), t2.z());
    CHECK_EQ(t1.tau4_bias(), t2.tau4_bias());
    RegionalHomogeneityTest t3(data, 100, 778);
    CHECK_TRUE(t1.heterogeneity()[0] != t3.heterogeneity()[0]);

    // GLO fallback (t4 above GLO line).
    RegionalData above_glo({"a", "b", "c", "d", "e"}, {40, 50, 60, 45, 55}, {10, 12, 9, 11, 10},
                           {0.20, 0.22, 0.18, 0.21, 0.19}, {0.08, 0.12, 0.10, 0.09, 0.11},
                           {0.29, 0.31, 0.30, 0.32, 0.28});
    RegionalHomogeneityTest glo_test(above_glo, 100, 1);
    CHECK_TRUE(glo_test.is_generalized_logistic_parent());
    CHECK_EQ(glo_test.kappa_parameters()[3], -1.0);
    CHECK_NEAR(glo_test.kappa_parameters()[2], -glo_test.regional_linear_moments()[2], 1E-15);
    for (double h : glo_test.heterogeneity()) CHECK_TRUE(is_finite(h));

    // Nonpositive simulated mean counting.
    RegionalData high_cv({"a", "b", "c", "d", "e"}, {4, 5, 4, 5, 4}, {1, 1, 1, 1, 1},
                         {0.70, 0.72, 0.68, 0.71, 0.69}, {0.00, 0.01, -0.01, 0.02, -0.02},
                         {0.12, 0.13, 0.11, 0.12, 0.12});
    RegionalHomogeneityTest high_cv_test(high_cv, 200, 5);
    CHECK_TRUE(high_cv_test.nonpositive_mean_simulations() > 0);
    CHECK_TRUE(high_cv_test.nonpositive_mean_simulations() <= 200);

    // Invalid homogeneity test inputs.
    RegionalData one({"a"}, {10}, {1}, {0.1}, {0}, {0.1});
    CHECK_THROWS(RegionalHomogeneityTest(one));
    CHECK_THROWS(RegionalHomogeneityTest(data, 1));
    CHECK_THROWS(RegionalHomogeneityTest(data, 10, 1, 0));
    RegionalData short_rec({"a", "b"}, {3, 10}, {1, 1}, {0.1, 0.1}, {0, 0}, {0.1, 0.1});
    CHECK_THROWS(RegionalHomogeneityTest(short_rec));
    CHECK_THROWS(test.get_z(UnivariateDistributionType::Normal));
    CHECK_THROWS(test.acceptable_distributions(0.0));
}

}  // namespace

int main() {
    test_discordancy_and_averages();
    test_from_samples_and_validation();
    test_growth_curves_lmomrfa_oracle();
    test_homogeneity_test_cascades();
    return chtest::summary("test_numerics_v230_regional");
}
