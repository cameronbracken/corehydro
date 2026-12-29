// Unit and oracle tests for Numerics v2.3.0 (f97fb00) Slice 1A:
// Tools, Evaluate, Factorial, Debye, Erf, Bessel, Gamma, and Beta.
// Curated from upstream Test_Numerics/Utilities/Test_{Tools,Log1pAccuracy,LogSumExp,
// CompensatedSum,CompensatedStep,ToolsListOverloads}.cs and
// Test_Numerics/Mathematics/Special Functions/Test_{Gamma,Beta,Bessel,SpecialFunctions,
// SpecialFunctionsOracle,SpecialFunctionListOverloads}.cs.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/math/special/bessel.hpp"
#include "corehydro/numerics/math/special/beta.hpp"
#include "corehydro/numerics/math/special/debye.hpp"
#include "corehydro/numerics/math/special/erf.hpp"
#include "corehydro/numerics/math/special/evaluate.hpp"
#include "corehydro/numerics/math/special/factorial.hpp"
#include "corehydro/numerics/math/special/gamma.hpp"
#include "corehydro/numerics/tools.hpp"

namespace num = corehydro::numerics;
namespace sf = corehydro::numerics::math::special;

namespace {

std::uint64_t double_bits(double x) {
    std::uint64_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

double bits_to_double(std::uint64_t b) {
    double x = 0.0;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

std::uint32_t float_bits(float x) {
    std::uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

std::int64_t ulp_distance(double a, double b) {
    std::int64_t ia = static_cast<std::int64_t>(double_bits(a));
    std::int64_t ib = static_cast<std::int64_t>(double_bits(b));
    return ia >= ib ? (ia - ib) : (ib - ia);
}

void check_ulps_scale(double expected, double actual, double scale, double max_ulps = 2.0) {
    double ref = std::max(std::fabs(expected), std::fabs(scale));
    double next_ref = bits_to_double(double_bits(ref) + 1ULL);
    double ulp = next_ref - ref;
    CHECK_NEAR(actual, expected, max_ulps * ulp);
}

void test_tools_constants_clamp_hypot() {
    // Machine epsilons (Test_Tools.Test_MachineEpsilon_UnitRoundoff)
    const float single = num::kSingleMachineEpsilon;
    CHECK_EQ(float_bits(single), std::uint32_t{0x33800000U});
    CHECK_EQ(static_cast<double>(single), std::pow(2.0, -24));
    const float one = 1.0f;
    CHECK_EQ(one, one + single);
    CHECK_TRUE(one != one + 2.0f * single);
    CHECK_NEAR(num::kDoubleMachineEpsilon, std::pow(2.0, -53), 1e-30);
    CHECK_EQ(num::kLogSqrt2PI, num::kLogSqrt2Pi);

    // Clamp (Test_Tools.Test_Clamp_EdgeValues)
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double neg_zero = bits_to_double(0x8000000000000000ULL);
    CHECK_EQ(num::clamp(-1.0, 0.0, 1.0), 0.0);
    CHECK_EQ(num::clamp(2.0, 0.0, 1.0), 1.0);
    CHECK_EQ(num::clamp(0.25, 0.0, 1.0), 0.25);
    CHECK_EQ(num::clamp(-inf, 0.0, 1.0), 0.0);
    CHECK_EQ(num::clamp(inf, 0.0, 1.0), 1.0);
    CHECK_TRUE(std::isnan(num::clamp(nan, 0.0, 1.0)));
    CHECK_EQ(double_bits(num::clamp(neg_zero, 0.0, 1.0)), std::uint64_t{0x8000000000000000ULL});

    // Hypot (Test_Tools.Test_Hypot_ReferenceAndSpecialValues)
    const double cases[][3] = {
        {3.0, 4.0, 5.0},
        {1.0, 1.0, 1.4142135623730951},
        {1e-200, 1e-200, 1.414213562373095e-200},
        {1e+200, 1e+200, 1.414213562373095e+200},
        {1e+308, 1e+308, 1.4142135623730951e+308},
        {5e-324, 5e-324, 5e-324},
        {1.0, 1e-17, 1.0},
        {-2.5, 6.25, 6.73145600891813},
        {0.1, 0.2, 0.223606797749979},
        {1.7976931348623157e+308, 1.0, 1.7976931348623157e+308},
        {123456.789, 0.000987, 123456.789},
    };
    for (const auto& c : cases) {
        double ulp = std::max(std::fabs(c[2]) * 2.220446049250313e-16,
                              std::numeric_limits<double>::denorm_min());
        CHECK_NEAR(num::hypot(c[0], c[1]), c[2], 2.0 * ulp);
        CHECK_EQ(num::hypot(c[0], c[1]), num::hypot(c[1], -c[0]));
    }
    CHECK_EQ(num::hypot(3.0, 4.0), 5.0);
    CHECK_EQ(num::hypot(0.0, -0.0), 0.0);
    CHECK_EQ(num::hypot(-inf, 2.0), inf);
    CHECK_EQ(num::hypot(2.0, inf), inf);
    CHECK_TRUE(std::isnan(num::hypot(nan, 1.0)));
    CHECK_TRUE(std::isnan(num::hypot(1.0, nan)));
    CHECK_TRUE(std::isnan(num::hypot(0.0, nan)));
    CHECK_TRUE(std::isnan(num::hypot(nan, 0.0)));
    CHECK_TRUE(std::isnan(num::hypot(nan, nan)));
    CHECK_EQ(num::hypot(inf, nan), inf);
    CHECK_EQ(num::hypot(nan, -inf), inf);
    CHECK_EQ(num::hypot(inf, -inf), inf);
    CHECK_EQ(num::hypot(-inf, -inf), inf);
    CHECK_EQ(num::hypot(inf, inf), inf);
}

void test_tools_log1p_expm1_and_helpers() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Test_Log1pAccuracy (22 Python math.log1p reference points, <= 1 ULP)
    const double lx[] = {
        -0.9999999, -0.5, -0.01, -0.0050001, -0.001, -0.00012, -0.00010001, 0.00010001,
        0.00012,    0.000731, 0.001, 0.0025, 0.0050001, 0.0099, 0.01, 0.05,
        0.3,        1.0, 7.5, 1000.0, 1e15, 1e300,
    };
    const double lexp[] = {
        -16.118095651484676, -0.6931471805599453, -0.010050335853501442, -0.005012642326061896,
        -0.0010005003335835335, -0.00012000720057605185, -0.00010001500133350836,
        0.00010000499933335833, 0.00011999280057594817, 0.00073073294963462,
        0.0009995003330835331, 0.002496880198587199, 0.004987641013521686,
        0.009851316050374183, 0.009950330853168083, 0.048790164169432, 0.262364264467491,
        0.6931471805599453, 2.1400661634962708, 6.90875477931522, 34.538776394910684,
        690.7755278982137,
    };
    for (std::size_t i = 0; i < sizeof(lx) / sizeof(lx[0]); ++i) {
        CHECK_TRUE(ulp_distance(lexp[i], num::log1p(lx[i])) <= 1);
    }
    CHECK_EQ(num::log1p(0.0), 0.0);
    CHECK_EQ(num::log1p(1e-18), 1e-18);
    CHECK_EQ(num::log1p(-1.0), -inf);
    CHECK_TRUE(std::isnan(num::log1p(-1.5)));
    CHECK_TRUE(std::isnan(num::log1p(-inf)));
    CHECK_TRUE(std::isnan(num::log1p(nan)));
    CHECK_EQ(num::log1p(inf), inf);
    CHECK_EQ(num::log1p(std::numeric_limits<double>::max()),
             std::log(std::numeric_limits<double>::max()));

    // Test_Tools.Test_Expm1 & Test_Expm1_DeepNegativeRoundingBoundary
    CHECK_EQ(num::expm1(0.0), 0.0);
    CHECK_EQ(num::expm1(1e-18), 1e-18);
    CHECK_NEAR(num::expm1(1.0), num::kE - 1.0, 3e-16);
    CHECK_NEAR(num::expm1(1e-8), 1.0000000050000000167e-8, 1e-24);
    CHECK_NEAR(num::expm1(-1e-8), -9.9999999500000002e-9, 1e-24);
    CHECK_EQ(num::expm1(-745.0), -1.0);
    CHECK_EQ(num::expm1(-36.0), -0.9999999999999998);
    CHECK_NEAR(num::expm1(-746.0), -1.0, 1e-15);
    CHECK_EQ(num::expm1(-800.0), -1.0);
    CHECK_EQ(num::expm1(-inf), -1.0);
    CHECK_EQ(num::expm1(800.0), inf);
    CHECK_EQ(num::expm1(inf), inf);
    CHECK_TRUE(std::isnan(num::expm1(nan)));
    CHECK_EQ(num::expm1(705.0), std::exp(705.0));
    CHECK_EQ(num::expm1(709.0), std::exp(709.0));
    CHECK_EQ(num::expm1(709.8), inf);
    for (double x : {1e-12, 0.5, 3.0}) {
        CHECK_NEAR(num::expm1(num::log1p(x)), x, 1e-14 * x);
    }

    // Vector overloads of log1p and expm1 (Test_ToolsListOverloads)
    const std::vector<double> vals = {
        -inf, -800.0, -40.0, -1.0, -0.5, -1.0001e-4, -1e-4, -9.999e-5, -1e-12, -1e-300, -0.0, 0.0,
        1e-300, 1e-12, 9.999e-5, 1e-4, 1.0001e-4, 0.7, 20.0, 709.0, 710.0, 1e300, inf, nan,
    };
    const auto v_expm1 = num::expm1(vals);
    const auto v_log1p = num::log1p(vals);
    CHECK_EQ(v_expm1.size(), vals.size());
    CHECK_EQ(v_log1p.size(), vals.size());
    for (std::size_t i = 0; i < vals.size(); ++i) {
        if (std::isnan(num::expm1(vals[i]))) {
            CHECK_TRUE(std::isnan(v_expm1[i]));
        } else {
            CHECK_EQ(double_bits(v_expm1[i]), double_bits(num::expm1(vals[i])));
        }
        if (std::isnan(num::log1p(vals[i]))) {
            CHECK_TRUE(std::isnan(v_log1p[i]));
        } else {
            CHECK_EQ(double_bits(v_log1p[i]), double_bits(num::log1p(vals[i])));
        }
    }
    CHECK_TRUE(num::expm1(std::vector<double>{}).empty());
    CHECK_TRUE(num::log1p(std::vector<double>{}).empty());

    // Expm1MinusX (Test_Tools.Test_Expm1MinusX, mpmath 40 digits)
    const double emx[][2] = {
        {1e-12, 5.000000000001666e-25},
        {-1e-08, 4.999999983333334e-17},
        {0.001, 5.00166708341668e-07},
        {-0.1, 0.0048374180359595734},
        {0.3, 0.0498588075760031},
        {-0.4999, 0.10649131581135908},
        {0.5, 0.14872127070012814},
        {-0.5, 0.10653065971263342},
        {2.0, 4.38905609893065},
        {-3.0, 2.049787068367864},
        {30.0, 10686474581493.463},
    };
    for (const auto& c : emx) {
        CHECK_NEAR(num::expm1_minus_x(c[0]), c[1], 2e-15 * c[1]);
    }

    // Log1pMinusX & Log1mExp
    CHECK_NEAR(num::log1p_minus_x(1e-8), -0.5e-16 + 1e-24 / 3.0, 1e-31);
    CHECK_NEAR(num::log1p_minus_x(-1e-8), -0.5e-16 - 1e-24 / 3.0, 1e-31);
    CHECK_NEAR(num::log1p_minus_x(0.5), num::log1p(0.5) - 0.5, 1e-16);
    CHECK_NEAR(num::log1p_minus_x(-0.5), num::log1p(-0.5) + 0.5, 1e-16);
    CHECK_NEAR(num::log1mexp(-num::kLog2), -num::kLog2, 1e-15);
    CHECK_NEAR(num::log1mexp(-10.0), num::log1p(-std::exp(-10.0)), 1e-15);
    CHECK_EQ(num::log1mexp(0.0), -inf);
    CHECK_EQ(num::log1mexp(-inf), 0.0);
    CHECK_TRUE(std::isnan(num::log1mexp(0.1)));
    CHECK_TRUE(std::isnan(num::log1mexp(nan)));
}

void test_tools_compensated_sum() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> mixed = {
        -4.415159360150449e-08, 7.317112953068489, 9.868669377084806e-07, -0.0006463016681697819,
        -7.502006205048129e-05, -0.01673876386175016, -0.0006856973900070548, -825842102090.3063,
        75526526787.25735, 2.3726148037552075e-08, -9.761977681447285e-08, -51658895725.59849,
        1.3059917476939964e-07, -65237681874.17293, 994405.7906876896, -2.0600436727650427e-07,
        -2.2111435313817664e-09, -349.5172509335271, -9.36662463129794e-09, -3.733797169087079e-09,
        0.024886648499566268, 45263.7648646135, 0.8450434057865094, 4.4580288798240146e-09,
    };

    // Test_CompensatedSum.CompensatedSum_MatchesFsum
    CHECK_EQ(num::compensated_sum(std::vector<double>{1e100, 1.0, -1e100}), 1.0);
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, 1e100, 1.0, -1e100}), 2.0);
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, 1e100, 1.0, -1e100}, true), 0.0);
    CHECK_EQ(num::compensated_sum(
                 std::vector<double>{1e16, 1.0, -1e16, 1e-16, 3.0, -std::pow(2.0, -60)}),
             4.0);
    CHECK_EQ(num::compensated_sum(std::vector<double>(10, 0.1)), 1.0);
    CHECK_EQ(double_bits(num::compensated_sum(mixed)), std::uint64_t{0xC2693D39EE8CD39FULL});
    CHECK_EQ(num::compensated_sum(std::vector<double>{5.0}), 5.0);

    // Non-finite and empty
    CHECK_TRUE(std::isnan(num::compensated_sum(std::vector<double>{1.0, nan, 2.0})));
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, inf, -1e308}), inf);
    CHECK_EQ(num::compensated_sum(std::vector<double>{-inf, 1.0, 1e100}), -inf);
    CHECK_TRUE(std::isnan(num::compensated_sum(std::vector<double>{inf, 1.0, -inf})));
    CHECK_EQ(num::compensated_sum(std::vector<double>{1e308, 1e308, -1e308}), inf);
    CHECK_TRUE(std::isnan(num::compensated_sum(std::vector<double>{})));
    CHECK_TRUE(std::isnan(num::compensated_sum(std::vector<double>{1.0, inf, 1.0}, true)));
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, inf}, true), inf);
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, inf, 1.0}), inf);

    // Indicator overload
    const std::vector<double> ivals = {1e100, 1.0, -1e100, 7.0, nan};
    const std::vector<int> inds = {1, 1, 1, 0, 2};
    CHECK_EQ(num::compensated_sum(ivals, inds), 1.0);
    CHECK_EQ(num::compensated_sum(ivals, inds, true), 7.0);
    CHECK_EQ(num::compensated_sum(std::vector<double>{1.0, 2.0}, std::vector<int>{0, 0}), 0.0);
    CHECK_TRUE(std::isnan(num::compensated_sum(std::vector<double>{}, std::vector<int>{})));
    CHECK_TRUE(
        std::isnan(num::compensated_sum(std::vector<double>{1.0, 2.0}, std::vector<int>{1})));

    // Gather overload
    const std::vector<double> gvals = {1e100, 1.0, -1e100, 3.0};
    const std::vector<int> gidx = {3, 0, 1, 2, 1, 1};
    CHECK_EQ(num::compensated_sum(gvals, gidx, 1, 3), 1.0);
    CHECK_EQ(num::compensated_sum(gvals, gidx, 4, 2), 2.0);
    CHECK_EQ(num::compensated_sum(gvals, gidx, 0, 4), 4.0);
    CHECK_TRUE(std::isnan(num::compensated_sum(gvals, gidx, 2, 0)));
    CHECK_TRUE(std::isnan(num::compensated_sum(gvals, gidx, 6, 0)));
    CHECK_THROWS(num::compensated_sum(gvals, gidx, -1, 2));
    CHECK_THROWS(num::compensated_sum(gvals, gidx, 0, -1));
    CHECK_THROWS(num::compensated_sum(gvals, gidx, 4, 3));
    CHECK_THROWS(num::compensated_sum(gvals, std::vector<int>{0, 4}, 0, 2));
    CHECK_THROWS(num::compensated_sum(gvals, std::vector<int>{-1}, 0, 1));

    // Strided / raw pointer overloads
    const std::vector<double> strided = {99.0, 1e100, 88.0, 1.0, 77.0, -1e100};
    CHECK_EQ(num::compensated_sum(strided.data(), 1, 3, 2), 1.0);
    CHECK_EQ(num::compensated_sum(strided, 1, 3, 2), 1.0);
    CHECK_THROWS(num::compensated_sum(strided, 1, 4, 2));
    CHECK_THROWS(num::compensated_sum(strided, 0, 1, 0));

    // Cumulative sum + step primitives (Test_CompensatedSum & Test_CompensatedStep)
    const std::vector<double> cvals = {1e100, 1.0, -1e100, 1e-100, 0.1, 0.2};
    const auto csum = num::compensated_cumulative_sum(cvals);
    const std::vector<double> cexp = {1e100, 1e100, 1.0, 1.0, 1.1, 1.3};
    CHECK_EQ(csum, cexp);
    CHECK_TRUE(num::compensated_cumulative_sum(std::vector<double>{}).empty());

    double s = 0.0;
    double comp = 0.0;
    for (double v : std::vector<double>{1.0, 1e100, 1.0, -1e100}) {
        num::neumaier_add(s, comp, v);
    }
    CHECK_EQ(s, 0.0);
    CHECK_EQ(num::neumaier_result(s, comp), 2.0);
    CHECK_EQ(num::neumaier_result(inf, nan), inf);
    CHECK_TRUE(std::isnan(num::neumaier_result(nan, 1.0)));
}

void test_tools_log_sum_exp() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const std::vector<double> random64 = {
        0.21442459252790846, -12.937574556161044, -9.430370624444988, 21.094252318144385,
        8.377650153771869, 6.048339106072779, 15.345112423954275, -4.339761154491149,
        12.81924300866235, 2.571133428130227, 5.145922594537518, 8.212841764557478,
        33.96889867402037, -22.355661926445055, 16.043469414023487, 1.167600900961216,
        -3.2204317696412845, -6.362527690528225, -32.41075593274388, 56.9328629021649,
        -5.013014241811421, 42.25885278115213, 25.55787601807968, 5.628678606025154,
        17.07445646281326, 37.18291090048283, 17.635047650593453, 19.641922273963033,
        32.05385579124055, 22.56146630908091, 5.764611754498846, 2.3804765004570956,
        15.174936313840634, 15.853645885706417, -15.472461406597269, 22.32629264479104,
        1.0498851243698102, -53.38488202059396, -17.210269799084156, 11.03627345159665,
        15.730789104740593, 6.399908347587733, -26.54421344255624, 6.268638711780149,
        5.158294491675797, 2.655992156391787, -4.765519072277532, 7.97123466425509,
        -11.348980745484798, 12.200040565153758, 3.8608220707389256, -13.719742881035852,
        11.502197606005515, 9.042158829299096, 2.5119700491044568, -17.095359956840824,
        -17.260161489799827, -11.788443204066992, -0.418143515964807, -0.7850690450111197,
        8.232380647195765, 25.19364404235047, -2.858677795134685, -21.782496575602085,
    };

    const std::vector<std::pair<std::vector<double>, double>> list_cases = {
        {{1000.01, 1000.02}, 1000.7081596805078},
        {{0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}, 9.45862974442671},
        {{0.0, -30.0}, 9.357622968839737e-14},
        {{-0.5, -1.2, -2.0, -0.5, -0.5}, 0.8136471771714695},
        {{-1.3862943611198906, -1.3862943611198906, -0.6931471805599453}, 0.0},
        {{1e-20, -50.0, -3.0}, 0.048587351573742055},
        {{-745.0, -700.0, 709.0, 708.5, -1e+300}, 709.4740769841801},
        {random64, 56.932863328731095},
    };
    for (const auto& tc : list_cases) {
        double max_v = -inf;
        for (double v : tc.first) max_v = std::max(max_v, v);
        check_ulps_scale(tc.second, num::log_sum_exp(tc.first), max_v);
    }

    // Near-zero relative precision
    CHECK_EQ(num::log_sum_exp(0.0, -30.0), 9.357622968839737e-14);
    CHECK_EQ(num::log_sum_exp(std::vector<double>{0.0, -30.0}), 9.357622968839737e-14);

    // Pair matches SciPy and bitwise matches list form
    const double pair_cases[][3] = {
        {0.0, -30.0, 9.357622968839737e-14},
        {-0.001, -0.002, 0.6916473055599401},
        {3.0, 3.0, 3.6931471805599454},
        {-5.25, 2.5, 2.500430649797639},
        {1000.01, 1000.02, 1000.7081596805078},
    };
    for (const auto& pc : pair_cases) {
        double pair_val = num::log_sum_exp(pc[0], pc[1]);
        check_ulps_scale(pc[2], pair_val, std::max(pc[0], pc[1]));
        CHECK_EQ(double_bits(pair_val),
                 double_bits(num::log_sum_exp(std::vector<double>{pc[0], pc[1]})));
        CHECK_EQ(double_bits(pair_val), double_bits(num::log_sum_exp(pc[1], pc[0])));
    }

    // Special values follow SciPy
    CHECK_EQ(num::log_sum_exp(inf, 5.0), inf);
    CHECK_EQ(num::log_sum_exp(5.0, inf), inf);
    CHECK_EQ(num::log_sum_exp(inf, -inf), inf);
    CHECK_EQ(num::log_sum_exp(inf, inf), inf);
    CHECK_TRUE(std::isnan(num::log_sum_exp(nan, inf)));
    CHECK_TRUE(std::isnan(num::log_sum_exp(inf, nan)));
    CHECK_EQ(num::log_sum_exp(-inf, -inf), -inf);
    CHECK_EQ(num::log_sum_exp(-inf, 5.0), 5.0);
    CHECK_EQ(num::log_sum_exp(std::vector<double>{1.0, inf, -2.0}), inf);
    CHECK_EQ(num::log_sum_exp(std::vector<double>{-inf, inf}), inf);
    CHECK_TRUE(std::isnan(num::log_sum_exp(std::vector<double>{1.0, inf, nan})));
    CHECK_TRUE(std::isnan(num::log_sum_exp(std::vector<double>{nan, 1.0})));
    CHECK_EQ(num::log_sum_exp(std::vector<double>{-inf, -inf, -inf}), -inf);
    CHECK_EQ(num::log_sum_exp(std::vector<double>{}), -inf);
    CHECK_EQ(num::log_sum_exp(std::vector<double>{-inf, 2.0, -inf}), 2.0);

    // Matrix overloads (flat row-major + 2D vector)
    const std::vector<double> m_flat = {
        -1.612921, -0.452752, 1.056098,  1.128163,
         0.288056,  1.386014, 1.056098, -2.076967,
         1.78159,   3.463898, -0.622853, -6.090996,
    };
    const std::vector<std::vector<double>> m_2d = {
        {-1.612921, -0.452752, 1.056098,  1.128163},
        { 0.288056,  1.386014, 1.056098, -2.076967},
        { 1.78159,   3.463898, -0.622853, -6.090996},
    };
    const double exp_axis0[4] = {2.011220111055738, 3.5993921686132095, 1.838431916161694,
                                 1.168619533296508};
    const double exp_axis1[3] = {1.9169646288318463, 2.1202416229067627, 3.648557556827851};
    const auto cols = num::log_sum_exp(m_flat, 3, 4, 0);
    const auto rows = num::log_sum_exp(m_flat, 3, 4, 1);
    const auto cols_2d = num::log_sum_exp(m_2d, 0);
    const auto rows_2d = num::log_sum_exp(m_2d, 1);
    CHECK_EQ(cols.size(), std::size_t{4});
    CHECK_EQ(rows.size(), std::size_t{3});
    for (std::size_t c = 0; c < 4; ++c) {
        std::vector<double> col = {m_2d[0][c], m_2d[1][c], m_2d[2][c]};
        double max_v = std::max({col[0], col[1], col[2]});
        check_ulps_scale(exp_axis0[c], cols[c], max_v);
        CHECK_EQ(double_bits(cols[c]), double_bits(num::log_sum_exp(col)));
        CHECK_EQ(double_bits(cols[c]), double_bits(cols_2d[c]));
    }
    for (std::size_t r = 0; r < 3; ++r) {
        double max_v = std::max({m_2d[r][0], m_2d[r][1], m_2d[r][2], m_2d[r][3]});
        check_ulps_scale(exp_axis1[r], rows[r], max_v);
        CHECK_EQ(double_bits(rows[r]), double_bits(num::log_sum_exp(m_2d[r])));
        CHECK_EQ(double_bits(rows[r]), double_bits(rows_2d[r]));
    }
    // Empty dimensions and invalid axis
    CHECK_EQ(num::log_sum_exp(std::vector<double>{}, 0, 3, 0),
             std::vector<double>({-inf, -inf, -inf}));
    CHECK_TRUE(num::log_sum_exp(std::vector<double>{}, 0, 3, 1).empty());
    CHECK_EQ(num::log_sum_exp(std::vector<double>{}, 2, 0, 1), std::vector<double>({-inf, -inf}));
    CHECK_TRUE(num::log_sum_exp(std::vector<double>{}, 2, 0, 0).empty());
    CHECK_THROWS(num::log_sum_exp(m_flat, 3, 4, 2));
    CHECK_THROWS(num::log_sum_exp(m_flat, 3, 4, -1));
    CHECK_THROWS(num::log_sum_exp(m_flat, 2, 4, 0));
}

void test_evaluate_chebyshev() {
    const std::vector<double> coeffs = {2.0, 3.0, -1.0, 0.5};
    const double s = 0.3;
    const double valid = 1.0 + 3.0 * s - (2.0 * s * s - 1.0) + 0.5 * (4.0 * s * s * s - 3.0 * s);
    CHECK_NEAR(sf::chebyshev(coeffs, 2.0 * s), valid, 1e-15);
    CHECK_NEAR(sf::chebyshev(coeffs.data(), coeffs.size(), 2.0 * s), valid, 1e-15);
    CHECK_EQ(sf::chebyshev(coeffs, 2.0), 3.5);
    CHECK_EQ(sf::chebyshev(coeffs, -2.0), -3.5);
    CHECK_EQ(sf::chebyshev(coeffs, 2.0 * s, 4), sf::chebyshev(coeffs, 2.0 * s));
    CHECK_NEAR(sf::chebyshev(coeffs, 2.0 * s, 2), 1.0 + 3.0 * s, 1e-15);
    CHECK_EQ(sf::chebyshev(coeffs, 2.0 * s, 1), 1.0);
    CHECK_TRUE(std::isnan(sf::chebyshev(coeffs, std::numeric_limits<double>::quiet_NaN())));
    CHECK_THROWS(sf::chebyshev(coeffs, 0.0, 0));
    CHECK_THROWS(sf::chebyshev(coeffs, 0.0, 5));
    CHECK_THROWS(sf::chebyshev(std::vector<double>{}, 0.0));
}

void test_factorial_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    CHECK_EQ(sf::factorial::function(0LL), 1.0);
    CHECK_EQ(sf::factorial::function(10LL), 3628800.0);
    CHECK_EQ(sf::factorial::function(21LL), 5.109094217170944e+19);
    CHECK_EQ(sf::factorial::function(170LL), sf::factorial::function(170));
    CHECK_EQ(sf::factorial::function(170L), sf::factorial::function(170));
    CHECK_EQ(sf::factorial::function(171LL), inf);
    CHECK_EQ(sf::factorial::function(std::numeric_limits<long long>::max()), inf);
    CHECK_THROWS(sf::factorial::function(-1LL));

    // Exact & large binomial coefficients (Test_SpecialFunctions.Test_BinomialCoefficient_Exact)
    CHECK_EQ(sf::factorial::binomial_coefficient(50, 25), 126410606437752.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(30, 15), 155117520.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(60, 30),
             static_cast<double>(118264581564861424LL));
    CHECK_EQ(sf::factorial::binomial_coefficient(62, 31),
             static_cast<double>(465428353255261088LL));
    CHECK_NEAR(sf::factorial::binomial_coefficient(67, 33), 1.4226520737620288e+19,
               1e-14 * 1.4226520737620288e+19);
    CHECK_NEAR(sf::factorial::binomial_coefficient(100, 50), 1.008913445455642e+29,
               1e-14 * 1.008913445455642e+29);
    CHECK_NEAR(sf::factorial::binomial_coefficient(1000, 500), 2.7028824094543655e+299,
               1e-14 * 2.7028824094543655e+299);
    CHECK_EQ(sf::factorial::binomial_coefficient(40, 3),
             sf::factorial::binomial_coefficient(40, 37));
    CHECK_EQ(sf::factorial::binomial_coefficient(0, 0), 1.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(7, 7), 1.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(2000, 1000), inf);
    CHECK_EQ(sf::factorial::binomial_coefficient(5, 7), 0.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(5, -1), 0.0);
    CHECK_EQ(sf::factorial::binomial_coefficient(-1, 0), 0.0);
}

void test_debye_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    CHECK_EQ(sf::debye_function(0.0), 1.0);
    CHECK_EQ(sf::debye_function(inf), 0.0);
    CHECK_TRUE(std::isnan(sf::debye_function(nan)));
    CHECK_EQ(sf::debye_function(1000.0), 3.0 * 6.493939402266829 / 1e3 / 1e3 / 1e3);
    CHECK_THROWS(sf::debye_function(-0.5));

    const double dx[] = {0.1, 1.0, 2.8, 9.5, 10.0, 15.0, 25.0, 100.0};
    const double dv[] = {0.9629999, 0.6744156, 0.3099952, 0.02241066,
                         0.01929577, 0.005771263, 0.001246836, 1.948182e-05};
    for (std::size_t i = 0; i < 8; ++i) {
        CHECK_NEAR(sf::debye_function(dx[i]), dv[i], 1e-4);
    }

    // Vector overloads
    const std::vector<double> xs = {0.0, 0.1, 1.0, 3.0, 10.0, 65.0, inf};
    const auto d3_vec = sf::debye_function(xs);
    const auto d1_vec = sf::debye_function_order_one(xs);
    CHECK_EQ(d3_vec.size(), xs.size());
    CHECK_EQ(d1_vec.size(), xs.size());
    for (std::size_t i = 0; i < xs.size(); ++i) {
        CHECK_EQ(double_bits(d3_vec[i]), double_bits(sf::debye_function(xs[i])));
        CHECK_EQ(double_bits(d1_vec[i]), double_bits(sf::debye_function_order_one(xs[i])));
    }
    CHECK_TRUE(sf::debye_function(std::vector<double>{}).empty());
}

void test_erf_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Tiny arguments (Test_Erf_TinyArgument)
    CHECK_NEAR(sf::erf::function(1e-200), 1.1283791670955125e-200,
               2e-16 * 1.1283791670955125e-200);
    CHECK_NEAR(sf::erf::function(1e-9), 1.1283791670955127e-09,
               2e-16 * 1.1283791670955127e-09);
    CHECK_NEAR(sf::erf::function(-1e-300), -1.1283791670955126e-300,
               2e-16 * 1.1283791670955126e-300);

    // Erfc Cody-split edges & far tail (Test_Erfc_StandardNormalCDF_Edges & Test_Erfc_FarTail)
    CHECK_TRUE(std::isnan(sf::erf::erfc(nan)));
    CHECK_EQ(sf::erf::erfc(inf), 0.0);
    CHECK_EQ(sf::erf::erfc(-inf), 2.0);
    CHECK_EQ(sf::erf::erfc(0.0), 1.0);
    CHECK_EQ(sf::erf::erfc(-0.0), 1.0);
    CHECK_EQ(sf::erf::erfc(27.3), 0.0);
    CHECK_TRUE(sf::erf::erfc(27.2) > 0.0);
    CHECK_NEAR(sf::erf::erfc(3.0), 2.209049699858544e-05, 1e-15 * 2.209049699858544e-05);
    CHECK_NEAR(sf::erf::erfc(2.9999999999999996), 2.2090496998585502e-05,
               1e-15 * 2.2090496998585502e-05);
    CHECK_NEAR(sf::erf::erfc(1.0), 0.15729920705028513, 1e-15 * 0.15729920705028513);
    CHECK_NEAR(sf::erf::erfc(6.0), 2.1519736712498913e-17, 1e-15 * 2.1519736712498913e-17);
    CHECK_NEAR(sf::erf::erfc(10.0), 2.088487583762545e-45, 1e-15 * 2.088487583762545e-45);
    CHECK_NEAR(sf::erf::erfc(15.0), 7.212994172451207e-100, 1e-15 * 7.212994172451207e-100);
    CHECK_NEAR(sf::erf::erfc(-3.0), 1.9999779095030015, 1e-15 * 1.9999779095030015);

    // Exposed Wave 3 Cody/Schonfelder helpers
    CHECK_EQ(sf::erf::taylor_limit, 7.450580596923828e-09);
    CHECK_EQ(sf::erf::scaled_erfc_split, 3.0);
    CHECK_TRUE(sf::erf::scaled_erfc_coefficients()[0] > 0.61);
    CHECK_NEAR(sf::erf::exp_negative_scaled_square(10.0, 0.5) *
                   sf::erf::scaled_erfc_asymptotic(2.0 / 100.0) / (10.0 * num::kSqrt2PI),
               7.619853024160527e-24, 1e-14 * 7.619853024160527e-24);

    // InverseErf Halley accuracy (Test_InverseErf_Accuracy)
    const double iy[] = {1e-20, 1e-10, 0.3, 0.5, 0.9, 0.999999999999};
    const double iv[] = {8.86226925452758e-21, 8.862269254527581e-11, 0.2724627147267544,
                         0.4769362762044699,   1.1630871536766743,    5.042031898572696};
    for (std::size_t i = 0; i < 6; ++i) {
        double pos = sf::erf::inverse_erf(iy[i]);
        CHECK_NEAR(pos, iv[i], 1e-15 * iv[i]);
        CHECK_EQ(sf::erf::inverse_erf(-iy[i]), -pos);
    }
    CHECK_EQ(sf::erf::inverse_erf(0.0), 0.0);
    CHECK_EQ(sf::erf::inverse_erf(1.0), inf);
    CHECK_EQ(sf::erf::inverse_erf(-1.0), -inf);
    CHECK_TRUE(std::isnan(sf::erf::inverse_erf(nan)));
    CHECK_THROWS(sf::erf::inverse_erf(1.1));
    CHECK_THROWS(sf::erf::inverse_erf(-1.1));
    CHECK_THROWS(sf::erf::inverse_erfc(-0.1));
    CHECK_THROWS(sf::erf::inverse_erfc(2.5));
    CHECK_EQ(sf::erf::inverse_erfc(2.0), -inf);

    // Vector overloads
    const std::vector<double> ex = {-3.0, -1e-12, 0.0, 1.0, 6.0, 15.0};
    const auto vf = sf::erf::function(ex);
    const auto vc = sf::erf::erfc(ex);
    for (std::size_t i = 0; i < ex.size(); ++i) {
        CHECK_EQ(double_bits(vf[i]), double_bits(sf::erf::function(ex[i])));
        CHECK_EQ(double_bits(vc[i]), double_bits(sf::erf::erfc(ex[i])));
    }
    const std::vector<double> ey = {-0.9, -1e-10, 0.0, 0.5, 0.999};
    const auto vie = sf::erf::inverse_erf(ey);
    for (std::size_t i = 0; i < ey.size(); ++i) {
        CHECK_EQ(double_bits(vie[i]), double_bits(sf::erf::inverse_erf(ey[i])));
    }
    const std::vector<double> ec = {1e-100, 0.5, 1.0, 1.9};
    const auto vic = sf::erf::inverse_erfc(ec);
    for (std::size_t i = 0; i < ec.size(); ++i) {
        CHECK_EQ(double_bits(vic[i]), double_bits(sf::erf::inverse_erfc(ec[i])));
    }
}

void test_bessel_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Test_I0e_I1e_Oracle (all 19 SciPy/mpmath reference points)
    const double x[] = {1e-300, 1e-10, 1e-3, 0.5, 1.0, 2.5, 3.75, 7.9, 8.0, 8.1,
                        10.0,   30.0,  100.0, 500.0, 709.0, 800.0, 1000.0, 5000.0, 10000.0};
    const double i0e_exp[] = {
        1.0, 0.9999999998999998, 0.9990007495835156, 0.64503527044915, 0.46575960759364043,
        0.27004644161220276, 0.2144570512300487, 0.14436986414104191, 0.1434317818568503,
        0.14251180948829525, 0.1278333371634286, 0.0731459464822373, 0.03994437929909668,
        0.017845706500153165, 0.014985235429889937, 0.014106945005869183, 0.012617240455891257,
        0.005642036898744589, 0.0039894726746047314
    };
    const double i1e_exp[] = {
        5.000000000000001e-301, 4.999999999500001e-11, 0.0004995003123542213, 0.15642080318487173,
        0.2079104153497085, 0.20658464953126654, 0.1829684209308909, 0.13489649943989365,
        0.13414249329269812, 0.13340068832583662, 0.1212626813844555, 0.07191633059864755,
        0.03974415302513025, 0.017827851852898053, 0.014974663831277435, 0.014098125406526996,
        0.01261093025692863, 0.005641472666838885, 0.003989273195983662
    };
    for (std::size_t i = 0; i < 19; ++i) {
        CHECK_NEAR(sf::bessel::i0e(x[i]), i0e_exp[i], 1e-15 * i0e_exp[i]);
        CHECK_NEAR(sf::bessel::i1e(x[i]), i1e_exp[i], 1e-15 * i1e_exp[i]);
    }
    CHECK_EQ(sf::bessel::i0e(0.0), 1.0);
    CHECK_EQ(sf::bessel::i1e(0.0), 0.0);
    CHECK_EQ(sf::bessel::i0e(inf), 0.0);
    CHECK_EQ(sf::bessel::i0e(-inf), 0.0);
    CHECK_EQ(sf::bessel::i1e(inf), 0.0);
    CHECK_EQ(sf::bessel::i1e(-inf), 0.0);
    CHECK_TRUE(std::isnan(sf::bessel::i0e(nan)));
    CHECK_TRUE(std::isnan(sf::bessel::i1e(nan)));
    CHECK_EQ(sf::bessel::i0e(3.3), sf::bessel::i0e(-3.3));
    CHECK_EQ(-sf::bessel::i1e(12.0), sf::bessel::i1e(-12.0));

    // Near overflow (Test_I0_I1_NearOverflow)
    CHECK_NEAR(sf::bessel::i0(711.0), 9.087162727263793e+306, 1e-13 * 9.087162727263793e+306);
    CHECK_NEAR(sf::bessel::i1(711.0), 9.080770067322847e+306, 1e-13 * 9.080770067322847e+306);
    CHECK_NEAR(sf::bessel::i1(-711.0), -9.080770067322847e+306, 1e-13 * 9.080770067322847e+306);
    CHECK_NEAR(sf::bessel::i0(709.5), 2.029763060075537e+306, 1e-13 * 2.029763060075537e+306);
    CHECK_TRUE(num::is_finite(sf::bessel::i0(713.0)));
    CHECK_EQ(sf::bessel::i0(714.0), inf);
    CHECK_EQ(sf::bessel::i0(inf), inf);

    // Large-argument In (Test_In_LargeArgument)
    CHECK_NEAR(sf::bessel::in(2, 100.0), 1.0523843193243106e+42, 1e-13 * 1.0523843193243106e+42);
    CHECK_NEAR(sf::bessel::in(5, 500.0), 2.442904816107921e+215, 1e-13 * 2.442904816107921e+215);
    CHECK_NEAR(sf::bessel::in(2, 20.0), 39312785.221040756, 1e-13 * 39312785.221040756);
    CHECK_NEAR(sf::bessel::in(2, 1.5), 0.33783461833568074, 1e-13 * 0.33783461833568074);
    CHECK_NEAR(sf::bessel::in(3, 0.5), 0.002645111968990286, 1e-13 * 0.002645111968990286);
    CHECK_NEAR(sf::bessel::in(10, 5.0), 0.004580044419176052, 1e-13 * 0.004580044419176052);

    // Wronskian identities to high precision
    for (double t : {0.5, 1.0, 2.0, 5.0, 10.0, 30.0}) {
        double w_jy = sf::bessel::j0(t) * sf::bessel::y1(t) - sf::bessel::j1(t) * sf::bessel::y0(t);
        CHECK_NEAR(w_jy, -2.0 / (num::kPi * t), 1e-13);
        double w_ik = sf::bessel::i0(t) * sf::bessel::k1(t) + sf::bessel::i1(t) * sf::bessel::k0(t);
        CHECK_NEAR(w_ik, 1.0 / t, 1e-13);
    }

    // Jn forward and Lentz-backward + addition identity
    CHECK_NEAR(sf::bessel::jn(2, 10.0), 0.2546303136851206, 1e-14);
    CHECK_NEAR(sf::bessel::jn(10, 5.0), 0.001467802647310474, 1e-14);
    CHECK_NEAR(sf::bessel::jn(20, 10.0), 1.1513369247820125e-5, 1e-17);
    double sum_j = sf::bessel::j0(3.0);
    for (int k = 1; k <= 20; ++k) sum_j += 2.0 * sf::bessel::jn(2 * k, 3.0);
    CHECK_NEAR(sum_j, 1.0, 1e-14);

    // Edge cases & exceptions
    CHECK_EQ(double_bits(sf::bessel::j1(-0.0)), std::uint64_t{0x8000000000000000ULL});
    CHECK_TRUE(std::isnan(sf::bessel::j0(nan)));
    CHECK_TRUE(std::isnan(sf::bessel::y1(nan)));
    CHECK_EQ(sf::bessel::k0(inf), 0.0);
    CHECK_EQ(sf::bessel::k1(800.0), 0.0);
    CHECK_TRUE(sf::bessel::k0(740.0) > 0.0);
    CHECK_THROWS(sf::bessel::k0(0.0));
    CHECK_THROWS(sf::bessel::k1(-1.0));
    CHECK_THROWS(sf::bessel::kn(-1, 1.0));
    CHECK_THROWS(sf::bessel::y0(0.0));
    CHECK_THROWS(sf::bessel::y1(-1.0));
    CHECK_THROWS(sf::bessel::yn(-1, 1.0));
    CHECK_THROWS(sf::bessel::in(-1, 1.0));
    CHECK_THROWS(sf::bessel::jn(-1, 1.0));

    // Vector overloads match scalar bitwise
    const std::vector<double> bv = {0.25, 1.0, 2.5, 8.0, 12.0, 30.0};
    CHECK_EQ(sf::bessel::i0(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::i1(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::i0e(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::i1e(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::in(3, bv).size(), bv.size());
    CHECK_EQ(sf::bessel::k0(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::k1(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::kn(3, bv).size(), bv.size());
    CHECK_EQ(sf::bessel::j0(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::j1(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::jn(3, bv).size(), bv.size());
    CHECK_EQ(sf::bessel::y0(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::y1(bv).size(), bv.size());
    CHECK_EQ(sf::bessel::yn(3, bv).size(), bv.size());
    for (std::size_t i = 0; i < bv.size(); ++i) {
        CHECK_EQ(double_bits(sf::bessel::j0(bv)[i]), double_bits(sf::bessel::j0(bv[i])));
        CHECK_EQ(double_bits(sf::bessel::kn(3, bv)[i]), double_bits(sf::bessel::kn(3, bv[i])));
        CHECK_EQ(double_bits(sf::bessel::yn(3, bv)[i]), double_bits(sf::bessel::yn(3, bv[i])));
    }
}

void test_gamma_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Gamma.Function just below integers (Test_Function_JustBelowIntegers)
    const double jbi_x[] = {1.0 - std::pow(2.0, -52), 2.0 - std::pow(2.0, -52),
                            0.5 - std::pow(2.0, -54), 1.5 - std::pow(2.0, -52),
                            3.0 - std::pow(2.0, -51)};
    const double jbi_v[] = {1.0000000000000004, 1.0000000000000002, 1.7724538509055165,
                            0.8862269254527582, 1.9999999999999993};
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(sf::function(jbi_x[i]), jbi_v[i], 1e-14 * jbi_v[i]);
    }

    // Trigamma (Test_Trigamma, 19 mpmath points to 1e-15 relative)
    const double tri_x[] = {1.2, 1.4, 1.6, 1.8, 0.2, 0.4, 0.6, 0.8, 1e-8, 1e-4,
                            0.5, 1.0, 2.5, 5.0, 10.0, 19.9, 20.5, 100.0, 1e6};
    const double tri_v[] = {
        1.2673772054237793, 1.0253565905295976, 0.8584318931245798, 0.7369741375017003,
        26.267377205423777, 7.275356590529597,  3.6362096709023577, 2.2994741375017,
        1.0000000000000002e+16, 100000001.64469367, 4.934802200544679, 1.6449340668482264,
        0.49035775610023485, 0.22132295573711533, 0.10516633568168575, 0.05153498898307066,
        0.04998959242996099, 0.010050166663333571, 1.0000005000001667e-06
    };
    for (int i = 0; i < 19; ++i) {
        CHECK_NEAR(sf::trigamma(tri_x[i]), tri_v[i], 1e-15 * tri_v[i]);
    }

    // LogGamma (Test_LogGamma_ReferenceValues + SpecialValues)
    const double lg_x[] = {
        3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 60.0, 0.5, 1.5, 2.5, 10.5, 99.5, 199.5,
        1.0 + 1e-3, 1.0 - 1e-3, 1.0 + 1e-8, 1.0 - 1e-8, 1.0 + 1e-15, 1.0 - 1e-15,
        2.0 + 1e-3, 2.0 - 1e-3, 2.0 + 1e-8, 2.0 - 1e-8, 2.0 + 1e-14, 2.0 - 1e-14,
        1e-300, 1e-10, 0.01, 0.2, 0.6, 1.2, 3.7, 7.3, 12.5, 37.1, 1e5, 1e15, 1e300,
        -0.5, -2.5, -0.1, -1e-10, -10.3, -100.7
    };
    const double lg_v[] = {
        0.6931471805599453, 1.791759469228055, 3.1780538303479458, 12.801827480081469,
        39.339884187199495, 71.25703896716801, 184.53382886144948, 0.5723649429247001,
        -0.12078223763524522, 0.2846828704729192, 13.940625219403763, 356.8353828236131,
        855.2863892734525, -0.0005763935982833062, 0.0005780385328913802, -5.772156531688512e-09,
        5.772156760265731e-09, -6.408381213479996e-16, 5.767543092132013e-16,
        0.000423106734800117, -0.0004224618006921073, 4.227843357536779e-09,
        -4.227843293043373e-09, 4.318341110149868e-15, -4.224464129494371e-15,
        690.7755278982137, 23.025850929882736, 4.599479878042022, 1.5240638224307845,
        0.39823385806923495, -0.08537409000331583, 1.428072326665388, 7.147892523022248,
        18.734347511936445, 96.07956574816038, 1051287.7089736569, 3.3538776394910668e+16,
        6.897755278982137e+302, 1.2655121234846454, -0.056243716497674054, 2.3689613327287886,
        23.025850929998178, -14.457515440024208, -365.61225576180533
    };
    for (std::size_t i = 0; i < sizeof(lg_x) / sizeof(lg_x[0]); ++i) {
        double scale = lg_x[i] < 0.0 ? std::max(1.0, std::fabs(lg_v[i])) : std::fabs(lg_v[i]);
        CHECK_NEAR(sf::log_gamma(lg_x[i]), lg_v[i], 1e-15 * scale);
    }
    CHECK_EQ(sf::log_gamma(1.0), 0.0);
    CHECK_EQ(sf::log_gamma(2.0), 0.0);
    for (double p : {0.0, -0.0, -1.0, -2.0, -50.0, -1e20, inf}) {
        CHECK_EQ(sf::log_gamma(p), inf);
    }
    CHECK_TRUE(std::isnan(sf::log_gamma(nan)));
    CHECK_TRUE(std::isnan(sf::log_gamma(-inf)));

    // Incomplete, LowerIncomplete, UpperIncomplete edge values & tails
    CHECK_EQ(sf::lower_incomplete(0.0, 1.0), 1.0);
    CHECK_EQ(sf::upper_incomplete(0.0, 1.0), 0.0);
    CHECK_EQ(sf::lower_incomplete(0.0, inf), 1.0);
    CHECK_EQ(sf::upper_incomplete(0.0, inf), 0.0);
    CHECK_EQ(sf::lower_incomplete(1.0, 0.0), 0.0);
    CHECK_EQ(sf::upper_incomplete(1.0, 0.0), 1.0);
    CHECK_TRUE(std::isnan(sf::lower_incomplete(0.0, 0.0)));
    CHECK_TRUE(std::isnan(sf::upper_incomplete(0.0, 0.0)));
    CHECK_TRUE(std::isnan(sf::lower_incomplete(-1.0, 1.0)));
    CHECK_TRUE(std::isnan(sf::upper_incomplete(-1.0, 1.0)));
    CHECK_EQ(sf::lower_incomplete(1.0, -1.0), 0.0);
    CHECK_EQ(sf::upper_incomplete(1.0, -1.0), 1.0);
    CHECK_EQ(sf::lower_incomplete(inf, 3.0), 0.0);
    CHECK_EQ(sf::upper_incomplete(inf, 3.0), 1.0);
    CHECK_TRUE(std::isnan(sf::lower_incomplete(inf, inf)));
    CHECK_TRUE(std::isnan(sf::upper_incomplete(2.0, nan)));
    CHECK_EQ(sf::lower_incomplete(2.0, inf), 1.0);
    CHECK_EQ(sf::upper_incomplete(2.0, inf), 0.0);
    CHECK_TRUE(std::isnan(sf::incomplete(nan, 2.0)));
    CHECK_TRUE(std::isnan(sf::incomplete(1.0, nan)));
    CHECK_EQ(sf::incomplete(inf, 2.0), 1.0);
    CHECK_THROWS(sf::incomplete(-1.0, 2.0));
    CHECK_THROWS(sf::incomplete(1.0, 0.0));

    // No premature underflow & Hill/Temme large shapes
    CHECK_NEAR(sf::incomplete(0.004641588833612782, 46.41588833612782), 1.8173331985826257e-167,
               1e-13 * 1.8173331985826257e-167);
    CHECK_NEAR(sf::lower_incomplete(2.0, 1e-160), 5e-321,
               2.0 * std::numeric_limits<double>::denorm_min());
    CHECK_NEAR(sf::upper_incomplete(1.5, 700.0), 2.945619361016309e-303,
               1e-13 * 2.945619361016309e-303);
    CHECK_NEAR(sf::incomplete(10500.0, 10001.0), 0.9999995501972493, 1e-12);
    CHECK_NEAR(sf::incomplete(101000.0, 1e5), 0.9991915784870744, 1e-12);
    CHECK_NEAR(sf::incomplete(99000.0, 1e5), 0.0007574199211747684, 1e-15);

    // Regression grid (Test_UpperIncomplete_RegressionGrid, representative Temme/CF/series)
    const double ugrid[][3] = {
        {0.5, 0.1, 0.6547208460185769},
        {1.0, 1.0, 0.36787944117144245},
        {10.0, 25.0, 0.00022147663824878351},
        {100.0, 100.0, 0.48670120172085135},
        {100.0, 205.0, 1.3996754787754716e-16},
        {1000.0, 2005.0, 5.575344815222742e-137},
        {10000.0, 10100.0, 0.15865124955282034},
        {1000000.0, 1001000.0, 0.15865521363165966},
    };
    for (const auto& g : ugrid) {
        CHECK_NEAR(sf::upper_incomplete(g[0], g[1]), g[2], 1e-14 * g[2]);
    }

    // InverseLowerIncomplete / InverseUpperIncomplete (tails, tiny shapes, subnormals, edges)
    const double inv_cases[][4] = {
        {0.001, 0.5, 0.0, 5.2442064082779784e-302},
        {0.001, 0.6, 0.0, 7.960233816826859e-223},
        {0.001, 0.9, 0.0, 9.821659644066881e-47},
        {0.001, 0.1, 1.0, 9.82165964406658e-47},
        {0.001, 0.25, 1.0, 6.470514765088826e-126},
        {2.0, 1e-300, 1.0, 697.3242113793526},
        {0.5, 1e-300, 1.0, 686.9363156111971},
        {1.7782794100389228, 1e-300, 0.0, 2.626385352621008e-169},
        {1000000.0, 1e-08, 0.0, 994398.1597861212},
        {1000000.0, 1e-300, 1.0, 1037505.6569794014},
    };
    for (const auto& ic : inv_cases) {
        double actual = ic[2] == 1.0 ? sf::inverse_upper_incomplete(ic[0], ic[1])
                                     : sf::inverse_lower_incomplete(ic[0], ic[1]);
        CHECK_NEAR(actual, ic[3], (5e-14 + 4e-16 / ic[0]) * ic[3]);
    }
    CHECK_NEAR(sf::inverse_upper_incomplete(0.1, 0.9999999999), 6.073053387272577e-101,
               1e-13 * 6.073053387272577e-101);
    CHECK_NEAR(sf::inverse_lower_incomplete(1e-8, 0.999999), 2.0885675164425588e-44,
               1e-12 * 2.0885675164425588e-44);
    CHECK_NEAR(sf::inverse_upper_incomplete(1e-8, 7e-6), 5.5222627516570352e-305,
               1e-12 * 5.5222627516570352e-305);
    CHECK_NEAR(sf::inverse_upper_incomplete(1e-300, 1e-298), 2.0886719363262584e-44,
               1e-11 * 2.0886719363262584e-44);
    CHECK_EQ(sf::inverse_upper_incomplete(1e-300, 1e-5), 0.0);
    CHECK_EQ(sf::inverse_lower_incomplete(0.01, 1e-6), 0.0);
    CHECK_EQ(sf::inverse_lower_incomplete(2.0, 0.0), 0.0);
    CHECK_EQ(sf::inverse_lower_incomplete(2.0, 1.0), inf);
    CHECK_EQ(sf::inverse_upper_incomplete(2.0, 0.0), inf);
    CHECK_EQ(sf::inverse_upper_incomplete(2.0, 1.0), 0.0);
    CHECK_TRUE(std::isnan(sf::inverse_lower_incomplete(-1.0, 0.5)));
    CHECK_TRUE(std::isnan(sf::inverse_lower_incomplete(2.0, 1.5)));
    CHECK_TRUE(std::isnan(sf::inverse_upper_incomplete(nan, 0.5)));
    const double sub_x = sf::inverse_upper_incomplete(2.0, 1e-310);
    CHECK_NEAR(sf::log_incomplete_ratio(2.0, sub_x, true), std::log(1e-310), 1e-12 * 713.8);

    // Exposed Wave 3 internal helpers
    // RatioHalf (8 mpmath points)
    const double rh[][2] = {
        {0.001, 564.9713307845761}, {0.25, 2.958675119188639},
        {0.75, 1.3519564801345694}, {1.0, 1.1283791670955126},
        {2.5, 0.6646701940895685},  {150.0, 0.08171772770686318},
        {10000.0, 0.010000125000781202}, {100000000.0, 0.000100000000125},
    };
    for (const auto& c : rh) CHECK_NEAR(sf::ratio_half(c[0]), c[1], 2e-15 * c[1]);

    // LogGammaDifference (12 mpmath points + out-of-domain NaN)
    const double lgd[][3] = {
        {1000.0, 0.001, 0.0069072556958987286}, {1000.0, -0.001, -0.006907254695398562},
        {2.5, 0.001, 0.0007034017801652782},    {0.5, 1e-06, -1.963507558623128e-06},
        {0.5, -0.4999, 8.637917715709373},      {4001.0, 0.3, 2.4882636387808064},
        {1000000.0, -0.5, -6.907754903982012},  {3.0, 10.0, 19.29406731510194},
        {20.0, -19.5, -38.767519244274794},     {8.0, 1e-12, 2.0156414779556764e-12},
        {1.0005, -0.001, 0.0005772157650729545}, {7.5, 0.75, 1.49882268284639},
    };
    for (const auto& c : lgd) {
        CHECK_NEAR(sf::log_gamma_difference(c[0], c[1]), c[2], 2e-15 * std::fabs(c[2]));
    }
    CHECK_EQ(sf::log_gamma_difference(5.0, 0.0), 0.0);
    CHECK_TRUE(std::isnan(sf::log_gamma_difference(1.0, -1.0)));
    CHECK_TRUE(std::isnan(sf::log_gamma_difference(1.0, -1e20)));
    CHECK_TRUE(std::isnan(sf::log_gamma_difference(0.0, 1.0)));
    CHECK_TRUE(std::isnan(sf::log_gamma_difference(inf, 1.0)));

    // LogGammaOnePlus (11 mpmath points)
    const double lg1p[][2] = {
        {1e-300, -5.772156649015329e-301}, {1e-10, -5.7721566481928616e-11},
        {-1e-08, 5.772156731262032e-09},   {0.001, -0.0005763935982833696},
        {0.25, -0.09827183642181316},      {-0.3, 0.2608672465316665},
        {-0.3203125, 0.2862428123190013},  {0.5, -0.12078223763524522},
        {-0.5, 0.5723649429247001},        {0.75, -0.08440112102048555},
        {-0.9, 2.252712651734206},
    };
    for (const auto& c : lg1p) {
        CHECK_NEAR(sf::log_gamma_one_plus(c[0]), c[1], 1e-15 * std::fabs(c[1]));
    }
    CHECK_EQ(sf::log_gamma_one_plus(0.0), 0.0);
    CHECK_EQ(sf::log_gamma_one_plus(1.0), 0.0);
    CHECK_EQ(sf::log_gamma_one_plus(3.5), sf::log_gamma(4.5));

    // ZetaInteger
    CHECK_NEAR(sf::zeta_integer(2), num::kPi * num::kPi / 6.0, 1e-15);
    CHECK_NEAR(sf::zeta_integer(3), 1.2020569031595942854, 1e-15);
    CHECK_NEAR(sf::zeta_integer(4), std::pow(num::kPi, 4) / 90.0, 1e-15);
    CHECK_NEAR(sf::zeta_integer(20), 1.0 + std::pow(2.0, -20) + std::pow(3.0, -20), 1e-12);
    CHECK_EQ(sf::zeta_integer(65), 1.0);
    CHECK_THROWS(sf::zeta_integer(1));

    // LogIncompleteRatio with shape derivative (all 10 mpmath points)
    const double lir[][5] = {
        {0.3, 0.2, 0.0, -0.41930028795632035, -1.556456032228477},
        {0.3, 0.2, 1.0, -1.071503254376882, 2.988030363627726},
        {5.0, 2.0, 0.0, -2.944031732572081, -1.0809114750831792},
        {5.0, 9.0, 1.0, -2.901083376074, 0.839148885416154},
        {100.0, 105.0, 1.0, -1.2047909468838265, 0.1151664255845481},
        {100.0, 95.0, 0.0, -1.1477285508168387, -0.11340905103049531},
        {20000.0, 21000.0, 0.0, -1.714866608576869e-12, -8.536083365636196e-14},
        {0.5, 30.0, 1.0, -32.28898703270474, 5.3965135605268},
        {50.0, 10.0, 0.0, -43.13137931408243, -1.6241118212333785},
        {0.001, 1e-05, 1.0, -4.521108920080178, 994.6164157622044},
    };
    for (const auto& c : lir) {
        bool upper = c[2] == 1.0;
        double deriv = 0.0;
        double val = sf::log_incomplete_ratio(c[0], c[1], upper, deriv);
        CHECK_EQ(double_bits(val), double_bits(sf::log_incomplete_ratio(c[0], c[1], upper)));
        CHECK_NEAR(val, c[3], 1e-15 * std::max(1.0, std::fabs(c[3])));
        CHECK_NEAR(deriv, c[4], 1e-14 * std::fabs(c[4]));
    }

    // StirlingRemainder, LogIncompleteFactor, LogSmallUpperIncomplete
    CHECK_NEAR(sf::stirling_remainder(20.0),
               sf::log_gamma(20.0) - (19.5 * std::log(20.0) - 20.0 + num::kLogSqrt2PI), 1e-14);
    CHECK_NEAR(sf::log_incomplete_factor(25.0, 25.0),
               25.0 * std::log(25.0) - 25.0 - sf::log_gamma(25.0), 1e-13);
    double small_d = 0.0;
    CHECK_NEAR(sf::log_small_upper_incomplete(0.001, 1e-5, small_d), -4.521108920080178, 1e-14);
    CHECK_NEAR(small_d, 994.6164157622044, 1e-11);

    // Vector overloads
    const std::vector<double> gv = {0.5, 1.5, 5.0, 25.0};
    const std::vector<double> gx = {0.2, 2.0, 6.0, 25.0};
    const std::vector<double> gp = {0.1, 0.5, 0.9, 1e-10};
    CHECK_EQ(double_bits(sf::log_gamma(gv)[2]), double_bits(sf::log_gamma(5.0)));
    CHECK_EQ(double_bits(sf::trigamma(gv)[1]), double_bits(sf::trigamma(1.5)));
    CHECK_EQ(double_bits(sf::lower_incomplete(gv, gx)[3]),
             double_bits(sf::lower_incomplete(25.0, 25.0)));
    CHECK_EQ(double_bits(sf::upper_incomplete(gv, gx)[3]),
             double_bits(sf::upper_incomplete(25.0, 25.0)));
    CHECK_EQ(double_bits(sf::inverse_lower_incomplete(gv, gp)[3]),
             double_bits(sf::inverse_lower_incomplete(25.0, 1e-10)));
    CHECK_EQ(double_bits(sf::inverse_upper_incomplete(gv, gp)[3]),
             double_bits(sf::inverse_upper_incomplete(25.0, 1e-10)));
    CHECK_THROWS(sf::lower_incomplete(gv, std::vector<double>{1.0}));
}

void test_beta_v230() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Test_LogFunction_ReferenceValues (all 26 mpmath 400-digit points + symmetry)
    const double lb[][3] = {
        {0.5, 0.5, 1.1447298858494002},
        {2.0, 3.0, -2.4849066497880004},
        {0.001, 0.002, 7.313217104417236},
        {1e-10, 3.5, 23.02585092977242},
        {0.5, 1e6, -6.335390211057437},
        {0.5, 1e15, -16.69702325453064},
        {3.7, 1e7, -58.208882081380345},
        {7.9, 7.9, -10.703832437848734},
        {1.5, 1500.25, -11.091112700256792},
        {5.5, 2500.0, -39.07938579535403},
        {1000.0, 1000.0, -1388.4826016359023},
        {1e5, 1e5, -138633.92706134808},
        {8.0, 1e10, -175.68164608125824},
        {1e8, 0.25, -3.317147660352514},
        {2.5e7, 3e7, -37895515.41140297},
        {12.5, 1e300, -8615.959751215734},
        {1e-300, 1e-300, 691.4686750787737},
        {0.9219, 7.5939, -1.8140586851054754},
        {0.7052453993501302, 7.681687846760826, -1.16997303546981},
        {0.8739311446570729, 7.6339892317246765, -1.6825461302652165},
        {0.5, 2.5, 0.16390063283767395},
        {0.25, 3.75, 0.9830786340634395},
        {0.1, 5.5, 2.0906131618193924},
        {0.999, 2.001, -0.6921460352922537},
        {0.01, 7.99, 4.5793301230650885},
        {0.75, 4.25, -0.8603159514662788},
    };
    for (const auto& c : lb) {
        double tol = 1e-15 * std::max(1.0, std::fabs(c[2]));
        CHECK_NEAR(sf::beta::log_function(c[0], c[1]), c[2], tol);
        CHECK_EQ(sf::beta::log_function(c[0], c[1]), sf::beta::log_function(c[1], c[0]));
    }
    CHECK_TRUE(std::isnan(sf::beta::log_function(nan, 2.0)));
    CHECK_EQ(sf::beta::log_function(inf, 2.0), -inf);
    CHECK_NEAR(sf::beta::log_function(-0.5, 2.0), 1.3862943611198906, 1e-15);
    CHECK_EQ(sf::beta::function(7.5, 12.25), std::exp(sf::beta::log_function(7.5, 12.25)));

    // Test_Incomplete_LargeShape_MpmathOracle & SmallShapeBelowAsymptoticShape
    const double inc_large[][4] = {
        {3217.498503960504, 0.052249964750908894, 0.9999836000654025, 0.12044471354300114},
        {1167.80589183603, 0.025166336558533956, 0.9999606071761743, 0.062560438832504961},
        {2305.3599894211384, 0.01839213353908136, 0.9999773323227816, 0.043888529386076856},
        {603.8638489638837, 0.021083286313687603, 0.9998821141221607, 0.044349845868886753},
        {14.999, 1e-10, 0.999999, 1.0564031165429819e-9},
        {14.999, 1e-05, 0.999999, 0.00010563481075749502},
        {10.0, 1e-05, 0.999999, 0.00010985955502365953},
        {5.0, 1e-10, 0.999999, 1.1732181217788162e-9},
        {1.5, 1e-10, 0.999999, 1.3201805410376596e-9},
        {10.0, 1e-10, 0.999999999999, 2.4802074953253948e-9},
        {3.0, 1e-10, 0.999999999999, 2.6131043203816287e-9},
    };
    for (const auto& c : inc_large) {
        CHECK_NEAR(sf::beta::incomplete(c[0], c[1], c[2]), c[3], 1e-13 * c[3]);
        CHECK_NEAR(sf::beta::incomplete(c[1], c[0], 1.0 - c[2]), 1.0 - c[3], 1e-13);
    }

    // Test_Incomplete_HugeShape_Finite
    for (double x : {0.7, 0.8, 0.9, 1.0 - 1e-9}) {
        double v = sf::beta::incomplete(1e305, 0.5, x);
        CHECK_EQ(double_bits(v), std::uint64_t{0ULL});
        CHECK_EQ(sf::beta::incomplete(1.7e308, 0.5, x), 0.0);
    }
    CHECK_NEAR(sf::beta::incomplete(0.5, 1e305, 1e-305), 0.84270079294971487, 1e-15);

    // Test_IncompleteInverse_SmallTail_MpmathOracle (all 11 points)
    const double binv[][4] = {
        {100.0, 0.5, 1e-12, 0.77503783769810146},
        {100.0, 0.5, 2e-10, 0.81641606901002351},
        {300.0, 0.5, 1e-20, 0.86468569608042303},
        {1000.0, 1.0, 1e-100, 0.79432823472428150},
        {1e4, 0.1, 1e-300, 0.93401025014305818},
        {300.0, 2.0, 1e-20, 0.84676040157092620},
        {1000.0, 100.0, 1e-20, 0.80863075850883868},
        {1e4, 20.0, 1e-300, 0.92522316039532233},
        {0.1, 100.0, 0.999999999999, 0.20257619700514166},
        {100.0, 1.0, 1e-6, 0.87096358995608064},
        {75.0, 0.5, 0.999999, 0.99999999999998949},
    };
    for (const auto& c : binv) {
        CHECK_NEAR(sf::beta::incomplete_inverse(c[0], c[1], c[2]), c[3], 1e-15 * c[3]);
    }

    // Test_IncompleteInverse_UnderflowingRoot
    CHECK_EQ(sf::beta::incomplete_inverse(0.5, 100.0, 1e-300), 0.0);
    CHECK_EQ(sf::beta::incomplete_inverse(0.1, 0.5, 1e-50), 0.0);
    CHECK_EQ(sf::beta::incomplete_inverse(0.1, 0.5, 1e-300), 0.0);
    CHECK_EQ(sf::beta::incomplete_inverse(0.5, 5.0, 1e-300), 0.0);
    CHECK_NEAR(sf::beta::incomplete_inverse(0.5, 2.0, 1e-155), 4.4444444444444446e-311,
               1e-12 * 4.4444444444444446e-311);
    CHECK_NEAR(sf::beta::incomplete_inverse(0.1, 5.0, 1e-31), 1.3321008721895818e-311,
               1e-12 * 1.3321008721895818e-311);

    // Test_Beta.Test_IncompleteRatio (AS 63)
    const double rx[] = {0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.8, 0.8, 0.8};
    const double rp[] = {2.0, 3.0, 4.0, 2.0, 3.0, 4.0, 2.0, 3.0, 4.0};
    const double rq[] = {4.0, 6.0, 9.0, 4.0, 6.0, 9.0, 4.0, 6.0, 9.0};
    const double rv[] = {0.26272, 0.2030822, 0.2054311, 0.8125, 0.8554688,
                         0.927002, 0.99328,  0.9987686, 0.9999378};
    for (int i = 0; i < 9; ++i) {
        double lbv = sf::beta::log_function(rp[i], rq[i]);
        CHECK_NEAR(sf::beta::incomplete_ratio(rx[i], rp[i], rq[i], lbv), rv[i], 1e-4);
    }

    // Exposed Wave 3 internal helpers
    CHECK_EQ(sf::beta::asymptotic_minimum_shape, 15.0);
    CHECK_EQ(sf::beta::asymptotic_minimum_log_variable, -0.35667494393873238);
    CHECK_NEAR(sf::beta::incbcf(4.0, 2.0, 4.2), -0.23046874999999992, 1e-14);
    CHECK_NEAR(sf::beta::incbd(4.0, 2.0, 4.2), 0.7375, 1e-14);
    CHECK_NEAR(sf::beta::power_series(4.0, 2.0, 4.2), -3671.801280000001, 1e-11);
    const double pe_a = 1.0 + 1e-8;
    const double pe_b = 1.0 + 3e-8;
    CHECK_NEAR(sf::beta::product_error(pe_a, pe_b, pe_a * pe_b),
               std::fma(pe_a, pe_b, -(pe_a * pe_b)), 1e-30);
    CHECK_NEAR(sf::beta::asymptotic_incomplete(100.0, 0.5, std::log(0.95), 0.0, false),
               sf::beta::incomplete(100.0, 0.5, 0.95), 1e-15);
    CHECK_NEAR(sf::beta::asymptotic_incomplete(100.0, 0.5, std::log(0.95), 0.0, true),
               std::log(sf::beta::incomplete(100.0, 0.5, 0.95)), 1e-14);

    // Vector overloads
    const std::vector<double> va = {0.5, 2.0, 100.0};
    const std::vector<double> vb = {0.5, 3.0, 0.5};
    const std::vector<double> vx = {0.25, 0.5, 0.95};
    CHECK_EQ(double_bits(sf::beta::log_function(va, vb)[2]),
             double_bits(sf::beta::log_function(100.0, 0.5)));
    CHECK_EQ(double_bits(sf::beta::incomplete(va, vb, vx)[2]),
             double_bits(sf::beta::incomplete(100.0, 0.5, 0.95)));
    CHECK_EQ(double_bits(sf::beta::incomplete_inverse(va, vb, vx)[2]),
             double_bits(sf::beta::incomplete_inverse(100.0, 0.5, 0.95)));
    CHECK_THROWS(sf::beta::incomplete(va, std::vector<double>{1.0}, vx));
}

}  // namespace

int main() {
    test_tools_constants_clamp_hypot();
    test_tools_log1p_expm1_and_helpers();
    test_tools_compensated_sum();
    test_tools_log_sum_exp();
    test_evaluate_chebyshev();
    test_factorial_v230();
    test_debye_v230();
    test_erf_v230();
    test_bessel_v230();
    test_gamma_v230();
    test_beta_v230();
    return chtest::summary("test_numerics_v230_special_functions");
}
