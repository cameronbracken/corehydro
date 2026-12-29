// Unit tests for Numerics v2.3.0 (f97fb00) Wave 3B:
// 17 complex & composite univariate distributions.
// Oracles curated from upstream/Numerics/Test_Numerics/Distributions/Univariate/ @ f97fb00.

#include "check.hpp"

#include "corehydro/numerics/distributions/beta_distribution.hpp"
#include "corehydro/numerics/distributions/chi_squared.hpp"
#include "corehydro/numerics/distributions/competing_risks.hpp"
#include "corehydro/numerics/distributions/empirical_distribution.hpp"
#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/gumbel.hpp"
#include "corehydro/numerics/distributions/kernel_density.hpp"
#include "corehydro/numerics/distributions/log_pearson_type_iii.hpp"
#include "corehydro/numerics/distributions/mixture.hpp"
#include "corehydro/numerics/distributions/noncentral_t.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/pearson_type_iii.hpp"
#include "corehydro/numerics/distributions/pert.hpp"
#include "corehydro/numerics/distributions/pert_percentile.hpp"
#include "corehydro/numerics/distributions/pert_percentile_z.hpp"
#include "corehydro/numerics/distributions/rayleigh.hpp"
#include "corehydro/numerics/distributions/student_t.hpp"
#include "corehydro/numerics/distributions/triangular.hpp"
#include "corehydro/numerics/distributions/truncated_distribution.hpp"
#include "corehydro/numerics/distributions/truncated_normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/distributions/uniform_discrete.hpp"
#include "corehydro/numerics/distributions/von_mises.hpp"
#include "corehydro/numerics/distributions/weibull.hpp"
#include "corehydro/numerics/math/special/bessel.hpp"
#include "corehydro/numerics/tools.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <vector>

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
using data::paired_data::ExtrapolationSides;

namespace {

// =========================================================================
// 1. NoncentralT
// =========================================================================
void test_noncentral_t() {
    // High-precision mean and standard deviation via gamma::ratio_half,
    // including large nu where Gamma(nu/2) overflows.
    struct MomentRow {
        double v, d, mean, sd;
    };
    const MomentRow mom_table[] = {
        {2.5, 0.0, 0.0, 2.23606797749979},
        {2.5, 1.5, 2.267299944151681, 3.3330693006971495},
        {2.5, -2.0, -3.0230665922022415, 3.9825956836102163},
        {10.0, 1.5, 1.6255834619087155, 1.1916284690996921},
        {100.0, -2.0, -2.01515790698001, 1.020382000165857},
        {343.0, 1.5, 1.5032898747352625, 1.0045800794840356},
        {345.0, -2.0, -2.004360993649095, 1.0058287757309636},
        {1000.0, 1.5, 1.5011261731066854, 1.001565394003897},
    };
    for (const auto& r : mom_table) {
        NoncentralT t(r.v, r.d);
        CHECK_NEAR(t.mean(), r.mean, 1e-12 * std::fabs(r.mean) + 1e-15);
        CHECK_NEAR(t.standard_deviation(), r.sd, 1e-12 * r.sd);
    }

    // Closed-form skewness & kurtosis + existence thresholds.
    struct HigherMomRow {
        double v, d, skew, kurt, skew_rtol, kurt_rtol;
    };
    const HigherMomRow hm_table[] = {
        {5.0, 0.0, 0.0, 9.0, 0.0, 1e-14},
        {5.0, 1.5, 1.7323349900113402, 17.164195033641584, 1e-14, 1e-14},
        {5.0, -2.0, -2.0763577541042182, 20.843148665973196, 1e-14, 1e-14},
        {10.0, 1.5, 0.57405824314791092, 4.5175595001275408, 1e-13, 1e-14},
        {100.0, -2.0, -0.060878015186453743, 3.0675012540385171, 1e-12, 1e-13},
        {345.0, 1.5, 0.01311968259623633, 3.0178255449638961, 5e-11, 1e-12},
        {1000.0, -2.0, -0.006008527268037405, 3.0060722892744272, 2e-9, 2e-11},
    };
    for (const auto& r : hm_table) {
        NoncentralT t(r.v, r.d);
        CHECK_NEAR(t.skewness(), r.skew, r.skew_rtol * std::fabs(r.skew) + 1e-15);
        CHECK_NEAR(t.kurtosis(), r.kurt, r.kurt_rtol * r.kurt);
    }
    CHECK_TRUE(std::isnan(NoncentralT(2.5, 1.5).skewness()));
    CHECK_TRUE(std::isnan(NoncentralT(3.0, 1.5).skewness()));
    CHECK_NEAR(NoncentralT(3.5, 1.5).skewness(), 5.8286740738679441, 1e-13 * 5.8286740738679441);
    CHECK_TRUE(std::isnan(NoncentralT(3.5, 1.5).kurtosis()));
    CHECK_TRUE(std::isnan(NoncentralT(4.0, 1.5).kurtosis()));
    CHECK_NEAR(NoncentralT(4.5, 1.5).kurtosis(), 35.160976085109604, 1e-13 * 35.160976085109604);

    // PDF at zero (ratio_half, large nu).
    CHECK_NEAR(NoncentralT(400.0, 1.0).pdf(0.0), 0.24181954022381516, 1e-13 * 0.24181954022381516);
    CHECK_NEAR(NoncentralT(5000.0, 1.0).pdf(0.0),
               StudentT(5000.0).pdf(0.0) * std::exp(-0.5), 1e-13);
    CHECK_NEAR(NoncentralT(340.0, -2.0).pdf(0.0), 0.0539512819220309, 1e-15 * 0.0539512819220309);

    // High-precision PDF / LogPDF / CDF / CCDF oracle (including negative_tail_integral for x<0, mu>0).
    struct OracleRow {
        double x, v, mu, pdf, cdf, ccdf;
    };
    const OracleRow oracle[] = {
        {-5.0, 10.0, 2.0, 4.2222480713063658e-7, 2.5188462768958445e-7, 0.99999974811537231},
        {60.0, 10.0, 2.0, 8.598197149800068e-13, 0.99999999999481749, 5.1825136361448232e-12},
        {1e-9, 10.0, 2.0, 0.05266009346176539, 0.022750132000839301, 0.9772498679991607},
        {-1e-9, 10.0, 2.0, 0.052660093245801524, 0.022750131895519114, 0.97724986810448089},
        {1.4, 4.0, 2.42, 0.23552141801722211, 0.15955740663227623, 0.84044259336772377},
        {-2.0, 9.0, 1.75, 0.00083062247363953004, 0.00035703726877226363, 0.99964296273122774},
        {3.0, 1000.0, 1.5, 0.12970229767045064, 0.93265888363915856, 0.067341116360841441},
        {-0.5, 2.5, 3.0, 0.00083470115575142798, 0.00035293391112280933, 0.99964706608887719},
        {-1e-9, 1.0, 1.0, 0.19306470501813709, 0.15865525373839235, 0.84134474626160765},
    };
    for (const auto& r : oracle) {
        NoncentralT t(r.v, r.mu);
        CHECK_NEAR(t.pdf(r.x), r.pdf, 1e-12 * r.pdf);
        CHECK_NEAR(t.log_pdf(r.x), std::log(r.pdf), 1e-13 * std::fabs(std::log(r.pdf)));
        CHECK_NEAR(t.cdf(r.x), r.cdf, 1e-12 * r.cdf);
        CHECK_NEAR(t.ccdf(r.x), r.ccdf, 1e-12 * r.ccdf);
    }

    // Very large noncentrality (mu = 40, where exp(-mu^2/2) underflows).
    {
        NoncentralT t(5.0, 40.0);
        CHECK_NEAR(t.cdf(40.0), 0.41625955025322483, 1e-12 * 0.41625955025322483);
        CHECK_NEAR(t.ccdf(40.0), 0.58374044974677517, 1e-12 * 0.58374044974677517);
        CHECK_NEAR(t.pdf(40.0), 0.030415436072516136, 1e-12 * 0.030415436072516136);
        CHECK_NEAR(t.inverse_cdf(0.5), 42.872618576920202, 1e-12 * 42.872618576920202);
    }

    // Non-finite arguments & NaN rejection in inverse_cdf.
    {
        NoncentralT t(7.0, 2.0);
        CHECK_EQ(t.cdf(std::numeric_limits<double>::infinity()), 1.0);
        CHECK_EQ(t.cdf(-std::numeric_limits<double>::infinity()), 0.0);
        CHECK_EQ(t.ccdf(std::numeric_limits<double>::infinity()), 0.0);
        CHECK_EQ(t.ccdf(-std::numeric_limits<double>::infinity()), 1.0);
        CHECK_EQ(t.pdf(std::numeric_limits<double>::infinity()), 0.0);
        CHECK_TRUE(std::isnan(t.cdf(std::numeric_limits<double>::quiet_NaN())));
        CHECK_THROWS(t.inverse_cdf(std::numeric_limits<double>::quiet_NaN()));
    }

    // Extreme quantiles (lower & upper tail solves).
    {
        NoncentralT t(10.0, 2.0);
        CHECK_NEAR(t.inverse_cdf(1e-10), -11.768545467626908, 1e-12 * 11.768545467626908);
        CHECK_NEAR(t.inverse_cdf(0.999999), 17.336750141870533, 1e-12 * 17.336750141870533);
        for (double p : {1e-30, 1e-5, 0.3, 0.9, 1.0 - 1e-12}) {
            double x = t.inverse_cdf(p);
            double actual = p < 0.5 ? t.cdf(x) : t.ccdf(x);
            double target = p < 0.5 ? p : 1.0 - p;
            CHECK_NEAR(actual, target, 1e-9 * target);
        }
    }

    // MLE matching scipy.stats.nct.fit + estimation validation + bootstrap + vector overloads.
    {
        std::vector<double> sample = {
            1.9, 2.8, 1.2, 3.5, 2.2, 0.7, 2.9, 4.8, 1.6, 2.4,
            3.1, 1.8, 2.0, 6.3, 2.6, 1.4, 2.3, 3.9, 0.9, 2.7
        };
        NoncentralT t;
        t.estimate(sample, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(t.parameters_valid());
        CHECK_TRUE(t.log_likelihood(sample) >= -31.906983722436404 - 1e-6);
        CHECK_NEAR(t.degrees_of_freedom(), 8.172751328417844, 1e-2);
        CHECK_NEAR(t.noncentrality(), 2.327709174283645, 1e-3);

        CHECK_THROWS(t.estimate(sample, ParameterEstimationMethod::MethodOfMoments));
        CHECK_THROWS(t.estimate({1.0, 2.0, 3.0}, ParameterEstimationMethod::MaximumLikelihood));
        {
            std::vector<double> init, lo, hi;
            CHECK_THROWS(t.get_parameter_constraints(
                {1.0, std::numeric_limits<double>::infinity(), 3.0, 4.0}, init, lo, hi));
            t.get_parameter_constraints(sample, init, lo, hi);
            for (int i = 0; i < 2; ++i) {
                CHECK_TRUE(lo[i] <= init[i] && init[i] <= hi[i]);
            }
        }

        NoncentralT base_t(12.0, 1.5);
        auto boot = base_t.bootstrap(ParameterEstimationMethod::MaximumLikelihood, 100, 12345);
        auto* boot_nct = dynamic_cast<NoncentralT*>(boot.get());
        CHECK_TRUE(boot_nct != nullptr);
        CHECK_TRUE(boot_nct->parameters_valid());
        CHECK_NEAR(boot_nct->noncentrality(), 1.5, 0.75);

        // Vector overloads inherited from UnivariateDistributionBase.
        auto pdfs = base_t.pdf(std::vector<double>{0.0, 1.0, 2.0});
        CHECK_EQ(pdfs.size(), static_cast<std::size_t>(3));
        CHECK_NEAR(pdfs[1], base_t.pdf(1.0), 0.0);
        auto cdfs = base_t.cdf(std::vector<double>{0.0, 1.0});
        CHECK_NEAR(cdfs[0], base_t.cdf(0.0), 0.0);
    }
}

// =========================================================================
// 2. PearsonTypeIII
// =========================================================================
void test_pearson_type_iii() {
    // Conditional moments for |gamma| < 0.6 (standardized boundary recurrence) and |gamma| >= 0.6.
    struct CondRow {
        double g, a, b, m1, m2, m3, m4;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const CondRow small_skew[] = {
        {0.0, -1.0, 1.0, 0.0, 0.2911250947727932, 0.0, 0.16450037909117285},
        {0.0, 2.0, 5.0, 2.3731800849531375, 5.746164117648071, 14.237708143911394, 36.216286994499335},
        {1e-6, -1.0, 1.0, -1.1814581753787273e-7, 0.2911250947728043, -6.331235784081389e-8, 0.16450037909118131},
        {-1e-6, 2.0, 5.0, 2.373179737436382, 5.746162239876494, 14.237700339611242, 36.216257374720364},
        {0.001, -1.0, inf, 0.28755201418799275, 0.7125917618191012, 0.8633686343257975, 1.8515183242207995},
        {-0.01, -inf, 0.5, -0.509377337221865, 0.7478582180751768, -1.153577590929948, 2.1972061509367466},
        {0.59, -1.0, 1.0, -0.07075388941215192, 0.29511153612034924, -0.03814586192544972, 0.16755945405395878},
        {-0.59, 2.0, 5.0, 2.1594038754992373, 4.681783607726199, 10.194170924436966, 22.298740559045783},
        {0.6, -1.0, 1.0, -0.07199083845507898, 0.29525244713684695, -0.03882104708312876, 0.16766809770909552},
        {-0.6, -inf, 0.5, -0.5181691814725278, 0.8963661637054945, -1.703700356536484, 4.157657664315253},
    };
    for (const auto& r : small_skew) {
        auto m = PearsonTypeIII(0.0, 1.0, r.g).conditional_moments(r.a, r.b);
        double tol = std::fabs(r.g) < 0.6 ? 2e-12 : 5e-9;
        CHECK_NEAR(m[0], r.m1, tol * std::fabs(r.m1) + 1e-15);
        CHECK_NEAR(m[1], r.m2, tol * std::fabs(r.m2) + 1e-15);
        CHECK_NEAR(m[2], r.m3, tol * std::fabs(r.m3) + 1e-15);
        CHECK_NEAR(m[3], r.m4, tol * std::fabs(r.m4) + 1e-15);
    }

    // Location/scale & whole-line & undefined intervals.
    {
        auto wl = PearsonTypeIII(5.0, 2.0, 0.01).conditional_moments(-inf, inf);
        CHECK_NEAR(wl[0], 5.0, 1e-14);
        CHECK_NEAR(wl[1], 4.0, 1e-14);
        CHECK_NEAR(wl[2], 8.0 * 0.01, 1e-13);
        CHECK_NEAR(wl[3], 16.0 * (3.0 + 1.5 * 0.0001), 1e-13);

        auto zero = PearsonTypeIII(3.0, 0.5, 0.0).conditional_moments(2.0, 3.2);
        auto nrm = Normal(3.0, 0.5).conditional_moments(2.0, 3.2);
        for (int k = 0; k < 4; ++k) CHECK_NEAR(zero[k], nrm[k], 1e-14 * std::max(1.0, std::fabs(nrm[k])));

        auto bad = PearsonTypeIII(0.0, 1.0, 0.5).conditional_moments(-inf, -5.0);
        for (double v : bad) CHECK_TRUE(std::isnan(v));
        auto tiny_mass = PearsonTypeIII(0.0, 1.0, 0.01).conditional_moments(40.0, 41.0);
        for (double v : tiny_mass) CHECK_TRUE(std::isnan(v));
    }

    // Truncated-gamma conditional moments at |gamma| >= 0.6 (FMA-tolerant ~1e-10 relative).
    {
        auto m = PearsonTypeIII(100.0, 15.0, 0.6).conditional_moments(85.0, 115.0);
        CHECK_NEAR(m[0], 98.9201374233989, 1e-11 * 98.92);
        CHECK_NEAR(m[1], 66.4318006008791, 1e-11 * 66.43);
        CHECK_NEAR(m[2], -131.02103386988077, 1e-10 * 131.02);
        CHECK_NEAR(m[3], 8488.197445749547, 1e-10 * 8488.20);
    }

    // Knuth two-sum centered unit gamma log density & log tails below |gamma| < 0.1.
    struct TailRow {
        double g, x, log_pdf, log_cdf, log_ccdf;
    };
    const TailRow tails[] = {
        {1e-6, -30.0, -450.9234235837178, -454.3257439903756, -4.884683154279846e-198},
        {1e-6, 30.0, -450.9144535837166, -4.928843563598553e-198, -454.31674402356083},
        {-1e-6, -30.0, -450.9144535837166, -454.31674402356083, -4.928843563598553e-198},
        {0.001, 20.0, -199.60547621255978, -1.0342956984650212e-88, -202.59376747296827},
        {0.05, -4.574785358853457, -12.135095893353434, -13.815510557964272, -1.0000005000003347e-6},
        {-0.03, 2.304265772351977, -3.6014072902489267, -0.010050335853501445, -4.605170185988091},
    };
    for (const auto& r : tails) {
        PearsonTypeIII d(0.0, 1.0, r.g);
        CHECK_NEAR(d.log_pdf(r.x), r.log_pdf, 1e-12 * std::max(1.0, std::fabs(r.log_pdf)));
        CHECK_NEAR(d.log_cdf(r.x), r.log_cdf, 1e-12 * std::max(1.0, std::fabs(r.log_cdf)) + 1e-20);
        CHECK_NEAR(d.log_ccdf(r.x), r.log_ccdf, 1e-12 * std::max(1.0, std::fabs(r.log_ccdf)) + 1e-20);
    }

    // Order-8 Cornish-Fisher quantile & quantile_gradient (|gamma| <= 0.03) + gamma path beyond.
    struct QuantRow {
        double g, p, q, dqdg, q_rtol, d_rtol;
    };
    const QuantRow qrows[] = {
        {1e-12, 1e-6, -4.7534243088193, 3.599173776617046, 4e-16, 1e-13},
        {-0.002, 0.5, 0.0003333333135802397, -0.166666637037019, 4e-16, 1e-13},
        {0.005, 0.999999, 4.77143301522681, 3.604302348820344, 4e-16, 1e-13},
        {-0.0299, 0.99, 2.304339452999121, 0.7368040603980558, 4e-16, 1e-13},
        {-0.016, 1e-30, -11.814324379694858, 22.048097400863778, 4e-16, 1e-13},
        {0.0301, 0.5, -0.005016599325540457, -0.16665995455652624, 1e-14, 5e-12},
        {0.05, 1e-6, -4.574785358853457, 3.5457194876203704, 1e-14, 5e-12},
    };
    for (const auto& r : qrows) {
        PearsonTypeIII d(0.0, 1.0, r.g);
        CHECK_NEAR(d.inverse_cdf(r.p), r.q, r.q_rtol * (1.0 + std::fabs(r.q)));
        CHECK_NEAR(d.quantile_gradient(r.p)[2], r.dqdg, r.d_rtol * std::fabs(r.dqdg));
    }

    // L-moments via exact gamma::ratio_half (across alpha = 100 and > 171).
    {
        PearsonTypeIII d;
        CHECK_NEAR(d.linear_moments_from_parameters({3.0, 0.3, 0.19})[1], 0.1690660404626627, 3e-15 * 0.17);
        CHECK_NEAR(d.linear_moments_from_parameters({3.0, 0.3, 0.15})[1], 0.16913790831003775, 3e-15 * 0.17);
        CHECK_NEAR(d.linear_moments_from_parameters({3.0, 0.3, 0.002})[1], 0.1692568539072188, 3e-15 * 0.17);

        auto p = d.parameters_from_linear_moments({3.0, 0.17, 0.0249});
        CHECK_EQ(p[0], 3.0);
        CHECK_NEAR(p[1], 0.3015371952184198, 3e-15 * 0.3015371952184198);
        CHECK_NEAR(p[2], 0.1528394551987608, 1e-15 * 0.1528394551987608);
    }

    // Parameter covariance: Bernoulli B2..B36 below 0.15, trigamma above.
    const std::pair<double, double> cov_rows[] = {
        {0.3, 5.604637825817938},
        {0.5, 4.948232207631228},
        {0.7, 4.0697304381664265},
        {0.77, 3.7300037226093092},
        {0.78, 3.680673250778186},
        {1.0, 2.584704719215949},
    };
    for (const auto& kv : cov_rows) {
        auto c = PearsonTypeIII(0.0, 1.0, kv.first)
                     .parameter_covariance(1, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(c[2][2], kv.second, 1e-13 * kv.second);
    }

    // Mode at |gamma| >= 2 equals xi().
    CHECK_NEAR(PearsonTypeIII(10.0, 2.0, 2.5).mode(), PearsonTypeIII(10.0, 2.0, 2.5).xi(), 0.0);
    CHECK_NEAR(PearsonTypeIII(10.0, 2.0, -2.5).mode(), PearsonTypeIII(10.0, 2.0, -2.5).xi(), 0.0);
    CHECK_NEAR(PearsonTypeIII(1.0, 1.0, 1.0).mode(), 0.5, 1e-15);

    // Bootstrap.
    {
        PearsonTypeIII p3(10.0, 2.0, 0.5);
        auto b = p3.bootstrap(ParameterEstimationMethod::MethodOfLinearMoments, 200, 12345);
        CHECK_TRUE(b && b->parameters_valid());
    }
}

// =========================================================================
// 3. LogPearsonTypeIII
// =========================================================================
void test_log_pearson_type_iii() {
    // Small-scale cancellation-free skewness & kurtosis.
    struct SmallRow {
        double sigma, skew, expected_skew, expected_kurt;
    };
    const SmallRow rows[] = {
        {0.00178, 2.0, 2.0248465835835114, 9.200633577802794},
        {0.00178, -2.0, -1.9756574439817294, 8.807028992529881},
        {0.0237, 1.5, 1.785720434623108, 8.318876023644016},
        {0.01, 0.5, 0.5744908860077079, 3.5347293989594415},
        {0.03, -0.3, -0.0928908070637434, 2.9640568957578286},
        {0.05, 0.1, 0.45409947825904245, 3.3829676148063212},
        {0.004, 0.0, 0.027632388480010317, 3.0013574514431385},
    };
    for (const auto& r : rows) {
        LogPearsonTypeIII d(3.0, r.sigma, r.skew);
        CHECK_NEAR(d.skewness(), r.expected_skew, 1e-14 * std::fabs(r.expected_skew));
        CHECK_NEAR(d.kurtosis(), r.expected_kurt, 1e-14 * r.expected_kurt);
    }

    // L-moments delegate directly to PearsonTypeIII (exact ratio_half).
    {
        PearsonTypeIII p3;
        LogPearsonTypeIII lp3;
        for (double skew : {-2.5, -0.4, 0.0, 1e-9, 0.15, 1.7}) {
            auto a = p3.linear_moments_from_parameters({3.0, 0.25, skew});
            auto b = lp3.linear_moments_from_parameters({3.0, 0.25, skew});
            for (std::size_t i = 0; i < 4; ++i) CHECK_EQ(a[i], b[i]);
        }
        for (double t3 : {-0.6, -0.1, 0.0, 0.0249, 0.5}) {
            auto a = p3.parameters_from_linear_moments({3.0, 0.17, t3, 0.15});
            auto b = lp3.parameters_from_linear_moments({3.0, 0.17, t3, 0.15});
            for (std::size_t i = 0; i < 3; ++i) CHECK_EQ(a[i], b[i]);
        }
    }

    // Cached log_base_ / boundary_ consistency across base & parameter changes and clone.
    {
        LogPearsonTypeIII d(1.2, 0.3, 0.5);
        d.set_base(std::exp(1.0));
        auto c = d.clone();
        auto* cl = dynamic_cast<LogPearsonTypeIII*>(c.get());
        CHECK_TRUE(cl != nullptr);
        CHECK_EQ(d.minimum(), cl->minimum());
        CHECK_EQ(d.maximum(), cl->maximum());
        CHECK_NEAR(d.log_pdf(5.0), cl->log_pdf(5.0), 0.0);
        CHECK_NEAR(d.log_cdf(5.0), cl->log_cdf(5.0), 0.0);
        CHECK_NEAR(d.log_ccdf(5.0), cl->log_ccdf(5.0), 0.0);

        d.set_parameters(1.2, 0.3, -0.8);
        CHECK_NEAR(d.maximum(), std::exp(d.xi() * std::log(d.base())), 0.0);
        CHECK_EQ(d.minimum(), 0.0);

        // IStandardError & bootstrap.
        LogPearsonTypeIII lp3(3.0, 0.3, 0.5);
        auto cov = lp3.parameter_covariance(50, ParameterEstimationMethod::MethodOfMoments);
        CHECK_EQ(cov.size(), static_cast<std::size_t>(3));
        CHECK_TRUE(lp3.quantile_variance(0.99, 50, ParameterEstimationMethod::MethodOfMoments) > 0.0);
        auto boot = lp3.bootstrap(ParameterEstimationMethod::MethodOfLinearMoments, 200, 12345);
        CHECK_TRUE(boot && boot->parameters_valid());
    }
}

// =========================================================================
// 4. StudentT
// =========================================================================
void test_student_t() {
    // Non-finite arguments & NaN rejection.
    {
        for (double nu : {1.0, 5.0, 1e9}) {
            StudentT t(0.5, 2.0, nu);
            CHECK_EQ(t.cdf(std::numeric_limits<double>::infinity()), 1.0);
            CHECK_EQ(t.cdf(-std::numeric_limits<double>::infinity()), 0.0);
            CHECK_EQ(t.ccdf(std::numeric_limits<double>::infinity()), 0.0);
            CHECK_EQ(t.ccdf(-std::numeric_limits<double>::infinity()), 1.0);
            CHECK_TRUE(std::isnan(t.cdf(std::numeric_limits<double>::quiet_NaN())));
            CHECK_TRUE(std::isnan(t.log_cdf(std::numeric_limits<double>::quiet_NaN())));
            CHECK_THROWS(t.inverse_cdf(std::numeric_limits<double>::quiet_NaN()));
        }
    }

    // Large nu CCDF & LogCCDF (asymptotic beta path; no Normal snap in CDF!).
    struct TailRow {
        double nu, z, ccdf;
    };
    const TailRow large_nu[] = {
        {1e8, 35.0, 1.1291456838795503e-268},
        {1e9, 5.0, 2.8665162019758142e-7},
        {1e4, 0.5, 0.30854303966161671},
        {1e7, 1e-6, 0.49999960105772957},
        {1e12, 30.0, 4.9067149229646632e-198},
        {1e30, 10.0, 7.6198530241605261e-24},
        {5e3, 40.0, 4.2074252359681858e-304},
        {1e6, 8.0, 6.2275317166012598e-16},
    };
    for (const auto& r : large_nu) {
        StudentT t(r.nu);
        CHECK_NEAR(t.ccdf(r.z), r.ccdf, r.ccdf * 1e-12);
        CHECK_NEAR(t.cdf(-r.z), r.ccdf, r.ccdf * 1e-12);
        CHECK_NEAR(t.log_ccdf(r.z), std::log(r.ccdf), 1e-12 * std::fabs(std::log(r.ccdf)));
    }

    // Extreme log tails & log PDF.
    {
        StudentT t(5.0);
        CHECK_NEAR(t.log_cdf(-1e10), -112.87899841388881, 1e-14 * 112.87899841388881);
        CHECK_NEAR(t.log_cdf(-1e200), -2300.3348367582322, 1e-14 * 2300.3348367582322);
        CHECK_NEAR(t.log_ccdf(1e200), -2300.3348367582322, 1e-14 * 2300.3348367582322);
        CHECK_NEAR(t.log_pdf(-1e200), -2759.2424174446072, 1e-14 * 2759.2424174446072);
        CHECK_NEAR(StudentT(1.0).log_cdf(-1e300), -691.92025778406311, 1e-14 * 691.92025778406311);
    }

    // Huge nu (1e305) stays finite and matches Normal.
    {
        StudentT t(1e305);
        CHECK_NEAR(t.cdf(1.0), 0.8413447460685429, 1e-14);
        CHECK_NEAR(t.ccdf(5.0), 2.8665157187919333e-7, 1e-14 * 2.8665157187919333e-7);
        CHECK_NEAR(t.log_cdf(-40.0), -804.6084420137539, 1e-14 * 804.6084420137539);
    }

    // InverseCDF: small nu far tails (Cauchy & subnormal), nu >= 30 tail Brent, large nu exactness.
    {
        CHECK_NEAR(StudentT(1e9).inverse_cdf(0.975), 1.959963986912325, 1e-14);

        struct QuantRow {
            double nu, p, q;
        };
        const QuantRow qrows[] = {
            {1.0, 1e-300, -3.1830988618379066e+299},
            {2.0, 5e-324, -3.1812124520951962e+161},
            {5.0, 5e-324, -7.1894859915199676e+64},
            {29.0, 5e-324, -692762909739.36694},
            {30.0, 1e-20, -22.658878371940183},
            {300.0, 1e-20, -9.9750513703355011},
            {31.0, 5e-324, -137363880149.62192},
            {1e305, 1e-300, -37.047096299361199},
            {300.0, 0.9999999999, 6.5878115624166830},
            {1e6, 0.499999, -2.5066289012237064e-6},
        };
        for (const auto& r : qrows) {
            CHECK_NEAR(StudentT(r.nu).inverse_cdf(r.p), r.q, 1e-13 * std::fabs(r.q));
        }
        CHECK_EQ(StudentT(1.0).inverse_cdf(5e-324), -std::numeric_limits<double>::infinity());

        // Large nu far-tail round-trip.
        StudentT t7(1e7);
        double x = t7.inverse_cdf(1e-300);
        CHECK_NEAR(t7.cdf(x), 1e-300, 1e-300 * 1e-11);
    }

    // MLE matching scipy.stats.t.fit + validation + bootstrap.
    {
        std::vector<double> sample1 = {
            2.1, -0.4, 1.3, 0.8, 5.9, 1.1, 0.2, 1.7, -2.6, 0.9,
            1.4, 0.6, 3.2, 1.0, -0.1, 1.2, 0.7, 8.4, 1.5, 0.3
        };
        StudentT t1;
        t1.estimate(sample1, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(t1.parameters_valid());
        CHECK_TRUE(t1.log_likelihood(sample1) >= -37.65269862393729 - 1e-6);
        CHECK_NEAR(t1.mu(), 0.9910739847712444, 1e-3);
        CHECK_NEAR(t1.sigma(), 0.6137139112335337, 1e-3);
        CHECK_NEAR(t1.degrees_of_freedom(), 1.1626138184828332, 1e-3);

        CHECK_THROWS(t1.estimate(sample1, ParameterEstimationMethod::MethodOfMoments));
        CHECK_THROWS(t1.estimate({1.0, 2.0, 3.0}, ParameterEstimationMethod::MaximumLikelihood));
        {
            std::vector<double> init, lo, hi;
            CHECK_THROWS(t1.get_parameter_constraints({2.0, 2.0, 2.0, 2.0}, init, lo, hi));
        }

        StudentT base_t(1.0, 2.0, 6.0);
        auto boot = base_t.bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        auto* bt = dynamic_cast<StudentT*>(boot.get());
        CHECK_TRUE(bt != nullptr && bt->parameters_valid());
        CHECK_NEAR(bt->mu(), 1.0, 0.5);
    }
}

// =========================================================================
// 5. TruncatedNormal
// =========================================================================
void test_truncated_normal() {
    // One-tail intervals: moderate, upper [8, 9], far upper [40, 41], far lower [-41, -40].
    {
        TruncatedNormal tn(0.0, 1.0, 8.0, 9.0);
        CHECK_NEAR(tn.pdf(8.1), 3.631624468775537, 1e-12 * 3.631624468775537);
        CHECK_NEAR(tn.cdf(8.1), 0.5583754014201233, 1e-12);
        CHECK_NEAR(tn.inverse_cdf(0.5), 8.084888899018166, 1e-12 * 8.08);
        CHECK_NEAR(tn.mean(), 8.121188992979796, 1e-13 * 8.12);
        CHECK_NEAR(tn.standard_deviation(), 0.11894764723502567, 1e-9 * 0.119);
        CHECK_NEAR(tn.skewness(), 1.8532542803795513, 1e-7 * 1.85);
        CHECK_NEAR(tn.kurtosis(), 7.678063491684261, 1e-6 * 7.68);
        CHECK_EQ(tn.mode(), 8.0);
    }
    {
        TruncatedNormal tn(0.0, 1.0, 40.0, 41.0);
        CHECK_NEAR(tn.pdf(40.01), 26.82819751682549, 1e-11 * 26.8);
        CHECK_NEAR(tn.cdf(40.01), 0.32988079019628447, 1e-11);
        CHECK_NEAR(tn.inverse_cdf(0.5), 40.01731412676465, 1e-13 * 40.0);
        CHECK_NEAR(tn.mean(), 40.02496884720726, 1e-13 * 40.0);
        CHECK_NEAR(tn.standard_deviation(), 0.02495332399884605, 1e-5 * 0.025);
    }
    {
        TruncatedNormal tn(0.0, 1.0, -41.0, -40.0);
        CHECK_NEAR(tn.pdf(-40.01), 26.82819751682549, 1e-11 * 26.8);
        CHECK_NEAR(tn.cdf(-40.01), 0.6701192098037155, 1e-11);
        CHECK_NEAR(tn.inverse_cdf(0.5), -40.01731412676465, 1e-13 * 40.0);
        CHECK_NEAR(tn.mean(), -40.02496884720726, 1e-13 * 40.0);
        CHECK_EQ(tn.mode(), -40.0);
    }
    {
        TruncatedNormal tn(-4.0, 0.7, -3.0, 6.0);
        CHECK_NEAR(tn.pdf(-2.9), 2.1655500739175264, 1e-13 * 2.17);
        CHECK_NEAR(tn.cdf(-2.9), 0.2419181997371335, 1e-13);
        CHECK_NEAR(tn.mean(), -2.68529772742997, 1e-13 * 2.69);
        CHECK_NEAR(tn.skewness(), 1.4219454592837737, 1e-11 * 1.42);
        CHECK_NEAR(tn.kurtosis(), 5.460721171387187, 1e-11 * 5.46);
    }

    // Point mass min == max.
    {
        TruncatedNormal tn(7.0, 1.5, 2.5, 2.5);
        CHECK_TRUE(tn.parameters_valid());
        CHECK_EQ(tn.cdf(2.0), 0.0);
        CHECK_EQ(tn.cdf(2.5), 1.0);
        CHECK_EQ(tn.cdf(3.0), 1.0);
        CHECK_EQ(tn.pdf(2.5), 1.0);
        CHECK_EQ(tn.pdf(2.0), 0.0);
        CHECK_EQ(tn.inverse_cdf(0.3), 2.5);
        CHECK_EQ(tn.mean(), 2.5);
        CHECK_EQ(tn.standard_deviation(), 0.0);
        CHECK_TRUE(std::isnan(tn.skewness()));
        CHECK_TRUE(std::isnan(tn.kurtosis()));
    }

    // Method of Moments: interior match, infeasible SD fallback, constant point mass, <4 throws.
    {
        std::vector<double> sample1 = {5.0, 5.1, 4.9, 5.2, 4.8, 5.05, 4.95, 6.5, 3.6, 5.0};
        TruncatedNormal tn;
        tn.estimate(sample1, ParameterEstimationMethod::MethodOfMoments);
        CHECK_TRUE(tn.parameters_valid());
        CHECK_EQ(tn.minimum(), 3.6);
        CHECK_EQ(tn.maximum(), 6.5);
        CHECK_NEAR(tn.mu(), 4.986691586233058, 1e-8 * 4.99);
        CHECK_NEAR(tn.sigma(), 0.8713918092253526, 1e-8 * 0.87);

        // Infeasible SD fallback.
        std::vector<double> infeasible = {0.2, 0.5, 0.1, 1.4, 0.3, 0.9, 0.05, 0.7, 2.2, 0.4};
        tn.estimate(infeasible, ParameterEstimationMethod::MethodOfMoments);
        CHECK_TRUE(tn.parameters_valid());
        CHECK_NEAR(tn.sigma(), 5.0 * (2.2 - 0.05), 1e-12 * tn.sigma());
        CHECK_NEAR(tn.mu(), -128.99079286692825, 1e-5 * 129.0);
        CHECK_NEAR(tn.mean(), 0.72893145379445987, 5e-6);
        CHECK_NEAR(tn.standard_deviation(), 0.54209246706701137, 5e-6);

        // Constant sample -> point mass.
        tn.estimate({3.25, 3.25, 3.25, 3.25, 3.25}, ParameterEstimationMethod::MethodOfMoments);
        CHECK_TRUE(tn.parameters_valid());
        CHECK_EQ(tn.minimum(), 3.25);
        CHECK_EQ(tn.maximum(), 3.25);
        CHECK_EQ(tn.mean(), 3.25);

        CHECK_THROWS(tn.estimate({1.0, 2.0, 3.0}, ParameterEstimationMethod::MethodOfMoments));

        // Bootstrap.
        TruncatedNormal parent(0.5, 0.2, 0.0, 1.0);
        auto boot = parent.bootstrap(ParameterEstimationMethod::MethodOfMoments, 200, 12345);
        CHECK_TRUE(boot && boot->parameters_valid());
    }
}

// =========================================================================
// 6-9. Pert, PertPercentile, PertPercentileZ, Triangular
// =========================================================================
void test_pert_family_and_triangular() {
    // Pert: exact median, zero-minimum constraints, MLE translation invariance, constant percentiles, bootstrap.
    {
        Pert p1(0.0, 0.1, 1.0);
        CHECK_NEAR(p1.median(), 0.20266485036146611, 1e-12 * 0.20266485036146611);
        CHECK_EQ(p1.median(), p1.inverse_cdf(0.5));
        Pert p2(0.0, 0.0, 1.0);
        CHECK_NEAR(p2.median(), 0.12944943670387585, 1e-12 * 0.12944943670387585);
        Pert p3(10.0, 12.0, 30.0);
        CHECK_NEAR(p3.median(), 10.0 + 20.0 * 0.20266485036146611, 1e-12 * 14.05);

        std::vector<double> sample = {0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0};
        std::vector<double> init, lo, hi;
        Pert().get_parameter_constraints(sample, init, lo, hi);
        CHECK_EQ(lo[0], -100.0);
        CHECK_EQ(lo[1], 0.0);
        CHECK_EQ(lo[2], 9.0);
        CHECK_EQ(hi[0], 0.0);
        CHECK_EQ(hi[1], 9.0);
        CHECK_EQ(hi[2], 100.0);

        Pert fit;
        fit.estimate(sample, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(fit.parameters_valid());
        CHECK_TRUE(fit.minimum() <= 0.0 && fit.maximum() >= 9.0);
        double ll = fit.log_likelihood(sample);

        std::vector<double> shifted(sample.size());
        for (std::size_t i = 0; i < sample.size(); ++i) shifted[i] = sample[i] + 1.0;
        Pert sfit;
        sfit.estimate(shifted, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(sfit.log_likelihood(shifted), ll, 1e-6);

        Pert cfit;
        cfit.estimate_method_of_percentiles({3.0, 3.0, 3.0, 3.0});
        CHECK_TRUE(cfit.parameters_valid());
        CHECK_EQ(cfit.minimum(), 3.0);
        CHECK_EQ(cfit.most_likely(), 3.0);
        CHECK_EQ(cfit.maximum(), 3.0);
        CHECK_EQ(cfit.inverse_cdf(0.5), 3.0);

        auto boot = Pert(0.0, 0.5, 1.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        CHECK_TRUE(boot && boot->parameters_valid());
    }

    // PertPercentile: lazy solve, censoring bounds & AGK censored_moments, non-censoring bit-identity, equal to_pert.
    {
        PertPercentile unsolved(1.0, 5.0, 10.0);
        PertPercentile solved(1.0, 5.0, 10.0);
        solved.inverse_cdf(0.5);
        CHECK_NEAR(unsolved.mean(), 5.183754401166906, 1e-12);
        CHECK_EQ(unsolved.mean(), solved.mean());
        CHECK_EQ(PertPercentile(1.0, 5.0, 10.0).standard_deviation(), solved.standard_deviation());
        CHECK_EQ(PertPercentile(1.0, 5.0, 10.0).minimum(), solved.minimum());
        CHECK_EQ(PertPercentile(1.0, 5.0, 10.0).to_pert().minimum(), solved.to_pert().minimum());

        Pert eq = PertPercentile(3.0, 3.0, 3.0).to_pert();
        CHECK_TRUE(eq.parameters_valid());
        CHECK_EQ(eq.minimum(), 3.0);
        CHECK_EQ(eq.most_likely(), 3.0);
        CHECK_EQ(eq.maximum(), 3.0);

        PertPercentile cens(1.0, 5.0, 10.0);
        cens.set_min_allowable_value(3.0);
        CHECK_EQ(cens.cdf(2.999999), 0.0);
        CHECK_NEAR(cens.cdf(3.0), 0.24192706859137055, 1e-13);
        CHECK_EQ(cens.pdf(2.9), 0.0);
        CHECK_EQ(cens.inverse_cdf(0.01), 3.0);
        CHECK_EQ(cens.minimum(), 3.0);
        CHECK_NEAR(cens.mean(), 5.4829387426215514, 1e-11);
        CHECK_NEAR(cens.standard_deviation(), 2.3660486241767284, 1e-11);
        CHECK_NEAR(cens.skewness(), 0.74304678881611099, 1e-10);
        CHECK_NEAR(cens.kurtosis(), 2.6427506319325361, 1e-10);

        PertPercentile unit(0.05, 0.5, 0.95);
        unit.set_min_allowable_value(0.0);
        unit.set_max_allowable_value(1.0);
        CHECK_NEAR(unit.cdf(0.0), 0.028977858026146096, 1e-13);
        CHECK_EQ(unit.cdf(1.0), 1.0);
        CHECK_NEAR(unit.mean(), 0.50000000634771135, 1e-11);
        CHECK_NEAR(unit.standard_deviation(), 0.26675828116536562, 1e-11);
        CHECK_NEAR(unit.kurtosis(), 2.137979762618169, 1e-10);

        PertPercentile non_cens(1.0, 5.0, 10.0);
        non_cens.set_min_allowable_value(-100.0);
        non_cens.set_max_allowable_value(100.0);
        CHECK_EQ(non_cens.mean(), solved.mean());
        CHECK_EQ(non_cens.standard_deviation(), solved.standard_deviation());
    }

    // PertPercentileZ: X-space Jacobian PDF, AGK moments, mode_of_x, strict (0,1) validation, lazy solve.
    {
        PertPercentileZ dist(0.05, 0.2, 0.6);
        CHECK_NEAR(dist.pdf(0.3), 1.4974442027737657, 1e-11 * 1.4974442027737657);
        double h = 1e-6;
        CHECK_NEAR((dist.cdf(0.3 + h) - dist.cdf(0.3 - h)) / (2.0 * h), dist.pdf(0.3), 1e-6);

        CHECK_NEAR(dist.mean(), 0.2471240592128751, 1e-9 * 0.247);
        CHECK_NEAR(dist.standard_deviation(), 0.17330030019022896, 1e-9 * 0.173);
        CHECK_NEAR(dist.skewness(), 0.96965417127997913, 1e-8);
        CHECK_NEAR(dist.kurtosis(), 3.2413257093916389, 1e-8);
        CHECK_NEAR(dist.mode(), 0.06954738548994736, 1e-9);

        PertPercentileZ narrow(0.01, 0.02, 0.03);
        CHECK_NEAR(narrow.mean(), 0.02000663990831981, 1e-9 * 0.02);
        CHECK_NEAR(narrow.standard_deviation(), 0.0061338232454936886, 1e-8 * 0.0061);
        CHECK_NEAR(narrow.skewness(), -0.016669330257079791, 1e-8);
        CHECK_NEAR(narrow.kurtosis(), 2.1669057631789149, 1e-8);
        CHECK_NEAR(narrow.mode(), 0.019734574512671628, 1e-10);

        // Bimodal AtRisk mode check.
        PertPercentileZ atrisk(Normal::standard_cdf(-1.644), Normal::standard_cdf(0.0), Normal::standard_cdf(1.644));
        CHECK_NEAR(atrisk.mode(), 0.041699254738463711, 1e-2);

        // Support gates & strict (0, 1) validation.
        CHECK_EQ(dist.pdf(0.0), 0.0);
        CHECK_EQ(dist.pdf(1.0), 0.0);
        CHECK_EQ(dist.pdf(-0.5), 0.0);
        CHECK_EQ(dist.cdf(0.0), 0.0);
        CHECK_EQ(dist.cdf(1.0), 1.0);
        CHECK_TRUE(!PertPercentileZ(0.0, 0.5, 0.9).parameters_valid());
        CHECK_TRUE(!PertPercentileZ(0.1, 0.5, 1.0).parameters_valid());
        CHECK_TRUE(PertPercentileZ(1e-10, 0.5, 1.0 - 1e-10).parameters_valid());
        CHECK_THROWS(PertPercentileZ(0.0, 0.5, 0.9).inverse_cdf(0.5));

        Pert zp = PertPercentileZ(0.1, 0.1, 0.1).to_pert();
        double z01 = Normal::standard_z(0.1);
        CHECK_EQ(zp.minimum(), z01);
        CHECK_EQ(zp.most_likely(), z01);
        CHECK_EQ(zp.maximum(), z01);
    }

    // Triangular: zero-minimum constraints + MLE oracle + bootstrap.
    {
        std::vector<double> sample = {0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0};
        std::vector<double> init, lo, hi;
        Triangular().get_parameter_constraints(sample, init, lo, hi);
        CHECK_EQ(lo[0], -100.0);
        CHECK_EQ(lo[1], 0.0);
        CHECK_EQ(lo[2], 9.0);
        CHECK_EQ(hi[0], 0.0);
        CHECK_EQ(hi[1], 9.0);
        CHECK_EQ(hi[2], 100.0);

        Triangular fit;
        fit.estimate(sample, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(fit.parameters_valid());
        CHECK_NEAR(fit.log_likelihood(sample), -22.762864272955646, 1e-6);
        CHECK_NEAR(fit.minimum(), 0.0, 1e-6);
        CHECK_NEAR(fit.maximum(), 11.2239153, 1e-2);

        auto boot = Triangular(0.0, 0.5, 1.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        CHECK_TRUE(boot && boot->parameters_valid());
    }
}

// =========================================================================
// 10-12. Uniform, UniformDiscrete, VonMises
// =========================================================================
void test_uniform_and_von_mises() {
    // Uniform: NaN, point mass, inverse_cdf validation order, MoM/MLE/bootstrap.
    {
        CHECK_TRUE(std::isnan(Uniform(0.0, 1.0).pdf(std::numeric_limits<double>::quiet_NaN())));
        CHECK_TRUE(std::isnan(Uniform(0.0, 1.0).cdf(std::numeric_limits<double>::quiet_NaN())));

        Uniform pm(2.0, 2.0);
        CHECK_TRUE(pm.parameters_valid());
        CHECK_EQ(pm.cdf(1.0), 0.0);
        CHECK_EQ(pm.cdf(2.0), 1.0);
        CHECK_EQ(pm.cdf(3.0), 1.0);
        CHECK_EQ(pm.pdf(2.0), 0.0);
        CHECK_EQ(pm.inverse_cdf(0.4), 2.0);
        CHECK_EQ(pm.mean(), 2.0);

        Uniform inv(2.0, 1.0);
        CHECK_THROWS(inv.inverse_cdf(0.0));
        CHECK_THROWS(inv.inverse_cdf(1.0));

        std::vector<double> data = {2.3, 5.1, 3.3, 4.8, 2.9, 4.1};
        Uniform u;
        u.estimate(data, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_EQ(u.min(), 2.3);
        CHECK_EQ(u.max(), 5.1);
        u.estimate(data, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(u.min(), 1.8408116907963217, 1e-14);
        CHECK_NEAR(u.max(), 5.659188309203678, 1e-14);

        auto m = u.moments_from_parameters({0.0, 12.0});
        CHECK_NEAR(m[0], 6.0, 1e-15);
        CHECK_NEAR(m[3], 1.8, 1e-15);
        auto p = u.parameters_from_moments(m);
        CHECK_NEAR(p[0], 0.0, 1e-14);
        CHECK_NEAR(p[1], 12.0, 1e-14);

        CHECK_THROWS(u.estimate({1.0, 1.0}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(u.estimate(data, ParameterEstimationMethod::MethodOfLinearMoments));

        auto b = Uniform(1.0, 4.0).bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        auto* bu = dynamic_cast<Uniform*>(b.get());
        CHECK_TRUE(bu != nullptr && bu->parameters_valid() && bu->min() >= 1.0 && bu->max() <= 4.0);
    }

    // UniformDiscrete: integer validation, point-mass kurtosis=NaN, non-int PDF=0, floored CDF, exact ICDF, MLE/bootstrap.
    {
        CHECK_TRUE(!UniformDiscrete(0.5, 2.0).parameters_valid());
        CHECK_THROWS(UniformDiscrete(0.5, 2.0).pdf(1.0));

        UniformDiscrete pm(3.0, 3.0);
        CHECK_TRUE(pm.parameters_valid());
        CHECK_EQ(pm.pdf(3.0), 1.0);
        CHECK_EQ(pm.pdf(2.0), 0.0);
        CHECK_EQ(pm.cdf(2.0), 0.0);
        CHECK_EQ(pm.cdf(3.0), 1.0);
        CHECK_EQ(pm.inverse_cdf(0.4), 3.0);
        CHECK_TRUE(std::isnan(pm.kurtosis()));

        UniformDiscrete die(1.0, 6.0);
        CHECK_EQ(die.pdf(3.5), 0.0);
        CHECK_NEAR(die.pdf(3.0), 1.0 / 6.0, 1e-15);
        CHECK_EQ(die.cdf(3.5), 0.5);
        CHECK_EQ(die.inverse_cdf(0.5), 3.0);
        CHECK_EQ(die.inverse_cdf(1.0 / 6.0), 1.0);
        CHECK_EQ(die.inverse_cdf(std::nextafter(1.0 / 6.0, 0.0)), 1.0);
        CHECK_EQ(die.inverse_cdf(std::nextafter(1.0 / 6.0, 1.0)), 2.0);
        CHECK_EQ(UniformDiscrete(0.0, 1.0).inverse_cdf(0.5), 0.0);

        UniformDiscrete inv(2.0, 1.0);
        CHECK_THROWS(inv.inverse_cdf(0.0));
        CHECK_THROWS(inv.inverse_cdf(1.0));

        UniformDiscrete ud;
        ud.estimate({4.0, 2.0, 9.0, 7.0, 3.0, 3.0}, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_EQ(ud.min(), 2.0);
        CHECK_EQ(ud.max(), 9.0);
        ud.estimate({5.0, 5.0, 5.0}, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_EQ(ud.min(), 5.0);
        CHECK_EQ(ud.max(), 5.0);
        CHECK_THROWS(ud.estimate({1.0, 2.5}, ParameterEstimationMethod::MaximumLikelihood));
        CHECK_THROWS(ud.estimate({1.0, 2.0}, ParameterEstimationMethod::MethodOfMoments));

        auto b = die.bootstrap(ParameterEstimationMethod::MaximumLikelihood, 200, 12345);
        auto* bd = dynamic_cast<UniformDiscrete*>(b.get());
        CHECK_TRUE(bd != nullptr && bd->parameters_valid() && bd->min() == 1.0 && bd->max() == 6.0);
    }

    // VonMises: i0e/i1e large kappa, half-angle PDF, split-breakpoint AGK CDF, MLE oracles & guards.
    {
        struct VmRow {
            double kappa, pdf_m01, cdf_m01, ppf_01, sd;
        };
        const VmRow grid[] = {
            {0.01, 0.16074242744907072, 0.48392522197192228, -2.5073605251989272, 0.9974968984908967},
            {1.0, 0.3400076166746798, 0.46588578919208413, -1.6515617183319102, 0.7440497524382798},
            {10.0, 1.1843481078434028, 0.37754136491149819, -0.41371903020106368, 0.22671606481490028},
            {100.0, 2.4176760562675517, 0.15906045738451988, -0.1284047905917765, 0.07079990815552865},
            {500.0, 0.733592123039229, 0.012722585013892834, -0.057334931460261367, 0.03163069716490751},
            {800.0, 0.20732725444587974, 0.0023507385260872993, -0.045320655086987514, 0.02500391083648131},
            {5000.0, 4.0000640763224805e-10, 7.8622442488496296e-13, -0.018124577294593212, 0.010000250046898407},
        };
        for (const auto& r : grid) {
            VonMises vm(0.0, r.kappa);
            CHECK_NEAR(vm.pdf(-0.1), r.pdf_m01, 1e-14 * std::max(1.0, r.kappa) * r.pdf_m01);
            CHECK_NEAR(vm.cdf(-0.1), r.cdf_m01, 1e-12);
            CHECK_NEAR(vm.inverse_cdf(0.1), r.ppf_01, 5e-9);
            CHECK_NEAR(vm.standard_deviation(), r.sd, 1e-11 * r.sd);
        }

        // Large kappa = 1e5 finite & accurate, plus half-angle accuracy at kappa = 5000.
        VonMises vm_huge(-0.5, 1e5);
        CHECK_NEAR(vm_huge.pdf(-0.5), 126.15646840453545, 1e-13 * 126.15646840453545);
        CHECK_NEAR(vm_huge.cdf(-0.499), 0.6240850279713659, 1e-11);
        CHECK_NEAR(vm_huge.cdf(-0.501), 0.3759149720286341, 1e-11);
        CHECK_NEAR(VonMises(0.0, 5000.0).pdf(0.01), 21.969060954882484, 21.97 * 1e-14);

        // Nonzero mean CDF & tail accuracy.
        VonMises vm1(1.0, 800.0);
        CHECK_NEAR(vm1.cdf(0.9), 0.0023507385260873051, 1e-13);
        CHECK_NEAR(vm1.cdf(1.05), 0.92129630807929995, 1e-13);
        CHECK_NEAR(VonMises(0.0, 100.0).cdf(-1.0), 5.1016782326113297e-22, 1e-12 * 5.1e-22);

        // MLE oracles & large kappa & invalid sample guards.
        std::vector<double> s1 = {
            0.82, 1.35, 0.47, 1.91, 1.12, 0.66, 1.58, 0.95, 2.24, 0.31,
            1.07, 1.44, 0.73, 1.76, 0.18, 1.29, 0.88, 2.05, 1.18, 0.54
        };
        auto p1 = VonMises().mle(s1);
        CHECK_NEAR(p1[0], 1.1178412346619419, 1e-15);
        CHECK_NEAR(p1[1], 3.6654827931049603, 1e-14 * 3.6654827931049603);

        auto p0 = VonMises().mle({0.0, kPi / 2.0, kPi, -kPi / 2.0});
        CHECK_NEAR(p0[1], 0.0, 1e-15);

        auto large_sample = VonMises(0.3, 2000.0).generate_random_values(50, 7);
        VonMises fitted;
        fitted.estimate(large_sample, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(fitted.parameters_valid());
        double s_sin = 0.0, s_cos = 0.0;
        for (double x : large_sample) {
            s_sin += std::sin(x);
            s_cos += std::cos(x);
        }
        double r_bar = std::sqrt(s_sin * s_sin + s_cos * s_cos) / static_cast<double>(large_sample.size());
        CHECK_NEAR(math::special::bessel::i1e(fitted.kappa()) /
                       math::special::bessel::i0e(fitted.kappa()),
                   r_bar, 1e-15);

        CHECK_THROWS(VonMises().mle({}));
        CHECK_THROWS(VonMises().mle({0.7}));
        CHECK_THROWS(VonMises().mle({0.1, std::numeric_limits<double>::quiet_NaN(), 0.3}));
        CHECK_THROWS(VonMises().mle({0.5, 0.5, 0.5, 0.5}));
    }
}

// =========================================================================
// 13-17. EmpiricalDistribution, KernelDensity, Mixture, CompetingRisks, TruncatedDistribution
// =========================================================================
void test_composite_distributions() {
    // 13. EmpiricalDistribution: mode (bins, atoms, ties, transforms, long table), clone, NaN, inverse_ccdf.
    {
        CHECK_NEAR(EmpiricalDistribution({0.0, 1.0, 2.0, 4.0}, {0.0, 0.2, 0.7, 1.0}).mode(), 1.5, 1e-15);
        CHECK_NEAR(EmpiricalDistribution({0.0, 1.0, 2.0, 3.0}, {0.0, 0.4, 0.8, 0.9}).mode(), 0.5, 1e-15);
        CHECK_EQ(EmpiricalDistribution({0.0, 1.0, 1.0, 2.0}, {0.0, 0.2, 0.7, 1.0}).mode(), 1.0);
        CHECK_EQ(EmpiricalDistribution(
                     {1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0},
                     {1.0 / 8.0, 2.0 / 8.0, 3.0 / 8.0, 4.0 / 8.0, 5.0 / 8.0, 6.0 / 8.0, 7.0 / 8.0})
                     .mode(),
                 2.0);

        // Long table mode (n = 259).
        const int n = 259;
        std::vector<double> x(n), p(n);
        for (int i = 0; i < n; ++i) {
            x[i] = static_cast<double>(i);
            p[i] = static_cast<double>(i) / 512.0;
        }
        CHECK_EQ(EmpiricalDistribution(x, p).mode(), 0.5);
        std::vector<double> x_heavy = x;
        for (int i = 121; i < n; ++i) x_heavy[i] -= 0.5;
        CHECK_EQ(EmpiricalDistribution(x_heavy, p).mode(), 120.25);

        // Clone preserves strictness/orders/smart search + NaN throws.
        EmpiricalDistribution surv({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                                   {0.5, 0.1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-13, 1e-18},
                                   true, data::SortOrder::Ascending,
                                   true, data::SortOrder::Descending,
                                   false);
        auto cloned_base = surv.clone();
        auto* cloned = dynamic_cast<EmpiricalDistribution*>(cloned_base.get());
        CHECK_TRUE(cloned != nullptr);
        CHECK_EQ(cloned->strict_x_values(), true);
        CHECK_EQ(cloned->strict_probabilities(), true);
        CHECK_EQ(cloned->x_order(), data::SortOrder::Ascending);
        CHECK_EQ(cloned->probability_order(), data::SortOrder::Descending);
        CHECK_EQ(cloned->use_smart_search(), false);
        CHECK_THROWS(surv.inverse_cdf(std::numeric_limits<double>::quiet_NaN()));
        CHECK_THROWS(surv.inverse_ccdf(std::numeric_limits<double>::quiet_NaN()));

        // inverse_ccdf on descending survival table round-trips at q = 1e-15, 1e-17.
        CHECK_NEAR(surv.inverse_ccdf(1e-9), 6.0, 1e-13);
        CHECK_NEAR(surv.inverse_ccdf(1e-13), 7.0, 1e-13);
        CHECK_TRUE(surv.inverse_ccdf(1e-17) < 8.0);
        CHECK_TRUE(surv.inverse_ccdf(1e-13) > surv.inverse_ccdf(1e-12));
        CHECK_EQ(surv.inverse_ccdf(1e-20), 8.0);
        surv.set_extrapolation(ExtrapolationSides::Above);
        double z7 = Normal::standard_z(1e-13), z8 = Normal::standard_z(1e-18);
        double exp_ext = 7.0 + (Normal::standard_z(1e-20) - z7) / (z8 - z7);
        CHECK_NEAR(surv.inverse_ccdf(1e-20), exp_ext, 1e-12);
    }

    // 14. KernelDensity: global mode on bimodal & unimodal samples.
    {
        Normal left(-2.0, 0.6), right(2.0, 1.2);
        std::vector<double> bimodal;
        bimodal.reserve(200);
        for (int i = 0; i < 100; ++i) bimodal.push_back(left.inverse_cdf((i + 0.5) / 100.0));
        for (int i = 0; i < 100; ++i) bimodal.push_back(right.inverse_cdf((i + 0.5) / 100.0));
        KernelDensity kde(bimodal);
        double m = kde.mode();
        CHECK_NEAR(m, -1.9665229445341117, 5e-8);
        CHECK_TRUE(kde.pdf(m) > kde.pdf(1.995840475176536));

        Normal sym(10.0, 2.0);
        std::vector<double> unimodal;
        unimodal.reserve(200);
        for (int i = 0; i < 200; ++i) unimodal.push_back(sym.inverse_cdf((i + 0.5) / 200.0));
        CHECK_NEAR(KernelDensity(unimodal).mode(), 10.0, 1e-6);
    }

    // 15. Mixture: global mode on bimodal, unimodal, and zero-inflated mixtures.
    {
        std::vector<std::unique_ptr<UnivariateDistributionBase>> c1;
        c1.push_back(std::make_unique<Normal>(0.0, 1.0));
        c1.push_back(std::make_unique<Normal>(5.0, 1.0));
        Mixture m1({0.3, 0.7}, std::move(c1));
        CHECK_NEAR(m1.mode(), 4.999992014010468, 1e-6);
        CHECK_NEAR(m1.pdf(m1.mode()), 0.279260042305762, 1e-12);

        std::vector<std::unique_ptr<UnivariateDistributionBase>> c2;
        c2.push_back(std::make_unique<Normal>(0.0, 1.0));
        c2.push_back(std::make_unique<Normal>(10.0, 1.0));
        Mixture m2({0.45, 0.55}, std::move(c2));
        CHECK_NEAR(m2.mode(), 9.999999999983922, 1e-6);
        CHECK_NEAR(m2.pdf(m2.mode()), 0.219418254220788, 1e-12);

        std::vector<std::unique_ptr<UnivariateDistributionBase>> c3;
        c3.push_back(std::make_unique<Normal>(0.0, 1.0));
        c3.push_back(std::make_unique<Normal>(1.5, 1.0));
        Mixture m3({0.6, 0.4}, std::move(c3));
        CHECK_NEAR(m3.mode(), 0.4451514553437149, 1e-6);

        std::vector<std::unique_ptr<UnivariateDistributionBase>> c4;
        c4.push_back(std::make_unique<Normal>(5.0, 1.0));
        c4.push_back(std::make_unique<Normal>(12.0, 2.0));
        Mixture m4({0.3, 0.7}, std::move(c4));
        m4.set_is_zero_inflated(true);
        m4.set_zero_weight(0.2);
        CHECK_NEAR(m4.mode(), 11.99999999947729, 1e-6);
        CHECK_NEAR(m4.pdf(m4.mode()), 0.11170383862479911, 1e-12);
    }

    // 16. CompetingRisks: null-component guard, zero-parameter skipping in set_parameters, bounds, log1mexp.
    {
        {
            std::vector<std::unique_ptr<UnivariateDistributionBase>> bad;
            bad.push_back(std::make_unique<Normal>());
            bad.push_back(nullptr);
            CHECK_THROWS(CompetingRisks(std::move(bad)));
        }
        {
            Normal n0;
            std::vector<UnivariateDistributionBase*> bad_raw = {&n0, nullptr};
            CHECK_THROWS(CompetingRisks(bad_raw));
        }

        // Zero-parameter component (EmpiricalDistribution) skipped cleanly in set_parameters(vector<double>).
        std::vector<std::unique_ptr<UnivariateDistributionBase>> mixed;
        mixed.push_back(std::make_unique<EmpiricalDistribution>(
            std::vector<double>{1.0, 2.0, 3.0}, std::vector<double>{0.1, 0.5, 0.9}));
        mixed.push_back(std::make_unique<Normal>(5.0, 2.0));
        CompetingRisks cr_mixed(std::move(mixed));
        CHECK_EQ(cr_mixed.component_count(), 2);
        CHECK_EQ(cr_mixed.get_parameters().size(), static_cast<std::size_t>(2));
        cr_mixed.set_parameters(std::vector<double>{10.0, 3.0});
        CHECK_EQ(cr_mixed.get_parameters()[0], 10.0);
        CHECK_EQ(cr_mixed.get_parameters()[1], 3.0);

        // Support bounds & log_cdf / log_ccdf consistency.
        std::vector<std::unique_ptr<UnivariateDistributionBase>> c_min;
        c_min.push_back(std::make_unique<Weibull>(5.0, 1.4));
        c_min.push_back(std::make_unique<Normal>(9.0, 3.0));
        CompetingRisks cr_min(std::move(c_min));
        cr_min.minimum_of_random_variables = true;
        CHECK_EQ(cr_min.minimum(), -std::numeric_limits<double>::infinity());
        CHECK_NEAR(cr_min.cdf(3.0) + cr_min.ccdf(3.0), 1.0, 1e-15);
        CHECK_NEAR(std::exp(cr_min.log_cdf(3.0)), cr_min.cdf(3.0), 1e-14);
        CHECK_NEAR(std::exp(cr_min.log_ccdf(3.0)), cr_min.ccdf(3.0), 1e-14);

        cr_min.minimum_of_random_variables = false;
        CHECK_EQ(cr_min.minimum(), 0.0);
        CHECK_NEAR(cr_min.cdf(3.0) + cr_min.ccdf(3.0), 1.0, 1e-15);
        CHECK_NEAR(std::exp(cr_min.log_cdf(3.0)), cr_min.cdf(3.0), 1e-14);
        CHECK_NEAR(std::exp(cr_min.log_ccdf(3.0)), cr_min.ccdf(3.0), 1e-14);
    }

    // 17. TruncatedDistribution: AGK moments, mode (unimodal, bounds, bimodal, spike),
    // upper-tail survival-diff, live mutation snapshot, deep clone.
    {
        // AGK moments vs 50-digit mpmath oracles.
        {
            TruncatedDistribution tn(std::make_unique<Normal>(0.0, 1.0), -1.0, 2.0);
            CHECK_NEAR(tn.mean(), 0.22963717909132897, 1e-9 * 0.23);
            CHECK_NEAR(tn.standard_deviation(), 0.72094558685904579, 1e-9 * 0.72);
            CHECK_NEAR(tn.skewness(), 0.32254591283309152, 1e-9 * 0.32);
            CHECK_NEAR(tn.kurtosis(), 2.2801724579228966, 1e-9 * 2.28);
        }
        {
            TruncatedDistribution tn(std::make_unique<Exponential>(0.0, 1.0), 0.0, 5.0);
            CHECK_NEAR(tn.mean(), 0.96608172546847884, 1e-9 * 0.97);
            CHECK_NEAR(tn.standard_deviation(), 0.91063613918798467, 1e-9 * 0.91);
            CHECK_NEAR(tn.skewness(), 1.5026215309903858, 1e-9 * 1.5);
            CHECK_NEAR(tn.kurtosis(), 5.2634982040870563, 1e-9 * 5.26);
        }

        // Mode: unimodal shortcut, bounds, U-shaped Beta, bimodal mixture, spike via base mode.
        CHECK_EQ(TruncatedDistribution(std::make_unique<GammaDistribution>(2.0, 3.0), 0.0, 20.0).mode(), 4.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<GammaDistribution>(2.0, 3.0), 5.0, 20.0).mode(), 5.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<GammaDistribution>(2.0, 3.0), 1.0, 2.0).mode(), 2.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<Gumbel>(5.0, 2.0), 0.0, 20.0).mode(), 5.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<PearsonTypeIII>(10.0, 2.0, 0.5), 0.0, 30.0).mode(), 9.5);
        CHECK_EQ(TruncatedDistribution(std::make_unique<ChiSquared>(5.0), 0.0, 20.0).mode(), 3.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<Rayleigh>(2.0), 0.0, 10.0).mode(), 2.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<Exponential>(0.0, 1.0), 0.0, 5.0).mode(), 0.0);
        CHECK_EQ(TruncatedDistribution(std::make_unique<BetaDistribution>(0.5, 0.5), 0.2, 0.9).mode(), 0.9);

        {
            std::vector<std::unique_ptr<UnivariateDistributionBase>> bm;
            bm.push_back(std::make_unique<Normal>(-2.0, 0.6));
            bm.push_back(std::make_unique<Normal>(2.0, 1.2));
            auto mix = std::make_unique<Mixture>(std::vector<double>{0.5, 0.5}, std::move(bm));
            TruncatedDistribution td(std::move(mix), -3.8, 5.6);
            CHECK_NEAR(td.mode(), -1.9980575185329832, 1e-8);
        }
        {
            std::vector<std::unique_ptr<UnivariateDistributionBase>> sp;
            sp.push_back(std::make_unique<Normal>(0.0, 10.0));
            sp.push_back(std::make_unique<Normal>(5.0, 0.01));
            auto mix = std::make_unique<Mixture>(std::vector<double>{0.9, 0.1}, std::move(sp));
            TruncatedDistribution td(std::move(mix), -30.0, 30.0);
            CHECK_NEAR(td.mode(), 5.0, 1e-6);
        }

        // Upper-tail survival-diff path (Normal(0, 1) on [7, 10]).
        {
            TruncatedDistribution tn(std::make_unique<Normal>(0.0, 1.0), 7.0, 10.0);
            CHECK_TRUE(tn.parameters_valid());
            CHECK_NEAR(tn.cdf(7.2), 0.76476023809564087, 1e-13);
            CHECK_NEAR(tn.ccdf(7.2), 0.23523976190435913, 1e-13 * 0.235);
            CHECK_NEAR(tn.ccdf(9.0), 8.8177929871187948e-8, 1e-11 * 8.8e-8);
            CHECK_NEAR(tn.pdf(7.2), 1.7252448209690691, 1e-13 * 1.73);
            CHECK_NEAR(tn.inverse_cdf(0.5), 7.09647265564641, 1e-13 * 7.1);
            CHECK_NEAR(tn.inverse_cdf(0.99), 7.618841509072155, 1e-13 * 7.6);
            CHECK_EQ(tn.ccdf(7.0), 1.0);
            CHECK_EQ(tn.ccdf(10.0), 0.0);

            CHECK_TRUE(!TruncatedDistribution(std::make_unique<Normal>(0.0, 1.0), 8.0, 10.0).parameters_valid());
        }

        // Live base mutation snapshot refresh + deep clone isolation.
        {
            TruncatedDistribution tn(std::make_unique<Normal>(0.0, 1.0), -1.0, 1.0);
            double pdf0 = tn.pdf(0.0);
            double mean0 = tn.mean();

            auto cloned_base = tn.clone();
            auto* cloned = dynamic_cast<TruncatedDistribution*>(cloned_base.get());
            CHECK_TRUE(cloned != nullptr);
            cloned->base_distribution().set_parameters(std::vector<double>{5.0, 2.0});
            CHECK_EQ(tn.pdf(0.0), pdf0);

            auto* norm = dynamic_cast<Normal*>(&tn.base_distribution());
            CHECK_TRUE(norm != nullptr);
            norm->set_parameters(5.0, 1.0);
            CHECK_NEAR(tn.pdf(0.0), 0.04694371747909183, 1e-12 * 0.047);
            CHECK_NEAR(tn.cdf(0.9), 0.6522372543193549, 1e-12);
            CHECK_NEAR(tn.inverse_cdf(0.5), 0.8389028343201401, 1e-12);
            CHECK_NEAR(tn.mean(), 0.7744530681937984, 1e-9 * 0.774);
            CHECK_NEAR(tn.standard_deviation(), 0.2157710773954302, 1e-9 * 0.216);

            norm->set_parameters(100.0, 1.0);
            CHECK_THROWS(tn.pdf(0.0));
            CHECK_TRUE(!tn.parameters_valid());

            norm->set_parameters(0.0, 1.0);
            CHECK_EQ(tn.pdf(0.0), pdf0);
            CHECK_EQ(tn.mean(), mean0);
            CHECK_TRUE(tn.parameters_valid());
        }
    }
}

}  // namespace

int main() {
    test_noncentral_t();
    test_pearson_type_iii();
    test_log_pearson_type_iii();
    test_student_t();
    test_truncated_normal();
    test_pert_family_and_triangular();
    test_uniform_and_von_mises();
    test_composite_distributions();
    return chtest::summary("test_numerics_v230_univariate_b");
}
