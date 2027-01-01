// Tests for newly wired IStandardError / IBootstrappable distributions and toolbox methods
// (SVD, MatrixRegularization, gamma/beta special functions, weighted statistics, Stratify
// probabilities, MersenneTwister).
#include <cmath>
#include <string>
#include <vector>

#include "corehydro/numerics/distributions/exponential.hpp"
#include "corehydro/numerics/distributions/gamma_distribution.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/generalized_logistic.hpp"
#include "corehydro/numerics/distributions/generalized_pareto.hpp"
#include "corehydro/numerics/distributions/gumbel.hpp"
#include "corehydro/numerics/distributions/kappa_four.hpp"
#include "corehydro/numerics/distributions/ln_normal.hpp"
#include "corehydro/numerics/distributions/logistic.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/support/dist_runner.hpp"
#include "corehydro/numerics/distributions/uncertainty_analysis/bootstrap_analysis.hpp"
#include "corehydro/numerics/distributions/weibull.hpp"
#include "corehydro/numerics/support/toolbox_runner.hpp"
#include "check.hpp"

using namespace corehydro::numerics;
using namespace corehydro::numerics::distributions;
using namespace corehydro::numerics::distributions::support;
using corehydro::numerics::support::run_toolbox;

namespace {

void test_standard_error_newly_wired() {
    // Gumbel(100, 10), n = 50
    {
        Gumbel d(100.0, 10.0);
        auto cov = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(cov[0][0], 1.1087 * 2.0, 1e-12);
        CHECK_NEAR(cov[1][1], 0.6079 * 2.0, 1e-12);
        CHECK_NEAR(cov[0][1], 0.257 * 2.0, 1e-12);
        double qv = d.quantile_variance(0.9, 50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(std::isfinite(qv) && qv > 0.0);
        auto r = run_dist(R"({"family":"Gumbel","parameters":[100,10]})",
                          "parameter_covariance", "[50]");
        CHECK_EQ(r.values.size(), 4U);
        CHECK_NEAR(r.values[0], cov[0][0], 1e-12);
    }

    // LnNormal(100, 20), n = 50 (MLE and MoM)
    {
        LnNormal d(100.0, 20.0);
        auto cov_mle = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        auto cov_mom = d.parameter_covariance(50, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(cov_mle[0][0], cov_mom[0][0], 1e-15);
        CHECK_TRUE(cov_mle[0][0] > 0.0 && cov_mle[1][1] > 0.0);
        double qv = d.quantile_variance(0.9, 50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(std::isfinite(qv) && qv > 0.0);
        auto r = run_dist(R"({"family":"LnNormal","parameters":[100,20]})",
                          "parameter_covariance", R"([50, "mom"])");
        CHECK_EQ(r.values.size(), 4U);
        CHECK_NEAR(r.values[0], cov_mom[0][0], 1e-12);
    }

    // Normal(10, 2), n = 100
    {
        Normal d(10.0, 2.0);
        auto cov = d.parameter_covariance(100, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(cov[0][0], 4.0 / 100.0, 1e-15);
        CHECK_NEAR(cov[1][1], 2.0 / 100.0, 1e-15);
        CHECK_NEAR(cov[0][1], 0.0, 1e-15);
        double qv = d.quantile_variance(0.5, 100, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(qv, 4.0 / 100.0, 1e-15);
    }

    // Exponential(5, 10), n = 50 (MLE vs MoM)
    {
        Exponential d(5.0, 10.0);
        auto cov_mle = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        auto cov_mom = d.parameter_covariance(50, ParameterEstimationMethod::MethodOfMoments);
        CHECK_NEAR(cov_mle[0][0], (10.0 / 50.0) * (10.0 / 50.0), 1e-15);
        CHECK_NEAR(cov_mom[0][0], 100.0 / 50.0, 1e-15);
        CHECK_NEAR(cov_mom[0][1], -100.0 / 50.0, 1e-15);
    }

    // Logistic(10, 2), n = 50
    {
        Logistic d(10.0, 2.0);
        auto cov = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_NEAR(cov[0][0], 3.0 * 4.0 / 50.0, 1e-12);
        CHECK_TRUE(d.quantile_variance(0.9, 50, ParameterEstimationMethod::MaximumLikelihood) > 0.0);
    }

    // GammaDistribution(10, 2), n = 50
    {
        GammaDistribution d(10.0, 2.0);
        auto cov = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(cov[0][0] > 0.0 && cov[1][1] > 0.0 && cov[0][1] < 0.0);
        CHECK_TRUE(d.quantile_variance(0.9, 50, ParameterEstimationMethod::MaximumLikelihood) > 0.0);
    }

    // Weibull(10, 2), n = 50
    {
        Weibull d(10.0, 2.0);
        auto cov = d.parameter_covariance(50, ParameterEstimationMethod::MaximumLikelihood);
        CHECK_TRUE(cov[0][0] > 0.0 && cov[1][1] > 0.0);
        CHECK_TRUE(d.quantile_variance(0.9, 50, ParameterEstimationMethod::MaximumLikelihood) > 0.0);
    }
}

void test_bootstrappable_newly_wired() {
    Gumbel g(100.0, 10.0);
    BootstrapAnalysis ba_g(g, ParameterEstimationMethod::MethodOfLinearMoments, 30, 100, 42);
    auto params = ba_g.parameters();
    CHECK_EQ(params.size(), 100U);
    CHECK_EQ(params[0].size(), 2U);

    GeneralizedExtremeValue gev(100.0, 10.0, -0.1);
    BootstrapAnalysis ba_gev(gev, ParameterEstimationMethod::MethodOfLinearMoments, 30, 100, 42);
    auto res = ba_gev.estimate({0.5, 0.9});
    CHECK_EQ(res.mean_curve.size(), 2U);
    CHECK_TRUE(res.mean_curve[1] > res.mean_curve[0]);
}

void test_toolbox_additions() {
    // linalg: SVD, SPD, multiply
    {
        std::vector<double> A = {3.0, 1.0, 1.0, 3.0};
        auto svd_w = run_toolbox("linalg", "svd_w", {A}, R"({"rows":2,"cols":2})");
        CHECK_EQ(svd_w.values.size(), 2U);
        CHECK_NEAR(svd_w.values[0], 4.0, 1e-12);
        CHECK_NEAR(svd_w.values[1], 2.0, 1e-12);

        // Non-PD matrix made SPD
        std::vector<double> bad = {1.0, 1.1, 1.1, 1.0};
        auto spd = run_toolbox("linalg", "make_symmetric_positive_definite", {bad},
                               R"({"rows":2,"cols":2})");
        CHECK_EQ(spd.values.size(), 4U);
        CHECK_TRUE(spd.values[0] > 1.0);

        auto mul = run_toolbox("linalg", "multiply", {A, A},
                               R"({"rows":2,"cols":2,"b_rows":2,"b_cols":2})");
        CHECK_NEAR(mul.values[0], 10.0, 1e-12);
        CHECK_NEAR(mul.values[1], 6.0, 1e-12);
    }

    // special: gamma, log_gamma, beta_incomplete, beta_incomplete_inverse, compensated_cumulative_sum
    {
        auto g = run_toolbox("special", "gamma", {{5.0}}, "{}");
        CHECK_NEAR(g.values[0], 24.0, 1e-12);

        auto lg = run_toolbox("special", "log_gamma", {{5.0}}, "{}");
        CHECK_NEAR(lg.values[0], std::log(24.0), 1e-12);

        auto bi = run_toolbox("special", "beta_incomplete", {{2.0}, {3.0}, {0.5}}, "{}");
        auto binv = run_toolbox("special", "beta_incomplete_inverse",
                                {{2.0}, {3.0}, {bi.values[0]}}, "{}");
        CHECK_NEAR(binv.values[0], 0.5, 1e-12);

        auto ccs = run_toolbox("special", "compensated_cumulative_sum", {{1.0, 2.0, 3.0}}, "{}");
        CHECK_EQ(ccs.values.size(), 3U);
        CHECK_NEAR(ccs.values[2], 6.0, 1e-15);
    }

    // statistics: weighted mean/variance/sd/skewness/kurtosis + weighted percentile
    {
        std::vector<double> x = {1.0, 2.0, 3.0, 4.0, 5.0};
        std::vector<double> w = {1.0, 2.0, 3.0, 2.0, 1.0};
        auto wm = run_toolbox("statistics", "weighted_mean", {x, w}, "{}");
        CHECK_NEAR(wm.values[0], 3.0, 1e-15);
        auto wv = run_toolbox("statistics", "weighted_variance", {x, w},
                              R"({"weight_type":"reliability"})");
        CHECK_TRUE(std::isfinite(wv.values[0]) && wv.values[0] > 0.0);
        auto wp = run_toolbox("statistics", "percentile", {x, {0.5}, w}, "{}");
        CHECK_NEAR(wp.values[0], 3.0, 1e-12);
    }

    // sampling: stratify_probabilities & mersenne_twister
    {
        auto sp = run_toolbox("sampling", "stratify_probabilities", {},
                              R"({"lower":0.1,"upper":0.9,"bins":4,"importance":"uniform","exhaustive":true})");
        CHECK_EQ(sp.dims[0], 4);
        CHECK_NEAR(sp.values[3], 0.3, 1e-12);

        auto mt1 = run_toolbox("sampling", "mersenne_twister", {}, R"({"n":5,"seed":12345})");
        auto mt2 = run_toolbox("sampling", "mersenne_twister", {}, R"({"n":5,"seed":12345})");
        CHECK_EQ(mt1.values.size(), 5U);
        for (std::size_t i = 0; i < 5; ++i) CHECK_EQ(mt1.values[i], mt2.values[i]);
    }
}

}  // namespace

int main() {
    test_standard_error_newly_wired();
    test_bootstrappable_newly_wired();
    test_toolbox_additions();
    return chtest::summary("numerics_parity_extras");
}
