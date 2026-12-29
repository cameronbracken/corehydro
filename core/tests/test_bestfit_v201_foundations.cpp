// Unit tests for RMC-BestFit v2.0.1 Task 1 foundations & Numerics v2.2.0 un-severed helpers:
//   - numerics::log1p, numerics::log_sum_exp
//   - numerics::math::rootfinding::bracket
//   - numerics::math::optimization::NelderMead::enable_start_point_probe
//   - numerics::distributions::distribution_numerics::SampleValidationError
//   - models::correlation_matrix_utilities::{clone, are_equal, try_validate}
//   - DataFrame v2.0.1 additions: PointProcessObservationYears, low-outlier & series
//     plotting-position refreshes, get_nonparametric_moments_with_low_outlier_midpoints,
//     relative shift_distribution & log-space BootstrapDataFrame.
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check.hpp"
#include "corehydro/models/data_frame/data_frame.hpp"
#include "corehydro/models/support/correlation_matrix_utilities.hpp"
#include "corehydro/numerics/distributions/base/distribution_numerics.hpp"
#include "corehydro/numerics/distributions/log_pearson_type_iii.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/triangular.hpp"
#include "corehydro/numerics/math/optimization/nelder_mead.hpp"
#include "corehydro/numerics/math/rootfinding/brent.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

using corehydro::models::DataFrame;
using corehydro::models::ExactData;
using corehydro::models::ExactSeries;
using corehydro::models::UncertainData;
using corehydro::models::UncertainSeries;
namespace cmu = corehydro::models::correlation_matrix_utilities;
namespace num = corehydro::numerics;
namespace dist = corehydro::numerics::distributions;

namespace {

void test_tools_log1p_and_log_sum_exp() {
    CHECK_NEAR(num::log1p(0.0), 0.0, 1e-15);
    CHECK_NEAR(num::log1p(1e-12), 1e-12, 1e-24);
    CHECK_NEAR(num::log1p(1.0), std::log(2.0), 1e-15);

    const double kNegInf = -std::numeric_limits<double>::infinity();
    CHECK_TRUE(std::isinf(num::log_sum_exp(kNegInf, kNegInf)) &&
               num::log_sum_exp(kNegInf, kNegInf) < 0.0);
    CHECK_NEAR(num::log_sum_exp(1000.0, 1000.0), 1000.0 + std::log(2.0), 1e-12);

    std::vector<double> vals = {1000.0, 1000.0, 1000.0};
    CHECK_NEAR(num::log_sum_exp(vals), 1000.0 + std::log(3.0), 1e-12);
    // v2.3.0 Tools.LogSumExp({}) returns -inf (log(0)) rather than NaN.
    const double empty_lse = num::log_sum_exp(std::vector<double>{});
    CHECK_TRUE(std::isinf(empty_lse) && empty_lse < 0.0);
}

void test_brent_bracket() {
    auto f = [](double x) { return x * x - 25.0; };
    double lo = 1.0, hi = 2.0, f1 = 0.0, f2 = 0.0;
    bool ok = num::math::rootfinding::bracket(f, lo, hi, f1, f2, 20);
    CHECK_TRUE(ok);
    CHECK_TRUE(f1 * f2 < 0.0);
    double root = num::math::rootfinding::solve(f, lo, hi);
    CHECK_NEAR(root, 5.0, 1e-7);

    double eq_lo = 1.0, eq_hi = 1.0;
    CHECK_THROWS(num::math::rootfinding::bracket(f, eq_lo, eq_hi, f1, f2));
}

void test_nelder_mead_start_point_probe() {
    int evals = 0;
    auto quad = [&](std::vector<double>& x) {
        ++evals;
        return (x[0] - 2.0) * (x[0] - 2.0);
    };
    num::math::optimization::NelderMead nm(quad, 1, {2.0}, {-10.0}, {10.0});
    nm.enable_start_point_probe = true;
    nm.minimize();
    CHECK_TRUE(nm.status() == num::math::optimization::OptimizationStatus::Success);
    CHECK_NEAR(nm.best_parameters()[0], 2.0, 1e-12);
    CHECK_EQ(nm.iterations(), 0);
}

void test_sample_validation_error() {
    bool caught_typed = false;
    bool caught_base = false;
    try {
        dist::distribution_numerics::validate_sample({5.0, 5.0, 5.0, 5.0}, 4);
    } catch (const dist::distribution_numerics::SampleValidationError&) {
        caught_typed = true;
    }
    try {
        dist::distribution_numerics::validate_sample({1.0}, 4);
    } catch (const std::out_of_range&) {
        caught_base = true;
    }
    CHECK_TRUE(caught_typed);
    CHECK_TRUE(caught_base);
}

void test_correlation_matrix_utilities() {
    std::string err;
    CHECK_TRUE(cmu::try_validate(std::nullopt, 2, false, err));
    CHECK_TRUE(!cmu::try_validate(std::nullopt, 2, true, err));

    cmu::Matrix2D valid = {{1.0, 0.5}, {0.5, 1.0}};
    CHECK_TRUE(cmu::try_validate(valid, 2, true, err));
    CHECK_TRUE(!cmu::try_validate(valid, 3, true, err));

    cmu::Matrix2D bad_diag = {{0.9, 0.5}, {0.5, 1.0}};
    CHECK_TRUE(!cmu::try_validate(bad_diag, 2, true, err));

    cmu::Matrix2D asym = {{1.0, 0.5}, {0.2, 1.0}};
    CHECK_TRUE(!cmu::try_validate(asym, 2, true, err));

    cmu::Matrix2D out_of_range = {{1.0, 1.2}, {1.2, 1.0}};
    CHECK_TRUE(!cmu::try_validate(out_of_range, 2, true, err));

    cmu::Matrix2D non_pd = {{1.0, 0.9, 0.9}, {0.9, 1.0, -0.9}, {0.9, -0.9, 1.0}};
    CHECK_TRUE(!cmu::try_validate(non_pd, 3, true, err));

    auto copy = cmu::clone(std::optional<cmu::Matrix2D>(valid));
    CHECK_TRUE(cmu::are_equal(copy, std::optional<cmu::Matrix2D>(valid)));
    (*copy)[0][1] = 0.4;
    CHECK_TRUE(!cmu::are_equal(copy, std::optional<cmu::Matrix2D>(valid)));
}

void test_dataframe_low_outlier_refresh_and_midpoints() {
    DataFrame df;
    const std::vector<double> flows = {1250, 980, 2100, 50,   1430, 890,  3050, 1120, 80,
                                       1780, 2460, 1010, 1560, 2900, 1340, 1950, 1190};
    for (std::size_t i = 0; i < flows.size(); ++i) {
        df.exact_series().add(ExactData(static_cast<int>(i) + 1, flows[i]));
    }
    df.set_low_outliers_from_mgbt();
    CHECK_TRUE(df.number_of_low_outliers() >= 1);
    for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
        double pp = df.exact_series()[i].plotting_position();
        CHECK_TRUE(pp > 0.0 && pp < 1.0);
    }

    auto mid_log = df.get_nonparametric_moments_with_low_outlier_midpoints(true);
    CHECK_TRUE(mid_log.has_value());
    CHECK_EQ(mid_log->size(), static_cast<std::size_t>(4));
    CHECK_TRUE(std::isfinite((*mid_log)[0]) && (*mid_log)[1] > 0.0);

    // ClearLowOutliers also refreshes plotting positions.
    df.clear_low_outliers();
    CHECK_EQ(df.number_of_low_outliers(), 0);
    for (std::size_t i = 0; i < df.exact_series().count(); ++i) {
        double pp = df.exact_series()[i].plotting_position();
        CHECK_TRUE(pp > 0.0 && pp < 1.0);
    }
}

void test_dataframe_point_process_observation_years() {
    DataFrame df;
    CHECK_TRUE(std::isnan(df.point_process_observation_years()));
    CHECK_THROWS(df.set_point_process_observation_years(0.0));
    CHECK_THROWS(df.set_point_process_observation_years(-5.0));
    CHECK_THROWS(df.set_point_process_observation_years(std::numeric_limits<double>::infinity()));

    df.set_point_process_observation_years(25.0);
    df.set_exact_series(ExactSeries(std::vector<ExactData>{
        ExactData(2005, 100.0), ExactData(2007, 120.0), ExactData(2010, 140.0)}));
    CHECK_NEAR(df.lambda(), 3.0 / 25.0, 1e-12);

    DataFrame copy = df.clone();
    CHECK_NEAR(copy.point_process_observation_years(), 25.0, 1e-12);
}

void test_dataframe_relative_shift_distribution() {
    // Strictly positive support (Triangular(50, 100, 175)) shifts multiplicatively even when
    // prefer_relative_shift = false, preserving strictly positive lower bound!
    dist::Triangular tri(50.0, 100.0, 175.0);
    double orig_mean = tri.mean();
    auto shifted = DataFrame::shift_distribution(tri, 20.0, false);
    const auto* st = dynamic_cast<const dist::Triangular*>(shifted.get());
    CHECK_TRUE(st != nullptr);
    double ratio = 20.0 / orig_mean;
    CHECK_NEAR(st->min_val(), 50.0 * ratio, 1e-12);
    CHECK_NEAR(st->most_likely(), 100.0 * ratio, 1e-12);
    CHECK_NEAR(st->max_val(), 175.0 * ratio, 1e-12);
    CHECK_TRUE(st->min_val() > 0.0);

    // Normal with prefer_relative_shift = true scales sigma as well as mu.
    dist::Normal n(100.0, 10.0);
    auto n_rel = DataFrame::shift_distribution(n, 50.0, true);
    const auto* sn = dynamic_cast<const dist::Normal*>(n_rel.get());
    CHECK_TRUE(sn != nullptr);
    CHECK_NEAR(sn->mu(), 50.0, 1e-12);
    CHECK_NEAR(sn->sigma(), 5.0, 1e-12);

    // Normal with prefer_relative_shift = false shifts additively (minimum == -Inf).
    auto n_add = DataFrame::shift_distribution(n, 50.0, false);
    const auto* sn_add = dynamic_cast<const dist::Normal*>(n_add.get());
    CHECK_TRUE(sn_add != nullptr);
    CHECK_NEAR(sn_add->mu(), 50.0, 1e-12);
    CHECK_NEAR(sn_add->sigma(), 10.0, 1e-12);
}

}  // namespace

int main() {
    test_tools_log1p_and_log_sum_exp();
    test_brent_bracket();
    test_nelder_mead_start_point_probe();
    test_sample_validation_error();
    test_correlation_matrix_utilities();
    test_dataframe_low_outlier_refresh_and_midpoints();
    test_dataframe_point_process_observation_years();
    test_dataframe_relative_shift_distribution();
    return chtest::summary("bestfit_v201_foundations");
}
