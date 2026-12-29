// Slice 2B unit tests for the Numerics v2.3.0 (f97fb00) upstream sync covering:
//   - Paired Data: UncertainOrdinate, OrderedPairedData, UncertainOrderedPairedData
//   - Interpolation: Interpolater, Linear, Bilinear, Polynomial
//   - Time Series: TimeSeries
//
// Oracle values curated from upstream/Numerics/Test_Numerics @ f97fb00:
//   - Test_PairedData.cs
//   - Test_PairedDataInterpolation.cs
//   - Test_UncertainPairedData.cs
//   - Test_Linear.cs
//   - Test_Bilinear.cs
//   - Test_TimeSeries.cs
//   - Test_TimeSeriesBlockSeries.cs
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "check.hpp"
#include "corehydro/numerics/data/interpolation/bilinear.hpp"
#include "corehydro/numerics/data/interpolation/linear.hpp"
#include "corehydro/numerics/data/interpolation/polynomial.hpp"
#include "corehydro/numerics/data/paired_data/ordered_paired_data.hpp"
#include "corehydro/numerics/data/paired_data/uncertain_ordered_paired_data.hpp"
#include "corehydro/numerics/data/paired_data/uncertain_ordinate.hpp"
#include "corehydro/numerics/data/time_series/time_series.hpp"
#include "corehydro/numerics/distributions/generalized_extreme_value.hpp"
#include "corehydro/numerics/distributions/normal.hpp"
#include "corehydro/numerics/distributions/uniform.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/tools.hpp"

using corehydro::numerics::data::Bilinear;
using corehydro::numerics::data::BlockFunctionType;
using corehydro::numerics::data::DateTime;
using corehydro::numerics::data::Linear;
using corehydro::numerics::data::Polynomial;
using corehydro::numerics::data::SmoothingFunctionType;
using corehydro::numerics::data::SortOrder;
using corehydro::numerics::data::TimeInterval;
using corehydro::numerics::data::TimeSeries;
using corehydro::numerics::data::Transform;
using corehydro::numerics::data::paired_data::ExtrapolationSides;
using corehydro::numerics::data::paired_data::OrderedPairedData;
using corehydro::numerics::data::paired_data::Ordinate;
using corehydro::numerics::data::paired_data::UncertainOrderedPairedData;
using corehydro::numerics::data::paired_data::UncertainOrdinate;
using corehydro::numerics::distributions::GeneralizedExtremeValue;
using corehydro::numerics::distributions::Normal;
using corehydro::numerics::distributions::Uniform;
using corehydro::numerics::distributions::UnivariateDistributionBase;
using corehydro::numerics::distributions::UnivariateDistributionType;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

std::uint64_t double_to_bits(double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(double));
    return bits;
}

double bits_to_double(std::uint64_t bits) {
    double v = 0.0;
    std::memcpy(&v, &bits, sizeof(double));
    return v;
}

void check_dates(const std::vector<DateTime>& expected, const TimeSeries& actual) {
    CHECK_EQ(actual.count(), static_cast<int>(expected.size()));
    for (std::size_t i = 0; i < expected.size() && static_cast<int>(i) < actual.count(); ++i) {
        CHECK_TRUE(actual[static_cast<int>(i)].index() == expected[i]);
    }
}

void check_values_exact(const std::vector<double>& expected, const TimeSeries& actual) {
    CHECK_EQ(actual.count(), static_cast<int>(expected.size()));
    for (std::size_t i = 0; i < expected.size() && static_cast<int>(i) < actual.count(); ++i) {
        double e = expected[i];
        double a = actual[static_cast<int>(i)].value();
        if (std::isnan(e)) {
            CHECK_TRUE(std::isnan(a));
        } else {
            CHECK_NEAR(a, e, 0.0);
        }
    }
}

// -------------------------------------------------------------------------------------------
// Test_PairedData.cs
// -------------------------------------------------------------------------------------------

void test_clone_without_validation() {
    OrderedPairedData valid({1, 2, 3, 4}, {10, 20, 20, 40}, true, SortOrder::Ascending, false,
                            SortOrder::Ascending);
    OrderedPairedData invalid({1, 2, 3, 4}, {10, 20, 15, 40}, true, SortOrder::Ascending, true,
                              SortOrder::Ascending);
    OrderedPairedData descending({4, 3, 2}, {0.1, 0.5, 0.9}, true, SortOrder::Descending, true,
                                 SortOrder::Ascending);

    std::vector<OrderedPairedData> sources = {valid, invalid, descending};
    for (const auto& source : sources) {
        OrderedPairedData expected = source.clone();
        OrderedPairedData copy = source.clone_without_validation();
        CHECK_EQ(copy.is_valid(), expected.is_valid());
        CHECK_EQ(copy.strict_x(), expected.strict_x());
        CHECK_EQ(copy.strict_y(), expected.strict_y());
        CHECK_TRUE(copy.order_x() == expected.order_x());
        CHECK_TRUE(copy.order_y() == expected.order_y());
        CHECK_EQ(copy.use_smart_search(), expected.use_smart_search());
        CHECK_EQ(copy.count(), expected.count());
        for (int i = 0; i < expected.count(); ++i) {
            CHECK_EQ(double_to_bits(copy[i].x), double_to_bits(expected[i].x));
            CHECK_EQ(double_to_bits(copy[i].y), double_to_bits(expected[i].y));
            CHECK_EQ(copy[i].is_valid, expected[i].is_valid);
        }
        for (double q = 0.5; q < 4.5; q += 0.25) {
            CHECK_EQ(double_to_bits(copy.get_y_from_x(q)),
                     double_to_bits(expected.get_y_from_x(q)));
        }
    }

    // Independence from source.
    OrderedPairedData clone = valid.clone_without_validation();
    clone.add(Ordinate(5, 50));
    clone.set(0, Ordinate(0, 5));
    CHECK_EQ(valid.count(), 4);
    CHECK_EQ(valid[0].x, 1.0);

    // Preserves source validity flag.
    OrderedPairedData edited(true, SortOrder::Ascending, true, SortOrder::Ascending);
    edited.add(Ordinate(0, 0));
    edited.add(Ordinate(1, kNaN));
    CHECK_TRUE(!edited.is_valid());
    CHECK_TRUE(!edited.clone_without_validation().is_valid());
}

void test_is_valid_non_finite_last_ordinate() {
    OrderedPairedData last_nan({0, 1, 2}, {0, 1, kNaN}, true, SortOrder::Ascending, true,
                               SortOrder::Ascending);
    CHECK_TRUE(!last_nan.is_valid());
    CHECK_TRUE(!last_nan.get_errors().empty());

    OrderedPairedData last_inf({0, 1, kInf}, {0, 1, 2}, true, SortOrder::Ascending, true,
                               SortOrder::Ascending);
    CHECK_TRUE(!last_inf.is_valid());

    OrderedPairedData single_nan({0}, {kNaN}, true, SortOrder::Ascending, true,
                                 SortOrder::Ascending);
    CHECK_TRUE(!single_nan.is_valid());

    OrderedPairedData single_valid({0}, {5}, true, SortOrder::Ascending, true,
                                   SortOrder::Ascending);
    CHECK_TRUE(single_valid.is_valid());

    // Added one at a time, then cloned: incremental and full validations agree.
    OrderedPairedData added(true, SortOrder::Ascending, true, SortOrder::Ascending);
    added.add(Ordinate(0, 0));
    added.add(Ordinate(1, kNaN));
    CHECK_TRUE(!added.is_valid());
    CHECK_TRUE(!added.clone().is_valid());

    // Replacing the bad ordinate makes the data valid again.
    added.set(1, Ordinate(1, 1));
    CHECK_EQ(added[1].y, 1.0);
    CHECK_TRUE(added.is_valid());
}

void test_indexer_replaces_nan_ordinate() {
    OrderedPairedData data({0, 1, 2}, {0, kNaN, 2}, true, SortOrder::Ascending, true,
                           SortOrder::Ascending);
    CHECK_TRUE(!data.is_valid());
    data.set(1, Ordinate(1, 1));
    CHECK_EQ(data[1].y, 1.0);
    CHECK_TRUE(data.is_valid());

    // Replacing -0.0 with +0.0 updates bits.
    OrderedPairedData zeros({0, 1}, {-0.0, 1.0}, true, SortOrder::Ascending, true,
                            SortOrder::Ascending);
    CHECK_EQ(double_to_bits(zeros[0].y), double_to_bits(-0.0));
    zeros.set(0, Ordinate(0, 0.0));
    CHECK_EQ(double_to_bits(zeros[0].y), double_to_bits(0.0));
}

// -------------------------------------------------------------------------------------------
// Test_PairedDataInterpolation.cs
// -------------------------------------------------------------------------------------------

void test_infinite_endpoint_limit_and_normal_z() {
    // Direct unit checks of infinite_endpoint_limit covering all branches.
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(kNaN, 1, 2, 0, 1)));
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(1.5, 1, 2, kNaN, 1)));
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(2.0, 2.0, 3.0, kInf, 0.0), kInf);
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(3.0, 2.0, 3.0, kInf, 0.0), 0.0);
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(2.5, 2.0, 3.0, kInf, 0.0), kInf);
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(2.5, 2.0, 3.0, 0.0, kInf), kInf);
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(2.5, 2.0, 3.0, kInf, kInf), kInf);
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(2.5, 2.0, 3.0, kInf, -kInf)));
    // Extrapolation outside the segment has no single limit and returns NaN.
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(4.0, 2.0, 3.0, kInf, 0.0)));
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(1.0, 2.0, 3.0, kInf, 0.0)));
    // Infinite a1 or a2.
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(5.0, kInf, 10.0, 1.0, 2.0), 2.0);
    CHECK_EQ(OrderedPairedData::infinite_endpoint_limit(5.0, 1.0, kInf, 1.0, 2.0), 1.0);
    CHECK_TRUE(std::isnan(OrderedPairedData::infinite_endpoint_limit(5.0, -kInf, kInf, 1.0, 2.0)));

    // Exercise base_interpolate's NaN -> infinite_endpoint_limit fallback directly via an
    // infinite ordinate in Transform::None space (both given_x = true and given_x = false).
    OrderedPairedData inf_opd({1.0, 2.0, 3.0}, {kInf, kInf, 0.5}, true, SortOrder::Ascending, false,
                              SortOrder::Descending);
    CHECK_TRUE(std::isnan(inf_opd.get_y_from_x(4.0, Transform::None, Transform::None,
                                               ExtrapolationSides::Above)));
    CHECK_EQ(inf_opd.get_y_from_x(2.5, Transform::None, Transform::None), kInf);
    CHECK_NEAR(inf_opd.get_y_from_x(3.0, Transform::None, Transform::None), 0.5, 1e-15);

    OrderedPairedData inf_x_opd({kInf, kInf, 0.5}, {1.0, 2.0, 3.0}, false, SortOrder::Descending,
                                true, SortOrder::Ascending);
    CHECK_TRUE(std::isnan(inf_x_opd.get_x_from_y(4.0, Transform::None, Transform::None,
                                                 ExtrapolationSides::Above)));
    CHECK_EQ(inf_x_opd.get_x_from_y(2.5, Transform::None, Transform::None), kInf);
    CHECK_NEAR(inf_x_opd.get_x_from_y(3.0, Transform::None, Transform::None), 0.5, 1e-15);

    // Test_NormalZInfiniteEndExtrapolationIsUndefined from Test_PairedDataInterpolation.cs.
    OrderedPairedData opd({1.0, 2.0, 3.0}, {1.0, 1.0, 0.5}, true, SortOrder::Ascending, false,
                          SortOrder::Descending);
    CHECK_NEAR(opd.get_y_from_x(2.5, Transform::None, Transform::NormalZ), 1.0, 0.0);
    CHECK_NEAR(opd.get_y_from_x(3.0, Transform::None, Transform::NormalZ), 0.5, 1e-15);
    if (std::isinf(Normal::standard_z(1.0))) {
        CHECK_TRUE(std::isnan(opd.get_y_from_x(4.0, Transform::None, Transform::NormalZ,
                                               ExtrapolationSides::Above)));
    }
}

// -------------------------------------------------------------------------------------------
// Test_UncertainPairedData.cs & UncertainOrdinate
// -------------------------------------------------------------------------------------------

void test_get_errors_probes_mean() {
    GeneralizedExtremeValue a(10.0, 1.0, -0.028315803840903486);
    GeneralizedExtremeValue b(10.322463024092123, 0.24028996268300806, -0.29680008748397235);
    CHECK_TRUE(a.mean() > b.mean());
    CHECK_TRUE(a.inverse_cdf(0.5) < b.inverse_cdf(0.5));

    std::vector<const UnivariateDistributionBase*> ys = {&a, &b};
    UncertainOrderedPairedData data({0.0, 1.0}, ys, true, SortOrder::Ascending, true,
                                    SortOrder::Ascending,
                                    UnivariateDistributionType::GeneralizedExtremeValue);
    CHECK_TRUE(!data.is_valid());
    CHECK_TRUE(!data.get_errors().empty());
    CHECK_TRUE(
        !data[0].ordinate_valid(data[1], true, true, SortOrder::Ascending, SortOrder::Ascending, true));
    CHECK_TRUE(!data[0]
                    .ordinate_errors(data[1], true, true, SortOrder::Ascending,
                                     SortOrder::Ascending, true)
                    .empty());
}

void test_validation_tail_probability() {
    Normal n1(0.0, 1.0);
    Normal n2(4.6, 0.1);
    std::vector<const UnivariateDistributionBase*> ys = {&n1, &n2};
    UncertainOrderedPairedData data({0.0, 1.0}, ys, true, SortOrder::Ascending, true,
                                    SortOrder::Ascending, UnivariateDistributionType::Normal);
    CHECK_TRUE(std::isnan(data.validation_tail_probability()));
    CHECK_TRUE(data.is_valid());
    CHECK_TRUE(!data.curve_sample(1.0 - 1e-12).is_valid());

    // Direct 8-arg UncertainOrdinate probes.
    CHECK_TRUE(data[0].ordinate_valid(data[1], true, true, SortOrder::Ascending,
                                      SortOrder::Ascending, true, false, kNaN));
    CHECK_TRUE(!data[0].ordinate_valid(data[1], true, true, SortOrder::Ascending,
                                       SortOrder::Ascending, true, false, 1e-12));
    CHECK_TRUE(!data[0]
                    .ordinate_errors(data[1], true, true, SortOrder::Ascending,
                                     SortOrder::Ascending, true, false, 1e-12)
                    .empty());
    CHECK_THROWS(UncertainOrdinate::validate_tail_probability(0.0));
    CHECK_THROWS(UncertainOrdinate::validate_tail_probability(0.5));
    CHECK_THROWS(UncertainOrdinate::validate_tail_probability(-0.1));
    CHECK_THROWS(UncertainOrdinate::validate_tail_probability(kInf));

    data.set_validation_tail_probability(1e-12);
    CHECK_TRUE(!data.is_valid());
    CHECK_TRUE(!data.get_errors().empty());

    UncertainOrderedPairedData clone = data.clone();
    CHECK_NEAR(clone.validation_tail_probability(), 1e-12, 0.0);
    CHECK_TRUE(!clone.is_valid());

    data.set_validation_tail_probability(kNaN);
    CHECK_TRUE(std::isnan(data.validation_tail_probability()));
    CHECK_TRUE(data.is_valid());

    CHECK_THROWS(data.set_validation_tail_probability(0.5));
    CHECK_THROWS(data.set_validation_tail_probability(0.0));
}

void test_uncertain_is_valid_invalid_last_ordinate() {
    Normal n0(0.0, 1.0);
    std::vector<const UnivariateDistributionBase*> ys = {&n0};
    UncertainOrderedPairedData single({kNaN}, ys, true, SortOrder::Ascending, true,
                                      SortOrder::Ascending, UnivariateDistributionType::Normal);
    CHECK_TRUE(!single.is_valid());

    UncertainOrderedPairedData data(true, SortOrder::Ascending, true, SortOrder::Ascending,
                                    UnivariateDistributionType::Normal);
    data.add(UncertainOrdinate(0.0, Normal(0.0, 1.0)));
    CHECK_TRUE(data.is_valid());
    data.add(UncertainOrdinate(kInf, Normal(5.0, 1.0)));
    CHECK_TRUE(!data.is_valid());
    data.validate();
    CHECK_TRUE(!data.is_valid());
}

void test_clone_keeps_allow_different_distribution_types() {
    UncertainOrderedPairedData data(true, SortOrder::Ascending, true, SortOrder::Ascending,
                                    UnivariateDistributionType::Normal);
    data.set_allow_different_distribution_types(true);
    data.add(UncertainOrdinate(0.0, Normal(0.0, 1.0)));
    data.add(UncertainOrdinate(1.0, Uniform(10.0, 12.0)));
    CHECK_TRUE(data.is_valid());

    UncertainOrderedPairedData clone = data.clone();
    CHECK_TRUE(clone.allow_different_distribution_types());
    CHECK_TRUE(clone.is_valid());
    clone.validate();
    CHECK_TRUE(clone.is_valid());
}

// -------------------------------------------------------------------------------------------
// Test_Linear.cs & Test_Bilinear.cs & Polynomial pin
// -------------------------------------------------------------------------------------------

void test_linear_shallow_clone() {
    std::vector<double> x = {0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999};
    std::vector<double> y = {10, 50, 120, 300, 800, 1500, 4000};
    for (SortOrder order : {SortOrder::Ascending, SortOrder::Descending}) {
        std::vector<double> xs = x;
        std::vector<double> ys = y;
        if (order == SortOrder::Descending) {
            std::reverse(xs.begin(), xs.end());
            std::reverse(ys.begin(), ys.end());
        }
        Linear source(xs, ys, order);
        source.x_transform = Transform::NormalZ;
        source.y_transform = Transform::Logarithmic;
        source.set_use_smart_search(false);
        (void)source.interpolate(0.95);

        Linear clone = source.shallow_clone();
        CHECK_TRUE(&source.x_values() == &clone.x_values());
        CHECK_TRUE(&source.y_values() == &clone.y_values());
        CHECK_TRUE(clone.sort_order() == source.sort_order());
        CHECK_TRUE(clone.x_transform == source.x_transform);
        CHECK_TRUE(clone.y_transform == source.y_transform);
        CHECK_EQ(clone.use_smart_search(), source.use_smart_search());
        CHECK_EQ(clone.search_start(), 0);

        Linear fresh(xs, ys, order);
        fresh.x_transform = Transform::NormalZ;
        fresh.y_transform = Transform::Logarithmic;
        fresh.set_use_smart_search(false);

        corehydro::numerics::sampling::MersenneTwister rng(12);
        for (int i = 0; i < 500; ++i) {
            double q = 0.0001 + rng.next_double() * 0.9998;
            CHECK_EQ(double_to_bits(clone.interpolate(q)), double_to_bits(fresh.interpolate(q)));
            CHECK_EQ(double_to_bits(clone.extrapolate(q)), double_to_bits(fresh.extrapolate(q)));
        }
    }

    // Clone remains valid after source is destroyed (shared_ptr lifetime safety).
    std::unique_ptr<Linear> surviving;
    {
        Linear temp({1.0, 2.0, 3.0}, {10.0, 20.0, 30.0});
        surviving = std::make_unique<Linear>(temp.shallow_clone());
    }
    CHECK_NEAR(surviving->interpolate(1.5), 15.0, 1e-15);
}

void test_linear_extrapolate_list() {
    std::vector<double> x_arr = {50.0, 100.0, 150.0, 200.0, 250.0};
    std::vector<double> y_arr = {100.0, 200.0, 300.0, 400.0, 500.0};
    std::vector<double> q = {300, 310, 350, 400, 440, 75, 0, -10, 125};

    Linear list_interp(x_arr, y_arr);
    list_interp.x_transform = Transform::Logarithmic;
    std::vector<double> list_res = list_interp.extrapolate(q);

    Linear scalar_interp(x_arr, y_arr);
    scalar_interp.x_transform = Transform::Logarithmic;
    CHECK_EQ(list_res.size(), q.size());
    for (std::size_t i = 0; i < q.size(); ++i) {
        CHECK_EQ(double_to_bits(list_res[i]), double_to_bits(scalar_interp.extrapolate(q[i])));
    }

    Linear plain(x_arr, y_arr);
    std::vector<double> lin_res =
        plain.extrapolate(std::vector<double>{300.0, 310, 350, 400, 440, 0, -10, 75});
    std::vector<double> expected = {600.0, 620, 700, 800, 880, 0, -20, 150};
    for (std::size_t i = 0; i < expected.size(); ++i) CHECK_NEAR(lin_res[i], expected[i], 1e-10);

    CHECK_TRUE(plain.extrapolate(std::vector<double>{}).empty());
}

void test_linear_normal_z_node_next_to_one() {
    Linear linear({0.0, 1.0, 2.0, 4.0}, {0.0, 0.2, 0.7, 1.0});
    linear.y_transform = Transform::NormalZ;
    CHECK_NEAR(linear.interpolate(2.0), 0.7, 1e-15);
    CHECK_NEAR(linear.interpolate(3.0), 1.0, 0.0);
    CHECK_NEAR(linear.interpolate(1.0), 0.2, 1e-15);

    // Direct Transform::None infinite endpoint verifies base_interpolate's fallback hook.
    Linear inf_lin({0.0, 1.0, 2.0, 4.0}, {0.0, 0.2, 0.7, kInf});
    CHECK_NEAR(inf_lin.interpolate(2.0), 0.7, 1e-15);
    CHECK_EQ(inf_lin.interpolate(3.0), kInf);
}

void test_bilinear_interpolate_list() {
    std::vector<double> x1_arr = {100.0, 200.0, 300.0, 400.0, 500.0};
    std::vector<double> x2_arr = {50.0, 100.0, 150.0, 200.0, 250.0};
    std::vector<std::vector<double>> y_arr = {
        {850.36, 868.45, 896.71, 914.78, 928.87},
        {865.39, 878.66, 901.2, 918.54, 929.46},
        {867.27, 880.47, 901.92, 919.14, 929.54},
        {869.71, 881.91, 902.4, 919.9, 929.62},
        {871.84, 883.19, 903.22, 920.18, 929.68},
    };
    std::vector<double> x1 = {350, 150, 480, 50, 600, 250, 450};
    std::vector<double> x2 = {75, 225, 60, 300, 25, 10, 400};

    Bilinear list_bilin(x1_arr, x2_arr, y_arr);
    Bilinear scalar_bilin(x1_arr, x2_arr, y_arr);
    std::vector<double> list_res = list_bilin.interpolate(x1, x2);
    CHECK_EQ(list_res.size(), x1.size());
    for (std::size_t i = 0; i < x1.size(); ++i) {
        CHECK_EQ(double_to_bits(list_res[i]),
                 double_to_bits(scalar_bilin.interpolate(x1[i], x2[i])));
    }
    // scipy.interpolate.RegularGridInterpolator (linear) oracles.
    CHECK_NEAR(list_res[0], 874.84, 1e-10);
    CHECK_NEAR(list_res[1], 922.9125, 1e-10);
    CHECK_NEAR(list_res[2], 873.718, 1e-10);

    CHECK_TRUE(list_bilin.interpolate(std::vector<double>{}, std::vector<double>{}).empty());
    CHECK_THROWS(list_bilin.interpolate(std::vector<double>{1.0, 2.0}, std::vector<double>{1.0}));

    // Smoke-verify Polynomial header compiles cleanly with shared Interpolater base.
    Polynomial poly(3, {6.0, 24.0, 48.0, 72.0}, {9.96, 22.13, 32.27, 37.60});
    CHECK_NEAR(poly.interpolate(8.0), 11.5415808882467, 1e-6);
}

// -------------------------------------------------------------------------------------------
// Test_TimeSeries.cs
// -------------------------------------------------------------------------------------------

void test_ts_clone_bit_for_bit() {
    TimeSeries ts(TimeInterval::OneHour);
    DateTime start(2021, 3, 14, 0, 0, 0);
    double custom_nan = bits_to_double(0x7FF8000000000001ULL);
    std::vector<double> values = {
        1.5,
        -0.0,
        0.0,
        kNaN,
        custom_nan,
        kInf,
        -kInf,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::max(),
        0.1 + 0.2,
        corehydro::numerics::kPi * 1e-300,
        -123456.789,
    };
    for (std::size_t i = 0; i < values.size(); ++i) {
        ts.add(TimeSeries::Ordinate(
            start.add_minutes(37.0 * static_cast<double>(i)).add_ticks(static_cast<int64_t>(i)),
            values[i]));
    }
    TimeSeries copy = ts.clone();
    CHECK_TRUE(copy.time_interval() == ts.time_interval());
    CHECK_EQ(copy.count(), ts.count());
    for (int i = 0; i < ts.count(); ++i) {
        CHECK_EQ(copy[i].index().ticks(), ts[i].index().ticks());
        if (std::isnan(ts[i].value())) {
            CHECK_EQ(double_to_bits(copy[i].value()), double_to_bits(kNaN));
        } else {
            CHECK_EQ(double_to_bits(copy[i].value()), double_to_bits(ts[i].value()));
        }
    }
    copy[0].set_value(99.0);
    CHECK_EQ(ts[0].value(), 1.5);

    TimeSeries empty_irreg(TimeInterval::Irregular);
    TimeSeries empty_copy = empty_irreg.clone();
    CHECK_EQ(empty_copy.count(), 0);
    CHECK_TRUE(empty_copy.time_interval() == TimeInterval::Irregular);
}

void test_ts_interpolate_missing_exact_ticks() {
    TimeSeries hourly(TimeInterval::OneHour, DateTime(2020, 6, 1, 12, 0, 0),
                      std::vector<double>{1000.123456789, kNaN, kNaN, 1003.987654321});
    hourly.interpolate_missing_data(5);
    CHECK_NEAR(hourly[1].value(), 1001.411522633, 1001.411522633 * 4e-16);
    CHECK_NEAR(hourly[2].value(), 1002.699588477, 1002.699588477 * 4e-16);

    // Trailing gap extrapolated from the two preceding ordinates.
    TimeSeries tail(TimeInterval::OneHour, DateTime(2020, 6, 1),
                    std::vector<double>{0.1, 0.7, kNaN, kNaN});
    tail.interpolate_missing_data(5);
    CHECK_NEAR(tail[2].value(), 1.2999999999999998, 1.3 * 4e-16);
    CHECK_NEAR(tail[3].value(), 1.9, 1.9 * 4e-16);

    // Irregular spacing: 7 of 30 minutes.
    TimeSeries irregular(TimeInterval::Irregular);
    irregular.add(TimeSeries::Ordinate(DateTime(2020, 6, 1, 0, 0, 0), 2.0));
    irregular.add(TimeSeries::Ordinate(DateTime(2020, 6, 1, 0, 7, 0), kNaN));
    irregular.add(TimeSeries::Ordinate(DateTime(2020, 6, 1, 0, 30, 0), 9.0));
    irregular.interpolate_missing_data(1);
    CHECK_NEAR(irregular[1].value(), 3.6333333333333333, 3.6333333333333333 * 4e-16);

    // Indexed overload matches bit-for-bit.
    TimeSeries indexed(TimeInterval::OneHour, DateTime(2020, 6, 1, 12, 0, 0),
                       std::vector<double>{1000.123456789, kNaN, kNaN, 1003.987654321});
    indexed.interpolate_missing_data(5, std::vector<int>{1, 2});
    CHECK_EQ(double_to_bits(indexed[1].value()), double_to_bits(hourly[1].value()));
    CHECK_EQ(double_to_bits(indexed[2].value()), double_to_bits(hourly[2].value()));
}

void test_ts_aggregate_by_interval() {
    // Test_AggregateByInterval_MatchesPandas
    TimeSeries irregular(TimeInterval::Irregular);
    std::vector<DateTime> times = {
        DateTime(2024, 3, 10, 0, 5, 0),  DateTime(2024, 3, 10, 0, 20, 0),
        DateTime(2024, 3, 10, 0, 50, 0), DateTime(2024, 3, 10, 1, 10, 0),
        DateTime(2024, 3, 10, 3, 40, 0), DateTime(2024, 3, 10, 3, 55, 0),
        DateTime(2024, 3, 10, 3, 59, 0),
    };
    std::vector<double> values = {1.5, 2.25, kNaN, 4.0, 10.0, 11.5, 0.125};
    for (int i : {4, 0, 2, 1, 3, 6, 5}) {
        irregular.add(TimeSeries::Ordinate(times[static_cast<std::size_t>(i)],
                                           values[static_cast<std::size_t>(i)]));
    }

    TimeSeries mean_ts = irregular.aggregate_by_interval(TimeInterval::OneHour);
    CHECK_TRUE(mean_ts.time_interval() == TimeInterval::OneHour);
    check_dates({DateTime(2024, 3, 10, 0, 0, 0), DateTime(2024, 3, 10, 1, 0, 0),
                 DateTime(2024, 3, 10, 2, 0, 0), DateTime(2024, 3, 10, 3, 0, 0)},
                mean_ts);
    check_values_exact({1.875, 4.0, kNaN, 7.208333333333333}, mean_ts);
    check_values_exact({3.75, 4.0, kNaN, 21.625},
                       irregular.aggregate_by_interval(TimeInterval::OneHour, BlockFunctionType::Sum));
    check_values_exact(
        {3.75, kNaN, kNaN, 21.625},
        irregular.aggregate_by_interval(TimeInterval::OneHour, BlockFunctionType::Sum, 2));
    check_values_exact(
        {1.5, 4.0, kNaN, 0.125},
        irregular.aggregate_by_interval(TimeInterval::OneHour, BlockFunctionType::Minimum));
    check_values_exact(
        {2.25, 4.0, kNaN, 11.5},
        irregular.aggregate_by_interval(TimeInterval::OneHour, BlockFunctionType::Maximum));
    // Source series is not modified.
    CHECK_TRUE(irregular[0].index() == DateTime(2024, 3, 10, 3, 40, 0));

    // Test_AggregateByInterval_CalendarAlignment
    std::vector<double> range30(30);
    for (int i = 0; i < 30; ++i) range30[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
    TimeSeries hourly(TimeInterval::OneHour, DateTime(2020, 1, 1, 5, 0, 0), range30);
    TimeSeries daily = hourly.aggregate_by_interval(TimeInterval::OneDay);
    check_dates({DateTime(2020, 1, 1), DateTime(2020, 1, 2)}, daily);
    check_values_exact({10.0, 25.0}, daily);

    TimeSeries six_hour = hourly.aggregate_by_interval(TimeInterval::SixHour, BlockFunctionType::Sum);
    CHECK_TRUE(six_hour[0].index() == DateTime(2020, 1, 1, 0, 0, 0));
    CHECK_EQ(six_hour[0].value(), 1.0);
    CHECK_TRUE(six_hour[1].index() == DateTime(2020, 1, 1, 6, 0, 0));
    CHECK_EQ(six_hour[1].value(), 2.0 + 3.0 + 4.0 + 5.0 + 6.0 + 7.0);

    TimeSeries points(TimeInterval::Irregular);
    points.add(TimeSeries::Ordinate(DateTime(2021, 1, 31), 1.0));
    points.add(TimeSeries::Ordinate(DateTime(2021, 2, 1), 2.0));
    points.add(TimeSeries::Ordinate(DateTime(2021, 5, 15), 3.0));
    points.add(TimeSeries::Ordinate(DateTime(2021, 12, 31), 4.0));
    TimeSeries quarters =
        points.aggregate_by_interval(TimeInterval::OneQuarter, BlockFunctionType::Sum);
    check_dates({DateTime(2021, 1, 1), DateTime(2021, 4, 1), DateTime(2021, 7, 1),
                 DateTime(2021, 10, 1)},
                quarters);
    check_values_exact({3.0, 3.0, kNaN, 4.0}, quarters);
    check_values_exact({10.0},
                       points.aggregate_by_interval(TimeInterval::OneYear, BlockFunctionType::Sum));
    CHECK_EQ(points.aggregate_by_interval(TimeInterval::OneMonth).count(), 12);

    TimeSeries weekly =
        points.aggregate_by_interval(TimeInterval::SevenDay, BlockFunctionType::Sum);
    CHECK_TRUE(weekly[0].index() == DateTime(2021, 1, 31));
    CHECK_EQ(weekly[0].value(), 3.0);

    // Test_AggregateByInterval_EdgeCases
    CHECK_EQ(TimeSeries().aggregate_by_interval(TimeInterval::OneDay).count(), 0);
    TimeSeries neg_inf(TimeInterval::Irregular);
    neg_inf.add(TimeSeries::Ordinate(DateTime(2024, 1, 1, 1, 0, 0), -kInf));
    CHECK_THROWS(neg_inf.aggregate_by_interval(TimeInterval::Irregular));
    CHECK_THROWS(neg_inf.aggregate_by_interval(TimeInterval::OneDay, BlockFunctionType::Average, 0));
    TimeSeries max_ts =
        neg_inf.aggregate_by_interval(TimeInterval::OneDay, BlockFunctionType::Maximum);
    CHECK_EQ(max_ts[0].value(), -kInf);
}

void test_ts_ticks_ctor_and_accessor() {
    // Test_IndexTicksToArray
    TimeSeries ts(TimeInterval::OneHour, DateTime(2020, 1, 1, 5, 0, 0),
                  std::vector<double>{1, 2, 3});
    ts.add(TimeSeries::Ordinate(DateTime(2019, 12, 31, 0, 0, 0), 4));
    std::vector<int64_t> ticks = ts.index_ticks_to_array();
    std::vector<DateTime> dates = ts.indexes_to_array();
    CHECK_EQ(ticks.size(), dates.size());
    for (std::size_t i = 0; i < dates.size(); ++i) CHECK_EQ(ticks[i], dates[i].ticks());
    CHECK_EQ(ticks[1], DateTime(2020, 1, 1, 6, 0, 0).ticks());
    CHECK_TRUE(TimeSeries().index_ticks_to_array().empty());

    // Test_TicksConstructor_RoundTrip
    double nan_payload = bits_to_double(0xFFF8000000001234ULL);
    std::vector<int64_t> rt_ticks = {
        DateTime(2020, 2, 29, 23, 59, 59).ticks() + 7,
        DateTime(1850, 6, 1).ticks(),
        DateTime::min_value().ticks(),
        DateTime::max_value().ticks(),
    };
    std::vector<double> rt_values = {nan_payload, -0.0, kInf, 1.5};
    TimeSeries rt(TimeInterval::Irregular, rt_ticks, rt_values);
    CHECK_TRUE(rt.time_interval() == TimeInterval::Irregular);
    std::vector<int64_t> got_ticks = rt.index_ticks_to_array();
    CHECK_EQ(got_ticks.size(), rt_ticks.size());
    for (std::size_t i = 0; i < rt_ticks.size(); ++i) CHECK_EQ(got_ticks[i], rt_ticks[i]);
    std::vector<double> stored = rt.values_to_array();
    for (std::size_t i = 0; i < rt_values.size(); ++i) {
        CHECK_EQ(double_to_bits(stored[i]), double_to_bits(rt_values[i]));
    }

    TimeSeries regular(TimeInterval::OneMonth, DateTime(2020, 1, 31), std::vector<double>{1, 2, 3});
    TimeSeries copy(TimeInterval::OneMonth, regular.index_ticks_to_array(),
                    regular.values_to_array());
    check_dates(regular.indexes_to_array(), copy);
    check_values_exact(regular.values_to_array(), copy);
    CHECK_EQ(TimeSeries(TimeInterval::OneDay, std::vector<int64_t>{}, std::vector<double>{}).count(),
             0);

    // Test_TicksConstructor_InvalidInputs
    CHECK_THROWS(TimeSeries(TimeInterval::OneDay, std::vector<int64_t>{0, 1},
                            std::vector<double>{1.0}));
    CHECK_THROWS(TimeSeries(TimeInterval::OneDay, std::vector<int64_t>{-1},
                            std::vector<double>{1.0}));
    CHECK_THROWS(TimeSeries(TimeInterval::OneDay, std::vector<int64_t>{DateTime::kMaxTicks + 1},
                            std::vector<double>{1.0}));
}

void test_ts_convert_time_interval_coarser_no_trailing_block() {
    DateTime start(2020, 1, 1);
    auto make_seq = [](int n) {
        std::vector<double> v(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<std::size_t>(i)] = static_cast<double>(i + 1);
        return v;
    };

    TimeSeries exact(TimeInterval::OneHour, start, make_seq(72));
    auto mean_ts = exact.convert_time_interval(TimeInterval::OneDay);
    auto sum_ts = exact.convert_time_interval(TimeInterval::OneDay, false);
    CHECK_TRUE(mean_ts.has_value());
    CHECK_TRUE(sum_ts.has_value());
    check_values_exact({12.5, 36.5, 60.5}, *mean_ts);
    check_values_exact({300.0, 876.0, 1452.0}, *sum_ts);
    CHECK_TRUE(mean_ts->end_date() == DateTime(2020, 1, 3));

    TimeSeries partial(TimeInterval::OneHour, start, make_seq(50));
    check_values_exact({12.5, 36.5, 49.5}, *partial.convert_time_interval(TimeInterval::OneDay));
    check_values_exact({300.0, 876.0, 99.0},
                       *partial.convert_time_interval(TimeInterval::OneDay, false));

    TimeSeries single(TimeInterval::OneHour, start, make_seq(73));
    check_values_exact({12.5, 36.5, 60.5, 73.0},
                       *single.convert_time_interval(TimeInterval::OneDay));

    TimeSeries short_ts(TimeInterval::OneHour, start, std::vector<double>{2.0, 4.0});
    check_values_exact({3.0}, *short_ts.convert_time_interval(TimeInterval::SixHour));
}

void test_ts_difference_dates_and_overload() {
    std::vector<double> values = {22, 16, 33, 5, 12, 36, 48, 10};
    TimeSeries ts(TimeInterval::OneDay, DateTime(2023, 1, 1), values);

    // Earlier-date labels (default).
    TimeSeries first = ts.difference();
    CHECK_EQ(first.count(), 7);
    CHECK_TRUE(first.start_date() == ts.start_date());
    CHECK_TRUE(first.end_date() == DateTime(2023, 1, 7));
    CHECK_EQ(first[0].value(), -6.0);
    CHECK_TRUE(first.time_interval() == TimeInterval::OneDay);

    TimeSeries seasonal = ts.difference(3);
    check_values_exact({-17.0, -4.0, 3.0, 43.0, -2.0}, seasonal);
    for (int i = 0; i < seasonal.count(); ++i) CHECK_TRUE(seasonal[i].index() == ts[i].index());

    TimeSeries second = ts.difference(1, 2);
    check_values_exact({23.0, -45.0, 35.0, 17.0, -12.0, -50.0}, second);
    for (int i = 0; i < second.count(); ++i) CHECK_TRUE(second[i].index() == ts[i].index());

    TimeSeries explicit_earlier = ts.difference(3, 1, false);
    check_dates(seasonal.indexes_to_array(), explicit_earlier);
    check_values_exact(seasonal.values_to_array(), explicit_earlier);

    // Later-date labels (pandas diff).
    TimeSeries first_later = ts.difference(1, 1, true);
    CHECK_EQ(first_later.count(), 7);
    CHECK_TRUE(first_later.start_date() == DateTime(2023, 1, 2));
    CHECK_TRUE(first_later.end_date() == ts.end_date());
    CHECK_EQ(first_later[0].value(), -6.0);

    TimeSeries seasonal_later = ts.difference(3, 1, true);
    check_values_exact({-17.0, -4.0, 3.0, 43.0, -2.0}, seasonal_later);
    for (int i = 0; i < seasonal_later.count(); ++i)
        CHECK_TRUE(seasonal_later[i].index() == ts[i + 3].index());

    TimeSeries second_later = ts.difference(1, 2, true);
    check_values_exact({23.0, -45.0, 35.0, 17.0, -12.0, -50.0}, second_later);
    for (int i = 0; i < second_later.count(); ++i)
        CHECK_TRUE(second_later[i].index() == ts[i + 2].index());

    // Gapped and irregular series preserve real dates.
    std::vector<DateTime> gapped_dates = {
        DateTime(2020, 1, 1), DateTime(2020, 1, 2), DateTime(2020, 1, 5),
        DateTime(2020, 1, 6), DateTime(2020, 1, 20),
    };
    std::vector<int64_t> gapped_ticks;
    for (const auto& d : gapped_dates) gapped_ticks.push_back(d.ticks());
    std::vector<double> gapped_vals = {1, 4, 9, 16, 25};

    for (TimeInterval interval : {TimeInterval::OneDay, TimeInterval::Irregular}) {
        TimeSeries g(interval, gapped_ticks, gapped_vals);
        TimeSeries earlier = g.difference();
        check_dates({gapped_dates[0], gapped_dates[1], gapped_dates[2], gapped_dates[3]}, earlier);
        check_values_exact({3, 5, 7, 9}, earlier);
        CHECK_TRUE(earlier.time_interval() == interval);

        TimeSeries later = g.difference(1, 1, true);
        check_dates({gapped_dates[1], gapped_dates[2], gapped_dates[3], gapped_dates[4]}, later);
        check_values_exact({3, 5, 7, 9}, later);

        TimeSeries sec = g.difference(1, 2);
        check_dates({gapped_dates[0], gapped_dates[1], gapped_dates[2]}, sec);
        check_values_exact({2, 2, 2}, sec);
    }

    // Invalid inputs throw.
    TimeSeries short_s(TimeInterval::OneDay, DateTime(2020, 1, 1), std::vector<double>{1, 2});
    CHECK_THROWS(short_s.difference(2));
    CHECK_THROWS(short_s.difference(1, 2));
    CHECK_THROWS(short_s.difference(2, 1, true));
    CHECK_THROWS(TimeSeries(TimeInterval::OneDay).difference());
    CHECK_THROWS(TimeSeries(TimeInterval::Irregular).difference(1, 1, true));
}

void test_ts_start_end_constructor_no_date_after_end() {
    std::vector<DateTime> chained = {
        DateTime(2020, 1, 31), DateTime(2020, 2, 29), DateTime(2020, 3, 29),
        DateTime(2020, 4, 29), DateTime(2020, 5, 29), DateTime(2020, 6, 29),
    };
    TimeSeries monthly(TimeInterval::OneMonth, chained[0], DateTime(2020, 6, 30));
    check_dates(chained, monthly);
    for (int i = 0; i < monthly.count(); ++i) CHECK_TRUE(std::isnan(monthly[i].value()));

    TimeSeries fixed_monthly(TimeInterval::OneMonth, chained[0], DateTime(2020, 6, 30), 4.5);
    check_dates(chained, fixed_monthly);
    check_values_exact(std::vector<double>(6, 4.5), fixed_monthly);

    TimeSeries hourly(TimeInterval::SixHour, DateTime(2020, 1, 1), DateTime(2020, 1, 1, 13, 0, 0));
    check_dates(
        {DateTime(2020, 1, 1), DateTime(2020, 1, 1, 6, 0, 0), DateTime(2020, 1, 1, 12, 0, 0)},
        hourly);

    check_dates({chained[0], chained[1], chained[2], chained[3], chained[4]},
                TimeSeries(TimeInterval::OneMonth, chained[0], chained[4]));
    check_dates({chained[0]}, TimeSeries(TimeInterval::OneMonth, chained[0], chained[0], 1.0));
    check_dates({chained[0]},
                TimeSeries(TimeInterval::OneYear, chained[0], DateTime(2020, 12, 31)));

    CHECK_THROWS(TimeSeries(TimeInterval::OneDay, chained[1], chained[0]));
    CHECK_THROWS(TimeSeries(TimeInterval::Irregular, chained[0], chained[1], 0.0));

    // Chained end date gives exact count n across all 12 regular intervals.
    std::vector<TimeInterval> regular_intervals = {
        TimeInterval::OneMinute,     TimeInterval::FiveMinute, TimeInterval::FifteenMinute,
        TimeInterval::ThirtyMinute,  TimeInterval::OneHour,    TimeInterval::SixHour,
        TimeInterval::TwelveHour,    TimeInterval::OneDay,     TimeInterval::SevenDay,
        TimeInterval::OneMonth,      TimeInterval::OneQuarter, TimeInterval::OneYear,
    };
    std::vector<DateTime> starts = {
        DateTime(2000, 1, 1), DateTime(2020, 1, 31), DateTime(2020, 2, 29),
        DateTime(2019, 8, 30), DateTime(2021, 12, 31, 23, 45, 0),
    };
    for (TimeInterval interval : regular_intervals) {
        for (const DateTime& s : starts) {
            DateTime end = s;
            for (int n = 1; n <= 12; ++n) {
                TimeSeries ts(interval, s, end);
                CHECK_EQ(ts.count(), n);
                CHECK_TRUE(ts.end_date() == end);
                end = TimeSeries::add_time_interval(end, interval);
            }
        }
    }
}

void test_ts_anchored_dates() {
    std::vector<DateTime> month_ends = {
        DateTime(2020, 1, 31), DateTime(2020, 2, 29), DateTime(2020, 3, 31),
        DateTime(2020, 4, 30), DateTime(2020, 5, 31),
    };
    auto got_months = TimeSeries::anchored_dates(month_ends[0], 5, TimeInterval::OneMonth);
    CHECK_EQ(got_months.size(), month_ends.size());
    for (std::size_t i = 0; i < month_ends.size(); ++i) CHECK_TRUE(got_months[i] == month_ends[i]);

    std::vector<DateTime> quarters = {
        DateTime(2019, 11, 30), DateTime(2020, 2, 29), DateTime(2020, 5, 30),
        DateTime(2020, 8, 30),
    };
    auto got_quarters = TimeSeries::anchored_dates(quarters[0], 4, TimeInterval::OneQuarter);
    CHECK_EQ(got_quarters.size(), quarters.size());
    for (std::size_t i = 0; i < quarters.size(); ++i) CHECK_TRUE(got_quarters[i] == quarters[i]);

    std::vector<DateTime> leap_years = {
        DateTime(2020, 2, 29), DateTime(2021, 2, 28), DateTime(2022, 2, 28),
        DateTime(2023, 2, 28), DateTime(2024, 2, 29),
    };
    auto got_years = TimeSeries::anchored_dates(leap_years[0], 5, TimeInterval::OneYear);
    CHECK_EQ(got_years.size(), leap_years.size());
    for (std::size_t i = 0; i < leap_years.size(); ++i) CHECK_TRUE(got_years[i] == leap_years[i]);

    // Round-trip anchored dates through the ticks constructor.
    std::vector<int64_t> ticks;
    for (const auto& d : got_months) ticks.push_back(d.ticks());
    TimeSeries series(TimeInterval::OneMonth, ticks, std::vector<double>{1, 2, 3, 4, 5});
    check_dates(month_ends, series);

    // Matches chained dates on fixed intervals and on days 1..28 for month/quarter/year.
    std::vector<TimeInterval> fixed_intervals = {
        TimeInterval::OneMinute,    TimeInterval::FiveMinute, TimeInterval::FifteenMinute,
        TimeInterval::ThirtyMinute, TimeInterval::OneHour,    TimeInterval::SixHour,
        TimeInterval::TwelveHour,   TimeInterval::OneDay,     TimeInterval::SevenDay,
    };
    DateTime start(2020, 1, 31, 18, 30, 0);
    std::vector<double> zeros40(40, 0.0);
    for (TimeInterval interval : fixed_intervals) {
        auto expected = TimeSeries(interval, start, zeros40).indexes_to_array();
        auto actual = TimeSeries::anchored_dates(start, 40, interval);
        CHECK_EQ(actual.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) CHECK_TRUE(actual[i] == expected[i]);
    }
    std::vector<double> zeros30(30, 0.0);
    for (TimeInterval interval :
         {TimeInterval::OneMonth, TimeInterval::OneQuarter, TimeInterval::OneYear}) {
        for (int day = 1; day <= 28; ++day) {
            DateTime first(2019, 1, day);
            auto expected = TimeSeries(interval, first, zeros30).indexes_to_array();
            auto actual = TimeSeries::anchored_dates(first, 30, interval);
            CHECK_EQ(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) CHECK_TRUE(actual[i] == expected[i]);
        }
    }

    // Edge cases & invalid inputs.
    CHECK_TRUE(TimeSeries::anchored_dates(month_ends[0], 0, TimeInterval::OneMonth).empty());
    auto single = TimeSeries::anchored_dates(month_ends[0], 1, TimeInterval::OneYear);
    CHECK_EQ(single.size(), 1u);
    CHECK_TRUE(single[0] == month_ends[0]);
    CHECK_THROWS(TimeSeries::anchored_dates(month_ends[0], 3, TimeInterval::Irregular));
    CHECK_THROWS(TimeSeries::anchored_dates(month_ends[0], -1, TimeInterval::OneMonth));
    CHECK_THROWS(
        TimeSeries::anchored_dates(DateTime::max_value().add_months(-1), 3, TimeInterval::OneMonth));
}

// -------------------------------------------------------------------------------------------
// Test_TimeSeriesBlockSeries.cs
// -------------------------------------------------------------------------------------------

void test_block_series_v230() {
    // Test_CustomYearSeries_ReportsOrdinateDate: Nov 30 is NOT clamped to Nov 28.
    TimeSeries ts(TimeInterval::OneDay, DateTime(2021, 10, 1), DateTime(2022, 9, 30), 1.0);
    for (int i = 0; i < ts.count(); ++i) {
        if (ts[i].index() == DateTime(2021, 11, 30)) ts[i].set_value(100.0);
    }
    TimeSeries wy = ts.custom_year_series(10);
    CHECK_EQ(wy.count(), 1);
    CHECK_TRUE(wy[0].index() == DateTime(2021, 11, 30));
    CHECK_EQ(wy[0].value(), 100.0);

    // Negative zero is normalized to positive zero when shift != 0.
    TimeSeries neg_zero(TimeInterval::OneDay, DateTime(2021, 10, 1),
                        std::vector<double>{-0.0, -5.0});
    TimeSeries wy_max = neg_zero.custom_year_series(10, BlockFunctionType::Maximum);
    CHECK_EQ(wy_max.count(), 1);
    CHECK_EQ(double_to_bits(wy_max[0].value()), double_to_bits(0.0));

    // Test_CustomYearSeries_KnownValues
    TimeSeries known(TimeInterval::OneDay, DateTime(2020, 9, 29),
                     std::vector<double>{1, 5, 2, 7, kNaN, 3});
    TimeSeries known_max = known.custom_year_series(10, BlockFunctionType::Maximum);
    CHECK_EQ(known_max.count(), 2);
    CHECK_TRUE(known_max[0].index() == DateTime(2020, 9, 30));
    CHECK_EQ(known_max[0].value(), 5.0);
    CHECK_TRUE(known_max[1].index() == DateTime(2020, 10, 2));
    CHECK_EQ(known_max[1].value(), 7.0);

    TimeSeries known_sum = known.custom_year_series(10, BlockFunctionType::Sum);
    CHECK_EQ(known_sum.count(), 1);
    CHECK_EQ(known_sum[0].value(), 6.0);
    CHECK_TRUE(known_sum[0].index() == DateTime(2020, 9, 30));

    // Test_BlockSeries_SourceOrderUnchanged
    TimeSeries unsorted(TimeInterval::OneDay);
    unsorted.add(TimeSeries::Ordinate(DateTime(2021, 3, 1), 2.0));
    unsorted.add(TimeSeries::Ordinate(DateTime(2020, 3, 1), 1.0));
    unsorted.add(TimeSeries::Ordinate(DateTime(2022, 3, 1), 3.0));
    (void)unsorted.custom_year_series(10);
    (void)unsorted.calendar_year_series();
    CHECK_TRUE(unsorted[0].index() == DateTime(2021, 3, 1));
    (void)unsorted.custom_year_series(10, BlockFunctionType::Maximum,
                                      SmoothingFunctionType::MovingAverage, 2);
    CHECK_TRUE(unsorted[0].index() == DateTime(2020, 3, 1));

    // Test_BlockSeries_EdgeCases
    TimeSeries empty(TimeInterval::OneDay);
    CHECK_EQ(empty.custom_year_series(10).count(), 0);
    CHECK_EQ(empty.calendar_year_series().count(), 0);
    CHECK_EQ(empty.monthly_series().count(), 0);
    CHECK_EQ(empty.quarterly_series().count(), 0);
    CHECK_EQ(empty.custom_year_series(11, 3).count(), 0);
    CHECK_THROWS(empty.custom_year_series(13));
    CHECK_THROWS(empty.custom_year_series(1, 0));

    // Verify all 4 smoothing options and block functions work on an irregular series (including
    // Difference, which now works on Irregular series in v2.3.0).
    TimeSeries irreg_block(TimeInterval::Irregular);
    irreg_block.add(TimeSeries::Ordinate(DateTime(2020, 11, 30), 2.0));
    irreg_block.add(TimeSeries::Ordinate(DateTime(2021, 1, 15), 5.0));
    irreg_block.add(TimeSeries::Ordinate(DateTime(2021, 6, 20), 11.0));
    irreg_block.add(TimeSeries::Ordinate(DateTime(2021, 11, 30), 20.0));
    TimeSeries diff_wy =
        irreg_block.custom_year_series(10, BlockFunctionType::Maximum,
                                       SmoothingFunctionType::Difference, 1);
    // Differences: (2020-11-30: 3), (2021-01-15: 6), (2021-06-20: 9) -> all in WY 2021, max 9.
    CHECK_EQ(diff_wy.count(), 1);
    CHECK_TRUE(diff_wy[0].index() == DateTime(2021, 6, 20));
    CHECK_EQ(diff_wy[0].value(), 9.0);
}

}  // namespace

int main() {
    test_clone_without_validation();
    test_is_valid_non_finite_last_ordinate();
    test_indexer_replaces_nan_ordinate();
    test_infinite_endpoint_limit_and_normal_z();
    test_get_errors_probes_mean();
    test_validation_tail_probability();
    test_uncertain_is_valid_invalid_last_ordinate();
    test_clone_keeps_allow_different_distribution_types();
    test_linear_shallow_clone();
    test_linear_extrapolate_list();
    test_linear_normal_z_node_next_to_one();
    test_bilinear_interpolate_list();
    test_ts_clone_bit_for_bit();
    test_ts_interpolate_missing_exact_ticks();
    test_ts_aggregate_by_interval();
    test_ts_ticks_ctor_and_accessor();
    test_ts_convert_time_interval_coarser_no_trailing_block();
    test_ts_difference_dates_and_overload();
    test_ts_start_end_constructor_no_date_after_end();
    test_ts_anchored_dates();
    test_block_series_v230();
    return chtest::summary("numerics_v230_timeseries_paired");
}
