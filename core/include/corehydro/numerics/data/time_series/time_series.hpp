// ported from: Numerics/Data/Time Series/TimeSeries.cs @ f97fb00
//
// The Numerics `TimeSeries : Series<DateTime, double>` container.
//
// P2 shipped a THIN adapter over this file -- only the surface the ported ModelBase families
// consume, indexed by a plain integer offset because no consumer did calendar arithmetic. P6
// replaces that adapter with the real container and the real index type. The index swap was
// verified value-neutral on its own before any container method landed: the whole ctest suite,
// the fixture runner, testthat, pytest and the dotnet oracle gate all reproduced unchanged.
//
// Index representation. The C# ordinate index is `DateTime` and so is this one
// (`numerics/data/time_series/support/date_time.hpp`, a corehydro addition standing in for the
// BCL type). The adapter's `+1` integer walk is gone: the date-filling constructors advance by
// `add_time_interval`, which is real calendar arithmetic, exactly as C# does.
//
// Deliberately NOT ported (project-wide severances, each recorded here rather than silently
// dropped): the `XElement` constructor and `ToXElement` (XML persistence is severed repo-wide,
// so `clone()` deep-copies instead of round-tripping through XML -- see the note on `clone()`),
// `INotifyPropertyChanged` / `CollectionChanged` (inert in the `Series` base), and
// `Support/TimeSeriesDownload.cs` (network gauge retrieval; R and Python users have far better
// HTTP tooling natively).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "corehydro/numerics/data/hypothesis_tests.hpp"
#include "corehydro/numerics/data/interpolation/linear.hpp"
#include "corehydro/numerics/data/plotting_positions.hpp"
#include "corehydro/numerics/data/series_ordinate.hpp"
#include "corehydro/numerics/data/time_series/support/block_function_type.hpp"
#include "corehydro/numerics/data/time_series/support/date_time.hpp"
#include "corehydro/numerics/data/time_series/support/list_sort_direction.hpp"
#include "corehydro/numerics/data/time_series/support/series.hpp"
#include "corehydro/numerics/data/time_series/support/smoothing_function_type.hpp"
#include "corehydro/numerics/data/time_series/support/time_interval.hpp"
#include "corehydro/numerics/machine_learning/supervised/k_nearest_neighbors.hpp"
#include "corehydro/numerics/math/fourier/fourier.hpp"
#include "corehydro/numerics/sampling/mersenne_twister.hpp"
#include "corehydro/numerics/utilities/dotnet_sort.hpp"
#include "corehydro/numerics/utilities/extension_methods.hpp"

namespace corehydro::numerics::data {

// A time-series: a collection of time-series ordinates. Mutable, mirroring the C# stateful
// binding API (the never-mutate rule is relaxed for these model/binding objects).
class TimeSeries : public Series<DateTime, double> {
   public:
    // The index type (C# `DateTime`).
    using IndexType = DateTime;
    using Ordinate = SeriesOrdinate<IndexType, double>;

    // Constructs an empty time-series (C# 32; the default interval is OneDay per the C#
    // `_timeInterval` field initializer).
    TimeSeries() = default;

    // Constructs an empty time-series with a specified time interval (C# 38-41).
    explicit TimeSeries(TimeInterval time_interval) : time_interval_(time_interval) {}

    // Constructs a time-series spanning [start_date, end_date] filled with NaN (C# 49-63).
    TimeSeries(TimeInterval time_interval, const DateTime& start_date, const DateTime& end_date)
        : TimeSeries(time_interval, start_date, end_date,
                     std::numeric_limits<double>::quiet_NaN()) {}

    // Constructs a time-series spanning [start_date, end_date] filled with a constant
    // (C# 87-102). Stops at the last stepped date on or before end_date so no ordinate falls
    // after end_date. The NaN-filling ctor above delegates here with NaN.
    TimeSeries(TimeInterval time_interval, const DateTime& start_date, const DateTime& end_date,
               double fixed_value)
        : time_interval_(time_interval) {
        if (time_interval == TimeInterval::Irregular)
            throw std::invalid_argument(
                "The time interval cannot be irregular with this constructor.");
        if (start_date > end_date)
            throw std::invalid_argument("Start date must be less than or equal to end date.");
        add(Ordinate(start_date, fixed_value));
        while (series_ordinates_.back().index() < end_date) {
            DateTime next = add_time_interval(series_ordinates_.back().index(), time_interval_);
            if (next > end_date) break;
            add(Ordinate(next, fixed_value));
        }
    }

    // Constructs a time-series from a start date and a list of data values (C# 110-122).
    TimeSeries(TimeInterval time_interval, const DateTime& start_date,
               const std::vector<double>& data)
        : time_interval_(time_interval) {
        if (time_interval == TimeInterval::Irregular)
            throw std::invalid_argument(
                "The time interval cannot be irregular with this constructor.");
        if (data.empty()) return;
        add(Ordinate(start_date, data[0]));
        for (std::size_t i = 1; i < data.size(); ++i)
            add(Ordinate(add_time_interval((*this)[static_cast<int>(i) - 1].index(),
                                           time_interval_),
                         data[i]));
    }

    // Constructs a time-series from ordinate dates given as ticks and their values (C# 139-155).
    // Any interval is accepted (including Irregular); ordinates are kept in the given order
    // without sorting or a regularity check, and values keep their exact bit patterns.
    TimeSeries(TimeInterval time_interval, const std::vector<int64_t>& ticks,
               const std::vector<double>& values)
        : time_interval_(time_interval) {
        if (ticks.size() != values.size())
            throw std::invalid_argument("The ticks and values must have the same length.");
        series_ordinates_.reserve(ticks.size());
        for (std::size_t i = 0; i < ticks.size(); ++i) {
            int64_t tick = ticks[i];
            if (tick < 0 || tick > DateTime::kMaxTicks)
                throw std::out_of_range("The tick count at index " + std::to_string(i) +
                                        " is outside the range of DateTime.");
            series_ordinates_.emplace_back(DateTime(tick), values[i]);
        }
    }

    // The base's ordinate-taking `add` would otherwise be hidden by the value-taking `add`
    // below (C# overloads `Add(SeriesOrdinate)` and `Add(double)` across the same boundary).
    using Series<DateTime, double>::add;

    // --- Properties. ---

    // The time interval (C# `TimeInterval` getter).
    TimeInterval time_interval() const { return time_interval_; }

    // Whether any value is missing (C# `HasMissingValues`).
    bool has_missing_values() const { return number_of_missing_values() > 0; }

    // The earliest / latest index (C# `StartDate` / `EndDate`: `Min`/`Max` over the ordinates,
    // or `default` when empty -- NOT the first and last ordinate, which differ on an unsorted
    // series).
    DateTime start_date() const {
        if (count() == 0) return DateTime();
        DateTime m = series_ordinates_.front().index();
        for (const auto& o : series_ordinates_)
            if (o.index() < m) m = o.index();
        return m;
    }

    DateTime end_date() const {
        if (count() == 0) return DateTime();
        DateTime m = series_ordinates_.front().index();
        for (const auto& o : series_ordinates_)
            if (o.index() > m) m = o.index();
        return m;
    }

    // --- Sorting (C# 176-202). ---

    // Sorts the ordinates by index (C# `SortByTime`). `List<T>.Sort(Comparison<T>)` is an
    // UNSTABLE introsort, and duplicate indexes are legal on an irregular series, so the tie
    // permutation is observable -- hence the ported .NET sort rather than `std::sort`.
    void sort_by_time(ListSortDirection order = ListSortDirection::Ascending) {
        if (order == ListSortDirection::Ascending) {
            utilities::dotnet_list_sort(series_ordinates_, [](const Ordinate& x, const Ordinate& y) {
                return x.index().compare_to(y.index());
            });
        } else {
            utilities::dotnet_list_sort(series_ordinates_, [](const Ordinate& x, const Ordinate& y) {
                return -1 * x.index().compare_to(y.index());
            });
        }
    }

    // Sorts the ordinates by value (C# `SortByValue`), through the same unstable introsort with
    // `double.CompareTo` semantics (NaN sorts below every number and equals itself).
    void sort_by_value(ListSortDirection order = ListSortDirection::Ascending) {
        if (order == ListSortDirection::Ascending) {
            utilities::dotnet_list_sort(series_ordinates_, [](const Ordinate& x, const Ordinate& y) {
                return utilities::compare_double(x.value(), y.value());
            });
        } else {
            utilities::dotnet_list_sort(series_ordinates_, [](const Ordinate& x, const Ordinate& y) {
                return -1 * utilities::compare_double(x.value(), y.value());
            });
        }
    }

    // --- The math region (C# 208-471). Every method mutates IN PLACE, and every one except
    // `log_transform` and `standardize` leaves a missing (NaN) value missing. The C# wraps each
    // body in SuppressCollectionChanged / RaiseCollectionChangedReset, which are inert here. ---

    // C# `Add(double)` / `Add(double, IList<int>)`.
    void add(double constant) {
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value((*this)[i].value() + constant);
    }
    void add(double constant, const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value((*this)[k].value() + constant);
        }
    }

    // C# `Subtract(double)` / `Subtract(double, IList<int>)`.
    void subtract(double constant) {
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value((*this)[i].value() - constant);
    }
    void subtract(double constant, const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value((*this)[k].value() - constant);
        }
    }

    // C# `Multiply(double)` / `Multiply(double, IList<int>)`.
    void multiply(double constant) {
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value((*this)[i].value() * constant);
    }
    void multiply(double constant, const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value((*this)[k].value() * constant);
        }
    }

    // C# `Divide(double)` / `Divide(double, IList<int>)`.
    void divide(double constant) {
        if (constant == 0) throw std::invalid_argument("Cannot divide by zero.");
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value((*this)[i].value() / constant);
    }
    void divide(double constant, const std::vector<int>& indexes) {
        if (constant == 0) throw std::invalid_argument("Cannot divide by zero.");
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value((*this)[k].value() / constant);
        }
    }

    // C# `AbsoluteValue()` / `AbsoluteValue(IList<int>)`.
    void absolute_value() {
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value(std::fabs((*this)[i].value()));
    }
    void absolute_value(const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value(std::fabs((*this)[k].value()));
        }
    }

    // C# `Exponentiate(double)` / `Exponentiate(double, IList<int>)`.
    void exponentiate(double power) {
        for (int i = 0; i <= count() - 1; ++i)
            if (!std::isnan((*this)[i].value()))
                (*this)[i].set_value(std::pow((*this)[i].value(), power));
    }
    void exponentiate(double power, const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && !std::isnan((*this)[k].value()))
                (*this)[k].set_value(std::pow((*this)[k].value(), power));
        }
    }

    // C# `LogTransform(double baseValue = 10)`. Unlike every other method in this region, a
    // non-positive or missing value is WRITTEN as NaN rather than left alone. C# calls
    // `Math.Log(x, baseValue)`, which is `Log(x) / Log(baseValue)` -- not `Log10` -- so the
    // division is transcribed rather than replaced with `std::log10`.
    void log_transform(double base_value = 10) {
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (v > 0 && !std::isnan(v))
                (*this)[i].set_value(std::log(v) / std::log(base_value));
            else
                (*this)[i].set_value(std::numeric_limits<double>::quiet_NaN());
        }
    }

    // C# `LogTransform(IList<int>, double baseValue = 10)`. Out-of-range indexes are skipped.
    void log_transform(const std::vector<int>& indexes, double base_value = 10) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (!in_range(k)) continue;
            if (in_range(k) && (*this)[k].value() > 0 && !std::isnan((*this)[k].value())) {
                (*this)[k].set_value(std::log((*this)[k].value()) / std::log(base_value));
            } else {
                (*this)[k].set_value(std::numeric_limits<double>::quiet_NaN());
            }
        }
    }

    // C# `Standardize()`. Uses the container's own NaN-skipping mean and standard deviation, and
    // does NOT skip missing values when writing -- a NaN propagates through the subtraction.
    void standardize() {
        double mean = mean_value();
        double std_dev = standard_deviation();
        if (std_dev == 0)
            throw std::runtime_error(
                "Standard deviation is zero, standardization cannot be performed.");
        for (int i = 0; i < count(); ++i)
            (*this)[i].set_value(((*this)[i].value() - mean) / std_dev);
    }

    // C# `Inverse()` / `Inverse(IList<int>)`: 1/x, with zero and NaN both becoming NaN. The
    // indexed overload skips out-of-range indexes.
    void inverse() {
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (v != 0 && !std::isnan(v))
                (*this)[i].set_value(1.0 / v);
            else if (v == 0 || std::isnan(v))
                (*this)[i].set_value(std::numeric_limits<double>::quiet_NaN());
        }
    }
    void inverse(const std::vector<int>& indexes) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (!in_range(k)) continue;
            if (in_range(k) && (*this)[k].value() != 0 && !std::isnan((*this)[k].value())) {
                (*this)[k].set_value(1.0 / (*this)[k].value());
            } else {
                if ((*this)[k].value() == 0 || std::isnan((*this)[k].value()))
                    (*this)[k].set_value(std::numeric_limits<double>::quiet_NaN());
            }
        }
    }

    // Returns the cumulative sum, treating missing values as zero while accumulating (C# 476).
    TimeSeries cumulative_sum() const {
        TimeSeries time_series(time_interval_);
        double sum = 0.0;
        for (int i = 0; i < count(); ++i) {
            if (!std::isnan((*this)[i].value())) sum += (*this)[i].value();
            time_series.add((*this)[i].clone());
            time_series.last().set_value(sum);
        }
        return time_series;
    }

    // --- Missing data (C# 521-704). ---

    // C# `NumberOfMissingValues`.
    int number_of_missing_values() const {
        int n = 0;
        for (const auto& o : series_ordinates_)
            if (std::isnan(o.value())) ++n;
        return n;
    }

    // C# `ReplaceMissingData(double)` / `ReplaceMissingData(IList<int>, double)`.
    void replace_missing_data(double value) {
        for (int i = 0; i < count(); ++i)
            if (std::isnan((*this)[i].value())) (*this)[i].set_value(value);
    }
    void replace_missing_data(const std::vector<int>& indexes, double value) {
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int k = indexes[i];
            if (in_range(k) && std::isnan((*this)[k].value())) (*this)[k].set_value(value);
        }
    }

    // Interpolates runs of missing values shorter than the limit (C# 655). Sorts by time first,
    // then interpolates linearly in time with exact int64_t tick differences (converted to double
    // only as differences). A trailing gap within the limit is extrapolated from the two
    // preceding ordinates.
    void interpolate_missing_data(int max_number_of_missing) {
        sort_by_time();
        for (int i = 1; i < count(); ++i) {
            if (std::isnan((*this)[i].value())) {
                int64_t x = (*this)[i].index().ticks();
                int64_t x1 = (*this)[i - 1].index().ticks();
                double y1 = (*this)[i - 1].value();
                int upper = i + max_number_of_missing;
                for (int j = i; j <= std::min(count() - 1, upper); ++j) {
                    if (!std::isnan((*this)[j].value())) {
                        int64_t x2 = (*this)[j].index().ticks();
                        double y2 = (*this)[j].value();
                        (*this)[i].set_value(y1 + static_cast<double>(x - x1) /
                                                      static_cast<double>(x2 - x1) * (y2 - y1));
                        break;
                    }
                    if (j == count() - 1 && i >= 2) {
                        x1 = (*this)[i - 2].index().ticks();
                        int64_t x2 = (*this)[i - 1].index().ticks();
                        y1 = (*this)[i - 2].value();
                        double y2 = (*this)[i - 1].value();
                        (*this)[i].set_value(y1 - static_cast<double>(x1 - x) * (y2 - y1) /
                                                      static_cast<double>(x2 - x1));
                    }
                }
            }
        }
    }

    // C# `InterpolateMissingData(int, IList<int>)` (C# 713). Same exact tick-difference
    // interpolation as the non-indexed overload, applied at the listed indexes only.
    void interpolate_missing_data(int max_number_of_missing, const std::vector<int>& indexes) {
        sort_by_time();
        for (std::size_t i = 0; i < indexes.size(); ++i) {
            int idx = indexes[i];
            if (idx >= 1 && idx < count() && std::isnan((*this)[idx].value())) {
                int64_t x = (*this)[idx].index().ticks();
                int64_t x1 = (*this)[idx - 1].index().ticks();
                double y1 = (*this)[idx - 1].value();
                int upper = idx + max_number_of_missing;
                for (int j = idx; j <= std::min(count() - 1, upper); ++j) {
                    if (!std::isnan((*this)[j].value())) {
                        int64_t x2 = (*this)[j].index().ticks();
                        double y2 = (*this)[j].value();
                        (*this)[idx].set_value(y1 + static_cast<double>(x - x1) /
                                                        static_cast<double>(x2 - x1) * (y2 - y1));
                        break;
                    }
                    if (j == count() - 1 && idx >= 2) {
                        x1 = (*this)[idx - 2].index().ticks();
                        int64_t x2 = (*this)[idx - 1].index().ticks();
                        y1 = (*this)[idx - 2].value();
                        double y2 = (*this)[idx - 1].value();
                        (*this)[idx].set_value(y1 - static_cast<double>(x1 - x) * (y2 - y1) /
                                                        static_cast<double>(x2 - x1));
                    }
                }
            }
        }
    }

    // Returns a new series covering every date in [start_date, end_date] at this interval,
    // taking each value from the source when a date matches and `value` otherwise (C# 676).
    static TimeSeries fill_missing_dates(const TimeSeries& time_series, const DateTime& start_date,
                                         const DateTime& end_date, double value = 0.0) {
        if (time_series.time_interval() == TimeInterval::Irregular)
            throw std::runtime_error("This method does not work with irregular data.");

        // C# builds a Dictionary<DateTime,int> and only ever looks up in it, so an ordered map
        // gives the same answer. A duplicated date keeps the LAST ordinate, as the C# does.
        std::map<DateTime, int> lookup;
        for (int i = 0; i < time_series.count(); ++i) lookup[time_series[i].index()] = i;

        TimeSeries result(time_series.time_interval());
        for (DateTime date = start_date; date <= end_date;
             date = add_time_interval(date, time_series.time_interval())) {
            auto it = lookup.find(date);
            if (it != lookup.end())
                result.add(Ordinate(date, time_series[it->second].value()));
            else
                result.add(Ordinate(date, value));
        }
        return result;
    }

    // --- Static interval arithmetic (C# 711-868). ---

    // Returns the date advanced by one time interval (C# `AddTimeInterval`). An unrecognized
    // interval -- only `Irregular` reaches the fall-through -- returns the date unchanged.
    static DateTime add_time_interval(const DateTime& time, TimeInterval time_interval) {
        switch (time_interval) {
            case TimeInterval::OneMinute: return time.add_minutes(1.0);
            case TimeInterval::FiveMinute: return time.add_minutes(5.0);
            case TimeInterval::FifteenMinute: return time.add_minutes(15.0);
            case TimeInterval::ThirtyMinute: return time.add_minutes(30.0);
            case TimeInterval::OneHour: return time.add_hours(1.0);
            case TimeInterval::SixHour: return time.add_hours(6.0);
            case TimeInterval::TwelveHour: return time.add_hours(12.0);
            case TimeInterval::OneDay: return time.add_days(1.0);
            case TimeInterval::SevenDay: return time.add_days(7.0);
            case TimeInterval::OneMonth: return time.add_months(1);
            case TimeInterval::OneQuarter: return time.add_months(3);
            case TimeInterval::OneYear: return time.add_years(1);
            default: return time;
        }
    }

    // Returns the date moved back by one time interval (C# `SubtractTimeInterval`).
    static DateTime subtract_time_interval(const DateTime& time, TimeInterval time_interval) {
        switch (time_interval) {
            case TimeInterval::OneMinute: return time.add_minutes(-1.0);
            case TimeInterval::FiveMinute: return time.add_minutes(-5.0);
            case TimeInterval::FifteenMinute: return time.add_minutes(-15.0);
            case TimeInterval::ThirtyMinute: return time.add_minutes(-30.0);
            case TimeInterval::OneHour: return time.add_hours(-1.0);
            case TimeInterval::SixHour: return time.add_hours(-6.0);
            case TimeInterval::TwelveHour: return time.add_hours(-12.0);
            case TimeInterval::OneDay: return time.add_days(-1.0);
            case TimeInterval::SevenDay: return time.add_days(-7.0);
            case TimeInterval::OneMonth: return time.add_months(-1);
            case TimeInterval::OneQuarter: return time.add_months(-3);
            case TimeInterval::OneYear: return time.add_years(-1);
            default: return time;
        }
    }

    // Returns a sequence of dates counting each month/quarter/year interval from `start_date`
    // (C# `AnchoredDates`, 972-1001). Fixed intervals step with `add_time_interval`.
    static std::vector<DateTime> anchored_dates(const DateTime& start_date, int count,
                                                TimeInterval time_interval) {
        if (time_interval == TimeInterval::Irregular)
            throw std::invalid_argument("The time interval cannot be irregular.");
        if (count < 0)
            throw std::out_of_range("The count must be non-negative.");

        std::vector<DateTime> dates(static_cast<std::size_t>(count));
        if (count == 0) return dates;
        dates[0] = start_date;
        for (int k = 1; k < count; ++k) {
            std::size_t uk = static_cast<std::size_t>(k);
            switch (time_interval) {
                case TimeInterval::OneMonth:
                    dates[uk] = start_date.add_months(k);
                    break;
                case TimeInterval::OneQuarter:
                    dates[uk] = start_date.add_months(3 * k);
                    break;
                case TimeInterval::OneYear:
                    dates[uk] = start_date.add_years(k);
                    break;
                default:
                    dates[uk] = add_time_interval(dates[uk - 1], time_interval);
                    break;
            }
        }
        return dates;
    }

    // The interval in hours (C# `TimeIntervalInHours`). Month, quarter, year and irregular
    // intervals have no fixed hour count and return NaN, as C# does.
    static double time_interval_in_hours(TimeInterval time_interval) {
        switch (time_interval) {
            case TimeInterval::OneMinute: return 1.0 / 60.0;
            case TimeInterval::FiveMinute: return 5.0 / 60.0;
            case TimeInterval::FifteenMinute: return 15.0 / 60.0;
            case TimeInterval::ThirtyMinute: return 30.0 / 60.0;
            case TimeInterval::OneHour: return 1.0;
            case TimeInterval::SixHour: return 6.0;
            case TimeInterval::TwelveHour: return 12.0;
            case TimeInterval::OneDay: return 24.0;
            case TimeInterval::SevenDay: return 24.0 * 7.0;
            default: return std::numeric_limits<double>::quiet_NaN();
        }
    }

    // --- Moving windows (C# 953-1028). ---

    // Returns the trailing moving average over `period` ordinates (C# 953). The running sum and
    // NaN count are maintained incrementally -- a value that leaves the window is subtracted back
    // out rather than the window being re-summed -- so the accumulation ORDER is oracle-visible.
    // `min_valid_count` defaults to `period` (strict: any missing value in a window gives NaN);
    // a smaller value averages over the observed entries only, matching pandas `min_periods`.
    // NOT const: C# calls `SortByTime()` on the RECEIVER, so a call leaves this series sorted.
    TimeSeries moving_average(int period, int min_valid_count = -1) {
        // C# writes `new ArgumentException(nameof(period), "The period must be less ...")`, which
        // passes the parameter NAME as the message and the message as the parameter name. The
        // intent is transcribed here; the argument swap is cosmetic and C#-specific.
        if (period >= count())
            throw std::invalid_argument(
                "The period must be less than the length of the time-series.");
        int min_count = min_valid_count < 0 ? period : min_valid_count;
        if (min_count < 1 || min_count > period)
            throw std::out_of_range("minValidCount must be between 1 and period.");
        sort_by_time();
        TimeSeries time_series(time_interval_);
        double sum = 0.0;
        int nan_count = 0;
        for (int i = 1; i <= count(); ++i) {
            double new_val = (*this)[i - 1].value();
            if (std::isnan(new_val))
                nan_count++;
            else
                sum += new_val;

            if (i > period) {
                double old_val = (*this)[i - period - 1].value();
                if (std::isnan(old_val))
                    nan_count--;
                else
                    sum -= old_val;
            }

            if (i >= period) {
                int valid_count = period - nan_count;
                double avg = valid_count >= min_count ? sum / valid_count
                                                      : std::numeric_limits<double>::quiet_NaN();
                time_series.add(Ordinate((*this)[i - 1].index(), avg));
            }
        }
        return time_series;
    }

    // Returns the trailing moving sum over `period` ordinates (C# 996), the same incremental
    // window as `moving_average` without the division. Under a relaxed `min_valid_count` the sum
    // is over the OBSERVED entries only -- no rescaling is applied. NOT const, for the same
    // receiver-sorting reason as `moving_average`.
    TimeSeries moving_sum(int period, int min_valid_count = -1) {
        if (period >= count())
            throw std::invalid_argument(
                "The period must be less than the length of the time-series.");
        int min_count = min_valid_count < 0 ? period : min_valid_count;
        if (min_count < 1 || min_count > period)
            throw std::out_of_range("minValidCount must be between 1 and period.");
        sort_by_time();
        TimeSeries time_series(time_interval_);
        double sum = 0.0;
        int nan_count = 0;
        for (int i = 1; i <= count(); ++i) {
            double new_val = (*this)[i - 1].value();
            if (std::isnan(new_val))
                nan_count++;
            else
                sum += new_val;

            if (i > period) {
                double old_val = (*this)[i - period - 1].value();
                if (std::isnan(old_val))
                    nan_count--;
                else
                    sum -= old_val;
            }

            if (i >= period) {
                int valid_count = period - nan_count;
                double output =
                    valid_count >= min_count ? sum : std::numeric_limits<double>::quiet_NaN();
                time_series.add(Ordinate((*this)[i - 1].index(), output));
            }
        }
        return time_series;
    }

    // --- Date shifting and clipping (C# 1129-1225). ---

    // Re-anchors the series at a new start date (C# 1129). On a REGULAR interval every later
    // ordinate is re-walked from the new start, so an irregularly spaced series stored under a
    // regular interval comes out evenly spaced; on `Irregular` only the first ordinate moves.
    void shift_all_dates(const DateTime& new_start_date) {
        if (count() == 0) return;
        (*this)[0].set_index(new_start_date);
        if (time_interval_ != TimeInterval::Irregular) {
            for (int i = 1; i < count(); ++i)
                (*this)[i].set_index(add_time_interval((*this)[i - 1].index(), time_interval_));
        }
    }

    // C# `ShiftDatesByDay` / `ShiftDatesByMonth` / `ShiftDatesByYear`: a NEW series with every
    // date moved, values unchanged. Each sorts the SOURCE by time first (a mutation of the
    // receiver in C#, mirrored here).
    TimeSeries shift_dates_by_day(int number_of_days) {
        sort_by_time();
        TimeSeries time_series(time_interval_);
        for (int i = 0; i < count(); ++i)
            time_series.add(Ordinate((*this)[i].index().add_days(number_of_days),
                                     (*this)[i].value()));
        return time_series;
    }

    TimeSeries shift_dates_by_month(int number_of_months) {
        sort_by_time();
        TimeSeries time_series(time_interval_);
        for (int i = 0; i < count(); ++i)
            time_series.add(Ordinate((*this)[i].index().add_months(number_of_months),
                                     (*this)[i].value()));
        return time_series;
    }

    TimeSeries shift_dates_by_year(int number_of_years) {
        sort_by_time();
        TimeSeries time_series(time_interval_);
        for (int i = 0; i < count(); ++i)
            time_series.add(Ordinate((*this)[i].index().add_years(number_of_years),
                                     (*this)[i].value()));
        return time_series;
    }

    // Returns the ordinates inside [start_date, end_date] (C# 1210). Both bounds must lie inside
    // the series' own span; C# raises ArgumentOutOfRangeException otherwise.
    TimeSeries clip_time_series(const DateTime& start_date_in, const DateTime& end_date_in) const {
        if (start_date_in < start_date())
            throw std::out_of_range(
                "The start date is earlier than the start date of the time-series.");
        if (end_date_in > end_date())
            throw std::out_of_range("The end date is later than the end date of the time-series.");
        TimeSeries time_series(time_interval_);
        for (int i = 0; i < count(); ++i)
            if ((*this)[i].index() >= start_date_in && (*this)[i].index() <= end_date_in)
                time_series.add((*this)[i].clone());
        return time_series;
    }

    // Converts the series to another time interval (C# 1403), returning nothing when either
    // interval has no fixed length in hours.
    //
    // Five branches, transcribed as written:
    //   - equal step sizes: a clone.
    //   - a SMALLER step, averaging: linear interpolation of the value at each new time.
    //   - a LARGER step, averaging: the mean over each block of `blockDuration` source ordinates,
    //     guarded by `t < count()` (v2.3.0) so no bogus trailing empty block is emitted.
    //   - a SMALLER step, cumulating: the containing block's value divided by the step ratio,
    //     located with `Linear::search` (the interpolater is built but only searched).
    //   - a LARGER step, cumulating: the sum over each block, guarded by `t < count()`.
    std::optional<TimeSeries> convert_time_interval(TimeInterval time_interval,
                                                    bool average = true) const {
        double ts = time_interval_in_hours(time_interval_);
        double new_ts = time_interval_in_hours(time_interval);
        if (std::isnan(ts) || std::isnan(new_ts)) return std::nullopt;
        if (count() == 0) return TimeSeries(time_interval);
        int block_duration = static_cast<int>(std::floor(new_ts / ts));
        double n = end_date().subtract_total_hours(start_date()) / new_ts + 1;

        if (new_ts == ts) {
            return clone();
        } else if (new_ts < ts && average == true) {
            double t = 0, value = 0;
            std::vector<double> x(static_cast<std::size_t>(count()));
            std::vector<double> y(static_cast<std::size_t>(count()));
            for (int i = 0; i < count(); ++i) {
                x[static_cast<std::size_t>(i)] = t;
                y[static_cast<std::size_t>(i)] = (*this)[i].value();
                t += ts;
            }
            Linear lin_int(x, y);

            t = 0;
            TimeSeries time_series(time_interval);
            time_series.add(Ordinate(start_date(), (*this)[0].value()));
            for (int i = 1; i < n; ++i) {
                t += new_ts;
                value = lin_int.interpolate(t);
                time_series.add(
                    Ordinate(add_time_interval(time_series[i - 1].index(), time_interval), value));
            }
            return time_series;
        } else if (new_ts > ts && average == true) {
            int t = 0;
            TimeSeries time_series(time_interval);
            for (int i = 0; i < n && t < count(); ++i) {
                double avg = 0;
                for (int j = t; j < std::min(t + block_duration, count()); ++j)
                    avg += (*this)[j].value();
                avg /= std::min(t + block_duration, count()) - t;
                t += block_duration;
                time_series.add(Ordinate(
                    i == 0 ? start_date()
                           : add_time_interval(time_series[i - 1].index(), time_interval),
                    avg));
            }
            return time_series;
        } else if (new_ts < ts && average == false) {
            double t = 0, value = 0, rate = ts / new_ts;
            std::vector<double> x(static_cast<std::size_t>(count()));
            std::vector<double> y(static_cast<std::size_t>(count()));
            for (int i = 0; i < count(); ++i) {
                x[static_cast<std::size_t>(i)] = t;
                y[static_cast<std::size_t>(i)] = (*this)[i].value();
                t += ts;
            }
            Linear lin_int(x, y);

            t = 0;
            TimeSeries time_series(time_interval);
            time_series.add(Ordinate(start_date(), y[0] / rate));
            for (int i = 1; i < n; ++i) {
                t += new_ts;
                int idx = lin_int.search(t);
                value = y[static_cast<std::size_t>(idx)] / rate;
                time_series.add(
                    Ordinate(add_time_interval(time_series[i - 1].index(), time_interval), value));
            }
            return time_series;
        } else if (new_ts > ts && average == false) {
            int t = 0;
            TimeSeries time_series(time_interval);
            for (int i = 0; i < n && t < count(); ++i) {
                double sum = 0;
                for (int j = t; j < std::min(t + block_duration, count()); ++j)
                    sum += (*this)[j].value();
                t += block_duration;
                time_series.add(Ordinate(
                    i == 0 ? start_date()
                           : add_time_interval(time_series[i - 1].index(), time_interval),
                    sum));
            }
            return time_series;
        }

        return std::nullopt;
    }

    // Aggregates the series into calendar-aligned blocks of a time interval (C# 1529-1626).
    // Does not modify the receiver; skips NaN; blocks with fewer than `min_valid_count` values
    // (including empty gaps) report NaN.
    TimeSeries aggregate_by_interval(TimeInterval time_interval,
                                     BlockFunctionType block_function = BlockFunctionType::Average,
                                     int min_valid_count = 1) const {
        if (time_interval == TimeInterval::Irregular)
            throw std::invalid_argument("The time interval cannot be irregular.");
        if (min_valid_count < 1)
            throw std::out_of_range("The minimum valid count must be at least 1.");

        TimeSeries result(time_interval);
        int n = count();
        if (n == 0) return result;

        // Flat copies in time order, without changing the series; equal times keep collection order.
        std::vector<int64_t> ticks(static_cast<std::size_t>(n));
        std::vector<double> values(static_cast<std::size_t>(n));
        bool sorted = true;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            ticks[ui] = series_ordinates_[ui].index().ticks();
            values[ui] = series_ordinates_[ui].value();
            if (i > 0 && ticks[ui] < ticks[ui - 1]) sorted = false;
        }
        if (!sorted) {
            std::vector<int> order(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
            std::vector<int64_t> keys = ticks;
            std::sort(order.begin(), order.end(), [&keys](int a, int b) {
                int64_t ka = keys[static_cast<std::size_t>(a)];
                int64_t kb = keys[static_cast<std::size_t>(b)];
                return ka != kb ? ka < kb : a < b;
            });
            std::vector<double> sorted_values(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                std::size_t ui = static_cast<std::size_t>(i);
                std::size_t oi = static_cast<std::size_t>(order[ui]);
                ticks[ui] = keys[oi];
                sorted_values[ui] = values[oi];
            }
            values = std::move(sorted_values);
        }

        DateTime first(ticks[0]);
        DateTime block_start = interval_start(first, time_interval, first);
        DateTime block_end = add_time_interval(block_start, time_interval);
        int k = 0;
        while (k < n) {
            int64_t end_ticks = block_end.ticks();
            double sum = 0.0, min_val = 0.0, max_val = 0.0;
            int valid = 0;
            for (; k < n && ticks[static_cast<std::size_t>(k)] < end_ticks; ++k) {
                double v = values[static_cast<std::size_t>(k)];
                if (std::isnan(v)) continue;
                valid++;
                sum += v;
                if (valid == 1 || v < min_val) min_val = v;
                if (valid == 1 || v > max_val) max_val = v;
            }

            double value = std::numeric_limits<double>::quiet_NaN();
            if (valid >= min_valid_count) {
                if (block_function == BlockFunctionType::Minimum)
                    value = min_val;
                else if (block_function == BlockFunctionType::Maximum)
                    value = max_val;
                else if (block_function == BlockFunctionType::Sum)
                    value = sum;
                else if (block_function == BlockFunctionType::Average)
                    value = sum / valid;
            }
            result.series_ordinates_.emplace_back(block_start, value);
            block_start = block_end;
            block_end = add_time_interval(block_start, time_interval);
        }
        return result;
    }

    // --- Summary statistics (C# 1338-1417). ---

    // Min value, skipping NaN (C# 1338).
    double min_value() const {
        double min = std::numeric_limits<double>::max();
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (!std::isnan(v) && v < min) min = v;
        }
        return min;
    }

    // Max value, skipping NaN (C# 1354). Like `min_value`, an all-NaN (or empty) series returns
    // the sentinel it started from -- `double.MinValue` -- rather than NaN.
    double max_value() const {
        double max = std::numeric_limits<double>::lowest();
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (!std::isnan(v) && v > max) max = v;
        }
        return max;
    }

    // Mean of the values, skipping NaN (C# 1370).
    double mean_value() const {
        if (count() == 0) return std::numeric_limits<double>::quiet_NaN();
        double mean = 0.0;
        int n = 0;
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (!std::isnan(v)) {
                mean += v;
                n += 1;
            }
        }
        return mean / n;
    }

    // Sample standard deviation via the C# incremental algorithm, skipping NaN (C# 1389).
    double standard_deviation() const {
        if (count() < 2) return std::numeric_limits<double>::quiet_NaN();
        double variance = 0.0;
        double t = 0.0;
        int start_idx = 0;
        for (int i = 0; i < count(); ++i) {
            double v = (*this)[i].value();
            if (!std::isnan(v)) {
                t = v;
                start_idx = i + 1;
                break;
            }
        }
        double n = 1;
        for (int i = start_idx; i < count(); ++i) {
            double v = (*this)[i].value();
            if (!std::isnan(v)) {
                n += 1;
                t += v;
                double diff = n * v - t;
                variance += diff * diff / (n * (n - 1.0));
            }
        }
        return std::sqrt(variance / (n - 1));
    }

    // Returns a time-series of the successive differences, labelled with the earlier ordinate's
    // date (C# 560-563). Preserves original ordinate dates so gapped and irregular series work.
    TimeSeries difference(int lag = 1, int differences = 1) const {
        return difference(lag, differences, false);
    }

    // Returns a time-series of the successive differences, labelled with the earlier or the later
    // ordinate's date (C# 581-602).
    TimeSeries difference(int lag, int differences, bool label_at_later_date) const {
        if (lag < 0)
            throw std::out_of_range("The lag must be non-negative.");
        if (differences < 0)
            throw std::out_of_range("The number of differences must be non-negative.");
        std::vector<double> result = values_to_array();
        for (int d = 0; d < differences; ++d) {
            if (static_cast<int>(result.size()) <= lag)
                throw std::invalid_argument("The length of the array must be greater than the lag.");
            std::vector<double> temp(result.size() - static_cast<std::size_t>(lag));
            for (std::size_t i = 0; i < result.size() - static_cast<std::size_t>(lag); ++i)
                temp[i] = result[i + static_cast<std::size_t>(lag)] - result[i];
            result = std::move(temp);
        }
        int offset = label_at_later_date ? count() - static_cast<int>(result.size()) : 0;
        TimeSeries time_series(time_interval_);
        time_series.series_ordinates_.reserve(result.size());
        for (std::size_t i = 0; i < result.size(); ++i)
            time_series.series_ordinates_.emplace_back(
                series_ordinates_[i + static_cast<std::size_t>(offset)].index(), result[i]);
        return time_series;
    }

    // Percentiles at the 5th, 25th, 50th, 75th and 95th (C# `SummaryPercentiles`, 1422).
    std::vector<double> summary_percentiles() const {
        return percentiles({0.05, 0.25, 0.5, 0.75, 0.95});
    }

    // Percentiles at the requested probabilities (C# 1431), over the NaN-filtered sorted values.
    std::vector<double> percentiles(const std::vector<double>& k_values) const {
        std::vector<double> data;
        for (double v : values_to_array())
            if (!std::isnan(v)) data.push_back(v);
        std::sort(data.begin(), data.end());
        return percentile(data, k_values, true);
    }

    // The duration (percent-of-time exceedance) curve (C# 1442): Weibull plotting positions in
    // percent against the values sorted DESCENDING. Returned as n rows of {percent, value}.
    std::vector<std::vector<double>> duration() const {
        std::vector<double> data;
        for (double v : values_to_array())
            if (!std::isnan(v)) data.push_back(v);
        std::vector<double> pp = plotting_positions::weibull(static_cast<int>(data.size()));
        std::sort(data.begin(), data.end());
        std::reverse(data.begin(), data.end());
        std::vector<std::vector<double>> result;
        result.reserve(data.size());
        for (std::size_t i = 0; i < data.size(); ++i) result.push_back({pp[i] * 100, data[i]});
        return result;
    }

    // Percentiles by calendar month (C# 1462): 12 rows, one column per requested probability. The
    // C# runs the twelve months through `Parallel.For`, which each write only their own row, so a
    // serial loop is bit-identical. UNLIKE `monthly_summary_statistics` below, this one does NOT
    // filter NaN, so a month holding one missing value gives NaN percentiles.
    std::vector<std::vector<double>> monthly_percentiles(const std::vector<double>& k_values) const {
        std::vector<std::vector<double>> result(
            12, std::vector<double>(k_values.size(), 0.0));
        if (k_values.empty()) return result;
        for (int index = 1; index <= 12; ++index) {
            std::vector<double> monthly_data;
            for (int j = 0; j < count(); ++j)
                if ((*this)[j].index().month() == index) monthly_data.push_back((*this)[j].value());
            std::sort(monthly_data.begin(), monthly_data.end(), nan_safe_less);
            if (!monthly_data.empty()) {
                for (std::size_t j = 0; j < k_values.size(); ++j)
                    result[static_cast<std::size_t>(index - 1)][j] =
                        percentile(monthly_data, k_values[j], true);
            }
        }
        return result;
    }

    // Summary statistics by calendar month (C# 1492): 12 rows of {min, 5%, 25%, 50%, 75%, 95%,
    // max, mean}. A month with no observed value keeps its all-zero row (the C# `return` inside
    // the parallel body skips it). The mean column is `Statistics.ParallelMean` upstream, whose
    // PLINQ partitioned sum is not reproducible against itself across machines (see
    // docs/upstream-csharp-issues.md); the port sums serially, so that column can differ from a
    // given C# run in its last bits.
    std::vector<std::vector<double>> monthly_summary_statistics() const {
        std::vector<std::vector<double>> summary(12, std::vector<double>(8, 0.0));
        for (int index = 1; index <= 12; ++index) {
            std::vector<double> monthly_data;
            for (int j = 0; j < count(); ++j)
                if ((*this)[j].index().month() == index && !std::isnan((*this)[j].value()))
                    monthly_data.push_back((*this)[j].value());
            if (monthly_data.empty()) continue;
            std::sort(monthly_data.begin(), monthly_data.end());
            std::size_t row = static_cast<std::size_t>(index - 1);
            summary[row][0] = monthly_data.front();
            summary[row][1] = percentile(monthly_data, 0.05, true);
            summary[row][2] = percentile(monthly_data, 0.25, true);
            summary[row][3] = percentile(monthly_data, 0.5, true);
            summary[row][4] = percentile(monthly_data, 0.75, true);
            summary[row][5] = percentile(monthly_data, 0.95, true);
            summary[row][6] = monthly_data.back();
            summary[row][7] = mean(monthly_data);
        }
        return summary;
    }

    // The fifteen summary statistics (C# 1521), as an ORDERED key/value list because the C#
    // `Dictionary` insertion order is what a caller reads them back in. The `Count <= 2` guard
    // reads the ORDINATE count, not the observed count, so a three-ordinate series with a missing
    // value still takes the compute branch.
    std::vector<std::pair<std::string, double>> summary_statistics() const {
        std::vector<double> values;
        for (const auto& o : series_ordinates_)
            if (!std::isnan(o.value())) values.push_back(o.value());
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> moments =
            count() <= 2 ? std::vector<double>{nan, nan, nan, nan} : product_moments(values);
        std::vector<double> pct =
            count() <= 2 ? std::vector<double>{nan, nan, nan, nan, nan, nan, nan}
                         : percentiles({0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99});

        std::vector<std::pair<std::string, double>> result;
        result.emplace_back("Record Length", static_cast<double>(count()));
        result.emplace_back("Missing Values", static_cast<double>(number_of_missing_values()));
        result.emplace_back("Minimum", minimum(values));
        result.emplace_back("Maximum", maximum(values));
        result.emplace_back("Mean", moments[0]);
        result.emplace_back("Std Dev", moments[1]);
        result.emplace_back("Skewness", moments[2]);
        result.emplace_back("Kurtosis", moments[3]);
        result.emplace_back("1%", pct[0]);
        result.emplace_back("5%", pct[1]);
        result.emplace_back("25%", pct[2]);
        result.emplace_back("50%", pct[3]);
        result.emplace_back("75%", pct[4]);
        result.emplace_back("95%", pct[5]);
        result.emplace_back("99%", pct[6]);
        return result;
    }

    // Seven hypothesis tests over the observed values (C# 1551), split into two samples at
    // `split_location` (default: half the OBSERVED count). This is NOT the RMC.BestFit
    // `DataFrame.SummaryHypothesisTest` facade, which has ten differently-named keys and splits on
    // an ordinate index -- the two are separate methods and are not shared.
    std::vector<std::pair<std::string, double>> summary_hypothesis_test(
        int split_location = -1) const {
        std::vector<double> values;
        for (const auto& o : series_ordinates_)
            if (!std::isnan(o.value())) values.push_back(o.value());
        if (values.size() < 2)
            throw std::invalid_argument(
                "Need at least 2 finite observations for summary hypothesis tests.");
        int split = split_location < 0
                        ? static_cast<int>(static_cast<double>(values.size()) / 2)
                        : split_location;
        if (split < 0 || split + 1 >= static_cast<int>(values.size()))
            throw std::out_of_range("Split location is out of range for the observed values.");
        std::vector<double> v1 = utilities::subset(values, 0, split);
        std::vector<double> v2 =
            utilities::subset(values, split + 1, static_cast<int>(values.size()) - 1);

        std::vector<std::pair<std::string, double>> result;
        result.emplace_back("Jarque-Bera test for normality",
                            hypothesis_tests::jarque_bera_test(values));
        result.emplace_back("Ljung-Box test for independence",
                            hypothesis_tests::ljung_box_test(values));
        result.emplace_back("Wald-Wolfowitz test for independence and stationarity (trend)",
                            hypothesis_tests::wald_wolfowitz_test(values));
        result.emplace_back(
            "Mann-Whitney test for homogeneity and stationarity (jump)",
            hypothesis_tests::mann_whitney_test(v1.size() <= v2.size() ? v1 : v2,
                                                v1.size() > v2.size() ? v1 : v2));
        result.emplace_back("Mann-Kendall test for homogeneity and stationarity (trend)",
                            hypothesis_tests::mann_kendall_test(values));
        result.emplace_back("t-test for differences in the means of two samples",
                            hypothesis_tests::unequal_variance_t_test(v1, v2));
        result.emplace_back("F-test for differences in the variances of two samples",
                            hypothesis_tests::f_test(v1, v2));
        return result;
    }

    // --- Frequency analysis (C# 1577-2193). ---

    // The number of ordinates falling in each calendar month (C# `MonthlyFrequency`, 1577).
    // Counts ORDINATES, missing values included.
    std::vector<double> monthly_frequency() const {
        std::vector<double> frequencies(12, 0.0);
        for (int i = 1; i <= 12; ++i) {
            int n = 0;
            for (const auto& o : series_ordinates_)
                if (o.index().month() == i) ++n;
            frequencies[static_cast<std::size_t>(i - 1)] = static_cast<double>(n);
        }
        return frequencies;
    }

    // An annual (irregular) block series over calendar years (C# 1895-1913).
    TimeSeries calendar_year_series(BlockFunctionType block_function = BlockFunctionType::Maximum,
                                    SmoothingFunctionType smoothing_function =
                                        SmoothingFunctionType::None,
                                    int period = 1) {
        TimeSeries result(TimeInterval::Irregular);
        std::vector<DateTime> dates;
        std::vector<double> values;
        get_block_source(smoothing_function, period, false, dates, values);
        if (dates.empty()) return result;

        std::vector<int> keys(dates.size());
        for (std::size_t i = 0; i < dates.size(); ++i) keys[i] = dates[i].year();
        BlockBuckets buckets(keys);

        for (int i = buckets.min_key(); i <= buckets.max_key(); ++i) {
            BlockReducer reducer(block_function);
            buckets.accumulate(i, dates, values, reducer);
            DateTime date;
            double value = 0.0;
            if (reducer.try_get_result(date, value)) result.add(Ordinate(date, value));
        }
        return result;
    }

    // An annual (irregular) block series over a 12-month year starting at `start_month` -- the
    // water-year form (C# 1936-1968). Buckets on shifted year while keeping original unshifted
    // dates (never clamping month-end days), and normalizes -0.0 to +0.0 when shift != 0.
    TimeSeries custom_year_series(int start_month = 10,
                                  BlockFunctionType block_function = BlockFunctionType::Maximum,
                                  SmoothingFunctionType smoothing_function =
                                      SmoothingFunctionType::None,
                                  int period = 1) {
        if (start_month < 1 || start_month > 12)
            throw std::out_of_range("The start month be between 1 and 12.");

        TimeSeries result(TimeInterval::Irregular);

        int shift = start_month != 1 ? 12 - start_month + 1 : 0;
        std::vector<DateTime> dates;
        std::vector<double> values;
        get_block_source(smoothing_function, period, start_month != 1, dates, values);
        if (dates.empty()) return result;

        std::vector<int> keys(dates.size());
        for (std::size_t i = 0; i < dates.size(); ++i) {
            keys[i] = shift != 0 ? dates[i].add_months(shift).year() : dates[i].year();
            // A negative zero is reported as positive zero, so block values do not depend on zero's sign.
            if (shift != 0 && values[i] == 0.0) values[i] = 0.0;
        }
        BlockBuckets buckets(keys);

        for (int i = buckets.min_key(); i <= buckets.max_key(); ++i) {
            BlockReducer reducer(block_function);
            buckets.accumulate(i, dates, values, reducer);
            DateTime date;
            double value = 0.0;
            if (reducer.try_get_result(date, value)) result.add(Ordinate(date, value));
        }
        return result;
    }

    // An annual (irregular) block series over an arbitrary month window (C# 1985-2022). When
    // `start_month > end_month` the window straddles two calendar years and the earlier months are
    // taken from year i - 1.
    TimeSeries custom_year_series(int start_month, int end_month,
                                  BlockFunctionType block_function = BlockFunctionType::Maximum,
                                  SmoothingFunctionType smoothing_function =
                                      SmoothingFunctionType::None,
                                  int period = 1) {
        if (start_month < 1 || start_month > 12)
            throw std::out_of_range("The start month be between 1 and 12.");
        if (end_month < 1 || end_month > 12)
            throw std::out_of_range("The start month be between 1 and 12.");

        TimeSeries result(TimeInterval::Irregular);
        std::vector<DateTime> dates;
        std::vector<double> values;
        get_block_source(smoothing_function, period, false, dates, values);
        if (dates.empty()) return result;

        int start_year = 0, end_year = 0;
        BlockBuckets buckets = month_buckets(dates, start_year, end_year);
        for (int i = start_year; i <= end_year; ++i) {
            BlockReducer reducer(block_function);
            if (start_month <= end_month) {
                for (int j = start_month; j <= end_month; ++j)
                    buckets.accumulate(month_key(i, j), dates, values, reducer);
            } else {
                for (int j = start_month; j <= 12; ++j)
                    buckets.accumulate(month_key(i - 1, j), dates, values, reducer);
                for (int j = 1; j <= end_month; ++j)
                    buckets.accumulate(month_key(i, j), dates, values, reducer);
            }
            DateTime date;
            double value = 0.0;
            if (reducer.try_get_result(date, value)) result.add(Ordinate(date, value));
        }
        return result;
    }

    // A monthly (irregular) block series (C# 2036-2054).
    TimeSeries monthly_series(BlockFunctionType block_function = BlockFunctionType::Maximum,
                              SmoothingFunctionType smoothing_function =
                                  SmoothingFunctionType::None,
                              int period = 1) {
        TimeSeries result(TimeInterval::Irregular);
        std::vector<DateTime> dates;
        std::vector<double> values;
        get_block_source(smoothing_function, period, false, dates, values);
        if (dates.empty()) return result;

        int start_year = 0, end_year = 0;
        BlockBuckets buckets = month_buckets(dates, start_year, end_year);
        for (int i = start_year; i <= end_year; ++i) {
            for (int k = 1; k <= 12; ++k) {
                BlockReducer reducer(block_function);
                buckets.accumulate(month_key(i, k), dates, values, reducer);
                DateTime date;
                double value = 0.0;
                if (reducer.try_get_result(date, value)) result.add(Ordinate(date, value));
            }
        }
        return result;
    }

    // A quarterly (irregular) block series (C# 2067-2089), over the fixed Jan-Mar / Apr-Jun /
    // Jul-Sep / Oct-Dec quarters.
    TimeSeries quarterly_series(BlockFunctionType block_function = BlockFunctionType::Maximum,
                                SmoothingFunctionType smoothing_function =
                                    SmoothingFunctionType::None,
                                int period = 1) {
        const int q_start[4] = {1, 4, 7, 10};
        const int q_end[4] = {3, 6, 9, 12};

        TimeSeries result(TimeInterval::Irregular);
        std::vector<DateTime> dates;
        std::vector<double> values;
        get_block_source(smoothing_function, period, false, dates, values);
        if (dates.empty()) return result;

        int start_year = 0, end_year = 0;
        BlockBuckets buckets = month_buckets(dates, start_year, end_year);
        for (int i = start_year; i <= end_year; ++i) {
            for (int q = 0; q < 4; ++q) {
                BlockReducer reducer(block_function);
                for (int j = q_start[q]; j <= q_end[q]; ++j)
                    buckets.accumulate(month_key(i, j), dates, values, reducer);
                DateTime date;
                double value = 0.0;
                if (reducer.try_get_result(date, value)) result.add(Ordinate(date, value));
            }
        }
        return result;
    }

    // A peaks-over-threshold (irregular) series (C# 2123), following the `clust` method of the R
    // POT package: the first exceedance opens a cluster, the first value below the threshold
    // closes it UNLESS the minimum step count between events has not yet elapsed, and the next
    // exceedance opens the next cluster.
    //
    // Two behaviours preserved as written. The within-cluster maximum uses `>=`, so the LAST tied
    // peak wins. And the outer loop resumes at `idx + 1` rather than `idx`, skipping one
    // observation after each cluster -- which looks like an off-by-one but provably cannot drop a
    // peak: the inner loop only exits when the value at `idx` is at or below the threshold (its
    // continue condition is "above threshold OR minimum steps not yet elapsed"), so the skipped
    // observation is never an exceedance.
    TimeSeries smoothed_series(SmoothingFunctionType smoothing_function, int period = 1) {
        if (smoothing_function == SmoothingFunctionType::MovingAverage)
            return period == 1 ? clone() : moving_average(period);
        if (smoothing_function == SmoothingFunctionType::MovingSum)
            return period == 1 ? clone() : moving_sum(period);
        if (smoothing_function == SmoothingFunctionType::Difference) return difference(period);
        return clone();
    }

    TimeSeries peaks_over_threshold_series(double threshold, int min_steps_between_events = 1,
                                           SmoothingFunctionType smoothing_function =
                                               SmoothingFunctionType::None,
                                           int period = 1) {
        TimeSeries smoothed = smoothed_series(smoothing_function, period);

        int i = 0, idx = 0, idx_max = 0;
        std::vector<std::array<int, 2>> clusters;

        while (i < smoothed.count()) {
            if (!std::isnan(smoothed[i].value()) && smoothed[i].value() > threshold) {
                clusters.push_back({i, 0});
                idx = i + 1;
                idx_max = idx;

                while (idx < smoothed.count() &&
                       ((!std::isnan(smoothed[idx].value()) &&
                         smoothed[idx].value() > threshold) ||
                        smoothed.check_if_min_steps_exceeded(smoothed[idx_max].index(),
                                                             smoothed[idx].index(),
                                                             min_steps_between_events) == false)) {
                    if (!std::isnan(smoothed[idx].value()) &&
                        smoothed[idx].value() >= smoothed[idx_max].value())
                        idx_max = idx;
                    idx++;
                }

                clusters.back()[1] = idx - 1;
                i = idx + 1;
            } else {
                i++;
            }
        }

        TimeSeries result(TimeInterval::Irregular);
        for (std::size_t c = 0; c < clusters.size(); ++c) {
            Ordinate max = smoothed[clusters[c][0]].clone();
            for (int j = clusters[c][0] + 1; j <= clusters[c][1]; ++j)
                if (smoothed[j].value() >= max.value()) max = smoothed[j].clone();
            result.add(max);
        }
        return result;
    }

    // --- Decomposition and resampling (C# 1043 / 2217 / 2279). ---

    // Classical additive seasonal decomposition with FFT-based seasonal extraction (C# 1043). The
    // trend is `moving_average(period)`, the detrended series is zero-padded to a power of two and
    // transformed, only the harmonic bins of the seasonal frequency are kept, and the inverse
    // transform is scaled by `2 / fft_length`. The residual is defined only where the trend is.
    // The result of `seasonal_decompose` (C# returns a named tuple). Declared here and defined
    // after the class, because it holds TimeSeries members by value.
    struct SeasonalDecomposition;
    SeasonalDecomposition seasonal_decompose(int period);

    // The conditional k-nearest-neighbour bootstrap of Lall and Sharma (1996) (C# 2217). At each
    // step it finds the K historical observations closest to the current (standardized) state,
    // picks one at random, and advances to the observation that historically came AFTER it -- the
    // `+1` is what makes it a bootstrap of p(x_{t+1} | x_t) rather than a near-stationary walk.
    //
    // The PRNG draw order is oracle-visible: one `next(Count - 1)` for the start index, then one
    // `next(k_nearest.size())` per step. The kNN candidate set EXCLUDES the last observation so
    // that `selected + 1` is always in range.
    TimeSeries resample_with_knn(int time_steps, int k, int seed = 12345) const {
        if (count() < 11) throw std::invalid_argument("Need at least 11 points for KNN resampling.");
        if (time_steps < 1)
            throw std::invalid_argument("The number of time steps must be at least 1.");

        TimeSeries time_series(time_interval_);
        sampling::MersenneTwister prng(seed);
        int start_idx = prng.next(count() - 1);
        double current_value = (*this)[start_idx].value();
        DateTime current_date = start_date();
        time_series.add(Ordinate(current_date, current_value));

        double mean = mean_value();
        double std_dev = standard_deviation();
        TimeSeries std_data = clone();
        std_data.standardize();
        std::vector<double> std_values = std_data.values_to_array();

        std::vector<double> candidate_values(std_values.begin(),
                                             std_values.begin() + (count() - 1));

        machine_learning::KNearestNeighbors knn(candidate_values, candidate_values, k);
        for (int i = 1; i < time_steps; ++i) {
            double val = (current_value - mean) / std_dev;
            auto k_nearest = knn.get_neighbors(std::vector<double>{val});
            if (!k_nearest.has_value()) continue;
            int selected_idx =
                (*k_nearest)[static_cast<std::size_t>(prng.next(static_cast<int>(k_nearest->size())))];
            current_value = (*this)[selected_idx + 1].value();
            current_date = add_time_interval(current_date, time_interval_);
            time_series.add(Ordinate(current_date, current_value));
        }

        return time_series;
    }

    // A fixed-block bootstrap (C# 2279). Despite the doc comment's "non-overlapping" wording it
    // collects EVERY contiguous block of `block_size`, draws blocks uniformly with replacement
    // until the requested length is reached, then trims.
    TimeSeries resample_with_block_bootstrap(int time_steps, int block_size,
                                             int seed = 12345) const {
        if (count() < 2) throw std::invalid_argument("Need at least 2 points for resampling.");
        if (block_size < 1)
            throw std::invalid_argument("Block size must be at least 1.");
        if (count() < block_size)
            throw std::invalid_argument("Block size is too large for this time series data.");
        if (time_steps < 1)
            throw std::invalid_argument("The number of time steps must be at least 1.");

        std::vector<double> data = values_to_array();
        std::vector<std::vector<double>> blocks;
        for (int i = 0; i <= count() - block_size; ++i)
            blocks.emplace_back(data.begin() + i, data.begin() + i + block_size);

        sampling::MersenneTwister prng(seed);
        std::vector<double> synthetic;
        while (static_cast<int>(synthetic.size()) < time_steps) {
            int index = prng.next(static_cast<int>(blocks.size()));
            const std::vector<double>& block = blocks[static_cast<std::size_t>(index)];
            synthetic.insert(synthetic.end(), block.begin(), block.end());
        }

        synthetic.resize(static_cast<std::size_t>(time_steps));
        return TimeSeries(time_interval_, start_date(), synthetic);
    }

    // Creates a deep copy (C# 2582 `Clone()`). Every NaN is canonicalized to quiet_NaN() while
    // finite, infinite, and signed-zero values preserve their exact bit patterns.
    TimeSeries clone() const {
        TimeSeries out(time_interval_);
        out.series_ordinates_.reserve(series_ordinates_.size());
        for (const auto& ordinate : series_ordinates_)
            out.series_ordinates_.emplace_back(ordinate.index(), clone_value(ordinate.value()));
        return out;
    }

    // Returns the ordinate dates as a vector of DateTime ticks in collection order (C# 2629).
    std::vector<int64_t> index_ticks_to_array() const {
        std::vector<int64_t> result(series_ordinates_.size());
        for (std::size_t i = 0; i < series_ordinates_.size(); ++i)
            result[i] = series_ordinates_[i].index().ticks();
        return result;
    }

   protected:
    static double clone_value(double value) {
        if (std::isnan(value)) return std::numeric_limits<double>::quiet_NaN();
        return value;
    }

    // Start of the calendar-aligned block containing `time` (C# `IntervalStart`, 1608-1626).
    static DateTime interval_start(const DateTime& time, TimeInterval time_interval,
                                   const DateTime& origin) {
        switch (time_interval) {
            case TimeInterval::OneMonth:
                return DateTime(time.year(), time.month(), 1, 0, 0, 0);
            case TimeInterval::OneQuarter:
                return DateTime(time.year(), 3 * ((time.month() - 1) / 3) + 1, 1, 0, 0, 0);
            case TimeInterval::OneYear:
                return DateTime(time.year(), 1, 1, 0, 0, 0);
            case TimeInterval::SevenDay: {
                int64_t weeks =
                    (time.date().ticks() - origin.date().ticks()) / DateTime::kTicksPerDay / 7;
                return origin.date().add_days(static_cast<double>(7 * weeks));
            }
            default: {
                // Minute, hour and day intervals divide a day, so flooring the ticks aligns
                // blocks to midnight.
                int64_t length = static_cast<int64_t>(
                    std::llround(time_interval_in_hours(time_interval) *
                                 static_cast<double>(DateTime::kTicksPerHour)));
                return DateTime(time.ticks() - time.ticks() % length);
            }
        }
    }

    // Applies a block function to the ordinates of one block, in order (C# `BlockReducer`,
    // 2251-2327).
    struct BlockReducer {
        explicit BlockReducer(BlockFunctionType function)
            : function_(function),
              extreme_(function == BlockFunctionType::Minimum
                           ? std::numeric_limits<double>::max()
                           : std::numeric_limits<double>::lowest()) {}

        void add(const DateTime& date, double value) {
            if (function_ == BlockFunctionType::Minimum) {
                if (value < extreme_) {
                    extreme_ = value;
                    index_ = date;
                    selected_ = true;
                }
            } else if (function_ == BlockFunctionType::Maximum) {
                if (value > extreme_) {
                    extreme_ = value;
                    index_ = date;
                    selected_ = true;
                }
            } else {
                sum_ += value;
                count_++;
                index_ = date;
                selected_ = true;
            }
        }

        bool try_get_result(DateTime& index, double& value) const {
            index = index_;
            value = std::numeric_limits<double>::quiet_NaN();
            if (!selected_) return false;
            if (function_ == BlockFunctionType::Minimum ||
                function_ == BlockFunctionType::Maximum) {
                value = extreme_;
            } else if (function_ == BlockFunctionType::Sum) {
                value = sum_;
            } else if (function_ == BlockFunctionType::Average) {
                value = sum_ / count_;
            }
            return !std::isnan(value);
        }

       private:
        BlockFunctionType function_;
        double extreme_;
        double sum_ = 0.0;
        int count_ = 0;
        bool selected_ = false;
        DateTime index_{};
    };

    // Stable counting-sort buckets of ordinate positions by integer key (C# `BlockBuckets`,
    // 2185-2240).
    class BlockBuckets {
       public:
        explicit BlockBuckets(const std::vector<int>& keys) {
            int min_k = std::numeric_limits<int>::max();
            int max_k = std::numeric_limits<int>::min();
            for (int key : keys) {
                if (key < min_k) min_k = key;
                if (key > max_k) max_k = key;
            }
            min_key_ = min_k;
            max_key_ = max_k;
            start_.assign(static_cast<std::size_t>(max_k - min_k + 2), 0);
            for (int key : keys) start_[static_cast<std::size_t>(key - min_k + 1)]++;
            for (std::size_t k = 1; k < start_.size(); ++k) start_[k] += start_[k - 1];
            std::vector<int> next = start_;
            order_.resize(keys.size());
            for (std::size_t i = 0; i < keys.size(); ++i) {
                std::size_t bucket = static_cast<std::size_t>(keys[i] - min_k);
                order_[static_cast<std::size_t>(next[bucket]++)] = static_cast<int>(i);
            }
        }

        int min_key() const { return min_key_; }
        int max_key() const { return max_key_; }

        void accumulate(int key, const std::vector<DateTime>& dates,
                        const std::vector<double>& values, BlockReducer& reducer) const {
            if (key < min_key_ || key > max_key_) return;
            std::size_t idx = static_cast<std::size_t>(key - min_key_);
            for (int j = start_[idx]; j < start_[idx + 1]; ++j) {
                std::size_t pos = static_cast<std::size_t>(order_[static_cast<std::size_t>(j)]);
                reducer.add(dates[pos], values[pos]);
            }
        }

       private:
        int min_key_ = 0;
        int max_key_ = 0;
        std::vector<int> order_;
        std::vector<int> start_;
    };

    static int month_key(int year, int month) { return year * 12 + month - 1; }

    static BlockBuckets month_buckets(const std::vector<DateTime>& dates, int& start_year,
                                      int& end_year) {
        std::vector<int> keys(dates.size());
        start_year = std::numeric_limits<int>::max();
        end_year = std::numeric_limits<int>::min();
        for (std::size_t i = 0; i < dates.size(); ++i) {
            int y = dates[i].year();
            keys[i] = month_key(y, dates[i].month());
            if (y < start_year) start_year = y;
            if (y > end_year) end_year = y;
        }
        return BlockBuckets(keys);
    }

    // Gets the dates and values a block series method aggregates (C# `GetBlockSource`, 2103-2145).
    void get_block_source(SmoothingFunctionType smoothing_function, int period,
                          bool sort_by_time_flag, std::vector<DateTime>& dates,
                          std::vector<double>& values) {
        std::optional<TimeSeries> owned_source;
        const TimeSeries* source = this;
        bool cloned = true;
        if (smoothing_function == SmoothingFunctionType::MovingAverage && period != 1) {
            owned_source = moving_average(period);
            source = &(*owned_source);
            cloned = false;
        } else if (smoothing_function == SmoothingFunctionType::MovingSum && period != 1) {
            owned_source = moving_sum(period);
            source = &(*owned_source);
            cloned = false;
        } else if (smoothing_function == SmoothingFunctionType::Difference) {
            owned_source = difference(period);
            source = &(*owned_source);
            cloned = false;
        }

        int n = source->count();
        dates.resize(static_cast<std::size_t>(n));
        values.resize(static_cast<std::size_t>(n));
        bool ascending = true;
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            const Ordinate& ordinate = source->series_ordinates_[ui];
            dates[ui] = ordinate.index();
            values[ui] = cloned ? clone_value(ordinate.value()) : ordinate.value();
            if (i > 0 && dates[ui] <= dates[ui - 1]) ascending = false;
        }
        if (!sort_by_time_flag || ascending) return;

        // Distinct ascending dates are already in the only sorted order. Otherwise use the same
        // sort as sort_by_time(), so equal dates end up in the same order.
        std::vector<Ordinate> ordinates;
        ordinates.reserve(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            ordinates.emplace_back(dates[ui], values[ui]);
        }
        utilities::dotnet_list_sort(ordinates, [](const Ordinate& x, const Ordinate& y) {
            return x.index().compare_to(y.index());
        });
        for (int i = 0; i < n; ++i) {
            std::size_t ui = static_cast<std::size_t>(i);
            dates[ui] = ordinates[ui].index();
            values[ui] = ordinates[ui].value();
        }
    }

    // C#'s indexed math overloads all guard with `indexes[i] >= 0 && indexes[i] < Count`.
    bool in_range(int index) const { return index >= 0 && index < count(); }

    // Two indexed overloads (`log_transform` and `inverse`, and the indexed
    // `interpolate_missing_data`'s extrapolation branch) reach through an index their `if` did
    // NOT bounds-check, which raises from the C# indexer. C++ would read out of bounds, so those
    // sites call this to throw at the same point.
    void throw_if_out_of_range(int index) const {
        if (!in_range(index))
            throw std::out_of_range(
                "Index was out of range. Must be non-negative and less than the size of the "
                "collection.");
    }

    // Whether `end_time` is more than `min_steps_between_events` intervals after `start_time`
    // (C# private `CheckIfMinStepsExceeded`, 876). Reads THIS series' interval, and returns false
    // for an unrecognized (irregular) one, which is what keeps an irregular POT cluster growing
    // until a value drops below the threshold.
    bool check_if_min_steps_exceeded(const DateTime& start_time, const DateTime& end_time,
                                     int min_steps_between_events) const {
        switch (time_interval_) {
            case TimeInterval::OneMinute:
                return end_time > start_time.add_minutes(1.0 * min_steps_between_events);
            case TimeInterval::FiveMinute:
                return end_time > start_time.add_minutes(5.0 * min_steps_between_events);
            case TimeInterval::FifteenMinute:
                return end_time > start_time.add_minutes(15.0 * min_steps_between_events);
            case TimeInterval::ThirtyMinute:
                return end_time > start_time.add_minutes(30.0 * min_steps_between_events);
            case TimeInterval::OneHour:
                return end_time > start_time.add_hours(1.0 * min_steps_between_events);
            case TimeInterval::SixHour:
                return end_time > start_time.add_hours(6.0 * min_steps_between_events);
            case TimeInterval::TwelveHour:
                return end_time > start_time.add_hours(12.0 * min_steps_between_events);
            case TimeInterval::OneDay:
                return end_time > start_time.add_days(min_steps_between_events);
            case TimeInterval::SevenDay:
                return end_time > start_time.add_days(7.0 * min_steps_between_events);
            case TimeInterval::OneMonth:
                return end_time > start_time.add_months(1 * min_steps_between_events);
            case TimeInterval::OneQuarter:
                return end_time > start_time.add_months(3 * min_steps_between_events);
            case TimeInterval::OneYear:
                return end_time > start_time.add_years(1 * min_steps_between_events);
            default: return false;
        }
    }

    TimeInterval time_interval_ = TimeInterval::OneDay;
};

// The result of `TimeSeries::seasonal_decompose` (C# returns a named `(Trend, Seasonal, Residual)`
// tuple).
struct TimeSeries::SeasonalDecomposition {
    TimeSeries trend;
    std::vector<double> seasonal;
    TimeSeries residual;
};

inline TimeSeries::SeasonalDecomposition TimeSeries::seasonal_decompose(int period) {
        if (period < 2) throw std::invalid_argument("Period must be at least 2.");
        if (count() < 2 * period)
            throw std::invalid_argument("Time series must contain at least 2 complete periods.");

        sort_by_time();
        int n = count();

        TimeSeries trend = moving_average(period);

        std::vector<double> values(static_cast<std::size_t>(n));
        std::vector<double> trend_full(static_cast<std::size_t>(n), 0.0);
        std::vector<bool> has_trend(static_cast<std::size_t>(n), false);
        for (int i = 0; i < n; ++i) values[static_cast<std::size_t>(i)] = (*this)[i].value();

        int trend_start = period - 1;
        for (int i = 0; i < trend.count(); ++i) {
            trend_full[static_cast<std::size_t>(trend_start + i)] = trend[i].value();
            has_trend[static_cast<std::size_t>(trend_start + i)] = true;
        }

        std::vector<double> detrended(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) {
            std::size_t k = static_cast<std::size_t>(i);
            detrended[k] = has_trend[k] ? values[k] - trend_full[k] : 0.0;
        }

        int fft_length = static_cast<int>(
            std::pow(2, std::ceil(std::log(static_cast<double>(n)) / std::log(2.0))));
        if (fft_length < n) fft_length *= 2;
        std::vector<double> fft_data(static_cast<std::size_t>(fft_length), 0.0);
        for (int i = 0; i < n; ++i)
            fft_data[static_cast<std::size_t>(i)] = detrended[static_cast<std::size_t>(i)];

        math::fourier::real_fft(fft_data);

        std::vector<double> filtered(static_cast<std::size_t>(fft_length), 0.0);
        for (int h = 1;; ++h) {
            int k = static_cast<int>(
                std::round(static_cast<double>(h) * fft_length / period));
            if (k <= 0 || k >= fft_length / 2) break;
            filtered[static_cast<std::size_t>(2 * k)] = fft_data[static_cast<std::size_t>(2 * k)];
            filtered[static_cast<std::size_t>(2 * k + 1)] =
                fft_data[static_cast<std::size_t>(2 * k + 1)];
        }

        math::fourier::real_fft(filtered, true);

        std::vector<double> seasonal(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i)
            seasonal[static_cast<std::size_t>(i)] =
                filtered[static_cast<std::size_t>(i)] * 2.0 / fft_length;

        TimeSeries residual(time_interval_);
        for (int i = 0; i < n; ++i) {
            std::size_t k = static_cast<std::size_t>(i);
            if (has_trend[k])
                residual.add(Ordinate((*this)[i].index(), values[k] - trend_full[k] - seasonal[k]));
        }

        return SeasonalDecomposition{trend, seasonal, residual};
}

}  // namespace corehydro::numerics::data
