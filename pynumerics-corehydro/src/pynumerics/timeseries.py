"""TimeSeries backed by corehydropy.TimeSeries."""

from __future__ import annotations

from typing import Any
import numpy as np
import corehydropy as ch

from pynumerics._tracker import record_corehydro
from pynumerics.enums import NetEnum


class TimeInterval(NetEnum):
    ONE_MINUTE = "OneMinute"
    FIVE_MINUTE = "FiveMinute"
    FIFTEEN_MINUTE = "FifteenMinute"
    THIRTY_MINUTE = "ThirtyMinute"
    ONE_HOUR = "OneHour"
    SIX_HOUR = "SixHour"
    TWELVE_HOUR = "TwelveHour"
    ONE_DAY = "OneDay"
    SEVEN_DAY = "SevenDay"
    ONE_MONTH = "OneMonth"
    ONE_QUARTER = "OneQuarter"
    ONE_YEAR = "OneYear"
    IRREGULAR = "Irregular"


_INTERVAL_TO_CH = {
    TimeInterval.ONE_MINUTE: "one_minute",
    TimeInterval.FIVE_MINUTE: "five_minute",
    TimeInterval.FIFTEEN_MINUTE: "fifteen_minute",
    TimeInterval.THIRTY_MINUTE: "thirty_minute",
    TimeInterval.ONE_HOUR: "one_hour",
    TimeInterval.SIX_HOUR: "six_hour",
    TimeInterval.TWELVE_HOUR: "twelve_hour",
    TimeInterval.ONE_DAY: "one_day",
    TimeInterval.SEVEN_DAY: "seven_day",
    TimeInterval.ONE_MONTH: "one_month",
    TimeInterval.ONE_QUARTER: "one_quarter",
    TimeInterval.ONE_YEAR: "one_year",
    TimeInterval.IRREGULAR: "irregular",
}
_CH_TO_INTERVAL = {v: k for k, v in _INTERVAL_TO_CH.items()}


class TimeSeries:
    def __init__(
        self,
        values: Any = None,
        interval: TimeInterval | str = TimeInterval.ONE_DAY,
        start: Any = None,
        end: Any = None,
        dates: Any = None,
        fill: float = float("nan"),
        *,
        _ch: ch.TimeSeries | None = None,
    ) -> None:
        if _ch is not None:
            self._ch = _ch
            return
        record_corehydro("timeseries.TimeSeries")
        ti = TimeInterval(interval)
        ch_int = _INTERVAL_TO_CH[ti]
        vals = np.asarray(values, dtype=np.float64).ravel() if values is not None else np.empty(0, dtype=np.float64)
        if dates is None:
            if start is None:
                start = np.datetime64("2000-01-01T00:00:00", "s")
            dates_arr = ch.ts_anchored_dates(start, vals.size, time_interval=ch_int)
        else:
            dates_arr = np.asarray(dates)
        self._ch = ch.TimeSeries(dates_arr, vals, interval=ch_int)

    @property
    def values(self) -> np.ndarray:
        return self._ch.values

    @property
    def dates(self) -> np.ndarray:
        return self._ch.dates

    @property
    def ticks(self) -> np.ndarray:
        # .NET ticks: 100-ns intervals since 0001-01-01T00:00:00
        epoch_sec = self._ch.dates.astype("datetime64[s]").astype(np.int64)
        return (epoch_sec + 62_135_596_800) * 10_000_000

    @property
    def count(self) -> int:
        return len(self._ch)

    @property
    def interval(self) -> TimeInterval:
        return _CH_TO_INTERVAL[self._ch.interval]

    def __len__(self) -> int:
        return len(self._ch)

    def moving_average(self, period: int, min_valid_count: int | None = None) -> TimeSeries:
        record_corehydro("timeseries.TimeSeries.moving_average")
        return TimeSeries(_ch=self._ch.moving_average(int(period), min_valid_count=min_valid_count))

    def moving_sum(self, period: int, min_valid_count: int | None = None) -> TimeSeries:
        record_corehydro("timeseries.TimeSeries.moving_sum")
        return TimeSeries(_ch=self._ch.moving_sum(int(period), min_valid_count=min_valid_count))

    def peaks_over_threshold(
        self,
        threshold: float,
        min_steps_between_events: int = 1,
        smoothing_function: Any = "none",
        period: int = 1,
    ) -> TimeSeries:
        record_corehydro("timeseries.TimeSeries.peaks_over_threshold")
        sm = str(getattr(smoothing_function, "value", smoothing_function)).lower()
        return TimeSeries(
            _ch=self._ch.peaks_over_threshold(
                float(threshold),
                min_steps_between_events=int(min_steps_between_events),
                smoothing=sm,
                period=int(period),
            )
        )

    def interpolate_missing_data(self, max_number_of_missing: int, indexes: Any = None) -> None:
        record_corehydro("timeseries.TimeSeries.interpolate_missing_data")
        # Note: pynumerics mutates in place!
        self._ch = self._ch.interpolate_missing(max_missing=int(max_number_of_missing), indexes=indexes)

    def convert_time_interval(self, interval: TimeInterval | str, average: bool = True) -> TimeSeries:
        record_corehydro("timeseries.TimeSeries.convert_time_interval")
        ti = TimeInterval(interval)
        return TimeSeries(_ch=self._ch.convert_interval(_INTERVAL_TO_CH[ti], average=bool(average)))
