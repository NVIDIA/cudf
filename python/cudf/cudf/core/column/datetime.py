# SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import calendar
import datetime
import functools
import locale
import os
import re
import zoneinfo
from locale import nl_langinfo
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

import pylibcudf as plc

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.core._internals import binaryop
from cudf.core._internals.timezones import (
    get_compatible_timezone,
)
from cudf.core.column import as_column, column_empty
from cudf.core.column.column import (
    ColumnBase,
    PylibcudfFunction,
    bool_same_kind_policy,
    concat_columns,
    int16_same_kind_policy,
    pylibcudf_result_dtype_policy,
    same_dtype_policy,
)
from cudf.core.column.temporal_base import (
    TemporalBaseColumn,
    _raise_on_invalid_ordering_scalar,
)
from cudf.core.dtype.validators import is_dtype_obj_datetime_tz
from cudf.utils._warnings import _warn_pandas_31_deprecation
from cudf.utils.dtypes import (
    _get_base_dtype,
    cudf_dtype_from_pa_type,
    dtype_from_pylibcudf_column,
    dtype_to_pylibcudf_type,
    get_dtype_of_same_kind,
    is_pandas_nullable_extension_dtype,
)
from cudf.utils.scalar import pa_scalar_to_plc_scalar
from cudf.utils.temporal import (
    _unit_to_name,
    unit_to_nanoseconds_conversion,
)
from cudf.utils.utils import _EQUALITY_OPS, is_na_like

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from cudf._typing import (
        ColumnBinaryOperand,
        ColumnLike,
        DtypeObj,
        ScalarLike,
    )
    from cudf.core.column.numerical import NumericalColumn
    from cudf.core.column.string import StringColumn
    from cudf.core.column.timedelta import TimeDeltaColumn

# nanoseconds per time_unit
_dtype_to_format_conversion = {
    "datetime64[ns]": "%Y-%m-%d %H:%M:%S.%9f",
    "datetime64[us]": "%Y-%m-%d %H:%M:%S.%6f",
    "datetime64[ms]": "%Y-%m-%d %H:%M:%S.%3f",
    "datetime64[s]": "%Y-%m-%d %H:%M:%S",
    "timestamp[ns][pyarrow]": "%Y-%m-%d %H:%M:%S.%9f",
    "timestamp[us][pyarrow]": "%Y-%m-%d %H:%M:%S.%6f",
    "timestamp[ms][pyarrow]": "%Y-%m-%d %H:%M:%S.%3f",
    "timestamp[s][pyarrow]": "%Y-%m-%d %H:%M:%S",
}


def _resolve_binop_resolution(
    left_unit: Literal["s", "ms", "us", "ns"],
    right_unit: Literal["s", "ms", "us", "ns"],
) -> Literal["s", "ms", "us", "ns"]:
    units: list[Literal["s", "ms", "us", "ns"]] = ["s", "ms", "us", "ns"]
    left_idx = units.index(left_unit)
    right_idx = units.index(right_unit)
    return units[max(left_idx, right_idx)]


# The Gregorian calendar repeats its leap years and weekdays every 400 years.
_GREGORIAN_CYCLE_SECONDS = 146_097 * 86_400


class _TimezoneData(NamedTuple):
    times: ColumnBase
    offsets: ColumnBase
    footer_only: bool = False

    def lookup_seconds(self, column: ColumnBase) -> ColumnBase:
        seconds = column.cast(np.dtype("datetime64[s]"))
        if self.footer_only:
            # The footer supplies the same rules in every 400-year cycle.
            ticks = (
                seconds.astype(np.dtype("int64")) % _GREGORIAN_CYCLE_SECONDS
            )
            return ticks.astype(np.dtype("datetime64[s]"))
        return seconds


@functools.lru_cache(maxsize=20)
def _get_tz_data(zone_name: str) -> _TimezoneData:
    """
    Return timezone data (transition times and UTC offsets) for the
    given IANA time zone.

    Parameters
    ----------
    zone_name: str
        IANA time zone name

    Returns
    -------
    Tuple with two columns containing the transition times
    and corresponding UTC offsets.
    """
    try:
        # like zoneinfo, we first look in TZPATH
        tz_table = _find_and_read_tzfile_tzpath(zone_name)
    except zoneinfo.ZoneInfoNotFoundError:
        # if that fails, we fall back to using `tzdata`
        tz_table = _find_and_read_tzfile_tzdata(zone_name)
    return tz_table


def _find_and_read_tzfile_tzpath(
    zone_name: str,
) -> _TimezoneData:
    for search_path in zoneinfo.TZPATH:
        if os.path.isfile(os.path.join(search_path, zone_name)):
            return _read_tzfile_as_columns(search_path, zone_name)
    raise zoneinfo.ZoneInfoNotFoundError(zone_name)


def _find_and_read_tzfile_tzdata(
    zone_name: str,
) -> _TimezoneData:
    import importlib.resources

    package_base = "tzdata.zoneinfo"
    try:
        return _read_tzfile_as_columns(
            str(importlib.resources.files(package_base)), zone_name
        )
    # TODO: make it so that the call to libcudf raises a
    # FileNotFoundError instead of a RuntimeError
    except (ImportError, FileNotFoundError, UnicodeEncodeError, RuntimeError):
        # the "except" part of this try-except is basically vendored
        # from the zoneinfo library.
        #
        # There are three types of exception that can be raised that all amount
        # to "we cannot find this key":
        #
        # ImportError: If package_name doesn't exist (e.g. if tzdata is not
        #   installed, or if there's an error in the folder name like
        #   Amrica/New_York)
        # FileNotFoundError: If resource_name doesn't exist in the package
        #   (e.g. Europe/Krasnoy)
        # UnicodeEncodeError: If package_name or resource_name are not UTF-8,
        #   such as keys containing a surrogate character.
        raise zoneinfo.ZoneInfoNotFoundError(zone_name)


def _read_tzfile_as_columns(tzdir: str, zone_name: str) -> _TimezoneData:
    plc_table = plc.io.timezone.make_timezone_transition_table(
        tzdir, zone_name
    )
    transition_times_and_offsets = plc_table.columns()

    if not transition_times_and_offsets:
        # this happens for UTC-like zones
        min_date: np.datetime64 = np.int64(np.iinfo("int64").min + 1).astype(
            np.dtype("M8[s]")
        )
        return _TimezoneData(
            as_column([min_date]), as_column([np.timedelta64(0, "s")])
        )

    result = tuple(
        ColumnBase.create(col, dtype=dtype_from_pylibcudf_column(col))
        for col in transition_times_and_offsets
    )
    times, offsets = result
    # libcudf appends two POSIX-rule transitions per year for a 400-year
    # Gregorian cycle beginning in 1970. These rules apply only after the
    # last explicit TZif transition. Searching the overlap as one sorted
    # table can assign modern DST rules to historical dates.
    history_end = len(times) - 2 * 400
    if history_end == 1:
        if offsets.distinct_count() == 1:
            return _TimezoneData(times.slice(0, 1), offsets.slice(0, 1))
        # libcudf's initial sentinel is timestamp::max when the file has
        # no explicit transitions. The POSIX footer can still define DST.
        # Neighboring cycle entries supply the offset and transition
        # intervals at both ends, including southern-hemisphere summers.
        future = times.slice(1, len(times))
        cycle = np.timedelta64(_GREGORIAN_CYCLE_SECONDS, "s")
        last = len(times) - 1
        return _TimezoneData(
            concat_columns(
                [
                    times.slice(last, last + 1) - cycle,
                    future,
                    times.slice(1, 2) + cycle,
                ]
            ),
            concat_columns(
                [
                    offsets.slice(last, last + 1),
                    offsets.slice(1, len(offsets)),
                    offsets.slice(1, 2),
                ]
            ),
            footer_only=True,
        )
    future_times = times.slice(history_end, len(times))
    first_future = future_times.searchsorted(
        times.slice(history_end - 1, history_end), side="right"
    ).element_indexing(0)
    keep_from = history_end + int(first_future)
    return _TimezoneData(
        concat_columns(
            [times.slice(0, history_end), times.slice(keep_from, len(times))]
        ),
        concat_columns(
            [
                offsets.slice(0, history_end),
                offsets.slice(keep_from, len(offsets)),
            ]
        ),
    )


def _check_ambiguous_and_nonexistent(ambiguous: str, nonexistent: str) -> None:
    if ambiguous != "NaT":
        raise NotImplementedError(
            "Only ambiguous='NaT' is currently supported"
        )
    if nonexistent != "NaT":
        raise NotImplementedError(
            "Only nonexistent='NaT' is currently supported"
        )


class DatetimeColumn(TemporalBaseColumn):
    """A Column implementation for Date-time types."""

    _NP_SCALAR = np.datetime64
    _PD_SCALAR = pd.Timestamp
    _VALID_BINARY_OPERATIONS = {
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__add__",
        "__sub__",
        "__radd__",
        "__rsub__",
    }

    def _reduce(
        self,
        op: str,
        skipna: bool = True,
        min_count: int = 0,
        **kwargs: Any,
    ) -> ScalarLike:
        # Pandas raises TypeError for certain unsupported datetime reductions
        if op in {"sum", "product"}:
            raise TypeError(
                f"'{type(self).__name__}' with dtype {self.dtype} "
                f"does not support reduction '{op}'"
            )
        if op == "var":
            raise TypeError(
                f"'{type(self).__name__}' with dtype {self.dtype} "
                f"does not support reduction '{op}'"
            )
        return super()._reduce(
            op, skipna=skipna, min_count=min_count, **kwargs
        )

    def __contains__(self, item: ScalarLike) -> bool:
        try:
            ts = self._PD_SCALAR(item).as_unit(self.time_unit)
        except Exception:
            # pandas can raise a variety of errors
            # item cannot exist in self.
            return False
        if ts.tzinfo is None and isinstance(self.dtype, pd.DatetimeTZDtype):
            return False
        elif ts.tzinfo is not None:
            ts = ts.tz_convert(None)
        return super().__contains__(ts.to_numpy())

    @functools.cached_property
    def quarter(self) -> ColumnBase:
        return PylibcudfFunction(
            plc.datetime.extract_quarter,
            int16_same_kind_policy,
        ).execute_with_args(self._calendar_time)

    @property
    def _calendar_time(self) -> DatetimeColumn:
        return self

    @functools.cached_property
    def year(self) -> ColumnBase:
        self._check_supported_year()
        return self._get_dt_field(plc.datetime.DatetimeComponent.YEAR)

    @functools.cached_property
    def month(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.MONTH)

    @functools.cached_property
    def day(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.DAY)

    @functools.cached_property
    def hour(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.HOUR)

    @functools.cached_property
    def minute(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.MINUTE)

    @functools.cached_property
    def second(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.SECOND)

    @functools.cached_property
    def millisecond(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.MILLISECOND)

    @functools.cached_property
    def microsecond(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.MICROSECOND)

    @functools.cached_property
    def nanosecond(self) -> ColumnBase:
        return self._get_dt_field(plc.datetime.DatetimeComponent.NANOSECOND)

    @functools.cached_property
    def weekday(self) -> ColumnBase:
        self._check_supported_year()
        # pandas counts Monday-Sunday as 0-6
        # while libcudf counts Monday-Sunday as 1-7
        result = self._get_dt_field(plc.datetime.DatetimeComponent.WEEKDAY)
        return result - result.dtype.type(1)

    @functools.cached_property
    def day_of_year(self) -> ColumnBase:
        self._check_supported_year()
        result = PylibcudfFunction(
            plc.datetime.day_of_year,
            pylibcudf_result_dtype_policy,
        ).execute_with_args(self._calendar_time)
        if isinstance(self.dtype, pd.ArrowDtype):
            # pyarrow temporal kernels return int64; match pandas.
            result = result.astype(
                get_dtype_of_same_kind(self.dtype, np.dtype(np.int64))
            )
        return result

    def _maybe_fillna_false(self, col: ColumnBase) -> ColumnBase:
        # For nullable extension dtype sources (e.g. ArrowDtype), preserve
        # nulls in the result to match pandas. Otherwise fill with False
        # so the result is a plain bool column.
        if isinstance(self.dtype, pd.ArrowDtype):
            return col
        return col.fillna(False)

    @functools.cached_property
    def is_month_start(self) -> ColumnBase:
        return self._maybe_fillna_false(self.day == 1)

    @functools.cached_property
    def is_month_end(self) -> ColumnBase:
        self._check_supported_year()
        with self._calendar_time.access(
            mode="read", scope="internal"
        ) as calendar_time:
            plc_result = plc.unary.cast(
                plc.datetime.last_day_of_month(calendar_time.plc_column),
                plc.DataType(plc.TypeId.TIMESTAMP_SECONDS),
            )
            last_day_col = ColumnBase.create(
                plc_result,
                dtype_from_pylibcudf_column(plc_result),
            )
        return self._maybe_fillna_false(
            self.day == cast("Self", last_day_col).day
        )

    @functools.cached_property
    def is_quarter_end(self) -> ColumnBase:
        last_month = self.month.isin([3, 6, 9, 12])
        result = self.is_month_end & last_month
        # Rebuild the mask to account for nonzero offsets in sliced columns.
        if self.null_count:
            result = result.set_mask(*self.notnull().as_mask())
        return self._maybe_fillna_false(result)

    @functools.cached_property
    def is_quarter_start(self) -> ColumnBase:
        first_month = self.month.isin([1, 4, 7, 10])
        result = self.is_month_start & first_month
        # Rebuild the mask to account for nonzero offsets in sliced columns.
        if self.null_count:
            result = result.set_mask(*self.notnull().as_mask())
        return self._maybe_fillna_false(result)

    @functools.cached_property
    def is_year_end(self) -> ColumnBase:
        day_of_year = self.day_of_year
        leap_dates = self.is_leap_year

        leap = day_of_year == 366
        non_leap = day_of_year == 365
        return self._maybe_fillna_false(
            leap.copy_if_else(non_leap, leap_dates)
        )

    @functools.cached_property
    def is_leap_year(self) -> ColumnBase:
        self._check_supported_year()
        return PylibcudfFunction(
            plc.datetime.is_leap_year,
            bool_same_kind_policy,
        ).execute_with_args(self._calendar_time)

    @functools.cached_property
    def is_year_start(self) -> ColumnBase:
        return self._maybe_fillna_false(self.day_of_year == 1)

    @functools.cached_property
    def days_in_month(self) -> ColumnBase:
        self._check_supported_year()
        result = PylibcudfFunction(
            plc.datetime.days_in_month,
            pylibcudf_result_dtype_policy,
        ).execute_with_args(self._calendar_time)
        if isinstance(self.dtype, pd.ArrowDtype):
            # pyarrow temporal kernels return int64; match pandas.
            result = result.astype(
                get_dtype_of_same_kind(self.dtype, np.dtype(np.int64))
            )
        return result

    @functools.cached_property
    def day_of_week(self) -> ColumnBase:
        raise NotImplementedError("day_of_week is currently not implemented.")

    @functools.cached_property
    def tz(self) -> datetime.tzinfo | None:
        """
        Return the timezone.

        Returns
        -------
        datetime.tzinfo or None
            Returns None when the array is tz-naive.
        """
        if isinstance(self.dtype, pd.DatetimeTZDtype):
            return self.dtype.tz
        elif (
            isinstance(self.dtype, pd.ArrowDtype)
            and (tz := self.dtype.pyarrow_dtype.tz) is not None
        ):
            return zoneinfo.ZoneInfo(tz)
        return None

    @functools.cached_property
    def freq(self) -> str | None:
        raise NotImplementedError("freq is not yet implemented.")

    @functools.cached_property
    def date(self) -> None:
        raise NotImplementedError("date is not yet implemented.")

    @functools.cached_property
    def time(self) -> None:
        raise NotImplementedError("time is not yet implemented.")

    @functools.cached_property
    def timetz(self) -> None:
        raise NotImplementedError("timetz is not yet implemented.")

    @functools.cached_property
    def is_normalized(self) -> bool:
        raise NotImplementedError(
            "is_normalized is currently not implemented."
        )

    def to_julian_date(self) -> ColumnBase:
        raise NotImplementedError(
            "to_julian_date is currently not implemented."
        )

    def normalize(self) -> ColumnBase:
        raise NotImplementedError("normalize is currently not implemented.")

    def _get_dt_field(
        self, field: plc.datetime.DatetimeComponent
    ) -> ColumnBase:
        with self.access(mode="read", scope="internal"):
            result = ColumnBase.create(
                plc.datetime.extract_datetime_component(
                    self.plc_column,
                    field,
                ),
                get_dtype_of_same_kind(self.dtype, np.dtype(np.int16)),
            )
            if isinstance(self.dtype, pd.ArrowDtype):
                # pyarrow's temporal compute kernels return int64; match that
                # when the source is an ArrowDtype.
                result = result.astype(
                    get_dtype_of_same_kind(self.dtype, np.dtype(np.int64))
                )
            elif result.dtype == np.dtype("int16"):
                result = result.astype(np.dtype("int32"))
            return result

    def _get_field_names(
        self,
        field: Literal["month", "weekday"],
        labels: list[str],
        locale: str | None = None,
    ) -> ColumnBase:
        if locale is not None:
            raise NotImplementedError(
                "Setting a locale is currently not supported. "
                "Results will be returned in your current locale."
            )
        col_labels = as_column(labels)
        indices = getattr(self, field)
        has_nulls = indices.has_nulls()
        if has_nulls:
            indices = indices.fillna(len(col_labels))
        return col_labels.take(indices, nullify=True, check_bounds=has_nulls)

    def get_day_names(self, locale: str | None = None) -> ColumnBase:
        return self._get_field_names(
            "weekday", list(calendar.day_name), locale=locale
        )

    def get_month_names(self, locale: str | None = None) -> ColumnBase:
        return self._get_field_names(
            "month", list(calendar.month_name), locale=locale
        )

    def _round_dt(
        self,
        round_func: Callable[
            [plc.Column, plc.datetime.RoundingFrequency], plc.Column
        ],
        freq: str,
    ) -> ColumnBase:
        # https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.Timedelta.resolution_string.html
        rounding_fequency_map = {
            "D": plc.datetime.RoundingFrequency.DAY,
            "h": plc.datetime.RoundingFrequency.HOUR,
            "min": plc.datetime.RoundingFrequency.MINUTE,
            "s": plc.datetime.RoundingFrequency.SECOND,
            "ms": plc.datetime.RoundingFrequency.MILLISECOND,
            "us": plc.datetime.RoundingFrequency.MICROSECOND,
            "ns": plc.datetime.RoundingFrequency.NANOSECOND,
        }
        if (plc_freq := rounding_fequency_map.get(freq)) is None:
            raise ValueError(f"Invalid resolution: '{freq}'")

        return PylibcudfFunction(
            round_func, same_dtype_policy
        ).execute_with_args(self, plc_freq)

    def ceil(self, freq: str) -> ColumnBase:
        return self._round_dt(plc.datetime.ceil_datetimes, freq)

    def floor(self, freq: str) -> ColumnBase:
        return self._round_dt(plc.datetime.floor_datetimes, freq)

    def round(self, freq: str) -> ColumnBase:
        return self._round_dt(plc.datetime.round_datetimes, freq)

    def isocalendar(self) -> dict[str, ColumnBase]:
        self._check_supported_year()
        # pyarrow's isocalendar returns int64 fields and fills nulls with 0;
        # pandas' isocalendar preserves NA; 3.1 changes only the year to Int32.
        is_arrow = isinstance(self.dtype, pd.ArrowDtype)
        target_dtype: DtypeObj = (
            np.dtype(np.int64) if is_arrow else pd.UInt32Dtype()
        )
        result = {
            field: self.strftime(
                format=directive, dtype=np.dtype("object")
            ).astype(
                get_dtype_of_same_kind(
                    self.dtype,
                    pd.Int32Dtype()
                    if PANDAS_GE_31 and not is_arrow and field == "year"
                    else target_dtype,
                )
            )
            for field, directive in zip(
                ["year", "week", "day"], ["%G", "%V", "%u"], strict=True
            )
        }
        if is_arrow:
            result = {field: col.fillna(0) for field, col in result.items()}
        return result

    def _check_supported_year(self) -> None:
        # libcudf calendar kernels represent years with int16. Nanosecond
        # timestamps are always within that range; wider resolutions may not
        # be. Reject those inputs so cudf.pandas can use pandas' wider calendar.
        if self.time_unit == "ns" or len(self) == self.null_count:
            return
        unit = cast('Literal["s", "ms", "us"]', self.time_unit)
        lower = int(np.datetime64("-32768-01-01", unit).astype(np.int64))
        upper = int(np.datetime64("32768-01-01", unit).astype(np.int64))
        lo, hi = self._calendar_time.astype(np.dtype(np.int64)).minmax()
        if lo < lower or hi >= upper:
            raise NotImplementedError(
                "Calendar operations outside the int16 year range are not supported"
            )

    def as_datetime_column(self, dtype: np.dtype) -> DatetimeColumn:
        if dtype == self.dtype:
            return self
        elif isinstance(dtype, pd.DatetimeTZDtype):
            raise TypeError(
                "Cannot use .astype to convert from timezone-naive dtype to timezone-aware dtype. "
                "Use tz_localize instead."
            )
        target_unit = (
            np.datetime_data(dtype)[0]
            if isinstance(dtype, np.dtype)
            else dtype.pyarrow_dtype.unit
        )
        if (
            len(self) != self.null_count
            and unit_to_nanoseconds_conversion[target_unit]
            < unit_to_nanoseconds_conversion[self.time_unit]
        ):
            # Casting to a finer resolution multiplies the underlying
            # int64 values and can silently wrap around. pandas
            # bounds-checks every narrowing conversion
            # (astype_overflowsafe) and raises instead. Compare on the
            # integer view: a host round-trip through pd.Timestamp can
            # itself overflow for extreme values.
            lo, hi = self.astype(np.dtype(np.int64)).minmax()
            bound = np.iinfo(np.int64).max // (
                unit_to_nanoseconds_conversion[self.time_unit]
                // unit_to_nanoseconds_conversion[target_unit]
            )
            offender = None
            if hi > bound:
                offender = np.datetime64(int(hi), self.time_unit)  # type: ignore[call-overload]
            elif lo < -bound:
                offender = np.datetime64(int(lo), self.time_unit)  # type: ignore[call-overload]
            if offender is not None:
                raise pd.errors.OutOfBoundsDatetime(
                    f"Out of bounds {_unit_to_name[target_unit]} "
                    f"timestamp: {str(offender).replace('T', ' ')}"
                )
        return self.cast(dtype=dtype)  # type: ignore[return-value]

    def as_timedelta_column(self, dtype: np.dtype) -> None:  # type: ignore[override]
        raise TypeError(
            f"cannot astype a datetimelike from {self.dtype} to {dtype}"
        )

    @functools.cached_property
    def _strftime_names(self) -> plc.Column:
        """Strftime names for %A, %a, %B, %b"""
        return plc.Column.from_iterable_of_py(
            [
                nl_langinfo(loc)
                for loc in (
                    locale.AM_STR,
                    locale.PM_STR,
                    locale.DAY_1,
                    locale.DAY_2,
                    locale.DAY_3,
                    locale.DAY_4,
                    locale.DAY_5,
                    locale.DAY_6,
                    locale.DAY_7,
                    locale.ABDAY_1,
                    locale.ABDAY_2,
                    locale.ABDAY_3,
                    locale.ABDAY_4,
                    locale.ABDAY_5,
                    locale.ABDAY_6,
                    locale.ABDAY_7,
                    locale.MON_1,
                    locale.MON_2,
                    locale.MON_3,
                    locale.MON_4,
                    locale.MON_5,
                    locale.MON_6,
                    locale.MON_7,
                    locale.MON_8,
                    locale.MON_9,
                    locale.MON_10,
                    locale.MON_11,
                    locale.MON_12,
                    locale.ABMON_1,
                    locale.ABMON_2,
                    locale.ABMON_3,
                    locale.ABMON_4,
                    locale.ABMON_5,
                    locale.ABMON_6,
                    locale.ABMON_7,
                    locale.ABMON_8,
                    locale.ABMON_9,
                    locale.ABMON_10,
                    locale.ABMON_11,
                    locale.ABMON_12,
                )
            ]
        )

    def strftime(self, format: str, dtype: DtypeObj) -> StringColumn:
        if format is None and cudf.get_option("mode.pandas_compatible"):
            return self.as_string_column(dtype)
        return self._strftime_local(format, dtype, tz_aware=False)

    def _strftime_local(
        self, format: str, dtype: DtypeObj, *, tz_aware: bool
    ) -> StringColumn:
        if len(self) == 0:
            return super().strftime(format, dtype)
        if cudf.get_option(
            "mode.pandas_compatible"
        ) and self.null_count == len(self):
            return cast("StringColumn", column_empty(len(self), dtype))
        if (
            cudf.get_option("mode.pandas_compatible")
            and not isinstance(self.dtype, pd.ArrowDtype)
            and self.time_unit != "ns"
        ):
            unit = cast('Literal["s", "ms", "us"]', self.time_unit)
            ticks = self.astype(np.dtype("int64"))
            lo, hi = ticks.minmax()
            first = int(np.datetime64("0001-01-01", unit).astype(np.int64))
            last = int(np.datetime64("10000-01-01", unit).astype(np.int64))
            basic = (
                format
                in (
                    "%Y-%m-%d",
                    "%Y-%m-%d %H:%M:%S",
                    "%Y-%m-%d %H:%M:%S.%f",
                )
                and not tz_aware
            )
            if (
                lo < first
                or hi >= last
                or (
                    basic
                    and not PANDAS_GE_31
                    and lo
                    < int(np.datetime64("1000-01-01", unit).astype(np.int64))
                )
            ):
                if not (
                    basic
                    or PANDAS_GE_31
                    and re.fullmatch(r"(?:[^%]|%[%YmdHMSfN])*(?:%)?", format)
                ):
                    raise NotImplementedError(
                        "strftime not yet supported for these dates and format"
                    )
                # Shift into a representative Gregorian cycle so libcudf's
                # int16 calendar year also works for distant dates. Avoid
                # subtracting a positive origin from a minimum int64 tick.
                day = 86_400 * (
                    1_000_000_000 // unit_to_nanoseconds_conversion[unit]
                )
                origin = int(np.datetime64("2000-01-01", "D").astype(np.int64))
                cycle = 146_097 * day
                years = ((ticks // day - origin) // 146_097) * 400
                shifted = (
                    ((ticks % cycle - origin * day) % cycle) + origin * day
                ).astype(self.dtype)
                return cast("DatetimeColumn", shifted)._strftime_year(
                    format, dtype, years
                )
        return self._strftime_native(format, dtype)

    def _strftime_year(
        self, format: str, dtype: DtypeObj, years: ColumnBase
    ) -> StringColumn:
        # Keep escaped percent signs literal and substitute only real %Y
        # directives. pandas 3.1 counts a negative sign in the field width.
        chunks = [""]
        for part in re.split(r"(%(?:.|$))", format, flags=re.DOTALL):
            if part == "%Y":
                chunks.append("")
            else:
                chunks[-1] += "%%" if part == "%" else part
        if len(chunks) == 1 and format:
            return self._strftime_native(chunks[0], dtype)
        year = (
            self._get_dt_field(plc.datetime.DatetimeComponent.YEAR) + years
        ).astype(pd.StringDtype(na_value=np.nan))
        if PANDAS_GE_31:
            year = cast("StringColumn", year).zfill(4)
        parts = (
            [] if format else [cast("StringColumn", year).slice_strings(0, 0)]
        )
        for i, chunk in enumerate(chunks):
            if i:
                parts.append(year)
            if chunk:
                parts.append(self._strftime_native(chunk, dtype))
        result = parts[0]
        for part in parts[1:]:
            result = result + part
        return cast(
            "StringColumn", ColumnBase.create(result.plc_column, dtype)
        )

    def _strftime_native(self, format: str, dtype: DtypeObj) -> StringColumn:
        if (
            PANDAS_GE_31
            and "%N" in format
            and cudf.get_option("mode.pandas_compatible")
            and not isinstance(self.dtype, pd.ArrowDtype)
        ):
            # libcudf retains the previous fractional width for bare %f.
            # Give each pandas directive its own width and keep %% literal.
            directives = {"%%": "%%", "%N": "%9f", "%f": "%6f"}
            format = re.sub(
                r"%[%Nf]", lambda match: directives[match[0]], format
            )
        if re.search("%[aAbB]", format):
            names = self._strftime_names
        else:
            names = plc.Column.from_scalar(
                plc.Scalar.from_py(None, plc.DataType(plc.TypeId.STRING)), 0
            )
        with self.access(mode="read", scope="internal"):
            return cast(
                "cudf.core.column.string.StringColumn",
                ColumnBase.create(
                    plc.strings.convert.convert_datetime.from_timestamps(
                        self.plc_column,
                        format,
                        names,
                    ),
                    dtype,
                ),
            )

    def _get_string_format(self) -> str:
        format = _dtype_to_format_conversion.get(
            self.dtype.name, "%Y-%m-%d %H:%M:%S"
        )
        if cudf.get_option("mode.pandas_compatible"):
            if format.endswith("f"):
                sub_second_res_len = 3
            else:
                sub_second_res_len = 0

            has_nanos = self.time_unit == "ns" and self.nanosecond.any()
            has_micros = (
                self.time_unit in {"ns", "us"} and self.microsecond.any()
            )
            has_millis = (
                self.time_unit in {"ns", "us", "ms"} and self.millisecond.any()
            )
            has_seconds = self.second.any()
            has_minutes = self.minute.any()
            has_hours = self.hour.any()
            if sub_second_res_len:
                if has_nanos:
                    # format should be intact and rest of the
                    # following conditions shouldn't execute.
                    pass
                elif has_micros:
                    format = format[:-sub_second_res_len] + "%6f"
                elif has_millis:
                    format = format[:-sub_second_res_len] + "%3f"
                elif has_seconds or has_minutes or has_hours:
                    format = format[:-4]
                else:
                    format = format.split(" ")[0]
            elif not (has_seconds or has_minutes or has_hours):
                format = format.split(" ")[0]
        return format

    def as_string_column(
        self, dtype: DtypeObj, *, format: str | None = None
    ) -> StringColumn:
        if (
            cudf.get_option("mode.pandas_compatible")
            and isinstance(dtype, np.dtype)
            and dtype.kind == "O"
        ):
            raise TypeError(
                f"Cannot astype a datetimelike from {self.dtype} to {dtype}"
            )
        if format is None:
            format = self._get_string_format()
        if isinstance(dtype, np.dtype) and dtype.kind == "U":
            dtype = np.dtype("object")
        if cudf.get_option("mode.pandas_compatible") and format.endswith(
            ("%3f", "%6f")
        ):
            fraction = self.strftime(format[:-3] + "%f", dtype)
            return (
                fraction.slice_strings(0, -3)
                if format.endswith("%3f")
                else fraction
            )
        return self.strftime(format, dtype)

    def _binaryop(self, other: ColumnBinaryOperand, op: str) -> ColumnBase:
        reflect, op = self._check_reflected_op(op)

        if isinstance(
            other, (pd.tseries.offsets.Tick, pd.tseries.offsets.Week)
        ):
            other = cudf.DateOffset._from_pandas_ticks_or_weeks(other)
        if isinstance(other, cudf.DateOffset):
            return other._datetime_binop(self, op, reflect=reflect)

        pandas_compatible = cudf.get_option("mode.pandas_compatible")

        # pandas raises TypeError on inequality ops against None / NaN
        # (which are not datetime-like). Equality ops still allow these
        # by returning False/True.
        if (
            pandas_compatible
            and op in {"__lt__", "__le__", "__gt__", "__ge__"}
            and (
                other is None or (isinstance(other, float) and np.isnan(other))
            )
        ):
            raise TypeError(
                f"Invalid comparison between dtype={self.dtype} and "
                f"{type(other).__name__}"
            )

        _raise_on_invalid_ordering_scalar(self.dtype, other, op)
        # pandas treats a bare ``datetime.date`` as not comparable with a
        # datetime64 column — ``==`` yields all False, ``!=`` yields all
        # True. Short-circuit here so cudf doesn't implicitly promote the
        # date to a midnight datetime and produce a spurious match.
        if (
            op in {"__eq__", "__ne__"}
            and isinstance(other, datetime.date)
            and not isinstance(other, datetime.datetime)
        ):
            fill_value = op == "__ne__"
            result = self._all_bools_with_nulls(
                self, bool_fill_value=fill_value
            )
            return result.fillna(fill_value)
        other = self._normalize_binop_operand(other)
        if other is NotImplemented:
            return NotImplemented

        # tz-mismatch detection: pandas raises TypeError when comparing or
        # adding/subtracting tz-naive vs tz-aware datetime-like operands.
        if pandas_compatible:
            self_is_tz = isinstance(self, DatetimeTZColumn)
            # Ternary (True/False/None) is required here: True/False
            # differentiate tz-aware vs tz-naive datetime-like operands, while
            # None means the operand is not datetime-like at all (and so the
            # tz-mismatch check should be skipped).
            other_is_tz_dt: bool | None = None
            if isinstance(other, DatetimeColumn):
                other_is_tz_dt = isinstance(other, DatetimeTZColumn)
            elif isinstance(other, pa.Scalar) and pa.types.is_timestamp(
                other.type
            ):
                other_is_tz_dt = other.type.tz is not None
            if other_is_tz_dt is not None and self_is_tz != other_is_tz_dt:
                if op in {"__lt__", "__le__", "__gt__", "__ge__"}:
                    raise TypeError(
                        f"Invalid comparison between dtype={self.dtype} and "
                        f"{type(other).__name__}"
                    )
                if op in {"__sub__"}:
                    raise TypeError(
                        "Cannot subtract tz-naive and tz-aware "
                        "datetime-like objects"
                    )

        other_is_null_scalar = False
        if reflect:
            lhs = other
            rhs = self
            if isinstance(lhs, pa.Scalar):
                lhs_unit = lhs.type.unit
                other_dtype = cudf_dtype_from_pa_type(lhs.type)
                other_is_null_scalar = is_na_like(lhs)
            else:
                lhs_unit = getattr(lhs, "time_unit", None)
                other_dtype = lhs.dtype
            rhs_unit = getattr(rhs, "time_unit", None)
        else:
            lhs = self
            rhs = other  # type: ignore[assignment]
            if isinstance(rhs, pa.Scalar):
                rhs_unit = rhs.type.unit
                other_dtype = cudf_dtype_from_pa_type(rhs.type)
                other_is_null_scalar = is_na_like(rhs)
            else:
                rhs_unit = getattr(rhs, "time_unit", None)
                other_dtype = rhs.dtype
            lhs_unit = getattr(lhs, "time_unit", None)

        other_is_timedelta = other_dtype.kind == "m"
        other_is_datetime64 = other_dtype.kind == "M"

        # Determine tz awareness of each operand. pandas raises for any
        # datetime-datetime operation (subtraction, ordering comparison)
        # that mixes a tz-aware and a tz-naive operand, and preserves the
        # tz when adding/subtracting a timedelta.
        self_is_tz = is_dtype_obj_datetime_tz(self.dtype)
        other_is_tz = is_dtype_obj_datetime_tz(other_dtype)
        if (
            other_is_datetime64
            and self_is_tz != other_is_tz
            and not other_is_null_scalar
            and op in {"__sub__", "__lt__", "__le__", "__gt__", "__ge__"}
        ):
            raise TypeError(
                "Invalid comparison between tz-naive and tz-aware "
                "datetime-like objects."
            )

        def _preserve_tz(result_dtype: np.dtype) -> DtypeObj:
            # When the operation should yield another datetime and self
            # is tz-aware, carry the tz forward with the resolved unit.
            if self_is_tz and result_dtype.kind == "M":
                tz_dtype = cast("pd.DatetimeTZDtype", self.dtype)
                unit = np.datetime_data(
                    cast("np.dtype[np.datetime64]", result_dtype)
                )[0]
                return pd.DatetimeTZDtype(unit, tz_dtype.tz)
            return result_dtype

        out_dtype = None
        if (
            other_is_datetime64
            and self_is_tz != other_is_tz
            and not other_is_null_scalar
            and op in {"__eq__", "__ne__"}
        ):
            # pandas treats tz-aware and tz-naive datetimes as unequal;
            # short-circuit instead of byte-comparing the UTC values.
            fill_value = op == "__ne__"
            other_col = other if isinstance(other, ColumnBase) else self
            result = self._all_bools_with_nulls(
                other_col, bool_fill_value=fill_value
            )
            return result.fillna(fill_value)
        if op in _EQUALITY_OPS and other_is_datetime64:
            # An Arrow timestamp on either side produces a nullable Arrow bool.
            source_dtype = (
                other_dtype
                if isinstance(other_dtype, pd.ArrowDtype)
                else self.dtype
            )
            out_dtype = get_dtype_of_same_kind(
                source_dtype, np.dtype(np.bool_)
            )
        elif op == "__add__" and (other_is_timedelta or other_is_null_scalar):
            # The only thing we can add to a datetime is a timedelta. This
            # operation is symmetric, i.e. we allow `datetime + timedelta` or
            # `timedelta + datetime`. Both result in DatetimeColumns.
            out_dtype = get_dtype_of_same_kind(
                self.dtype,
                _preserve_tz(
                    np.dtype(
                        f"datetime64[{_resolve_binop_resolution(lhs_unit, rhs_unit)}]"  # type: ignore[arg-type]
                    )
                ),
            )
            if other_is_null_scalar:
                # return a column with all nulls in the size of `self`
                return column_empty(len(self), out_dtype)
        elif op == "__sub__":
            # Subtracting a datetime from a datetime results in a timedelta.
            if other_is_datetime64:
                out_dtype = get_dtype_of_same_kind(
                    self.dtype,
                    np.dtype(
                        f"timedelta64[{_resolve_binop_resolution(lhs_unit, rhs_unit)}]"  # type: ignore[arg-type]
                    ),
                )
                if other_is_null_scalar:
                    # return a column with all nulls in the size of `self`
                    return column_empty(len(self), out_dtype)
            # We can subtract a timedelta from a datetime, but not vice versa.
            # Not only is subtraction antisymmetric (as is normal), it is only
            # well-defined if this operation was not invoked via reflection.
            elif other_is_timedelta and not reflect:
                out_dtype = get_dtype_of_same_kind(
                    self.dtype,
                    _preserve_tz(
                        np.dtype(
                            f"datetime64[{_resolve_binop_resolution(lhs_unit, rhs_unit)}]"  # type: ignore[arg-type]
                        )
                    ),
                )
                if other_is_null_scalar:
                    # return a column with all nulls in the size of `self`
                    return column_empty(len(self), out_dtype)
        elif op in {
            "__eq__",
            "__ne__",
            "NULL_EQUALS",
            "NULL_NOT_EQUALS",
        }:
            out_dtype = get_dtype_of_same_kind(self.dtype, np.dtype(np.bool_))
            if isinstance(other, ColumnBase) and not isinstance(
                other, DatetimeColumn
            ):
                fill_value = op in ("__ne__", "NULL_NOT_EQUALS")
                result = self._all_bools_with_nulls(
                    other, bool_fill_value=fill_value
                )
                result = result.fillna(fill_value)
                return result

        if out_dtype is None:
            return NotImplemented

        lhs_binop: plc.Scalar | ColumnBase = (
            pa_scalar_to_plc_scalar(lhs) if isinstance(lhs, pa.Scalar) else lhs
        )
        rhs_binop: plc.Scalar | ColumnBase = (
            pa_scalar_to_plc_scalar(rhs) if isinstance(rhs, pa.Scalar) else rhs
        )

        result_col = binaryop.binaryop(lhs_binop, rhs_binop, op, out_dtype)
        if out_dtype.kind != "b" and op == "__add__":
            return result_col
        elif (
            out_dtype.kind == "b"
            and op in _EQUALITY_OPS
            and not is_pandas_nullable_extension_dtype(out_dtype)
        ):
            return result_col.fillna(op == "__ne__")
        else:
            return result_col

    def _find_ambiguous_and_nonexistent(
        self, zone_name: str
    ) -> tuple[NumericalColumn, NumericalColumn] | tuple[bool, bool]:
        """
        Recognize ambiguous and nonexistent timestamps for the given timezone.

        Returns a tuple of columns, both of "bool" dtype and of the same
        size as `self`, that respectively indicate ambiguous and
        nonexistent timestamps in `self` with the value `True`.

        Ambiguous and/or nonexistent timestamps are only possible if any
        transitions occur in the time zone database for the given timezone.
        If no transitions occur, the tuple `(False, False)` is returned.
        """
        table = _get_tz_data(zone_name)
        transition_times, offsets = table.times, table.offsets
        if len(offsets) == 1:  # no transitions
            return False, False

        transition_times, offsets, old_offsets = (
            transition_times.slice(1, len(transition_times)),
            offsets.slice(1, len(offsets)),
            offsets.slice(0, len(offsets) - 1),
        )

        # Assume we have two clocks at the moment of transition:
        # - Clock 1 is turned forward or backwards correctly
        # - Clock 2 makes no changes
        clock_1 = transition_times + offsets
        clock_2 = transition_times + old_offsets

        # At the start of an ambiguous time period, Clock 1 (which has
        # been turned back) reads less than Clock 2:
        cond = clock_1 < clock_2
        ambiguous_begin = clock_1.apply_retention_mask(cond)

        # The end of an ambiguous time period is what Clock 2 reads at
        # the moment of transition:
        ambiguous_end = clock_2.apply_retention_mask(cond)
        seconds = table.lookup_seconds(self)
        ambiguous = seconds.label_bins(
            left_edge=ambiguous_begin,
            left_inclusive=True,
            right_edge=ambiguous_end,
            right_inclusive=False,
        ).notnull()

        # At the start of a non-existent time period, Clock 2 reads less
        # than Clock 1 (which has been turned forward):
        cond = clock_1 > clock_2
        nonexistent_begin = clock_2.apply_retention_mask(cond)

        # The end of the non-existent time period is what Clock 1 reads
        # at the moment of transition:
        nonexistent_end = clock_1.apply_retention_mask(cond)
        nonexistent = seconds.label_bins(
            left_edge=nonexistent_begin,
            left_inclusive=True,
            right_edge=nonexistent_end,
            right_inclusive=False,
        ).notnull()

        return ambiguous, nonexistent  # type: ignore[return-value]

    def _check_timezone_localization_bounds(
        self, tzname: str, *, removing_timezone: bool = False
    ) -> None:
        if (
            PANDAS_GE_31
            and cudf.get_option("mode.pandas_compatible")
            and self.null_count < len(self)
        ):
            ticks = cast("NumericalColumn", self.astype(np.dtype(np.int64)))
            lower, upper = ticks.minmax()
            ticks_per_second = (
                unit_to_nanoseconds_conversion["s"]
                // unit_to_nanoseconds_conversion[self.time_unit]
            )
            one_day = 86_400 * ticks_per_second
            limits = np.iinfo(np.int64)
            if lower <= limits.min + one_day or upper >= limits.max - one_day:
                offsets = _get_tz_data(tzname).offsets
                if len(offsets) == 1:
                    # Removing a timezone is checked by _local_time. When
                    # attaching one, UTC = wall time - offset. Use Python
                    # integers so the check itself cannot overflow.
                    if not removing_timezone:
                        offset_seconds = int(
                            offsets.element_indexing(0)
                            // np.timedelta64(1, "s")
                        )
                        offset = offset_seconds * ticks_per_second
                        minimum = (
                            limits.min
                            if isinstance(self.dtype, pd.ArrowDtype)
                            else limits.min + 1
                        )
                        if int(lower) - offset < minimum:
                            raise pd.errors.OutOfBoundsDatetime(
                                "UTC time underflows past the minimum timestamp"
                            )
                        if int(upper) - offset > limits.max:
                            raise pd.errors.OutOfBoundsDatetime(
                                "UTC time overflows past the maximum timestamp"
                            )
                    return
                # Offset arithmetic can wrap or land on the reserved NaT
                # value. pandas also resolves historical and future rules
                # at these boundaries, beyond the cached transition table.
                raise NotImplementedError(
                    "Timezone localization near datetime bounds requires pandas"
                )

    def _resolve_arrow_dst(
        self,
        zone: str,
        ambiguous: NumericalColumn | bool,
        nonexistent: NumericalColumn | bool,
        policy: str,
    ) -> DatetimeColumn:
        if isinstance(ambiguous, bool) or isinstance(nonexistent, bool):
            return self  # No transitions in this zone.
        errors = ambiguous | nonexistent if policy == "raise" else ambiguous
        if errors.any():
            # Arrow reports the last offending wall time and both candidate
            # offsets. Only this one timestamp is transferred to the host.
            pos = errors.find_last_value(True)
            ts = cast("pa.TimestampArray", self.slice(pos, pos + 1).to_arrow())
            pc.assume_timezone(ts, zone)
        if policy == "raise" or not nonexistent.any():
            return self

        # Every time in a spring-forward gap maps to the transition instant
        # (forward) or the last representable tick before it (backward).
        table = _get_tz_data(zone)
        missing = self.apply_retention_mask(nonexistent)
        seconds = table.lookup_seconds(missing)
        ends = table.times + table.offsets
        indices = ends.searchsorted(seconds, side="right")
        offset_indices = indices if policy == "shift_forward" else indices - 1
        boundary = table.times.take(indices) + table.offsets.take(
            offset_indices
        )
        # Restore the original 400-year cycle for recurring TZif footers.
        wall = missing.cast(np.dtype("datetime64[s]")) + (boundary - seconds)
        wall = wall.cast(self.dtype)
        if policy == "shift_backward":
            unit = cast('Literal["s", "ms", "us", "ns"]', self.time_unit)
            wall = wall - np.timedelta64(1, unit)
        return self._scatter_by_column(nonexistent, wall)

    def tz_localize(
        self,
        tz: str | None,
        ambiguous: Literal["NaT", "raise"] = "NaT",
        nonexistent: Literal[
            "NaT", "raise", "shift_forward", "shift_backward"
        ] = "NaT",
    ) -> DatetimeColumn | DatetimeTZColumn:
        if tz is None:
            return self.copy()
        is_arrow = isinstance(self.dtype, pd.ArrowDtype)
        arrow_raise = (
            is_arrow
            and ambiguous == "raise"
            and cudf.get_option("mode.pandas_compatible")
        )
        if not arrow_raise:
            _check_ambiguous_and_nonexistent(ambiguous, nonexistent)
        if str(tz) == "UTC":
            dtype = pd.DatetimeTZDtype(self.time_unit, tz)
            if not cudf.get_option("mode.pandas_compatible"):
                dtype = get_compatible_timezone(dtype)
            if is_arrow:
                dtype = pd.ArrowDtype(pa.timestamp(self.time_unit, tz))  # type: ignore[call-overload]
            return cast(
                "DatetimeTZColumn", ColumnBase.create(self.plc_column, dtype)
            )
        dtype = get_compatible_timezone(pd.DatetimeTZDtype(self.time_unit, tz))
        tzname = dtype.tz.key
        self._check_timezone_localization_bounds(tzname)
        ambiguous_col, nonexistent_col = self._find_ambiguous_and_nonexistent(
            tzname
        )
        if arrow_raise:
            localized = self._resolve_arrow_dst(
                tzname, ambiguous_col, nonexistent_col, nonexistent
            )
        else:
            localized = self._scatter_by_column(
                self.isnull() | (ambiguous_col | nonexistent_col),
                plc.Scalar.from_py(
                    None, dtype=dtype_to_pylibcudf_type(self.dtype)
                ),
            )

        table = _get_tz_data(tzname)
        transition_times, offsets = table.times, table.offsets
        # TZif transitions have second precision. Casting the table into
        # finer units can overflow its future entries and break sortedness.
        transition_times_local = transition_times + offsets
        indices = (
            transition_times_local.searchsorted(
                table.lookup_seconds(localized), side="right"
            )
            - 1
        ).clip(0, None)
        offsets_to_utc = offsets.take(indices, nullify=True)
        gmt_data = localized - offsets_to_utc
        if is_arrow:
            dtype = pd.ArrowDtype(pa.timestamp(self.time_unit, tz))  # type: ignore[call-overload]
        result = cast(
            "DatetimeTZColumn", ColumnBase.create(gmt_data.plc_column, dtype)
        )
        # Avoid re-computing local times from UTC times
        result._local_time = localized
        return result

    def tz_convert(self, tz: str | None) -> DatetimeColumn:
        raise TypeError(
            "Cannot convert tz-naive timestamps, use tz_localize to localize"
        )


class DatetimeTZColumn(DatetimeColumn):
    def element_indexing(self, index: int) -> ScalarLike:
        value = super().element_indexing(index)
        if (
            isinstance(value, pd.Timestamp)
            and isinstance(self.dtype, pd.DatetimeTZDtype)
            and value.tz is not self.dtype.tz
        ):
            # Arrow timestamps carry a zone name, not the column's tzinfo object.
            return value.tz_convert(self.dtype.tz)
        return value

    def fillna(
        self,
        fill_value: ScalarLike | ColumnLike,
        method: plc.replace.ReplacePolicy | None = None,
        *,
        include_nan: bool = True,
    ) -> Self:
        if (
            self.null_count
            and isinstance(self.dtype, pd.DatetimeTZDtype)
            and isinstance(fill_value, DatetimeTZColumn)
            and isinstance(fill_value.dtype, pd.DatetimeTZDtype)
            and self.tz == fill_value.tz
            and self.time_unit != fill_value.time_unit
        ):
            ratio = (
                unit_to_nanoseconds_conversion[self.time_unit]
                // unit_to_nanoseconds_conversion[fill_value.time_unit]
            )
            if (
                ratio > 1
                and (
                    fill_value._utc_time.astype(np.dtype(np.int64)) % ratio
                    != 0
                ).any()
            ):
                if cudf.get_option("mode.pandas_compatible"):
                    _warn_pandas_31_deprecation(
                        f"'DatetimeArray' is not supported as a fill value for "
                        f"{self.dtype} dtype. In a future version, calling "
                        "fillna with an incompatible value will raise. "
                        "Explicitly cast to a common dtype before filling."
                    )
                return cast("Self", self.astype(fill_value.dtype)).fillna(
                    fill_value, method, include_nan=include_nan
                )
        return super().fillna(fill_value, method, include_nan=include_nan)

    @property
    def _calendar_time(self) -> DatetimeColumn:
        return self._local_time

    def _round_dt(
        self,
        round_func: Callable[
            [plc.Column, plc.datetime.RoundingFrequency], plc.Column
        ],
        freq: str,
    ) -> ColumnBase:
        # Rounding must operate on the local wall-clock time and then be
        # re-localized to the original timezone to match pandas semantics.
        rounded_local = cast(
            "DatetimeColumn", self._local_time._round_dt(round_func, freq)
        )
        return rounded_local.tz_localize(str(self.tz))

    def to_pandas(
        self,
        *,
        nullable: bool = False,
        arrow_type: bool = False,
    ) -> pd.Index:
        if arrow_type or isinstance(self.dtype, pd.ArrowDtype):
            return super().to_pandas(nullable=nullable, arrow_type=arrow_type)
        elif nullable and not arrow_type:
            raise NotImplementedError(
                "There is no nullable pandas type for datetime with timezone."
            )
        else:
            return (
                self._utc_time.to_pandas()
                .tz_localize("UTC")
                .tz_convert(self.tz)
            )

    @functools.cached_property
    def time_unit(self) -> str:
        if isinstance(self.dtype, pd.DatetimeTZDtype):
            return self.dtype.unit
        return super().time_unit

    @property
    def _utc_time(self) -> DatetimeColumn:
        """Return UTC time as naive timestamps."""
        if isinstance(self.dtype, pd.ArrowDtype):
            target_dtype: DtypeObj = pd.ArrowDtype(
                pa.timestamp(self.time_unit)  # type: ignore[call-overload]
            )
        else:
            target_dtype = _get_base_dtype(self.dtype)
        return cast(
            "DatetimeColumn",
            DatetimeColumn.create(
                self.plc_column, target_dtype, validate=False
            ),
        )

    def _utc_offsets(self) -> TimeDeltaColumn:
        """Return the UTC offset at each timestamp."""
        table = _get_tz_data(str(self.tz))
        transition_times, offsets = table.times, table.offsets
        indices = (
            transition_times.searchsorted(
                table.lookup_seconds(self._utc_time), side="right"
            )
            - 1
        ).clip(0, None)
        return cast("TimeDeltaColumn", offsets.take(indices, nullify=True))

    def _local_time_from_offsets(
        self, offsets: TimeDeltaColumn
    ) -> DatetimeColumn:
        """Apply UTC offsets, rejecting wall times outside the timestamp range."""
        utc = self._utc_time
        local = cast("DatetimeColumn", utc + offsets)
        zero = np.timedelta64(0, "s")
        out_of_bounds = ((offsets > zero) & (local < utc)) | (
            (offsets < zero) & (local > utc)
        )
        if not isinstance(self.dtype, pd.ArrowDtype):
            # Only NumPy-backed timestamps reserve the minimum tick for NaT.
            out_of_bounds |= (
                local.astype(np.dtype("int64")) == np.iinfo(np.int64).min
            )
        if out_of_bounds.any():
            raise pd.errors.OutOfBoundsDatetime(
                "Local time is outside the supported datetime range"
            )
        return local

    @functools.cached_property
    def _local_time(self) -> DatetimeColumn:
        """Return the local time as naive timestamps."""
        if str(self.tz) == "UTC":
            return self._utc_time
        return self._local_time_from_offsets(self._utc_offsets())

    def as_string_column(
        self, dtype: DtypeObj, *, format: str | None = None
    ) -> StringColumn:
        return self._local_time.as_string_column(dtype, format=format)

    def strftime(self, format: str, dtype: DtypeObj) -> StringColumn:
        if len(self) == 0:
            return super().strftime(format, dtype)
        if format is None and cudf.get_option("mode.pandas_compatible"):
            raise NotImplementedError(
                "Default timezone-aware formatting requires pandas"
            )
        if re.search(r"(?<!%)%[zZ]", format):
            if (
                cudf.get_option("mode.pandas_compatible")
                and self.time_unit != "ns"
                and self.null_count < len(self)
            ):
                unit = cast('Literal["s", "ms", "us"]', self.time_unit)
                lo, hi = self._local_time.astype(np.dtype("int64")).minmax()
                if lo < int(
                    np.datetime64("0001-01-01", unit).astype(np.int64)
                ) or hi >= int(
                    np.datetime64("10000-01-01", unit).astype(np.int64)
                ):
                    raise NotImplementedError(
                        "strftime not yet supported for these dates and format"
                    )
            # The cudf strftime kernel operates on raw timestamps and has no
            # knowledge of the column's timezone, so it would format ``%z`` as
            # ``+0000`` and ``%Z`` as ``UTC``. Materialize through pandas to
            # get correct local times with timezone designators. This is the
            # slow path but it matches pandas semantics including DST.
            pd_result = self.to_pandas().strftime(format)
            return cast(
                "StringColumn",
                as_column(pd_result, dtype=dtype),
            )
        # No tz designator in the format; formatting on the local-time view
        # (wall-clock, tz-naive) produces the right answer.
        return self._local_time._strftime_local(format, dtype, tz_aware=True)

    def as_datetime_column(
        self, dtype: pd.ArrowDtype | pd.DatetimeTZDtype
    ) -> DatetimeColumn:
        if isinstance(dtype, pd.DatetimeTZDtype):
            dtype = get_compatible_timezone(dtype)
            if dtype.unit != self.time_unit:
                casted_plc = (
                    super()
                    .as_datetime_column(_get_base_dtype(dtype))
                    .plc_column
                )
                casted = cast(
                    "DatetimeTZColumn", ColumnBase.create(casted_plc, dtype)
                )
            else:
                casted = self
            return casted.tz_convert(str(dtype.tz))
        elif isinstance(dtype, pd.ArrowDtype):
            if dtype.pyarrow_dtype.tz != str(self.tz):
                raise NotImplementedError(
                    "Casting to a different timezone with ArrowDtype is not supported."
                )
            column: DatetimeColumn = self
            if dtype.pyarrow_dtype.unit != self.time_unit:
                column = super().as_datetime_column(_get_base_dtype(dtype))
            return cast(
                "DatetimeTZColumn", ColumnBase.create(column.plc_column, dtype)
            )
        raise TypeError(
            "Cannot use .astype to convert from timezone-aware dtype to timezone-naive dtype. "
            "Use tz_localize(None) instead."
        )

    def _get_dt_field(
        self, field: plc.datetime.DatetimeComponent
    ) -> ColumnBase:
        with self._local_time.access(
            mode="read", scope="internal"
        ) as local_time:
            plc_result = plc.datetime.extract_datetime_component(
                local_time.plc_column,
                field,
            )
            result = ColumnBase.create(
                plc_result, dtype_from_pylibcudf_column(plc_result)
            )
            # cast to int32 for pandas compatibility (no-op if already int32)
            result = result.astype(
                get_dtype_of_same_kind(self.dtype, np.dtype("int32"))
            )
            return result

    def __repr__(self) -> str:
        # Arrow prints the UTC timestamps, but we want to print the
        # local timestamps:
        arr = self._local_time.to_arrow().cast(
            pa.timestamp(self.time_unit, str(self.tz))
        )
        return (
            f"{object.__repr__(self)}\n{arr.to_string()}\ndtype: {self.dtype}"
        )

    def tz_localize(
        self,
        tz: str | None,
        ambiguous: Literal["NaT", "raise"] = "NaT",
        nonexistent: Literal[
            "NaT", "raise", "shift_forward", "shift_backward"
        ] = "NaT",
    ) -> DatetimeColumn:
        if tz is None:
            if str(self.tz) != "UTC":
                self._check_timezone_localization_bounds(
                    str(self.tz), removing_timezone=True
                )
            return self._local_time
        if (
            isinstance(self.dtype, pd.ArrowDtype)
            and ambiguous == "raise"
            and cudf.get_option("mode.pandas_compatible")
        ):
            raise pa.ArrowInvalid(
                f"Timestamps already have a timezone: '{self.tz}'. Cannot localize to '{tz}'."
            )
        _check_ambiguous_and_nonexistent(ambiguous, nonexistent)
        raise ValueError(
            "Already localized. "
            "Use `tz_convert` to convert between time zones."
        )

    def tz_convert(self, tz: str | None) -> DatetimeColumn | DatetimeTZColumn:
        if tz is None:
            return self._utc_time
        elif tz == str(self.tz):
            return self.copy()

        if isinstance(self.dtype, pd.ArrowDtype):
            target_dtype: DtypeObj = pd.ArrowDtype(
                pa.timestamp(self.time_unit, tz)  # type: ignore[call-overload]
            )
        else:
            target_dtype = pd.DatetimeTZDtype(self.time_unit, tz)
            if (
                target_dtype.tz is not datetime.timezone.utc
                or not cudf.get_option("mode.pandas_compatible")
            ):
                target_dtype = get_compatible_timezone(target_dtype)
        return cast(
            "DatetimeTZColumn",
            ColumnBase.create(self.plc_column, target_dtype),
        )
