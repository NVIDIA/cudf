# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any, cast

import cupy as cp
import numpy as np
import pandas as pd
import pyarrow as pa

import pylibcudf as plc

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.core._internals import binaryop
from cudf.core.buffer import as_buffer
from cudf.core.column.column import (
    ColumnBase,
    PylibcudfFunction,
    as_column,
    fixed_dtype_policy,
)
from cudf.core.column.temporal_base import (
    TemporalBaseColumn,
    _raise_on_invalid_ordering_scalar,
)
from cudf.core.dtypes import Decimal128Dtype
from cudf.errors import MixedTypeError
from cudf.utils.dtypes import (
    cudf_dtype_from_pa_type,
    cudf_dtype_to_pa_type,
    dtype_to_pylibcudf_type,
    find_common_type,
    get_dtype_of_same_kind,
    is_pandas_nullable_extension_dtype,
)
from cudf.utils.scalar import pa_scalar_to_plc_scalar
from cudf.utils.temporal import unit_to_nanoseconds_conversion
from cudf.utils.utils import _EQUALITY_OPS, is_na_like

if TYPE_CHECKING:
    from typing import Literal

    from cudf._typing import (
        ColumnBinaryOperand,
        DatetimeLikeScalar,
        DtypeObj,
        ScalarLike,
    )
    from cudf.core.column.numerical import NumericalColumn
    from cudf.core.column.string import StringColumn


def _integer_bounds(column: ColumnBase) -> tuple[int, int]:
    with column.access(mode="read", scope="internal"):
        low, high = plc.reduce.minmax(column.plc_column)
        lo, hi = low.to_py(), high.to_py()
    if lo is None:
        return 0, 0
    assert isinstance(lo, int) and isinstance(hi, int)
    return lo, hi


@functools.cache
def get_np_td_unit_conversion(
    reso: str, dtype: np.dtype | None
) -> np.timedelta64:
    td = np.timedelta64(unit_to_nanoseconds_conversion[reso], "ns")
    if dtype is not None:
        return td.astype(dtype)
    return td


@cp.fuse()
def _total_seconds(ticks: cp.ndarray, pps: int) -> cp.ndarray:
    seconds, residual = cp.divmod(ticks, pps)
    floor = seconds.astype(cp.float64)
    result = floor + residual / pps
    # pandas keeps a fractional tick from rounding to either whole second.
    adjust = (
        (residual != 0)
        & (cp.abs(seconds) < 2**52)
        & ((result == floor) | (result == floor + 1))
    )
    direction = cp.where(result == floor, cp.inf, -cp.inf)
    return cp.where(adjust, cp.nextafter(result, direction), result)


class TimeDeltaColumn(TemporalBaseColumn):
    _NP_SCALAR = np.timedelta64
    _PD_SCALAR = pd.Timedelta
    _VALID_REDUCTIONS = {
        "median",
    }
    _VALID_BINARY_OPERATIONS = {
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__add__",
        "__sub__",
        "__mul__",
        "__mod__",
        "__truediv__",
        "__floordiv__",
        "__radd__",
        "__rsub__",
        "__rmul__",
        "__rmod__",
        "__rtruediv__",
        "__rfloordiv__",
    }

    def _reduce(
        self,
        op: str,
        skipna: bool = True,
        min_count: int = 0,
        **kwargs: Any,
    ) -> ScalarLike:
        # Pandas raises TypeError for certain unsupported timedelta reductions
        if op == "product":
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

    def __contains__(self, item: DatetimeLikeScalar) -> bool:
        try:
            # call-overload must be ignored because numpy stubs only accept literal
            # time unit strings, but we're passing self.time_unit which is valid at runtime
            item = self._NP_SCALAR(item, self.time_unit)  # type: ignore[call-overload]
        except ValueError:
            # If item cannot be converted to duration type
            # np.timedelta64 raises ValueError, hence `item`
            # cannot exist in `self`.
            return False
        return super().__contains__(item.to_numpy())

    def _check_mul_overflow(self, other: pa.Scalar | ColumnBase) -> None:
        limit = np.iinfo(np.int64).max

        def max_abs(column: ColumnBase) -> int:
            lo, hi = _integer_bounds(column)
            if hi > limit:
                # pandas converts unsigned factors to int64 before multiplying.
                raise pd.errors.OutOfBoundsTimedelta(
                    "Overflow in int64 multiplication"
                )
            return max(abs(lo), abs(hi))

        if isinstance(other, pa.Scalar):
            if not other.is_valid:
                return
            factor = abs(int(other.as_py()))
        else:
            factor = max_abs(other)

        if factor <= 1:
            return
        ticks = self.astype(self._UNDERLYING_DTYPE)
        if max_abs(ticks) * factor <= limit:
            return
        if not isinstance(other, pa.Scalar):
            # The extrema might occur on different rows. Only then check the
            # exact products, ignoring pairs containing a missing value.
            dtype = Decimal128Dtype(38, 0)
            products = ticks.astype(dtype) * other.astype(dtype)
            if products.is_all_null:
                return
            lo, hi = products.minmax()
            if -limit <= lo and hi <= limit:
                return
        raise pd.errors.OutOfBoundsTimedelta(
            "Overflow in int64 multiplication"
        )

    def _binaryop(self, other: ColumnBinaryOperand, op: str) -> ColumnBase:
        reflect, op = self._check_reflected_op(op)
        _raise_on_invalid_ordering_scalar(self.dtype, other, op)
        if (
            PANDAS_GE_31
            and op == "__mul__"
            and not isinstance(self.dtype, pd.ArrowDtype)
            and isinstance(other, (float, np.floating))
            and other.is_integer()
        ):
            other = int(other)
        if (
            PANDAS_GE_31
            and op == "__mul__"
            and not isinstance(self.dtype, pd.ArrowDtype)
            and isinstance(other, (int, np.integer))
            and not np.iinfo(np.int64).min
            <= int(other)
            <= np.iinfo(np.int64).max
        ):
            raise pd.errors.OutOfBoundsTimedelta(
                "Overflow in int64 multiplication"
            )
        other = self._normalize_binop_operand(other)
        if other is NotImplemented:
            return NotImplemented

        this: ColumnBinaryOperand = self
        out_dtype = None
        other_cudf_dtype = (
            cudf_dtype_from_pa_type(other.type)
            if isinstance(other, pa.Scalar)
            else other.dtype
        )
        other_is_null_scalar = is_na_like(other)
        if (
            isinstance(self.dtype, pd.ArrowDtype)
            or isinstance(other_cudf_dtype, pd.ArrowDtype)
        ) and op == "__mod__":
            raise NotImplementedError("ArrowDtype does not support modulo")

        if other_cudf_dtype.kind == "m":
            # TODO: pandas will allow these operators to work but return false
            # when comparing to non-timedelta dtypes. We should do the same.
            if op in {
                "__eq__",
                "__ne__",
                "__lt__",
                "__gt__",
                "__le__",
                "__ge__",
                "NULL_EQUALS",
                "NULL_NOT_EQUALS",
            }:
                out_dtype = get_dtype_of_same_kind(
                    self.dtype, np.dtype(np.bool_)
                )
            elif op == "__mod__":
                out_dtype = find_common_type((self.dtype, other_cudf_dtype))
            elif op in {"__truediv__", "__floordiv__"}:
                common_dtype = find_common_type((self.dtype, other_cudf_dtype))
                out_dtype = (
                    get_dtype_of_same_kind(self.dtype, np.dtype(np.float64))
                    if op == "__truediv__"
                    else self._UNDERLYING_DTYPE
                )
                this = self.astype(common_dtype).astype(out_dtype)
                if isinstance(other, pa.Scalar):
                    if other.is_valid:
                        # pyarrow.cast doesn't support casting duration to float
                        # so go through numpy
                        other_np = pa.array([other]).to_numpy(
                            zero_copy_only=False
                        )
                        other_np = other_np.astype(common_dtype).astype(
                            out_dtype
                        )
                        other = pa.array(other_np)[0]
                    else:
                        other = pa.scalar(
                            None, type=cudf_dtype_to_pa_type(out_dtype)
                        )
                else:
                    other = other.astype(common_dtype).astype(out_dtype)
            elif op in {"__add__", "__sub__"}:
                out_dtype = find_common_type((self.dtype, other_cudf_dtype))
        elif other_cudf_dtype.kind in {"f", "i", "u"}:
            if (
                PANDAS_GE_31
                and op == "__mul__"
                and other_cudf_dtype.kind in "iu"
                and not isinstance(self.dtype, pd.ArrowDtype)
                and not isinstance(other_cudf_dtype, pd.ArrowDtype)
            ):
                self._check_mul_overflow(other)
            if (
                PANDAS_GE_31
                and op == "__mul__"
                and other_cudf_dtype.kind == "f"
                and not isinstance(self.dtype, pd.ArrowDtype)
                and not isinstance(other_cudf_dtype, pd.ArrowDtype)
            ):
                factors = (
                    other.as_py() if isinstance(other, pa.Scalar) else other
                )
                products = self.astype(self._UNDERLYING_DTYPE) * factors
                if ((products >= 2.0**63) | (products <= -(2.0**63))).any():
                    raise pd.errors.OutOfBoundsTimedelta(
                        "Overflow in timedelta multiplication"
                    )
                return (
                    products.nans_to_nulls()
                    .cast(self._UNDERLYING_DTYPE)
                    .astype(self.dtype)
                )
            if op in {"__mul__", "__mod__", "__truediv__", "__floordiv__"}:
                out_dtype = self.dtype
            elif op in {"__eq__", "__ne__", "NULL_EQUALS", "NULL_NOT_EQUALS"}:
                if isinstance(other, ColumnBase) and not isinstance(
                    other, TimeDeltaColumn
                ):
                    fill_value = op in ("__ne__", "NULL_NOT_EQUALS")
                    result = self._all_bools_with_nulls(
                        other,
                        bool_fill_value=fill_value,
                    )
                    result = result.fillna(fill_value)
                    return result

        if out_dtype is None:
            return NotImplemented
        elif isinstance(other, pa.Scalar):
            other = pa_scalar_to_plc_scalar(other)

        lhs, rhs = (other, this) if reflect else (this, other)

        result = binaryop.binaryop(lhs, rhs, op, out_dtype)
        if (
            out_dtype.kind == "b"
            and (op in _EQUALITY_OPS or not other_is_null_scalar)
            and not is_pandas_nullable_extension_dtype(out_dtype)
        ):
            result = result.fillna(op == "__ne__")
        return result

    def total_seconds(self) -> ColumnBase:
        if PANDAS_GE_31:
            dtype = get_dtype_of_same_kind(self.dtype, np.dtype(np.float64))
            pps = (
                1_000_000_000 // unit_to_nanoseconds_conversion[self.time_unit]
            )
            with self.access(mode="read", scope="internal"):
                if self.time_unit == "s" or not len(self):
                    return self.astype(self._UNDERLYING_DTYPE).astype(dtype)
                if isinstance(self.dtype, pd.ArrowDtype):
                    ticks = self.astype(self._UNDERLYING_DTYPE)
                    return (ticks / pps).astype(dtype)
                # Read the ticks directly, then reapply the original null mask.
                data = self.data
                assert data is not None
                memory = cp.cuda.UnownedMemory(data.ptr, data.size, data)
                values = cp.ndarray(
                    len(self),
                    dtype=self._UNDERLYING_DTYPE,
                    memptr=cp.cuda.MemoryPointer(
                        memory, self.offset * self.dtype.itemsize
                    ),
                )
                # Use the same stream for the kernel and its cuDF consumer,
                # even inside a non-blocking CuPy stream context.
                with cp.cuda.Stream.from_external(plc.utils._get_stream(None)):
                    result = _total_seconds(values, pps)
                mask = self.mask
                if mask is not None and self.offset:
                    mask = as_buffer(
                        plc.null_mask.copy_bitmask(self.plc_column)
                    )
                return as_column(result, nan_as_null=False).set_mask(
                    mask, self.null_count
                )
        conversion = unit_to_nanoseconds_conversion[self.time_unit] / 1e9
        # Typecast to decimal128 to avoid floating point precision issues
        # https://github.com/NVIDIA/cudf/issues/17664
        result = (
            (self.astype(self._UNDERLYING_DTYPE) * conversion)
            .astype(
                cudf.Decimal128Dtype(cudf.Decimal128Dtype.MAX_PRECISION, 9)
            )
            .round(decimals=abs(int(math.log10(conversion))))
            .astype(np.dtype(np.float64))
        )
        if isinstance(self.dtype, pd.ArrowDtype):
            result = result.astype(
                get_dtype_of_same_kind(self.dtype, np.dtype(np.float64))
            )
        return result

    def as_datetime_column(self, dtype: np.dtype) -> None:  # type: ignore[override]
        raise TypeError(
            f"cannot astype a timedelta from {self.dtype} to {dtype}"
        )

    def strftime(self, format: str, dtype: DtypeObj) -> StringColumn:
        if len(self) == 0:
            return super().strftime(format, dtype)
        return cast(
            "cudf.core.column.string.StringColumn",
            PylibcudfFunction(
                plc.strings.convert.convert_durations.from_durations,
                fixed_dtype_policy(dtype),
            ).execute_with_args(self, format),
        )

    def as_string_column(self, dtype: DtypeObj) -> StringColumn:
        if (
            cudf.get_option("mode.pandas_compatible")
            and isinstance(dtype, np.dtype)
            and dtype.kind == "O"
        ):
            raise MixedTypeError(
                f"cannot astype a timedelta like from {self.dtype} to {dtype}"
            )
        if isinstance(dtype, np.dtype) and dtype.kind == "U":
            dtype = np.dtype("object")
        if isinstance(self.dtype, pd.ArrowDtype) and isinstance(
            dtype, pd.StringDtype
        ):
            # pandas formats each Arrow duration as a Timedelta scalar, including
            # the time on whole days and a positive time after a negative day.
            ticks = self.as_numerical_column(self._UNDERLYING_DTYPE)
            ticks = ticks.copy_if_else(
                plc.Scalar.from_py(None, dtype=plc.DataType(plc.TypeId.INT64)),
                ticks != pd.NaT.value,
            )
            ticks_per_day = (
                unit_to_nanoseconds_conversion["D"]
                // unit_to_nanoseconds_conversion[self.time_unit]
            )
            days = (ticks // ticks_per_day).as_string_column(dtype)
            time_of_day = (ticks % ticks_per_day).as_timedelta_column(
                self.dtype.numpy_dtype
            )
            clock = time_of_day._as_string_pandas_compat(
                dtype,
                "%H:%M:%S",
                has_fraction=self.time_unit != "s",
                pad_whole_seconds=False,
            )
            return days.concatenate(
                [clock], " days ", None
            ).replace_with_backrefs(r"^(-\d+ days )", r"\1+")
        components = self.components
        has_hours = components["hours"].any()
        has_minutes = components["minutes"].any()
        has_seconds = components["seconds"].any()
        has_millis = (
            self.time_unit in {"ns", "us", "ms"}
            and components["milliseconds"].any()
        )
        has_micros = self.time_unit in {"ns", "us"} and self.microseconds.any()
        has_nanos = self.time_unit == "ns" and self.nanoseconds.any()

        has_subday = has_hours or has_minutes or has_seconds
        has_fraction = has_millis or has_micros or has_nanos
        return self._as_string_pandas_compat(
            dtype,
            "%D days %H:%M:%S" if has_subday or has_fraction else "%D days",
            has_fraction=has_fraction,
            pad_whole_seconds=PANDAS_GE_31,
            keep_nanos=PANDAS_GE_31 and has_nanos,
        )

    def _as_string_pandas_compat(
        self,
        dtype: DtypeObj,
        fmt: str,
        *,
        has_fraction: bool,
        pad_whole_seconds: bool,
        keep_nanos: bool = False,
    ) -> StringColumn:
        """Convert to string using pandas-compatible formatting."""
        with self.access(mode="read", scope="internal"):
            # Determine which pylibcudf column to format: for ms we
            # cast to us so %S natively outputs 6 fractional digits.
            if has_fraction and self.time_unit == "ms":
                cast_type = dtype_to_pylibcudf_type(
                    np.dtype("timedelta64[us]")
                )
                plc_col = plc.unary.cast(self.plc_column, cast_type)
            else:
                plc_col = self.plc_column

            # Convert durations to strings.
            plc_result = plc.strings.convert.convert_durations.from_durations(
                plc_col, fmt
            )

        if has_fraction:
            if self.time_unit == "ns" and not keep_nanos:
                # Rows that are exact microseconds: strip the
                # trailing "000" → 6 digits.
                plc_result = plc.strings.replace_re.replace_with_backrefs(
                    plc_result,
                    plc.strings.regex_program.RegexProgram.create(
                        r"(\.\d{6})000$",
                        plc.strings.regex_flags.RegexFlags.DEFAULT,
                    ),
                    r"\1",
                )

            # pandas 3.1 pads whole seconds in NumPy-backed arrays with
            # fractional values. Arrow durations use scalar formatting.
            if pad_whole_seconds:
                plc_result = plc.strings.replace_re.replace_with_backrefs(
                    plc_result,
                    plc.strings.regex_program.RegexProgram.create(
                        r"(\d{2}:\d{2}:\d{2})$",
                        plc.strings.regex_flags.RegexFlags.DEFAULT,
                    ),
                    r"\1.000000000" if keep_nanos else r"\1.000000",
                )
            else:
                plc_result = plc.strings.replace_re.replace_with_backrefs(
                    plc_result,
                    plc.strings.regex_program.RegexProgram.create(
                        r"(\d{2}:\d{2}:\d{2})\.000000$",
                        plc.strings.regex_flags.RegexFlags.DEFAULT,
                    ),
                    r"\1",
                )

        return cast(
            "cudf.core.column.string.StringColumn",
            ColumnBase.create(plc_result, dtype),
        )

    def as_timedelta_column(self, dtype: np.dtype) -> TimeDeltaColumn:
        if dtype == self.dtype:
            return self
        return self.cast(dtype=dtype)  # type: ignore[return-value]

    def _sum_ticks(self, unit: str, arrow: bool, exact: bool) -> int | float:
        ticks = self.astype(self._UNDERLYING_DTYPE)
        units = unit_to_nanoseconds_conversion
        scale = units[self.time_unit] // units[unit]
        if not arrow or scale != 1:
            lo, hi = _integer_bounds(ticks)
            bound = max(abs(lo), abs(hi))
            limit = np.iinfo(np.int64).max
            if scale != 1 and bound * scale > limit:
                if arrow:
                    raise pa.ArrowInvalid(
                        f"Casting from duration[{self.time_unit}] to "
                        f"duration[{unit}] would overflow"
                    )
                raise OverflowError(
                    "Overflow when converting between datetime64 units"
                )
            if not arrow:
                if exact and bound * self.valid_count > limit:
                    ticks = ticks.astype(Decimal128Dtype(38, 0))
                elif not exact and bound * self.valid_count * scale >= 2**53:
                    ticks = ticks.astype(np.dtype(np.float64))

        # libcudf skips nulls without compacting the column first.
        with ticks.access(mode="read", scope="internal"):
            data = ticks.plc_column
            subtotal = plc.reduce.reduce(
                data, plc.aggregation.sum(), data.type()
            )
            # Scalar.to_py scales decimals using the caller's precision,
            # which can lose low ticks before opposite subtotals cancel.
            result = (
                subtotal.to_arrow().as_py()
                if isinstance(ticks.dtype, Decimal128Dtype)
                else subtotal.to_py()
            )
        assert result is not None
        return (result if isinstance(result, float) else int(result)) * scale

    @staticmethod
    def _sum_columns(
        columns: tuple[TimeDeltaColumn, ...],
        skipna: bool = True,
        min_count: int = 0,
        *,
        _array_result: bool = False,
    ) -> ScalarLike:
        if not isinstance(skipna, bool):
            raise ValueError(
                f"For argument 'skipna' expected type bool, got {type(skipna).__name__}."
            )
        arrow = any(isinstance(col.dtype, pd.ArrowDtype) for col in columns)
        unit = cast(
            "Literal['s', 'ms', 'us', 'ns']",
            min(
                (col.time_unit for col in columns),
                key=unit_to_nanoseconds_conversion.__getitem__,
            ),
        )
        if (not skipna and any(col.has_nulls() for col in columns)) or (
            sum(col.valid_count for col in columns) < min_count
        ):
            return pd.NA if arrow else np.timedelta64("NaT", unit)

        # Pandas 3.0 rounds individual column reductions to float64. Keep
        # subtotals exact when columns can cancel before the final cast.
        exact = PANDAS_GE_31 or len(columns) > 1
        total = sum(
            col._sum_ticks(unit, arrow, exact)
            for col in columns
            if col.valid_count
        )
        if arrow:
            # Arrow duration addition is modular, including for mixed frames.
            ticks = (total + 2**63) % 2**64 - 2**63
            arrow_value = pa.scalar(ticks, type=pa.duration(unit)).as_py()
            return pd.Timedelta(arrow_value).as_unit(unit)

        limit = np.iinfo(np.int64).max
        if PANDAS_GE_31:
            if abs(total) > limit:
                raise pd.errors.OutOfBoundsTimedelta(
                    "overflow in timedelta operation"
                )
        elif abs(total) >= 2**53:
            # pandas 3.0 casts the float64 sum on the host. Only scalars
            # raise on overflow, and the rounded limit depends on the host.
            value = np.float64(total)
            if _array_result:
                return np.asarray(value).astype(f"m8[{unit}]")[()]
            if abs(value) > float(limit):
                raise ValueError("overflow in timedelta operation")
            total = int(np.int64(value))
        return np.timedelta64(int(total), unit)

    def sum(
        self,
        skipna: bool = True,
        min_count: int = 0,
        **kwargs: Any,
    ) -> ScalarLike:
        result = self._sum_columns((self,), skipna, min_count, **kwargs)
        return (
            pd.Timedelta(result)
            if isinstance(result, np.timedelta64)
            else result
        )

    @functools.cached_property
    def components(self) -> dict[str, NumericalColumn]:
        """
        Return a dict of the components of the Timedeltas.

        Returns
        -------
        dict[str, NumericalColumn]
        """
        date_meta = {
            "hours": ["D", "h"],
            "minutes": ["h", "m"],
            "seconds": ["m", "s"],
            "milliseconds": ["s", "ms"],
            "microseconds": ["ms", "us"],
            "nanoseconds": ["us", "ns"],
        }
        data = {"days": self.days}
        reached_self_unit = False
        for result_key, (mod_unit, div_unit) in date_meta.items():
            if not reached_self_unit:
                res_col = (
                    self % get_np_td_unit_conversion(mod_unit, self.dtype)
                ) // get_np_td_unit_conversion(div_unit, self.dtype)
                reached_self_unit = self.time_unit == div_unit
            else:
                res_col = as_column(
                    0, length=len(self), dtype=self._UNDERLYING_DTYPE
                )
                if self.nullable:
                    res_col = res_col.set_mask(self.mask, self.null_count)
            data[result_key] = res_col
        return data

    @functools.cached_property
    def days(self) -> NumericalColumn:
        """
        Number of days for each element.

        Returns
        -------
        NumericalColumn
        """
        return self // get_np_td_unit_conversion("D", self.dtype)

    @functools.cached_property
    def seconds(self) -> NumericalColumn:
        """
        Number of seconds (>= 0 and less than 1 day).

        Returns
        -------
        NumericalColumn
        """
        # This property must return the number of seconds (>= 0 and
        # less than 1 day) for each element, hence first performing
        # mod operation to remove the number of days and then performing
        # division operation to extract the number of seconds.

        return (
            self % get_np_td_unit_conversion("D", self.dtype)
        ) // get_np_td_unit_conversion("s", None)

    @functools.cached_property
    def microseconds(self) -> NumericalColumn:
        """
        Number of microseconds (>= 0 and less than 1 second).

        Returns
        -------
        NumericalColumn
        """
        # This property must return the number of microseconds (>= 0 and
        # less than 1 second) for each element, hence first performing
        # mod operation to remove the number of seconds and then performing
        # division operation to extract the number of microseconds.

        return (
            self % get_np_td_unit_conversion("s", self.dtype)
        ) // get_np_td_unit_conversion("us", None)

    @functools.cached_property
    def nanoseconds(self) -> NumericalColumn:
        """
        Return the number of nanoseconds (n), where 0 <= n < 1 microsecond.

        Returns
        -------
        NumericalColumn
        """
        # This property must return the number of nanoseconds (>= 0 and
        # less than 1 microsecond) for each element, hence first performing
        # mod operation to remove the number of microseconds and then
        # performing division operation to extract the number
        # of nanoseconds.

        if self.time_unit != "ns":
            res_col = as_column(
                0, length=len(self), dtype=self._UNDERLYING_DTYPE
            )
            if self.nullable:
                res_col = res_col.set_mask(self.mask, self.null_count)
            return cast("cudf.core.column.NumericalColumn", res_col)
        return (
            self % get_np_td_unit_conversion("us", None)
        ) // get_np_td_unit_conversion("ns", None)
