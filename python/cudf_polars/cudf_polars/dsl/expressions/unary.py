# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# TODO: remove need for this
"""DSL nodes for unary operations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar, TypeGuard, assert_never, cast

import polars as pl
from polars.exceptions import ComputeError, InvalidOperationError

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr
from cudf_polars.dsl.expressions.literal import Literal, LiteralColumn
from cudf_polars.dsl.utils.reshape import broadcast
from cudf_polars.utils import dtypes, sorting
from cudf_polars.utils.versions import POLARS_VERSION_LT_22

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rmm.pylibrmm.stream import Stream

    from cudf_polars.containers import DataFrame

__all__ = ["Cast", "Len", "UnaryFunction"]


_INTEGER_BITS = {
    plc.TypeId.INT8: (8, True),
    plc.TypeId.INT16: (16, True),
    plc.TypeId.INT32: (32, True),
    plc.TypeId.INT64: (64, True),
    plc.TypeId.UINT8: (8, False),
    plc.TypeId.UINT16: (16, False),
    plc.TypeId.UINT32: (32, False),
    plc.TypeId.UINT64: (64, False),
}


def _integer_range(dtype: plc.DataType) -> tuple[int, int]:
    """Inclusive (min, max) of a pylibcudf integer type."""
    bits, signed = _INTEGER_BITS[dtype.id()]
    if signed:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


_TEMPORAL_UNIT_NANOSECONDS = {
    plc.TypeId.TIMESTAMP_DAYS: 86_400 * 10**9,
    plc.TypeId.TIMESTAMP_SECONDS: 10**9,
    plc.TypeId.TIMESTAMP_MILLISECONDS: 10**6,
    plc.TypeId.TIMESTAMP_MICROSECONDS: 10**3,
    plc.TypeId.TIMESTAMP_NANOSECONDS: 1,
    plc.TypeId.DURATION_DAYS: 86_400 * 10**9,
    plc.TypeId.DURATION_SECONDS: 10**9,
    plc.TypeId.DURATION_MILLISECONDS: 10**6,
    plc.TypeId.DURATION_MICROSECONDS: 10**3,
    plc.TypeId.DURATION_NANOSECONDS: 1,
}


def _temporal_overflow_mask(
    column: plc.Column, target: plc.DataType, stream: Stream
) -> plc.Column | None:
    """
    Mask of the values of ``column`` that fit in the finer temporal type ``target``.

    Returns None when the cast does not move to a finer unit.
    """
    source = column.type()
    if not (
        (plc.traits.is_timestamp(source) and plc.traits.is_timestamp(target))
        or (plc.traits.is_duration(source) and plc.traits.is_duration(target))
    ):
        return None
    source_ns = _TEMPORAL_UNIT_NANOSECONDS[source.id()]
    target_ns = _TEMPORAL_UNIT_NANOSECONDS[target.id()]
    if source_ns <= target_ns:
        return None
    factor = source_ns // target_ns
    physical = plc.column.Column(
        plc.DataType(
            plc.TypeId.INT32
            if source.id() in {plc.TypeId.TIMESTAMP_DAYS, plc.TypeId.DURATION_DAYS}
            else plc.TypeId.INT64
        ),
        column.size(),
        column.data(),
        column.null_mask(),
        column.null_count(),
        column.offset(),
        column.children(),
    )
    physical = plc.unary.cast(physical, plc.DataType(plc.TypeId.INT64), stream=stream)
    int64 = plc.DataType(plc.TypeId.INT64)
    in_range: plc.Column | None = None
    for bound, op in (
        (-((2**63) // factor), plc.binaryop.BinaryOperator.GREATER_EQUAL),
        ((2**63 - 1) // factor, plc.binaryop.BinaryOperator.LESS_EQUAL),
    ):
        check = plc.binaryop.binary_operation(
            physical,
            plc.Scalar.from_py(bound, int64, stream=stream),
            op,
            plc.DataType(plc.TypeId.BOOL8),
            stream=stream,
        )
        in_range = (
            check
            if in_range is None
            else plc.binaryop.binary_operation(
                in_range,
                check,
                plc.binaryop.BinaryOperator.NULL_LOGICAL_AND,
                plc.DataType(plc.TypeId.BOOL8),
                stream=stream,
            )
        )
    return in_range


def _make_groupby(
    table: plc.Table,
    keys: Sequence[Column],
    null_handling: plc.types.NullPolicy,
) -> plc.groupby.GroupBy:
    """Build a groupby on table that uses the sortedness of the key columns."""
    if all(k.is_sorted == plc.types.Sorted.YES for k in keys):
        return plc.groupby.GroupBy(
            table,
            null_handling=null_handling,
            keys_are_sorted=plc.types.Sorted.YES,
            column_order=[k.order for k in keys],
            null_precedence=[k.null_order for k in keys],
        )
    return plc.groupby.GroupBy(table, null_handling=null_handling)


class Cast(Expr):
    """Class representing a cast of an expression."""

    __slots__ = ("strict",)
    _non_child = ("dtype", "strict")

    def __init__(self, dtype: DataType, strict: bool, value: Expr) -> None:  # noqa: FBT001
        self.dtype = dtype
        self.strict = strict
        self.children = (value,)
        self.is_pointwise = True
        if not dtypes.can_cast(value.dtype.plc_type, self.dtype.plc_type):
            raise NotImplementedError(
                f"Can't cast {value.dtype.id().name} to {self.dtype.id().name}"
            )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        (child,) = self.children
        column = child.evaluate(df, context=context)
        if isinstance(self.dtype.polars_type, pl.Null) and not isinstance(
            child.dtype.polars_type, pl.Null
        ):
            # Null is stored as INT8, so a libcudf cast would keep the values.
            if self.strict and column.null_count != column.size:
                raise pl.exceptions.InvalidOperationError(
                    f"conversion from `{child.dtype.polars_type._string_repr()}` "
                    "to `null` failed"
                )
            return Column(
                plc.Column.from_scalar(
                    plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                    column.size,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        result = column.astype(self.dtype, stream=df.stream, strict=self.strict)
        if (
            not self.strict
            and plc.traits.is_integral_not_bool(column.obj.type())
            and plc.traits.is_integral_not_bool(self.dtype.plc_type)
        ):
            # libcudf wraps out-of-range integers; a non-strict Polars cast
            # produces null instead.
            lo, hi = _integer_range(self.dtype.plc_type)
            src_lo, src_hi = _integer_range(column.obj.type())
            in_range: plc.Column | None = None
            for bound, needed, op in (
                (lo, lo > src_lo, plc.binaryop.BinaryOperator.GREATER_EQUAL),
                (hi, hi < src_hi, plc.binaryop.BinaryOperator.LESS_EQUAL),
            ):
                if needed:
                    check = plc.binaryop.binary_operation(
                        column.obj,
                        plc.Scalar.from_py(bound, column.obj.type(), stream=df.stream),
                        op,
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    )
                    in_range = (
                        check
                        if in_range is None
                        else plc.binaryop.binary_operation(
                            in_range,
                            check,
                            plc.binaryop.BinaryOperator.NULL_LOGICAL_AND,
                            plc.DataType(plc.TypeId.BOOL8),
                            stream=df.stream,
                        )
                    )
            if in_range is not None:
                result = Column(
                    plc.copying.copy_if_else(
                        result.obj,
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        in_range,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
        in_range = _temporal_overflow_mask(column.obj, self.dtype.plc_type, df.stream)
        if in_range is not None:
            result = self._null_or_raise(result, in_range, column, df)
        return result

    def _null_or_raise(
        self, result: Column, in_range: plc.Column, column: Column, df: DataFrame
    ) -> Column:
        """Null the values flagged out of range, or raise for a strict cast."""
        in_range = plc.replace.replace_nulls(
            in_range,
            plc.Scalar.from_py(py_val=True, stream=df.stream),
            stream=df.stream,
        )
        if self.strict:
            if not plc.reduce.reduce(
                in_range,
                plc.aggregation.all(),
                plc.DataType(plc.TypeId.BOOL8),
                stream=df.stream,
            ).to_py(stream=df.stream):
                raise InvalidOperationError(
                    f"conversion from `{column.dtype.polars_type._string_repr()}` "
                    f"to `{self.dtype.polars_type._string_repr()}` failed in "
                    f"column '{column.name}'"
                )
            return result
        return Column(
            plc.copying.copy_if_else(
                result.obj,
                plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                in_range,
                stream=df.stream,
            ),
            dtype=self.dtype,
        )


class Len(Expr):
    """Class representing the length of an expression."""

    def __init__(self, dtype: DataType) -> None:
        self.dtype = dtype
        self.children = ()
        self.is_pointwise = False

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        return Column(
            plc.Column.from_scalar(
                plc.Scalar.from_py(df.num_rows, self.dtype.plc_type, stream=df.stream),
                1,
                stream=df.stream,
            ),
            dtype=self.dtype,
        )

    @property
    def agg_request(self) -> plc.aggregation.Aggregation:  # noqa: D102
        return plc.aggregation.count(plc.types.NullPolicy.INCLUDE)


def _polars_dtype_name(dtype: pl.DataType) -> str:
    """Name a dtype the way Polars' error messages do (e.g. ``u32``)."""
    if isinstance(dtype, pl.Datetime):
        unit = {"ms": "ms", "us": "μs", "ns": "ns"}[dtype.time_unit]
        if dtype.time_zone is not None:
            return f"datetime[{unit}, {dtype.time_zone}]"
        return f"datetime[{unit}]"
    return {
        pl.UInt8: "u8",
        pl.UInt16: "u16",
        pl.UInt32: "u32",
        pl.UInt64: "u64",
        pl.Boolean: "bool",
        pl.Date: "date",
        pl.String: "str",
    }.get(type(dtype), str(dtype))


def _check_negate_supported(dtype: DataType) -> None:
    """Raise as Polars does for dtypes that libcudf cannot negate."""
    plc_type = dtype.plc_type
    if (
        plc.traits.is_unsigned(plc_type)
        or plc.traits.is_boolean(plc_type)
        or plc.traits.is_timestamp(plc_type)
        or plc_type.id() == plc.TypeId.STRING
    ):
        raise InvalidOperationError(
            f"`neg` operation not supported for dtype `{_polars_dtype_name(dtype.polars_type)}`"
        )


def _extremum_input(column: Column, stream: Stream) -> Column:
    """
    Prepare the input of a libcudf ARGMIN or ARGMAX to select the row Polars selects.

    Polars ignores NaN unless every non-null value is NaN, while libcudf ARGMIN and
    ARGMAX select the first NaN. For floating-point input, mask the NaNs out, which
    keeps nulls and row positions. If every non-null value is NaN, return the input as
    is, so libcudf selects the first NaN.
    """
    if not plc.traits.is_floating_point(column.dtype.plc_type):
        return column
    masked = column.mask_nans(stream=stream)
    return column if masked.null_count == masked.size else masked


class UnaryFunction(Expr):
    """Class representing unary functions of an expression."""

    __slots__ = ("name", "options")
    _non_child = ("dtype", "name", "options")

    # Note: log, pow, and atan2 are handled via translation to binops
    _OP_MAPPING: ClassVar[dict[str, plc.unary.UnaryOperator]] = {
        "sin": plc.unary.UnaryOperator.SIN,
        "cos": plc.unary.UnaryOperator.COS,
        "tan": plc.unary.UnaryOperator.TAN,
        "arcsin": plc.unary.UnaryOperator.ARCSIN,
        "arccos": plc.unary.UnaryOperator.ARCCOS,
        "arctan": plc.unary.UnaryOperator.ARCTAN,
        "sinh": plc.unary.UnaryOperator.SINH,
        "cosh": plc.unary.UnaryOperator.COSH,
        "tanh": plc.unary.UnaryOperator.TANH,
        "arcsinh": plc.unary.UnaryOperator.ARCSINH,
        "arccosh": plc.unary.UnaryOperator.ARCCOSH,
        "arctanh": plc.unary.UnaryOperator.ARCTANH,
        "exp": plc.unary.UnaryOperator.EXP,
        "sqrt": plc.unary.UnaryOperator.SQRT,
        "cbrt": plc.unary.UnaryOperator.CBRT,
        "ceil": plc.unary.UnaryOperator.CEIL,
        "floor": plc.unary.UnaryOperator.FLOOR,
        "abs": plc.unary.UnaryOperator.ABS,
        "bit_invert": plc.unary.UnaryOperator.BIT_INVERT,
        "not": plc.unary.UnaryOperator.NOT,
        "negate": plc.unary.UnaryOperator.NEGATE,
        # Not a polars function, only built by cudf-polars (round half to even)
        "rint": plc.unary.UnaryOperator.RINT,
    }
    _supported_misc_fns = frozenset(
        {
            "approx_n_unique",
            "argwhere",
            "as_struct",
            "as_list",
            "arg_max",
            "arg_min",
            "arg_sort",
            "arg_unique",
            "clip",
            "diff",
            "drop_nans",
            "drop_nulls",
            "entropy",
            "extend_constant",
            "fill_null",
            "fill_null_with_strategy",
            "gather_every",
            "hash",
            "hist",
            "index_of",
            "mask_nans",
            "max_by",
            "min_by",
            "mode",
            "null_count",
            "pct_change",
            "rank",
            "reinterpret",
            "repeat",
            "repeat_by",
            "replace",
            "replace_strict",
            "reverse",
            "round",
            "round_sig_figs",
            "search_sorted",
            "set_sorted",
            "shift",
            "shift_and_fill",
            "to_physical",
            "top_k",
            "top_k_by",
            "truncate",
            "unique",
            "unique_counts",
            "value_counts",
        }
    )
    _supported_cum_aggs = frozenset(
        {
            "cum_count",
            "cum_min",
            "cum_max",
            "cum_prod",
            "cum_sum",
        }
    )
    _horizontal_fold_ops: ClassVar[dict[str, plc.binaryop.BinaryOperator]] = {
        "max_horizontal": plc.binaryop.BinaryOperator.NULL_MAX,
        "min_horizontal": plc.binaryop.BinaryOperator.NULL_MIN,
    }
    _supported_horizontal_fns = frozenset(
        {
            "coalesce",
            "max_horizontal",
            "mean_horizontal",
            "min_horizontal",
            "sum_horizontal",
        }
    )
    _supported_math_fns = frozenset(
        {
            "cot",
            "degrees",
            "log1p",
            "radians",
            "sign",
        }
    )
    _supported_fns = frozenset().union(
        _supported_cum_aggs,
        _supported_horizontal_fns,
        _supported_math_fns,
        _supported_misc_fns,
        _OP_MAPPING.keys(),
    )
    _pointwise_fns = frozenset(
        {
            "as_struct",
            "as_list",
            "clip",
            "fill_null",
            "hash",
            "mask_nans",
            "reinterpret",
            "replace",
            "replace_strict",
            "round",
            "round_sig_figs",
            "set_sorted",
            "to_physical",
            "truncate",
        }
    ).union(_supported_horizontal_fns, _supported_math_fns, _OP_MAPPING.keys())

    def __init__(
        self, dtype: DataType, name: str, options: tuple[Any, ...], *children: Expr
    ) -> None:
        self.dtype = dtype
        self.name = name
        self.options = options
        self.children = children
        self.is_pointwise = self.name in UnaryFunction._pointwise_fns or (
            self.name == "fill_null_with_strategy"
            and (self.options[0] in {"zero", "one"} or self.options[1] == 0)
        )

        if self.name not in UnaryFunction._supported_fns:
            raise NotImplementedError(f"Unary function {name=}")  # pragma: no cover
        if self.name == "index_of" and plc.traits.is_nested(children[0].dtype.plc_type):
            raise NotImplementedError("index_of on nested types is not supported")
        if self.name == "as_list":
            inner_dtype = self.dtype.children[0]
            for child in children:
                if child.dtype == inner_dtype:
                    continue
                source_polars_dtype = child.dtype.polars_type
                target_polars_dtype = inner_dtype.polars_type
                source_scale = (
                    source_polars_dtype.scale
                    if isinstance(source_polars_dtype, pl.Decimal)
                    else 0
                )
                target_scale = (
                    target_polars_dtype.scale
                    if isinstance(target_polars_dtype, pl.Decimal)
                    else 0
                )
                if (
                    isinstance(source_polars_dtype, pl.Decimal)
                    or isinstance(target_polars_dtype, pl.Decimal)
                ) and target_scale > source_scale:
                    raise NotImplementedError(
                        "as_list does not support decimal scale increases"
                    )
                if isinstance(source_polars_dtype, pl.Duration) and isinstance(
                    target_polars_dtype, pl.Duration
                ):
                    raise NotImplementedError(
                        "as_list does not support duration coercion"
                    )
                if plc.traits.is_nested(child.dtype.plc_type) or plc.traits.is_nested(
                    inner_dtype.plc_type
                ):
                    raise NotImplementedError(
                        "as_list does not support coercion of nested input dtypes"
                    )
                if not dtypes.can_cast(child.dtype.plc_type, inner_dtype.plc_type):
                    raise NotImplementedError(
                        f"as_list cannot cast {child.dtype.id().name} "
                        f"to {inner_dtype.id().name}"
                    )
                if (
                    inner_dtype.id() == plc.TypeId.STRING
                    and plc.traits.is_floating_point(child.dtype.plc_type)
                ):
                    raise NotImplementedError(
                        "as_list does not support float-to-string coercion"
                    )
        if (
            self.name in UnaryFunction._OP_MAPPING
            or self.name in UnaryFunction._supported_math_fns
            or self.name == "pct_change"
        ) and plc.traits.is_nested(children[0].dtype.plc_type):
            # TODO: polars should fail ahead of us
            raise NotImplementedError(f"{name} on nested types is not supported")
        if self.name == "entropy" and not plc.traits.is_numeric_not_bool(
            children[0].dtype.plc_type
        ):
            raise NotImplementedError("entropy requires a numeric input")
        if self.name == "fill_null_with_strategy" and self.options[1] not in {0, None}:
            raise NotImplementedError(
                "Filling null values with limit specified is not yet supported."
            )
        if self.name == "hist":
            bin_count, include_category, include_breakpoint = self.options
            if include_category or include_breakpoint:
                raise NotImplementedError(
                    "hist with category or breakpoint output is not supported"
                )
            if bin_count is None:
                raise NotImplementedError("hist without bin_count is not supported")
            typ = children[0].dtype.polars_type
            if not typ.is_numeric() or typ.is_decimal():
                raise pl.exceptions.InvalidOperationError(
                    "'hist' is only supported for numeric data"
                )
        if self.name in UnaryFunction._horizontal_fold_ops:
            op = UnaryFunction._horizontal_fold_ops[self.name]
            if not plc.binaryop.is_supported_operation(
                self.dtype.plc_type,
                self.dtype.plc_type,
                self.dtype.plc_type,
                op,
            ):
                raise NotImplementedError(
                    f"{self.name} is not supported for dtype {self.dtype.id().name}"
                )
        if self.name == "sum_horizontal" and not plc.binaryop.is_supported_operation(
            self.dtype.plc_type,
            self.dtype.plc_type,
            self.dtype.plc_type,
            plc.binaryop.BinaryOperator.ADD,
        ):
            raise NotImplementedError(
                f"{self.name} is not supported for dtype {self.dtype.id().name}"
            )
        if self.name == "mean_horizontal":
            for child in children:
                typ = child.dtype.polars_type
                if not (typ.is_numeric() or typ == pl.Boolean):
                    raise pl.exceptions.InvalidOperationError(
                        f"'horizontal_mean' expects numeric expressions, found "
                        f"(dtype={typ})"
                    )
        if self.name == "mode":
            (maintain_order,) = self.options
            if maintain_order:
                raise NotImplementedError(
                    "mode with maintain_order=True is not yet supported"
                )
        if self.name == "rank":
            method, _, _ = self.options
            if method not in {"average", "min", "max", "dense", "ordinal"}:
                raise NotImplementedError(
                    f"ranking with {method=} is not yet supported"
                )
        if self.name == "repeat":
            n_expr = children[1]
            if (
                isinstance(n_expr, Literal)
                and n_expr.value is not None
                and n_expr.value < 0
            ):
                raise pl.exceptions.InvalidOperationError("n must not be negative")
        if self.name == "replace" and not all(
            isinstance(child, (Literal, LiteralColumn)) for child in self.children[1:]
        ):
            raise NotImplementedError(
                "replace only supports literal old and new values"
            )
        if self.name == "replace_strict":
            if len(self.children) != 4:
                raise NotImplementedError(
                    "replace_strict only supports an explicit default"
                )
            if not all(
                isinstance(child, (Literal, LiteralColumn))
                for child in self.children[1:]
            ):
                raise NotImplementedError(
                    "replace_strict only supports literal old, new, and default values"
                )
        if self.name == "reinterpret":
            source = children[0].dtype.plc_type
            target = self.dtype.plc_type
            if plc.traits.is_floating_point(source) != plc.traits.is_floating_point(
                target
            ):
                raise NotImplementedError(
                    "reinterpret between integer and floating-point types is not "
                    "supported"
                )
        if (
            self.name == "to_physical"
            and children[0].dtype != self.dtype
            and plc.traits.is_nested(children[0].dtype.plc_type)
        ):
            raise NotImplementedError(
                "to_physical on nested types with logical inner types is not supported"
            )
        if self.name == "top_k_by":
            if len(self.children) != 3:
                raise NotImplementedError(
                    "top_k_by only supports a single by expression"
                )
            self.options = (tuple(self.options[0]),)
        if self.name in {"top_k", "top_k_by"} and isinstance(children[1], Literal):
            self._validate_top_k(children[1].value)

    @staticmethod
    def _validate_top_k(k: object) -> int:
        """Validate the ``k`` argument of ``top_k``/``top_k_by``."""
        # Mirror polars: any numeric is truncated to an integer; null, NaN
        # and negative values are errors.
        if k is None or not isinstance(k, (int, float)) or math.isnan(k) or k < 0:
            raise ComputeError(f"invalid value of 'k' in top_k: {k!r}")
        return int(k)

    @staticmethod
    def _top_k_count(k_expr: Expr, df: DataFrame, context: ExecutionContext) -> int:
        """Evaluate and validate the ``k`` argument of ``top_k``/``top_k_by``."""
        if isinstance(k_expr, Literal):
            return UnaryFunction._validate_top_k(k_expr.value)
        k_col = k_expr.evaluate(df, context=context)
        # Polars 2.2 validates that k is a scalar
        if POLARS_VERSION_LT_22 and k_col.size != 1:  # pragma: no cover
            raise ComputeError(
                f"got {k_col.size} values for 'k' in top_k, expected exactly one"
            )
        return UnaryFunction._validate_top_k(
            k_col.obj_scalar(stream=df.stream).to_py(stream=df.stream)
        )

    @staticmethod
    def _sorted_top_k(
        values: plc.Column,
        by: Column,
        k: int,
        order: plc.types.Order,
        stream: Stream,
    ) -> plc.Column:
        """
        Select the ``top_k`` rows of ``values`` ordered by the sorted column ``by``.

        Parameters
        ----------
        values
            Column to select rows from, with the same number of rows as ``by``.
        by
            Column with ``is_sorted == plc.types.Sorted.YES``.
        k
            Number of rows to select, at most the number of rows of ``by``.
        order
            ``DESCENDING`` to select the largest values, ``ASCENDING`` to select
            the smallest values.
        stream
            CUDA stream on which ``values`` is valid.

        Returns
        -------
        The selected rows in ``order`` of ``by``.
        """
        valid_begin = by.null_count if sorting.nulls_at_start(by) else 0
        if by.order == order:
            begin = min(valid_begin, by.size - k)
            (result,) = plc.copying.slice(values, [begin, begin + k], stream=stream)
            return result.copy(stream=stream)
        begin = max(valid_begin + by.size - by.null_count, k) - k
        (result,) = plc.copying.slice(values, [begin, begin + k], stream=stream)
        return plc.copying.reverse(result, stream=stream)

    @staticmethod
    def _bound_clip_operand(
        expr: Expr,
        out_type: DataType,
        df: DataFrame,
        context: ExecutionContext,
    ) -> plc.Column | plc.Scalar:
        """Evaluate a ``clip`` bound as a scalar or column in ``out_type``."""
        if isinstance(expr, Literal):
            casted_literal = expr.astype(out_type)
            return plc.Scalar.from_py(
                casted_literal.value, out_type.plc_type, stream=df.stream
            )
        evaluated = expr.evaluate(df, context=context).astype(
            out_type, stream=df.stream
        )
        if evaluated.is_scalar:
            return evaluated.obj_scalar(stream=df.stream)
        return evaluated.obj

    @staticmethod
    def _is_clamp_scalar(
        operand: plc.Column | plc.Scalar | None,
    ) -> TypeGuard[plc.Scalar | None]:
        """Whether a ``clip`` bound can use the scalar ``clamp`` fast path."""
        return operand is None or isinstance(operand, plc.Scalar)

    @staticmethod
    def _evaluate_n(n_expr: Expr, df: DataFrame, context: ExecutionContext) -> int:
        """Evaluate the integer ``n`` offset for ``diff`` and ``pct_change``."""
        if isinstance(n_expr, Literal):
            value = n_expr.value
        else:
            value = (
                n_expr.evaluate(df, context=context)
                .obj_scalar(stream=df.stream)
                .to_py(stream=df.stream)
            )
        assert isinstance(value, int)
        return value

    @staticmethod
    def _cast_replace_operand(
        column: Column, out_type: DataType, df: DataFrame
    ) -> Column:
        """Cast a ``replace`` operand, mapping an all-null operand onto ``out_type``."""
        if column.null_count == column.size:
            return Column(
                plc.Column.from_scalar(
                    plc.Scalar.from_py(None, out_type.plc_type, stream=df.stream),
                    column.size,
                    stream=df.stream,
                ),
                dtype=out_type,
            )
        return column.astype(out_type, stream=df.stream)

    def _replace(
        self, column: Column, old: Column, new: Column, df: DataFrame
    ) -> Column:
        """Evaluate a non-strict ``replace``, filling matched nulls separately."""
        if old.obj.null_count() == 0:
            return Column(
                plc.replace.find_and_replace_all(
                    column.obj, old.obj, new.obj, stream=df.stream
                ),
                dtype=self.dtype,
            )
        result = column.obj
        if old.obj.null_count() != old.size:
            nonnull_old, nonnull_new = plc.stream_compaction.apply_retention_mask(
                plc.Table([old.obj, new.obj]),
                plc.unary.is_valid(old.obj, stream=df.stream),
                stream=df.stream,
            ).columns()
            result = plc.replace.find_and_replace_all(
                result, nonnull_old, nonnull_new, stream=df.stream
            )
        null_new = plc.stream_compaction.apply_retention_mask(
            plc.Table([new.obj]),
            plc.unary.is_null(old.obj, stream=df.stream),
            stream=df.stream,
        ).columns()[0]
        return Column(
            plc.copying.copy_if_else(
                plc.copying.get_element(null_new, 0, stream=df.stream),
                result,
                plc.unary.is_null(column.obj, stream=df.stream),
                stream=df.stream,
            ),
            dtype=self.dtype,
        )

    def _replace_strict(
        self, column: Column, old: Column, new: Column, default: Column, df: DataFrame
    ) -> Column:
        """Evaluate a strict ``replace_strict`` via a left join onto the mapping."""
        distinct = plc.stream_compaction.distinct_indices(
            plc.Table([old.obj]),
            plc.stream_compaction.DuplicateKeepOption.KEEP_ANY,
            plc.types.NullEquality.EQUAL,
            plc.types.NanEquality.ALL_EQUAL,
            stream=df.stream,
        )
        if distinct.size() != old.size:
            raise pl.exceptions.InvalidOperationError(
                "`old` input for `replace` must not contain duplicates"
            )
        left_map, right_map = plc.join.left_join(
            plc.Table([column.obj]),
            plc.Table([old.obj]),
            plc.types.NullEquality.EQUAL,
            stream=df.stream,
        )
        mapped = plc.copying.gather(
            plc.Table([new.obj]),
            right_map,
            plc.copying.OutOfBoundsPolicy.NULLIFY,
            stream=df.stream,
        ).columns()[0]
        matched = plc.binaryop.binary_operation(
            right_map,
            plc.Scalar.from_py(0, right_map.type(), stream=df.stream),
            plc.binaryop.BinaryOperator.GREATER_EQUAL,
            plc.DataType(plc.TypeId.BOOL8),
            stream=df.stream,
        )
        joined = plc.copying.copy_if_else(
            mapped,
            default.obj_scalar(stream=df.stream),
            matched,
            stream=df.stream,
        )
        return Column(
            plc.copying.scatter(
                plc.Table([joined]), left_map, plc.Table([joined]), stream=df.stream
            ).columns()[0],
            dtype=self.dtype,
        )

    def _horizontal_broadcast_columns(
        self, df: DataFrame, *, context: ExecutionContext
    ) -> list[plc.Column]:
        columns = [
            child.evaluate(df, context=context).astype(self.dtype, stream=df.stream)
            for child in self.children
        ]
        target_length = None if all(col.is_scalar for col in columns) else df.num_rows
        return [
            col.obj
            for col in broadcast(
                *columns, target_length=target_length, stream=df.stream
            )
        ]

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        if self.name == "mask_nans":
            (child,) = self.children
            return child.evaluate(df, context=context).mask_nans(stream=df.stream)
        if self.name in {"replace", "replace_strict"}:
            column, old, new = (
                child.evaluate(df, context=context) for child in self.children[:3]
            )
            is_strict = self.name == "replace_strict"
            old_polars = old.dtype.polars_type
            old_label = getattr(old_polars, "inner", old_polars)._string_repr()
            try:
                old = self._cast_replace_operand(old, column.dtype, df)
            except pl.exceptions.InvalidOperationError:
                raise pl.exceptions.InvalidOperationError(
                    f"conversion from `{old_label}` to "
                    f"`{column.dtype.polars_type._string_repr()}` failed"
                ) from None
            new = self._cast_replace_operand(new, self.dtype, df)
            if old.size != new.size:
                if new.size != 1:
                    raise pl.exceptions.InvalidOperationError(
                        f"`new` input for `{self.name}` must have the same length as `old` or have length 1"
                    )
                new = Column(
                    plc.Column.from_scalar(
                        new.obj_scalar(stream=df.stream), old.size, stream=df.stream
                    ),
                    dtype=self.dtype,
                )
            if is_strict:
                default = self._cast_replace_operand(
                    self.children[3].evaluate(df, context=context), self.dtype, df
                )
                return self._replace_strict(column, old, new, default, df)
            return self._replace(column, old, new, df)
        if self.name in ("arg_max", "arg_min"):
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            arg_agg = (
                plc.aggregation.argmax()
                if self.name == "arg_max"
                else plc.aggregation.argmin()
            )
            index = plc.reduce.reduce(
                _extremum_input(column, df.stream).obj,
                arg_agg,
                plc.DataType(plc.TypeId.INT32),
                stream=df.stream,
            )
            return Column(
                plc.Column.from_scalar(index, 1, stream=df.stream),
                dtype=DataType(pl.Int32()),
            ).astype(self.dtype, stream=df.stream)
        if self.name == "arg_sort":
            (descending, nulls_last) = self.options
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            arg_order, arg_null_order = sorting.sort_order(
                [descending], nulls_last=[nulls_last], num_keys=1
            )
            return Column(
                plc.sorting.stable_sorted_order(
                    plc.Table([column.obj]),
                    arg_order,
                    arg_null_order,
                    stream=df.stream,
                ),
                dtype=DataType(pl.Int32()),
            ).astype(self.dtype, stream=df.stream)
        if self.name == "arg_unique":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            indices = plc.stream_compaction.distinct_indices(
                plc.Table([column.obj]),
                plc.stream_compaction.DuplicateKeepOption.KEEP_FIRST,
                plc.types.NullEquality.EQUAL,
                plc.types.NanEquality.ALL_EQUAL,
                stream=df.stream,
            )
            return Column(indices, dtype=DataType(pl.Int32())).astype(
                self.dtype, stream=df.stream
            )
        if self.name == "argwhere":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            indices = plc.filling.sequence(
                column.size,
                plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream),
                plc.Scalar.from_py(1, self.dtype.plc_type, stream=df.stream),
                stream=df.stream,
            )
            return Column(
                plc.stream_compaction.apply_retention_mask(
                    plc.Table([indices]), column.obj, stream=df.stream
                ).columns()[0],
                dtype=self.dtype,
            )
        if self.name == "to_physical":
            column = self.children[0].evaluate(df, context=context)
            obj = column.obj
            if column.dtype != self.dtype:
                obj = plc.unary.bit_cast(obj, self.dtype.plc_type)
            return Column(
                obj,
                dtype=self.dtype,
                is_sorted=column.is_sorted,
                order=column.order,
                null_order=column.null_order,
                name=column.name,
            )
        if self.name == "hash":
            column = self.children[0].evaluate(df, context=context)
            # Ensure seed is positive for xxhash_64 by returning the unsigned two's complement of hash
            seed = hash(tuple(self.options)) & 0xFFFFFFFFFFFFFFFF
            return Column(
                plc.hashing.xxhash_64(plc.Table([column.obj]), seed, stream=df.stream),
                dtype=self.dtype,
            )
        if self.name == "null_count":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            return Column(
                plc.Column.from_scalar(
                    plc.Scalar.from_py(
                        column.null_count, self.dtype.plc_type, stream=df.stream
                    ),
                    1,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        if self.name == "entropy":
            base, normalize = self.options
            column = self.children[0].evaluate(df, context=context)
            if column.null_count == column.size or (
                POLARS_VERSION_LT_22 and column.size == 1 and normalize
            ):
                entropy = math.nan if normalize and not POLARS_VERSION_LT_22 else 0.0
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(
                            entropy, self.dtype.plc_type, stream=df.stream
                        ),
                        1,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            pk = column.astype(self.dtype, stream=df.stream).obj
            col_ref: plc.expressions.Expression = plc.expressions.ColumnReference(0)
            if normalize:
                total = plc.reduce.reduce(
                    pk, plc.aggregation.sum(), self.dtype.plc_type, stream=df.stream
                )
                col_ref = plc.expressions.Operation(
                    plc.expressions.ASTOperator.DIV,
                    col_ref,
                    plc.expressions.Literal(total),
                )
            log_value = plc.expressions.Operation(
                plc.expressions.ASTOperator.LOG, col_ref
            )
            if base != math.e:
                log_value = plc.expressions.Operation(
                    plc.expressions.ASTOperator.DIV,
                    log_value,
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.LOG,
                        plc.expressions.Literal(
                            plc.Scalar.from_py(
                                base, self.dtype.plc_type, stream=df.stream
                            )
                        ),
                    ),
                )
            expression = plc.expressions.Operation(
                plc.expressions.ASTOperator.MUL,
                plc.expressions.Literal(
                    plc.Scalar.from_py(-1.0, self.dtype.plc_type, stream=df.stream)
                ),
                plc.expressions.Operation(
                    plc.expressions.ASTOperator.MUL,
                    col_ref,
                    log_value,
                ),
            )
            terms = plc.transform.compute_column(
                plc.Table([pk]), expression, stream=df.stream
            )
            if not POLARS_VERSION_LT_22:
                # Polars 2.2 defines 0 * log(0) as zero.
                zero = plc.Scalar.from_py(0.0, self.dtype.plc_type, stream=df.stream)
                zero_probability = plc.transform.compute_column(
                    plc.Table([pk]),
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.EQUAL,
                        col_ref,
                        plc.expressions.Literal(zero),
                    ),
                    stream=df.stream,
                )
                terms = plc.copying.copy_if_else(
                    zero, terms, zero_probability, stream=df.stream
                )
                if normalize:
                    # A negative weight can become positive or underflow to zero
                    # when divided by the total. Its term must still be NaN.
                    negative_weight = plc.binaryop.binary_operation(
                        pk,
                        zero,
                        plc.binaryop.BinaryOperator.LESS,
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    )
                    terms = plc.copying.copy_if_else(
                        plc.Scalar.from_py(
                            math.nan, self.dtype.plc_type, stream=df.stream
                        ),
                        terms,
                        negative_weight,
                        stream=df.stream,
                    )
            return Column(
                plc.Column.from_scalar(
                    plc.reduce.reduce(
                        terms,
                        plc.aggregation.sum(),
                        self.dtype.plc_type,
                        stream=df.stream,
                    ),
                    1,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        if self.name == "hist":
            bin_count, _, _ = self.options
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            if column.null_count > 0:
                column = Column(
                    plc.stream_compaction.drop_nulls(
                        plc.Table([column.obj]), [0], 1, stream=df.stream
                    ).columns()[0],
                    dtype=column.dtype,
                )
            if plc.traits.is_floating_point(column.obj.type()):
                column = Column(
                    plc.stream_compaction.drop_nans(
                        plc.Table([column.obj]), [0], 1, stream=df.stream
                    ).columns()[0],
                    dtype=column.dtype,
                )
            zero = plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream)
            if column.size == 0 or bin_count == 0:
                return Column(
                    plc.Column.from_scalar(zero, bin_count, stream=df.stream),
                    dtype=self.dtype,
                )
            min_scalar, max_scalar = plc.reduce.minmax(column.obj, stream=df.stream)
            min_value = min_scalar.to_py(stream=df.stream)
            max_value = max_scalar.to_py(stream=df.stream)
            assert isinstance(min_value, int | float)
            assert isinstance(max_value, int | float)
            if min_value == max_value:
                hist_offset = min_value - 0.5
                hist_width = 1.0 / bin_count
                hist_upper = max_value + 0.5
            else:
                hist_offset = float(min_value)
                hist_width = (max_value - min_value) / bin_count
                hist_upper = float(max_value)
            breaks = [x * hist_width + hist_offset for x in range(bin_count)]
            breaks.append(hist_upper)
            f64 = plc.DataType(plc.TypeId.FLOAT64)
            hist_values = column.obj
            if hist_values.type().id() != plc.TypeId.FLOAT64:
                hist_values = plc.unary.cast(hist_values, f64, stream=df.stream)
            labels = plc.labeling.label_bins(
                hist_values,
                plc.Column.from_iterable_of_py(
                    breaks[:-1], dtype=f64, stream=df.stream
                ),
                plc.labeling.Inclusive.NO,
                plc.Column.from_iterable_of_py(breaks[1:], dtype=f64, stream=df.stream),
                plc.labeling.Inclusive.YES,
                stream=df.stream,
            )
            if labels.null_count() > 0:
                assign_left = plc.transform.compute_column(
                    plc.Table([labels, hist_values]),
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.LOGICAL_AND,
                        plc.expressions.Operation(
                            plc.expressions.ASTOperator.IS_NULL,
                            plc.expressions.ColumnReference(0),
                        ),
                        plc.expressions.Operation(
                            plc.expressions.ASTOperator.EQUAL,
                            plc.expressions.ColumnReference(1),
                            plc.expressions.Literal(
                                plc.Scalar.from_py(breaks[0], f64, stream=df.stream)
                            ),
                        ),
                    ),
                    stream=df.stream,
                )
                labels = plc.copying.copy_if_else(
                    plc.Scalar.from_py(0, labels.type(), stream=df.stream),
                    labels,
                    assign_left,
                    stream=df.stream,
                )
            (keys_table, (counts_table,)) = plc.groupby.GroupBy(
                plc.Table([labels]), null_handling=plc.types.NullPolicy.EXCLUDE
            ).aggregate(
                [
                    plc.groupby.GroupByRequest(
                        labels,
                        [plc.aggregation.count(plc.types.NullPolicy.EXCLUDE)],
                    )
                ],
                stream=df.stream,
            )
            counts_col = counts_table.columns()[0]
            if counts_col.type() != self.dtype.plc_type:
                counts_col = plc.unary.cast(
                    counts_col, self.dtype.plc_type, stream=df.stream
                )
            return Column(
                plc.copying.scatter(
                    plc.Table([counts_col]),
                    keys_table.columns()[0],
                    plc.Table(
                        [plc.Column.from_scalar(zero, bin_count, stream=df.stream)]
                    ),
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        if self.name == "mode":
            (values,) = (child.evaluate(df, context=context) for child in self.children)
            (keys_table, (counts_table,)) = _make_groupby(
                plc.Table([values.obj]), (values,), plc.types.NullPolicy.INCLUDE
            ).aggregate(
                [
                    plc.groupby.GroupByRequest(
                        values.obj,
                        [plc.aggregation.count(plc.types.NullPolicy.INCLUDE)],
                    )
                ],
                stream=df.stream,
            )
            counts_col = counts_table.columns()[0]
            max_count = plc.reduce.reduce(
                counts_col,
                plc.aggregation.max(),
                counts_col.type(),
                stream=df.stream,
            )
            mask = plc.binaryop.binary_operation(
                counts_col,
                max_count,
                plc.binaryop.BinaryOperator.EQUAL,
                plc.DataType(plc.TypeId.BOOL8),
                stream=df.stream,
            )
            modes = plc.stream_compaction.apply_retention_mask(
                keys_table, mask, stream=df.stream
            )
            return Column(
                plc.sorting.sort(
                    modes,
                    [plc.types.Order.ASCENDING],
                    [plc.types.NullOrder.BEFORE],
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        if self.name in ("max_by", "min_by"):
            val, by = (child.evaluate(df, context=context) for child in self.children)
            if val.size != by.size:
                if val.size != 1 and by.size != 1:
                    raise pl.exceptions.ShapeError(
                        f"'by' column in {self.name} expression has incorrect "
                        f"length: expected {val.size}, got {by.size}"
                    )
                # A scalar operand (e.g. a literal or an aggregation) applies
                # to every row of the other operand.
                val, by = broadcast(val, by, stream=df.stream)
            if by.null_count == by.size:
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            if val.is_scalar:
                return val
            agg = (
                plc.aggregation.argmax()
                if self.name == "max_by"
                else plc.aggregation.argmin()
            )
            index = plc.reduce.reduce(
                _extremum_input(by, df.stream).obj,
                agg,
                plc.types.SIZE_TYPE,
                stream=df.stream,
            )
            return Column(
                plc.copying.gather(
                    plc.Table([val.obj]),
                    plc.Column.from_scalar(index, 1, stream=df.stream),
                    plc.copying.OutOfBoundsPolicy.NULLIFY,
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        arg: plc.Column | plc.Scalar
        if self.name == "round":
            (
                decimal_places,
                round_mode,
            ) = self.options
            (values,) = (child.evaluate(df, context=context) for child in self.children)
            rounded = plc.round.round(
                values.obj,
                decimal_places,
                (
                    plc.round.RoundingMethod.HALF_EVEN
                    if round_mode == "half_to_even"
                    else plc.round.RoundingMethod.HALF_UP
                ),
                stream=df.stream,
            )
            return (
                Column(rounded, dtype=self.dtype)
                .astype(self.dtype, stream=df.stream)
                .sorted_like(values)
            )  # pragma: no cover
        elif self.name == "round_sig_figs":
            column = self.children[0].evaluate(df, context=context)
            (digits,) = self.options
            out_type = self.dtype.plc_type
            is_float = plc.traits.is_floating_point(out_type)
            work_type = out_type if is_float else plc.DataType(plc.TypeId.FLOAT64)
            operand = column.obj
            if operand.type().id() != work_type.id():
                operand = plc.unary.cast(operand, work_type, stream=df.stream)
            zero = plc.Scalar.from_py(0.0, work_type, stream=df.stream)
            column_ref = plc.expressions.ColumnReference(0)
            log10 = plc.expressions.Operation(
                plc.expressions.ASTOperator.MUL,
                plc.expressions.Operation(
                    plc.expressions.ASTOperator.LOG,
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.ABS, column_ref
                    ),
                ),
                plc.expressions.Literal(
                    plc.Scalar.from_py(
                        1.0 / math.log(10.0), work_type, stream=df.stream
                    )
                ),
            )
            scale_expr = plc.expressions.Operation(
                plc.expressions.ASTOperator.POW,
                plc.expressions.Literal(
                    plc.Scalar.from_py(10.0, work_type, stream=df.stream)
                ),
                plc.expressions.Operation(
                    plc.expressions.ASTOperator.SUB,
                    plc.expressions.Literal(
                        plc.Scalar.from_py(
                            float(digits - 1), work_type, stream=df.stream
                        )
                    ),
                    plc.expressions.Operation(plc.expressions.ASTOperator.FLOOR, log10),
                ),
            )
            scale_column = plc.transform.compute_column(
                plc.Table([operand]), scale_expr, stream=df.stream
            )
            scaled_column = plc.binaryop.binary_operation(
                operand,
                scale_column,
                plc.binaryop.BinaryOperator.MUL,
                work_type,
                stream=df.stream,
            )
            rounded = plc.round.round(
                scaled_column, 0, plc.round.RoundingMethod.HALF_UP, stream=df.stream
            )
            unscaled = plc.binaryop.binary_operation(
                rounded,
                scale_column,
                plc.binaryop.BinaryOperator.DIV,
                work_type,
                stream=df.stream,
            )
            is_zero = plc.binaryop.binary_operation(
                operand,
                zero,
                plc.binaryop.BinaryOperator.EQUAL,
                plc.DataType(plc.TypeId.BOOL8),
                stream=df.stream,
            )
            result = plc.copying.copy_if_else(zero, unscaled, is_zero, stream=df.stream)
            if not is_float:
                result = plc.unary.cast(result, out_type, stream=df.stream)
            return Column(result, dtype=self.dtype)
        elif self.name == "truncate":
            column = self.children[0].evaluate(df, context=context)
            out_type = self.dtype.plc_type
            if not plc.traits.is_floating_point(out_type):
                return column
            (decimals,) = self.options
            col_ref = plc.expressions.ColumnReference(0)
            one = plc.expressions.Literal(
                plc.Scalar.from_py(1.0, out_type, stream=df.stream)
            )
            if decimals == 0:
                frac = plc.expressions.Operation(
                    plc.expressions.ASTOperator.MOD, col_ref, one
                )
                truncate_expr = plc.expressions.Operation(
                    plc.expressions.ASTOperator.SUB, col_ref, frac
                )
            else:
                scale = plc.expressions.Literal(
                    plc.Scalar.from_py(10.0**decimals, out_type, stream=df.stream)
                )
                scaled = plc.expressions.Operation(
                    plc.expressions.ASTOperator.MUL, col_ref, scale
                )
                frac = plc.expressions.Operation(
                    plc.expressions.ASTOperator.MOD, scaled, one
                )
                truncated = plc.expressions.Operation(
                    plc.expressions.ASTOperator.SUB, scaled, frac
                )
                truncate_expr = plc.expressions.Operation(
                    plc.expressions.ASTOperator.DIV, truncated, scale
                )
            return Column(
                plc.transform.compute_column(
                    plc.Table([column.obj]), truncate_expr, stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name == "diff":
            column = self.children[0].evaluate(df, context=context)
            (null_behavior,) = self.options
            offset = self._evaluate_n(self.children[1], df, context)
            shifted = plc.copying.shift(
                column.obj,
                offset,
                plc.Scalar.from_py(None, column.dtype.plc_type, stream=df.stream),
                stream=df.stream,
            )
            diffed = Column(
                plc.binaryop.binary_operation(
                    column.obj,
                    shifted,
                    plc.binaryop.BinaryOperator.SUB,
                    self.dtype.plc_type,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
            if null_behavior == "drop":
                if offset >= 0:
                    diffed = diffed.slice((offset, None), stream=df.stream)
                else:
                    diffed = diffed.slice(
                        (0, column.obj.size() + offset), stream=df.stream
                    )
            return diffed
        elif self.name == "pct_change":
            column = (
                self.children[0]
                .evaluate(df, context=context)
                .astype(self.dtype, stream=df.stream)
            )
            offset = self._evaluate_n(self.children[1], df, context)
            out_type = self.dtype.plc_type
            shifted = plc.copying.shift(
                column.obj,
                offset,
                plc.Scalar.from_py(None, out_type, stream=df.stream),
                stream=df.stream,
            )
            expression = plc.expressions.Operation(
                plc.expressions.ASTOperator.SUB,
                plc.expressions.Operation(
                    plc.expressions.ASTOperator.DIV,
                    plc.expressions.ColumnReference(0),
                    plc.expressions.ColumnReference(1),
                ),
                plc.expressions.Literal(
                    plc.Scalar.from_py(1.0, out_type, stream=df.stream)
                ),
            )
            return Column(
                plc.transform.compute_column(
                    plc.Table([column.obj, shifted]), expression, stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name == "unique":
            (maintain_order,) = self.options
            (values,) = (child.evaluate(df, context=context) for child in self.children)
            # Only one column, so keep_any is the same as keep_first
            # for stable distinct
            keep = plc.stream_compaction.DuplicateKeepOption.KEEP_ANY
            if values.is_sorted:
                maintain_order = True
                (compacted,) = plc.stream_compaction.unique(
                    plc.Table([values.obj]),
                    [0],
                    keep,
                    plc.types.NullEquality.EQUAL,
                    stream=df.stream,
                ).columns()
            else:
                distinct = (
                    plc.stream_compaction.stable_distinct
                    if maintain_order
                    else plc.stream_compaction.distinct
                )
                (compacted,) = distinct(
                    plc.Table([values.obj]),
                    [0],
                    keep,
                    plc.types.NullEquality.EQUAL,
                    plc.types.NanEquality.ALL_EQUAL,
                    stream=df.stream,
                ).columns()
            column = Column(compacted, dtype=self.dtype)
            if maintain_order:
                column = column.sorted_like(values)
            return column
        elif self.name == "unique_counts":
            values = self.children[0].evaluate(df, context=context)
            iota = plc.filling.sequence(
                values.size,
                plc.Scalar.from_py(0, plc.DataType(plc.TypeId.INT32), stream=df.stream),
                plc.Scalar.from_py(1, plc.DataType(plc.TypeId.INT32), stream=df.stream),
                stream=df.stream,
            )
            (_, (counts_table, first_index_table)) = _make_groupby(
                plc.Table([values.obj]), (values,), plc.types.NullPolicy.INCLUDE
            ).aggregate(
                [
                    plc.groupby.GroupByRequest(
                        values.obj,
                        [plc.aggregation.count(plc.types.NullPolicy.INCLUDE)],
                    ),
                    plc.groupby.GroupByRequest(iota, [plc.aggregation.min()]),
                ],
                stream=df.stream,
            )
            counts_col = counts_table.columns()[0]
            if counts_col.type() != self.dtype.plc_type:
                counts_col = plc.unary.cast(
                    counts_col, self.dtype.plc_type, stream=df.stream
                )
            return Column(
                plc.sorting.sort_by_key(
                    plc.Table([counts_col]),
                    first_index_table,
                    [plc.types.Order.ASCENDING],
                    [plc.types.NullOrder.BEFORE],
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name == "set_sorted":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            if isinstance(self.options[0], str):
                descending = self.options[0] == "descending"  # pragma: no cover
            else:
                descending, _ = self.options
            order = (
                plc.types.Order.DESCENDING if descending else plc.types.Order.ASCENDING
            )
            null_order = plc.types.NullOrder.BEFORE
            if column.null_count > 0 and (n := column.size) > 1:
                # PERF: This invokes four stream synchronisations!
                has_nulls_first = not plc.copying.get_element(
                    column.obj, 0, stream=df.stream
                ).is_valid(df.stream)
                has_nulls_last = not plc.copying.get_element(
                    column.obj, n - 1, stream=df.stream
                ).is_valid(df.stream)
                if (order == plc.types.Order.DESCENDING and has_nulls_first) or (
                    order == plc.types.Order.ASCENDING and has_nulls_last
                ):
                    null_order = plc.types.NullOrder.AFTER
            return column.set_sorted(
                is_sorted=plc.types.Sorted.YES,
                order=order,
                null_order=null_order,
            )
        elif self.name == "approx_n_unique":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            sketch = plc.reduce.ApproxDistinctCount(
                plc.Table([column.obj]),
                null_handling=plc.types.NullPolicy.INCLUDE,
                nan_handling=plc.types.NanPolicy.NAN_IS_VALID,
                stream=df.stream,
            )
            nunique = sketch.estimate(stream=df.stream)
            return Column(
                plc.Column.from_scalar(
                    plc.Scalar.from_py(nunique, self.dtype.plc_type, stream=df.stream),
                    1,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name == "value_counts":
            (sort, _, _, normalize) = self.options
            count_agg = [plc.aggregation.count(plc.types.NullPolicy.INCLUDE)]
            keys = tuple(child.evaluate(df, context=context) for child in self.children)
            gb_requests = [
                plc.groupby.GroupByRequest(key.obj, count_agg) for key in keys
            ]
            (keys_table, (counts_table,)) = _make_groupby(
                plc.Table([key.obj for key in keys]),
                keys,
                plc.types.NullPolicy.INCLUDE,
            ).aggregate(gb_requests, stream=df.stream)
            if sort:
                sort_indices = plc.sorting.stable_sorted_order(
                    counts_table,
                    [plc.types.Order.DESCENDING],
                    [plc.types.NullOrder.BEFORE],
                    stream=df.stream,
                )
                counts_table = plc.copying.gather(
                    counts_table,
                    sort_indices,
                    plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                    stream=df.stream,
                )
                keys_table = plc.copying.gather(
                    keys_table,
                    sort_indices,
                    plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                    stream=df.stream,
                )
            keys_col = keys_table.columns()[0]
            counts_col = counts_table.columns()[0]
            if normalize:
                total_counts = plc.reduce.reduce(
                    counts_col,
                    plc.aggregation.sum(),
                    plc.DataType(plc.TypeId.UINT64),
                    stream=df.stream,
                )
                counts_col = plc.binaryop.binary_operation(
                    counts_col,
                    total_counts,
                    plc.binaryop.BinaryOperator.DIV,
                    plc.DataType(plc.TypeId.FLOAT64),
                    stream=df.stream,
                )
            elif counts_col.type().id() == plc.TypeId.INT32:
                counts_col = plc.unary.cast(
                    counts_col, plc.DataType(plc.TypeId.UINT32), stream=df.stream
                )

            plc_column = plc.Column(
                self.dtype.plc_type,
                counts_col.size(),
                None,
                None,
                0,
                0,
                [keys_col, counts_col],
            )
            return Column(plc_column, dtype=self.dtype)
        elif self.name == "index_of":
            column = self.children[0].evaluate(df, context=context)
            if column.size == 0:
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            value_expr = self.children[1]
            is_float = plc.traits.is_floating_point(column.dtype.plc_type)
            if isinstance(value_expr, Literal):
                py_value = value_expr.value
                value = plc.Scalar.from_py(
                    py_value, column.dtype.plc_type, stream=df.stream
                )
            else:
                value = value_expr.evaluate(df, context=context).obj_scalar(
                    stream=df.stream
                )
                py_value = value.to_py(stream=df.stream) if is_float else None
            if is_float and isinstance(py_value, float) and math.isnan(py_value):
                mask = plc.unary.is_nan(column.obj, stream=df.stream)
            else:
                mask = plc.binaryop.binary_operation(
                    column.obj,
                    value,
                    plc.binaryop.BinaryOperator.NULL_EQUALS,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                )
            indices = plc.filling.sequence(
                column.size,
                plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream),
                plc.Scalar.from_py(1, self.dtype.plc_type, stream=df.stream),
                stream=df.stream,
            )
            matched = plc.stream_compaction.apply_retention_mask(
                plc.Table([indices]), mask, stream=df.stream
            ).columns()[0]
            if matched.size() == 0:
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            (first,) = plc.copying.slice(
                plc.Table([matched]), [0, 1], stream=df.stream
            )[0].columns()
            return Column(first, dtype=self.dtype)
        elif self.name == "search_sorted":
            side, descending = self.options
            column = self.children[0].evaluate(df, context=context)
            needles = self.children[1].evaluate(df, context=context)
            order = (
                plc.types.Order.DESCENDING if descending else plc.types.Order.ASCENDING
            )
            bound = (
                plc.search.upper_bound if side == "right" else plc.search.lower_bound
            )
            indices = bound(
                plc.Table([column.obj]),
                plc.Table([needles.obj]),
                [order],
                [plc.types.NullOrder.BEFORE],
                stream=df.stream,
            )
            return Column(
                plc.unary.cast(indices, self.dtype.plc_type, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "drop_nans":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            if not plc.traits.is_floating_point(column.obj.type()):
                return column
            return Column(
                plc.stream_compaction.drop_nans(
                    plc.Table([column.obj]), [0], 1, stream=df.stream
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name == "drop_nulls":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            if (null_count := column.null_count) == 0:
                return column
            if column.is_sorted == plc.types.Sorted.YES:
                bounds = (
                    [null_count, column.size]
                    if sorting.nulls_at_start(column)
                    else [0, column.size - null_count]
                )
                (sliced,) = plc.copying.slice(column.obj, bounds, stream=df.stream)
                if sliced.null_count() == 0:
                    return Column(
                        sliced.copy(stream=df.stream), dtype=self.dtype
                    ).sorted_like(column)
            return Column(
                plc.stream_compaction.drop_nulls(
                    plc.Table([column.obj]), [0], 1, stream=df.stream
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name == "fill_null":
            column = self.children[0].evaluate(df, context=context)
            fill_value = self.children[1]
            if column.null_count == 0 and (
                column.size != 1 or isinstance(fill_value, Literal)
            ):
                return column
            if isinstance(fill_value, Literal):
                arg = plc.Scalar.from_py(
                    fill_value.value, fill_value.dtype.plc_type, stream=df.stream
                )
            else:
                evaluated = fill_value.evaluate(df, context=context)
                if column.size == 1:
                    if column.null_count == 0:
                        (column,) = broadcast(
                            column, target_length=evaluated.size, stream=df.stream
                        )
                        return column
                    return Column(evaluated.obj, dtype=self.dtype).sorted_like(
                        evaluated
                    )
                arg = (
                    evaluated.obj_scalar(stream=df.stream)
                    if evaluated.is_scalar
                    else evaluated.obj
                )
            if isinstance(arg, plc.Scalar) and dtypes.can_cast(
                column.dtype.plc_type, arg.type()
            ):  # pragma: no cover
                arg = (
                    Column(
                        plc.Column.from_scalar(arg, 1, stream=df.stream),
                        dtype=fill_value.dtype,
                    )
                    .astype(column.dtype, stream=df.stream)
                    .obj.to_scalar(stream=df.stream)
                )
            return Column(
                plc.replace.replace_nulls(column.obj, arg, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "fill_null_with_strategy":
            column = self.children[0].evaluate(df, context=context)
            strategy, limit = self.options
            if (
                column.null_count == 0
                or limit == 0
                or (
                    column.null_count == column.size and strategy not in {"zero", "one"}
                )
            ):
                return column

            replacement: plc.replace.ReplacePolicy | plc.Scalar
            if strategy == "forward":
                replacement = plc.replace.ReplacePolicy.PRECEDING
            elif strategy == "backward":
                replacement = plc.replace.ReplacePolicy.FOLLOWING
            elif strategy in {"min", "max"}:
                # Polars ignores NaN here unless every non-null value is NaN, while
                # libcudf min/max propagate NaN, so mask the NaNs out first. If every
                # non-null value is NaN, reduce the input as is to get the NaN.
                source = column
                if plc.traits.is_floating_point(column.dtype.plc_type):
                    masked = column.mask_nans(stream=df.stream)
                    if masked.null_count != masked.size:
                        source = masked
                replacement = plc.reduce.reduce(
                    source.obj,
                    plc.aggregation.min()
                    if strategy == "min"
                    else plc.aggregation.max(),
                    column.dtype.plc_type,
                    stream=df.stream,
                )
            elif strategy == "mean":
                replacement = plc.reduce.reduce(
                    column.obj,
                    plc.aggregation.mean(),
                    plc.DataType(plc.TypeId.FLOAT64),
                    stream=df.stream,
                )
            elif strategy == "zero":
                replacement = plc.scalar.Scalar.from_py(
                    0, dtype=column.dtype.plc_type, stream=df.stream
                )
            elif strategy == "one":
                replacement = plc.scalar.Scalar.from_py(
                    1, dtype=column.dtype.plc_type, stream=df.stream
                )
            else:
                assert_never(strategy)

            if strategy == "mean":
                return Column(
                    plc.replace.replace_nulls(
                        plc.unary.cast(
                            column.obj,
                            plc.DataType(plc.TypeId.FLOAT64),
                            stream=df.stream,
                        ),
                        replacement,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                ).astype(self.dtype, stream=df.stream)
            return Column(
                plc.replace.replace_nulls(column.obj, replacement, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "as_list":
            children = [child.evaluate(df, context=context) for child in self.children]
            inner_dtype = self.dtype.children[0]
            children = [
                child.astype(inner_dtype, stream=df.stream)
                if child.dtype != inner_dtype
                else child
                for child in children
            ]
            as_list_non_unit_sizes = {
                child.size for child in children if child.size != 1
            }
            if len(as_list_non_unit_sizes) > 1:
                raise pl.exceptions.ShapeError(
                    "as_list inputs have incompatible lengths "
                    f"{[c.size for c in children]}"
                )
            broadcasted = broadcast(
                *children,
                target_length=next(iter(as_list_non_unit_sizes), None),
                stream=df.stream,
            )
            row_count = broadcasted[0].size
            element_count = len(broadcasted)
            offsets = plc.filling.sequence(
                row_count + 1,
                plc.Scalar.from_py(0, plc.DataType(plc.TypeId.INT32), stream=df.stream),
                plc.Scalar.from_py(
                    element_count, plc.DataType(plc.TypeId.INT32), stream=df.stream
                ),
                stream=df.stream,
            )
            elements = plc.reshape.interleave_columns(
                plc.Table([child.obj for child in broadcasted]), stream=df.stream
            )
            return Column(
                plc.Column(
                    data_type=self.dtype.plc_type,
                    size=row_count,
                    data=None,
                    mask=None,
                    null_count=0,
                    offset=0,
                    children=[offsets, elements],
                ),
                dtype=self.dtype,
            )
        elif self.name == "as_struct":
            children = [child.evaluate(df, context=context) for child in self.children]
            non_unit_sizes = [c.size for c in children if c.size != 1]
            broadcasted = broadcast(
                *children,
                target_length=max(non_unit_sizes) if non_unit_sizes else None,
                stream=df.stream,
            )
            # libcudf ignores a struct child's own offset, so copy sliced children.
            return Column(
                plc.Column(
                    data_type=self.dtype.plc_type,
                    size=broadcasted[0].size,
                    data=None,
                    mask=None,
                    null_count=0,
                    offset=0,
                    children=[
                        c.obj.copy(stream=df.stream) if c.obj.offset() != 0 else c.obj
                        for c in broadcasted
                    ],
                ),
                dtype=self.dtype,
            )
        elif self.name == "coalesce":
            first_child, *other_children = self.children
            result = (
                first_child.evaluate(df, context=context)
                .astype(self.dtype, stream=df.stream)
                .obj
            )
            for child in other_children:
                if result.size() != 1 and result.null_count() == 0:
                    break
                cast_candidate = child.evaluate(df, context=context).astype(
                    self.dtype, stream=df.stream
                )
                if result.size() == 1 and not cast_candidate.is_scalar:
                    result = plc.filling.repeat(
                        plc.Table([result]),
                        cast_candidate.size,
                        stream=df.stream,
                    ).columns()[0]
                if result.null_count() == 0:
                    continue
                fill = (
                    cast_candidate.obj_scalar(stream=df.stream)
                    if cast_candidate.is_scalar
                    else cast_candidate.obj
                )
                result = plc.replace.replace_nulls(result, fill, stream=df.stream)
            return Column(result, dtype=self.dtype)
        elif self.name == "rank":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            method_str, descending, _ = self.options

            method = {
                "average": plc.aggregation.RankMethod.AVERAGE,
                "min": plc.aggregation.RankMethod.MIN,
                "max": plc.aggregation.RankMethod.MAX,
                "dense": plc.aggregation.RankMethod.DENSE,
                "ordinal": plc.aggregation.RankMethod.FIRST,
            }[method_str]

            order = (
                plc.types.Order.DESCENDING if descending else plc.types.Order.ASCENDING
            )

            ranked: plc.Column = plc.sorting.rank(
                column.obj,
                method,
                order,
                plc.types.NullPolicy.EXCLUDE,
                plc.types.NullOrder.BEFORE if descending else plc.types.NullOrder.AFTER,
                percentage=False,
                stream=df.stream,
            )

            # Min/Max/Dense/Ordinal -> IDX_DTYPE
            # See https://github.com/pola-rs/polars/blob/main/crates/polars-ops/src/series/ops/rank.rs
            if method_str in {"min", "max", "dense", "ordinal"}:
                dest = self.dtype.plc_type.id()
                src = ranked.type().id()
                if dest == plc.TypeId.UINT32 and src != plc.TypeId.UINT32:
                    ranked = plc.unary.cast(
                        ranked, plc.DataType(plc.TypeId.UINT32), stream=df.stream
                    )
                elif (
                    dest == plc.TypeId.UINT64 and src != plc.TypeId.UINT64
                ):  # pragma: no cover
                    ranked = plc.unary.cast(
                        ranked, plc.DataType(plc.TypeId.UINT64), stream=df.stream
                    )

            return Column(ranked, dtype=self.dtype)
        elif self.name == "repeat":
            value_expr, n_expr = self.children
            repeat_col = value_expr.evaluate(df, context=context)
            if isinstance(n_expr, Literal):
                # A negative literal count is rejected in __init__.
                rep_count: int = n_expr.value
            else:
                rep_count = cast(
                    "int",
                    (
                        n_expr.evaluate(df, context=context)
                        .obj_scalar(stream=df.stream)
                        .to_py(stream=df.stream)
                    ),
                )
                if rep_count < 0:
                    raise pl.exceptions.InvalidOperationError("n must not be negative")
            return Column(
                plc.filling.repeat(
                    plc.Table([repeat_col.obj]),
                    rep_count,
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name == "repeat_by":
            repeat_by_col, count_column = (
                child.evaluate(df, context=context) for child in self.children
            )
            min_count = cast(
                "int | None",
                plc.reduce.reduce(
                    count_column.obj,
                    plc.aggregation.min(),
                    count_column.dtype.plc_type,
                    stream=df.stream,
                ).to_py(stream=df.stream),
            )
            if min_count is not None and min_count < 0:
                raise pl.exceptions.InvalidOperationError("n must not be negative")
            count_column = count_column.astype(DataType(pl.Int32()), stream=df.stream)
            if count_column.null_count > 0:
                repeat_count = Column(
                    plc.replace.replace_nulls(
                        count_column.obj,
                        plc.Scalar.from_py(
                            0, count_column.dtype.plc_type, stream=df.stream
                        ),
                        stream=df.stream,
                    ),
                    dtype=count_column.dtype,
                )
            else:
                repeat_count = count_column
            repeated = plc.filling.repeat(
                plc.Table([repeat_by_col.obj]), repeat_count.obj, stream=df.stream
            ).columns()[0]
            offsets = plc.reduce.scan(
                repeat_count.obj,
                plc.aggregation.sum(),
                plc.reduce.ScanType.INCLUSIVE,
                stream=df.stream,
            )
            offsets = plc.concatenate.concatenate(
                [
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(0, offsets.type(), stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    offsets,
                ],
                stream=df.stream,
            )
            return Column(
                plc.Column(
                    self.dtype.plc_type,
                    repeat_by_col.size,
                    None,
                    plc.null_mask.copy_bitmask(count_column.obj, stream=df.stream)
                    if count_column.null_count > 0
                    else None,
                    count_column.null_count,
                    0,
                    [offsets, repeated],
                ),
                dtype=self.dtype,
            )
        elif self.name == "top_k":
            column = self.children[0].evaluate(df, context=context)
            (reverse,) = self.options
            k = self._top_k_count(self.children[1], df, context)
            order = plc.types.Order.ASCENDING if reverse else plc.types.Order.DESCENDING
            if column.is_sorted == plc.types.Sorted.YES:
                k = min(k, column.size)
                return Column(
                    self._sorted_top_k(column.obj, column, k, order, df.stream),
                    dtype=self.dtype,
                ).set_sorted(
                    is_sorted=plc.types.Sorted.YES,
                    order=order,
                    null_order=column.null_order,
                )
            return Column(
                plc.sorting.top_k(column.obj, k, order, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "top_k_by":
            col_value = self.children[0].evaluate(df, context=context)
            by = self.children[2].evaluate(df, context=context)
            if by.size != col_value.size:
                # A scalar key (e.g. ``x.max()``) applies to every row.
                by = broadcast(by, target_length=col_value.size, stream=df.stream)[0]
            (descending,) = self.options
            k = self._top_k_count(self.children[1], df, context)
            order = (
                plc.types.Order.ASCENDING
                if descending[0]
                else plc.types.Order.DESCENDING
            )
            if by.is_sorted == plc.types.Sorted.YES:
                k = min(k, by.size)
                return Column(
                    self._sorted_top_k(col_value.obj, by, k, order, df.stream),
                    dtype=self.dtype,
                )
            indices = plc.sorting.top_k_order(by.obj, k, order, stream=df.stream)
            return Column(
                plc.copying.gather(
                    plc.Table([col_value.obj]),
                    indices,
                    plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name in ("shift", "shift_and_fill"):
            column = self.children[0].evaluate(df, context=context)
            n_expr = self.children[1]
            if isinstance(n_expr, Literal):
                offset = n_expr.value
            else:
                n_col = n_expr.evaluate(df, context=context)
                offset_py = n_col.obj_scalar(stream=df.stream).to_py(stream=df.stream)
                assert isinstance(offset_py, int)
                offset = offset_py
            if self.name == "shift":
                fill_scalar = plc.Scalar.from_py(
                    None, column.dtype.plc_type, stream=df.stream
                )
            else:
                fill_expr = self.children[2]
                if isinstance(fill_expr, Literal):
                    fill_scalar = plc.Scalar.from_py(
                        fill_expr.value, column.dtype.plc_type, stream=df.stream
                    )
                else:
                    fill_col = fill_expr.evaluate(df, context=context)
                    fill_scalar = fill_col.obj_scalar(stream=df.stream)
            return Column(
                plc.copying.shift(column.obj, offset, fill_scalar, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "reverse":
            column = self.children[0].evaluate(df, context=context)
            return Column(
                plc.copying.reverse(column.obj, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "reinterpret":
            column = self.children[0].evaluate(df, context=context)
            return column.astype(self.dtype, stream=df.stream)
        elif self.name == "clip":
            column = self.children[0].evaluate(df, context=context)
            has_min, has_max = self.options
            bound_children = iter(self.children[1:])
            lower = (
                self._bound_clip_operand(next(bound_children), self.dtype, df, context)
                if has_min
                else None
            )
            upper = (
                self._bound_clip_operand(next(bound_children), self.dtype, df, context)
                if has_max
                else None
            )
            out_type = self.dtype.plc_type
            if self._is_clamp_scalar(lower) and self._is_clamp_scalar(upper):
                null_bound = plc.Scalar.from_py(None, out_type, stream=df.stream)
                return Column(
                    plc.replace.clamp(
                        column.obj,
                        lower if lower is not None else null_bound,
                        upper if upper is not None else null_bound,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            clamped = column.obj
            if lower is not None:
                clamped = plc.binaryop.binary_operation(
                    clamped,
                    lower,
                    plc.binaryop.BinaryOperator.NULL_MAX,
                    out_type,
                    stream=df.stream,
                )
            if upper is not None:
                clamped = plc.binaryop.binary_operation(
                    clamped,
                    upper,
                    plc.binaryop.BinaryOperator.NULL_MIN,
                    out_type,
                    stream=df.stream,
                )
            is_float = plc.traits.is_floating_point(out_type)
            if column.null_count > 0 or is_float:
                clampable = plc.unary.is_valid(column.obj, stream=df.stream)
                if is_float:
                    not_nan = plc.unary.unary_operation(
                        plc.unary.is_nan(column.obj, stream=df.stream),
                        plc.unary.UnaryOperator.NOT,
                        stream=df.stream,
                    )
                    clampable = plc.binaryop.binary_operation(
                        clampable,
                        not_nan,
                        plc.binaryop.BinaryOperator.LOGICAL_AND,
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    )
                clamped = plc.copying.copy_if_else(
                    clamped,
                    column.obj,
                    clampable,
                    stream=df.stream,
                )
            return Column(clamped, dtype=self.dtype)
        elif self.name in UnaryFunction._horizontal_fold_ops:
            op = UnaryFunction._horizontal_fold_ops[self.name]
            columns = self._horizontal_broadcast_columns(df, context=context)
            originals = columns
            is_float = plc.traits.is_floating_point(self.dtype.plc_type)
            bool8 = plc.DataType(plc.TypeId.BOOL8)
            if is_float:
                # Polars skips NaN like a null in max/min_horizontal, while the
                # binary NULL_MAX/NULL_MIN follow IEEE ordering.
                null_scalar = plc.Scalar.from_py(
                    None, self.dtype.plc_type, stream=df.stream
                )
                false = plc.Scalar.from_py(False, bool8, stream=df.stream)  # noqa: FBT003
                columns = [
                    plc.copying.copy_if_else(
                        null_scalar,
                        col,
                        plc.replace.replace_nulls(
                            plc.unary.is_nan(col, stream=df.stream),
                            false,
                            stream=df.stream,
                        ),
                        stream=df.stream,
                    )
                    for col in columns
                ]
            result = columns[0]
            for other in columns[1:]:
                result = plc.binaryop.binary_operation(
                    result, other, op, self.dtype.plc_type, stream=df.stream
                )
            if is_float:
                # A row with no non-NaN value but at least one NaN is NaN.
                for col in originals:
                    use_nan = plc.binaryop.binary_operation(
                        plc.replace.replace_nulls(
                            plc.unary.is_nan(col, stream=df.stream),
                            false,
                            stream=df.stream,
                        ),
                        plc.unary.is_null(result, stream=df.stream),
                        plc.binaryop.BinaryOperator.LOGICAL_AND,
                        bool8,
                        stream=df.stream,
                    )
                    result = plc.copying.copy_if_else(
                        col, result, use_nan, stream=df.stream
                    )
            return Column(result, dtype=self.dtype)
        elif self.name == "mean_horizontal":
            (ignore_nulls,) = self.options
            add = plc.binaryop.BinaryOperator.ADD
            denominator: plc.Column | plc.Scalar
            columns = self._horizontal_broadcast_columns(df, context=context)
            if ignore_nulls:
                zero = plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream)
                filled = [
                    plc.replace.replace_nulls(col, zero, stream=df.stream)
                    for col in columns
                ]
                numerator = filled[0]
                for col in filled[1:]:
                    numerator = plc.binaryop.binary_operation(
                        numerator, col, add, self.dtype.plc_type, stream=df.stream
                    )
                valid_counts = [
                    plc.unary.cast(
                        plc.unary.is_valid(col, stream=df.stream),
                        self.dtype.plc_type,
                        stream=df.stream,
                    )
                    for col in columns
                ]
                denominator = valid_counts[0]
                for col in valid_counts[1:]:
                    denominator = plc.binaryop.binary_operation(
                        denominator, col, add, self.dtype.plc_type, stream=df.stream
                    )
                # Rows where every value was null have a zero non-null count and
                # must produce null (matching Polars) rather than 0 / 0 == NaN.
                denominator = plc.replace.find_and_replace_all(
                    denominator,
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        1,
                        stream=df.stream,
                    ),
                    stream=df.stream,
                )
            else:
                numerator = columns[0]
                for col in columns[1:]:
                    numerator = plc.binaryop.binary_operation(
                        numerator, col, add, self.dtype.plc_type, stream=df.stream
                    )
                denominator = plc.Scalar.from_py(
                    float(len(columns)), self.dtype.plc_type, stream=df.stream
                )
            return Column(
                plc.binaryop.binary_operation(
                    numerator,
                    denominator,
                    plc.binaryop.BinaryOperator.DIV,
                    self.dtype.plc_type,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name == "sum_horizontal":
            (ignore_nulls,) = self.options
            columns = self._horizontal_broadcast_columns(df, context=context)
            if ignore_nulls:
                # Treat nulls as the additive identity so that a row is only
                # null when Polars would produce null (never, for sum).
                zero = plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream)
                columns = [
                    plc.replace.replace_nulls(col, zero, stream=df.stream)
                    for col in columns
                ]
            result = columns[0]
            for other in columns[1:]:
                result = plc.binaryop.binary_operation(
                    result,
                    other,
                    plc.binaryop.BinaryOperator.ADD,
                    self.dtype.plc_type,
                    stream=df.stream,
                )
            return Column(result, dtype=self.dtype)
        elif self.name == "extend_constant":
            column = self.children[0].evaluate(df, context=context)
            value_expr = self.children[1]
            n_expr = self.children[2]
            if isinstance(n_expr, Literal):
                count = n_expr.value
            else:
                count = (
                    n_expr.evaluate(df, context=context)
                    .obj_scalar(stream=df.stream)
                    .to_py(stream=df.stream)
                )
            if count < 0:
                # Polars raises during runtime
                raise pl.exceptions.InvalidOperationError("n must not be negative")
            elif count == 0:
                return column
            if isinstance(value_expr, Literal):
                fill = plc.Scalar.from_py(
                    value_expr.value, self.dtype.plc_type, stream=df.stream
                )
            else:
                fill = value_expr.evaluate(df, context=context).obj_scalar(
                    stream=df.stream
                )
            extension = plc.Column.from_scalar(fill, count, stream=df.stream)
            return Column(
                plc.concatenate.concatenate([column.obj, extension], stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name == "gather_every":
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            offset, n = self.options
            size = column.obj.size()
            if size == 0 or (offset == 0 and n == 1):
                return column
            if offset >= size:
                return Column(
                    plc.copying.empty_like(column.obj, stream=df.stream),
                    dtype=self.dtype,
                )
            count = (size - offset + n - 1) // n
            indices = plc.filling.sequence(
                count,
                plc.Scalar.from_py(
                    offset, plc.DataType(plc.TypeId.INT32), stream=df.stream
                ),
                plc.Scalar.from_py(n, plc.DataType(plc.TypeId.INT32), stream=df.stream),
                stream=df.stream,
            )
            return Column(
                plc.copying.gather(
                    plc.Table([column.obj]),
                    indices,
                    plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                    stream=df.stream,
                ).columns()[0],
                dtype=self.dtype,
            )
        elif self.name in UnaryFunction._supported_math_fns:
            column = (
                self.children[0]
                .evaluate(df, context=context)
                .astype(self.dtype, stream=df.stream)
            )
            if self.name in ("log1p", "cot"):
                column_ref = plc.expressions.ColumnReference(0)
                one = plc.expressions.Literal(
                    plc.Scalar.from_py(1.0, self.dtype.plc_type, stream=df.stream)
                )
                if self.name == "log1p":
                    expression = plc.expressions.Operation(
                        plc.expressions.ASTOperator.LOG,
                        plc.expressions.Operation(
                            plc.expressions.ASTOperator.ADD, column_ref, one
                        ),
                    )
                else:
                    # cot
                    expression = plc.expressions.Operation(
                        plc.expressions.ASTOperator.DIV,
                        one,
                        plc.expressions.Operation(
                            plc.expressions.ASTOperator.TAN, column_ref
                        ),
                    )
                return Column(
                    plc.transform.compute_column(
                        plc.Table([column.obj]), expression, stream=df.stream
                    ),
                    dtype=self.dtype,
                )
            elif self.name in ("degrees", "radians"):
                if self.name == "degrees":
                    factor = 180.0 / math.pi
                else:
                    # radians
                    factor = math.pi / 180.0
                out_type = self.dtype.plc_type
                return Column(
                    plc.binaryop.binary_operation(
                        column.obj,
                        plc.Scalar.from_py(factor, out_type, stream=df.stream),
                        plc.binaryop.BinaryOperator.MUL,
                        out_type,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            else:
                # sign
                operand = column.obj
                out_type = self.dtype.plc_type
                is_float = plc.traits.is_floating_point(out_type)
                zero_py = 0.0 if is_float else 0
                one_py = zero_py + 1
                neg_one_py = -one_py
                zero = plc.Scalar.from_py(zero_py, out_type, stream=df.stream)
                positive = plc.binaryop.binary_operation(
                    operand,
                    zero,
                    plc.binaryop.BinaryOperator.GREATER,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                )
                signed = plc.copying.copy_if_else(
                    plc.Scalar.from_py(one_py, out_type, stream=df.stream),
                    operand,
                    positive,
                    stream=df.stream,
                )
                if not plc.traits.is_unsigned(out_type):
                    negative = plc.binaryop.binary_operation(
                        operand,
                        zero,
                        plc.binaryop.BinaryOperator.LESS,
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    )
                    signed = plc.copying.copy_if_else(
                        plc.Scalar.from_py(neg_one_py, out_type, stream=df.stream),
                        signed,
                        negative,
                        stream=df.stream,
                    )
                return Column(signed, dtype=self.dtype)
        elif self.name in self._OP_MAPPING:
            column = self.children[0].evaluate(df, context=context)
            if self.name == "negate":
                _check_negate_supported(column.dtype)
            if column.dtype.plc_type.id() != self.dtype.id():
                arg = plc.unary.cast(column.obj, self.dtype.plc_type, stream=df.stream)
            else:
                arg = column.obj
            return Column(
                plc.unary.unary_operation(
                    arg, self._OP_MAPPING[self.name], stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name in UnaryFunction._supported_cum_aggs:
            column = self.children[0].evaluate(df, context=context)
            (reverse,) = self.options
            # https://github.com/NVIDIA/cudf/issues/23208 for a native reverse scan
            if self.name == "cum_count":
                # cum_count is the cumulative count of non-null values.
                counts = plc.unary.cast(
                    plc.unary.is_valid(column.obj, stream=df.stream),
                    self.dtype.plc_type,
                    stream=df.stream,
                )
                if reverse:
                    # A reverse cumulative aggregation is a forward one over
                    # the reversed column, reversed back into place.
                    counts = plc.copying.reverse(counts, stream=df.stream)
                result = plc.reduce.scan(
                    counts,
                    plc.aggregation.sum(),
                    plc.reduce.ScanType.INCLUSIVE,
                    stream=df.stream,
                )
                if reverse:
                    result = plc.copying.reverse(result, stream=df.stream)
                return Column(result, dtype=self.dtype)
            if (
                self.name in {"cum_min", "cum_max"}
                and column.is_sorted == plc.types.Sorted.YES
            ):
                unchanged_order = (
                    plc.types.Order.ASCENDING
                    if (self.name == "cum_max") != reverse
                    else plc.types.Order.DESCENDING
                )
                if column.order == unchanged_order and not (
                    self.name == "cum_max"
                    and plc.traits.is_floating_point(column.dtype.plc_type)
                ):
                    return column
            plc_col = column.obj
            if reverse:
                # A reverse cumulative aggregation is a forward one over the
                # reversed column, reversed back into place.
                plc_col = plc.copying.reverse(plc_col, stream=df.stream)
            col_type = column.dtype.plc_type
            # cum_sum casts
            # Int8, UInt8, Int16, UInt16 -> Int64 for overflow prevention
            # Bool -> UInt32
            # cum_prod casts integer dtypes < int64 and bool to int64
            # See:
            # https://github.com/pola-rs/polars/blob/main/crates/polars-ops/src/series/ops/cum_agg.rs
            if (
                self.name == "cum_sum"
                and col_type.id()
                in {
                    plc.TypeId.INT8,
                    plc.TypeId.UINT8,
                    plc.TypeId.INT16,
                    plc.TypeId.UINT16,
                }
            ) or (
                self.name == "cum_prod"
                and plc.traits.is_integral(col_type)
                and plc.types.size_of(col_type) <= 4
            ):
                plc_col = plc.unary.cast(
                    plc_col, plc.DataType(plc.TypeId.INT64), stream=df.stream
                )
            elif (
                self.name == "cum_sum"
                and column.dtype.plc_type.id() == plc.TypeId.BOOL8
            ):
                plc_col = plc.unary.cast(
                    plc_col, plc.DataType(plc.TypeId.UINT32), stream=df.stream
                )
            if self.name == "cum_sum":
                agg = plc.aggregation.sum()
            elif self.name == "cum_prod":
                agg = plc.aggregation.product()
            elif self.name == "cum_min":
                agg = plc.aggregation.min()
            elif self.name == "cum_max":
                agg = plc.aggregation.max()

            if self.name in {"cum_min", "cum_max"} and plc.traits.is_floating_point(
                col_type
            ):
                # Polars skips NaN: a NaN takes the result of the preceding
                # values, or stays NaN if no value precedes it.
                scanned = plc.reduce.scan(
                    plc.transform.column_nans_to_nulls(plc_col, stream=df.stream),
                    agg,
                    plc.reduce.ScanType.INCLUSIVE,
                    stream=df.stream,
                )
                nan_filled = plc.replace.replace_nulls(
                    scanned, plc.replace.ReplacePolicy.PRECEDING, stream=df.stream
                )
                use_filled = plc.binaryop.binary_operation(
                    plc.unary.is_valid(nan_filled, stream=df.stream),
                    plc.unary.is_valid(plc_col, stream=df.stream),
                    plc.binaryop.BinaryOperator.LOGICAL_AND,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                )
                result = plc.copying.copy_if_else(
                    nan_filled, plc_col, use_filled, stream=df.stream
                )
            else:
                result = plc.reduce.scan(
                    plc_col, agg, plc.reduce.ScanType.INCLUSIVE, stream=df.stream
                )
            if reverse:
                result = plc.copying.reverse(result, stream=df.stream)
            return Column(result, dtype=self.dtype)
        raise NotImplementedError(
            f"Unimplemented unary function {self.name=}"
        )  # pragma: no cover; init trips first
