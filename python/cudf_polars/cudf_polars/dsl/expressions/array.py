# SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Array DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar, cast

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from polars import _plr as polars

    from cudf_polars.containers import DataFrame

__all__ = ["ArrayFunction"]


class ArrayFunction(Expr):
    """Expression node for functions in the polars ``arr`` namespace."""

    class Name(IntEnum):
        """Internal and picklable representation of polars' `ArrayFunction`."""

        ArgMax = auto()
        ArgMin = auto()
        Concat = auto()
        Contains = auto()
        CountMatches = auto()
        Dot = auto()
        Explode = auto()
        Get = auto()
        Join = auto()
        Length = auto()
        Max = auto()
        Mean = auto()
        Median = auto()
        Min = auto()
        Shift = auto()
        Slice = auto()
        Sort = auto()
        Std = auto()
        Sum = auto()
        ToList = auto()
        ToStruct = auto()
        Var = auto()

        @classmethod
        def from_polars(cls, obj: polars._expr_nodes.ArrayFunction) -> Self:
            """Convert from polars' `ArrayFunction`."""
            return getattr(cls, str(obj).removeprefix("ArrayFunction."))

    __slots__ = ("name", "options")
    _non_child = ("dtype", "name", "options")

    _valid_ops: ClassVar[frozenset[Name]] = frozenset(
        {
            Name.Length,
            Name.Max,
            Name.Mean,
            Name.Min,
            Name.Sum,
            Name.ToList,
        }
    )
    _REDUCTIONS: ClassVar[dict[Name, Callable[[], plc.aggregation.Aggregation]]] = {
        Name.Max: plc.aggregation.max,
        Name.Mean: plc.aggregation.mean,
        Name.Min: plc.aggregation.min,
        Name.Sum: plc.aggregation.sum,
    }

    def __init__(
        self,
        dtype: DataType,
        name: ArrayFunction.Name,
        options: tuple[Any, ...],
        *children: Expr,
    ) -> None:
        self.dtype = dtype
        self.options = options
        self.name = name
        self.children = children
        self.is_pointwise = True
        if self.name not in self._valid_ops:
            raise NotImplementedError(
                f"ArrayFunction.{self.name.name} is not supported"
            )
        if self.name in self._REDUCTIONS:
            inner = children[0].dtype.polars_type
            assert isinstance(inner, pl.Array)
            if not (inner.inner.is_numeric() and not inner.inner.is_decimal()):
                raise NotImplementedError(
                    f"ArrayFunction.{self.name.name} on {inner.inner}"
                )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        (child,) = self.children
        column = child.evaluate(df, context=context)
        if self.name is ArrayFunction.Name.ToList:
            # Arrays and lists share the same libcudf LIST storage.
            return column.astype(self.dtype, stream=df.stream)
        if self.name is ArrayFunction.Name.Length:
            return Column(
                plc.lists.count_elements(column.obj, stream=df.stream),
                dtype=DataType(pl.Int32()),
            ).astype(self.dtype, stream=df.stream)
        if self.name in self._REDUCTIONS:
            stream = df.stream
            agg = self._REDUCTIONS[self.name]()
            # Explode each row together with its row number and aggregate by
            # that number: one output row per input row, in order. Nulls
            # inside a row are skipped, so an empty sum is 0 while an empty
            # min, max or mean is null; a null row gives a null result.
            int32 = plc.DataType(plc.TypeId.INT32)
            row_ids = plc.filling.sequence(
                column.size,
                plc.Scalar.from_py(0, int32, stream=stream),
                plc.Scalar.from_py(1, int32, stream=stream),
                stream=stream,
            )
            row_id_col, values = plc.lists.explode_outer(
                plc.Table([row_ids, column.obj]), 1, stream=stream
            ).columns()
            # Polars ignores NaN in min and max unless a row holds nothing
            # else, in which case the result is NaN. Sum and mean propagate NaN.
            skip_nan = self.name in {
                ArrayFunction.Name.Max,
                ArrayFunction.Name.Min,
            } and plc.traits.is_floating_point(values.type())
            requests = [
                plc.groupby.GroupByRequest(
                    plc.transform.column_nans_to_nulls(values, stream=stream)
                    if skip_nan
                    else values,
                    [agg],
                )
            ]
            if skip_nan:
                requests.append(
                    plc.groupby.GroupByRequest(
                        values,
                        [plc.aggregation.count(plc.types.NullPolicy.EXCLUDE)],
                    )
                )
            grouper = plc.groupby.GroupBy(
                plc.Table([row_id_col]),
                keys_are_sorted=plc.types.Sorted.YES,
                column_order=[plc.types.Order.ASCENDING],
                null_precedence=[plc.types.NullOrder.BEFORE],
            )
            _, results = grouper.aggregate(requests, stream=stream)
            result = results[0].columns()[0]
            if skip_nan:
                # Rows whose values are all NaN (or NaN and null) have a null
                # result above but hold values, so they become NaN.
                n_values = results[1].columns()[0]
                is_nan_row = plc.expressions.Operation(
                    plc.expressions.ASTOperator.LOGICAL_AND,
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.IS_NULL,
                        plc.expressions.ColumnReference(0),
                    ),
                    plc.expressions.Operation(
                        plc.expressions.ASTOperator.GREATER,
                        plc.expressions.ColumnReference(1),
                        plc.expressions.Literal(
                            plc.Scalar.from_py(0, n_values.type(), stream=stream)
                        ),
                    ),
                )
                result = plc.copying.copy_if_else(
                    plc.Scalar.from_py(float("nan"), result.type(), stream=stream),
                    result,
                    plc.transform.compute_column(
                        plc.Table([result, n_values]), is_nan_row, stream=stream
                    ),
                    stream=stream,
                )
            if self.name is ArrayFunction.Name.Sum:
                result = plc.replace.replace_nulls(
                    result,
                    plc.Scalar.from_py(0, result.type(), stream=stream),
                    stream=stream,
                )
            # libcudf sums integers as int64 and returns means as float64; other
            # results keep the input type.
            inner = cast("pl.Array", column.dtype.polars_type).inner
            if self.name is ArrayFunction.Name.Mean:
                inner = pl.Float64()
            elif self.name is ArrayFunction.Name.Sum and inner.is_integer():
                inner = pl.Int64()
            reduced = Column(result, dtype=DataType(inner)).astype(
                self.dtype, stream=stream
            )
            if column.null_count == 0:
                return reduced
            return Column(
                plc.copying.copy_if_else(
                    reduced.obj,
                    plc.Scalar.from_py(None, self.dtype.plc_type, stream=stream),
                    plc.unary.is_valid(column.obj, stream=stream),
                    stream=stream,
                ),
                dtype=self.dtype,
            )
        raise NotImplementedError(
            f"ArrayFunction.{self.name.name} is not supported"
        )  # pragma: no cover
