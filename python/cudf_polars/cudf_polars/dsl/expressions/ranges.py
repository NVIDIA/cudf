# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Range expressions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr
from cudf_polars.dsl.utils.reshape import broadcast

if TYPE_CHECKING:
    from cudf_polars.containers import DataFrame, DataType

__all__ = ["IntRanges"]


class IntRanges(Expr):
    """Generate a list of integers per row, excluding the end bound."""

    __slots__ = ()

    def __init__(self, dtype: DataType, start: Expr, end: Expr, step: Expr) -> None:
        self.dtype = dtype
        self.children = (start, end, step)
        self.is_pointwise = True
        if dtype.polars_type != pl.List(pl.Int64) or any(
            child.dtype.polars_type != pl.Int64 for child in self.children
        ):
            raise NotImplementedError("int_ranges requires Int64 inputs and output")

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate the ranges on the dataframe's stream."""
        stream = df.stream
        columns = broadcast(
            *(child.evaluate(df, context=context) for child in self.children),
            stream=stream,
        )
        start, end, step = (column.obj for column in columns)
        signed = plc.DataType(plc.TypeId.INT64)
        unsigned = plc.DataType(plc.TypeId.UINT64)
        boolean = plc.DataType(plc.TypeId.BOOL8)
        op = plc.binaryop.BinaryOperator
        zero = plc.Scalar.from_py(0, signed, stream=stream)
        one = plc.Scalar.from_py(1, signed, stream=stream)

        def binary(
            lhs: plc.Column | plc.Scalar,
            operator: plc.binaryop.BinaryOperator,
            rhs: plc.Column | plc.Scalar,
            output: plc.DataType,
        ) -> plc.Column:
            return plc.binaryop.binary_operation(
                lhs, rhs, operator, output, stream=stream
            )

        def any_true(flags: plc.Column) -> bool:
            return bool(
                plc.reduce.reduce(
                    flags, plc.aggregation.any(), boolean, stream=stream
                ).to_py(stream=stream)
            )

        # sequences requires non-null inputs. Generate empty lists for null rows
        # and restore their validity after constructing the child column.
        mask = None
        if any(column.null_count for column in columns):
            valid = plc.unary.is_valid(start, stream=stream)
            for operand in (end, step):
                valid = binary(
                    valid,
                    op.LOGICAL_AND,
                    plc.unary.is_valid(operand, stream=stream),
                    boolean,
                )
            mask = plc.transform.bools_to_mask(valid, stream=stream)
            start = plc.copying.copy_if_else(start, zero, valid, stream=stream)
            end = plc.copying.copy_if_else(end, zero, valid, stream=stream)
            step = plc.copying.copy_if_else(step, one, valid, stream=stream)

        if any_true(binary(step, op.EQUAL, zero, boolean)):
            raise pl.exceptions.InvalidOperationError("step must not be zero")

        descending = binary(step, op.LESS, zero, boolean)
        lower = plc.copying.copy_if_else(end, start, descending, stream=stream)
        upper = plc.copying.copy_if_else(start, end, descending, stream=stream)
        nonempty = binary(lower, op.LESS, upper, boolean)

        # Unsigned differences cover the full signed domain, including INT64_MIN.
        ustep = plc.unary.cast(step, unsigned, stream=stream)
        uzero = plc.Scalar.from_py(0, unsigned, stream=stream)
        uone = plc.Scalar.from_py(1, unsigned, stream=stream)
        stride = plc.copying.copy_if_else(
            binary(uzero, op.SUB, ustep, unsigned), ustep, descending, stream=stream
        )
        distance = binary(
            plc.unary.cast(upper, unsigned, stream=stream),
            op.SUB,
            plc.unary.cast(lower, unsigned, stream=stream),
            unsigned,
        )
        # ceil(distance / stride) without rounding or overflowing the numerator.
        quotient = binary(
            binary(distance, op.SUB, uone, unsigned), op.DIV, stride, unsigned
        )
        sizes = plc.copying.copy_if_else(
            binary(quotient, op.ADD, uone, unsigned), uzero, nonempty, stream=stream
        )
        limit = plc.Scalar.from_py(2**31 - 1, unsigned, stream=stream)
        if any_true(binary(sizes, op.GREATER, limit, boolean)):
            raise OverflowError("int_ranges exceeds the libcudf column size limit")
        sizes = plc.unary.cast(sizes, plc.DataType(plc.TypeId.INT32), stream=stream)
        result = plc.lists.sequences(start, sizes, step, stream=stream)
        if mask is not None:
            result = result.with_mask(*mask)
        return Column(result, dtype=self.dtype)
