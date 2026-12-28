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

        # sequences requires non-null inputs. Generate empty lists for null rows
        # and restore their validity after constructing the child column.
        mask = None
        if any(column.null_count for column in columns):
            mask = plc.null_mask.bitmask_and([start, end, step], stream=stream)
            valid = plc.transform.mask_to_bools(
                mask[0].ptr, 0, start.size(), stream=stream
            )
            start = plc.copying.copy_if_else(start, zero, valid, stream=stream)
            end = plc.copying.copy_if_else(end, zero, valid, stream=stream)
            one = plc.Scalar.from_py(1, signed, stream=stream)
            step = plc.copying.copy_if_else(step, one, valid, stream=stream)

        zero_step = plc.binaryop.binary_operation(
            step, zero, op.EQUAL, boolean, stream=stream
        )
        if plc.reduce.reduce(
            zero_step, plc.aggregation.any(), boolean, stream=stream
        ).to_py(stream=stream):
            raise pl.exceptions.InvalidOperationError("step must not be zero")

        descending = plc.binaryop.binary_operation(
            step, zero, op.LESS, boolean, stream=stream
        )
        lower = plc.copying.copy_if_else(end, start, descending, stream=stream)
        upper = plc.copying.copy_if_else(start, end, descending, stream=stream)
        nonempty = plc.binaryop.binary_operation(
            lower, upper, op.LESS, boolean, stream=stream
        )

        # Unsigned differences cover the full signed domain, including INT64_MIN.
        ustep = plc.unary.cast(step, unsigned, stream=stream)
        uzero = plc.Scalar.from_py(0, unsigned, stream=stream)
        stride = plc.copying.copy_if_else(
            plc.binaryop.binary_operation(
                uzero, ustep, op.SUB, unsigned, stream=stream
            ),
            ustep,
            descending,
            stream=stream,
        )
        # Fuse (upper - lower - 1) / stride + 1 to avoid rounding or
        # overflowing the numerator of a ceiling division.
        Op, Col = plc.expressions.Operation, plc.expressions.ColumnReference
        ast_op = plc.expressions.ASTOperator
        uone = plc.expressions.Literal(plc.Scalar.from_py(1, unsigned, stream=stream))
        distance = Op(ast_op.SUB, Col(0), Col(1))
        quotient = Op(ast_op.DIV, Op(ast_op.SUB, distance, uone), Col(2))
        sizes = plc.transform.compute_column(
            plc.Table(
                [
                    plc.unary.cast(upper, unsigned, stream=stream),
                    plc.unary.cast(lower, unsigned, stream=stream),
                    stride,
                ]
            ),
            Op(ast_op.ADD, quotient, uone),
            stream=stream,
        )
        sizes = plc.copying.copy_if_else(sizes, uzero, nonempty, stream=stream)
        max_size = plc.reduce.reduce(
            sizes, plc.aggregation.max(), unsigned, stream=stream
        ).to_py(stream=stream)
        if max_size is not None and int(max_size) > 2**31 - 1:
            raise OverflowError("int_ranges exceeds the libcudf column size limit")
        sizes = plc.unary.cast(sizes, plc.DataType(plc.TypeId.INT32), stream=stream)
        result = plc.lists.sequences(start, sizes, step, stream=stream)
        if mask is not None:
            result = result.with_mask(*mask)
        return Column(result, dtype=self.dtype)
