# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bitwise DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr

if TYPE_CHECKING:
    from typing import Self

    from cudf_polars.containers import DataFrame

__all__ = ["BitwiseFunction"]

_UNSIGNED_TYPE: dict[plc.TypeId, plc.DataType] = {
    plc.TypeId.INT8: plc.DataType(plc.TypeId.UINT8),
    plc.TypeId.INT16: plc.DataType(plc.TypeId.UINT16),
    plc.TypeId.INT32: plc.DataType(plc.TypeId.UINT32),
    plc.TypeId.INT64: plc.DataType(plc.TypeId.UINT64),
}


class BitwiseFunction(Expr):
    """Bitwise counting functions on integer and Boolean columns."""

    class Name(IntEnum):
        """Internal and picklable representation of polars' `BitwiseFunction`."""

        CountOnes = auto()
        CountZeros = auto()
        LeadingOnes = auto()
        LeadingZeros = auto()
        TrailingOnes = auto()
        TrailingZeros = auto()

        @classmethod
        def from_polars(cls, obj: Any) -> Self:
            """Convert from polars' `BitwiseFunction`."""
            _, name = str(obj).split(".", maxsplit=1)
            try:
                return cls[name]
            except KeyError:
                raise NotImplementedError(f"{obj} is not supported") from None

    __slots__ = ("name", "options")
    _non_child = ("dtype", "name", "options")

    def __init__(
        self,
        dtype: DataType,
        name: BitwiseFunction.Name,
        options: tuple[Any, ...],
        *children: Expr,
    ) -> None:
        self.dtype = dtype
        self.options = options
        self.name = name
        self.children = children
        self.is_pointwise = True
        (child,) = children
        input_type = child.dtype.polars_type
        if not (input_type.is_integer() or isinstance(input_type, pl.Boolean)):
            raise NotImplementedError(
                f"BitwiseFunction.{self.name.name} is not supported "
                f"for {input_type} input"
            )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        (child,) = self.children
        column = child.evaluate(df, context=context)
        if self.name in {self.Name.LeadingOnes, self.Name.LeadingZeros}:
            input_type = child.dtype.polars_type
            if isinstance(input_type, pl.Boolean):
                result = plc.unary.unary_operation(
                    column.obj, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
                )
                if self.name == self.Name.LeadingZeros:
                    result = plc.binaryop.binary_operation(
                        plc.Scalar.from_py(
                            1, plc.DataType(plc.TypeId.INT32), stream=df.stream
                        ),
                        result,
                        plc.binaryop.BinaryOperator.SUB,
                        plc.DataType(plc.TypeId.INT32),
                        stream=df.stream,
                    )
            else:
                bit_width = 8 * plc.types.size_of(child.dtype.plc_type)
                result = (
                    plc.unary.unary_operation(
                        column.obj, plc.unary.UnaryOperator.BIT_INVERT, stream=df.stream
                    )
                    if self.name == self.Name.LeadingOnes
                    else column.obj
                )
                result_type = child.dtype.plc_type
                for shift in (1 << i for i in range(bit_width.bit_length() - 1)):
                    shifted = plc.binaryop.binary_operation(
                        result,
                        plc.Scalar.from_py(
                            shift, plc.DataType(plc.TypeId.INT32), stream=df.stream
                        ),
                        plc.binaryop.BinaryOperator.SHIFT_RIGHT_UNSIGNED,
                        result_type,
                        stream=df.stream,
                    )
                    result = plc.binaryop.binary_operation(
                        result,
                        shifted,
                        plc.binaryop.BinaryOperator.BITWISE_OR,
                        result_type,
                        stream=df.stream,
                    )
                result = plc.unary.unary_operation(
                    result, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
                )
                result = plc.binaryop.binary_operation(
                    plc.Scalar.from_py(
                        bit_width, plc.DataType(plc.TypeId.INT32), stream=df.stream
                    ),
                    result,
                    plc.binaryop.BinaryOperator.SUB,
                    plc.DataType(plc.TypeId.INT32),
                    stream=df.stream,
                )
        elif self.name in {
            self.Name.TrailingOnes,
            self.Name.TrailingZeros,
        } and not isinstance(child.dtype.polars_type, pl.Boolean):
            col = column.obj
            if (unsigned_type := _UNSIGNED_TYPE.get(col.type().id())) is not None:
                # Signed addition can overflow, but unsigned addition wraps.
                col = plc.unary.bit_cast(col, unsigned_type)
            op = plc.expressions.Operation
            ast = plc.expressions.ASTOperator
            u = plc.expressions.ColumnReference(0)
            # The AST interpreter promotes narrow integers to INT32 but the JIT
            # does not. Both masks have matching operand types either way.
            if self.name == self.Name.TrailingOnes:
                # ~(~u | (u + 1)) == u & ~(u + 1)
                one = plc.expressions.Literal(
                    plc.Scalar.from_py(1, col.type(), stream=df.stream)
                )
                mask = op(
                    ast.BIT_INVERT,
                    op(
                        ast.BITWISE_OR,
                        op(ast.BIT_INVERT, u),
                        op(ast.ADD, u, one),
                    ),
                )
            else:
                # all_ones has every bit of the input width set, so
                # (u ^ all_ones) & (u + all_ones) == ~u & (u - 1)
                bit_width = 8 * plc.types.size_of(col.type())
                all_ones = plc.expressions.Literal(
                    plc.Scalar.from_py(
                        (1 << bit_width) - 1, col.type(), stream=df.stream
                    )
                )
                mask = op(
                    ast.BITWISE_AND,
                    op(ast.BITWISE_XOR, u, all_ones),
                    op(ast.ADD, u, all_ones),
                )
            result = plc.transform.compute_column(
                plc.Table([col]), mask, stream=df.stream
            )
            result = plc.unary.unary_operation(
                result, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
            )
        elif self.name in {self.Name.CountZeros, self.Name.TrailingZeros}:
            result = plc.unary.unary_operation(
                column.obj, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
            )
            input_type = child.dtype.polars_type
            bit_width = (
                1
                if isinstance(input_type, pl.Boolean)
                else 8 * plc.types.size_of(child.dtype.plc_type)
            )
            result = plc.binaryop.binary_operation(
                plc.Scalar.from_py(
                    bit_width, plc.DataType(plc.TypeId.INT32), stream=df.stream
                ),
                result,
                plc.binaryop.BinaryOperator.SUB,
                plc.DataType(plc.TypeId.INT32),
                stream=df.stream,
            )
        else:
            result = plc.unary.unary_operation(
                column.obj, plc.unary.UnaryOperator.BIT_COUNT, stream=df.stream
            )
        return Column(result, dtype=DataType(pl.Int32())).astype(self.dtype, df.stream)
