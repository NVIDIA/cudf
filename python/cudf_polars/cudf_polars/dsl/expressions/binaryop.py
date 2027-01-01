# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# TODO: remove need for this
# ruff: noqa: D101
"""BinaryOp DSL nodes."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import TYPE_CHECKING, ClassVar

import polars as pl
from polars import _plr as polars
from polars.exceptions import ComputeError

import pylibcudf as plc

from cudf_polars.containers import Column
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr
from cudf_polars.dsl.expressions.literal import Literal
from cudf_polars.dsl.expressions.unary import Cast

pl_expr = polars._expr_nodes

if TYPE_CHECKING:
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.containers import DataFrame, DataType

__all__ = ["BinOp", "SQLIntDiv"]

_DECIMAL128_MAX_PRECISION = 38


def _decimal_precision(node: Expr) -> int:
    """
    The number of digits needed for the values of a Decimal expression.

    A literal only needs as many digits as its value, which can be far fewer
    than its type declares: polars gives the literal ``24`` the type
    ``Decimal(38, 0)``.
    """
    dtype = node.dtype.polars_type
    assert isinstance(dtype, pl.Decimal)
    if isinstance(node, Literal) and isinstance(node.value, Decimal):
        # Polars writes a Decimal literal with exactly the scale of its dtype, so
        # the scaled value is a whole number. The default context rounds to 28
        # digits, which would change the count near the 38 digit limit.
        with localcontext(prec=2 * _DECIMAL128_MAX_PRECISION):
            return max(len(str(abs(int(node.value.scaleb(dtype.scale))))), 1)
    return dtype.precision or _DECIMAL128_MAX_PRECISION


def _decimal_rescale_may_overflow(left: Expr, right: Expr) -> bool:
    """Whether rescaling two Decimals to their finer scale can exceed 38 digits."""
    if not (
        plc.traits.is_fixed_point(left.dtype.plc_type)
        and plc.traits.is_fixed_point(right.dtype.plc_type)
    ):
        return False
    lt, rt = left.dtype.polars_type, right.dtype.polars_type
    assert isinstance(lt, pl.Decimal)
    assert isinstance(rt, pl.Decimal)
    lp = _decimal_precision(left)
    rp = _decimal_precision(right)
    scale = max(lt.scale, rt.scale)
    return max(lp - lt.scale, rp - rt.scale) + scale > _DECIMAL128_MAX_PRECISION


class BinOp(Expr):
    __slots__ = ("op",)
    _non_child = ("dtype", "op")

    def __init__(
        self,
        dtype: DataType,
        op: plc.binaryop.BinaryOperator,
        left: Expr,
        right: Expr,
    ) -> None:
        self.dtype = dtype
        if plc.traits.is_boolean(self.dtype.plc_type):
            # For boolean output types, bitand and bitor implement
            # boolean logic, so translate. bitxor also does, but the
            # default behaviour is correct.
            op = BinOp._BOOL_KLEENE_MAPPING.get(op, op)
        self.op = op
        self.children = (left, right)
        self.is_pointwise = True
        if op in BinOp._COMPARISONS and _decimal_rescale_may_overflow(left, right):
            # Polars 2.1 compares decimals of different scales exactly, but
            # libcudf rescales to the finer scale in 128 bits and wraps.
            raise NotImplementedError(
                "Comparing Decimals whose common scale does not fit in 38 digits"
            )
        if not plc.binaryop.is_supported_operation(
            self.dtype.plc_type, left.dtype.plc_type, right.dtype.plc_type, op
        ):
            raise NotImplementedError(
                f"Operation {op.name} not supported "
                f"for types {left.dtype.id().name} and {right.dtype.id().name} "
                f"with output type {self.dtype.id().name}"
            )

    _STRICT_ORDERING: ClassVar[
        dict[plc.binaryop.BinaryOperator, plc.binaryop.BinaryOperator]
    ] = {
        plc.binaryop.BinaryOperator.LESS: plc.binaryop.BinaryOperator.LESS,
        plc.binaryop.BinaryOperator.LESS_EQUAL: plc.binaryop.BinaryOperator.LESS,
        plc.binaryop.BinaryOperator.GREATER: plc.binaryop.BinaryOperator.GREATER,
        plc.binaryop.BinaryOperator.GREATER_EQUAL: plc.binaryop.BinaryOperator.GREATER,
    }

    @classmethod
    def from_polars(
        cls,
        dtype: DataType,
        op: plc.binaryop.BinaryOperator,
        left: Expr,
        right: Expr,
    ) -> BinOp:
        """Translate a binary operation, aligning risky decimal ordering operands."""
        strict_op = cls._STRICT_ORDERING.get(op)
        if strict_op is None or not _decimal_rescale_may_overflow(left, right):
            return cls(dtype, op, left, right)

        # libcudf stores scales as negative exponents. Downscaling truncates
        # toward zero, so the discarded digits only matter when the coarser
        # values tie. Rescaling the truncated value back still fits.
        reverse = left.dtype.plc_type.scale() < right.dtype.plc_type.scale()
        coarse, fine = (right, left) if reverse else (left, right)
        truncated = Cast(coarse.dtype, True, fine)  # noqa: FBT003
        restored = Cast(fine.dtype, True, truncated)  # noqa: FBT003

        def compare(op: plc.binaryop.BinaryOperator, a: Expr, b: Expr) -> BinOp:
            return cls(dtype, op, b, a) if reverse else cls(dtype, op, a, b)

        ops = plc.binaryop.BinaryOperator
        return cls(
            dtype,
            ops.NULL_LOGICAL_OR,
            compare(strict_op, coarse, truncated),
            cls(
                dtype,
                ops.NULL_LOGICAL_AND,
                compare(ops.EQUAL, coarse, truncated),
                compare(op, restored, fine),
            ),
        )

    _COMPARISONS: ClassVar[frozenset[plc.binaryop.BinaryOperator]] = frozenset(
        {
            plc.binaryop.BinaryOperator.EQUAL,
            plc.binaryop.BinaryOperator.NULL_EQUALS,
            plc.binaryop.BinaryOperator.NOT_EQUAL,
            plc.binaryop.BinaryOperator.NULL_NOT_EQUALS,
            plc.binaryop.BinaryOperator.LESS,
            plc.binaryop.BinaryOperator.LESS_EQUAL,
            plc.binaryop.BinaryOperator.GREATER,
            plc.binaryop.BinaryOperator.GREATER_EQUAL,
        }
    )

    _NAN_AWARE_COMPARISONS: ClassVar[frozenset[plc.binaryop.BinaryOperator]] = (
        frozenset(
            {
                plc.binaryop.BinaryOperator.EQUAL,
                plc.binaryop.BinaryOperator.NULL_EQUALS,
                plc.binaryop.BinaryOperator.NOT_EQUAL,
                plc.binaryop.BinaryOperator.NULL_NOT_EQUALS,
                plc.binaryop.BinaryOperator.LESS,
                plc.binaryop.BinaryOperator.LESS_EQUAL,
                plc.binaryop.BinaryOperator.GREATER,
                plc.binaryop.BinaryOperator.GREATER_EQUAL,
            }
        )
    )

    _BOOL_KLEENE_MAPPING: ClassVar[
        dict[plc.binaryop.BinaryOperator, plc.binaryop.BinaryOperator]
    ] = {
        plc.binaryop.BinaryOperator.BITWISE_AND: plc.binaryop.BinaryOperator.NULL_LOGICAL_AND,
        plc.binaryop.BinaryOperator.BITWISE_OR: plc.binaryop.BinaryOperator.NULL_LOGICAL_OR,
        plc.binaryop.BinaryOperator.LOGICAL_AND: plc.binaryop.BinaryOperator.NULL_LOGICAL_AND,
        plc.binaryop.BinaryOperator.LOGICAL_OR: plc.binaryop.BinaryOperator.NULL_LOGICAL_OR,
    }

    _MAPPING: ClassVar[
        dict[polars._expr_nodes.Operator, plc.binaryop.BinaryOperator]
    ] = {
        pl_expr.Operator.Eq: plc.binaryop.BinaryOperator.EQUAL,
        pl_expr.Operator.EqValidity: plc.binaryop.BinaryOperator.NULL_EQUALS,
        pl_expr.Operator.NotEq: plc.binaryop.BinaryOperator.NOT_EQUAL,
        pl_expr.Operator.NotEqValidity: plc.binaryop.BinaryOperator.NULL_NOT_EQUALS,
        pl_expr.Operator.Lt: plc.binaryop.BinaryOperator.LESS,
        pl_expr.Operator.LtEq: plc.binaryop.BinaryOperator.LESS_EQUAL,
        pl_expr.Operator.Gt: plc.binaryop.BinaryOperator.GREATER,
        pl_expr.Operator.GtEq: plc.binaryop.BinaryOperator.GREATER_EQUAL,
        pl_expr.Operator.Plus: plc.binaryop.BinaryOperator.ADD,
        pl_expr.Operator.Minus: plc.binaryop.BinaryOperator.SUB,
        pl_expr.Operator.Multiply: plc.binaryop.BinaryOperator.MUL,
        pl_expr.Operator.Divide: plc.binaryop.BinaryOperator.DIV,
        pl_expr.Operator.TrueDivide: plc.binaryop.BinaryOperator.TRUE_DIV,
        pl_expr.Operator.FloorDivide: plc.binaryop.BinaryOperator.FLOOR_DIV,
        pl_expr.Operator.Modulus: plc.binaryop.BinaryOperator.PYMOD,
        pl_expr.Operator.And: plc.binaryop.BinaryOperator.BITWISE_AND,
        pl_expr.Operator.Or: plc.binaryop.BinaryOperator.BITWISE_OR,
        pl_expr.Operator.Xor: plc.binaryop.BinaryOperator.BITWISE_XOR,
        pl_expr.Operator.LogicalAnd: plc.binaryop.BinaryOperator.LOGICAL_AND,
        pl_expr.Operator.LogicalOr: plc.binaryop.BinaryOperator.LOGICAL_OR,
    }

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        left, right = (child.evaluate(df, context=context) for child in self.children)
        lop: plc.Column | plc.Scalar = left.obj
        rop: plc.Column | plc.Scalar = right.obj
        if left.size != right.size:
            if left.is_scalar:
                lop = left.obj_scalar(stream=df.stream)
            elif right.is_scalar:
                rop = right.obj_scalar(stream=df.stream)
        if plc.traits.is_integral_not_bool(self.dtype.plc_type) and self.op in {
            plc.binaryop.BinaryOperator.DIV,
            plc.binaryop.BinaryOperator.MOD,
            plc.binaryop.BinaryOperator.FLOOR_DIV,
            plc.binaryop.BinaryOperator.PYMOD,
        }:
            if (
                right.obj.size() == 1
                and right.obj.to_scalar(stream=df.stream).to_py(stream=df.stream) == 0
            ):
                return Column(
                    plc.Column.all_null_like(
                        left.obj, left.obj.size(), stream=df.stream
                    ),
                    dtype=self.dtype,
                )

            if right.obj.size() > 1:
                rop = plc.replace.find_and_replace_all(
                    right.obj,
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(
                            0, dtype=self.dtype.plc_type, stream=df.stream
                        ),
                        1,
                        stream=df.stream,
                    ),
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(
                            None, dtype=self.dtype.plc_type, stream=df.stream
                        ),
                        1,
                        stream=df.stream,
                    ),
                    stream=df.stream,
                )
            if (
                self.op == plc.binaryop.BinaryOperator.DIV
                and self.dtype.polars_type == pl.Int64
            ):
                self._check_division_overflow(left, right, df.stream)

        result = plc.binaryop.binary_operation(
            lop, rop, self.op, self.dtype.plc_type, stream=df.stream
        )
        if self.op in BinOp._NAN_AWARE_COMPARISONS and (
            plc.traits.is_floating_point(left.dtype.plc_type)
            and plc.traits.is_floating_point(right.dtype.plc_type)
        ):
            result = self._with_polars_nan_semantics(left, right, result, df.stream)
        if self.op == plc.binaryop.BinaryOperator.DIV and plc.traits.is_fixed_point(
            self.dtype.plc_type
        ):
            self._raise_on_decimal_division_by_zero(right, result, df.stream)
        return Column(result, dtype=self.dtype)

    def _with_polars_nan_semantics(
        self,
        left: Column,
        right: Column,
        result: plc.Column,
        stream: Stream,
    ) -> plc.Column:
        """
        Make a floating point comparison treat NaN the way Polars does.

        Polars orders NaN above every other value and considers it equal to
        itself, but libcudf follows IEEE 754, where every comparison with NaN
        except ``!=`` is false.
        """
        # TODO: Use NaN-aware comparison operators once libcudf has them, and
        # remove this workaround. https://github.com/NVIDIA/cudf/issues/18930
        binop = plc.binaryop.BinaryOperator
        bool_type = plc.DataType(plc.TypeId.BOOL8)

        def is_nan(operand: Column, other: Column) -> plc.Column | plc.Scalar:
            flags = plc.unary.is_nan(operand.obj, stream=stream)
            # A scalar is broadcast against a longer column, as in do_evaluate.
            if operand.is_scalar and operand.size != other.size:
                return flags.to_scalar(stream=stream)
            return flags

        def combine(
            op: plc.binaryop.BinaryOperator,
            lhs: plc.Column | plc.Scalar,
            rhs: plc.Column | plc.Scalar,
        ) -> plc.Column:
            return plc.binaryop.binary_operation(lhs, rhs, op, bool_type, stream=stream)

        left_nan, right_nan = is_nan(left, right), is_nan(right, left)
        # NaN flags are never null, so nulls in the result still come from the
        # operands.
        if self.op == binop.GREATER:
            return combine(
                binop.LOGICAL_OR, result, combine(binop.GREATER, left_nan, right_nan)
            )
        if self.op == binop.GREATER_EQUAL:
            return combine(binop.LOGICAL_OR, result, left_nan)
        if self.op == binop.LESS:
            return combine(
                binop.LOGICAL_OR, result, combine(binop.GREATER, right_nan, left_nan)
            )
        if self.op == binop.LESS_EQUAL:
            return combine(binop.LOGICAL_OR, result, right_nan)
        both_nan = combine(binop.LOGICAL_AND, left_nan, right_nan)
        if self.op in {binop.EQUAL, binop.NULL_EQUALS}:
            return combine(binop.LOGICAL_OR, result, both_nan)
        assert self.op in {binop.NOT_EQUAL, binop.NULL_NOT_EQUALS}
        return combine(binop.GREATER, result, both_nan)

    @staticmethod
    def _check_division_overflow(left: Column, right: Column, stream: Stream) -> None:
        # Polars raises for INT64_MIN / -1. Check matching rows before division.
        boolean = plc.DataType(plc.TypeId.BOOL8)
        op = plc.binaryop.BinaryOperator

        def equals(column: Column, value: int) -> plc.Column:
            return plc.binaryop.binary_operation(
                column.obj,
                plc.Scalar.from_py(value, column.obj.type(), stream=stream),
                op.EQUAL,
                boolean,
                stream=stream,
            )

        minimum = equals(left, -(2**63))
        negative_one = equals(right, -1)
        overflow = plc.binaryop.binary_operation(
            minimum.to_scalar(stream=stream)
            if left.is_scalar and not right.is_scalar
            else minimum,
            negative_one.to_scalar(stream=stream)
            if right.is_scalar and not left.is_scalar
            else negative_one,
            op.LOGICAL_AND,
            boolean,
            stream=stream,
        )
        if plc.reduce.reduce(
            overflow, plc.aggregation.any(), boolean, stream=stream
        ).to_py(stream=stream):
            raise ComputeError("overflow in integer division")

    @staticmethod
    def _raise_on_decimal_division_by_zero(
        right: Column, result: plc.Column, stream: Stream
    ) -> None:
        bool_type = plc.DataType(plc.TypeId.BOOL8)

        def any_true(mask: plc.Column) -> bool:
            return bool(
                plc.reduce.reduce(
                    mask, plc.aggregation.any(), bool_type, stream=stream
                ).to_py(stream=stream)
            )

        is_zero = plc.binaryop.binary_operation(
            right.obj,
            plc.Scalar.from_py(Decimal(0), right.obj.type(), stream=stream),
            plc.binaryop.BinaryOperator.EQUAL,
            bool_type,
            stream=stream,
        )
        if right.size == 1:
            # A scalar divisor: one value decides, so the result is only
            # looked at when that value is zero.
            if not any_true(is_zero):
                return
            divides_by_zero = plc.unary.is_valid(result, stream=stream)
        else:
            divides_by_zero = plc.binaryop.binary_operation(
                is_zero,
                plc.unary.is_valid(result, stream=stream),
                plc.binaryop.BinaryOperator.LOGICAL_AND,
                bool_type,
                stream=stream,
            )
        if any_true(divides_by_zero):
            raise ComputeError("division by zero Decimal")


class SQLIntDiv(BinOp):
    """Validate the quotient before Polars' strict SQL cast to Int64."""

    __slots__ = ()

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Check that each non-null quotient fits in Int64."""
        column = super().do_evaluate(df, context=context)
        dtype = self.dtype.polars_type
        if dtype != pl.UInt64 and not dtype.is_float():
            return column

        stream = df.stream
        boolean = plc.DataType(plc.TypeId.BOOL8)
        op = plc.binaryop.BinaryOperator

        def compare(
            bound: int | float, operator: plc.binaryop.BinaryOperator
        ) -> plc.Column:
            return plc.binaryop.binary_operation(
                column.obj,
                plc.Scalar.from_py(bound, column.obj.type(), stream=stream),
                operator,
                boolean,
                stream=stream,
            )

        # Use an exclusive upper bound since floats round INT64_MAX up.
        if dtype.is_float():
            valid = plc.binaryop.binary_operation(
                compare(float(-(2**63)), op.GREATER_EQUAL),
                compare(float(2**63), op.LESS),
                op.LOGICAL_AND,
                boolean,
                stream=stream,
            )
        else:
            valid = compare(2**63, op.LESS)
        if (
            plc.reduce.reduce(
                valid, plc.aggregation.all(), boolean, stream=stream
            ).to_py(stream=stream)
            is False
        ):
            raise pl.exceptions.InvalidOperationError(
                "SQL division result cannot be cast to Int64"
            )
        return column
