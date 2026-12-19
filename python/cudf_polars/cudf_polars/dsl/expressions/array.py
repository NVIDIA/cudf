# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Array DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar, cast

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import Col, ExecutionContext, Expr
from cudf_polars.dsl.expressions.literal import Literal, LiteralColumn
from cudf_polars.dsl.traversal import traversal
from cudf_polars.dsl.utils.reshape import broadcast
from cudf_polars.utils.dtypes import make_all_null_column

if TYPE_CHECKING:
    from typing import Self

    from polars import _plr as polars

    from rmm.pylibrmm.stream import Stream

    from cudf_polars.containers import DataFrame

__all__ = ["ArrayFunction"]

_INT64_MAX = (1 << 63) - 1


def _extract_scalar_index(
    arrays: Column,
    val: int | None,
    idx_dtype: DataType,
    width: int,
    *,
    dtype: DataType,
    null_on_oob: bool,
    stream: Stream,
) -> Column:
    """
    Extract element ``val`` from every row of ``arrays``.

    ``arrays.obj`` must be valid on ``stream``. Returns a column valid on
    ``stream`` without host synchronization.
    """
    if (
        arrays.size == 0
        or val is None
        or (idx_dtype.id() == plc.TypeId.UINT64 and val > _INT64_MAX)
    ):
        return Column(
            make_all_null_column(dtype, arrays.size, stream),
            dtype=dtype,
        )
    if -width <= val < width:
        return Column(
            plc.lists.extract_list_element(arrays.obj, val, stream=stream),
            dtype=dtype,
        )
    if not null_on_oob:
        raise pl.exceptions.ComputeError(
            f"get index {val} is out of bounds for array of width {width}"
        )
    return Column(
        make_all_null_column(dtype, arrays.size, stream),
        dtype=dtype,
    )


def _check_column_index_bounds(indices: plc.Column, width: int, stream: Stream) -> None:
    """
    Validate that all indices are non-null and lie within ``[-width, width)``.

    ``indices`` must be valid on ``stream``. Synchronizes to the host to read
    the reduction result and raises ``pl.exceptions.ComputeError`` if any index
    is null or out of bounds.
    """
    if indices.null_count() > 0:
        raise pl.exceptions.ComputeError("get index is out of bounds")
    lo, hi = plc.reduce.minmax(indices, stream=stream)
    if lo.to_py(stream=stream) < -width or hi.to_py(stream=stream) >= width:  # type: ignore[operator]
        raise pl.exceptions.ComputeError("get index is out of bounds")


def _to_int32_indices(
    indices: Column, width: int, *, null_on_oob: bool, stream: Stream
) -> plc.Column:
    """
    Convert integer indices to ``INT32`` without wrapping out-of-bounds values.

    ``indices.obj`` must be valid on ``stream``. Returns an ``INT32`` column
    valid on ``stream`` without host synchronization.
    """
    idx_type = indices.obj.type()
    if null_on_oob and idx_type.id() in {
        plc.TypeId.INT64,
        plc.TypeId.UINT32,
        plc.TypeId.UINT64,
    }:
        hi = plc.Scalar.from_py(width, idx_type, stream=stream)
        if idx_type.id() == plc.TypeId.INT64:
            clamped = plc.replace.clamp(
                indices.obj,
                plc.Scalar.from_py(-width, idx_type, stream=stream),
                hi,
                lo_replace=hi,
                hi_replace=hi,
                stream=stream,
            )
        else:
            clamped = plc.replace.clamp(
                indices.obj,
                plc.Scalar.from_py(None, idx_type, stream=stream),
                hi,
                stream=stream,
            )
        indices = Column(clamped, dtype=indices.dtype)
    return indices.astype(DataType(pl.Int32()), stream=stream).obj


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
            Name.Get,
            Name.Length,
        }
    )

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
        if self.name is ArrayFunction.Name.Get:
            _, index = children
            if isinstance(self.dtype.polars_type, pl.Null):
                raise NotImplementedError(
                    "ArrayFunction.Get is not supported for Null inner dtype"
                )
            if not (
                index.dtype.polars_type.is_integer()
                or isinstance(index.dtype.polars_type, pl.Null)
            ):
                raise NotImplementedError(
                    f"ArrayFunction.Get is not supported for {index.dtype.polars_type} index"
                )
            if any(
                isinstance(node, LiteralColumn) and len(node.value) != 1
                for node in traversal([index])
            ):
                self.is_pointwise = False

    def _evaluate_get(self, df: DataFrame, *, context: ExecutionContext) -> Column:
        """
        Evaluate ``ArrayFunction.Name.Get`` on ``df``.

        Evaluates children on ``df.stream`` and returns a column valid on
        ``df.stream``. Synchronizes to the host when reading a computed scalar
        index or validating bounds for a column index with ``null_on_oob=False``.
        """
        arrays_expr, index_expr = self.children
        arrays = arrays_expr.evaluate(df, context=context)
        width = cast("pl.Array", arrays.dtype.polars_type).size
        (null_on_oob,) = self.options
        if isinstance(index_expr, Literal) or (
            isinstance(index_expr, LiteralColumn) and len(index_expr.value) == 1
        ):
            val = (
                index_expr.value
                if isinstance(index_expr, Literal)
                else index_expr.value[0]
            )
            return _extract_scalar_index(
                arrays,
                val,
                index_expr.dtype,
                width,
                dtype=self.dtype,
                null_on_oob=null_on_oob,
                stream=df.stream,
            )
        indices = index_expr.evaluate(df, context=context)
        if arrays.size != indices.size and arrays.size != 1 and indices.size != 1:
            raise pl.exceptions.ShapeError(
                f"Cannot broadcast arrays of length {arrays.size} "
                f"with indices of length {indices.size}"
            )
        if arrays.size == 0 or indices.size == 0:
            return Column(
                make_all_null_column(self.dtype, 0, df.stream), dtype=self.dtype
            )
        # Route computed 1-row scalar indices (e.g. aggregations, literal
        # expressions) through scalar semantics, while keeping pointwise column
        # indices on strict vector validation (including 1-row streaming partitions).
        if indices.is_scalar and (
            not index_expr.all_pointwise()
            or not any(isinstance(e, Col) for e in traversal([index_expr]))
        ):
            val = cast(
                "int | None",
                indices.obj_scalar(stream=df.stream).to_py(stream=df.stream),
            )
            return _extract_scalar_index(
                arrays,
                val,
                indices.dtype,
                width,
                dtype=self.dtype,
                null_on_oob=null_on_oob,
                stream=df.stream,
            )
        arrays, indices = broadcast(arrays, indices, stream=df.stream)
        if not null_on_oob:
            _check_column_index_bounds(indices.obj, width, df.stream)
        elif width == 0 or indices.null_count == indices.size:
            return Column(
                make_all_null_column(self.dtype, arrays.size, df.stream),
                dtype=self.dtype,
            )
        idx_i32 = _to_int32_indices(
            indices, width, null_on_oob=null_on_oob, stream=df.stream
        )
        return Column(
            plc.lists.extract_list_element(arrays.obj, idx_i32, stream=df.stream),
            dtype=self.dtype,
        )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        if self.name is ArrayFunction.Name.Length:
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            # An Array column is stored as a libcudf LIST column.
            return Column(
                plc.lists.count_elements(column.obj, stream=df.stream),
                dtype=DataType(pl.Int32()),
            ).astype(self.dtype, stream=df.stream)
        if self.name is ArrayFunction.Name.Get:
            return self._evaluate_get(df, context=context)
        raise NotImplementedError(
            f"ArrayFunction.{self.name.name} is not supported"
        )  # pragma: no cover
