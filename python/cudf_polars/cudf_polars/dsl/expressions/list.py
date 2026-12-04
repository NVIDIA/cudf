# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar, cast

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr
from cudf_polars.dsl.utils.reshape import broadcast

if TYPE_CHECKING:
    from typing import Self

    from polars import _plr as polars

    from cudf_polars.containers import DataFrame

__all__ = ["ListFunction"]


class ListFunction(Expr):
    """Expression node for functions in the polars ``list`` namespace."""

    class Name(IntEnum):
        """Internal and picklable representation of polars' `ListFunction`."""

        ArgMax = auto()
        ArgMin = auto()
        Concat = auto()
        Contains = auto()
        CountMatches = auto()
        Diff = auto()
        DropNulls = auto()
        Gather = auto()
        GatherEvery = auto()
        Get = auto()
        Join = auto()
        Length = auto()
        Max = auto()
        Mean = auto()
        Median = auto()
        Min = auto()
        Sample = auto()
        SetOperation = auto()
        Shift = auto()
        Slice = auto()
        Sort = auto()
        Std = auto()
        Sum = auto()
        ToArray = auto()
        ToStruct = auto()
        Var = auto()

        @classmethod
        def from_polars(cls, obj: polars._expr_nodes.ListFunction) -> Self:
            """Convert from polars' `ListFunction`."""
            return getattr(cls, str(obj).removeprefix("ListFunction."))

    __slots__ = ("name", "options")
    _non_child = ("dtype", "name", "options")

    _valid_ops: ClassVar[frozenset[Name]] = frozenset(
        {
            Name.Contains,
            Name.Length,
        }
    )

    def __init__(
        self,
        dtype: DataType,
        name: ListFunction.Name,
        options: tuple[Any, ...],
        *children: Expr,
    ) -> None:
        self.dtype = dtype
        self.options = options
        self.name = name
        self.children = children
        self.is_pointwise = True
        if self.name not in self._valid_ops:
            raise NotImplementedError(f"ListFunction.{self.name.name} is not supported")
        if self.name is ListFunction.Name.Contains:
            lists, key = children
            if not isinstance(lists.dtype.polars_type, pl.List):
                raise NotImplementedError("list.contains requires a list input")
            inner = DataType(lists.dtype.polars_type.inner)
            if key.dtype.polars_type != inner.polars_type:
                raise NotImplementedError(
                    "list.contains requires the search key to match the list element dtype"
                )

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        if self.name is ListFunction.Name.Length:
            (column,) = (child.evaluate(df, context=context) for child in self.children)
            return Column(
                plc.lists.count_elements(column.obj, stream=df.stream),
                dtype=DataType(pl.Int32()),
            ).astype(self.dtype, stream=df.stream)
        if self.name is ListFunction.Name.Contains:
            lists, key = (
                child.evaluate(df, context=context) for child in self.children
            )
            (nulls_equal,) = self.options
            if lists.size == 1 and key.size > 1:
                # Search the shared child column directly instead of repeating a
                # scalar list once per key row.
                (values,) = plc.lists.explode_outer(
                    plc.Table([lists.obj]), 0, stream=df.stream
                ).columns()
                child_values = Column(
                    values,
                    dtype=DataType(cast("pl.List", lists.dtype.polars_type).inner),
                ).astype(key.dtype, stream=df.stream)
                result = plc.search.contains(
                    child_values.obj, key.obj, stream=df.stream
                )
                if nulls_equal and key.null_count:
                    contains_null_scalar = plc.lists.contains_nulls(
                        lists.obj, stream=df.stream
                    ).to_scalar(stream=df.stream)
                    contains_null_rows = plc.Column.from_scalar(
                        contains_null_scalar, key.size, stream=df.stream
                    )
                    is_null = plc.unary.is_null(key.obj, stream=df.stream)
                    result = plc.copying.copy_if_else(
                        contains_null_rows, result, is_null, stream=df.stream
                    )
                if lists.null_count:
                    is_null_list = plc.unary.is_null(lists.obj, stream=df.stream)
                    is_null_list_rows = plc.Column.from_scalar(
                        is_null_list.to_scalar(stream=df.stream),
                        key.size,
                        stream=df.stream,
                    )
                    null_result = plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        key.size,
                        stream=df.stream,
                    )
                    result = plc.copying.copy_if_else(
                        is_null_list_rows, result, null_result, stream=df.stream
                    )
                return Column(result, dtype=self.dtype)
            (lists, key) = broadcast(lists, key, stream=df.stream)
            result = plc.lists.contains(lists.obj, key.obj, stream=df.stream)
            if nulls_equal and key.null_count:
                has_null = plc.lists.contains_nulls(lists.obj, stream=df.stream)
                is_null = plc.unary.is_null(key.obj, stream=df.stream)
                result = plc.copying.copy_if_else(
                    has_null, result, is_null, stream=df.stream
                )
            return Column(result, dtype=self.dtype)
        raise NotImplementedError(
            f"ListFunction.{self.name.name} is not supported"
        )  # pragma: no cover
