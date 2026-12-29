# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Array DSL nodes."""

from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column, DataType
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr

if TYPE_CHECKING:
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
            Name.ToList,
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
        raise NotImplementedError(
            f"ArrayFunction.{self.name.name} is not supported"
        )  # pragma: no cover
