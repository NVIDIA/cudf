# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# TODO: remove need for this
# ruff: noqa: D101
"""Literal DSL nodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NoReturn

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import Column
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr

if TYPE_CHECKING:
    import typing
    from collections.abc import Hashable

    from cudf_polars.containers import DataFrame, DataType

__all__ = ["Literal", "LiteralColumn"]


def _freeze_for_hash(value: Any) -> Hashable:
    """
    Convert ``value`` into a process-independent hashable form.

    Nested ``list`` / ``dict`` values (e.g. list/struct literals) are frozen
    into tuples so they can appear in :meth:`Node.get_hashable` results.
    """
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_for_hash(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_for_hash(v) for v in value)
    return value


class Literal(Expr):
    __slots__ = ("value",)
    _non_child = ("dtype", "value")
    value: Any  # Python scalar

    def __init__(self, dtype: DataType, value: Any) -> None:
        self.dtype = dtype
        self.value = value
        self.children = ()
        self.is_pointwise = True

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        return Column(
            plc.Column.from_scalar(
                plc.Scalar.from_py(self.value, self.dtype.plc_type, stream=df.stream),
                1,
                stream=df.stream,
            ),
            dtype=self.dtype,
        )

    @property
    def agg_request(self) -> NoReturn:  # noqa: D102
        raise NotImplementedError(
            "Not expecting to require agg request of literal"
        )  # pragma: no cover

    def get_hashable(self) -> Hashable:  # noqa: D102
        return (type(self), self.dtype.plc_type, _freeze_for_hash(self.value))

    def astype(self, dtype: DataType) -> Literal:
        """Cast self to dtype."""
        if dtype.id() == plc.TypeId.STRUCT:
            raise NotImplementedError("Struct literals are not supported")
        if self.value is None:
            return Literal(dtype, self.value)
        else:
            # Use polars to cast instead of pylibcudf
            # since there are just Python scalars
            casted = pl.Series(values=[self.value], dtype=self.dtype.polars_type).cast(
                dtype.polars_type
            )[0]
            return Literal(dtype, casted)


class LiteralColumn(Expr):
    __slots__ = ("row_scope", "value")
    _non_child = ("dtype", "value", "row_scope")
    value: pl.Series

    def __init__(
        self,
        dtype: DataType,
        value: pl.Series,
        row_scope: typing.Literal[
            "independent", "full_frame", "rank_local"
        ] = "independent",
    ) -> None:
        self.dtype = dtype
        self.value = value
        self.row_scope = row_scope
        self.children = ()
        # - "independent": a lookup list or a single value. It works in any chunk.
        # - "full_frame": one value for each row of the whole frame, so the chunks
        #   must be joined before it can be used.
        # - "rank_local": one value for each row on this SPMD rank. This assumes
        #   that the rank has only one chunk.
        self.is_pointwise = row_scope != "full_frame"

    def get_hashable(self) -> Hashable:
        """Compute a hash of the column."""
        # This is stricter than necessary, but we only need this hash
        # for identity in groupby replacements so it's OK. And this
        # way we avoid doing potentially expensive compute.
        return (type(self), self.dtype.plc_type, id(self.value), self.row_scope)

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        value = self.value
        if isinstance(value.dtype, pl.Null):
            # Null columns are stored as all-null INT8 (see DataType).
            value = value.cast(pl.Int8())
        return Column(plc.Column.from_arrow(value, stream=df.stream), dtype=self.dtype)

    @property
    def agg_request(self) -> NoReturn:  # noqa: D102
        raise NotImplementedError(
            "Not expecting to require agg request of literal"
        )  # pragma: no cover
