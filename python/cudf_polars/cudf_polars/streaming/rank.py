# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-frame rank in the streaming runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from cudf_polars.dsl.ir import IR

if TYPE_CHECKING:
    from cudf_polars.dsl.expressions.unary import UnaryFunction
    from cudf_polars.dsl.ir import Sort
    from cudf_polars.typing import Schema


class RankInput(IR):
    """Append the originating chunk, row, and rank before sorting the keys."""

    __slots__ = ()
    _non_child = ("schema",)
    _n_non_child_args = 0

    def __init__(self, schema: Schema, df: IR) -> None:
        self.schema = schema
        self._non_child_args = ()
        self.children = (df,)


class Rank(IR):
    """Compute minimum ranks on sorted key ranges and restore input order."""

    __slots__ = ("expression",)
    _non_child = ("schema", "expression")
    _n_non_child_args = 1
    _preserves_output_order: ClassVar[bool] = True

    def __init__(
        self, schema: Schema, expression: UnaryFunction, keys: IR, sorted_keys: Sort
    ) -> None:
        self.schema = schema
        self.expression = expression
        self._non_child_args = (expression,)
        self.children = (keys, sorted_keys)
