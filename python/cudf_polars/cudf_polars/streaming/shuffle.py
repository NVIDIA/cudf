# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shuffle Logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cudf_polars.dsl.ir import IR
from cudf_polars.dsl.tracing import log_do_evaluate

if TYPE_CHECKING:
    from cudf_polars.containers import DataFrame
    from cudf_polars.dsl.expr import NamedExpr
    from cudf_polars.dsl.ir import IRExecutionContext
    from cudf_polars.typing import Schema


class Shuffle(IR):
    """
    Shuffle multi-partition data.

    Notes
    -----
    Only hash-based partitioning is supported (for now).
    """

    __slots__ = ("keys",)
    _non_child = (
        "schema",
        "keys",
    )
    _n_non_child_args = 2
    keys: tuple[NamedExpr, ...]
    """Keys to shuffle on."""

    def __init__(
        self,
        schema: Schema,
        keys: tuple[NamedExpr, ...],
        df: IR,
    ):
        self.schema = schema
        self.keys = keys
        self._non_child_args = (schema, keys)
        self.children = (df,)

    @classmethod
    @log_do_evaluate
    def do_evaluate(
        cls,
        schema: Schema,
        keys: tuple[NamedExpr, ...],
        df: DataFrame,
        *,
        context: IRExecutionContext,
    ) -> DataFrame:  # pragma: no cover
        """Evaluate and return a dataframe."""
        # Single-partition Shuffle evaluation is a no-op
        return df
