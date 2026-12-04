# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit single-partition fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cudf_polars.dsl.cpu_evaluate import evaluate_ir
from cudf_polars.dsl.ir import IR

if TYPE_CHECKING:
    from cudf_polars.containers import DataFrame
    from cudf_polars.dsl.ir import IRExecutionContext
    from cudf_polars.typing import Schema


class Fallback(IR):
    """
    Single-partition fallback boundary.

    An absent operation denotes single-input assembly without evaluation.
    """

    __slots__ = ("operation", "warning_message")
    _non_child = ("schema", "operation", "warning_message")
    _n_non_child_args = 1

    def __init__(
        self,
        schema: Schema,
        operation: IR | None,
        warning_message: str | None,
        *children: IR,
    ):
        self.schema = schema
        self.operation = operation
        self.warning_message = warning_message
        self.children = children
        self._non_child_args = (operation,)

    @classmethod
    def do_evaluate(
        cls,
        operation: IR | None,
        *dfs: DataFrame,
        context: IRExecutionContext,
    ) -> DataFrame:
        """Evaluate the original operation with its normal CPU policy."""
        if operation is None:
            (df,) = dfs
            return df
        return evaluate_ir(operation, *dfs, context=context)
