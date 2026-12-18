# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Repartitioning Logic."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from cudf_polars.dsl.ir import IR

if TYPE_CHECKING:
    from cudf_polars.typing import Schema


class Repartition(IR):
    """
    Gather a DataFrame into a single chunk on every rank.

    Input row order is preserved. Non-duplicated input is allgathered;
    duplicated input is concatenated locally. Lowering records an output
    count of one in PartitionInfo.
    """

    drains_input_first: ClassVar[bool] = True

    __slots__ = ()
    _non_child = ("schema",)
    _n_non_child_args = 0

    def __init__(self, schema: Schema, df: IR):
        self.schema = schema
        self._non_child_args = ()
        self.children = (df,)
