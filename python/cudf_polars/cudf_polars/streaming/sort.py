# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sorting Logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cudf_polars.dsl.expr import Col
from cudf_polars.dsl.ir import Slice, Sort
from cudf_polars.dsl.traversal import traversal
from cudf_polars.streaming.base import PartitionInfo
from cudf_polars.streaming.dispatch import lower_ir_node
from cudf_polars.streaming.utils import (
    _lower_ir_fallback,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.containers import DataType
    from cudf_polars.dsl.ir import IR
    from cudf_polars.streaming.dispatch import LowerIRTransformer


def _contains_categorical(dtype: DataType) -> bool:
    """Whether ``dtype`` is, or nests, a Categorical or Enum type."""
    return dtype.is_categorical or any(
        _contains_categorical(child) for child in dtype.children
    )


def _check_external_sort_dtypes(ir: Sort, rec: LowerIRTransformer) -> None:
    """
    Reject ``sort_strategy="external"`` for schemas it cannot sort.

    The external sort writes its runs as parquet, and the libcudf parquet writer
    does not support dictionary (Categorical/Enum) columns. Failing here, during
    lowering, beats failing mid-sort after the input has been shuffled.
    """
    executor = rec.state["config_options"].executor
    if getattr(executor, "sort_strategy", None) != "external" or ir.zlice is not None:
        # Top-k sorts (``zlice``) never take the external path.
        return
    unsupported = [
        name for name, dtype in ir.schema.items() if _contains_categorical(dtype)
    ]
    if unsupported:
        raise NotImplementedError(
            'sort_strategy="external" does not support Categorical or Enum '
            f"columns (found in {unsupported}); use "
            'sort_strategy="in-memory" for this query.'
        )


def _has_simple_zlice(zlice: tuple[int, int | None] | None) -> bool:
    """Check if a zlice is a simple top-k/bottom-k operation."""
    if zlice is None:
        return False
    has_offset = zlice[0] > 0 or (
        zlice[0] < 0 and zlice[1] is not None and zlice[0] + zlice[1] < 0
    )
    return not has_offset


@lower_ir_node.register(Sort)
def _(
    ir: Sort, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Check sort keys
    if not all(
        isinstance(expr, Col) for expr in traversal([e.value for e in ir.by])
    ):  # pragma: no cover
        return _lower_ir_fallback(
            ir,
            rec,
            msg="sort currently only supports column names as `by` keys.",
        )

    _check_external_sort_dtypes(ir, rec)

    if ir.zlice is not None and not _has_simple_zlice(ir.zlice):
        # Pull "complex" slices out of the Sort node altogether.
        return rec(
            Slice(
                ir.schema,
                *ir.zlice,
                Sort(
                    ir.schema,
                    ir.by,
                    ir.order,
                    ir.null_order,
                    ir.stable,
                    None,
                    ir.children[0],
                ),
            )
        )

    # Extract child partitioning
    child, partition_info = rec(ir.children[0])

    sort_node = ir.reconstruct([child])
    partition_info[sort_node] = PartitionInfo(count=partition_info[child].count)
    return sort_node, partition_info
