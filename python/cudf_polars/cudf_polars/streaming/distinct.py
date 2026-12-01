# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-partition Distinct logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pylibcudf as plc

from cudf_polars.dsl.expressions.base import Col, NamedExpr
from cudf_polars.dsl.ir import Distinct
from cudf_polars.streaming.base import PartitionInfo
from cudf_polars.streaming.dispatch import lower_ir_node
from cudf_polars.streaming.shuffle import Shuffle
from cudf_polars.streaming.utils import (
    _lower_ir_fallback,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.dsl.ir import IR
    from cudf_polars.streaming.dispatch import LowerIRTransformer


def _distinct_keys(ir: Distinct) -> tuple[NamedExpr, ...]:
    subset: frozenset[str] = ir.subset or frozenset(ir.schema)
    return tuple(
        NamedExpr(name, Col(ir.schema[name], name))
        for name in ir.schema
        if name in subset
    )


def lower_distinct(
    ir: Distinct,
    child: IR,
    partition_info: MutableMapping[IR, PartitionInfo],
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    """
    Lower a Distinct IR with an already-lowered child.

    Note: Edge cases (KEEP_NONE + ordering, complex slice, pre-shuffle)
    must be handled by the caller before calling this function.
    """
    # Dynamic planning: Reconstruct the Distinct.
    # The runtime distinct_node will handle strategy selection,
    # respecting ir.stable, ir.keep, and ir.zlice attributes.
    dynamic_node = ir.reconstruct([child])
    partition_info[dynamic_node] = PartitionInfo(
        count=partition_info[child].count,
    )
    return dynamic_node, partition_info


@lower_ir_node.register(Distinct)
def _(
    ir: Distinct, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Extract child partitioning
    child, partition_info = rec(ir.children[0])
    child_count = partition_info[child].count
    distinct_keys = _distinct_keys(ir)

    # Check for ordering requirements (shuffle is not stable)
    require_tree = ir.stable or ir.keep in (
        plc.stream_compaction.DuplicateKeepOption.KEEP_FIRST,
        plc.stream_compaction.DuplicateKeepOption.KEEP_LAST,
    )

    # Handle edge cases upfront
    # KEEP_NONE + ordering = unsupported (need shuffle but shuffle is unstable)
    if ir.keep == plc.stream_compaction.DuplicateKeepOption.KEEP_NONE:
        if require_tree:
            return _lower_ir_fallback(
                ir,
                rec,
                msg="Unsupported unique options for multiple partitions.",
            )

        # KEEP_NONE needs pre-shuffle (must see all duplicates to drop them)
        child = Shuffle(
            child.schema,
            distinct_keys,
            child,
        )
        partition_info[child] = PartitionInfo(
            count=child_count,
        )

    # Complex slice = unsupported (offset >= 1 or no length)
    if ir.zlice is not None and (ir.zlice[0] >= 1 or ir.zlice[1] is None):
        return _lower_ir_fallback(
            ir,
            rec,
            msg="Complex slice not supported for multiple partitions.",
        )

    return lower_distinct(
        ir,
        child,
        partition_info,
    )
