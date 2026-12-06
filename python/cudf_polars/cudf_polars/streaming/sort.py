# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sorting Logic."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cudf_polars.dsl.expr import Col, LiteralColumn, NamedExpr
from cudf_polars.dsl.ir import HStack, Projection, Slice, Sort
from cudf_polars.dsl.traversal import traversal
from cudf_polars.dsl.utils.naming import unique_names
from cudf_polars.streaming.dispatch import lower_ir_node
from cudf_polars.streaming.utils import (
    _lower_ir_fallback,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.dsl.ir import IR
    from cudf_polars.streaming.base import PartitionInfo
    from cudf_polars.streaming.dispatch import LowerIRTransformer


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
    if not all(isinstance(key.value, Col) for key in ir.by):
        (child,) = ir.children
        # A non-scalar literal series is tied to row positions in the full input.
        if not child.schema or any(
            not expr.is_pointwise
            or (isinstance(expr, LiteralColumn) and len(expr.value) != 1)
            for expr in traversal([key.value for key in ir.by])
        ):
            return _lower_ir_fallback(
                ir, rec, msg="Sort keys require the full input for evaluation."
            )

        # Materialize computed keys per partition so the sort can use column names.
        names = unique_names(child.schema)
        columns = []
        by = []
        for key in ir.by:
            if isinstance(key.value, Col):
                by.append(key)
            else:
                name = next(names)
                columns.append(NamedExpr(name, key.value))
                by.append(NamedExpr(name, Col(key.value.dtype, name)))
        schema = child.schema | {col.name: col.value.dtype for col in columns}
        with_keys = HStack(schema, columns, should_broadcast=True, df=child)
        sort = Sort(schema, by, ir.order, ir.null_order, ir.stable, ir.zlice, with_keys)
        return rec(Projection(ir.schema, sort))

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
    partition_info[sort_node] = partition_info[child]
    return sort_node, partition_info
