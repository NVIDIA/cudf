# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-partition utilities."""

from __future__ import annotations

import operator
import warnings
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING

from cudf_polars.dsl.expr import (
    Col,
    FixedSizeRollingWindow,
    GroupedWindow,
    UnaryFunction,
)
from cudf_polars.dsl.ir import Union
from cudf_polars.dsl.traversal import traversal
from cudf_polars.streaming.base import PartitionInfo

if TYPE_CHECKING:
    from collections.abc import MutableMapping, Sequence

    from cudf_polars.containers import DataFrame
    from cudf_polars.dsl.expr import Expr
    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.dispatch import LowerIRTransformer
    from cudf_polars.utils.config import ConfigOptions, StreamingExecutor

PartitionRange = tuple[int, int]


def partition_range(rank: int, nranks: int, npartitions: int) -> PartitionRange:
    """Return the half-open contiguous partition range owned by *rank*."""
    return (
        (rank * npartitions + nranks - 1) // nranks,
        ((rank + 1) * npartitions + nranks - 1) // nranks,
    )


def partition_owner(partition: int, nranks: int, npartitions: int) -> int:
    """Return the rank owning *partition* under contiguous partition assignment."""
    return partition * nranks // npartitions


def _concat(*dfs: DataFrame, context: IRExecutionContext) -> DataFrame:
    # Concatenate a sequence of DataFrames vertically
    return dfs[0] if len(dfs) == 1 else Union.do_evaluate(None, *dfs, context=context)


def _fallback_inform(
    msg: str, config_options: ConfigOptions[StreamingExecutor]
) -> None:
    """Inform the user of single-partition fallback."""
    match fallback_mode := config_options.executor.fallback_mode:
        case "warn":
            warnings.warn(msg, stacklevel=2)
        case "raise":
            raise NotImplementedError(msg)
        case "silent":
            pass
        case _:  # pragma: no cover; Should never get here.
            raise ValueError(
                f"{fallback_mode} is not a supported 'fallback_mode' "
                "option. Please use 'warn', 'raise', or 'silent'."
            )


def _lower_ir_fallback(
    ir: IR,
    rec: LowerIRTransformer,
    *,
    msg: str | None = None,
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Catch-all lowering for operations that require compact inputs.
    from cudf_polars.streaming.repartition import Repartition
    from cudf_polars.streaming.select import _inline_hstack_false

    # Make sure we avoid mixed-length columns in intermediate TableChunks.
    ir = _inline_hstack_false(ir)

    if not ir.children:
        # nothing to lower or repartition.
        return ir, {ir: PartitionInfo(count=1)}

    # Lower children
    lowered_children, _partition_info = zip(*(rec(c) for c in ir.children), strict=True)
    partition_info = reduce(operator.or_, _partition_info)

    # Ensure all children are single-partitioned
    children = []
    inform = False
    for c in lowered_children:
        if not partition_info[c].compact:
            inform = True
        child = Repartition(c.schema, c)
        partition_info[child] = PartitionInfo(count=1, compact=True)
        children.append(child)

    if inform and msg:
        _fallback_inform(msg, rec.state["config_options"])

    # Reconstruct and return
    new_node = ir.reconstruct(children)
    partition_info[new_node] = PartitionInfo(count=1, compact=True)
    return new_node, partition_info


def _lower_ir_pwise(
    ir: IR, rec: LowerIRTransformer, *, preserve_partitioning: bool = False
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Lower a partition-wise (i.e. embarrassingly-parallel) IR node

    # Lower children
    children, _partition_info = zip(*(rec(c) for c in ir.children), strict=True)
    partition_info = reduce(operator.or_, _partition_info)
    counts = {partition_info[c].count for c in children}

    # Check that child partitioning is supported
    if len(counts) > 1:  # pragma: no cover
        return _lower_ir_fallback(
            ir,
            rec,
            msg=f"Class {type(ir)} does not support children with mismatched partition counts.",
        )

    # Preserve child partition_info if possible
    if preserve_partitioning and len(children) == 1:
        partition = partition_info[children[0]]
    else:
        partition = PartitionInfo(
            count=max(counts),
            compact=all(partition_info[c].compact for c in children),
        )

    # Return reconstructed node and partition-info dict
    new_node = ir.reconstruct(children)
    partition_info[new_node] = partition
    return new_node, partition_info


def _leaf_column_names(expr: Expr) -> tuple[str, ...]:
    """Find the leaf column names of an expression."""
    if expr.children:
        return tuple(
            chain.from_iterable(_leaf_column_names(child) for child in expr.children)
        )
    elif isinstance(expr, Col):
        return (expr.name,)
    else:
        return ()


def _contains_over(exprs: Sequence[Expr]) -> bool:
    """Return True if any expression contains a window expression."""
    return any(isinstance(e, GroupedWindow) for e in traversal(exprs))


def _contains_unsupported_fill_strategy(exprs: Sequence[Expr]) -> bool:
    """Return True if any expression contains a non-pointwise fill_null strategy."""
    return any(
        isinstance(e, UnaryFunction)
        and e.name == "fill_null_with_strategy"
        and not e.is_pointwise
        for e in traversal(exprs)
    )


_INPUT_ORDER_WINDOW_OPS = frozenset(
    {"cum_max", "cum_sum", "diff", "shift", "shift_and_fill"}
)


def _contains_input_order_window_without_order_by(exprs: Sequence[Expr]) -> bool:
    """Return True for implicit input-order-sensitive window expressions."""
    for e in traversal(exprs):
        if not (isinstance(e, GroupedWindow) and not e.options[1]):
            continue
        for ne in e.named_aggs:
            v = ne.value
            if (
                isinstance(v, UnaryFunction)
                and v.name == "fill_null_with_strategy"
                and isinstance(v.children[0], UnaryFunction)
            ):
                v = v.children[0]
            if isinstance(v, UnaryFunction) and v.name in _INPUT_ORDER_WINDOW_OPS:
                return True
            if isinstance(v, FixedSizeRollingWindow):
                return True
    return False
