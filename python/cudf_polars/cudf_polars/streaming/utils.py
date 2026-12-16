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
) -> str | None:
    """Apply planning policy or return a deferred fallback warning."""
    match fallback_mode := config_options.executor.fallback_mode:
        case "warn-lazy":
            return msg
        case "warn":
            warnings.warn(msg, stacklevel=2)
        case "raise":
            raise NotImplementedError(msg)
        case "silent":
            pass
        case _:  # pragma: no cover; Should never get here.
            raise ValueError(f"Unsupported fallback_mode: {fallback_mode}")
    return None


def _wrap_fallback(
    ir: IR,
    partition_info: MutableMapping[IR, PartitionInfo],
    config_options: ConfigOptions[StreamingExecutor],
    *,
    msg: str | None = None,
) -> IR:
    """Wrap an operation whose children have already been lowered."""
    from cudf_polars.streaming.fallback import Fallback
    from cudf_polars.streaming.repartition import Repartition

    children = tuple(Repartition(child.schema, child) for child in ir.children)
    partition_info.update((child, PartitionInfo(count=1)) for child in children)
    message = _fallback_inform(msg, config_options) if msg is not None else None
    result = Fallback(ir.schema, ir, message, *children)
    partition_info[result] = PartitionInfo(count=1)
    return result


def _lower_ir_fallback(
    ir: IR,
    rec: LowerIRTransformer,
    *,
    msg: str | None = None,
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    from cudf_polars.streaming.select import _inline_hstack_false

    # Make sure we avoid mixed-length columns in intermediate TableChunks.
    ir = _inline_hstack_false(ir)

    if not ir.children:
        # nothing to lower or repartition.
        return ir, {ir: PartitionInfo(count=1)}

    # Lower children
    lowered_children, _partition_info = zip(*(rec(c) for c in ir.children), strict=True)
    partition_info = reduce(operator.or_, _partition_info)

    new_node = _wrap_fallback(
        ir.reconstruct(lowered_children),
        partition_info,
        rec.state["config_options"],
        msg=msg,
    )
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
