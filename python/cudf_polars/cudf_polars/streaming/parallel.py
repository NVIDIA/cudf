# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-partition evaluation."""

from __future__ import annotations

import dataclasses
import operator
from functools import reduce
from typing import TYPE_CHECKING

import polars as pl

# Side-effect imports: each module registers ``@lower_ir_node.register(...)``
# handlers at import time so the dispatch table is populated before any query
# is lowered.
import cudf_polars.streaming.distinct
import cudf_polars.streaming.filter_hint
import cudf_polars.streaming.groupby
import cudf_polars.streaming.io
import cudf_polars.streaming.join
import cudf_polars.streaming.rolling
import cudf_polars.streaming.select
import cudf_polars.streaming.sort  # noqa: F401
from cudf_polars.containers import DataType
from cudf_polars.dsl.expr import Agg, Col, Literal, NamedExpr
from cudf_polars.dsl.ir import (
    IR,
    Cache,
    ErrorNode,
    Filter,
    HConcat,
    HStack,
    MapFunction,
    Projection,
    Select,
    Slice,
    Union,
)
from cudf_polars.dsl.traversal import CachingVisitor, reuse_if_unchanged, traversal
from cudf_polars.dsl.utils.naming import unique_names
from cudf_polars.streaming.base import PartitionInfo
from cudf_polars.streaming.dispatch import lower_ir_node
from cudf_polars.streaming.expressions import hconcat_streaming_safe
from cudf_polars.streaming.hint_sorted import HintSorted
from cudf_polars.streaming.io import _clear_source_info_cache
from cudf_polars.streaming.plan_metadata import PlanMetadata
from cudf_polars.streaming.repartition import Repartition
from cudf_polars.streaming.shuffle import Shuffle
from cudf_polars.streaming.utils import (
    _contains_over,
    _lower_ir_fallback,
)

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from cudf_polars.dsl.expr import Expr
    from cudf_polars.streaming.base import StatsCollector
    from cudf_polars.streaming.dispatch import LowerIRTransformer, State
    from cudf_polars.typing import GenericTransformer
    from cudf_polars.utils.config import ConfigOptions, StreamingExecutor


@lower_ir_node.register(IR)
def _(
    ir: IR, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:  # pragma: no cover
    # Default logic - Requires single partition
    return _lower_ir_fallback(
        ir, rec, msg=f"Class {type(ir)} does not support multiple partitions."
    )


@lower_ir_node.register(Cache)
def _(
    ir: Cache, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:  # pragma: no cover
    raise AssertionError("Cache nodes should have been removed before lowering")


@lower_ir_node.register(Shuffle)
def _(
    ir: Shuffle, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    raise AssertionError("Shuffle nodes must not be lowered")


@dataclasses.dataclass
class LoweringInfo:
    """Information produced by optimizing and lowering an IR graph."""

    optimized: IR  # IR after optimization
    lowered: IR  # optimized IR after lowering
    partition_info: MutableMapping[
        IR, PartitionInfo
    ]  # Partition mapping for nodes in the lowered IR.
    plan_metadata: PlanMetadata | None


def remove_cache_nodes(ir: IR) -> IR:
    """Remove logical cache nodes while preserving shared DAG structure."""

    def rewrite(node: IR, rec: GenericTransformer[IR, IR, None]) -> IR:
        if isinstance(node, Cache):
            return rec(node.children[0])
        return reuse_if_unchanged(node, rec)

    mapper: GenericTransformer[IR, IR, None] = CachingVisitor(rewrite, state=None)
    return mapper(ir)


def optimize_with_stats(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    stats: StatsCollector,
    *,
    plan_metadata: PlanMetadata | None = None,
) -> IR:
    """
    Optimize an IR graph given some statistics.

    Parameters
    ----------
    ir
        Root of the graph to optimize.
    config_options
        GPUEngine configuration options.
    stats
        Pre-computed statistics.
    plan_metadata
        Optional place to record details about lowering / optimization
        decisions.

    Returns
    -------
    IR
        The optimized IR graph.
    """
    from cudf_polars.streaming.join_filter_pushdown import (
        optimize_join_filter_pushdown,
    )

    ir = remove_cache_nodes(ir)
    return optimize_join_filter_pushdown(
        ir,
        stats,
        config_options,
        plan_metadata=plan_metadata,
    )


def _lower_ir_graph_impl(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    stats: StatsCollector,
    *,
    rank: int = 0,
    nranks: int = 1,
) -> tuple[LoweringInfo, LowerIRTransformer]:
    state: State = {
        "config_options": config_options,
        "stats": stats,
        "rank": rank,
        "nranks": nranks,
    }
    if config_options.executor.quent_context is not None:
        plan_metadata = PlanMetadata()
    else:
        plan_metadata = None
    optimized = optimize_with_stats(
        ir,
        config_options,
        stats,
        plan_metadata=plan_metadata,
    )
    mapper: LowerIRTransformer = CachingVisitor(lower_ir_node, state=state)
    lowered, partition_info = mapper(optimized)
    return LoweringInfo(
        optimized=optimized,
        lowered=lowered,
        partition_info=partition_info,
        plan_metadata=plan_metadata,
    ), mapper


def lower_ir_graph(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    stats: StatsCollector,
    *,
    rank: int = 0,
    nranks: int = 1,
) -> LoweringInfo:
    """
    Rewrite an IR graph and extract partitioning information.

    Parameters
    ----------
    ir
        Root of the graph to rewrite.
    config_options
        GPUEngine configuration options.
    stats
        Pre-computed statistics collector.
    rank
        Rank of the current worker.
    nranks
        Number of workers in the current cluster.

    Returns
    -------
    LoweringInfo

    Notes
    -----
    This function traverses the unique nodes of the graph with
    root `ir`, and applies :func:`lower_ir_node` to each node.

    See Also
    --------
    lower_ir_node
    """
    return _lower_ir_graph_impl(ir, config_options, stats, rank=rank, nranks=nranks)[0]


def lower_ir_graph_with_node_map(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    stats: StatsCollector,
    *,
    rank: int = 0,
    nranks: int = 1,
) -> tuple[LoweringInfo, dict[str, list[str]]]:
    """
    Lower an IR graph and return a mapping from physical to logical stable IDs.

    Behaves like :func:`lower_ir_graph`, but additionally returns a
    mapping from each physical (post-lowering) node's stable ID to the
    logical (pre-lowering) node(s) it was derived from.

    Parameters
    ----------
    ir
        Root of the graph to rewrite.
    config_options
        GPUEngine configuration options.
    stats
        Pre-computed statistics collector.
    rank
        Rank of the current worker.
    nranks
        Number of workers in the current cluster.

    Returns
    -------
    LoweringInfo
        Information about the lowered IR graph.
    node_map
        Mapping ``{physical_stable_id: [logical_stable_id, ...]}`` built
        from the internal :class:`CachingVisitor` cache. Nodes inserted
        by lowering (e.g. ``Repartition``) will not appear as keys.
    """
    result, mapper = _lower_ir_graph_impl(
        ir, config_options, stats, rank=rank, nranks=nranks
    )
    node_map: dict[str, list[str]] = {}
    for old_node, (new_node, _) in mapper.cache.items():  # type: ignore[attr-defined]
        new_key = str(new_node.get_stable_id())
        old_key = str(old_node.get_stable_id())
        node_map.setdefault(new_key, []).append(old_key)

    return result, node_map


def evaluate_streaming(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
) -> pl.DataFrame:
    """
    Evaluate an IR graph with partitioning.

    Parameters
    ----------
    ir
        Logical plan to evaluate.
    config_options
        GPUEngine configuration options.

    Returns
    -------
    A cudf-polars DataFrame object.
    """
    # Clear source info cache in case data was overwritten
    _clear_source_info_cache()

    from cudf_polars.streaming.actor_graph.core import evaluate_logical_plan

    result, _ = evaluate_logical_plan(ir, config_options, collect_metadata=False)
    return result


@lower_ir_node.register(Union)
def _(
    ir: Union, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # Check zlice
    if ir.zlice is not None:
        return rec(
            Slice(
                ir.schema,
                *ir.zlice,
                Union(ir.schema, None, ir.maintain_order, *ir.children),
            )
        )

    # Lower children
    children, _partition_info = zip(*(rec(c) for c in ir.children), strict=True)
    partition_info = reduce(operator.or_, _partition_info)

    # Partition count is the sum of all child partitions
    count = sum(partition_info[c].count for c in children)

    # Return reconstructed node and partition-info dict
    new_node = ir.reconstruct(children)
    partition_info[new_node] = PartitionInfo(count=count)
    return new_node, partition_info


@lower_ir_node.register(ErrorNode)
def _(
    ir: ErrorNode, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    # nothing to lower or repartition.
    return ir, {ir: PartitionInfo(count=1)}


@lower_ir_node.register(MapFunction)
def _(
    ir: MapFunction, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if ir.name == "hint_sorted":
        child, partition_info = rec(ir.children[0])
        new_node = HintSorted(ir.schema, ir.options, child)
        partition_info[new_node] = partition_info[child]
        return new_node, partition_info

    # Allow pointwise operations
    if ir.name in ("rename", "explode"):
        return _lower_ir_pwise(ir, rec)

    # Fallback for everything else
    return _lower_ir_fallback(
        ir, rec, msg=f"{ir.name} is not supported for multiple partitions."
    )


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


def _is_scalar_subquery(ir: IR) -> bool:
    # Polars SQL wraps each subquery in item() (a scalar) or implode() (a list).
    return (
        isinstance(ir, Select)
        and len(ir.exprs) == 1
        and isinstance(value := ir.exprs[0].value, Agg)
        and value.name in {"item", "implode"}
    )


def _lower_scalar_subquery(
    ir: IR, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    from cudf_polars.streaming.select import _inline_hstack_false

    ir = _inline_hstack_false(ir)
    (source,) = ir.children
    source, partition_info = rec(source)
    # Evaluate item()/implode() on the entire subquery and replicate the
    # result on every rank, including ranks with no rows in the outer query.
    single = Repartition(source.schema, source)
    scalar = ir.reconstruct((single,))
    partition_info[single] = partition_info[scalar] = PartitionInfo(count=1)
    return scalar, partition_info


@lower_ir_node.register(HConcat)
def _(
    ir: HConcat, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if ir.streaming_safe:
        return _lower_ir_pwise(ir, rec)

    if ir.should_broadcast and not ir.strict:
        scalars = tuple(_is_scalar_subquery(child) for child in ir.children)
        streaming_safe = hconcat_streaming_safe(
            ["broadcast" if scalar else "unaligned" for scalar in scalars]
        )
        if any(scalars) and streaming_safe:
            children, infos = zip(
                *(
                    _lower_scalar_subquery(child, rec) if scalar else rec(child)
                    for child, scalar in zip(ir.children, scalars, strict=True)
                ),
                strict=True,
            )
            partition_info = reduce(operator.or_, infos)
            new_node = HConcat(
                ir.schema, ir.should_broadcast, ir.strict, streaming_safe, *children
            )
            partition_info[new_node] = PartitionInfo(
                count=max(partition_info[child].count for child in children)
            )
            return new_node, partition_info

    return _lower_ir_fallback(
        ir, rec, msg="HConcat is not supported for multiple partitions."
    )


def _is_scalar_subquery_read(expr: Expr, scalar_columns: set[str]) -> bool:
    # SQL reads the scalar with first(). Each chunk contains the same value.
    return (
        isinstance(expr, Agg)
        and expr.name == "first"
        and isinstance(column := expr.children[0], Col)
        and column.name in scalar_columns
    )


@lower_ir_node.register(Filter)
def _(
    ir: Filter, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    child, partition_info = rec(ir.children[0])

    if partition_info[child].count > 1 and _contains_over([ir.mask.value]):
        # mask contains .over(...), collapse to single partition
        return _lower_ir_fallback(
            ir,
            rec,
            msg=(
                "over(...) inside filter is not supported for multiple partitions; "
                "falling back to in-memory evaluation."
            ),
        )

    scalar_columns: set[str] = set()
    if isinstance(child, HConcat) and child.streaming_safe and child.should_broadcast:
        scalar_columns = {
            name
            for subquery in child.children
            if _is_scalar_subquery(subquery)
            and isinstance(subquery.children[0], Repartition)
            and partition_info[subquery.children[0]].count == 1
            for name in subquery.schema
        }
    # A streaming HConcat can receive several chunks even if its estimated
    # partition count is one.
    if (partition_info[child].count > 1 or scalar_columns) and not all(
        expr.is_pointwise or _is_scalar_subquery_read(expr, scalar_columns)
        for expr in traversal([ir.mask.value])
    ):
        # TODO: Use expression decomposition to lower Filter
        # See: https://github.com/NVIDIA/cudf/issues/20076
        return _lower_ir_fallback(
            ir, rec, msg="This filter is not supported for multiple partitions."
        )

    new_node = ir.reconstruct([child])
    partition_info[new_node] = partition_info[child]
    return new_node, partition_info


@lower_ir_node.register(Slice)
def _(
    ir: Slice, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if ir.offset == 0:
        # Taking the first N rows.
        # We don't know how large each partition is, so we reduce.
        new_node, partition_info = _lower_ir_pwise(ir, rec)
        # Collapse down to single partition
        inter = Repartition(new_node.schema, new_node)
        partition_info[inter] = PartitionInfo(count=1, compact=True)
        # Slice reduced partition
        new_node = ir.reconstruct([inter])
        partition_info[new_node] = PartitionInfo(count=1, compact=True)
        return new_node, partition_info

    # Fallback
    return _lower_ir_fallback(
        ir, rec, msg="This slice not supported for multiple partitions."
    )


def _add_anchor_column(ir: HStack) -> tuple[HStack, str, DataType]:
    """Add temporary anchor column to preserve row count."""
    anchor_name = next(unique_names((*ir.schema, *ir.children[0].schema)))
    anchor_dtype = DataType(pl.datatypes.Int8())
    anchor_named_expr = NamedExpr(anchor_name, Literal(anchor_dtype, 0))
    new_ir = HStack(
        ir.children[0].schema | {anchor_name: anchor_dtype},
        (anchor_named_expr,),
        True,  # noqa: FBT003
        ir.children[0],
    )
    return new_ir, anchor_name, anchor_dtype


@lower_ir_node.register(HStack)
def _(
    ir: HStack, rec: LowerIRTransformer
) -> tuple[IR, MutableMapping[IR, PartitionInfo]]:
    if not all(e.is_pointwise for e in traversal([ne.value for ne in ir.columns])):
        # Redirect non-pointwise HStack to Select so the Select handler can
        # attempt decomposition (or fall back gracefully via decompose_select).
        child: IR = ir.children[0]
        anchor_name: str | None = None
        col_map = {ne.name: ne for ne in ir.columns}
        schema = ir.schema
        if ir.should_broadcast and all(name in col_map for name in ir.schema):
            # We need to add a temporary anchor column to preserve row count.
            child, anchor_name, anchor_dtype = _add_anchor_column(ir)

            schema = ir.schema | {anchor_name: anchor_dtype}
        exprs = tuple(
            col_map[name] if name in col_map else NamedExpr(name, Col(dtype, name))
            for name, dtype in schema.items()
        )
        new_ir: Select | Projection = Select(schema, exprs, ir.should_broadcast, child)
        if anchor_name is not None:
            # Need to drop the temporary anchor column.
            schema = {
                name: dtype
                for name, dtype in new_ir.schema.items()
                if name != anchor_name
            }
            new_ir = Projection(schema, new_ir)
        return lower_ir_node(new_ir, rec)

    child, partition_info = rec(ir.children[0])
    new_node = ir.reconstruct([child])
    partition_info[new_node] = partition_info[child]
    return new_node, partition_info
