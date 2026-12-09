# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Core RapidsMPF streaming-engine API."""

from __future__ import annotations

import dataclasses
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from rapidsmpf.streaming.core.leaf_actor import pull_from_channel

from cudf_polars.dsl.ir import (
    AsofJoin,
    ConditionalJoin,
    Join,
    Union,
)
from cudf_polars.dsl.traversal import CachingVisitor, traversal
from cudf_polars.streaming.actor_graph.dispatch import FanoutInfo
from cudf_polars.streaming.actor_graph.nodes import (
    generate_ir_sub_network_wrapper,
    metadata_drain_node,
)
from cudf_polars.streaming.fallback import Fallback
from cudf_polars.streaming.filter_hint import PushdownFilterHint
from cudf_polars.streaming.hint_sorted import HintSorted
from cudf_polars.streaming.over import Over
from cudf_polars.streaming.partitioning_requests import collect_partitioning_requests
from cudf_polars.utils.config import SPMDContext

if TYPE_CHECKING:
    from collections.abc import MutableMapping

    import polars as pl

    from cudf_streaming.channel_metadata import ChannelMetadata
    from cudf_streaming.table_chunk import TableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context
    from rapidsmpf.streaming.core.leaf_actor import DeferredMessages

    import cudf_polars.quent._context
    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import (
        GenState,
        SubNetGenerator,
    )
    from cudf_polars.streaming.base import PartitionInfo, StatsCollector
    from cudf_polars.streaming.parallel import ConfigOptions
    from cudf_polars.utils.config import StreamingExecutor


def evaluate_logical_plan(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    collect_metadata: bool = False,
) -> tuple[pl.DataFrame, list[ChannelMetadata] | None]:
    """
    Evaluate a logical plan with the RapidsMPF streaming runtime.

    Parameters
    ----------
    ir
        The IR node.
    config_options
        The configuration options.
    collect_metadata
        Whether to collect runtime metadata.

    Returns
    -------
    The output DataFrame and metadata collector.
    """
    # For default_singleton, inject the process-wide DefaultSingletonEngine instance
    # into config_options before treating it as a regular SPMDEngine.
    if config_options.executor.cluster == "default_singleton":
        from cudf_polars.engine.default_singleton_engine import (
            DefaultSingletonEngine,
        )

        engine = DefaultSingletonEngine.get_or_create()
        if config_options.executor.quent_context is not None:
            engine_id = config_options.executor.quent_context.engine_id
        else:
            engine_id = uuid.uuid4()
        config_options = dataclasses.replace(
            config_options,
            executor=dataclasses.replace(
                config_options.executor,
                spmd_context=SPMDContext(
                    comm=engine.comm,
                    context=engine.context,
                    py_executor=engine.py_executor,
                    engine_id=engine_id,
                    worker_id=engine._quent_worker_id,
                    quent_controller_runtime=engine._quent_runtime,
                    quent_worker_runtime=engine._quent_worker_runtime,
                ),
            ),
        )

    query_id = uuid.uuid4()
    match config_options.executor.cluster:
        case "spmd" | "default_singleton":
            from cudf_polars.engine.spmd import (
                evaluate_pipeline_spmd_mode,
            )

            _gpu_result, metadata_collector = evaluate_pipeline_spmd_mode(
                ir,
                config_options,
                collect_metadata=collect_metadata,
                query_id=query_id,
            )
            result = _gpu_result.to_polars()
        case "ray":
            from cudf_polars.engine.ray import (
                evaluate_pipeline_ray_mode,
            )

            result, metadata_collector = evaluate_pipeline_ray_mode(
                ir,
                config_options,
                collect_metadata=collect_metadata,
                query_id=query_id,
            )
        case "dask":
            from cudf_polars.engine.dask import (
                evaluate_pipeline_dask_mode,
            )

            result, metadata_collector = evaluate_pipeline_dask_mode(
                ir,
                config_options,
                collect_metadata=collect_metadata,
                query_id=query_id,
            )
        case other:
            raise ValueError(f"Unknown cluster mode: {other}")

    return result, metadata_collector


def determine_fanout_nodes(
    ir: IR,
    partition_info: MutableMapping[IR, PartitionInfo],
    ir_dep_count: defaultdict[IR, int],
) -> dict[IR, FanoutInfo]:
    """
    Determine which IR nodes need fanout and what type.

    Parameters
    ----------
    ir
        The root IR node.
    partition_info
        Partition information for each IR node.
    ir_dep_count
        The number of IR dependencies for each IR node.

    Returns
    -------
    Dictionary mapping IR nodes to FanoutInfo tuples where:
    - num_consumers: number of consumers
    - unbounded: whether the node needs unbounded fanout
    Only includes nodes that need fanout (i.e., have multiple consumers).
    """
    # Collect roots first so a shared descendant is marked even if an earlier
    # branch visited it before discovering the need for unbounded fanout.
    unbounded_roots: list[IR] = []
    for node in traversal([ir]):
        if isinstance(
            node,
            (
                Union,
                Join,
                ConditionalJoin,
                AsofJoin,
                Over,
                HintSorted,
                PushdownFilterHint,
                Fallback,
            ),
        ):
            # Union processes children sequentially; joins may broadcast an
            # input; Over buffers (or samples-then-replays) its input before
            # producing output; hints may buffer then replay. In every case
            # the input source needs unbounded fanout so other consumers don't
            # block it.
            unbounded_roots.extend(node.children)
        elif len(node.children) > 1:
            # Check if this node is doing any broadcasting.
            # When we move to dynamic partitioning, we will need a
            # new way to indicate that a node is broadcasting 1+ children.
            counts = [partition_info[c].count for c in node.children]
            has_broadcast = any(c == 1 for c in counts) and not all(
                c == 1 for c in counts
            )
            if has_broadcast:
                # Broadcasting operation - children need unbounded fanout
                unbounded_roots.extend(node.children)

    unbounded = set(traversal(unbounded_roots))

    # Build result dictionary: only include nodes with multiple consumers
    fanout_nodes: dict[IR, FanoutInfo] = {}
    for node, count in ir_dep_count.items():
        if count > 1:
            fanout_nodes[node] = FanoutInfo(
                num_consumers=count,
                unbounded=node in unbounded,
            )

    return fanout_nodes


def generate_network(
    context: Context,
    comm: Communicator,
    ir: IR,
    partition_info: MutableMapping[IR, PartitionInfo],
    config_options: ConfigOptions,
    stats: StatsCollector,
    *,
    ir_context: IRExecutionContext,
    collective_id_map: dict[IR, list[int]],
    metadata_collector: list[ChannelMetadata] | None,
    quent_operator_map: dict[IR, uuid.UUID] | None = None,
    quent_query_worker_state: cudf_polars.quent._context.QuentQueryWorkerState
    | None = None,
) -> tuple[list[Any], DeferredMessages]:
    """
    Translate the IR graph to a RapidsMPF streaming network.

    Parameters
    ----------
    context
        The rapidsmpf context.
    comm
        The communicator the network generation is collective over.
    ir
        The IR node.
    partition_info
        The partition information.
    config_options
        The configuration options.
    stats
        Statistics collector.
    ir_context
        The execution context for the IR node.
    collective_id_map
        The mapping of IR nodes to lists of collective IDs.
    metadata_collector
        The list to collect the final metadata.
        This list will be mutated when the network is executed.
        If None, metadata will not be collected.
    quent_operator_map
        Mapping from IR nodes to their Quent operators, or ``None`` when tracing
        is disabled.
    quent_query_worker_state
        The Quent query-worker state for this rank, or ``None`` when tracing is
        disabled.

    Returns
    -------
    The network nodes and output hook.
    """
    # Count the number of IR dependencies
    ir_dep_count: defaultdict[IR, int] = defaultdict(int)
    fallback_input_counts: defaultdict[IR, int] = defaultdict(int)
    for node in traversal([ir]):
        for child in node.children:
            if isinstance(node, Fallback):
                fallback_input_counts[child] += 1
                if fallback_input_counts[child] > 1:
                    continue
            ir_dep_count[child] += 1

    # Determine which nodes need fanout
    fanout_nodes = determine_fanout_nodes(ir, partition_info, ir_dep_count)

    # Collect partitioning requests any optimizations might consume them
    dynamic_planning = config_options.executor.dynamic_planning
    infer_ordering = dynamic_planning.infer_ordering
    partitioning_requests = collect_partitioning_requests(ir) if infer_ordering else {}

    # Generate the network
    state: GenState = {
        "context": context,
        "comm": comm,
        "config_options": config_options,
        "partition_info": partition_info,
        "fanout_nodes": fanout_nodes,
        "fallback_input_counts": dict(fallback_input_counts),
        "fallback_inputs": {},
        "ir_context": ir_context,
        "max_concurrent_io_tasks": config_options.executor.max_concurrent_io_tasks,
        "stats": stats,
        "collective_id_map": collective_id_map,
        "partitioning_requests": partitioning_requests,
        "quent_operator_map": quent_operator_map,
        "quent_query_worker_state": quent_query_worker_state,
    }
    mapper: SubNetGenerator = CachingVisitor(
        generate_ir_sub_network_wrapper, state=state
    )
    nodes_dict, channels = mapper(ir)
    ch_out = channels[ir].reserve_output_slot()

    # Add node to drain metadata before pull_from_channel
    # (since pull_from_channel doesn't handle metadata messages)
    ch_final_data: Channel[TableChunk] = context.create_channel()
    drain_node = metadata_drain_node(
        context,
        ir_context,
        ch_out,
        ch_final_data,
        metadata_collector,
    )

    # Add final node to pull from the output data channel
    output_node, output = pull_from_channel(context, ch_in=ch_final_data)

    # Flatten the nodes dictionary into a list for run_actor_network
    nodes: list[Any] = [node for node_list in nodes_dict.values() for node in node_list]
    nodes.extend([drain_node, output_node])

    # Return network and output hook
    return nodes, output
