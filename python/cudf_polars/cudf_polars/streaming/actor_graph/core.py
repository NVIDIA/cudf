# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Core RapidsMPF streaming-engine API."""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

from rapidsmpf.streaming.core.leaf_actor import pull_from_channel

from cudf_polars.dsl.ir import IR
from cudf_polars.dsl.traversal import (
    CachingVisitor,
    collect_refcount,
    reverse_post_traversal,
)
from cudf_polars.streaming.actor_graph.dispatch import (
    FanoutInfo,
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import (
    generate_ir_sub_network_wrapper,
    metadata_drain_node,
)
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
    from cudf_polars.dsl.ir import IRExecutionContext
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


def determine_fanout_nodes(ir: IR, *, nranks: int) -> dict[IR, FanoutInfo]:
    """
    Use bounded fanout only when every branch can drain independently.

    Every downstream path must reach a reliable drainer through unary actors.
    For multiple ranks, the intermediate operations must use default actors,
    because custom actors may introduce inter-rank dependencies.
    """
    unbounded = {ir}
    default_handler = generate_ir_sub_network.dispatch(IR)
    # Visit every consumer before its producer, including shared subgraphs.
    for node in reverse_post_traversal([ir]):
        if node.drains_input_first:
            # This actor drains input even while its output remains unread.
            continue
        if (
            node in unbounded
            or len(node.children) != 1
            or (
                nranks > 1
                and generate_ir_sub_network.dispatch(type(node)) is not default_handler
            )
        ):
            unbounded.update(node.children)
    return {
        node: FanoutInfo(count, node in unbounded)
        for node, count in collect_refcount([ir]).items()
        if count > 1
    }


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
    fallback_messages: set[str],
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
    fallback_messages
        Lazy diagnostic messages to emit after the network completes.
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
    # Determine which nodes need fanout
    fanout_nodes = determine_fanout_nodes(ir, nranks=comm.nranks)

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
        "repartition_events": set(),
        "fallback_messages": fallback_messages,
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
    # (since pull_from_channel doesn't handle metadata messages).
    # Trace this sender as a separate actor on the root operator.
    ch_final_data: Channel[TableChunk] = context.create_channel()
    drain_node = metadata_drain_node(
        context,
        ir_context_for_node(mapper, ir),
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
