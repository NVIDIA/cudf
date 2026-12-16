# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime build selection for Cartesian joins."""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from rapidsmpf.streaming.core.actor import define_actor

from cudf_polars.dsl.ir import IR, ConditionalJoin
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.fallback import (
    collective_error_scope,
    warn_if_fallback,
)
from cudf_polars.streaming.actor_graph.nodes import default_node_multi
from cudf_polars.streaming.actor_graph.repartition import concatenate_actor
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    ChunkSampler,
    ChunkStore,
    gather_in_task_group,
    process_children,
    recv_metadata,
    replay_buffered_channel,
    sample_inputs,
    shutdown_on_error,
)
from cudf_polars.streaming.join import CONDITIONAL_JOIN_FALLBACK_MSG

if TYPE_CHECKING:
    from cudf_streaming.table_chunk import TableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IRExecutionContext, Join
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator
    from cudf_polars.streaming.actor_graph.nodes import PartitioningCallback


@define_actor()
async def cartesian_join_actor(
    context: Context,
    comm: Communicator,
    ir: ConditionalJoin | Join,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    chs_in: tuple[Channel[TableChunk], ...],
    sample_byte_count: int,
    collective_ids: tuple[int, ...],
    *,
    warning_message: str | None,
    target_partition_size: int,
    partitioning_callback: PartitioningCallback | None = None,
) -> None:
    """
    Cartesian join actor with runtime build selection.

    Handles conditional and cross joins by assembling one complete build table.
    TODO: Retain separate build chunks and emit adaptively sized output chunks.
    Related cross join work: https://github.com/NVIDIA/cudf/issues/25728.
    """
    async with (
        AsyncExitStack() as buffers_scope,
        shutdown_on_error(
            context, chs_in=chs_in, chs_out=(ch_out,), ir_context=ir_context
        ) as actor_scope,
    ):
        ir_context = actor_scope.require_ir_context()
        input_channels = chs_in
        replay_channels: tuple[Channel[TableChunk], ...] = ()
        replay_tasks = []
        maintain_order = ir.options[5]
        if maintain_order == "none":
            metadatas = await gather_in_task_group(
                *(recv_metadata(ch, context) for ch in chs_in)
            )
            if any(metadata.duplicated for metadata in metadatas):
                # Keep sharded rows on their original ranks and avoid sampling
                # collectives when the complete build is already available.
                build = 1 if metadatas[1].duplicated else 0
                buffers = [ChunkStore(context) for _ in chs_in]
            else:
                samples = await sample_inputs(
                    context,
                    comm,
                    tuple(
                        ChunkSampler(
                            context, ch, sample_byte_count, metadata.local_count
                        )
                        for ch, metadata in zip(chs_in, metadatas, strict=True)
                    ),
                    collective_ids[0],
                    reservation_context=ir_context.maybe_reservation_context(
                        ReservationSite.SAMPLE_STATISTICS
                    ),
                    channel_reservation_context=ir_context.channel_reservation_context(),
                )
                buffers = [sample.local_sample.chunks for sample in samples]
                # Fewer build rows reduce the Cartesian expansion of each probe.
                build = min(
                    (1, 0),
                    key=lambda i: (samples[i].total_rows, samples[i].total_size),
                )
            for buffer in buffers:
                buffers_scope.enter_context(buffer)
            input_channels = replay_channels = tuple(
                context.create_channel() for _ in chs_in
            )
            replay_tasks = [
                replay_buffered_channel(
                    context,
                    replay,
                    source,
                    buffer,
                    metadata,
                    reservation_context=ir_context.channel_reservation_context(),
                )
                for replay, source, buffer, metadata in zip(
                    replay_channels, chs_in, buffers, metadatas, strict=True
                )
            ]
        else:
            build = 0 if maintain_order.startswith("right") else 1
        if actor_scope.tracer is not None:
            actor_scope.tracer.decision = (
                "broadcast_left" if build == 0 else "broadcast_right"
            )

        assembled: Channel[TableChunk] = context.create_channel()
        repartition_events: set[IR] = set()
        inputs = (
            (assembled, input_channels[1])
            if build == 0
            else (input_channels[0], assembled)
        )
        reservation_context = ir_context.maybe_reservation_context(
            ReservationSite.ALLGATHER_REDUCE
        )
        evaluate = default_node_multi
        if warning_message is not None:
            # Sampling is complete, but build assembly may still be running.
            evaluate = collective_error_scope(
                context,
                comm,
                collective_ids[0],
                "Cartesian join fallback evaluation",
                reservation_context=reservation_context,
            )(evaluate)
        async with shutdown_on_error(
            context,
            chs_aux=(*replay_channels, assembled),
            ir_context=ir_context,
        ):
            await gather_in_task_group(
                *replay_tasks,
                concatenate_actor(
                    context,
                    comm,
                    ir.children[build],
                    replace(ir_context, tracer=None),
                    assembled,
                    input_channels[build],
                    collective_id=collective_ids[1],
                    target_partition_size=target_partition_size,
                    repartition_events=repartition_events,
                ),
                evaluate(
                    context,
                    ir,
                    ir_context,
                    ch_out,
                    inputs,
                    partitioning_callback=partitioning_callback,
                ),
            )
        if warning_message is not None:
            await warn_if_fallback(
                context,
                comm,
                collective_ids[1],
                warning_message,
                ir.children[build] in repartition_events,
                reservation_context=reservation_context,
            )


@generate_ir_sub_network.register(ConditionalJoin)
def generate_cartesian_join_sub_network(
    ir: ConditionalJoin | Join,
    rec: SubNetGenerator,
    *,
    partitioning_callback: PartitioningCallback | None = None,
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    """Generate the shared conditional and cross join subnetwork."""
    if ir.options[2] is not None:
        return generate_ir_sub_network.dispatch(IR)(ir, rec)

    actors, channels = process_children(ir, rec)
    executor = rec.state["config_options"].executor
    channels[ir] = ChannelManager(rec.state["context"])
    actors[ir] = [
        cartesian_join_actor(
            rec.state["context"],
            rec.state["comm"],
            ir,
            ir_context_for_node(rec, ir),
            channels[ir].reserve_input_slot(),
            tuple(channels[child].reserve_output_slot() for child in ir.children),
            executor.dynamic_planning.sample_byte_count,
            tuple(rec.state["collective_id_map"][ir]),
            warning_message=(
                CONDITIONAL_JOIN_FALLBACK_MSG
                if isinstance(ir, ConditionalJoin)
                and executor.fallback_mode == "warn-lazy"
                else None
            ),
            target_partition_size=executor.target_partition_size,
            partitioning_callback=partitioning_callback,
        )
    ]
    return actors, channels
