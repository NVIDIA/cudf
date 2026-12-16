# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-chunking logic for the RapidsMPF streaming runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.streaming.core.actor import define_actor

from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.collectives.allgather import AllGatherManager
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import shutdown_on_error
from cudf_polars.streaming.actor_graph.tracing import send_chunk
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    ChunkStore,
    concat_batch,
    empty_table_chunk,
    recv_metadata,
    send_metadata,
    shutdown_channels_on_error,
)
from cudf_polars.streaming.repartition import Repartition

if TYPE_CHECKING:
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator


@define_actor()
async def concatenate_actor(
    context: Context,
    comm: Communicator,
    ir: IR,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    *,
    collective_id: int,
    target_partition_size: int,
    repartition_events: set[IR],
) -> None:
    """
    Concatenation actor.

    Gather the input into one chunk per rank. Non-duplicated input is
    allgathered so every rank receives the complete result; duplicated input
    is concatenated locally.

    Parameters
    ----------
    context
        The rapidsmpf context.
    comm
        The communicator.
    ir
        The input IR node, supplying the schema.
    ir_context
        The execution context for the IR node.
    ch_out
        The output Channel[TableChunk].
    ch_in
        The input Channel[TableChunk].
    collective_id
        Pre-allocated collective ID for this operation.
    target_partition_size
        Byte threshold for recording a repartition event.
    repartition_events
        Record ``ir`` before emitting output if gathering or concatenating its
        input produced a chunk larger than ``target_partition_size``.
    """
    async with shutdown_on_error(
        context,
        chs_in=(ch_in,),
        chs_out=(ch_out,),
        ir_context=ir_context,
    ) as actor_scope:
        tracer = actor_scope.tracer
        ir_context = actor_scope.require_ir_context()
        # Receive metadata.
        input_metadata = await recv_metadata(ch_in, context)
        nranks = comm.nranks

        output_duplicated = input_metadata.duplicated or nranks > 1
        need_global_repartition = nranks > 1 and not input_metadata.duplicated

        metadata = ChannelMetadata(local_count=1, duplicated=output_duplicated)
        await send_metadata(ch_out, context, metadata)
        if tracer is not None and output_duplicated:
            tracer.set_duplicated()

        chunks: list[TableChunk]
        if need_global_repartition:
            # Close channels on errors before waiting for the collective.
            async with (
                AllGatherManager(
                    context,
                    comm,
                    collective_id,
                    reservation_context=ir_context.maybe_reservation_context(
                        ReservationSite.ALLGATHER_PARTITIONS
                    ),
                ) as allgather,
                shutdown_channels_on_error(context, ch_in, ch_out),
            ):
                with allgather.inserting() as inserter:
                    sequence_number = 0
                    while (msg := await ch_in.recv(context)) is not None:
                        await inserter.insert(
                            sequence_number,
                            TableChunk.from_message(msg, br=context.br()),
                        )
                        sequence_number += 1
                chunks = await allgather.extract_chunks()
        else:
            with ChunkStore(context) as buffered:
                while (msg := await ch_in.recv(context)) is not None:
                    buffered.insert(msg)
                chunks = [
                    TableChunk.from_message(msg, br=context.br()) for msg in buffered
                ]

        repartitioned = need_global_repartition or len(chunks) > 1
        if chunks:
            if len(chunks) == 1:
                (merged_chunk,) = chunks
            else:
                merged_chunk = await concat_batch(
                    chunks,
                    context,
                    ir.schema,
                    ir_context,
                    site=ReservationSite.CONCATENATE_INPUTS,
                )
            if repartitioned and merged_chunk.data_alloc_size() > target_partition_size:
                repartition_events.add(ir)
            del chunks
            await send_chunk(
                context,
                ch_out,
                merged_chunk,
                0,
                reservation_context=ir_context.channel_reservation_context(),
                tracer=tracer,
            )
        elif need_global_repartition:
            # AllGather with no inputs still produces a typed empty table.
            chunk = empty_table_chunk(ir, context, ir_context.get_cuda_stream())
            await send_chunk(
                context,
                ch_out,
                chunk,
                0,
                reservation_context=ir_context.channel_reservation_context(),
                tracer=tracer,
            )

        await ch_out.drain(context)


@generate_ir_sub_network.register(Repartition)
def _(
    ir: Repartition, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    # Repartition node.

    assert rec.state["partition_info"][ir].count == 1, (
        "Repartition only supports a single output chunk"
    )

    # Process children
    nodes, channels = rec(ir.children[0])

    # Create output ChannelManager
    channels[ir] = ChannelManager(rec.state["context"])

    # Look up the reserved shuffle ID for this operation
    collective_id = rec.state["collective_id_map"][ir][0]
    ir_context = ir_context_for_node(rec, ir)

    nodes[ir] = [
        concatenate_actor(
            rec.state["context"],
            rec.state["comm"],
            ir,
            ir_context,
            channels[ir].reserve_input_slot(),
            channels[ir.children[0]].reserve_output_slot(),
            collective_id=collective_id,
            target_partition_size=rec.state[
                "config_options"
            ].executor.target_partition_size,
            repartition_events=rec.state["repartition_events"],
        )
    ]
    return nodes, channels
