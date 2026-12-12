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
    from rapidsmpf.streaming.core.message import Message

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator


@define_actor()
async def concatenate_actor(
    context: Context,
    comm: Communicator,
    ir: Repartition,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    *,
    collective_id: int,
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
        The Repartition IR node.
    ir_context
        The execution context for the IR node.
    ch_out
        The output Channel[TableChunk].
    ch_in
        The input Channel[TableChunk].
    collective_id
        Pre-allocated collective ID for this operation.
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

        chunks: list[TableChunk]
        msg: Message[TableChunk] | None
        if need_global_repartition:
            # Global repartitioning via AllGather to single duplicated chunk.

            # Send metadata.
            metadata = ChannelMetadata(
                local_count=1,
                duplicated=output_duplicated,
            )
            await send_metadata(ch_out, context, metadata)
            if tracer is not None and output_duplicated:
                tracer.set_duplicated()

            stream = ir_context.get_cuda_stream()
            seq_num = 0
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
                    while (msg := await ch_in.recv(context)) is not None:
                        await inserter.insert(
                            seq_num, TableChunk.from_message(msg, br=context.br())
                        )
                        seq_num += 1

                # Extract concatenated result
                result_table = await allgather.extract_concatenated(
                    stream, ir_context=ir_context
                )

            # If no chunks were gathered, result_table has 0 columns.
            # We need to create an empty table with the correct schema.
            if result_table.num_columns() == 0 and len(ir.schema) > 0:
                output_chunk = empty_table_chunk(ir, context, stream)
            else:
                output_chunk = TableChunk.from_pylibcudf_table(
                    result_table, stream, exclusive_view=True, br=context.br()
                )
            del result_table

            await send_chunk(
                context,
                ch_out,
                output_chunk,
                0,
                reservation_context=ir_context.channel_reservation_context(),
                tracer=tracer,
            )
        else:
            metadata = ChannelMetadata(local_count=1, duplicated=output_duplicated)
            await send_metadata(ch_out, context, metadata)
            if tracer is not None and output_duplicated:
                tracer.set_duplicated()

            chunks = []
            while (msg := await ch_in.recv(context)) is not None:
                chunks.append(TableChunk.from_message(msg, br=context.br()))

            if chunks:
                merged_chunk: TableChunk
                if len(chunks) == 1:
                    (merged_chunk,) = chunks
                    del chunks
                else:
                    merged_chunk = await concat_batch(
                        chunks,
                        context,
                        ir.schema,
                        ir_context,
                        site=ReservationSite.CONCATENATE_INPUTS,
                    )
                    del chunks
                await send_chunk(
                    context,
                    ch_out,
                    merged_chunk,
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
        )
    ]
    return nodes, channels
