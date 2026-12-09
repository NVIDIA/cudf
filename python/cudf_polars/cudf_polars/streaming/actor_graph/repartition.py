# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-chunking logic for the RapidsMPF streaming runtime."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.streaming.core.actor import define_actor

from cudf_polars.streaming.actor_graph.collectives.allgather import AllGatherManager
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import (
    default_node_multi,
    default_node_single,
    fanout_node_bounded,
)
from cudf_polars.streaming.actor_graph.tracing import send_chunk
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    concat_batch,
    empty_table_chunk,
    forward_channel_with_metadata,
    gather_in_task_group,
    process_children,
    recv_metadata,
    send_metadata,
    shutdown_channels_on_error,
    shutdown_on_error,
    warn_if_fallback,
)
from cudf_polars.streaming.fallback import Fallback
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
    ir: IR,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    *,
    collective_id: int,
) -> None:
    """
    Input concatenation actor.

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
        The IR node defining the input schema.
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
                AllGatherManager(context, comm, collective_id) as allgather,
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

            await send_chunk(context, ch_out, output_chunk, 0, tracer=tracer)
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
                        chunks, context, ir.schema, ir_context
                    )
                    del chunks
                await send_chunk(context, ch_out, merged_chunk, 0, tracer=tracer)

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

    # Add python node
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


@dataclass
class FallbackInput:
    """Shared input assembly and original diagnostic metadata."""

    source: Channel[TableChunk]
    channels: ChannelManager
    metadata: ChannelMetadata | None = None


@define_actor()
async def fallback_input_actor(
    context: Context,
    comm: Communicator,
    child: IR,
    ir_context: IRExecutionContext,
    assembled: Channel[TableChunk],
    input_: FallbackInput,
    collective_id: int,
) -> None:
    """Shared fallback input assembly actor."""
    replayed: Channel[TableChunk] = context.create_channel()
    async with shutdown_on_error(
        context,
        chs_in=(input_.source,),
        chs_out=(assembled,),
        chs_aux=(replayed,),
        ir_context=ir_context,
    ):
        metadata = await recv_metadata(input_.source, context)
        input_.metadata = metadata
        await gather_in_task_group(
            forward_channel_with_metadata(context, replayed, input_.source, metadata),
            concatenate_actor(
                context,
                comm,
                child,
                ir_context,
                assembled,
                replayed,
                collective_id=collective_id,
            ),
        )


@define_actor()
async def fallback_actor(
    context: Context,
    comm: Communicator,
    ir: Fallback,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    chs_in: tuple[Channel[TableChunk], ...],
    inputs: tuple[FallbackInput, ...],
    *,
    collective_id: int,
) -> None:
    """Single-partition fallback actor."""
    async with shutdown_on_error(
        context, chs_in=chs_in, chs_out=(ch_out,), ir_context=ir_context
    ) as actor_scope:
        ir_context = actor_scope.require_ir_context()
        await (
            default_node_single(context, ir.operation, ir_context, ch_out, chs_in[0])
            if len(chs_in) == 1
            else default_node_multi(context, ir.operation, ir_context, ch_out, chs_in)
        )
        if ir.warning_message is not None:
            metadatas = []
            for input_ in inputs:
                assert input_.metadata is not None
                metadatas.append(input_.metadata)
            await warn_if_fallback(
                context,
                comm,
                collective_id,
                ir.warning_message,
                tuple(input_.source for input_ in inputs),
                metadatas,
            )


@generate_ir_sub_network.register(Fallback)
def _(
    ir: Fallback, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    nodes, channels = process_children(ir, rec)
    context, comm = rec.state["context"], rec.state["comm"]
    channels[ir] = ChannelManager(context)
    ir_context = ir_context_for_node(rec, ir)
    assembly_context = replace(rec.state["ir_context"], tracer=None)
    collective_ids = rec.state["collective_id_map"][ir]
    actors: list[Any] = []
    inputs = []
    for child, collective_id in zip(ir.children, collective_ids, strict=True):
        input_ = rec.state["fallback_inputs"].get(child)
        if input_ is None:
            count = rec.state["fallback_input_counts"][child]
            input_ = FallbackInput(
                channels[child].reserve_output_slot(),
                ChannelManager(context, count=count),
            )
            rec.state["fallback_inputs"][child] = input_
            if count == 1:
                assembled = input_.channels.reserve_input_slot()
            else:
                assembled = context.create_channel()
                actors.append(
                    fanout_node_bounded(
                        context,
                        assembled,
                        *(input_.channels.reserve_input_slot() for _ in range(count)),
                        ir_context=assembly_context,
                    )
                )
            actors.append(
                fallback_input_actor(
                    context,
                    comm,
                    child,
                    assembly_context,
                    assembled,
                    input_,
                    collective_id,
                )
            )
        inputs.append(input_)
    actors.append(
        fallback_actor(
            context,
            comm,
            ir,
            ir_context,
            channels[ir].reserve_input_slot(),
            tuple(input_.channels.reserve_output_slot() for input_ in inputs),
            tuple(inputs),
            collective_id=collective_ids[0],
        )
    )
    nodes[ir] = actors
    return nodes, channels
