# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute whole-frame minimum rank on range-partitioned keys."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pylibcudf as plc
from cudf_streaming.channel_metadata import ChannelMetadata
from cudf_streaming.table_chunk import TableChunk, make_table_chunks_available_or_wait
from rapidsmpf.memory.memory_reservation import opaque_memory_usage
from rapidsmpf.shuffler import PartitionAssignment
from rapidsmpf.streaming.core.actor import define_actor
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame
from cudf_polars.streaming.actor_graph.collectives.shuffle import ShuffleManager
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.over import (
    _ORIGIN_STAMP_BYTES_PER_ROW,
    _append_origin_stamps,
    _reassemble_input_chunks,
    _route_to_origin,
    _split_off_origin_rank,
)
from cudf_polars.streaming.actor_graph.tracing import send_chunk
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    ChunkStore,
    allgather_reduce,
    gather_in_task_group,
    process_children,
    recv_metadata,
    send_metadata,
    shutdown_on_error,
)
from cudf_polars.streaming.rank import Rank, RankInput
from cudf_polars.utils.cuda_stream import stream_ordered_after

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator
    from cudf_polars.streaming.actor_graph.over import _OriginRoute


@define_actor()
async def rank_input_actor(
    context: Context,
    comm: Communicator,
    ir_context: IRExecutionContext,
    ch_in: Channel[TableChunk],
    ch_out: Channel[TableChunk],
) -> None:
    """Stamp input rows for reassembly and send the keys to the sort actor."""
    async with shutdown_on_error(
        context, chs_in=(ch_in,), chs_out=(ch_out,), ir_context=ir_context
    ) as scope:
        ir_context = scope.require_ir_context()
        metadata = await recv_metadata(ch_in, context)
        # Force range partitioning even if the input is already sorted. Tied
        # keys must be kept in the same range.
        await send_metadata(
            ch_out,
            context,
            ChannelMetadata(
                local_count=metadata.local_count, duplicated=metadata.duplicated
            ),
        )
        chunk_index = 0
        while (msg := await ch_in.recv(context)) is not None:
            chunk = TableChunk.from_message(msg, br=context.br())
            stamp_bytes = _ORIGIN_STAMP_BYTES_PER_ROW * chunk.shape[0]
            chunk, extra = await make_table_chunks_available_or_wait(
                context, chunk, reserve_extra=stamp_bytes, net_memory_delta=stamp_bytes
            )
            with (
                opaque_memory_usage(extra),
                stream_ordered_after(
                    ir_context.get_cuda_stream, upstreams=(chunk.stream,)
                ) as stream,
            ):
                stamped = await ir_context.to_thread(
                    _append_origin_stamps,
                    chunk,
                    chunk_index,
                    comm.rank,
                    stream,
                    context.br(),
                )
            await send_chunk(
                context, ch_out, stamped, msg.sequence_number, tracer=scope.tracer
            )
            chunk_index += 1
        await ch_out.drain(context)


async def _original_layout(
    context: Context, ch_in: Channel[TableChunk], ch_out: Channel[TableChunk]
) -> tuple[list[int], bool]:
    metadata = await recv_metadata(ch_in, context)
    await send_metadata(
        ch_out,
        context,
        ChannelMetadata(
            local_count=metadata.local_count, duplicated=metadata.duplicated
        ),
    )
    sequences = []
    while (msg := await ch_in.recv(context)) is not None:
        sequences.append(msg.sequence_number)
    return sequences, metadata.duplicated


async def _buffer_sorted_keys(
    context: Context, ch_in: Channel[TableChunk], store: ChunkStore
) -> int:
    await recv_metadata(ch_in, context)
    rows = 0
    while (msg := await ch_in.recv(context)) is not None:
        chunk = TableChunk.from_message(msg, br=context.br())
        rows += chunk.shape[0]
        store.insert(Message(msg.sequence_number, chunk))
    return rows


def _rank_range(ir: Rank, table: plc.Table, offset: int, stream: Stream) -> DataFrame:
    key, *stamps = table.columns()
    ((key_name, key_dtype),) = ir.children[0].schema.items()
    frame = DataFrame.from_table(
        plc.Table([key]), [key_name], [key_dtype], stream=stream
    )
    rank = ir.expression.evaluate(frame).obj
    if offset:
        rank = plc.binaryop.binary_operation(
            rank,
            plc.Scalar.from_py(offset, rank.type(), stream=stream),
            plc.binaryop.BinaryOperator.ADD,
            rank.type(),
            stream=stream,
        )
    schema = ir.schema | {
        name: dtype for name, dtype in ir.children[1].schema.items() if name != key_name
    }
    return DataFrame.from_table(
        plc.Table([rank, *stamps]), list(schema), list(schema.values()), stream
    )


async def _rank_sorted_ranges(
    context: Context,
    ir: Rank,
    ir_context: IRExecutionContext,
    store: ChunkStore,
    offset: int,
) -> AsyncGenerator[_OriginRoute | None, None]:
    for msg in store:
        chunk = TableChunk.from_message(msg, br=context.br())
        nrows = chunk.shape[0]
        if nrows == 0:
            continue
        rank_bytes = nrows * plc.types.size_of(ir.expression.dtype.plc_type)
        chunk, extra = await make_table_chunks_available_or_wait(
            context,
            chunk,
            reserve_extra=rank_bytes + (rank_bytes if offset else 0),
            net_memory_delta=rank_bytes,
        )
        with (
            opaque_memory_usage(extra),
            stream_ordered_after(
                ir_context.get_cuda_stream, upstreams=(chunk.stream,)
            ) as stream,
        ):
            ranked = await ir_context.to_thread(
                _rank_range, ir, chunk.table_view(), offset, stream
            )
        del chunk, msg
        routed = await ir_context.to_thread(
            _split_off_origin_rank, ranked, context.br()
        )
        del ranked
        yield routed
        del routed
        # The sort puts nulls last, so preceding rows count towards the
        # offset for every non-null rank.
        offset += nrows


@define_actor()
async def rank_actor(
    context: Context,
    comm: Communicator,
    ir: Rank,
    ir_context: IRExecutionContext,
    ch_keys: Channel[TableChunk],
    ch_sorted: Channel[TableChunk],
    ch_out: Channel[TableChunk],
    collective_ids: list[int],
) -> None:
    """Add each sorted range's global offset and restore the input layout."""
    async with shutdown_on_error(
        context,
        chs_in=(ch_keys, ch_sorted),
        chs_out=(ch_out,),
        ir_context=ir_context,
    ) as scope:
        ir_context = scope.require_ir_context()
        store = ChunkStore(context)
        try:
            (sequences, duplicated), rows = await gather_in_task_group(
                _original_layout(context, ch_keys, ch_out),
                _buffer_sorted_keys(context, ch_sorted, store),
            )
            count_id, shuffle_id = collective_ids
            (offset,) = await allgather_reduce(
                context, comm, count_id, rows, exclusive_prefix=True
            )
            returned = ShuffleManager(
                context,
                comm,
                comm.nranks,
                shuffle_id,
                partition_assignment=PartitionAssignment.CONTIGUOUS,
            )
            async with returned.shuffler:
                await _route_to_origin(
                    comm,
                    ir_context,
                    returned,
                    _rank_sorted_ranges(context, ir, ir_context, store, offset),
                    duplicated_origin=duplicated,
                )
                await _reassemble_input_chunks(
                    context, ch_out, ir_context, returned, sequences, ir, scope.tracer
                )
            await ch_out.drain(context)
        finally:
            store.clear()


@generate_ir_sub_network.register(RankInput)
def _(
    ir: RankInput, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    actors, channels = process_children(ir, rec)
    context = rec.state["context"]
    channels[ir] = ChannelManager(context)
    actors[ir] = [
        rank_input_actor(
            context,
            rec.state["comm"],
            ir_context_for_node(rec, ir),
            channels[ir.children[0]].reserve_output_slot(),
            channels[ir].reserve_input_slot(),
        )
    ]
    return actors, channels


@generate_ir_sub_network.register(Rank)
def _(
    ir: Rank, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    actors, channels = process_children(ir, rec)
    context = rec.state["context"]
    channels[ir] = ChannelManager(context)
    keys, sorted_keys = ir.children
    actors[ir] = [
        rank_actor(
            context,
            rec.state["comm"],
            ir,
            ir_context_for_node(rec, ir),
            channels[keys].reserve_output_slot(),
            channels[sorted_keys].reserve_output_slot(),
            channels[ir].reserve_input_slot(),
            rec.state["collective_id_map"][ir],
        )
    ]
    return actors, channels
