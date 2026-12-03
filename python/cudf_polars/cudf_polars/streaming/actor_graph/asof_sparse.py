# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route ordered right chunks to the left ranks that need them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk, make_table_chunks_available_or_wait
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame
from cudf_polars.dsl.utils.naming import names_to_indices
from cudf_polars.streaming.actor_graph.collectives.allgather import AllGatherManager
from cudf_polars.streaming.actor_graph.collectives.slice_exchange import (
    SliceRoute,
    SparseExchange,
)
from cudf_polars.streaming.actor_graph.utils import (
    CUDF_ROW_LIMIT,
    ChunkStore,
    concat_batch,
    run_with_reservation,
    search_bound_positions,
)
from cudf_polars.streaming.utils import _concat
from cudf_polars.utils.cuda_stream import stream_ordered_after
from cudf_polars.utils.dtypes import make_empty_column

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from cudf_streaming.table_chunk import AvailableTableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import AsofJoin, IRExecutionContext


async def _non_null_right_chunk(
    context: Context,
    ir_context: IRExecutionContext,
    chunk: TableChunk,
    time_index: int,
) -> AvailableTableChunk | None:
    """Make a right chunk available and discard rows with null as-of keys."""
    chunk, _ = await make_table_chunks_available_or_wait(
        context, chunk, reserve_extra=0, net_memory_delta=0
    )
    if not chunk.shape[0]:
        return None
    if not chunk.table_view().columns()[time_index].null_count():
        return chunk
    table = await run_with_reservation(
        context,
        ir_context,
        chunk.data_alloc_size(),
        plc.stream_compaction.drop_nulls,
        chunk.table_view(),
        [time_index],
        1,
        stream=chunk.stream,
    )
    return (
        TableChunk.from_pylibcudf_table(
            table, chunk.stream, exclusive_view=True, br=context.br()
        )
        if table.num_rows()
        else None
    )


class SparseAsofInput:
    """
    Route right rows and predecessor state to ranks that own left rows.

    Each rank contributes its first usable left key, if any. The next
    nonempty rank's start bounds the current rank from above. Right rows
    equal to that start are copied across the boundary. Time-major grouped
    joins need the last earlier right row per group.
    Key-major and ungrouped joins need only the last earlier right row.
    """

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        ir: AsofJoin,
        ir_context: IRExecutionContext,
        ch_left: Channel[TableChunk],
        ch_right: Channel[TableChunk],
        collective_id: int,
        *,
        mode: Literal["time", "key"],
    ) -> None:
        self.context = context
        self.comm = comm
        self.ir = ir
        self.ir_context = ir_context
        self.ch_left = ch_left
        self.ch_right = ch_right
        self.collective_id = collective_id
        self.mode = mode
        self.left_prefix = ChunkStore(context)
        self.left_names = (
            (*ir.left_by, ir.left_on.name) if mode == "key" else (ir.left_on.name,)
        )
        self.right_names = (
            (*ir.right_by, ir.right_on.name) if mode == "key" else (ir.right_on.name,)
        )
        self.left_indices = names_to_indices(self.left_names, ir.children[0].schema)
        self.right_indices = names_to_indices(self.right_names, ir.children[1].schema)
        self.right_by_indices = names_to_indices(ir.right_by, ir.children[1].schema)
        self.right_time_index = self.right_indices[-1]
        self.ranks: tuple[int, ...] = ()
        self.sources: tuple[int, ...] = ()
        self.starts: AvailableTableChunk | None = None
        self.exchange: SparseExchange | None = None

    async def aclose(self) -> None:
        """Release buffered left chunks and finish the sparse exchange."""
        try:
            self.left_prefix.clear()
        finally:
            if self.exchange is not None:
                await self.exchange.aclose()

    def _first_key(self, chunk: AvailableTableChunk) -> plc.Table:
        """Copy the first usable ordering key in a left chunk."""
        table = chunk.table_view()
        keys = plc.Table([table.columns()[index] for index in self.left_indices])
        if keys.columns()[-1].null_count():
            keys = plc.stream_compaction.drop_nulls(
                keys, [len(self.left_indices) - 1], 1, stream=chunk.stream
            )
        if not keys.num_rows():
            return keys
        return plc.copying.slice(keys, [0, 1], stream=chunk.stream)[0].copy(
            stream=chunk.stream
        )

    def _empty_start(self) -> TableChunk:
        """Create a typed empty key for a rank without usable left rows."""
        stream = self.ir_context.get_cuda_stream()
        table = plc.Table(
            [
                make_empty_column(self.ir.children[0].schema[name], stream)
                for name in self.left_names
            ]
        )
        return TableChunk.from_pylibcudf_table(
            table, stream, exclusive_view=True, br=self.context.br()
        )

    async def _read_prefix(self) -> TableChunk | None:
        """Buffer left chunks through the first usable ordering key."""
        first: TableChunk | None = None
        while (msg := await self.ch_left.recv(self.context)) is not None:
            sequence_number = msg.sequence_number
            chunk = TableChunk.from_message(msg, br=self.context.br())
            if chunk.shape[0]:
                chunk, _ = await make_table_chunks_available_or_wait(
                    self.context, chunk, reserve_extra=0, net_memory_delta=0
                )
                key = await run_with_reservation(
                    self.context,
                    self.ir_context,
                    chunk.data_alloc_size(),
                    self._first_key,
                    chunk,
                )
                if key.num_rows():
                    first = TableChunk.from_pylibcudf_table(
                        key,
                        chunk.stream,
                        exclusive_view=True,
                        br=self.context.br(),
                    )
            self.left_prefix.insert(Message(sequence_number, chunk))
            if first is not None:
                break
        return first

    async def prepare(self) -> None:
        """
        Collect rank starts through each rank's first usable key.

        All ranks must call this method.
        """
        async with AllGatherManager(
            self.context, self.comm, self.collective_id
        ) as gather:
            with gather.inserting() as inserter:
                first = await self._read_prefix()
                if first is None:
                    first = await run_with_reservation(
                        self.context, self.ir_context, 1, self._empty_start
                    )
                await inserter.insert(0, first)
            gathered = await gather.extract_chunks(ordered=True)
        if len(gathered) != self.comm.nranks:
            raise RuntimeError("A rank did not provide an as-of join start key")
        self.ranks = tuple(
            rank for rank, chunk in enumerate(gathered) if chunk.shape[0]
        )
        destinations = tuple(rank for rank in self.ranks if rank != self.comm.rank)
        self.sources = (
            tuple(rank for rank in range(self.comm.nranks) if rank != self.comm.rank)
            if self.comm.rank in self.ranks
            else ()
        )
        self.exchange = SparseExchange(
            self.context,
            self.comm,
            self.collective_id,
            sources=self.sources,
            destinations=destinations,
        )
        if self.ranks:
            # Give each key column a distinct name, even if by and on overlap.
            self.starts = await concat_batch(
                [gathered[rank] for rank in self.ranks],
                self.context,
                {
                    f"key_{index}": self.ir.children[0].schema[name]
                    for index, name in enumerate(self.left_names)
                },
                self.ir_context,
            )

    async def left_chunks(self) -> AsyncGenerator[tuple[int, TableChunk]]:
        """Replay sampled left chunks, then read the rest on demand."""
        for msg in self.left_prefix:
            yield (
                msg.sequence_number,
                TableChunk.from_message(msg, br=self.context.br()),
            )
        while (msg := await self.ch_left.recv(self.context)) is not None:
            yield (
                msg.sequence_number,
                TableChunk.from_message(msg, br=self.context.br()),
            )

    def _positions(self, chunk: AvailableTableChunk) -> tuple[list[int], list[int]]:
        """
        Find rank bounds in a right chunk as host positions.

        The chunk and rank starts must be valid on their recorded CUDA streams.
        This method joins those streams and synchronizes before returning.
        Call it from a worker thread.
        """
        assert self.starts is not None
        keys = plc.Table(
            [chunk.table_view().columns()[index] for index in self.right_indices]
        )
        with stream_ordered_after(
            self.ir_context.get_cuda_stream,
            upstreams=(chunk.stream, self.starts.stream),
        ) as stream:
            order = [plc.types.Order.ASCENDING] * len(self.right_indices)
            null_order = [plc.types.NullOrder.BEFORE] * len(self.right_indices)
            return search_bound_positions(
                keys, self.starts.table_view(), order, null_order, stream
            )

    def _last_by_group(self, frame: DataFrame) -> DataFrame:
        """Keep the final right row for each group in source order."""
        last = plc.stream_compaction.stable_distinct(
            frame.table,
            list(self.right_by_indices),
            plc.stream_compaction.DuplicateKeepOption.KEEP_LAST,
            plc.types.NullEquality.EQUAL,
            plc.types.NanEquality.ALL_EQUAL,
            frame.stream,
        )
        return DataFrame.from_table(
            last, frame.column_names, frame.dtypes, stream=frame.stream
        )

    def _extend_predecessor(
        self,
        previous: DataFrame | None,
        chunk: AvailableTableChunk,
        start: int,
        stop: int,
    ) -> DataFrame:
        """Retain the right rows needed before the next rank start."""
        piece = plc.copying.slice(
            chunk.table_view(), [start, stop], stream=chunk.stream
        )[0]
        names = tuple(self.ir.children[1].schema)
        dtypes = tuple(self.ir.children[1].schema.values())
        current = DataFrame.from_table(piece, names, dtypes, stream=chunk.stream)
        if self.mode != "time" or not self.ir.right_by:
            last = current.slice((-1, 1)).table.copy(stream=current.stream)
            return DataFrame.from_table(last, names, dtypes, stream=current.stream)
        if (
            previous is not None
            and previous.num_rows + current.num_rows > CUDF_ROW_LIMIT
        ):
            current = self._last_by_group(current)
            if previous.num_rows + current.num_rows > CUDF_ROW_LIMIT:
                raise NotImplementedError(
                    "Streaming as-of join predecessor state exceeds the cuDF row limit"
                )
        combined = (
            current
            if previous is None
            else _concat(previous, current, context=self.ir_context)
        )
        return self._last_by_group(combined)

    def _predecessor_chunk(self, previous: DataFrame) -> TableChunk:
        """Copy retained rows before sending them to a left rank."""
        table = previous.table.copy(stream=previous.stream)
        return TableChunk.from_pylibcudf_table(
            table,
            previous.stream,
            exclusive_view=True,
            br=self.context.br(),
        )

    def _copy_slice(
        self, chunk: AvailableTableChunk, start: int, stop: int
    ) -> TableChunk:
        """Copy a right slice that this rank also needs locally."""
        table = plc.copying.slice(
            chunk.table_view(), [start, stop], stream=chunk.stream
        )[0].copy(stream=chunk.stream)
        return TableChunk.from_pylibcudf_table(
            table, chunk.stream, exclusive_view=True, br=self.context.br()
        )

    async def _send_predecessor(
        self,
        destination: int,
        predecessor: DataFrame | None,
        local: ChunkStore,
        exchange: SparseExchange,
    ) -> None:
        """Send the retained prefix state when a left rank starts."""
        if predecessor is not None:
            candidate = await run_with_reservation(
                self.context,
                self.ir_context,
                predecessor._size_bytes,
                self._predecessor_chunk,
                predecessor,
            )
            if destination == self.comm.rank:
                local.insert(Message(0, candidate))
            else:
                await exchange.insert_chunk(destination, candidate)

    async def _retain_predecessor(
        self,
        previous: DataFrame | None,
        chunk: AvailableTableChunk,
        start: int,
        stop: int,
    ) -> DataFrame | None:
        """Accumulate right rows before the next left-rank start."""
        if start == stop:
            return previous
        # Estimate the selected slice before it is materialized.
        row_size = max(
            1, (chunk.data_alloc_size() + chunk.shape[0] - 1) // chunk.shape[0]
        )
        if self.mode == "time" and self.ir.right_by:
            # The concatenation and distinct output can coexist with input state.
            size = 2 * (
                row_size * (stop - start)
                + (previous._size_bytes if previous is not None else 0)
            )
        else:
            size = row_size
        return await run_with_reservation(
            self.context,
            self.ir_context,
            size,
            self._extend_predecessor,
            previous,
            chunk,
            start,
            stop,
        )

    async def _route_chunk(
        self,
        chunk: AvailableTableChunk,
        predecessor: DataFrame | None,
        sent: set[int],
        local: ChunkStore,
        exchange: SparseExchange,
    ) -> DataFrame | None:
        """Send predecessor snapshots and right slices for one chunk."""
        lower, upper = await run_with_reservation(
            self.context,
            self.ir_context,
            8 * len(self.ranks),
            self._positions,
            chunk,
        )
        cursor = 0
        for index, rank in enumerate(self.ranks):
            if rank in sent:
                continue
            stop = lower[index]
            if stop == chunk.shape[0]:
                break
            predecessor = await self._retain_predecessor(
                predecessor, chunk, cursor, stop
            )
            await self._send_predecessor(rank, predecessor, local, exchange)
            sent.add(rank)
            cursor = stop
        if len(sent) < len(self.ranks):
            predecessor = await self._retain_predecessor(
                predecessor, chunk, cursor, chunk.shape[0]
            )

        routes = []
        local_slice = None
        for index, rank in enumerate(self.ranks):
            first = lower[index]
            last = upper[index + 1] if index + 1 < len(self.ranks) else chunk.shape[0]
            if first >= last:
                continue
            if rank == self.comm.rank:
                local_slice = (first, last)
            else:
                routes.append(SliceRoute(rank, first, last))
        await exchange.insert_slices(chunk, routes)
        if local_slice is not None:
            first, last = local_slice
            piece = (
                chunk
                if first == 0 and last == chunk.shape[0]
                else await run_with_reservation(
                    self.context,
                    self.ir_context,
                    chunk.data_alloc_size(),
                    self._copy_slice,
                    chunk,
                    first,
                    last,
                )
            )
            local.insert(Message(0, piece))
        return predecessor if len(sent) < len(self.ranks) else None

    async def _insert_right(self, local: ChunkStore, exchange: SparseExchange) -> None:
        """Route right input and release temporary tables before extraction."""
        predecessor: DataFrame | None = None
        sent: set[int] = set()
        while (msg := await self.ch_right.recv(self.context)) is not None:
            if self.starts is None:
                continue
            chunk = await _non_null_right_chunk(
                self.context,
                self.ir_context,
                TableChunk.from_message(msg, br=self.context.br()),
                self.right_time_index,
            )
            if chunk is None:
                continue
            predecessor = await self._route_chunk(
                chunk, predecessor, sent, local, exchange
            )
            del chunk
        for rank in self.ranks:
            if rank not in sent:
                await self._send_predecessor(rank, predecessor, local, exchange)

    async def right_chunks(self) -> AsyncGenerator[TableChunk]:
        """Yield exchanged predecessor and right-row chunks in source-rank order."""
        exchange = self.exchange
        assert exchange is not None
        local = ChunkStore(self.context)
        try:
            async with exchange:
                await self._insert_right(local, exchange)
                await exchange.finish()
                for rank in range(self.comm.nranks):
                    if rank == self.comm.rank:
                        chunks = local
                    elif rank in self.sources:
                        chunks = exchange.extract(rank)
                    else:
                        continue
                    try:
                        for item in chunks:
                            yield TableChunk.from_message(item, br=self.context.br())
                    finally:
                        chunks.clear()
        finally:
            local.clear()
