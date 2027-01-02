# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shuffle logic for the RapidsMPF streaming runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pylibcudf as plc
import pylibcudf.partitioning
from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    HashScheme,
    Partitioning,
)
from cudf_streaming.partition_utils import (
    partition_and_pack_cost as py_partition_and_pack_cost,
    split_and_pack as py_split_and_pack,
    split_and_pack_cost as py_split_and_pack_cost,
    unpack_and_concat as py_unpack_and_concat,
    unpack_and_concat_cost as py_unpack_and_concat_cost,
)
from cudf_streaming.table_chunk import (
    TableChunk,
    make_table_chunks_available_or_wait,
)
from rapidsmpf.communicator.single import new_communicator as single_comm
from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.memory.memory_reservation import opaque_memory_usage
from rapidsmpf.shuffler import PartitionAssignment
from rapidsmpf.streaming.coll.shuffler import ShufflerAsync
from rapidsmpf.streaming.core.actor import define_actor
from rapidsmpf.streaming.core.context import Context
from rapidsmpf.streaming.core.memory_reserve_or_wait import reserve_memory
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame
from cudf_polars.dsl.expr import Col
from cudf_polars.dsl.traversal import traversal
from cudf_polars.dsl.utils.naming import names_to_indices
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import shutdown_on_error
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    _is_already_partitioned,
    recv_metadata,
    send_metadata,
)
from cudf_polars.streaming.shuffle import Shuffle
from cudf_polars.utils.cuda_stream import stream_ordered_after

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType

    from cudf_streaming.table_chunk import AvailableTableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.packed_data import PackedData
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.streaming.core.channel import Channel
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.dsl.expr import NamedExpr
    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.core import SubNetGenerator
    from cudf_polars.typing import Schema


class ShuffleManager:
    """
    ShufflerAsync manager.

    Use as an async context manager, which releases the shuffler on exit.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    num_partitions
        The number of partitions to shuffle into.
    collective_id
        The collective ID.
    partition_assignment, optional
        How to assign partition IDs to ranks: ROUND_ROBIN (default) or
        CONTIGUOUS. Use CONTIGUOUS for sort so each rank gets adjacent
        partition IDs and concatenation order matches global order.
    """

    class Inserter:
        """
        Context manager for the insert phase of a shuffle operation.

        Obtained via :meth:`ShuffleManager.inserting`. On exit, signals
        the end of insertion to all ranks by calling ``insert_finished()``.

        :meth:`insert_hash` and :meth:`insert_hash_keys` release the chunk
        they are given, so it must not be used afterwards. :meth:`insert_split`
        and :meth:`insert_index` leave the chunk to the caller.

        Parameters
        ----------
        manager
            The shuffle manager to insert into.
        """

        def __init__(self, manager: ShuffleManager):
            self._manager = manager

        async def insert_hash(
            self, chunk: AvailableTableChunk, columns_to_hash: tuple[int, ...]
        ) -> None:
            """
            Partition chunk by hash and insert into the shuffler.

            The chunk is reordered by partition with ``hash_partition`` and then
            released, which frees the device memory it owns. The reordered table
            is then packed and inserted.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
            columns_to_hash
                Indices of the columns of ``chunk`` to hash.

            Warnings
            --------
            The chunk is released by this call, so neither it nor any table
            returned by its ``table_view()`` may be used afterwards.
            """
            br = self._manager.context.br()
            stream = chunk.stream
            # The reorder and the pack each allocate the chunk's packed size.
            # Releasing the chunk in between frees the memory the pack needs,
            # so they are reserved one at a time.
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(chunk.table_view(), stream, br),
                # The chunk's data moves into the reordered table,
                # so nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            with opaque_memory_usage(reservation):
                partitioned_table, offsets = plc.partitioning.hash_partition(
                    chunk.table_view(),
                    list(columns_to_hash),
                    self._manager.num_partitions,
                    stream=stream,
                    mr=br.device_mr,
                )
            chunk.release()
            await self._insert_partitioned(partitioned_table, offsets, stream)

        async def insert_hash_keys(
            self,
            chunk: AvailableTableChunk,
            keys: tuple[NamedExpr, ...],
            schema: Schema,
        ) -> None:
            """
            Partition chunk by hash of ``keys`` evaluated over it, and insert.

            The keys are evaluated over the chunk into a key table, and the
            chunk is reordered by partition with ``hash_partition``. The key
            table and the chunk are then released, which frees the device
            memory they own. The reordered table is then packed and inserted.

            Parameters
            ----------
            chunk
                The chunk to partition. Must be available in device memory.
            keys
                The expressions to hash, evaluated over ``chunk``.
            schema
                The schema of ``chunk``.

            Warnings
            --------
            The chunk is released by this call, so neither it nor any table
            returned by its ``table_view()`` may be used afterwards.
            """
            br = self._manager.context.br()
            stream = chunk.stream
            # Three allocations of the chunk's packed size: the key table, the
            # reorder, then the pack. The pack is reserved after the chunk and
            # the key table are released.
            #
            # Charging the key table a whole chunk is an approximation, not a
            # bound. A key expression that expands its input evaluates to more
            # than the chunk's packed size and under-reserves.
            chunk_nbytes = py_split_and_pack_cost(chunk.table_view(), stream, br)
            reservation = await reserve_memory(
                self._manager.context,
                2 * chunk_nbytes,
                # The chunk's data moves into the reordered table and the key
                # table is freed.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            with opaque_memory_usage(reservation.split(chunk_nbytes)):
                key_table = _evaluate_key_table(chunk, keys, schema)
            with opaque_memory_usage(reservation):
                partitioned_table, offsets = plc.partitioning.hash_partition(
                    chunk.table_view(),
                    key_table,
                    self._manager.num_partitions,
                    stream=stream,
                    mr=br.device_mr,
                )
            del key_table
            chunk.release()
            await self._insert_partitioned(partitioned_table, offsets, stream)

        async def _insert_partitioned(
            self, partitioned_table: plc.Table, offsets: list[int], stream: Stream
        ) -> None:
            """
            Pack a table reordered by partition and insert it into the shuffler.

            Reserves the device memory of the pack before packing.

            Parameters
            ----------
            partitioned_table
                The table, with the rows of each partition contiguous.
            offsets
                The ``num_partitions + 1`` row offsets of the partitions in
                ``partitioned_table``, as returned by ``hash_partition``.
            stream
                CUDA stream on which ``partitioned_table`` was created and on
                which the pack runs.
            """
            br = self._manager.context.br()
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(partitioned_table, stream, br),
                # The reordered table moves into shuffler-owned packed buffers.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            self._manager.shuffler.insert(
                py_split_and_pack(
                    table=partitioned_table,
                    splits=list(offsets[1:-1]),
                    stream=stream,
                    br=br,
                    reservation=reservation,
                )
            )

        async def insert_split(
            self, chunk: AvailableTableChunk, splits: list[int]
        ) -> None:
            """Split chunk at the given indices and insert into the shuffler."""
            br = self._manager.context.br()
            reservation = await reserve_memory(
                self._manager.context,
                py_split_and_pack_cost(chunk.table_view(), chunk.stream, br),
                # The chunk's data moves into shuffler-owned packed buffers,
                # nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            self._manager.shuffler.insert(
                py_split_and_pack(
                    table=chunk.table_view(),
                    splits=splits,
                    stream=chunk.stream,
                    br=br,
                    reservation=reservation,
                )
            )

        async def insert_index(
            self,
            chunk: AvailableTableChunk,
            partition_map: AvailableTableChunk,
            *,
            ir_context: IRExecutionContext,
        ) -> None:
            """
            Partition chunk by a separate single-column partition-map and insert.

            Parameters
            ----------
            chunk
                The payload chunk to partition. Its schema is preserved
                unchanged in the shuffler output.
            partition_map
                Single-column ``TableChunk`` whose integer values give the
                target partition ID for each row. Must be row-aligned with
                ``chunk``.
            ir_context
                The IR execution context.
            """
            br = self._manager.context.br()
            # This covers the reorder plus the pack.
            reservation = await reserve_memory(
                self._manager.context,
                py_partition_and_pack_cost(chunk.table_view(), chunk.stream, br),
                # The chunk's data moves into shuffler-owned packed buffers,
                # nothing lasting is added.
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            reorder_nbytes = py_split_and_pack_cost(
                chunk.table_view(), chunk.stream, br
            )
            with stream_ordered_after(
                ir_context.get_cuda_stream,
                upstreams=(chunk.stream, partition_map.stream),
            ) as stream:
                partition_map_col = partition_map.table_view().columns()[0]
                with opaque_memory_usage(reservation.split(reorder_nbytes)):
                    reordered, offsets = plc.partitioning.partition(
                        chunk.table_view(),
                        partition_map_col,
                        self._manager.num_partitions,
                        stream=stream,
                        mr=br.device_mr,
                    )
                self._manager.shuffler.insert(
                    py_split_and_pack(
                        table=reordered,
                        splits=list(offsets[1:-1]),
                        stream=stream,
                        br=br,
                        reservation=reservation,
                    )
                )

        async def __aenter__(self) -> ShuffleManager.Inserter:
            """Enter the context manager."""
            return self

        async def __aexit__(self, *args: object) -> None:
            """Exit the context manager, calling ``insert_finished()``."""
            await self._manager.shuffler.insert_finished()

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        num_partitions: int,
        collective_id: int,
        *,
        partition_assignment: PartitionAssignment = PartitionAssignment.ROUND_ROBIN,
        reservation_context: ReservationContext | None,
    ):
        self.context = context
        self.comm = comm
        self.num_partitions = num_partitions
        self.collective_id = collective_id
        self.reservation_context = reservation_context
        self.shuffler = ShufflerAsync(
            context,
            comm,
            collective_id,
            num_partitions,
            partition_assignment=partition_assignment,
            reservation_context=self.reservation_context,
        )

    async def __aenter__(self) -> ShuffleManager:
        """Enter the context manager."""
        await self.shuffler.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing the shuffler."""
        await self.shuffler.__aexit__(exc_type, exc, tb)

    def inserting(self) -> ShuffleManager.Inserter:
        """Return a context manager for the insert phase."""
        return ShuffleManager.Inserter(self)

    def local_partitions(self) -> list[int]:
        """Get the local partition IDs for this rank."""
        return self.shuffler.local_partitions()

    async def extract_chunk(self, partition_id: int, stream: Stream) -> plc.Table:
        """
        Extract a chunk from the ShuffleManager.

        Parameters
        ----------
        partition_id
            The partition ID of the chunk to extract.
        stream
            The stream to use for chunk extraction.

        Returns
        -------
        The extracted table.
        """
        partitions = self.shuffler.extract(partition_id)
        reservation = await reserve_memory(
            self.context,
            py_unpack_and_concat_cost(partitions),
            # Representation change: the packed input is consumed as the
            # unpacked table is produced, at roughly the same size.
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        return py_unpack_and_concat(
            partitions=partitions,
            stream=stream,
            br=self.context.br(),
            reservation=reservation,
        )

    def extract_pieces(self, partition_id: int) -> list[PackedData]:
        """
        Extract raw packed items for a partition without unpacking.

        Parameters
        ----------
        partition_id
            The partition ID to extract.

        Returns
        -------
        list[PackedData]
            Raw packed items for the partition.
        """
        return self.shuffler.extract(partition_id)


class LocalRepartitioner:
    """
    Local re-partitioner that wraps a completed :class:`ShuffleManager`.

    Use as an async context manager, which releases the local shuffle on exit.
    The wrapped :class:`ShuffleManager` must stay open until then.

    Parameters
    ----------
    shuffle
        Completed inter-rank :class:`ShuffleManager` (insertion phase done).
        The repartitioner consumes whatever local partitions this rank owns.
    local_count
        Number of local output partitions to produce.
    """

    def __init__(self, shuffle: ShuffleManager, local_count: int) -> None:
        self._global_shuffle = shuffle
        self._br = shuffle.context.br()
        options = Options(get_environment_variables())
        local_comm = single_comm(options, shuffle.comm.progress_thread)
        self._local_ctx = Context(local_comm.logger, self._br, options)
        self._local_shuffle = ShuffleManager(
            self._local_ctx,
            local_comm,
            local_count,
            shuffle.collective_id,
            reservation_context=shuffle.reservation_context,
        )

    async def __aenter__(self) -> LocalRepartitioner:
        """Enter the context manager."""
        await self._local_shuffle.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing the local shuffle."""
        try:
            await self._local_shuffle.__aexit__(exc_type, exc, tb)
        finally:
            # Must happen on the thread that created the Context. If an
            # exception's traceback keeps it alive, it may otherwise be freed
            # on another thread, which aborts the process.
            self._local_ctx.shutdown()

    def _iter_pieces(self) -> Iterator[Any]:
        for partition_id in self._global_shuffle.local_partitions():
            yield from self._global_shuffle.extract_pieces(partition_id)

    async def _unpack_table(self, piece: Any, stream: Stream) -> plc.Table | None:
        # TODO: batch pieces up to target_partition_size before unpacking
        pieces = [piece]
        reservation = await reserve_memory(
            self._global_shuffle.context,
            py_unpack_and_concat_cost(pieces),
            # Representation change: the packed input is consumed as the
            # unpacked table is produced, at roughly the same size.
            net_memory_delta=0,
            reservation_context=self._global_shuffle.reservation_context,
        )
        table = py_unpack_and_concat(
            pieces,
            stream=stream,
            br=self._br,
            reservation=reservation,
        )
        return None if table.num_rows() == 0 else table

    async def repartition_by_hash(
        self, *, columns_to_hash: tuple[int, ...], stream: Stream
    ) -> None:
        """
        Re-partition items by hash of the given columns.

        Parameters
        ----------
        columns_to_hash
            Tuple of column indices to use for hashing.
        stream
            CUDA stream for the unpack operation.
        """
        async with self._local_shuffle.inserting() as inserter:
            for piece in self._iter_pieces():
                table = await self._unpack_table(piece, stream)
                if table is not None:
                    chunk = TableChunk.from_pylibcudf_table(
                        table, stream, exclusive_view=True, br=self._br
                    )
                    del table
                    await inserter.insert_hash(chunk, columns_to_hash)
                    del chunk

    async def repartition_by_index(
        self,
        *,
        partition_col: int,
        stream: Stream,
        ir_context: IRExecutionContext,
        drop_partition_col: bool = True,
    ) -> None:
        """
        Re-partition items by a pre-computed integer column in the received data.

        Parameters
        ----------
        partition_col
            Index of the integer column whose values give the target
            local partition ID for each row.
        stream
            CUDA stream for the unpack operation.
        ir_context
            The IR execution context that provides the stream for the
            reorder in ``insert_index``.
        drop_partition_col
            If ``True`` (default), the partition column is stripped from the
            payload before inserting. If ``False``, it is kept in the output.
        """
        async with self._local_shuffle.inserting() as inserter:
            for piece in self._iter_pieces():
                table = await self._unpack_table(piece, stream)
                if table is None:
                    continue
                cols = table.columns()
                payload = TableChunk.from_pylibcudf_table(
                    plc.Table(
                        [
                            c
                            for i, c in enumerate(cols)
                            if not drop_partition_col or i != partition_col
                        ]
                    ),
                    stream,
                    exclusive_view=False,
                    br=self._br,
                )
                partition_map = TableChunk.from_pylibcudf_table(
                    plc.Table([cols[partition_col]]),
                    stream,
                    exclusive_view=False,
                    br=self._br,
                )
                await inserter.insert_index(
                    payload, partition_map, ir_context=ir_context
                )
                del cols, table, payload, partition_map

    def local_partitions(self) -> list[int]:
        """Return the local partition IDs."""
        return self._local_shuffle.local_partitions()

    async def extract_chunk(self, partition_id: int, stream: Stream) -> plc.Table:
        """
        Extract the table for *partition_id* from the local shuffle.

        Parameters
        ----------
        partition_id
            The local partition to extract.
        stream
            CUDA stream for the unpack operation.
        """
        return await self._local_shuffle.extract_chunk(partition_id, stream)


def _key_column_indices(
    keys: tuple[NamedExpr, ...], schema: Schema
) -> tuple[int, ...] | None:
    """Return column indices for simple column keys, or None for expressions."""
    names: list[str] = []
    for key in keys:
        if not isinstance(key.value, Col):
            return None
        names.append(key.value.name)
    return names_to_indices(names, schema)


def _ensure_pointwise_keys(keys: tuple[NamedExpr, ...]) -> None:
    if not all(expr.is_pointwise for expr in traversal([key.value for key in keys])):
        raise NotImplementedError("Shuffle requires pointwise key expressions.")


def _evaluate_key_table(
    chunk: AvailableTableChunk, keys: tuple[NamedExpr, ...], schema: Schema
) -> plc.Table:
    df = DataFrame.from_table(
        chunk.table_view(),
        list(schema.keys()),
        list(schema.values()),
        chunk.stream,
    )
    return plc.Table([key.evaluate(df).obj for key in keys])


async def _global_shuffle(
    context: Context,
    comm: Communicator,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    keys_to_hash: tuple[NamedExpr, ...],
    input_schema: Schema,
    num_partitions: int,
    collective_id: int,
) -> None:
    """
    Global shuffle implementation.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    ir_context
        The execution context for the IR node.
    ch_out
        Output Channel[TableChunk] with metadata and data channels.
    ch_in
        Input Channel[TableChunk] with metadata and data channels.
    keys_to_hash
        Tuple of expressions to use for hashing.
    input_schema
        Schema of incoming chunks used to evaluate ``keys_to_hash``.
    num_partitions
        Number of partitions to shuffle into.
    collective_id
        The collective ID.
    """
    _ensure_pointwise_keys(keys_to_hash)
    columns_to_hash = _key_column_indices(keys_to_hash, input_schema)
    metadata_in = await recv_metadata(ch_in, context)
    reservation_context = ir_context.channel_reservation_context()

    # Check if we can skip the shuffle (already partitioned correctly)
    if columns_to_hash is not None and _is_already_partitioned(
        metadata_in, columns_to_hash, num_partitions, comm.nranks
    ):
        # Forward metadata and data unchanged
        await send_metadata(ch_out, context, metadata_in)
        while (msg := await ch_in.recv(context)) is not None:
            await ch_out.send(context, msg, reservation_context=reservation_context)
        await ch_out.drain(context)
        return

    # Normal shuffle path
    output_metadata = ChannelMetadata(
        local_count=max(1, num_partitions // comm.nranks),
        partitioning=(
            Partitioning(
                inter_rank=HashScheme(columns_to_hash, num_partitions),
                local="inherit",
            )
            if columns_to_hash is not None
            else None
        ),
    )
    await send_metadata(ch_out, context, output_metadata)

    # When input is duplicated, only rank 0 should contribute data.
    # Other ranks still participate in the shuffle protocol.
    skip_insert = metadata_in.duplicated and comm.rank != 0

    async with ShuffleManager(
        context,
        comm,
        num_partitions,
        collective_id,
        reservation_context=ir_context.maybe_reservation_context(
            ReservationSite.GLOBAL_SHUFFLE
        ),
    ) as shuffle:
        async with shuffle.inserting() as inserter:
            while (msg := await ch_in.recv(context)) is not None:
                if not skip_insert:
                    chunk, _ = await make_table_chunks_available_or_wait(
                        context,
                        TableChunk.from_message(msg, br=context.br()),
                        reserve_extra=0,
                        net_memory_delta=0,
                        reservation_context=ir_context.maybe_reservation_context(
                            ReservationSite.GLOBAL_SHUFFLE_INPUT
                        ),
                    )
                    if columns_to_hash is None:
                        await inserter.insert_hash_keys(
                            chunk, keys_to_hash, input_schema
                        )
                    else:
                        await inserter.insert_hash(
                            chunk,
                            columns_to_hash,
                        )

        for partition_id in shuffle.local_partitions():
            stream = ir_context.get_cuda_stream()
            await ch_out.send(
                context,
                Message(
                    partition_id,
                    TableChunk.from_pylibcudf_table(
                        table=await shuffle.extract_chunk(partition_id, stream),
                        stream=stream,
                        exclusive_view=True,
                        br=context.br(),
                    ),
                ),
                reservation_context=reservation_context,
            )

    await ch_out.drain(context)


@define_actor()
async def shuffle_actor(
    context: Context,
    comm: Communicator,
    ir_context: IRExecutionContext,
    ch_in: Channel[TableChunk],
    ch_out: Channel[TableChunk],
    keys_to_hash: tuple[NamedExpr, ...],
    input_schema: Schema,
    num_partitions: int,
    collective_id: int,
) -> None:
    """
    Global shuffle actor.

    Hash-partition input rows and exchange partitions across ranks.

    Parameters
    ----------
    context
        The rapidsmpf context.
    comm
        The communicator.
    ir_context
        The execution context for the IR node.
    ch_in
        Input Channel[TableChunk] with metadata and data channels.
    ch_out
        Output Channel[TableChunk] with metadata and data channels.
    keys_to_hash
        Tuple of expressions to use for hashing.
    input_schema
        Schema of incoming chunks used to evaluate ``keys_to_hash``.
    num_partitions
        Number of partitions to shuffle into.
    collective_id
        The collective ID.
    """
    async with shutdown_on_error(
        context,
        chs_in=(ch_in,),
        chs_out=(ch_out,),
        ir_context=ir_context,
    ) as actor_scope:
        ir_context = actor_scope.require_ir_context()
        await _global_shuffle(
            context,
            comm,
            ir_context,
            ch_out,
            ch_in,
            keys_to_hash,
            input_schema,
            num_partitions,
            collective_id,
        )


@generate_ir_sub_network.register(Shuffle)
def _(
    ir: Shuffle, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    # Local shuffle operation.

    # Process children
    (child,) = ir.children
    nodes, channels = rec(child)

    _ensure_pointwise_keys(ir.keys)

    context = rec.state["context"]
    num_partitions = rec.state["partition_info"][ir].count

    # Look up the reserved collective ID for this operation
    collective_id = rec.state["collective_id_map"][ir][0]

    # Create output ChannelManager
    channels[ir] = ChannelManager(rec.state["context"])
    ir_context = ir_context_for_node(rec, ir)

    nodes[ir] = [
        shuffle_actor(
            context,
            rec.state["comm"],
            ir_context,
            ch_in=channels[child].reserve_output_slot(),
            ch_out=channels[ir].reserve_input_slot(),
            keys_to_hash=ir.keys,
            input_schema=child.schema,
            num_partitions=num_partitions,
            collective_id=collective_id,
        )
    ]

    return nodes, channels
