# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AllGather logic for the RapidsMPF streaming runtime."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cudf_streaming.partition_utils import unpack_and_concat, unpack_and_concat_cost
from cudf_streaming.table_chunk import TableChunk, make_table_chunks_available_or_wait
from rapidsmpf.streaming.coll.allgather import AllGather
from rapidsmpf.streaming.core.memory_reserve_or_wait import reserve_memory

if TYPE_CHECKING:
    from types import TracebackType

    import pylibcudf as plc
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.streaming.core.context import Context
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.dsl.ir import IRExecutionContext


class AllGatherManager:
    """
    AllGather manager.

    Use as an async context manager, which releases the AllGather on exit.

    Parameters
    ----------
    context: Context
        The streaming context.
    comm: Communicator
        The communicator.
    op_id: int
        Pre-allocated operation ID for this operation.
    """

    class Inserter:
        """
        Context manager for the insert phase of an AllGather operation.

        Obtained via :meth:`AllGatherManager.inserting`. On exit, signals
        the end of insertion to all ranks by calling ``insert_finished()``.

        Parameters
        ----------
        manager: AllGatherManager
            The AllGather manager to insert into.
        """

        def __init__(self, manager: AllGatherManager):
            self._manager = manager

        async def insert(self, sequence_number: int, chunk: TableChunk) -> None:
            """
            Insert a chunk into the AllGather.

            Parameters
            ----------
            sequence_number: int
                The sequence number of the chunk to insert.
            chunk: TableChunk
                The table chunk to insert. Need not be GPU-resident; if spilled,
                it will be made available internally.
            """
            # The chunk's data moves into AllGather-owned packed buffers, so
            # nothing lasting is added. into_packed_data() packs the chunk
            # unless it already arrived packed, hence the extra.
            chunk, extra = await make_table_chunks_available_or_wait(
                self._manager.context,
                chunk,
                reserve_extra=chunk.into_packed_data_cost(),
                net_memory_delta=0,
                reservation_context=self._manager.reservation_context,
            )
            self._manager.allgather.insert(
                sequence_number, chunk.into_packed_data(extra)
            )

        def __enter__(self) -> AllGatherManager.Inserter:
            """Enter the context manager."""
            return self

        def __exit__(self, *args: object) -> None:
            """Exit the context manager, calling ``insert_finished()``."""
            self._manager.allgather.insert_finished()

    def __init__(
        self,
        context: Context,
        comm: Communicator,
        op_id: int,
        *,
        reservation_context: ReservationContext | None = None,
    ):
        self.context = context
        self.reservation_context = reservation_context
        self.allgather = AllGather(
            self.context, comm, op_id, reservation_context=self.reservation_context
        )

    async def __aenter__(self) -> AllGatherManager:
        """Enter the context manager."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the context manager, releasing the AllGather."""
        try:
            await self.allgather.aclose()
        except RuntimeError:
            if exc_type is None:
                raise

    def inserting(self) -> AllGatherManager.Inserter:
        """Return a context manager for the insert phase."""
        return AllGatherManager.Inserter(self)

    async def extract_chunks(self, *, ordered: bool = True) -> list[TableChunk]:
        """Extract packed chunks, which callers can register for spilling."""
        partitions = await self.allgather.extract_all(self.context, ordered=ordered)
        return [
            TableChunk.from_packed_data(partition, self.context.br())
            for partition in partitions
        ]

    async def extract_concatenated(
        self, stream: Stream, *, ordered: bool = True, ir_context: IRExecutionContext
    ) -> plc.Table:
        """
        Extract the concatenated result.

        Parameters
        ----------
        stream: Stream
            The stream to use for chunk extraction.
        ordered: bool
            Whether to extract the data in ordered or unordered fashion.
        ir_context
            Execution context to offload concatenation.

        Returns
        -------
        The concatenated AllGather result.
        """
        partitions = await self.allgather.extract_all(ordered=ordered)
        # The cost covers the concatenated output plus moving any
        # host-resident partitions to device. The packed inputs stay live
        # until the concat finishes and are released after, so the net
        # change is about zero.
        reservation = await reserve_memory(
            self.context,
            unpack_and_concat_cost(partitions),
            net_memory_delta=0,
            reservation_context=self.reservation_context,
        )
        return await ir_context.to_thread(
            unpack_and_concat,
            partitions=partitions,
            stream=stream,
            br=self.context.br(),
            reservation=reservation,
        )
