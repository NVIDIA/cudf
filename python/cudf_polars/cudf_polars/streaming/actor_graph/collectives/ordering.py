# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordering metadata and boundary-based stream adjustment utilities."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

import pylibcudf as plc
from cudf_streaming.channel_metadata import (
    ChannelMetadata,
    OrderScheme,
    Ordering,
    Partitioning,
    RowOrdering,
    RowOrderingScope,
)
from cudf_streaming.partition_utils import (
    packed_data_from_cudf_packed_columns,
    split_and_pack_cost,
    unpack_and_concat,
    unpack_and_concat_cost,
)
from cudf_streaming.table_chunk import (
    TableChunk,
    make_table_chunks_available_or_wait,
)
from pylibcudf.contiguous_split import pack
from rapidsmpf.memory.memory_reservation import opaque_memory_usage
from rapidsmpf.streaming.coll.sparse_alltoall import SparseAlltoall
from rapidsmpf.streaming.core.memory_reserve_or_wait import reserve_memory
from rapidsmpf.streaming.core.message import Message

from cudf_polars.containers import DataFrame, DataType
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.collectives.allgather import AllGatherManager
from cudf_polars.streaming.actor_graph.partitioning import add_row_ordering
from cudf_polars.streaming.actor_graph.utils import (
    ChunkStore,
    concat_batch,
    empty_table_chunk,
    recv_metadata,
    send_metadata,
    shutdown_channels_on_error,
)
from cudf_polars.streaming.utils import partition_owner, partition_range
from cudf_polars.utils.cuda_stream import stream_ordered_after
from cudf_polars.utils.dtypes import make_empty_column

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cudf_streaming.channel_metadata import OrderKey
    from cudf_streaming.table_chunk import AvailableTableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.buffer_resource import BufferResource
    from rapidsmpf.memory.packed_data import PackedData
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context
    from rmm.pylibrmm.stream import Stream

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.utils import PartitionRange


_PID_DTYPE = DataType(pl.Int32())


@dataclass(frozen=True)
class OrderSchemePartitioningResult:
    """OrderScheme partitioning and buffered chunks consumed to derive it."""

    partitioning: Partitioning | None
    """The extracted partitioning, or ``None`` if extraction was not possible."""
    chunks: ChunkStore
    """The consumed chunks, stored in replay order."""


def _extract_boundaries_from_endpoint_rows(
    endpoint_key_rows: plc.Table,
    num_partitions: int,
    stream: Stream,
) -> tuple[plc.Table, bool]:
    """
    Extract boundaries from alternating partition endpoint rows.

    Parameters
    ----------
    endpoint_key_rows
        The table containing key-column rows ordered as
        ``[start0, end0, start1, end1, ...]``.
    num_partitions
        The number of partitions.
    stream
        The CUDA stream to use for the operation.

    Returns
    -------
    The boundaries table and whether they are strict.
    """
    # Boundaries are the last endpoint of all partitions except the last.
    # Strictness compares each partition end with the following partition start.
    previous_partition_ends = plc.concatenate.concatenate(
        plc.copying.slice(
            endpoint_key_rows, list(range(1, 2 * num_partitions - 1)), stream=stream
        ),
        stream=stream,
    )
    next_partition_starts = plc.concatenate.concatenate(
        plc.copying.slice(
            endpoint_key_rows, list(range(2, 2 * num_partitions)), stream=stream
        ),
        stream=stream,
    )

    # Single-kernel row-equality check across all key columns using AST
    num_cols = previous_partition_ends.num_columns()
    combined = plc.Table(
        list(previous_partition_ends.columns()) + list(next_partition_starts.columns())
    )
    eq_exprs = [
        plc.expressions.Operation(
            plc.expressions.ASTOperator.NULL_EQUAL,
            plc.expressions.ColumnReference(j),
            plc.expressions.ColumnReference(num_cols + j),
        )
        for j in range(num_cols)
    ]
    row_eq_expr = eq_exprs[0]
    for expr in eq_exprs[1:]:
        row_eq_expr = plc.expressions.Operation(
            plc.expressions.ASTOperator.NULL_LOGICAL_AND,
            row_eq_expr,
            expr,
        )
    row_eq_col = plc.transform.compute_column(combined, row_eq_expr, stream=stream)
    strict = not plc.reduce.reduce(
        row_eq_col,
        plc.aggregation.any(),
        plc.DataType(plc.TypeId.BOOL8),
        stream=stream,
    ).to_py(stream=stream)
    return previous_partition_ends, strict


def _metadata_has_ordering(metadata: ChannelMetadata, keys: Sequence[OrderKey]) -> bool:
    """Return whether metadata already has compatible ordering."""
    if metadata.partitioning is None:
        return False
    scheme = metadata.partitioning.inter_rank
    keys = tuple(keys)
    # Exact metadata is always useful. Prefix metadata is only enough for a
    # longer ordering when its boundaries are strict.
    return isinstance(scheme, OrderScheme) and any(
        (
            len(ordering.keys) == len(keys)
            or (ordering.strict_boundaries and len(ordering.keys) < len(keys))
        )
        and tuple(ordering.keys) == keys[: len(ordering.keys)]
        for ordering in scheme.orderings
    )


def _with_extracted_ordering(
    metadata: ChannelMetadata, partitioning: Partitioning | None
) -> ChannelMetadata:
    """Return metadata with extracted ordering when extraction succeeded."""
    if partitioning is None:
        return metadata

    existing = metadata.partitioning
    assert existing is not None
    orderings: list[Ordering] = []
    if isinstance(existing.inter_rank, OrderScheme):
        orderings.extend(existing.inter_rank.orderings)

    scheme = partitioning.inter_rank
    if isinstance(scheme, OrderScheme):
        orderings.extend(scheme.orderings)

    return ChannelMetadata(
        local_count=metadata.local_count,
        partitioning=Partitioning(
            OrderScheme(orderings),
            partitioning.local,
            row_orderings=existing.row_orderings,
        ),
        duplicated=metadata.duplicated,
    )


def _trivial_ordering_metadata(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    metadata: ChannelMetadata,
    keys: Sequence[OrderKey],
) -> ChannelMetadata | None:
    """Attach ordering without scanning data when the boundaries are trivial."""
    if comm.nranks != 1 or metadata.local_count > 1:
        return None

    partitioning = metadata.partitioning
    assert partitioning is not None
    existing_orderings: list[Ordering] = []
    if isinstance(partitioning.inter_rank, OrderScheme):
        existing_orderings = list(partitioning.inter_rank.orderings)

    dtypes = tuple(schema_ir.schema.values())
    stream = ir_context.get_cuda_stream()
    boundaries = TableChunk.from_pylibcudf_table(
        plc.Table(
            [make_empty_column(dtypes[key.column_index], stream) for key in keys]
        ),
        stream,
        exclusive_view=False,
        br=context.br(),
    )
    ordering = Ordering(keys, boundaries, strict_boundaries=True)
    return ChannelMetadata(
        local_count=metadata.local_count,
        partitioning=Partitioning(
            OrderScheme([*existing_orderings, ordering]),
            "inherit",
            row_orderings=partitioning.row_orderings,
        ),
        duplicated=metadata.duplicated,
    )


async def extract_orderscheme_partitioning(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    ch_in: Channel[TableChunk],
    order_keys: Sequence[OrderKey],
    collective_id: int,
) -> OrderSchemePartitioningResult:
    """
    Extract the partitioning metadata for a sorted channel.

    Parameters
    ----------
    context
        The RapidsMPF context.
    comm
        The RapidsMPF communicator.
    schema_ir
        The IR reference to use for the boundary table schema.
    ir_context
        The IR execution context.
    ch_in
        The channel to collect boundaries from.
    order_keys
        The order keys associated with the boundaries.
    collective_id
        The collective ID for the allgather.

    Returns
    -------
    A result containing a ``Partitioning`` whose ``inter_rank`` is an
    ``OrderScheme`` built from the observed boundaries and ``local`` is
    ``"inherit"``, or ``None`` if the channel contains insufficient data
    or the data is not globally sorted. The result also contains the
    consumed chunks in replay order.

    Notes
    -----
    This utility does not collect channel metadata, nor does
    it push any messages into an output channel. All data
    messages from the input channel are consumed.

    Boundaries are not collected for empty chunks.
    """
    # Collect the first and last row from each non-empty sorted chunk.
    key_indices = [key.column_index for key in order_keys]
    endpoint_rows: list[plc.Table] = []
    chunks = ChunkStore(
        context,
        reservation_context=ir_context.maybe_reservation_context(
            ReservationSite.CHUNK_STORE_INSERT
        ),
    )
    stream = ir_context.get_cuda_stream()
    row_indices = plc.Column.from_iterable_of_py(
        [0, -1],
        plc.DataType(plc.TypeId.INT32),
        stream=stream,
    )
    while (msg := await ch_in.recv(context)) is not None:
        chunk, _ = await make_table_chunks_available_or_wait(
            context,
            TableChunk.from_message(msg, br=context.br()),
            reserve_extra=0,
            net_memory_delta=0,
            reservation_context=ir_context.maybe_reservation_context(
                ReservationSite.ENDPOINTS_LOCAL
            ),
        )
        tbl = chunk.table_view()
        key_tbl = plc.Table([tbl.columns()[index] for index in key_indices])
        if key_tbl.num_rows() == 0:
            chunks.insert(Message(msg.sequence_number, chunk))
            continue
        with stream_ordered_after(lambda: stream, upstreams=(chunk.stream,)):
            endpoint_rows.append(
                plc.copying.gather(
                    key_tbl,
                    row_indices,
                    plc.copying.OutOfBoundsPolicy.DONT_CHECK,
                    stream=stream,
                )
            )
        chunks.insert(Message(msg.sequence_number, chunk))
    endpoint_table: plc.Table | None = (
        plc.concatenate.concatenate(endpoint_rows, stream=stream)
        if endpoint_rows
        else None
    )
    del endpoint_rows

    # Allgather endpoint rows across all ranks.
    if comm.nranks > 1:
        dtypes = tuple(schema_ir.schema.values())
        local_chunk = (
            TableChunk.from_pylibcudf_table(
                endpoint_table, stream, exclusive_view=True, br=context.br()
            )
            if endpoint_table is not None
            else TableChunk.from_pylibcudf_table(
                plc.Table(
                    [make_empty_column(dtypes[index], stream) for index in key_indices]
                ),
                stream,
                exclusive_view=False,
                br=context.br(),
            )
        )
        async with AllGatherManager(
            context,
            comm,
            collective_id,
            reservation_context=ir_context.maybe_reservation_context(
                ReservationSite.ENDPOINTS_ALLGATHER
            ),
        ) as allgather:
            with allgather.inserting() as inserter:
                await inserter.insert(comm.rank, local_chunk)
            endpoint_table = await allgather.extract_concatenated(
                stream, ordered=True, ir_context=ir_context
            )

    # Return None if there are insufficient endpoints to process.
    if endpoint_table is None or (num_partitions := endpoint_table.num_rows() // 2) < 2:
        return OrderSchemePartitioningResult(None, chunks)

    # Return None if chunk endpoints are not globally sorted.
    column_order = [key.order for key in order_keys]
    null_order = [key.null_order for key in order_keys]
    if not plc.sorting.is_sorted(
        endpoint_table, column_order, null_order, stream=stream
    ):
        return OrderSchemePartitioningResult(None, chunks)

    # Extract boundaries and construct the Partitioning
    boundaries, strict = _extract_boundaries_from_endpoint_rows(
        endpoint_table, num_partitions, stream
    )
    boundaries_chunk = TableChunk.from_pylibcudf_table(
        boundaries, stream, exclusive_view=True, br=context.br()
    )
    return OrderSchemePartitioningResult(
        Partitioning(
            inter_rank=OrderScheme(
                [Ordering(order_keys, boundaries_chunk, strict_boundaries=strict)]
            ),
            local="inherit",
        ),
        chunks,
    )


async def ensure_ordering_metadata(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    ch_in: Channel[TableChunk],
    ch_out: Channel[TableChunk],
    order_keys: Sequence[OrderKey],
    collective_id: int,
) -> None:
    """Forward a channel, extracting single-rank boundaries when needed."""
    metadata = await recv_metadata(ch_in, context)
    if order_keys:
        partitioning = metadata.partitioning or Partitioning()
        metadata = ChannelMetadata(
            local_count=metadata.local_count,
            partitioning=add_row_ordering(
                partitioning,
                RowOrdering(order_keys, RowOrderingScope.GLOBAL),
            ),
            duplicated=metadata.duplicated,
        )
    buffered_chunks: ChunkStore | None = None

    # A sorted hint does not prove the rank ownership required by a flat
    # Ordering. Preserve row ordering without extracting new boundaries.
    if (
        order_keys
        and comm.nranks == 1
        and not _metadata_has_ordering(metadata, order_keys)
    ):
        if (
            extracted_metadata := _trivial_ordering_metadata(
                context, comm, schema_ir, ir_context, metadata, order_keys
            )
        ) is not None:
            metadata = extracted_metadata
        else:
            result = await extract_orderscheme_partitioning(
                context,
                comm,
                schema_ir,
                ir_context,
                ch_in,
                order_keys,
                collective_id,
            )
            metadata = _with_extracted_ordering(metadata, result.partitioning)
            buffered_chunks = result.chunks

    await send_metadata(ch_out, context, metadata)
    reservation_context = ir_context.channel_reservation_context()
    if buffered_chunks is None:
        while (msg := await ch_in.recv(context)) is not None:
            await ch_out.send(context, msg, reservation_context=reservation_context)
    else:
        for msg in buffered_chunks:
            await ch_out.send(context, msg, reservation_context=reservation_context)
    await ch_out.drain(context)


@dataclass(frozen=True)
class _RoutingPlan:
    """Static ownership and exchange plan for one ordering adjustment."""

    npartitions: int
    """Number of output partitions implied by the target ordering."""
    local_window: PartitionRange
    """Half-open output-partition range owned by this rank."""
    source_ranges: list[PartitionRange]
    """Half-open output-partition range each source rank may contribute to."""
    remote_sources: list[int]
    """Remote ranks that may contribute to this rank's local output window."""
    owed_remote_pids: list[int]
    """Remote-owned output partitions this rank may contribute to."""
    remote_destinations: list[int]
    """Remote ranks that may receive this rank's data."""
    owed_remote_range: PartitionRange
    """Half-open range spanning owed remote pids, or empty when none are owed."""

    @classmethod
    def from_orderings(
        cls,
        context: Context,
        comm: Communicator,
        ir_context: IRExecutionContext,
        input_ordering: Ordering,
        output_ordering: Ordering,
        output_boundaries: AvailableTableChunk,
    ) -> _RoutingPlan:
        """Compute local ownership and sparse-exchange obligations."""
        npartitions = output_ordering.num_boundaries + 1
        local_window = partition_range(comm.rank, comm.nranks, npartitions)

        if comm.nranks == 1:
            source_ranges = [(0, npartitions)]
        else:
            input_boundary_chunk = input_ordering.get_boundaries(context.br())
            with stream_ordered_after(
                ir_context.get_cuda_stream,
                upstreams=(input_boundary_chunk.stream, output_boundaries.stream),
            ) as stream:
                lower_positions, upper_positions = _boundary_search_positions(
                    input_boundary_chunk.table_view(),
                    output_boundaries.table_view(),
                    output_ordering,
                    stream,
                )
            source_ranges = [
                _source_output_range(
                    source_rank,
                    comm.nranks,
                    input_ordering,
                    output_ordering,
                    lower_positions,
                    upper_positions,
                )
                for source_rank in range(comm.nranks)
            ]
        local_source_range = source_ranges[comm.rank]
        remote_sources = [
            source_rank
            for source_rank, source_range in enumerate(source_ranges)
            if source_rank != comm.rank and _ranges_overlap(source_range, local_window)
        ]
        owed_remote_pids = [
            pid
            for pid in range(*local_source_range)
            if partition_owner(pid, comm.nranks, npartitions) != comm.rank
        ]
        remote_destinations = sorted(
            {partition_owner(pid, comm.nranks, npartitions) for pid in owed_remote_pids}
        )
        owed_remote_range = (
            (owed_remote_pids[0], owed_remote_pids[-1] + 1)
            if owed_remote_pids
            else (0, 0)
        )
        return cls(
            npartitions=npartitions,
            local_window=local_window,
            source_ranges=source_ranges,
            remote_sources=remote_sources,
            owed_remote_pids=owed_remote_pids,
            remote_destinations=remote_destinations,
            owed_remote_range=owed_remote_range,
        )


def _validate_orderings(input_ordering: Ordering, output_ordering: Ordering) -> None:
    """Validate the Ordering pair supported by this data-movement primitive."""
    if not output_ordering.strict_boundaries:
        raise ValueError("adjust_ordering requires strict output boundaries.")
    prefix_len = len(output_ordering.keys)
    if input_ordering.keys[:prefix_len] != output_ordering.keys:
        raise NotImplementedError(
            "adjust_ordering currently requires the output Ordering keys "
            "to be a prefix of the input Ordering keys."
        )


def _split_points(
    table: plc.Table,
    boundary_table: plc.Table,
    ordering: Ordering,
    stream: Stream,
) -> list[int]:
    """
    Return row split points that partition *table* by *ordering* boundaries.

    ``table`` and ``boundary_table`` must be valid on ``stream``. The returned
    host list is materialized from device data on ``stream``.
    """
    if boundary_table.num_rows() == 0:
        return []
    key_table = plc.Table([table.columns()[key.column_index] for key in ordering.keys])
    split_col = plc.search.upper_bound(
        key_table,
        boundary_table,
        [key.order for key in ordering.keys],
        [key.null_order for key in ordering.keys],
        stream=stream,
    )
    return (
        DataFrame.from_table(
            plc.Table([split_col]),
            ["split"],
            [_PID_DTYPE],
            stream,
        )
        .to_polars()["split"]
        .to_list()
    )


def _locally_sort_table(
    table: plc.Table,
    ordering: Ordering,
    stream: Stream,
    br: BufferResource,
) -> plc.Table:
    """Return ``table`` sorted by ``ordering`` keys."""
    key_table = plc.Table([table.columns()[key.column_index] for key in ordering.keys])
    return plc.sorting.sort_by_key(
        table,
        key_table,
        [key.order for key in ordering.keys],
        [key.null_order for key in ordering.keys],
        stream=stream,
        mr=br.device_mr,
    )


def _boundary_search_positions(
    input_boundary_table: plc.Table,
    output_boundary_table: plc.Table,
    output_ordering: Ordering,
    stream: Stream,
) -> tuple[list[int], list[int]]:
    """
    Search output boundary positions for projected input boundary rows.

    Boundary tables must be valid on ``stream``. The returned host lists are
    materialized from device data on ``stream``.
    """
    if input_boundary_table.num_rows() == 0:
        return [], []
    prefix_len = len(output_ordering.keys)
    input_prefix_boundaries = plc.Table(input_boundary_table.columns()[:prefix_len])
    orders = [key.order for key in output_ordering.keys]
    null_orders = [key.null_order for key in output_ordering.keys]
    # Keep both sides of equal-boundary runs for prefix/non-strict cases.
    lower_col = plc.search.lower_bound(
        output_boundary_table,
        input_prefix_boundaries,
        orders,
        null_orders,
        stream=stream,
    )
    upper_col = plc.search.upper_bound(
        output_boundary_table,
        input_prefix_boundaries,
        orders,
        null_orders,
        stream=stream,
    )
    positions = DataFrame.from_table(
        plc.Table([lower_col, upper_col]),
        ["lower", "upper"],
        [_PID_DTYPE, _PID_DTYPE],
        stream,
    ).to_polars()
    return positions["lower"].to_list(), positions["upper"].to_list()


def _source_output_range(
    source_rank: int,
    nranks: int,
    input_ordering: Ordering,
    output_ordering: Ordering,
    lower_positions: list[int],
    upper_positions: list[int],
) -> PartitionRange:
    """Return the half-open output partition range touched by a source rank."""
    input_npartitions = input_ordering.num_boundaries + 1
    output_npartitions = output_ordering.num_boundaries + 1
    output_prefix_only = len(output_ordering.keys) < len(input_ordering.keys)
    # Prefix/non-strict boundaries may have equal keys on the following rank.
    include_boundary = output_prefix_only or not input_ordering.strict_boundaries
    input_start, input_stop = partition_range(source_rank, nranks, input_npartitions)
    if input_start == input_stop:
        return 0, 0
    output_start = (
        0
        if input_start == 0
        else (
            lower_positions[input_start - 1]
            if include_boundary
            else upper_positions[input_start - 1]
        )
    )
    # The input boundary is an upper bound even when it is non-strict or
    # projected onto a prefix. Equal values belong to the lower output partition.
    output_stop = (
        output_npartitions
        if input_stop == input_npartitions
        else lower_positions[input_stop - 1] + 1
    )
    return output_start, output_stop


def _ranges_overlap(left: PartitionRange, right: PartitionRange) -> bool:
    """Return whether two half-open integer ranges overlap."""
    return max(left[0], right[0]) < min(left[1], right[1])


def _sources_for_pid(
    source_ranges: list[PartitionRange],
    pid: int,
) -> list[int]:
    """Return source ranks that may contribute to one output partition."""
    return [
        source_rank
        for source_rank, source_range in enumerate(source_ranges)
        if source_range[0] <= pid < source_range[1]
    ]


def _remote_pids_from_source(
    plan: _RoutingPlan,
    source_rank: int,
    destination_rank: int,
) -> list[int]:
    """Return pids sent from one source rank to one destination rank."""
    return [
        pid
        for pid in range(*plan.source_ranges[source_rank])
        if partition_owner(pid, len(plan.source_ranges), plan.npartitions)
        == destination_rank
    ]


async def _unpack_remote_partition(
    context: Context,
    packed: PackedData,
    stream: Stream,
    *,
    reservation_context: ReservationContext | None,
) -> AvailableTableChunk:
    """Unpack one remote output-partition payload."""
    br = context.br()
    partitions = [packed]
    # The cost covers the concatenated output plus moving any
    # host-resident partitions to device. The packed inputs stay live
    # until the concat finishes and are released after, so the net
    # change is about zero.
    reservation = await reserve_memory(
        context,
        unpack_and_concat_cost(partitions),
        net_memory_delta=0,
        reservation_context=reservation_context,
    )
    return TableChunk.from_pylibcudf_table(
        unpack_and_concat(
            partitions,
            stream=stream,
            br=br,
            reservation=reservation,
        ),
        stream,
        exclusive_view=True,
        br=br,
    )


def _copy_to_owned_chunk(
    table: plc.Table,
    stream: Stream,
    br: BufferResource,
) -> TableChunk:
    """
    Copy a table view into a uniquely-owned chunk.

    Makes no memory reservation of its own. The caller must reserve the
    copy's device memory, see ``_OutputPartitionBuffer.collect_output_partition``.
    """
    table = table.copy(stream=stream, mr=br.device_mr)
    return TableChunk.from_pylibcudf_table(
        table,
        stream,
        exclusive_view=True,
        br=br,
    )


class _OutputPartitionBuffer:
    """Incrementally split and buffer pieces by target output partition."""

    def __init__(
        self,
        context: Context,
        ir_context: IRExecutionContext,
        ch_in: Channel[TableChunk],
        boundary_chunk: AvailableTableChunk,
        input_ordering: Ordering,
        output_ordering: Ordering,
        *,
        input_rows_ordered: bool,
        reservation_context: ReservationContext | None,
    ) -> None:
        self.context = context
        self.ir_context = ir_context
        self.ch_in = ch_in
        self.boundary_chunk = boundary_chunk
        self.input_ordering = input_ordering
        self.output_ordering = output_ordering
        self.input_rows_ordered = input_rows_ordered
        self.reservation_context = reservation_context
        self.pending: dict[int, ChunkStore] = {}
        self.input_done = False

    async def collect_output_partition(self, pid: int) -> ChunkStore | None:
        """
        Return buffered pieces for one output pid.

        Notes
        -----
        This reads order-partitioned input chunks until the requested output
        partition is complete. Locally unordered chunks are sorted before they
        are split. All pieces produced by those chunks are held in a spillable
        container, and pieces for later output partitions remain cached for
        later calls.
        """
        stop = pid + 1
        insert_context = self.ir_context.maybe_reservation_context(
            ReservationSite.CHUNK_STORE_INSERT
        )

        while not self.input_done and not any(
            pending_pid >= stop for pending_pid in self.pending
        ):
            msg = await self.ch_in.recv(self.context)
            if msg is None:
                self.input_done = True
                break
            chunk = TableChunk.from_message(msg, br=self.context.br())
            if chunk.shape[0] == 0:
                # Nothing to split, so skip the unspill and its reservation.
                continue
            needs_sort = not self.input_rows_ordered
            copy_bytes = chunk.data_alloc_size()
            sort_bytes = copy_bytes if needs_sort else 0
            # The pieces copied out below hold the same rows as the chunk, so
            # they need room for roughly a second copy of it and leave the
            # total unchanged. Locally unordered input also needs a temporary
            # local sort before the split points are searched.
            chunk, extra = await make_table_chunks_available_or_wait(
                self.context,
                chunk,
                reserve_extra=copy_bytes + sort_bytes,
                net_memory_delta=0,
                reservation_context=self.reservation_context,
            )
            with (
                opaque_memory_usage(extra),
                stream_ordered_after(
                    self.ir_context.get_cuda_stream,
                    upstreams=(chunk.stream, self.boundary_chunk.stream),
                ) as stream,
            ):
                table = chunk.table_view()
                if needs_sort:
                    table = _locally_sort_table(
                        table,
                        self.input_ordering,
                        stream,
                        self.context.br(),
                    )
                splits = _split_points(
                    table,
                    self.boundary_chunk.table_view(),
                    self.output_ordering,
                    stream,
                )
                for piece_pid, piece in enumerate(
                    plc.copying.split(table, splits, stream=stream)
                ):
                    if piece.num_rows() == 0:
                        continue
                    _store_chunk(
                        self.context,
                        self.pending,
                        piece_pid,
                        _copy_to_owned_chunk(piece, stream, self.context.br()),
                        insert_context,
                    )
            del chunk, table, piece
        return self.pending.pop(pid, None)

    async def assert_input_drained(self) -> None:
        """Verify that no buffered or unread input remains."""
        if self.pending:
            raise RuntimeError(
                "adjust_ordering left buffered data after all output was emitted."
            )
        while not self.input_done:
            msg = await self.ch_in.recv(self.context)
            if msg is None:
                self.input_done = True
                break
            rows = TableChunk.from_message(msg, br=self.context.br()).shape[0]
            if rows == 0:
                continue
            raise RuntimeError(
                "adjust_ordering left unread input after all output was emitted "
                f"({rows} rows)"
            )


def _store_chunk(
    context: Context,
    stores: dict[int, ChunkStore],
    pid: int,
    chunk: TableChunk,
    reservation_context: ReservationContext | None,
) -> None:
    if pid not in stores:
        stores[pid] = ChunkStore(context, reservation_context=reservation_context)
    stores[pid].insert(Message(pid, chunk))


async def _assemble_partition(
    context: Context,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    chunks: list[TableChunk],
) -> TableChunk:
    """Assemble pieces for one output partition."""
    if not chunks:
        return empty_table_chunk(schema_ir, context, ir_context.get_cuda_stream())
    if len(chunks) == 1:
        return chunks[0]
    return await concat_batch(chunks, context, schema_ir.schema, ir_context)


async def _send_remote_partition(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    exchange: SparseAlltoall,
    npartitions: int,
    pid: int,
    store: ChunkStore | None,
    *,
    reservation_context: ReservationContext | None,
) -> None:
    """Send one packed payload for one remote-owned output partition."""
    chunks = (
        [TableChunk.from_message(msg, br=context.br()) for msg in store]
        if store is not None
        else []
    )
    chunk = await _assemble_partition(
        context,
        schema_ir,
        ir_context,
        chunks,
    )
    # A single stored piece is returned as is and may be spilled.
    chunk, _ = await make_table_chunks_available_or_wait(
        context,
        chunk,
        reserve_extra=0,
        net_memory_delta=0,
        reservation_context=reservation_context,
    )
    stream = chunk.stream
    table = chunk.table_view()
    pack_bytes = (
        split_and_pack_cost(table, stream, context.br()) if table.num_rows() > 0 else 0
    )
    # The packed copy replaces the chunk, which is freed on return.
    with opaque_memory_usage(
        await reserve_memory(
            context,
            size=pack_bytes,
            net_memory_delta=0,
            reservation_context=reservation_context,
        )
    ):
        packed = pack(table, stream, mr=context.br().device_mr)
    exchange.insert(
        partition_owner(pid, comm.nranks, npartitions),
        packed_data_from_cudf_packed_columns(packed, stream, context.br()),
    )


async def _emit_partition(
    context: Context,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    pid: int,
    store: ChunkStore | None,
) -> None:
    """Emit one output partition, using an empty chunk when no data is present."""
    chunks = (
        [TableChunk.from_message(msg, br=context.br()) for msg in store]
        if store is not None
        else []
    )
    chunk = await _assemble_partition(
        context,
        schema_ir,
        ir_context,
        chunks,
    )
    await ch_out.send(
        context,
        Message(pid, chunk),
        reservation_context=ir_context.channel_reservation_context(),
    )


async def _adjust_ordering_impl(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    input_ordering: Ordering,
    output_ordering: Ordering,
    *,
    input_rows_ordered: bool,
    collective_id: int,
) -> None:
    """Adjust ordering while using exchange only for remote dependencies."""
    output_boundaries = output_ordering.get_boundaries(context.br())
    plan = _RoutingPlan.from_orderings(
        context, comm, ir_context, input_ordering, output_ordering, output_boundaries
    )
    buffer = _OutputPartitionBuffer(
        context,
        ir_context,
        ch_in,
        output_boundaries,
        input_ordering,
        output_ordering,
        input_rows_ordered=input_rows_ordered,
        reservation_context=ir_context.maybe_reservation_context(
            ReservationSite.PARTITION_OUTPUT
        ),
    )
    first_blocked_pid = next(
        (
            pid
            for pid in range(*plan.local_window)
            if any(
                source_rank != comm.rank
                for source_rank in _sources_for_pid(plan.source_ranges, pid)
            )
        ),
        plan.local_window[1],
    )

    # Pre-exchange phase: emit the local-only prefix and send remote-owned
    # pieces this rank is responsible for.
    pre_start, pre_stop = plan.local_window[0], first_blocked_pid
    if plan.owed_remote_pids:
        pre_start = min(pre_start, plan.owed_remote_range[0])
        pre_stop = max(pre_stop, plan.owed_remote_range[1])

    pieces_by_source: dict[int, dict[int, ChunkStore]] = {comm.rank: {}}
    local_pieces = pieces_by_source[comm.rank]
    owed_remote_pid_set = set(plan.owed_remote_pids)
    remote_context = ir_context.maybe_reservation_context(
        ReservationSite.PARTITION_REMOTE
    )
    async with (
        SparseAlltoall(
            context,
            comm,
            collective_id,
            srcs=plan.remote_sources,
            dsts=plan.remote_destinations,
            reservation_context=remote_context,
        )
        if plan.remote_sources or plan.remote_destinations
        else nullcontext()
    ) as exchange:
        for pid in range(pre_start, pre_stop):
            piece = await buffer.collect_output_partition(pid)
            owner = partition_owner(pid, comm.nranks, plan.npartitions)
            if exchange is not None and pid in owed_remote_pid_set:
                await _send_remote_partition(
                    context,
                    comm,
                    schema_ir,
                    ir_context,
                    exchange,
                    plan.npartitions,
                    pid,
                    piece,
                    reservation_context=remote_context,
                )
            elif owner == comm.rank and piece is not None:
                local_pieces[pid] = piece
            if plan.local_window[0] <= pid < first_blocked_pid:
                await _emit_partition(
                    context,
                    schema_ir,
                    ir_context,
                    ch_out,
                    pid,
                    local_pieces.pop(pid, None),
                )

        if exchange is not None:
            await exchange.insert_finished()
            # Collect remote pieces from other ranks.
            for source_rank in plan.remote_sources:
                remote_pieces: dict[int, ChunkStore] = {}
                stream = ir_context.get_cuda_stream()
                expected_pids = _remote_pids_from_source(plan, source_rank, comm.rank)
                for pid, packed in zip(
                    expected_pids,
                    exchange.extract(source_rank),
                    strict=True,
                ):
                    chunk = await _unpack_remote_partition(
                        context,
                        packed,
                        stream,
                        reservation_context=remote_context,
                    )
                    if chunk.table_view().num_rows() > 0:
                        _store_chunk(context, remote_pieces, pid, chunk, remote_context)
                pieces_by_source[source_rank] = remote_pieces

    # Collect and emit the remaining output partitions for this rank.
    for pid in range(first_blocked_pid, plan.local_window[1]):
        pid_sources = _sources_for_pid(plan.source_ranges, pid)
        if comm.rank in pid_sources and pid not in local_pieces:
            piece = await buffer.collect_output_partition(pid)
            if piece is not None:
                local_pieces[pid] = piece
        chunks: list[TableChunk] = []
        for source_rank in pid_sources:
            stores = pieces_by_source.get(source_rank)
            if stores is None:
                continue
            pid_store = stores.get(pid)
            if pid_store is None:
                continue
            chunks.extend(
                TableChunk.from_message(msg, br=context.br()) for msg in pid_store
            )
        partition = await _assemble_partition(
            context,
            schema_ir,
            ir_context,
            chunks,
        )
        await ch_out.send(
            context,
            Message(pid, partition),
            reservation_context=ir_context.channel_reservation_context(),
        )
    await buffer.assert_input_drained()
    await ch_out.drain(context)


async def adjust_ordering(
    context: Context,
    comm: Communicator,
    schema_ir: IR,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    ch_in: Channel[TableChunk],
    input_ordering: Ordering,
    output_ordering: Ordering,
    *,
    input_rows_ordered: bool,
    collective_id: int,
) -> None:
    """
    Adjust Ordering boundaries using contiguous partition ownership.

    Parameters
    ----------
    context
        The streaming context.
    comm
        The communicator.
    schema_ir
        An IR node describing the payload schema.
    ir_context
        The IR execution context.
    ch_out
        The output channel.
    ch_in
        The input channel.
    input_ordering
        The input Ordering.
    output_ordering
        The output Ordering.
    input_rows_ordered
        Whether input rows are already ordered by ``input_ordering.keys``.
    collective_id
        The collective ID to use for SparseAlltoall.

    Notes
    -----
    This utility is intentionally narrow and only adjusts data messages. The
    caller is responsible for receiving input metadata and sending output
    metadata. Input rows are assumed to be order-partitioned by
    ``input_ordering``. Input chunks arrive in key-range order. Locally
    unordered chunks are sorted before splitting, and output pieces are
    concatenated in source order.

    The current implementation requires contiguous partition ownership, strict
    output boundaries, and output keys that are a prefix of the input keys.
    """
    _validate_orderings(input_ordering, output_ordering)

    async with shutdown_channels_on_error(context, ch_in, ch_out):
        await _adjust_ordering_impl(
            context,
            comm,
            schema_ir,
            ir_context,
            ch_out,
            ch_in,
            input_ordering,
            output_ordering,
            input_rows_ordered=input_rows_ordered,
            collective_id=collective_id,
        )
