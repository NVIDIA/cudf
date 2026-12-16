# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-partition fallback execution and diagnostics."""

from __future__ import annotations

import warnings
from contextlib import asynccontextmanager, nullcontext
from typing import TYPE_CHECKING, Any

from rapidsmpf.streaming.core.actor import define_actor

from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.streaming.actor_graph.dispatch import (
    generate_ir_sub_network,
    ir_context_for_node,
)
from cudf_polars.streaming.actor_graph.nodes import (
    default_node_multi,
    default_node_single,
)
from cudf_polars.streaming.actor_graph.utils import (
    ChannelManager,
    allgather_reduce,
    process_children,
    shutdown_on_error,
)
from cudf_polars.streaming.fallback import Fallback

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from cudf_streaming.table_chunk import TableChunk
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.reservation_events import ReservationContext
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator


@asynccontextmanager
async def collective_error_scope(
    context: Context,
    comm: Communicator,
    collective_id: int,
    operation: str,
    *,
    reservation_context: ReservationContext | None,
) -> AsyncIterator[None]:
    """
    Propagate local failures after earlier collectives have closed on every rank.

    Every rank must enter. The body must not contain collectives that a local
    exception could skip.
    """
    error: Exception | None = None
    try:
        yield
    except Exception as exc:
        error = exc
    (failed,) = await allgather_reduce(
        context,
        comm,
        collective_id,
        int(error is not None),
        reservation_context=reservation_context,
    )
    if error is not None:
        raise error
    if failed:
        raise RuntimeError(f"{operation} failed on another rank")


async def warn_if_fallback(
    context: Context,
    comm: Communicator,
    collective_id: int,
    message: str,
    required: bool,  # noqa: FBT001
    *,
    reservation_context: ReservationContext | None,
) -> None:
    """Warn on rank 0 if any rank required fallback. All ranks must participate."""
    (count,) = await allgather_reduce(
        context,
        comm,
        collective_id,
        int(required),
        reservation_context=reservation_context,
    )
    if count:
        async with collective_error_scope(
            context,
            comm,
            collective_id,
            "Emitting a lazy fallback warning",
            reservation_context=reservation_context,
        ):
            if comm.rank == 0:
                warnings.warn(message, stacklevel=2)


@define_actor()
async def fallback_actor(
    context: Context,
    comm: Communicator,
    ir: Fallback,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    chs_in: tuple[Channel[TableChunk], ...],
    repartition_events: set[IR],
    collective_id: int,
) -> None:
    """Single-partition fallback actor."""
    async with shutdown_on_error(
        context, chs_in=chs_in, chs_out=(ch_out,), ir_context=ir_context
    ) as actor_scope:
        ir_context = actor_scope.require_ir_context()
        reservation_context = ir_context.maybe_reservation_context(
            ReservationSite.ALLGATHER_REDUCE
        )
        async with (
            collective_error_scope(
                context,
                comm,
                collective_id,
                "Single-partition fallback evaluation",
                reservation_context=reservation_context,
            )
            if ir.warning_message is not None
            else nullcontext()
        ):
            await (
                default_node_single(
                    context, ir.operation, ir_context, ch_out, chs_in[0]
                )
                if len(chs_in) == 1
                else default_node_multi(
                    context, ir.operation, ir_context, ch_out, chs_in
                )
            )
        if ir.warning_message is not None:
            await warn_if_fallback(
                context,
                comm,
                collective_id,
                ir.warning_message,
                any(child in repartition_events for child in ir.children),
                reservation_context=reservation_context,
            )


@generate_ir_sub_network.register(Fallback)
def _(
    ir: Fallback, rec: SubNetGenerator
) -> tuple[dict[IR, list[Any]], dict[IR, ChannelManager]]:
    actors, channels = process_children(ir, rec)
    context = rec.state["context"]
    channels[ir] = ChannelManager(context)
    actors[ir] = [
        fallback_actor(
            context,
            rec.state["comm"],
            ir,
            ir_context_for_node(rec, ir),
            channels[ir].reserve_input_slot(),
            tuple(channels[child].reserve_output_slot() for child in ir.children),
            rec.state["repartition_events"],
            rec.state["collective_id_map"][ir][0],
        )
    ]
    return actors, channels
