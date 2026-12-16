# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-partition fallback execution and diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rapidsmpf.streaming.core.actor import define_actor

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
    process_children,
    shutdown_on_error,
)
from cudf_polars.streaming.fallback import Fallback

if TYPE_CHECKING:
    from cudf_streaming.table_chunk import TableChunk
    from rapidsmpf.streaming.core.channel import Channel
    from rapidsmpf.streaming.core.context import Context

    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.streaming.actor_graph.dispatch import SubNetGenerator


@define_actor()
async def fallback_actor(
    context: Context,
    ir: Fallback,
    ir_context: IRExecutionContext,
    ch_out: Channel[TableChunk],
    chs_in: tuple[Channel[TableChunk], ...],
    repartition_events: set[IR],
    fallback_messages: set[str],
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
        if ir.warning_message is not None and any(
            child in repartition_events for child in ir.children
        ):
            fallback_messages.add(ir.warning_message)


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
            ir,
            ir_context_for_node(rec, ir),
            channels[ir].reserve_input_slot(),
            tuple(channels[child].reserve_output_slot() for child in ir.children),
            rec.state["repartition_events"],
            rec.state["fallback_messages"],
        )
    ]
    return actors, channels
