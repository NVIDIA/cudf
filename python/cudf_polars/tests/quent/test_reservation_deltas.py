# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import ReservationEvent, ReservationEventBatch

from cudf_polars.quent._context import ReservationContextRegistry
from cudf_polars.quent._reservation_deltas import ReservationDeltaIngestor
from cudf_polars.quent._reservation_sites import ReservationSite

if TYPE_CHECKING:
    from rapidsmpf.memory.reservation_events import ReservationContext


def _batch(
    *deltas: tuple[int, ReservationContext, int], dropped_event_count: int = 0
) -> ReservationEventBatch:
    return ReservationEventBatch(
        events=[
            ReservationEvent(
                timestamp_ns=timestamp_ns,
                reservation_context=reservation_context,
                memory_type=MemoryType.DEVICE,
                byte_delta=byte_delta,
            )
            for timestamp_ns, reservation_context, byte_delta in deltas
        ],
        dropped_event_count=dropped_event_count,
    )


def _ingestor() -> tuple[
    ReservationDeltaIngestor, ReservationContextRegistry, MagicMock, MagicMock
]:
    context = MagicMock()
    initial = context.reservation_occupancy_observer.return_value.handle.return_value
    initial.into_dynamic.return_value = MagicMock()
    registry = ReservationContextRegistry()
    ingestor = ReservationDeltaIngestor(
        context,
        uuid.UUID(int=1),
        {"device": uuid.UUID(int=2)},
        registry,
    )
    return ingestor, registry, initial.into_dynamic.return_value, context


def test_ingests_checked_aggregate_balances_including_zero() -> None:
    ingestor, registry, handle, _ = _ingestor()
    actor = uuid.uuid4()
    token = registry.token(actor, ReservationSite.EVALUATE_MAIN)

    ingestor.ingest(_batch((100, token, 64), (101, token, -16), (102, token, -48)))

    handle.created_at.assert_called_once_with(
        100, worker=uuid.UUID(int=1), actor=actor, site="evaluate.main"
    )
    assert [
        call.kwargs["memory"]["data"]["bytes"] for call in handle.held_at.call_args_list
    ] == [64, 48, 0]
    ingestor.close()
    handle.released_at.assert_called_once()


def test_zero_balance_releases_occupancy_and_allows_another_wave() -> None:
    ingestor, registry, handle, context = _ingestor()
    actor = uuid.uuid4()
    token = registry.token(actor, ReservationSite.EVALUATE_MAIN)
    ingestor.ingest(_batch((100, token, 8), (101, token, -8)))

    handle.released_at.assert_called_once_with(101)
    assert registry.resolve(token) == (actor, "evaluate.main")

    second_handle = MagicMock()
    initial = context.reservation_occupancy_observer.return_value.handle.return_value
    initial.into_dynamic.return_value = second_handle
    ingestor.ingest(_batch((102, token, 4), (103, token, -4)))

    second_handle.released_at.assert_called_once_with(103)
    identifiers = [
        call.args[0]
        for call in context.reservation_occupancy_observer.return_value.handle.call_args_list
    ]
    assert len(identifiers) == 2
    assert identifiers[0] != identifiers[1]
