# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import ReservationEvent, ReservationEventBatch

from cudf_polars.quent._reservation_deltas import ReservationDeltaIngestor
from cudf_polars.quent._reservation_sites import ReservationSite

if TYPE_CHECKING:
    import pytest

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


def _ingestor() -> tuple[ReservationDeltaIngestor, MagicMock, MagicMock]:
    context = MagicMock()
    initial = context.reservation_occupancy_observer.return_value.handle.return_value
    initial.into_dynamic.return_value = MagicMock()
    ingestor = ReservationDeltaIngestor(
        context,
        uuid.UUID(int=1),
        {"device": uuid.UUID(int=2)},
    )
    return ingestor, initial.into_dynamic.return_value, context


def test_ingests_checked_aggregate_balances_including_zero() -> None:
    ingestor, handle, _ = _ingestor()
    actor = uuid.uuid4()
    token = ingestor.token(actor, ReservationSite.EVALUATE_MAIN)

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
    ingestor, handle, context = _ingestor()
    actor = uuid.uuid4()
    token = ingestor.token(actor, ReservationSite.EVALUATE_MAIN)
    ingestor.ingest(_batch((100, token, 8), (101, token, -8)))

    handle.released_at.assert_called_once_with(101)
    assert ingestor.resolve(token) == (actor, "evaluate.main")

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


def test_retire_force_releases_and_ignores_late_release(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ingestor, handle, context = _ingestor()
    actor = uuid.uuid4()
    token = ingestor.token(actor, ReservationSite.EVALUATE_MAIN)
    ingestor.ingest(_batch((100, token, 8)))

    ingestor.retire((token,), 101)

    handle.released_at.assert_called_once_with(101)
    assert ingestor.resolve(token) is None

    with caplog.at_level(logging.WARNING):
        ingestor.ingest(_batch((102, token, -8)))

    assert "Unknown reservation context token" in caplog.text
    context.reservation_occupancy_observer.return_value.handle.assert_called_once()
