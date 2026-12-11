# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    MemoryEventBatch,
    SpillEvent,
    SpillReason,
)
from rapidsmpf.memory.reservation_events import (
    ReservationContext,
    ReservationContextCreator,
)

from cudf_polars.quent._context import WorkerResources
from cudf_polars.quent._reservation_sites import ReservationSite
from cudf_polars.quent._spill_events import SpillEventIngestor

if TYPE_CHECKING:
    from cudf_polars.quent._context import KnownReservationAttribution

WORKER = uuid.UUID(int=1)
DEVICE_TO_HOST = uuid.UUID(int=3)


def _spill(
    *,
    trigger: ReservationContext,
    owner: ReservationContext,
    reason: SpillReason = SpillReason.DEVICE_RESERVATION,
    source_type: MemoryType = MemoryType.DEVICE,
    destination_type: MemoryType = MemoryType.HOST,
) -> SpillEvent:
    return SpillEvent(
        start_ns=100,
        end_ns=150,
        reason=reason,
        trigger=trigger,
        owner=owner,
        source_type=source_type,
        destination_type=destination_type,
        bytes=64,
    )


def _ingestor() -> tuple[SpillEventIngestor, MagicMock]:
    context = MagicMock()
    spills = SpillEventIngestor(
        context,
        WORKER,
        {("device", "host"): DEVICE_TO_HOST},
    )
    return spills, context


def test_emits_attributed_spill_with_event_timestamps() -> None:
    spills, context = _ingestor()
    trigger_actor, owner_actor = uuid.uuid4(), uuid.uuid4()
    creator = ReservationContextCreator()
    trigger, owner = creator.create(), creator.create()

    attribution: dict[ReservationContext, KnownReservationAttribution] = {
        trigger: (trigger_actor, ReservationSite.EVALUATE_CHUNK),
        owner: (owner_actor, ReservationSite.CHANNEL_BUFFER),
    }
    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[_spill(trigger=trigger, owner=owner)],
            dropped_spill_event_count=2,
        ),
        attribution.get,
    )

    transferring = context.spill_observer.return_value.handle.return_value
    transferring.transferring_at.assert_called_once_with(
        100,
        worker=WORKER,
        reason="device_reservation",
        trigger=trigger_actor,
        owner=owner_actor,
        trigger_site="evaluate.chunk",
        owner_site="channel.buffer",
        channel={"target": DEVICE_TO_HOST, "data": {"bytes": 64}},
    )
    transferring.transferring_at.return_value.completed_at.assert_called_once_with(150)
    assert spills.dropped_event_count == 2


def _ingest_periodic_spill(
    owner: ReservationContext,
    owner_actor: uuid.UUID | None,
) -> dict[str, object]:
    spills, context = _ingestor()
    attribution: dict[ReservationContext, KnownReservationAttribution] = {}
    if owner_actor is not None:
        attribution[owner] = (owner_actor, ReservationSite.CHANNEL_BUFFER)
    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[
                _spill(
                    trigger=ReservationContext(),
                    owner=owner,
                    reason=SpillReason.PERIODIC,
                )
            ],
        ),
        attribution.get,
    )
    handle = context.spill_observer.return_value.handle.return_value
    return handle.transferring_at.call_args.kwargs


def test_periodic_spill_can_have_an_owner_without_a_trigger() -> None:
    owner_actor = uuid.uuid4()
    owner = ReservationContextCreator().create()
    kwargs = _ingest_periodic_spill(owner, owner_actor)

    assert kwargs["reason"] == "periodic"
    assert kwargs["trigger"] is None
    assert kwargs["trigger_site"] is None
    assert kwargs["owner"] == owner_actor
    assert kwargs["owner_site"] == "channel.buffer"


def test_unknown_owner_is_unattributed() -> None:
    owner = ReservationContextCreator().create()
    kwargs = _ingest_periodic_spill(owner, None)

    assert kwargs["owner"] is None
    assert kwargs["owner_site"] is None


@pytest.mark.parametrize(
    "source", [MemoryType.HOST, MemoryType.PINNED_HOST, MemoryType.DISK]
)
def test_records_restores_to_device(source: MemoryType) -> None:
    context = MagicMock()
    buffer_resource = MagicMock(
        is_reservable=lambda mem_type: mem_type in (source, MemoryType.DEVICE),
        memory_limit=lambda _: 1024,
    )
    resources = WorkerResources.build(
        "rank-0", uuid.uuid4(), WORKER, 0, 1, buffer_resource
    )
    source_name = source.name.lower()
    channel_id = resources.spill_channel_ids[source_name, "device"]
    assert channel_id != resources.spill_channel_ids["device", source_name]

    resources.declare(MagicMock(binding_context=context))
    context.data_channel_observer.return_value.handle.return_value.declared.assert_any_call(
        instance_name=f"rank-0 {source_name} -> device unspill",
        channel_type="unspill",
        worker=WORKER,
        source=resources.reservable_memory_ids[source_name],
        target=resources.reservable_memory_ids["device"],
    )
    spills = SpillEventIngestor(context, WORKER, resources.spill_channel_ids)
    trigger_actor = uuid.uuid4()
    trigger = ReservationContextCreator().create()
    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[
                _spill(
                    trigger=trigger,
                    owner=ReservationContext(),
                    reason=SpillReason.UNKNOWN,
                    source_type=source,
                    destination_type=MemoryType.DEVICE,
                )
            ],
        ),
        {trigger: (trigger_actor, ReservationSite.EVALUATE_CHUNK)}.get,
    )
    transferring = context.spill_observer.return_value.handle.return_value
    transferring.transferring_at.assert_called_once_with(
        100,
        worker=WORKER,
        reason="unknown",
        trigger=trigger_actor,
        owner=None,
        trigger_site="evaluate.chunk",
        owner_site=None,
        channel={"target": channel_id, "data": {"bytes": 64}},
    )
    transferring.transferring_at.return_value.completed_at.assert_called_once_with(150)


def test_skips_spill_without_channel() -> None:
    spills, context = _ingestor()

    spills.ingest(
        MemoryEventBatch(
            reservation_events=[],
            spill_events=[
                _spill(
                    trigger=ReservationContext(),
                    owner=ReservationContext(),
                    source_type=MemoryType.PINNED_HOST,
                )
            ],
        ),
        lambda _: None,
    )

    context.spill_observer.assert_not_called()
