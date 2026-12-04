# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate rapidsmpf spill events into Quent Spill transfers."""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    import cudf_polars_quent as quent_bindings

    from rapidsmpf.memory.buffer_resource import MemoryEventBatch, SpillEvent

    from cudf_polars.quent._context import ReservationContextResolver

logger = logging.getLogger(__name__)


class SpillEventIngestor:
    """
    Emit one Quent ``Spill`` per rapidsmpf eviction event.

    Parameters
    ----------
    context
        The Quent context, which provides access to the spill observer.
    worker_id
        The worker on which the spills happened.
    channel_ids
        Mapping from ``(source, destination)`` memory type names to the
        worker's tier-to-tier data channels.

    Notes
    -----
    Spills of unattributed data, or triggered without a requester, keep the
    corresponding Actor unset. No query is inferred for them. Data can be
    spilled after the Actor that held it exited, so attribution comes from
    the query-scoped resolver supplied at ingestion.
    """

    def __init__(
        self,
        context: quent_bindings.Context,
        worker_id: uuid.UUID,
        channel_ids: Mapping[tuple[str, str], uuid.UUID],
    ) -> None:
        self.context = context
        self.worker_id = worker_id
        self._channel_ids = dict(channel_ids)
        self._dropped_event_count = 0

    def ingest(
        self, batch: MemoryEventBatch, resolve: ReservationContextResolver
    ) -> None:
        """Ingest a batch's spill events; malformed telemetry is non-fatal."""
        self._dropped_event_count += batch.dropped_spill_event_count
        for index, event in enumerate(batch.spill_events):
            try:
                self._ingest_one(event, resolve)
            except Exception:  # pragma: no cover
                logger.exception("Error ingesting spill event %d", index)

    @property
    def dropped_event_count(self) -> int:
        """Return the cumulative number of dropped spill events."""
        return self._dropped_event_count

    def _ingest_one(
        self, event: SpillEvent, resolve: ReservationContextResolver
    ) -> None:
        source = event.source_type.name.lower()
        destination = event.destination_type.name.lower()
        if destination == "device":
            # rapidsmpf uses the same event type for restores to device.
            return
        channel_id = self._channel_ids.get((source, destination))
        if channel_id is None:  # pragma: no cover
            logger.warning("No spill channel from %s to %s", source, destination)
            return
        trigger, trigger_site = resolve(event.trigger) or (None, None)
        owner, owner_site = resolve(event.owner) or (None, None)
        self.context.spill_observer().handle(uuid.uuid4()).transferring_at(
            event.start_ns,
            worker=self.worker_id,
            reason=event.reason.name.lower(),
            trigger=trigger,
            owner=owner,
            trigger_site=trigger_site,
            owner_site=owner_site,
            channel={"target": channel_id, "data": {"bytes": event.bytes}},
        ).completed_at(event.end_ns)


__all__ = ["SpillEventIngestor"]
