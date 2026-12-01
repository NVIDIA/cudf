# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate rapidsmpf reservation deltas into aggregate Quent occupancy."""

from __future__ import annotations

import dataclasses
import logging
import uuid
from typing import TYPE_CHECKING

from rapidsmpf.memory.buffer import MemoryType

if TYPE_CHECKING:
    from collections.abc import Mapping

    import cudf_polars_quent as quent_bindings

    from rapidsmpf.memory.buffer_resource import ReservationEventBatch
    from rapidsmpf.memory.reservation_events import ReservationContext

    from cudf_polars.quent._context import ReservationContextRegistry

_MEMORY_TYPES = {int(member): member.name.lower() for member in MemoryType}
_U64_MAX = 2**64 - 1

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class ReservationTotal:
    """
    A validated reservation total.

    Notes
    -----
    `total` is validated to be in the range [0, _U64_MAX].
    """

    token: ReservationContext
    attribution: tuple[uuid.UUID | None, str | None]
    memory_id: uuid.UUID
    memory_type: int
    total: int

    @property
    def key(self) -> tuple[ReservationContext, int]:
        return (self.token, self.memory_type)

    @property
    def memory_payload(self) -> quent_bindings.ReservableMemoryUsageRefDict:
        return {"target": self.memory_id, "data": {"bytes": self.total}}


class ReservationDeltaIngestor:
    """Maintain checked aggregate balances and emit occupancy transitions."""

    def __init__(
        self,
        context: quent_bindings.Context,
        worker_id: uuid.UUID,
        reservable_memory_ids: Mapping[str, uuid.UUID],
        registry: ReservationContextRegistry,
    ) -> None:
        self._observer = context.reservation_occupancy_observer()
        self._worker_id = worker_id
        self._memory_ids = {
            value: reservable_memory_ids[name]
            for value, name in _MEMORY_TYPES.items()
            if name in reservable_memory_ids
        }
        self._registry = registry
        self._balances: dict[tuple[ReservationContext, int], int] = {}
        self._handles: dict[
            tuple[ReservationContext, int],
            quent_bindings.ReservationOccupancyDynamicFsmHandle,
        ] = {}

        # TODO: Work to remove this _completed_tokens state.
        # It's around in case reservations events for an actor arrive "late", after
        # the Actor has already completed.
        self._completed_tokens: set[ReservationContext] = set()
        self._dropped_event_count = 0

    def ingest(self, batch: ReservationEventBatch) -> None:
        """Ingest a batch; malformed telemetry remains non-fatal."""
        self._dropped_event_count += batch.dropped_event_count
        for index, event in enumerate(batch.events):
            try:
                self._ingest_one(
                    event.timestamp_ns,
                    event.reservation_context,
                    event.memory_type,
                    event.byte_delta,
                )
            except Exception:
                logger.exception("Error ingesting reservation delta %d", index)

    def _validate(
        self, token: ReservationContext, memory_type: int, delta: int
    ) -> ReservationTotal | None:
        attribution = self._registry.resolve(token)
        if attribution is None:
            logger.warning("Unknown reservation context token %s", token)
            return None
        memory_id = self._memory_ids.get(memory_type)
        if memory_id is None:
            logger.warning("Unknown reservation memory type %d", memory_type)
            return None
        key = (token, memory_type)
        previous = self._balances.get(key, 0)
        total = previous + delta
        if total < 0:
            # Preserve the last valid balance; applying a malformed delta would
            # make every subsequent aggregate transition unreliable.
            logger.warning(
                "Reservation occupancy underflow. token=%s, memory_type=%d, previous=%d delta=%d",
                token,
                memory_type,
                previous,
                delta,
            )
            return None
        if total > _U64_MAX:
            logger.warning(
                "Reservation occupancy overflow. token=%s, memory_type=%d, previous=%d delta=%d",
                token,
                memory_type,
                previous,
                delta,
            )
            return None

        return ReservationTotal(token, attribution, memory_id, memory_type, total)

    def _ingest_one(
        self,
        timestamp: int,
        token: ReservationContext,
        memory_type: int,
        delta: int,
    ) -> None:
        reservation_total = self._validate(token, memory_type, delta)
        if reservation_total is None:
            return

        handle = self._handles.get(reservation_total.key)
        if handle is None:
            actor, site = reservation_total.attribution
            handle = self._observer.handle(uuid.uuid4()).into_dynamic()
            handle.created_at(
                timestamp,
                worker=self._worker_id,
                actor=actor,
                site=site,
            )
            self._handles[reservation_total.key] = handle
        handle.held_at(
            timestamp,
            memory=reservation_total.memory_payload,
        )
        self._balances[reservation_total.key] = reservation_total.total
        if (
            reservation_total.total == 0
            and reservation_total.token in self._completed_tokens
        ):
            self._release(reservation_total.key, timestamp)

    @property
    def dropped_event_count(self) -> int:
        """Return the cumulative number of dropped reservation events."""
        return self._dropped_event_count

    def complete_actor(
        self, actor_id: uuid.UUID, tokens: set[ReservationContext]
    ) -> None:
        """Release zero-balance occupancy after an Actor has completed."""
        import cudf_polars_quent

        timestamp = cudf_polars_quent.timestamp()
        del actor_id  # Tokens are already scoped to the completed Actor.
        self._completed_tokens.update(tokens)
        for key in [
            key
            for key, balance in self._balances.items()
            if key[0] in tokens and balance == 0
        ]:
            self._release(key, timestamp)
        for token in tokens:
            self._forget_if_finished(token)

    def _release(self, key: tuple[ReservationContext, int], timestamp: int) -> None:
        token, _ = key
        handle = self._handles.pop(key)
        self._balances.pop(key, None)
        try:
            handle.released_at(timestamp)
        except Exception:
            logger.exception("Failed to release reservation occupancy %s", key)
        self._forget_if_finished(token)

    def _forget_if_finished(self, token: ReservationContext) -> None:
        if token in self._completed_tokens and not any(
            key_token == token for key_token, _ in self._balances
        ):
            self._completed_tokens.remove(token)
            self._registry.forget(token)

    def close(self) -> None:
        """End all aggregate occupancy traces at worker-runtime shutdown."""
        import cudf_polars_quent

        timestamp = cudf_polars_quent.timestamp()
        for key, handle in list(self._handles.items()):
            try:
                handle.released_at(timestamp)
            except Exception:
                logger.exception("failed to release reservation occupancy %s", key)
        self._handles.clear()
        self._balances.clear()
        for token in self._completed_tokens:
            self._registry.forget(token)
        self._completed_tokens.clear()


__all__ = ["ReservationDeltaIngestor"]
