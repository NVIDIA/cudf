# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate rapidsmpf reservation deltas into aggregate Quent occupancy."""

from __future__ import annotations

import dataclasses
import logging
import threading
import uuid
from typing import TYPE_CHECKING

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.reservation_events import ReservationContextCreator

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import cudf_polars_quent as quent_bindings

    from rapidsmpf.memory.buffer_resource import ReservationEventBatch
    from rapidsmpf.memory.reservation_events import ReservationContext

    from cudf_polars.quent._reservation_sites import ReservationSite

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
    """
    Maintain checked aggregate balances and emit occupancy transitions.

    Parameters
    ----------
    context : quent_bindings.Context
        The Quent context, which provides access to the reservation occupancy
        observer.
    worker_id : uuid.UUID
        The worker ID, which is used to identify the worker that is ingesting the
        reservation deltas.
    reservable_memory_ids : Mapping[str, uuid.UUID]
        The mapping of memory type names to memory IDs.

    Notes
    -----
    rapidsmpf records reservation *deltas* (+8, -4, -2, -2, etc.) as
    reservations are created and, eventually, released. This class
    aggregates these deltas into totals (grouped by reservation context and memory
    type) that can be forwarded to Quent for analysis.
    """

    def __init__(
        self,
        context: quent_bindings.Context,
        worker_id: uuid.UUID,
        reservable_memory_ids: Mapping[str, uuid.UUID],
    ) -> None:
        self.context = context
        self.worker_id = worker_id
        self._memory_ids = {
            value: reservable_memory_ids[name]
            for value, name in _MEMORY_TYPES.items()
            if name in reservable_memory_ids
        }
        self._creator = ReservationContextCreator()
        self._attribution: dict[ReservationContext, tuple[uuid.UUID, str]] = {}
        # Thread safety: this ReservationDeltaIngestor is shared by all
        # actors on this worker. Because actors run concurrently, and because
        # the events buffered in rapidsmpf are Context-global, we need to
        # lock operations around the attribution dictionary.
        self._attribution_lock = threading.Lock()
        self._balances: dict[tuple[ReservationContext, int], int] = {}
        self._handles: dict[
            tuple[ReservationContext, int],
            quent_bindings.ReservationOccupancyDynamicFsmHandle,
        ] = {}
        self._dropped_event_count = 0

    def token(self, actor_id: uuid.UUID, site: ReservationSite) -> ReservationContext:
        """Create an attributed reservation token."""
        token = self._creator.create()
        with self._attribution_lock:
            self._attribution[token] = (actor_id, site.value)
        return token

    def resolve(
        self, token: ReservationContext
    ) -> tuple[uuid.UUID | None, str | None] | None:
        """Resolve a token; the default context is deliberately unattributed."""
        if not token.is_attributed:
            return None, None
        with self._attribution_lock:
            return self._attribution.get(token)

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
            except Exception:  # pragma: no cover
                logger.exception("Error ingesting reservation delta %d", index)

    def _validate(
        self, token: ReservationContext, memory_type: int, delta: int
    ) -> ReservationTotal | None:
        attribution = self.resolve(token)
        if attribution is None:  # pragma: no cover
            logger.warning("Unknown reservation context token %s", token)
            return None
        memory_id = self._memory_ids.get(memory_type)
        if memory_id is None:  # pragma: no cover
            logger.warning("Unknown reservation memory type %d", memory_type)
            return None
        key = (token, memory_type)
        previous = self._balances.get(key, 0)
        total = previous + delta
        if total < 0:  # pragma: no cover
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
        if total > _U64_MAX:  # pragma: no cover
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
        if reservation_total is None:  # pragma: no cover
            return

        handle = self._handles.get(reservation_total.key)
        if handle is None:
            actor, site = reservation_total.attribution
            handle = (
                self.context.reservation_occupancy_observer()
                .handle(uuid.uuid4())
                .into_dynamic()
            )
            handle.created_at(
                timestamp,
                worker=self.worker_id,
                actor=actor,
                site=site,
            )
            self._handles[reservation_total.key] = handle
        handle.held_at(
            timestamp,
            memory=reservation_total.memory_payload,
        )
        self._balances[reservation_total.key] = reservation_total.total
        if reservation_total.total == 0:
            self._release(reservation_total.key, timestamp)

    @property
    def dropped_event_count(self) -> int:
        """Return the cumulative number of dropped reservation events."""
        return self._dropped_event_count

    def _release(self, key: tuple[ReservationContext, int], timestamp: int) -> None:
        handle = self._handles.pop(key)
        self._balances.pop(key, None)
        try:
            handle.released_at(timestamp)
        except Exception:  # pragma: no cover
            logger.exception("Failed to release reservation occupancy %s", key)

    def retire(self, tokens: Iterable[ReservationContext], timestamp: int) -> None:
        """End occupancies and discard all attribution for Actor-owned tokens."""
        tokens = frozenset(tokens)
        keys = [key for key in self._handles if key[0] in tokens]
        for key in keys:
            self._release(key, timestamp)
        with self._attribution_lock:
            for token in tokens:
                self._attribution.pop(token, None)

    def close(self) -> None:
        """End all aggregate occupancy traces at worker-runtime shutdown."""
        import cudf_polars_quent

        timestamp = cudf_polars_quent.timestamp()
        for key in list(self._handles):  # pragma: no cover
            # self._handles is generally empty at this point, since handles are cleared
            # when they reach 0. But we'll clear it out again just in case.
            self._release(key, timestamp)
        self._balances.clear()


__all__ = ["ReservationDeltaIngestor"]
