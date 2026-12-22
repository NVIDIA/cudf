# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and execution state for Quent tracing."""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import ReservationEventBatch, SpillEventBatch
from rapidsmpf.memory.reservation_events import ReservationContextCreator

from cudf_polars import __version__
from cudf_polars.utils.config import (
    get_total_device_memory,
    resolve_quent_output_root,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from rapidsmpf.memory.buffer_resource import BufferResource, MemoryEventBatch
    from rapidsmpf.memory.reservation_events import ReservationContext

    from cudf_polars.quent._reservation_deltas import ReservationDeltaIngestor
    from cudf_polars.quent._reservation_sites import ReservationSite
    from cudf_polars.quent._runtime import QuentSession, QuentWorkerRuntime
    from cudf_polars.quent._spill_events import SpillEventIngestor

type KnownReservationAttribution = tuple[uuid.UUID, ReservationSite]
type ReservationContextResolver = Callable[
    [ReservationContext], KnownReservationAttribution | None
]

_logger = logging.getLogger(__name__)

__all__ = [
    "ActorBoundQuentIRExecutionState",
    "QuentConfig",
    "QuentQueryConfig",
    "QuentQueryWorkerState",
    "UnboundQuentIRExecutionState",
    "WorkerResources",
]


class _ProcessorRegistry:
    """Map Python executor threads to generated Processor handles."""

    def __init__(self) -> None:
        self._processors: dict[int, uuid.UUID] = {}
        self._lock = threading.Lock()

    def get_or_declare_processor(
        self, session: QuentSession, thread_ident: int, pool_id: uuid.UUID
    ) -> uuid.UUID:
        """Get or declare the Processor associated with a host thread."""
        with self._lock:
            if thread_ident in self._processors:
                return self._processors[thread_ident]
            import cudf_polars_quent as _quent

            processor_id = _quent.now_v7()
            self._processors[thread_ident] = processor_id

        session.binding_context.processor_observer().handle(processor_id).declared(
            instance_name=f"Thread {processor_id.hex[:8]}",
            thread_pool=pool_id,
        )
        return processor_id


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuentQueryConfig:
    """User-facing metadata that may vary from one query to the next."""

    query_group_id: uuid.UUID = dataclasses.field(default_factory=uuid.uuid4)
    query_group_name: str | None = None
    query_name: str | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuentConfig:
    """Serializable engine configuration shared by all ranks."""

    engine_id: uuid.UUID = dataclasses.field(default_factory=uuid.uuid4)
    implementation_name: str = "cudf-polars"
    implementation_version: str = __version__
    output_root: str = dataclasses.field(default_factory=resolve_quent_output_root)
    query: QuentQueryConfig = dataclasses.field(default_factory=QuentQueryConfig)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "output_root", resolve_quent_output_root(self.output_root)
        )

    @property
    def run_root(self) -> Path:
        """Return this engine's controller-local Collector output directory."""
        return Path(self.output_root) / str(self.engine_id)

    def _serialize(self) -> bytes:  # TODO: coverage
        payload = {
            **dataclasses.asdict(self),
            "engine_id": int(self.engine_id),
            "query": {
                **dataclasses.asdict(self.query),
                "query_group_id": int(self.query.query_group_id),
            },
        }
        return json.dumps(payload).encode()

    @classmethod
    def _deserialize(cls, data: bytes) -> Self:  # TODO: coverage
        payload = json.loads(data)
        return cls(
            engine_id=uuid.UUID(int=int(payload["engine_id"])),
            implementation_name=payload["implementation_name"],
            implementation_version=payload["implementation_version"],
            output_root=payload["output_root"],
            query=QuentQueryConfig(
                query_group_id=uuid.UUID(int=int(payload["query"]["query_group_id"])),
                query_group_name=payload["query"]["query_group_name"],
                query_name=payload["query"]["query_name"],
            ),
        )


@dataclasses.dataclass(kw_only=True)
class WorkerResources:
    """Per-worker resource identities and generated declarations."""

    engine_id: uuid.UUID
    worker_id: uuid.UUID
    rank: int
    instance_suffix: str
    thread_pool_id: uuid.UUID
    processor_registry: _ProcessorRegistry
    device_memory_id: uuid.UUID
    device_memory_bytes: int
    reservable_memory_ids: dict[str, uuid.UUID]
    reservable_memory_limits: dict[str, int]
    filesystem_id: uuid.UUID
    disk_to_device_channel_id: uuid.UUID
    link_channel_ids: dict[int, uuid.UUID]
    namespace: uuid.UUID
    _spill_channel_ids: dict[tuple[MemoryType, MemoryType], uuid.UUID] = (
        dataclasses.field(default_factory=dict, init=False, compare=False, repr=False)
    )
    _spill_channels_lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, init=False, compare=False, repr=False
    )

    @classmethod
    def build(
        cls,
        instance_suffix: str,
        engine_id: uuid.UUID,
        worker_id: uuid.UUID,
        rank: int,
        nranks: int,
        buffer_resource: BufferResource,
    ) -> Self:
        namespace = uuid.uuid5(engine_id, f"worker:{rank}")
        memory_types = {member.name.lower(): member for member in MemoryType}
        available_memory_types = {
            name: memory_type
            for name, memory_type in memory_types.items()
            if buffer_resource.is_reservable(memory_type)
        }

        return cls(
            engine_id=engine_id,
            worker_id=worker_id,
            rank=rank,
            instance_suffix=instance_suffix,
            thread_pool_id=uuid.uuid5(namespace, "thread-pool"),
            processor_registry=_ProcessorRegistry(),
            device_memory_id=uuid.uuid5(namespace, "device-memory"),
            device_memory_bytes=get_total_device_memory() or 0,
            reservable_memory_ids={
                name: uuid.uuid5(namespace, f"reservable-memory:{name}")
                for name in available_memory_types
            },
            reservable_memory_limits={
                name: buffer_resource.memory_limit(memory_type)
                for name, memory_type in available_memory_types.items()
            },
            filesystem_id=uuid.uuid5(namespace, "filesystem"),
            disk_to_device_channel_id=uuid.uuid5(namespace, "disk-to-device"),
            link_channel_ids={
                target_rank: uuid.uuid5(namespace, f"channel:{target_rank}")
                for target_rank in range(nranks)
                if target_rank != rank
            },
            namespace=namespace,
        )

    def get_or_declare_spill_channel(
        self,
        session: QuentSession,
        source: MemoryType,
        target: MemoryType,
        timestamp_ns: int,
    ) -> uuid.UUID | None:
        """Return the worker's channel for a recorded spill or unspill."""
        key = (source, target)
        with self._spill_channels_lock:
            if (channel_id := self._spill_channel_ids.get(key)) is not None:
                return channel_id
            # Spills go down the tier order; unspills return to device.
            if source == target or (source > target and target != MemoryType.DEVICE):
                return None
            source_name, target_name = source.name.lower(), target.name.lower()
            source_id = self.reservable_memory_ids.get(source_name)
            target_id = self.reservable_memory_ids.get(target_name)
            if source_id is None or target_id is None:
                return None
            channel_id = uuid.uuid5(
                self.namespace, f"spill:{source_name}→{target_name}"
            )
            channel_type = "unspill" if target == MemoryType.DEVICE else "spill"
            session.binding_context.data_channel_observer().handle(
                channel_id
            ).declared_at(
                timestamp_ns,
                instance_name=f"{self.instance_suffix} {source_name} → {target_name} {channel_type}",
                channel_type=channel_type,
                worker=self.worker_id,
                source=source_id,
                target=target_id,
            )
            self._spill_channel_ids[key] = channel_id
            return channel_id

    def declare(self, session: QuentSession) -> None:
        context = session.binding_context
        context.device_memory_observer().handle(self.device_memory_id).declared(
            instance_name=f"{self.instance_suffix} device memory",
            worker=self.worker_id,
            limits={"bytes": self.device_memory_bytes},
        )
        for memory_type, memory_id in self.reservable_memory_ids.items():
            configured_limit = self.reservable_memory_limits[memory_type]
            context.reservable_memory_observer().handle(memory_id).declared(
                instance_name=f"{self.instance_suffix} {memory_type} reservable memory",
                worker=self.worker_id,
                memory_type=memory_type,
                limits={"bytes": max(configured_limit, 0)},
                configured_limit=configured_limit,
            )
        context.storage_observer().handle(self.filesystem_id).declared(
            instance_name=f"{self.instance_suffix} filesystem",
            worker=self.worker_id,
        )
        context.thread_pool_observer().handle(self.thread_pool_id).declared(
            instance_name=f"Thread Pool {self.thread_pool_id.hex[:8]}",
            worker=self.worker_id,
        )
        context.data_channel_observer().handle(self.disk_to_device_channel_id).declared(
            instance_name=f"{self.instance_suffix} disk → device",
            channel_type="disk-to-device",
            worker=self.worker_id,
            source=self.filesystem_id,
            target=self.device_memory_id,
        )
        for target_rank, channel_id in self.link_channel_ids.items():
            context.data_channel_observer().handle(
                channel_id
            ).declared(  # TODO: coverage
                instance_name=f"rank-{self.rank} → rank-{target_rank}",
                channel_type="inter-rank",
                worker=self.worker_id,
                source=self.device_memory_id,
                target=uuid.uuid5(
                    uuid.uuid5(self.engine_id, f"worker:{target_rank}"),
                    "device-memory",
                ),
            )


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuentQueryWorkerState:
    """
    State for one query executing on one worker.

    Created by :meth:`QuentWorkerRuntime.query` for a single recording session.
    """

    runtime: QuentWorkerRuntime
    query_id: uuid.UUID
    reservation_ingestor: ReservationDeltaIngestor | None = dataclasses.field(
        default=None, compare=False, repr=False
    )
    spill_ingestor: SpillEventIngestor | None = dataclasses.field(
        default=None, compare=False, repr=False
    )
    # Multiple actors can drain the same query's recorder concurrently.
    _memory_events_lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, init=False, compare=False, repr=False
    )
    reservation_context_creator: ReservationContextCreator = dataclasses.field(
        default_factory=ReservationContextCreator, compare=False, repr=False
    )
    reservation_contexts: dict[KnownReservationAttribution, ReservationContext] = (
        dataclasses.field(default_factory=dict, compare=False, repr=False)
    )
    reservation_attribution: dict[ReservationContext, KnownReservationAttribution] = (
        dataclasses.field(default_factory=dict, compare=False, repr=False)
    )
    # Actor lookups and worker-wide drains can run on different threads.
    reservation_contexts_lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, compare=False, repr=False
    )

    def create_reservation_context(
        self, actor_id: uuid.UUID, site: ReservationSite
    ) -> ReservationContext:
        """Return the query's stable reservation context for this actor and site."""
        with self.reservation_contexts_lock:
            key = (actor_id, site)
            if (token := self.reservation_contexts.get(key)) is None:
                token = self.reservation_context_creator.create()
                self.reservation_contexts[key] = token
                self.reservation_attribution[token] = key
            return token

    def resolve_reservation_context(
        self, token: ReservationContext
    ) -> KnownReservationAttribution | None:
        """Resolve a token owned by this query, including after its actor exits."""
        with self.reservation_contexts_lock:
            return self.reservation_attribution.get(token)

    def ingest_memory_events(self, read_events: Callable[[], MemoryEventBatch]) -> None:
        """Collect and ingest both event streams with the query's attribution."""
        if self.reservation_ingestor is None and self.spill_ingestor is None:
            return
        with self._memory_events_lock:
            try:
                batch = read_events()
            except Exception:  # pragma: no cover
                _logger.warning("Failed to collect memory events", exc_info=True)
                return
            if self.reservation_ingestor is not None:
                try:
                    self.reservation_ingestor.ingest(
                        ReservationEventBatch(
                            reservation_events=batch.reservation_events,
                            dropped_reservation_event_count=batch.dropped_reservation_event_count,
                        ),
                        self.resolve_reservation_context,
                    )
                except Exception:  # pragma: no cover
                    _logger.warning(
                        "Failed to ingest reservation events", exc_info=True
                    )
            if self.spill_ingestor is not None:
                try:
                    self.spill_ingestor.ingest(
                        SpillEventBatch(
                            spill_events=batch.spill_events,
                            dropped_spill_event_count=batch.dropped_spill_event_count,
                        ),
                        self.resolve_reservation_context,
                    )
                except Exception:  # pragma: no cover
                    _logger.warning("Failed to ingest spill events", exc_info=True)

    def get_or_declare_processor(self, thread_ident: int) -> uuid.UUID:
        resources = self.runtime.worker_resources
        return resources.processor_registry.get_or_declare_processor(
            self.runtime.session, thread_ident, resources.thread_pool_id
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class UnboundQuentIRExecutionState:
    """
    Quent IR execution state before entering an Actor scope.

    Calling :meth:`bind_actor` adds the Actor ID and returns the corresponding
    :class:`ActorBoundQuentIRExecutionState`.
    """

    query_worker_state: QuentQueryWorkerState
    operator_id: uuid.UUID

    @classmethod
    def from_query_worker_state(
        cls, query_worker_state: QuentQueryWorkerState, operator_id: uuid.UUID
    ) -> Self:
        return cls(
            query_worker_state=query_worker_state,
            operator_id=operator_id,
        )

    def bind_actor(self, actor_id: uuid.UUID) -> ActorBoundQuentIRExecutionState:
        """Return this execution state bound to an Actor."""
        return ActorBoundQuentIRExecutionState(
            query_worker_state=self.query_worker_state,
            operator_id=self.operator_id,
            actor_id=actor_id,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class ActorBoundQuentIRExecutionState:
    """
    Quent IR execution state bound to an Actor.

    Parameters
    ----------
    query_worker_state
        State for the query on the worker performing the evaluation.
    operator_id
        ID of the physical-plan Operator being evaluated in the current
        IR context.
    actor_id
        ID of the Actor executing the Operator.
    sequence_number
        Sequence number of the input chunk being evaluated, when applicable.
    content_sizes
        Sizes of the input message's contents, when the input originated from
        a streaming channel.
    spillable
        Whether the input message was spillable, when the input originated
        from a streaming channel.
    scan_task_node_id
        Stable node ID of the scan task being evaluated, or None for
        evaluations that are not the root of a scan task.
    scan_task_node_type
        Node type of the scan task being evaluated, or None for evaluations
        that are not the root of a scan task.
    io_bytes
        Estimated number of bytes read by a scan task, used to report data
        channel usage.
    """

    query_worker_state: QuentQueryWorkerState
    operator_id: uuid.UUID
    actor_id: uuid.UUID
    sequence_number: int | None = None
    content_sizes: tuple[int, ...] | None = None
    spillable: bool | None = None
    scan_task_node_id: str | None = None
    scan_task_node_type: str | None = None
    io_bytes: int | None = None
