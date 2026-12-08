# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for Quent context state.

In general, integration tests are preferred for Quent testing. But these unit
test cover areas that are relatively difficult to trigger through normal
execution.
"""

from __future__ import annotations

import dataclasses
import re
import uuid
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    MemoryEventBatch,
    ReservationEvent,
)

import cudf_polars.quent._runtime as quent_runtime
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.engine.spmd import synchronize_quent_reset_contexts
from cudf_polars.quent._context import (
    ActorBoundQuentIRExecutionState,
    QuentConfig,
    QuentQueryConfig,
    QuentQueryWorkerState,
    UnboundQuentIRExecutionState,
)
from cudf_polars.quent._reservation_deltas import ReservationDeltaIngestor
from cudf_polars.quent._reservation_sites import ReservationSite

if TYPE_CHECKING:
    from rapidsmpf.memory.reservation_events import ReservationContext


def test_context_serialization_roundtrip(tmp_path) -> None:
    context = QuentConfig(
        engine_id=uuid.uuid4(),
        output_root=str(tmp_path),
        query=QuentQueryConfig(
            query_group_id=uuid.uuid4(),
            query_group_name="group",
            query_name="query",
        ),
    )

    assert QuentConfig._deserialize(context._serialize()) == context


@pytest.mark.parametrize(
    "existing_enabled,new_enabled",
    [
        pytest.param(False, True, id="enable"),
        pytest.param(True, True, id="replace"),
        pytest.param(True, False, id="disable"),
    ],
)
def test_synchronize_quent_reset_contexts(
    quent_context: QuentConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    existing_enabled: bool,
    new_enabled: bool,
) -> None:
    existing_context = quent_context if existing_enabled else None
    new_context = (
        dataclasses.replace(quent_context, engine_id=uuid.uuid4())
        if new_enabled
        else None
    )

    def fake_all_gather(*args: object) -> list[bytes]:
        data = args[-1]
        assert isinstance(data, bytes)
        return [data, b""]

    monkeypatch.setattr(
        "cudf_polars.engine.spmd.all_gather_host_data",
        fake_all_gather,
    )

    synchronized = synchronize_quent_reset_contexts(
        comm=MagicMock(nranks=2, rank=0),
        context=MagicMock(),
        existing_context=existing_context,
        new_context=new_context,
    )

    assert synchronized == (existing_context, new_context)


def test_ir_execution_state_bind_actor() -> None:
    actor_id = uuid.uuid4()
    state = UnboundQuentIRExecutionState(
        query_worker_state=QuentQueryWorkerState(
            runtime=MagicMock(), query_id=uuid.uuid4()
        ),
        operator_id=uuid.uuid4(),
    )

    actor_state = state.bind_actor(actor_id)

    assert isinstance(actor_state, ActorBoundQuentIRExecutionState)
    assert actor_state.actor_id == actor_id
    assert actor_state.query_worker_state is state.query_worker_state
    assert actor_state.operator_id == state.operator_id

    ir_context = IRExecutionContext(actor_bound_quent_ir_execution_state=actor_state)
    token = ir_context.maybe_reservation_context(ReservationSite.EVALUATE_MAIN)
    assert token is not None
    assert ir_context.maybe_reservation_context(ReservationSite.EVALUATE_MAIN) == token
    other_token = ir_context.maybe_reservation_context(ReservationSite.DATA_FORWARD)

    assert other_token != token
    assert state.query_worker_state.resolve_reservation_context(token) == (
        actor_id,
        "evaluate.main",
    )
    assert actor_state.query_worker_state.reservation_context_tokens == (
        token,
        other_token,
    )


def test_drain_preserves_attribution_until_query_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quent = pytest.importorskip("cudf_polars_quent")
    monkeypatch.setattr(quent, "timestamp", lambda: 120)
    context = MagicMock()
    worker_id = uuid.uuid4()
    buffer_resource = MagicMock()
    runtime = quent_runtime.QuentWorkerRuntime(
        config=MagicMock(),
        session=MagicMock(),
        worker_resources=MagicMock(worker_id=worker_id),
        worker_handle=None,
        buffer_resource=buffer_resource,
        reservation_ingestor=ReservationDeltaIngestor(
            context, worker_id, {"device": uuid.uuid4()}
        ),
    )
    occupancy_observer = context.reservation_occupancy_observer.return_value
    occupancy = occupancy_observer.handle.return_value.into_dynamic.return_value

    def batch(
        token: ReservationContext, timestamp: int, delta: int
    ) -> MemoryEventBatch:
        return MemoryEventBatch(
            reservation_events=[
                ReservationEvent(
                    timestamp_ns=timestamp,
                    reservation_context=token,
                    memory_type=MemoryType.DEVICE,
                    byte_delta=delta,
                )
            ],
        )

    with runtime.query(uuid.uuid4()) as state:
        actor_id = uuid.uuid4()
        token = state.create_reservation_context(
            actor_id, ReservationSite.EVALUATE_MAIN
        )
        buffer_resource.drain_memory_events.return_value = batch(token, 100, 8)
        runtime.drain_memory_events()

        occupancy.created_at.assert_called_once_with(
            100, worker=worker_id, actor=actor_id, site="evaluate.main"
        )
        occupancy.released_at.assert_not_called()
        buffer_resource.drain_memory_events.return_value = batch(token, 110, -3)

    assert occupancy.held_at.call_args.kwargs["memory"]["data"]["bytes"] == 5
    occupancy.released_at.assert_called_once_with(120)

    buffer_resource.drain_memory_events.return_value = batch(token, 130, 8)
    runtime.drain_memory_events()
    occupancy_observer.handle.assert_called_once()


def test_unattributed_reservation_context() -> None:
    assert (
        IRExecutionContext().maybe_reservation_context(ReservationSite.EVALUATE_MAIN)
        is None
    )


def test_reservation_site_values_are_unique_lowercase_dotted() -> None:
    values = [site.value for site in ReservationSite.__members__.values()]
    assert len(values) == len(set(values))
    assert all(re.fullmatch(r"[a-z]+(?:\.[a-z]+)*", value) for value in values)


def test_quent_controller_create_closes_collector_on_failure(
    quent_context: QuentConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collector = MagicMock(address="127.0.0.1:1234")
    monkeypatch.setattr(
        quent_runtime,
        "start_collector",
        MagicMock(return_value=collector),
    )
    monkeypatch.setattr(
        quent_runtime,
        "QuentSession",
        MagicMock(side_effect=RuntimeError("session creation failed")),
    )

    with pytest.raises(RuntimeError, match="session creation failed"):
        quent_runtime.QuentControllerRuntime.create(
            quent_context,
            backend="test",
        )

    collector.close.assert_called_once_with(timeout=10.0)
