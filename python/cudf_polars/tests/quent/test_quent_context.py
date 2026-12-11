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
from unittest.mock import MagicMock

import pytest

from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer_resource import (
    MemoryEventBatch,
    SpillEvent,
    SpillReason,
)
from rapidsmpf.memory.reservation_events import ReservationContext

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
from cudf_polars.quent._reservation_sites import ReservationSite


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

    assert other_token is not None
    assert other_token != token
    for context, site in (
        (token, ReservationSite.EVALUATE_MAIN),
        (other_token, ReservationSite.DATA_FORWARD),
    ):
        attribution = state.query_worker_state.resolve_reservation_context(context)
        assert attribution is not None
        assert attribution[0] == actor_id
        assert attribution[1] is site


def test_materialization_spill_attribution_survives_actor_exit() -> None:
    pytest.importorskip("cudf_polars_quent")
    context = MagicMock()
    worker_id = uuid.uuid4()
    buffer_resource = MagicMock()
    worker_handle = MagicMock()
    runtime = quent_runtime.QuentWorkerRuntime(
        config=MagicMock(),
        session=MagicMock(binding_context=context),
        worker_resources=MagicMock(
            worker_id=worker_id,
            reservable_memory_ids={},
            spill_channel_ids={("device", "host"): uuid.uuid4()},
        ),
        worker_handle=worker_handle,
    )
    spill = context.spill_observer.return_value.handle.return_value

    def batch(token: ReservationContext, timestamp: int) -> MemoryEventBatch:
        return MemoryEventBatch(
            reservation_events=[],
            dropped_spill_event_count=1,
            spill_events=[
                SpillEvent(
                    start_ns=timestamp,
                    end_ns=timestamp + 1,
                    reason=SpillReason.DEVICE_RESERVATION,
                    trigger=token,
                    owner=ReservationContext(),
                    source_type=MemoryType.DEVICE,
                    destination_type=MemoryType.HOST,
                    bytes=8,
                )
            ],
        )

    ir = MagicMock()
    operator_id = uuid.uuid4()
    with runtime.query(uuid.uuid4(), buffer_resource) as state:
        with IRExecutionContext().maybe_result_materialization_context(
            ir,
            buffer_resource,
            quent_query_worker_state=state,
            quent_operator_map={ir: operator_id},
        ) as token:
            assert token is not None
            observer = context.actor_observer.return_value
            (actor_id,) = observer.handle.call_args.args
            observer.handle.return_value.started.assert_called_once_with(
                operator=operator_id, worker=worker_id
            )
            buffer_resource.drain_memory_events.return_value = batch(token, 100)

        assert spill.transferring_at.call_count == 1
        assert spill.transferring_at.call_args.kwargs["trigger"] == actor_id
        assert (
            spill.transferring_at.call_args.kwargs["trigger_site"]
            == "result.materialize"
        )
        buffer_resource.stop_memory_event_recording.return_value = batch(token, 110)

    assert spill.transferring_at.call_count == 2
    assert spill.transferring_at.call_args.kwargs["trigger"] == actor_id

    with runtime.query(uuid.uuid4(), buffer_resource) as next_state:
        assert next_state.resolve_reservation_context(token) is None
        buffer_resource.stop_memory_event_recording.return_value = MemoryEventBatch(
            reservation_events=[]
        )
    runtime.close()
    worker_handle.exit.assert_called_once_with(
        dropped_reservation_event_count=0, dropped_spill_event_count=2
    )


def test_unattributed_reservation_context() -> None:
    context = IRExecutionContext()
    assert context.maybe_reservation_context(ReservationSite.EVALUATE_MAIN) is None
    with context.maybe_result_materialization_context(
        MagicMock(),
        MagicMock(),
        quent_query_worker_state=None,
        quent_operator_map=None,
    ) as token:
        assert token is None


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
