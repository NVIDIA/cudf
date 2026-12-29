# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
import uuid
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import pytest

import pylibcudf as plc

import cudf_polars.engine.core
from cudf_polars.dsl.ir import (
    IR,
    Distinct,
    Empty,
    GroupBy,
    Join,
    Projection,
    Sort,
    Union,
)
from cudf_polars.streaming.actor_graph.collectives import (
    ReserveOpIDs,
    collective_id_scope,
    reserve_op_id,
)
from cudf_polars.streaming.actor_graph.dispatch import generate_ir_sub_network
from cudf_polars.streaming.over import Over


def _sort_ir():
    return Sort({}, (), (), (), stable=False, zlice=None, df=Empty({}))


def _reserved_ids(ir) -> list[int]:
    with ReserveOpIDs(ir) as collective_id_map:  # pyrefly: ignore[bad-context-manager]
        return [i for ids in collective_id_map.values() for i in ids]


def test_collective_id_allocation_order() -> None:
    ir = _sort_ir()
    with collective_id_scope(), ExitStack() as reservations:
        released = _reserved_ids(ir)
        assert len(released) > 1
        assert released == list(range(len(released)))

        # Recycling must not advance the counter for IDs that have never
        # been reserved.
        acquired = [
            reservations.enter_context(reserve_op_id())
            for _ in range(len(released) + 1)
        ]
        assert acquired == [*reversed(released), len(released)]
        assert len(set(acquired)) == len(acquired)


def test_collective_id_scope_ignores_held_ids() -> None:
    with collective_id_scope(), reserve_op_id() as expected:
        pass
    # Another query (possibly on another communicator) holds an ID.
    with (
        collective_id_scope(),
        reserve_op_id(),
        collective_id_scope(),
        reserve_op_id() as op_id,
    ):
        assert op_id == expected


def test_collective_id_scope_ignores_history() -> None:
    ir = _sort_ir()
    with collective_id_scope():
        expected = _reserved_ids(ir)
    assert len(expected) > 1

    with collective_id_scope():
        # IDs are not released in reverse order of reservation, so earlier
        # queries permute the pool.
        _reserved_ids(ir)
        assert _reserved_ids(ir) != expected
        with collective_id_scope():
            assert _reserved_ids(ir) == expected


def test_collective_id_scope_per_thread() -> None:
    with collective_id_scope(), reserve_op_id() as expected:
        pass
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with collective_id_scope(), reserve_op_id():
            held.set()
            release.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        held.wait()
        with collective_id_scope(), reserve_op_id() as op_id:
            assert op_id == expected
    finally:
        release.set()
        thread.join()


def test_evaluate_on_rank_uses_fresh_scope(monkeypatch) -> None:
    with collective_id_scope(), reserve_op_id() as expected:
        pass
    seen: list[int] = []

    def fake_evaluate_on_rank(*args, **kwargs):
        with reserve_op_id() as op_id:
            seen.append(op_id)

    monkeypatch.setattr(
        cudf_polars.engine.core, "_evaluate_on_rank", fake_evaluate_on_rank
    )
    unused: Any = None
    config_options: Any = SimpleNamespace(executor=SimpleNamespace(quent_context=None))
    with reserve_op_id():
        cudf_polars.engine.core.evaluate_on_rank(
            unused, unused, unused, unused, config_options, query_id=uuid.uuid4()
        )
    assert seen == [expected]


@pytest.mark.parametrize("nchildren", [2, 3])
def test_union_reserves_one_id_per_child(nchildren) -> None:
    ir = union = Union({}, None, True, *(Empty({}) for _ in range(nchildren)))  # noqa: FBT003
    with collective_id_scope(), ReserveOpIDs(ir) as collective_id_map:  # pyrefly: ignore[bad-context-manager]
        assert len(collective_id_map[union]) == nchildren


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("default", 0),
        ("join", 3),
        ("sort", 3),
        ("groupby", 2),
        ("distinct", 2),
        ("scalar-over", 1),
        ("non-scalar-over", 2),
    ],
)
def test_required_collective_id_slots(kind, expected) -> None:
    # Reservation only needs the IR structure; no device or execution config.
    child = Empty({})
    ir: IR
    if kind == "default":
        # Bounded fanout assumes default unary actors have no cross-rank
        # dependencies. Revisit that assumption if they need collective IDs.
        ir = Projection({}, child)
        default_handler = generate_ir_sub_network.dispatch(IR)
        assert generate_ir_sub_network.dispatch(type(ir)) is default_handler
    elif kind == "join":
        ir = Join(
            {},
            (),
            (),
            ("Inner", False, None, "_right", False, "none"),
            None,
            child,
            child,
        )
    elif kind == "sort":
        ir = Sort({}, (), (), (), stable=False, zlice=None, df=child)
    elif kind == "groupby":
        ir = GroupBy({}, (), (), maintain_order=False, zlice=None, df=child)
    elif kind == "distinct":
        ir = Distinct(
            {},
            plc.stream_compaction.DuplicateKeepOption.KEEP_ANY,
            None,
            None,
            stable=False,
            df=child,
        )
    else:
        ir = Over({}, (0,), kind == "scalar-over", (), child)
    with collective_id_scope(), ReserveOpIDs(ir) as collective_id_map:  # pyrefly: ignore[bad-context-manager]
        assert len(collective_id_map.get(ir, ())) == expected
        ids = [i for slots in collective_id_map.values() for i in slots]
        assert len(ids) == len(set(ids))
