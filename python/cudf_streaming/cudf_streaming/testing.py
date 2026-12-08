# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Testing utilities for cudf_streaming."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import pylibcudf

from rmm.pylibrmm.stream import DEFAULT_STREAM

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rapidsmpf.memory.buffer_resource import (
        BufferResource,
        ReservationEvent,
    )
    from rmm.pylibrmm.stream import Stream


@contextmanager
def record_reservation_events(
    br: BufferResource,
) -> Iterator[list[ReservationEvent]]:
    """
    Record the reservation events of a buffer resource while in the context.

    Works with rapidsmpf versions before and after the reservation-event
    recording methods were renamed to ``*_memory_event_recording``.

    Parameters
    ----------
    br
        The buffer resource to record.

    Yields
    ------
    A list that is filled with the recorded reservation events on exit.
    """
    events: list[ReservationEvent] = []
    if hasattr(br, "start_memory_event_recording"):
        br.start_memory_event_recording()
        try:
            yield events
        finally:
            events.extend(br.stop_memory_event_recording().reservation_events)
    else:
        br.start_reservation_event_recording()
        try:
            yield events
        finally:
            events.extend(br.stop_reservation_event_recording().events)


def assert_eq(
    left: pylibcudf.Table,
    right: pylibcudf.Table,
    *,
    sort_rows: int | None = None,
    stream: Stream | None = None,
) -> None:
    """
    Assert that two tables are equivalent using pylibcudf.

    Parameters
    ----------
    left
        plc.Table to compare.
    right
        plc.Table to compare.
    sort_rows
        If not None, sort both tables by this column before comparing.
        An ``int`` is treated as a column index.
    stream
        CUDA stream to use for the comparison.

    Raises
    ------
    AssertionError
        If the two tables do not compare equal.
    """
    if stream is None:
        stream = DEFAULT_STREAM

    if sort_rows is not None:
        column_order = [pylibcudf.types.Order.ASCENDING]
        null_precedence = [pylibcudf.types.NullOrder.BEFORE]
        left = pylibcudf.sorting.stable_sort_by_key(
            left,
            pylibcudf.Table([left.columns()[sort_rows]]),
            column_order,
            null_precedence,
            stream=stream,
        )
        right = pylibcudf.sorting.stable_sort_by_key(
            right,
            pylibcudf.Table([right.columns()[sort_rows]]),
            column_order,
            null_precedence,
            stream=stream,
        )
    if not pylibcudf.table_equality.tables_equal(left, right, stream=stream):
        raise AssertionError(f"Table are not equal with {sort_rows=}")
