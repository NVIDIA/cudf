# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background sampling of memory resource occupancy."""

from __future__ import annotations

import contextlib
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Iterator, Mapping

    import cudf_polars_quent as quent_bindings

    from cudf_polars.quent._runtime import QuentSession

__all__ = ["memory_resource_sampler"]


@contextlib.contextmanager
def memory_resource_sampler(
    resources: Mapping[uuid.UUID, Callable[[], int]],
    *,
    interval_s: float,
    quent_session: QuentSession,
    query_id: uuid.UUID,
) -> Iterator[None]:
    """
    Sample memory-resource occupancy on one background thread.

    Parameters
    ----------
    resources
        Mapping from each declared sampled-memory-resource ID to a callable
        returning its current allocation in bytes.
    interval_s
        Seconds between readings. Must be positive.
    quent_session
        Quent session to use for declaring the metric stream.
    query_id
        UUID identifier for the query. The lifetime of this context should match
        the lifetime of the query execution.

    Notes
    -----
    This function handles the declaration, sampling, and finalization of the
    metric stream.

    - The declaration happens on the main thread upon entry.
    - The sampling happens on a background thread.
    - The finalization happens on the main thread upon exit.

    Raises
    ------
    ValueError
        If ``interval_s`` is not positive.
    Exception
        If the background thread raises an exception.
    """
    stop_event = threading.Event()
    metrics: dict[uuid.UUID, quent_bindings.MemoryResourceOccupancyHandle] = {}
    errors: list[BaseException] = []
    thread: threading.Thread | None = None
    thread_started = False

    def run() -> None:
        try:
            while not stop_event.wait(interval_s):
                for resource_id, read_allocated in resources.items():
                    metrics[resource_id].sampled(value=read_allocated())
        except BaseException as error:
            errors.append(error)
            stop_event.set()

    def stop() -> None:
        stop_event.set()
        if thread_started:
            try:
                assert thread is not None
                thread.join()
            except BaseException as error:
                errors.append(error)
        for metric in metrics.values():
            try:
                metric.stopped()
            except BaseException as error:
                errors.append(error)

    try:
        # Declare one metric stream per resource on the main thread, recording
        # each one before starting the next. A single background thread
        # samples all of them.
        for resource_id, read_allocated in resources.items():
            allocated = read_allocated()
            metric = quent_session.binding_context.memory_resource_occupancy_observer().handle()
            metric.started(
                query=query_id,
                memory=resource_id,
            )
            metrics[resource_id] = metric
            metric.sampled(value=allocated)

        thread = threading.Thread(
            target=run, name="cudf-polars-memory-sampler", daemon=True
        )
        thread.start()
        thread_started = True
    except BaseException as startup_error:
        stop()
        if errors:
            raise BaseExceptionGroup(
                "memory resource sampler startup failed", [startup_error, *errors]
            ) from None
        raise

    try:
        yield
    except BaseException as query_error:
        stop()
        if errors:
            raise BaseExceptionGroup(
                "query and memory resource sampler failed", [query_error, *errors]
            ) from None
        raise
    else:
        stop()
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("memory resource sampler failed", errors)
