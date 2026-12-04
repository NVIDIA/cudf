# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background sampling of memory resource occupancy."""

from __future__ import annotations

import threading
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping
    from types import TracebackType

    import cudf_polars_quent as quent_bindings

    from cudf_polars.quent._runtime import QuentSession

__all__ = ["memory_resource_sampler"]


class memory_resource_sampler(AbstractContextManager[None]):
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
    This context manager is single-use. It starts each metric stream and
    records its initial sample at construction. Periodic sampling starts
    on a background thread upon entry. On exit, the sampler joins the
    thread, finalizes the metric streams, and propagates any sampling errors.
    """

    def __init__(
        self,
        resources: Mapping[uuid.UUID, Callable[[], int]],
        *,
        interval_s: float,
        quent_session: QuentSession,
        query_id: uuid.UUID,
    ) -> None:
        self._resources = resources
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self._metrics: dict[
            uuid.UUID, quent_bindings.MemoryResourceOccupancyHandle
        ] = {}
        self._errors: list[BaseException] = []
        self._entered = False

        try:
            # Record each started stream before sampling it or opening the next.
            for resource_id, read_allocated in resources.items():
                allocated = read_allocated()
                metric = quent_session.binding_context.memory_resource_occupancy_observer().handle()
                metric.started(
                    query=query_id,
                    memory=resource_id,
                )
                self._metrics[resource_id] = metric
                metric.sampled(value=allocated)

            self._thread = threading.Thread(
                target=self._run, name="cudf-polars-memory-sampler", daemon=True
            )
        except BaseException as startup_error:
            self._abort_startup(startup_error)
            raise

    def __enter__(self) -> None:
        """Start the background sampling thread."""
        if self._entered:
            raise RuntimeError("memory resource sampler can only be entered once")
        self._entered = True
        try:
            self._thread.start()
        except BaseException as startup_error:
            self._abort_startup(startup_error)
            raise

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        query_error: BaseException | None,
        _traceback: TracebackType | None,
        /,
    ) -> None:
        """Stop sampling and propagate errors from the sampler."""
        self._stop(join_thread=True)
        if not self._errors:
            return
        if query_error is not None:
            raise BaseExceptionGroup(
                "query and memory resource sampler failed", [query_error, *self._errors]
            ) from None
        if len(self._errors) == 1:
            raise self._errors[0]
        raise BaseExceptionGroup("memory resource sampler failed", self._errors)

    def _run(self) -> None:
        try:
            while not self._stop_event.wait(self._interval_s):
                for resource_id, read_allocated in self._resources.items():
                    self._metrics[resource_id].sampled(value=read_allocated())
        except BaseException as error:
            self._errors.append(error)
            self._stop_event.set()

    def _stop(self, *, join_thread: bool) -> None:
        self._stop_event.set()
        if join_thread:
            try:
                self._thread.join()
            except BaseException as error:
                self._errors.append(error)
        for metric in self._metrics.values():
            try:
                metric.stopped()
            except BaseException as error:
                self._errors.append(error)

    def _abort_startup(self, startup_error: BaseException) -> None:
        self._stop(join_thread=False)
        if self._errors:
            raise BaseExceptionGroup(
                "memory resource sampler startup failed", [startup_error, *self._errors]
            ) from None
