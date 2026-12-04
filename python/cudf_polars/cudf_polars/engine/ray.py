# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RapidsMPF streaming engine running on a Ray cluster."""

from __future__ import annotations

import contextlib
import functools
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import ray
import ray.exceptions
import ucxx._lib.libucxx as ucx_api

import polars as pl

import rmm.mr
from rapidsmpf import bootstrap
from rapidsmpf.communicator.ucxx import barrier, get_root_ucxx_address, new_communicator
from rapidsmpf.config import Options
from rapidsmpf.progress_thread import ProgressThread
from rapidsmpf.statistics import Statistics
from rapidsmpf.streaming.core.context import Context

from cudf_polars.engine import persisted_result, rank_local_store
from cudf_polars.engine.core import (
    ClusterInfo,
    StreamingEngine,
    check_reserved_keys,
    drop_if_replicated,
    evaluate_on_rank,
    make_kvikio_monitor,
    reset_kvikio_monitor,
    reset_statistics_from_options,
    resolve_rapidsmpf_options,
    take_io_summary,
)
from cudf_polars.engine.hardware_binding import (
    HardwareBindingPolicy,
    bind_to_gpu,
)
from cudf_polars.engine.persisted_result import (
    PersistedBackend,
    execute_persisted_query,
)
from cudf_polars.quent._runtime import (
    QuentControllerRuntime,
    QuentWorkerRuntime,
)
from cudf_polars.unstable import unstable
from cudf_polars.utils.cleanup import run_cleanup_steps
from cudf_polars.utils.config import (
    MemoryResourceConfig,
    RayContext,
    configure_kvikio,
    resolve_kvikio_executor_options,
    resolve_quent_context,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import kvikio
    from ray import ObjectRef
    from ray.actor import ActorHandle

    from cudf_streaming.channel_metadata import ChannelMetadata
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.rmm_resource_adaptor import RmmResourceAdaptor

    import cudf_polars.quent
    from cudf_polars.dsl.ir import IR
    from cudf_polars.engine.core import T
    from cudf_polars.engine.options import StreamingOptions
    from cudf_polars.engine.persisted_result import PersistedQueryResult
    from cudf_polars.quent._context import QuentQueryWorkerState
    from cudf_polars.streaming.parallel import ConfigOptions
    from cudf_polars.utils.config import StreamingExecutor


# Bound lifecycle and diagnostic RPCs so a failed rank cannot strand cleanup.
# Query execution remains unbounded because valid workloads may run much longer.
RAY_CONTROL_PLANE_TIMEOUT_SECONDS = 30.0


class RayPersistedBackend(PersistedBackend):
    """Persisted-result backend for Ray."""

    def __init__(self, uid: str, rank_actors: list[ActorHandle[RankActor]]) -> None:
        self._uid = uid
        self._rank_actors = rank_actors

    def execute_persisted(
        self,
        ir: IR,
        config_options: ConfigOptions[StreamingExecutor],
        query_id: uuid.UUID,
    ) -> list[int]:
        """Run the query on every actor (see :class:`PersistedBackend`)."""
        actor_config_options = config_options.drop_unserializable()
        quent_context = config_options.executor.quent_context
        ray_context = config_options.executor.ray_context
        assert ray_context is not None
        quent_runtime = ray_context.quent_controller_runtime
        if quent_context is not None:
            assert quent_runtime is not None
            query_scope: contextlib.AbstractContextManager = quent_runtime.query(
                query_id, query_config=quent_context.query
            )
        else:
            query_scope = contextlib.nullcontext()
        ir_ref = ray.put(ir)
        try:
            with query_scope:
                return ray.get(
                    [
                        actor.execute_persisted.remote(
                            self._uid, ir_ref, actor_config_options, query_id=query_id
                        )
                        for actor in self._rank_actors
                    ]
                )
        except Exception:
            # An actor may have failed after others already stored their
            # partition. Drop the query on every actor (idempotent) to avoid
            # orphaning GPU partitions, then re-raise. drop_persisted suppresses
            # its own failures, so no outer guard is needed here.
            self.drop_persisted(query_id)
            raise

    def drop_persisted(self, query_id: uuid.UUID) -> None:
        """Drop the query's partitions on every actor (see :class:`PersistedBackend`)."""
        # Suppress failures so cleanup (GC finalizer / explicit release) never
        # raises when the actors are already gone (engine shutdown or actor death).
        with contextlib.suppress(Exception):
            ray.get(
                [
                    actor.drop_persisted.remote(self._uid, query_id)
                    for actor in self._rank_actors
                ],
                timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
            )


def evaluate_pipeline_ray_mode(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    collect_metadata: bool = False,
    query_id: uuid.UUID,
) -> tuple[pl.DataFrame, list[ChannelMetadata] | None]:
    """
    Evaluate a RapidsMPF streaming pipeline in Ray mode.

    The pre-lowered IR is dispatched to every :class:`RankActor` in the
    Ray cluster.  Each actor collectively lowers the graph (rank 0
    gathers statistics; all ranks allgather them) and then executes the
    resulting pipeline on its local GPU.  Per-rank outputs are
    concatenated on the client before being returned.

    Parameters
    ----------
    ir
        The pre-lowered IR node.
    config_options
        Executor configuration, including the rapidsmpf context and the
        Python thread-pool executor used to drive the actor network.
    collect_metadata
        Whether to collect runtime metadata.
    query_id
        A unique identifier for the query.

    Returns
    -------
    result
        Concatenated output from all Ray actors as a Polars DataFrame.
    metadata
        Collected channel metadata if ``collect_metadata`` is ``True``,
        otherwise ``None``.

    Raises
    ------
    RuntimeError
        If ``config_options.executor.ray_context`` is not set.
    """
    if config_options.executor.ray_context is None:
        raise RuntimeError("ray_context must be set when cluster='ray'")
    rank_actors = config_options.executor.ray_context.rank_actors
    actor_config_options = config_options.drop_unserializable()
    quent_context = config_options.executor.quent_context
    quent_runtime = config_options.executor.ray_context.quent_controller_runtime
    if quent_context is not None:
        assert quent_runtime is not None
        query_scope: contextlib.AbstractContextManager = quent_runtime.query(
            query_id, query_config=quent_context.query
        )
    else:
        query_scope = contextlib.nullcontext()

    # Serialize the IR into the Ray object store so actors fetch by reference
    # instead of receiving N copies.
    ir_ref = ray.put(ir)
    # `result` is in actor order, which is NOT rank order, so each actor
    # reports its rank and the partitions are sorted before concatenation.
    with query_scope:
        result: list[tuple[int, pl.DataFrame, list[ChannelMetadata] | None]] = ray.get(
            [
                rank.evaluate_polars_ir.remote(
                    ir_ref,
                    actor_config_options,
                    collect_metadata=collect_metadata,
                    quent_context=config_options.executor.quent_context,
                    query_id=query_id,
                )
                for rank in rank_actors
            ]
        )
    ranked: list[tuple[int, pl.DataFrame]] = []
    metadata_collector: list[ChannelMetadata] = []
    for rank, df, md in result:
        ranked.append((rank, df))
        if md is not None:
            metadata_collector.extend(md)
    ranked.sort(key=lambda pair: pair[0])
    dfs = [df for _, df in ranked]

    return pl.concat(dfs), metadata_collector or None


@ray.remote(
    max_restarts=0,
    max_task_retries=0,
    num_cpus=0,
    num_gpus=1,
)
class RankActor:
    """
    Ray actor that owns one GPU and participates in a RapidsMPF cluster.

    Each actor manages its own memory resource, communicator, streaming context,
    etc. Collectively, the actors form an SPMD execution cluster used by the
    client-side Ray integration.

    Parameters
    ----------
    nranks
        Total number of actors, typically one per GPU in the Ray cluster.
    rapidsmpf_options_as_bytes
        Serialized RapidsMPF options produced by
        :meth:`rapidsmpf.config.Options.serialize`.
    num_py_executors
        Maximum number of threads for the actor's Python thread-pool executor.
        ``None`` lets :class:`~concurrent.futures.ThreadPoolExecutor` choose.
    hardware_binding
        Policy controlling topology-aware hardware binding.
    memory_resource_config
        Optional RMM memory resource configuration. If ``None``, defaults to
        :meth:`cudf_polars.utils.config.MemoryResourceConfig.default`.

    Notes
    -----
    Calls :func:`~cudf_polars.engine.hardware_binding.bind_to_gpu` at construction
    time, before RMM and communicator initialisation, so that CPU affinity, NUMA
    memory policy, and ``UCX_NET_DEVICES`` are set as early as possible.
    """

    def __init__(
        self,
        *,
        nranks: int,
        rapidsmpf_options_as_bytes: bytes,
        num_py_executors: int,
        kvikio_nthreads: int | None,
        kvikio_statistics: bool,
        kvikio_remote_io_backend: kvikio.RemoteIOBackend,
        kvikio_task_size: int,
        kvikio_bounce_buffer_bytes: int,
        kvikio_reactor_count: int,
        kvikio_request_ceiling: int,
        hardware_binding: HardwareBindingPolicy,
        memory_resource_config: MemoryResourceConfig | None,
        worker_id: uuid.UUID,
    ) -> None:
        bind_to_gpu(hardware_binding)
        configure_kvikio(
            kvikio_nthreads,
            remote_io_backend=kvikio_remote_io_backend,
            task_size=kvikio_task_size,
            bounce_buffer_bytes=kvikio_bounce_buffer_bytes,
            reactor_count=kvikio_reactor_count,
            request_ceiling=kvikio_request_ceiling,
        )
        memory_resource_config = (
            memory_resource_config or MemoryResourceConfig.default()
        )
        self._base_mr: rmm.mr.DeviceMemoryResource | None = (
            memory_resource_config.create_memory_resource()
        )
        self._mr: RmmResourceAdaptor | None = (
            None  # set after `Context` is built (below).
        )
        self._rapidsmpf_options: Options = Options.deserialize(
            rapidsmpf_options_as_bytes
        )
        self._rapidsmpf_statistics = Statistics.from_options(self._rapidsmpf_options)
        self._kvikio_monitor = make_kvikio_monitor(enabled=kvikio_statistics)
        self._nranks: int = nranks
        self._py_executor = ThreadPoolExecutor(
            max_workers=num_py_executors,
            thread_name_prefix="ray-executor",
        )
        self._comm: Communicator | None = None
        self._ctx: Context | None = None
        self._quent_worker_runtime: QuentWorkerRuntime | None = None
        self._worker_id = worker_id

    def setup_root(self) -> bytes:
        """
        Initialize this actor as the root rank.

        The root actor creates a new UCXX communicator and returns the
        serialized root address, which must be passed to :meth:`setup_worker`
        on all actors to complete communicator setup.

        Returns
        -------
        Serialized UCXX root address for communicator bootstrap.
        """
        self._comm = new_communicator(
            nranks=self._nranks,
            ucx_worker=None,
            root_ucxx_address=None,
            options=self._rapidsmpf_options,
            progress_thread=ProgressThread(self._rapidsmpf_statistics),
        )
        return get_root_ucxx_address(self._comm)

    def setup_worker(
        self,
        root_ucxx_address_as_bytes: bytes,
    ) -> None:
        """
        Complete communicator bootstrap and create the streaming context.

        This method must be called concurrently on all actors, including the
        root. Non-root actors connect to the root using the provided UCXX
        address. Once all ranks have joined, the actors synchronize with a
        barrier and create their RapidsMPF streaming contexts.

        Parameters
        ----------
        root_ucxx_address_as_bytes
            Serialized UCXX root address returned by :meth:`setup_root`.
        """
        if self._comm is None:
            root_ucxx_address = ucx_api.UCXAddress.create_from_buffer(
                root_ucxx_address_as_bytes
            )
            self._comm = new_communicator(
                nranks=self._nranks,
                ucx_worker=None,
                root_ucxx_address=root_ucxx_address,
                options=self._rapidsmpf_options,
                progress_thread=ProgressThread(self._rapidsmpf_statistics),
            )
        barrier(self._comm)
        assert self._base_mr is not None
        self._ctx = Context.from_options(
            self._comm.logger,
            self._base_mr,
            self._rapidsmpf_options,
            self._rapidsmpf_statistics,
        )
        # Replace the plain base MR with the Context's internal tracking
        # adaptor so subsequent uses of `self._mr` (including the next
        # `Context.from_options` call in `reset`) share the same tracking
        # adaptor; also install it as the current RMM device resource so
        # libcudf temporary allocations use the same memory resource.
        self._mr = self._ctx.br().device_mr_adaptor()
        rmm.mr.set_current_device_resource(self._mr)

    def update_quent(
        self,
        quent_context: cudf_polars.quent.QuentConfig | None,
        collector_address: str | None,
    ) -> None:  # pragma: no cover - runs in a Ray actor process
        """
        Replace this actor's Quent worker runtime.

        Pass ``None`` for both arguments to clear an existing runtime
        without starting a new one.
        """
        if self._quent_worker_runtime is not None:
            try:
                self._quent_worker_runtime.close()
            finally:
                self._quent_worker_runtime = None
        if quent_context is not None and collector_address is not None:
            assert self._comm is not None
            assert self._ctx is not None
            assert self._mr is not None
            self._quent_worker_runtime = QuentWorkerRuntime.create(
                quent_context,
                collector_address,
                worker_id=self._worker_id,
                rank=self._comm.rank,
                nranks=self._nranks,
                instance_name=f"RankActor-{self._worker_id.hex[:8]}",
                br=self._ctx.br(),
            )

    def reset(
        self,
        *,
        rapidsmpf_options_as_bytes: bytes,
        kvikio_nthreads: int | None,
        kvikio_statistics: bool,
        kvikio_remote_io_backend: kvikio.RemoteIOBackend,
        kvikio_task_size: int,
        kvikio_bounce_buffer_bytes: int,
        kvikio_reactor_count: int,
        kvikio_request_ceiling: int,
    ) -> None:
        """
        Rebuild the streaming Context with new options.

        Must be called collectively on all actors. A barrier ensures no
        rank tears down its Context while peers may still be using it.

        Parameters
        ----------
        rapidsmpf_options_as_bytes
            Serialized :class:`Options` to install.
        kvikio_nthreads
            Number of kvikio threads to configure on this worker process.
            ``None`` defers to kvikio's own built-in default.
        kvikio_statistics
            Whether to collect KvikIO I/O statistics on this rank.
        kvikio_remote_io_backend
            The kvikio remote I/O backend to configure on this worker process.
        kvikio_task_size
            Size, in bytes, of the kvikio task size to configure on this worker process.
        kvikio_bounce_buffer_bytes
            Size, in bytes, of the kvikio bounce buffer to configure on this worker process.
        kvikio_reactor_count
            Number of ``MULTI_POLL`` reactor threads to configure on this worker process.
        kvikio_request_ceiling
            ``MULTI_POLL`` concurrent-request ceiling to configure on this worker process.
        """
        if self._ctx is None:
            raise RuntimeError("reset() requires setup_worker() to have run")
        configure_kvikio(
            kvikio_nthreads,
            remote_io_backend=kvikio_remote_io_backend,
            task_size=kvikio_task_size,
            bounce_buffer_bytes=kvikio_bounce_buffer_bytes,
            reactor_count=kvikio_reactor_count,
            request_ceiling=kvikio_request_ceiling,
        )
        assert self._comm is not None
        # Collective: all ranks idle before any rank tears down its Context.
        if self._comm.nranks > 1:
            barrier(self._comm)
        # Drop persisted partitions before tearing down the Context.
        rank_local_store.close_all()
        self._ctx.shutdown()
        self._ctx = None
        self._rapidsmpf_options = Options.deserialize(rapidsmpf_options_as_bytes)
        self._rapidsmpf_statistics = reset_statistics_from_options(
            self._rapidsmpf_statistics, self._rapidsmpf_options
        )
        self._rapidsmpf_statistics.clear()
        self._kvikio_monitor = reset_kvikio_monitor(
            self._kvikio_monitor, enabled=kvikio_statistics
        )
        assert self._base_mr is not None
        self._ctx = Context.from_options(
            self._comm.logger,
            self._base_mr,
            self._rapidsmpf_options,
            self._rapidsmpf_statistics,
        )
        # Refresh `self._mr` and the current RMM device resource to point at
        # the new Context's tracking adaptor; the previous adaptor was tied
        # to the now-shutdown Context.
        self._mr = self._ctx.br().device_mr_adaptor()
        rmm.mr.set_current_device_resource(self._mr)
        if self._quent_worker_runtime is not None:
            self._quent_worker_runtime.update_buffer_resource(self._ctx.br())

    def shutdown(self) -> None:
        """
        Release actor-owned resources and exit the process.

        Raises `ray.exceptions.RayActorError`.
        """
        # First, so that a failure below cannot leave it counting.
        if self._kvikio_monitor is not None:
            self._kvikio_monitor.stop()
            self._kvikio_monitor = None
        self._py_executor.shutdown(wait=True, cancel_futures=True)
        # Release resources in dependency order before exit_actor() terminates
        # the process. Shut down the Context explicitly on the same thread
        # that constructed it.
        try:
            # Drop persisted partitions before tearing down the Context.
            rank_local_store.close_all()
            if self._ctx is not None:
                self._ctx.shutdown()
        finally:
            self._ctx = None
            self._comm = None
            self._mr = None
            self._base_mr = None
            ray.actor.exit_actor()

    def get_info(self) -> tuple[int, ClusterInfo]:
        """
        Return this actor's rank and diagnostic information about its placement.

        Returns
        -------
        The communicator rank and diagnostic information about this actor's
        placement and state.
        """
        assert self._comm is not None
        return self._comm.rank, ClusterInfo.local()

    def get_statistics(self, *, clear: bool = False) -> tuple[int, Statistics]:
        """
        Return this rank's index and :class:`~rapidsmpf.statistics.Statistics`.

        The returned object is pickled by Ray when sent to the client, so the
        caller receives a detached copy.

        Parameters
        ----------
        clear
            If ``True``, clear this rank's statistics after returning a copy.

        Returns
        -------
        The communicator rank and its Statistics object (a detached copy if
        ``clear`` is True).
        """
        assert self._ctx is not None
        assert self._comm is not None
        stats = self._ctx.statistics()
        if clear:
            # Return a deep copy so it survives the in-place clear of `stats`.
            detached = stats.copy()
            stats.clear()
            return self._comm.rank, detached
        return self._comm.rank, stats

    def get_io_summary(
        self, *, clear: bool = False
    ) -> tuple[int, kvikio.Summary | None]:
        """
        Return this rank's index and its kvikio I/O totals.

        Parameters
        ----------
        clear
            If ``True``, restart this rank's measured span after reading.

        Returns
        -------
        This rank's index, and its totals or ``None`` if it is not counting.
        """
        assert self._comm is not None
        return self._comm.rank, take_io_summary(self._kvikio_monitor, clear=clear)

    def evaluate_polars_ir(
        self,
        ir: IR,
        config_options: ConfigOptions[StreamingExecutor],
        *,
        collect_metadata: bool,
        quent_context: cudf_polars.quent.QuentConfig | None,
        query_id: uuid.UUID,
    ) -> tuple[int, pl.DataFrame, list[ChannelMetadata] | None]:
        """
        Lower and execute a Polars IR query on this actor's GPU.

        The pre-lowered IR is collectively lowered across all actors
        (rank 0 gathers scan statistics, all ranks allgather them, then
        each rank lowers independently) and executed as a RapidsMPF
        actor network.

        Parameters
        ----------
        ir
            The pre-lowered IR tree.
        config_options
            Executor configuration forwarded from the client.
        collect_metadata
            If ``True``, collect channel metadata during execution.
        quent_context
            The client's current quent context.
        query_id
            Unique identifier for the query, propagated into actor traces.

        Returns
        -------
        rank
            This actor's communicator rank, which the client sorts by so that
            the concatenated result does not depend on actor order.
        result
            This rank's output partition as a Polars DataFrame.
        metadata
            Collected channel metadata if ``collect_metadata`` is ``True``,
            otherwise ``None``.

        Raises
        ------
        RuntimeError
            If :meth:`setup_worker` has not been called first.
        """
        if self._ctx is None or self._comm is None:
            raise RuntimeError("setup_worker must be called before evaluate_polars_ir")
        # Ray transfers the returned Polars DataFrame back to the client via the
        # object store (pickle / Arrow IPC). The DataFrame is already on CPU at
        # this point (to_polars() copies the result off-GPU), so no GPU memory
        # crosses process boundaries.
        query_scope: contextlib.AbstractContextManager[QuentQueryWorkerState | None] = (
            contextlib.nullcontext()
        )
        if quent_context is not None:
            assert self._quent_worker_runtime is not None
            query_scope = self._quent_worker_runtime.query(query_id)
        # evaluate_on_rank always collects metadata internally so we can read
        # metadata[-1].duplicated to decide whether to suppress this rank's
        # output. The client concatenates each rank's result, so without this
        # dedup an output marked duplicated=True would appear N times. The
        # external collect_metadata parameter still controls whether the
        # collected list is returned to the client (see the return statement),
        # which is the cost we care about saving when the caller doesn't need
        # the metadata.
        with query_scope as quent_query_worker_state:
            gpu_df, metadata = evaluate_on_rank(
                self._ctx,
                self._comm,
                self._py_executor,
                ir,
                config_options,
                quent_query_worker_state=quent_query_worker_state,
                query_id=query_id,
            )
        gpu_df = drop_if_replicated(gpu_df, self._comm.rank, metadata)
        return (
            self._comm.rank,
            gpu_df.to_polars(),
            metadata if collect_metadata else None,
        )

    def execute_persisted(
        self,
        uid: str,
        ir: IR,
        config_options: ConfigOptions[StreamingExecutor],
        *,
        query_id: uuid.UUID,
    ) -> int:
        """
        Execute a query, keeping this rank's partition GPU-resident on this actor.

        Parameters
        ----------
        uid
            The producing engine's store uid on this actor.
        ir
            The pre-lowered IR tree.
        config_options
            Executor configuration forwarded from the client.
        query_id
            Unique identifier for the query.

        Returns
        -------
        This actor's communicator rank.

        Raises
        ------
        RuntimeError
            If :meth:`setup_worker` has not been called first.
        """
        if self._ctx is None or self._comm is None:
            raise RuntimeError("setup_worker must be called before execute_persisted")
        query_scope: contextlib.AbstractContextManager[QuentQueryWorkerState | None] = (
            contextlib.nullcontext()
        )
        if config_options.executor.quent_context is not None:
            assert self._quent_worker_runtime is not None
            query_scope = self._quent_worker_runtime.query(query_id)
        with query_scope as quent_query_worker_state:
            return persisted_result.evaluate_and_persist(
                uid,
                self._ctx,
                self._comm,
                self._py_executor,
                ir,
                config_options,
                query_id,
                # Partitions are gathered to the client and concatenated, so a
                # duplicated output is deduplicated to a single copy.
                deduplicate_replicated=True,
                quent_query_worker_state=quent_query_worker_state,
            )

    def drop_persisted(self, uid: str, query_id: uuid.UUID) -> None:
        """Drop this query's partitions from this engine's store (idempotent)."""
        rank_local_store.drop_query(uid, query_id)

    def _run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        return func(*args, **kwargs)

    def _run_with_rank(
        self, func: Callable[..., T], *args: Any, **kwargs: Any
    ) -> tuple[int, T]:
        assert self._comm is not None
        return self._comm.rank, func(*args, **kwargs)


def get_num_gpus_in_ray_cluster() -> int:
    """
    Return the number of free GPUs available for Ray actor creation.

    Raises
    ------
    RuntimeError
        If not all GPUs in the Ray cluster are free at startup.
    RuntimeError
        If no GPUs are available in the Ray cluster.
    """
    total_gpus = int(ray.cluster_resources().get("GPU", 0.0))
    # Note: available_resources() returns a snapshot and is inherently racy.
    # This is only a best-effort guard, another process could claim GPUs between
    # this check and actor creation. That is fine here, because the snapshot
    # simply determines the number of ranks used for this cluster instance.
    free_gpus = int(ray.available_resources().get("GPU", 0.0))
    if total_gpus != free_gpus:
        raise RuntimeError(
            "Ray execution expects all GPUs in the Ray cluster to be available at startup"
        )
    if free_gpus == 0:
        raise RuntimeError("No available GPUs in the Ray cluster at startup")
    return free_gpus


def _wait_for_actor_shutdown(
    actor: ActorHandle[Any], ref: ObjectRef[Any], deadline: float
) -> None:
    """Wait for graceful actor exit, force-killing it on timeout."""
    timeout = max(0.0, deadline - time.monotonic())
    try:
        ray.get(ref, timeout=timeout)
    except ray.exceptions.RayActorError:  # pragma: no cover
        pass
    except ray.exceptions.GetTimeoutError:  # pragma: no cover
        ray.kill(actor, no_restart=True)
        raise


def _shutdown_ray(
    rank_actors: list[ActorHandle[RankActor]],
    quent_close: Callable[[], object] | None,
    *,
    shutdown_ray: bool,
) -> None:
    """Release Ray resources in dependency order."""
    ray_running = ray.is_initialized()
    steps: list[Callable[[], object]] = []
    if ray_running and quent_close is not None:
        steps.append(quent_close)  # pragma: no cover - same cleanup as reset

    if ray_running:

        def shutdown_actors() -> None:
            deadline = time.monotonic() + RAY_CONTROL_PLANE_TIMEOUT_SECONDS
            refs: list[ObjectRef[Any]] = [
                actor.shutdown.remote() for actor in rank_actors
            ]
            run_cleanup_steps(
                "Ray actor shutdown failed",
                *(
                    lambda actor=actor, ref=ref: _wait_for_actor_shutdown(
                        actor, ref, deadline
                    )
                    for actor, ref in zip(rank_actors, refs, strict=True)
                ),
            )

        steps.append(shutdown_actors)
    if shutdown_ray:
        steps.append(ray.shutdown)
    run_cleanup_steps("Ray engine shutdown failed", *steps)


class RayEngine(StreamingEngine):
    """
    Multi-GPU Polars engine for Ray cluster execution.

    Creates a RapidsMPF Ray cluster and returns an engine that can be passed
    to ``LazyFrame.collect(engine=engine)``.

    Prefer :meth:`from_options` for typical use. Pass a :class:`~cudf_polars.engine.options.StreamingOptions`
    instance for a unified, typed interface. The ``__init__`` parameters (``rapidsmpf_options``,
    ``executor_options``, ``engine_options``) are intended for advanced use when
    fine-grained control is needed.

    Prefer the context-manager form in scripts: it guarantees that actors and
    Ray are shut down even if an exception is raised. In interactive environments
    such as Jupyter notebooks, the direct form lets the cluster persist across
    multiple cells without tearing it down after every query.

    If Ray is not already initialized, :func:`ray.init` is called here and
    :func:`ray.shutdown` is called by :meth:`shutdown`. If Ray is already
    initialized, cluster lifetime remains managed by the caller.

    Parameters
    ----------
    rapidsmpf_options
        RapidsMPF-specific options. Defaults to the reading ``RAPIDSMPF_*``
        environment variables.
    executor_options
        Executor-specific options (e.g. ``max_rows_per_partition``).
    engine_options
        Engine-specific keyword arguments (e.g. ``raise_on_fail``,
        ``parquet_options``).
    ray_init_options
        Keyword arguments forwarded to :func:`ray.init` when Ray is not
        already initialized.
    num_ranks
        Number of ranks (Ray actors) to create. When ``None`` (the default),
        one rank is created per available GPU using Ray's GPU scheduling,
        which provides placement guarantees and topology-aware hardware
        binding.
        When set, bypasses Ray's GPU resource accounting
        so that actors do not contend for GPU resource slots. This allows
        multiple ``RayEngine`` instances to share a single Ray cluster
        and enables oversubscribed execution on limited GPU hardware.
        Hardware binding is disabled implicitly but the caller must
        pass ``engine_options={"allow_gpu_sharing": True}`` explicitly
        to acknowledge the multi-tenant GPU semantics.

        Note, oversubscription does not increase throughput. When multiple
        ranks share a GPU, they compete for the same compute and
        memory resources, which may increase memory pressure and
        reduce overall performance. This option is primarily useful
        for testing multi-rank code paths on machines with fewer
        GPUs than ranks, and for downstream projects that need to
        validate distributed logic in resource-constrained CI
        environments.

    Raises
    ------
    RuntimeError
        If called from within an ``rrun`` cluster.
    RuntimeError
        If not all GPUs in the Ray cluster are free at startup
        (only when ``num_ranks`` is ``None``).
    RuntimeError
        If no GPUs are available in the Ray cluster
        (only when ``num_ranks`` is ``None``).
    TypeError
        If ``executor_options`` or ``engine_options`` contains a reserved key.
    ValueError
        If ``num_ranks`` is set but ``engine_options["allow_gpu_sharing"] == False``
    ValueError
        If ``num_ranks`` is set to a value less than 1.

    Examples
    --------
    Context-manager style:

    >>> with RayEngine() as engine:  # doctest: +SKIP
    ...     result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)

    Jupyter / manual style:

    >>> engine = RayEngine()  # doctest: +SKIP
    >>> result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)  # doctest: +SKIP
    >>> engine.shutdown()  # doctest: +SKIP
    """

    def __init__(
        self,
        *,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
        ray_init_options: dict[str, Any] | None = None,
        num_ranks: int | None = None,
    ) -> None:
        executor_options = resolve_kvikio_executor_options(executor_options or {})
        engine_options = engine_options or {}
        self._allow_gpu_sharing = bool(engine_options.get("allow_gpu_sharing", False))
        ray_init_options = ray_init_options or {}

        if bootstrap.is_running_with_rrun():
            raise RuntimeError(
                "RayEngine must not be created from within an rrun cluster. Instead "
                "launch the rrun cluster separately and let this client connect to its "
                "cluster nodes."
            )

        check_reserved_keys(executor_options, engine_options)

        quent_context = resolve_quent_context(executor_options)
        executor_options["quent_context"] = quent_context
        self._quent_runtime = None

        # This engine's store uid, used to key its partitions in each actor's process rank-local store.
        self._store_uid = uuid.uuid4().hex

        if num_ranks is not None:
            if num_ranks < 1:
                raise ValueError(f"num_ranks must be >= 1 (got {num_ranks})")
            if not engine_options.get("allow_gpu_sharing", False):
                raise ValueError(
                    "num_ranks requires engine_options['allow_gpu_sharing']=True"
                )
            hw_binding = HardwareBindingPolicy(enabled=False)
        else:
            hw_binding = engine_options.get("hardware_binding", HardwareBindingPolicy())

        mr_config: MemoryResourceConfig | None = engine_options.get(
            "memory_resource_config", None
        )

        self.rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
        rapidsmpf_options_as_bytes = self.rapidsmpf_options.serialize()

        exit_stack = contextlib.ExitStack()
        owns_ray = not ray.is_initialized()
        rank_actors: list[ActorHandle[RankActor]] = []
        exit_stack.callback(
            lambda: _shutdown_ray(
                rank_actors,
                (
                    functools.partial(self._set_quent, None)
                    if self._quent_runtime is not None
                    else None
                ),
                shutdown_ray=owns_ray,
            )
        )
        try:
            if owns_ray:
                # Prevent Ray from overriding CUDA_VISIBLE_DEVICES to "" when a worker
                # process starts with zero visible GPUs (e.g., the driver process itself).
                # In the future, this behavior will become the default in Ray.
                os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
                ray.init(**ray_init_options)

            # Override num_gpus=0 when num_ranks is set so Ray doesn't gate
            # actor scheduling on GPU resources; .options() with no overrides
            # is a no-op for the default path.
            actor_options: dict[str, Any] = (
                {"num_gpus": 0} if num_ranks is not None else {}
            )
            nranks = (
                num_ranks if num_ranks is not None else get_num_gpus_in_ray_cluster()
            )
            worker_ids = [uuid.uuid4() for _ in range(nranks)]

            # Append incrementally so cleanup owns every actor even if a later
            # actor construction fails.
            for worker_id in worker_ids:
                rank_actors.append(  # noqa: PERF401
                    RankActor.options(**actor_options).remote(  # type: ignore[attr-defined]
                        nranks=nranks,
                        rapidsmpf_options_as_bytes=rapidsmpf_options_as_bytes,
                        num_py_executors=cast(
                            "int",
                            executor_options.get("num_py_executors", 8),
                        ),
                        kvikio_nthreads=executor_options["kvikio_nthreads"],
                        kvikio_statistics=executor_options["kvikio_statistics"],
                        kvikio_remote_io_backend=executor_options[
                            "kvikio_remote_io_backend"
                        ],
                        kvikio_task_size=executor_options["kvikio_task_size"],
                        kvikio_bounce_buffer_bytes=executor_options[
                            "kvikio_bounce_buffer_bytes"
                        ],
                        kvikio_reactor_count=executor_options["kvikio_reactor_count"],
                        kvikio_request_ceiling=executor_options[
                            "kvikio_request_ceiling"
                        ],
                        hardware_binding=hw_binding,
                        memory_resource_config=mr_config,
                        worker_id=worker_id,
                    )
                )

            root_ucxx_address_as_bytes = cast(
                "bytes",
                ray.get(
                    rank_actors[0].setup_root.remote(),
                    timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
                ),
            )
            # Call setup_worker on all actors concurrently, including the root.
            # The root skips communicator creation and proceeds directly to the barrier.
            # Non-root actors create their communicators and then join the barrier.
            ray.get(
                [
                    rank.setup_worker.remote(root_ucxx_address_as_bytes)
                    for rank in rank_actors
                ],
                timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
            )

            self._rank_actors: list[ActorHandle[RankActor]] | None = rank_actors
            executor_options["quent_context"] = self._set_quent(quent_context)
            super().__init__(
                nranks=nranks,
                executor_options={
                    **executor_options,
                    "cluster": "ray",
                    "ray_context": RayContext(rank_actors, self._quent_runtime),
                },
                engine_options=engine_options,
                exit_stack=exit_stack,
            )
        except Exception:
            exit_stack.close()
            raise

    def _reset(
        self,
        *,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        """Reset the engine; see :meth:`StreamingEngine._reset` for the contract."""
        if self._rank_actors is None:
            raise RuntimeError("Cannot reset a shut-down engine")
        existing_executor_options = self.config.get("executor_options", {})
        if not isinstance(existing_executor_options, dict):
            existing_executor_options = {}
        existing_quent_context = existing_executor_options.get("quent_context")
        super()._reset(
            rapidsmpf_options=rapidsmpf_options,
            executor_options=executor_options,
            engine_options=engine_options,
        )
        executor_options = executor_options or {}
        if "kvikio_nthreads" in existing_executor_options:
            executor_options.setdefault(
                "kvikio_nthreads", existing_executor_options["kvikio_nthreads"]
            )
        executor_options = resolve_kvikio_executor_options(executor_options)
        engine_options = dict(engine_options or {})
        engine_options.setdefault("allow_gpu_sharing", self._allow_gpu_sharing)
        self._allow_gpu_sharing = bool(engine_options["allow_gpu_sharing"])
        self.rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
        rapidsmpf_options_as_bytes = self.rapidsmpf_options.serialize()

        # Reset all actor Contexts collectively. ``ray.get`` blocks until
        # every actor's reset returns; the per-actor barrier inside
        # :meth:`RankActor.reset` synchronizes the teardown across ranks.
        ray.get(
            [
                rank.reset.remote(
                    rapidsmpf_options_as_bytes=rapidsmpf_options_as_bytes,
                    kvikio_nthreads=executor_options["kvikio_nthreads"],
                    kvikio_statistics=executor_options["kvikio_statistics"],
                    kvikio_remote_io_backend=executor_options[
                        "kvikio_remote_io_backend"
                    ],
                    kvikio_task_size=executor_options["kvikio_task_size"],
                    kvikio_bounce_buffer_bytes=executor_options[
                        "kvikio_bounce_buffer_bytes"
                    ],
                    kvikio_reactor_count=executor_options["kvikio_reactor_count"],
                    kvikio_request_ceiling=executor_options["kvikio_request_ceiling"],
                )
                for rank in self._rank_actors
            ],
            timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
        )

        # Handle quent_context change.
        new_quent_context: cudf_polars.quent.QuentConfig | None = executor_options.get(
            "quent_context", existing_quent_context
        )
        if new_quent_context != existing_quent_context:
            new_quent_context = self._set_quent(new_quent_context)
        executor_options["quent_context"] = new_quent_context

        # Re-run ``StreamingEngine.__init__`` on the existing instance to
        # reconfigure the polars ``GPUEngine`` layer (``self.config``,
        # ``self.device``, etc.) with the new options. Pass the existing
        # ``self._exit_stack`` so any registered shutdown callbacks
        # (e.g. ``ray.shutdown`` if this engine bootstrapped Ray itself)
        # remain registered.
        StreamingEngine.__init__(
            self,
            nranks=len(self._rank_actors),
            executor_options={
                **executor_options,
                "cluster": "ray",
                "ray_context": RayContext(self._rank_actors, self._quent_runtime),
            },
            engine_options=engine_options,
            exit_stack=self._exit_stack,
        )

    def _set_quent(
        self, quent_context: cudf_polars.quent.QuentConfig | None
    ) -> cudf_polars.quent.QuentConfig | None:
        """Replace this engine's Ray Quent runtimes."""
        assert self._rank_actors is not None
        rank_actors = self._rank_actors
        if self._quent_runtime is not None:
            steps: list[Callable[[], object]] = [
                # Workers first so the collector can drain before we close it.
                lambda: ray.get(
                    [rank.update_quent.remote(None, None) for rank in rank_actors],
                    timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
                )
            ]
            steps.append(self._quent_runtime.close)
            try:
                run_cleanup_steps("Ray Quent shutdown failed", *steps)
            finally:
                self._quent_runtime = None
        if quent_context is None:
            return None
        self._quent_runtime = QuentControllerRuntime.create(
            quent_context,
            backend="ray",
        )
        try:
            ray.get(
                [
                    rank.update_quent.remote(
                        quent_context,
                        self._quent_runtime.collector_address,
                    )
                    for rank in self._rank_actors
                ],
                timeout=RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
            )
        except BaseException:  # pragma: no cover - defensive startup cleanup
            with contextlib.suppress(Exception):
                self._set_quent(None)
            raise
        return quent_context

    @classmethod
    def from_options(
        cls,
        options: StreamingOptions,
        *,
        ray_init_options: dict[str, object] | None = None,
    ) -> RayEngine:
        """
        Create a :class:`RayEngine` from a :class:`~cudf_polars.engine.options.StreamingOptions` object.

        This is the recommended way to construct a ``RayEngine`` for typical
        use. All RapidsMPF, executor, and engine options are read from
        ``options``; unset fields fall back to environment variables and then
        to built-in defaults.

        Parameters
        ----------
        options
            Unified streaming configuration.
        ray_init_options
            Keyword arguments forwarded to :func:`ray.init` when Ray is not
            already initialized. These are Ray infrastructure settings and are
            kept separate from streaming behavior options.

        Returns
        -------
        A new :class:`RayEngine` instance.

        Examples
        --------
        >>> from cudf_polars.engine.options import StreamingOptions
        >>> opts = StreamingOptions(num_streaming_threads=4, fallback_mode="silent")
        >>> with RayEngine.from_options(opts) as engine:  # doctest: +SKIP
        ...     result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)
        """
        return cls(
            rapidsmpf_options=options.to_rapidsmpf_options(),
            executor_options=options.to_executor_options(),
            engine_options=options.to_engine_options(),
            ray_init_options=ray_init_options,
        )

    @property
    def rank_actors(self) -> list[ActorHandle[RankActor]]:
        """
        List of Ray rank actor handles.

        Raises
        ------
        RuntimeError
            If called after :meth:`shutdown`.
        """
        if self._rank_actors is None:
            raise RuntimeError("rank_actors is not available after shutdown")
        return self._rank_actors

    def _gather_by_rank(
        self,
        refs: list[ObjectRef],
        *,
        timeout: float | None = RAY_CONTROL_PLANE_TIMEOUT_SECONDS,
    ) -> dict[int, Any]:
        """
        Resolve ``(rank, result)`` object refs into results keyed by rank.

        Parameters
        ----------
        refs
            One object ref per actor, each resolving to ``(rank, result)``.
        timeout
            Maximum time to wait for control-plane results. Pass ``None`` for
            workload results that may legitimately take an arbitrary amount
            of time to execute and transfer.

        Returns
        -------
        One result per rank, keyed by rank and in rank order.
        """
        return dict(
            sorted(
                ray.get(refs, timeout=timeout),
                key=lambda pair: pair[0],
            )
        )

    def gather_cluster_info(self) -> list[ClusterInfo]:
        """
        Collect diagnostic information from every rank.

        Returns
        -------
        List of :class:`~cudf_polars.engine.core.ClusterInfo`, one per rank,
        ordered by rank index.
        """
        return list(
            self._gather_by_rank(
                [rank.get_info.remote() for rank in self.rank_actors]
            ).values()
        )

    def gather_statistics(self, *, clear: bool = False) -> list[Statistics]:
        """
        Collect statistics from every rank via Ray.

        Parameters
        ----------
        clear
            If ``True``, clear each rank's statistics after gathering.

        Returns
        -------
        List of :class:`~rapidsmpf.statistics.Statistics`, one per rank,
        ordered by rank index.
        """
        return list(
            self._gather_by_rank(
                [rank.get_statistics.remote(clear=clear) for rank in self.rank_actors]
            ).values()
        )

    def gather_io_summary(self, *, clear: bool = False) -> dict[int, kvikio.Summary]:
        """
        Collect kvikio I/O statistics from every rank via Ray.

        Parameters
        ----------
        clear
            If ``True``, restart each rank's measured span after reading.

        Returns
        -------
        A :class:`kvikio.Summary` per rank, keyed by rank index, omitting
        ranks that are not counting.
        """
        summaries = self._gather_by_rank(
            [rank.get_io_summary.remote(clear=clear) for rank in self.rank_actors]
        )
        return {
            rank: summary for rank, summary in summaries.items() if summary is not None
        }

    def shutdown(self) -> None:
        """
        Shut down all rank actors and release resources.

        If Ray was initialized by this engine, also calls :func:`ray.shutdown`.
        Safe to call more than once.

        Raises
        ------
        ExceptionGroup
            If one or more actors raise an unexpected exception during shutdown.
        """
        if self._rank_actors is None:
            return  # already shut down; idempotent
        try:
            super().shutdown()
        finally:
            self._rank_actors = None
            self._quent_runtime = None

    def _run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> list[T]:
        return list(
            self._gather_by_rank(
                [
                    rank._run_with_rank.remote(func, *args, **kwargs)
                    for rank in self.rank_actors
                ],
                timeout=None,
            ).values()
        )

    @unstable()
    def execute(
        self,
        lf: pl.LazyFrame,
        *,
        optimizations: pl.QueryOptFlags | None = None,
    ) -> PersistedQueryResult:
        """
        Execute a :class:`~polars.LazyFrame` and return a distributed result.

        Unlike :meth:`~polars.LazyFrame.collect`, worker outputs remain as separate
        partitions rather than being concatenated into a single dataframe. Call
        ``.lazy()`` on the returned result to build further queries.

        Parameters
        ----------
        lf
            The lazy query to execute.
        optimizations
            Optimization passes to apply before execution. If ``None``, the
            default optimizations apply.

        Returns
        -------
        Distributed query result backed by per-rank GPU-persisted partitions
        kept in the producing actors.

        Examples
        --------
        >>> with RayEngine() as engine:  # doctest: +SKIP
        ...     result = engine.execute(pl.scan_parquet("data/*.parquet"))
        ...     df = result.lazy().filter(pl.col("x") > 0).collect(engine=engine)
        """
        backend = RayPersistedBackend(self._store_uid, self.rank_actors)
        return execute_persisted_query(
            self, lf, backend, self._store_uid, optimizations
        )
