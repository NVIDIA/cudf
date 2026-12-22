# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RapidsMPF streaming engine running on a Dask distributed cluster."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import distributed
import distributed.system
import kvikio
import pynvml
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
    DaskContext,
    MemoryResourceConfig,
    configure_kvikio,
    resolve_kvikio_executor_options,
    resolve_quent_context,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import kvikio

    from cudf_streaming.channel_metadata import ChannelMetadata
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.rmm_resource_adaptor import RmmResourceAdaptor

    import cudf_polars.quent
    from cudf_polars.dsl.ir import IR
    from cudf_polars.engine.core import T
    from cudf_polars.engine.options import StreamingOptions
    from cudf_polars.engine.persisted_result import PersistedQueryResult
    from cudf_polars.streaming.parallel import ConfigOptions
    from cudf_polars.utils.config import StreamingExecutor


def _get_visible_gpu_ids() -> list[str]:
    """
    Return the list of visible GPU identifiers.

    Reads ``CUDA_VISIBLE_DEVICES`` if set, otherwise queries NVML for the
    total device count and returns ``["0", "1", ...]``.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return [d.strip() for d in cvd.split(",") if d.strip()]
    pynvml.nvmlInit()
    return [str(i) for i in range(pynvml.nvmlDeviceGetCount())]


_nanny_preload_counter = 0


def _get_worker_addresses(client: distributed.Client) -> list[str]:
    """Return current worker addresses, requiring at least one worker."""
    workers = client.scheduler_info(n_workers=-1)["workers"]
    if not workers:
        raise RuntimeError("No workers found in the Dask cluster.")
    return list(workers)


def dask_setup(nanny: distributed.Nanny) -> None:
    """
    Nanny preload: assign one GPU per worker via ``CUDA_VISIBLE_DEVICES``.

    The name ``dask_setup`` is required by Dask's preload protocol, it is
    discovered by name via ``--preload-nanny``. The function runs inside the
    Nanny process *before* the worker subprocess is spawned, so the
    environment variable is inherited by the worker.

    GPUs are assigned in a round-robin fashion across workers on the same
    node. Each worker is bound to a single GPU, but GPUs may be shared across
    multiple workers if there are more workers than available GPUs.

    Usage::

        dask worker SCHEDULER:8786 --nworkers N --nthreads 1 \
            --preload-nanny cudf_polars.engine.dask

    Parameters
    ----------
    nanny
        The :class:`distributed.Nanny` instance (injected by Dask).
    """
    if not isinstance(nanny, distributed.Nanny):
        raise TypeError(
            "dask_setup() must be used with --preload-nanny, not --preload. "
            f"Expected a Nanny instance, got {type(nanny).__name__}."
        )
    global _nanny_preload_counter  # noqa: PLW0603
    gpu_ids = _get_visible_gpu_ids()
    nanny.env["CUDA_VISIBLE_DEVICES"] = gpu_ids[_nanny_preload_counter % len(gpu_ids)]
    _nanny_preload_counter += 1


@dataclasses.dataclass
class _WorkerContext:
    """Per-worker GPU resources stored on each Dask worker."""

    comm: Communicator | None
    ctx: Context | None
    py_executor: ThreadPoolExecutor | None
    base_mr: rmm.mr.DeviceMemoryResource | None
    quent_worker_runtime: QuentWorkerRuntime | None
    statistics: Statistics
    mr: RmmResourceAdaptor | None = None  # set after `Context` is built (below).
    kvikio_monitor: kvikio.SummaryMonitor | None = None
    # False while the communicator is being replaced (see _replace_aborted_communicator).
    comm_ready: bool = True
    # The rank that the Context, persisted partitions and Quent runtime are set up for.
    context_rank: int = 0


def _raise_if_comm_not_ready(mp_ctx: _WorkerContext) -> None:
    """Refuse queries on a worker whose communicator replacement did not complete."""
    if not mp_ctx.comm_ready:
        raise RuntimeError(
            "Replacing the aborted RapidsMPF communicator did not complete on "
            "this worker. Run the query again to retry, or recreate the engine."
        )


@contextlib.contextmanager
def _abort_communicator_on_error(comm: Communicator) -> Iterator[None]:
    """
    Abort ``comm`` on all ranks if the body raises.

    Otherwise the other ranks may wait forever for messages from this rank,
    blocking their Dask event loop. Aborting makes them raise
    :class:`~rapidsmpf.error.CommunicatorAborted` instead.
    """
    try:
        yield
    except Exception as e:
        if comm.nranks > 1:
            comm.abort(f"{type(e).__name__} on rank {comm.rank}: {e}")
        raise


def _worker_evaluate_persisted(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    uid: str,
    query_id: uuid.UUID,
    dask_worker: distributed.Worker | None = None,
) -> int:
    """
    Evaluate a query on this worker, keeping its partition GPU-resident.

    Parameters
    ----------
    ir
        Pre-lowered root IR node.
    config_options
        Executor configuration (``dask_context`` is already stripped).
    uid
        Unique identifier for the cluster instance.
    query_id
        Unique identifier for the query.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    This worker's rank index.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    if mp_ctx.ctx is None or mp_ctx.comm is None or mp_ctx.py_executor is None:
        raise RuntimeError(
            "_setup_worker must be called before _worker_evaluate_persisted"
        )
    with _abort_communicator_on_error(mp_ctx.comm):
        _raise_if_comm_not_ready(mp_ctx)
        return persisted_result.evaluate_and_persist(
            uid,
            mp_ctx.ctx,
            mp_ctx.comm,
            mp_ctx.py_executor,
            ir,
            config_options,
            query_id,
            # Partitions are gathered to the client and concatenated, so a
            # duplicated output is deduplicated to a single copy.
            deduplicate_replicated=True,
            quent_worker_runtime=mp_ctx.quent_worker_runtime,
        )


class DaskPersistedBackend(PersistedBackend):
    """Persisted-result backend for Dask."""

    def __init__(self, dask_context: DaskContext) -> None:
        self._dask_context = dask_context
        self._client = dask_context.client
        self._uid = dask_context.rapidsmpf_id
        self._addresses: tuple[str, ...] = ()

    def execute_persisted(
        self,
        ir: IR,
        config_options: ConfigOptions[StreamingExecutor],
        query_id: uuid.UUID,
    ) -> list[int]:
        """Run the query on every worker (see :class:`PersistedBackend`)."""
        worker_config = config_options.drop_unserializable()
        # {worker_address: rank}; the partition for that rank stays there.
        try:
            rank_map = self._client.run(
                functools.partial(_worker_evaluate_persisted, uid=self._uid),
                ir,
                worker_config,
                query_id=query_id,
            )
        except Exception as e:
            # A worker may have failed after others already stored their
            # partition. _addresses is still empty (client.run raised before
            # returning), so drop_persisted broadcasts to every worker.
            self.drop_persisted(query_id)
            _replace_aborted_communicator(
                self._dask_context, config_options.executor.quent_context, e
            )
            raise
        self._addresses = tuple(rank_map.keys())
        return list(rank_map.values())

    def drop_persisted(self, query_id: uuid.UUID) -> None:
        """Drop the query's partitions on every worker (see :class:`PersistedBackend`)."""
        # Empty tuple -> None so client.run targets all workers (failure path).
        targets = list(self._addresses) or None
        # Suppress failures so cleanup (GC finalizer / explicit release) never
        # raises when the workers are already gone (engine shutdown or worker death).
        with contextlib.suppress(Exception):
            self._client.run(
                rank_local_store.drop_query, self._uid, query_id, workers=targets
            )


def _setup_root(
    nranks: int,
    rapidsmpf_options_as_bytes: bytes,
    *,
    uid: str,
    hardware_binding: HardwareBindingPolicy,
    memory_resource_config: MemoryResourceConfig | None,
    dask_worker: distributed.Worker | None = None,
) -> bytes:
    """
    Initialize the root rank on one Dask worker.

    Creates the UCXX communicator for rank 0 and stores partial state on the
    worker. The root UCXX address is returned so it can be forwarded to all
    other workers in phase 2.

    Parameters
    ----------
    nranks
        Total number of workers.
    rapidsmpf_options_as_bytes
        Serialized RapidsMPF options.
    uid
        Unique identifier for this cluster instance, used to namespace the
        per-worker attribute so multiple contexts can coexist on a worker.
    hardware_binding
        Policy controlling topology-aware hardware binding.
    memory_resource_config
        Optional RMM memory resource configuration. If ``None``, defaults to
        :class:`rmm.mr.CudaAsyncMemoryResource`.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    Serialized root UCXX address for communicator bootstrap.
    """
    assert dask_worker is not None
    options = Options.deserialize(rapidsmpf_options_as_bytes)
    bind_to_gpu(hardware_binding)
    memory_resource_config = memory_resource_config or MemoryResourceConfig.default()
    base_mr = memory_resource_config.create_memory_resource()
    statistics = Statistics.from_options(options)
    comm = new_communicator(
        nranks=nranks,
        ucx_worker=None,
        root_ucxx_address=None,
        options=options,
        progress_thread=ProgressThread(statistics),
    )
    setattr(
        dask_worker,
        f"_cudf_polars_mp_context_{uid}",
        _WorkerContext(
            comm=comm,
            ctx=None,
            py_executor=None,
            base_mr=base_mr,
            quent_worker_runtime=None,
            statistics=statistics,
        ),
    )
    return get_root_ucxx_address(comm)


def _setup_worker(
    root_ucxx_address_as_bytes: bytes,
    nranks: int,
    rapidsmpf_options_as_bytes: bytes,
    *,
    uid: str,
    hardware_binding: HardwareBindingPolicy,
    memory_resource_config: MemoryResourceConfig | None,
    num_py_executors: int,
    kvikio_nthreads: int | None,
    kvikio_statistics: bool,
    kvikio_remote_io_backend: kvikio.RemoteIOBackend,
    kvikio_task_size: int,
    kvikio_bounce_buffer_bytes: int,
    kvikio_reactor_count: int,
    kvikio_request_ceiling: int,
    dask_worker: distributed.Worker | None = None,
) -> None:
    """
    Complete communicator bootstrap and create the streaming context.

    Must be called concurrently on all workers (including the root) so that
    the barrier can be reached by every rank simultaneously.

    Parameters
    ----------
    root_ucxx_address_as_bytes
        Serialized UCXX address returned by :func:`_setup_root`.
    nranks
        Total number of workers.
    rapidsmpf_options_as_bytes
        Serialized RapidsMPF options.
    uid
        Unique identifier for this cluster instance, used to namespace the
        per-worker attribute so multiple contexts can coexist on a worker.
    hardware_binding
        Policy controlling topology-aware hardware binding.
    memory_resource_config
        Optional RMM memory resource configuration. If ``None``, defaults to
        :class:`rmm.mr.CudaAsyncMemoryResource`.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.
    num_py_executors
        Number of Python executors to use for this worker.
    kvikio_nthreads
        Number of kvikio threads to configure on this worker process. ``None``
        defers to kvikio's own built-in default.
    kvikio_statistics
        Whether to collect KvikIO I/O statistics on this worker.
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
    assert dask_worker is not None
    options = Options.deserialize(rapidsmpf_options_as_bytes)
    attr = f"_cudf_polars_mp_context_{uid}"
    mp_ctx: _WorkerContext | None = getattr(dask_worker, attr, None)

    if mp_ctx is None:
        # Non-root worker: create communicator now.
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
        base_mr = memory_resource_config.create_memory_resource()
        root_addr = ucx_api.UCXAddress.create_from_buffer(root_ucxx_address_as_bytes)
        statistics = Statistics.from_options(options)
        comm = new_communicator(
            nranks=nranks,
            ucx_worker=None,
            root_ucxx_address=root_addr,
            options=options,
            progress_thread=ProgressThread(statistics),
        )
    else:
        # Root worker: comm and mr were created in _setup_root.
        assert mp_ctx.base_mr is not None
        assert mp_ctx.comm is not None
        base_mr = mp_ctx.base_mr
        comm = mp_ctx.comm
        statistics = mp_ctx.statistics
        configure_kvikio(
            kvikio_nthreads,
            remote_io_backend=kvikio_remote_io_backend,
            task_size=kvikio_task_size,
            bounce_buffer_bytes=kvikio_bounce_buffer_bytes,
            reactor_count=kvikio_reactor_count,
            request_ceiling=kvikio_request_ceiling,
        )

    barrier(comm)
    ctx = Context.from_options(comm.logger, base_mr, options, statistics)
    # Set the current RMM device resource so all temporary allocations
    # in libcudf also use the same memory resource.
    mr = ctx.br().device_mr_adaptor()
    rmm.mr.set_current_device_resource(mr)
    py_executor = ThreadPoolExecutor(
        max_workers=num_py_executors,
        thread_name_prefix="dask-executor",
    )

    mp_ctx = _WorkerContext(
        comm=comm,
        ctx=ctx,
        py_executor=py_executor,
        base_mr=base_mr,
        mr=mr,
        quent_worker_runtime=None,
        statistics=statistics,
        kvikio_monitor=make_kvikio_monitor(enabled=kvikio_statistics),
        context_rank=comm.rank,
    )
    setattr(dask_worker, attr, mp_ctx)


def _update_quent_on_worker(
    quent_context: cudf_polars.quent.QuentConfig | None,
    collector_address: str | None,
    *,
    uid: str,
    dask_worker: distributed.Worker | None = None,
) -> None:  # pragma: no cover - runs in a Dask worker process
    """Replace one worker's Quent runtime (or clear it when both args are ``None``)."""
    assert dask_worker is not None
    mp_ctx: _WorkerContext | None = getattr(
        dask_worker, f"_cudf_polars_mp_context_{uid}", None
    )
    if mp_ctx is None:  # pragma: no cover; unreachable
        return
    if mp_ctx.quent_worker_runtime is not None:
        try:
            mp_ctx.quent_worker_runtime.close()
        finally:
            mp_ctx.quent_worker_runtime = None
    if quent_context is not None and collector_address is not None:
        assert mp_ctx.comm is not None
        assert mp_ctx.ctx is not None
        worker_id = uuid.uuid4()
        mp_ctx.quent_worker_runtime = QuentWorkerRuntime.create(
            quent_context,
            collector_address,
            worker_id=worker_id,
            rank=mp_ctx.comm.rank,
            nranks=mp_ctx.comm.nranks,
            instance_name=f"DaskWorker-rank{mp_ctx.comm.rank}",
            buffer_resource=mp_ctx.ctx.br(),
        )


def _teardown_worker(
    *, uid: str, dask_worker: distributed.Worker | None = None
) -> None:
    """
    Emit Worker.exit, then release per-worker GPU resources.

    Shuts down the thread pool, drops the streaming context and communicator,
    and removes the worker attribute.

    Parameters
    ----------
    uid
        Unique identifier for the cluster instance to tear down.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.
    """
    assert dask_worker is not None
    attr = f"_cudf_polars_mp_context_{uid}"
    mp_ctx: _WorkerContext | None = getattr(dask_worker, attr, None)
    if mp_ctx is not None:
        # First, so that a failure below cannot leave it counting. The monitor is
        # process-global and the worker outlives this teardown.
        if mp_ctx.kvikio_monitor is not None:
            mp_ctx.kvikio_monitor.stop()
            mp_ctx.kvikio_monitor = None
        try:
            # Stop Python producers before the Quent runtime disables BufferResource
            # recording, then tear down the Context on its constructing thread.
            steps: list[Callable[[], object]] = []
            if mp_ctx.py_executor is not None:
                py_executor = mp_ctx.py_executor
                steps.append(
                    lambda: py_executor.shutdown(wait=True, cancel_futures=True)
                )
            steps.append(lambda: rank_local_store.close_store(uid))
            if mp_ctx.quent_worker_runtime is not None:
                steps.append(mp_ctx.quent_worker_runtime.close)
            if mp_ctx.ctx is not None:
                steps.append(mp_ctx.ctx.shutdown)
            run_cleanup_steps("Dask worker teardown failed", *steps)
        finally:
            mp_ctx.quent_worker_runtime = None
            mp_ctx.ctx = None
            mp_ctx.comm = None
            mp_ctx.base_mr = None
            mp_ctx.mr = None
            delattr(dask_worker, attr)


def _shutdown_dask(
    client: distributed.Client | None,
    uid: str,
    quent_close: Callable[[], object] | None,
    owned_client: distributed.Client | None,
    owned_cluster: distributed.SpecCluster | None,
) -> None:
    """Release Dask resources in dependency order."""
    steps: list[Callable[[], object]] = []
    if quent_close is not None:
        steps.append(quent_close)  # pragma: no cover - same cleanup as reset
    if client is not None:
        steps.append(lambda: client.run(functools.partial(_teardown_worker, uid=uid)))
    if owned_client is not None:
        steps.append(owned_client.close)
    if owned_cluster is not None:
        steps.append(owned_cluster.close)
    run_cleanup_steps("Dask engine shutdown failed", *steps)


def _reset_worker(
    rapidsmpf_options_as_bytes: bytes,
    *,
    uid: str,
    kvikio_nthreads: int | None,
    kvikio_statistics: bool,
    kvikio_remote_io_backend: kvikio.RemoteIOBackend,
    kvikio_task_size: int,
    kvikio_bounce_buffer_bytes: int,
    kvikio_reactor_count: int,
    kvikio_request_ceiling: int,
    dask_worker: distributed.Worker | None = None,
) -> None:
    """
    Rebuild the streaming Context with new options.

    Must be called collectively on all workers. A barrier ensures no
    worker tears down its Context while peers may still be using it.

    Parameters
    ----------
    rapidsmpf_options_as_bytes
        Serialized :class:`Options` to install.
    uid
        Cluster instance identifier used to look up the per-worker context.
    kvikio_nthreads
        Number of kvikio threads to configure on this worker process. ``None``
        defers to kvikio's own built-in default.
    kvikio_statistics
        Whether to collect KvikIO I/O statistics on this worker.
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
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.
    """
    assert dask_worker is not None
    configure_kvikio(
        kvikio_nthreads,
        remote_io_backend=kvikio_remote_io_backend,
        task_size=kvikio_task_size,
        bounce_buffer_bytes=kvikio_bounce_buffer_bytes,
        reactor_count=kvikio_reactor_count,
        request_ceiling=kvikio_request_ceiling,
    )
    attr = f"_cudf_polars_mp_context_{uid}"
    mp_ctx: _WorkerContext | None = getattr(dask_worker, attr, None)
    if mp_ctx is None:
        raise RuntimeError(f"_reset_worker called before _setup_worker for uid={uid}")
    assert mp_ctx.comm is not None
    assert mp_ctx.ctx is not None
    assert mp_ctx.base_mr is not None
    # Collective: all ranks idle before any rank tears down its Context.
    if mp_ctx.comm.nranks > 1:
        barrier(mp_ctx.comm)
    # Drop this engine's persisted partitions before the Context is torn down, so they
    # don't outlive their allocator. This invalidates any live QueryResult from execute().
    rank_local_store.close_store(uid)
    # Explicit shutdown is thread-affine. ``distributed.worker.run``
    # dispatches sync work onto the worker's event-loop thread, which is
    # the same thread that built the Context in ``_setup_worker``.
    mp_ctx.ctx.shutdown()
    mp_ctx.ctx = None
    options = Options.deserialize(rapidsmpf_options_as_bytes)
    mp_ctx.statistics = reset_statistics_from_options(mp_ctx.statistics, options)
    mp_ctx.statistics.clear()
    mp_ctx.kvikio_monitor = reset_kvikio_monitor(
        mp_ctx.kvikio_monitor, enabled=kvikio_statistics
    )
    _build_context(mp_ctx, options)


def _build_context(mp_ctx: _WorkerContext, options: Options) -> None:
    """Create the worker's streaming Context and make it the current RMM resource."""
    assert mp_ctx.comm is not None
    assert mp_ctx.base_mr is not None
    mp_ctx.ctx = Context.from_options(
        mp_ctx.comm.logger, mp_ctx.base_mr, options, mp_ctx.statistics
    )
    mp_ctx.mr = mp_ctx.ctx.br().device_mr_adaptor()
    rmm.mr.set_current_device_resource(mp_ctx.mr)
    if mp_ctx.quent_worker_runtime is not None:
        mp_ctx.quent_worker_runtime._record_current_memory_limits(mp_ctx.ctx.br())


def _communicator_state(
    *, uid: str, dask_worker: distributed.Worker | None = None
) -> tuple[int, bool]:
    """Return this worker's Context rank and whether its communicator must be replaced."""
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    return mp_ctx.context_rank, mp_ctx.comm.aborted or not mp_ctx.comm_ready


def _replace_root_communicator(
    nranks: int, *, uid: str, dask_worker: distributed.Worker | None = None
) -> bytes:
    """
    Replace this worker's communicator with a new root communicator.

    Parameters
    ----------
    nranks
        Total number of workers.
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    Serialized root UCXX address for :func:`_replace_communicator`.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.ctx is not None
    mp_ctx.comm_ready = False
    mp_ctx.comm = new_communicator(
        nranks=nranks,
        ucx_worker=None,
        root_ucxx_address=None,
        options=mp_ctx.ctx.options(),
        progress_thread=ProgressThread(mp_ctx.statistics),
    )
    return get_root_ucxx_address(mp_ctx.comm)


def _replace_communicator(
    root_ucxx_address_as_bytes: bytes,
    nranks: int,
    *,
    uid: str,
    root_worker: str,
    dask_worker: distributed.Worker | None = None,
) -> bool:
    """
    Connect to the new root communicator.

    Must be called concurrently on all workers, after
    :func:`_replace_root_communicator` ran on ``root_worker``.

    Parameters
    ----------
    root_ucxx_address_as_bytes
        Serialized UCXX address returned by :func:`_replace_root_communicator`.
    nranks
        Total number of workers.
    uid
        Cluster instance identifier used to look up the per-worker context.
    root_worker
        Address of the worker that holds the new root communicator.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    Whether this worker's rank differs from its Context's, so that
    :func:`_finish_communicator_replacement` drops its persisted partitions.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.ctx is not None
    mp_ctx.comm_ready = False
    if dask_worker.address != root_worker:
        mp_ctx.comm = new_communicator(
            nranks=nranks,
            ucx_worker=None,
            root_ucxx_address=ucx_api.UCXAddress.create_from_buffer(
                root_ucxx_address_as_bytes
            ),
            options=mp_ctx.ctx.options(),
            progress_thread=ProgressThread(mp_ctx.statistics),
        )
    assert mp_ctx.comm is not None
    barrier(mp_ctx.comm)
    return mp_ctx.comm.rank != mp_ctx.context_rank


def _finish_communicator_replacement(
    quent_context: cudf_polars.quent.QuentConfig | None,
    collector_address: str | None,
    *,
    uid: str,
    dask_worker: distributed.Worker | None = None,
) -> None:
    """
    Put this worker back in service after :func:`_replace_communicator`.

    The Context's logger, the persisted partitions and the Quent runtime are
    tied to the rank they were set up for. If this worker's rank differs, the
    Context is rebuilt, the partitions are dropped and the Quent runtime is
    redeclared. If that fails, the worker stays out of service and the next
    replacement retries it.

    Parameters
    ----------
    quent_context
        The engine's Quent configuration, or ``None`` if Quent is disabled.
    collector_address
        The Quent collector address, or ``None`` if Quent is disabled.
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    assert mp_ctx.ctx is not None
    if mp_ctx.comm.rank != mp_ctx.context_rank:
        options = mp_ctx.ctx.options()
        rank_local_store.close_store(uid)
        mp_ctx.ctx.shutdown()
        _build_context(mp_ctx, options)
        _update_quent_on_worker(
            quent_context, collector_address, uid=uid, dask_worker=dask_worker
        )
        mp_ctx.context_rank = mp_ctx.comm.rank
    mp_ctx.comm_ready = True


def _replace_aborted_communicator(
    dask_context: DaskContext,
    quent_context: cudf_polars.quent.QuentConfig | None,
    error: Exception,
) -> None:
    """
    Replace the workers' communicator after a failed query aborted it.

    An aborted communicator fails all later communication, so every following
    query would fail too. The new communicator is bootstrapped from the old
    rank 0, so that ranks are usually kept, together with the persisted
    results. Workers refuse queries until the replacement completes on all of
    them. If it fails, a note is added to ``error`` rather than hiding it, and
    the next failed query retries it.

    Parameters
    ----------
    dask_context
        The engine's Dask context.
    quent_context
        The engine's Quent configuration, to redeclare the worker ranks if they
        change.
    error
        The exception that failed the query.
    """
    client = dask_context.client
    uid = dask_context.rapidsmpf_id
    try:
        state = client.run(functools.partial(_communicator_state, uid=uid))
        if not any(replace for _, replace in state.values()):
            return
        ranks = {address: rank for address, (rank, _) in state.items()}
        nranks = len(ranks)
        root_worker = min(ranks, key=ranks.__getitem__)
        root_result = client.run(
            functools.partial(_replace_root_communicator, uid=uid),
            nranks,
            workers=[root_worker],
        )
        rank_changed = client.run(
            functools.partial(_replace_communicator, uid=uid, root_worker=root_worker),
            root_result[root_worker],
            nranks,
        )
        # Before completing, which drops these results even if it then fails.
        if any(rank_changed.values()):
            error.add_note(
                "Replacing the aborted RapidsMPF communicator changed worker "
                "ranks, so results of earlier engine.execute() calls can no "
                "longer be collected."
            )
        quent_runtime = dask_context.quent_controller_runtime
        collector_address: str | None = None
        if quent_context is not None and quent_runtime is not None:
            collector_address = quent_runtime.collector_address
        else:
            quent_context = None
        client.run(
            functools.partial(
                _finish_communicator_replacement,
                quent_context,
                collector_address,
                uid=uid,
            )
        )
    except Exception as replace_error:
        error.add_note(
            f"Replacing the aborted RapidsMPF communicator failed: {replace_error!r}"
        )


def _get_cluster_info(
    *, uid: str, dask_worker: distributed.Worker | None = None
) -> tuple[int, ClusterInfo]:
    """
    Return this worker's ``(rank, ClusterInfo)`` pair.

    Parameters
    ----------
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    The worker's rank and its diagnostic information.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    return mp_ctx.comm.rank, ClusterInfo.local()


def _run_with_rank(
    func: Callable[..., T],
    *args: Any,
    uid: str,
    dask_worker: distributed.Worker | None = None,
    **kwargs: Any,
) -> tuple[int, T]:
    """
    Call ``func`` on this worker and pair the result with the worker's rank.

    Parameters
    ----------
    func
        Called with ``*args`` and ``**kwargs``.
    args
        Positional arguments for ``func``.
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.
    kwargs
        Keyword arguments for ``func``.

    Returns
    -------
    The worker's rank and whatever ``func`` returned.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    return mp_ctx.comm.rank, func(*args, **kwargs)


def _get_statistics(
    *, clear: bool, uid: str, dask_worker: distributed.Worker | None = None
) -> tuple[int, Statistics]:
    """
    Return this worker's ``(rank, Statistics)`` pair.

    The rank is used on the client to produce a rank-ordered list.

    Parameters
    ----------
    clear
        If ``True``, clear this worker's statistics after capturing a copy.
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    Pair of ``(rank, Statistics)`` for this worker.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    assert mp_ctx.ctx is not None
    stats = mp_ctx.statistics
    if clear:
        # Return a deep copy so it survives the in-place clear of `stats`.
        detached = stats.copy()
        stats.clear()
        return mp_ctx.comm.rank, detached
    return mp_ctx.comm.rank, stats


def _get_io_summary(
    *, clear: bool, uid: str, dask_worker: distributed.Worker | None = None
) -> tuple[int, kvikio.Summary | None]:
    """
    Return this worker's ``(rank, Summary)`` pair of kvikio I/O totals.

    The rank is used on the client to produce a rank-ordered list.

    Parameters
    ----------
    clear
        If ``True``, restart this worker's measured span after reading.
    uid
        Cluster instance identifier used to look up the per-worker context.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    Pair of ``(rank, Summary)``, the summary being ``None`` if this worker is
    not counting.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    assert mp_ctx.comm is not None
    return mp_ctx.comm.rank, take_io_summary(mp_ctx.kvikio_monitor, clear=clear)


def _worker_evaluate(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    uid: str,
    collect_metadata: bool = False,
    query_id: uuid.UUID,
    dask_worker: distributed.Worker | None = None,
) -> tuple[int, pl.DataFrame, list[ChannelMetadata] | None]:
    """
    Lower and execute a Polars IR query on this Dask worker's GPU.

    IR lowering is performed collectively across all workers: rank 0
    collects scan statistics and allgathers them, then every worker
    lowers the graph independently.

    Parameters
    ----------
    ir
        pre-lowered root IR node.
    config_options
        Executor configuration (``dask_context`` is already stripped).
    uid
        Unique identifier for the cluster instance, used to look up the
        per-worker context attribute.
    collect_metadata
        Whether to collect channel metadata.
    query_id
        Unique identifier for the query, propagated into actor traces.
    dask_worker
        Injected by ``distributed`` when called via :meth:`distributed.Client.run`.

    Returns
    -------
    rank
        This worker's rank index.
    result
        This worker's output partition as a Polars DataFrame.
    metadata
        Collected channel metadata if ``collect_metadata`` is ``True``,
        otherwise ``None``.
    """
    assert dask_worker is not None
    mp_ctx: _WorkerContext = getattr(dask_worker, f"_cudf_polars_mp_context_{uid}")
    if mp_ctx.ctx is None or mp_ctx.comm is None or mp_ctx.py_executor is None:
        raise RuntimeError("_setup_worker must be called before _worker_evaluate")
    # evaluate_on_rank always collects metadata internally so we can read
    # metadata[-1].duplicated to decide whether to suppress this rank's output.
    # The client concatenates each rank's result, so without this dedup an
    # output marked duplicated=True would appear N times. The external
    # collect_metadata parameter still controls whether the collected list is
    # returned to the client (see the return statement), which is the cost we
    # care about saving when the caller doesn't need the metadata.
    with _abort_communicator_on_error(mp_ctx.comm):
        _raise_if_comm_not_ready(mp_ctx)
        gpu_df, metadata = evaluate_on_rank(
            mp_ctx.ctx,
            mp_ctx.comm,
            mp_ctx.py_executor,
            ir,
            config_options,
            quent_worker_runtime=mp_ctx.quent_worker_runtime,
            query_id=query_id,
        )
    gpu_df = drop_if_replicated(gpu_df, mp_ctx.comm.rank, metadata)
    return mp_ctx.comm.rank, gpu_df.to_polars(), metadata if collect_metadata else None


def evaluate_pipeline_dask_mode(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    collect_metadata: bool = False,
    query_id: uuid.UUID,
) -> tuple[pl.DataFrame, list[ChannelMetadata] | None]:
    """
    Evaluate a RapidsMPF streaming pipeline in Dask mode.

    The pre-lowered IR is dispatched to every Dask worker via
    :meth:`distributed.Client.run`.  Each worker collectively lowers the
    graph (rank 0 gathers statistics; all ranks allgather them) and then
    executes the resulting pipeline on its local GPU.  Per-worker outputs
    are concatenated on the client before being returned.

    Parameters
    ----------
    ir
        The pre-lowered IR node.
    config_options
        Executor configuration, including the ``dask_context`` handle.
    collect_metadata
        Whether to collect runtime metadata.
    query_id
        A unique identifier for the query.

    Returns
    -------
    result
        Concatenated output from all Dask workers as a Polars DataFrame.
    metadata
        Collected channel metadata if ``collect_metadata`` is ``True``,
        otherwise ``None``.

    Raises
    ------
    RuntimeError
        If ``config_options.executor.dask_context`` is ``None``.
    """
    if config_options.executor.dask_context is None:
        raise RuntimeError("dask_context must be set when cluster='dask'")

    dask_context = config_options.executor.dask_context

    quent_context = config_options.executor.quent_context
    quent_runtime = dask_context.quent_controller_runtime
    worker_config = config_options.drop_unserializable()

    if quent_context is not None:
        assert quent_runtime is not None
        query_scope: contextlib.AbstractContextManager = quent_runtime.query(
            query_id, query_config=quent_context.query
        )
    else:
        query_scope = contextlib.nullcontext()
    try:
        with query_scope:
            result_map = dask_context.client.run(
                functools.partial(_worker_evaluate, uid=dask_context.rapidsmpf_id),
                ir,
                worker_config,
                collect_metadata=collect_metadata,
                query_id=query_id,
            )
    except Exception as e:
        _replace_aborted_communicator(dask_context, quent_context, e)
        raise

    ranked: list[tuple[int, pl.DataFrame]] = []
    metadata_collector: list[ChannelMetadata] = []
    for rank, df, md in result_map.values():
        ranked.append((rank, df))
        if md is not None:
            metadata_collector.extend(md)

    ranked.sort(key=lambda p: p[0])
    dfs = [df for _, df in ranked]
    return pl.concat(dfs), metadata_collector or None


class DaskEngine(StreamingEngine):
    """
    Multi-GPU Polars engine for Dask distributed execution backed by RapidsMPF.

    Bootstraps a RapidsMPF UCXX cluster on top of a Dask distributed cluster
    and returns an engine that can be passed to ``LazyFrame.collect(engine=engine)``.

    If ``dask_client`` is provided, it is used directly and its lifetime is
    managed by the caller. If ``dask_client`` is ``None``, a
    :class:`distributed.SpecCluster` is created automatically (one worker
    per visible GPU) and torn down by :meth:`shutdown`.

    Prefer the context-manager form in scripts: it guarantees that workers are
    torn down even if an exception is raised. In interactive environments such
    as Jupyter notebooks, the direct form lets the cluster persist across
    multiple cells without tearing it down after every query.

    Parameters
    ----------
    dask_client
        An existing :class:`~distributed.Client` to use. If ``None``, a
        :class:`~distributed.SpecCluster` (one worker per visible GPU)
        and a new client are created and owned by this engine.
    scheduler_options
        Scheduler specification passed as the ``scheduler`` argument to
        :class:`~distributed.SpecCluster`. The ``cls`` entry selects the
        scheduler class or its import path, and ``options`` supplies its
        constructor arguments. ``None`` uses the default scheduler.
        Ignored when ``dask_client`` is provided.
    rapidsmpf_options
        RapidsMPF options forwarded to every worker. If ``None``, defaults to
        ``Options(get_environment_variables())``.
    executor_options
        Executor-specific options (e.g. ``max_rows_per_partition``).
    engine_options
        Engine-specific keyword arguments (e.g. ``raise_on_fail``,
        ``parquet_options``).

    Raises
    ------
    RuntimeError
        If called from within an ``rrun`` cluster.
    TypeError
        If ``executor_options`` or ``engine_options`` contains a reserved key.

    Examples
    --------
    Context-manager style:

    >>> with DaskEngine() as engine:  # doctest: +SKIP
    ...     result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)

    Bring-your-own client:

    >>> from distributed import Client
    >>> with Client("scheduler-address:8786") as dc:  # doctest: +SKIP
    ...     with DaskEngine(dask_client=dc) as engine:
    ...         result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)

    Jupyter / manual style:

    >>> engine = DaskEngine()  # doctest: +SKIP
    >>> result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)  # doctest: +SKIP
    >>> engine.shutdown()  # doctest: +SKIP

    Notes
    -----
    When using a pre-configured cluster that already performs its own hardware
    binding (e.g. :class:`dask_cuda.LocalCUDACluster`, which pins CPU affinity
    and sets ``CUDA_VISIBLE_DEVICES`` per worker), disable some or all of the
    built-in binding to avoid conflicts:

    >>> from cudf_polars.engine.hardware_binding import HardwareBindingPolicy
    >>> with DaskEngine(  # doctest: +SKIP
    ...     dask_client=dc,
    ...     engine_options={
    ...         "hardware_binding": HardwareBindingPolicy(enabled=False),
    ...     },
    ... ) as engine:
    ...     ...

    For manually launched Dask clusters, use the nanny preload to assign
    one GPU per worker before the worker process spawns::

        dask worker SCHEDULER:8786 --nworkers N --nthreads 1 \
            --preload-nanny cudf_polars.engine.dask

    Then connect from the client::

        >>> from distributed import Client  # doctest: +SKIP
        >>> with Client("SCHEDULER:8786") as dc:  # doctest: +SKIP
        ...     with DaskEngine(dask_client=dc) as engine:
        ...         result = lf.collect(engine=engine)
    """

    def __init__(
        self,
        *,
        dask_client: distributed.Client | None = None,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
        scheduler_options: dict[str, Any] | None = None,
    ) -> None:
        executor_options = resolve_kvikio_executor_options(executor_options or {})
        engine_options = engine_options or {}
        self._allow_gpu_sharing = bool(engine_options.get("allow_gpu_sharing", False))

        quent_context = resolve_quent_context(executor_options)
        executor_options["quent_context"] = quent_context
        self._quent_runtime = None

        if bootstrap.is_running_with_rrun():
            raise RuntimeError(
                "DaskEngine must not be created from within an rrun cluster. Instead "
                "launch the rrun cluster separately and let this client connect to its "
                "cluster nodes."
            )

        check_reserved_keys(executor_options, engine_options)
        hw_binding = engine_options.get("hardware_binding", HardwareBindingPolicy())

        mr_config: MemoryResourceConfig | None = engine_options.get(
            "memory_resource_config", None
        )

        self.rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
        rapidsmpf_options_as_bytes = self.rapidsmpf_options.serialize()

        # TODO: there's no reason our API needs a plain dict[str, Any] rather than
        # a typed config object here.
        if quent_context is not None:
            rapidsmpf_id = str(quent_context.engine_id)
        else:
            rapidsmpf_id = str(uuid.uuid4())

        exit_stack = contextlib.ExitStack()
        owned_cluster: distributed.SpecCluster | None = None
        owned_client: distributed.Client | None = None
        exit_stack.callback(
            lambda: _shutdown_dask(
                dask_client,
                rapidsmpf_id,
                (
                    functools.partial(self._set_quent, None)
                    if self._quent_runtime is not None
                    else None
                ),
                owned_client,
                owned_cluster,
            )
        )
        try:
            if dask_client is None:
                gpu_ids = _get_visible_gpu_ids()

                worker_spec: dict[str, Any] = {}
                for i, gpu_id in enumerate(gpu_ids):
                    worker_spec[str(gpu_id)] = {
                        "cls": distributed.Nanny,
                        "options": {
                            "nthreads": 1,
                            # Set worker subprocess log level to WARNING
                            # (is INFO by default).
                            "silence_logs": logging.WARNING,
                            # Dask does not account for our host-memory use, so let
                            # each worker use the full process limit.
                            "memory_limit": distributed.system.MEMORY_LIMIT,
                            "env": {
                                "CUDA_VISIBLE_DEVICES": gpu_ids[i],
                            },
                        },
                    }
                # Set scheduler/client log level to WARNING in the main process.
                owned_cluster = distributed.SpecCluster(
                    workers=worker_spec,
                    scheduler=scheduler_options,
                    silence_logs=logging.WARNING,
                )
                owned_client = distributed.Client(owned_cluster)
                dask_client = owned_client

            worker_addresses = _get_worker_addresses(dask_client)
            nranks = len(worker_addresses)
            root_worker = worker_addresses[0]

            # Phase 1: initialize root communicator on one worker.
            root_result = dask_client.run(
                functools.partial(
                    _setup_root,
                    uid=rapidsmpf_id,
                    hardware_binding=hw_binding,
                    memory_resource_config=mr_config,
                ),
                nranks,
                rapidsmpf_options_as_bytes,
                workers=[root_worker],
            )
            root_ucxx_address_as_bytes = root_result[root_worker]

            # Phase 2: complete bootstrap on all workers concurrently.
            # All workers call barrier() so they must all run simultaneously.
            dask_client.run(
                functools.partial(
                    _setup_worker,
                    uid=rapidsmpf_id,
                    hardware_binding=hw_binding,
                    memory_resource_config=mr_config,
                ),
                root_ucxx_address_as_bytes,
                nranks,
                rapidsmpf_options_as_bytes,
                num_py_executors=executor_options.get("num_py_executors", 8),
                kvikio_nthreads=executor_options["kvikio_nthreads"],
                kvikio_statistics=executor_options["kvikio_statistics"],
                kvikio_remote_io_backend=executor_options["kvikio_remote_io_backend"],
                kvikio_task_size=executor_options["kvikio_task_size"],
                kvikio_bounce_buffer_bytes=executor_options[
                    "kvikio_bounce_buffer_bytes"
                ],
                kvikio_reactor_count=executor_options["kvikio_reactor_count"],
                kvikio_request_ceiling=executor_options["kvikio_request_ceiling"],
            )

            dask_ctx = DaskContext(
                client=dask_client,
                rapidsmpf_id=rapidsmpf_id,
                quent_controller_runtime=None,
                owned_client=owned_client,
                owned_cluster=owned_cluster,
            )
            self._dask_context: DaskContext | None = dask_ctx
            executor_options["quent_context"] = self._set_quent(quent_context)
            dask_ctx = DaskContext(
                client=dask_client,
                rapidsmpf_id=rapidsmpf_id,
                quent_controller_runtime=self._quent_runtime,
                owned_client=owned_client,
                owned_cluster=owned_cluster,
            )
            self._dask_context = dask_ctx
            super().__init__(
                nranks=nranks,
                executor_options={
                    **executor_options,
                    "cluster": "dask",
                    "dask_context": dask_ctx,
                },
                engine_options={**engine_options, "memory_resource": None},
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
        if self._dask_context is None:
            raise RuntimeError("Cannot reset a shut-down engine")
        # Resolve first: it can raise, and a failed reset must leave the engine unchanged.
        rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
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

        self.rapidsmpf_options = rapidsmpf_options
        rapidsmpf_options_as_bytes = self.rapidsmpf_options.serialize()

        ctx = self._dask_context
        # Reset all worker Contexts collectively. ``client.run`` blocks
        # until every worker's reset returns; the per-worker barrier
        # inside :func:`_reset_worker` synchronizes the teardown across
        # workers.
        ctx.client.run(
            functools.partial(
                _reset_worker,
                uid=ctx.rapidsmpf_id,
                kvikio_nthreads=executor_options["kvikio_nthreads"],
                kvikio_statistics=executor_options["kvikio_statistics"],
                kvikio_remote_io_backend=executor_options["kvikio_remote_io_backend"],
                kvikio_task_size=executor_options["kvikio_task_size"],
                kvikio_bounce_buffer_bytes=executor_options[
                    "kvikio_bounce_buffer_bytes"
                ],
                kvikio_reactor_count=executor_options["kvikio_reactor_count"],
                kvikio_request_ceiling=executor_options["kvikio_request_ceiling"],
            ),
            rapidsmpf_options_as_bytes,
        )

        # Handle quent_context change.
        new_quent_context: cudf_polars.quent.QuentConfig | None = executor_options.get(
            "quent_context", existing_quent_context
        )
        if new_quent_context != existing_quent_context:
            new_quent_context = self._set_quent(new_quent_context)
        executor_options["quent_context"] = new_quent_context
        new_ctx = DaskContext(
            client=ctx.client,
            rapidsmpf_id=ctx.rapidsmpf_id,
            quent_controller_runtime=self._quent_runtime,
            owned_client=ctx.owned_client,
            owned_cluster=ctx.owned_cluster,
        )
        self._dask_context = new_ctx

        # Re-run ``StreamingEngine.__init__`` on the existing instance to
        # reconfigure the polars ``GPUEngine`` layer (``self.config``,
        # ``self.device``, etc.) with the new options. Pass the existing
        # ``self._exit_stack`` so any registered callbacks survive.
        StreamingEngine.__init__(
            self,
            nranks=self._nranks,
            executor_options={
                **executor_options,
                "cluster": "dask",
                "dask_context": new_ctx,
            },
            engine_options={**engine_options, "memory_resource": None},
            exit_stack=self._exit_stack,
        )

    def _set_quent(
        self, quent_context: cudf_polars.quent.QuentConfig | None
    ) -> cudf_polars.quent.QuentConfig | None:
        """Replace this engine's Dask Quent runtimes."""
        ctx = self._dask_ctx
        if self._quent_runtime is not None:
            steps: list[Callable[[], object]] = [
                # Workers first so the collector can drain before we close it.
                lambda: ctx.client.run(
                    functools.partial(
                        _update_quent_on_worker, None, None, uid=ctx.rapidsmpf_id
                    )
                )
            ]
            steps.append(self._quent_runtime.close)
            try:
                run_cleanup_steps("Dask Quent shutdown failed", *steps)
            finally:
                self._quent_runtime = None
        if quent_context is None:
            return None
        self._quent_runtime = QuentControllerRuntime.create(
            quent_context,
            backend="dask",
        )
        try:
            ctx.client.run(
                functools.partial(
                    _update_quent_on_worker,
                    quent_context,
                    self._quent_runtime.collector_address,
                    uid=ctx.rapidsmpf_id,
                )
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
        dask_client: distributed.Client | None = None,
        scheduler_options: dict[str, Any] | None = None,
    ) -> DaskEngine:
        """
        Create a :class:`DaskEngine` from a :class:`~cudf_polars.engine.options.StreamingOptions` object.

        This is the recommended way to construct a ``DaskEngine`` for typical
        use. All RapidsMPF, executor, and engine options are read from
        ``options``; unset fields fall back to environment variables and then
        to built-in defaults.

        Parameters
        ----------
        options
            Unified streaming configuration.
        dask_client
            An existing :class:`distributed.Client` to use. If ``None``, a
            :class:`distributed.SpecCluster` is created automatically.
        scheduler_options
            Scheduler specification passed to :class:`~distributed.SpecCluster`,
            as in :class:`DaskEngine`. Ignored when ``dask_client`` is provided.

        Returns
        -------
        A new :class:`DaskEngine` instance.

        Examples
        --------
        >>> from cudf_polars.engine.options import StreamingOptions
        >>> opts = StreamingOptions(num_streaming_threads=4, fallback_mode="silent")
        >>> with DaskEngine.from_options(opts) as engine:  # doctest: +SKIP
        ...     result = pl.LazyFrame({"a": [1, 2, 3]}).collect(engine=engine)
        """
        return cls(
            dask_client=dask_client,
            scheduler_options=scheduler_options,
            rapidsmpf_options=options.to_rapidsmpf_options(),
            executor_options=options.to_executor_options(),
            engine_options=options.to_engine_options(),
        )

    @property
    def _dask_ctx(self) -> DaskContext:
        if self._dask_context is None:
            raise RuntimeError("dask_context is not available after shutdown")
        return self._dask_context

    def gather_cluster_info(self) -> list[ClusterInfo]:
        """
        Collect diagnostic information from every rank.

        Returns
        -------
        List of :class:`~cudf_polars.engine.core.ClusterInfo`, one per rank.
        """
        return list(self._run_by_rank(_get_cluster_info).values())

    def gather_statistics(self, *, clear: bool = False) -> list[Statistics]:
        """
        Collect statistics from every rank via ``client.run``.

        Parameters
        ----------
        clear
            If ``True``, clear each rank's statistics after gathering.

        Returns
        -------
        List of :class:`~rapidsmpf.statistics.Statistics`, one per rank,
        ordered by rank index.
        """
        return list(self._run_by_rank(_get_statistics, clear=clear).values())

    def gather_io_summary(self, *, clear: bool = False) -> dict[int, kvikio.Summary]:
        """
        Collect kvikio I/O statistics from every rank via ``client.run``.

        Parameters
        ----------
        clear
            If ``True``, restart each rank's measured span after reading.

        Returns
        -------
        A :class:`kvikio.Summary` per rank, keyed by rank index, omitting
        ranks that are not counting.
        """
        summaries = self._run_by_rank(_get_io_summary, clear=clear)
        return {
            rank: summary for rank, summary in summaries.items() if summary is not None
        }

    def shutdown(self) -> None:
        """
        Shut down all Dask workers' GPU resources.

        Drains buffered Quent events from all workers before tearing down,
        then emits ``Engine.exit`` on the client.

        If the cluster and client were created by this engine, they are also
        closed. Safe to call more than once. Must be called on the same thread
        that created the engine.

        Raises
        ------
        ExceptionGroup
            If one or more workers raise an unexpected exception during teardown.
        """
        if self._dask_context is None:
            return  # already shut down
        try:
            super().shutdown()
        finally:
            self._dask_context = None
            self._quent_runtime = None

    def _run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> list[T]:
        return list(self._run_by_rank(_run_with_rank, func, *args, **kwargs).values())

    def _run_by_rank(
        self, func: Callable[..., tuple[int, T]], *args: Any, **kwargs: Any
    ) -> dict[int, T]:
        """
        Run ``func`` on every worker and return the results keyed by rank.

        Parameters
        ----------
        func
            Runs on each worker, returning ``(rank, result)``.
        args
            Positional arguments for ``func``.
        kwargs
            Keyword arguments for ``func``.

        Returns
        -------
        One result per rank, keyed by rank and in rank order.
        """
        results = self._dask_ctx.client.run(
            functools.partial(func, *args, uid=self._dask_ctx.rapidsmpf_id, **kwargs)
        )
        return dict(sorted(results.values(), key=lambda pair: pair[0]))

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
        A persisted query result; each rank's partition stays GPU-resident on
        the worker that produced it.

        Examples
        --------
        >>> with DaskEngine() as engine:  # doctest: +SKIP
        ...     result = engine.execute(pl.scan_parquet("data/*.parquet"))
        ...     df = result.lazy().filter(pl.col("x") > 0).collect(engine=engine)
        """
        backend = DaskPersistedBackend(self._dask_ctx)
        return execute_persisted_query(
            self, lf, backend, self._dask_ctx.rapidsmpf_id, optimizations
        )
