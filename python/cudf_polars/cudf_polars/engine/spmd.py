# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RapidsMPF streaming-engine using the SPMD Cluster style."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import cuda.bindings.driver as cuda_driver
import cuda.core
import kvikio
import kvikio.defaults
import ucxx._lib.libucxx as ucx_api

import pylibcudf as plc
import rmm.mr
from cudf_streaming.partition_utils import (
    packed_data_from_cudf_packed_columns,
    unpack_and_concat,
)
from pylibcudf.contiguous_split import pack
from rapidsmpf import bootstrap
from rapidsmpf.coll import AllGather
from rapidsmpf.communicator.single import (
    new_communicator as single_communicator,
)
from rapidsmpf.communicator.ucxx import (
    barrier,
    get_root_ucxx_address,
    new_communicator,
)
from rapidsmpf.progress_thread import ProgressThread
from rapidsmpf.statistics import Statistics
from rapidsmpf.streaming.core.context import Context

import cudf_polars.quent
from cudf_polars.containers import DataFrame, DataType
from cudf_polars.engine import persisted_result, rank_local_store
from cudf_polars.engine.core import (
    ClusterInfo,
    StreamingEngine,
    all_gather_host_data,
    check_reserved_keys,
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
from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.persisted_result import (
    PersistedBackend,
    execute_persisted_query,
)
from cudf_polars.quent._runtime import (
    QuentControllerRuntime,
    QuentWorkerRuntime,
)
from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id
from cudf_polars.streaming.actor_graph.utils import set_memory_resource
from cudf_polars.unstable import unstable
from cudf_polars.utils.cleanup import run_cleanup_steps
from cudf_polars.utils.config import (
    MemoryResourceConfig,
    SPMDContext,
    StreamingExecutor,
    configure_kvikio,
    resolve_kvikio_executor_options,
    resolve_quent_context,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import polars as pl

    from cudf_streaming.channel_metadata import ChannelMetadata
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.config import Options
    from rapidsmpf.rmm_resource_adaptor import RmmResourceAdaptor

    from cudf_polars.dsl.ir import IR
    from cudf_polars.engine.core import T
    from cudf_polars.engine.persisted_result import PersistedQueryResult
    from cudf_polars.quent._context import QuentQueryWorkerState
    from cudf_polars.streaming.parallel import ConfigOptions
    from cudf_polars.utils.config import StreamingExecutor


def use_gpu(index: int | str) -> None:
    """
    Restrict this process to a single GPU.

    A streaming engine runs on CUDA device ordinal 0. This restricts the process
    to the one GPU, so it becomes ordinal 0, then checks that it took effect.
    Keeping other GPUs visible also works, provided the engine's GPU is first in
    ``CUDA_VISIBLE_DEVICES``.

    Call this before anything in the process uses CUDA. Imports are fine, so
    this can sit alongside them at the top of a script, but it must come before
    the first CUDA call, such as ``torch.cuda.set_device``. ``CUDA_VISIBLE_DEVICES``
    is only read when CUDA initializes, so afterwards there is no way to change
    which GPUs a process can see.

    Launchers usually do this for you. ``rrun`` assigns a GPU to each rank, as do
    the Dask and Ray frontends for their workers. This is for a process that no
    launcher has set up, such as one started by ``torchrun``.

    Parameters
    ----------
    index
        The GPU to use, as an index into the currently visible devices or as a
        GPU UUID.

    Raises
    ------
    RuntimeError
        If CUDA is already initialized, so the process is stuck with the devices
        it can already see, if ``index`` does not name a visible GPU, or if it
        names more than one.

    Examples
    --------
    Under ``torchrun``, give each rank the GPU matching its local rank:

    >>> import os
    >>> from cudf_polars.engine.spmd import use_gpu
    >>> use_gpu(int(os.environ["LOCAL_RANK"]))  # doctest: +SKIP
    """
    # CUDA reads CUDA_VISIBLE_DEVICES once, when it initializes, so after that
    # setting it changes nothing. Check first: a count taken afterwards cannot
    # tell "the mask took effect" from "CUDA was already running with a single,
    # different GPU". This probe does not initialize CUDA itself.
    status, _ = cuda_driver.cuCtxGetCurrent()
    if status != cuda_driver.CUresult.CUDA_ERROR_NOT_INITIALIZED:
        raise RuntimeError(
            "CUDA is already initialized in this process, so its visible GPUs "
            "are fixed and use_gpu() cannot change them. Call use_gpu() before "
            "the first CUDA call, such as torch.cuda.set_device() or "
            "dist.init_process_group(), or start a fresh process."
        )

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and isinstance(index, int):
        # An index means "into the devices visible now", which is not the same
        # as the physical device index once something has already restricted
        # them. A scheduler that allocated GPUs 3 and 5 leaves
        # CUDA_VISIBLE_DEVICES="3,5", where index 1 is GPU 5, not GPU 1.
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        if not 0 <= index < len(tokens):
            raise RuntimeError(
                f"GPU index {index} is out of range: CUDA_VISIBLE_DEVICES is "
                f"{visible!r}, so this process can see {len(tokens)} GPUs."
            )
        selected: str = tokens[index]
    else:
        selected = str(index)

    os.environ["CUDA_VISIBLE_DEVICES"] = selected
    # This initializes CUDA, fixing the visible devices to the one just set.
    try:
        count = len(cuda.core.Device.get_all_devices())
    except Exception as e:
        raise RuntimeError(
            f"no GPU matches CUDA_VISIBLE_DEVICES={selected!r}. Pass an index "
            "into the devices visible before this call, or a GPU UUID."
        ) from e
    if count != 1:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES={selected!r} makes {count} GPUs visible, "
            "where use_gpu() selects exactly one. Pass a single index or UUID."
        )


def _check_engine_gpu_is_first() -> None:
    """
    Raise :exc:`RuntimeError` unless the engine's GPU is CUDA device ordinal 0.

    A streaming engine runs on ordinal 0, so its GPU must come first in
    ``CUDA_VISIBLE_DEVICES``. Other GPUs may stay visible.

    It runs its actors on threads created by rapidsmpf, and the current CUDA
    device is per-thread: a new thread always starts on ordinal 0, whatever the
    thread that created it had selected. Putting the engine's GPU first is what
    makes that safe, because ordinal 0 is then the device every thread already
    uses.

    Raises
    ------
    RuntimeError
        If the current CUDA device is not ordinal 0.
    """
    device = cuda.core.Device().device_id
    if device != 0:
        raise RuntimeError(
            "cudf-polars streaming engines run on CUDA device ordinal 0, but "
            f"the current device is ordinal {device}. Put that GPU first in "
            "CUDA_VISIBLE_DEVICES rather than selecting it by ordinal, before "
            "the first CUDA call:\n"
            "    from cudf_polars.engine.spmd import use_gpu\n"
            f"    use_gpu({device})\n"
            "Launchers such as rrun, and the Dask and Ray frontends, already do "
            "this for their workers."
        )


def evaluate_pipeline_spmd_mode(
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    collect_metadata: bool = False,
    query_id: uuid.UUID,
) -> tuple[DataFrame, list[ChannelMetadata] | None]:
    """
    Build and evaluate a RapidsMPF streaming pipeline in SPMD mode.

    In SPMD mode every rank executes the same Python/Polars script
    independently.  Each rank owns its local DataFrames, which are
    treated as rank-local partitions of a larger distributed dataset and
    fed directly into the pipeline.  Collective operations (shuffles,
    all-gathers, etc.) coordinate across ranks to produce a globally
    consistent result.

    IR lowering is performed collectively on the workers: rank 0
    collects scan statistics and allgathers them, then every rank
    lowers the graph independently.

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
    The GPU-resident output :class:`~cudf_polars.containers.DataFrame` and,
    if ``collect_metadata`` is True, the list of channel metadata objects;
    otherwise ``None``.
    """
    if config_options.executor.spmd_context is None:
        raise RuntimeError("spmd_context must be set for SPMD mode")
    comm = config_options.executor.spmd_context.comm
    context = config_options.executor.spmd_context.context
    py_executor = config_options.executor.spmd_context.py_executor
    spmd_context = config_options.executor.spmd_context

    quent_context = config_options.executor.quent_context
    quent_worker_runtime = spmd_context.quent_worker_runtime
    quent_controller_runtime = spmd_context.quent_controller_runtime
    query_scope: contextlib.AbstractContextManager = contextlib.nullcontext()
    worker_query_scope: contextlib.AbstractContextManager[
        QuentQueryWorkerState | None
    ] = contextlib.nullcontext()
    if quent_context is not None:
        assert quent_worker_runtime is not None
        query_id = synchronize_quent_query_id(
            comm=comm,
            context=context,
            query_id=query_id,
        )
        worker_query_scope = quent_worker_runtime.query(query_id)
        if comm.rank == 0:
            assert quent_controller_runtime is not None
            query_scope = quent_controller_runtime.query(
                query_id,
                query_config=quent_context.query,
            )
    with query_scope, worker_query_scope as quent_query_worker_state:
        df, metadata = evaluate_on_rank(
            context,
            comm,
            py_executor,
            ir,
            config_options,
            quent_query_worker_state=quent_query_worker_state,
            query_id=query_id,
        )
    return df, metadata if collect_metadata else None


def allgather_polars_dataframe(
    *,
    engine: SPMDEngine,
    local_df: pl.DataFrame,
    op_id: int,
) -> pl.DataFrame:
    """
    AllGather a rank-local DataFrame so every rank receives the full result.

    Each rank contributes its local ``local_df`` partition and receives the
    concatenation of all ranks' partitions in rank order. This is the SPMD
    equivalent of a distributed ``collect``: after the call, every rank holds
    the same complete dataset.

    Parameters
    ----------
    engine
        The active :class:`SPMDEngine`.
    local_df
        Rank-local DataFrame to contribute.
    op_id
        Operation ID for this AllGather collective. Must be identical on every
        rank. For example, use :func:`~cudf_polars.streaming.actor_graph.collectives.common.reserve_op_id` to obtain a collision-free
        ID from the same pool used internally by cudf-polars. Avoid passing
        hardcoded integers.

    Returns
    -------
    DataFrame containing rows from all ranks, ordered by rank.

    Raises
    ------
    RuntimeError
        If ``engine`` has already been shut down.
    """
    comm = engine.comm
    ctx = engine.context
    stream = ctx.br().stream_pool.get_stream()
    col_names = local_df.columns
    dtypes = [DataType(dtype) for dtype in local_df.dtypes]

    plc_table = plc.Table.from_arrow(local_df, stream=stream)

    packed_data = packed_data_from_cudf_packed_columns(
        pack(plc_table, stream),
        stream,
        ctx.br(),
    )
    # Bulk AllGather: each rank contributes once (sequence_number=0)
    allgather = AllGather(comm, op_id, ctx.br())
    try:
        allgather.insert(0, packed_data)
    finally:
        allgather.insert_finished()
    results = allgather.wait_and_extract(ordered=True)

    # Deserialize and concatenate each rank's contribution
    plc_result = unpack_and_concat(results, stream, ctx.br())

    # pylibcudf Table -> pl.DataFrame (restore column names)
    return DataFrame.from_table(
        plc_result,
        col_names,
        dtypes,
        stream,
    ).to_polars()


def synchronize_quent_configuration(
    *,
    comm: Communicator,
    context: Context,
    quent_config: cudf_polars.quent.QuentConfig,
    collector_address: str,
) -> tuple[cudf_polars.quent.QuentConfig, str]:
    """
    Broadcast rank 0's Quent configuration in one collective.

    Rank 0 selects the context IDs and starts the Collector. Every process
    receives that serialized context and the Collector's advertised address.
    """
    if comm.nranks == 1:
        return quent_config, collector_address
    if comm.rank == 0:
        data = json.dumps(
            {
                "context": quent_config._serialize().decode(),
                "collector_address": collector_address,
            }
        ).encode()
    else:
        data = b""
    with reserve_op_id() as op_id:
        all_data = all_gather_host_data(comm, context.br(), op_id, data)
    synchronized = json.loads(all_data[0])
    return (
        cudf_polars.quent.QuentConfig._deserialize(synchronized["context"].encode()),
        synchronized["collector_address"],
    )


def synchronize_quent_reset_contexts(
    *,
    comm: Communicator,
    context: Context,
    existing_context: cudf_polars.quent.QuentConfig | None,
    new_context: cudf_polars.quent.QuentConfig | None,
) -> tuple[
    cudf_polars.quent.QuentConfig | None,
    cudf_polars.quent.QuentConfig | None,
]:
    """Broadcast rank 0's current and requested Quent contexts."""
    if comm.nranks == 1:
        return existing_context, new_context
    if comm.rank == 0:
        data = json.dumps(
            {
                "existing": (
                    existing_context._serialize().decode()
                    if existing_context is not None
                    else None
                ),
                "new": (
                    new_context._serialize().decode()
                    if new_context is not None
                    else None
                ),
            }
        ).encode()
    else:
        data = b""
    with reserve_op_id() as op_id:
        all_data = all_gather_host_data(comm, context.br(), op_id, data)
    synchronized = json.loads(all_data[0])
    existing_data = synchronized["existing"]
    new_data = synchronized["new"]
    deserialized_existing = (
        cudf_polars.quent.QuentConfig._deserialize(existing_data.encode())
        if existing_data is not None
        else None
    )
    deserialized_new = (
        cudf_polars.quent.QuentConfig._deserialize(new_data.encode())
        if new_data is not None
        else None
    )
    return (deserialized_existing, deserialized_new)


def synchronize_quent_query_id(
    *,
    comm: Communicator,
    context: Context,
    query_id: uuid.UUID,
) -> uuid.UUID:
    """Use rank 0's per-collect query UUID on every SPMD rank."""
    if comm.nranks == 1:
        return query_id
    data = query_id.bytes if comm.rank == 0 else b""
    with reserve_op_id() as op_id:
        all_data = all_gather_host_data(comm, context.br(), op_id, data)
    return uuid.UUID(bytes=all_data[0])


class SPMDEngine(StreamingEngine):
    """
    Multi-GPU Polars engine for SPMD executions.

    Bootstraps a RapidsMPF SPMD context and returns a matching engine.

    **SPMD execution model**

    SPMD (Single Program, Multiple Data) is a parallel programming model where each
    process runs the *same* Python script independently on its own slice of data.
    When launched with the RapidsMPF launcher `rrun`, multiple identical processes
    are started. Each process owns a rank-local :class:`~polars.LazyFrame`
    representing its partition of the distributed dataset. Collective operations,
    such as shuffles, all-gathers, and joins, coordinate across ranks to produce
    a globally consistent result.

    Prefer :meth:`from_options` for typical use. Pass a :class:`~cudf_polars.engine.options.StreamingOptions`
    instance for a unified, typed interface. The ``__init__`` parameters (``rapidsmpf_options``,
    ``executor_options``, ``engine_options``) are intended for advanced use when
    fine-grained control is needed.

    This class is the primary entry point for SPMD execution. It:

    - Bootstraps a communicator connecting all ranks. When launched with ``rrun``
      this is a full UCXX communicator. When running as a normal single Python
      process (no ``rrun``) it falls back to a lightweight single-rank communicator
      that requires no external communication library (no UCXX, Ray, or Dask).
    - Creates a RapidsMPF :class:`~rapidsmpf.streaming.core.context.Context`
      that owns GPU memory and a CUDA-stream pool.

    All resources (communicator, stream pool, thread-pool) are released when
    :meth:`~SPMDEngine.shutdown` is called or the engine is used as a context
    manager.

    **Memory resource**

    ``SPMDEngine`` captures the configured device memory resource at construction
    and hands it to the RapidsMPF ``Context``, which wraps it in an internal
    tracking ``RmmResourceAdaptor`` (exposed via ``BufferResource.device_mr_adaptor()``).
    That tracking adaptor is installed as the current device resource so libcudf
    temporary allocations and the RapidsMPF ``Context`` share the same resource;
    the previous current resource is restored on shutdown.

    To use a custom allocator, call ``rmm.mr.set_current_device_resource(your_mr)``
    before constructing ``SPMDEngine``. Do not pre-wrap it in ``RmmResourceAdaptor``.

    .. code-block:: python

        import rmm

        # Optional: install a pool allocator before constructing SPMDEngine.
        # rmm.mr.set_current_device_resource(
        #     rmm.mr.PoolMemoryResource(rmm.mr.CudaMemoryResource())
        # )
        with SPMDEngine(...) as engine:
            ...

    **DataFrame and LazyFrame semantics**

    Because every rank runs an independent Python process, a :class:`~polars.DataFrame`
    is always *rank-local* i.e. it contains only that rank's partition of the distributed
    dataset.  This is true whether the DataFrame originates from a file reader or from
    Python literals.

    File-based sources (``scan_parquet``, ``scan_csv``, ...) distribute their work
    automatically: the engine assigns disjoint file- or row-group ranges to each rank,
    so different ranks produce different data.

    An in-memory ``DataFrame`` (or one produced by a previous ``collect``) is already
    rank-local by construction.  Each rank processes its own copy in full; the engine
    does **not** re-slice it across ranks.  In particular, the two patterns below are
    equivalent:

    .. code-block:: python

        # One-step: scan and transform in a single pipeline
        result = pl.scan_parquet(...).pipe(transform).collect(engine=engine)

        # Two-step: collect an intermediate result, then transform
        intermediate = pl.scan_parquet(...).collect(engine=engine)
        result = intermediate.lazy().pipe(transform).collect(engine=engine)

    In both cases rank k operates on exactly the data it read from parquet. The
    intermediate ``collect`` simply materializes the data in memory; it does not
    change which rows belong to which rank.

    **Query symmetry requirement**

    Every rank must issue the *same* sequence of Polars queries in the *same*
    order.  Collective operations (shuffles, all-gathers, joins) are matched
    across ranks by a monotonically increasing operation ID; if one rank calls
    a collective that another rank does not, all ranks will deadlock.  This means
    your driver script must be fully deterministic: avoid rank-conditional
    ``collect`` calls, early exits, or any branching that would cause different
    ranks to execute different query graphs.

    Parameters
    ----------
    comm
        An already-bootstrapped communicator. When provided, the bootstrap step
        is skipped and the caller retains ownership; the communicator is **not**
        closed on shutdown. Pass this to share a single communicator across multiple
        engine lifetimes (e.g. a session-scoped pytest fixture).
        When ``None`` (default) a new communicator is bootstrapped automatically.
    rapidsmpf_options
        RapidsMPF-specific options. Defaults to the reading ``RAPIDSMPF_*``
        environment variables.
    executor_options
        Executor-specific options (e.g. ``max_rows_per_partition``).
    engine_options
        Engine-specific keyword arguments (e.g. ``raise_on_fail``, ``parquet_options``).

    Raises
    ------
    TypeError
        If ``executor_options`` or ``engine_options`` contains a reserved key.

    Notes
    -----
    Calls :func:`~cudf_polars.engine.hardware_binding.bind_to_gpu` at construction
    time, before RMM and communicator initialisation, so that CPU affinity, NUMA
    memory policy, and ``UCX_NET_DEVICES`` are set as early as possible. By default,
    binding is skipped under ``rrun`` (which already performs its own binding),
    see ``HardwareBindingPolicy.skip_under_rrun``.

    If a bootstrapped communicator is provided, the attached statistics
    object is used for all statistics logging, and enabled/disabled
    according to any options provided in ``rapidsmpf_options``.

    Examples
    --------
    Context-manager style (recommended for scripts):

    >>> with SPMDEngine() as engine:  # doctest: +SKIP
    ...     result = (
    ...         df.lazy().group_by("a").agg(pl.col("b").sum()).collect(engine=engine)
    ...     )
    ...     with reserve_op_id() as op_id:
    ...         full = allgather_polars_dataframe(
    ...             engine=engine, local_df=result, op_id=op_id
    ...         )

    Direct style (Jupyter / long-lived clusters):

    >>> engine = SPMDEngine()  # doctest: +SKIP
    >>> result = df.lazy().collect(engine=engine)  # doctest: +SKIP
    >>> engine.shutdown()  # doctest: +SKIP
    """

    def __init__(
        self,
        *,
        comm: Communicator | None = None,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        _check_engine_gpu_is_first()
        executor_options = resolve_kvikio_executor_options(executor_options or {})
        engine_options = engine_options or {}

        quent_context = resolve_quent_context(executor_options)
        executor_options["quent_context"] = quent_context
        self._quent_runtime = None
        self._quent_worker_runtime: QuentWorkerRuntime | None = None

        check_reserved_keys(executor_options, engine_options)
        hw_binding = cast(
            "HardwareBindingPolicy",
            engine_options.get("hardware_binding", HardwareBindingPolicy()),
        )
        bind_to_gpu(hw_binding)

        configure_kvikio(
            executor_options["kvikio_nthreads"],
            remote_io_backend=executor_options["kvikio_remote_io_backend"],
            task_size=executor_options["kvikio_task_size"],
            bounce_buffer_bytes=executor_options["kvikio_bounce_buffer_bytes"],
            reactor_count=executor_options["kvikio_reactor_count"],
            request_ceiling=executor_options["kvikio_request_ceiling"],
        )

        self.rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
        mr_config: MemoryResourceConfig = engine_options.get(
            "memory_resource_config", MemoryResourceConfig.default()
        )
        base_mr = mr_config.create_memory_resource()
        if comm is None:
            statistics = Statistics.from_options(self.rapidsmpf_options)
            if bootstrap.is_running_with_rrun():
                comm = bootstrap.create_ucxx_comm(
                    progress_thread=ProgressThread(statistics),
                    type=bootstrap.BackendType.AUTO,
                    options=self.rapidsmpf_options,
                )
            else:
                comm = single_communicator(
                    progress_thread=ProgressThread(statistics),
                    options=self.rapidsmpf_options,
                )
        else:
            statistics = reset_statistics_from_options(
                comm.progress_thread.statistics, self.rapidsmpf_options
            )
        # else: caller-provided comm; the caller retains ownership

        self._base_mr: rmm.mr.DeviceMemoryResource = base_mr
        self._mr: RmmResourceAdaptor  # set after `Context` is built (below).
        self._comm: Communicator | None = comm
        self._ctx: Context | None = None
        self._py_executor: ThreadPoolExecutor | None = None
        self._store_uid = uuid.uuid4().hex
        exit_stack = contextlib.ExitStack()
        self._kvikio_monitor = make_kvikio_monitor(
            enabled=executor_options["kvikio_statistics"]
        )
        exit_stack.callback(self._stop_kvikio_monitor)

        # TODO: there's no reason our API needs a plain dict[str, Any] rather than
        # a typed config object here.
        try:
            # Register `_cleanup_ctx`, which shuts down whatever `self._ctx` points
            # to at engine shutdown time, i.e. the `Context` from the latest reset.
            self._ctx = Context.from_options(
                comm.logger, base_mr, self.rapidsmpf_options, statistics
            )
            # `Context` wraps `base_mr` in its `BufferResource`'s internal
            # tracking `RmmResourceAdaptor`. Capture it as `self._mr` and
            # install it as the current device resource so libcudf temporary
            # allocations share the same resource and are tracked.
            self._mr = self._ctx.br().device_mr_adaptor()
            exit_stack.enter_context(set_memory_resource(self._mr))
            exit_stack.callback(self._cleanup_ctx)

            self._quent_worker_id = uuid.uuid4()
            _, quent_context = synchronize_quent_reset_contexts(
                comm=comm,
                context=self._ctx,
                existing_context=None,
                new_context=quent_context,
            )
            executor_options["quent_context"] = self._set_quent(quent_context)
            effective_quent_context = executor_options["quent_context"]
            engine_id = (
                effective_quent_context.engine_id
                if effective_quent_context is not None
                else uuid.uuid4()
            )

            # Register after `_cleanup_ctx` so on teardown (LIFO) the
            # executor shuts down first. `wait=True` is safe because
            # rapidsmpf's `run_actor_network` awaits its only submitted
            # future so by the time we reach shutdown the executor has no
            # in-flight work and wait returns immediately.
            self._py_executor = ThreadPoolExecutor(
                max_workers=cast("int", executor_options.get("num_py_executors", 8)),
                thread_name_prefix="spmd-executor",
            )
            exit_stack.callback(
                self._py_executor.shutdown, wait=True, cancel_futures=True
            )

            super().__init__(
                nranks=comm.nranks,
                executor_options={
                    **executor_options,
                    "cluster": "spmd",
                    "spmd_context": SPMDContext(
                        comm=comm,
                        engine_id=engine_id,
                        worker_id=self._quent_worker_id,
                        quent_controller_runtime=self._quent_runtime,
                        quent_worker_runtime=self._quent_worker_runtime,
                        context=self._ctx,
                        py_executor=self._py_executor,
                    ),
                },
                engine_options={
                    **engine_options,
                    "memory_resource": self._ctx.br().device_mr,
                },
                exit_stack=exit_stack,
            )
            exit_stack.callback(self._shutdown_spmd)
        except Exception:
            exit_stack.close()
            raise

    def _stop_kvikio_monitor(self) -> None:
        """Stop this rank's kvikio monitor if any; called from exit-stack."""
        if self._kvikio_monitor is not None:
            self._kvikio_monitor.stop()
            self._kvikio_monitor = None

    def _cleanup_ctx(self) -> None:
        """
        Shut down the current ``self._ctx`` if any; called from exit-stack.

        ``Context.shutdown()`` is idempotent on the rapidsmpf C++ side, so this is
        safe even if a prior ``_reset`` already shut down a now-replaced Context.
        """
        if self._ctx is not None:
            self._ctx.shutdown()
            self._ctx = None

    def _close_quent_worker(self) -> None:
        """Close and clear this rank's Quent worker runtime."""
        if self._quent_worker_runtime is not None:
            try:
                self._quent_worker_runtime.close()
            finally:
                self._quent_worker_runtime = None

    def _close_quent_controller(self) -> None:
        """Close and clear the rank-zero Quent controller runtime."""
        if self._quent_runtime is not None:
            try:
                self._quent_runtime.close()
            finally:
                self._quent_runtime = None

    def _set_quent(
        self, quent_context: cudf_polars.quent.QuentConfig | None
    ) -> cudf_polars.quent.QuentConfig | None:
        """
        Replace this engine's Quent runtimes.

        Must be called collectively on all ranks, with ``quent_context`` either
        ``None`` on all ranks or not ``None`` on all ranks. Rank 0 starts the
        Collector and controller, and every rank starts a worker runtime.

        Parameters
        ----------
        quent_context
            Quent configuration to start, or ``None`` to only close.

        Returns
        -------
        Rank 0's synchronized Quent configuration, or ``None`` if Quent is
        disabled.
        """
        assert self._comm is not None
        assert self._ctx is not None
        comm = self._comm
        if self._quent_worker_runtime is not None or self._quent_runtime is not None:
            if comm.nranks > 1:  # pragma: no cover - requires a multi-rank test process
                barrier(comm)
            self._close_quent_worker()
            if comm.nranks > 1:  # pragma: no cover - requires a multi-rank test process
                barrier(comm)
            if comm.rank == 0:
                self._close_quent_controller()
            if comm.nranks > 1:  # pragma: no cover - requires a multi-rank test process
                barrier(comm)
        if quent_context is None:
            return None
        collector_address: str = ""
        try:
            if comm.rank == 0:
                self._quent_runtime = QuentControllerRuntime.create(
                    quent_context,
                    backend="spmd",
                )
                collector_address = self._quent_runtime.collector_address
            quent_context, collector_address = synchronize_quent_configuration(
                comm=comm,
                context=self._ctx,
                quent_config=quent_context,
                collector_address=collector_address,
            )
            self._quent_worker_runtime = QuentWorkerRuntime.create(
                quent_context,
                collector_address,
                worker_id=self._quent_worker_id,
                rank=comm.rank,
                nranks=comm.nranks,
                instance_name=f"rank-{comm.rank}",
                br=self._ctx.br(),
            )
        except BaseException:  # pragma: no cover - defensive startup cleanup
            steps: list[Callable[[], object]] = [
                self._close_quent_worker,
                self._close_quent_controller,
            ]
            run_cleanup_steps("SPMD Quent startup cleanup failed", *steps)
            raise
        return quent_context

    def _shutdown_spmd(self) -> None:
        """Run collective cleanup before local resources unwind."""
        steps: list[Callable[[], object]] = [self._drop_persisted]
        if self._quent_worker_runtime is not None or self._quent_runtime is not None:
            steps.append(  # pragma: no cover - same cleanup as reset
                functools.partial(self._set_quent, None)
            )
        run_cleanup_steps("SPMD engine shutdown failed", *steps)

    @classmethod
    def from_options(cls, options: StreamingOptions) -> SPMDEngine:
        """
        Create an :class:`SPMDEngine` from a :class:`~cudf_polars.engine.options.StreamingOptions` object.

        This is the recommended way to construct an ``SPMDEngine`` for typical
        use. All RapidsMPF, executor, and engine options are read from
        ``options``; unset fields fall back to environment variables and then
        to built-in defaults.

        Parameters
        ----------
        options
            Unified streaming configuration.

        Returns
        -------
        A new :class:`SPMDEngine` instance.

        Examples
        --------
        >>> from cudf_polars.engine.options import StreamingOptions
        >>> opts = StreamingOptions(num_streaming_threads=8, fallback_mode="silent")
        >>> with SPMDEngine.from_options(opts) as engine:  # doctest: +SKIP
        ...     result = df.lazy().collect(engine=engine)
        """
        return cls(
            rapidsmpf_options=options.to_rapidsmpf_options(),
            executor_options=options.to_executor_options(),
            engine_options=options.to_engine_options(),
        )

    def _drop_persisted(self) -> None:
        """Drop this engine's persisted partitions from the rank-local store."""
        rank_local_store.close_store(self._store_uid)

    @classmethod
    @unstable()
    def from_torch_distributed(
        cls,
        options: StreamingOptions | None = None,
        *,
        group: Any = None,
    ) -> SPMDEngine:
        """
        Build an :class:`SPMDEngine` using ``torch.distributed`` for rendezvous.

        Reads ``rank`` and ``world_size`` from the active ``torch.distributed``
        process group, exchanges the UCXX root address via
        :func:`torch.distributed.broadcast_object_list`, and constructs a UCXX
        communicator shared by all ranks. The returned engine is then built on
        top of that communicator.

        ``engine.rank`` is the communicator's own numbering, which UCXX assigns
        by the order ranks connect. It need not equal ``dist.get_rank()``, just
        as it need not equal ``RRUN_RANK`` under ``rrun``. Each rank keeps and
        reads its own data either way, so the two numberings are independent
        rather than inconsistent. Do not use one to index something keyed by
        the other.

        ``torch.distributed.init_process_group`` must already be called on every
        rank. The typical pattern is to launch the script with ``torchrun`` so
        that ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK`` / ``MASTER_ADDR`` /
        ``MASTER_PORT`` are set, then give the rank its GPU with :func:`use_gpu`
        *before* ``dist.init_process_group(backend="nccl")``, since initializing
        NCCL is itself a CUDA call and fixes the visible devices.

        Options are read as in :meth:`from_options`: every RapidsMPF, executor
        and engine option comes from ``options``, and unset fields fall back to
        environment variables and then to built-in defaults.

        Parameters
        ----------
        options
            Unified streaming configuration. ``None`` is the same as a default
            :class:`~cudf_polars.engine.options.StreamingOptions`.
        group
            Optional ``torch.distributed`` process group. ``None`` uses the
            default (world) group.

        Returns
        -------
        A new :class:`SPMDEngine` bound to the bootstrapped UCXX communicator.

        Raises
        ------
        RuntimeError
            If ``torch.distributed`` is not initialized on this rank.

        Examples
        --------
        >>> # launch with: torchrun --nproc-per-node=$(nvidia-smi -L | wc -l) script.py
        >>> import os, torch, torch.distributed as dist
        >>> from cudf_polars.engine.spmd import use_gpu
        >>> use_gpu(int(os.environ["LOCAL_RANK"]))  # doctest: +SKIP
        >>> torch.cuda.set_device(0)  # doctest: +SKIP
        >>> dist.init_process_group(backend="nccl")  # doctest: +SKIP
        >>> with SPMDEngine.from_torch_distributed() as engine:  # doctest: +SKIP
        ...     df = lf.collect(engine=engine)
        >>> dist.destroy_process_group()  # doctest: +SKIP
        """
        import torch.distributed as dist

        if options is None:
            options = StreamingOptions()
        rapidsmpf_options = options.to_rapidsmpf_options()
        executor_options = options.to_executor_options()
        engine_options = options.to_engine_options()

        if not dist.is_initialized():
            raise RuntimeError(
                "torch.distributed is not initialized; call "
                "dist.init_process_group(...) before "
                "SPMDEngine.from_torch_distributed()"
            )
        # The engine's own check runs too late here, after the communicator
        # below has been set up on this device.
        _check_engine_gpu_is_first()

        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)

        # Resolve options once here so the value we pass to `new_communicator`
        # and the value the engine ultimately uses are derived from the same
        # source (env vars + caller overrides).
        resolved_options = resolve_rapidsmpf_options(rapidsmpf_options)

        # Rank 0 creates the root UCXX communicator and publishes its address;
        # all other ranks join using that address. Mirrors the two-phase
        # bootstrap used by the Ray and Dask launchers.
        comm: Communicator | None
        if rank == 0:
            comm = new_communicator(
                nranks=world_size,
                ucx_worker=None,
                root_ucxx_address=None,
                options=resolved_options,
                progress_thread=ProgressThread(),
            )
            root_address: bytes | None = bytes(get_root_ucxx_address(comm))
        else:
            comm = None
            root_address = None

        addr_box: list[bytes | None] = [root_address]
        # `src` is a global rank. `group_src` would take the group rank directly
        # but needs PyTorch 2.6.
        src = 0 if group is None else dist.get_global_rank(group, 0)
        dist.broadcast_object_list(addr_box, src=src, group=group)
        root_address = addr_box[0]
        if root_address is None:
            raise RuntimeError(
                "broadcast of UCXX root address returned None; "
                "rank 0 did not publish an address."
            )

        if rank != 0:
            ucx_addr = ucx_api.UCXAddress.create_from_buffer(root_address)
            comm = new_communicator(
                nranks=world_size,
                ucx_worker=None,
                root_ucxx_address=ucx_addr,
                options=resolved_options,
                progress_thread=ProgressThread(),
            )

        assert comm is not None
        if world_size > 1:
            # Finish the UCXX bootstrap before returning. While a rank is still
            # inside `new_communicator` it needs the root to progress the
            # handshake, so any other collective here would block the root and
            # deadlock the two runtimes against each other.
            barrier(comm)

        return cls(
            comm=comm,
            rapidsmpf_options=resolved_options,
            executor_options=executor_options,
            engine_options=engine_options,
        )

    def _reset(
        self,
        *,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        """
        Reset the engine; see :meth:`StreamingEngine._reset` for the contract.

        Must be called collectively on all ranks. A barrier ensures no
        rank tears down its Context while peers may still be using it.
        """
        if self._ctx is None:
            raise RuntimeError("Cannot reset a shut-down engine")
        assert self._comm is not None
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
        configure_kvikio(
            executor_options["kvikio_nthreads"],
            remote_io_backend=executor_options["kvikio_remote_io_backend"],
            task_size=executor_options["kvikio_task_size"],
            bounce_buffer_bytes=executor_options["kvikio_bounce_buffer_bytes"],
            reactor_count=executor_options["kvikio_reactor_count"],
            request_ceiling=executor_options["kvikio_request_ceiling"],
        )
        engine_options = engine_options or {}
        new_quent_context: cudf_polars.quent.QuentConfig | None = executor_options.get(
            "quent_context", existing_quent_context
        )
        existing_quent_context, new_quent_context = synchronize_quent_reset_contexts(
            comm=self._comm,
            context=self._ctx,
            existing_context=existing_quent_context,
            new_context=new_quent_context,
        )
        quent_changing = new_quent_context != existing_quent_context
        rapidsmpf_options = resolve_rapidsmpf_options(rapidsmpf_options)
        self.rapidsmpf_options = rapidsmpf_options

        if quent_changing:
            new_quent_context = self._set_quent(new_quent_context)
        executor_options["quent_context"] = new_quent_context

        # Free persisted partitions before the Context is torn down.
        self._drop_persisted()
        # Same-thread shutdown, _reset runs on the thread that built the
        # Context (the test driver's main thread). The per-engine RMM
        # resource is kept alive across resets, see :meth:`_cleanup_ctx`.
        self._ctx.shutdown()

        statistics = reset_statistics_from_options(
            self._comm.progress_thread.statistics, rapidsmpf_options
        )
        statistics.clear()
        self._kvikio_monitor = reset_kvikio_monitor(
            self._kvikio_monitor, enabled=executor_options["kvikio_statistics"]
        )

        self._ctx = Context.from_options(
            self._comm.logger, self._base_mr, rapidsmpf_options, statistics
        )
        # Refresh `self._mr` and the current device resource to the new
        # Context's tracking adaptor (the original adaptor was tied to the
        # now-defunct Context). The original ``set_memory_resource`` exit
        # callback still restores the pre-engine MR at engine shutdown.
        self._mr = self._ctx.br().device_mr_adaptor()
        rmm.mr.set_current_device_resource(self._mr)
        if self._quent_worker_runtime is not None:
            self._quent_worker_runtime.update_buffer_resource(self._ctx.br())

        effective_quent_context = executor_options["quent_context"]
        engine_id = (
            effective_quent_context.engine_id
            if effective_quent_context is not None
            else uuid.uuid4()
        )

        # Re-run ``StreamingEngine.__init__`` on the existing instance to
        # reconfigure the polars ``GPUEngine`` layer (``self.config``,
        # ``self.device``, etc.) with the new options. Pass the existing
        # ``self._exit_stack`` so any registered callbacks (notably
        # ``_cleanup_ctx`` and ``set_memory_resource``) survive.
        StreamingEngine.__init__(
            self,
            nranks=self._comm.nranks,
            executor_options={
                **executor_options,
                "cluster": "spmd",
                "spmd_context": SPMDContext(
                    comm=self._comm,
                    context=self._ctx,
                    py_executor=self.py_executor,
                    engine_id=engine_id,
                    worker_id=self._quent_worker_id,
                    quent_controller_runtime=self._quent_runtime,
                    quent_worker_runtime=self._quent_worker_runtime,
                ),
            },
            engine_options={
                **engine_options,
                "memory_resource": self._ctx.br().device_mr,
            },
            exit_stack=self._exit_stack,
        )

    @property
    def rank(self) -> int:
        """
        Rank index within the cluster (zero-based).

        Returns
        -------
        Rank index.

        Raises
        ------
        RuntimeError
            If called after :meth:`shutdown`.
        """
        return self.comm.rank

    @property
    def comm(self) -> Communicator:
        """
        The active RapidsMPF communicator.

        Returns
        -------
        Active communicator.

        Raises
        ------
        RuntimeError
            If called after :meth:`shutdown`.
        """
        if self._comm is None:
            raise RuntimeError("comm is not available after shutdown")
        return self._comm

    @property
    def context(self) -> Context:
        """
        The active RapidsMPF streaming context.

        Returns
        -------
        Active streaming context.

        Raises
        ------
        RuntimeError
            If called after :meth:`shutdown`.
        """
        if self._ctx is None:
            raise RuntimeError("context is not available after shutdown")
        return self._ctx

    @property
    def py_executor(self) -> ThreadPoolExecutor:
        """
        The thread-pool executor used to drive the actor network.

        Returns
        -------
        Active Python thread-pool executor.

        Raises
        ------
        RuntimeError
            If called after :meth:`shutdown`.
        """
        if self._py_executor is None:
            raise RuntimeError("py_executor is not available after shutdown")
        return self._py_executor

    def gather_cluster_info(self) -> list[ClusterInfo]:
        """
        Collect diagnostic information from every rank.

        This is a collective operation, every rank must call it.

        Returns
        -------
        List of :class:`~cudf_polars.engine.core.ClusterInfo`, one per rank.
        """
        data = json.dumps(dataclasses.asdict(ClusterInfo.local())).encode()
        with reserve_op_id() as op_id:
            results = all_gather_host_data(self.comm, self.context.br(), op_id, data)
        return [ClusterInfo(**json.loads(r)) for r in results]

    def gather_statistics(self, *, clear: bool = False) -> list[Statistics]:
        """
        Collect statistics from every rank via an all-gather.

        This is a collective operation, every rank must call it.

        Parameters
        ----------
        clear
            If ``True``, clear each rank's statistics after gathering.

        Returns
        -------
        List of :class:`~rapidsmpf.statistics.Statistics`, one per rank,
        ordered by rank index.
        """
        # Serialize before the optional clear so the returned stats still carry data.
        data = self.context.statistics().serialize()
        with reserve_op_id() as op_id:
            results = all_gather_host_data(self.comm, self.context.br(), op_id, data)
        if clear:
            self.context.statistics().clear()
        return [Statistics.deserialize(r) for r in results]

    def gather_io_summary(self, *, clear: bool = False) -> dict[int, kvikio.Summary]:
        """
        Collect kvikio I/O statistics from every rank via an all-gather.

        This is a collective operation, every rank must call it.

        Parameters
        ----------
        clear
            If ``True``, restart each rank's measured span after reading.

        Returns
        -------
        A :class:`kvikio.Summary` per rank, keyed by rank index, omitting
        ranks that are not counting.
        """
        summary = take_io_summary(self._kvikio_monitor, clear=clear)
        # A rank that is not counting sends nothing, which is distinguishable
        # from a zeroed summary because the latter is a fixed, non-empty size.
        data = b"" if summary is None else summary.serialize()
        with reserve_op_id() as op_id:
            results = all_gather_host_data(self.comm, self.context.br(), op_id, data)
        return {
            rank: kvikio.Summary.deserialize(r)
            for rank, r in enumerate(results)
            if r != b""
        }

    def shutdown(self) -> None:
        """
        Shut down the engine and release all owned resources.

        Idempotent: safe to call more than once. Must be called on the same
        thread that created the engine.
        """
        if self._ctx is None:
            return  # already shut down

        # The exit stack runs collective/persisted cleanup first, then the
        # executor, Context, memory resource, and monitor callbacks.
        try:
            super().shutdown()
        finally:
            self._comm = None
            self._ctx = None
            self._py_executor = None

    def _run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> list[T]:
        data = json.dumps(func(*args, **kwargs)).encode()
        with reserve_op_id() as op_id:
            results = all_gather_host_data(self.comm, self.context.br(), op_id, data)

        return [json.loads(r) for r in results]

    @unstable()
    def execute(
        self,
        lf: pl.LazyFrame,
        *,
        optimizations: pl.QueryOptFlags | None = None,
    ) -> PersistedQueryResult:
        """
        Execute a :class:`~polars.LazyFrame` and return a GPU-resident result.

        Unlike :meth:`~polars.LazyFrame.collect`, this method does not copy the
        result to host memory. The returned :class:`~cudf_polars.engine.persisted_result.PersistedQueryResult`
        keeps each rank's partition GPU-resident in its process. Call its
        :meth:`~cudf_polars.engine.persisted_result.PersistedQueryResult.lazy` to
        chain further operations without an intermediate host round-trip.

        This is a collective operation: every rank must call it with an
        equivalent query.

        Parameters
        ----------
        lf
            The lazy query to execute.
        optimizations
            Optimization passes to apply before execution. If ``None``, the
            default optimizations apply.

        Returns
        -------
        A persisted query result; each rank's partition stays GPU-resident in
        the process that produced it.

        Examples
        --------
        >>> with SPMDEngine() as engine:  # doctest: +SKIP
        ...     result = engine.execute(pl.scan_parquet("data/*.parquet"))
        ...     # Chain further work without copying to host:
        ...     df = result.lazy().filter(pl.col("x") > 0).collect(engine=engine)
        """
        backend = SpmdPersistedBackend(
            self._store_uid,
            self.context,
            self.comm,
            self.py_executor,
            self._quent_worker_runtime,
            self._quent_runtime,
        )
        return execute_persisted_query(
            self, lf, backend, self._store_uid, optimizations
        )


class SpmdPersistedBackend(PersistedBackend):
    """Persisted-result backend for SPMD."""

    def __init__(
        self,
        uid: str,
        ctx: Context,
        comm: Communicator,
        py_executor: ThreadPoolExecutor,
        quent_worker_runtime: QuentWorkerRuntime | None,
        quent_controller_runtime: QuentControllerRuntime | None,
    ) -> None:
        self._uid = uid
        self._ctx = ctx
        self._comm = comm
        self._py_executor = py_executor
        self._quent_worker_runtime = quent_worker_runtime
        self._quent_controller_runtime = quent_controller_runtime

    def prepare_query_id(self, query_id: uuid.UUID) -> uuid.UUID:
        """Use rank 0's query ID when Quent tracing is enabled."""
        if self._quent_worker_runtime is None:
            return query_id
        return synchronize_quent_query_id(
            comm=self._comm,
            context=self._ctx,
            query_id=query_id,
        )

    def execute_persisted(
        self,
        ir: IR,
        config_options: ConfigOptions[StreamingExecutor],
        query_id: uuid.UUID,
    ) -> list[int]:
        """Evaluate and store this rank's partition (see :class:`PersistedBackend`)."""
        query_scope: contextlib.AbstractContextManager[QuentQueryWorkerState | None] = (
            contextlib.nullcontext()
        )
        if config_options.executor.quent_context is not None:
            assert self._quent_worker_runtime is not None
            query_scope = self._quent_worker_runtime.query(query_id)
            if self._comm.rank == 0:
                assert self._quent_controller_runtime is not None
                controller_query_scope: contextlib.AbstractContextManager = (
                    self._quent_controller_runtime.query(
                        query_id,
                        query_config=config_options.executor.quent_context.query,
                    )
                )
            else:
                controller_query_scope = contextlib.nullcontext()
        else:
            controller_query_scope = contextlib.nullcontext()

        with controller_query_scope:
            worker_stack = contextlib.ExitStack()
            try:
                quent_query_worker_state = worker_stack.enter_context(query_scope)
            except Exception:
                from cudf_polars.quent._context import QuentQueryWorkerState

                assert self._quent_worker_runtime is not None
                quent_query_worker_state = QuentQueryWorkerState(
                    runtime=self._quent_worker_runtime, query_id=query_id
                )
            try:
                rank = persisted_result.evaluate_and_persist(
                    self._uid,
                    self._ctx,
                    self._comm,
                    self._py_executor,
                    ir,
                    config_options,
                    query_id,
                    # SPMD collects rank-locally, so each rank keeps the full
                    # partition when the output is replicated.
                    deduplicate_replicated=False,
                    quent_query_worker_state=quent_query_worker_state,
                )
            finally:
                # A stored partition must still reach its cleanup owner if sampling fails.
                with contextlib.suppress(Exception):
                    worker_stack.close()
        return [rank]

    def drop_persisted(self, query_id: uuid.UUID) -> None:
        """Drop this rank's partition from this engine's store (see :class:`PersistedBackend`)."""
        rank_local_store.drop_query(self._uid, query_id)
