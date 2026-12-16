# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Multi-GPU frontend core."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import socket
import threading
import uuid
import warnings
import weakref
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypeVar

import cuda.core
import kvikio

import polars as pl

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk
from rapidsmpf.coll import AllGather
from rapidsmpf.config import Options
from rapidsmpf.memory.packed_data import PackedData
from rapidsmpf.memory.pinned_memory_resource import (
    is_pinned_memory_resources_supported,
)
from rapidsmpf.statistics import Statistics
from rapidsmpf.streaming.core.actor import run_actor_network

from cudf_polars.containers import DataFrame
from cudf_polars.dsl.ir import IRExecutionContext
from cudf_polars.dsl.utils.io import (
    attach_cached_parquet_metadata,
    prefetch_parquet_file_metadata_for_ir,
)
from cudf_polars.engine.options import _forward_rapidsmpf_env, _read_rapidsmpf_env
from cudf_polars.quent._plan import build_quent_operator_map, emit_plan
from cudf_polars.streaming.actor_graph.collectives import (
    ReserveOpIDs,
    collective_id_scope,
)
from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id
from cudf_polars.streaming.actor_graph.core import generate_network
from cudf_polars.streaming.actor_graph.utils import chunk_to_frame, empty_table_chunk
from cudf_polars.streaming.base import StatsCollector
from cudf_polars.streaming.parallel import lower_ir_graph_with_node_map
from cudf_polars.streaming.statistics import collect_statistics
from cudf_polars.streaming.utils import _concat
from cudf_polars.utils.config import RankLocalCPUComputeMode, get_total_device_memory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, MutableMapping
    from concurrent.futures import Executor, ThreadPoolExecutor
    from pathlib import Path

    import rapidsmpf.config
    from cudf_streaming.channel_metadata import ChannelMetadata
    from rapidsmpf.communicator.communicator import Communicator
    from rapidsmpf.memory.buffer_resource import BufferResource
    from rapidsmpf.streaming.core.context import Context

    import cudf_polars.quent._runtime
    from cudf_polars.dsl.ir import IR
    from cudf_polars.dsl.translate import Translator
    from cudf_polars.quent._context import QuentConfig, QuentQueryWorkerState
    from cudf_polars.streaming.base import PartitionInfo
    from cudf_polars.streaming.parallel import ConfigOptions
    from cudf_polars.utils.config import StreamingExecutor


T = TypeVar("T")


def reset_statistics_from_options(
    statistics: Statistics, options: Options
) -> Statistics:
    """
    Reset the enabled state of a statistics object from options.

    Parameters
    ----------
    statistics
        Statistics to reset.
    options
        Options providing new enabled setting.

    Returns
    -------
    Statistics
        Reset statistics object.

    Notes
    -----
    Does not clear the statistics.
    """
    if Statistics.from_options(options).enabled:
        statistics.enable()
    else:
        statistics.disable()
    return statistics


def make_kvikio_monitor(*, enabled: bool) -> kvikio.SummaryMonitor | None:
    """
    Create a kvikio I/O monitor if ``enabled``.

    Parameters
    ----------
    enabled
        Whether to count, from the ``kvikio_statistics`` executor option.

    Returns
    -------
    kvikio.SummaryMonitor
        A monitor, already counting, if statistics are enabled.
    None
        If they are not.

    Notes
    -----
    kvikio has no enable/disable: the existence of a monitor is what turns
    counting on for the process, so "disabled" means "no monitor".

    With :class:`~cudf_polars.engine.spmd.SPMDEngine` the monitor counts every
    thread's kvikio I/O in the script's process, so user code performing kvikio
    reads is counted too. It cannot attribute I/O to a particular query.
    """
    if not enabled:
        return None
    return kvikio.SummaryMonitor()


def reset_kvikio_monitor(
    monitor: kvikio.SummaryMonitor | None, *, enabled: bool
) -> kvikio.SummaryMonitor | None:
    """
    Bring a kvikio I/O monitor into line with a new ``enabled`` setting.

    Parameters
    ----------
    monitor
        The rank's existing monitor, if it has one.
    enabled
        Whether to count, from the ``kvikio_statistics`` executor option.

    Returns
    -------
    kvikio.SummaryMonitor
        The reset or newly created monitor, if statistics are enabled.
    None
        If they are not, in which case any existing monitor has been stopped.
    """
    if not enabled:
        if monitor is not None:
            monitor.stop()
        return None
    if monitor is None:
        return kvikio.SummaryMonitor()
    monitor.reset()
    return monitor


def take_io_summary(
    monitor: kvikio.SummaryMonitor | None, *, clear: bool
) -> kvikio.Summary | None:
    """
    Read a rank's I/O totals, optionally restarting the measured span.

    Parameters
    ----------
    monitor
        The rank's monitor, or ``None`` if it is not counting.
    clear
        If ``True``, reset the monitor after reading, so the returned summary
        is the last word on the span that just ended.

    Returns
    -------
    kvikio.Summary
        The totals so far.
    None
        If ``monitor`` is ``None``.

    Notes
    -----
    ``None`` means "this rank was not counting", which is not the same as a
    zeroed summary meaning "this rank did no I/O".

    ``get()`` and ``reset()`` are two separate calls, so an operation
    completing between them is counted in the returned summary but dropped
    from the next one. Use ``kvikio.Summary.since(previous)`` if you need
    gapless differencing.
    """
    if monitor is None:
        return None
    # Read before the reset, so the returned summary still carries the span.
    summary = monitor.get()
    if clear:
        monitor.reset()
    return summary


def resolve_rapidsmpf_options(rapidsmpf_options: Options | None) -> Options:
    """
    Resolve ``rapidsmpf_options`` and apply cross-frontend defaults.

    If ``None`` is passed, constructs an ``Options`` instance from the
    ``RAPIDSMPF_*`` environment variables. Variables that rapidsmpf does not
    recognize are handled as ``CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE`` says,
    see ``StreamingOptions.unknown_rapidsmpf_env_mode``. Then applies defaults
    that should be consistent across SPMD, Ray, and Dask. Defaults are set via
    ``Options.insert_if_absent``, so explicit values or environment
    variables always take precedence.

    Defaults applied:

    - ``num_streaming_threads=4``: moderate worker count for the rapidsmpf
      streaming runtime, shared across frontends.
    - ``pinned_memory``, ``pinned_initial_pool_size=0``: pinned host memory
      enabled by default, but only on systems that support it (CUDA 12.6+
      with async memory pool support).

    Parameters
    ----------
    rapidsmpf_options
        Existing options to resolve, or ``None`` to construct from environment
        variables.

    Returns
    -------
    Options
        New options with cross-frontend defaults applied. The passed
        ``rapidsmpf_options`` is not modified.
    """
    if rapidsmpf_options is None:
        rapidsmpf_options = Options(_forward_rapidsmpf_env(_read_rapidsmpf_env()))
    else:
        rapidsmpf_options = Options(rapidsmpf_options.get_strings())

    pinned_memory_default = (
        "true" if is_pinned_memory_resources_supported() else "false"
    )
    rapidsmpf_options.insert_if_absent(
        {
            "num_streaming_threads": "4",
            "pinned_memory": pinned_memory_default,
            "pinned_initial_pool_size": "0",
        }
    )
    return rapidsmpf_options


@dataclasses.dataclass(frozen=True)
class ClusterInfo:
    """
    Diagnostic information about a single rank in the cluster.

    Attributes
    ----------
    pid
        Process ID of the current rank.
    hostname
        Hostname of the machine running this rank.
    cuda_visible_devices
        Value of ``CUDA_VISIBLE_DEVICES``, or ``None`` if unset.
    gpu_uuid
        UUID of the current CUDA device.
    device_memory
        Total device memory in bytes, or ``None`` if unknown.
    """

    pid: int
    hostname: str
    cuda_visible_devices: str | None
    gpu_uuid: str
    device_memory: int | None = None

    @classmethod
    def local(cls) -> ClusterInfo:
        """
        Build a :class:`ClusterInfo` for the current process and GPU.

        Returns
        -------
        Diagnostic information for this rank.
        """
        return cls(
            pid=os.getpid(),
            hostname=socket.gethostname(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            gpu_uuid=cuda.core.Device().uuid,
            device_memory=get_total_device_memory(),
        )


class StreamingEngine(pl.GPUEngine):
    """
    Base class for multi-GPU Polars engines.

    The engine manages the lifecycle of a streaming execution and can
    be used as a context manager. On exit, :meth:`shutdown` is called.

    Notes
    -----
    The engine must be created and shut down on the same thread. In particular,
    destruction and context manager exit must occur on the thread that created
    the instance.

    Creating an engine sets the kvikio remote I/O backend to
    ``kvikio.RemoteIOBackend.MULTI_POLL`` by default (see the
    ``kvikio_remote_io_backend`` executor option), along with the
    ``kvikio_task_size`` executor option (16 MiB under ``MULTI_POLL``, 64 MiB
    under ``EASY_THREADPOOL``). Because kvikio's configuration is a global
    singleton, this overrides mutable prior ``kvikio.defaults.set(...)`` calls
    made in the process. The ``MULTI_POLL`` reactor settings are process-lifetime
    values: after the first remote I/O, subsequent engines must use the same
    values. Engine creation also configures kvikio's thread pool (default 16
    threads under ``MULTI_POLL``, where it serves only local file I/O, and 256
    under ``EASY_THREADPOOL``), which blocks any concurrent kvikio IO in the
    process until in-flight IO completes. Use the ``kvikio_nthreads`` executor
    option or the ``KVIKIO_NTHREADS`` environment variable to control the
    thread count. Under ``MULTI_POLL``, remote I/O concurrency is instead
    controlled by the ``kvikio_reactor_count`` and ``kvikio_request_ceiling``
    executor options.

    Parameters
    ----------
    nranks
        Number of ranks (workers or GPUs) in the cluster.
    executor_options
        Executor-specific options (e.g. ``max_rows_per_partition``).
    engine_options
        Engine-specific keyword arguments (e.g. ``raise_on_fail``,
        ``parquet_options``).
    exit_stack
        A :class:`contextlib.ExitStack` whose registered contexts are closed
        when :meth:`shutdown` is called. If ``None``, an empty stack is created.
    """

    _quent_runtime: cudf_polars.quent._runtime.QuentControllerRuntime | None
    rapidsmpf_options: rapidsmpf.config.Options
    # Process-wide registry of every live :class:`StreamingEngine`. Used by
    # :class:`DefaultSingletonEngine` to enforce that no other engine is
    # alive when the singleton is constructed.
    _active_engines: ClassVar[weakref.WeakSet[StreamingEngine]] = weakref.WeakSet()
    _active_engines_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        *,
        nranks: int,
        executor_options: dict[str, Any],
        engine_options: dict[str, Any],
        exit_stack: contextlib.ExitStack | None = None,
    ):
        # Refuse to construct if a ``DefaultSingletonEngine`` is alive
        # (no-op for the singleton itself).
        from cudf_polars.engine.default_singleton_engine import (
            check_no_live_default_singleton,
        )

        check_no_live_default_singleton(self)
        self._nranks = nranks
        quent_context: QuentConfig | None = executor_options.get("quent_context")
        self._quent_output_root: Path | None = (
            quent_context.run_root if quent_context is not None else None
        )
        self._exit_stack: contextlib.ExitStack | None = (
            exit_stack or contextlib.ExitStack()
        )

        # Gather `min_device_size` from the cluster
        cluster_infos: list[ClusterInfo] = self.gather_cluster_info()
        device_memories = [info.device_memory for info in cluster_infos]
        executor_options["min_device_size"] = (
            None
            if any(dm is None for dm in device_memories)
            else min(device_memories, default=None)  # type: ignore[type-var]  # (None entries excluded by prior check)
        )

        # allow_gpu_sharing is consumed here since polars' GPUEngine doesn't
        # accept it.
        engine_options = dict(engine_options)
        allow_gpu_sharing = engine_options.pop("allow_gpu_sharing", False)
        super().__init__(
            executor="streaming",
            executor_options=executor_options,
            **engine_options,
        )
        if nranks > 1 and not allow_gpu_sharing:
            uuids = [info.gpu_uuid for info in cluster_infos]
            if len(uuids) != len(set(uuids)):
                raise RuntimeError(
                    "Multiple ranks share the same GPU (UUID collision detected). "
                    f"UUIDs: {uuids}. Set allow_gpu_sharing=True to allow this."
                )
        with StreamingEngine._active_engines_lock:
            StreamingEngine._active_engines.add(self)

    @classmethod
    def _active_engine_count(cls) -> int:
        """
        Return the number of currently-live :class:`StreamingEngine` instances.

        "Live" means constructed and not yet shut down (or garbage collected).
        The count is process-wide and shared across all subclasses.

        Returns
        -------
        Number of live engines, including ``self`` if called on a live
        instance.
        """
        with StreamingEngine._active_engines_lock:
            return len(StreamingEngine._active_engines)

    @property
    def nranks(self) -> int:
        """
        Number of ranks (for example GPUs or workers) in the cluster.

        Local execution without a cluster returns 1.

        Returns
        -------
        Number of ranks.
        """
        return self._nranks

    def gather_cluster_info(self) -> list[ClusterInfo]:
        """
        Collect diagnostic information from every rank.

        Returns
        -------
        List of :class:`ClusterInfo`, one per rank.
        """
        raise NotImplementedError

    def gather_statistics(self, *, clear: bool = False) -> list[Statistics]:
        """
        Collect statistics from every rank.

        Parameters
        ----------
        clear
            If ``True``, clear each rank's statistics after gathering.

        Returns
        -------
        List of :class:`~rapidsmpf.statistics.Statistics`, one per rank,
        ordered by rank index.
        """
        raise NotImplementedError

    def gather_io_summary(self, *, clear: bool = False) -> dict[int, kvikio.Summary]:
        """
        Collect kvikio I/O statistics from every rank.

        Parameters
        ----------
        clear
            If ``True``, restart each rank's measured span after reading, so
            the next call describes only what followed this one.

        Returns
        -------
        A :class:`kvikio.Summary` per rank, keyed by rank index and in rank
        order. A rank that is not counting is absent, so the result is empty
        unless the ``kvikio_statistics`` option is enabled.

        Examples
        --------
        >>> for rank, summary in engine.gather_io_summary().items():  # doctest: +SKIP
        ...     print(f"--- rank {rank} ---")
        ...     print(summary)
        """
        raise NotImplementedError

    def global_statistics(self, *, clear: bool = False) -> Statistics:
        """
        Collect statistics from every rank and merge them into a single global statistics.

        Parameters
        ----------
        clear
            If ``True``, clear each rank's statistics after gathering.

        Returns
        -------
        A merged :class:`~rapidsmpf.statistics.Statistics`: per-stat counts
        and values are summed, maxima are reduced with ``max``. Formatters
        are taken from rank 0.
        """
        return Statistics.merge(self.gather_statistics(clear=clear))

    def _reset(
        self,
        *,
        rapidsmpf_options: Options | None = None,
        executor_options: dict[str, Any] | None = None,
        engine_options: dict[str, Any] | None = None,
    ) -> None:
        """
        Reset the engine with new options, keeping cluster resources alive.

        The following inputs are fixed at construction time and cannot change:
          - ``num_ranks``
          - ``num_py_executors`` (in ``executor_options``)
          - ``hardware_binding`` (in ``engine_options``)
          - ``memory_resource_config`` (in ``engine_options``)

        Subclasses must override this method. The override should:
          1. Raise :class:`RuntimeError` if the engine is already shut down.
          2. Call ``super()._reset(...)`` to apply the universal option validation below.
          3. Perform the backend-specific rebuild.

        Parameters
        ----------
        rapidsmpf_options
            New :class:`Options` for each rank's :class:`Context`.
            ``None`` is treated as an empty dict.
        executor_options
            New executor options for the polars ``GPUEngine`` layer.
            ``None`` is treated as an empty dict.
        engine_options
            New engine options for the polars ``GPUEngine`` layer.
            ``None`` is treated as an empty dict.

        Raises
        ------
        ValueError
            If ``executor_options`` or ``engine_options`` contains a
            construction-time-only key (see list above), or if a
            reserved key is set (via :func:`check_reserved_keys`).
        """
        executor_options = executor_options or {}
        engine_options = engine_options or {}
        check_reserved_keys(executor_options, engine_options)

        existing_executor_options = self.config.get("executor_options", {})
        if not isinstance(existing_executor_options, dict):
            existing_executor_options = {}

        _disallowed_exec = {"num_py_executors"} & executor_options.keys()
        if _disallowed_exec:
            raise ValueError(
                f"executor_options keys {sorted(_disallowed_exec)} cannot be "
                "changed via _reset(). Construct a fresh engine instead."
            )
        _disallowed_engine = {
            "hardware_binding",
            "memory_resource_config",
        } & engine_options.keys()
        if _disallowed_engine:
            raise ValueError(
                f"engine_options keys {sorted(_disallowed_engine)} cannot be "
                "changed via _reset(). Construct a fresh engine instead."
            )

    def shutdown(self) -> None:
        """
        Shut down engine and release all owned resources.

        Idempotent: safe to call more than once. Must be called on the same
        thread that created the engine.
        """
        if self._exit_stack is None:
            return  # already shut down
        try:
            self._exit_stack.close()
        finally:
            self._exit_stack = None
            self.device = None
            self.memory_resource = None
            self.config = {}
            with StreamingEngine._active_engines_lock:
                StreamingEngine._active_engines.discard(self)

    def __enter__(self) -> Self:
        """Enter the context manager, returning ``self``."""
        return self

    def __exit__(self, *_: object) -> None:
        """Exit the context manager, calling :meth:`shutdown`."""
        self.shutdown()

    def _set_quent(self, quent_context: QuentConfig | None) -> QuentConfig | None:
        """
        Replace this engine's Quent runtimes.

        Closes any running Quent runtimes (on all ranks), then starts new ones for
        ``quent_context`` unless it is ``None``.

        Parameters
        ----------
        quent_context
            Quent configuration to start, or ``None`` to only close.

        Returns
        -------
        The effective Quent configuration, which may differ from
        ``quent_context``, or ``None`` if Quent is disabled.
        """
        raise NotImplementedError(  # pragma: no cover
            f"{type(self).__name__} does not implement _set_quent"
        )

    def _run(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> list[T]:
        """
        Execute a function on all ranks.

        Parameters
        ----------
        func
            Function to execute.
        args
            Arguments to pass to the function.
        kwargs
            Keyword arguments to pass to the function.

        Returns
        -------
        List of results from calling ``func``, one per rank.
        """
        raise NotImplementedError


def _find_memory_error(exc: BaseException) -> MemoryError | None:
    """Recursively search for MemoryErrors."""
    if isinstance(exc, MemoryError):
        return exc
    elif isinstance(exc, BaseExceptionGroup):
        for sub in exc.exceptions:
            if (mem_error := _find_memory_error(sub)) is not None:
                return mem_error
    return None


@contextlib.contextmanager
def _collective_error_scope(
    ctx: Context, comm: Communicator, messages: set[str]
) -> Iterator[None]:
    """Cross-rank error and diagnostic agreement. All ranks must participate."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    outcomes = [(error is not None, sorted(messages))]
    if comm.nranks > 1:
        with reserve_op_id() as op_id:
            outcomes = [
                json.loads(data)
                for data in all_gather_host_data(
                    comm, ctx.br(), op_id, json.dumps(outcomes[0]).encode()
                )
            ]
    if error is not None:
        raise error
    if any(failed for failed, _ in outcomes):
        raise RuntimeError("Streaming execution failed on another rank")
    messages.update(message for _, pending in outcomes for message in pending)


def execute_ir_on_rank(
    ctx: Context,
    comm: Communicator,
    ir: IR,
    ir_context: IRExecutionContext,
    partition_info: MutableMapping[IR, PartitionInfo],
    config_options: ConfigOptions[StreamingExecutor],
    stats: StatsCollector,
    collective_id_map: dict[IR, list[int]],
    *,
    quent_operator_map: dict[IR, uuid.UUID] | None = None,
    quent_query_worker_state: QuentQueryWorkerState | None = None,
) -> tuple[DataFrame, list[ChannelMetadata]]:
    """
    Execute a Polars IR query on a single rank's GPU.

    Shared implementation used by the frontends. Each frontend acquires its local
    ``ctx``, ``comm``, and ``py_executor`` from its own per-rank state and delegates
    to this function for the actual execution.

    Parameters
    ----------
    ctx
        The active RapidsMPF streaming context for this rank.
    comm
        The active RapidsMPF communicator for this rank.
    ir
        Root IR node describing the query.
    ir_context
        Execution context reused across scan-task execution.
    partition_info
        Per-node partition metadata.
    config_options
        Executor configuration forwarded from the client.
    stats
        Statistics collector.
    collective_id_map
        Mapping from IR nodes to their pre-allocated collective operation IDs.
    quent_operator_map
        Mapping from IR nodes to their Quent operators, or ``None`` when tracing
        is disabled.
    quent_query_worker_state
        The Quent query-worker state for this rank, or ``None`` when tracing is
        disabled.

    Returns
    -------
    result
        This rank's output fragment as a GPU-resident :class:`~cudf_polars.containers.DataFrame`.
    metadata
        Collected channel metadata.
    """
    metadata_collector: list[ChannelMetadata] = []
    fallback_messages: set[str] = set()

    nodes, output = generate_network(
        ctx,
        comm,
        ir,
        partition_info,
        config_options,
        stats,
        ir_context=ir_context,
        collective_id_map=collective_id_map,
        metadata_collector=metadata_collector,
        fallback_messages=fallback_messages,
        quent_operator_map=quent_operator_map,
        quent_query_worker_state=quent_query_worker_state,
    )

    try:
        with _collective_error_scope(ctx, comm, fallback_messages):
            run_actor_network(ctx, actors=nodes)
        if fallback_messages:
            with _collective_error_scope(ctx, comm, set()):
                if comm.rank == 0:
                    for message in sorted(fallback_messages):
                        warnings.warn(message, stacklevel=2)
    except BaseException as e:
        output.release()
        if (mem_error := _find_memory_error(e)) is not None:
            target_partition_size = config_options.executor.target_partition_size
            cpu_hint = (
                ' Setting `rank_local_cpu_compute="on_oom"` may help if the error '
                "comes from an operation that supports evaluation on the CPU."
                if config_options.executor.rank_local_cpu_compute
                == RankLocalCPUComputeMode.NEVER
                else ""
            )
            hint = (
                f"Try lowering `target_partition_size` (current {target_partition_size}) "
                f"and/or RAPIDSMPF_SPILL_DEVICE_LIMIT (default '80%') to reduce peak memory."
                f"{cpu_hint}"
                f"\nSee https://docs.nvidia.com/cudf/latest/cudf_polars/memory_errors/ "
                f"for troubleshooting guidance."
                f"\nOriginal error:\n{mem_error}"
            )
            raise MemoryError(hint) from e
        else:
            raise

    messages = output.release()
    chunks = [
        TableChunk.from_message(msg, br=ctx.br()).make_available_and_spill(
            ctx.br(), allow_overbooking=True
        )
        for msg in messages
    ]
    if chunks:
        dfs = [chunk_to_frame(chunk, ir) for chunk in chunks]
        df = _concat(*dfs, context=ir_context)
    else:
        stream = ir_context.get_cuda_stream()
        chunk = empty_table_chunk(ir, ctx, stream)
        df = chunk_to_frame(chunk, ir)
    return df, metadata_collector


_RESERVED_EXECUTOR_KEYS: frozenset[str] = frozenset(
    {"cluster", "spmd_context", "ray_context", "dask_context"}
)
_RESERVED_ENGINE_KEYS: frozenset[str] = frozenset({"memory_resource", "executor"})


def check_reserved_keys(
    executor_options: dict[str, Any],
    engine_options: dict[str, Any],
) -> None:
    """
    Raise :exc:`TypeError` if any reserved keys are present in the option dicts.

    Parameters
    ----------
    executor_options
        Executor-specific options to validate.
    engine_options
        Engine-specific options to validate.

    Raises
    ------
    TypeError
        If ``executor_options`` contains any reserved key.
    TypeError
        If ``engine_options`` contains any reserved key.
    """
    if bad := _RESERVED_EXECUTOR_KEYS & executor_options.keys():
        raise TypeError(f"executor_options may not contain reserved keys: {bad}")
    if bad := _RESERVED_ENGINE_KEYS & engine_options.keys():
        raise TypeError(f"engine_options may not contain reserved keys: {bad}")


def all_gather_host_data(
    comm: Communicator,
    br: BufferResource,
    op_id: int,
    data: bytes | bytearray,
) -> list[bytes]:
    """
    Gather host data from every rank using an AllGather collective.

    Each rank contributes a buffer of host bytes; every rank receives back
    an ordered list containing the contributions from all ranks (index `i`
    holds the bytes sent by rank `i`).

    This function is blocking: all ranks must call it, and each rank
    waits until the collective completes. The input buffer is copied
    and cannot be stream-ordered.

    Parameters
    ----------
    comm
        The communicator shared by all participating ranks.
    br
        Buffer resource for memory allocation.
    op_id
        Unique operation identifier for this collective.
    data
        Host-side buffer to broadcast from this rank.  Accepts any object
        that implements the buffer protocol (``bytes``, ``bytearray``,
        ``memoryview``, etc.).

    Returns
    -------
    List of bytes, one element per rank, ordered by rank index.
    """
    allgather = AllGather(comm=comm, op_id=op_id, br=br)
    # TODO: Make AllGather (bulk) a context manager so this becomes
    # with AllGather(...) as ag:
    #     ag.insert(0, PackedData.from_host_bytes(data, br))
    # results = ag.wait_and_extract(ordered=True)
    try:
        allgather.insert(0, PackedData.from_host_bytes(data, br))
    finally:
        allgather.insert_finished()
    results = allgather.wait_and_extract(ordered=True)
    return [r.to_host_bytes() for r in results]


def allgather_stats(
    comm: Communicator,
    br: BufferResource,
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    executor: Executor,
) -> StatsCollector:
    """
    Collect scan statistics on rank 0 and distribute to all ranks.

    When ``comm.nranks == 1`` the allgather is skipped and statistics are
    collected locally.

    Parameters
    ----------
    comm
        Communicator shared by all participating ranks.
    br
        Buffer resource for the allgather allocation.
    ir
        Root of the pre-lowered IR graph (same object on every rank).
    config_options
        Executor configuration.
    executor: concurrent.futures.Executor
        Executor to use for IO operations. This function does not start
        or shutdown the executor.

    Returns
    -------
    A :class:`StatsCollector` valid for the local rank's IR node objects.
    """
    if comm.nranks == 1:
        return collect_statistics(ir, config_options, executor)

    if comm.rank == 0:
        stats = collect_statistics(ir, config_options, executor)
        data = json.dumps(stats.serialize(ir)).encode()
    else:
        data = b""

    with reserve_op_id() as op_id:
        all_data = all_gather_host_data(comm, br, op_id, data)

    if comm.rank == 0:
        return stats
    return StatsCollector.deserialize(json.loads(all_data[0]), ir)


def evaluate_on_rank(
    ctx: Context,
    comm: Communicator,
    py_executor: ThreadPoolExecutor,
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    quent_worker_runtime: cudf_polars.quent._runtime.QuentWorkerRuntime | None = None,
    query_id: uuid.UUID,
) -> tuple[DataFrame, list[ChannelMetadata]]:
    """
    Evaluate a polars IR plan on a single rank.

    This is the main worker-side entry point for multi-rank execution.
    It performs the following steps collectively across all ranks:

    1. Collect statistics (on rank 0 and allgather)
    2. Lower the IR graph
    3. Reserve collective operation IDs
    4. Execute the lowered pipeline

    Parameters
    ----------
    ctx
        The active RapidsMPF streaming context for this rank.
    comm
        The active RapidsMPF communicator for this rank.
    py_executor
        Thread-pool executor used to drive the actor network.
    ir
        Root of the **pre-lowered** IR graph.
    config_options
        Executor configuration forwarded from the client.
    quent_worker_runtime
        Worker-local Quent runtime, required when tracing is enabled in
        ``config_options``.
    query_id
        A unique identifier for the query.

    Returns
    -------
    result
        This rank's output fragment as a GPU-resident :class:`~cudf_polars.containers.DataFrame`.
    metadata
        Collected channel metadata.
    """
    with _evaluate_on_rank_context(
        ctx,
        comm,
        py_executor,
        ir,
        config_options,
        quent_worker_runtime=quent_worker_runtime,
        query_id=query_id,
    ) as result:
        return result


@contextlib.contextmanager
def _evaluate_on_rank_context(
    ctx: Context,
    comm: Communicator,
    py_executor: ThreadPoolExecutor,
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    quent_worker_runtime: cudf_polars.quent._runtime.QuentWorkerRuntime | None,
    query_id: uuid.UUID,
) -> Iterator[tuple[DataFrame, list[ChannelMetadata]]]:
    """Evaluate on this rank and keep the Quent scope open for result handling."""
    quent_query: contextlib.AbstractContextManager[QuentQueryWorkerState | None] = (
        contextlib.nullcontext()
    )
    if config_options.executor.quent_context is not None:
        assert quent_worker_runtime is not None
        quent_query = quent_worker_runtime.query(query_id, ctx.br())
    with quent_query as quent_query_worker_state:
        # Each query uses its own ID pool so concurrent queries agree across ranks.
        with collective_id_scope():
            result = _evaluate_on_rank(
                ctx,
                comm,
                py_executor,
                ir,
                config_options,
                quent_query_worker_state=quent_query_worker_state,
                query_id=query_id,
            )
        yield result


def _evaluate_on_rank(
    ctx: Context,
    comm: Communicator,
    py_executor: ThreadPoolExecutor,
    ir: IR,
    config_options: ConfigOptions[StreamingExecutor],
    *,
    quent_query_worker_state: QuentQueryWorkerState | None,
    query_id: uuid.UUID,
) -> tuple[DataFrame, list[ChannelMetadata]]:
    stats = allgather_stats(comm, ctx.br(), ir, config_options, py_executor)
    # ``get_stable_plan_id`` is a deterministic function of the IR
    # structure, so every rank derives the same logical plan ID for a
    # given query (only rank 0 emits the declaration, but physical plans
    # on every rank reference it as their parent). It is *not* unique
    # across collects, though: re-running an identical query would reuse
    # the same plan ID under a different parent query. Namespacing by the
    # per-collect ``query_id`` (which is identical across ranks but unique
    # per collect) keeps the cross-rank agreement while making the plan ID
    # unique per collect.
    logical_plan_id = uuid.uuid5(query_id, str(ir.get_stable_plan_id()))

    physical_op_by_id: dict[str, uuid.UUID] | None = None
    quent_operator_map: dict[IR, uuid.UUID] | None = None

    lowering, node_map = lower_ir_graph_with_node_map(
        ir, config_options, stats, rank=comm.rank, nranks=comm.nranks
    )
    optimized = lowering.optimized
    ir = lowering.lowered
    partition_info = lowering.partition_info
    # TODO: figure out if we emit anything about optimized.
    if config_options.executor.quent_context is not None:
        assert quent_query_worker_state is not None
        logical_op_by_id = emit_plan(
            quent_query_worker_state.runtime.session,
            optimized,
            query_id=quent_query_worker_state.query_id,
            plan_id=logical_plan_id,
            worker_id=quent_query_worker_state.runtime.worker_resources.worker_id,
            instance_name="logical",
            parent_plan_id=None,
            parent_operators_by_node_id=None,
            plan_metadata=lowering.plan_metadata,
            emit=comm.rank == 0,
        )

    if config_options.executor.quent_context is not None:
        assert quent_query_worker_state is not None
        physical_plan_id = uuid.uuid4()
        physical_op_by_id = quent_query_worker_state.runtime.emit_physical_plan(
            quent_query_worker_state,
            ir,
            plan_id=physical_plan_id,
            parent_plan_id=logical_plan_id,
            node_map=node_map,
            logical_op_by_id=logical_op_by_id,
        )
        quent_operator_map = build_quent_operator_map(ir, physical_op_by_id)
    ir_context = IRExecutionContext(
        py_executor,
        get_cuda_stream=ctx.br().stream_pool.get_stream,
        query_id=query_id,
        rank_local_cpu_compute=config_options.executor.rank_local_cpu_compute,
        statistics=ctx.statistics(),
    )

    prefetch_file_metadata = config_options.parquet_options.prefetch_file_metadata
    if prefetch_file_metadata is not False:
        cached_parquet_info_map = prefetch_parquet_file_metadata_for_ir(
            ir,
            ir_context.py_executor,
            stats=stats,
            parse_hybrid_metadata=config_options.parquet_options.use_hybrid_scan,
        )
        attach_cached_parquet_metadata(ir, cached_parquet_info_map)

    with ReserveOpIDs(ir) as collective_id_map:
        return execute_ir_on_rank(
            ctx,
            comm,
            ir,
            ir_context,
            partition_info,
            config_options,
            stats,
            collective_id_map,
            quent_operator_map=quent_operator_map,
            quent_query_worker_state=quent_query_worker_state,
        )


def is_duplicated_output(metadata: list[ChannelMetadata] | None) -> bool:
    """
    Return whether a query's output is duplicated across ranks.

    A duplicated output is an identical, complete copy held on every rank (for
    example the result of a global sort/limit), signalled by the ``duplicated``
    channel flag on the final output.

    Parameters
    ----------
    metadata
        Channel metadata for the query.

    Returns
    -------
    ``True`` if the output is an identical copy held on every rank.
    """
    return bool(metadata and metadata[-1].duplicated)


def drop_if_replicated(
    df: DataFrame, rank: int, metadata: list[ChannelMetadata] | None
) -> DataFrame:
    """
    Drop a duplicated output on non-root ranks.

    Parameters
    ----------
    df
        This rank's output partition.
    rank
        This rank's index within the cluster.
    metadata
        Channel metadata for the query.

    Returns
    -------
    ``df`` or a freshly-allocated empty same-schema frame.
    """
    if rank != 0 and is_duplicated_output(metadata):
        return DataFrame.from_table(
            plc.copying.empty_like(df.table, stream=df.stream),
            df.column_names,
            df.dtypes,
            df.stream,
        )
    return df


def raise_for_translation_errors(translator: Translator) -> None:
    """
    Raise if the translator recorded unsupported operations.

    Parameters
    ----------
    translator
        The translator whose :attr:`~cudf_polars.dsl.translate.Translator.errors`
        are checked.

    Raises
    ------
    NotImplementedError
        If the query contains operations unsupported on the GPU.
    """
    error = translator.unsupported_operations_error()
    if error is not None:
        raise error
