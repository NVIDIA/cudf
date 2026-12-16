# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: RUF009  -- _opt() returns dataclasses.field(), not a mutable default
"""Unified streaming options for the RapidsMPF frontend."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import textwrap
import warnings
from typing import TYPE_CHECKING, Any, Literal, get_args

import kvikio

from rapidsmpf.config import Options, get_environment_variables
from rapidsmpf.config_defaults import DEFAULTS as _RAPIDSMPF_DEFAULTS
from rapidsmpf.utils.string import parse_boolean

from cudf_polars.engine.hardware_binding import (
    HardwareBindingPolicy,
)
from cudf_polars.utils.config import (
    UNSPECIFIED,
    MaxConcurrentIOTasks,
    MemoryResourceConfig,
    Unspecified,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from cudf_polars.quent import QuentConfig
    from cudf_polars.utils.config import (
        DynamicPlanningOptions,
        JoinFilterPushdownOptions,
        ParquetOptions,
    )

__all__: list[str] = [
    "UNSPECIFIED",
    "StreamingOptions",
    "Unspecified",
]


def _parse_remote_io_backend(value: str) -> kvikio.RemoteIOBackend:
    return kvikio.RemoteIOBackend[value.upper()]


def _opt(
    category: str,
    env_var: str | None = None,
    coerce: Callable[[str], Any] = str,
    default: Any = UNSPECIFIED,
) -> Any:
    """
    Factory for ``StreamingOptions`` fields with category and env-var metadata.

    Parameters
    ----------
    category
        Which ``to_*`` method claims this field: ``"rapidsmpf"``,
        ``"executor"``, or ``"engine"``.
    env_var
        Environment variable to read at field-default time.  When a
        :class:`StreamingOptions` is instantiated without an explicit value for
        this field, the factory reads the environment variable (if set) on the constructing
        process.  ``None`` means no environment variable; the field defaults to
        *default*. As in rapidsmpf, the part of a ``RAPIDSMPF_*`` name after
        the prefix is case-insensitive.
    coerce
        Callable used to convert the raw env-var string to the field's type.
        Defaults to ``str`` (no conversion).
    default
        Value used when neither an explicit value nor the environment variable
        is set. Defaults to :data:`UNSPECIFIED`, which defers to rapidsmpf's
        built-in default.
    """

    def _default() -> Any:
        if env_var:
            if env_var.startswith("RAPIDSMPF_"):
                key = env_var.removeprefix("RAPIDSMPF_").lower()
                raw = _read_rapidsmpf_env().get(key)
            else:
                raw = os.environ.get(env_var)
            if raw is not None:
                return coerce(raw)
        return default

    return dataclasses.field(
        default_factory=_default,
        metadata={"category": category, "env_var": env_var, "coerce": coerce},
    )


def _category_opts(
    obj: Any, category: str, fallback: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return fields of *obj* in *category*, falling back to *fallback* for UNSPECIFIED fields."""
    result = {}
    for f in dataclasses.fields(obj):
        if f.metadata.get("category") != category:
            continue
        v = getattr(obj, f.name)
        if isinstance(v, Unspecified):
            if fallback and f.name in fallback:
                result[f.name] = fallback[f.name]
        else:
            result[f.name] = v
    return result


_UNKNOWN_RAPIDSMPF_ENV_MODE_VAR = "CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE"
_UnknownRapidsmpfEnvMode = Literal["warn", "forward", "raise", "drop"]
_UNKNOWN_RAPIDSMPF_ENV_MODES = get_args(_UnknownRapidsmpfEnvMode)


def _read_rapidsmpf_env() -> dict[str, str]:
    """
    Read the ``RAPIDSMPF_*`` environment variables.

    Like in rapidsmpf, the option names are case-insensitive: the part of a
    variable name after the prefix is trimmed and lower cased.

    Returns
    -------
    Mapping of option name to value.

    Raises
    ------
    ValueError
        If two variables map to the same option name.
    """
    ret: dict[str, str] = {}
    names: dict[str, str] = {}
    for suffix, value in get_environment_variables().items():
        key = suffix.strip().lower()
        name = f"RAPIDSMPF_{suffix}"
        if key in ret:
            raise ValueError(
                f"{names[key]} and {name} both set the rapidsmpf option {key!r}"
            )
        ret[key] = value
        names[key] = name
    return ret


def _read_extra_rapidsmpf_options() -> dict[str, str] | Unspecified:
    """Read the ``RAPIDSMPF_*`` variables that no other field reads."""
    field_keys = {
        f.metadata["env_var"].removeprefix("RAPIDSMPF_").lower()
        for f in dataclasses.fields(StreamingOptions)
        if (f.metadata.get("env_var") or "").startswith("RAPIDSMPF_")
    }
    extra = {k: v for k, v in _read_rapidsmpf_env().items() if k not in field_keys}
    return extra or UNSPECIFIED


def _forward_rapidsmpf_env(
    env: Mapping[str, str],
    *,
    mode: str | None = None,
) -> dict[str, str]:
    """
    Return the rapidsmpf options to forward to rapidsmpf.

    Parameters
    ----------
    env
        Mapping of rapidsmpf option name to value, such as the result of
        :func:`_read_rapidsmpf_env`.
    mode
        The policy for variables whose option name is not in
        ``rapidsmpf.config_defaults.DEFAULTS``. ``None`` reads
        ``CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE``, defaulting to ``"raise"``.

    Returns
    -------
    Mapping of lower case option name to value.
    """
    if mode is None:
        mode = os.environ.get(_UNKNOWN_RAPIDSMPF_ENV_MODE_VAR, "raise")
    if mode not in _UNKNOWN_RAPIDSMPF_ENV_MODES:
        raise ValueError(
            f"unknown_rapidsmpf_env_mode must be one of "
            f"{_UNKNOWN_RAPIDSMPF_ENV_MODES}, got {mode!r}"
        )
    ret: dict[str, str] = {}
    for key, value in env.items():
        if key not in _RAPIDSMPF_DEFAULTS:
            msg = (
                f"RAPIDSMPF_{key.upper()} is not a rapidsmpf option known to the "
                "installed rapidsmpf. Check the spelling or the rapidsmpf version. "
                "Set unknown_rapidsmpf_env_mode (env: "
                f"{_UNKNOWN_RAPIDSMPF_ENV_MODE_VAR}) to change how it is handled."
            )
            if mode == "raise":
                raise ValueError(msg)
            if mode == "drop":
                continue
            if mode == "warn":
                warnings.warn(msg, UserWarning, stacklevel=3)
        ret[key] = value
    return ret


def _parse_memory_resource_config(value: str) -> MemoryResourceConfig:
    """Argparse ``type`` callback: parse a JSON string into a :class:`MemoryResourceConfig`."""
    return MemoryResourceConfig(**json.loads(value))


def _parse_hardware_binding(value: str) -> HardwareBindingPolicy:
    """
    Parse a JSON string into a :class:`HardwareBindingPolicy`.

    Examples: ``'{"enabled": false}'``, ``'{"raise_on_fail": true}'``.
    """
    return HardwareBindingPolicy(**json.loads(value))


@dataclasses.dataclass(kw_only=True)
class StreamingOptions:
    """
    High-level configuration for the cudf-polars streaming executor and RapidsMPF.

    Options are grouped into three categories:
      - **RapidsMPF**: runtime and memory behavior (e.g. spilling, threading).
      - **Executor**: query execution and partitioning behavior.
      - **Engine**: Polars integration, IO configuration, hardware binding.

    All fields are keyword-only. They default to :data:`UNSPECIFIED` and follow
    this precedence:

    1. Explicit value.
    2. Environment variable.
    3. Built-in default.

    Parameters
    ----------
    num_streaming_threads
        Threads used to execute coroutines.
        Env: ``RAPIDSMPF_NUM_STREAMING_THREADS``.
        Default: ``4``.
        Category: rapidsmpf.
    num_streams
        CUDA streams for concurrent GPU execution.
        Env: ``RAPIDSMPF_NUM_STREAMS``.
        Default: ``16``.
        Category: rapidsmpf.
    log
        Log level (``"NONE"``, ``"PRINT"``, ``"WARN"``, ``"INFO"``,
        ``"DEBUG"``, ``"TRACE"``).
        Env: ``RAPIDSMPF_LOG``.
        Default: ``"WARN"``.
        Category: rapidsmpf.
    statistics
        Enable performance metrics.
        Env: ``RAPIDSMPF_STATISTICS``.
        Default: ``False``.
        Category: rapidsmpf.
    memory_reserve_timeout
        Timeout for memory reservations (e.g. ``"100ms"``).
        Env: ``RAPIDSMPF_MEMORY_RESERVE_TIMEOUT``.
        Default: ``"100ms"``.
        Category: rapidsmpf.
    memory_reserve_spill_on_timeout
        When a memory reservation reaches ``memory_reserve_timeout``, ask the
        spill thread for room for it before forcing progress.
        Env: ``RAPIDSMPF_MEMORY_RESERVE_SPILL_ON_TIMEOUT``.
        Default: ``False``.
        Category: rapidsmpf.
    allow_overbooking_by_default
        Allow overallocation in reservation APIs.
        Env: ``RAPIDSMPF_ALLOW_OVERBOOKING_BY_DEFAULT``.
        Default: ``True``.
        Category: rapidsmpf.
    max_reservation_events
        Maximum reservation-event records retained between drains while
        recording. Additional events are dropped and counted.
        Env: ``RAPIDSMPF_MAX_RESERVATION_EVENTS``.
        Default: ``1000000``.
        Category: rapidsmpf.
    pinned_memory
        Enable pinned host memory.
        Env: ``RAPIDSMPF_PINNED_MEMORY``.
        Default: ``True`` if the system supports pinned memory resources,
        otherwise ``False``.
        Category: rapidsmpf.
    pinned_initial_pool_size
        Initial pinned memory pool size (bytes).
        Env: ``RAPIDSMPF_PINNED_INITIAL_POOL_SIZE``.
        Default: ``0``.
        Category: rapidsmpf.
    pinned_max_pool_size
        Maximum pinned host memory pool size (e.g. ``"4GiB"``, ``"50%"``).
        Env: ``RAPIDSMPF_PINNED_MAX_POOL_SIZE``.
        Default: 80% of per-GPU host memory.
        Category: rapidsmpf.
    spill_device_limit
        Device memory soft limit before spilling (e.g. ``"80%"`` or bytes).
        Env: ``RAPIDSMPF_SPILL_DEVICE_LIMIT``.
        Default: ``"80%"``.
        Category: rapidsmpf.
    spill_host_limit
        Limit on the pageable host memory the RapidsMPF buffer resource may
        reserve, per GPU, as a byte count (e.g. ``"96GiB"``) or a percentage
        of per-GPU host memory (e.g. ``"10%"``). Independent of
        ``pinned_max_pool_size``.
        Env: ``RAPIDSMPF_SPILL_HOST_LIMIT``.
        Default: unlimited.
        Category: rapidsmpf.
    periodic_spill_check
        Interval between spill checks (e.g. ``"1ms"``).
        Env: ``RAPIDSMPF_PERIODIC_SPILL_CHECK``.
        Default: ``"1ms"``.
        Category: rapidsmpf.
    disk_spill_dir
        Directory for disk-backed buffers. When set, the RapidsMPF buffer
        resource gets a disk memory tier whose files live in a subdirectory it
        owns under this path.
        The external sort (``sort_strategy="external"``) also uses this directory
        to write intermediate files.
        Env: ``RAPIDSMPF_DISK_SPILL_DIR``.
        Default: disabled.
        Category: rapidsmpf.
    experimental_unbounded_file_read_cache
        Cache file-read results in the Context's message storage.
        Accepts a memory type (``"host"``, ``"pinned"``, ``"device"``) or
        ``"disabled"``. The first read of a file slice is cached in the given
        memory type and later reads of the exact same slice reuse the copy.
        The cache is unbounded and lives as long as the Engine. Primarily for
        benchmarking. Each file slice must always be read with identical
        parameters, such as filters and schemas. This is not validated, and
        differing parameters may return incorrect data.
        Experimental: may be changed or removed without a deprecation period.
        Env: ``CUDF_POLARS__EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE``.
        Default: ``"disabled"``.
        Category: rapidsmpf.
    ucxx_progress_mode
        UCXX progress mode (``"polling"``, ``"thread-blocking"``, or
        ``"thread-polling"``).
        Env: ``RAPIDSMPF_UCXX_PROGRESS_MODE``.
        Default: ``"thread-blocking"``.
        Category: rapidsmpf.
    extra_rapidsmpf_options
        Mapping of rapidsmpf option name to value, for options that have no
        other field. Option names are case-insensitive. The other fields take
        precedence over it.
        Env: ``RAPIDSMPF_*`` variables that no other field reads.
        Default: no extra options.
        Category: rapidsmpf.
    unknown_rapidsmpf_env_mode
        Policy for ``extra_rapidsmpf_options`` that rapidsmpf does not
        recognize:

        - ``"raise"``: raise :exc:`ValueError`.
        - ``"warn"``: forward them with a warning.
        - ``"forward"``: forward them without a warning.
        - ``"drop"``: leave them out.

        This option itself is not forwarded.
        Env: ``CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE``.
        Default: ``"raise"``.
        Category: rapidsmpf.
    num_py_executors
        Workers for the internal Python ``ThreadPoolExecutor``.
        Env: ``CUDF_POLARS__EXECUTOR__NUM_PY_EXECUTORS``.
        Default: ``8``.
        Category: executor.
    kvikio_nthreads
        Number of threads in kvikio's thread pool. The pool serves local file
        I/O under both backends, and remote I/O under ``EASY_THREADPOOL``.
        With ``EASY_THREADPOOL`` and local files, consider setting this too:
        the default of 256 is sized for cloud object stores, where each thread
        waits on one network request. Local reads need far fewer threads;
        the ``MULTI_POLL`` default of 16 is a good starting point.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS``, then ``KVIKIO_NTHREADS``.
        Default: ``16`` for the ``MULTI_POLL`` backend, ``256`` for
        ``EASY_THREADPOOL``.
        Category: executor.
    kvikio_statistics
        Collect KvikIO I/O statistics, reachable through
        :meth:`~cudf_polars.engine.core.StreamingEngine.gather_io_summary`.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_STATISTICS``.
        Default: ``False``.
        Category: executor.
    kvikio_remote_io_backend
        The kvikio remote I/O backend.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_REMOTE_IO_BACKEND``.
        Default: ``kvikio.RemoteIOBackend.MULTI_POLL``.
        Category: executor.
    kvikio_task_size
        Size, in bytes, of the chunks kvikio splits reads into for parallel
        dispatch. Applies to local and remote I/O under both backends.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_TASK_SIZE``.
        Default: ``16777216`` (16 MiB) for the ``MULTI_POLL`` backend,
        ``67108864`` (64 MiB) for ``EASY_THREADPOOL``.
        Category: executor.
    kvikio_bounce_buffer_bytes
        Size, in bytes, of the kvikio bounce buffer used to stage host memory
        for device-memory transfers. Applies to local and remote I/O under
        both backends (not specific to ``MULTI_POLL``).
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_BOUNCE_BUFFER_BYTES``.
        Default: ``16777216`` (16 MiB).
        Category: executor.
    kvikio_reactor_count
        Number of reactor threads used by the ``MULTI_POLL`` remote I/O backend.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_REACTOR_COUNT``.
        Default: ``24``.
        Category: executor.
    kvikio_request_ceiling
        Maximum number of concurrent in-flight requests across all reactor
        threads under the ``MULTI_POLL`` remote I/O backend. 0 means unlimited.
        Env: ``CUDF_POLARS__EXECUTOR__KVIKIO_REQUEST_CEILING``.
        Default: ``256``.
        Category: executor.
    max_concurrent_io_tasks
        Maximum concurrent IO tasks for each scan node.
        Env: ``CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS``.
        Default: automatic, resolved separately for each scan based on its paths.
        Python and config values may be an ``int``, a dict with ``local``
        and/or ``remote`` keys, or omitted/``None`` for the default policy.
        The environment variable accepts an int or a JSON dict.
        Category: executor.
    fallback_mode
        Fallback behavior (``"warn"``, ``"raise"``, ``"silent"``).
        Env: ``CUDF_POLARS__EXECUTOR__FALLBACK_MODE``.
        Default: ``"warn"``.
        Category: executor.
    rank_local_cpu_compute
        When to evaluate operations on the CPU with Polars (``"never"``,
        ``"on_oom"``, ``"always"``).
        Env: ``CUDF_POLARS__EXECUTOR__RANK_LOCAL_CPU_COMPUTE``.
        Default: ``"never"``.
        Category: executor.
    max_rows_per_partition
        Maximum rows per partition.
        Env: ``CUDF_POLARS__EXECUTOR__MAX_ROWS_PER_PARTITION``.
        Default: ``1_000_000``.
        Category: executor.
    broadcast_limit
        Byte threshold that may guide broadcast strategy selection using
        estimated sizes. Not a memory cap.
        Env: ``CUDF_POLARS__EXECUTOR__BROADCAST_LIMIT``.
        Default: ``"auto"``.
        Category: executor.
    target_partition_size
        Target IO partition size (bytes). ``0`` = auto.
        Env: ``CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE``.
        Default: auto.
        Category: executor.
    dynamic_planning
        Runtime planning config, dict or
        :class:`~cudf_polars.utils.config.DynamicPlanningOptions`.
        ``from_dict`` treats ``None`` as unspecified, as for other fields.
        Env: ``CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING__SAMPLE_BYTE_COUNT``
        and ``CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING__INFER_ORDERING``.
        Default: auto.
        Category: executor.
    join_filter_pushdown
        Config for join filter pushdown optimizations, dict or
        :class:`~cudf_polars.utils.config.JoinFilterPushdownOptions`. ``None``
        disables the rewrite.
        Env: ``CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN`` and
        ``CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN__*``.
        Default: disabled.
        Category: executor.
    sort_strategy
        How multi-partition ``Sort`` nodes execute. ``"in-memory"`` buffers the
        local input, range-shuffles it and sorts each received partition in
        device memory. ``"external"`` streams the input into the (disk-spilling)
        shuffler as it arrives and sorts each partition with an external merge
        sort (sorted runs on disk under ``disk_spill_dir``, or in host memory
        without one), so neither the full shard nor a full partition is ever
        resident in device memory.
        Env: ``CUDF_POLARS__EXECUTOR__SORT_STRATEGY``.
        Default: ``"in-memory"``.
        Category: executor.
    sort_run_dir
        Directory for the external sort's run pages (parquet files); defaults
        to ``disk_spill_dir``. Use it to keep run pages apart from the
        shuffler's disk spill.
        Env: ``CUDF_POLARS__EXECUTOR__SORT_RUN_DIR``.
        Default: ``None`` (``disk_spill_dir``).
        Category: executor.
    sink_to_directory
        Whether multi-partition sink operations should write to a directory
        rather than a single file. The ``spmd``/``ray``/``dask`` engines
        always use ``True``; passing ``False`` raises ``ValueError``.
        Env: ``CUDF_POLARS__EXECUTOR__SINK_TO_DIRECTORY``.
        Default: ``True`` (forced by the streaming engines).
        Category: executor.
    parallel_sink_batches
        Run callbacks on each rank for ``sink_batches(maintain_order=False)``.
        Enable only for callbacks safe to invoke concurrently across ranks.
        Env: ``CUDF_POLARS__EXECUTOR__PARALLEL_SINK_BATCHES``.
        Default: ``False``.
        Category: executor.
    quent_context
        Quent tracing context, or ``None`` to disable tracing.
        Env: ``CUDF_POLARS__EXECUTOR__QUENT_CONTEXT`` (``true``/``false``).
        Default: ``None`` (disabled).
    raise_on_fail
        Raise instead of falling back to CPU.
        Default: ``False``.
        Category: engine.
    parquet_options
        Parquet configuration, dict or
        :class:`~cudf_polars.utils.config.ParquetOptions`.
        Env: ``CUDF_POLARS__PARQUET_OPTIONS__*``.
        Category: engine.
    memory_resource_config
        RMM configuration, dict or
        :class:`~cudf_polars.utils.config.MemoryResourceConfig`.
        Env: ``CUDF_POLARS__MEMORY_RESOURCE_CONFIG__*``.
        Category: engine.
    hardware_binding
        Hardware binding policy. Pass a :class:`~cudf_polars.engine.hardware_binding.HardwareBindingPolicy`
        instance for fine-grained control.
        Env: ``CUDF_POLARS__HARDWARE_BINDING`` (JSON object,
        e.g. ``'{"enabled": false}'``).
        Default: ``HardwareBindingPolicy()``.
        Category: engine.
    allow_gpu_sharing
        When ``False`` (default), the engine raises if multiple ranks share the same physical GPU.
        Env: ``CUDF_POLARS__ALLOW_GPU_SHARING``.
        Default: ``False``.
        Category: engine.

    Examples
    --------
    >>> StreamingOptions(num_streaming_threads=8, log="DEBUG", fallback_mode="silent")
    StreamingOptions(...)
    """

    # ---- RapidsMPF runtime ----
    num_streaming_threads: int | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_NUM_STREAMING_THREADS", int
    )
    num_streams: int | Unspecified = _opt("rapidsmpf", "RAPIDSMPF_NUM_STREAMS", int)
    log: Literal["NONE", "PRINT", "WARN", "INFO", "DEBUG", "TRACE"] | Unspecified = (
        _opt("rapidsmpf", "RAPIDSMPF_LOG")
    )
    statistics: bool | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_STATISTICS", parse_boolean
    )
    memory_reserve_timeout: str | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_MEMORY_RESERVE_TIMEOUT"
    )
    memory_reserve_spill_on_timeout: bool | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_MEMORY_RESERVE_SPILL_ON_TIMEOUT", parse_boolean
    )
    allow_overbooking_by_default: bool | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_ALLOW_OVERBOOKING_BY_DEFAULT", parse_boolean
    )
    max_reservation_events: int | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_MAX_RESERVATION_EVENTS", int
    )
    pinned_memory: bool | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_PINNED_MEMORY", parse_boolean
    )
    pinned_initial_pool_size: int | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_PINNED_INITIAL_POOL_SIZE", int
    )
    pinned_max_pool_size: str | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_PINNED_MAX_POOL_SIZE"
    )
    spill_device_limit: str | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_SPILL_DEVICE_LIMIT"
    )
    spill_host_limit: str | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_SPILL_HOST_LIMIT"
    )
    periodic_spill_check: str | Unspecified = _opt(
        "rapidsmpf", "RAPIDSMPF_PERIODIC_SPILL_CHECK"
    )
    disk_spill_dir: str | Unspecified = _opt("rapidsmpf", "RAPIDSMPF_DISK_SPILL_DIR")
    experimental_unbounded_file_read_cache: str | Unspecified = _opt(
        "rapidsmpf", "CUDF_POLARS__EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE"
    )
    ucxx_progress_mode: (
        Literal["polling", "thread-blocking", "thread-polling"] | Unspecified
    ) = _opt("rapidsmpf", "RAPIDSMPF_UCXX_PROGRESS_MODE")
    extra_rapidsmpf_options: dict[str, str] | Unspecified = dataclasses.field(
        default_factory=_read_extra_rapidsmpf_options,
        metadata={"category": "rapidsmpf", "env_var": None},
    )
    unknown_rapidsmpf_env_mode: (
        Literal["warn", "forward", "raise", "drop"] | Unspecified
    ) = _opt("rapidsmpf", _UNKNOWN_RAPIDSMPF_ENV_MODE_VAR)
    # ---- Executor ----
    num_py_executors: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__NUM_PY_EXECUTORS", int
    )
    kvikio_nthreads: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", int
    )
    kvikio_statistics: bool | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_STATISTICS", parse_boolean
    )
    kvikio_remote_io_backend: kvikio.RemoteIOBackend | Unspecified = _opt(
        "executor",
        "CUDF_POLARS__EXECUTOR__KVIKIO_REMOTE_IO_BACKEND",
        _parse_remote_io_backend,
    )
    kvikio_task_size: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_TASK_SIZE", int
    )
    kvikio_bounce_buffer_bytes: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_BOUNCE_BUFFER_BYTES", int
    )
    kvikio_reactor_count: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_REACTOR_COUNT", int
    )
    kvikio_request_ceiling: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__KVIKIO_REQUEST_CEILING", int
    )
    max_concurrent_io_tasks: int | dict[str, int] | Unspecified | None = _opt(
        "executor",
        "CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS",
        MaxConcurrentIOTasks.parse_env,
    )
    fallback_mode: str | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__FALLBACK_MODE"
    )
    rank_local_cpu_compute: str | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__RANK_LOCAL_CPU_COMPUTE"
    )
    max_rows_per_partition: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__MAX_ROWS_PER_PARTITION", int
    )
    broadcast_limit: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__BROADCAST_LIMIT", int
    )
    target_partition_size: int | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE", int
    )
    dynamic_planning: dict[str, Any] | DynamicPlanningOptions | Unspecified | None = (
        _opt("executor")
    )
    join_filter_pushdown: (
        dict[str, Any] | JoinFilterPushdownOptions | Unspecified | None
    ) = _opt("executor")
    sink_to_directory: bool | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__SINK_TO_DIRECTORY", parse_boolean
    )
    parallel_sink_batches: bool | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__PARALLEL_SINK_BATCHES", parse_boolean
    )
    sort_strategy: Literal["in-memory", "external"] | Unspecified = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__SORT_STRATEGY"
    )
    sort_run_dir: str | Unspecified | None = _opt(
        "executor", "CUDF_POLARS__EXECUTOR__SORT_RUN_DIR"
    )
    quent_context: QuentConfig | Unspecified | None = _opt(
        "executor",
    )

    # ---- Engine ----
    raise_on_fail: bool | Unspecified = _opt("engine")
    parquet_options: dict[str, Any] | ParquetOptions | Unspecified = _opt("engine")
    memory_resource_config: MemoryResourceConfig | Unspecified = _opt("engine")
    hardware_binding: HardwareBindingPolicy | Unspecified = _opt(
        "engine", "CUDF_POLARS__HARDWARE_BINDING", _parse_hardware_binding
    )
    allow_gpu_sharing: bool | Unspecified = _opt(
        "engine", "CUDF_POLARS__ALLOW_GPU_SHARING", parse_boolean
    )

    # ------------------------------------------------------------------
    # Conversion helpers used by the engines
    # ------------------------------------------------------------------

    def to_rapidsmpf_options(
        self,
        *,
        unknown_rapidsmpf_env_mode: _UnknownRapidsmpfEnvMode | None = None,
    ) -> Options:
        """
        Build a ``rapidsmpf.config.Options`` from the RapidsMPF fields.

        Starts from ``extra_rapidsmpf_options`` and sets the other RapidsMPF
        fields that are not :data:`UNSPECIFIED` on top, so they take precedence.
        The rapidsmpf C++ library applies its own built-in default for options
        that are not set.

        Extra options that rapidsmpf does not recognize are handled by a policy:

        - ``"raise"``: raise :exc:`ValueError`.
        - ``"warn"``: forward them with a warning.
        - ``"forward"``: forward them without a warning.
        - ``"drop"``: leave them out.

        Parameters
        ----------
        unknown_rapidsmpf_env_mode
            The policy to use. ``None`` uses the ``unknown_rapidsmpf_env_mode``
            field of this :class:`StreamingOptions`.

        Returns
        -------
        The rapidsmpf options.

        Raises
        ------
        ValueError
            If the mode is ``"raise"`` and an extra option is not recognized
            by rapidsmpf, or if the mode is not a valid mode.
        """
        fields = _category_opts(self, "rapidsmpf")
        field_mode = fields.pop("unknown_rapidsmpf_env_mode", "raise")
        extra = _forward_rapidsmpf_env(
            {
                k.strip().lower(): str(v)
                for k, v in fields.pop("extra_rapidsmpf_options", {}).items()
            },
            mode=unknown_rapidsmpf_env_mode or field_mode,
        )
        return Options(extra | {k: str(v) for k, v in fields.items()})

    def to_executor_options(self) -> dict[str, Any]:
        """
        Build a ``StreamingExecutor`` kwargs dict from the executor fields.

        Only fields that are not :data:`UNSPECIFIED` are included.
        ``StreamingExecutor`` reads ``CUDF_POLARS__EXECUTOR__*`` environment
        variables for any omitted fields.
        """
        return _category_opts(self, "executor")

    def to_engine_options(self) -> dict[str, Any]:
        """
        Build a ``pl.GPUEngine`` kwargs dict from the engine fields.

        Only fields that are not :data:`UNSPECIFIED` are included.
        ``ConfigOptions.from_polars_engine`` handles environment variables for
        any omitted fields.
        """
        return _category_opts(self, "engine")

    def to_dict(self) -> dict[str, Any]:
        """
        Return all explicitly-set fields as a plain dictionary.

        Fields that are :data:`UNSPECIFIED` are omitted. The result can be
        round-tripped via :meth:`from_dict`.

        Returns
        -------
        Mapping of field name to value for every non-UNSPECIFIED field.

        Examples
        --------
        >>> StreamingOptions(fallback_mode="silent").to_dict()  # doctest: +ELLIPSIS
        {..., 'fallback_mode': 'silent'}
        >>> StreamingOptions.from_dict(
        ...     StreamingOptions(fallback_mode="silent").to_dict()
        ... )  # doctest: +ELLIPSIS
        StreamingOptions(...)
        """
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if not isinstance(getattr(self, f.name), Unspecified)
        }

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamingOptions:
        """
        Build a :class:`StreamingOptions` from a plain dictionary.

        Keys must be field names of :class:`StreamingOptions`. Values of ``None``
        and missing keys both leave the corresponding field at :data:`UNSPECIFIED`.

        Parameters
        ----------
        data
            Flat dictionary of option name to value. Unknown keys raise
            :exc:`TypeError`.

        Returns
        -------
        A new :class:`StreamingOptions` instance.

        Examples
        --------
        >>> StreamingOptions.from_dict(
        ...     {"fallback_mode": "silent", "num_streaming_threads": 4}
        ... )  # doctest: +ELLIPSIS
        StreamingOptions(...)
        >>> StreamingOptions.from_dict({})  # all fields UNSPECIFIED
        StreamingOptions(...)
        """
        return cls(**{k: (UNSPECIFIED if v is None else v) for k, v in data.items()})

    @classmethod
    def _from_argparse(cls, args: argparse.Namespace) -> StreamingOptions:
        """
        Build a :class:`StreamingOptions` from a parsed :class:`argparse.Namespace`.

        Designed to work with namespaces produced by :func:`argparse.ArgumentParser`
        parsers that have been augmented with :meth:`_add_cli_args`. Fields not present
        in the namespace (or set to ``None``) let their default factories read the
        environment variable. Fields with no explicit value or environment variable
        remain :data:`UNSPECIFIED`; their downstream consumer applies its built-in
        default.

        Parameters
        ----------
        args
            Parsed namespace, typically from ``parser.parse_args()``.

        Returns
        -------
        A new :class:`StreamingOptions` instance.

        Examples
        --------
        >>> parser = argparse.ArgumentParser()
        >>> StreamingOptions._add_cli_args(parser)
        >>> opts = StreamingOptions._from_argparse(parser.parse_args([]))
        """

        def _get(attr: str) -> Any:
            """Return the attr value, or UNSPECIFIED if absent or None."""
            v = getattr(args, attr, None)
            return UNSPECIFIED if v is None else v

        # target_partition_size: canonical dest from _add_cli_args; fall back to
        # "blocksize" for legacy benchmark scripts that predate this module.
        target_partition_size = (
            _get("target_partition_size")
            if "target_partition_size" in vars(args)
            else _get("blocksize")
        )

        # A field's CLI dest is usually its own name, except where a bare name
        # would be ambiguous on the command line (e.g. "log" -> "--log" reads as
        # a generic logging flag, so its dest is namespaced to "rapidsmpf_log").
        cli_dest_overrides = {
            "log": "rapidsmpf_log",
            "statistics": "rapidsmpf_statistics",
        }
        special_cased = {
            "target_partition_size": target_partition_size,
        }
        kwargs: dict[str, Any] = {
            f.name: special_cased.get(
                f.name, _get(cli_dest_overrides.get(f.name, f.name))
            )
            for f in dataclasses.fields(cls)
        }
        # Omit UNSPECIFIED entries rather than passing them explicitly, so
        # each field's own default_factory (env var, then built-in default)
        # runs instead of being short-circuited.
        return cls(
            **{k: v for k, v in kwargs.items() if not isinstance(v, Unspecified)}
        )

    @staticmethod
    def _add_cli_args(parser: argparse.ArgumentParser) -> None:
        """
        Register :class:`StreamingOptions`-specific CLI arguments on *parser*.

        Helpful to implement all available options as CLI arguments.

        Parameters
        ----------
        parser
            The parser to augment in-place.

        Examples
        --------
        >>> parser = argparse.ArgumentParser()
        >>> StreamingOptions._add_cli_args(parser)
        >>> opts = StreamingOptions._from_argparse(parser.parse_args([]))
        """
        g = parser.add_argument_group("Streaming and RapidsMPF Options")
        g.add_argument(
            "--num-streaming-threads",
            dest="num_streaming_threads",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Number of threads used to execute coroutines. Must be > 0.
                Env: RAPIDSMPF_NUM_STREAMING_THREADS. Built-in default: 4."""),
        )
        g.add_argument(
            "--num-streams",
            dest="num_streams",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Number of CUDA streams used by RapidsMPF for concurrent GPU execution.
                Env: RAPIDSMPF_NUM_STREAMS. Built-in default: 16."""),
        )
        g.add_argument(
            "--rapidsmpf-log",
            dest="rapidsmpf_log",
            default=None,
            type=str,
            choices=["NONE", "PRINT", "WARN", "INFO", "DEBUG", "TRACE"],
            help=textwrap.dedent("""\
                RapidsMPF log verbosity level.
                Env: RAPIDSMPF_LOG. Built-in default: WARN."""),
        )
        g.add_argument(
            "--rapidsmpf-statistics",
            dest="rapidsmpf_statistics",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Collect RapidsMPF performance metrics.
                Env: RAPIDSMPF_STATISTICS. Built-in default: false."""),
        )
        g.add_argument(
            "--memory-reserve-timeout",
            dest="memory_reserve_timeout",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Global timeout for memory reservation requests (e.g. "100ms").
                Env: RAPIDSMPF_MEMORY_RESERVE_TIMEOUT. Built-in default: 100ms."""),
        )
        g.add_argument(
            "--memory-reserve-spill-on-timeout",
            dest="memory_reserve_spill_on_timeout",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Ask the spill thread for room when a memory reservation times out.
                Env: RAPIDSMPF_MEMORY_RESERVE_SPILL_ON_TIMEOUT. Built-in default: false."""),
        )
        g.add_argument(
            "--allow-overbooking",
            dest="allow_overbooking_by_default",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Allow memory overallocation by default in high-level reservation APIs.
                Env: RAPIDSMPF_ALLOW_OVERBOOKING_BY_DEFAULT. Built-in default: true."""),
        )
        g.add_argument(
            "--max-reservation-events",
            dest="max_reservation_events",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Maximum reservation-event records retained between drains.
                Env: RAPIDSMPF_MAX_RESERVATION_EVENTS. Built-in default: 1000000."""),
        )
        g.add_argument(
            "--pinned-memory",
            dest="pinned_memory",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Enable pinned host memory if available on the system.
                Env: RAPIDSMPF_PINNED_MEMORY. Default: true if supported."""),
        )
        g.add_argument(
            "--pinned-initial-pool-size",
            dest="pinned_initial_pool_size",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Starting allocation for the pinned memory pool in bytes.
                Env: RAPIDSMPF_PINNED_INITIAL_POOL_SIZE. Default: 0."""),
        )
        g.add_argument(
            "--pinned-max-pool-size",
            dest="pinned_max_pool_size",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Maximum size of the pinned memory pool. Accepts byte counts
                (e.g. "4GiB") or a percentage (e.g. "80%%").
                Env: RAPIDSMPF_PINNED_MAX_POOL_SIZE.
                Built-in default: 80%% of per-GPU host memory."""),
        )
        g.add_argument(
            "--spill-device-limit",
            dest="spill_device_limit",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Soft upper limit on device memory usage before spilling,
                expressed as a percentage (e.g. "80%%") or byte count.
                Env: RAPIDSMPF_SPILL_DEVICE_LIMIT. Built-in default: 80%%."""),
        )
        g.add_argument(
            "--periodic-spill-check",
            dest="periodic_spill_check",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Interval between periodic spill checks (e.g. "1ms").
                Env: RAPIDSMPF_PERIODIC_SPILL_CHECK. Built-in default: 1ms."""),
        )
        g.add_argument(
            "--spill-host-limit",
            dest="spill_host_limit",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Limit on pageable host memory per GPU, as bytes (e.g. "96GiB")
                or a percentage of per-GPU host memory (e.g. "10%%").
                Env: RAPIDSMPF_SPILL_HOST_LIMIT. Built-in default: unlimited."""),
        )
        g.add_argument(
            "--disk-spill-dir",
            dest="disk_spill_dir",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Directory for disk-backed buffers (disk memory tier, external sort
                run pages). Env: RAPIDSMPF_DISK_SPILL_DIR. Built-in default:
                disabled."""),
        )
        g.add_argument(
            "--experimental-unbounded-file-read-cache",
            dest="experimental_unbounded_file_read_cache",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Cache file-read results in the Context's message storage.
                One of "host", "pinned", "device", or "disabled".
                Env: CUDF_POLARS__EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE. Built-in default: disabled."""),
        )
        g.add_argument(
            "--unknown-rapidsmpf-env-mode",
            dest="unknown_rapidsmpf_env_mode",
            default=None,
            type=str,
            choices=_UNKNOWN_RAPIDSMPF_ENV_MODES,
            help=textwrap.dedent("""\
                How to handle RAPIDSMPF_* environment variables that rapidsmpf
                does not recognize: forward with a warning, forward, raise, or drop.
                Env: CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE. Built-in default: raise."""),
        )
        g.add_argument(
            "--hardware-binding",
            dest="hardware_binding",
            default=None,
            type=_parse_hardware_binding,
            help=textwrap.dedent("""\
                Hardware binding policy as a JSON object
                (e.g. '{"enabled": false}', '{"raise_on_fail": true}').
                Env: CUDF_POLARS__HARDWARE_BINDING.
                Built-in default: enabled with auto GPU detection."""),
        )
        g.add_argument(
            "--num-py-executors",
            dest="num_py_executors",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Max workers for the Python ThreadPoolExecutor inside RapidsMPF.
                Env: CUDF_POLARS__EXECUTOR__NUM_PY_EXECUTORS.
                Built-in default: 8."""),
        )
        g.add_argument(
            "--kvikio-statistics",
            dest="kvikio_statistics",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Collect KvikIO I/O statistics, reported per rank.
                Env: CUDF_POLARS__EXECUTOR__KVIKIO_STATISTICS.
                Built-in default: false."""),
        )
        g.add_argument(
            "--max-concurrent-io-tasks",
            dest="max_concurrent_io_tasks",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Maximum concurrent IO tasks for each scan node.
                Env: CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS.
                Omit to use the path-dependent default."""),
        )
        g.add_argument(
            "--raise-on-fail",
            dest="raise_on_fail",
            default=None,
            action=argparse.BooleanOptionalAction,
            help=textwrap.dedent("""\
                Raise an exception instead of falling back to CPU when the GPU
                engine cannot execute a query.
                Built-in default: false."""),
        )
        g.add_argument(
            "--fallback-mode",
            dest="fallback_mode",
            default=None,
            type=str,
            choices=["warn", "raise", "silent"],
            help=textwrap.dedent("""\
                Behavior when a query node cannot run on the GPU.
                Env: CUDF_POLARS__EXECUTOR__FALLBACK_MODE. Built-in default: warn."""),
        )
        g.add_argument(
            "--rank-local-cpu-compute",
            dest="rank_local_cpu_compute",
            default=None,
            type=str,
            choices=["never", "on_oom", "always"],
            help=textwrap.dedent("""\
                When to evaluate operations on the CPU with Polars.
                Env: CUDF_POLARS__EXECUTOR__RANK_LOCAL_CPU_COMPUTE. Built-in default: never."""),
        )
        g.add_argument(
            "--max-rows-per-partition",
            dest="max_rows_per_partition",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Maximum number of rows per partition.
                Env: CUDF_POLARS__EXECUTOR__MAX_ROWS_PER_PARTITION.
                Built-in default: 1000000."""),
        )
        g.add_argument(
            "--broadcast-limit",
            dest="broadcast_limit",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Byte threshold that may guide broadcast strategy selection using
                estimated sizes. Not a memory cap. 0 = auto.
                Env: CUDF_POLARS__EXECUTOR__BROADCAST_LIMIT."""),
        )
        g.add_argument(
            "--target-partition-size",
            dest="target_partition_size",
            default=None,
            type=int,
            help=textwrap.dedent("""\
                Target IO partition size in bytes. 0 = auto.
                Env: CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE. Built-in default: auto."""),
        )
        g.add_argument(
            "--sort-strategy",
            dest="sort_strategy",
            default=None,
            type=str,
            choices=["in-memory", "external"],
            help=textwrap.dedent("""\
                Multi-partition Sort strategy: "in-memory" (default) or "external"
                (stream into the shuffler; external merge sort per partition with
                runs under --disk-spill-dir, or in host memory without one).
                Env: CUDF_POLARS__EXECUTOR__SORT_STRATEGY."""),
        )
        g.add_argument(
            "--sort-run-dir",
            dest="sort_run_dir",
            default=None,
            type=str,
            help=textwrap.dedent("""\
                Directory for the external sort's run pages (default: the
                rapidsmpf disk_spill_dir). Env: CUDF_POLARS__EXECUTOR__SORT_RUN_DIR."""),
        )
        g.add_argument(
            "--parquet-options",
            dest="parquet_options",
            default=None,
            type=json.loads,
            help=textwrap.dedent("""\
                Parquet configuration as a JSON object.
                Env: CUDF_POLARS__PARQUET_OPTIONS__*."""),
        )
        g.add_argument(
            "--memory-resource-config",
            dest="memory_resource_config",
            default=None,
            type=_parse_memory_resource_config,
            help=textwrap.dedent("""\
                RMM memory resource configuration as a JSON object.
                Env: CUDF_POLARS__MEMORY_RESOURCE_CONFIG__*."""),
        )
