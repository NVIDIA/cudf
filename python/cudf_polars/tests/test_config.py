# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import dataclasses
from typing import TYPE_CHECKING, Any, cast

import kvikio
import kvikio.defaults
import pytest

import polars as pl
from polars.testing.asserts import assert_frame_equal

import rmm
from rmm._cuda import gpu

import cudf_polars.callback
import cudf_polars.quent
import cudf_polars.utils.config
from cudf_polars.callback import (
    _is_concurrent_managed_access_supported,
    default_memory_resource,
    set_memory_resource,
)
from cudf_polars.dsl.ir import DataFrameScan, IRExecutionContext
from cudf_polars.testing.asserts import (
    assert_gpu_result_equal,
    assert_ir_translation_raises,
)
from cudf_polars.utils.config import (
    KVIKIO_CONFIGURABLE_PROPERTIES,
    KVIKIO_REACTOR_POOL_PROPERTIES,
    Cluster,
    ConfigOptions,
    DynamicPlanningOptions,
    InMemoryExecutor,
    JoinFilterPushdownOptions,
    MaxConcurrentIOTasks,
    MemoryResourceConfig,
    ParquetOptions,
    RankLocalCPUComputeMode,
    StreamingExecutor,
    configure_kvikio,
    resolve_kvikio_bounce_buffer_bytes,
    resolve_kvikio_nthreads,
    resolve_kvikio_remote_io_backend,
    resolve_kvikio_task_size,
    resolve_quent_context,
)
from cudf_polars.utils.cuda_stream import get_cuda_stream

if TYPE_CHECKING:
    from pathlib import Path


def test_polars_verbose_warns(engine: pl.GPUEngine, monkeypatch: pytest.MonkeyPatch):
    def raise_unimplemented(self, *args):
        raise NotImplementedError("We don't support this")

    monkeypatch.setattr(DataFrameScan, "__init__", raise_unimplemented)
    q = pl.LazyFrame({})
    # Ensure that things raise
    assert_ir_translation_raises(q, engine, NotImplementedError)
    with (
        pl.Config(verbose=True),
        pytest.raises(pl.exceptions.ComputeError),
        pytest.warns(
            pl.exceptions.PerformanceWarning,
            match="Query execution with GPU not possible",
        ),
    ):
        # And ensure that collecting issues the correct warning.
        assert_gpu_result_equal(q, engine=engine)


def test_unsupported_config_raises():
    q = pl.LazyFrame({})

    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine=pl.GPUEngine(unknown_key=True))


def test_use_device_not_current(monkeypatch):
    # This is testing the set/restore device functionality in callback
    # for the case where the device to use is not the current device and no
    # previous query has used a device.
    monkeypatch.setattr(cudf_polars.callback, "SEEN_DEVICE", None)
    monkeypatch.setattr(gpu, "setDevice", lambda arg: None)
    # Fake that the current device is 1.
    monkeypatch.setattr(gpu, "getDevice", lambda: 1)
    q = pl.LazyFrame({})
    assert_gpu_result_equal(q, engine=pl.GPUEngine(executor="in-memory", device=0))


@pytest.mark.parametrize("device", [-1, "foo"])
def test_invalid_device_raises(device, monkeypatch):
    monkeypatch.setattr(cudf_polars.callback, "SEEN_DEVICE", None)
    q = pl.LazyFrame({})
    if isinstance(device, int):
        with pytest.raises(rmm._cuda.gpu.CUDARuntimeError):
            q.collect(engine=pl.GPUEngine(device=device))
    elif isinstance(device, str):
        with pytest.raises(TypeError):
            q.collect(engine=pl.GPUEngine(device=device))


def test_failed_device_switch_does_not_set_seen_device(monkeypatch):
    monkeypatch.setattr(cudf_polars.callback, "SEEN_DEVICE", None)
    monkeypatch.setattr(gpu, "getDevice", lambda: 1)
    calls = []

    def fail_for_invalid_device(device):
        calls.append(device)
        if device == -1:
            raise RuntimeError("invalid device")

    monkeypatch.setattr(gpu, "setDevice", fail_for_invalid_device)

    with (
        pytest.raises(RuntimeError, match="invalid device"),
        cudf_polars.callback.set_device(-1),
    ):
        pass

    assert cudf_polars.callback.SEEN_DEVICE is None

    with cudf_polars.callback.set_device(0):
        pass

    assert cudf_polars.callback.SEEN_DEVICE == 0
    assert calls == [-1, 0, 1]


def test_multiple_devices_in_same_process_raise(monkeypatch):
    # A device we haven't already seen
    monkeypatch.setattr(cudf_polars.callback, "SEEN_DEVICE", 4)
    q = pl.LazyFrame({})
    with pytest.raises(RuntimeError):
        q.collect(engine=pl.GPUEngine())


@pytest.mark.parametrize("mr", [1, object()])
def test_invalid_memory_resource_raises(mr, monkeypatch):
    monkeypatch.setattr(cudf_polars.callback, "SEEN_DEVICE", None)
    q = pl.LazyFrame({})
    with pytest.raises(TypeError):
        q.collect(engine=pl.GPUEngine(memory_resource=mr))


@pytest.fixture
def clear_memory_resource_cache():
    """
    Clear the cudf_polars.callback.default_memory_resource cache before and after a test.

    This function caches memory resources for the duration of the process. Any test that
    creates a pool (e.g. ``CudaAsyncMemoryResource``) should use this fixture to ensure that
    the pool is freed after the test.
    """
    cudf_polars.callback.default_memory_resource.cache_clear()
    try:
        yield
    finally:
        cudf_polars.callback.default_memory_resource.cache_clear()


@pytest.mark.skipif(
    not _is_concurrent_managed_access_supported(),
    reason="managed memory not supported",
)
@pytest.mark.parametrize("enable_managed_memory", ["1", "0"])
def test_cudf_polars_enable_disable_managed_memory(
    monkeypatch, enable_managed_memory, clear_memory_resource_cache
):
    q = pl.LazyFrame({"a": [1, 2, 3]})

    with monkeypatch.context() as monkeycontext:
        monkeycontext.setenv(
            "POLARS_GPU_ENABLE_CUDA_MANAGED_MEMORY", enable_managed_memory
        )
        result = q.collect(engine=pl.GPUEngine(executor="in-memory"))
        mr = default_memory_resource(
            0,
            cuda_managed_memory=bool(enable_managed_memory == "1"),
            memory_resource_config=None,
        )
        if enable_managed_memory == "1":
            assert isinstance(mr, rmm.mr.PrefetchResourceAdaptor)
            assert isinstance(mr.upstream_mr, rmm.mr.PoolMemoryResource)
        else:
            assert isinstance(mr, rmm.mr.CudaAsyncMemoryResource)
        monkeycontext.delenv("POLARS_GPU_ENABLE_CUDA_MANAGED_MEMORY")
    assert_frame_equal(q.collect(), result)


def test_explicit_device_zero():
    q = pl.LazyFrame({"a": [1, 2, 3]})

    result = q.collect(engine=pl.GPUEngine(executor="in-memory", device=0))
    assert_frame_equal(q.collect(), result)


def test_explicit_memory_resource():
    upstream = rmm.mr.CudaMemoryResource()
    n_allocations = 0

    def allocate(bytes, stream):
        nonlocal n_allocations
        n_allocations += 1
        return upstream.allocate(bytes, stream)

    mr = rmm.mr.CallbackMemoryResource(allocate, upstream.deallocate)

    q = pl.LazyFrame({"a": [1, 2, 3]})
    result = q.collect(engine=pl.GPUEngine(executor="in-memory", memory_resource=mr))
    assert_frame_equal(q.collect(), result)
    assert n_allocations > 0


def test_nested_memory_resource_config():
    spec = {
        "qualname": "rmm.mr.PrefetchResourceAdaptor",
        "options": {
            "upstream_mr": {
                "qualname": "rmm.mr.PoolMemoryResource",
                "options": {
                    "upstream_mr": {
                        "qualname": "rmm.mr.ManagedMemoryResource",
                    },
                    "initial_pool_size": 256,
                },
            }
        },
    }

    engine = pl.GPUEngine(
        executor="streaming",
        memory_resource_config=MemoryResourceConfig(
            **spec,
        ),
    )
    config = ConfigOptions.from_polars_engine(engine)
    mr = config.memory_resource_config.create_memory_resource()
    assert isinstance(mr, rmm.mr.PrefetchResourceAdaptor)
    assert isinstance(mr.upstream_mr, rmm.mr.PoolMemoryResource)
    assert mr.upstream_mr.pool_size() == 256
    assert isinstance(mr.upstream_mr.upstream_mr, rmm.mr.ManagedMemoryResource)

    assert hash(config.memory_resource_config) == hash(config.memory_resource_config)


@pytest.mark.parametrize("executor", ["streaming", "in-memory"])
def test_parquet_options(executor: str) -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor=executor,
        )
    )
    assert config.parquet_options.chunked is True
    assert config.parquet_options.n_output_chunks == 1
    assert config.parquet_options.use_jit_filter is False

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor=executor,
            parquet_options={
                "chunked": False,
                "n_output_chunks": 16,
                "use_jit_filter": True,
            },
        )
    )
    assert config.parquet_options.chunked is False
    assert config.parquet_options.n_output_chunks == 16
    assert config.parquet_options.use_jit_filter is True


def test_parquet_options_from_none() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            parquet_options=None,
        )
    )
    assert config.parquet_options.chunked is True


@pytest.mark.parametrize("executor", ["in-memory", "streaming"])
def test_hashable(executor: str) -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor=executor,
        )
    )
    assert hash(config) == hash(config)


def test_validate_fallback_mode() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
        )
    )
    assert config.executor.name == "streaming"
    assert config.executor.fallback_mode == "warn"

    with pytest.raises(ValueError, match="'foo' is not a valid StreamingFallbackMode"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"fallback_mode": "foo"},
            )
        )


def test_validate_rank_local_cpu_compute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDF_POLARS__EXECUTOR__RANK_LOCAL_CPU_COMPUTE", raising=False)
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.rank_local_cpu_compute == RankLocalCPUComputeMode.NEVER

    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__RANK_LOCAL_CPU_COMPUTE", "always")
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.rank_local_cpu_compute == RankLocalCPUComputeMode.ALWAYS

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"rank_local_cpu_compute": "always"},
        )
    )
    assert config.executor.rank_local_cpu_compute == RankLocalCPUComputeMode.ALWAYS

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"rank_local_cpu_compute": "on_oom"},
        )
    )
    assert config.executor.rank_local_cpu_compute == RankLocalCPUComputeMode.ON_OOM

    with pytest.raises(
        ValueError, match="'foo' is not a valid RankLocalCPUComputeMode"
    ):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"rank_local_cpu_compute": "foo"},
            )
        )


def test_validate_cluster() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
        )
    )
    assert config.executor.name == "streaming"
    assert config.executor.cluster == "default_singleton"

    with pytest.raises(ValueError, match="'foo' is not a valid Cluster"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"cluster": "foo"},
            )
        )


@pytest.mark.parametrize(
    "option",
    [
        "max_rows_per_partition",
        "target_partition_size",
        "broadcast_limit",
        "sink_to_directory",
        "parallel_sink_batches",
        "client_device_threshold",
        "max_concurrent_io_tasks",
        "num_py_executors",
        "kvikio_nthreads",
    ],
)
def test_validate_streaming_executor_options(option: str) -> None:
    with pytest.raises(TypeError, match=f"{option} must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={option: object()},
            )
        )


def test_kvikio_nthreads_non_positive_raises() -> None:
    with pytest.raises(ValueError, match="kvikio_nthreads must be positive"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"kvikio_nthreads": 0},
            )
        )


def test_kvikio_resolvers_accept_enum_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KVIKIO_REMOTE_IO_BACKEND", "EASY_THREADPOOL")
    monkeypatch.setenv("KVIKIO_NTHREADS", "32")
    monkeypatch.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_TASK_SIZE", raising=False)
    monkeypatch.delenv("KVIKIO_TASK_SIZE", raising=False)
    assert (
        resolve_kvikio_remote_io_backend({}) == kvikio.RemoteIOBackend.EASY_THREADPOOL
    )
    assert (
        resolve_kvikio_remote_io_backend(
            {"kvikio_remote_io_backend": kvikio.RemoteIOBackend.MULTI_POLL}
        )
        == kvikio.RemoteIOBackend.MULTI_POLL
    )
    assert resolve_kvikio_nthreads({}) == 32
    assert resolve_kvikio_task_size({}) == 64 * 1024 * 1024


@pytest.mark.parametrize(
    "option, value, match",
    [
        ("kvikio_task_size", object(), "must be an int"),
        ("kvikio_task_size", 0, "must be positive"),
        ("kvikio_bounce_buffer_bytes", object(), "must be an int"),
        ("kvikio_bounce_buffer_bytes", 0, "must be positive"),
        ("kvikio_reactor_count", object(), "must be an int"),
        ("kvikio_reactor_count", 0, "must be positive"),
        ("kvikio_request_ceiling", object(), "must be an int"),
        ("kvikio_request_ceiling", -1, "must be non-negative"),
    ],
)
def test_validate_kvikio_options(option: str, value: object, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        StreamingExecutor(
            cluster=Cluster.DEFAULT_SINGLETON,
            **{option: cast("Any", value)},
        )


def test_kvikio_bounce_buffer_must_cover_task_size() -> None:
    with pytest.raises(ValueError, match="must be at least kvikio_task_size"):
        StreamingExecutor(
            cluster=Cluster.DEFAULT_SINGLETON,
            kvikio_task_size=16,
            kvikio_bounce_buffer_bytes=15,
        )


def test_streaming_executor_normalizes_kvikio_enum_strings() -> None:
    executor = StreamingExecutor(
        cluster=Cluster.DEFAULT_SINGLETON,
        kvikio_remote_io_backend="EASY_THREADPOOL",
    )
    assert executor.kvikio_remote_io_backend == kvikio.RemoteIOBackend.EASY_THREADPOOL


def test_executor_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR", "in-memory")
        engine = pl.GPUEngine()
        config = ConfigOptions.from_polars_engine(engine)
        assert config.executor.name == "in-memory"

    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR", "invalid")
        engine = pl.GPUEngine()
        with pytest.raises(ValueError, match="Unknown executor 'invalid'"):
            ConfigOptions.from_polars_engine(engine)


def test_parquet_options_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__CHUNKED", "0")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__N_OUTPUT_CHUNKS", "2")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__CHUNK_READ_LIMIT", "100")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__PASS_READ_LIMIT", "200")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__MAX_FOOTER_SAMPLES", "0")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__MAX_ROW_GROUP_SAMPLES", "0")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__USE_HYBRID_SCAN", "0")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__HYBRID_SCAN_STATS_PRUNING", "0")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__PREFETCH_FILE_METADATA", "1")
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__USE_JIT_FILTER", "1")

        # Test default
        engine = pl.GPUEngine()
        config = ConfigOptions.from_polars_engine(engine)
        assert config.parquet_options.chunked is False
        assert config.parquet_options.n_output_chunks == 2
        assert config.parquet_options.chunk_read_limit == 100
        assert config.parquet_options.pass_read_limit == 200
        assert config.parquet_options.max_footer_samples == 0
        assert config.parquet_options.max_row_group_samples == 0
        assert config.parquet_options.use_hybrid_scan is False
        assert config.parquet_options._hybrid_scan_stats_pruning is False
        assert config.parquet_options.prefetch_file_metadata is True
        assert config.parquet_options.use_jit_filter is True

    with monkeypatch.context() as m:
        # Env must win over the executor-derived default (streaming => True).
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__PREFETCH_FILE_METADATA", "0")
        engine = pl.GPUEngine(executor="streaming")
        config = ConfigOptions.from_polars_engine(engine)
        assert config.parquet_options.prefetch_file_metadata is False

    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__PARQUET_OPTIONS__CHUNKED", "foo")
        engine = pl.GPUEngine()
        with pytest.raises(ValueError, match="Invalid boolean value: 'foo'"):
            ConfigOptions.from_polars_engine(engine)


def test_config_option_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__CLUSTER", "default_singleton")
        m.setenv("CUDF_POLARS__EXECUTOR__FALLBACK_MODE", "silent")
        m.setenv("CUDF_POLARS__EXECUTOR__MAX_ROWS_PER_PARTITION", "42")
        m.setenv("CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE", "100")
        m.setenv("CUDF_POLARS__EXECUTOR__BROADCAST_LIMIT", "44")
        m.setenv("CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS", "6")
        m.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "1")
        m.delenv(
            "CUDF_POLARS__EXECUTOR__QUENT_CONTEXT__DEVICE_MEMORY_POLL_INTERVAL_S",
            raising=False,
        )

        engine = pl.GPUEngine()
        config = ConfigOptions.from_polars_engine(engine)
        assert config.executor.name == "streaming"
        assert config.executor.cluster == "default_singleton"
        assert config.executor.fallback_mode == "silent"
        assert config.executor.max_rows_per_partition == 42
        assert config.executor.target_partition_size == 100
        assert config.executor.broadcast_limit == 44
        assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks(
            local=6, remote=6
        )
        assert config.executor.quent_context is not None
        assert config.executor.quent_context.device_memory_poll_interval_s == 0.1


def test_max_concurrent_io_tasks_local_remote_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.setenv(
            "CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS",
            '{"local": 2, "remote": 7}',
        )
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks(
            local=2, remote=7
        )

    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS", '{"remote": 7}')
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks(
            local=2, remote=7
        )


def test_max_concurrent_io_tasks_default_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS", raising=False)
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks()

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"max_concurrent_io_tasks": 6},
        )
    )
    assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks(
        local=6, remote=6
    )

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={
                "max_concurrent_io_tasks": {"local": 3, "remote": 7},
            },
        )
    )
    assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks(
        local=3, remote=7
    )

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"max_concurrent_io_tasks": None},
        )
    )
    assert config.executor.max_concurrent_io_tasks == MaxConcurrentIOTasks()


def test_max_concurrent_io_tasks_accepts_dataclass() -> None:
    value = MaxConcurrentIOTasks(local=3, remote=7)
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"max_concurrent_io_tasks": value},
        )
    )
    assert config.executor.max_concurrent_io_tasks is value


@pytest.mark.parametrize(
    "value",
    [0, -1, {"local": 0}, {"remote": 0}, {"local": -1}, {"remote": -1}],
)
def test_max_concurrent_io_tasks_rejects_non_positive(
    value: int | dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"max_concurrent_io_tasks": value},
            )
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        {"local": True},
        {"remote": False},
        {"local": 1.5},
        {"remote": "8"},
    ],
)
def test_max_concurrent_io_tasks_rejects_non_int(value: object) -> None:
    with pytest.raises(TypeError, match="must be ints"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"max_concurrent_io_tasks": value},
            )
        )


def test_quent_context_device_memory_poll_interval_raises() -> None:
    msg = "device_memory_poll_interval_s must be finite and positive, or None."
    with pytest.raises(ValueError, match=msg):
        cudf_polars.quent.QuentConfig(device_memory_poll_interval_s=-1)
    with pytest.raises(ValueError, match=msg):
        cudf_polars.quent.QuentConfig(device_memory_poll_interval_s=float("inf"))
    with pytest.raises(ValueError, match=msg):
        cudf_polars.quent.QuentConfig(device_memory_poll_interval_s=float("nan"))


def test_quent_context_from_env_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "0")
        engine = pl.GPUEngine()
        config = ConfigOptions.from_polars_engine(engine)
        assert config.executor.quent_context is None


def test_quent_context_poll_interval_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "1")
    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__QUENT_CONTEXT__DEVICE_MEMORY_POLL_INTERVAL_S",
        "0.001",
    )
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.quent_context is not None
    assert config.executor.quent_context.device_memory_poll_interval_s == 0.001


def test_quent_context_rejects_invalid_poll_interval_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "1")
    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__QUENT_CONTEXT__DEVICE_MEMORY_POLL_INTERVAL_S",
        "invalid",
    )
    with pytest.raises(
        ValueError, match=r"quent_context.device_memory_poll_interval_s"
    ):
        ConfigOptions.from_polars_engine(pl.GPUEngine())

    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__QUENT_CONTEXT__DEVICE_MEMORY_POLL_INTERVAL_S",
        "-0.1",
    )
    with pytest.raises(
        ValueError, match=r"quent_context.device_memory_poll_interval_s"
    ):
        ConfigOptions.from_polars_engine(pl.GPUEngine())


def test_resolve_quent_context_preserves_explicit_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "1")
    assert resolve_quent_context({}) is not None
    assert resolve_quent_context({"quent_context": None}) is None


def test_quent_output_root_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output_root = tmp_path / "quent"
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "1")
        m.setenv("CUDF_POLARS__EXECUTOR__QUENT_OUTPUT_ROOT", str(output_root))
        config = ConfigOptions.from_polars_engine(pl.GPUEngine())
        assert config.executor.quent_context is not None
        assert config.executor.quent_context.output_root == str(output_root)


def test_quent_context_from_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__QUENT_CONTEXT", "foo")
        engine = pl.GPUEngine()
        with pytest.raises(ValueError, match="Invalid value for quent_context: 'foo'"):
            ConfigOptions.from_polars_engine(engine)


def test_hash_streaming_executor() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"quent_context": cudf_polars.quent.QuentConfig()},
        )
    )
    assert hash(config.executor) == hash(config.executor)


def test_target_partition_from_env(
    monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE", "100")

        engine = pl.GPUEngine(executor="streaming")
        ConfigOptions.from_polars_engine(engine)  # no warning
        assert len(recwarn) == 0


def test_target_partition_defaults_to_device_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDF_POLARS__EXECUTOR__TARGET_PARTITION_SIZE", raising=False)
        m.setattr(cudf_polars.utils.config, "get_total_device_memory", lambda: 32 << 30)

        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.min_device_size == 32 << 30
        assert config.executor.target_partition_size == int((32 << 30) * 0.025)


def test_fallback_mode_default(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__FALLBACK_MODE", "silent")
        engine = pl.GPUEngine(executor="streaming")
        config = ConfigOptions.from_polars_engine(engine)
        assert config.executor.name == "streaming"
        assert config.executor.fallback_mode == "silent"

    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__FALLBACK_MODE", "foo")
        engine = pl.GPUEngine(executor="streaming")
        with pytest.raises(
            ValueError, match="'foo' is not a valid StreamingFallbackMode"
        ):
            ConfigOptions.from_polars_engine(engine)


@pytest.mark.parametrize(
    "option",
    [
        "chunked",
        "n_output_chunks",
        "chunk_read_limit",
        "pass_read_limit",
        "max_footer_samples",
        "max_row_group_samples",
        "prefetch_file_metadata",
        "use_hybrid_scan",
        "use_jit_filter",
    ],
)
def test_validate_parquet_options(option: str) -> None:
    with pytest.raises(TypeError, match=f"{option} must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                parquet_options={option: object()},
            )
        )


def test_use_hybrid_scan_requires_prefetch_file_metadata() -> None:
    with pytest.raises(
        ValueError, match="use_hybrid_scan requires prefetch_file_metadata"
    ):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                parquet_options={
                    "use_hybrid_scan": True,
                    "prefetch_file_metadata": False,
                },
            )
        )


def test_use_hybrid_scan_enables_prefetch_file_metadata_by_default() -> None:
    assert ParquetOptions(use_hybrid_scan=True).prefetch_file_metadata is True

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            parquet_options={"use_hybrid_scan": True},
        )
    )
    assert config.parquet_options.prefetch_file_metadata is True


def test_prefetch_file_metadata_default() -> None:
    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
    assert config.parquet_options.prefetch_file_metadata is False

    config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="in-memory"))
    assert config.parquet_options.prefetch_file_metadata is False

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming", parquet_options={"prefetch_file_metadata": True}
        )
    )
    assert config.parquet_options.prefetch_file_metadata is True


def test_parquet_options_object_passthrough() -> None:
    parquet_options = ParquetOptions(prefetch_file_metadata=False)
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(executor="streaming", parquet_options=parquet_options)
    )
    assert config.parquet_options is parquet_options


def test_parquet_options_object_default() -> None:
    parquet_options = ParquetOptions()
    assert parquet_options.prefetch_file_metadata is False

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(executor="in-memory", parquet_options=parquet_options)
    )
    assert config.parquet_options.prefetch_file_metadata is False

    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(executor="streaming", parquet_options=parquet_options)
    )
    assert config.parquet_options.prefetch_file_metadata is False


def test_parquet_options_default_dict_factory() -> None:
    parquet_options = ParquetOptions()
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(executor="streaming", parquet_options=parquet_options)
    )
    assert config.parquet_options.prefetch_file_metadata is False
    result = dataclasses.asdict(config, dict_factory=ConfigOptions.dict_factory)
    assert result["parquet_options"]["prefetch_file_metadata"] is False
    assert result["executor"]["max_concurrent_io_tasks"] == {"local": 2, "remote": 8}


def test_validate_raise_on_fail() -> None:
    with pytest.raises(TypeError, match="'raise_on_fail' must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(executor="streaming", raise_on_fail=cast("bool", object()))
        )


def test_validate_executor() -> None:
    with pytest.raises(ValueError, match="Unknown executor 'foo'"):
        ConfigOptions.from_polars_engine(pl.GPUEngine(executor="foo"))


def test_default_executor() -> None:
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.name == "streaming"


@pytest.mark.parametrize(
    "memory_resource, memory_resource_config",
    [
        (None, None),
        (
            None,
            MemoryResourceConfig(
                qualname="rmm.mr.CudaAsyncMemoryResource",
                options={"initial_pool_size": 123, "release_threshold": 456},
            ),
        ),
        (rmm.mr.CudaAsyncMemoryResource(initial_pool_size=100), None),
        # prioritize the concrete MR
        (
            rmm.mr.CudaAsyncMemoryResource(initial_pool_size=100),
            MemoryResourceConfig(qualname="rmm.mr.CudaMemoryResource"),
        ),
    ],
)
def test_memory_resource(memory_resource, memory_resource_config) -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            memory_resource=memory_resource,
            memory_resource_config=memory_resource_config,
        )
    )

    with set_memory_resource(
        memory_resource, memory_resource_config, config.executor
    ) as result:
        if memory_resource is None and memory_resource_config is None:
            # The default case: We make a new RMM MR, whose type depends on the GPU's features.

            assert isinstance(result, rmm.mr.CudaAsyncMemoryResource)

        elif memory_resource is None:
            # Configured through memory_resource_config
            assert isinstance(result, rmm.mr.CudaAsyncMemoryResource)
            assert config.memory_resource_config is not None
            assert (
                config.memory_resource_config.qualname
                == "rmm.mr.CudaAsyncMemoryResource"
            )
            assert config.memory_resource_config.options == {
                "initial_pool_size": 123,
                "release_threshold": 456,
            }
            assert isinstance(
                config.memory_resource_config.create_memory_resource(),
                rmm.mr.CudaAsyncMemoryResource,
            )

        elif memory_resource is not None:
            assert result is memory_resource
        else:  # pragma: no cover; Unreachable
            raise ValueError("Unreachable")


def test_memory_resource_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setenv(
            "CUDF_POLARS__MEMORY_RESOURCE_CONFIG__QUALNAME",
            "rmm.mr.CudaAsyncMemoryResource",
        )
        m.setenv(
            "CUDF_POLARS__MEMORY_RESOURCE_CONFIG__OPTIONS",
            '{"initial_pool_size": 123, "release_threshold": 456}',
        )
        engine = pl.GPUEngine()
        config = ConfigOptions.from_polars_engine(engine)
        assert config.memory_resource_config is not None
        assert (
            config.memory_resource_config.qualname == "rmm.mr.CudaAsyncMemoryResource"
        )
        assert config.memory_resource_config.options == {
            "initial_pool_size": 123,
            "release_threshold": 456,
        }


def test_ir_execution_context() -> None:
    context = IRExecutionContext()
    assert context.get_cuda_stream is get_cuda_stream
    context.get_cuda_stream()  # no exception


@pytest.mark.parametrize("value", [object(), True, False])
def test_validate_dynamic_planning(value: object) -> None:
    with pytest.raises(TypeError, match="sample_byte_count must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"dynamic_planning": {"sample_byte_count": value}},
            )
        )
    with pytest.raises(TypeError, match="infer_ordering must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"dynamic_planning": {"infer_ordering": object()}},
            )
        )


def test_dynamic_planning_sample_byte_count_min() -> None:
    with pytest.raises(ValueError, match="sample_byte_count must be at least 0"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"dynamic_planning": {"sample_byte_count": -1}},
            )
        )


def test_dynamic_planning_defaults() -> None:
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.name == "streaming"
    # Dynamic planning is enabled by default
    assert config.executor.dynamic_planning is not None
    assert (
        config.executor.dynamic_planning.sample_byte_count
        == config.executor.target_partition_size
    )
    assert config.executor.dynamic_planning.infer_ordering is True
    assert config.executor.join_filter_pushdown is None


def test_dynamic_planning_disabled_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Test that env var can disable dynamic planning
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING", "0")
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.name == "streaming"
    assert config.executor.dynamic_planning is None


def test_dynamic_planning_sample_byte_count_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING__SAMPLE_BYTE_COUNT", "3"
    )
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.name == "streaming"
    assert config.executor.dynamic_planning is not None
    assert config.executor.dynamic_planning.sample_byte_count == 3


def test_dynamic_planning_infer_ordering_from_options() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"dynamic_planning": {"infer_ordering": False}},
        )
    )
    assert config.executor.dynamic_planning is not None
    assert config.executor.dynamic_planning.infer_ordering is False


def test_dynamic_planning_infer_ordering_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING__INFER_ORDERING", "0")
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.dynamic_planning is not None
    assert config.executor.dynamic_planning.infer_ordering is False


def test_join_filter_pushdown_options_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN", "1")
    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN__THRESHOLD", "0.125"
    )
    monkeypatch.setenv(
        "CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN__BLOOM_FILTER_MAX_SIZE",
        "1024",
    )
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.join_filter_pushdown is not None
    assert config.executor.join_filter_pushdown.threshold == 0.125
    assert config.executor.join_filter_pushdown.bloom_filter_max_size == 1024


def test_join_filter_pushdown_disabled_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN", "0")
    config = ConfigOptions.from_polars_engine(pl.GPUEngine())
    assert config.executor.join_filter_pushdown is None


def test_validate_join_filter_pushdown_options() -> None:
    with pytest.raises(TypeError, match="threshold must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"join_filter_pushdown": {"threshold": "bad"}},
            )
        )
    with pytest.raises(ValueError, match="threshold must be between"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"join_filter_pushdown": {"threshold": 1.5}},
            )
        )
    with pytest.raises(TypeError, match="bloom_filter_max_size must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={
                    "join_filter_pushdown": {"bloom_filter_max_size": "bad"}
                },
            )
        )
    with pytest.raises(ValueError, match="bloom_filter_max_size must be"):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={
                    "join_filter_pushdown": {"bloom_filter_max_size": -1}
                },
            )
        )


def test_validate_join_filter_pushdown_type() -> None:
    with pytest.raises(
        TypeError,
        match="join_filter_pushdown must be a JoinFilterPushdownOptions instance",
    ):
        ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={"join_filter_pushdown": object()},
            )
        )


def test_join_filter_pushdown_from_instance() -> None:
    options = JoinFilterPushdownOptions(threshold=0.25, bloom_filter_max_size=1024)
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"join_filter_pushdown": options},
        )
    )
    assert config.executor.join_filter_pushdown is options


def test_join_filter_pushdown_disabled_from_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__JOIN_FILTER_PUSHDOWN", "1")
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"join_filter_pushdown": None},
        )
    )
    assert config.executor.join_filter_pushdown is None
    assert hash(config) == hash(config)


def test_dynamic_planning_from_instance() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"dynamic_planning": DynamicPlanningOptions()},
        )
    )
    assert config.executor.name == "streaming"
    assert config.executor.dynamic_planning is not None
    assert (
        config.executor.dynamic_planning.sample_byte_count
        == config.executor.target_partition_size
    )  # default


def test_parse_memory_resource_config() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            memory_resource_config={
                "qualname": "rmm.mr.CudaAsyncMemoryResource",
                "options": {
                    "initial_pool_size": 123,
                    "release_threshold": 456,
                },
            }
        )
    )
    assert isinstance(config.memory_resource_config, MemoryResourceConfig)
    assert config.memory_resource_config.qualname == "rmm.mr.CudaAsyncMemoryResource"


def test_memory_resource_config_raises() -> None:
    with pytest.raises(
        ValueError,
        match=r"MemoryResourceConfig.qualname 'foo' must be a fully qualified name to a class",
    ):
        MemoryResourceConfig(qualname="foo")


@pytest.mark.parametrize("options", [None, {}])
def test_memory_resource_config_hash(options) -> None:
    config = MemoryResourceConfig(qualname="rmm.mr.CudaMemoryResource", options=options)
    assert hash(config) == hash(config)


def test_num_py_executors_default() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
        )
    )
    assert config.executor.name == "streaming"
    assert config.executor.num_py_executors == 8


def test_num_py_executors_from_executor_options() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"num_py_executors": 4},
        )
    )
    assert config.executor.name == "streaming"
    assert config.executor.num_py_executors == 4


def test_num_py_executors_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__NUM_PY_EXECUTORS", "8")
        engine = pl.GPUEngine(executor="streaming")
        config = ConfigOptions.from_polars_engine(engine)
        assert config.executor.name == "streaming"
        assert config.executor.num_py_executors == 8


def test_kvikio_nthreads_default(monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", raising=False)
        m.delenv("KVIKIO_NTHREADS", raising=False)
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.kvikio_nthreads is None

    with monkeypatch.context() as m:
        m.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", raising=False)
        m.delenv("KVIKIO_NTHREADS", raising=False)
        m.setenv("KVIKIO_REMOTE_IO_BACKEND", "EASY_THREADPOOL")
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.kvikio_nthreads == 256


def test_kvikio_nthreads_default_easy_threadpool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", raising=False)
        m.delenv("KVIKIO_NTHREADS", raising=False)
        config = ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={
                    "kvikio_remote_io_backend": kvikio.RemoteIOBackend.EASY_THREADPOOL
                },
            )
        )
        assert config.executor.kvikio_nthreads == 256


def test_kvikio_nthreads_from_executor_options() -> None:
    config = ConfigOptions.from_polars_engine(
        pl.GPUEngine(
            executor="streaming",
            executor_options={"kvikio_nthreads": 128},
        )
    )
    assert config.executor.kvikio_nthreads == 128


def test_kvikio_nthreads_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", "64")
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.kvikio_nthreads == 64


def test_kvikio_nthreads_from_kvikio_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Under MULTI_POLL, KVIKIO_NTHREADS is still honored, but via kvikio's own
    # deferred default rather than cudf-polars resolving it to a concrete int.
    with monkeypatch.context() as m:
        m.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", raising=False)
        m.setenv("KVIKIO_NTHREADS", "32")
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.kvikio_nthreads is None

        config = ConfigOptions.from_polars_engine(
            pl.GPUEngine(
                executor="streaming",
                executor_options={
                    "kvikio_remote_io_backend": kvikio.RemoteIOBackend.EASY_THREADPOOL
                },
            )
        )
        assert config.executor.kvikio_nthreads == 32


def test_kvikio_nthreads_cudf_polars_env_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as m:
        m.setenv("CUDF_POLARS__EXECUTOR__KVIKIO_NTHREADS", "64")
        m.setenv("KVIKIO_NTHREADS", "32")
        config = ConfigOptions.from_polars_engine(pl.GPUEngine(executor="streaming"))
        assert config.executor.kvikio_nthreads == 64


@pytest.fixture
def kvikio_defaults_guard():
    """Snapshot and restore kvikio.defaults around a test.

    ``configure_kvikio`` mutates process-global kvikio defaults via
    ``kvikio.defaults.set``. Without restoring them, a test that calls
    ``configure_kvikio`` can leak settings into later tests. The properties
    to snapshot come from ``KVIKIO_CONFIGURABLE_PROPERTIES``, the list
    ``configure_kvikio`` itself draws from, so this fixture stays in sync
    with configure_kvikio without duplicating its property names.

    ``KVIKIO_REACTOR_POOL_PROPERTIES`` are restored separately and best-effort:
    kvikio permanently fixes them once the MULTI_POLL reactor pool has
    started (e.g. via another test's real remote I/O), and raises if asked to
    set them afterward even to their current value, so there is nothing to
    revert in that case.
    """
    original = {key: kvikio.defaults.get(key) for key in KVIKIO_CONFIGURABLE_PROPERTIES}
    yield
    kvikio.defaults.set(
        {
            key: value
            for key, value in original.items()
            if key not in KVIKIO_REACTOR_POOL_PROPERTIES
        }
    )
    # If another test already started the MULTI_POLL reactor pool, kvikio pins
    # these properties for good and this reset is a no-op that raises.
    for key in KVIKIO_REACTOR_POOL_PROPERTIES:
        with contextlib.suppress(RuntimeError):
            kvikio.defaults.set(key, original[key])


def test_configure_kvikio_sets_backend_and_threads(
    monkeypatch: pytest.MonkeyPatch,
    kvikio_defaults_guard: None,
) -> None:
    monkeypatch.delenv("KVIKIO_NTHREADS", raising=False)
    configure_kvikio(42, remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL)
    assert kvikio.defaults.get("num_threads") == 42
    assert (
        kvikio.defaults.get("remote_io_backend")
        == kvikio.RemoteIOBackend.EASY_THREADPOOL
    )


def test_configure_kvikio_multi_poll_defaults(
    monkeypatch: pytest.MonkeyPatch,
    kvikio_defaults_guard: None,
) -> None:
    monkeypatch.delenv("KVIKIO_NTHREADS", raising=False)
    calls = []
    original_set = kvikio.defaults.set
    original_reactor_settings = {
        key: kvikio.defaults.get(key) for key in KVIKIO_REACTOR_POOL_PROPERTIES
    }

    def record_set(*args):
        calls.append(args)
        return original_set(*args)

    monkeypatch.setattr(kvikio.defaults, "set", record_set)
    configure_kvikio(42)
    reactor_settings = {
        "remote_io_num_reactors": 24,
        "remote_io_max_concurrent_requests": 256,
    }
    assert all(
        not (
            len(args) == 1
            and isinstance(args[0], dict)
            and KVIKIO_REACTOR_POOL_PROPERTIES.intersection(args[0])
        )
        for args in calls
    )
    for key, value in reactor_settings.items():
        if original_reactor_settings[key] != value:
            assert (key, value) in calls
    assert kvikio.defaults.get("remote_io_backend") == kvikio.RemoteIOBackend.MULTI_POLL
    assert kvikio.defaults.get("remote_io_num_reactors") == 24
    assert kvikio.defaults.get("remote_io_max_concurrent_requests") == 256
    assert kvikio.defaults.get("bounce_buffer_size") == 16 * 1024 * 1024
    assert kvikio.defaults.get("task_size") == 16 * 1024 * 1024


def test_configure_kvikio_multi_poll_does_not_reset_reactor_settings(
    monkeypatch: pytest.MonkeyPatch,
    kvikio_defaults_guard: None,
) -> None:
    configure_kvikio(42)

    calls = []
    original_set = kvikio.defaults.set

    def record_set(*args):
        calls.append(args)
        return original_set(*args)

    monkeypatch.setattr(kvikio.defaults, "set", record_set)
    configure_kvikio(42)

    assert all(
        not (len(args) == 2 and args[0] in KVIKIO_REACTOR_POOL_PROPERTIES)
        for args in calls
    )


def test_configure_kvikio_easy_threadpool_task_size_default(
    monkeypatch: pytest.MonkeyPatch,
    kvikio_defaults_guard: None,
) -> None:
    monkeypatch.delenv("KVIKIO_NTHREADS", raising=False)
    monkeypatch.delenv("KVIKIO_TASK_SIZE", raising=False)
    configure_kvikio(42, remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL)
    assert kvikio.defaults.get("task_size") == 64 * 1024 * 1024
    assert kvikio.defaults.get("num_threads") == 42


def test_configure_kvikio_easy_threadpool_resolves_default_threads(
    monkeypatch: pytest.MonkeyPatch,
    kvikio_defaults_guard: None,
) -> None:
    monkeypatch.delenv("KVIKIO_NTHREADS", raising=False)
    monkeypatch.setattr(
        cudf_polars.utils.config.pylibcudf.utils, "_set_up_kvikio", lambda _: None
    )
    configure_kvikio(None, remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL)
    assert kvikio.defaults.get("num_threads") == 256


def test_resolve_kvikio_bounce_buffer_bytes_backend_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KVIKIO_BOUNCE_BUFFER_SIZE", raising=False)
    monkeypatch.delenv(
        "CUDF_POLARS__EXECUTOR__KVIKIO_BOUNCE_BUFFER_BYTES", raising=False
    )

    # Not backend-specific: the default is the same regardless of backend.
    assert resolve_kvikio_bounce_buffer_bytes({}) == 16 * 1024 * 1024
    assert (
        resolve_kvikio_bounce_buffer_bytes({"kvikio_bounce_buffer_bytes": 123}) == 123
    )


def test_resolve_kvikio_task_size_defaults_by_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KVIKIO_TASK_SIZE", raising=False)
    monkeypatch.delenv("CUDF_POLARS__EXECUTOR__KVIKIO_TASK_SIZE", raising=False)

    assert (
        resolve_kvikio_task_size(
            {}, remote_io_backend=kvikio.RemoteIOBackend.MULTI_POLL
        )
        == 16 * 1024 * 1024
    )
    assert (
        resolve_kvikio_task_size(
            {}, remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL
        )
        == 64 * 1024 * 1024
    )
    # An explicit executor_options override wins regardless of backend.
    assert (
        resolve_kvikio_task_size(
            {"kvikio_task_size": 123},
            remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL,
        )
        == 123
    )


def test_streaming_executor_kvikio_task_size_follows_explicit_backend() -> None:
    easy = StreamingExecutor(
        cluster=Cluster.DEFAULT_SINGLETON,
        kvikio_remote_io_backend=kvikio.RemoteIOBackend.EASY_THREADPOOL,
    )
    assert easy.kvikio_task_size == 64 * 1024 * 1024

    multi = StreamingExecutor(
        cluster=Cluster.DEFAULT_SINGLETON,
        kvikio_remote_io_backend=kvikio.RemoteIOBackend.MULTI_POLL,
    )
    assert multi.kvikio_task_size == 16 * 1024 * 1024


def test_dask_sink_to_directory_false_raises() -> None:
    with pytest.raises(
        ValueError, match="The dask cluster requires sink_to_directory=True"
    ):
        StreamingExecutor(cluster=Cluster.DASK, sink_to_directory=False)


def test_in_memory_executor_drop_unserializable() -> None:
    executor = InMemoryExecutor()
    assert executor.drop_unserializable() is executor
