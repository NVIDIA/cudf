# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Dask execution mode."""

from __future__ import annotations

import functools
import logging
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

import polars as pl
from polars.testing import assert_frame_equal

from rapidsmpf.bootstrap import is_running_with_rrun

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.testing.asserts import assert_gpu_result_equal
from cudf_polars.utils.config import DaskContext

# try/except instead of pytest.importorskip so mypy can use distributed for type checking
try:
    import distributed
except ImportError:
    pytest.skip("distributed not installed", allow_module_level=True)

from cudf_polars.engine.dask import DaskEngine, _shutdown_dask

if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = [
    pytest.mark.skipif(
        is_running_with_rrun(),
        reason="DaskEngine must not be created from within an rrun cluster",
    ),
]


@pytest.fixture(scope="module")
def dask_client() -> Iterator[distributed.Client]:
    # Use for DaskEngine constructor tests to avoid re-creating the cluster
    # Otherwise, use session-scoped DaskEngine in conftest
    # disabled dashboard for faster startup.
    with (
        distributed.LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            dashboard_address=None,
            silence_logs=logging.WARNING,
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        yield client


def test_shutdown_dask_runs_all_steps_in_order() -> None:
    """A failed cleanup step must not prevent later resources from closing."""
    events: list[str] = []

    def run(func: Any) -> None:
        events.append(func.func.__name__)

    client = SimpleNamespace(run=run)

    def quent_close() -> None:
        events.append("quent")
        raise RuntimeError("Quent close failed")

    owned_client = SimpleNamespace(close=lambda: events.append("client"))
    owned_cluster = SimpleNamespace(close=lambda: events.append("cluster"))
    with pytest.raises(ExceptionGroup, match="Dask engine shutdown failed"):
        _shutdown_dask(
            cast("Any", client),
            "test",
            quent_close,
            cast("Any", owned_client),
            cast("Any", owned_cluster),
        )

    assert events == [
        "quent",
        "_teardown_worker",
        "client",
        "cluster",
    ]


# ---------------------------------------------------------------------------
# GPU tests — reuse the session-scoped Dask cluster from conftest
# ---------------------------------------------------------------------------


def test_from_options(dask_client: distributed.Client) -> None:
    """DaskEngine.from_options with default StreamingOptions creates a valid engine."""
    opts = StreamingOptions(fallback_mode="silent")
    with DaskEngine.from_options(opts, dask_client=dask_client) as engine:
        assert engine.nranks >= 1


def test_yields_engine(dask_engine: DaskEngine) -> None:
    """DaskEngine creates a GPUEngine and forwards scheduler options."""
    assert isinstance(dask_engine, pl.GPUEngine)
    assert dask_engine.nranks >= 1
    cluster = dask_engine._dask_ctx.owned_cluster
    assert cluster is not None
    assert cluster.scheduler_spec is not None
    assert cluster.scheduler_spec["options"]["dashboard"] is False


def test_executor_options_forwarded(dask_engine: DaskEngine) -> None:
    """Reserved executor_options keys are injected into the engine config."""
    opts = dask_engine.config["executor_options"]
    assert opts["cluster"] == "dask"
    assert isinstance(opts["dask_context"], DaskContext)


def test_gather_cluster_info(dask_engine: DaskEngine) -> None:
    """gather_cluster_info returns one ClusterInfo per rank with expected fields."""
    infos = dask_engine.gather_cluster_info()
    assert len(infos) == dask_engine.nranks
    for info in infos:
        assert isinstance(info.pid, int)
        assert isinstance(info.hostname, str)
    # Each worker runs in its own process.
    assert len({info.pid for info in infos}) == dask_engine.nranks


def test_worker_host_memory_limit(dask_engine: DaskEngine) -> None:
    """Memory limit is respected."""
    scheduler_info = dask_engine._dask_ctx.client.scheduler_info(n_workers=-1)
    worker = next(iter(scheduler_info["workers"].values()))
    assert worker["memory_limit"] == distributed.system.MEMORY_LIMIT


def test_from_options_creates_engine(dask_client: distributed.Client) -> None:
    """DaskEngine.from_options produces a working engine and runs a query."""
    opts = StreamingOptions(max_rows_per_partition=10, fallback_mode="silent")
    with DaskEngine.from_options(opts, dask_client=dask_client) as eng:
        assert isinstance(eng, pl.GPUEngine)
        assert eng.nranks >= 1
        lf = pl.LazyFrame({"a": [1, 2, 3]})
        assert_gpu_result_equal(lf, engine=eng, check_row_order=False)


def test_run(dask_engine: DaskEngine) -> None:
    result = dask_engine._run(os.getpid)
    assert len(set(result)) == dask_engine.nranks


@pytest.fixture(scope="module")
def two_rank_engine() -> Iterator[DaskEngine]:
    """Engine on two workers sharing a GPU, for failures on one rank."""
    # https://github.com/NVIDIA/cudf/issues/21960
    with (
        distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            dashboard_address=None,
            silence_logs=logging.WARNING,
        ) as cluster,
        distributed.Client(cluster) as client,
        DaskEngine.from_options(
            StreamingOptions(raise_on_fail=True, allow_gpu_sharing=True),
            dask_client=client,
        ) as engine,
    ):
        yield engine


def _abort_on_one_worker(engine: DaskEngine) -> None:
    """Abort the communicator on one worker, as a failed operation does."""

    def abort(*, uid: str, dask_worker: distributed.Worker) -> None:
        getattr(dask_worker, f"_cudf_polars_mp_context_{uid}").comm.abort("failure")

    client = engine._dask_ctx.client
    worker = next(iter(client.scheduler_info(n_workers=-1)["workers"]))
    client.run(
        functools.partial(abort, uid=engine._dask_ctx.rapidsmpf_id), workers=[worker]
    )


_QUERY = pl.LazyFrame({"a": [1, 2, 1, 3], "b": [1, 2, 3, 4]}).group_by("a").sum()


def test_query_after_aborted_communicator(two_rank_engine: DaskEngine) -> None:
    """A query that fails on an aborted communicator must not fail the next ones."""
    _abort_on_one_worker(two_rank_engine)
    with pytest.raises(Exception, match="communicator aborted"):
        _QUERY.collect(engine=two_rank_engine)
    assert_gpu_result_equal(_QUERY, engine=two_rank_engine, check_row_order=False)


def test_query_after_failure_during_evaluation(two_rank_engine: DaskEngine) -> None:
    """A rank that raises mid-query must not leave the other ranks waiting for it."""

    def inject_failure(*, dask_worker: distributed.Worker) -> None:
        import cudf_polars.engine.core as core

        def collect_statistics(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("injected failure")

        dask_worker._collect_statistics = core.collect_statistics
        core.collect_statistics = collect_statistics

    def restore(*, dask_worker: distributed.Worker) -> None:
        import cudf_polars.engine.core as core

        core.collect_statistics = dask_worker._collect_statistics

    client = two_rank_engine._dask_ctx.client
    # Only rank 0 collects statistics; rank 1 waits for them in an allgather.
    client.run(inject_failure)
    try:
        with pytest.raises(Exception, match="injected failure"):
            _QUERY.collect(engine=two_rank_engine)
    finally:
        client.run(restore)
    assert_gpu_result_equal(_QUERY, engine=two_rank_engine, check_row_order=False)


def test_persisted_result_survives_recovery(two_rank_engine: DaskEngine) -> None:
    """Replacing the communicator keeps the ranks, and so the persisted results."""
    lf = pl.LazyFrame({"a": [1, 2, 3, 4]})
    result = two_rank_engine.execute(lf)
    _abort_on_one_worker(two_rank_engine)
    with pytest.raises(Exception, match="communicator aborted"):
        _QUERY.collect(engine=two_rank_engine)
    assert_frame_equal(
        result.lazy().collect(engine=two_rank_engine),
        lf.collect(),
        check_row_order=False,
    )


@pytest.fixture(scope="module")
def reset_engine(dask_client: distributed.Client) -> Iterator[DaskEngine]:
    """Module-scoped engine for reset tests — independent of ``dask_engine``.

    These tests exercise :meth:`DaskEngine._reset` (which mutates the
    engine in-place). A dedicated fixture keeps those mutations from
    leaking into the conftest-shared ``dask_engine``.

    Note: Do not use this fixture if you call _reset with a new dask_client.
    """
    with DaskEngine(
        executor_options={"max_rows_per_partition": 10},
        engine_options={"allow_gpu_sharing": True},
        dask_client=dask_client,
    ) as e:
        yield e


def test_reset_keeps_workers_alive(reset_engine: DaskEngine) -> None:
    """``_reset`` must not respawn dask workers."""
    workers_before = sorted(
        reset_engine._dask_ctx.client.scheduler_info(n_workers=-1)["workers"]
    )
    pids_before = sorted(reset_engine._run(os.getpid))

    reset_engine._reset(executor_options={"max_rows_per_partition": 7})

    workers_after = sorted(
        reset_engine._dask_ctx.client.scheduler_info(n_workers=-1)["workers"]
    )
    pids_after = sorted(reset_engine._run(os.getpid))

    assert reset_engine._allow_gpu_sharing is True
    # Same worker addresses …
    assert workers_before == workers_after
    # … and the workers are running in the same OS processes.
    assert pids_before == pids_after


def test_reset_updates_executor_options(reset_engine: DaskEngine) -> None:
    """``_reset`` updates the polars-layer config to the new options."""
    reset_engine._reset(executor_options={"max_rows_per_partition": 42})

    opts = reset_engine.config["executor_options"]
    assert opts["max_rows_per_partition"] == 42
    # Reserved keys are still injected by ``_reset``.
    assert opts["cluster"] == "dask"
    assert isinstance(opts["dask_context"], DaskContext)


def test_reset_rejected_options_leave_engine_unchanged(
    reset_engine: DaskEngine, clean_rapidsmpf_env: pytest.MonkeyPatch
) -> None:
    """A ``_reset`` that rejects the rapidsmpf options changes nothing."""
    config_before = dict(reset_engine.config)
    options_before = reset_engine.rapidsmpf_options.get_strings()
    clean_rapidsmpf_env.setenv("RAPIDSMPF_NOT_A_REAL_OPTION", "x")
    clean_rapidsmpf_env.setenv("CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE", "raise")

    with pytest.raises(ValueError, match="RAPIDSMPF_NOT_A_REAL_OPTION"):
        reset_engine._reset(engine_options={"allow_gpu_sharing": False})

    assert reset_engine._allow_gpu_sharing is True
    assert reset_engine.config == config_before
    assert reset_engine.rapidsmpf_options.get_strings() == options_before


def test_reset_collects_after_options_change(reset_engine: DaskEngine) -> None:
    """The engine still drives a real query after ``_reset``."""
    reset_engine._reset(executor_options={"max_rows_per_partition": 3})
    assert_gpu_result_equal(
        pl.LazyFrame({"a": [1, 2, 3, 4, 5]}),
        engine=reset_engine,
        check_row_order=False,
    )


def test_reset_after_shutdown_raises(dask_client: distributed.Client) -> None:
    """``shutdown`` is idempotent; ``_reset`` after shutdown raises every time."""
    engine = DaskEngine(
        dask_client=dask_client,
        executor_options={"max_rows_per_partition": 10},
    )
    engine.shutdown()
    engine.shutdown()  # idempotent
    with pytest.raises(RuntimeError, match="shut-down"):
        engine._reset()
    with pytest.raises(RuntimeError, match="shut-down"):
        engine._reset()  # still raises on a second attempt
    engine.shutdown()  # still safe after a failed _reset


def test_reset_rejects_construction_time_executor_options(
    reset_engine: DaskEngine,
) -> None:
    """``_reset`` rejects ``executor_options`` keys read at worker setup."""
    with pytest.raises(ValueError, match="num_py_executors"):
        reset_engine._reset(executor_options={"num_py_executors": 4})


def test_reset_rejects_construction_time_engine_options(
    reset_engine: DaskEngine,
) -> None:
    """``_reset`` rejects ``engine_options`` keys read at worker setup."""
    from cudf_polars.engine.hardware_binding import (
        HardwareBindingPolicy,
    )

    with pytest.raises(ValueError, match="hardware_binding"):
        reset_engine._reset(
            engine_options={
                "hardware_binding": HardwareBindingPolicy(enabled=False),
            },
        )
    with pytest.raises(ValueError, match="memory_resource_config"):
        reset_engine._reset(engine_options={"memory_resource_config": None})
