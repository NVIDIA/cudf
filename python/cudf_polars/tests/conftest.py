# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import concurrent.futures
import logging
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl

from rapidsmpf.bootstrap import get_nranks, is_running_with_rrun

from cudf_polars.testing.engine_utils import (
    ALL_ENGINE_FIXTURE_PARAMS,
    STREAMING_ENGINE_FIXTURE_PARAMS,
    EngineFixtureParam,
    configure_streaming_engine,
    create_streaming_options,
    merge_streaming_options,
)
from cudf_polars.utils.config import MemoryResourceConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from cudf_polars.engine.core import StreamingEngine
    from cudf_polars.engine.dask import DaskEngine
    from cudf_polars.engine.options import StreamingOptions
    from cudf_polars.engine.ray import RayEngine
    from cudf_polars.engine.spmd import SPMDEngine


# Keep unused pool memory from accumulating in long-lived test engines
# if multiple engines are created in the same test worker process.
_TEST_MEMORY_RESOURCE_CONFIG = MemoryResourceConfig(
    qualname="rmm.mr.CudaAsyncMemoryResource",
    options={"release_threshold": 256 * 1024**2},
)


@pytest.fixture(scope="session")
def ray_num_ranks() -> int:
    """
    Number of ranks for multi-rank streaming engines that share one GPU
    (currently ``RayEngine``). Single-GPU dev hosts and CI runners require
    ``allow_gpu_sharing=True`` to oversubscribe one device across actors.
    """
    return 2


@pytest.fixture(scope="session")
def ray_init_options(ray_num_ranks: int) -> dict[str, Any]:
    """
    Keyword arguments forwarded to ``ray.init`` for the test Ray cluster.

    When using this fixture, a ``RayEngine`` must be constructed with:
    - ``num_ranks`` set
    - ``engine_options={"allow_gpu_sharing": True}``

    This is required because the cluster is configured with ``num_gpus=0``,
    so Ray does not autodetect or track GPU resources.
    """
    return {
        "num_cpus": ray_num_ranks,
        "num_gpus": 0,
        "include_dashboard": False,
        "object_store_memory": 256 * 1024 * 1024,  # 256 MB
    }


@pytest.fixture(params=[False, True], ids=["no_nulls", "nulls"], scope="session")
def with_nulls(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(params=["ms", "us", "ns"], scope="session")
def time_unit(request: pytest.FixtureRequest) -> str:
    """Time units of polars ``Datetime`` and ``Duration`` types."""
    return request.param


@pytest.fixture(autouse=True)
def _skip_unless_spmd(request: pytest.FixtureRequest) -> None:
    """Skip tests in SPMD multi-rank mode unless marked with ``pytest.mark.spmd``."""
    if (
        is_running_with_rrun()
        and get_nranks() > 1
        and not request.node.get_closest_marker("spmd")
    ):
        pytest.skip("skip: SPMD nranks > 1 (mark with pytest.mark.spmd to run)")


@pytest.fixture(scope="session", autouse=True)
def _configure_dask() -> Generator[None, None, None]:
    """Apply test-suite-wide Dask configuration."""
    # workaround https://github.com/dask/distributed/issues/9374
    try:
        import dask
    except ImportError:
        yield
        return

    with dask.config.set({"distributed.client.scheduler-info-interval": "60s"}):
        yield


@pytest.fixture(scope="session")
def _engine_param(request: pytest.FixtureRequest) -> EngineFixtureParam:
    """Decoded engine variant selected by pytest parametrization.

    :func:`pytest_generate_tests` inspects all tests and then filters those
    with ``_engine_param`` in their fixture list according to the public
    engine fixture being used. For example, if a given test requests the
    :func:`spmd_engine` fixture then its underlying ``_engine_param`` is
    rebound to only loop over spmd engines for that test.
    """
    return EngineFixtureParam(full_name=request.param)


def _filter_dask_failed_logs() -> None:
    # Dask distributed logs a "Run Failed" traceback on the worker, seen in CI when
    # enabling --capture=sys, before returning the same exception to ``Client.run``
    # https://github.com/dask/distributed/blob/2026.11.0/distributed/worker.py#L3023-L3029
    logging.getLogger("distributed.worker").addFilter(
        lambda record: (
            not (isinstance(record.msg, str) and record.msg.startswith("Run Failed"))
        )
    )


@pytest.fixture(scope="session")
def _shared_dask_engine() -> Generator[DaskEngine, None, None]:
    from cudf_polars.engine.dask import DaskEngine

    with DaskEngine(
        scheduler_options={
            "cls": "distributed.Scheduler",
            "options": {"dashboard": False},
        },
        engine_options={
            "allow_gpu_sharing": True,
            "memory_resource_config": _TEST_MEMORY_RESOURCE_CONFIG,
        },
    ) as engine:
        engine._dask_ctx.client.run(_filter_dask_failed_logs)
        yield engine


@pytest.fixture(scope="session")
def _shared_ray_engine(
    ray_num_ranks: int, ray_init_options: dict[str, Any]
) -> Generator[RayEngine, None, None]:
    pytest.importorskip("ray")
    from cudf_polars.engine.ray import RayEngine

    # Specify the rank count because the local Ray runtime advertises zero GPUs.
    with RayEngine(
        num_ranks=ray_num_ranks,
        engine_options={
            "allow_gpu_sharing": True,
            "memory_resource_config": _TEST_MEMORY_RESOURCE_CONFIG,
        },
        ray_init_options=ray_init_options,
    ) as engine:
        yield engine


@pytest.fixture(scope="session")
def _unconfigured_engine(
    _engine_param: EngineFixtureParam,
    request: pytest.FixtureRequest,
) -> Generator[tuple[pl.GPUEngine, StreamingOptions | None], None, None]:
    """Select a base engine and the options its public fixture applies before use."""
    backend = _engine_param.engine_name
    if backend == "in-memory":
        yield pl.GPUEngine(executor="in-memory", raise_on_fail=True), None
        return

    options = create_streaming_options(_engine_param.blocksize_mode)
    if backend in ("dask", "ray"):
        if is_running_with_rrun():
            pytest.skip(
                f"{backend} engine cannot be constructed inside an rrun cluster"
            )
        # Pytest caches only one value of a parametrized fixture at a time.
        # Lazily request an independent fixture that survives backend switches.
        yield request.getfixturevalue(f"_shared_{backend}_engine"), options
    elif backend == "spmd":
        from cudf_polars.engine.spmd import SPMDEngine

        with SPMDEngine(
            engine_options={"memory_resource_config": _TEST_MEMORY_RESOURCE_CONFIG}
        ) as engine:
            yield engine, options
    else:  # pragma: no cover
        raise ValueError(f"Unknown streaming engine: {backend!r}")


@pytest.fixture
def spmd_engine(
    _unconfigured_engine: tuple[SPMDEngine, StreamingOptions],
) -> SPMDEngine:
    """Return the shared configured :class:`SPMDEngine`."""
    engine, options = _unconfigured_engine
    return configure_streaming_engine(engine, options)


@pytest.fixture
def spmd_engine_factory(
    _unconfigured_engine: tuple[SPMDEngine, StreamingOptions],
) -> Callable[[StreamingOptions], SPMDEngine]:
    """
    Return a function that, when called, produces a :class:`SPMDEngine`.

    Parameters
    ----------
    _unconfigured_engine
        Session-scoped engine selected by pytest parametrization.

    Returns
    -------
    Factory function that returns the shared :class:`SPMDEngine` when
    provided with :class:`StreamingOptions`.

    Notes
    -----
    Use this in place of :func:`streaming_engine_factory` for tests that
    must run on SPMD only.
    """
    engine, base = _unconfigured_engine

    def factory(options: StreamingOptions) -> SPMDEngine:
        return configure_streaming_engine(
            engine,
            merge_streaming_options(base, options),
        )

    return factory


@pytest.fixture
def ray_engine(
    _unconfigured_engine: tuple[RayEngine, StreamingOptions],
) -> RayEngine:
    """Return the shared configured :class:`RayEngine`."""
    engine, options = _unconfigured_engine
    return configure_streaming_engine(engine, options)


@pytest.fixture
def ray_engine_for_rank_count(
    ray_engine: RayEngine, request: pytest.FixtureRequest
) -> Generator[RayEngine, None, None]:
    ranks = request.param
    if ranks == ray_engine.nranks:
        # Borrow the shared engine when its actors already have the right rank count.
        yield ray_engine
        return

    from cudf_polars.engine.ray import RayEngine

    # Rank count is fixed at actor creation. Parametrizing the shared fixture
    # would tear down its Ray cluster every time the rank count changes.
    # The ray_engine dependency starts Ray first, so this temporary engine
    # owns only its actors. Its teardown leaves the shared cluster running
    # and saves a cluster restart for later tests on this pytest worker.
    with RayEngine(
        num_ranks=ranks,
        engine_options={
            "allow_gpu_sharing": True,
            "memory_resource_config": _TEST_MEMORY_RESOURCE_CONFIG,
        },
    ) as engine:
        yield engine


@pytest.fixture
def dask_engine(
    _unconfigured_engine: tuple[DaskEngine, StreamingOptions],
) -> DaskEngine:
    """Return the shared configured :class:`DaskEngine`."""
    engine, options = _unconfigured_engine
    return configure_streaming_engine(engine, options)


@pytest.fixture
def streaming_engine_factory(
    _unconfigured_engine: tuple[StreamingEngine, StreamingOptions],
) -> Callable[[StreamingOptions], StreamingEngine]:
    """
    Return a function that, when called, produces a :class:`StreamingEngine`.

    Parameters
    ----------
    _unconfigured_engine
        Session-scoped engine selected by pytest parametrization.

    Returns
    -------
    Factory function that returns the shared :class:`StreamingEngine` when
    provided with :class:`StreamingOptions`.
    """
    engine, base = _unconfigured_engine

    def factory(options: StreamingOptions) -> StreamingEngine:
        return configure_streaming_engine(
            engine,
            merge_streaming_options(base, options),
        )

    return factory


@pytest.fixture
def streaming_engine(
    _unconfigured_engine: tuple[StreamingEngine, StreamingOptions],
) -> StreamingEngine:
    """
    Return the shared configured :class:`StreamingEngine`.

    Inherits the parametrization of ``_unconfigured_engine``, so
    tests using this fixture run once per ``(backend, blocksize_mode)``
    combination.

    Parameters
    ----------
    _unconfigured_engine
        Session-scoped engine selected by pytest parametrization.

    Returns
    -------
    A streaming engine configured with the parametrized baseline.
    """
    engine, options = _unconfigured_engine
    return configure_streaming_engine(engine, options)


@pytest.fixture
def engine(
    _unconfigured_engine: tuple[pl.GPUEngine, StreamingOptions | None],
) -> pl.GPUEngine:
    """
    Return a :class:`polars.GPUEngine` for each engine variant under test.

    Every variant is configured with ``raise_on_fail=True``, so an unsupported
    GPU path raises instead of silently falling back to the CPU engine.

    Parameters
    ----------
    _unconfigured_engine
        Session-scoped engine selected by pytest parametrization.

    Returns
    -------
    Engine instance matching the parametrized variant.

    Notes
    -----
    For tests that require a :class:`StreamingEngine` only, use the
    :func:`streaming_engine` fixture instead.
    """
    engine, options = _unconfigured_engine
    if options is None:
        return engine
    from cudf_polars.engine.core import StreamingEngine

    assert isinstance(engine, StreamingEngine)
    return configure_streaming_engine(engine, options)


@pytest.fixture
def in_memory_engine() -> pl.GPUEngine:
    """
    Return an in-memory :class:`polars.GPUEngine` with ``raise_on_fail=True``.

    Use this for tests that intentionally exercise in-memory-only behavior
    instead of the parametrized engine matrix, but generally prefer the ``engine``
    fixture instead.
    """
    return pl.GPUEngine(executor="in-memory", raise_on_fail=True)


@pytest.fixture
def timeout_seconds() -> int:
    """
    Conservative timeout for APIs that accept a timeout parameter.
    """
    return 30


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--iterations",
        type=int,
        default=1,
        help="Number of times to collect each TPC query result and validate it.",
    )


@pytest.fixture(scope="session")
def tpc_iterations(request: pytest.FixtureRequest) -> int:
    iterations = request.config.getoption("--iterations")
    if iterations < 1:
        raise pytest.UsageError("--iterations must be >= 1")
    return iterations


def pytest_configure(config: pytest.Config):
    config.addinivalue_line(
        "markers",
        "skip_on_streaming_engine(reason, *, engine=None): skip the test for "
        'streaming ``engine`` variants (e.g. ``"spmd"``, ``"spmd-small"``, '
        '``"dask"``, ``"ray"``) while still allowing the in-memory variant to run.',
    )
    config.addinivalue_line(
        "markers",
        "engine_params(params): run an engine-fixture test only for the "
        "listed engine parameter ids.",
    )

    # Ray's internal subprocess management leaks `/dev/null` file handles, and
    # distributed's shutdown leaves unclosed sockets. Under Python 3.14 +
    # pytest 9, these surface as unraisable `ResourceWarning`s and, combined
    # with `filterwarnings = ["error", ...]` in pyproject.toml, fail
    # otherwise-unrelated tests when the GC finalizer happens to fire during
    # them. With `pytest-xdist --dist=worksteal`, the leak can land in any
    # test that shares a worker with a ray/dask test, so the suppression must
    # apply globally rather than per-module.
    config.addinivalue_line("filterwarnings", "ignore::ResourceWarning")
    # https://github.com/open-telemetry/opentelemetry-python/issues/5231 (used by Ray)
    config.addinivalue_line("filterwarnings", "ignore::DeprecationWarning")


def pytest_generate_tests(metafunc: pytest.Metafunc):
    """Parametrize the shared engine fixture without cartesian products."""
    fixtures = set(metafunc.fixturenames)
    if "_engine_param" not in fixtures:
        return

    if "spmd_engine" in fixtures or "spmd_engine_factory" in fixtures:
        engines = ["spmd"]
    elif "ray_engine" in fixtures:
        engines = ["ray"]
    elif "dask_engine" in fixtures:
        engines = ["dask"]
    elif "streaming_engine" in fixtures or "streaming_engine_factory" in fixtures:
        engines = STREAMING_ENGINE_FIXTURE_PARAMS
    elif "engine" in fixtures:
        engines = ALL_ENGINE_FIXTURE_PARAMS
    else:
        raise AssertionError("Unknown engine fixture")

    marker = metafunc.definition.get_closest_marker("engine_params")
    if marker is not None:
        # Selectors must not opt unavailable backends back into the fixture.
        engines = [engine for engine in engines if engine in marker.args[0]]

    if not engines:
        # Empty parameter sets are collection errors in this suite.
        metafunc.parametrize(
            "_engine_param",
            [pytest.param(None, marks=pytest.mark.skip(reason="No available engines"))],
            indirect=True,
            ids=["unavailable"],
            scope="session",
        )
        return

    metafunc.parametrize(
        "_engine_param",
        engines,
        indirect=True,
        ids=engines,
        scope="session",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    session: pytest.Session, config: pytest.Config, items: list[pytest.Item]
):
    """
    Apply ``skip_on_streaming_engine`` markers and group tests by engine.

    Notes
    -----
    ``_engine_param`` is parametrized with a different list of engines
    depending on the public engine fixture a test requests (see
    :func:`pytest_generate_tests`), so the same engine (e.g. ``"ray"``) has a
    different param index in different tests. Pytest's own reordering keys on
    that index and therefore does not group them. Sorting by engine ID
    (stable, and running last to override pytest's reordering) avoids
    unnecessary backend switches. Ray and Dask also have independent
    session fixtures because xdist can move tests between workers.
    """
    engine_order = {name: i for i, name in enumerate(ALL_ENGINE_FIXTURE_PARAMS)}

    def engine_key(item: pytest.Item) -> int:
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            return -1
        return engine_order.get(callspec.params.get("_engine_param"), -1)

    items.sort(key=engine_key)

    for item in items:
        marker = item.get_closest_marker("skip_on_streaming_engine")
        if marker is None:
            continue
        callspec = getattr(item, "callspec", None)
        if callspec is None:
            continue
        engine_param = callspec.params.get("_engine_param")
        if engine_param is None or engine_param == "in-memory":
            continue
        engine_filter = marker.kwargs.get("engine")
        if engine_filter is not None:
            if isinstance(engine_filter, str):
                engine_filter = (engine_filter,)
            # Strip the ``-small`` suffix so ``"spmd-small"`` matches
            # ``engine=("spmd",)``.
            engine_name = engine_param.removesuffix("-small")
            if engine_name not in engine_filter:
                continue
        reason = (
            marker.args[0]
            if marker.args
            else marker.kwargs.get("reason", "unsupported on streaming engine")
        )
        item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(scope="module")
def parquet_stats_executor() -> concurrent.futures.ThreadPoolExecutor:  # type: ignore[misc]
    """A thread pool to use for cudf-polars status collection."""
    with concurrent.futures.ThreadPoolExecutor() as executor:
        yield executor
