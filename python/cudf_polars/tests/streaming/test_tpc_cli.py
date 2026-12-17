# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for the TPC benchmark CLI argument parsing."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, Literal
from unittest.mock import Mock

import pytest

import polars as pl

if TYPE_CHECKING:
    from pathlib import Path

from cudf_polars.streaming.benchmarks import utils
from cudf_polars.streaming.benchmarks.pdsds import PDSDSPolarsQueries
from cudf_polars.streaming.benchmarks.pdsh import PDSHQueries
from cudf_polars.streaming.benchmarks.utils import (
    QueryMode,
    RunConfig,
    SQLQueries,
    SQLQueryFiles,
    drop_file_page_cache_recursively,
    parse_args,
)
from tests.streaming.conftest import tpc_streaming_options


@pytest.mark.parametrize("query_id", [1, PDSHQueries.num_queries])
def test_tpch_cli_parse(query_id: int) -> None:
    args = parse_args(
        [
            str(query_id),
            "--path",
            "/data/tpch",
            "--scale",
            "1",
            "--suffix",
            "/*.parquet",
            "--frontend",
            "spmd",
            "--validate-against",
            "duckdb",
            "--iterations",
            "2",
            "--io-mode",
            "lukewarm",
        ],
        num_queries=PDSHQueries.num_queries,
    )
    assert args.query == [query_id]
    assert args.iterations == 2
    assert args.frontend == "spmd"
    assert args.io_mode == "lukewarm"
    assert args.suffix == "/*.parquet"


@pytest.mark.parametrize("query_id", [1, PDSDSPolarsQueries.num_queries])
def test_tpcds_cli_parse(query_id: int, tmp_path: Path) -> None:
    args = parse_args(
        [
            str(query_id),
            "--path",
            str(tmp_path),
            "--scale",
            "1",
            "--qualification",
            "--frontend",
            "spmd",
            "--validate-against",
            "duckdb",
            "--iterations",
            "2",
            "--io-mode",
            "lukewarm",
        ],
        num_queries=PDSDSPolarsQueries.num_queries,
    )
    vars(args).update({"query_set": PDSDSPolarsQueries.name})
    run_config = RunConfig.from_args(args)
    assert run_config.queries == [query_id]
    assert run_config.iterations == 2
    assert run_config.qualification
    assert run_config.frontend == "spmd"
    assert run_config.io_mode == "lukewarm"


@pytest.mark.parametrize("io_mode", ["cold", "lukewarm"])
def test_remote_path_single_iteration(
    io_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = parse_args(
        [
            "1",
            "--path",
            "s3://bucket/tpcds/scale-1",
            "--scale",
            "1",
            "--frontend",
            "duckdb",
            "--iterations",
            "1",
            "--io-mode",
            io_mode,
        ],
        num_queries=PDSDSPolarsQueries.num_queries,
    )
    vars(args).update({"query_set": PDSDSPolarsQueries.name})
    run_config = RunConfig.from_args(args)
    assert run_config.iterations == 1
    assert run_config.io_mode == io_mode
    monkeypatch.setitem(sys.modules, "kvikio", None)
    drop_file_page_cache_recursively(run_config.dataset_path)


def test_sql_cli_parse(tmp_path: Path) -> None:
    (tmp_path / "q01.sql").write_text("SELECT 1")
    args = parse_args(
        [
            "1",
            "--frontend",
            "in-memory",
            "--query-mode",
            "sql",
            "--sql-directory",
            str(tmp_path),
        ]
    )
    assert args.query_mode is QueryMode.SQL
    assert args.sql_directory == tmp_path


@pytest.mark.parametrize(
    "extra_args,message",
    [
        (("--query-mode", "sql"), "--query-mode sql requires --sql-directory"),
        (
            ("--sql-directory", "{sql_directory}"),
            "--sql-directory is only supported with --query-mode sql",
        ),
        (
            (
                "--query-mode",
                "sql",
                "--sql-directory",
                "{sql_directory}",
                "--qualification",
            ),
            "--qualification is not supported with --query-mode sql",
        ),
        (
            ("--query-mode", "sql", "--sql-directory", "{missing_directory}"),
            "is not a local directory",
        ),
        (
            ("--query-mode", "sql", "--sql-directory", "{sql_directory}"),
            "has no SQL file for the requested queries: q02.sql or q2.sql.",
        ),
    ],
)
def test_sql_cli_parse_raises(
    extra_args: tuple[str, ...],
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "q01.sql").write_text("SELECT 1")
    formatted_args = (
        arg.format(sql_directory=tmp_path, missing_directory=tmp_path / "missing")
        for arg in extra_args
    )
    with pytest.raises(SystemExit):
        parse_args(["1,2", "--frontend", "in-memory", *formatted_args])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("file_name", ["q01.sql", "q1.sql"])
def test_sql_query_files_path(file_name: str, tmp_path: Path) -> None:
    (tmp_path / file_name).write_text("SELECT 1")
    sql_files = SQLQueryFiles(name="pdsh", directory=tmp_path)
    assert sql_files.path(1) == tmp_path / file_name


def test_sql_query_files_path_prefers_padded(tmp_path: Path) -> None:
    (tmp_path / "q01.sql").write_text("SELECT 1")
    (tmp_path / "q1.sql").write_text("SELECT 2")
    sql_files = SQLQueryFiles(name="pdsh", directory=tmp_path)
    assert sql_files.path(1) == tmp_path / "q01.sql"


def test_sql_queries_duckdb_queries(tmp_path: Path) -> None:
    benchmark = SQLQueries("pdsh", tmp_path)
    assert benchmark().duckdb_queries == SQLQueryFiles(name="pdsh", directory=tmp_path)


@pytest.mark.parametrize("given,expected", [(None, True), (True, True), (False, False)])
def test_tpc_fixture_raise_on_fail(
    given: bool | None,  # noqa: FBT001
    expected: bool,  # noqa: FBT001
) -> None:
    defaults = {"raise_on_fail": given}

    class Config:
        def getoption(self, name: str) -> object:
            return defaults.get(name)

    request = SimpleNamespace(config=Config())
    options = tpc_streaming_options.__wrapped__(request)  # type: ignore[attr-defined]
    assert options.to_engine_options()["raise_on_fail"] is expected


def test_run_config_checks_rapidsmpf_options_at_startup(
    clean_rapidsmpf_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clean_rapidsmpf_env.setenv("RAPIDSMPF_NOT_A_REAL_OPTION", "x")
    args = parse_args(
        [
            "1",
            "--path",
            str(tmp_path),
            "--scale",
            "1",
            "--frontend",
            "duckdb",
        ],
        num_queries=PDSDSPolarsQueries.num_queries,
    )
    vars(args).update({"query_set": PDSDSPolarsQueries.name})
    with pytest.raises(ValueError, match="RAPIDSMPF_NOT_A_REAL_OPTION"):
        RunConfig.from_args(args)


@pytest.mark.parametrize(
    "reference_fails, gpu_fails, io_mode, export",
    [
        (True, False, "lukewarm", False),
        (True, True, "lukewarm", False),
        (False, True, "lukewarm", False),
        (False, False, "cold", False),
        (False, False, "lukewarm", True),
    ],
)
def test_run_polars_query_duckdb_reference(
    *,
    reference_fails: bool,
    gpu_fails: bool,
    io_mode: Literal["cold", "lukewarm"],
    export: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    duckdb = pytest.importorskip("duckdb")
    config = RunConfig(
        engine_name="polars-cpu",
        queries=[1],
        query_set="pdsh",
        dataset_path=tmp_path,
        scale_factor=1,
        suffix=".parquet",
        frontend="polars-cpu",
        iterations=2,
        io_mode=io_mode,
        validation_method=utils.ValidationMethod("duckdb", "polars", {}, None),
        command_line="",
        capture_env_vars="",
    )
    options = utils.RunOptions(output_expected_directory=tmp_path if export else None)
    frame = pl.DataFrame({"value": [1]}, schema={"value": pl.Int64})
    query = utils.QueryResult(frame.lazy(), sort_by=None)
    sql = (
        "SELECT * FROM missing_table"
        if reference_fails
        else "SELECT 1::BIGINT AS value"
    )

    class Benchmark:
        EXPECTED_CASTS: ClassVar[dict[int, list[pl.Expr]]] = {}

        duckdb_queries = SimpleNamespace(q1=lambda _: sql)

    gpu = Mock()
    gpu.side_effect = (
        [RuntimeError("GPU iteration failed"), (frame, 0.0)] if gpu_fails else None
    )
    gpu.return_value = (frame, 0.0)
    monkeypatch.setattr(utils, "execute_query", gpu)

    with (
        duckdb.connect(config={"threads": 1}) as connection,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        submit = executor.submit
        resolution = Mock()

        def submit_reference(fn, *args, **kwargs):
            future = submit(fn, *args, **kwargs)
            resolution.side_effect = future.result
            monkeypatch.setattr(future, "result", resolution)
            return future

        monkeypatch.setattr(executor, "submit", submit_reference)

        def run():
            return utils.run_polars_query(
                1,
                query,
                Benchmark,
                config,
                options,
                None,
                "float",
                "date",
                duckdb_connection=connection,
                duckdb_executor=executor,
            )

        if reference_fails:
            with pytest.raises(duckdb.CatalogException, match="missing_table"):
                run()
            assert gpu.call_count == 1
        else:
            result = run()
            assert gpu.call_count == 2
            assert result.iteration_failures == ([(1, 0)] if gpu_fails else [])
            assert not result.validation_failed
        if io_mode == "cold" or export:
            resolution.assert_not_called()
        else:
            resolution.assert_called_once_with()
