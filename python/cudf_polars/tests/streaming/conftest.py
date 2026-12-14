# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import dataclasses
import re
import warnings
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

import polars as pl

from cudf_polars.engine.options import StreamingOptions
from cudf_polars.engine.spmd import SPMDEngine, allgather_polars_dataframe
from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id
from cudf_polars.streaming.benchmarks.pdsds import PDSDSPolarsQueries
from cudf_polars.streaming.benchmarks.pdsh import PDSHQueries
from cudf_polars.streaming.benchmarks.utils import (
    POLARS_VALIDATION_OPTIONS,
    FailedRecord,
    RunOptions,
    ValidationMethod,
    _add_dataset_args,
    get_data,
    run_polars_query,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from cudf_polars.streaming.benchmarks.utils import QueryResult, RunConfig

# Warnings that a query runs on a single partition. The query still runs on the
# GPU, so these are allowed, but only for the queries that list them. Whether a
# query warns depends on how many partitions its inputs have, which varies with the
# scale factor and hardware, so a listed warning is tolerated and not required.
CONDITIONAL_JOIN = "ConditionalJoin not supported for multiple partitions."  # #21749
LEFT_ORDERED_JOIN = (
    "Join(maintain_order='left') not supported for multiple partitions."  # #21749
)
HCONCAT = "HConcat is not supported for multiple partitions."  # #25727
ROW_INDEX = "row_index is not supported for multiple partitions."  # #25726
CROSS_JOIN = "Cross join not support for multiple partitions."  # #25728
SORT_KEYS = "sort currently only supports column names as `by` keys."  # #25729
SELECTION = "This selection is not supported for multiple partitions."  # #25730, #25641
AGG_SELECTION = (
    "<class 'cudf_polars.dsl.expressions.aggregation.Agg'> "
    "not supported for multiple partitions."
)  # #25730
UNARY_SELECTION = (
    "<class 'cudf_polars.dsl.expressions.unary.UnaryFunction'> "
    "not supported for multiple partitions."
)  # #25730
GROUPED_WINDOW_KEYS = (
    "GroupedWindow with non-Col partition-by keys is not supported for "
    "multiple partitions."
)  # #25641


class PytestGroupAdapter:
    """Adapts a pytest option group to the argparse group interface."""

    def __init__(self, group: Any) -> None:
        self._group = group

    def add_argument(self, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("action") is argparse.BooleanOptionalAction:
            dest = kwargs.get("dest") or args[0].lstrip("-").replace("-", "_")
            self._group.addoption(
                *args,
                dest=dest,
                action="store_true",
                default=None,
                help=kwargs.get("help", ""),
            )
            for opt in args:
                self._group.addoption(
                    f"--no-{opt.lstrip('-')}",
                    dest=dest,
                    action="store_false",
                )
        else:
            kwargs.pop("metavar", None)
            self._group.addoption(*args, **kwargs)

    def add_argument_group(self, *args: Any, **kwargs: Any) -> PytestGroupAdapter:
        return self


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("TPC benchmark options")
    adapter = PytestGroupAdapter(group)
    StreamingOptions._add_cli_args(adapter)  # type: ignore[arg-type]
    _add_dataset_args(adapter)  # type: ignore[arg-type]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "q_id" not in metafunc.fixturenames:
        return
    name = metafunc.function.__name__
    if "tpch" in name:
        num_queries = PDSHQueries.num_queries
    elif "tpcds" in name:
        num_queries = PDSDSPolarsQueries.num_queries
    else:
        return
    metafunc.parametrize(
        "q_id",
        range(1, num_queries + 1),
        ids=[f"q{i:02d}" for i in range(1, num_queries + 1)],
    )


@pytest.fixture(scope="session")
def tpc_streaming_options(request: pytest.FixtureRequest) -> StreamingOptions:
    ref = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(ref)
    _add_dataset_args(ref)
    ns: dict[str, Any] = {}
    for action in ref._actions:
        if not action.option_strings or action.dest == "help":
            continue
        ns[action.dest] = request.config.getoption(action.dest)
    # Raise on fallback unless --no-raise-on-fail was given.
    if ns["raise_on_fail"] is None:
        ns["raise_on_fail"] = True
    return StreamingOptions._from_argparse(argparse.Namespace(**ns))


@pytest.fixture(scope="session")
def tpc_run_options(request: pytest.FixtureRequest) -> RunOptions:
    return RunOptions(
        validation_abs_tol=request.config.getoption("validation_abs_tol"),
    )


@pytest.fixture(scope="session")
def tpc_validation_method(tpc_run_options: RunOptions) -> ValidationMethod:
    return ValidationMethod(
        expected_source="duckdb",
        comparison_method="polars",
        comparison_options={
            **POLARS_VALIDATION_OPTIONS,
            "abs_tol": tpc_run_options.validation_abs_tol,
        },
        expected_location=None,
    )


@pytest.fixture(scope="session")
def tpc_spmd_engine(
    tpc_streaming_options: StreamingOptions,
) -> Generator[SPMDEngine, None, None]:
    with SPMDEngine(
        rapidsmpf_options=tpc_streaming_options.to_rapidsmpf_options(),
        executor_options=tpc_streaming_options.to_executor_options(),
        engine_options=tpc_streaming_options.to_engine_options(),
    ) as engine:
        yield engine


class TPCSQLQueries:
    """
    The DuckDB-dialect SQL of a benchmark, planned with ``polars.SQLContext``.

    The SQL has no sort metadata, so each query takes ``sort_by``, ``limit`` and
    ``sort_keys`` from the LazyFrame query of the same number.
    """

    EXPECTED_CASTS: ClassVar[dict[int, list[pl.Expr]]] = {}
    EXPECTED_CASTS_DECIMAL: ClassVar[dict[int, list[pl.Expr]]] = {}
    EXPECTED_CASTS_TIMESTAMP: ClassVar[dict[int, list[pl.Expr]]] = {}

    def __init__(
        self, polars_queries: Any, duckdb_queries: Any, table_names: list[str]
    ) -> None:
        self.polars_queries = polars_queries
        self.duckdb_queries = duckdb_queries
        self.table_names = table_names

    def __getattr__(self, attr: str) -> Callable[[RunConfig], QueryResult]:
        if re.fullmatch(r"q\d+", attr) is None:
            raise AttributeError(attr)

        def query(run_config: RunConfig) -> QueryResult:
            context = pl.SQLContext(
                {
                    table: get_data(run_config.dataset_path, table, run_config.suffix)
                    for table in self.table_names
                }
            )
            frame = context.execute(getattr(self.duckdb_queries, attr)(run_config))
            result = getattr(self.polars_queries, attr)(run_config)
            # Polars SQL names an unaliased expression such as ``count(*)`` or
            # ``substr(x, 1, 20)`` differently from DuckDB, which names the columns
            # in ``sort_by``. The columns are in the same order in both.
            expected_names = result.frame.collect_schema().names()
            names = frame.collect_schema().names()
            sort_by = result.sort_by
            if sort_by is not None and len(names) == len(expected_names):
                rename = dict(zip(expected_names, names, strict=True))
                sort_by = [(rename.get(col, col), desc) for col, desc in sort_by]
            return dataclasses.replace(result, frame=frame, sort_by=sort_by)

        setattr(self, attr, query)
        return query


@pytest.fixture(scope="session")
def tpc_sql_validation_method(tpc_run_options: RunOptions) -> ValidationMethod:
    # DuckDB returns different dtypes for some SQL queries, see #24882, so compare
    # with the CPU result of the same SQL.
    return ValidationMethod(
        expected_source="polars-cpu",
        comparison_method="polars",
        comparison_options={
            **POLARS_VALIDATION_OPTIONS,
            "abs_tol": tpc_run_options.validation_abs_tol,
        },
        expected_location=None,
    )


def run_tpc_sql_query(
    engine: SPMDEngine,
    run_options: RunOptions,
    validation_method: ValidationMethod,
    polars_queries: Any,
    duckdb_queries: Any,
    table_names: list[str],
    q_id: int,
    run_config: RunConfig,
    numeric_type: str,
    date_type: str,
    allowed_warnings: tuple[str, ...] = (),
) -> None:
    """
    Run a SQL query on the GPU and check it against the CPU result.

    ``allowed_warnings`` are the single-partition warnings this query may emit.

    The SQL tests do not carry ``pytest.mark.spmd``, like the other TPC tests, so
    they are skipped under multi-rank ``rrun`` and the multi-rank gather below has
    not been exercised.
    """

    def gather(df: pl.DataFrame) -> pl.DataFrame:
        # Each rank holds only its slice of the result: gather it before comparing
        # with the full CPU result. Every rank must make this call.
        if engine.nranks > 1:  # pragma: no cover
            with reserve_op_id() as op_id:
                return allgather_polars_dataframe(
                    engine=engine, local_df=df, op_id=op_id
                )
        return df

    benchmark = TPCSQLQueries(polars_queries, duckdb_queries, table_names)
    run_config = dataclasses.replace(run_config, validation_method=validation_method)
    with warnings.catch_warnings():
        for message in allowed_warnings:
            warnings.filterwarnings(
                "ignore", message=re.escape(message), category=UserWarning
            )
        qr = run_polars_query(
            q_id=q_id,
            query_result=getattr(benchmark, f"q{q_id}")(run_config),
            benchmark=benchmark,
            run_config=run_config,
            run_options=run_options,
            engine=engine,
            numeric_type=numeric_type,
            date_type=date_type,
            prepare_validation_result=gather,
        )
    for record in qr.query_records:
        if isinstance(record, FailedRecord):
            pytest.fail(record.traceback, pytrace=False)
        if (
            record.validation_result is not None
            and record.validation_result.status == "Failed"
        ):
            pytest.fail(
                record.validation_result.message or "Validation failed",
                pytrace=False,
            )
