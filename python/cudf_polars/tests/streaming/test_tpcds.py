# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TPC-DS validation tests for the streaming GPU engine."""

from __future__ import annotations

import contextlib
import os
import subprocess
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from cudf_polars.streaming.benchmarks.pdsds import (
    PDSDSDuckDBQueries,
    PDSDSPolarsQueries,
)
from cudf_polars.streaming.benchmarks.utils import (
    PDSDS_TABLE_NAMES,
    FailedRecord,
    RunConfig,
    check_input_data_type,
    run_polars_query,
)
from cudf_polars.testing.engine_utils import warns_on_spmd
from tests.streaming.conftest import (
    AGG_SELECTION,
    CROSS_JOIN,
    GROUPED_WINDOW_KEYS,
    HCONCAT,
    LEFT_ORDERED_JOIN,
    ROW_INDEX,
    SELECTION,
    SORT_KEYS,
    UNARY_SELECTION,
    run_tpc_sql_query,
)

if TYPE_CHECKING:
    from pytest_subtests import SubTests

    from cudf_polars.engine.spmd import SPMDEngine
    from cudf_polars.streaming.benchmarks.utils import RunOptions, ValidationMethod

TPCDS_SUFFIX = ".parquet"

CONDITIONAL_JOIN_NOT_SUPPORTED = (
    "ConditionalJoin not supported for multiple partitions."
)
SORT_NOT_SUPPORTED = "sort currently only supports column names as `by` keys."

EXPECTED_WARNINGS: dict[int, str] = {
    14: CONDITIONAL_JOIN_NOT_SUPPORTED,
    23: CONDITIONAL_JOIN_NOT_SUPPORTED,
    36: SORT_NOT_SUPPORTED,
    70: SORT_NOT_SUPPORTED,
    86: SORT_NOT_SUPPORTED,
}

# Whether these warn depends on how many partitions the inputs have, which
# varies with the scale factor and hardware. Tolerate the warning but don't
# require it.
OPTIONAL_WARNINGS: dict[int, str] = {
    24: CONDITIONAL_JOIN_NOT_SUPPORTED,
}

# The single-partition warnings the SQL form of a query may emit, with the issue.
SQL_ALLOWED_WARNINGS: dict[int, tuple[str, ...]] = {
    10: (ROW_INDEX, LEFT_ORDERED_JOIN),  # #25726, #21749
    14: (HCONCAT,),  # #25727
    16: (ROW_INDEX,),  # #25726
    23: (CROSS_JOIN,),  # #25728
    24: (HCONCAT,),  # #25727
    35: (ROW_INDEX, LEFT_ORDERED_JOIN),  # #25726, #21749
    36: (GROUPED_WINDOW_KEYS, SELECTION),  # #25641
    44: (AGG_SELECTION, SELECTION, HCONCAT),  # #25730, #25727
    45: (HCONCAT,),  # #25727
    49: (UNARY_SELECTION, SELECTION),  # #25730
    54: (HCONCAT,),  # #25727
    70: (GROUPED_WINDOW_KEYS, SELECTION),  # #25641
    77: (CROSS_JOIN,),  # #25728
    79: (SORT_KEYS,),  # #25729
    85: (SORT_KEYS,),  # #25729
    86: (GROUPED_WINDOW_KEYS, SELECTION),  # #25641
    89: (SORT_KEYS,),  # #25729
    92: (ROW_INDEX,),  # #25726
    94: (ROW_INDEX,),  # #25726
    95: (ROW_INDEX,),  # #25726
    96: (ROW_INDEX,),  # #25726
}

# The DuckDB-dialect SQL queries, run with Polars SQL, that do not run on the GPU,
# with the reason. The tests are strict: fixing one fails its test until the entry is
# removed.
DECIMAL_DIVISOR = "`decimal_div` with an integer divisor, #24774"
EXPECTED_SQL_FAILURES: dict[int, str] = {
    4: DECIMAL_DIVISOR,
    34: (
        "The ORDER BY mixes ASC (NULLS LAST) and DESC (NULLS FIRST), and the "
        "sortedness check takes one NULL placement for all columns, #25706"
    ),
    47: "RangeFunction.IntRange is not supported, #25397",
    54: DECIMAL_DIVISOR,
    57: "RangeFunction.IntRange is not supported, #25397",
    58: DECIMAL_DIVISOR,
    66: DECIMAL_DIVISOR,
    72: "dt.offset_by on a Date in a join predicate (SQL `d + INTERVAL`), #25710",
    78: DECIMAL_DIVISOR,
}


@pytest.fixture(scope="session")
def tpcds_data_dir(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> str:
    path = request.config.getoption("path") or os.environ.get("TPCDS_DATA_DIR")
    if path is not None:
        return path
    scale = request.config.getoption("scale") or 1.0
    data_dir = tmp_path_factory.mktemp("tpcds")
    try:
        subprocess.run(
            [
                "tpcgen-cli",
                "tpcds",
                "parquet",
                "-s",
                str(scale),
                f"--output-dir={data_dir}",
            ],
            check=True,
            timeout=1800,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "tpcgen-cli is not installed. Install it to generate TPC-DS test data."
        ) from e
    return str(data_dir)


@pytest.fixture(scope="session")
def tpcds_run_config(
    request: pytest.FixtureRequest,
    tpcds_data_dir: str,
    tpc_iterations: int,
    tpc_validation_method: ValidationMethod,
) -> RunConfig:
    return RunConfig(
        engine_name="cudf-polars",
        queries=list(range(1, PDSDSPolarsQueries.num_queries + 1)),
        query_set="pdsds",
        dataset_path=Path(tpcds_data_dir),
        scale_factor=request.config.getoption("scale") or 1.0,
        suffix=request.config.getoption("suffix") or TPCDS_SUFFIX,
        qualification=request.config.getoption("qualification"),
        frontend="spmd",
        iterations=tpc_iterations,
        io_mode=request.config.getoption("io_mode"),
        validation_method=tpc_validation_method,
        command_line="",
        capture_env_vars="",
    )


@pytest.fixture(scope="session")
def tpcds_numeric_type(tpcds_run_config: RunConfig) -> str:
    numeric_type, _ = check_input_data_type(tpcds_run_config)
    return numeric_type


@pytest.fixture(scope="session")
def tpcds_date_type(tpcds_run_config: RunConfig) -> str:
    _, date_type = check_input_data_type(tpcds_run_config)
    return date_type


def test_tpcds_query(
    request: pytest.FixtureRequest,
    subtests: SubTests,
    q_id: int,
    tpcds_run_config: RunConfig,
    tpcds_numeric_type: str,
    tpcds_date_type: str,
    tpc_spmd_engine: SPMDEngine,
    tpc_run_options: RunOptions,
) -> None:
    reason = PDSDSPolarsQueries.EXPECTED_FAILURES_TPCDS.get(q_id)
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason, strict=False))

    warning = EXPECTED_WARNINGS.get(q_id)
    optional_warning = OPTIONAL_WARNINGS.get(q_id)
    ctx: contextlib.AbstractContextManager[object]
    if warning is not None:
        ctx = warns_on_spmd(tpc_spmd_engine, UserWarning, match=warning)
    elif optional_warning is not None:
        ctx = warnings.catch_warnings()
    else:
        ctx = contextlib.nullcontext()

    query_result = getattr(PDSDSPolarsQueries, f"q{q_id}")(tpcds_run_config)

    with ctx:
        if optional_warning is not None:
            warnings.filterwarnings(
                "ignore", message=optional_warning, category=UserWarning
            )
        qr = run_polars_query(
            q_id=q_id,
            query_result=query_result,
            benchmark=PDSDSPolarsQueries,
            run_config=tpcds_run_config,
            run_options=tpc_run_options,
            engine=tpc_spmd_engine,
            numeric_type=tpcds_numeric_type,
            date_type=tpcds_date_type,
        )

    if reason is not None:
        for record in qr.query_records:
            if isinstance(record, FailedRecord):
                message = record.traceback
            elif (
                record.validation_result is not None
                and record.validation_result.status == "Failed"
            ):
                message = record.validation_result.message or "Validation failed"
            else:
                continue
            raise RuntimeError(message)
    else:
        for record in qr.query_records:
            with subtests.test(msg=f"iter{record.iteration}"):
                if isinstance(record, FailedRecord):
                    pytest.fail(record.traceback)
                elif (
                    record.validation_result is not None
                    and record.validation_result.status == "Failed"
                ):
                    pytest.fail(record.validation_result.message or "Validation failed")


def test_tpcds_sql_query(
    request: pytest.FixtureRequest,
    q_id: int,
    tpcds_run_config: RunConfig,
    tpcds_numeric_type: str,
    tpcds_date_type: str,
    tpc_spmd_engine: SPMDEngine,
    tpc_run_options: RunOptions,
    tpc_sql_validation_method: ValidationMethod,
) -> None:
    reason = EXPECTED_SQL_FAILURES.get(q_id)
    if reason is not None:
        request.applymarker(pytest.mark.xfail(reason=reason))

    run_tpc_sql_query(
        tpc_spmd_engine,
        tpc_run_options,
        tpc_sql_validation_method,
        PDSDSPolarsQueries,
        PDSDSDuckDBQueries,
        PDSDS_TABLE_NAMES,
        q_id,
        tpcds_run_config,
        tpcds_numeric_type,
        tpcds_date_type,
        SQL_ALLOWED_WARNINGS.get(q_id, ()),
    )
