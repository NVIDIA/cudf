# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmarks of free functions that accept cudf objects."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from cases_functions import (
    concat_case_complex_string_index,
    concat_case_contiguous_indexes,
    concat_case_contiguous_indexes_different_cols,
    concat_case_contiguous_string_index_different_col,
    concat_case_default_index,
    concat_case_string_index,
    concat_case_unique_columns,
    concat_case_unique_columns_with_different_range_index,
)
from config import NUM_ROWS, cudf, cupy
from utils import benchmark_with_object


@pytest.mark.parametrize(
    "case_builder",
    (
        concat_case_default_index,
        concat_case_contiguous_indexes,
        concat_case_contiguous_indexes_different_cols,
        concat_case_string_index,
        concat_case_contiguous_string_index_different_col,
        concat_case_complex_string_index,
        concat_case_unique_columns,
        concat_case_unique_columns_with_different_range_index,
    ),
    ids=lambda fn: fn.__name__.removeprefix("concat_case_"),
)
@pytest.mark.parametrize("nr", NUM_ROWS)
@pytest.mark.parametrize("join", ("inner", "outer"))
@pytest.mark.parametrize("ignore_index", (True, False))
def bench_concat_axis_1(
    benchmark: Any,
    case_builder: Callable[[int], list[Any]],
    nr: int,
    axis: int,
    join: str,
    ignore_index: bool,
) -> None:
    objs = case_builder(nr)
    benchmark(
        cudf.concat, objs=objs, axis=1, join=join, ignore_index=ignore_index
    )


@pytest.mark.parametrize("size", NUM_ROWS)
@pytest.mark.parametrize("cardinality", [10, 100, 1000])
@pytest.mark.parametrize("dtype", [cupy.bool_, cupy.float64])
def bench_get_dummies_high_cardinality(benchmark, size, cardinality, dtype):
    """Benchmark when the cardinality of column to encode is high."""
    df = cudf.DataFrame(
        {
            "col": cudf.Series(
                cupy.random.randint(low=0, high=cardinality, size=size)
            ).astype("category")
        }
    )
    benchmark(cudf.get_dummies, df, columns=["col"], dtype=dtype)


@pytest.mark.parametrize("prefix", [None, "pre"])
def bench_get_dummies_simple(benchmark, prefix):
    """Benchmark with small input to test the efficiency of the API itself."""
    df = cudf.DataFrame(
        {
            "col1": list(range(10)),
            "col2": list("abcdefghij"),
            "col3": cudf.Series(list(range(100, 110)), dtype="category"),
        }
    )
    benchmark(
        cudf.get_dummies, df, columns=["col1", "col2", "col3"], prefix=prefix
    )


@benchmark_with_object(cls="dataframe", dtype="int", cols=6)
def bench_pivot_table_simple(benchmark, dataframe):
    values = ["d", "e"]
    index = ["a", "b"]
    columns = ["c"]
    benchmark(
        cudf.pivot_table,
        data=dataframe,
        values=values,
        index=index,
        columns=columns,
    )


@pytest.mark.parametrize("nr", NUM_ROWS)
def bench_crosstab_simple(benchmark: Any, nr: int) -> None:
    rng = np.random.default_rng(seed=0)
    series_a = np.array(["foo", "bar"] * nr)
    series_b = np.array(["one", "two"] * nr)
    series_c = np.array(["dull", "shiny"] * nr)
    rng.shuffle(series_a)
    rng.shuffle(series_b)
    rng.shuffle(series_c)
    series_a = cudf.Series(series_a)
    series_b = cudf.Series(series_b)
    series_c = cudf.Series(series_c)
    benchmark(cudf.crosstab, index=series_a, columns=[series_b, series_c])
