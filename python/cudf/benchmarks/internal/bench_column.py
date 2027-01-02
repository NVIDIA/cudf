# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmarks of Column methods."""

from collections.abc import Callable
from typing import Any

import pytest
from utils import (
    benchmark_with_object,
    make_boolean_mask_column,
    make_gather_map,
)


@benchmark_with_object(cls="column", dtype="float")
def bench_apply_retention_mask(benchmark, column):
    mask = make_boolean_mask_column(column.size)
    benchmark(column.apply_retention_mask, mask)


@benchmark_with_object(cls="column", dtype="float")
def bench_dropna(benchmark, column):
    benchmark(column.dropna)


@benchmark_with_object(cls="column", dtype="float")
def bench_unique_single_column(benchmark, column):
    benchmark(column.unique)


@benchmark_with_object(cls="column", dtype="float")
@pytest.mark.parametrize("nullify", [True, False])
@pytest.mark.parametrize("gather_how", ["sequence", "reverse", "random"])
def bench_take(benchmark, column, gather_how, nullify):
    gather_map = make_gather_map(
        column.size * 0.4, column.size, gather_how
    )._column
    benchmark(column.take, gather_map, nullify=nullify)


def setitem_case_stride_1_slice_scalar(column: Any) -> tuple[Any, Any]:
    return slice(None, None, 1), 42


def setitem_case_stride_2_slice_scalar(column: Any) -> tuple[Any, Any]:
    return slice(None, None, 2), 42


def setitem_case_boolean_column_scalar(column: Any) -> tuple[Any, Any]:
    return [True, False] * (len(column) // 2), 42


def setitem_case_int_column_scalar(column: Any) -> tuple[Any, Any]:
    return list(range(len(column))), 42


def setitem_case_stride_1_slice_align_to_key_size(
    column: Any,
) -> tuple[Any, Any]:
    key = slice(None, None, 1)
    start, stop, stride = key.indices(len(column))
    materialized_key_size = len(column.slice(start, stop, stride))
    return key, [42] * materialized_key_size


def setitem_case_stride_2_slice_align_to_key_size(
    column: Any,
) -> tuple[Any, Any]:
    key = slice(None, None, 2)
    start, stop, stride = key.indices(len(column))
    materialized_key_size = len(column.slice(start, stop, stride))
    return key, [42] * materialized_key_size


def setitem_case_boolean_column_align_to_col_size(
    column: Any,
) -> tuple[Any, Any]:
    size = len(column)
    return [True, False] * (size // 2), [42] * size


def setitem_case_int_column_align_to_col_size(column: Any) -> tuple[Any, Any]:
    size = len(column)
    return list(range(size)), [42] * size


# Benchmark Grid
# key:  slice == 1  (fill or copy_range shortcut),
#       slice != 1  (scatter),
#       column(bool)    (boolean_mask_scatter),
#       column(int) (scatter)
# value:    scalar,
#           column (len(val) == len(key)),
#           column (len(val) != len(key) and len == num_true)


@benchmark_with_object(cls="column", dtype="int", nulls=False)
@pytest.mark.parametrize(
    "case_builder",
    (
        setitem_case_stride_1_slice_scalar,
        setitem_case_stride_2_slice_scalar,
        setitem_case_boolean_column_scalar,
        setitem_case_int_column_scalar,
        setitem_case_stride_1_slice_align_to_key_size,
        setitem_case_stride_2_slice_align_to_key_size,
        setitem_case_boolean_column_align_to_col_size,
        setitem_case_int_column_align_to_col_size,
    ),
    ids=lambda fn: fn.__name__.removeprefix("setitem_case_"),
)
def bench_setitem(
    benchmark: Any,
    column: Any,
    case_builder: Callable[[Any], tuple[Any, Any]],
) -> None:
    key, value = case_builder(column)
    benchmark(column.__setitem__, key, value)
