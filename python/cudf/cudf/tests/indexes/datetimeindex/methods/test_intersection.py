# SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
import pytest

import cudf


@pytest.mark.parametrize("length,offset", [(15, 5), (1, 0), (5, 26)])
def test_intersect_regular_imported_datetime_ranges(length, offset):
    source = pd.date_range("2000-01-01", periods=40, freq="min")
    left, right = source[10:25], source[offset : offset + length]
    expected = left.intersection(right)
    actual = cudf.from_pandas(left).intersection(cudf.from_pandas(right))
    assert actual.freq == expected.freq
    assert actual.dtype == expected.dtype
    assert actual.to_numpy().tolist() == expected.to_numpy().tolist()


@pytest.mark.parametrize("empty_left", [True, False])
def test_intersect_empty_timezone_range(empty_left):
    source = pd.date_range(
        "2000-01-01", periods=3, freq="min", tz="Asia/Tokyo"
    )
    left, right = (source[:0], source) if empty_left else (source, source[:0])
    expected = left.intersection(right)
    actual = cudf.from_pandas(left).intersection(cudf.from_pandas(right))
    assert actual.freq == expected.freq
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))


@pytest.mark.parametrize(
    "right_indexer", [slice(None), slice(None, None, 3), [0, 4, 5, 10, 14]]
)
def test_intersect_datetime_ranges_with_different_frequencies(right_indexer):
    source = pd.date_range("2000-01-01", periods=40, freq="min")
    left, right = source[::2], source[right_indexer]
    expected = left.intersection(right)
    actual = cudf.from_pandas(left).intersection(cudf.from_pandas(right))
    assert actual.freq == expected.freq
    assert actual.to_numpy().tolist() == expected.to_numpy().tolist()


@pytest.mark.parametrize("tz", ["Europe/Paris", "Etc/GMT+5"])
@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize(
    "freq,size",
    [("min", 4), ("min", 9), ("min", 4096), ("D", 9), ("D", 40), ("24h", 40)],
)
def test_intersect_timezone_ranges_with_different_ticks(tz, sort, freq, size):
    # Includes the March 31 transition in Paris for the full-sized ranges.
    source = pd.date_range("2024-03-30", periods=size, freq=freq, tz=tz)
    left, right = source[::2], source[::3]
    expected = left.intersection(right, sort=sort)
    actual = cudf.from_pandas(left).intersection(
        cudf.from_pandas(right), sort=sort
    )
    assert actual.freq == expected.freq
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))


@pytest.mark.parametrize("start", ["2024-03-31", "2024-10-27"])
@pytest.mark.parametrize("freq", ["h", "D"])
def test_intersect_after_removing_timezone(start, freq):
    source = pd.date_range(start, periods=6, freq=freq, tz="Europe/Paris")
    left, right = source.tz_localize(None), source[1:].tz_localize(None)
    expected = left.intersection(right)
    actual_left, actual_right = (
        cudf.from_pandas(index).tz_localize(None)
        for index in (source, source[1:])
    )
    assert actual_left.freq == left.freq
    assert actual_right.freq == right.freq
    actual = actual_left.intersection(actual_right)
    assert actual.freq == expected.freq
    assert actual.to_arrow().equals(pa.Array.from_pandas(expected))
