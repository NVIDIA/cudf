# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "rng",
    [
        range(1, 20, 3),
        range(20, 35, 3),
        range(35, 77, 3),
        range(77, 110, 3),
    ],
)
@pytest.mark.parametrize("method", [None, "ffill", "bfill", "nearest"])
@pytest.mark.parametrize("tolerance", [None, 0, 1, 13, 20])
def test_get_indexer_rangeindex(rng, method, tolerance):
    key = list(rng)
    pi = pd.RangeIndex(3, 100, 4)
    gi = cudf.from_pandas(pi)

    expected = pi.get_indexer(
        key, method=method, tolerance=None if method is None else tolerance
    )
    got = gi.get_indexer(
        key, method=method, tolerance=None if method is None else tolerance
    )

    assert_eq(expected, got)

    with cudf.option_context("mode.pandas_compatible", True):
        got = gi.get_indexer(
            key, method=method, tolerance=None if method is None else tolerance
        )
    assert_eq(expected, got, check_dtype=True)


@pytest.mark.parametrize(
    "bounds, target, expected",
    [
        ((10, 13, 1), [-(2**63), 10, 11, 12, 13], [-1, 0, 1, 2, -1]),
        ((0, 3, 1), [0, 2**63, None], [0, -1, -1]),
        ((-2, 2, 1), [-1, None, 2**63, 0, 2**64 - 1], [1, -1, -1, 2, -1]),
        ((2**63, 2**63 + 3, 1), [2**63 + 2, 2**63, None], [2, 0, -1]),
        ((2**63 + 2, 2**63 - 1, -1), [-1, 2**63 + 1, 2**63], [-1, 1, 2]),
        ((2**53, 2**53 + 2, 1), [2**53 + 1, -(2**64), 2**64], [1, -1, -1]),
        (
            (-(2**62) - 1, 2**63 - 1, 2**62),
            [2**62 - 1, -1, 5, -(2**62) - 1],
            [2, 1, -1, 0],
        ),
        (
            (2**62 - 1, -(2**62) - 2, -(2**62)),
            [-(2**63), -1, 2**62 - 1, -(2**62) - 1],
            [-1, 1, 0, 2],
        ),
        (
            (0, 3, 1),
            np.array([2**63, 0, 1, 5], dtype="uint64"),
            [-1, 0, 1, -1],
        ),
        (
            (-2, 3, 2),
            np.array([0, 2, 2**63], dtype="uint64"),
            [1, 2, -1],
        ),
        (
            (-5, 2**64, 3),
            np.array([0, 1, 2**64 - 5, 2**64 - 6], dtype="uint64"),
            [-1, 2, -1, (2**64 - 1) // 3],
        ),
        (
            (-(2**63) - 6, 2**63, 3),
            np.array([-(2**63), 2**63 - 6, 2**63 - 7], dtype="int64"),
            [2, -1, (2**64 - 1) // 3],
        ),
        (
            (2**64 - 1, -6, -3),
            np.array([2**64 - 1, 2**64 - 4, 0], dtype="uint64"),
            [0, 1, (2**64 - 1) // 3],
        ),
        (
            (-(2**64), 2**65, 2**64 + 1),
            np.array([0, 1, 2], dtype="uint64"),
            [-1, 1, -1],
        ),
        (
            (2**63, 2**63 + 4096, 2048),
            [
                float(2**63),
                float(2**63 + 2048),
                float(2**63 + 4096),
                float(2**64),
            ],
            [0, 1, -1, -1],
        ),
        (
            (2**63, -2, -(2**63 + 1)),
            [-1.0, 0.0, float(2**63), np.inf],
            [1, -1, 0, -1],
        ),
        (
            (-(2**62), 2**62, 1),
            [-(2**62), 0, 2**62 - 1],
            [0, 2**62, 2**63 - 1],
        ),
        ((2**62 - 1, -(2**62) - 1, -1), [0.0], [2**62 - 1]),
        ((3, 3, 1), [3], [-1]),
        ((5, 100, 100), [5, 6, 99, 100], [0, -1, -1, -1]),
        ((5, -100, -200), [5, 6, 99, 100], [0, -1, -1, -1]),
        ((1, 10, 2), [1.0, 3.5, 9.0, np.nan], [0, -1, 4, -1]),
        (
            (2**24 + 1, 2**24 + 3, 1),
            np.array([2**24, 2**24 + 2], dtype="float32"),
            [-1, 1],
        ),
        ((-(2**53), 2**54, 2**53), [1.0, 0.0], [-1, 1]),
        ((-1, 2, 1), np.array([0, 1e-45], dtype="float32"), [1, -1]),
        (
            (2**63 - 1, -(2**63), -(2**63)),
            [float(2**63), -1.0, np.inf, -np.inf],
            [-1, 1, -1, -1],
        ),
    ],
)
def test_get_indexer_extreme_and_sparse_ranges(bounds, target, expected):
    # Explicit positions also cover pandas 3.0's signed-offset overflow bug.
    index = cudf.RangeIndex(*bounds)
    actual = index.get_indexer(target)
    assert_eq(np.array(expected, dtype="int64"), actual)


def test_get_indexer_position_overflow():
    with pytest.raises(OverflowError, match="positions exceed int64"):
        cudf.RangeIndex(2**63 + 1).get_indexer([2**63])


@pytest.mark.parametrize("method", ["pad", "backfill", "nearest"])
def test_get_indexer_positional_method(method):
    expected = pd.RangeIndex(0, 4, 2).get_indexer([1], method)
    index = cudf.RangeIndex(0, 4, 2)
    assert_eq(expected, index.get_indexer([1], method))
    assert_eq(expected, index.get_indexer(iter([1]), method=method))
    # RangeIndex used to take limit before method.
    assert_eq(expected, index.get_indexer([1], None, method))
    assert_eq(expected, index.get_indexer([1], 1, method=method))


def test_get_indexer_positional_limit():
    index = cudf.RangeIndex(0, 4, 2)
    target = [0, 1, 2]
    expected = pd.RangeIndex(0, 4, 2).get_indexer(
        target, method="pad", limit=1
    )
    assert_eq(expected, index.get_indexer(target, method="pad", limit=1))
    assert_eq(expected, index.get_indexer(target, "pad", 1))
    assert_eq(expected, index.get_indexer(target, 1, method="pad"))


@pytest.mark.parametrize("dtype", ["int64", "Int64", "uint64", "UInt64"])
def test_get_indexer_nullable_integer_target(dtype):
    step = 2**53 + 1
    index = cudf.RangeIndex(0, 2 * step, step)
    target = cudf.Series([0, None, step - 1, step, step + 1], dtype=dtype)
    expected = np.array([0, -1, -1, 1, -1], dtype="int64")
    assert_eq(expected, index.get_indexer(target))


@pytest.mark.parametrize("step", [1, 2**32])
def test_get_indexer_large_target_with_32_bit_default(step):
    index = cudf.RangeIndex(0, 2 * step, step)
    target = [0, 2**32]
    expected = pd.RangeIndex(0, 2 * step, step).get_indexer(target)
    with cudf.option_context("default_integer_bitwidth", 32):
        assert_eq(expected, index.get_indexer(target))
        assert_eq(expected, index.get_indexer(iter(target)))


@pytest.mark.parametrize("compatible", [False, True])
def test_get_indexer_nullable_python_integers(compatible):
    start = 2**53
    index = cudf.RangeIndex(start, start + 2)
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = index.get_indexer([start, None, start + 1])
    assert_eq(np.array([0, -1, 1], dtype="int64"), actual)
