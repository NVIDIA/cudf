# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("indices", [[1], [1, 3], [0, 3, 7, 62]])
@pytest.mark.parametrize("bits", [32, 64])
def test_rangeindex_take_default_user_option(indices, bits):
    with cudf.option_context("default_integer_bitwidth", bits):
        actual = cudf.RangeIndex(100, name="k").take(indices)
    dtype = np.dtype(f"int{bits}")
    assert actual.dtype == actual[:].dtype == dtype
    assert actual.values.dtype == actual.to_cupy().dtype == dtype
    assert actual.to_numpy().dtype == dtype
    assert type(actual).deserialize(*actual.serialize()).dtype == dtype
    assert_eq(
        cudf.Series(indices, dtype=dtype, name="k"),
        actual.to_frame(index=False)["k"],
    )


@pytest.mark.parametrize("bounds", [(1, 5, 1), (10, -2, -3)])
@pytest.mark.parametrize(
    "indices",
    [
        np.array([]),
        np.array([2, 1], dtype="uint32"),
        [1, -4],
        [0, 0],
        [3, 0, 1],
    ],
)
def test_rangeindex_take_preserves_result_type(bounds, indices):
    expected = pd.RangeIndex(*bounds, name="positions").take(indices)
    actual = cudf.RangeIndex(*bounds, name="positions").take(indices)
    assert_eq(expected, actual, exact=True)


@pytest.mark.parametrize("bounds", [(0, 10, 2), (8, 0, -2)])
def test_rangeindex_take_singleton_preserves_step(bounds):
    expected = pd.RangeIndex(*bounds, name="positions").take([1])
    actual = cudf.RangeIndex(*bounds, name="positions").take([1])
    assert_eq(expected, actual, exact=True)
    assert (actual.start, actual.stop, actual.step) == (
        expected.start,
        expected.stop,
        expected.step,
    )
    empty = cudf.RangeIndex(0, name=actual.name)
    assert_eq(expected, cudf.concat([actual, empty]), exact=True)


@pytest.mark.parametrize("indices", [[1], [0, 1], [1, 0]])
def test_rangeindex_take_preserves_large_labels(indices):
    expected = pd.RangeIndex(0, 2**33, 2**32, name="key")
    with cudf.option_context("default_integer_bitwidth", 32):
        result = cudf.from_pandas(expected).take(indices)
        assert_eq(expected.take(indices).to_frame(), result.to_frame())
        assert_eq(pd.Series(expected.take(indices)), cudf.Series(result))


@pytest.mark.parametrize(
    "bounds, indices",
    [
        ((2**63 - 4, 2**63 - 1), [0, 2]),
        ((-(2**63), -(2**63) + 3), [1, 0]),
        ((-(2**62), 2**62 + 1, 2**62), [0, 2]),
    ],
)
def test_rangeindex_take_overflow(bounds, indices):
    labels = range(*bounds)
    result = cudf.RangeIndex(*bounds).take(indices)
    assert_eq(pd.Index([labels[i] for i in indices]), result)


def test_rangeindex_take_wide_step_export():
    with cudf.option_context("default_integer_bitwidth", 32):
        actual = cudf.RangeIndex(-(2**31), 2**31, 2**32 - 1).take([0, 1])
    expected = np.array([-(2**31), 2**31 - 1], dtype="int32")
    assert_eq(expected, actual.values)
    assert_eq(
        expected.astype("float64"),
        actual.to_cupy(dtype="float64", copy=True, na_value=0),
    )


def test_rangeindex_take_reconstructed_dtype():
    with cudf.option_context("default_integer_bitwidth", 32):
        left = cudf.RangeIndex(10).take([1, 3, 5])
        right = cudf.RangeIndex(10).take([7, 9])
    dtype = np.dtype("int32")
    assert left.append(cudf.Index([7], dtype=dtype)).dtype == dtype
    assert cudf.concat([left, right]).dtype == dtype
    assert left.union(right).dtype == dtype
    assert left.intersection(left[1:]).dtype == dtype
    assert left.difference(right).dtype == dtype
