# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_frame_equal
from cudf.testing._utils import assert_asserters_equal


@pytest.fixture(params=[True, False])
def check_like(request):
    """Argument for assert_frame_equal"""
    return request.param


@pytest.mark.parametrize(
    "rdtype", [["int8", "int16", "int64"], ["int64", "int16", "int8"]]
)
@pytest.mark.parametrize("rname", [["a", "b", "c"], ["b", "c", "a"]])
@pytest.mark.parametrize("index", [[1, 2, 3], [3, 2, 1]])
@pytest.mark.parametrize("mismatch", [True, False])
def test_basic_assert_frame_equal(
    rdtype,
    rname,
    index,
    check_exact,
    check_dtype,
    check_names,
    check_like,
    mismatch,
):
    data = [1, 2, 1]
    p_left = pd.DataFrame(index=[1, 2, 3])
    p_left["a"] = np.array(data, dtype="int8")
    p_left["b"] = np.array(data, dtype="int16")
    if mismatch:
        p_left["c"] = np.array([1, 2, 3], dtype="int64")
    else:
        p_left["c"] = np.array(data, dtype="int64")

    p_right = pd.DataFrame(index=index)
    for dtype, name in zip(rdtype, rname, strict=True):
        p_right[name] = np.array(data, dtype=dtype)

    left = cudf.from_pandas(p_left)
    right = cudf.from_pandas(p_right)

    assert_asserters_equal(
        pd.testing.assert_frame_equal,
        assert_frame_equal,
        p_left,
        p_right,
        left,
        right,
        check_exact=check_exact,
        check_dtype=check_dtype,
        check_names=check_names,
        check_like=check_like,
    )


@pytest.mark.parametrize(
    "mismatched_strings", [["different", None], [None, "same"]]
)
def test_assert_frame_equal_mixed_data_with_approximate_floats(
    mismatched_strings,
):
    left = cudf.DataFrame(
        {"a": [0.1 + 0.2, 0.4], "b": [1, 2], "c": ["same", None]}
    )
    right = cudf.DataFrame({"a": [0.3, 0.4], "b": [1, 2], "c": ["same", None]})

    assert_frame_equal(left, right, check_exact=False)
    right["c"] = mismatched_strings
    with pytest.raises(AssertionError, match='Column name="c"'):
        assert_frame_equal(left, right, check_exact=False)


def test_assert_frame_equal_distinguishes_valid_nan_from_null():
    left = cudf.DataFrame(
        {
            "a": cudf.Series([float("nan"), 1.0], nan_as_null=False),
            "b": [1.0, 2.0],
        }
    )
    right = cudf.DataFrame(
        {"a": cudf.Series([None, 1.0], dtype="float64"), "b": [1.0, 2.0]}
    )

    assert_frame_equal(left, left, check_exact=False)
    with pytest.raises(AssertionError, match='Column name="a"'):
        assert_frame_equal(left, right, check_exact=False)


def test_assert_frame_equal_checks_values_by_approximate_column_label():
    first, second = 100_000_000, 100_000_001
    left = cudf.DataFrame({first: [1], second: [2]})
    right = cudf.DataFrame({second: [1], first: [2]})

    with pytest.raises(AssertionError, match=f'Column name="{first}"'):
        assert_frame_equal(left, right, check_exact=False)
