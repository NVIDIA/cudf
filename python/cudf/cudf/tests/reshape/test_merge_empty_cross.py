# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("sort", [False, True])
@pytest.mark.parametrize("labels", [[3, 2, 1], ["c", "b", "a"]])
def test_cross_join_without_columns(sort, labels):
    left = cudf.DataFrame(index=cudf.Index([2, 1], name="x"))
    right = cudf.DataFrame(index=cudf.Index(labels, name="x"))
    result = left.join(right, how="cross", sort=sort)
    assert result.shape == (6, 0)
    assert_eq(result.index, pd.RangeIndex(6))


@pytest.mark.parametrize(
    "left_dtype, right_dtype",
    [(None, "str"), ("str", "str"), ("int32", "int32")],
)
def test_cross_merge_empty_columns(left_dtype, right_dtype):
    columns = None if left_dtype is None else pd.Index([], dtype=left_dtype)
    left = pd.DataFrame(index=range(2), columns=columns)
    right = pd.DataFrame(
        index=range(3), columns=pd.Index([], dtype=right_dtype)
    )
    expected = left.merge(right, how="cross")
    result = cudf.from_pandas(left).merge(cudf.from_pandas(right), how="cross")
    assert_eq(expected, result, check_column_type=True)
