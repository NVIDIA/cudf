# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

import cudf
from cudf.testing import assert_eq


def test_range_index_notnull():
    df = cudf.DataFrame({"v": [4, 5, 6]}, index=cudf.RangeIndex(1, 7, 2))
    assert_eq(df[df.index.notnull()], df)


def test_range_index_outer_merge():
    left = pd.DataFrame(
        {"a": [1.0, 2.0]}, index=pd.RangeIndex(1, 3, name="key")
    )
    right = pd.DataFrame({"key": [2.0, 3.5], "b": [3.0, 4.0]})
    kwargs = dict(how="outer", left_index=True, right_index=True, sort=True)
    expected = left.merge(right.set_index("key"), **kwargs)
    result = cudf.from_pandas(left).merge(
        cudf.from_pandas(right).set_index("key"), **kwargs
    )
    assert_eq(result, expected)
