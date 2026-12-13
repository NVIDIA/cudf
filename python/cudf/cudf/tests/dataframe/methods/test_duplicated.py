# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "data",
    [
        {
            "brand": ["Yum Yum", "Yum Yum", "Indomie", "Indomie", "Indomie"],
            "style": ["cup", "cup", "cup", "pack", "pack"],
            "rating": [4, 4, 3.5, 15, 5],
        },
        {
            "brand": ["Indomie", "Yum Yum", "Indomie", "Indomie", "Indomie"],
            "style": ["cup", "cup", "cup", "cup", "pack"],
            "rating": [4, 4, 3.5, 4, 5],
        },
    ],
)
@pytest.mark.parametrize(
    "subset", [None, ["brand"], ["rating"], ["style", "rating"]]
)
@pytest.mark.parametrize("keep", ["first", "last", False])
def test_dataframe_duplicated(data, subset, keep):
    gdf = cudf.DataFrame(data)
    pdf = gdf.to_pandas()

    expected = pdf.duplicated(subset=subset, keep=keep)
    actual = gdf.duplicated(subset=subset, keep=keep)

    assert_eq(expected, actual)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 empty-frame duplicated semantics"
)
@pytest.mark.parametrize(
    "index",
    [
        pd.Index([0, 1], name="rows"),
        pd.Index(["a", "a"], name="rows"),
        pd.Index([], dtype="int64", name="rows"),
    ],
)
@pytest.mark.parametrize("keep", ["first", "last", False])
def test_duplicated_empty_columns_preserves_index(index, keep):
    expected = pd.DataFrame(index=index)
    actual = cudf.from_pandas(expected)
    assert_eq(expected.duplicated(keep=keep), actual.duplicated(keep=keep))
    assert_eq(
        expected[expected.duplicated(keep=keep)],
        actual[actual.duplicated(keep=keep)],
    )
