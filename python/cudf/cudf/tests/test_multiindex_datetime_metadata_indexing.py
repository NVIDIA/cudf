# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 compound column selectors"
)
@pytest.mark.parametrize(
    "key",
    [
        (["A", "B"], "t1"),
        ("A", ["t1", "t2"]),
        (["A", "C"], slice(None)),
        (["A", "B"], ["t1"]),
        (slice(None), ["t1"]),
        (np.array(["A", "B"]), "t1"),
    ],
)
def test_multiindex_getitem_per_level_lists(key):
    columns = pd.MultiIndex.from_product(
        [["A", "B", "C"], ["t1", "t2"]], names=["group", "kind"]
    )
    expected = pd.DataFrame(np.arange(18).reshape(3, 6), columns=columns)
    actual = cudf.from_pandas(expected)
    assert_eq(actual[key], expected[key])


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 constructor reindex metadata"
)
def test_constructor_multiindex_to_flat_keeps_column_index():
    expected = pd.DataFrame(
        np.arange(9.0).reshape(3, 3),
        columns=[[2, 2, 4], [6, 8, 10]],
        index=[[4, 4, 8], [8, 10, 12]],
    )
    actual = cudf.from_pandas(expected)
    assert_eq(
        cudf.DataFrame(actual.iloc[:2], index=[8, 10]),
        pd.DataFrame(expected.iloc[:2], index=[8, 10]),
    )
