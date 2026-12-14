# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("values", [[-2, 0, 1, 3, 8], 1.5])
def test_searchsorted(side, values):
    index = pd.RangeIndex(1, 8, 2)
    expected = index.searchsorted(values, side=side)
    actual = cudf.from_pandas(index).searchsorted(values, side=side)
    assert_eq(expected, actual)


def test_searchsorted_preserves_large_labels():
    index = pd.RangeIndex(0, 2**33, 2**32)
    values = [0, 2**32]
    with cudf.option_context("default_integer_bitwidth", 32):
        actual = cudf.from_pandas(index).searchsorted(values)
    assert_eq(index.searchsorted(values), actual)


def test_index_rangeindex_searchsorted():
    # step > 0
    ridx = cudf.RangeIndex(-13, 17, 4)
    for i in range(len(ridx)):
        assert i == ridx.searchsorted(ridx[i], side="left")
        assert i + 1 == ridx.searchsorted(ridx[i], side="right")
