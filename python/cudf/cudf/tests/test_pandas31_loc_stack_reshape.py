# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 stack validation")
@pytest.mark.parametrize("level", [[0, 0], ["l0", "l0"], [2, -1], [1, -2]])
def test_stack_duplicate_levels(level):
    columns = pd.MultiIndex.from_product(
        [["A", "B"], ["c", "d"], ["e", "f"]], names=["l0", "l1", "l2"]
    )
    expected = pd.DataFrame(np.arange(8).reshape(1, 8), columns=columns)
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(
            ValueError, match="level should not contain duplicate"
        ):
            frame.stack(level)


@pytest.mark.parametrize("level", [[0, 1], ["l0", "l2"], [1, -1]])
def test_stack_distinct_levels(level):
    columns = pd.MultiIndex.from_product(
        [["A", "B"], ["c", "d"], ["e", "f"]], names=["l0", "l1", "l2"]
    )
    expected = pd.DataFrame(np.arange(8).reshape(1, 8), columns=columns)
    actual = cudf.from_pandas(expected)
    assert_eq(expected.stack(level), actual.stack(level))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 stack validation")
def test_legacy_stack_duplicate_positions():
    columns = pd.MultiIndex.from_product([["a", "b"], ["x", "y"], ["i", "j"]])
    expected = pd.DataFrame(np.arange(8).reshape(1, 8), columns=columns)
    actual = cudf.from_pandas(expected)
    with pytest.warns(pd.errors.Pandas4Warning):
        expected = expected.stack([0, 0], future_stack=False, dropna=True)
    with pytest.warns(FutureWarning):
        result = actual.stack([0, 0], future_stack=False, dropna=True)
    assert_eq(expected, result)


@pytest.mark.parametrize(
    "names,levels",
    [
        ([0, 1, 2], [0, 0]),
        ([2, 0, 1], [0, 0]),
        ([2, 0, 1], [-3, -3]),
        ([None, None, None], [-3, -3]),
        ([0, 1, 2], [1, 1]),
        (["a", "b", "c"], ["a", "a"]),
    ],
)
def test_legacy_stack_resolves_repeated_names_on_remaining_levels(
    names, levels
):
    columns = pd.MultiIndex.from_product(
        [["a", "b"], ["c", "d"], ["e", "f"]], names=names
    )
    pdf = pd.DataFrame(np.arange(8).reshape(1, 8), columns=columns)
    gdf = cudf.from_pandas(pdf)
    if isinstance(levels[0], str):
        for frame, warning in (
            (pdf, pd.errors.Pandas4Warning),
            (gdf, FutureWarning),
        ):
            with (
                pytest.warns(warning),
                pytest.raises(KeyError, match="not found"),
            ):
                frame.stack(levels, future_stack=False, dropna=True)
    else:
        with pytest.warns(pd.errors.Pandas4Warning):
            expected = pdf.stack(levels, future_stack=False, dropna=True)
        with pytest.warns(FutureWarning):
            actual = gdf.stack(levels, future_stack=False, dropna=True)
        assert_eq(expected, actual)


def test_legacy_stack_duplicate_positions_unsorted():
    columns = pd.MultiIndex.from_tuples([("a", "x", "z"), ("a", "x", "y")])
    pdf = pd.DataFrame([[1, 2]], columns=columns)
    gdf = cudf.from_pandas(pdf)
    with pytest.warns(pd.errors.Pandas4Warning):
        expected = pdf.stack([0, 0], future_stack=False, dropna=True)
    with pytest.warns(FutureWarning):
        actual = gdf.stack([0, 0], future_stack=False, dropna=True)
    assert_eq(expected, actual)
