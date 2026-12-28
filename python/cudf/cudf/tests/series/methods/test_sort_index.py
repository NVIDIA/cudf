# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import ignore_inplace_warning


@ignore_inplace_warning("Series.sort_index")
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(0, 3, 1),
        [3.0, 1.0, np.nan],
        ["a", "z", None],
        pd.RangeIndex(4, -1, -2),
    ],
)
@pytest.mark.parametrize("axis", [0, "index"])
@pytest.mark.parametrize("na_position", ["first", "last"])
def test_series_sort_index(
    index, axis, ascending, inplace, ignore_index, na_position
):
    ps = pd.Series([10, 3, 12], index=index)
    gs = cudf.from_pandas(ps)

    expected = ps.sort_index(
        axis=axis,
        ascending=ascending,
        ignore_index=ignore_index,
        na_position=na_position,
    )
    got = gs.sort_index(
        axis=axis,
        ascending=ascending,
        ignore_index=ignore_index,
        inplace=inplace,
        na_position=na_position,
    )

    # As of pandas 3.0, pandas may coerce a Index[int64] to a RangeIndex
    if inplace is True:
        assert got is None
        assert_eq(expected, gs)
    else:
        assert_eq(expected, got)


def test_sorted_index_attrs_are_independent():
    source = cudf.Series([1, 2])
    source.attrs["labels"] = ["a"]
    result = source.sort_index()
    result.attrs["labels"].append("b")
    assert source.attrs["labels"] == ["a"]
