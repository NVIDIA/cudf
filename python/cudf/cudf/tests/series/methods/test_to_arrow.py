# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
import pytest

import cudf


def test_to_arrow_missing_categorical():
    pd_cat = pd.Categorical.from_codes([0, 1, -1], categories=["a", "b"])
    pa_cat = pa.array(pd_cat, from_pandas=True)
    gd_cat = cudf.Series(pa_cat)

    assert isinstance(gd_cat, cudf.Series)
    assert pa_cat.equals(gd_cat.to_arrow())


@pytest.mark.parametrize(
    "child, values",
    [
        (pa.null(), [[None], None, []]),
        (pa.string(), [[None]]),
        (pa.list_(pa.null()), [[[None]]]),
        (
            pa.struct(
                [
                    pa.field("a", pa.null()),
                    pa.field("b", pa.large_string()),
                    pa.field("c", pa.int64(), nullable=False),
                ]
            ),
            [[{"a": None, "b": None, "c": 1}]],
        ),
    ],
)
def test_to_arrow_list_declared_children(child, values):
    dtype = pa.list_(child)
    result = cudf.Series(values, dtype=pd.ArrowDtype(dtype)).to_arrow()
    assert result.equals(pa.array(values, type=dtype))
