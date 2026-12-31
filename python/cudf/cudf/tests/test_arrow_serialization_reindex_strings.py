# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle

import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "dtype",
    ["object", pd.ArrowDtype(pa.string()), pd.ArrowDtype(pa.large_string())],
)
@pytest.mark.parametrize(
    "rows", [slice(0, 2), slice(20, 22), slice(-2, None), slice(0, 0)]
)
def test_string_pickle_compacts_slice(dtype, rows):
    values = [None if i % 7 == 0 else f"{i}:" + "x" * 100 for i in range(1000)]
    original = cudf.Series(values, dtype=dtype)
    assert not original._column._is_sliced()
    sliced = original.iloc[rows]
    full_pickled = pickle.dumps(original)
    sliced_pickled = pickle.dumps(sliced)

    assert len(sliced_pickled) < len(full_pickled) / 4
    assert_eq(pickle.loads(full_pickled), original)
    assert_eq(pickle.loads(sliced_pickled), sliced)


def test_list_struct_non_nullable_field_roundtrip():
    typ = pa.list_(
        pa.struct([pa.field("a", pa.large_string(), nullable=False)])
    )
    values = pa.array([[{"a": "abc"}], None], type=typ)
    source = cudf.Series(values, dtype=pd.ArrowDtype(typ))
    result = source.to_arrow()
    assert result.type == typ
    assert result.equals(values)
