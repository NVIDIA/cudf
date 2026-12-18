# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest

import cudf


def _call_with_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, [(type(w.message), str(w.message)) for w in caught]


@pytest.mark.parametrize(
    "dtype,value",
    [
        ("datetime64[ns]", "2001-01-01"),
        ("datetime64[us]", "2001-01-01"),
        ("datetime64[us]", "3000-01-01"),
        ("timedelta64[us]", "1 day"),
    ],
)
@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("add_row", [False, True])
def test_native_temporal_string_reindex_warning(dtype, value, frame, add_row):
    def source(module):
        obj = module.Series([None], dtype=dtype)
        return obj.to_frame() if frame else obj

    index = [0, 1] if add_row else [0]
    _, expected_warnings = _call_with_warnings(
        lambda: source(pd).reindex(index, fill_value=value)
    )
    original = source(cudf)
    actual, actual_warnings = _call_with_warnings(
        lambda: original.reindex(index, fill_value=value)
    )
    assert actual_warnings == expected_warnings
    assert original.isna().all().all() if frame else original.isna().all()
    if add_row:
        actual_value = actual.iloc[-1, 0] if frame else actual.iloc[-1]
        expected_value = (
            pd.Timestamp(value)
            if dtype.startswith("datetime")
            else pd.Timedelta(value)
        )
        assert actual_value == expected_value
