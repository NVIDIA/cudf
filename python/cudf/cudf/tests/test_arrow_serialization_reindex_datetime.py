# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="Arrow timezone validation changed in pandas 3.1"
)
@pytest.mark.parametrize("as_pydatetime", [False, True])
@pytest.mark.parametrize("box", ["series", "dataframe"])
@pytest.mark.parametrize("add_row", [False, True])
def test_arrow_timestamp_reindex_fill_awareness(as_pydatetime, box, add_row):
    expected = pd.Series([1, None], dtype=pd.ArrowDtype(pa.timestamp("ns")))
    value = pd.Timestamp("2016-01-01", tz="US/Eastern")
    if as_pydatetime:
        value = value.to_pydatetime()
    if box == "dataframe":
        expected = expected.to_frame()
    actual = cudf.from_pandas(expected)
    index = [0, 1, 2] if add_row else [0, 1]

    if add_row:
        for source in (expected, actual):
            with pytest.raises(TypeError, match="Invalid value"):
                source.reindex(index, fill_value=value)
    else:
        assert_eq(
            actual.reindex(index, fill_value=value),
            expected.reindex(index, fill_value=value),
        )


@pytest.mark.parametrize("tz", [None, "UTC", "US/Eastern"])
def test_reindex_arrow_timestamp_nat_fill(tz):
    dtype = pd.ArrowDtype(pa.timestamp("us", tz))
    source = pd.Series([1], dtype=dtype)
    result = cudf.Series([1], dtype=dtype).reindex([0, 1], fill_value=pd.NaT)
    assert_eq(source.reindex([0, 1], fill_value=pd.NaT), result)


@pytest.mark.parametrize("tz", ["UTC", "US/Eastern"])
def test_all_null_arrow_timezone_input_retains_dtype(tz):
    source = pd.Series(
        [None, None], dtype=pd.ArrowDtype(pa.timestamp("us", tz))
    )
    assert_eq(source, cudf.from_pandas(source))
