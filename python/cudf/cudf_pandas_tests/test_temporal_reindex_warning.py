# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 reindex dtype deprecation"
)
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
def test_temporal_string_reindex_warning_and_dtype(dtype, value, frame):
    results = []
    recorded = []
    for module in (pd, xpd):
        source = module.Series([None], dtype=dtype)
        if frame:
            source = source.to_frame()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = source.reindex([0, 1], fill_value=value)
        results.append(result)
        recorded.append([(type(w.message), str(w.message)) for w in caught])
    assert recorded[0] == recorded[1]
    if dtype == "datetime64[ns]":
        assert results[1]._fsproxy_state is _State.FAST
        assert_eq(results[0], results[1]._fsproxy_slow)
        return
    assert results[1]._fsproxy_state is _State.SLOW
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(
            NotImplementedError, match="Temporal string reindex fill"
        ),
    ):
        source._fsproxy_fast.reindex([0, 1], fill_value=value)
    assert_eq(results[0], results[1]._fsproxy_slow)


@pytest.mark.parametrize("unit", ["us", "ns"])
def test_populated_arrow_timezone_series_preserves_dtype_and_offsets(unit):
    dtype = pd.ArrowDtype(pa.timestamp(unit, "US/Eastern"))
    values = [pd.Timestamp("2020-01-01", tz="US/Eastern"), None]
    expected = pd.Series(values, dtype=dtype)
    actual = xpd.Series(expected.array)
    assert_eq(expected.astype(str), actual.astype(str)._fsproxy_slow)
    assert_eq(
        expected.reindex([0, 1, 2], fill_value=pd.NaT),
        actual.reindex([0, 1, 2], fill_value=pd.NaT)._fsproxy_slow,
    )


@pytest.mark.parametrize("box", ["series", "frame", "index"])
@pytest.mark.parametrize("populated", [False, True])
def test_explicit_arrow_timezone_cast_preserves_offsets(box, populated):
    zone = "Europe/Berlin"
    dtype = pd.ArrowDtype(pa.timestamp("ms", zone))
    timestamp = (
        pd.Timestamp("2020-10-25 01:00", tz=zone) if populated else None
    )
    source_dtype = pd.DatetimeTZDtype("us", zone)
    output = []
    for module in (pd, xpd):
        constructor = module.Index if box == "index" else module.Series
        source = constructor([timestamp], dtype=source_dtype)
        if box == "frame":
            source = source.to_frame()
        result = source.astype(dtype)
        if module is xpd:
            # Populated Arrow timestamps delegate for offset-aware formatting.
            expected_state = _State.SLOW if populated else _State.FAST
            assert result._fsproxy_state is expected_state
        output.append(result.astype(str))
    assert_eq(output[0], output[1]._fsproxy_slow)
