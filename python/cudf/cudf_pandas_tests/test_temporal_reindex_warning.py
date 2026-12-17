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
        ("datetime64[ms]", "2001-09-09 01:46:40.123456789"),
        ("datetime64[s]", "NaT"),
        ("datetime64[us]", "3000-01-01"),
        ("timedelta64[us]", "1 day"),
    ],
)
@pytest.mark.parametrize("frame", [False, True])
def test_temporal_string_reindex_warning_and_dtype(
    dtype, value, frame, monkeypatch
):
    results = []
    recorded = []
    gpu_supported = dtype.startswith("datetime") and value != "3000-01-01"
    for module in (pd, xpd):
        source = module.Series([None], dtype=dtype)
        if frame:
            source = source.to_frame()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with monkeypatch.context() as context:
                if module is xpd and gpu_supported:
                    context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
                result = source.reindex([0, 1], fill_value=value)
        results.append(result)
        recorded.append([(type(w.message), str(w.message)) for w in caught])
    assert recorded[0] == recorded[1]
    if gpu_supported:
        assert results[1]._fsproxy_state is _State.FAST
        assert_eq(results[0], results[1]._fsproxy_slow)
        return
    assert results[1]._fsproxy_state is _State.SLOW
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.warns(
            pd.errors.Pandas4Warning, match="reindexing with a fill_value"
        ),
        pytest.raises(
            NotImplementedError, match="Temporal string reindex fill"
        ),
    ):
        source._fsproxy_fast.reindex([0, 1], fill_value=value)
    assert_eq(results[0], results[1]._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 reindex promotion")
def test_reindex_delivers_unrelated_warning_during_fast_call(monkeypatch):
    source = xpd.Series([None], dtype="datetime64[us]")
    reindex = cudf.Series.reindex
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        def warn_then_reindex(*args, **kwargs):
            warnings.warn("unrelated warning", UserWarning)
            assert [str(w.message) for w in caught] == ["unrelated warning"]
            return reindex(*args, **kwargs)

        monkeypatch.setattr(cudf.Series, "reindex", warn_then_reindex)
        result = source.reindex([0, 1], fill_value="2001-01-01")
    assert result._fsproxy_state is _State.FAST
    assert [w.category for w in caught] == [
        UserWarning,
        pd.errors.Pandas4Warning,
    ]


@pytest.mark.parametrize("unit", ["us", "ns"])
def test_populated_arrow_timezone_series_preserves_dtype_and_offsets(
    unit, monkeypatch
):
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    dtype = pd.ArrowDtype(pa.timestamp(unit, "US/Eastern"))
    values = [pd.Timestamp("2020-01-01", tz="US/Eastern"), None]
    expected = pd.Series(values, dtype=dtype)
    actual = xpd.Series(expected.array)
    assert actual[1] is pd.NA
    assert_eq(expected.astype(str), actual.astype(str)._fsproxy_slow)
    assert_eq(
        expected.reindex([0, 1, 2], fill_value=pd.NaT),
        actual.reindex([0, 1, 2], fill_value=pd.NaT)._fsproxy_slow,
    )


@pytest.mark.parametrize("box", ["series", "frame", "index"])
@pytest.mark.parametrize("populated", [[False], [True], [True, False]])
def test_explicit_arrow_timezone_cast_preserves_offsets(
    box, populated, monkeypatch
):
    zone = "Europe/Berlin"
    dtype = pd.ArrowDtype(pa.timestamp("ms", zone))
    timestamp = pd.Timestamp("2020-10-25 01:00", tz=zone)
    values = [timestamp if valid else None for valid in populated]
    source_dtype = pd.DatetimeTZDtype("us", zone)
    output = []
    for module in (pd, xpd):
        constructor = module.Index if box == "index" else module.Series
        source = constructor(values, dtype=source_dtype)
        if box == "frame":
            source = source.to_frame()
        if module is xpd:
            monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = source.astype(dtype)
        if module is xpd:
            assert result._fsproxy_state is _State.FAST
        output.append(result.astype(str))
    assert_eq(output[0], output[1]._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 reindex promotion")
@pytest.mark.parametrize("fill", ["NaT", "2001-01-01 00:00:00.123456789"])
def test_reindex_temporal_string_fill_mixed_columns(fill, monkeypatch):
    frame = pd.DataFrame(
        {
            "time": pd.Series(["2000-01-01", None], dtype="datetime64[us]"),
            "text": pd.Series(["original", None], dtype="str"),
            "category": pd.Categorical(
                ["original", None], categories=["original", fill]
            ),
        }
    )
    accelerated = xpd.DataFrame(frame)
    with warnings.catch_warnings(record=True) as expected_warnings:
        warnings.simplefilter("always")
        expected = frame.reindex([1, 2, 0], fill_value=fill)
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = accelerated.reindex([1, 2, 0], fill_value=fill)
    assert [(type(w.message), str(w.message)) for w in actual_warnings] == [
        (type(w.message), str(w.message)) for w in expected_warnings
    ]
    assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 reindex promotion")
def test_reindex_temporal_string_checks_source_before_dropping_rows():
    expected = pd.Series(["3000-01-01", None], dtype="datetime64[us]")
    native = cudf.from_pandas(expected)
    with cudf.option_context("mode.pandas_compatible", True):
        recorded = []
        for source in (expected, native, xpd.Series(expected)):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(pd.errors.OutOfBoundsDatetime):
                    source.reindex([1, 2], fill_value="2001-01-01")
            recorded.append(
                [(type(w.message), str(w.message)) for w in caught]
            )
    assert len(recorded[0]) == 1
    assert recorded[0] == recorded[1] == recorded[2]
