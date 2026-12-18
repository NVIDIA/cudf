# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 row expansion warnings"
)
@pytest.mark.parametrize(
    "missing",
    [pd.NaT, np.datetime64("NaT", "ns"), np.timedelta64("NaT", "ns")],
)
@pytest.mark.parametrize(
    "dtype", ["int64", "Int64", "Float64", "boolean", "int64[pyarrow]"]
)
def test_loc_row_expansion_backing_for_temporal_missing_value(dtype, missing):
    def expand(module):
        frame = module.DataFrame({"a": module.Series([1], dtype=dtype)})
        if module is xpd:
            assert isinstance(frame._fsproxy_wrapped, cudf.DataFrame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            frame.loc[1] = [missing]
        if module is xpd:
            expected_type = (
                cudf.DataFrame if dtype == "int64[pyarrow]" else pd.DataFrame
            )
            assert isinstance(frame._fsproxy_wrapped, expected_type)
        return frame, [(w.category, str(w.message)) for w in caught]

    expected, expected_warnings = expand(pd)
    actual, actual_warnings = expand(xpd)
    assert_eq(expected, actual._fsproxy_slow)
    assert actual_warnings == expected_warnings


@pytest.mark.parametrize(
    "values,nrows,key",
    [
        ([True, False, True], 3, slice(None)),
        ([1, 2, 3], 4, [0, 1, 2]),
        (["a", "b", "c"], 3, slice(None)),
    ],
)
def test_loc_column_expansion_keeps_supported_gpu_cases(values, nrows, key):
    expected = pd.DataFrame(index=range(nrows))
    actual = xpd.DataFrame(index=range(nrows))
    expected.loc[key, "data"] = values
    actual.loc[key, "data"] = values
    assert isinstance(actual._fsproxy_wrapped, cudf.DataFrame)
    assert_eq(expected, actual._fsproxy_slow)


def test_loc_numpy_boolean_row_preserves_object_index():
    frames = [pd.DataFrame({"v": [1]}), xpd.DataFrame({"v": [1]})]
    for frame in frames:
        frame.loc[np.bool_(True)] = [4]
    assert_eq(frames[0], frames[1]._fsproxy_slow)


@pytest.mark.parametrize(
    "dtype,value", [("int64", 1.5), ("int8", 128), ("Int64", 1.5), ("bool", 3)]
)
def test_loc_expansion_warns_once(dtype, value):
    if not PANDAS_GE_31 and dtype in ("int8", "bool"):
        pytest.skip("pandas 3.1 expansion dtype promotion")
    values = [True, False] if dtype == "bool" else [1, 2]
    expected = pd.Series(values, dtype=dtype)
    actual = xpd.Series(values, dtype=dtype)

    def expand(obj):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            obj.loc[2] = value
        return [(w.category, str(w.message)) for w in records]

    assert expand(expected) == expand(actual)
    backing = pd.Series if dtype == "bool" else cudf.Series
    assert isinstance(actual._fsproxy_wrapped, backing)
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize(
    "dtype,value", [("float64", 2**53 + 1), ("bool", np.nan)]
)
def test_loc_first_value(dtype, value, monkeypatch):
    expected = pd.Series([], dtype=dtype)
    actual = xpd.Series([], dtype=dtype)
    with warnings.catch_warnings(record=True) as reference:
        warnings.simplefilter("always")
        expected.loc[0] = value
    with (
        monkeypatch.context() as m,
        warnings.catch_warnings(record=True) as caught,
    ):
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        warnings.simplefilter("always")
        actual.loc[0] = value
    assert [str(w.message) for w in caught] == [
        str(w.message) for w in reference
    ]
    result = actual._fsproxy_slow
    if dtype == "bool":
        assert pd.isna(result.iloc[0])
    else:
        assert result.iloc[0] == int(value)
    assert_eq(result, expected)


@pytest.mark.parametrize("case", ["mixed", "NA", "bool"])
def test_loc_object_expansion(case):
    def expand(module):
        data = {"x": [True if case == "bool" else 1], "y": [2]}
        frame = module.DataFrame(data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if case == "mixed":
                frame.loc["0", "new"] = 7
            elif case == "NA":
                frame.loc[1] = [pd.NA, 7]
            else:
                frame.loc[1, "y"] = 2
        return frame, [(w.category, str(w.message)) for w in caught]

    expected, reference = expand(pd)
    actual, caught = expand(xpd)
    if case == "bool":
        assert isinstance(actual._fsproxy_wrapped, cudf.DataFrame)
    assert caught == reference
    result = actual._fsproxy_slow
    assert_eq(result, expected)
    if case == "NA":
        assert result["x"].iloc[1] is pd.NA
    elif case == "bool":
        assert np.isnan(result["x"].iloc[1])


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("raises", [True, False])
def test_loc_warning_hook_sees_live_series(monkeypatch, raises):
    obj = xpd.Series([1])
    seen = []

    def on_warning(message, *args, **kwargs):
        seen.append(str(message))
        if raises and len(seen) == 1:
            raise RuntimeError("hook")
        _ = obj.array

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        if raises:
            with pytest.raises(RuntimeError, match="hook"):
                obj.loc[1] = 1.5
        else:
            obj.loc[1] = 1.5
    assert len(seen) == 1
    assert_eq(obj._fsproxy_slow, pd.Series([1.0, 1.5]))


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_unassigned_boolean_warning_as_error(monkeypatch):
    frame = xpd.DataFrame({"flag": [True], "a": [1]})
    with warnings.catch_warnings(), monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(
            pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            frame.loc[1, "a"] = 2


def test_loc_boolean_column_stays_object_after_fill(monkeypatch):
    expected = pd.DataFrame({"b": [False, True]})
    actual = xpd.DataFrame({"b": [False, True]})
    for row, value in enumerate((True, False)):
        expected.loc[row, "flag"] = value
        with monkeypatch.context() as m:
            m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
            actual.loc[row, "flag"] = value
            assert actual["flag"].dtype == expected["flag"].dtype
            assert_eq(actual.dtypes._fsproxy_slow, expected.dtypes)
            for dtype in ("bool", "object"):
                selected = actual.select_dtypes(include=dtype)
                assert_eq(
                    selected._fsproxy_wrapped,
                    expected.select_dtypes(include=dtype),
                )
            assert_eq(actual._fsproxy_wrapped, expected)
    assert_eq(actual._fsproxy_slow, expected)


def _expand_boolean_row(monkeypatch, size=2):
    expected = pd.DataFrame({"x": [1.0, 2.0], "y": [True, False]}).iloc[:size]
    actual = xpd.DataFrame(expected.copy())
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with warnings.catch_warnings(record=True) as reference:
        warnings.simplefilter("always")
        expected.loc[size, "x"] = 3.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual.loc[size, "x"] = 3.0
    assert [str(w.message) for w in caught] == [
        str(w.message) for w in reference
    ]
    return expected, actual


def test_loc_empty_unassigned_boolean(monkeypatch):
    expected, actual = _expand_boolean_row(monkeypatch, size=0)
    assert actual["y"].dtype == expected["y"].dtype
    pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
@pytest.mark.parametrize("dtype", ["bool", "boolean"])
@pytest.mark.parametrize(
    "as_frame,value",
    [
        (False, None),
        (False, np.nan),
        (False, pd.NA),
        (False, False),
        (True, np.nan),
    ],
)
def test_loc_append_to_boolean(monkeypatch, dtype, as_frame, value):
    expected = pd.Series([True], dtype=dtype)
    actual = xpd.Series([True], dtype=dtype)
    if as_frame:
        expected = expected.to_frame()
        actual = actual.to_frame()
        value = [value]
    with warnings.catch_warnings(record=True) as reference:
        warnings.simplefilter("always")
        expected.loc[1] = value
    with (
        monkeypatch.context() as m,
        warnings.catch_warnings(record=True) as caught,
    ):
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        warnings.simplefilter("always")
        actual.loc[1] = value
        assert isinstance(
            actual._fsproxy_wrapped, (cudf.Series, cudf.DataFrame)
        )
    if not as_frame:
        assert actual.dtype == expected.dtype
    assert [str(w.message) for w in caught] == [
        str(w.message) for w in reference
    ]
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 loc assignment dispatch"
)
def test_loc_assignment_fallback_logging(monkeypatch, tmp_path):
    frame = xpd.DataFrame(
        {"v": [1]}, index=xpd.MultiIndex.from_tuples([("a", "b")])
    )
    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        m.setenv("LOG_FAST_FALLBACK", "1")
        frame.loc[("a", "b"), "v"] = 2
    assert frame._fsproxy_slow.loc[("a", "b"), "v"] == 2
