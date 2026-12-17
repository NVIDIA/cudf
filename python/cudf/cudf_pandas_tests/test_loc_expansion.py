# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator
import warnings

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 retains EA metadata on expansion"
)
@pytest.mark.parametrize(
    "dtype",
    [
        pd.StringDtype(storage="python"),
        pd.StringDtype(storage="python", na_value=np.nan),
        pd.ArrowDtype(pa.string()),
    ],
)
def test_loc_expansion_retains_string_metadata(dtype, monkeypatch):
    expected = pd.Series(["a", "b", "c"], dtype=dtype)
    actual = xpd.Series(["a", "b", "c"], dtype=dtype)
    expected.loc[3] = "d"
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[3] = "d"
    actual_frame = xpd.DataFrame({"a": actual.iloc[:3]})
    assert_eq(expected, actual._fsproxy_slow)
    expected_frame = pd.DataFrame({"a": expected.iloc[:3]})
    expected_frame.loc[3] = ["d"]
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual_frame.loc[3] = ["d"]
    assert_eq(expected_frame, actual_frame._fsproxy_slow)


def test_loc_append_list_preserves_columns_and_validates_length(monkeypatch):
    actual = xpd.DataFrame({"a": [1], "b": ["one"]})
    expected = pd.DataFrame({"a": [1], "b": ["one"]})
    expected.loc[1] = [2, "two"]
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[1] = [2, "two"]
        with pytest.raises(FallbackError) as err:
            actual.loc[2] = [3]
        assert isinstance(err.value.__cause__, ValueError)
        assert "mismatched columns" in str(err.value.__cause__)
    assert_eq(expected, actual._fsproxy_slow)
    with pytest.raises(ValueError, match="mismatched columns"):
        actual.loc[2] = [3]
    assert_eq(expected, actual._fsproxy_slow)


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


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 supports partial boolean column expansion",
)
@pytest.mark.parametrize(
    "rows,values", [(0, True), ([0, 1, 2], [True, False, True])]
)
def test_loc_partial_boolean_expansion_keeps_object_nan(
    monkeypatch, rows, values
):
    expected = pd.DataFrame(index=range(4))
    actual = xpd.DataFrame(index=range(4))
    expected.loc[rows, "data"] = values
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[rows, "data"] = values
        assert isinstance(actual._fsproxy_wrapped, cudf.DataFrame)
        assert np.isnan(actual["data"].iloc[3])
        assert actual["data"].dtypes == expected["data"].dtypes
        for comparison in ("eq", "ne"):
            result = getattr(actual["data"], comparison)(True)
            assert_eq(
                result._fsproxy_wrapped,
                getattr(expected["data"], comparison)(True),
            )
    assert actual["data"].dtype == expected["data"].dtype
    assert actual.dtypes.iloc[0] == expected.dtypes.iloc[0]
    result = actual._fsproxy_slow
    assert_eq(expected, result)
    assert result["data"].iloc[3] is np.nan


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


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 row expansion")
@pytest.mark.parametrize("index", [None, [], [1, 2, 3], pd.RangeIndex(3)])
def test_loc_empty_columns_new_row_stays_on_gpu(index, monkeypatch):
    expected = pd.DataFrame(index=index)
    actual = xpd.DataFrame(index=index)
    expected.loc[4] = 3
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[4] = 3
    assert_eq(expected, actual._fsproxy_slow)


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


def test_loc_new_interval_column_keeps_gpu(monkeypatch):
    expected = pd.DataFrame({"a": [1, 2]})
    actual = xpd.DataFrame({"a": [1, 2]})
    expected.loc[0, "span"] = pd.Interval(0, 1)
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[0, "span"] = pd.Interval(0, 1)
    assert_eq(actual._fsproxy_slow, expected)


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


@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
@pytest.mark.parametrize("dtype", [None, "bool", "boolean", "bool[pyarrow]"])
def test_loc_expanded_boolean_logical_ops(monkeypatch, op, dtype):
    expected, actual = _expand_boolean_row(monkeypatch)
    if dtype is None:
        right = other = True
    else:
        right = pd.Series([True, False, True], dtype=dtype)
        other = xpd.Series(right)
    forward = op(actual["y"], other)
    reverse = op(other, actual["y"])
    pd.testing.assert_series_equal(
        forward._fsproxy_slow, op(expected["y"], right)
    )
    pd.testing.assert_series_equal(
        reverse._fsproxy_slow, op(right, expected["y"])
    )


@pytest.mark.parametrize("value", [np.nan, np.float32(np.nan)])
def test_loc_expanded_boolean_missing_assignment(monkeypatch, value):
    expected, actual = _expand_boolean_row(monkeypatch)
    assert np.isnan(actual.y.where(actual.x > 1).iloc[0])
    assert np.isnan(actual[["y"]].mask(actual.x < 2).iloc[0, 0])
    for frame in (expected, actual):
        frame.loc[1, "y"] = value
    masked = actual.y.where(actual.x > 1, value)
    pd.testing.assert_series_equal(
        masked._fsproxy_slow, expected.y.where(expected.x > 1, value)
    )
    pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


def test_loc_expanded_boolean_inplace_where_integer(monkeypatch):
    with monkeypatch.context() as context:
        _, frame = _expand_boolean_row(context)
        series = frame["y"].copy()
    series.where([False, True, True], [7, 8, 9], inplace=True)
    expected = pd.Series([7, False, np.nan], dtype=object, name="y")
    pd.testing.assert_series_equal(series._fsproxy_slow, expected)


@pytest.mark.parametrize("other", [None, pd.NA, pd.NaT])
def test_loc_expanded_boolean_no_replacement(monkeypatch, other):
    expected, actual = _expand_boolean_row(monkeypatch)
    kept = actual.y.where(actual.x > 0, other)
    masked = actual.y.mask(actual.x < 0, other)
    pd.testing.assert_series_equal(kept._fsproxy_slow, expected.y)
    pd.testing.assert_series_equal(masked._fsproxy_slow, expected.y)


@pytest.mark.parametrize("value", [None, pd.NA, pd.NaT])
@pytest.mark.parametrize("operation", ["where", "mask", "loc"])
def test_loc_expanded_boolean_explicit_missing(monkeypatch, value, operation):
    with monkeypatch.context() as context:
        _, actual = _expand_boolean_row(context)

    def replace(frame):
        if operation == "loc":
            frame.loc[0, "y"] = value
            return frame["y"]
        if operation == "mask":
            return frame[["y"]].mask(frame.x < 2, value)["y"]
        return frame.y.where(frame.x > 1, value)

    with pytest.raises(MixedTypeError, match="requires object storage"):
        replace(actual._fsproxy_wrapped)
    result = replace(actual)
    assert result.iloc[0] is value
    assert result._fsproxy_slow.iloc[0] is value
    assert np.isnan(result.iloc[2])


@pytest.mark.parametrize("value", [None, pd.NA])
@pytest.mark.parametrize("operation", ["loc", "where", "inplace", "append"])
def test_loc_expanded_boolean_missing_elements(monkeypatch, value, operation):
    with monkeypatch.context() as context:
        _, actual = _expand_boolean_row(context)
        series = actual["y"]
    if operation == "loc":
        series.loc[[0, 1]] = [value, True]
    elif operation == "append":
        series.loc[3] = value
    else:
        result = series.where(
            [False, False, True],
            [value, True, True],
            inplace=operation == "inplace",
        )
        if operation == "where":
            series = result
    assert series.iloc[3 if operation == "append" else 0] is value
    assert np.isnan(series.iloc[2])


@pytest.mark.parametrize("filled", [False, True])
@pytest.mark.parametrize("side", ["left", "right", "both"])
def test_loc_expanded_boolean_arithmetic(filled, side):
    def add(module):
        frame = module.DataFrame({"a": [1, 2]})
        frame.loc[0, "flag"] = True
        if filled:
            frame.loc[1, "flag"] = False
        if side == "both":
            return frame["flag"] + frame["flag"]
        other = module.Series([True, False])
        if side == "left":
            return frame["flag"] + other
        return other + frame["flag"]

    expected = add(pd)
    actual = add(xpd)
    pd.testing.assert_series_equal(actual._fsproxy_slow, expected)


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


def test_loc_expanded_boolean_isin(monkeypatch):
    expected = pd.DataFrame({"a": [1, 2]})
    actual = xpd.DataFrame({"a": [1, 2]})
    expected.loc[0, "flag"] = True
    with monkeypatch.context() as m:
        m.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.loc[0, "flag"] = True
        for rows in (slice(1, None), slice(None, 1)):
            result = actual["flag"].iloc[rows].isin([True])
            assert_eq(
                result._fsproxy_wrapped,
                expected["flag"].iloc[rows].isin([True]),
            )
