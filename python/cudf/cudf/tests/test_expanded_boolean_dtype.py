# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.errors import MixedTypeError
from cudf.testing._utils import expect_warning_if


def _expand_boolean_frame(module):
    frame = module.DataFrame({"x": [1.0], "y": [True]})
    with expect_warning_if(
        module is pd and PANDAS_GE_31,
        pd.errors.Pandas4Warning,
        match="Setting an item of incompatible dtype",
    ):
        frame.loc[1, "x"] = 2.0
    return frame


@pytest.mark.parametrize("value", [None, pd.NA])
@pytest.mark.parametrize("operation", ["loc", "append", "where", "inplace"])
def test_expanded_boolean_missing_replacement(value, operation):
    with cudf.option_context("mode.pandas_compatible", True):
        series = _expand_boolean_frame(cudf)["y"]
        with pytest.raises(MixedTypeError, match="requires object storage"):
            if operation == "loc":
                series.loc[[0, 1]] = [value, True]
            elif operation == "append":
                series.loc[2] = value
            else:
                series.where(
                    [False, False],
                    [value, True],
                    inplace=operation == "inplace",
                )
        assert series.to_arrow().to_pylist() == [True, None]


@pytest.mark.parametrize("other", [7, [7, 8]])
@pytest.mark.parametrize("inplace", [False, True])
def test_expanded_boolean_integer_replacement(other, inplace):
    with cudf.option_context("mode.pandas_compatible", True):
        series = _expand_boolean_frame(cudf)["y"]
        with pytest.raises(MixedTypeError, match="requires object storage"):
            series.where([False, True], other, inplace=inplace)
        assert series.to_arrow().to_pylist() == [True, None]


def test_expanded_boolean_nan_replacement():
    with cudf.option_context("mode.pandas_compatible", True):
        series = _expand_boolean_frame(cudf)["y"]
        kept = series.where([True, False], [None, True])
        assert kept.to_arrow().to_pylist() == [True, True]
        series.loc[[0, 1]] = series.iloc[::-1].reset_index(drop=True)
        assert series.to_arrow().to_pylist() == [None, True]
        series.loc[[0, 1]] = [False, np.nan]
        other = series.iloc[::-1].reset_index(drop=True)
        replaced = series.where([False, False], other)
        assert replaced.to_arrow().to_pylist() == [None, False]
        series.loc[2] = np.nan
        assert series.to_arrow().to_pylist() == [False, None, None]


@pytest.mark.parametrize("columns", ["y", ["y"], ["x", "y"]])
def test_expanded_boolean_to_numpy(columns):
    obj = _expand_boolean_frame(cudf)[columns]
    for values in (obj, obj.iloc[:1]):
        result = values.to_numpy()
        assert result.dtype == np.dtype(object)
        flags = result if result.ndim == 1 else result[:, -1]
        assert flags[0] is True
        if len(values) > 1:
            assert np.isnan(flags[1])


@pytest.mark.parametrize("columns", ["y", ["y"]])
@pytest.mark.parametrize(
    "kwargs", [{"na_value": None}, {"dtype": bool, "na_value": False}]
)
def test_expanded_boolean_to_numpy_options(columns, kwargs):
    actual = _expand_boolean_frame(cudf)[columns].to_numpy(**kwargs)
    expected = _expand_boolean_frame(pd)[columns].to_numpy(**kwargs)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("na_value", [None, pd.NA])
def test_expanded_boolean_to_numpy_mixed_missing(na_value):
    frame = _expand_boolean_frame(cudf)
    frame["x"] = [1.0, None]
    frame["valid_nan"] = cudf.Series([1.0, np.nan], nan_as_null=False)
    frame["integer"] = cudf.Series([1, None], dtype="Int64")
    frame["text"] = cudf.Series(["a", None], dtype="string")
    frame["complete"] = [1, 2]
    result = frame.to_numpy(na_value=na_value)
    assert result[0].tolist() == [1.0, True, 1.0, 1, "a", 1]
    assert all(value is na_value for value in result[1, :-1])
    assert result[1, -1] == 2


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_expanded_boolean_to_numpy_with_temporal(kind):
    frame = _expand_boolean_frame(cudf)
    frame["x"] = np.array([1, "NaT"], dtype=f"{kind}[ns]")
    result = frame.to_numpy()
    assert result[0, 0] == frame.to_pandas().to_numpy()[0, 0]
    assert result[1, 0] is pd.NaT
    assert result[0, 1] is True
    assert np.isnan(result[1, 1])
    for value in (None, pd.NA, np.nan, -1, "missing"):
        temporal, flag = frame.to_numpy(na_value=value)[1]
        if value is None or value is pd.NA:
            assert temporal is flag is value
        else:
            np.testing.assert_equal(temporal, value)
            np.testing.assert_equal(flag, value)


@pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rows", [slice(None), slice(0), slice(1, None)])
@pytest.mark.parametrize("as_series", [False, True])
def test_expanded_boolean_concat(dtype, reverse, rows, as_series):
    def concat(module):
        plain = module.DataFrame({"y": [False]}, dtype=dtype)
        expanded = _expand_boolean_frame(module).iloc[rows]
        frames = [plain, expanded[["y"]]]
        if reverse:
            frames.reverse()
        if as_series:
            frames = [frame["y"] for frame in frames]
        return module.concat(frames, ignore_index=True)

    actual = concat(cudf)
    expected = concat(pd)
    if as_series:
        pd.testing.assert_series_equal(actual.to_pandas(), expected)
    else:
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("empty", [0, 1])
def test_expanded_boolean_concat_empty_series(empty):
    inputs = [
        _expand_boolean_frame(cudf)["y"],
        cudf.Series([False], dtype="boolean", name="y"),
    ]
    inputs[empty] = inputs[empty].iloc[:0]
    actual = cudf.concat(inputs)
    expected = pd.concat([obj.to_pandas() for obj in inputs])
    pd.testing.assert_series_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("dtype", ["bool", "boolean", "bool[pyarrow]"])
@pytest.mark.parametrize("values", [[None], [False, None]])
@pytest.mark.parametrize("as_series", [False, True])
def test_expanded_boolean_concat_distinct_nulls(dtype, values, as_series):
    with cudf.option_context("mode.pandas_compatible", True):
        expanded = _expand_boolean_frame(cudf)["y"]
        other = cudf.Series(values, dtype=dtype, name="y")
        if not as_series:
            expanded, other = expanded.to_frame(), other.to_frame()
        for inputs in ([expanded, other], [other, expanded]):
            with pytest.raises(MixedTypeError):
                cudf.concat(inputs, ignore_index=True)


@pytest.mark.parametrize("as_series", [False, True])
@pytest.mark.parametrize("filled", [False, True])
def test_expanded_boolean_cast_without_copy(as_series, filled):
    def cast(frame, dtype):
        if as_series:
            return frame["y"].astype(dtype, copy=False).to_frame()
        return frame.astype({"y": dtype}, copy=False)

    actual = _expand_boolean_frame(cudf)
    expected = _expand_boolean_frame(pd)
    if filled:
        for frame in (actual, expected):
            frame.loc[1, "y"] = False
    plain = cast(actual, bool)
    expected_plain = expected.astype({"y": bool})
    if as_series:
        expected_plain = expected_plain[["y"]]
    pd.testing.assert_frame_equal(plain.to_pandas(), expected_plain)
    restored = cast(plain, actual["y"].dtype)
    pd.testing.assert_frame_equal(
        restored.to_pandas(), expected_plain.astype({"y": object})
    )
    if not as_series:
        plain.loc[0, "x"] = 3.0
    pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("copy", [False, True])
def test_expanded_boolean_cast_to_object(compatible, copy):
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = _expand_boolean_frame(cudf)
        expected = _expand_boolean_frame(pd)
        result = actual.astype({"y": object}, copy=copy)
        pd.testing.assert_frame_equal(result.to_pandas(), expected)
        flags = actual["y"].astype(np.dtype("object"), copy=copy)
        pd.testing.assert_series_equal(flags.to_pandas(), expected["y"])
        result.loc[0, "y"] = False
        pd.testing.assert_frame_equal(actual.to_pandas(), expected)


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("filled", [False, True])
def test_expanded_boolean_serialize(compatible, filled):
    with cudf.option_context("mode.pandas_compatible", compatible):
        expected = _expand_boolean_frame(pd)
        actual = _expand_boolean_frame(cudf)
        if filled:
            for frame in (expected, actual):
                frame.loc[1, "y"] = False
        result = cudf.DataFrame.host_deserialize(*actual.host_serialize())
        pd.testing.assert_frame_equal(result.to_pandas(), expected)
        pd.testing.assert_series_equal(result.dtypes, expected.dtypes)
        selected = result.select_dtypes(include=[result.dtypes["y"]])
        pd.testing.assert_frame_equal(selected.to_pandas(), expected[["y"]])
        plain = result["y"].astype(bool)
        expected_plain = expected["y"].astype(bool)
        pd.testing.assert_series_equal(plain.to_pandas(), expected_plain)
        pd.testing.assert_series_equal(
            plain.astype(result["y"].dtype).to_pandas(),
            expected_plain.astype(expected["y"].dtype),
        )
        if not filled:
            assert np.isnan(result.loc[1, "y"])


@pytest.mark.parametrize("as_series", [False, True])
def test_expanded_boolean_equals(as_series):
    marked = _expand_boolean_frame(cudf).iloc[:1][["y"]]
    if as_series:
        marked = marked["y"]
    plain = marked.astype(bool)
    assert not marked.equals(plain)
    assert not plain.equals(marked)
    assert marked.equals(marked.copy())
    assert marked._columns[0].equals(plain._columns[0], check_dtypes=False)
