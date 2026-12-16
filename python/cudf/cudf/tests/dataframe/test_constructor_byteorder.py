# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("box", ["dict", "matrix"])
@pytest.mark.parametrize("dtype", [None, "float64"])
@pytest.mark.parametrize("compatible", [False, True])
def test_non_native_host_array_constructor(box, dtype, compatible):
    values = np.array([1.0, 256.0], dtype=">f8")
    data = {"a": values} if box == "dict" else values[:, None]
    with cudf.option_context("mode.pandas_compatible", compatible):
        if compatible and dtype is None:
            with pytest.raises(NotImplementedError, match="byte-order"):
                cudf.DataFrame(data)
        else:
            actual = cudf.DataFrame(data, dtype=dtype)
            native_data = (
                {"a": values.astype("float64")}
                if box == "dict"
                else values.astype("float64")[:, None]
            )
            assert_eq(actual, pd.DataFrame(native_data, dtype=dtype))


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize("dtype", [None, ">f8", "float64"])
def test_pandas_input_byteorder_override(box, dtype):
    values = np.array([1, -256, 1024], dtype=">i4")[::-1]
    source = pd.Series(values, index=[4, 2, 0], name="a")
    if box == "frame":
        source = source.to_frame()
    with cudf.option_context("mode.pandas_compatible", True):
        if dtype != "float64":
            with pytest.raises(NotImplementedError, match="byte-order"):
                cudf.DataFrame(source, dtype=dtype)
        else:
            assert_eq(
                cudf.DataFrame(source, dtype=dtype),
                pd.DataFrame(source, dtype=dtype),
            )


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize("rows", [[0], [1]])
def test_pandas_non_native_rows_selected_before_cast(rows, box):
    source = pd.Series(np.array([1.0, np.nan], dtype=">f8"))
    if box == "frame":
        source = source.to_frame()
    kwargs = {"index": rows, "dtype": "int64"}
    # pandas' row selection on a non-native buffer can raise before the cast.
    with cudf.option_context("mode.pandas_compatible", True):
        try:
            expected = pd.DataFrame(source, **kwargs)
        except ValueError as err:
            with pytest.raises(type(err)) as caught:
                cudf.DataFrame(source, **kwargs)
            assert str(caught.value) == str(err)
        else:
            assert_eq(cudf.DataFrame(source, **kwargs), expected)


def test_pandas_non_native_rows_use_native_selection_in_default_mode():
    source = pd.DataFrame({"a": np.array([1.0, 2.0], dtype=">f8")})
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.DataFrame(source, index=[1])
    assert_eq(actual, pd.DataFrame({"a": [2.0]}, index=[1]))


@pytest.mark.parametrize(
    "dtype,values", [(">i4", [1, 256]), (">f8", [1.0, np.nan, 256.0])]
)
def test_from_pandas_normalizes_non_native_series(dtype, values):
    source = pd.Series(np.array(values, dtype=dtype), name="value")
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.from_pandas(source)
    assert result._column.null_count == 0
    pd.testing.assert_series_equal(
        result.to_pandas(), source.astype(np.dtype(dtype).newbyteorder("="))
    )


@pytest.mark.parametrize("values", [[1.0, np.nan], ["1", "invalid"]])
@pytest.mark.parametrize("compatible", [True, False])
def test_pandas_unnamed_series_selected_before_dtype_cast(values, compatible):
    source = pd.Series(values, index=["keep", "drop"])
    kwargs = {"index": ["keep", "keep"], "dtype": "int64"}
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.DataFrame(source, **kwargs)
    assert_eq(actual, pd.DataFrame(source, **kwargs))


def test_pandas_named_series_cast_before_row_selection():
    source = pd.Series(["1", "invalid"], name="a")
    kwargs = {"index": [0], "dtype": "int64"}
    with pytest.raises(ValueError):
        pd.DataFrame(source, **kwargs)
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(ValueError):
            cudf.DataFrame(source, **kwargs)
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.DataFrame(source, **kwargs)
    assert_eq(actual, pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
def test_native_non_native_byteorder_input_values(dtype):
    values = np.array([0, 256], dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.Series(values)
    assert_eq(actual, pd.Series(values.astype(values.dtype.newbyteorder("="))))


@pytest.mark.parametrize("columns", [["ok"], ["missing", "ok"], []])
def test_pandas_frame_constructor_projects_before_column_conversion(columns):
    source = pd.DataFrame(
        {"be": np.array([1, 256], dtype=">i4"), "ok": [2, 3]}
    )
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.DataFrame(source, columns=columns)
    assert_eq(actual, pd.DataFrame(source, columns=columns))


@pytest.mark.parametrize("compatible", [False, True])
def test_series_dict_dtype_attribute_is_unrelated_to_storage(compatible):
    class Records(dict):
        @property
        def dtype(self):
            raise AssertionError("dictionary dtype accessed")

    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.Series(Records(a=1, b=2))
    assert_eq(actual, pd.Series({"a": 1, "b": 2}))


def test_non_native_drop_labels():
    with cudf.option_context("mode.pandas_compatible", True):
        df = cudf.DataFrame({"a": [1, 2]})
        result = df.drop(index=np.array([1], dtype=">i4"))
    assert_eq(result, df.iloc[:1])


def test_non_native_numpy_extension_array():
    values = pd.arrays.NumpyExtensionArray(np.array([1, 256], dtype=">i4"))
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(NotImplementedError, match="byte-order"):
            cudf.Series(values)
        assert_eq(
            cudf.Series(values, dtype="int32"),
            pd.Series([1, 256], dtype="int32"),
        )
