# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("box", ["dict", "matrix"])
@pytest.mark.parametrize("dtype", [None, "float64", ">f8"])
@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize(
    "input_dtype,values", [(">i4", [1, 256]), (">f8", [1.0, np.nan, 256.0])]
)
def test_non_native_host_array_constructor(
    box, dtype, compatible, input_dtype, values
):
    values = np.array(values, dtype=input_dtype)
    data = {"a": values} if box == "dict" else values[:, None]
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.DataFrame(data, dtype=dtype)
        expected = pd.DataFrame(data, dtype=dtype)
        assert_eq(actual, expected)
        assert_eq(actual[list(expected.columns)], expected[expected.columns])


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize("dtype", [None, ">f8", "float64"])
def test_pandas_input_byteorder_override(box, dtype):
    values = np.array([1, -256, 1024], dtype=">i4")[::-1]
    source = pd.Series(values, index=[4, 2, 0], name="a")
    if box == "frame":
        source = source.to_frame()
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(
            cudf.DataFrame(source, dtype=dtype),
            pd.DataFrame(source, dtype=dtype),
        )


@pytest.mark.parametrize("compatible", [False, True])
def test_pandas_non_native_rows_use_native_selection(compatible):
    source = pd.DataFrame({"a": np.array([1.0, 2.0], dtype=">f8")})
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.DataFrame(source, index=[1])
    assert_eq(
        actual, pd.DataFrame({"a": np.array([2.0], dtype=">f8")}, index=[1])
    )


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


@pytest.mark.parametrize("compatible", [False, True])
def test_native_named_series_reindexes_before_cast(compatible):
    source = pd.Series(["1", "invalid"], name="a")
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.DataFrame(source, index=[0], dtype="int64")
    assert_eq(actual, pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize("columns", [[], ["other"]])
@pytest.mark.parametrize("compatible", [False, True])
def test_excluded_series_is_not_cast(columns, compatible):
    source = pd.Series(["invalid"], name="a")
    with cudf.option_context("mode.pandas_compatible", compatible):
        actual = cudf.DataFrame(source, columns=columns, dtype="int64")
    assert_eq(actual, pd.DataFrame(source, columns=columns, dtype="int64"))


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
def test_native_non_native_byteorder_input_values(dtype):
    values = np.array([0, 256], dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.Series(values)
    assert_eq(actual, pd.Series(values))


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
        assert_eq(cudf.Series(values), pd.Series(values))
        assert_eq(
            cudf.Series(values, dtype="int32"),
            pd.Series([1, 256], dtype="int32"),
        )


def test_native_frame_selects_rows_before_category_inference():
    source = pd.DataFrame({"a": np.array([1, 256], dtype=">i4")})
    with cudf.option_context("mode.pandas_compatible", False):
        result = cudf.DataFrame(source, index=[1], dtype="category")
    assert result["a"].cat.categories.to_pandas().tolist() == [256]
    assert result["a"].cat.codes.iloc[0] == 0


@pytest.mark.parametrize("compatible", [False, True])
def test_from_pandas_normalizes_non_native_frame(compatible):
    source = pd.DataFrame({"a": np.array([1, 256], dtype=">i4"), "b": [3, 4]})
    with cudf.option_context("mode.pandas_compatible", compatible):
        result = cudf.from_pandas(source)
    pd.testing.assert_frame_equal(
        result.to_pandas(), source.astype({"a": "=i4"})
    )
    assert source["a"].dtype == np.dtype(">i4")


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
def test_device_byteorder_is_native(dtype):
    values = np.array([1, 256, -5], dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", True):
        series = cudf.Series(values)
        assert series.dtype == values.dtype
        assert np.dtype(series.__cuda_array_interface__["typestr"]).isnative
        np.testing.assert_array_equal(series.values.get(), values)
        assert_eq(series + 1, pd.Series(values) + 1)
        for obj, expected in [
            (series, values),
            (series.to_frame(), values[:, None]),
            (
                cudf.DataFrame({"a": series, "b": series}),
                np.column_stack([values, values]),
            ),
        ]:
            host = obj.to_numpy()
            assert host.dtype == values.dtype
            np.testing.assert_array_equal(host, expected)
            device = obj.to_cupy()
            assert device.dtype.isnative
            np.testing.assert_array_equal(device.get(), expected)


@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("dtype", [">i4", ">u4"])
def test_non_native_integer_nulls(dtype, compatible):
    with cudf.option_context("mode.pandas_compatible", compatible):
        series = cudf.Series([1, None, 256], dtype=dtype)
        exported = series.to_pandas()
        assert exported.dtype == np.dtype(">f8")
        np.testing.assert_array_equal(
            exported.to_numpy(), [1.0, np.nan, 256.0]
        )
        target = "Int32" if dtype == ">i4" else "UInt32"
        pd.testing.assert_series_equal(
            series.to_pandas(nullable=True),
            pd.Series([1, None, 256], dtype=target),
        )


@pytest.mark.parametrize("compatible", [True, False])
@pytest.mark.parametrize("dtype", [">i4", ">f8", np.dtype(">i4")])
def test_to_cupy_non_native_dtype_argument(dtype, compatible):
    with cudf.option_context("mode.pandas_compatible", compatible):
        values = np.array([1, 256], dtype=">i4")
        series = cudf.Series(values)
        assert series.dtype == values.dtype
        for obj in (
            series,
            series.to_frame(),
            cudf.DataFrame({"a": series, "b": series}),
        ):
            device = obj.to_cupy(dtype=dtype)
            assert device.dtype == np.dtype(dtype).newbyteorder("=")
            np.testing.assert_array_equal(device.get(), obj.to_numpy())


@pytest.mark.parametrize("dtype", [">i8", ">f4"])
def test_non_native_column_serialization(dtype):
    source = cudf.Series(np.array([1, 256, -4], dtype=dtype))
    column = source._column
    header, frames = column.serialize()
    assert np.dtype(header["dtype"]).isnative
    restored = type(column).deserialize(header, frames)
    assert restored.dtype == np.dtype(dtype)
    assert_eq(cudf.Series._from_column(restored), source)
    # Older readers only see the native storage dtype.
    header.pop("logical-dtype")
    native = type(column).deserialize(header, frames)
    assert native.dtype.isnative
    assert_eq(cudf.Series._from_column(native), source.astype(native.dtype))
