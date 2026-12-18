# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import cupy as cp
import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize("dtype", ["int64", "float64", "datetime64[ns]"])
@pytest.mark.parametrize(
    "rows", [[2, 0], slice(1, 4), range(2), [True, False, True, False]]
)
@pytest.mark.parametrize("box", [np.asarray, cudf.Series, cudf.Index])
def test_frame_iloc_single_column_vector_assignment(dtype, rows, box):
    values = np.arange(12, dtype="int64").reshape(4, 3).astype(dtype)
    expected = pd.DataFrame(values)
    replacement = np.arange(100, 100 + len(values[rows]), dtype="int64")
    replacement = replacement.astype(dtype)
    actual = cudf.DataFrame(values)
    if PANDAS_GE_31 or isinstance(rows, range):
        expected.iloc[rows, [1]] = replacement
        actual.iloc[rows, [1]] = box(replacement)
    else:
        # pandas 3.0 reports an internal AssertionError for datetimes.
        with pytest.raises((ValueError, AssertionError)):
            expected.iloc[rows, [1]] = replacement
        with pytest.raises(ValueError):
            actual.iloc[rows, [1]] = box(replacement)
    assert_eq(expected, actual)


@pytest.mark.parametrize("box", [np.asarray, cp.asarray])
def test_frame_iloc_single_column_nan_vector(box):
    expected = pd.DataFrame(np.arange(12).reshape(4, 3))
    actual = cudf.from_pandas(expected)
    replacement = np.array([100.0, np.nan])
    expected.iloc[[2, 0], [1]] = replacement
    actual.iloc[[2, 0], [1]] = box(replacement)
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "dtype,columns,raises",
    [
        (None, slice(None), True),
        ("Int64", slice(None), True),
        ("int64", slice(None), False),
        (None, [0], False),
    ],
)
def test_frame_iloc_singleton_vector_broadcast(dtype, columns, raises):
    expected = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}, dtype=dtype)
    actual = cudf.from_pandas(expected)
    value = np.array([9])
    for frame in (expected, actual):
        if raises:
            with pytest.raises(ValueError, match="equal len"):
                frame.iloc[:, columns] = value
        else:
            frame.iloc[:, columns] = value
    assert_eq(actual, expected)


@pytest.mark.parametrize("rows", [np.array(0), np.array([[0], [1]])])
@pytest.mark.parametrize("value", [100, [1.0, 2.0]])
def test_frame_iloc_rejects_non_1d_rows_with_list_columns(rows, value):
    expected = pd.DataFrame(np.zeros((4, 3)))
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(
            ValueError, match="Cross index must be 1 dimensional"
        ):
            frame.iloc[rows, [1]] = value
    assert_eq(expected, actual)


@pytest.mark.parametrize("dtype", ["int64", "datetime64[ns]"])
@pytest.mark.parametrize("rows", [[2, 0], slice(None, None, -1)])
@pytest.mark.parametrize(
    "columns",
    [slice(None, None, -1), slice(None, None, -2), slice(1, None, -1)],
)
def test_frame_iloc_reverse_columns_assignment(dtype, rows, columns):
    values = np.arange(12, dtype="int64").reshape(4, 3).astype(dtype)
    expected = values.copy()
    width = expected[:, columns].shape[1]
    replacement = np.arange(100, 100 + width, dtype="int64").astype(dtype)
    expected[rows, columns] = replacement
    actual = cudf.DataFrame(values)
    actual.iloc[rows, columns] = replacement
    assert_eq(pd.DataFrame(expected), actual)


@pytest.mark.parametrize(
    "kind", ["Int64", "int64[pyarrow]", "rows", "columns"]
)
@pytest.mark.parametrize("key", [(range(2), range(2)), ([2, 0], [0])])
def test_iloc_split_assignment(kind, key):
    expected = pd.DataFrame(np.arange(6).reshape(3, 2))
    if kind in {"rows", "columns"}:
        labels = pd.MultiIndex.from_product(
            [["a"], range(3 if kind == "rows" else 2)]
        )
        if kind == "rows":
            expected.index = labels
        else:
            expected.columns = labels
    else:
        expected = expected.astype(kind)
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.iloc[key] = np.array([100, 101])
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "key",
    [
        (range(2), range(2)),
        (range(2), [0, 1]),
        ([1, 0], range(2)),
        (range(2), np.array([1, 0])),
        (np.array([0, 1]), range(2)),
        (pd.Series([1, 0]), range(2)),
        ([True, True], range(2)),
        ([0, 1], [0, 1]),
    ],
)
@pytest.mark.parametrize("dtype", ["int64", "Int64"])
def test_iloc_range_with_position_vector(key, dtype):
    expected = pd.DataFrame(np.arange(4).reshape(2, 2), dtype=dtype)
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.iloc[key] = np.array([100, 101])
    assert_eq(actual, expected)


@pytest.mark.parametrize("dtype", ["int64", "float64"])
@pytest.mark.parametrize(
    "nrows,value",
    [
        (2, None),
        (2, pd.NA),
        (2, np.nan),
        (2, 100),
        (3, None),
        (3, pd.NA),
        (3, 100),
    ],
)
def test_iloc_scalar_ranges(nrows, dtype, value):
    expected = pd.DataFrame(np.arange(12).reshape(4, 3).astype(dtype))
    actual = cudf.from_pandas(expected)
    key = range(nrows), range(2)
    for frame in (expected, actual):
        if nrows != 2 and value is not None and value is not pd.NA:
            with pytest.raises(IndexError, match="shape mismatch"):
                frame.iloc[key] = value
        else:
            frame.iloc[key] = value
    assert_eq(actual, expected)


@pytest.mark.parametrize(
    "values,dtype",
    [
        ([None, 100], object),
        ([100, 101], object),
        ([None, 100], "Int64"),
        ([100, 101], "Int64"),
        ([100, 101], "float64"),
        ([100, 101], "Float64"),
    ],
)
def test_iloc_ranges_with_series(values, dtype):
    expected = pd.DataFrame(np.arange(12).reshape(4, 3))
    actual = cudf.from_pandas(expected)
    replacement = pd.Series(values, dtype=dtype)
    for frame in (expected, actual):
        frame.iloc[range(2), range(2)] = replacement
    assert_eq(actual, expected)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("box", [list, tuple, np.asarray, cp.asarray])
@pytest.mark.parametrize(
    "values", [[100, 101], [100.0, 101.0], [100.0, np.nan]]
)
def test_iloc_ranges_vector_dtype(dtype, box, values):
    expected = pd.DataFrame(np.arange(12, dtype=dtype).reshape(4, 3))
    actual = cudf.from_pandas(expected)
    key = range(2), range(2)
    expected.iloc[key] = (
        np.asarray(values) if box is cp.asarray else box(values)
    )
    actual.iloc[key] = box(values)
    assert_eq(actual, expected)


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
@pytest.mark.parametrize("fraction", [0, 1])
def test_iloc_paired_temporal_precision(kind, fraction):
    expected = pd.DataFrame(np.arange(4).reshape(2, 2).astype(f"{kind}[s]"))
    actual = cudf.from_pandas(expected)
    value = pd.Series([10**9 + fraction, 2 * 10**9], dtype=f"{kind}[ns]")
    for frame in (expected, actual):
        if fraction:
            with pytest.raises(TypeError, match="Invalid value"):
                frame.iloc[range(2), range(2)] = value
        else:
            frame.iloc[range(2), range(2)] = value
    assert_eq(actual, expected)


def test_iloc_paired_ranges_reject_matrix():
    expected = pd.DataFrame(np.arange(12).reshape(4, 3))
    actual = cudf.from_pandas(expected)
    replacement = np.arange(100, 104).reshape(2, 2)
    for frame in (expected, actual):
        with pytest.raises(ValueError):
            frame.iloc[range(2), range(2)] = replacement
    assert_eq(actual, expected)


@pytest.mark.parametrize("shape", [(1, 2), (2, 1), (2, 2), (3, 2)])
@pytest.mark.parametrize("mixed", [True, False])
def test_iloc_matrix_shape(shape, mixed):
    expected = pd.DataFrame(
        {"a": [1, 2], "b": [3.0, 4.0]} if mixed else np.arange(4).reshape(2, 2)
    )
    actual = cudf.from_pandas(expected)
    value = np.arange(10, 10 + np.prod(shape)).reshape(shape)
    for frame in (expected, actual):
        if shape[0] > 2 or (mixed and shape[1] == 1):
            with pytest.raises((ValueError, TypeError)):
                frame.iloc[[0, 1], :] = value
        else:
            frame.iloc[[0, 1], :] = value
    assert_eq(expected, actual)


@pytest.mark.parametrize("width", [1, 2, 3])
def test_iloc_split_dataframe_columns_by_position(width):
    expected = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    actual = cudf.from_pandas(expected)
    value = pd.DataFrame(
        {"a": [10, 20], "b": [30.5, 40.5], "c": [50, 60]}
    ).iloc[:, :width]
    value.columns = ["x"] * width
    if width < 2:
        with pytest.raises(IndexError):
            actual.iloc[:, :] = value
    else:
        for frame in (expected, actual):
            frame.iloc[:, :] = value
    assert_eq(expected, actual)


def test_iloc_preserves_multiindex_columns():
    columns = pd.MultiIndex([["b", "a", "unused"], [0, 1]], [[0, 1], [0, 1]])
    expected = pd.DataFrame([[1, 2]], columns=columns)
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.iloc[:, :] = 99
    assert_eq(actual, expected)
    assert_eq(actual.columns.levels[0], columns.levels[0])
    np.testing.assert_array_equal(actual.columns.codes[0], columns.codes[0])


def test_iloc_reversed_assignment_preserves_prior_selection():
    expected = pd.DataFrame(np.arange(6).reshape(3, 2))
    actual = cudf.from_pandas(expected)
    previous = actual[[0, 1]]
    original = expected.copy()
    for frame in (expected, actual):
        frame.iloc[[2, 0], ::-1] = np.array([[10, 20], [30, 40]])
    assert_eq(actual, expected)
    assert_eq(previous, original)


def test_iloc_numpy_integer_row_position():
    expected = pd.DataFrame({"a": [1]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.iloc[np.int64(0), [0]] = 7
    assert_eq(expected, actual)


@pytest.mark.parametrize("shape", [(2,), (2, 1), (2, 2)])
def test_iloc_datetime_array_rectangle(shape):
    from zoneinfo import ZoneInfo

    def array(values):
        return (
            pd.array(values.ravel().view("datetime64[ns]"))
            .tz_localize(ZoneInfo("UTC"))
            .reshape(values.shape)
        )

    values = np.arange(12, dtype="int64").reshape(4, 3)
    replacement = np.arange(100, 100 + np.prod(shape), dtype="int64").reshape(
        shape
    )
    expected = pd.DataFrame(array(values))
    frame = cudf.from_pandas(expected)
    for target in (expected, frame):
        target.iloc[[0, 1], [0, 1]] = array(replacement)
    assert_eq(expected, frame)


def test_iloc_reversed_columns_zero_dimensional_row():
    expected = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, copy=False)
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(TypeError, match="unsized object"):
            frame.iloc[np.array(0), ::-1] = 99
    assert_eq(expected, actual)


@pytest.mark.parametrize("columns", [slice(None, None, -1), [2, 0]])
def test_iloc_dataframe_assigns_by_position(columns):
    expected = pd.DataFrame(np.arange(6).reshape(2, 3), columns=list("abc"))
    actual = cudf.from_pandas(expected)
    width = len(expected.columns[columns])
    replacement = pd.DataFrame(
        np.arange(100, 100 + 2 * width).reshape(2, width),
        columns=list("abc")[:width],
    )
    expected.iloc[::-1, columns] = replacement
    actual.iloc[::-1, columns] = cudf.from_pandas(replacement)
    assert_eq(expected, actual)


@pytest.mark.parametrize("use_pandas", [True, False])
@pytest.mark.parametrize("dtype", ["float64", "int32", "Int64"])
def test_iloc_range_assignment_with_mixed_frame(use_pandas, dtype):
    expected = pd.DataFrame(np.arange(4).reshape(2, 2))
    actual = cudf.from_pandas(expected)
    replacement = pd.DataFrame(
        {"a": [10, 20], "b": pd.Series([30, 40], dtype=dtype)}
    )
    key = range(2), range(2)
    expected.iloc[key] = replacement
    actual.iloc[key] = (
        replacement if use_pandas else cudf.from_pandas(replacement)
    )
    assert_eq(actual, expected)


@pytest.mark.parametrize("rows", [slice(None, None, -1), slice(0, 1)])
def test_iloc_failed_assignment_is_atomic(rows):
    expected = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0], "c": ["x", "y"]})
    actual = cudf.from_pandas(expected)
    with pytest.raises(TypeError):
        actual.iloc[rows, :] = 42
    assert_eq(expected, actual)


@pytest.mark.parametrize("fraction", [0, 1])
def test_iloc_datetime_array_precision(fraction):
    expected = pd.DataFrame(np.arange(4).reshape(2, 2).astype("datetime64[s]"))
    actual = cudf.from_pandas(expected)
    values = np.arange(100, 104) * 10**9 + fraction
    replacement = pd.array(values.astype("datetime64[ns]")).reshape(2, 2)
    for frame in (expected, actual):
        if fraction:
            with pytest.raises(TypeError, match="Invalid value"):
                frame.iloc[[0, 1], [0, 1]] = replacement
        else:
            frame.iloc[[0, 1], [0, 1]] = replacement
    assert_eq(expected, actual)


def test_iloc_single_column_broadcast_does_not_gather(monkeypatch):
    expected = pd.DataFrame(np.arange(20).reshape(10, 2))
    actual = cudf.from_pandas(expected)

    def unexpected_gather(*args, **kwargs):
        pytest.fail("Assignment must not gather the selected data")

    with monkeypatch.context() as context:
        context.setattr(cudf.DataFrame, "_gather", unexpected_gather)
        for frame in (expected, actual):
            frame.iloc[range(0, 10, 2), [1]] = np.array([99])
    assert_eq(expected, actual)


@pytest.fixture(scope="module")
def multiindex_iloc_frames():
    rng = np.random.default_rng(seed=0)
    pdf = pd.DataFrame(rng.random(size=(7, 5)))
    pdf.index = pd.MultiIndex(
        [
            ["a", "b", "c"],
            ["house", "store", "forest"],
            ["clouds", "clear", "storm"],
            ["fire", "smoke", "clear"],
            [
                np.datetime64("2001-01-01", "ns"),
                np.datetime64("2002-01-01", "ns"),
                np.datetime64("2003-01-01", "ns"),
            ],
        ],
        [
            [0, 0, 0, 0, 1, 1, 2],
            [1, 1, 1, 1, 0, 0, 2],
            [0, 0, 2, 2, 2, 0, 1],
            [0, 0, 0, 1, 2, 0, 1],
            [1, 0, 1, 2, 0, 0, 1],
        ],
        names=["alpha", "location", "weather", "sign", "timestamp"],
    )
    gdf = cudf.from_pandas(pdf)
    return pdf, gdf


def test_multiindex_iloc_fixture_indices(multiindex_iloc_frames):
    pdf, gdf = multiindex_iloc_frames
    assert_eq(pdf.index, gdf.index)


@pytest.mark.parametrize(
    "iloc_rows",
    [
        0,
        1,
        slice(None, 0),
        slice(None, 1),
        slice(0, 1),
        slice(1, 2),
        slice(0, 2),
        slice(0, None),
        slice(1, None),
    ],
)
@pytest.mark.parametrize(
    "iloc_columns",
    [
        0,
        1,
        slice(None, 0),
        slice(None, 1),
        slice(0, 1),
        slice(1, 2),
        slice(0, 2),
        slice(0, None),
        slice(1, None),
    ],
)
def test_multiindex_iloc(multiindex_iloc_frames, iloc_rows, iloc_columns):
    pdf, gdf = multiindex_iloc_frames
    presult = pdf.iloc[iloc_rows, iloc_columns]
    gresult = gdf.iloc[iloc_rows, iloc_columns]
    if isinstance(gresult, cudf.DataFrame):
        assert_eq(
            presult, gresult, check_index_type=False, check_column_type=False
        )
    else:
        assert_eq(presult, gresult, check_index_type=False, check_dtype=False)


def test_multiindex_iloc_scalar():
    arrays = [["a", "a", "b", "b"], [1, 2, 3, 4]]
    tuples = list(zip(*arrays, strict=True))
    idx = cudf.MultiIndex.from_tuples(tuples)
    rng = np.random.default_rng(0)
    gdf = cudf.DataFrame({"first": rng.random(4), "second": rng.random(4)})
    gdf.index = idx

    pdf = gdf.to_pandas()
    assert_eq(pdf.iloc[3], gdf.iloc[3])


@pytest.mark.parametrize(
    "iloc_rows",
    [
        0,
        1,
        slice(None, 0),
        slice(None, 1),
        slice(0, 1),
        slice(1, 2),
        slice(0, 2),
        slice(0, None),
        slice(1, None),
    ],
)
@pytest.mark.parametrize(
    "iloc_columns",
    [
        0,
        1,
        slice(None, 0),
        slice(None, 1),
        slice(0, 1),
        slice(1, 2),
        slice(0, 2),
        slice(0, None),
        slice(1, None),
    ],
)
def test_multicolumn_iloc(multiindex_iloc_frames, iloc_rows, iloc_columns):
    pdf, gdf = multiindex_iloc_frames
    pdf = pdf.T
    gdf = gdf.T
    presult = pdf.iloc[iloc_rows, iloc_columns]
    gresult = gdf.iloc[iloc_rows, iloc_columns]
    if hasattr(gresult, "name") and isinstance(gresult.name, tuple):
        name = gresult.name[len(gresult.name) - 1]
        if isinstance(name, str) and "cudf" in name:
            gresult.name = name
    if isinstance(presult, pd.DataFrame):
        assert_eq(
            presult, gresult, check_index_type=False, check_column_type=False
        )
    else:
        assert_eq(presult, gresult, check_index_type=False, check_dtype=False)


def test_multiindex_multicolumn_zero_row_slice():
    gdf = cudf.DataFrame(
        {"x": [1, 5, 3, 4, 1], "y": [1, 1, 2, 2, 5], "z": [1, 2, 3, 4, 5]}
    )
    pdf = gdf.to_pandas()
    gdg = gdf.groupby(["x", "y"]).agg({"z": ["count"]}).iloc[:0]
    pdg = pdf.groupby(["x", "y"]).agg({"z": ["count"]}).iloc[:0]
    assert_eq(pdg, gdg, check_dtype=False)


def test_dataframe_iloc():
    nelem = 20
    rng = np.random.default_rng(seed=0)
    data = {
        "a": rng.integers(low=0, high=100, size=nelem).astype(np.int32),
        "b": rng.random(nelem).astype(np.float32),
    }
    gdf = cudf.DataFrame(data)
    pdf = pd.DataFrame(data)

    assert_eq(gdf.iloc[-1:1], pdf.iloc[-1:1])
    assert_eq(gdf.iloc[nelem - 1 : -1], pdf.iloc[nelem - 1 : -1])
    assert_eq(gdf.iloc[0 : nelem - 1], pdf.iloc[0 : nelem - 1])
    assert_eq(gdf.iloc[0:nelem], pdf.iloc[0:nelem])
    assert_eq(gdf.iloc[1:1], pdf.iloc[1:1])
    assert_eq(gdf.iloc[1:2], pdf.iloc[1:2])
    assert_eq(gdf.iloc[nelem - 1 : nelem + 1], pdf.iloc[nelem - 1 : nelem + 1])
    assert_eq(gdf.iloc[nelem : nelem * 2], pdf.iloc[nelem : nelem * 2])

    assert_eq(gdf.iloc[-1 * nelem], pdf.iloc[-1 * nelem])
    assert_eq(gdf.iloc[-1], pdf.iloc[-1])
    assert_eq(gdf.iloc[0], pdf.iloc[0])
    assert_eq(gdf.iloc[1], pdf.iloc[1])
    assert_eq(gdf.iloc[nelem - 1], pdf.iloc[nelem - 1])

    # Repeat the above with iat[]
    assert_eq(gdf.iloc[-1:1], gdf.iat[-1:1])
    assert_eq(gdf.iloc[nelem - 1 : -1], gdf.iat[nelem - 1 : -1])
    assert_eq(gdf.iloc[0 : nelem - 1], gdf.iat[0 : nelem - 1])
    assert_eq(gdf.iloc[0:nelem], gdf.iat[0:nelem])
    assert_eq(gdf.iloc[1:1], gdf.iat[1:1])
    assert_eq(gdf.iloc[1:2], gdf.iat[1:2])
    assert_eq(gdf.iloc[nelem - 1 : nelem + 1], gdf.iat[nelem - 1 : nelem + 1])
    assert_eq(gdf.iloc[nelem : nelem * 2], gdf.iat[nelem : nelem * 2])

    assert_eq(gdf.iloc[-1 * nelem], gdf.iat[-1 * nelem])
    assert_eq(gdf.iloc[-1], gdf.iat[-1])
    assert_eq(gdf.iloc[0], gdf.iat[0])
    assert_eq(gdf.iloc[1], gdf.iat[1])
    assert_eq(gdf.iloc[nelem - 1], gdf.iat[nelem - 1])

    # iloc with list like indexing
    assert_eq(gdf.iloc[[0]], pdf.iloc[[0]])
    # iloc with column like indexing
    assert_eq(gdf.iloc[cudf.Series([0])], pdf.iloc[pd.Series([0])])
    assert_eq(gdf.iloc[cudf.Series([0])._column], pdf.iloc[pd.Series([0])])
    assert_eq(gdf.iloc[np.array([0])], pdf.loc[np.array([0])])


def test_dataframe_iloc_tuple():
    rng = np.random.default_rng(seed=0)
    nelem = 20
    data = {
        "a": rng.integers(low=0, high=100, size=nelem).astype(np.int32),
        "b": rng.random(nelem).astype(np.float32),
    }
    gdf = cudf.DataFrame(data)
    pdf = pd.DataFrame(data)

    assert_eq(gdf.iloc[1, [1]], pdf.iloc[1, [1]], check_dtype=False)
    assert_eq(gdf.iloc[:, -1], pdf.iloc[:, -1])


def test_dataframe_iloc_index_error():
    rng = np.random.default_rng(seed=0)
    nelem = 20
    data = {
        "a": rng.integers(low=0, high=100, size=nelem).astype(np.int32),
        "b": rng.random(nelem).astype(np.float32),
    }
    gdf = cudf.DataFrame(data)
    pdf = pd.DataFrame(data)

    with pytest.raises(IndexError):
        pdf.iloc[nelem * 2]
    with pytest.raises(IndexError):
        gdf.iloc[nelem * 2]


@pytest.mark.parametrize(
    "key, value",
    [
        ((0, 0), 5),
        ((slice(None), 0), 5),
        ((slice(None), 0), range(3)),
        ((slice(None, -1), 0), range(2)),
        (([0, 1], 0), 5),
    ],
)
def test_dataframe_setitem_iloc(key, value):
    pdf = pd.DataFrame(
        {"a": [1, 2, 3], "b": ["c", "d", "e"]}, index=["one", "two", "three"]
    )
    gdf = cudf.from_pandas(pdf)
    pdf.iloc[key] = value
    gdf.iloc[key] = value
    assert_eq(pdf, gdf)


@pytest.mark.parametrize(
    "key,value",
    [
        ((0, 0), 5.0),
        ((slice(None), 0), 5.0),
        ((slice(None), 0), np.arange(7, dtype="float64")),
    ],
)
def test_dataframe_setitem_iloc_multiindex(key, value):
    rng = np.random.default_rng(seed=0)
    pdf = pd.DataFrame(rng.random(size=(7, 5)))
    pdfIndex = pd.MultiIndex(
        [
            ["a", "b", "c"],
            ["house", "store", "forest"],
            ["clouds", "clear", "storm"],
            ["fire", "smoke", "clear"],
        ],
        [
            [0, 0, 0, 0, 1, 1, 2],
            [1, 1, 1, 1, 0, 0, 2],
            [0, 0, 2, 2, 2, 0, 1],
            [0, 0, 0, 1, 2, 0, 1],
        ],
    )
    pdfIndex.names = ["alpha", "location", "weather", "sign"]
    pdf.index = pdfIndex
    gdf = cudf.from_pandas(pdf)

    pdf.iloc[key] = value
    gdf.iloc[key] = value

    assert_eq(pdf, gdf)


def test_boolean_indexing_single_row():
    pdf = pd.DataFrame(
        {"a": [1, 2, 3], "b": ["c", "d", "e"]}, index=["one", "two", "three"]
    )
    gdf = cudf.from_pandas(pdf)
    assert_eq(
        pdf.loc[[True, False, False], :], gdf.loc[[True, False, False], :]
    )


@pytest.mark.parametrize("index", [["a"], ["a", "a"], ["a", "a", "b", "c"]])
def test_iloc_categorical_index(index):
    gdf = cudf.DataFrame({"data": range(len(index))}, index=index)
    gdf.index = gdf.index.astype("category")
    pdf = gdf.to_pandas()
    expect = pdf.iloc[:, 0]
    got = gdf.iloc[:, 0]
    assert_eq(expect, got)


@pytest.mark.parametrize(
    ("key, value"),
    [
        ([0], [10, 20]),
        ([0, 2], [[10, 30], [20, 40]]),
        (([0, 2], [0, 1]), [[10, 30], [20, 40]]),
        (([0, 2], 0), [10, 30]),
        ((0, [0, 1]), [20, 40]),
    ],
)
def test_dataframe_iloc_inplace_update(key, value):
    gdf = cudf.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    pdf = gdf.to_pandas()

    actual = gdf.iloc[key] = value
    expected = pdf.iloc[key] = value

    assert_eq(expected, actual)


@pytest.mark.parametrize(
    ("key, value"),
    [
        ([0, 2], [[10, 30, 50], [20, 40, 60]]),
        ([0], [[10], [20]]),
    ],
)
def test_dataframe_iloc_inplace_update_shape_mismatch(key, value):
    gdf = cudf.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    with pytest.raises(ValueError, match="shape mismatch:"):
        gdf.iloc[key] = value


def test_dataframe_iloc_inplace_update_shape_mismatch_RHS_df():
    gdf = cudf.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    with pytest.raises(ValueError, match="shape mismatch:"):
        gdf.iloc[[0, 2]] = cudf.DataFrame(
            {"x": [10, 20]}, index=cudf.Index([0, 2])
        )


def test_iloc_single_row_with_nullable_column():
    # see https://github.com/NVIDIA/cudf/issues/11349
    pdf = pd.DataFrame({"a": [0, 1, 2, 3], "b": [0.1, 0.2, None, 0.4]})
    df = cudf.from_pandas(pdf)

    df.iloc[0]  # before the fix for #11349 this would segfault
    assert_eq(pdf.iloc[0], df.iloc[0])


@pytest.mark.xfail(
    raises=NotImplementedError,
    reason="cuDF needs to implement boolean mask along columns",
)
def test_boolean_mask_columns_iloc_series():
    df = pd.DataFrame(np.zeros((3, 3)))
    cdf = cudf.from_pandas(df)

    mask = pd.Series([True, False, True], dtype=bool)
    df.iloc[:, mask] = 1

    cdf.iloc[:, mask] = 1
    assert_eq(df, cdf)


def test_iloc_column_boolean_mask_issue_13265():
    # https://github.com/NVIDIA/cudf/issues/13265
    df = pd.DataFrame(np.arange(4).reshape(2, 2))
    cdf = cudf.from_pandas(df)
    expect = df.iloc[:, [True, True]]
    actual = cdf.iloc[:, [True, True]]
    assert_eq(expect, actual)


def test_iloc_repeated_column_label_issue_13266():
    # https://github.com/NVIDIA/cudf/issues/13266
    # https://github.com/NVIDIA/cudf/issues/13273
    df = pd.DataFrame(np.arange(4).reshape(2, 2))
    cdf = cudf.from_pandas(df)

    with pytest.raises(NotImplementedError):
        cdf.iloc[:, [0, 1, 0]]


@pytest.mark.parametrize(
    "indexer",
    [
        (..., 0),
        (0, ...),
    ],
    ids=["row_ellipsis", "column_ellipsis"],
)
def test_iloc_ellipsis_as_slice_issue_13267(indexer):
    # https://github.com/NVIDIA/cudf/issues/13267
    df = pd.DataFrame(np.arange(4).reshape(2, 2))
    cdf = cudf.from_pandas(df)

    expect = df.iloc[indexer]
    actual = cdf.iloc[indexer]
    assert_eq(expect, actual)


@pytest.mark.parametrize(
    "indexer",
    [
        0,
        (slice(None), 0),
        ([0, 2], 1),
        (slice(None), slice(None)),
        (slice(None), [1, 0]),
        (0, 0),
        (1, [1, 0]),
        ([1, 0], 0),
        ([1, 2], [0, 1]),
    ],
)
def test_iloc_multiindex_lookup_as_label_issue_13515(indexer):
    # https://github.com/NVIDIA/cudf/issues/13515
    df = pd.DataFrame(
        {"a": [1, 1, 3], "b": [2, 3, 4], "c": [1, 6, 7], "d": [1, 8, 9]}
    ).set_index(["a", "b"])
    cdf = cudf.from_pandas(df)

    expect = df.iloc[indexer]
    actual = cdf.iloc[indexer]
    assert_eq(expect, actual)


def test_iloc_loc_mixed_dtype():
    df = cudf.DataFrame({"a": ["a", "b"], "b": [0, 1]})
    with cudf.option_context("mode.pandas_compatible", True):
        with pytest.raises(TypeError):
            df.iloc[0]
        with pytest.raises(TypeError):
            df.loc[0]
    df = df.astype("str")
    pdf = df.to_pandas()

    assert_eq(df.iloc[0], pdf.iloc[0])
    assert_eq(df.loc[0], pdf.loc[0])


@pytest.mark.parametrize("typ", ["datetime64[ns]", "timedelta64[ns]"])
@pytest.mark.parametrize(
    "idx_method, row_key, col_key", [["iloc", 0, 0], ["loc", "a", "a"]]
)
def test_dataframe_iloc_scalar_datetimelike_return_pd_scalar(
    typ, idx_method, row_key, col_key
):
    obj = cudf.DataFrame(
        [1, 2, 3], index=list("abc"), columns=["a"], dtype=typ
    )
    with cudf.option_context("mode.pandas_compatible", True):
        result = getattr(obj, idx_method)[row_key, col_key]
    expected = getattr(obj.to_pandas(), idx_method)[row_key, col_key]
    assert result == expected


@pytest.mark.parametrize(
    "idx_method, row_key, col_key", [["iloc", 0, 0], ["loc", "a", "a"]]
)
def test_dataframe_iloc_scalar_interval_return_pd_scalar(
    idx_method, row_key, col_key
):
    iidx = cudf.IntervalIndex.from_breaks([1, 2, 3])
    obj = cudf.DataFrame({"a": iidx}, index=list("ab"))
    with cudf.option_context("mode.pandas_compatible", True):
        result = getattr(obj, idx_method)[row_key, col_key]
    expected = getattr(obj.to_pandas(), idx_method)[row_key, col_key]
    assert result == expected


def test_sliced_categorical_as_ordered():
    df = cudf.DataFrame({"a": list("caba"), "b": list(range(4))})
    df["a"] = df["a"].astype("category")
    df = df.iloc[:2]
    result = df["a"].cat.as_ordered()
    expected = cudf.Series(
        ["c", "a"],
        dtype=cudf.CategoricalDtype(list("abc"), ordered=True),
        name="a",
    )
    assert_eq(result, expected)


@pytest.mark.parametrize("obj", [cudf.Series, cudf.Index])
def test_iloc_columns_with_cudf_object(obj):
    data = {"a": [1, 2], "c": [0, 2], "d": ["c", "a"]}
    col_indexer = obj([0, 2])
    result = cudf.DataFrame(data).iloc[:, col_indexer]
    expected = pd.DataFrame(data).iloc[:, col_indexer.to_pandas()]
    assert_eq(result, expected)
