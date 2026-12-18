# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq

_MELT_DTYPES = [
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "bool",
    "datetime64[ns]",
    "datetime64[us]",
    "datetime64[ms]",
    "datetime64[s]",
    "timedelta64[ns]",
    "timedelta64[us]",
    "timedelta64[ms]",
    "timedelta64[s]",
]


@pytest.mark.skipif(not PANDAS_GE_31, reason="Changed in pandas 3.1")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"id_vars": "id", "var_name": "id"},
        {"id_vars": "id", "var_name": "x", "value_name": "x"},
        {"id_vars": ["id", "variable"], "value_vars": ["a"]},
        {"id_vars": ["id", "id"], "value_vars": ["a"]},
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_melt_output_name_collision(kwargs, empty):
    expected = pd.DataFrame(
        {"id": [1, 2], "variable": [9, 9], "a": [10, 20], "b": [100, 200]}
    )
    if empty:
        expected = expected.iloc[:0]
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        with pytest.raises(ValueError, match="duplicate names"):
            frame.melt(**kwargs)
    assert_eq(actual, expected)


@pytest.mark.parametrize("num_id_vars", [0, 2])
@pytest.mark.parametrize("num_value_vars", [0, 2])
@pytest.mark.parametrize(
    "numeric_and_temporal_types_as_str,nulls",
    [
        (dtype, nulls)
        for dtype in _MELT_DTYPES
        for nulls in ["none", "some", "all"]
        if dtype in {"float32", "float64"} or nulls == "none"
    ],
)
def test_melt(
    nulls,
    num_id_vars,
    num_value_vars,
    numeric_and_temporal_types_as_str,
    ignore_index,
):
    num_rows = 10
    pdf = pd.DataFrame()
    id_vars = []
    rng = np.random.default_rng(seed=0)
    for i in range(num_id_vars):
        colname = "id" + str(i)
        data = rng.integers(0, 26, num_rows).astype(
            numeric_and_temporal_types_as_str
        )
        if nulls == "some":
            idx = rng.choice(num_rows, size=int(num_rows / 2), replace=False)
            data[idx] = np.nan
        elif nulls == "all":
            data[:] = np.nan
        pdf[colname] = data
        id_vars.append(colname)

    value_vars = []
    for i in range(num_value_vars):
        colname = "val" + str(i)
        data = rng.integers(0, 26, num_rows).astype(
            numeric_and_temporal_types_as_str
        )
        if nulls == "some":
            idx = rng.choice(num_rows, size=int(num_rows / 2), replace=False)
            data[idx] = np.nan
        elif nulls == "all":
            data[:] = np.nan
        pdf[colname] = data
        value_vars.append(colname)

    gdf = cudf.from_pandas(pdf)

    got = cudf.melt(
        frame=gdf,
        id_vars=id_vars,
        value_vars=value_vars,
        ignore_index=ignore_index,
    )
    got_from_melt_method = gdf.melt(
        id_vars=id_vars, value_vars=value_vars, ignore_index=ignore_index
    )

    expect = pd.melt(
        frame=pdf,
        id_vars=id_vars,
        value_vars=value_vars,
        ignore_index=ignore_index,
    )

    assert_eq(expect, got)

    assert_eq(expect, got_from_melt_method)


def test_melt_more_than_255_columns():
    mydict = {"id": ["foobar"]}
    for i in range(1, 260):
        mydict[f"d_{i}"] = i

    df = pd.DataFrame(mydict)
    grid_df = pd.melt(df, id_vars=["id"], var_name="d", value_name="sales")

    df_d = cudf.DataFrame(mydict)
    grid_df_d = cudf.melt(
        df_d, id_vars=["id"], var_name="d", value_name="sales"
    )
    grid_df_d["d"] = grid_df_d["d"]

    assert_eq(grid_df, grid_df_d)


def test_melt_str_scalar_id_var():
    data = {"index": [1, 2], "id": [1, 2], "d0": [10, 20], "d1": [30, 40]}
    result = cudf.melt(
        cudf.DataFrame(data),
        id_vars="index",
        var_name="column",
        value_name="value",
    )
    expected = pd.melt(
        pd.DataFrame(data),
        id_vars="index",
        var_name="column",
        value_name="value",
    )
    assert_eq(result, expected)


def test_melt_falsy_var_name():
    df = cudf.DataFrame({"A": ["a", "b", "c"], "B": [1, 3, 5], "C": [2, 4, 6]})
    result = cudf.melt(df, id_vars=["A"], value_vars=["B"], var_name="")
    expected = pd.melt(
        df.to_pandas(), id_vars=["A"], value_vars=["B"], var_name=""
    )
    assert_eq(result, expected)


@pytest.mark.parametrize("method", [True, False])
@pytest.mark.parametrize("var_name", [None, "explicit"])
@pytest.mark.parametrize("allow_duplicates", [False, True])
def test_melt_named_columns(var_name, allow_duplicates, method):
    expected = pd.DataFrame({"x": [1], "y": [2]})
    expected.columns.name = "measurement"
    actual = cudf.from_pandas(expected)
    expected.flags.allows_duplicate_labels = (
        actual.flags.allows_duplicate_labels
    ) = allow_duplicates
    if method:
        result = actual.melt(var_name=var_name)
        reference = expected.melt(var_name=var_name)
    else:
        result = cudf.melt(actual, var_name=var_name)
        reference = pd.melt(expected, var_name=var_name)
    assert (
        result.flags.allows_duplicate_labels
        == reference.flags.allows_duplicate_labels
    )
    assert_eq(reference, result)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 melt output labels")
def test_melt_equal_datetime_labels_at_different_resolutions():
    expected = pd.DataFrame({"x": [1]})
    for frame in (expected, cudf.from_pandas(expected)):
        with pytest.raises(ValueError, match="duplicate names"):
            frame.melt(
                var_name=np.datetime64("2005", "Y"),
                value_name=np.datetime64("2005-01-01", "D"),
            )


@pytest.mark.parametrize("melt", [cudf.melt, cudf.DataFrame.melt])
@pytest.mark.parametrize(
    "axis_name,value_name",
    [
        ((np.datetime64("2005", "Y"),), (np.datetime64("2005-01-01", "D"),)),
        (("t", (np.timedelta64(1, "D"),)), ("t", (np.timedelta64(24, "h"),))),
    ],
)
def test_melt_inferred_temporal_tuple_name(melt, axis_name, value_name):
    source = pd.DataFrame({"x": [1]})
    source.columns.name = axis_name
    frame = cudf.from_pandas(source)
    result = melt(frame, value_name=value_name)
    assert list(result.columns) == ["variable", value_name]

    with cudf.option_context("mode.pandas_compatible", True):
        if PANDAS_GE_31:
            with pytest.raises(ValueError, match="duplicate names"):
                source.melt(value_name=value_name)
        with pytest.raises(
            ValueError if PANDAS_GE_31 else NotImplementedError,
            match="duplicate names" if PANDAS_GE_31 else "Use distinct names",
        ):
            melt(frame, value_name=value_name)


def test_melt_preserved_index_rejects_duplicate_labels():
    expected = pd.DataFrame({"x": [1], "y": [2]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.flags.allows_duplicate_labels = False
        with pytest.raises(pd.errors.DuplicateLabelError):
            frame.melt(ignore_index=False)
    assert_eq(
        cudf.melt(actual, ignore_index=False),
        pd.melt(expected, ignore_index=False),
    )


@pytest.mark.parametrize("melt", [cudf.melt, cudf.DataFrame.melt])
def test_melt_named_value_axis_keeps_native_source_labels(melt):
    pdf = pd.DataFrame({"a": [1], "b": [2]})
    pdf.columns.name = "value"
    result = melt(cudf.from_pandas(pdf))
    assert_eq(result, pdf.melt(var_name="variable"))


@pytest.mark.skipif(PANDAS_GE_31, reason="pandas 3.0 duplicate melt labels")
@pytest.mark.parametrize("melt", [cudf.melt, cudf.DataFrame.melt])
def test_melt_named_value_axis_compatible_mode(melt):
    pdf = pd.DataFrame({"a": [1], "b": [2]})
    pdf.columns.name = "value"
    with cudf.option_context("mode.pandas_compatible", True):
        frame = cudf.from_pandas(pdf)
        with pytest.raises(NotImplementedError, match="Use distinct names"):
            melt(frame)
        assert_eq(
            melt(frame, var_name="variable"), pdf.melt(var_name="variable")
        )


@pytest.mark.parametrize("value_vars", [None, ["other"]])
def test_melt_rejects_value_name_in_original_columns(value_vars):
    source = pd.DataFrame({"value": [4], "other": [5]})
    for frame in (source, cudf.from_pandas(source)):
        with pytest.raises(ValueError, match=r"value_name.*cannot match"):
            frame.melt(value_vars=value_vars)


@pytest.mark.skipif(
    PANDAS_GE_31, reason="pandas 3.0 permits missing output labels"
)
@pytest.mark.parametrize(
    "id_label,value_label",
    [("id", "a"), (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"))],
)
def test_melt_missing_columns_name(id_label, value_label):
    source = pd.DataFrame({id_label: [4], value_label: [5]})
    source.columns.name = pd.NA
    expected = source.melt(id_vars=[id_label])
    result = cudf.from_pandas(source).melt(id_vars=[id_label])
    assert_eq(result, expected)
