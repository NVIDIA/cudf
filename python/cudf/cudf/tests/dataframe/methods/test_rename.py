# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import ignore_inplace_warning


@pytest.mark.parametrize("axis", [0, "index"])
def test_dataframe_index_rename(axis):
    pdf = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    gdf = cudf.DataFrame(pdf)

    expect = pdf.rename(mapper={1: 5, 2: 6}, axis=axis)
    got = gdf.rename(mapper={1: 5, 2: 6}, axis=axis)

    assert_eq(expect, got)

    expect = pdf.rename(index={1: 5, 2: 6})
    got = gdf.rename(index={1: 5, 2: 6})

    assert_eq(expect, got)

    expect = pdf.rename({1: 5, 2: 6})
    got = gdf.rename({1: 5, 2: 6})

    assert_eq(expect, got)

    # `pandas` can support indexes with mixed values. We throw a
    # `NotImplementedError`.
    with pytest.raises(NotImplementedError):
        gdf.rename(mapper={1: "x", 2: "y"}, axis=axis)


def test_dataframe_MI_rename():
    gdf = cudf.DataFrame(
        {"a": np.arange(10), "b": np.arange(10), "c": np.arange(10)}
    )
    gdg = gdf.groupby(["a", "b"]).count()
    pdg = gdg.to_pandas()

    expect = pdg.rename(mapper={1: 5, 2: 6}, axis=0)
    got = gdg.rename(mapper={1: 5, 2: 6}, axis=0)

    assert_eq(expect, got)


@pytest.mark.parametrize("axis", [1, "columns"])
def test_dataframe_column_rename(axis):
    pdf = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    gdf = cudf.DataFrame(pdf)

    expect = pdf.rename(mapper=lambda name: 2 * name, axis=axis)
    got = gdf.rename(mapper=lambda name: 2 * name, axis=axis)

    assert_eq(expect, got)

    expect = pdf.rename(columns=lambda name: 2 * name)
    got = gdf.rename(columns=lambda name: 2 * name)

    assert_eq(expect, got)

    rename_mapper = {"a": "z", "b": "y", "c": "x"}
    expect = pdf.rename(columns=rename_mapper)
    got = gdf.rename(columns=rename_mapper)

    assert_eq(expect, got)


def test_rename_reset_label_dtype():
    data = {1: [2]}
    col_mapping = {1: "a"}
    result = cudf.DataFrame(data).rename(columns=col_mapping)
    expected = pd.DataFrame(data).rename(columns=col_mapping)
    assert_eq(result, expected)


def test_dataframe_rename_columns_label_dtype_matches_pandas():
    gdf = cudf.DataFrame([[1, 2, 3]])
    gdf.columns = cudf.Index([4, 5, 6], dtype=np.int8)
    result = gdf.rename({4: 50}, axis="columns").columns
    expected = gdf.to_pandas().rename({4: 50}, axis="columns").columns
    assert_eq(result, expected)


@ignore_inplace_warning("DataFrame.rename")
def test_dataframe_rename_duplicate_column():
    gdf = cudf.DataFrame({"a": [1, 2, 3], "b": [3, 4, 5]})
    with pytest.raises(
        ValueError, match="Duplicate column names are not allowed"
    ):
        gdf.rename(index={0: 5}, columns={"a": "b"}, inplace=True)
    assert_eq(gdf, pd.DataFrame({"a": [1, 2, 3], "b": [3, 4, 5]}))


@pytest.mark.parametrize("level", ["x", 0])
def test_rename_for_level_MultiIndex_dataframe(level):
    data = {"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]}
    index = {0: 123, 1: 4, 2: 6}
    pdf = pd.DataFrame(
        data,
        index=pd.MultiIndex.from_tuples([(0, 1, 2), (1, 2, 3), (2, 3, 4)]),
    )
    pdf.index.names = ["x", "y", "z"]
    gdf = cudf.from_pandas(pdf)

    expect = pdf.rename(index=index, level=level)
    got = gdf.rename(index=index, level=level)

    assert_eq(expect, got)


@pytest.mark.parametrize(
    "columns",
    [{"a": "f", "b": "g"}, {1: 3, 2: 4}, lambda s: 2 * s],
)
@pytest.mark.parametrize("level", [0, 1])
def test_rename_for_level_MultiColumn_dataframe(columns, level):
    gdf = cudf.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    gdf.columns = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)])

    pdf = gdf.to_pandas()

    expect = pdf.rename(columns=columns, level=level)
    got = gdf.rename(columns=columns, level=level)

    assert_eq(expect, got)


def test_rename_for_level_RangeIndex_dataframe():
    gdf = cudf.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    pdf = gdf.to_pandas()

    expect = pdf.rename(columns={"a": "f"}, index={0: 3, 1: 4}, level=0)
    got = gdf.rename(columns={"a": "f"}, index={0: 3, 1: 4}, level=0)

    assert_eq(expect, got)


def test_rename_for_level_is_None_MC():
    gdf = cudf.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    gdf.columns = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)])
    pdf = gdf.to_pandas()

    expect = pdf.rename(columns={"a": "f"}, level=None)
    got = gdf.rename(columns={"a": "f"}, level=None)

    assert_eq(expect, got)


@pytest.mark.parametrize("level", [0, 1])
def test_rename_for_level_unnamed_MultiIndex_dataframe(level):
    # GH: renaming a level of an *unnamed* MultiIndex must overwrite that
    # level rather than insert a spurious extra level (the level name is
    # ``None``, so it cannot be used as the ColumnAccessor key).
    pdf = pd.DataFrame(
        {"d": [0, 1, 2]},
        index=pd.MultiIndex.from_arrays(
            [["A", "B", "B"], ["cat", "cat", "cat"]]
        ),
    )
    gdf = cudf.from_pandas(pdf)
    mapper = {"A": "Apple", "B": "B"}

    expect = pdf.rename(index=mapper, level=level)
    got = gdf.rename(index=mapper, level=level)

    assert_eq(expect, got)
    assert got.index.nlevels == 2


@pytest.mark.parametrize(
    "dtype", ["Float32", "Float64", "Int64", pd.ArrowDtype(pa.float64())]
)
@pytest.mark.parametrize(
    "mapper", [{1.0: 9.0}, {1.0: None}, lambda value: f"label_{value}"]
)
@pytest.mark.parametrize("inplace", [False, True])
@ignore_inplace_warning("DataFrame.rename")
def test_rename_extension_columns_matches_pandas(dtype, mapper, inplace):
    columns = pd.Index([1, 2, 3], dtype=dtype, name="columns")
    source = pd.DataFrame([[1, 2, 3]], columns=columns)
    expected = source.rename(columns=mapper)
    actual = cudf.from_pandas(source)
    result = actual.rename(columns=mapper, inplace=inplace)
    if inplace:
        result = actual
    pd.testing.assert_index_equal(expected.columns, result.columns, exact=True)
    assert_eq(expected, result)
    assert result[result.columns[0]].iloc[0] == 1


def test_rename_nullable_column_to_missing():
    source = pd.DataFrame([[7]], columns=pd.Index([1.0], dtype="Float64"))
    result = cudf.from_pandas(source).rename(columns={1.0: None})
    pd.testing.assert_index_equal(
        result.columns, source.rename(columns={1.0: None}).columns, exact=True
    )
    assert result[result.columns[0]].iloc[0] == 7


def test_rename_callable_mapping():
    class Mapper(dict):
        def __call__(self, label):
            return "called"

    mapper = Mapper(a="mapped")
    expected = pd.DataFrame({"a": [1], "b": [2]})
    result = cudf.from_pandas(expected).rename(columns=mapper)
    assert_eq(result, expected.rename(columns=mapper))


def test_rename_calls_column_mapper_once_per_label():
    source = pd.DataFrame(
        [[1, 2]], columns=pd.Index([1.0, 2.0], dtype="Float64")
    )
    calls = []

    def mapper(label):
        calls.append(label)
        return label + 1

    actual = cudf.from_pandas(source).rename(columns=mapper)
    assert len(calls) == len(source.columns)
    assert_eq(source.rename(columns=lambda value: value + 1), actual)


def test_rename_missing_nullable_column_to_string():
    source = pd.DataFrame(
        [[1, 2]], columns=pd.Index([1.0, pd.NA], dtype="Float64")
    )

    def mapper(label):
        return "missing" if pd.isna(label) else label

    expected = source.rename(columns=mapper)
    actual = cudf.from_pandas(source).rename(columns=mapper)
    pd.testing.assert_index_equal(expected.columns, actual.columns, exact=True)


def test_rename_nan_column_selection_and_mutation():
    expected = pd.DataFrame({np.nan: [1], 2.0: [2]})
    actual = cudf.from_pandas(expected).rename(columns={2.0: 3.0})
    expected = expected.rename(columns={2.0: 3.0})
    assert_eq(actual.loc[:, [float("nan")]], expected.loc[:, [np.nan]])
    for frame in (actual, expected):
        frame[float("nan")] = [9]
        with pytest.raises(ValueError, match="already exists"):
            frame.insert(1, float("nan"), [5])
        frame.insert(1, 4.0, [7])
    assert_eq(actual, expected)
    del actual[float("nan")]
    del expected[float("nan")]
    assert_eq(actual, expected)


def test_rename_empty_duplicate_nan_insert_preserves_index():
    frame = cudf.DataFrame({np.nan: [], 2.0: []}).rename(columns={2.0: 3.0})
    with pytest.raises(ValueError, match="already exists"):
        frame.insert(0, float("nan"), [1])
    assert frame.shape == (0, 2)


@pytest.mark.parametrize("wide", [2**53 + 1, np.uint64(2**64 - 1)])
@pytest.mark.parametrize("other", [0.5, 1j])
def test_rename_column_preserves_wide_integer_keys(wide, other):
    frame = cudf.DataFrame({"a": [1], "b": [2], "c": [3]})
    mapped = {"a": other, "b": wide, "c": 2**53}
    result = frame.rename(columns=mapped)
    assert result[wide].iloc[0] == 2
    assert result[2**53].iloc[0] == 3
    assert int(result.columns[1]) == int(wide)


def test_rename_uses_stored_wide_integer_label():
    wide = 2**53 + 1
    frame = cudf.DataFrame({0.5: [1], wide: [2]})
    renamed = frame.rename(columns={wide: "exact", wide - 1: "rounded"})
    assert renamed["exact"].iloc[0] == 2
    assert frame.rename(columns={wide - 1: "rounded"})[wide].iloc[0] == 2


def test_rename_empty_nan_column_replacement():
    frame = cudf.DataFrame({np.nan: [], 2.0: []}).rename(columns={2.0: 3.0})
    frame[float("nan")] = [9]
    assert frame[float("nan")].iloc[0] == 9
    assert frame[3.0].isna().all()


@pytest.mark.parametrize("key", [float("nan"), (float("nan"),)])
def test_empty_multiindex_duplicate_nan_insert(key):
    columns = pd.MultiIndex.from_tuples([(np.nan, "")])
    expected = pd.DataFrame(columns=columns)
    frame = cudf.from_pandas(expected)
    with pytest.raises(ValueError, match="already exists"):
        frame.insert(0, key, [1])
    assert_eq(frame, expected)


def test_rename_existing_duplicate_nan_columns():
    frame = cudf.DataFrame({"a": [1], float("nan"): [2], float("nan"): [3]})
    with pytest.raises(ValueError, match="Duplicate column names"):
        frame.rename(columns={"a": "b"})
    assert frame["a"].iloc[0] == 1
