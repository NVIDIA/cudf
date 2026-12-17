# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.testing import assert_eq
from cudf.testing._utils import ignore_inplace_warning


@ignore_inplace_warning("DataFrame.set_index")
@pytest.mark.parametrize(
    "index",
    [
        "a",
        ["a", "b"],
        pd.CategoricalIndex(["I", "II", "III", "IV", "V"]),
        pd.Series(["h", "i", "k", "l", "m"]),
        ["b", pd.Index(["I", "II", "III", "IV", "V"])],
        ["c", [11, 12, 13, 14, 15]],
        pd.MultiIndex(
            levels=[
                ["I", "II", "III", "IV", "V"],
                ["one", "two", "three", "four", "five"],
            ],
            codes=[[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]],
            names=["col1", "col2"],
        ),
        pd.RangeIndex(0, 5),  # corner case
        [pd.Series(["h", "i", "k", "l", "m"]), pd.RangeIndex(0, 5)],
        [
            pd.MultiIndex(
                levels=[
                    ["I", "II", "III", "IV", "V"],
                    ["one", "two", "three", "four", "five"],
                ],
                codes=[[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]],
                names=["col1", "col2"],
            ),
            pd.RangeIndex(0, 5),
        ],
    ],
)
@pytest.mark.parametrize("append", [True, False])
def test_set_index(index, drop, append, inplace):
    gdf = cudf.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": ["a", "b", "c", "d", "e"],
            "c": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    pdf = gdf.to_pandas()

    expected = pdf.set_index(index, drop=drop, append=append)
    actual = gdf.set_index(index, inplace=inplace, drop=drop, append=append)

    if inplace:
        assert actual is None
        actual = gdf
    assert_eq(expected, actual)


@pytest.mark.parametrize("index", ["a", pd.Index([1, 1, 2, 2, 3])])
def test_set_index_verify_integrity(index):
    gdf = cudf.DataFrame(
        {
            "a": [1, 1, 2, 2, 5],
            "b": ["a", "b", "c", "d", "e"],
            "c": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    with pytest.raises(ValueError):
        gdf.set_index(index, verify_integrity=True)


def test_set_index_multi(drop):
    nelem = 10
    rng = np.random.default_rng(seed=0)
    a = np.arange(nelem)
    rng.shuffle(a)
    df = pd.DataFrame(
        {
            "a": a,
            "b": rng.integers(0, 4, size=nelem),
            "c": rng.uniform(low=0, high=4, size=nelem),
            "d": rng.choice(["green", "black", "white"], nelem),
        }
    )
    df["e"] = df["d"].astype("category")
    gdf = cudf.DataFrame(df)

    assert_eq(gdf.set_index("a", drop=drop), gdf.set_index(["a"], drop=drop))
    assert_eq(
        df.set_index(["b", "c"], drop=drop),
        gdf.set_index(["b", "c"], drop=drop),
    )
    assert_eq(
        df.set_index(["d", "b"], drop=drop),
        gdf.set_index(["d", "b"], drop=drop),
    )
    assert_eq(
        df.set_index(["b", "d", "e"], drop=drop),
        gdf.set_index(["b", "d", "e"], drop=drop),
    )


def test_df_cat_set_index():
    df = cudf.DataFrame(
        {
            "a": pd.Categorical(list("aababcabbc"), categories=list("abc")),
            "b": np.arange(10),
        }
    )
    got = df.set_index("a")

    pddf = df.to_pandas()
    expect = pddf.set_index("a")

    assert_eq(got, expect)


def test_df_set_index_from_series():
    df = cudf.DataFrame(
        {
            "a": list(range(10)),
            "b": list(range(0, 20, 2)),
        }
    )

    # Check set_index(Series)
    df2 = df.set_index(df["b"])
    assert list(df2.columns) == ["a", "b"]
    sliced_strided = df2.loc[2:6]
    assert len(sliced_strided) == 3
    assert list(sliced_strided.index.values) == [2, 4, 6]


def test_df_set_index_from_name():
    df = cudf.DataFrame(
        {
            "a": list(range(10)),
            "b": list(range(0, 20, 2)),
        }
    )

    # Check set_index(column_name)
    df2 = df.set_index("b")
    # 1 less column because 'b' is used as index
    assert list(df2.columns) == ["a"]
    sliced_strided = df2.loc[2:6]
    assert len(sliced_strided) == 3
    assert list(sliced_strided.index.values) == [2, 4, 6]


def test_categorical_index():
    pdf = pd.DataFrame(
        {"a": [1, 2, 3], "index": pd.Categorical(["a", "b", "c"])}
    )
    initial_df = cudf.from_pandas(pdf)
    pdf = pdf.set_index("index")
    gdf1 = cudf.from_pandas(pdf)
    gdf2 = cudf.DataFrame(
        {"a": [1, 2, 3], "index": pd.Categorical(["a", "b", "c"])}
    )
    assert_eq(initial_df.index, gdf2.index)
    gdf2 = gdf2.set_index("index")

    assert isinstance(gdf1.index, cudf.CategoricalIndex)
    assert_eq(pdf, gdf1)
    assert_eq(pdf.index, gdf1.index)
    assert_eq(
        pdf.index.codes,
        gdf1.index.codes.astype(pdf.index.codes.dtype).to_numpy(),
    )

    assert isinstance(gdf2.index, cudf.CategoricalIndex)
    assert_eq(pdf, gdf2)
    assert_eq(pdf.index, gdf2.index)
    assert_eq(
        pdf.index.codes,
        gdf2.index.codes.astype(pdf.index.codes.dtype).to_numpy(),
    )


@ignore_inplace_warning("DataFrame.set_index")
@pytest.mark.parametrize("inplace", [True, False])
def test_set_index_repeated_column(inplace):
    expected = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    actual = cudf.from_pandas(expected)
    result = actual.set_index(["a", "a"], inplace=inplace)
    assert_eq(expected.set_index(["a", "a"]), actual if inplace else result)


_RANGE_VALUES = [
    [0, 1, 2],
    [5, 7, 9],
    [5, 3, 1],
    [0, 2, 7],
    [3, 3, 3],
    [5],
    [],
]


@pytest.mark.parametrize("values", _RANGE_VALUES)
@pytest.mark.parametrize(
    "dtype",
    ["int32", "int64", "uint8", "float32", "Int64", pd.ArrowDtype(pa.int32())],
)
@pytest.mark.parametrize("explicit_index", [False, True])
def test_set_index_range(values, dtype, explicit_index):
    expected = pd.DataFrame(
        {"key": pd.Series(values, dtype=dtype), "value": range(len(values))}
    )
    actual = cudf.from_pandas(expected)
    expected_key = (
        pd.Index(expected["key"], name="key") if explicit_index else "key"
    )
    actual_key = cudf.from_pandas(expected_key) if explicit_index else "key"
    result = actual.set_index(actual_key)
    expected = expected.set_index(expected_key)
    assert_eq(expected, result)
    pd.testing.assert_index_equal(
        expected.index, result.index.to_pandas(), exact=True
    )


@pytest.mark.parametrize(
    "key", ["key", pd.RangeIndex(0, 2**33, 2**32, name="idx")]
)
def test_set_index_preserves_large_labels(key):
    frame = pd.DataFrame({"key": [0, 2**32]})
    gdf = cudf.from_pandas(frame)
    with cudf.option_context("default_integer_bitwidth", 32):
        result = gdf.set_index(key, verify_integrity=True)
        assert_eq(frame.set_index(key).reset_index(), result.reset_index())


@pytest.mark.parametrize(
    "bounds",
    [
        (2**63, 2**63 + 1),
        (-(2**63), -(2**63) - 2, -1),
        (-(2**63), 2**63, 2**64 - 1),
    ],
)
def test_set_index_range_overflow(bounds):
    index = cudf.RangeIndex(*bounds)
    frame = cudf.DataFrame({"a": range(len(index))})
    with pytest.raises(OverflowError):
        frame.set_index(index)


def test_set_index_range_preserves_width():
    frame = cudf.DataFrame(
        {"key": np.arange(3, dtype="int32"), "v": [2, 0, 1]}
    )
    result = frame.set_index("key")
    assert result.index.dtype == frame["key"].dtype
    assert result.iloc[:0].index.dtype == frame["key"].dtype
    assert result.sort_values("v").index.dtype == frame["key"].dtype


@pytest.mark.parametrize("dtype", ["int8", "int32"])
def test_set_index_range_arrays(dtype):
    bounds = np.iinfo(dtype)
    keys = np.array([bounds.min, bounds.max], dtype=dtype)
    index = cudf.DataFrame({"k": keys}).set_index("k").index
    np.testing.assert_array_equal(index.to_numpy(), keys, strict=True)
    np.testing.assert_array_equal(index.to_cupy().get(), keys, strict=True)


@pytest.mark.parametrize("append", [False, True])
def test_set_index_range_level(append):
    frame = cudf.DataFrame({"k": np.arange(3, dtype="int32"), "v": [2, 0, 1]})
    indexed = frame.set_index("k")
    if append:
        result = indexed.set_index("v", append=True)
    else:
        result = frame.set_index([indexed.index, "v"])
    assert result.index.get_level_values(0).dtype == frame["k"].dtype


@pytest.mark.parametrize(
    "start, step, dtype",
    [(0, 1, "int32"), (2**31 - 2, 1, "int64"), (1 - 2**31, -1, "int64")],
)
def test_set_index_extend_range(start, step, dtype):
    keys = np.array([start, start + step], dtype="int32")
    df = cudf.DataFrame({"k": keys, "v": [0, 1]}).set_index("k")
    df.loc[start + 2 * step] = 2
    assert df.index.dtype == np.dtype(dtype)
    assert_eq(df.index, pd.RangeIndex(start, start + 3 * step, step, name="k"))


@pytest.mark.parametrize("limit, step", [(2**63 - 1, 1), (-(2**63), -1)])
def test_set_index_extend_range_overflow(limit, step):
    keys = [limit - 2 * step, limit - step]
    df = cudf.DataFrame({"k": keys, "v": [0, 1]}).set_index("k")
    df.loc[limit] = 2
    before = df.copy()
    with pytest.raises(
        OverflowError, match="RangeIndex cannot be represented as int64"
    ):
        df.loc[limit + step] = 3
    assert_eq(df, before)


def test_set_index_range_notnull():
    df = cudf.DataFrame({"key": [1, 3, 5], "v": [4, 5, 6]}).set_index("key")
    assert_eq(df[df.index.notnull()], df)


def test_set_index_empty_range_insert():
    pdf = pd.DataFrame({"key": [], "v": []}, dtype="int64")
    result = cudf.from_pandas(pdf).set_index("key")
    expected = pdf.set_index("key")
    result.loc[4] = 42
    expected.loc[4] = 42
    assert_eq(result, expected)


@pytest.mark.parametrize("size", [0, 2])
def test_range_index_partial_row_append(size):
    pdf = pd.DataFrame({"x": np.arange(size, dtype=float), "y": 2.0})
    result = cudf.from_pandas(pdf)
    view = result["x"]
    result.loc[size, "x"] = 1.0
    pdf.loc[size, "x"] = 1.0
    assert_eq(result, pdf)
    assert_eq(view, pdf["x"].iloc[:-1])


def test_set_index_range_outer_merge():
    left = pd.DataFrame({"key": [1, 2], "a": [1.0, 2.0]})
    right = pd.DataFrame({"key": [2.0, 3.5], "b": [3.0, 4.0]})
    kwargs = dict(how="outer", left_index=True, right_index=True, sort=True)
    expected = left.set_index("key").merge(right.set_index("key"), **kwargs)
    result = (
        cudf.from_pandas(left)
        .set_index("key")
        .merge(cudf.from_pandas(right).set_index("key"), **kwargs)
    )
    assert_eq(result, expected)


def test_set_index_append_keeps_multiindex():
    expected = pd.DataFrame(
        {"key": np.arange(3, dtype="int32"), "value": [4, 5, 6]}
    )
    actual = cudf.from_pandas(expected)
    result = actual.set_index("key", append=True)
    assert isinstance(result.index, cudf.MultiIndex)
    assert_eq(expected.set_index("key", append=True), result)


@pytest.mark.parametrize("values", [[], [5], [5, 7, 9]])
def test_set_index_preserves_explicit_range(values):
    expected = pd.DataFrame({"value": values})
    index = pd.RangeIndex(5, 5 + 2 * len(values), 2, name="key")
    result = cudf.from_pandas(expected).set_index(cudf.from_pandas(index))
    pd.testing.assert_index_equal(
        expected.set_index(index).index, result.index.to_pandas(), exact=True
    )


@pytest.mark.parametrize(
    "values",
    [
        [2**63 - 3, 2**63 - 2, 2**63 - 1],
        [-(2**63) + 2, -(2**63) + 1, -(2**63)],
        [-(2**63), 2**63 - 1],
        [2**63 - 1, -(2**63)],
        [0, 2**63 - 1, -2, 2**63 - 3, -4],
        np.array([0, 127, -2], dtype="int8"),
    ],
)
def test_set_index_range_extreme_values(values):
    frame = cudf.DataFrame({"key": values})
    result = frame.set_index("key")
    assert result.index.dtype == frame["key"].dtype
    np.testing.assert_array_equal(result.index.to_numpy(), values)
