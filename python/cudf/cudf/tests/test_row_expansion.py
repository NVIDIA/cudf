# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("role", ["existing", "assigned", "unselected"])
@pytest.mark.parametrize(
    "dtype,wide",
    [
        ("int64", 2**53 + 1),
        ("int64", -(2**53 + 1)),
        ("uint64", 2**64 - 1),
    ],
)
@pytest.mark.parametrize("compatible", [False, True])
def test_wide_integers_survive_partial_expansion(
    indexer, role, dtype, wide, compatible
):
    original = wide if role != "assigned" else 1
    column = "b" if role == "unselected" else "a"
    value = np.dtype(dtype).type(wide if role == "assigned" else 7)
    expected = pd.DataFrame(
        {"a": pd.Series([original], dtype=dtype), "b": [2]}
    )
    actual = cudf.from_pandas(expected)
    key = (1, [column]) if indexer == "loc" else (1, column)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with cudf.option_context("mode.pandas_compatible", compatible):
            getattr(actual, indexer)[key] = value
        if compatible and (not PANDAS_GE_31 or role == "unselected"):
            # These cases materialize an actual floating-point column in pandas.
            getattr(expected, indexer)[key] = value
            assert_eq(expected, actual)
        else:
            assert actual["a"].dtype == np.dtype(dtype)
            assert actual["a"].to_arrow().to_pylist() == [
                original,
                None if role == "unselected" else int(value),
            ]


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]"])
@pytest.mark.parametrize(
    "values", [[2**53 + 1], [2**54, 2**54 + 1, 2**54 + 4, None]]
)
def test_wide_integer_incompatible_expansion_is_atomic(indexer, dtype, values):
    actual = cudf.DataFrame(
        {"a": range(len(values)), "b": cudf.Series(values, dtype=dtype)}
    )
    expected = actual.copy(deep=True)
    key = (len(values), ["b"] if indexer == "loc" else "b")
    with pytest.raises(TypeError, match="Cannot promote wide integers"):
        getattr(actual, indexer)[key] = 0.5
    assert_eq(expected, actual)


def test_exactly_representable_wide_integer_can_promote():
    actual = cudf.DataFrame({"a": cudf.Series([2**54, None], dtype="int64")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual.at[2, "a"] = 0.5
    assert actual["a"].to_arrow().to_pylist() == [2**54, None, 0.5]


@pytest.mark.parametrize("indexer", ["at", "loc"])
@pytest.mark.parametrize(
    "dtype, value", [("int64", 2**53 + 1), ("uint64", 2**64 - 1)]
)
def test_wide_arrow_scalar_expansion_stays_exact(indexer, dtype, value):
    actual = cudf.DataFrame({"a": cudf.Series([1], dtype=dtype)})
    key = (1, ["a"]) if indexer == "loc" else (1, "a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        getattr(actual, indexer)[key] = pa.scalar(
            value, type=pa.from_numpy_dtype(dtype)
        )
    assert actual["a"].dtype == np.dtype(dtype)
    assert actual["a"].to_arrow().to_pylist() == [1, value]


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_series_loc_append_rechecks_row_created_by_warning(monkeypatch):
    series = cudf.Series([1])
    seen = []

    def on_warning(message, *args, **kwargs):
        seen.append(str(message))
        series.loc[1] = 2
        series.loc[0] = 7

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", on_warning)
        # The hook created an integer cell. Replacing it must now obey
        # the existing-row dtype rules and preserve both callback writes.
        with pytest.raises(TypeError, match="Invalid value"):
            series.loc[1] = 1.5

    assert len(seen) == 1
    assert_eq(series, pd.Series([7, 2]))


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 empty column expansion"
)
def test_loc_empty_columns_keep_nullable_index():
    frame = cudf.DataFrame(
        index=cudf.Index([2**53 + 1, None], dtype="int64", name="rows")
    )
    frame.loc[7] = 1
    assert frame.index.to_arrow().to_pylist() == [2**53 + 1, None, 7]
    assert frame.index.name == "rows"


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 expansion warnings")
def test_loc_expansion_old_null_still_warns():
    series = cudf.Series([1, None], dtype="int64")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.Pandas4Warning)
        with pytest.raises(
            pd.errors.Pandas4Warning, match="incompatible dtype"
        ):
            series.loc[2] = 0.5
    assert series.to_arrow().to_pylist() == [1, None]


@pytest.mark.parametrize("label", [np.uint64(2**63), np.uint64(2**63 + 1)])
def test_loc_wide_label_does_not_overwrite_narrow_index(label):
    series = cudf.Series([1], index=cudf.Index([0], dtype="int8"))
    series.loc[label] = 2
    assert series.index.to_arrow().to_pylist() == [0, int(label)]
    assert series.to_arrow().to_pylist() == [1, 2]


def test_loc_expansion_with_column_iterator():
    expected = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    actual = cudf.from_pandas(expected)
    for frame in (expected, actual):
        frame.loc[2, iter(["a"])] = 5
    assert_eq(actual, expected)


@pytest.mark.parametrize("width", [32, 64])
@pytest.mark.parametrize("gap", [0, 1])
def test_loc_range_extension_at_dtype_limit(width, gap):
    stop = 2 ** (width - 1)
    with cudf.option_context("default_integer_bitwidth", width):
        series = cudf.Series([1], index=cudf.RangeIndex(stop - 1, stop))
        series.loc[np.uint64(stop + gap)] = 2
        assert series.index.dtype.kind in "iu"
        assert series.index.to_arrow().to_pylist() == [stop - 1, stop + gap]


@pytest.mark.parametrize("label", [0.0, 0.5, 256])
def test_series_loc_nullable_integer_index(label):
    expected = pd.Series([10, 20, 30], index=pd.Index([0, 2, 5], dtype="Int8"))
    actual = cudf.from_pandas(expected)
    for series in (expected, actual):
        series.loc[label] = 7
    assert_eq(actual, expected)
