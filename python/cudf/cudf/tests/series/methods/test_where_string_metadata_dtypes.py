# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from decimal import Decimal

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize(
    "dtype",
    [
        pd.StringDtype(storage=storage, na_value=na_value)
        for storage in ["python", "pyarrow"]
        for na_value in [pd.NA, np.nan]
    ]
    + [pd.ArrowDtype(pa.string()), pd.ArrowDtype(pa.large_string())],
)
@pytest.mark.parametrize("other", [["c", "d", "e", "f"], ["c"], "c", None])
def test_where_preserves_string_dtype(dtype, other):
    source = pd.Series(["prefix", "a", None, "b", "c"], dtype=dtype)
    expected = source.iloc[1:].where([True, False, True, False], other)
    actual = (
        cudf.from_pandas(source)
        .iloc[1:]
        .where([True, False, True, False], other)
    )
    assert_eq(expected, actual)
    assert actual.dtype == dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize(
    "other",
    [
        [Decimal("3.0"), Decimal("4.0"), Decimal("5.0")],
        [Decimal("3.0"), None, Decimal("5.0")],
        [Decimal("3.0")],
        Decimal("3.0"),
        None,
    ],
)
def test_where_preserves_arrow_decimal_precision(other):
    dtype = pd.ArrowDtype(pa.decimal128(7, 3))
    source = pd.Series([Decimal("1"), None, Decimal("2")], dtype=dtype)
    expected = source.where([True, False, False], other)
    actual = cudf.from_pandas(source).where([True, False, False], other)
    assert_eq(expected, actual)
    assert actual.dtype == dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 rejects unordered EA replacements"
)
@pytest.mark.parametrize(
    "dtype",
    [
        "Int64",
        "Float64",
        pd.ArrowDtype(pa.int64()),
        pd.ArrowDtype(pa.float64()),
    ],
)
@pytest.mark.parametrize("cond", [[True, False, True], [True, True, True]])
def test_where_rejects_unordered_numeric_ea_replacements(dtype, cond):
    source = pd.Series([1, 2, 3], dtype=dtype)
    if all(cond):
        assert_eq(
            source.where(cond, {7, 8, 9}),
            cudf.from_pandas(source).where(cond, {7, 8, 9}),
        )
    else:
        with pytest.raises(TypeError):
            source.where(cond, {7, 8, 9})
        with pytest.raises(TypeError):
            cudf.from_pandas(source).where(cond, {7, 8, 9})


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 where behavior")
def test_where_labeled_singleton_and_float_narrowing():
    s = pd.Series([1, 2], index=["a", "b"])
    other = pd.Series([9], index=["b"])
    assert_eq(
        s.where([False, False], other),
        cudf.from_pandas(s).where([False, False], cudf.from_pandas(other)),
    )
    source = cudf.Series([1], dtype="float32")
    result = source.where([False], cudf.Series([16777217.0], dtype="float64"))
    assert result.iloc[0] == 16777217.0


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 labeled replacements")
@pytest.mark.parametrize("labels", [[10, 20], [20, 10], [10, 10]])
@pytest.mark.parametrize("inplace", [True, False])
def test_where_aligns_compatible_index_dtypes(labels, inplace):
    source = pd.Series(
        [1.0, 2.0], index=pd.Index(sorted(labels), dtype="int32")
    )
    other = pd.Series([3.0, 4.0], index=pd.Index(labels, dtype="int64"))
    actual = cudf.from_pandas(source)
    result = actual.where(
        [False, False], cudf.from_pandas(other), inplace=inplace
    )
    expected = source.where([False, False], other, inplace=inplace)
    assert_eq(source if inplace else expected, actual if inplace else result)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow decimal replacement"
)
@pytest.mark.parametrize("scale", [0, 2])
def test_where_rejects_wider_arrow_decimal(scale):
    dtype = pd.ArrowDtype(pa.decimal128(3, scale))
    source = cudf.Series([Decimal("1")], dtype=dtype)
    with pytest.raises(NotImplementedError, match="wider precision"):
        source.where([False], Decimal("1000"))
