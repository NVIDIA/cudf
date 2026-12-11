# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from decimal import Decimal

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("na_value", [pd.NA, np.nan])
@pytest.mark.parametrize(
    "other", [["z", "y", "x"], ["z"], ("x", "y", "z"), {"zz": 1}]
)
def test_where_string_replacement_semantics(storage, na_value, other):
    dtype = pd.StringDtype(storage=storage, na_value=na_value)
    expected = pd.Series(["a", "b", "c"], dtype=dtype).where(
        [True, False, True], other
    )
    actual = xpd.Series(["a", "b", "c"], dtype=dtype).where(
        [True, False, True], other
    )
    if isinstance(other, list):
        assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 listlike EA replacements"
)
@pytest.mark.parametrize(
    "other", [[Decimal("1"), Decimal("2"), Decimal("3")], [Decimal("1")]]
)
def test_arrow_decimal_where_keeps_precision(other):
    dtype = pd.ArrowDtype(pa.decimal128(7, 3))
    expected = pd.Series(
        [Decimal("1"), None, Decimal("3")], dtype=dtype
    ).where([True, False, True], other)
    actual = xpd.Series([Decimal("1"), None, Decimal("3")], dtype=dtype).where(
        [True, False, True], other
    )
    assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 inplace where")
@pytest.mark.parametrize(
    "dtype", ["int64", "float32", "Int64", "int64[pyarrow]"]
)
def test_where_compact_replacement_preserves_receiver(dtype):
    expected = pd.Series([1, 2, 3], dtype=dtype)
    actual = xpd.Series([1, 2, 3], dtype=dtype)
    cond = [False, True, False]
    other = np.array(
        [10, 30], dtype="float32" if dtype == "float32" else "int64"
    )
    if dtype in {"Int64", "int64[pyarrow]"}:
        for source in (expected, actual):
            with pytest.raises(IndexError):
                source.where(cond, other, inplace=True)
    else:
        for source in (expected, actual):
            assert source.where(cond, other, inplace=True) is source
        assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)
