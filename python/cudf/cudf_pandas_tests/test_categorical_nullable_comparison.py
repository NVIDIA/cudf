# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "categories_dtype",
    ["Int64", "Float64", "int64[pyarrow]", "boolean", "string", "str"],
)
@pytest.mark.parametrize(
    "numeric_dtype", ["int64", "float64", "bool", "Int64", "int64[pyarrow]"]
)
@pytest.mark.parametrize("has_nulls", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("operation", [operator.eq, operator.ne])
def test_categorical_nullable_categories_numpy_comparison(
    categories_dtype, numeric_dtype, has_nulls, reverse, operation
):
    categories = pd.Index(
        [False, True]
        if categories_dtype == "boolean"
        else ["a", "b"]
        if categories_dtype in {"string", "str"}
        else [1, 2],
        dtype=categories_dtype,
    )
    categorical = pd.Series(
        pd.Categorical.from_codes(
            [0, 1, -1 if has_nulls else 0], categories=categories
        )
    )
    numeric = pd.Series(
        [False, True, True] if numeric_dtype == "bool" else [1, 2, 3],
        dtype=numeric_dtype,
    )
    left, right = (categorical, numeric) if reverse else (numeric, categorical)
    actual_left, actual_right = xpd.Series(left), xpd.Series(right)
    if (
        categories_dtype in {"boolean", "string"}
        and has_nulls
        and (reverse or numeric_dtype != "int64[pyarrow]")
    ):
        for lhs, rhs in [
            (left, right),
            (actual_left._fsproxy_fast, actual_right._fsproxy_fast),
            (actual_left, actual_right),
        ]:
            with pytest.raises(
                TypeError, match="boolean value of NA is ambiguous"
            ):
                operation(lhs, rhs)
    else:
        expected = operation(left, right)
        actual = operation(actual_left, actual_right)
        assert actual._fsproxy_state is _State.FAST
        assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]"])
def test_categorical_comparison_with_missing_boolean(dtype):
    left = pd.Series(
        pd.Categorical([1, 2], categories=pd.Index([1, 2], dtype="Int64"))
    )
    right = pd.Series([True, None], dtype=dtype)
    for lhs, rhs in (
        (left, right),
        (xpd.Series(left)._fsproxy_fast, xpd.Series(right)._fsproxy_fast),
    ):
        with pytest.raises(
            TypeError, match="boolean value of NA is ambiguous"
        ):
            lhs == rhs
