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


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 dtype selectors")
@pytest.mark.parametrize("kind", ["category", "interval"])
@pytest.mark.parametrize("selector", ["class", "family", "exact", "mixed"])
@pytest.mark.parametrize("keyword", ["include", "exclude"])
def test_select_dtypes_native_dtype_specs(kind, selector, keyword):
    pdf = pd.DataFrame(
        {
            "category": pd.Categorical(["a", "b", "a"]),
            "ordered": pd.Categorical(["a", "b", "a"], ordered=True),
            "right": pd.arrays.IntervalArray.from_breaks([0, 1, 2, 3]),
            "left": pd.arrays.IntervalArray.from_breaks(
                [0, 1, 2, 3], closed="left"
            ),
            "integer": [1, 2, 3],
        }
    )
    dtype_name = "CategoricalDtype" if kind == "category" else "IntervalDtype"
    pd_type = getattr(pd, dtype_name)
    gd_type = getattr(cudf, dtype_name)
    if selector == "exact":
        args = (["a", "b"],) if kind == "category" else ("int64", "right")
        pd_spec, gd_spec = pd_type(*args), gd_type(*args)
    elif selector == "family":
        pd_spec, gd_spec = pd_type(), gd_type()
    else:
        pd_spec, gd_spec = pd_type, gd_type
        if selector == "mixed":
            pd_spec, gd_spec = [pd_spec, "int64"], [gd_spec, "int64"]
    assert_eq(
        pdf.select_dtypes(**{keyword: pd_spec}),
        cudf.from_pandas(pdf).select_dtypes(**{keyword: gd_spec}),
    )


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 dtype selectors")
def test_select_dtypes_nested_object_metadata():
    pdf = pd.DataFrame(
        {
            "string": pd.array(["x", "y"], dtype="str"),
            "object": np.array([{"k": 1}, None], dtype=object),
            "arrow": pd.array(
                [{"k": 1}, None],
                dtype=pd.ArrowDtype(pa.struct([("k", pa.int64())])),
            ),
        }
    )
    with cudf.option_context("mode.pandas_compatible", True):
        got = cudf.from_pandas(pdf).select_dtypes(
            include=object, exclude=pd.api.extensions.ExtensionDtype
        )
    assert list(got.columns) == ["object"]
    assert_eq(pdf[["object"]], got)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 safe integer inference"
)
@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
@pytest.mark.parametrize(
    "value",
    [float(2**63), float(-(2**63)), np.nextafter(float(2**63), 0), 1.00000001],
)
def test_convert_dtypes_exact_int64_bounds(kind, value):
    data = [value, None]
    if kind == "DataFrame":
        data = {"a": data}
    expected = getattr(pd, kind)(data)
    got = cudf.from_pandas(expected).convert_dtypes()
    assert_eq(expected.convert_dtypes(), got)


def test_nonfinite_decimal_explicit_float():
    values = [Decimal("1.25"), Decimal("NaN")]
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.Series(values, dtype="float64")
    assert_eq(pd.Series(values, dtype="float64"), actual)
