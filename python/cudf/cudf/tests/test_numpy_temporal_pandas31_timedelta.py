# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
@pytest.mark.parametrize("unit", ["M", "Y"])
def test_timedelta_calendar_units_match_pandas(unit):
    values = np.array([1, 2, -1, 0, 12], dtype=f"m8[{unit}]")
    values[-1] = "NaT"
    assert_eq(pd.Series(values), cudf.Series(values))
    with cudf.option_context("mode.pandas_compatible", False):
        assert_eq(
            cudf.Series(values).astype(object),
            cudf.Series(values, dtype=object),
        )
    assert_eq(
        pd.Series(values, dtype="category"),
        cudf.Series(values, dtype="category"),
    )
    assert_eq(
        pd.DataFrame(values, dtype="category"),
        cudf.DataFrame(values, dtype="category"),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
@pytest.mark.parametrize("unit,value", [("Y", 1000), ("M", 12000)])
def test_timedelta_calendar_units_validate_explicit_resolution(unit, value):
    dtype = np.dtype("m8[ns]")
    valid = np.array([1], dtype=f"m8[{unit}]")
    invalid = np.array([value], dtype=valid.dtype)

    def inputs(values):
        yield values
        yield {"x": values}
        yield np.rec.fromarrays([values], names="x")
        yield np.rec.fromarrays([values, [1]], names="x,y")

    for data in inputs(valid):
        assert_eq(
            pd.DataFrame(data, dtype=dtype), cudf.DataFrame(data, dtype=dtype)
        )
    for mod in (pd, cudf):
        with pytest.raises(pd.errors.OutOfBoundsTimedelta):
            mod.Series(invalid, dtype=dtype)
        for data in inputs(invalid):
            with pytest.raises(pd.errors.OutOfBoundsTimedelta):
                mod.DataFrame(data, dtype=dtype)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
def test_timedelta_calendar_fields_selection():
    records = np.array(
        [(1, 1000), (2, 1000)], dtype=[("x", "m8[Y]"), ("y", "m8[Y]")]
    )
    for columns in ([], ["x"]):
        assert_eq(
            pd.DataFrame(records, columns=columns, dtype="m8[ns]"),
            cudf.DataFrame(records, columns=columns, dtype="m8[ns]"),
        )
    for mod in (pd, cudf):
        with pytest.raises(ValueError, match="no field of name missing"):
            mod.DataFrame(records, columns=["missing"], dtype="m8[s]")


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 calendar-unit alignment"
)
@pytest.mark.parametrize("columns", [["missing"], ["missing", "x"]])
def test_timedelta_empty_calendar_fields_selection(columns):
    records = np.empty(0, dtype=[("x", "m8[Y]"), ("y", "m8[M]")])
    assert_eq(
        pd.DataFrame(records, columns=columns, dtype="m8[s]"),
        cudf.DataFrame(records, columns=columns, dtype="m8[s]"),
    )
