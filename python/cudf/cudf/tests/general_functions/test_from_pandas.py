# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


def test_from_pandas_function():
    pdf = pd.DataFrame({"x": [1, 2, 3]})
    gdf = cudf.from_pandas(pdf)
    assert isinstance(gdf, cudf.DataFrame)
    assert_eq(pdf, gdf)

    gdf = cudf.from_pandas(pdf.x)
    assert isinstance(gdf, cudf.Series)
    assert_eq(pdf.x, gdf)

    with pytest.raises(TypeError):
        cudf.from_pandas(123)


@pytest.mark.parametrize("timezone", ["Europe/Paris", "US/Eastern"])
@pytest.mark.parametrize("kind", ["Series", "DataFrame"])
def test_pandas_timezone_constructor_in_compatible_mode(timezone, kind):
    values = pd.Series(
        pd.DatetimeIndex(
            ["2020-01-01", None, "2020-02-01"], tz=ZoneInfo(timezone)
        ),
        name="date",
    )
    expected = values if kind == "Series" else values.to_frame()
    with cudf.option_context("mode.pandas_compatible", True):
        actual = getattr(cudf, kind)(expected)
    assert_eq(expected, actual)


def test_imported_timezone_scalar_retains_column_timezone():
    source = pd.DatetimeIndex(["2020-01-01", None], tz="Europe/Paris")
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(source)
        assert actual[0].tz is source[0].tz
        assert actual[1] is pd.NaT


@pytest.mark.parametrize("ordered", [True, False])
def test_pandas_timezone_categorical_in_compatible_mode(ordered):
    values = pd.DatetimeIndex(
        ["2020-01-01", None, "2020-02-01"], tz=ZoneInfo("Europe/Paris")
    )
    expected = pd.Series(pd.Categorical(values, ordered=ordered))
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.from_pandas(expected)
    assert_eq(expected, actual)
