# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 datetime bounds checks"
)
@pytest.mark.parametrize(
    "values,kwargs",
    [
        (np.array([float(2**63)]), {"unit": "ns"}),
        (np.array([np.iinfo(np.uint64).max], dtype="uint64"), {"unit": "ns"}),
        (["1677-09-21 00:12:43.145224192"], {}),
        (
            ["21/09/1677 00:12:43.145224192"],
            {"format": "%d/%m/%Y %H:%M:%S.%f"},
        ),
    ],
)
@pytest.mark.parametrize("container", [list, cudf.Series, cudf.Index])
def test_to_datetime_rejects_reserved_or_overflowed_storage(
    values, kwargs, container
):
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        pd.to_datetime(values, **kwargs)
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        cudf.to_datetime(container(values), **kwargs)


@pytest.mark.parametrize(
    "values,kwargs",
    [
        (np.array([np.nextafter(float(2**63), -np.inf)]), {"unit": "ns"}),
        (np.array([np.iinfo(np.int64).max], dtype="uint64"), {"unit": "ns"}),
        (["1677-09-21 00:12:43.145224193"], {}),
        (
            ["21/09/1677 00:12:43.145224193"],
            {"format": "%d/%m/%Y %H:%M:%S.%f"},
        ),
    ],
)
def test_to_datetime_keeps_boundary_neighbors(values, kwargs):
    expected = pd.to_datetime(values, **kwargs)
    actual = cudf.to_datetime(values, **kwargs)
    assert_eq(expected, actual)


def test_to_datetime_keeps_literal_nat_and_nulls():
    values = ["1970-01-01 00:00:00.000000000", "NaT", None]
    kwargs = {"format": "%Y-%m-%d %H:%M:%S.%f"}
    assert_eq(
        pd.to_datetime(values, **kwargs), cudf.to_datetime(values, **kwargs)
    )


def test_to_datetime_all_null_numeric_unit():
    result = cudf.to_datetime(cudf.Series([None], dtype="float64"), unit="s")
    assert result.isna().all()


@pytest.mark.parametrize(
    "values",
    [
        [0, 1, -1],
        [1.0],
        [1.5],
        [10_000.000000001],
        [1.5, np.nan],
        [0.5, None, -1.25],
    ],
)
def test_to_datetime_weeks(values):
    assert_eq(
        pd.to_datetime(values, unit="W"), cudf.to_datetime(values, unit="W")
    )


@pytest.mark.parametrize("unit", ["W", "D", "s", "ms", "us", "ns"])
def test_to_datetime_numeric_nat_before_promotion(unit):
    values = np.array([0, np.iinfo(np.int64).min, 1], dtype="int64")
    result = cudf.to_datetime(values, unit=unit)
    assert_eq(pd.to_datetime(values, unit=unit), result)
    assert result._column.null_count == 1


@pytest.mark.parametrize("value", [1, 1.0, 1.5])
def test_to_datetime_rejects_unknown_numeric_unit(value):
    with pytest.raises(ValueError, match="Unrecognized unit"):
        cudf.to_datetime([value], unit="invalid")


@pytest.mark.parametrize("value", [-19_000.25, 19_000.25])
def test_to_datetime_fractional_week_overflow(value):
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        pd.to_datetime([value], unit="W")
    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        cudf.to_datetime([value], unit="W")


@pytest.mark.parametrize("tz", [None, "UTC", "US/Eastern"])
def test_to_datetime_utc_preserves_datetime_index_frequency(tz):
    source = pd.date_range(
        "2023-03-10", periods=5, freq="D", tz=tz, name="dates"
    )
    actual = cudf.to_datetime(cudf.from_pandas(source), utc=True)
    expected = pd.to_datetime(source, utc=True)
    assert actual.freq == expected.freq
    pd.testing.assert_index_equal(actual.to_pandas(), expected)
