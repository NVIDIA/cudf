# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize(
    "values,kwargs",
    [
        (np.array([float(2**63)]), {"unit": "ns"}),
        (np.array([np.nextafter(float(-(2**63)), -np.inf)]), {"unit": "ns"}),
        (np.array([-1e20]), {"unit": "ns"}),
        (np.array([np.iinfo(np.uint64).max], dtype="uint64"), {"unit": "ns"}),
        (["1677-09-21 00:12:43.145224192"], {}),
        (
            ["21/09/1677 00:12:43.145224192"],
            {"format": "%d/%m/%Y %H:%M:%S.%f"},
        ),
    ],
)
@pytest.mark.parametrize("box", [None, "Series", "Index"])
def test_to_datetime_storage_bounds(values, kwargs, box):
    reference = getattr(pd, box)(values) if box else values
    with cudf.option_context("mode.pandas_compatible", True):
        data = getattr(cudf, box)(values) if box else values
        try:
            expected = pd.to_datetime(reference, **kwargs)
        except (pd.errors.OutOfBoundsDatetime, OverflowError) as err:
            with pytest.raises(type(err)):
                cudf.to_datetime(data, **kwargs)
        else:
            assert_eq(expected, cudf.to_datetime(data, **kwargs))


@pytest.mark.parametrize(
    "values,kwargs",
    [
        (np.array([np.nextafter(float(2**63), -np.inf)]), {"unit": "ns"}),
        (np.array([float(-(2**63))]), {"unit": "ns"}),
        (np.array([np.nextafter(float(-(2**63)), np.inf)]), {"unit": "ns"}),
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


@pytest.mark.parametrize("offset", [1, 31, 32, 33])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_to_datetime_sliced_sentinel_validity(offset, unit):
    values = [9] * offset + [0, np.iinfo(np.int64).min, None, 7]
    original = cudf.Series(values, dtype="int64")
    source = original.iloc[offset:]
    assert source._column.offset == offset
    actual = cudf.to_datetime(source, unit=unit)
    expected = pd.to_datetime(pd.Series([0, pd.NaT, None, 7]), unit=unit)
    assert actual.to_arrow().is_valid().to_pylist() == [
        True,
        False,
        False,
        True,
    ]
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(actual.to_pandas()), pd.DatetimeIndex(expected)
    )
    assert source.iloc[1] == np.iinfo(np.int64).min


def test_to_datetime_all_nat_strings_utc():
    values = ["NaT", None]
    with cudf.option_context("mode.pandas_compatible", True):
        actual = cudf.to_datetime(values, utc=True)
    expected = pd.to_datetime(values, utc=True)
    assert actual.dtype == expected.dtype
    assert_eq(actual, expected)


def test_to_datetime_convert_non_utc_zone_in_compatible_mode():
    values = ["2024-03-30", "2024-03-31", "2024-04-01"]
    with cudf.option_context("mode.pandas_compatible", True):
        source = cudf.DatetimeIndex(values).tz_localize("Europe/Berlin")
        actual = cudf.to_datetime(source, utc=True)
    expected = pd.to_datetime(
        pd.DatetimeIndex(values).tz_localize("Europe/Berlin"), utc=True
    )
    assert actual.dtype.tz is expected.dtype.tz
    assert_eq(actual, expected)


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize("wide", ["1000-01-01", "3000-01-01"])
def test_datetime64_coerce_mixed_resolutions(wide, reversed_order):
    values = [
        np.datetime64(wide, "s"),
        np.datetime64(1, "ns"),
        np.datetime64(1, "2D"),
        np.datetime64("NaT", "ns"),
    ]
    if reversed_order:
        values.reverse()
    assert_eq(
        pd.to_datetime(values, errors="coerce"),
        cudf.to_datetime(values, errors="coerce"),
    )


@pytest.mark.parametrize(
    "fraction", ["0000000011", "0000000001", "123456789012345"]
)
@pytest.mark.parametrize("reversed_order", [False, True])
def test_to_datetime_infers_long_fraction(fraction, reversed_order):
    values = [
        None,
        "2018-10-26 12:00:00.123",
        f"2018-10-26 12:00:00.{fraction}",
    ]
    if reversed_order:
        values.reverse()
    with cudf.option_context("mode.pandas_compatible", True):
        assert_eq(pd.to_datetime(values), cudf.to_datetime(values))


@pytest.mark.parametrize("tz", [None, "US/Eastern"])
@pytest.mark.parametrize("utc", [False, True])
def test_to_datetime_imports_pandas_index_frequency(tz, utc):
    source = pd.date_range(
        "2024-01-01", periods=4, freq="D", tz=tz, name="dates"
    )
    with cudf.option_context("mode.pandas_compatible", True):
        result = cudf.to_datetime(source, utc=utc)
    expected = pd.to_datetime(source, utc=utc)
    assert result.freq == expected.freq
    pd.testing.assert_index_equal(result.to_pandas(), expected)


@pytest.mark.parametrize("unit", ["ps", "fs", "as"])
def test_datetime64_coerce_truncates_subnanosecond_units(unit):
    values = [
        np.datetime64(1100, unit),
        np.datetime64(-1100, unit),
        np.datetime64(1, "2D"),
    ]
    assert_eq(
        pd.to_datetime(values, errors="coerce"),
        cudf.to_datetime(values, errors="coerce"),
    )
