# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest

import cudf
from cudf.api.extensions import no_default
from cudf.testing import assert_eq


def _capture(call):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = call()
    return result, records


def _assert_warning_parity(expected, actual):
    assert [(x.category.__name__, str(x.message)) for x in actual] == [
        (x.category.__name__, str(x.message)) for x in expected
    ]
    assert all(x.filename == __file__ for x in actual)


_METHODS = [
    ("DataFrame", name)
    for name in (
        "drop",
        "rename",
        "reset_index",
        "set_index",
        "dropna",
        "drop_duplicates",
        "sort_values",
        "sort_index",
        "eval",
    )
] + [
    ("Series", name)
    for name in (
        "drop",
        "rename",
        "reset_index",
        "dropna",
        "drop_duplicates",
        "sort_values",
        "sort_index",
    )
]


@pytest.mark.parametrize("kind", ["Series", "DatetimeIndex"])
@pytest.mark.parametrize(
    "alias,canonical",
    [
        ("weekday", "day_of_week"),
        ("dayofweek", "day_of_week"),
        ("dayofyear", "day_of_year"),
        ("daysinmonth", "days_in_month"),
    ],
)
def test_datetime_alias_deprecation(kind, alias, canonical):
    expected = pd.date_range("2024-02-27", periods=4)
    actual = cudf.from_pandas(expected)
    if kind == "Series":
        expected, actual = pd.Series(expected).dt, cudf.Series(actual).dt
    _, expected_warnings = _capture(lambda: getattr(expected, alias))
    actual_result, actual_warnings = _capture(lambda: getattr(actual, alias))
    canonical_result, canonical_warnings = _capture(
        lambda: getattr(actual, canonical)
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert not canonical_warnings
    assert_eq(canonical_result, actual_result)


@pytest.mark.parametrize("dayfirst", [no_default, False])
@pytest.mark.parametrize("yearfirst", [no_default, False])
@pytest.mark.parametrize("ambiguous", [no_default, "raise"])
def test_datetime_constructor_deprecated_flags(dayfirst, yearfirst, ambiguous):
    kwargs = {
        name: value
        for name, value in (
            ("dayfirst", dayfirst),
            ("yearfirst", yearfirst),
            ("ambiguous", ambiguous),
        )
        if value is not no_default
    }
    data = ["2024-01-01", "2024-01-02"]
    expected, expected_warnings = _capture(
        lambda: pd.DatetimeIndex(data, **kwargs)
    )
    actual, actual_warnings = _capture(
        lambda: cudf.DatetimeIndex(data, **kwargs)
    )
    _assert_warning_parity(expected_warnings, actual_warnings)
    assert_eq(expected, actual)
