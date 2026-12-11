# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import NotImplementedFallbackError, _State
from cudf.pandas.module_accelerator import disable_module_accelerator

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow
pytestmark = pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 inferred-frequency deprecation"
)


def _capture(index):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = [index.inferred_freq, index.inferred_freq]
    return values, [(type(w.message), str(w.message)) for w in caught]


def _index(module, kind, frequency):
    if kind == "datetime":
        return module.date_range("2020-01-01", periods=5, freq=frequency)
    return module.timedelta_range("0 days", periods=5, freq=frequency)


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
@pytest.mark.parametrize("frequency", ["D", "24h", "2h", "7D"])
@pytest.mark.parametrize("option", [None, False, True])
def test_inferred_frequency_return_type_and_warning(kind, frequency, option):
    with pd.option_context("future.infer_freq_returns_offset", option):
        with disable_module_accelerator():
            expected, expected_warnings = _capture(_index(pd, kind, frequency))
        actual, actual_warnings = _capture(_index(xpd, kind, frequency))
    assert actual == expected
    assert [isinstance(value, str) for value in actual] == [
        isinstance(value, str) for value in expected
    ]
    assert actual_warnings == expected_warnings


@pytest.mark.parametrize("option", [None, False, True])
@pytest.mark.parametrize(
    "values",
    [
        [],
        [pd.NaT] * 3,
        ["2020-01-01", None, "2020-01-03"],
        ["2020-01-01"],
        ["2020-01-01", "2020-01-03", "2020-01-08"],
    ],
)
def test_uninferable_frequency_is_quiet(option, values):
    with pd.option_context("future.infer_freq_returns_offset", option):
        with disable_module_accelerator():
            expected, expected_warnings = _capture(pd.DatetimeIndex(values))
        actual, actual_warnings = _capture(xpd.DatetimeIndex(values))
    assert actual == expected == [None, None]
    assert actual_warnings == expected_warnings == []


@pytest.mark.parametrize("kind", ["datetime", "timedelta"])
def test_inferred_frequency_warning_as_error_and_option_change(kind):
    with disable_module_accelerator():
        expected_index = _index(pd, kind, "D")
    index = _index(xpd, kind, "D")
    initial_state = index._fsproxy_state
    with pd.option_context("future.infer_freq_returns_offset", None):
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.Pandas4Warning)
            with pytest.raises(pd.errors.Pandas4Warning, match="BaseOffset"):
                _ = index.inferred_freq
            assert index._fsproxy_state is initial_state
            with disable_module_accelerator():
                with pytest.raises(
                    pd.errors.Pandas4Warning, match="BaseOffset"
                ):
                    _ = expected_index.inferred_freq
    for option in (True, False):
        with pd.option_context("future.infer_freq_returns_offset", option):
            with disable_module_accelerator():
                expected, expected_warnings = _capture(expected_index)
            actual, caught = _capture(index)
            assert actual == expected
            assert caught == expected_warnings == []


@pytest.mark.parametrize("frequency", ["W-MON", "ME"])
@pytest.mark.parametrize("option", [None, False, True])
def test_anchored_inferred_frequency(frequency, option):
    with pd.option_context("future.infer_freq_returns_offset", option):
        with disable_module_accelerator():
            expected_index = _index(pd, "datetime", frequency)
            expected, expected_warnings = _capture(expected_index)
        actual, actual_warnings = _capture(xpd.DatetimeIndex(expected_index))
    assert actual == expected
    assert actual_warnings == expected_warnings


@pytest.mark.parametrize(
    "frequency, expected",
    [("D", "D"), ("24h", "D"), ("7D", "W-WED"), ("744h", "31D")],
)
def test_inferred_frequency_respects_strict_dispatch(
    monkeypatch, frequency, expected
):
    dates = xpd.date_range("2020-01-15", periods=5, freq=frequency)
    durations = xpd.TimedeltaIndex([0, 1, 2], dtype="timedelta64[s]")
    assert durations._fsproxy_state is _State.FAST
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pd.option_context("future.infer_freq_returns_offset", False):
        assert dates.inferred_freq == expected
        with pytest.raises(NotImplementedFallbackError):
            _ = durations.inferred_freq
    assert dates._fsproxy_state is _State.FAST
    assert durations._fsproxy_state is _State.FAST


@pytest.mark.parametrize("option", [None, False, True])
def test_inference_uses_all_dates_for_possible_calendar_alias(option):
    with pd.option_context("future.infer_freq_returns_offset", option):
        with disable_module_accelerator():
            expected_index = pd.date_range(
                "2021-07-01", periods=4, freq="744h"
            )
            expected, expected_warnings = _capture(expected_index)
        index = xpd.date_range("2021-07-01", periods=4, freq="744h")
        assert index._fsproxy_state is _State.FAST
        actual, actual_warnings = _capture(index)
    assert actual == expected
    assert actual_warnings == expected_warnings


def test_inferred_offset_preserves_nanoseconds_in_arithmetic():
    value = np.datetime64(3, "ns")
    with pd.option_context("future.infer_freq_returns_offset", True):
        with disable_module_accelerator():
            expected = pd.date_range(
                "2020-01-01", periods=5, freq="2h"
            ).inferred_freq + pd.Timestamp(value)
        offset = xpd.date_range(
            "2020-01-01", periods=5, freq="2h"
        ).inferred_freq
        actual = offset + xpd.Timestamp(value)
    assert actual.value == expected.value


@pytest.mark.parametrize("freq", ["ME", "-1ME"])
@pytest.mark.parametrize("option", [None, False, True])
def test_month_end_inference_stays_fast(monkeypatch, freq, option):
    with disable_module_accelerator():
        source = pd.date_range("2024-03-31 01:02:03", periods=5, freq=freq)
    index = xpd.DatetimeIndex(source.to_numpy())
    index._fsproxy_fast._freq = source.freq
    assert index._fsproxy_state is _State.FAST
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pd.option_context("future.infer_freq_returns_offset", option):
        with disable_module_accelerator():
            expected = _capture(source)
        actual = _capture(index)
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK")
    assert actual == expected


def test_month_end_inference_checks_complete_index(monkeypatch):
    values = ["2024-01-31", "2024-02-29", "2024-03-31", "2024-05-31"]
    index = xpd.DatetimeIndex(values)
    index._fsproxy_fast._freq = pd.offsets.MonthEnd()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(NotImplementedFallbackError):
        _ = index.inferred_freq


def test_inferred_freq_rejects_wrapping_step(monkeypatch):
    bounds = np.iinfo("int64")
    ticks = [bounds.max - 4, bounds.max - 2, bounds.max, bounds.min + 1]
    raw = np.array(ticks, dtype="datetime64[ns]")
    expected = pd.DatetimeIndex(raw).inferred_freq
    index = xpd.DatetimeIndex(raw)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    assert index.inferred_freq is expected is None
