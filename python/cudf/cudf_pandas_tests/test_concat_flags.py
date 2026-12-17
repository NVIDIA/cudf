# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import deque

import pandas as xpd
import pandas._testing as tm
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas.fast_slow_proxy import FallbackError, _State

pd = xpd._fsproxy_slow


def test_str_cat_iterator_flags(monkeypatch):
    series = xpd.Series(["a", "b", "c", "d"])
    other = xpd.Series(["d", "a", "e", "b"], index=[3, 0, 4, 1])
    values = [other, series.to_numpy()]
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(FallbackError, match="function called was cat"):
            series.str.cat(iter(values), join="outer", na_rep="-")
    result = series.str.cat(iter(values), join="outer", na_rep="-")
    expected = pd.Series(["aaa", "bbb", "c-c", "ddd", "-e-"])
    tm.assert_series_equal(result, expected)


@pytest.mark.parametrize("allow_duplicates", [True, False])
def test_concat_opaque_iterable_flags(allow_duplicates, monkeypatch):
    def make_frames(module):
        return deque(
            module.DataFrame({"a": [value]}).set_flags(
                allows_duplicate_labels=allow_duplicates
            )
            for value in (1, 2)
        )

    expected = pd.concat(make_frames(pd), ignore_index=True)
    inputs = make_frames(xpd)
    original = tuple(inputs)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.concat(inputs, ignore_index=True)
    assert all(x is y for x, y in zip(inputs, original, strict=True))
    assert (
        result.flags.allows_duplicate_labels
        == expected.flags.allows_duplicate_labels
    )
    assert result.to_dict("list") == expected.to_dict("list")


@pytest.mark.parametrize("cycle", [False, True])
def test_callback_mutates_captured_deque_with_proxy(cycle):
    element = xpd.Series([5])
    captured = deque([element], maxlen=4)
    if cycle:
        captured.append(captured)

    def record(value):
        captured.append(value)
        return value

    result = xpd.Series([1, 2]).map(record)
    assert captured[0] is element
    if cycle:
        assert captured[1] is captured
    assert list(captured)[-2:] == [1, 2]
    assert result.tolist() == [1, 2]


@pytest.mark.skipif(PANDAS_GE_31, reason="pandas 3.0 duplicate melt labels")
@pytest.mark.parametrize("allow_duplicates", [True, False])
def test_melt_named_value_axis(allow_duplicates):
    expected = pd.DataFrame({"a": [1], "b": [2]})
    expected.columns.name = "value"
    expected.flags.allows_duplicate_labels = allow_duplicates
    actual = xpd.DataFrame(expected).set_flags(
        allows_duplicate_labels=allow_duplicates
    )
    tm.assert_frame_equal(xpd.melt(actual)._fsproxy_slow, pd.melt(expected))
    if allow_duplicates:
        tm.assert_frame_equal(actual.melt()._fsproxy_slow, expected.melt())
    else:
        with pytest.raises(pd.errors.DuplicateLabelError):
            actual.melt()


@pytest.mark.skipif(PANDAS_GE_31, reason="pandas 3.0 duplicate melt labels")
@pytest.mark.parametrize("method", [False, True])
def test_refused_melt_keeps_input_on_gpu(monkeypatch, method):
    frame = xpd.DataFrame(
        {"a": [1], "b": [2]}, columns=pd.Index(["a", "b"], name="value")
    )
    assert frame._fsproxy_state is _State.FAST
    wrapped = frame._fsproxy_wrapped
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(FallbackError, match="function called was melt"):
        if method:
            frame.melt()
        else:
            xpd.melt(frame)
    assert frame._fsproxy_wrapped is wrapped


def test_concat_deque_empty_series_preserves_input_flags(monkeypatch):
    def inputs(module):
        nonempty = module.Series([1])
        nonempty.attrs["source"] = "first"
        empty = module.Series([], dtype="int64").set_flags(
            allows_duplicate_labels=False
        )
        return deque([nonempty, empty])

    expected = pd.concat(inputs(pd))
    series = inputs(xpd)
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.concat(series)
    assert series[0].flags.allows_duplicate_labels
    assert series[0].attrs == {"source": "first"}
    assert result.attrs == expected.attrs
    tm.assert_series_equal(result._fsproxy_slow, expected)
