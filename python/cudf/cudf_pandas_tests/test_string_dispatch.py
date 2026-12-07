# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pandas as xpd
import pytest

import cudf
from cudf.pandas.fast_slow_proxy import _State

pd = xpd._fsproxy_slow


def test_pipe_does_not_enable_pandas_fallback_for_native_calls():
    calls = []

    def native_count(_):
        calls.append(None)
        return (
            cudf.Series(["1"], dtype=object)
            .str.count("1")
            .to_arrow()
            .to_pylist()
        )

    series = xpd.Series([1])
    assert series.pipe(native_count) == [1]

    async def count_later():
        async def count():
            return native_count(None)

        return await series.pipe(lambda _: asyncio.create_task(count()))

    assert asyncio.run(count_later()) == [1]
    assert len(calls) == 2


@pytest.mark.parametrize(
    "method,args",
    [("split", ()), ("rsplit", ()), ("findall", ("[a-z]+",)), ("isdigit", ())],
)
def test_non_null_inferred_strings_stay_on_gpu(method, args):
    values = ["123", "foo bar", "abc", ""]
    expected = getattr(pd.Series(values, dtype="str").str, method)(*args)
    result = getattr(xpd.Series(values, dtype="str").str, method)(*args)
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


def test_fillna_does_not_enable_pandas_fallback_in_mapping_callback():
    native = cudf.Series(["1", None], dtype=object)

    class FillValues(dict):
        def items(self):
            try:
                native.str.count("1")
                native.fillna(pd.NA)
            except (NotImplementedError, cudf.errors.MixedTypeError):
                return {"a": 42.0}.items()
            return super().items()

    frame = xpd.DataFrame({"a": [1.0, None]})
    result = frame.fillna(FillValues(a=1.0))
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_frame_equal(
        result.as_cpu_object(), pd.DataFrame({"a": [1.0, 1.0]})
    )


@pytest.mark.parametrize("brackets", [False, True])
@pytest.mark.parametrize("values", [["a b", "c d"], ["a b", "c"]])
def test_list_string_indexing(brackets, values):
    fast = xpd.Series(values, dtype="str").str.split().str
    slow = pd.Series(values, dtype="str").str.split().str
    if brackets:
        result, expected = fast[1], slow[1]
    else:
        result, expected = fast.get(1), slow.get(1)
    if values[-1] == "c d":
        assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


@pytest.mark.parametrize("values", [["aab", "b"], ["aab", "b", None]])
def test_object_string_count_stays_on_gpu(values):
    result = xpd.Series(values, dtype=object).str.count("a")
    expected = pd.Series(values, dtype=object).str.count("a")
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)


def test_arrow_unicode_isdigit_stays_on_gpu():
    values = ["élan", "α", "123", "¼", "\U000104a0", "1\n", "", None]
    result = xpd.Series(values, dtype="string[pyarrow]").str.isdigit()
    expected = pd.Series(values, dtype="string[pyarrow]").str.isdigit()
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_series_equal(result.as_cpu_object(), expected)
