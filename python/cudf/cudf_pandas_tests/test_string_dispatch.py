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
