# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import warnings

import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "api,kwargs",
    [
        ("from_records", {}),
        ("read_csv", {"float_precision": "high"}),
        ("read_json", {"convert_dates": False}),
        ("read_json", {"keep_default_dates": False}),
    ],
)
def test_constructor_io_deprecations_through_fallback(api, kwargs):
    results = []
    recorded = []
    for module in (pd, xpd):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if api == "from_records":
                result = module.DataFrame.from_records({"a": [1, 2]})
            elif api == "read_csv":
                result = module.read_csv(io.StringIO("a\n1.25\n"), **kwargs)
            else:
                result = module.read_json(
                    io.StringIO('{"a": 1}\n'), lines=True, **kwargs
                )
        results.append(result)
        recorded.append([(type(w.message), str(w.message)) for w in caught])
    assert recorded[0] == recorded[1]
    assert_eq(results[0], results[1]._fsproxy_slow)


@pytest.mark.parametrize("buffer_type", [io.StringIO, io.BytesIO])
def test_datetime_csv_stream_written_once(buffer_type, monkeypatch):
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    with disable_module_accelerator():
        source = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=2)})
        expected = buffer_type()
        source.to_csv(expected, index=False, chunksize=1)

    # The proxy routes consumable IOBase streams to pandas before writing.
    # A late fallback would leave a prefix followed by a second header.
    frame = xpd.DataFrame(source)
    actual = buffer_type()
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(FallbackError, match="to_csv"):
            frame.to_csv(actual, index=False, chunksize=1)
    assert not actual.getvalue()
    frame.to_csv(actual, index=False, chunksize=1)
    assert actual.getvalue() == expected.getvalue()
