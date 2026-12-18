# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import warnings

import pandas as xpd
import pytest

from cudf.pandas import LOADED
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
