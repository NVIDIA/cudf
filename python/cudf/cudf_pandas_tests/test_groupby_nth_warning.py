# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def _capture(call):
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        result = call()
    return result, [
        (record.category.__name__, str(record.message)) for record in records
    ]


@pytest.mark.parametrize("series", [False, True])
@pytest.mark.parametrize("key", [0, -1, [0, 1], slice(None, 2)])
def test_groupby_nth_indexer_warns_once(series, key, monkeypatch):
    def grouped(module):
        frame = module.DataFrame({"a": [1, 1, 2], "b": [1, 2, 3]})
        group = frame.groupby("a")
        return group["b"] if series else group

    expected, expected_warnings = _capture(lambda: grouped(pd).nth[key])
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual, actual_warnings = _capture(lambda: grouped(xpd).nth[key])
    assert actual_warnings == expected_warnings
    assert_eq(actual._fsproxy_slow, expected)
