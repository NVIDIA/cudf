# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def _join_with_warnings(module, kwargs):
    left = module.DataFrame({"key": [0, 1], "a": [1.0, 2.0]})
    right_name = "b" if kwargs.get("other_list") else "a"
    right = module.DataFrame({right_name: [3.0, 4.0]})
    if kwargs.get("other_list"):
        other = [right]
        kwargs = {
            key: value for key, value in kwargs.items() if key != "other_list"
        }
    else:
        other = right
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = left.join(other, **kwargs)
    return result, [
        (warning.category, str(warning.message)) for warning in caught
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lsuffix": "_left", "rsuffix": "_right"},
        {"lsuffix": "_left", "on": "key"},
        {"lsuffix": "_left", "validate": "one_to_one"},
        {"other_list": True, "lsuffix": ""},
    ],
)
def test_join_legacy_warning_count_including_cpu_fallback(kwargs):
    with disable_module_accelerator():
        expected, expected_warnings = _join_with_warnings(pd, kwargs)
    actual, actual_warnings = _join_with_warnings(xpd, kwargs)
    assert_eq(actual._fsproxy_slow, expected)
    assert actual_warnings == expected_warnings
    assert len(actual_warnings) == int(PANDAS_GE_31)


@pytest.mark.skipif(not PANDAS_GE_31, reason="legacy join suffix warnings")
def test_failing_join_warns_once_before_fallback():
    for module in (pd, xpd):
        frame = module.DataFrame({"x": [1]})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="columns overlap"):
                frame.join(frame, lsuffix="")
        assert len(seen) == 1
        assert seen[0].category is pd.errors.Pandas4Warning
