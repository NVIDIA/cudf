# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import pandas as pd
import pytest

from cudf.pandas.fast_slow_proxy import _slow_arg
from cudf.pandas.module_accelerator import disable_module_accelerator


@pytest.mark.parametrize("operation", ["setitem", "insert", "assign"])
def test_multiindex_expansion_warns_once_before_fallback(operation):
    def expand():
        frame = pd.DataFrame(
            [[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])
        )
        if operation == "setitem":
            frame["new"] = [1 + 2j]
        elif operation == "insert":
            frame.insert(1, "new", [1 + 2j])
        else:
            frame = frame.assign(new=[1 + 2j])
        return frame

    with (
        disable_module_accelerator(),
        warnings.catch_warnings(record=True) as expected_warnings,
    ):
        warnings.simplefilter("always")
        expected = expand()
    with warnings.catch_warnings(record=True) as actual_warnings:
        warnings.simplefilter("always")
        actual = expand()
    assert [
        (warning.category, str(warning.message)) for warning in actual_warnings
    ] == [
        (warning.category, str(warning.message))
        for warning in expected_warnings
    ]
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(_slow_arg(actual), expected)
