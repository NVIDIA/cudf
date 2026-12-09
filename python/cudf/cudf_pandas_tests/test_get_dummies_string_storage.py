# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_get_dummies_string_storage(storage):
    dtype = pd.StringDtype(storage=storage, na_value=np.nan)
    expected = pd.DataFrame({"a": pd.array(["x", "y", "x"], dtype=dtype)})
    actual = xpd.DataFrame({"a": xpd.array(["x", "y", "x"], dtype=dtype)})
    result = xpd.get_dummies(actual)
    assert isinstance(result._fsproxy_wrapped, cudf.DataFrame)
    assert_eq(pd.get_dummies(expected), result._fsproxy_slow)
