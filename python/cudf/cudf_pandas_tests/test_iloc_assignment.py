# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def test_iloc_cannot_write_datetime_into_string_column():
    for module in (pd, xpd):
        frame = module.DataFrame({"a": ["before", "after"]})
        with pytest.raises(TypeError, match="Invalid value"):
            frame.iloc[:, [0]] = module.DataFrame(
                {"a": module.to_datetime(["2024", "2025"])}
            )
        assert_eq(frame, pd.DataFrame({"a": ["before", "after"]}))


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_iloc_all_nat_in_arrow_string(monkeypatch, kind):
    dtype = pd.ArrowDtype(pa.string())
    expected = pd.Series(["a", "b"], dtype=dtype)
    actual = xpd.Series(["a", "b"], dtype=dtype)
    value = np.array(["NaT"], dtype=f"{kind}[ns]")
    expected.iloc[[0]] = value
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual.iloc[[0]] = value
    assert_eq(actual._fsproxy_slow, expected)

    # pandas StringDtype rejects temporal arrays even when all entries are NaT.
    for module in (pd, xpd):
        strings = module.Series(["a", "b"], dtype="string[pyarrow]")
        with pytest.raises(TypeError, match="Invalid value"):
            strings.iloc[[0]] = value
