# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas.fast_slow_proxy import NotImplementedFallbackError, _slow_arg
from cudf.pandas.module_accelerator import disable_module_accelerator


def test_negative_local_year_strftime_matches_pandas(monkeypatch):
    values = np.array(["0000-01-01T00:30:00"], dtype="M8[s]")

    def format_values():
        return (
            pd.Series(values)
            .dt.tz_localize("UTC")
            .dt.tz_convert("Etc/GMT+1")
            .dt.strftime("%Y-%m-%d")
        )

    if not PANDAS_GE_31:
        with pytest.raises(
            NotImplementedError, match="strftime not yet supported"
        ):
            format_values()
        return

    with disable_module_accelerator():
        expected = format_values()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = format_values()
    with disable_module_accelerator():
        pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("fmt", ["%z", "%Z", "%j"])
def test_unsupported_historical_timezone_format_stops_before_host(
    fmt, monkeypatch
):
    values = np.array(["-0020-01-01", "2024-01-01", "NaT"], dtype="M8[s]")
    source = pd.Series(values).dt.tz_localize("UTC")
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(
            NotImplementedFallbackError, match="strftime not yet supported"
        ):
            source.dt.strftime(fmt)
    with pytest.raises(
        NotImplementedError, match="strftime not yet supported"
    ):
        source.dt.strftime(fmt)
