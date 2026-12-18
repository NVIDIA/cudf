# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import FallbackError

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 rejects zero-dimensional timedelta input",
)
def test_timedeltaindex_rejects_zero_dimensional_input(monkeypatch):
    with pytest.raises(
        ValueError, match="Cannot construct TimedeltaArray from 0-dim input"
    ):
        xpd.TimedeltaIndex(np.array(1))
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(FallbackError) as error:
        xpd.TimedeltaIndex(np.array(1))
    assert isinstance(error.value.__cause__, ValueError)
    assert "Cannot construct TimedeltaArray from 0-dim input" in str(
        error.value.__cause__
    )
