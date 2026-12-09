# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 rejects zero-dimensional timedelta input",
)
def test_timedeltaindex_rejects_zero_dimensional_input():
    with pytest.raises(
        ValueError, match="Cannot construct TimedeltaArray from 0-dim input"
    ):
        xpd.TimedeltaIndex(np.array(1))
