# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections import UserDict

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="New pandas 3.1 empty aggregation"
)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "aggs",
    [
        [],
        {},
        UserDict(),
        pd.Index([], dtype=object),
        np.array([], dtype=object),
    ],
)
def test_empty_frame_aggregation(aggs, axis):
    source = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    expected = source.agg(aggs, axis=axis)
    result = cudf.from_pandas(source).agg(aggs, axis=axis)
    assert_eq(expected, result)
