# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
def test_native_non_native_byteorder_input_values(dtype):
    values = np.array([0, 256], dtype=dtype)
    with cudf.option_context("mode.pandas_compatible", False):
        actual = cudf.Series(values)
    assert_eq(actual, pd.Series(values.astype(values.dtype.newbyteorder("="))))
