# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31


@pytest.mark.skipif(not PANDAS_GE_31, reason="New pandas 3.1 scalar option")
@pytest.mark.parametrize("python_scalars", [False, True])
@pytest.mark.parametrize("klass", [cudf.Series, cudf.Index, cudf.RangeIndex])
def test_searchsorted_python_scalar_option(klass, python_scalars):
    obj = klass(1, 4) if klass is cudf.RangeIndex else klass([1, 2, 3])
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pd.option_context("future.python_scalars", python_scalars),
    ):
        result = obj.searchsorted(2)
    assert result == 1
    assert type(result) is (int if python_scalars else np.intp)
