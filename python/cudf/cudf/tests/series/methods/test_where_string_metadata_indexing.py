# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq


@pytest.mark.skipif(
    not PANDAS_GE_31,
    reason="pandas 3.1 retains string EA metadata on expansion",
)
@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("na_value", [pd.NA, np.nan])
def test_loc_expansion_preserves_string_dtype(storage, na_value):
    source = pd.Series(
        ["a", None, "b"],
        dtype=pd.StringDtype(storage=storage, na_value=na_value),
    )
    actual = cudf.from_pandas(source)
    source.loc[3] = "c"
    actual.loc[3] = "c"
    assert_eq(source, actual)
