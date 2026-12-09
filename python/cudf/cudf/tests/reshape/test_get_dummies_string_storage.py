# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf
from cudf.testing import assert_eq


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_get_dummies_all_string_storages(storage):
    dtype = pd.StringDtype(storage=storage, na_value=np.nan)
    pdf = pd.DataFrame(
        {"a": pd.array(["x", "y", "x"], dtype=dtype), "b": [1, 2, 3]}
    )
    assert_eq(pd.get_dummies(pdf), cudf.get_dummies(cudf.from_pandas(pdf)))
