# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

import cudf


@pytest.mark.parametrize(
    "value",
    [
        None,
        np.nan,
        cudf.NA,
        cudf.NaT,
        np.datetime64("NaT", "ns"),
        0,
        "",
        np.inf,
    ],
)
def test_isna_scalar(value):
    assert cudf.isna(value) == pd.isna(value)


def test_isna_missing_scalar_from_column():
    data = {"c0": [float("nan")]}
    value = cudf.DataFrame(data)["c0"].iloc[0]
    expected = pd.isna(pd.DataFrame(data)["c0"].iloc[0])
    assert cudf.isna(value) == expected


def test_isna_non_scalar():
    with pytest.raises(TypeError, match="scalar"):
        cudf.isna([None])
