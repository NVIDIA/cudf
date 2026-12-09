# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle

import pandas as xpd
import pytest

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("offset", ["Day", "BusinessDay", "MonthEnd"])
@pytest.mark.parametrize("protocol", [0, 2, pickle.HIGHEST_PROTOCOL])
def test_pickle_offset_restores_pandas_scalar(offset, protocol):
    original = getattr(xpd.offsets, offset)(2)
    result = pickle.loads(pickle.dumps(original, protocol=protocol))

    assert isinstance(result, pd.offsets.BaseOffset)
    assert type(result) is getattr(pd.offsets, offset)
    assert result == getattr(pd.offsets, offset)(2)
