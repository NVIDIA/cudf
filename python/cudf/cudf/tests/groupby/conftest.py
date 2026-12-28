# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import warnings

import pytest


@pytest.fixture(params=[True, False])
def as_index(request):
    return request.param


@pytest.fixture(
    params=["min", "max", "idxmin", "idxmax", "count", "sum", "prod", "mean"]
)
def groupby_reduction_methods(request):
    return request.param


@pytest.fixture
def call_with_warnings():
    def capture(call):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call()
        return result, [(type(w.message), str(w.message)) for w in caught]

    return capture
