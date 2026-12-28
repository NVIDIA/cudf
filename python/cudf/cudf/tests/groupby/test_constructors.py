# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pandas as pd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.testing import assert_eq
from cudf.testing._utils import assert_exceptions_equal


@pytest.mark.parametrize("data", [{"a": [1, 2]}, {"a": [1, 2], "b": [2, 3]}])
def test_groupby_nonempty_no_keys(data):
    pdf = pd.DataFrame(data)
    gdf = cudf.from_pandas(pdf)
    assert_exceptions_equal(
        lambda: pdf.groupby([]),
        lambda: gdf.groupby([]),
    )


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 duplicate-level warning"
)
@pytest.mark.parametrize("by", ["f", ["f"], ["f", "f"]])
def test_groupby_duplicate_index_level_name_warning(by, call_with_warnings):
    def calculate(module):
        index = module.MultiIndex.from_tuples(
            [(1, 1), (1, 2), (1, 3)], names=["f", "f"]
        )
        return (
            module.DataFrame({"a": [1, 1, 2], "b": [3, 4, 5]}, index=index)
            .groupby(by)
            .sum()
        )

    expected, expected_warnings = call_with_warnings(lambda: calculate(pd))
    actual, actual_warnings = call_with_warnings(lambda: calculate(cudf))
    assert actual_warnings == expected_warnings
    assert_eq(actual, expected)
