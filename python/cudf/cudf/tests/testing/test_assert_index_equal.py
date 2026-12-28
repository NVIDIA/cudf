# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

import cudf
from cudf.testing import assert_index_equal
from cudf.testing._utils import assert_asserters_equal


@pytest.fixture(params=["equiv", True, False])
def exact(request):
    """Argument for assert_index_equal"""
    return request.param


def test_range_index_and_int_index_equality(
    signed_integer_types_as_str, exact
):
    pidx1 = pd.RangeIndex(0, stop=5, step=1)
    pidx2 = pd.Index([0, 1, 2, 3, 4])
    idx1 = cudf.from_pandas(pidx1)
    idx2 = cudf.Index([0, 1, 2, 3, 4], dtype=signed_integer_types_as_str)

    assert_asserters_equal(
        pd.testing.assert_index_equal,
        assert_index_equal,
        pidx1,
        pidx2,
        idx1,
        idx2,
        exact=exact,
    )


@pytest.mark.parametrize("check_order", [True, False])
def test_assert_equal_range_indexes_stay_lazy(check_order):
    left = cudf.RangeIndex(0, 3, 5)
    right = cudf.RangeIndex(0, 1)

    assert_index_equal(left, right, check_order=check_order)

    assert "_column" not in vars(left)
    assert "_column" not in vars(right)


def test_assert_equal_range_indexes_check_cached_dtype():
    with cudf.option_context("default_integer_bitwidth", 32):
        left = cudf.RangeIndex(3)
        _ = left._column

    with cudf.option_context("default_integer_bitwidth", 64):
        with pytest.raises(AssertionError, match="Dtypes are different"):
            assert_index_equal(left, cudf.RangeIndex(3), exact=True)


@pytest.mark.parametrize("rdata", [3, 4], ids=["same", "different"])
def test_multiindex_equal(rdata):
    pidx1 = pd.MultiIndex.from_arrays(
        [[0, 1, 2, 3], ["G", "O", "N", "E"]], names=("n", "id")
    )
    pidx2 = pd.MultiIndex.from_arrays(
        [[0, 1, 2, rdata], ["G", "O", "N", "E"]], names=("n", "id")
    )

    idx1 = cudf.from_pandas(pidx1)
    idx2 = cudf.from_pandas(pidx2)

    assert_asserters_equal(
        pd.testing.assert_index_equal,
        assert_index_equal,
        pidx1,
        pidx2,
        idx1,
        idx2,
    )


@pytest.mark.parametrize("rdata", [[1, 2, 5], [1, 2, 6], [1, 2, 5, 6]])
@pytest.mark.parametrize("rname", ["a", "b"])
@pytest.mark.parametrize("check_categorical", [True, False])
def test_basic_assert_index_equal(
    rdata,
    exact,
    check_names,
    rname,
    check_categorical,
    all_supported_types_as_str,
):
    p_left = pd.Index([1, 2, 3], name="a", dtype=all_supported_types_as_str)
    p_right = pd.Index(rdata, name=rname, dtype=all_supported_types_as_str)

    left = cudf.from_pandas(p_left)
    right = cudf.from_pandas(p_right)

    assert_asserters_equal(
        pd.testing.assert_index_equal,
        assert_index_equal,
        p_left,
        p_right,
        left,
        right,
        exact=exact,
        check_names=check_names,
        check_categorical=check_categorical,
    )
