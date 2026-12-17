# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import operator

import pandas as xpd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        ("boolean", "boolean"),
        ("Int64", "boolean"),
        ("int64", "boolean"),
        (pd.ArrowDtype(pa.bool_()), "Int64"),
        (pd.ArrowDtype(pa.int64()), "boolean"),
        ("Int64", pd.ArrowDtype(pa.bool_())),
    ],
)
@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.floordiv,
        operator.and_,
        operator.or_,
        operator.xor,
        operator.eq,
    ],
)
@pytest.mark.parametrize("labels", [["a", "b"], ["b", "c"]])
def test_nullable_boolean_dataframe_series_broadcast(
    left_dtype, right_dtype, op, labels
):
    left_bool = str(left_dtype) in {"boolean", "bool[pyarrow]"}
    right_bool = str(right_dtype) in {"boolean", "bool[pyarrow]"}
    values = [True, False, None] if left_bool else [1, 0, 2]
    pdf = pd.DataFrame(
        {name: pd.Series(values, dtype=left_dtype) for name in "ab"}
    )
    psr = pd.Series(
        [True if right_bool else 1, None], index=labels, dtype=right_dtype
    )
    actual_frame = xpd.DataFrame(pdf)
    actual_series = xpd.Series(psr)
    try:
        expected = op(pdf, psr)
    except (TypeError, ValueError, NotImplementedError) as error:
        with pytest.raises((TypeError, ValueError, NotImplementedError)):
            op(actual_frame._fsproxy_fast, actual_series._fsproxy_fast)
        with pytest.raises(type(error)):
            op(actual_frame, actual_series)
    else:
        actual = op(actual_frame, actual_series)
        supported = (
            PANDAS_GE_31
            and not isinstance(left_dtype, pd.ArrowDtype)
            and not isinstance(right_dtype, pd.ArrowDtype)
            and (
                op not in {operator.and_, operator.or_, operator.xor}
                or left_bool
                and right_bool
            )
        )
        assert actual._fsproxy_state is (
            _State.FAST if supported else _State.SLOW
        )
        assert_eq(expected, actual._fsproxy_slow)


def test_nonnullable_boolean_equality_broadcast_stays_on_gpu():
    frame = pd.DataFrame({"a": [True, False], "b": [False, True]})
    series = pd.Series([True, False], index=["a", "b"])
    actual = xpd.DataFrame(frame) == xpd.Series(series)
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, frame == series)


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="nullable boolean Series broadcast"
)
@pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
def test_aligned_null_free_boolean_bitwise_broadcast(op):
    frame = pd.DataFrame({"a": [True, False], "b": [False, True]})
    series = pd.Series([True, False], index=["a", "b"], dtype="boolean")
    actual = op(xpd.DataFrame(frame), xpd.Series(series))
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, op(frame, series))


@pytest.mark.skipif(not PANDAS_GE_31, reason="nullable Series broadcast")
@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt])
@pytest.mark.parametrize("value", [False, None])
def test_aligned_arrow_boolean_comparison(op, value):
    frame = pd.DataFrame({"a": [True, False], "b": [False, True]})
    series = pd.Series(
        [True, value], index=frame.columns, dtype="bool[pyarrow]"
    )
    actual = op(xpd.DataFrame(frame), xpd.Series(series))
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, op(frame, series))
