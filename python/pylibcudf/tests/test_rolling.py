# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import bisect
import itertools

import pyarrow as pa
import pytest
from utils import assert_column_eq

import pylibcudf as plc


@pytest.fixture(params=["ungrouped", "grouped"])
def with_groups(request):
    return request.param


@pytest.fixture
def groups(with_groups):
    if with_groups == "ungrouped":
        return []
    return [1, 1, 1, 2, 2, 2, 2, 3, 3, 5]


@pytest.fixture(
    params=[plc.types.Order.ASCENDING, plc.types.Order.DESCENDING],
    ids=["ascending", "descending"],
)
def sort_order(request):
    return request.param


@pytest.fixture
def orderby(with_groups, sort_order):
    if with_groups == "ungrouped":
        values = [-5, -2, 0, 10, 20, 20, 36, 42, 73, 102]
        if sort_order == plc.types.Order.DESCENDING:
            values = values[::-1]
    else:
        if sort_order == plc.types.Order.ASCENDING:
            values = [-5, -2, 0, -100, 2, 2, 4, 5, 7, 1]
        else:
            values = [0, -2, -5, 4, 3, 2, -100, 7, 5, 1]
    return values


@pytest.fixture
def values():
    return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


@pytest.fixture(
    params=[
        "bounded_closed_positive",
        "bounded_closed_negative",
        "bounded_open_positive",
        "bounded_open_negative",
        "current_row",
        "unbounded",
    ]
)
def preceding_endpoint(request):
    if request.param == "unbounded":
        return plc.rolling.Unbounded()
    elif request.param == "current_row":
        return plc.rolling.CurrentRow()
    elif request.param == "bounded_closed_positive":
        return plc.rolling.BoundedClosed(plc.Scalar.from_arrow(pa.scalar(10)))
    elif request.param == "bounded_closed_negative":
        return plc.rolling.BoundedClosed(plc.Scalar.from_arrow(pa.scalar(-10)))
    elif request.param == "bounded_open_positive":
        return plc.rolling.BoundedOpen(plc.Scalar.from_arrow(pa.scalar(10)))
    elif request.param == "bounded_open_negative":
        return plc.rolling.BoundedOpen(plc.Scalar.from_arrow(pa.scalar(-10)))


@pytest.fixture(
    params=[
        "bounded_closed_positive",
        "bounded_closed_negative",
        "bounded_open_positive",
        "bounded_open_negative",
        "current_row",
        "unbounded",
    ]
)
def following_endpoint(request):
    if request.param == "unbounded":
        return plc.rolling.Unbounded()
    elif request.param == "current_row":
        return plc.rolling.CurrentRow()
    elif request.param == "bounded_closed_positive":
        return plc.rolling.BoundedClosed(plc.Scalar.from_arrow(pa.scalar(2)))
    elif request.param == "bounded_closed_negative":
        return plc.rolling.BoundedClosed(plc.Scalar.from_arrow(pa.scalar(-2)))
    elif request.param == "bounded_open_positive":
        return plc.rolling.BoundedOpen(plc.Scalar.from_arrow(pa.scalar(2)))
    elif request.param == "bounded_open_negative":
        return plc.rolling.BoundedOpen(plc.Scalar.from_arrow(pa.scalar(-2)))


@pytest.fixture
def window_bounds(
    groups,
    orderby,
    values,
    sort_order,
    preceding_endpoint,
    following_endpoint,
):
    """Absolute ``[start, end)`` row indices of each row's window."""
    starts = []
    ends = []
    if len(groups) == 0:
        offsets = [0, len(values)]
        labels = [0] * len(values)
    else:
        offsets = [
            *filter(
                lambda i: i == 0 or groups[i] != groups[i - 1],
                range(len(groups)),
            ),
            len(groups),
        ]
        labels = list(
            itertools.chain(
                *(
                    itertools.repeat(i, offsets[i + 1] - offsets[i])
                    for i in range(len(offsets) - 1)
                )
            )
        )
    prec_bisect = (
        bisect.bisect_right
        if isinstance(preceding_endpoint, plc.rolling.BoundedOpen)
        else bisect.bisect_left
    )
    foll_bisect = (
        bisect.bisect_left
        if isinstance(following_endpoint, plc.rolling.BoundedOpen)
        else bisect.bisect_right
    )
    if isinstance(
        preceding_endpoint,
        (plc.rolling.BoundedClosed, plc.rolling.BoundedOpen),
    ):
        prec_delta = preceding_endpoint.delta.to_arrow().as_py()
    else:
        prec_delta = 0
    if isinstance(
        following_endpoint,
        (plc.rolling.BoundedClosed, plc.rolling.BoundedOpen),
    ):
        foll_delta = following_endpoint.delta.to_arrow().as_py()
    else:
        foll_delta = 0
    if sort_order == plc.types.Order.ASCENDING:

        def key(k):
            return k
    else:

        def key(k):
            return -k

        prec_delta *= -1
        foll_delta *= -1

    for i in range(len(values)):
        gbegin = offsets[labels[i]]
        gend = offsets[labels[i] + 1]

        start = (
            gbegin
            if isinstance(preceding_endpoint, plc.rolling.Unbounded)
            else prec_bisect(
                orderby, key(orderby[i] - prec_delta), gbegin, gend, key=key
            )
        )
        end = (
            gend
            if isinstance(following_endpoint, plc.rolling.Unbounded)
            else foll_bisect(
                orderby, key(orderby[i] + foll_delta), gbegin, gend, key=key
            )
        )
        starts.append(start)
        ends.append(end)
    return starts, ends


@pytest.fixture
def expect(values, window_bounds):
    # Reversed windows (start > end) are empty.
    result = [
        values[start:end] or None
        for start, end in zip(*window_bounds, strict=True)
    ]
    return pa.array(result, type=pa.list_(pa.int64()))


@pytest.fixture
def keys(groups):
    if len(groups) == 0:
        return plc.Table([])
    return plc.Table([plc.Column.from_arrow(pa.array(groups))])


def test_make_window_extents(
    keys,
    orderby,
    sort_order,
    preceding_endpoint,
    following_endpoint,
    window_bounds,
):
    window_starts, window_ends = plc.rolling.make_window_extents(
        keys,
        plc.Column.from_arrow(pa.array(orderby)),
        sort_order,
        plc.types.NullOrder.AFTER,
        preceding_endpoint,
        following_endpoint,
    )
    starts, ends = window_bounds
    assert_column_eq(pa.array(starts, type=pa.int32()), window_starts)
    assert_column_eq(pa.array(ends, type=pa.int32()), window_ends)


def test_aggregate_windows(
    keys,
    orderby,
    values,
    sort_order,
    preceding_endpoint,
    following_endpoint,
    expect,
):
    window_starts, window_ends = plc.rolling.make_window_extents(
        keys,
        plc.Column.from_arrow(pa.array(orderby)),
        sort_order,
        plc.types.NullOrder.AFTER,
        preceding_endpoint,
        following_endpoint,
    )
    got = plc.rolling.aggregate_windows(
        plc.Column.from_arrow(pa.array(values)),
        window_starts,
        window_ends,
        1,
        plc.aggregation.collect_list(),
    )
    assert_column_eq(expect, got)


def test_aggregate_windows_variable_count():
    values = plc.Column.from_arrow(pa.array([5, 4, 7, 6, 8], type=pa.int32()))
    starts = plc.Column.from_arrow(pa.array([0, 1, 4], type=pa.int32()))
    ends = plc.Column.from_arrow(pa.array([5, 3, 2], type=pa.int32()))
    got = plc.rolling.aggregate_windows(
        values, starts, ends, 1, plc.aggregation.sum()
    )
    assert_column_eq(pa.array([30, 11, None], type=pa.int64()), got)


def test_deprecated_make_range_windows_and_rolling_window():
    orderby = plc.Column.from_arrow(
        pa.array([10, 12, 15, 20, 21], type=pa.int32())
    )
    keys = plc.Table(
        [plc.Column.from_arrow(pa.array([0, 0, 0, 1, 1], type=pa.int32()))]
    )
    values = plc.Column.from_arrow(pa.array([1, 2, 3, 4, 5], type=pa.int32()))

    with pytest.warns(FutureWarning, match="make_range_windows is deprecated"):
        preceding, following = plc.rolling.make_range_windows(
            keys,
            orderby,
            plc.types.Order.ASCENDING,
            plc.types.NullOrder.BEFORE,
            plc.rolling.BoundedClosed(
                plc.Scalar.from_py(2, plc.types.SIZE_TYPE)
            ),
            plc.rolling.BoundedClosed(
                plc.Scalar.from_py(3, plc.types.SIZE_TYPE)
            ),
        )
    assert_column_eq(pa.array([1, 2, 1, 1, 2], type=pa.int32()), preceding)
    assert_column_eq(pa.array([1, 1, 0, 1, 0], type=pa.int32()), following)

    with pytest.warns(FutureWarning, match="rolling_window is deprecated"):
        got = plc.rolling.rolling_window(
            values, preceding, following, 1, plc.aggregation.sum()
        )
    assert_column_eq(pa.array([3, 6, 3, 9, 9], type=pa.int64()), got)


def test_rolling_windows(
    keys,
    orderby,
    values,
    sort_order,
    preceding_endpoint,
    following_endpoint,
    expect,
):
    orderby = plc.Column.from_arrow(pa.array(orderby))
    values = plc.Column.from_arrow(pa.array(values))

    request = plc.rolling.RollingRequest(
        values, 1, plc.aggregation.collect_list()
    )
    (got,) = plc.rolling.grouped_range_rolling_window(
        keys,
        orderby,
        sort_order,
        plc.types.NullOrder.AFTER,
        preceding_endpoint,
        following_endpoint,
        [request],
    ).columns()
    assert_column_eq(expect, got)
