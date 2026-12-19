# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pyarrow as pa
import pytest

import pylibcudf as plc


@pytest.mark.parametrize(
    "agg",
    [plc.aggregation.any, plc.aggregation.all],
)
def test_groupby_unsupported_bool_aggs_raise(agg):
    pa_table = pa.table(
        {
            "foo": pa.array(["a", "a", "b", "b", "c"]),
            "bar": pa.array([True, False, True, True, False]),
        }
    )
    plc_tbl = plc.Table.from_arrow(pa_table)

    groupby = plc.groupby.GroupBy(plc_tbl)
    request = plc.groupby.GroupByRequest(plc_tbl.columns()[0], [agg()])

    with pytest.raises(
        NotImplementedError,
        match=r"Aggregation(.*) aggregations are not supported by groupby",
    ):
        groupby.aggregate([request])


def test_comoment_round_trip():
    def aggregate(keys, values, agg):
        keys = plc.Table.from_arrow(pa.table({"k": keys}))
        request = plc.groupby.GroupByRequest(values, [agg])
        _, (result,) = plc.groupby.GroupBy(keys).aggregate([request])
        return result.columns()[0]

    pairs = pa.StructArray.from_arrays(
        [pa.array([1, None, 3, 5]), pa.array([6.0, 8.0, 4.0, 2.0])],
        names=["x", "y"],
    )
    partials = aggregate(
        [0, 0, 1, 1], plc.Column.from_arrow(pairs), plc.aggregation.comoment()
    )
    merged = aggregate([0, 0], partials, plc.aggregation.merge_comoment())
    state = [c.to_arrow()[0].as_py() for c in merged.children()]
    assert state == pytest.approx([3, 3, 4, 8, 8, -8])
