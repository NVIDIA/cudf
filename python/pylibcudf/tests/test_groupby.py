# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref

import pyarrow as pa
import pytest
from utils import _WeakReferenceableResource

import pylibcudf as plc


def test_groupby_keeps_temporary_resource_alive():
    keys = plc.Table([plc.Column.from_arrow(pa.array([1, 0, 1], pa.int32()))])
    groupby = plc.groupby.GroupBy(keys)
    temporary = _WeakReferenceableResource()
    temporary_ref = weakref.ref(temporary)
    offsets, _, _ = groupby.get_groups(
        mr=plc.MemoryResources(temporary=temporary)
    )
    del temporary
    assert temporary_ref() is not None
    assert len(offsets) == 3
    assert offsets[0] == 0
    assert offsets[-1] == 3
    repeated_offsets, _, _ = groupby.get_groups(
        mr=plc.MemoryResources(temporary=temporary_ref())
    )
    assert repeated_offsets == offsets
    del groupby
    assert temporary_ref() is None


def test_groupby_releases_previous_temporary_resource():
    keys = plc.Table(
        [plc.Column.from_arrow(pa.array([1, 1, 2, None, None], pa.int32()))]
    )
    groupby = plc.groupby.GroupBy(
        keys, plc.types.NullPolicy.INCLUDE, plc.types.Sorted.YES
    )
    previous = None
    for _ in range(3):
        temporary = _WeakReferenceableResource()
        offsets = groupby.get_groups(
            mr=plc.MemoryResources(temporary=temporary)
        )[0]
        assert offsets == [0, 2, 3, 5]
        if previous is not None:
            assert previous() is None
        previous = weakref.ref(temporary)
        del temporary
        assert previous() is not None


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
