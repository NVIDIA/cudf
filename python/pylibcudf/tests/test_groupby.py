# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref

import pyarrow as pa
import pytest

import rmm

import pylibcudf as plc


# A Python subclass supports weak references; rmm's resource types do not.
class _WeakReferenceableResource(rmm.mr.CudaMemoryResource):
    pass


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
    assert groupby.get_groups()[0] == offsets
    del groupby
    assert temporary_ref() is None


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
