# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import cudf


@pytest.mark.parametrize("index", [True, None, False])
def test_index_only_buffer_preserves_attrs(index):
    labels = cudf.Index([4, 5], name="row") if index else cudf.RangeIndex(0)
    frame = cudf.DataFrame(index=labels)
    frame.attrs = {"unit": "ms"}
    data = frame.to_parquet(None, engine="pyarrow", index=index)
    assert isinstance(data, bytes)
    result = pd.read_parquet(BytesIO(data), engine="pyarrow")
    assert result.attrs == frame.attrs
    assert result.index.tolist() == labels.to_arrow().to_pylist()


def test_index_only_empty_range_is_metadata_only():
    destination = BytesIO()
    frame = cudf.DataFrame(index=cudf.RangeIndex(0, name="row"))
    frame.to_parquet(destination, engine="pyarrow", index=None)
    schema = pq.read_schema(destination)
    assert not schema.names
    assert schema.pandas_metadata["index_columns"][0]["kind"] == "range"


@pytest.mark.parametrize("name", ["row", b"row", "café".encode(), 42])
def test_index_only_buffer_index_name(name):
    frame = cudf.DataFrame(index=cudf.Index([4, 5], name=name))
    sink = BytesIO()
    frame.to_parquet(sink, engine="pyarrow")
    expected = name.decode() if isinstance(name, bytes) else name
    assert pq.read_table(sink).to_pandas().index.name == expected


@pytest.mark.parametrize("use_range", [True, False])
@pytest.mark.parametrize("multi_columns", [False, True])
def test_index_only_generated_label(use_range, multi_columns):
    name = "__index_level_0__"
    index = (
        cudf.RangeIndex(2, name=name)
        if use_range
        else cudf.Index([4, 5], name=name)
    )
    frame = cudf.DataFrame(index=index)
    if multi_columns:
        frame.columns = pd.MultiIndex.from_tuples([], names=["a", "b"])
    buffer = BytesIO()
    assert frame.to_parquet(buffer, engine="pyarrow") is None
    result = pq.read_table(buffer).to_pandas().index
    assert result.name == name
    assert result.tolist() == index.to_pandas().tolist()


def test_index_only_storage_options_with_buffer():
    frame = cudf.DataFrame(index=cudf.RangeIndex(2))
    sink = pa.BufferOutputStream()
    with pytest.raises(ValueError, match="storage_options"):
        frame.to_parquet(
            sink, engine="pyarrow", storage_options={"auto_mkdir": True}
        )
    assert sink.tell() == 0
    frame.to_parquet(sink, engine="pyarrow", storage_options={})
    assert pq.read_table(sink.getvalue()).num_rows == 2
