# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from io import BytesIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import cudf


@pytest.mark.parametrize("use_buffer", [False, True])
@pytest.mark.parametrize("row_count", [0, 2])
def test_pyarrow_empty_column_multiindex_writes_parquet(
    tmp_path, use_buffer, row_count
):
    expected = pd.DataFrame(
        index=pd.RangeIndex(row_count, name="row"),
        columns=pd.MultiIndex(levels=[["unused"], []], codes=[[], []]),
    )
    destination = BytesIO() if use_buffer else tmp_path / "empty.parquet"
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(expected).to_parquet(destination, engine="pyarrow")
    reference = BytesIO()
    expected.to_parquet(
        reference, engine="pyarrow", index=True if row_count else None
    )
    pd.testing.assert_frame_equal(
        pq.read_table(destination).to_pandas(),
        pq.read_table(reference).to_pandas(),
    )


@pytest.mark.parametrize("dataset", [False, True])
@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize(
    "dtype, label",
    [("int64", 2**53 + 1), ("uint64", 2**64 - 1), ("bool", None)],
)
def test_pyarrow_empty_columns_preserve_nullable_index(
    tmp_path, dataset, multi, dtype, label
):
    index = cudf.Index([label, None], dtype=dtype, name="row")
    rows = (
        cudf.MultiIndex.from_arrays([index, ["a", "b"]], names=["row", "key"])
        if multi
        else index
    )
    frame = cudf.DataFrame(index=rows)
    path = tmp_path / "output"
    options = {"basename_template": "part-{i}.parquet"} if dataset else {}
    with cudf.option_context("mode.pandas_compatible", True):
        frame.to_parquet(path, engine="pyarrow", **options)
    stored = pq.read_table(path).column("row")
    assert stored.type == pa.from_numpy_dtype(dtype)
    assert stored.to_pylist() == [label, None]


def test_pyarrow_empty_columns_shared_schema_writes_file(tmp_path):
    path = tmp_path / "empty.parquet"
    frame = pd.DataFrame(index=pd.RangeIndex(3, name="row"))
    metadata = []
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(frame).to_parquet(
            path,
            engine="pyarrow",
            index=True,
            metadata_collector=metadata,
            schema=pa.schema([("row", pa.int64())]),
        )
    assert len(metadata) == 1
    assert path.is_file()
    pd.testing.assert_frame_equal(pq.read_table(path).to_pandas(), frame)


@pytest.mark.parametrize(
    "options,exception",
    [
        ({"root_path": "unused"}, ValueError),
        ({"invalid_writer_option": 7}, TypeError),
        ({"compression": "not_a_codec"}, pa.ArrowException),
    ],
)
def test_pyarrow_index_only_preserves_file_on_invalid_setup(
    tmp_path, options, exception
):
    destination = tmp_path / "data.parquet"
    destination.write_bytes(b"existing file")
    frame = cudf.DataFrame(index=cudf.Index([10, 20], name="row"))
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(exception),
    ):
        frame.to_parquet(destination, engine="pyarrow", **options)
    assert destination.read_bytes() == b"existing file"


@pytest.mark.parametrize("existing_directory", [True, False])
def test_pyarrow_index_only_subtree_filesystem_uri(
    tmp_path, existing_directory
):
    child = tmp_path / "output"
    if existing_directory:
        child.mkdir()
    expected = pd.DataFrame(index=pd.Index([3, 8], name="label"))
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(expected).to_parquet(
            "output", filesystem=tmp_path.as_uri(), engine="pyarrow"
        )
    assert child.is_dir() == existing_directory
    pd.testing.assert_frame_equal(pq.read_table(child).to_pandas(), expected)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("backend", ["file", "memory"])
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(4, name="rows"),
        pd.Index([1, None, 3, 4], dtype="Int8"),
    ],
)
def test_index_only_append_preserves_physical_name(
    tmp_path, legacy, backend, index
):
    import fsspec

    fs = fsspec.filesystem(backend)
    path = str(tmp_path / "data")
    data = pd.DataFrame(index=index)
    first = data.iloc[:2]
    table = (
        cudf.from_pandas(first).to_arrow(preserve_index=True)
        if legacy
        else pa.Table.from_pandas(first, preserve_index=True)
    )
    pq.write_to_dataset(
        table, path, filesystem=fs, basename_template="a-{i}.parquet"
    )
    destination = f"memory://{path}" if backend == "memory" else path
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(data.iloc[2:]).to_parquet(
            destination,
            engine="pyarrow",
            filesystem=fs,
            basename_template="b-{i}.parquet",
        )
    result = pq.read_table(path, filesystem=fs)
    assert result.column_names == table.column_names
    assert result.column(0).combine_chunks().equals(pa.array(index))
    assert result.to_pandas().index.name == index.name


@pytest.mark.parametrize("field", ["row", "__index_level_0__"])
@pytest.mark.parametrize("explicit", [False, True])
def test_index_only_partition_needs_non_partition_column(
    tmp_path, field, explicit
):
    import pyarrow.dataset as ds

    row = cudf.RangeIndex(10, 12, name="row")
    options = {"partition_cols": [field]}
    if explicit:
        options = {
            "partitioning": ds.partitioning(
                pa.schema([(field, pa.int64()), ("absent", pa.int64())]),
                flavor="hive",
            )
        }
    old = tmp_path / f"{field}=10" / "previous.parquet"
    old.parent.mkdir(parents=True)
    pq.write_table(pa.table({"v": [8]}), old)
    original = old.read_bytes()
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="at least one non-partition field"),
    ):
        cudf.DataFrame(index=row).to_parquet(
            tmp_path,
            engine="pyarrow",
            existing_data_behavior="delete_matching",
            **options,
        )
    assert old.read_bytes() == original


def test_dataset_options_preserve_rows_and_callbacks(tmp_path):
    frame = pd.DataFrame(index=pd.RangeIndex(10, 25, 5, name="rows"))
    path = tmp_path / "dataset"
    visited = []
    with cudf.option_context("mode.pandas_compatible", True):
        cudf.from_pandas(frame).to_parquet(
            path,
            engine="pyarrow",
            max_rows_per_file=1,
            row_group_size=1,
            basename_template="part-{i}.parquet",
            file_visitor=lambda f: visited.append(f.path),
        )
    assert sorted(visited) == [
        str(path / f"part-{i}.parquet") for i in range(3)
    ]
    pd.testing.assert_frame_equal(
        pq.read_table(path).to_pandas().sort_index(), frame
    )


def test_literal_dataset_root_and_transaction(tmp_path):
    import fsspec

    path = f"/{tmp_path.name}/batch-*"
    fs = fsspec.filesystem("memory")
    with fs.transaction:
        for i, index in enumerate((None, True)):
            cudf.DataFrame(
                {"a": [i]}, index=cudf.RangeIndex(i, i + 1)
            ).to_parquet(
                "memory://" + path,
                engine="pyarrow",
                filesystem=fs,
                index=index,
                basename_template=f"{i}-{{i}}.parquet",
            )
    assert not fs.exists(path.replace("*", "0"))
    assert pq.read_table(path, filesystem=fs).column(
        "__index_level_0__"
    ).to_pylist() == [0, 1]


def test_index_only_existing_schema_mismatch(tmp_path):
    frame = cudf.DataFrame(index=cudf.RangeIndex(3, name="rows"))
    pq.write_to_dataset(frame.to_arrow(preserve_index=True), tmp_path)
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="existing RangeIndex field"),
    ):
        frame.to_parquet(
            tmp_path,
            engine="pyarrow",
            schema=pa.schema([("rows", pa.int64())]),
        )
    assert len(list(tmp_path.glob("*.parquet"))) == 1


def test_index_only_field_on_subtree_root(tmp_path):
    import pyarrow.fs as fs

    table = pa.Table.from_pandas(pd.DataFrame({"v": [1]}))
    pq.write_table(table, tmp_path / "old.parquet")
    subtree = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="metadata-only RangeIndex"),
    ):
        cudf.DataFrame(index=cudf.RangeIndex(2)).to_parquet(
            "",
            engine="pyarrow",
            filesystem=subtree,
            existing_data_behavior="delete_matching",
        )
    assert pq.read_table(tmp_path).equals(table)


@pytest.mark.parametrize(
    "rows,schema",
    [
        (pd.RangeIndex(3, name="row"), pa.schema([])),
        (
            pd.MultiIndex.from_tuples([(1, 2)], names=["a", "b"]),
            pa.schema([("a", pa.int64())]),
        ),
    ],
)
def test_incomplete_schema_preserves_existing_file(tmp_path, rows, schema):
    path = tmp_path / "existing.parquet"
    path.write_bytes(b"original")
    with (
        cudf.option_context("mode.pandas_compatible", True),
        pytest.raises(ValueError, match="index levels"),
    ):
        cudf.from_pandas(pd.DataFrame(index=rows)).to_parquet(
            path, engine="pyarrow", schema=schema
        )
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("compatible", [False, True])
@pytest.mark.parametrize("backend", ["file", "memory"])
def test_append_named_physical_range(tmp_path, compatible, backend):
    import fsspec

    path = str(tmp_path / "append")
    fs = fsspec.filesystem(backend)
    data = pd.DataFrame(
        {"value": [10, 20, 30, 40]}, index=pd.RangeIndex(1, 5, name="rows")
    )
    pq.write_to_dataset(
        pa.Table.from_pandas(data.iloc[:2], preserve_index=True),
        path,
        filesystem=fs,
    )
    with cudf.option_context("mode.pandas_compatible", compatible):
        cudf.from_pandas(data.iloc[2:]).to_parquet(
            path, engine="pyarrow", filesystem=fs
        )
    result = pq.read_table(path, filesystem=fs).to_pandas()
    pd.testing.assert_frame_equal(result.sort_index(), data)


@pytest.mark.parametrize("conflict", [False, True])
def test_append_preserves_incompatible_physical_index(tmp_path, conflict):
    original = pd.DataFrame({"v": [1]}, index=pd.Index([2], name="row"))
    path = tmp_path / "old.parquet"
    original.to_parquet(path)
    before = path.read_bytes()
    data = {"v": [3]}
    if conflict:
        data["row"] = [4]
    incoming = cudf.DataFrame(data, index=cudf.RangeIndex(1, name="other"))
    with pytest.raises(ValueError, match="Parquet index"):
        incoming.to_parquet(tmp_path, engine="pyarrow")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == before


def test_full_directory_replacement_ignores_old_schema(tmp_path):
    old = tmp_path / "old.parquet"
    old.write_bytes(b"invalid footer")
    frame = cudf.DataFrame({"v": [1]}, index=cudf.RangeIndex(1, name="row"))
    frame.to_parquet(
        tmp_path, engine="pyarrow", existing_data_behavior="delete_matching"
    )
    assert not old.exists()
    pd.testing.assert_frame_equal(
        pq.read_table(tmp_path).to_pandas(), frame.to_pandas()
    )


@pytest.mark.parametrize("field", ["part", "__index_level_0__"])
def test_partition_replacement_uses_target_schema(tmp_path, field):
    old = tmp_path / f"{field}=7" / "part-0.parquet"
    old.parent.mkdir()
    frame = cudf.DataFrame({"v": [2]}, index=cudf.RangeIndex(7, 8, name="row"))
    if field == "part":
        old.write_bytes(b"unreadable footer")
        frame["part"] = 7
    else:
        pd.DataFrame({"v": [1]}).to_parquet(old)
    frame.to_parquet(
        tmp_path,
        engine="pyarrow",
        partition_cols=[field],
        basename_template="part-{i}.parquet",
        existing_data_behavior="delete_matching"
        if field == "part"
        else "overwrite_or_ignore",
    )
    assert pq.ParquetFile(old).read()["v"].to_pylist() == [2]
