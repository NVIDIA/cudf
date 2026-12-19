# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import decimal
import io
import struct
import weakref

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from utils import (
    BLOOM_FILTER_OPTIONS,
    _WeakReferenceableResource,
    assert_table_and_meta_eq,
    extract_parquet_footer,
    requires_pyarrow_bloom_filters,
    synchronize_stream,
    write_hybrid_scan_parquet_bytes,
)

import rmm
from rmm.pylibrmm.stream import Stream

import pylibcudf as plc
from pylibcudf.expressions import (
    ASTOperator,
    ColumnNameReference,
    Literal,
    Operation,
)
from pylibcudf.io.experimental import (
    HybridScanMultiFile,
    HybridScanReader,
    ReadColumnsMode,
    UseDataPageMask,
)


def _filter_row_groups_with_dictionary_pages(
    reader: HybridScanReader,
    options: plc.io.parquet.ParquetReaderOptions,
    parquet_bytes: bytes,
    filter_expression: Operation,
) -> list[int]:
    """Row groups that survive dictionary page filtering with `filter_expression`."""
    reader.reset_column_selection()
    options.set_filter(filter_expression)
    all_row_groups = reader.all_row_groups(options)
    dictionary_ranges = reader.dictionary_pages_byte_ranges(
        all_row_groups, options
    )
    # Keep the host slices alive until synchronize_stream() runs
    dictionary_bytes = [
        parquet_bytes[r.offset : r.offset + r.size] for r in dictionary_ranges
    ]
    dictionary_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in dictionary_bytes
    ]
    synchronize_stream()
    return reader.filter_row_groups_with_dictionary_pages(
        dictionary_data, all_row_groups, options
    )


@pytest.fixture(scope="module")
def num_rows() -> int:
    """Number of rows in the test table."""
    return 1000


@pytest.fixture(scope="module")
def row_group_size() -> int:
    """Row group size for parquet files."""
    return 250


@pytest.fixture(scope="module")
def num_row_groups(num_rows: int, row_group_size: int) -> int:
    """Number of row groups in the test parquet file."""
    return num_rows // row_group_size


@pytest.fixture(scope="module")
def simple_parquet_table(num_rows: int) -> pa.Table:
    """Create a simple PyArrow table for testing."""
    data = {
        "col0": pa.array(list(range(num_rows)), type=pa.uint32()),
        "col1": [f"str_{i}" for i in range(num_rows)],
        "col2": [float(i) * 1.5 for i in range(num_rows)],
    }
    return pa.table(data)


@pytest.fixture(scope="module")
def simple_parquet_bytes(
    simple_parquet_table: pa.Table, row_group_size: int
) -> bytes:
    """Create parquet bytes from the simple table."""
    return write_hybrid_scan_parquet_bytes(
        simple_parquet_table, row_group_size
    )


@pytest.fixture
def simple_parquet_options() -> plc.io.parquet.ParquetReaderOptions:
    """Create basic ParquetReaderOptions for the hybrid scan reader.

    Note: This is function-scoped (not module-scoped) because tests may
    modify the options (e.g., by setting filters), so each test needs
    its own independent copy.
    """
    # Hybrid scan reader options do not need a source
    return plc.io.parquet.ParquetReaderOptions()


@pytest.fixture
def simple_hybrid_scan_reader(
    simple_parquet_bytes: bytes,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
) -> HybridScanReader:
    """Create a HybridScanReader for the simple parquet file.

    Note: This is function-scoped (not module-scoped) because it depends on
    the function-scoped simple_parquet_options fixture.
    """
    footer_mv = extract_parquet_footer(simple_parquet_bytes)
    return HybridScanReader(footer_mv, simple_parquet_options)


def _row_mask_with_exclusions(
    col0: pa.Array, filter_threshold: int
) -> tuple[pa.Array, pa.Array]:
    """Row mask excluding every third (false) and fifth (null) row, and the
    expected surviving rows for `col0 >= filter_threshold`.
    """
    row_mask = pa.array(
        [None if i % 5 == 0 else i % 3 != 0 for i in range(len(col0))],
        type=pa.bool_(),
    )
    keep = pc.and_(
        pc.greater_equal(col0, filter_threshold), pc.fill_null(row_mask, False)
    )
    return row_mask, keep


def test_hybrid_scan_reader_basic(
    simple_hybrid_scan_reader: HybridScanReader, num_rows: int
) -> None:
    """Test basic HybridScanReader construction and metadata access."""
    metadata = simple_hybrid_scan_reader.parquet_metadata()
    assert metadata.version == 2
    assert metadata.num_rows == num_rows
    assert "parquet-cpp-arrow" in metadata.created_by


def test_hybrid_scan_reader_from_metadata(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
) -> None:
    """Test creating HybridScanReader from pre-populated metadata."""
    # Get metadata from the fixture reader
    metadata = simple_hybrid_scan_reader.parquet_metadata()
    assert isinstance(metadata, plc.io.parquet_metadata.FileMetaData)

    # Create a second reader from the metadata
    reader2 = HybridScanReader.from_parquet_metadata(
        metadata, simple_parquet_options
    )

    # Readers sharing the same metadata can use different options
    shared = plc.io.experimental.HybridScanMetadata.from_parquet_metadata(
        metadata
    )
    reader3 = HybridScanReader.from_metadata(shared, simple_parquet_options)

    # Verify all readers work the same
    assert (
        simple_hybrid_scan_reader.parquet_metadata().num_rows
        == reader2.parquet_metadata().num_rows
        == reader3.parquet_metadata().num_rows
    )


def test_hybrid_scan_all_row_groups(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_row_groups: int,
) -> None:
    """Test getting all row groups."""
    row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    assert len(row_groups) == num_row_groups
    assert row_groups == list(range(num_row_groups))


def test_hybrid_scan_total_rows_in_row_groups(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
    row_group_size: int,
) -> None:
    """Test getting total rows in specific row groups."""
    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    # Test all row groups
    total_rows = simple_hybrid_scan_reader.total_rows_in_row_groups(
        all_row_groups
    )
    assert total_rows == num_rows

    # Test subset of row groups
    subset_rows = simple_hybrid_scan_reader.total_rows_in_row_groups([0, 1])
    assert subset_rows == row_group_size * 2


@pytest.mark.parametrize("stream", [None, Stream()])
def test_hybrid_scan_filter_row_groups_with_stats(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_row_groups: int,
    row_group_size: int,
    stream: Stream | None,
) -> None:
    """Test filtering row groups using statistics."""
    # Filter: col0 >= (num_row_groups // 2) * row_group_size
    # This should filter out the first half of row groups
    filter_threshold = (num_row_groups // 2) * row_group_size
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32()), stream=stream
            )
        ),
    )
    simple_parquet_options.set_filter(filter_expression)

    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )
    filtered = simple_hybrid_scan_reader.filter_row_groups_with_stats(
        all_row_groups, simple_parquet_options, stream
    )

    # First half of row groups should be filtered out, second half should remain
    expected_row_groups = list(range(num_row_groups // 2, num_row_groups))
    assert filtered == expected_row_groups


def test_hybrid_scan_bloom_filter_and_dictionary_page_byte_ranges(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
) -> None:
    """Test getting bloom filter and dictionary page byte ranges."""
    # Need to set a filter for either kind of byte range to be reported
    # Filter: col0 >= num_rows // 10
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32())
            )
        ),
    )
    simple_parquet_options.set_filter(filter_expression)

    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    bloom_ranges = simple_hybrid_scan_reader.bloom_filters_byte_ranges(
        all_row_groups, simple_parquet_options
    )
    dict_ranges = simple_hybrid_scan_reader.dictionary_pages_byte_ranges(
        all_row_groups, simple_parquet_options
    )

    # These should be lists of ByteRangeInfo
    assert isinstance(bloom_ranges, list)
    assert isinstance(dict_ranges, list)


@requires_pyarrow_bloom_filters
def test_hybrid_scan_bloom_filter_byte_ranges_discarded_or(
    simple_parquet_table: pa.Table,
) -> None:
    """Equalities in a discarded OR branch add no bloom filter byte ranges."""
    buf = io.BytesIO()
    bloom_options = dict.fromkeys(["col0", "col1"], BLOOM_FILTER_OPTIONS)
    pq.write_table(
        simple_parquet_table, buf, bloom_filter_options=bloom_options
    )

    def bloom_ranges(expression):
        options = plc.io.parquet.ParquetReaderOptions()
        options.set_filter(expression)
        reader = HybridScanReader(
            extract_parquet_footer(buf.getvalue()), options
        )
        row_groups = reader.all_row_groups(options)
        ranges = reader.bloom_filters_byte_ranges(row_groups, options)
        return [(r.offset, r.size) for r in ranges]

    col0 = ColumnNameReference("col0")
    five = Literal(plc.Scalar.from_arrow(pa.scalar(5, pa.uint32())))
    survivor = Operation(
        ASTOperator.EQUAL,
        ColumnNameReference("col1"),
        Literal(plc.Scalar.from_arrow(pa.scalar("str_7"))),
    )
    # Bloom filters cannot evaluate `<`, so the OR and `col0 == 5` are dropped
    dropped = Operation(
        ASTOperator.LOGICAL_OR,
        Operation(ASTOperator.EQUAL, col0, five),
        Operation(ASTOperator.LESS, col0, five),
    )
    filter_expression = Operation(ASTOperator.LOGICAL_AND, dropped, survivor)
    assert bloom_ranges(survivor)
    assert bloom_ranges(filter_expression) == bloom_ranges(survivor)


@requires_pyarrow_bloom_filters
@pytest.mark.parametrize("stream", [None, Stream()])
def test_hybrid_scan_filter_row_groups_with_bloom_filters(
    simple_parquet_table: pa.Table,
    row_group_size: int,
    stream: Stream | None,
) -> None:
    """Bitsets fetched with `fetch_bloom_filters_to_device` prune row groups."""
    buf = io.BytesIO()
    pq.write_table(
        simple_parquet_table,
        buf,
        row_group_size=row_group_size,
        bloom_filter_options={"col1": BLOOM_FILTER_OPTIONS},
    )
    options = plc.io.parquet.ParquetReaderOptions()
    reader = HybridScanReader(extract_parquet_footer(buf.getvalue()), options)
    row_groups = reader.all_row_groups(options)

    for value, expected in [("str_7", [0]), ("str_990", [3]), ("absent", [])]:
        options.set_filter(
            Operation(
                ASTOperator.EQUAL,
                ColumnNameReference("col1"),
                Literal(plc.Scalar.from_arrow(pa.scalar(value))),
            )
        )
        bitsets = plc.io.parquet_io_utils.fetch_bloom_filters_to_device(
            plc.io.SourceInfo([buf]),
            reader.bloom_filters_byte_ranges(row_groups, options),
            plc.io.parquet_io_utils.IOSubmissionPolicy.SERIALIZE,
            stream,
        )
        assert len(bitsets) == len(row_groups)
        assert (
            reader.filter_row_groups_with_bloom_filters(
                bitsets, row_groups, options, stream
            )
            == expected
        )


@requires_pyarrow_bloom_filters
def test_fetch_bloom_filters_to_device_all_empty(
    simple_parquet_table: pa.Table,
    row_group_size: int,
) -> None:
    """Empty bloom filter ranges give empty views and prune no row groups."""
    buf = io.BytesIO()
    pq.write_table(
        simple_parquet_table,
        buf,
        row_group_size=row_group_size,
        bloom_filter_options={"col1": BLOOM_FILTER_OPTIONS},
    )
    options = plc.io.parquet.ParquetReaderOptions()
    reader = HybridScanReader(extract_parquet_footer(buf.getvalue()), options)
    row_groups = reader.all_row_groups(options)
    options.set_filter(
        Operation(
            ASTOperator.EQUAL,
            ColumnNameReference("col1"),
            Literal(plc.Scalar.from_arrow(pa.scalar("absent"))),
        )
    )
    byte_ranges = [
        plc.io.text.ByteRangeInfo(r.offset, 0)
        for r in reader.bloom_filters_byte_ranges(row_groups, options)
    ]
    bitsets = plc.io.parquet_io_utils.fetch_bloom_filters_to_device(
        plc.io.SourceInfo([buf]),
        byte_ranges,
        plc.io.parquet_io_utils.IOSubmissionPolicy.SERIALIZE,
    )
    assert [b.nbytes for b in bitsets] == [0] * len(row_groups)
    assert (
        reader.filter_row_groups_with_bloom_filters(
            bitsets, row_groups, options
        )
        == row_groups
    )


def test_fetch_bloom_filters_to_device_rejects_none() -> None:
    policy = plc.io.parquet_io_utils.IOSubmissionPolicy.SERIALIZE
    with pytest.raises(TypeError, match="source_info"):
        plc.io.parquet_io_utils.fetch_bloom_filters_to_device(None, [], policy)
    with pytest.raises(TypeError, match="byte_ranges"):
        plc.io.parquet_io_utils.fetch_bloom_filters_to_device(
            plc.io.SourceInfo([io.BytesIO(b"")]), [None], policy
        )


def test_hybrid_scan_column_chunk_byte_ranges(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
    num_row_groups: int,
) -> None:
    """Test getting filter and payload column chunk byte ranges."""
    # Set filter to make col0 the filter column
    # Filter: col0 >= num_rows // 10
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32())
            )
        ),
    )
    simple_parquet_options.set_filter(filter_expression)

    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    # Get filter column ranges (one filter column per row group)
    filter_ranges = simple_hybrid_scan_reader.filter_column_chunks_byte_ranges(
        all_row_groups, simple_parquet_options
    )
    assert len(filter_ranges) == num_row_groups

    # Get payload column ranges (two payload columns per row group)
    num_payload_columns = 2
    payload_ranges = (
        simple_hybrid_scan_reader.payload_column_chunks_byte_ranges(
            all_row_groups, simple_parquet_options
        )
    )
    assert len(payload_ranges) == num_payload_columns * num_row_groups

    # Verify all have valid offsets and sizes
    for r in filter_ranges + payload_ranges:
        assert r.offset >= 0
        assert r.size > 0


@pytest.mark.parametrize("stream", [None, Stream()])
@pytest.mark.parametrize(
    "use_data_page_mask", [UseDataPageMask.NO, UseDataPageMask.YES]
)
def test_hybrid_scan_materialize_columns(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    simple_parquet_table: pa.Table,
    num_rows: int,
    stream: Stream | None,
    use_data_page_mask: UseDataPageMask,
) -> None:
    """Test full workflow of materializing filter and payload columns."""
    # Create filter: col0 >= num_rows // 10 (filter out first 10%)
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32()), stream=stream
            )
        ),
    )

    simple_parquet_options.set_filter(filter_expression)

    # Get filtered row groups
    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )
    filtered_row_groups = (
        simple_hybrid_scan_reader.filter_row_groups_with_stats(
            all_row_groups, simple_parquet_options, stream
        )
    )

    # Create initial row mask
    total_rows = simple_hybrid_scan_reader.total_rows_in_row_groups(
        filtered_row_groups
    )
    assert total_rows == num_rows
    row_mask_array, keep = _row_mask_with_exclusions(
        simple_parquet_table["col0"].combine_chunks(), filter_threshold
    )
    row_mask = plc.Column.from_arrow(row_mask_array)

    # Get filter column data
    filter_ranges = simple_hybrid_scan_reader.filter_column_chunks_byte_ranges(
        filtered_row_groups, simple_parquet_options
    )
    filter_data = plc.io.parquet_io_utils.fetch_byte_ranges_to_device(
        plc.io.SourceInfo([simple_parquet_bytes]),
        filter_ranges,
        plc.io.parquet_io_utils.IOSubmissionPolicy.INTERLEAVE,
        stream,
    )

    # Materialize filter columns (mr is optional, defaults to None)
    filter_result = simple_hybrid_scan_reader.materialize_filter_columns(
        filtered_row_groups,
        filter_data,
        row_mask,
        use_data_page_mask,
        simple_parquet_options,
        stream,
    )

    synchronize_stream(stream)

    # Filter column should have 1 column, with rows passing the filter and
    # the input row mask, and the row mask is updated to exactly those rows
    expected_result_rows = pc.sum(keep).as_py()
    assert row_mask.null_count() == 0
    assert row_mask.to_arrow().equals(keep)
    assert filter_result.tbl.num_columns() == 1
    assert filter_result.tbl.num_rows() == expected_result_rows

    # Get payload column data
    payload_ranges = (
        simple_hybrid_scan_reader.payload_column_chunks_byte_ranges(
            filtered_row_groups, simple_parquet_options
        )
    )
    # Keep the host slices alive until synchronize_stream() runs
    payload_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in payload_ranges
    ]
    payload_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream(stream))
        )
        for src in payload_bytes
    ]

    synchronize_stream(stream)

    # Materialize payload columns (mr is optional, defaults to None)
    payload_result = simple_hybrid_scan_reader.materialize_payload_columns(
        filtered_row_groups,
        payload_data,
        row_mask,
        use_data_page_mask,
        simple_parquet_options,
        stream,
    )

    synchronize_stream(stream)

    assert payload_result.tbl.num_columns() == 2
    assert payload_result.tbl.num_rows() == expected_result_rows

    # Verify results match regular parquet reader
    # Create a fresh BytesIO to avoid buffer position issues
    comparison_buffer = io.BytesIO(simple_parquet_bytes)
    comparison_source = plc.io.SourceInfo([comparison_buffer])
    comparison_options = plc.io.parquet.ParquetReaderOptions.builder(
        comparison_source
    ).build()
    expected_result = plc.io.parquet.read_parquet(comparison_options, stream)

    synchronize_stream(stream)

    # Combine hybrid scan results
    hybrid_columns = filter_result.tbl.columns() + payload_result.tbl.columns()
    hybrid_table = plc.Table(hybrid_columns)

    # Compare just the table data (metadata structures are complex)
    expected_arrow = expected_result.tbl.to_arrow().filter(keep)
    hybrid_arrow = hybrid_table.to_arrow()

    assert expected_arrow.equals(hybrid_arrow)


def test_hybrid_scan_payload_page_mask_without_page_index(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    simple_parquet_table: pa.Table,
    num_rows: int,
) -> None:
    """Test payload page pruning without a page index set up on the reader,
    then page-level (sparse) I/O once the page index is set up.
    """
    reader = simple_hybrid_scan_reader
    row_groups = reader.all_row_groups(simple_parquet_options)

    # Keep the first half of the rows so the trailing data pages get pruned.
    num_selected = num_rows // 2
    row_mask = plc.Column.from_arrow(
        pa.array([i < num_selected for i in range(num_rows)], type=pa.bool_())
    )

    # Caller is responsible for keeping the source bytes alive until
    # synchronize_stream() is called below.
    # See https://github.com/rapidsai/rmm/issues/2521
    payload_ranges = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in reader.payload_column_chunks_byte_ranges(
            row_groups, simple_parquet_options
        )
    ]
    payload_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(
                src,
                plc.utils._get_stream(),
            )
        )
        for src in payload_ranges
    ]
    synchronize_stream()

    # Chunks can disagree on field nullability, so compare row values only.
    def to_rows(tbl: plc.Table) -> list:
        return (
            tbl.to_arrow()
            .rename_columns(simple_parquet_table.column_names)
            .to_pylist()
        )

    expected_rows = simple_parquet_table.slice(0, num_selected).to_pylist()

    payload_result = reader.materialize_payload_columns(
        row_groups,
        payload_data,
        row_mask,
        UseDataPageMask.YES,
        simple_parquet_options,
    )
    synchronize_stream()

    assert to_rows(payload_result.tbl) == expected_rows

    reader.setup_chunking_for_payload_columns(
        256,
        0,
        row_groups,
        row_mask,
        UseDataPageMask.YES,
        payload_data,
        simple_parquet_options,
    )
    chunked_rows = []
    while reader.has_next_table_chunk():
        chunk = reader.materialize_payload_columns_chunk(row_mask)
        chunked_rows.extend(to_rows(chunk.tbl))
    synchronize_stream()
    assert chunked_rows == expected_rows

    # Page-level (sparse) I/O requires the offset index from the page index
    with pytest.raises(RuntimeError):
        reader.payload_pages_byte_ranges(
            row_groups, row_mask, simple_parquet_options
        )
    page_index = reader.page_index_byte_range()
    reader.setup_page_index(
        memoryview(simple_parquet_bytes)[
            page_index.offset : page_index.offset + page_index.size
        ]
    )

    # Fetch only the surviving pages, passing None for pruned ones
    page_ranges = reader.payload_pages_byte_ranges(
        row_groups, row_mask, simple_parquet_options
    )
    assert any(r.size == 0 for r in page_ranges)
    # Caller is responsible for keeping the source bytes alive until
    # synchronize_stream() is called below.
    # See https://github.com/rapidsai/rmm/issues/2521
    page_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size] if r.size else None
        for r in page_ranges
    ]
    page_data = [
        None
        if src is None
        else plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in page_bytes
    ]
    synchronize_stream()

    reader.setup_chunking_for_payload_pages(
        256,
        0,
        row_groups,
        row_mask,
        page_data,
        simple_parquet_options,
    )
    sparse_rows = []
    while reader.has_next_table_chunk():
        chunk = reader.materialize_payload_columns_chunk(row_mask)
        sparse_rows.extend(to_rows(chunk.tbl))
    synchronize_stream()
    assert sparse_rows == expected_rows


@pytest.mark.parametrize("stream", [None, Stream()])
def test_hybrid_scan_single_step_materialize(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
    stream: Stream | None,
) -> None:
    """Test full workflow of single step materialization."""
    # Create filter: col0 >= num_rows // 10 (filter out first 10%)
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32()), stream=stream
            )
        ),
    )

    simple_parquet_options.set_filter(filter_expression)

    # Get filtered row groups
    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    filtered_row_groups = (
        simple_hybrid_scan_reader.filter_row_groups_with_stats(
            all_row_groups, simple_parquet_options, stream
        )
    )

    # Get filter column data
    all_columns_ranges = (
        simple_hybrid_scan_reader.all_column_chunks_byte_ranges(
            filtered_row_groups, simple_parquet_options
        )
    )

    # Keep the host slices alive until synchronize_stream() runs
    all_columns_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in all_columns_ranges
    ]
    all_columns_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream(stream))
        )
        for src in all_columns_bytes
    ]

    synchronize_stream(stream)

    # Materialize filter columns (mr is optional, defaults to None)
    single_step_result = simple_hybrid_scan_reader.materialize_all_columns(
        filtered_row_groups,
        all_columns_data,
        simple_parquet_options,
        stream,
    )

    synchronize_stream(stream)

    assert single_step_result.tbl.num_columns() == 3
    assert single_step_result.tbl.num_rows() == num_rows - filter_threshold

    # Verify results match regular parquet reader
    # Create a fresh BytesIO to avoid buffer position issues
    comparison_buffer = io.BytesIO(simple_parquet_bytes)
    comparison_source = plc.io.SourceInfo([comparison_buffer])
    comparison_options = plc.io.parquet.ParquetReaderOptions.builder(
        comparison_source
    ).build()
    comparison_options.set_filter(filter_expression)
    expected_result = plc.io.parquet.read_parquet(comparison_options, stream)

    synchronize_stream(stream)

    result = plc.Table(single_step_result.tbl.columns()).to_arrow()
    expected = expected_result.tbl.to_arrow()

    assert expected.equals(result)


def test_hybrid_scan_has_next_table_chunk(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
) -> None:
    """Test has_next_table_chunk method - requires chunking to be set up first."""
    # Filter: col0 >= num_rows // 10
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32())
            )
        ),
    )

    simple_parquet_options.set_filter(filter_expression)

    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )
    filtered_row_groups = (
        simple_hybrid_scan_reader.filter_row_groups_with_stats(
            all_row_groups, simple_parquet_options
        )
    )

    total_rows = simple_hybrid_scan_reader.total_rows_in_row_groups(
        filtered_row_groups
    )
    row_mask_array = pa.array([True] * total_rows, type=pa.bool_())
    row_mask = plc.Column.from_arrow(row_mask_array)

    filter_ranges = simple_hybrid_scan_reader.filter_column_chunks_byte_ranges(
        filtered_row_groups, simple_parquet_options
    )
    # Keep the host slices alive until synchronize_stream() runs
    filter_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in filter_ranges
    ]
    filter_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in filter_bytes
    ]

    synchronize_stream()

    # Setup chunking first
    simple_hybrid_scan_reader.setup_chunking_for_filter_columns(
        512,  # chunk_read_limit
        0,  # pass_read_limit
        filtered_row_groups,
        row_mask,
        UseDataPageMask.NO,
        filter_data,
        simple_parquet_options,
    )

    # Now has_next_table_chunk should work
    has_next = simple_hybrid_scan_reader.has_next_table_chunk()
    assert isinstance(has_next, bool)


@pytest.mark.parametrize(
    "reader_type", [HybridScanReader, HybridScanMultiFile]
)
@pytest.mark.parametrize("fail", [False, True])
def test_hybrid_scan_one_shot_keeps_temporary_resource_alive(
    simple_parquet_bytes: bytes,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    reader_type,
    fail: bool,
) -> None:
    options = simple_parquet_options
    metadata = plc.io.experimental.HybridScanMetadata.from_footer_bytes(
        extract_parquet_footer(simple_parquet_bytes)
    )
    reader = reader_type.from_metadata(metadata, options)
    groups = reader.all_row_groups(options)
    ranges = reader.all_column_chunks_byte_ranges(groups, options)
    if reader_type is HybridScanMultiFile:
        ranges, _ = ranges
    chunks = [
        simple_parquet_bytes[r.offset : r.offset + r.size] for r in ranges
    ]
    data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in chunks
    ]
    synchronize_stream()

    temporary = _WeakReferenceableResource()
    temporary_ref = weakref.ref(temporary)
    if fail:
        # Fail the output allocation after the reader has installed its pass.
        output = rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaMemoryResource(), 0)
        with pytest.raises(MemoryError):
            reader.materialize_all_columns(
                groups,
                data,
                options,
                mr=plc.MemoryResources(output, temporary),
            )
    else:
        result = reader.materialize_all_columns(
            groups, data, options, mr=plc.MemoryResources(temporary=temporary)
        )
        del result
    del temporary
    assert temporary_ref() is not None
    reader.materialize_all_columns(groups, data, options)
    assert temporary_ref() is None


@pytest.mark.parametrize("pass_memory_resources", [True, False])
def test_hybrid_scan_chunking_keeps_temporary_resource_alive(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
    pass_memory_resources: bool,
) -> None:
    reader = simple_hybrid_scan_reader
    row_groups = reader.all_row_groups(simple_parquet_options)
    row_mask = plc.Column.from_arrow(pa.array([True] * num_rows))
    # Keep the host slices alive until synchronize_stream() runs
    payload_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in reader.payload_column_chunks_byte_ranges(
            row_groups, simple_parquet_options
        )
    ]
    payload_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in payload_bytes
    ]
    synchronize_stream()

    def setup(mr):
        reader.setup_chunking_for_payload_columns(
            256,
            0,
            row_groups,
            row_mask,
            UseDataPageMask.NO,
            payload_data,
            simple_parquet_options,
            mr=mr,
        )

    temporary = _WeakReferenceableResource()
    temporary_ref = weakref.ref(temporary)
    if pass_memory_resources:
        setup(plc.MemoryResources(temporary=temporary))
    else:
        previous = rmm.mr.get_current_device_resource()
        rmm.mr.set_current_device_resource(temporary)
        try:
            setup(rmm.mr.CudaMemoryResource())
        finally:
            rmm.mr.set_current_device_resource(previous)
    del temporary
    assert temporary_ref() is not None
    rows = 0
    while reader.has_next_table_chunk():
        rows += reader.materialize_payload_columns_chunk(
            row_mask
        ).tbl.num_rows()
    assert rows == num_rows
    setup(None)
    assert temporary_ref() is None


def test_hybrid_scan_failed_setup_keeps_previous_resources_alive(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
) -> None:
    reader = simple_hybrid_scan_reader
    row_groups = reader.all_row_groups(simple_parquet_options)
    row_mask = plc.Column.from_arrow(pa.array([True] * num_rows))
    # Keep the host slices alive until synchronize_stream() runs
    payload_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in reader.payload_column_chunks_byte_ranges(
            row_groups, simple_parquet_options
        )
    ]
    payload_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in payload_bytes
    ]
    synchronize_stream()

    def setup(mask, mr):
        reader.setup_chunking_for_payload_columns(
            256,
            0,
            row_groups,
            mask,
            UseDataPageMask.NO,
            payload_data,
            simple_parquet_options,
            mr=mr,
        )

    temporary = _WeakReferenceableResource()
    temporary_ref = weakref.ref(temporary)
    setup(row_mask, plc.MemoryResources(temporary=temporary))
    del temporary
    bad_mask = plc.Column.from_arrow(pa.array([True]))
    with pytest.raises(Exception):
        setup(bad_mask, plc.MemoryResources())
    assert temporary_ref() is not None
    rows = 0
    while reader.has_next_table_chunk():
        rows += reader.materialize_payload_columns_chunk(
            row_mask
        ).tbl.num_rows()
    assert rows == num_rows


def test_hybrid_scan_failed_setup_chunk_retains_resources(
    simple_parquet_bytes: bytes,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
) -> None:
    metadata = plc.io.experimental.HybridScanMetadata.from_footer_bytes(
        extract_parquet_footer(simple_parquet_bytes)
    )
    reader = HybridScanReader.from_metadata(metadata, simple_parquet_options)
    row_groups = reader.all_row_groups(simple_parquet_options)
    row_mask = plc.Column.from_arrow(pa.array([True] * num_rows))
    payload_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in reader.payload_column_chunks_byte_ranges(
            row_groups, simple_parquet_options
        )
    ]
    payload_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream())
        )
        for src in payload_bytes
    ]
    synchronize_stream()

    def setup(target_reader, mask, mr):
        target_reader.setup_chunking_for_payload_columns(
            256,
            0,
            row_groups,
            mask,
            UseDataPageMask.NO,
            payload_data,
            simple_parquet_options,
            mr=mr,
        )

    previous_output = _WeakReferenceableResource()
    previous_ref = weakref.ref(previous_output)
    setup(reader, row_mask, plc.MemoryResources(output=previous_output))
    del previous_output

    failed_output = _WeakReferenceableResource()
    failed_ref = weakref.ref(failed_output)
    bad_mask = plc.Column.from_arrow(pa.array([True]))
    with pytest.raises(Exception):
        setup(reader, bad_mask, plc.MemoryResources(output=failed_output))
    del failed_output

    chunks = []
    while reader.has_next_table_chunk():
        chunks.append(reader.materialize_payload_columns_chunk(row_mask))
    assert sum(chunk.tbl.num_rows() for chunk in chunks) == num_rows

    del reader
    assert previous_ref() is not None
    assert failed_ref() is not None

    del chunks
    assert previous_ref() is None
    assert failed_ref() is None


@pytest.mark.parametrize("stream", [None, Stream()])
def test_hybrid_scan_chunked_reading(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    simple_parquet_table: pa.Table,
    num_rows: int,
    stream: Stream | None,
) -> None:
    """Test chunked reading with setup and chunk methods."""
    # Filter: col0 >= num_rows // 10
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32())
            )
        ),
    )

    simple_parquet_options.set_filter(filter_expression)

    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )
    filtered_row_groups = (
        simple_hybrid_scan_reader.filter_row_groups_with_stats(
            all_row_groups, simple_parquet_options, stream
        )
    )

    total_rows = simple_hybrid_scan_reader.total_rows_in_row_groups(
        filtered_row_groups
    )
    assert total_rows == num_rows
    col0 = simple_parquet_table["col0"].combine_chunks()
    row_mask_array, keep = _row_mask_with_exclusions(col0, filter_threshold)
    # Slice the row mask so that it has a non-zero offset
    offset = 3
    row_mask = plc.copying.slice(
        plc.Column.from_arrow(
            pa.concat_arrays([pa.nulls(offset, pa.bool_()), row_mask_array])
        ),
        [offset, offset + total_rows],
    )[0]

    # Get column data
    filter_ranges = simple_hybrid_scan_reader.filter_column_chunks_byte_ranges(
        filtered_row_groups, simple_parquet_options
    )
    # Keep the host slices alive until synchronize_stream() runs
    filter_bytes = [
        simple_parquet_bytes[r.offset : r.offset + r.size]
        for r in filter_ranges
    ]
    filter_data = [
        plc.gpumemoryview(
            rmm.DeviceBuffer.to_device(src, plc.utils._get_stream(stream))
        )
        for src in filter_bytes
    ]

    synchronize_stream(stream)

    # Setup chunking for filter columns with small chunk size
    chunk_read_limit = 512  # Small limit to force multiple chunks
    pass_read_limit = 0  # No limit

    simple_hybrid_scan_reader.setup_chunking_for_filter_columns(
        chunk_read_limit,
        pass_read_limit,
        filtered_row_groups,
        row_mask,
        UseDataPageMask.NO,
        filter_data,
        simple_parquet_options,
        stream,
    )

    # Read chunks
    chunks = []
    while simple_hybrid_scan_reader.has_next_table_chunk():
        chunk_result = (
            simple_hybrid_scan_reader.materialize_filter_columns_chunk(
                row_mask
            )
        )
        assert isinstance(chunk_result, plc.io.types.TableWithMetadata)
        chunks.append(chunk_result.tbl.to_arrow())
        # Limit iterations to avoid infinite loop if something goes wrong
        if len(chunks) > 100:
            break

    # The chunk read limit is small enough to split the output
    assert len(chunks) > 1

    # Chunks hold rows passing the filter and the input row mask, and the row
    # mask is updated to exactly those rows
    result = pa.concat_tables(chunks).column(0)
    assert result.to_pylist() == col0.filter(keep).to_pylist()
    assert row_mask.null_count() == 0
    assert row_mask.to_arrow().equals(keep)


def test_hybrid_scan_construct_row_group_passes(
    simple_hybrid_scan_reader,
    simple_parquet_options,
):
    """Test construct_row_group_passes with various pass read limits."""
    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )

    # zero pass read limit => single pass with all row groups
    pass_read_limit = 0
    passes = simple_hybrid_scan_reader.construct_row_group_passes(
        ReadColumnsMode.ALL_COLUMNS,
        all_row_groups,
        pass_read_limit,
        simple_parquet_options,
    )
    assert passes == [all_row_groups]

    # small pass read limit => each row group in its own pass
    pass_read_limit = 1
    passes = simple_hybrid_scan_reader.construct_row_group_passes(
        ReadColumnsMode.ALL_COLUMNS,
        all_row_groups,
        pass_read_limit,
        simple_parquet_options,
    )
    assert passes == [[rg] for rg in all_row_groups]

    # Passes should flatten to all row groups
    pass_read_limit = 1024
    passes = simple_hybrid_scan_reader.construct_row_group_passes(
        ReadColumnsMode.ALL_COLUMNS,
        all_row_groups,
        pass_read_limit,
        simple_parquet_options,
    )
    assert [rg for p in passes for rg in p] == all_row_groups
    assert all(passes)

    # Empty input row groups raise an error
    with pytest.raises(
        ValueError, match="Empty input row group indices encountered"
    ):
        simple_hybrid_scan_reader.construct_row_group_passes(
            ReadColumnsMode.ALL_COLUMNS,
            [],
            pass_read_limit,
            simple_parquet_options,
        )


def _col0_stats_negation_cases() -> list[
    tuple[str, Operation, Operation, list[int]]
]:
    """Cases of (id, negated, equivalent unnegated, surviving row groups)."""

    def _literal(value: int) -> Literal:
        return Literal(
            plc.Scalar.from_arrow(pa.scalar(value, type=pa.uint32()))
        )

    lt_250 = Operation(
        ASTOperator.LESS, ColumnNameReference("col0"), _literal(250)
    )
    ge_250 = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        _literal(250),
    )
    lt_500 = Operation(
        ASTOperator.LESS, ColumnNameReference("col0"), _literal(500)
    )
    ge_500 = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        _literal(500),
    )
    lt_750 = Operation(
        ASTOperator.LESS, ColumnNameReference("col0"), _literal(750)
    )
    ge_750 = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        _literal(750),
    )
    eq_100 = Operation(
        ASTOperator.EQUAL, ColumnNameReference("col0"), _literal(100)
    )
    ne_100 = Operation(
        ASTOperator.NOT_EQUAL,
        ColumnNameReference("col0"),
        _literal(100),
    )

    return [
        # Collapses to col0 < 250
        (
            "double_negation",
            Operation(ASTOperator.NOT, Operation(ASTOperator.NOT, lt_250)),
            lt_250,
            [0],
        ),
        # Becomes col0 == 100
        (
            "not_equal_to_equal",
            Operation(ASTOperator.NOT, ne_100),
            eq_100,
            [0],
        ),
        # Becomes col0 != 100, which stats cannot prune with
        (
            "equal_to_not_equal",
            Operation(ASTOperator.NOT, eq_100),
            ne_100,
            [0, 1, 2, 3],
        ),
        # De Morgan over AND, giving col0 < 250 OR col0 >= 500
        (
            "de_morgan_and",
            Operation(
                ASTOperator.NOT,
                Operation(ASTOperator.LOGICAL_AND, ge_250, lt_500),
            ),
            Operation(ASTOperator.LOGICAL_OR, lt_250, ge_500),
            [0, 2, 3],
        ),
        # De Morgan over OR, giving col0 >= 250 AND col0 < 750
        (
            "de_morgan_or",
            Operation(
                ASTOperator.NOT,
                Operation(ASTOperator.LOGICAL_OR, lt_250, ge_750),
            ),
            Operation(ASTOperator.LOGICAL_AND, ge_250, lt_750),
            [1, 2],
        ),
    ]


@pytest.mark.parametrize(
    "negated,unnegated,expected",
    [
        pytest.param(negated, unnegated, expected, id=name)
        for name, negated, unnegated, expected in _col0_stats_negation_cases()
    ],
)
def test_hybrid_scan_filter_row_groups_with_stats_negation(
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    negated: Operation,
    unnegated: Operation,
    expected: list[int],
) -> None:
    """A negated filter must prune exactly like its unnegated equivalent."""

    reader = simple_hybrid_scan_reader

    def prune(filter_expression: Operation) -> list[int]:
        reader.reset_column_selection()
        simple_parquet_options.set_filter(filter_expression)
        all_row_groups = reader.all_row_groups(simple_parquet_options)
        return reader.filter_row_groups_with_stats(
            all_row_groups, simple_parquet_options
        )

    assert prune(negated) == expected
    assert prune(unnegated) == expected


@pytest.mark.parametrize(
    "negated,unnegated,expected",
    [
        # col1 holds 250 distinct strings per row group, so `col1 != v` never
        # sees a dictionary made up only of `v` and cannot prune
        pytest.param(
            ASTOperator.EQUAL,
            ASTOperator.NOT_EQUAL,
            [0, 1, 2, 3],
            id="equal_to_not_equal",
        ),
        # `col1 == "str_0"` keeps only the row group whose dictionary holds it
        pytest.param(
            ASTOperator.NOT_EQUAL,
            ASTOperator.EQUAL,
            [0],
            id="not_equal_to_equal",
        ),
    ],
)
def test_hybrid_scan_filter_row_groups_with_dictionary_pages_negation(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    negated: ASTOperator,
    unnegated: ASTOperator,
    expected: list[int],
) -> None:
    """`NOT(col == v)` must prune what `col != v` prunes, and converse."""

    col1 = ColumnNameReference("col1")
    needle = Literal(plc.Scalar.from_arrow(pa.scalar("str_0")))
    inner = Operation(negated, col1, needle)
    for filter_expression in (
        Operation(ASTOperator.NOT, inner),
        Operation(unnegated, col1, needle),
    ):
        assert (
            _filter_row_groups_with_dictionary_pages(
                simple_hybrid_scan_reader,
                simple_parquet_options,
                simple_parquet_bytes,
                filter_expression,
            )
            == expected
        )


def test_hybrid_scan_dictionary_page_filter_long_strings() -> None:
    """Dictionary values are prefixed with their 4 byte length, which can exceed 255."""
    # Row group 0 holds "x...x5" and row group 1 holds "x...x6"
    prefix = "x" * 300
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"s": [f"{prefix}5"] * 10 + [f"{prefix}6"] * 10}),
        buf,
        row_group_size=10,
        use_dictionary=True,
    )
    parquet_bytes = buf.getvalue()
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([io.BytesIO(parquet_bytes)])
    ).build()
    reader = HybridScanReader(extract_parquet_footer(parquet_bytes), options)

    for value, expected in [(5, [0]), (6, [1]), (7, [])]:
        filter_expression = Operation(
            ASTOperator.EQUAL,
            ColumnNameReference("s"),
            Literal(plc.Scalar.from_arrow(pa.scalar(f"{prefix}{value}"))),
        )
        assert (
            _filter_row_groups_with_dictionary_pages(
                reader, options, parquet_bytes, filter_expression
            )
            == expected
        )


@pytest.mark.parametrize(
    "arrow_type,literal_type",
    [
        (pa.decimal128(9, 2), pa.decimal32(9, 2)),  # 4 byte FLBA
        (pa.decimal128(12, 2), pa.decimal64(12, 2)),  # 6 byte FLBA
        (pa.decimal128(20, 2), pa.decimal128(20, 2)),  # 9 byte FLBA
    ],
)
def test_hybrid_scan_short_flba_decimals(arrow_type, literal_type) -> None:
    """Decimals in FIXED_LEN_BYTE_ARRAY shorter than their cudf storage type
    (pyarrow's default) are big-endian and must be sign-extended.
    """
    # Negative values. Row group 0 holds -0.55 and row group 1 does not.
    evens = [
        decimal.Decimal((i % 50) * 2 - 60).scaleb(-2) for i in range(1000)
    ]
    with_odd = [
        decimal.Decimal(-55).scaleb(-2) if i % 50 == 1 else v
        for i, v in enumerate(evens)
    ]
    table = pa.table({"c": pa.array(with_odd + evens, arrow_type)})
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=len(evens), use_dictionary=True)
    parquet_bytes = buf.getvalue()
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([io.BytesIO(parquet_bytes)])
    ).build()
    reader = HybridScanReader(extract_parquet_footer(parquet_bytes), options)

    def compare(op, value, scale=2):
        decimal_type = {4: pa.decimal32, 8: pa.decimal64, 16: pa.decimal128}[
            literal_type.byte_width
        ](literal_type.precision, scale)
        literal = pa.array(
            [decimal.Decimal(value).scaleb(-scale)], decimal_type
        )
        return Operation(
            op,
            ColumnNameReference("c"),
            Literal(plc.Scalar.from_arrow(literal[0])),
        )

    # Dictionary pages, where a literal at another scale cannot prune
    for filter_expression, expected in [
        (compare(ASTOperator.EQUAL, -55), [0]),
        (compare(ASTOperator.EQUAL, -53), []),
        (compare(ASTOperator.EQUAL, -550, scale=3), [0, 1]),
    ]:
        assert (
            _filter_row_groups_with_dictionary_pages(
                reader, options, parquet_bytes, filter_expression
            )
            == expected
        )

    # Statistics, where both row groups have a minimum of -0.60
    for filter_expression, expected in [
        (compare(ASTOperator.LESS, -60), []),
        (compare(ASTOperator.LESS_EQUAL, -60), [0, 1]),
    ]:
        reader.reset_column_selection()
        options.set_filter(filter_expression)
        assert (
            reader.filter_row_groups_with_stats(
                reader.all_row_groups(options), options
            )
            == expected
        )

    # BYTE_STREAM_SPLIT decoding of the same values
    buf = io.BytesIO()
    pq.write_table(
        table, buf, use_dictionary=False, column_encoding="BYTE_STREAM_SPLIT"
    )
    source = io.BytesIO(buf.getvalue())
    got = plc.io.parquet.read_parquet(
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([source])
        ).build()
    )
    assert got.tbl.to_arrow()[0].to_pylist() == table["c"].to_pylist()


def test_hybrid_scan_metadata_with_page_index(
    simple_parquet_bytes: bytes,
    simple_hybrid_scan_reader: HybridScanReader,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    num_rows: int,
) -> None:
    """Test that page index setup enables page-level filtering.

    This test mirrors the C++ page-index filter tests. It verifies that:
    1. Before setup_page_index(), filter column page pruning using page-statistics will fail
    2. After fetching page index bytes and calling setup_page_index(),
       the page index is available and page-level operations work correctly
    """
    # Set a filter for testing (not critical, but needed for page index stats)
    filter_threshold = num_rows // 10
    filter_expression = Operation(
        ASTOperator.GREATER_EQUAL,
        ColumnNameReference("col0"),
        Literal(
            plc.Scalar.from_arrow(
                pa.scalar(filter_threshold, type=pa.uint32())
            )
        ),
    )
    simple_parquet_options.set_filter(filter_expression)

    # Get initial metadata to verify reader is working
    metadata = simple_hybrid_scan_reader.parquet_metadata()
    assert metadata.num_rows == num_rows
    assert metadata.version > 0

    # Get all row groups
    all_row_groups = simple_hybrid_scan_reader.all_row_groups(
        simple_parquet_options
    )
    assert len(all_row_groups) > 0

    # Try to use build_row_mask_with_page_index_stats BEFORE setup_page_index
    # This should raise an error because column and offset indexes are not set up yet
    try:
        simple_hybrid_scan_reader.build_row_mask_with_page_index_stats(
            all_row_groups, simple_parquet_options
        )
        # If we get here, the test should fail
        pytest.fail("Expected error when using page index before setup")
    except RuntimeError:
        # This is expected - page index not set up yet
        pass

    # Get page index byte range from the reader
    page_index_byte_range = simple_hybrid_scan_reader.page_index_byte_range()
    assert page_index_byte_range.size > 0

    # Fetch page index bytes from the parquet file
    simple_parquet_mv = memoryview(simple_parquet_bytes)
    page_index_mv = simple_parquet_mv[
        page_index_byte_range.offset : page_index_byte_range.offset
        + page_index_byte_range.size
    ]

    # Setup page index with the fetched bytes
    simple_hybrid_scan_reader.setup_page_index(page_index_mv)

    # Now try to use build_row_mask_with_page_index_stats AFTER setup_page_index
    # This should work successfully
    row_mask = simple_hybrid_scan_reader.build_row_mask_with_page_index_stats(
        all_row_groups, simple_parquet_options
    )

    # Verify the row mask was created successfully
    assert row_mask is not None
    assert row_mask.size() > 0
    assert row_mask.type().id() == plc.types.TypeId.BOOL8


@pytest.mark.parametrize(
    "write_statistics",
    [True, False, ["col1"]],
    ids=["column_and_offset_index", "offset_index_only", "mixed"],
)
def test_page_index_byte_range_optional_indexes(
    simple_parquet_table: pa.Table,
    row_group_size: int,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
    write_statistics: bool | list[str],
) -> None:
    """Page index byte range must span exactly the indexes written between the
    last column chunk and the footer, even when column indexes are missing.
    """
    data = memoryview(
        write_hybrid_scan_parquet_bytes(
            simple_parquet_table, row_group_size, write_statistics
        )
    )

    # Page indexes are written right after the last column chunk and before the footer
    pa_metadata = pq.read_metadata(io.BytesIO(data))
    data_end = max(
        (col.dictionary_page_offset or col.data_page_offset)
        + col.total_compressed_size
        for rg in range(pa_metadata.num_row_groups)
        for col in map(
            pa_metadata.row_group(rg).column, range(pa_metadata.num_columns)
        )
    )
    footer = extract_parquet_footer(data)
    footer_start = len(data) - 8 - len(footer)

    reader = HybridScanReader(footer, simple_parquet_options)
    page_index = reader.page_index_byte_range()
    assert page_index.offset == data_end
    assert page_index.offset + page_index.size == footer_start
    reader.setup_page_index(
        data[page_index.offset : page_index.offset + page_index.size]
    )

    # Keep the source alive for the main parquet reader
    source = io.BytesIO(data)
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([source])
    ).build()
    assert_table_and_meta_eq(
        simple_parquet_table, plc.io.parquet.read_parquet(options)
    )


@pytest.mark.parametrize("total_rows", [1_000, 20_000])
def test_hybrid_scan_page_index_stats_misaligned_pages(
    total_rows: int,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
) -> None:
    """Misaligned page stats prune without indexes for discarded columns."""
    # Different value widths with a small page size give each column a different number
    # of rows per page, so their page boundaries don't line up.
    buf = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "a": [f"{i:07d}" for i in range(total_rows)],
                "b": [f"{i:011d}" for i in range(total_rows)],
                "unused": [f"{i:07d}" for i in range(total_rows)],
            }
        ),
        buf,
        use_dictionary=False,
        write_batch_size=1,
        data_page_size=256,
        write_statistics=["a", "b"],
        write_page_index=True,
    )
    data = memoryview(buf.getvalue())

    # Filter: a >= lo AND b < hi
    lo, hi = total_rows // 3, 2 * total_rows // 3
    filter_expression = Operation(
        ASTOperator.LOGICAL_AND,
        Operation(
            ASTOperator.GREATER_EQUAL,
            ColumnNameReference("a"),
            Literal(plc.Scalar.from_arrow(pa.scalar(f"{lo:07d}"))),
        ),
        Operation(
            ASTOperator.LESS,
            ColumnNameReference("b"),
            Literal(plc.Scalar.from_arrow(pa.scalar(f"{hi:011d}"))),
        ),
    )
    # This OR is true for every row because `unused` equals `a`, but the
    # column-to-column comparison cannot use stats. Its discarded equality
    # must not require a column index for `unused`.
    filter_expression = Operation(
        ASTOperator.LOGICAL_AND,
        filter_expression,
        Operation(
            ASTOperator.LOGICAL_OR,
            Operation(
                ASTOperator.EQUAL,
                ColumnNameReference("unused"),
                Literal(plc.Scalar.from_arrow(pa.scalar("0000000"))),
            ),
            Operation(
                ASTOperator.GREATER_EQUAL,
                ColumnNameReference("unused"),
                ColumnNameReference("a"),
            ),
        ),
    )
    simple_parquet_options.set_filter(filter_expression)

    reader = HybridScanReader(
        extract_parquet_footer(data), simple_parquet_options
    )
    page_index = reader.page_index_byte_range()
    reader.setup_page_index(
        data[page_index.offset : page_index.offset + page_index.size]
    )
    row_mask = reader.build_row_mask_with_page_index_stats(
        reader.all_row_groups(simple_parquet_options), simple_parquet_options
    ).to_arrow()

    # Every matching row must be kept, and pages outside the range must be pruned.
    assert all(row_mask[lo:hi].to_pylist())
    assert not all(row_mask.to_pylist())


@pytest.mark.parametrize(
    "filter_expression, expected_keep",
    [
        pytest.param(
            Operation(
                ASTOperator.GREATER,
                ColumnNameReference("a"),
                Literal(plc.Scalar.from_arrow(pa.scalar(0, pa.int32()))),
            ),
            False,
            id="greater",
        ),
        pytest.param(
            Operation(
                ASTOperator.NOT,
                Operation(ASTOperator.IS_NULL, ColumnNameReference("a")),
            ),
            False,
            id="not_is_null",
        ),
        pytest.param(
            Operation(ASTOperator.IS_NULL, ColumnNameReference("a")),
            True,
            id="is_null",
        ),
    ],
)
def test_hybrid_scan_page_index_stats_all_null_page(
    filter_expression: Operation,
    expected_keep: bool,
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
) -> None:
    """Row mask from page stats of a single, completely null page."""
    # A completely null page has empty min and max values.
    num_rows = 10
    buf = io.BytesIO()
    pq.write_table(
        pa.table({"a": pa.array([None] * num_rows, pa.int32())}),
        buf,
        write_page_index=True,
    )
    data = memoryview(buf.getvalue())

    simple_parquet_options.set_filter(filter_expression)

    footer_size = int.from_bytes(data[-8:-4], byteorder="little")
    reader = HybridScanReader(
        data[-8 - footer_size : -8], simple_parquet_options
    )
    page_index = reader.page_index_byte_range()
    reader.setup_page_index(
        data[page_index.offset : page_index.offset + page_index.size]
    )
    row_mask = reader.build_row_mask_with_page_index_stats(
        reader.all_row_groups(simple_parquet_options), simple_parquet_options
    ).to_arrow()

    assert row_mask.to_pylist() == [expected_keep] * num_rows


# Row group 0 holds [1.0, NaN, 2.5] and row group 1 holds [10.0, 20.0, 30.0].
# `nan_stat` is the row group 0 min (1.0) or max (2.5) to replace with a `NaN`.
@pytest.mark.parametrize(
    "nan_stat, op, value, expected_row_groups",
    [
        pytest.param(2.5, ASTOperator.EQUAL, 2.5, [0], id="nan_max_equal"),
        pytest.param(
            2.5, ASTOperator.GREATER, 2.0, [0, 1], id="nan_max_greater"
        ),
        pytest.param(2.5, ASTOperator.LESS, 0.5, [], id="nan_max_min_prunes"),
        pytest.param(1.0, ASTOperator.EQUAL, 1.0, [0], id="nan_min_equal"),
        pytest.param(1.0, ASTOperator.LESS, 2.0, [0], id="nan_min_less"),
        pytest.param(
            1.0, ASTOperator.GREATER, 5.0, [1], id="nan_min_max_prunes"
        ),
    ],
)
def test_hybrid_scan_filter_row_groups_with_nan_stats(
    nan_stat: float,
    op: ASTOperator,
    value: float,
    expected_row_groups: list[int],
    simple_parquet_options: plc.io.parquet.ParquetReaderOptions,
) -> None:
    """Row groups whose stats carry a NaN stat must not be pruned by it."""
    table = pa.table(
        {
            "a": pa.array(
                [1.0, float("nan"), 2.5, 10.0, 20.0, 30.0], pa.float64()
            )
        }
    )
    # pyarrow does not write `NaN`s to stats, so patch the footer to write one
    footer = bytes(
        extract_parquet_footer(write_hybrid_scan_parquet_bytes(table, 3))
    )
    old_stat = struct.pack("<d", nan_stat)
    # Both the deprecated and the new min (or max) fields of row group 0
    assert footer.count(old_stat) == 2
    footer = footer.replace(old_stat, struct.pack("<d", float("nan")))

    simple_parquet_options.set_filter(
        Operation(
            op,
            ColumnNameReference("a"),
            Literal(plc.Scalar.from_arrow(pa.scalar(value, pa.float64()))),
        )
    )
    reader = HybridScanReader(memoryview(footer), simple_parquet_options)
    filtered = reader.filter_row_groups_with_stats(
        reader.all_row_groups(simple_parquet_options), simple_parquet_options
    )
    assert filtered == expected_row_groups
