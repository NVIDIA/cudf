# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import datetime
import decimal
import io
import json
import os
import struct

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from pyarrow.parquet import read_table, write_table
from utils import (
    BLOOM_FILTER_OPTIONS,
    assert_table_and_meta_eq,
    get_bytes_from_source,
    make_source,
    requires_pyarrow_bloom_filters,
    synchronize_stream,
)

from rmm.pylibrmm.device_buffer import DeviceBuffer
from rmm.pylibrmm.stream import Stream

import pylibcudf as plc
from pylibcudf.expressions import (
    ASTOperator,
    ColumnNameReference,
    ColumnReference,
    Literal,
    Operation,
)

# Shared kwargs to pass to make_source
_COMMON_PARQUET_SOURCE_KWARGS = {"format": "parquet"}


def _extract_footer_bytes_with_suffix(
    file_bytes: bytes,
) -> tuple[memoryview, memoryview]:
    """Return footer bytes with and without the parquet footer suffix."""
    parquet_suffix_size = 8  # 4-byte footer length + 4-byte magic bytes (PAR1)
    file_memoryview = memoryview(file_bytes)
    footer_size = int.from_bytes(
        file_memoryview[-parquet_suffix_size:-4], byteorder="little"
    )
    footer_start = len(file_memoryview) - parquet_suffix_size - footer_size
    footer_stop = len(file_memoryview)
    footer_with_suffix = file_memoryview[footer_start:footer_stop]
    footer_without_suffix = file_memoryview[
        footer_start : footer_stop - parquet_suffix_size
    ]
    return footer_without_suffix, footer_with_suffix


@pytest.mark.parametrize("stream", [None, Stream()])
@pytest.mark.parametrize("column_names", [None, ["col_int64", "col_bool"]])
@pytest.mark.parametrize("column_indices", [None, [2, 0]])
@pytest.mark.parametrize("source_strategy", ["inline", "set_source"])
def test_read_parquet_basic(
    table_data,
    binary_source_or_sink,
    nrows_skiprows,
    column_names,
    column_indices,
    stream,
    source_strategy,
):
    _, pa_table = table_data
    nrows, skiprows = nrows_skiprows

    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )

    source_info = plc.io.SourceInfo([source])
    options = plc.io.parquet.ParquetReaderOptions.builder(
        source_info if source_strategy == "inline" else plc.io.SourceInfo([])
    ).build()

    if source_strategy == "set_source":
        options.set_source(source_info)

    if nrows > -1:
        options.set_num_rows(nrows)
    if skiprows != 0:
        options.set_skip_rows(skiprows)
    if column_names is not None:
        options.set_column_names(column_names)
    elif column_indices is not None:
        options.set_column_indices(column_indices)

    res = plc.io.parquet.read_parquet(options, stream)

    if column_names is not None:
        pa_table = pa_table.select(column_names)
    elif column_indices is not None:
        column_names = [pa_table.column_names[idx] for idx in column_indices]
        pa_table = pa_table.select(column_names)

    # Adapt to nrows/skiprows
    pa_table = pa_table.slice(
        offset=skiprows, length=nrows if nrows > -1 else None
    )

    assert_table_and_meta_eq(pa_table, res, check_field_nullability=False)

    # No filtering done
    assert res.num_row_groups_after_stats_filter is None
    assert res.num_row_groups_after_bloom_filter is None


def test_read_parquet_column_field_ids(binary_source_or_sink):
    schema = pa.schema(
        [
            pa.field(
                "col_int64",
                pa.int64(),
                metadata={b"PARQUET:field_id": b"10"},
            ),
            pa.field(
                "col_string",
                pa.string(),
                metadata={b"PARQUET:field_id": b"20"},
            ),
            pa.field(
                "col_bool",
                pa.bool_(),
                metadata={b"PARQUET:field_id": b"30"},
            ),
        ]
    )
    pa_table = pa.Table.from_arrays(
        [
            pa.array([1, 2, 3], type=pa.int64()),
            pa.array(["a", "b", "c"], type=pa.string()),
            pa.array([True, False, True], type=pa.bool_()),
        ],
        schema=schema,
    )
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )
    source_info = plc.io.SourceInfo([source])
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(source_info)
        .column_field_ids([30, 10])
        .build()
    )

    res = plc.io.parquet.read_parquet(options)

    assert_table_and_meta_eq(
        pa_table.select(["col_bool", "col_int64"]),
        res,
        check_field_nullability=False,
    )


@pytest.mark.parametrize("if_prune_rowgroup,result", [(True, 0), (False, 1)])
def test_read_parquet_filters_metadata(tmp_path, if_prune_rowgroup, result):
    col_list = list(range(1, 10))
    min_element = min(col_list)
    max_element = max(col_list)
    tbl1 = pa.Table.from_pydict({"a": col_list})
    path1 = tmp_path / "tbl1.parquet"
    write_table(tbl1, path1)
    source = plc.io.SourceInfo([path1])
    options = plc.io.parquet.ParquetReaderOptions.builder(source).build()

    if if_prune_rowgroup:
        # Prune the only row group since the filter aims to find elements larger than the max
        filter = Operation(
            ASTOperator.LESS,
            Literal(plc.Scalar.from_arrow(pa.scalar(max_element))),
            ColumnNameReference("a"),
        )
    else:
        # No real pruning
        filter = Operation(
            ASTOperator.LESS,
            Literal(plc.Scalar.from_arrow(pa.scalar(min_element))),
            ColumnNameReference("a"),
        )
    options.set_filter(filter)
    plc_table_w_meta = plc.io.parquet.read_parquet(options)
    assert (
        plc_table_w_meta.num_input_row_groups == 1
    )  # Input has only one rowgroup
    assert plc_table_w_meta.num_row_groups_after_stats_filter == result


@pytest.mark.parametrize("chunked", [True, False])
@pytest.mark.parametrize("use_builder", [True, False])
def test_read_parquet_filter_outlives_expression_reference(
    tmp_path, use_builder, chunked
):
    tbl = pa.Table.from_pydict({"a": list(range(10))})
    path = tmp_path / "tbl.parquet"
    write_table(tbl, path)

    def make_filter():
        return Operation(
            ASTOperator.GREATER_EQUAL,
            ColumnNameReference("a"),
            Literal(plc.Scalar.from_arrow(pa.scalar(5))),
        )

    builder = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([path])
    )
    # The filter is a temporary, so only pylibcudf objects can keep it alive
    if use_builder:
        options = builder.filter(make_filter()).build()
    else:
        options = builder.build()
        options.set_filter(make_filter())
    del builder

    if chunked:
        reader = plc.io.parquet.ChunkedParquetReader(options)
        del options
        result = reader.read_chunk()
    else:
        result = plc.io.parquet.read_parquet(options)
    assert_table_and_meta_eq(tbl.filter(pc.field("a") >= 5), result)


@pytest.mark.parametrize(
    "pa_filters,plc_filters",
    [
        (
            pc.field("col_int64") >= 10,
            Operation(
                ASTOperator.GREATER_EQUAL,
                ColumnNameReference("col_int64"),
                Literal(plc.Scalar.from_arrow(pa.scalar(10))),
            ),
        ),
        (
            (pc.field("col_int64") >= 10) & (pc.field("col_double") < 0),
            Operation(
                ASTOperator.LOGICAL_AND,
                Operation(
                    ASTOperator.GREATER_EQUAL,
                    ColumnNameReference("col_int64"),
                    Literal(plc.Scalar.from_arrow(pa.scalar(10))),
                ),
                Operation(
                    ASTOperator.GREATER,
                    Literal(plc.Scalar.from_arrow(pa.scalar(0.0))),
                    ColumnNameReference("col_double"),
                ),
            ),
        ),
        (
            (pc.field(0) == 10),
            Operation(
                ASTOperator.EQUAL,
                ColumnReference(0),
                Literal(plc.Scalar.from_arrow(pa.scalar(10))),
            ),
        ),
    ],
)
def test_read_parquet_filters(
    table_data, binary_source_or_sink, pa_filters, plc_filters
):
    _, pa_table = table_data

    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )

    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([source])
    ).build()
    options.set_filter(plc_filters)

    plc_table_w_meta = plc.io.parquet.read_parquet(options)
    exp = read_table(source, filters=pa_filters)
    assert_table_and_meta_eq(
        exp, plc_table_w_meta, check_field_nullability=False
    )


def _read_parquet_equal_to(path, column, value, and_expr=None):
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([path])
    ).build()
    expr = Operation(
        ASTOperator.EQUAL,
        ColumnNameReference(column),
        Literal(plc.Scalar.from_arrow(value)),
    )
    if and_expr is not None:
        expr = Operation(ASTOperator.LOGICAL_AND, expr, and_expr)
    options.set_filter(expr)
    return plc.io.parquet.read_parquet(options)


# The default 28-digit context would round 38-digit decimals
_DECIMAL_CONTEXT = decimal.Context(prec=40)


def _decimal(offset):
    return lambda v: decimal.Decimal(v + offset).scaleb(-2, _DECIMAL_CONTEXT)


def _timestamp(start):
    return lambda v: start + datetime.timedelta(seconds=v)


@requires_pyarrow_bloom_filters
@pytest.mark.parametrize(
    "arrow_type,literal_type,to_value,write_kwargs",
    [
        (pa.int8(), pa.int8(), lambda v: v - 60, {}),
        (pa.int16(), pa.int16(), lambda v: v - 20_000, {}),
        (pa.int32(), pa.int32(), lambda v: v - 2**31, {}),
        (pa.uint8(), pa.uint8(), lambda v: v + 150, {}),
        (pa.uint16(), pa.uint16(), lambda v: v + 60_000, {}),
        (pa.uint32(), pa.uint32(), lambda v: v + 3_000_000_000, {}),
        (pa.time32("ms"), pa.duration("ms"), lambda v: v, {}),
        (pa.decimal128(5, 2), pa.decimal32(5, 2), _decimal(-60), {}),
        (
            pa.decimal128(9, 2),
            pa.decimal32(9, 2),
            _decimal(-60),
            {"store_decimal_as_integer": True},
        ),
        (pa.decimal128(12, 2), pa.decimal64(12, 2), _decimal(-60), {}),
        (
            pa.decimal128(18, 2),
            pa.decimal64(18, 2),
            _decimal(-60),
            {"store_decimal_as_integer": True},
        ),
        (pa.decimal128(20, 2), pa.decimal128(20, 2), _decimal(-60), {}),
        (pa.decimal128(38, 2), pa.decimal128(38, 2), _decimal(-60), {}),
        # Unscaled values beyond the int64 range
        (
            pa.decimal128(20, 2),
            pa.decimal128(20, 2),
            _decimal(9_500_000_000_000_000_000),
            {},
        ),
        (
            pa.decimal128(20, 2),
            pa.decimal128(20, 2),
            _decimal(-9_500_000_000_000_000_000),
            {},
        ),
        (pa.decimal128(38, 2), pa.decimal128(38, 2), _decimal(10**37), {}),
        (pa.decimal128(38, 2), pa.decimal128(38, 2), _decimal(-(10**37)), {}),
        (
            pa.decimal128(38, 2),
            pa.decimal128(38, 2),
            _decimal(0x0102030405060708090A0B0C0D0E0F),
            {},
        ),
        (
            pa.timestamp("ns"),
            pa.timestamp("ns"),
            _timestamp(datetime.datetime(2020, 1, 1, 6, 30)),
            {"use_deprecated_int96_timestamps": True},
        ),
        (
            pa.timestamp("ns"),
            pa.timestamp("ns"),
            _timestamp(datetime.datetime(1965, 6, 1, 12)),
            {"use_deprecated_int96_timestamps": True},
        ),
    ],
)
def test_read_parquet_bloom_filter_physical_types(
    tmp_path, arrow_type, literal_type, to_value, write_kwargs
):
    # Bloom filters hash the physical type's plain encoding: INT32 for 8 and
    # 16-bit integers and TIME(MILLIS), big-endian bytes for
    # FIXED_LEN_BYTE_ARRAY decimals, and nanoseconds of the day followed by
    # the Julian day for INT96. Both row groups have the same min and max, so
    # only the bloom filter can prune the one without the value.
    evens = [to_value((i % 50) * 2) for i in range(1000)]
    with_five = [
        to_value(5) if i % 50 == 1 else v for i, v in enumerate(evens)
    ]
    path = tmp_path / "bloom.parquet"
    write_table(
        pa.table(
            {
                "c": pa.array(with_five + evens, arrow_type),
                "b": pa.array([True] * (2 * len(evens))),
            }
        ),
        path,
        row_group_size=len(evens),
        bloom_filter_options={"c": BLOOM_FILTER_OPTIONS},
        **write_kwargs,
    )

    # Bools have no bloom filters, and an equality on one must not stop "c"
    # from using its bloom filters
    b_is_true = Operation(
        ASTOperator.EQUAL,
        ColumnNameReference("b"),
        Literal(plc.Scalar.from_arrow(pa.scalar(True))),
    )
    for value, num_rows, num_row_groups in [(5, 20, 1), (7, 0, 0)]:
        literal = pa.array([to_value(value)], literal_type)[0]
        result = _read_parquet_equal_to(path, "c", literal, b_is_true)
        assert result.tbl.num_rows() == num_rows
        assert result.num_row_groups_after_stats_filter == 2
        assert result.num_row_groups_after_bloom_filter == num_row_groups


@requires_pyarrow_bloom_filters
def test_read_parquet_bloom_filter_decimal_scale_mismatch(tmp_path):
    # A literal whose scale differs from the column's is not probed, so no
    # row group is pruned by the bloom filter
    to_value = _decimal(-60)
    evens = [to_value((i % 50) * 2) for i in range(1000)]
    with_five = [
        to_value(5) if i % 50 == 1 else v for i, v in enumerate(evens)
    ]
    path = tmp_path / "bloom.parquet"
    write_table(
        pa.table({"c": pa.array(with_five + evens, pa.decimal128(5, 2))}),
        path,
        row_group_size=len(evens),
        bloom_filter_options={"c": BLOOM_FILTER_OPTIONS},
    )

    for value, num_rows in [(5, 20), (7, 0)]:
        literal = pa.array([to_value(value)], pa.decimal32(5, 3))[0]
        result = _read_parquet_equal_to(path, "c", literal)
        assert result.tbl.num_rows() == num_rows
        assert result.num_row_groups_after_stats_filter == 2
        assert result.num_row_groups_after_bloom_filter is None


@requires_pyarrow_bloom_filters
@pytest.mark.parametrize(
    "decimal_width,literal_type",
    [
        (plc.TypeId.DECIMAL32, pa.decimal32(9, 2)),
        (plc.TypeId.DECIMAL64, pa.decimal64(18, 2)),
        (plc.TypeId.DECIMAL128, pa.decimal128(38, 2)),
    ],
)
def test_read_parquet_decimal_width_bloom_filters(
    tmp_path, decimal_width, literal_type
) -> None:
    """Bloom filters hash literals of `decimal_width` as the physical type, and
    cannot prune values narrowed by `decimal_width` as they may truncate to the
    literal.
    """
    # INT32, INT64 and FIXED_LEN_BYTE_ARRAY(16) columns. Both row groups span
    # -3.00 to 3.00 so that stats cannot prune them. Row group 0 holds 0.05, or
    # 42949672.97 in the wider columns, which truncates to 0.05 as DECIMAL32
    columns = {"int32": 9, "int64": 18, "flba": 38}
    path = tmp_path / "decimal_width_bloom.parquet"
    schema = pa.schema(
        [
            (name, pa.decimal128(precision, 2))
            for name, precision in columns.items()
        ]
    )
    with pq.ParquetWriter(
        path,
        schema,
        store_decimal_as_integer=True,
        bloom_filter_options={name: BLOOM_FILTER_OPTIONS for name in columns},
    ) as writer:
        for odd in (5, 7):
            writer.write_table(
                pa.table(
                    {
                        name: [
                            decimal.Decimal(
                                2**32 + 5 if v == 5 and precision > 9 else v
                            ).scaleb(-2)
                            for v in [-300, 300, odd] * 100
                        ]
                        for name, precision in columns.items()
                    },
                    schema=schema,
                )
            )
    metadata = pq.ParquetFile(path).metadata
    assert all(
        metadata.row_group(rg).column(col).bloom_filter_offset is not None
        for rg in range(metadata.num_row_groups)
        for col in range(len(columns))
    )

    for name, precision in columns.items():
        physical_size = {9: 4, 18: 8, 38: 16}[precision]
        narrowed = physical_size > literal_type.byte_width
        has_5 = physical_size == 4 or literal_type.byte_width == 4
        for value, num_row_groups in [(7, 1), (5, 1 if has_5 else 0)]:
            options = (
                plc.io.parquet.ParquetReaderOptions.builder(
                    plc.io.SourceInfo([str(path)])
                )
                .decimal_width(decimal_width)
                .build()
            )
            literal = pa.scalar(
                decimal.Decimal(value).scaleb(-2), literal_type
            )
            options.set_filter(
                Operation(
                    ASTOperator.EQUAL,
                    ColumnNameReference(name),
                    Literal(plc.Scalar.from_arrow(literal)),
                )
            )
            result = plc.io.parquet.read_parquet(options)
            if narrowed:
                assert result.num_row_groups_after_bloom_filter in (None, 2)
            else:
                assert (
                    result.num_row_groups_after_bloom_filter == num_row_groups
                )
            assert result.tbl.num_rows() == (100 if value == 7 or has_5 else 0)


@requires_pyarrow_bloom_filters
@pytest.mark.parametrize("arrow_type", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("zero,literal", [(-0.0, 0.0), (0.0, -0.0)])
def test_read_parquet_bloom_filter_signed_zero(
    tmp_path, arrow_type, zero, literal
):
    # +0.0 and -0.0 compare equal but have different bloom filter hashes
    odds = [(i % 50) * 2 - 49.0 for i in range(1000)]
    with_zero = [zero if i % 50 == 1 else v for i, v in enumerate(odds)]
    path = tmp_path / "bloom.parquet"
    write_table(
        pa.table({"c": pa.array(with_zero + odds, arrow_type)}),
        path,
        row_group_size=len(odds),
        bloom_filter_options={"c": BLOOM_FILTER_OPTIONS},
    )

    result = _read_parquet_equal_to(path, "c", pa.scalar(literal, arrow_type))
    assert result.tbl.num_rows() == 20
    assert result.num_row_groups_after_bloom_filter == 1


class FooSpan:
    def __init__(self, owner):
        # Keep the owning object alive
        self._data = owner

    @property
    def ptr(self):
        return self._data.ptr

    @property
    def size(self):
        return self._data.size


@pytest.mark.parametrize("num_buffers", [1, 2])
@pytest.mark.parametrize("stream", [None, Stream()])
@pytest.mark.parametrize("column_names", [None, ["col_int64", "col_bool"]])
@pytest.mark.parametrize("column_indices", [None, [2, 0]])
@pytest.mark.parametrize("use_foo_span", [False, True])
def test_read_parquet_from_device_buffers(
    table_data,
    binary_source_or_sink,
    nrows_skiprows,
    stream,
    column_names,
    column_indices,
    num_buffers,
    use_foo_span,
):
    _, pa_table = table_data
    nrows, skiprows = nrows_skiprows

    # Load data from source
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )

    # to_device() is documented as fully async on a non-default stream, and
    # the caller is responsible for keeping the source bytes alive until
    # synchronize_stream() below runs.
    # See https://github.com/rapidsai/rmm/issues/2521
    src_bytes = get_bytes_from_source(source)
    rmm_buf = DeviceBuffer.to_device(src_bytes, plc.utils._get_stream(stream))
    synchronize_stream(stream)
    buf = FooSpan(rmm_buf) if use_foo_span else rmm_buf

    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([buf] * num_buffers)
    ).build()
    if nrows > -1:
        options.set_num_rows(nrows)
    if skiprows != 0:
        options.set_skip_rows(skiprows)
    if column_names is not None:
        options.set_column_names(column_names)
    elif column_indices is not None:
        options.set_column_indices(column_indices)

    res = plc.io.parquet.read_parquet(options, stream)

    expected = (
        pa_table
        if num_buffers == 1
        else pa.concat_tables([pa_table] * num_buffers)
    )
    if column_names is not None:
        expected = expected.select(column_names)
    elif column_indices is not None:
        column_names = [expected.column_names[idx] for idx in column_indices]
        expected = expected.select(column_names)

    expected = expected.slice(skiprows, nrows if nrows > -1 else None)

    assert_table_and_meta_eq(expected, res, check_field_nullability=False)


def test_read_parquet_with_pre_materialized_metadata(
    table_data: tuple[plc.io.types.TableWithMetadata, pa.Table],
    binary_source_or_sink: str | os.PathLike[str] | io.BytesIO,
) -> None:
    _, pa_table = table_data
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )
    source_info = plc.io.SourceInfo([source])
    options = plc.io.parquet.ParquetReaderOptions.builder(source_info).build()

    parquet_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        source_info
    )
    result = plc.io.parquet.read_parquet(
        options, parquet_metadatas=parquet_metadatas
    )

    assert_table_and_meta_eq(pa_table, result, check_field_nullability=False)


def test_read_parquet_with_pre_materialized_metadata_len_mismatch(
    table_data: tuple[plc.io.types.TableWithMetadata, pa.Table],
    binary_source_or_sink: str | os.PathLike[str] | io.BytesIO,
) -> None:
    _, pa_table = table_data
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )
    source_info = plc.io.SourceInfo([source])
    options = plc.io.parquet.ParquetReaderOptions.builder(source_info).build()

    with pytest.raises(
        ValueError,
        match=r"Length of 'parquet_metadatas' \(0\) must match the number of input sources \(1\)",
    ):
        plc.io.parquet.read_parquet(options, parquet_metadatas=[])


def test_chunked_parquet_reader_with_pre_materialized_metadata(
    table_data: tuple[plc.io.types.TableWithMetadata, pa.Table],
    binary_source_or_sink: str | os.PathLike[str] | io.BytesIO,
) -> None:
    _, pa_table = table_data
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )
    source_info = plc.io.SourceInfo([source])
    options = plc.io.parquet.ParquetReaderOptions.builder(source_info).build()
    parquet_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        source_info
    )

    default_reader = plc.io.parquet.ChunkedParquetReader(
        options,
        chunk_read_limit=512,
    )
    default_chunks: list[pa.Table] = []
    while default_reader.has_next():
        default_chunks.append(default_reader.read_chunk().tbl.to_arrow())

    metadata_reader = plc.io.parquet.ChunkedParquetReader(
        options,
        chunk_read_limit=512,
        parquet_metadatas=parquet_metadatas,
    )
    metadata_chunks: list[pa.Table] = []
    while metadata_reader.has_next():
        metadata_chunks.append(metadata_reader.read_chunk().tbl.to_arrow())

    if default_chunks:
        expected = pa.concat_tables(default_chunks)
    else:
        expected = pa_table.slice(0, 0)
    if metadata_chunks:
        result = pa.concat_tables(metadata_chunks)
    else:
        result = pa_table.slice(0, 0)

    assert result.equals(expected)


@pytest.mark.parametrize(
    "env_vars",
    [
        {
            "LIBCUDF_HOST_DECOMPRESSION": "OFF",
            "LIBCUDF_NVCOMP_POLICY": "ALWAYS",
        },
        {"LIBCUDF_HOST_DECOMPRESSION": "OFF", "LIBCUDF_NVCOMP_POLICY": "OFF"},
        {"LIBCUDF_HOST_DECOMPRESSION": "ON"},
    ],
)
@pytest.mark.parametrize("compression", ["snappy", "zstd", "gzip"])
@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
def test_read_parquet_page_size_mismatch(
    monkeypatch, env_vars, compression, data_page_version
):
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    # The values compress with every codec, and the nulls add definition
    # levels, which V1 compresses with the values and V2 stores before them
    sink = io.BytesIO()
    write_table(
        pa.table({"s": ["a" * 40, None, "b"]}),
        sink,
        compression=compression,
        use_dictionary=False,
        write_statistics=False,
        store_schema=False,
        data_page_version=data_page_version,
    )
    data = bytearray(sink.getvalue())
    # Byte 7 is the page's uncompressed size as a one-byte zigzag varint, so
    # adding 2 declares one byte more than the page holds
    assert data[6] == 0x15
    assert data[7] < 0x7E
    data[7] += 2
    source = io.BytesIO(data)
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([source])
    ).build()
    with pytest.raises(RuntimeError, match="Error during decompression"):
        plc.io.parquet.read_parquet(options)


def test_file_metadata_from_bytes(
    table_data: tuple[plc.io.types.TableWithMetadata, pa.Table],
    binary_source_or_sink: str | os.PathLike[str] | io.BytesIO,
) -> None:
    _, pa_table = table_data
    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )
    source_bytes = get_bytes_from_source(source)
    footer_without_suffix, footer_with_suffix = (
        _extract_footer_bytes_with_suffix(source_bytes)
    )

    metadata_from_footer_only = (
        plc.io.parquet_metadata.FileMetaData.from_bytes(footer_without_suffix)
    )
    metadata_from_footer_with_suffix = (
        plc.io.parquet_metadata.FileMetaData.from_bytes(footer_with_suffix)
    )
    assert (
        metadata_from_footer_only.version
        == metadata_from_footer_with_suffix.version
    )
    assert (
        metadata_from_footer_only.num_rows
        == metadata_from_footer_with_suffix.num_rows
    )
    assert (
        metadata_from_footer_only.created_by
        == metadata_from_footer_with_suffix.created_by
    )
    assert metadata_from_footer_only.num_rows == pa_table.num_rows


def test_file_metadata_from_bytes_empty() -> None:
    with pytest.raises(RuntimeError, match="Cannot initialize schema"):
        plc.io.parquet_metadata.FileMetaData.from_bytes(memoryview(b""))


def test_file_metadata_row_groups_and_column_chunks() -> None:
    table = pa.table(
        {
            "a": list(range(100)),
            "b": [x * 10 for x in range(100)],
        }
    )
    sink = io.BytesIO()
    write_table(table, sink, row_group_size=25)
    sink.seek(0)
    parquet_file = pq.ParquetFile(sink)
    sink.seek(0)

    source_info = plc.io.SourceInfo([sink])
    file_metadata = plc.io.parquet_metadata.read_parquet_footers(source_info)[
        0
    ]

    assert (
        len(file_metadata.row_groups) == parquet_file.metadata.num_row_groups
    )

    for rg_idx, row_group in enumerate(file_metadata.row_groups):
        pa_row_group = parquet_file.metadata.row_group(rg_idx)
        assert row_group.num_rows == pa_row_group.num_rows
        assert row_group.total_byte_size == pa_row_group.total_byte_size
        assert row_group.total_compressed_size is None or (
            row_group.total_compressed_size >= 0
        )
        assert row_group.file_offset is None or row_group.file_offset >= 0
        assert row_group.ordinal is None or row_group.ordinal == rg_idx

        assert len(row_group.columns) == pa_row_group.num_columns
        for col_idx, column_chunk in enumerate(row_group.columns):
            pa_col_chunk = pa_row_group.column(col_idx)
            meta_data = column_chunk.meta_data
            assert column_chunk.file_path == ""
            assert column_chunk.file_offset == 0
            assert isinstance(column_chunk.offset_index_offset, int)
            assert isinstance(column_chunk.offset_index_length, int)
            assert isinstance(column_chunk.column_index_offset, int)
            assert isinstance(column_chunk.column_index_length, int)
            assert isinstance(column_chunk.schema_idx, int)
            assert meta_data.num_values == pa_col_chunk.num_values
            assert (
                meta_data.total_uncompressed_size
                == pa_col_chunk.total_uncompressed_size
            )
            assert (
                meta_data.total_compressed_size
                == pa_col_chunk.total_compressed_size
            )
            assert meta_data.path_in_schema[-1] == pa_col_chunk.path_in_schema


def test_file_metadata_columnchunk_statistics() -> None:
    table = pa.table(
        {
            "a": pa.array([1, 2, 3, None], type=pa.int64()),
            "s": pa.array(["aa", "bb", "cc", None]),
        }
    )
    sink = io.BytesIO()
    write_table(table, sink, row_group_size=2)
    sink.seek(0)

    source_info = plc.io.SourceInfo([sink])
    file_metadata = plc.io.parquet_metadata.read_parquet_footers(source_info)[
        0
    ]

    expected = [
        (1, 2, 0, b"aa", b"bb"),
        (3, 3, 1, b"cc", b"cc"),
    ]
    for row_group, (
        min_a,
        max_a,
        null_count,
        min_s,
        max_s,
    ) in zip(file_metadata.row_groups, expected, strict=True):
        stats_by_name = {
            column.meta_data.path_in_schema[-1]: column.meta_data.statistics
            for column in row_group.columns
        }

        a_stats = stats_by_name["a"]
        assert a_stats.has_min_max
        assert a_stats.min_encoded == struct.pack("<q", min_a)
        assert a_stats.max_encoded == struct.pack("<q", max_a)
        assert a_stats.null_count == null_count
        assert a_stats.distinct_count is None

        s_stats = stats_by_name["s"]
        assert s_stats.has_min_max
        assert s_stats.min_encoded == min_s
        assert s_stats.max_encoded == max_s
        assert s_stats.null_count == null_count
        assert s_stats.distinct_count is None


def test_file_metadata_columnchunk_statistics_without_minmax() -> None:
    table = pa.table({"a": pa.array([1, 2], type=pa.int64())})
    sink = io.BytesIO()
    write_table(table, sink, write_statistics=False)
    sink.seek(0)

    source_info = plc.io.SourceInfo([sink])
    file_metadata = plc.io.parquet_metadata.read_parquet_footers(source_info)[
        0
    ]
    statistics = file_metadata.row_groups[0].columns[0].meta_data.statistics

    assert not statistics.has_min_max
    assert statistics.min_encoded is None
    assert statistics.max_encoded is None
    assert statistics.is_min_value_exact is None
    assert statistics.is_max_value_exact is None


def test_read_parquet_column_chunk_bounds(tmp_path) -> None:
    table_0 = pa.table(
        {
            "a": pa.array([1, 2, 3, 4], type=pa.int64()),
            "s": ["b", "a", "d", "c"],
            "ts": pa.array([0, 1, 2, 3], type=pa.timestamp("us")),
            "n": pa.array([None, 2, None, None], type=pa.int64()),
        }
    )
    table_1 = pa.table(
        {
            "a": pa.array([10, 20, 30, 40], type=pa.int64()),
            "s": ["z", "y", "x", "w"],
            "ts": pa.array([10, 20, 30, 40], type=pa.timestamp("us")),
            "n": pa.array([5, None, None, 8], type=pa.int64()),
        }
    )
    path_0 = tmp_path / "part-0.parquet"
    path_1 = tmp_path / "part-1.parquet"
    write_table(table_0, path_0, row_group_size=2)
    write_table(table_1, path_1, row_group_size=2)

    file_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([path_0, path_1])
    )

    bounds = plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
        file_metadatas,
        columns=["a", "s", "ts", "n"],
    )
    columns = bounds.columns()

    assert len(columns) == 10
    assert columns[0].to_pylist() == [0, 0, 1, 1]
    assert columns[1].to_pylist() == [0, 1, 0, 1]

    a_min, a_max = columns[2], columns[3]
    assert a_min.to_pylist() == [1, 3, 10, 30]
    assert a_max.to_pylist() == [2, 4, 20, 40]

    s_min, s_max = columns[4], columns[5]
    assert s_min.to_pylist() == ["a", "c", "y", "w"]
    assert s_max.to_pylist() == ["b", "d", "z", "x"]

    ts_min, ts_max = columns[6], columns[7]
    assert ts_min.to_arrow().equals(
        pa.array([0, 2, 10, 30], type=pa.timestamp("us"))
    )
    assert ts_max.to_arrow().equals(
        pa.array([1, 3, 20, 40], type=pa.timestamp("us"))
    )

    n_min, n_max = columns[8], columns[9]
    assert n_min.to_pylist() == [2, None, 5, 8]
    assert n_max.to_pylist() == [2, None, 5, 8]


def test_read_parquet_column_chunk_bounds_without_minmax(tmp_path) -> None:
    table = pa.table({"a": pa.array([1, 2], type=pa.int64())})
    path = tmp_path / "no-stats.parquet"
    write_table(table, path, write_statistics=False)

    file_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([path])
    )

    bounds = plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
        file_metadatas,
        columns=["a"],
    )
    columns = bounds.columns()

    assert len(columns) == 4
    assert columns[0].to_pylist() == [0]
    assert columns[1].to_pylist() == [0]
    min_col, max_col = columns[2], columns[3]
    assert min_col.to_pylist() == [None]
    assert max_col.to_pylist() == [None]


def test_read_parquet_column_chunk_bounds_invalid_inputs(tmp_path) -> None:
    table = pa.table({"a": pa.array([1, 2], type=pa.int64())})
    path = tmp_path / "input.parquet"
    write_table(table, path)

    file_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([path])
    )

    with pytest.raises(
        ValueError, match="Parquet leaf column path not found: missing"
    ):
        plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
            file_metadatas,
            columns=["missing"],
        )

    with pytest.raises(TypeError, match="columns must contain only strings"):
        plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
            file_metadatas,
            columns=[1],
        )

    with pytest.raises(
        TypeError, match="columns must be a sequence of strings"
    ):
        plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
            file_metadatas,
            columns="a",
        )

    with pytest.raises(
        TypeError,
        match="file_metadatas must contain only FileMetaData objects",
    ):
        plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
            [object()],
            columns=["a"],
        )

    with pytest.raises(
        ValueError,
        match="without source metadata",
    ):
        plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
            [],
            columns=["a"],
        )


def test_file_metadata_wrappers_not_directly_constructible() -> None:
    with pytest.raises(
        ValueError, match="SortingColumn cannot be constructed directly"
    ):
        plc.io.parquet_metadata.SortingColumn()
    with pytest.raises(
        ValueError, match="ColumnChunk cannot be constructed directly"
    ):
        plc.io.parquet_metadata.ColumnChunk()
    with pytest.raises(
        ValueError, match="ColumnChunkMetaData cannot be constructed directly"
    ):
        plc.io.parquet_metadata.ColumnChunkMetaData()
    with pytest.raises(
        ValueError,
        match="ColumnChunkStatistics cannot be constructed directly",
    ):
        plc.io.parquet_metadata.ColumnChunkStatistics()
    with pytest.raises(
        ValueError, match="RowGroup cannot be constructed directly"
    ):
        plc.io.parquet_metadata.RowGroup()
    with pytest.raises(
        ValueError, match="SchemaElement cannot be constructed directly"
    ):
        plc.io.parquet_metadata.SchemaElement()
    with pytest.raises(
        ValueError, match="LogicalType cannot be constructed directly"
    ):
        plc.io.parquet_metadata.LogicalType()
    with pytest.raises(
        ValueError, match="DecimalType cannot be constructed directly"
    ):
        plc.io.parquet_metadata.DecimalType()
    with pytest.raises(
        ValueError, match="TimeType cannot be constructed directly"
    ):
        plc.io.parquet_metadata.TimeType()
    with pytest.raises(
        ValueError, match="TimestampType cannot be constructed directly"
    ):
        plc.io.parquet_metadata.TimestampType()
    with pytest.raises(
        ValueError, match="IntType cannot be constructed directly"
    ):
        plc.io.parquet_metadata.IntType()


def test_file_metadata_schema_elements() -> None:
    schema = pa.schema(
        [
            pa.field("a", pa.int64(), metadata={b"PARQUET:field_id": b"10"}),
            pa.field(
                "s",
                pa.struct(
                    [
                        pa.field(
                            "x",
                            pa.int32(),
                            metadata={b"PARQUET:field_id": b"21"},
                        ),
                        pa.field(
                            "y",
                            pa.string(),
                            metadata={b"PARQUET:field_id": b"22"},
                        ),
                    ]
                ),
                metadata={b"PARQUET:field_id": b"20"},
            ),
            pa.field(
                "dec",
                pa.decimal128(12, 2),
                metadata={b"PARQUET:field_id": b"30"},
            ),
            pa.field(
                "fixed",
                pa.binary(4),
                metadata={b"PARQUET:field_id": b"40"},
            ),
            pa.field("i8", pa.int8(), metadata={b"PARQUET:field_id": b"50"}),
            pa.field(
                "u16", pa.uint16(), metadata={b"PARQUET:field_id": b"51"}
            ),
            pa.field(
                "date", pa.date32(), metadata={b"PARQUET:field_id": b"52"}
            ),
            pa.field(
                "time", pa.time32("ms"), metadata={b"PARQUET:field_id": b"53"}
            ),
            pa.field(
                "ts_utc",
                pa.timestamp("ms", tz="UTC"),
                metadata={b"PARQUET:field_id": b"54"},
            ),
            pa.field(
                "ts_naive",
                pa.timestamp("ns"),
                metadata={b"PARQUET:field_id": b"55"},
            ),
        ]
    )
    table = pa.table(
        [
            pa.array([1, 2, 3], type=pa.int64()),
            pa.array(
                [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}, {"x": 3, "y": "c"}],
                type=schema.field("s").type,
            ),
            pa.array(
                [decimal.Decimal("1.25")] * 3, type=schema.field("dec").type
            ),
            pa.array([b"abcd"] * 3, type=schema.field("fixed").type),
            pa.array([1, 2, 3], type=pa.int8()),
            pa.array([1, 2, 3], type=pa.uint16()),
            pa.array([datetime.date(2020, 1, 1)] * 3, type=pa.date32()),
            pa.array([datetime.time(1)] * 3, type=pa.time32("ms")),
            pa.array(
                [datetime.datetime(2020, 1, 1)] * 3,
                type=pa.timestamp("ms", tz="UTC"),
            ),
            pa.array(
                [datetime.datetime(2020, 1, 1)] * 3, type=pa.timestamp("ns")
            ),
        ],
        schema=schema,
    )
    sink = io.BytesIO()
    write_table(table, sink)
    sink.seek(0)
    parquet_schema = pq.ParquetFile(sink).metadata.schema
    time_is_adjusted_to_utc = json.loads(
        parquet_schema.column(
            parquet_schema.names.index("time")
        ).logical_type.to_json()
    )["isAdjustedToUTC"]
    sink.seek(0)

    file_metadata = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([sink])
    )[0]

    PhysicalType = plc.io.parquet_metadata.PhysicalType
    LogicalTypeId = plc.io.parquet_metadata.LogicalTypeId
    TimeUnit = plc.io.parquet_metadata.TimeUnit

    def logical_type_values(logical_type):
        if logical_type is None:
            return None
        decimal_type = logical_type.decimal_type
        time_type = logical_type.time_type
        timestamp_type = logical_type.timestamp_type
        int_type = logical_type.int_type
        return (
            logical_type.type,
            None
            if decimal_type is None
            else (decimal_type.scale, decimal_type.precision),
            None
            if time_type is None
            else (time_type.unit, time_type.is_adjusted_to_utc),
            None
            if timestamp_type is None
            else (timestamp_type.unit, timestamp_type.is_adjusted_to_utc),
            None
            if int_type is None
            else (int_type.bit_width, int_type.is_signed),
        )

    result = [
        (
            element.name,
            element.field_id,
            element.num_children,
            element.type,
            element.type_length,
            logical_type_values(element.logical_type),
        )
        for element in file_metadata.schema
    ]
    # Depth-first, root first.
    assert result == [
        ("schema", None, 10, PhysicalType.UNDEFINED, 0, None),
        ("a", 10, 0, PhysicalType.INT64, 0, None),
        ("s", 20, 2, PhysicalType.UNDEFINED, 0, None),
        ("x", 21, 0, PhysicalType.INT32, 0, None),
        (
            "y",
            22,
            0,
            PhysicalType.BYTE_ARRAY,
            0,
            (LogicalTypeId.STRING, None, None, None, None),
        ),
        (
            "dec",
            30,
            0,
            PhysicalType.FIXED_LEN_BYTE_ARRAY,
            6,
            (LogicalTypeId.DECIMAL, (2, 12), None, None, None),
        ),
        ("fixed", 40, 0, PhysicalType.FIXED_LEN_BYTE_ARRAY, 4, None),
        (
            "i8",
            50,
            0,
            PhysicalType.INT32,
            0,
            (LogicalTypeId.INTEGER, None, None, None, (8, True)),
        ),
        (
            "u16",
            51,
            0,
            PhysicalType.INT32,
            0,
            (LogicalTypeId.INTEGER, None, None, None, (16, False)),
        ),
        (
            "date",
            52,
            0,
            PhysicalType.INT32,
            0,
            (LogicalTypeId.DATE, None, None, None, None),
        ),
        (
            "time",
            53,
            0,
            PhysicalType.INT32,
            0,
            (
                LogicalTypeId.TIME,
                None,
                (TimeUnit.MILLIS, time_is_adjusted_to_utc),
                None,
                None,
            ),
        ),
        (
            "ts_utc",
            54,
            0,
            PhysicalType.INT64,
            0,
            (
                LogicalTypeId.TIMESTAMP,
                None,
                None,
                (TimeUnit.MILLIS, True),
                None,
            ),
        ),
        (
            "ts_naive",
            55,
            0,
            PhysicalType.INT64,
            0,
            (
                LogicalTypeId.TIMESTAMP,
                None,
                None,
                (TimeUnit.NANOS, False),
                None,
            ),
        ),
    ]


def test_schema_element_is_one_level_list_rejects_none() -> None:
    sink = io.BytesIO()
    write_table(pa.table({"a": [1]}), sink)
    sink.seek(0)
    element = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([sink])
    )[0].schema[1]
    with pytest.raises(TypeError, match="parent"):
        element.is_one_level_list(None)


def test_read_parquet_arrow_schema_duration() -> None:
    # Duration column beside a deeply nested one to exercise the flatbuffer
    # verifier's depth limit
    nested = pa.array([1, 2, 3], type=pa.int32())
    for _ in range(70):
        nested = pa.StructArray.from_arrays([nested], ["s"])
    table = pa.table(
        {"d": pa.array([1, 2, 3], type=pa.duration("ms")), "n": nested}
    )
    sink = io.BytesIO()
    write_table(table, sink, store_schema=True)
    sink.seek(0)

    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([sink])
    ).build()
    options.set_column_names(["d"])
    result = plc.io.parquet.read_parquet(options)

    assert (
        result.tbl.columns()[0].to_arrow().equals(table.column("d").chunk(0))
    )


@pytest.mark.parametrize("from_bytes", [False, True])
def test_read_parquet_column_chunk_bounds_arrow_schema_duration(
    tmp_path, from_bytes
) -> None:
    duration_path = tmp_path / "duration.parquet"
    int64_path = tmp_path / "int64.parquet"
    write_table(
        pa.table({"d": pa.array([1, 2, 3, 4], type=pa.duration("ms"))}),
        duration_path,
        row_group_size=2,
        store_schema=True,
    )
    write_table(
        pa.table({"d": pa.array([1, 2], type=pa.int64())}),
        int64_path,
        store_schema=True,
    )

    def read_footers(paths):
        if from_bytes:
            return [
                plc.io.parquet_metadata.FileMetaData.from_bytes(
                    _extract_footer_bytes_with_suffix(path.read_bytes())[0]
                )
                for path in paths
            ]
        return plc.io.parquet_metadata.read_parquet_footers(
            plc.io.SourceInfo(paths)
        )

    bounds = plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
        read_footers([duration_path]), columns=["d"]
    )
    d_min, d_max = bounds.columns()[2], bounds.columns()[3]
    assert d_min.to_arrow().equals(pa.array([1, 3], type=pa.duration("ms")))
    assert d_max.to_arrow().equals(pa.array([2, 4], type=pa.duration("ms")))

    # Explicit int64 and duration arrow types must not mix, in either order
    for paths in ([duration_path, int64_path], [int64_path, duration_path]):
        with pytest.raises(RuntimeError, match="same schema"):
            plc.io.parquet_metadata.read_parquet_column_chunk_bounds(
                read_footers(paths), columns=["d"]
            )


@pytest.mark.parametrize("mismatched", [False, True])
def test_read_parquet_arrow_schema_duration_mismatch(tmp_path, mismatched):
    def write(name, dtype, *, store_schema=True):
        path = tmp_path / f"{name}.parquet"
        write_table(
            pa.table({"d": pa.array([1, 2], type=dtype)}),
            path,
            store_schema=store_schema,
        )
        return path

    def read(paths, *, use_arrow_schema=True):
        builder = plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([str(p) for p in paths])
        ).use_arrow_schema(use_arrow_schema)
        if mismatched:
            builder = builder.allow_mismatched_pq_schemas(True)
        options = builder.build()
        if mismatched:
            options.set_column_names(["d"])
        return plc.io.parquet.read_parquet(options).tbl.columns()[0].to_arrow()

    ms = write("ms", pa.duration("ms"))
    error, match = (
        (ValueError, "mismatching data type or schema")
        if mismatched
        else (RuntimeError, "same schema")
    )
    # Explicit arrow types must match in either order, but only if in use
    for other in (write("us", pa.duration("us")), write("int64", pa.int64())):
        for paths in ([ms, other], [other, ms]):
            with pytest.raises(error, match=match):
                read(paths)
            assert read(paths, use_arrow_schema=False).equals(
                pa.array([1, 2, 1, 2])
            )

    # Sources without an arrow:schema follow the zeroth source's arrow types
    no_schema = write("no_schema", pa.int64(), store_schema=False)
    assert read([ms, no_schema]).equals(
        pa.array([1, 2, 1, 2], type=pa.duration("ms"))
    )


@pytest.mark.parametrize("mismatched", [False, True])
@pytest.mark.parametrize("units", [("ms", "us"), ("us", "ns"), ("ns", "ms")])
def test_read_parquet_timestamp_units(tmp_path, units, mismatched):
    # Naive timestamps have only a logical type, which differs in unit
    paths = [tmp_path / f"{unit}.parquet" for unit in units]
    for path, unit in zip(paths, units, strict=True):
        write_table(pa.table({"t": pa.array([1], pa.timestamp(unit))}), path)
    error, match = (
        (ValueError, "mismatching data type or schema")
        if mismatched
        else (RuntimeError, "same schema")
    )
    for order in (paths, paths[::-1]):
        options = (
            plc.io.parquet.ParquetReaderOptions.builder(
                plc.io.SourceInfo(order)
            )
            .allow_mismatched_pq_schemas(mismatched)
            .build()
        )
        options.set_column_names(["t"])
        with pytest.raises(error, match=match):
            plc.io.parquet.read_parquet(options)


# INT64 columns written with each non-dictionary encoding, then INT96
@pytest.mark.parametrize(
    "encoding",
    [
        plc.io.types.ColumnEncoding.PLAIN,
        plc.io.types.ColumnEncoding.BYTE_STREAM_SPLIT,
        plc.io.types.ColumnEncoding.DELTA_BINARY_PACKED,
        None,  # INT96
    ],
)
@pytest.mark.parametrize(
    "policy",
    [
        None,
        plc.io.types.OverflowPolicy.WRAP,
        plc.io.types.OverflowPolicy.SATURATE,
        plc.io.types.OverflowPolicy.THROW,
    ],
)
def test_read_parquet_timestamp_overflow_policy(encoding, policy):
    # Year 3000 in milliseconds overflows when scaled to nanoseconds
    far_future_ms = 32_503_680_000_000
    values = [1, far_future_ms, -far_future_ms]
    int64 = plc.DataType(plc.types.TypeId.INT64)
    ms = plc.DataType(plc.types.TypeId.TIMESTAMP_MILLISECONDS)
    ns = plc.DataType(plc.types.TypeId.TIMESTAMP_NANOSECONDS)
    table = plc.Table(
        [plc.unary.bit_cast(plc.Column.from_iterable_of_py(values, int64), ms)]
    )
    metadata = plc.io.types.TableInputMetadata(table)
    if encoding is None:
        metadata.column_metadata[0].set_int96_timestamps(True)
    else:
        metadata.column_metadata[0].set_encoding(encoding)
    buf = io.BytesIO()
    plc.io.parquet.write_parquet(
        plc.io.parquet.ParquetWriterOptions.builder(
            plc.io.SinkInfo([buf]), table
        )
        .metadata(metadata)
        .dictionary_policy(plc.io.types.DictionaryPolicy.NEVER)
        .build()
    )

    builder = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([buf])
    ).timestamp_type(ns)
    if policy is not None:
        builder = builder.timestamp_overflow_policy(policy)
    options = builder.build()
    if policy is None:
        assert (
            options.get_timestamp_overflow_policy()
            == plc.io.types.OverflowPolicy.WRAP
        )

    if policy == plc.io.types.OverflowPolicy.THROW:
        with pytest.raises(RuntimeError, match="0x4000"):
            plc.io.parquet.read_parquet(options)
        return
    if policy == plc.io.types.OverflowPolicy.SATURATE:
        expected = [10**6, 2**63 - 1, -(2**63)]
    else:
        expected = [(v * 10**6 + 2**63) % 2**64 - 2**63 for v in values]
    result = plc.io.parquet.read_parquet(options).tbl.columns()[0]
    assert plc.unary.bit_cast(result, int64).to_pylist() == expected


def test_read_parquet_timestamp_upscale():
    ms = plc.DataType(plc.types.TypeId.TIMESTAMP_MILLISECONDS)
    us = plc.DataType(plc.types.TypeId.TIMESTAMP_MICROSECONDS)
    int64 = plc.DataType(plc.types.TypeId.INT64)
    column = plc.unary.bit_cast(
        plc.Column.from_iterable_of_py([1234], int64), ms
    )
    buf = io.BytesIO()
    plc.io.parquet.write_parquet(
        plc.io.parquet.ParquetWriterOptions.builder(
            plc.io.SinkInfo([buf]), plc.Table([column])
        ).build()
    )
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(plc.io.SourceInfo([buf]))
        .timestamp_type(us)
        .timestamp_overflow_policy(plc.io.types.OverflowPolicy.THROW)
        .build()
    )
    result = plc.io.parquet.read_parquet(options).tbl.columns()[0]
    assert plc.unary.bit_cast(result, int64).to_pylist() == [1234000]


def test_read_parquet_timestamp_overflow_large_column():
    # The overflowing value is in the second warp of the decode block, not the
    # first, and more values remain after the first batch so that the loop
    # guard is evaluated again
    values = list(range(1024))
    values[32] = (2**63 - 1) // 1000 + 1
    int64 = plc.DataType(plc.types.TypeId.INT64)
    ms = plc.DataType(plc.types.TypeId.TIMESTAMP_MILLISECONDS)
    us = plc.DataType(plc.types.TypeId.TIMESTAMP_MICROSECONDS)
    table = plc.Table(
        [plc.unary.bit_cast(plc.Column.from_iterable_of_py(values, int64), ms)]
    )
    metadata = plc.io.types.TableInputMetadata(table)
    metadata.column_metadata[0].set_encoding(
        plc.io.types.ColumnEncoding.BYTE_STREAM_SPLIT
    )
    buf = io.BytesIO()
    plc.io.parquet.write_parquet(
        plc.io.parquet.ParquetWriterOptions.builder(
            plc.io.SinkInfo([buf]), table
        )
        .metadata(metadata)
        .dictionary_policy(plc.io.types.DictionaryPolicy.NEVER)
        .build()
    )
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(plc.io.SourceInfo([buf]))
        .timestamp_type(us)
        .timestamp_overflow_policy(plc.io.types.OverflowPolicy.THROW)
        .build()
    )
    with pytest.raises(RuntimeError, match="0x4000"):
        plc.io.parquet.read_parquet(options)


@pytest.mark.parametrize("mismatched", [False, True])
def test_read_parquet_converted_type(tmp_path, mismatched):
    # UTC timestamps also get the deprecated converted type, naive ones do not
    paths = [tmp_path / "utc.parquet", tmp_path / "naive.parquet"]
    for path, tz in zip(paths, ("UTC", None), strict=True):
        write_table(
            pa.table({"t": pa.array([1], pa.timestamp("us", tz))}), path
        )
    for order in (paths, paths[::-1]):
        options = (
            plc.io.parquet.ParquetReaderOptions.builder(
                plc.io.SourceInfo(order)
            )
            .allow_mismatched_pq_schemas(mismatched)
            .build()
        )
        options.set_column_names(["t"])
        assert plc.io.parquet.read_parquet(options).tbl.num_rows() == 2


def test_file_metadata_schema_element_nesting() -> None:
    schema = pa.schema(
        [
            pa.field("a", pa.int64()),
            pa.field("s", pa.struct([pa.field("x", pa.int64())])),
            pa.field("l", pa.list_(pa.int32())),
            pa.field("r", pa.int32(), nullable=False),
        ]
    )
    table = pa.table(
        [
            pa.array([1, None, 3], type=pa.int64()),
            pa.array([{"x": 1}, {"x": 2}, None], type=schema.field("s").type),
            pa.array([[1], [], None], type=schema.field("l").type),
            pa.array([1, 2, 3], type=pa.int32()),
        ],
        schema=schema,
    )
    sink = io.BytesIO()
    write_table(table, sink)
    sink.seek(0)

    elements = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([sink])
    )[0].schema

    FieldRepetitionType = plc.io.parquet_metadata.FieldRepetitionType
    result = [
        (
            element.name,
            element.repetition_type,
            element.max_definition_level,
            element.max_repetition_level,
            element.parent_idx,
            element.children_idx,
            element.is_stub(),
            element.is_struct(),
            element.is_one_level_list(elements[element.parent_idx]),
            element.output_as_byte_array,
            element.arrow_type,
        )
        for element in elements
    ]
    assert result == [
        (
            "schema",
            FieldRepetitionType.REQUIRED,
            0,
            0,
            0,
            [1, 2, 4, 7],
            False,
            True,
            False,
            False,
            None,
        ),
        (
            "a",
            FieldRepetitionType.OPTIONAL,
            1,
            0,
            0,
            [],
            False,
            False,
            False,
            False,
            None,
        ),
        (
            "s",
            FieldRepetitionType.OPTIONAL,
            1,
            0,
            0,
            [3],
            False,
            True,
            False,
            False,
            None,
        ),
        (
            "x",
            FieldRepetitionType.OPTIONAL,
            2,
            0,
            2,
            [],
            False,
            False,
            False,
            False,
            None,
        ),
        (
            "l",
            FieldRepetitionType.OPTIONAL,
            1,
            0,
            0,
            [5],
            False,
            True,
            False,
            False,
            None,
        ),
        (
            "list",
            FieldRepetitionType.REPEATED,
            2,
            1,
            4,
            [6],
            True,
            False,
            False,
            False,
            None,
        ),
        (
            "element",
            FieldRepetitionType.OPTIONAL,
            3,
            1,
            5,
            [],
            False,
            False,
            False,
            False,
            None,
        ),
        (
            "r",
            FieldRepetitionType.REQUIRED,
            0,
            0,
            0,
            [],
            False,
            False,
            False,
            False,
            None,
        ),
    ]


def test_file_metadata_schema_element_arrow_type() -> None:
    table = pa.table(
        {
            "d": pa.array([1, 2, 3], type=pa.duration("ms")),
            "i": pa.array([1, 2, 3], type=pa.int32()),
        }
    )
    sink = io.BytesIO()
    write_table(table, sink, store_schema=True)
    sink.seek(0)
    footer, _ = _extract_footer_bytes_with_suffix(sink.getvalue())

    from_footers = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo([sink])
    )[0]
    from_bytes = plc.io.parquet_metadata.FileMetaData.from_bytes(footer)

    expected = [None, plc.TypeId.DURATION_MILLISECONDS, None]
    assert [element.arrow_type for element in from_footers.schema] == expected
    assert [element.arrow_type for element in from_bytes.schema] == expected


def test_file_metadata_schema_without_field_ids() -> None:
    tables = [
        pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}),
        pa.table({"c": [4, 5]}),
    ]
    sinks = []
    for table in tables:
        sink = io.BytesIO()
        write_table(table, sink)
        sink.seek(0)
        sinks.append(sink)

    file_metadatas = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.SourceInfo(sinks)
    )

    for metadata, table in zip(file_metadatas, tables, strict=True):
        assert metadata.num_rows == table.num_rows
        assert [element.name for element in metadata.schema] == [
            "schema",
            *table.column_names,
        ]
        assert all(element.field_id is None for element in metadata.schema)


def test_file_metadata_row_group_sorting_columns(tmp_path) -> None:
    table = pa.table({"a": list(range(50)), "b": [x * 10 for x in range(50)]})
    sorting_columns = pq.SortingColumn.from_ordering(
        table.schema, [("a", "ascending")]
    )

    parquet_path = tmp_path / "sorted.parquet"
    write_table(
        table, parquet_path, row_group_size=25, sorting_columns=sorting_columns
    )

    parquet_file = pq.ParquetFile(parquet_path)
    source_info = plc.io.SourceInfo([parquet_path])
    file_metadata = plc.io.parquet_metadata.read_parquet_footers(source_info)[
        0
    ]

    for rg_idx, row_group in enumerate(file_metadata.row_groups):
        pa_sorting_columns = parquet_file.metadata.row_group(
            rg_idx
        ).sorting_columns
        assert pa_sorting_columns is not None
        assert row_group.sorting_columns is not None
        assert len(row_group.sorting_columns) == len(pa_sorting_columns)

        for sorting_column, pa_sorting_column in zip(
            row_group.sorting_columns, pa_sorting_columns, strict=True
        ):
            assert sorting_column.column_idx == pa_sorting_column.column_index
            assert sorting_column.descending == pa_sorting_column.descending
            assert sorting_column.nulls_first == pa_sorting_column.nulls_first


def test_file_metadata_columnchunk_metadata() -> None:
    table = pa.table(
        {
            "a": list(range(100)),
            "b": [x * 10 for x in range(100)],
        }
    )
    sink = io.BytesIO()
    write_table(table, sink, row_group_size=25)
    sink.seek(0)
    parquet_file = pq.ParquetFile(sink)
    sink.seek(0)

    source_info = plc.io.SourceInfo([sink])
    file_metadata = plc.io.parquet_metadata.read_parquet_footers(source_info)[
        0
    ]

    result = file_metadata.columnchunk_metadata
    assert set(result) == {"a", "b"}

    expected: dict[str, list[int]] = {"a": [], "b": []}
    for rg_idx in range(parquet_file.metadata.num_row_groups):
        pa_row_group = parquet_file.metadata.row_group(rg_idx)
        for col_idx in range(pa_row_group.num_columns):
            pa_col = pa_row_group.column(col_idx)
            expected[pa_col.path_in_schema].append(
                pa_col.total_uncompressed_size
            )

    for name, sizes in expected.items():
        assert result[name] == sizes


# TODO: Test these options
# list row_groups = None,
# ^^^ This one is not tested since it's not in pyarrow/pandas, deprecate?
# bool convert_strings_to_categories = False,
# bool use_pandas_metadata = True


@pytest.mark.parametrize("stream", [None, Stream()])
@pytest.mark.parametrize("write_v2_headers", [True, False])
@pytest.mark.parametrize("utc_timestamps", [True, False])
@pytest.mark.parametrize("write_arrow_schema", [True, False])
@pytest.mark.parametrize(
    "partitions",
    [None, [plc.io.types.PartitionInfo(0, 10)]],
)
@pytest.mark.parametrize("column_chunks_file_paths", [None, ["tmp.parquet"]])
@pytest.mark.parametrize("row_group_size_bytes", [None, 1024])
@pytest.mark.parametrize("row_group_size_rows", [None, 1])
@pytest.mark.parametrize("max_page_size_bytes", [None, 1024])
@pytest.mark.parametrize("max_page_size_rows", [None, 1])
@pytest.mark.parametrize("max_dictionary_size", [None, 100])
def test_write_parquet(
    table_data,
    write_v2_headers,
    utc_timestamps,
    write_arrow_schema,
    partitions,
    column_chunks_file_paths,
    row_group_size_bytes,
    row_group_size_rows,
    max_page_size_bytes,
    max_page_size_rows,
    max_dictionary_size,
    stream,
):
    _, pa_table = table_data
    if len(pa_table) == 0 and partitions is not None:
        pytest.skip("https://github.com/NVIDIA/cudf/issues/17361")
    plc_table = plc.Table.from_arrow(pa_table)
    table_meta = plc.io.types.TableInputMetadata(plc_table)
    sink = plc.io.SinkInfo([io.BytesIO()])
    user_data = [{"foo": "{'bar': 'baz'}"}]
    compression = plc.io.types.CompressionType.SNAPPY
    stats_level = plc.io.types.StatisticsFreq.STATISTICS_COLUMN
    dictionary_policy = plc.io.types.DictionaryPolicy.ADAPTIVE
    options = (
        plc.io.parquet.ParquetWriterOptions.builder(sink, plc_table)
        .metadata(table_meta)
        .key_value_metadata(user_data)
        .compression(compression)
        .stats_level(stats_level)
        .write_v2_headers(write_v2_headers)
        .dictionary_policy(dictionary_policy)
        .utc_timestamps(utc_timestamps)
        .write_arrow_schema(write_arrow_schema)
        .build()
    )
    if partitions is not None:
        options.set_partitions(partitions)
    if column_chunks_file_paths is not None:
        options.set_column_chunks_file_paths(column_chunks_file_paths)
    if row_group_size_bytes is not None:
        options.set_row_group_size_bytes(row_group_size_bytes)
    if row_group_size_rows is not None:
        options.set_row_group_size_rows(row_group_size_rows)
    if max_page_size_bytes is not None:
        options.set_max_page_size_bytes(max_page_size_bytes)
    if max_page_size_rows is not None:
        options.set_max_page_size_rows(max_page_size_rows)
    if max_dictionary_size is not None:
        options.set_max_dictionary_size(max_dictionary_size)

    result = plc.io.parquet.write_parquet(options, stream)

    synchronize_stream(stream)

    assert isinstance(result, memoryview)


@pytest.mark.parametrize("utc_timestamps", [True, False])
def test_chunked_parquet_writer_utc_timestamps(utc_timestamps):
    pa_table = pa.table(
        {"ts": pa.array([0, 1_000_000, None], type=pa.timestamp("us"))}
    )
    plc_table = plc.Table.from_arrow(pa_table)
    table_meta = plc.io.types.TableInputMetadata(plc_table)
    table_meta.column_metadata[0].set_name("ts")
    buf = io.BytesIO()
    options = (
        plc.io.parquet.ChunkedParquetWriterOptions.builder(
            plc.io.SinkInfo([buf])
        )
        .metadata(table_meta)
        .utc_timestamps(utc_timestamps)
        .build()
    )
    writer = plc.io.parquet.ChunkedParquetWriter.from_options(options)
    writer.write(plc_table)
    writer.write(plc_table)
    writer.close([])

    logical_type = json.loads(
        pq.ParquetFile(buf).schema.column(0).logical_type.to_json()
    )
    assert logical_type["isAdjustedToUTC"] is utc_timestamps


# cupy allocates on its own stream, so this cannot honor the injected default
# stream used by the stream-validation test pass.
@pytest.mark.uses_custom_stream
def test_write_large_list_row_group():
    import cupy as cp

    # 524.3k list<float32>[1024] rows exceed 2 GiB plain data. The writer must retain the correct
    # plain-data size for dictionary selection.
    rows = 524_300
    embedding_dim = 1024
    values = cp.zeros((rows, embedding_dim), dtype=cp.float32)
    table = plc.Table(
        [plc.Column.from_cuda_array_interface(values)],
        num_rows=rows,
    )
    metadata = plc.io.types.TableInputMetadata(table)
    sink = plc.io.SinkInfo([io.BytesIO()])
    options = (
        plc.io.parquet.ParquetWriterOptions.builder(sink, table)
        .metadata(metadata)
        .build()
    )

    result = plc.io.parquet.write_parquet(options)
    parquet_file = pq.ParquetFile(io.BytesIO(result))

    assert parquet_file.metadata.num_rows == rows
    assert parquet_file.metadata.num_row_groups == 1


@pytest.mark.parametrize("use_jit_filter", [False, True])
@pytest.mark.parametrize(
    "pa_filter,plc_filter",
    [
        (
            pc.field("col_int64") >= 10,
            Operation(
                ASTOperator.GREATER_EQUAL,
                ColumnNameReference("col_int64"),
                Literal(plc.Scalar.from_arrow(pa.scalar(10, type=pa.int64()))),
            ),
        ),
        (
            pc.field("col_str") == "foo",
            Operation(
                ASTOperator.EQUAL,
                Literal(
                    plc.Scalar.from_arrow(pa.scalar("foo", type=pa.string()))
                ),
                ColumnNameReference("col_str"),
            ),
        ),
    ],
)
def test_read_parquet_filters_jit(
    binary_source_or_sink,
    pa_filter,
    plc_filter,
    use_jit_filter,
):
    pa_table = pa.table(
        {
            "col_int64": pa.array([6, 0, 2, 2], type=pa.int64()),
            "col_str": pa.array(
                ["bar", "foo", "baz", "foo"], type=pa.string()
            ),
        }
    )

    source = make_source(
        binary_source_or_sink, pa_table, **_COMMON_PARQUET_SOURCE_KWARGS
    )

    options = (
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([source])
        )
        .use_jit_filter(use_jit_filter)
        .build()
    )
    options.set_filter(plc_filter)

    assert options.is_enabled_use_jit_filter() is use_jit_filter

    got = plc.io.parquet.read_parquet(options)
    expect = read_table(source, filters=pa_filter)

    assert_table_and_meta_eq(
        expect,
        got,
        check_field_nullability=False,
    )


@pytest.fixture
def source_index_sources(tmp_path) -> list[os.PathLike[str]]:
    """Two parquet sources with differing row counts."""
    path_0 = tmp_path / "part-0.parquet"
    path_1 = tmp_path / "part-1.parquet"
    write_table(pa.table({"a": pa.array([1, 2, 3], type=pa.int64())}), path_0)
    write_table(pa.table({"a": pa.array([4, 5], type=pa.int64())}), path_1)
    return [path_0, path_1]


def test_read_parquet_prepend_source_index_column_default(
    source_index_sources,
) -> None:
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo(source_index_sources)
    ).build()

    assert options.is_enabled_prepend_source_index_column() is False

    expect = pa.table({"a": pa.array([1, 2, 3, 4, 5], type=pa.int64())})
    assert_table_and_meta_eq(
        expect,
        plc.io.parquet.read_parquet(options),
        check_field_nullability=False,
    )


@pytest.mark.parametrize("use_builder", [False, True])
def test_read_parquet_prepend_source_index_column(
    source_index_sources, use_builder
) -> None:
    builder = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo(source_index_sources)
    )
    if use_builder:
        options = builder.prepend_source_index_column(True).build()
    else:
        options = builder.build()
        options.enable_prepend_source_index_column(True)

    assert options.is_enabled_prepend_source_index_column() is True

    expect = pa.table(
        {
            "source_index": pa.array([0, 0, 0, 1, 1], type=pa.int32()),
            "a": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
        }
    )
    assert_table_and_meta_eq(
        expect,
        plc.io.parquet.read_parquet(options),
        check_field_nullability=False,
    )


def test_read_parquet_prepend_source_index_column_with_filter(
    source_index_sources,
) -> None:
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo(source_index_sources)
        )
        .prepend_source_index_column(True)
        .build()
    )
    plc_filter = Operation(
        ASTOperator.GREATER,
        ColumnNameReference("a"),
        Literal(plc.Scalar.from_arrow(pa.scalar(2, type=pa.int64()))),
    )
    options.set_filter(plc_filter)

    expect = pa.table(
        {
            "source_index": pa.array([0, 1, 1], type=pa.int32()),
            "a": pa.array([3, 4, 5], type=pa.int64()),
        }
    )
    assert_table_and_meta_eq(
        expect,
        plc.io.parquet.read_parquet(options),
        check_field_nullability=False,
    )


@pytest.mark.parametrize("use_builder", [True, False])
def test_read_parquet_dict32_encoded_columns_empty_selects_all(
    tmp_path, use_builder
):
    path = tmp_path / "strings.parquet"
    pq.write_table(
        pa.table({"a": ["x", None, "y", "x"], "b": [1, 2, 3, 4]}), path
    )
    builder = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([str(path)])
    )
    if use_builder:
        options = builder.dict32_encoded_columns([]).build()
    else:
        options = builder.build()
        options.set_dict32_encoded_columns([])

    result = plc.io.parquet.read_parquet(options)

    assert options.get_dict32_encoded_columns() == []
    strings, ints = result.tbl.columns()
    assert strings.type().id() == plc.TypeId.DICTIONARY32
    assert ints.type().id() == plc.TypeId.INT64
    assert strings.to_arrow().dictionary_decode().to_pylist() == [
        "x",
        None,
        "y",
        "x",
    ]


@pytest.fixture
def dictionary32_source(tmp_path) -> os.PathLike[str]:
    path = tmp_path / "dictionary32.parquet"
    write_table(
        pa.table(
            {
                "key": pa.array([0, 1, 2, 3], type=pa.int64()),
                "a": pa.array(["x", "y", None, "x"]),
                "b": pa.array(["bar", "foo", "foo", None]),
            }
        ),
        path,
    )
    return path


@pytest.mark.parametrize("use_builder", [False, True])
def test_read_parquet_dict32_encoded_columns(
    dictionary32_source, use_builder
) -> None:
    builder = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([dictionary32_source])
    )
    if use_builder:
        options = builder.dict32_encoded_columns(["b", "missing"]).build()
    else:
        options = builder.build()
        assert options.get_dict32_encoded_columns() is None
        options.set_dict32_encoded_columns(["b", "missing"])

    assert options.get_dict32_encoded_columns() == ["b", "missing"]

    expect = read_table(dictionary32_source)
    expect = expect.set_column(
        2, "b", expect["b"].cast(pa.dictionary(pa.int32(), pa.string()))
    )
    assert_table_and_meta_eq(
        expect,
        plc.io.parquet.read_parquet(options),
        check_field_nullability=False,
    )


def test_read_parquet_dict32_encoded_columns_missing_raises(
    dictionary32_source,
) -> None:
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([dictionary32_source])
        )
        .dict32_encoded_columns(["b", "missing"])
        .ignore_missing_columns(False)
        .build()
    )
    with pytest.raises(ValueError, match="missing"):
        plc.io.parquet.read_parquet(options)


def test_read_parquet_dict32_encoded_columns_non_string_raises(
    dictionary32_source,
) -> None:
    options = plc.io.parquet.ParquetReaderOptions.builder(
        plc.io.SourceInfo([dictionary32_source])
    ).build()
    with pytest.raises(TypeError, match="must be strings"):
        options.set_dict32_encoded_columns([1])
    options.set_dict32_encoded_columns(["key"])
    with pytest.raises(TypeError, match="DICTIONARY32"):
        plc.io.parquet.read_parquet(options)


@pytest.mark.parametrize("case_sensitive", [True, False])
@pytest.mark.parametrize(
    "columns,dict32,ignore_missing,expect",
    [
        (["s.a"], ["a"], True, None),
        (None, ["s.a"], False, ValueError),
        (None, ["s"], True, TypeError),
    ],
)
def test_read_parquet_dict32_encoded_columns_nested(
    tmp_path, case_sensitive, columns, dict32, ignore_missing, expect
) -> None:
    # Only top-level columns match, by name and not by nested path
    path = tmp_path / "nested.parquet"
    pq.write_table(pa.table({"s": [{"a": "x"}, {"a": "y"}]}), path)
    builder = (
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([str(path)])
        )
        .case_sensitive_names(case_sensitive)
        .ignore_missing_columns(ignore_missing)
        .dict32_encoded_columns(dict32)
    )
    if columns is not None:
        builder = builder.column_names(columns)
    options = builder.build()
    if expect is None:
        (col,) = plc.io.parquet.read_parquet(options).tbl.columns()
        assert col.type().id() == plc.TypeId.STRUCT
        assert col.child(0).type().id() == plc.TypeId.STRING
    else:
        with pytest.raises(expect):
            plc.io.parquet.read_parquet(options)


@pytest.mark.parametrize(
    "decimal_width,pa_decimal",
    [
        (plc.TypeId.DECIMAL64, pa.decimal64(18, 2)),
        (plc.TypeId.DECIMAL128, pa.decimal128(38, 2)),
    ],
)
def test_read_parquet_nested_decimal_width(
    tmp_path, decimal_width, pa_decimal
):
    def make_table(dec):
        values = [decimal.Decimal("1.00"), None, decimal.Decimal("3.00")]
        structs = [{"a": v} for v in values]
        struct_type = pa.struct([("a", dec)])
        return pa.table(
            {
                "list": pa.array([values, [], values], pa.list_(dec)),
                "struct": pa.array(structs, struct_type),
                "list_struct": pa.array(
                    [structs, [], structs], pa.list_(struct_type)
                ),
            }
        )

    # Precision 5 decimals are read as DECIMAL32 unless cast
    path = tmp_path / "cast_decimals.parquet"
    write_table(make_table(pa.decimal128(5, 2)), path)
    options = (
        plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([str(path)])
        )
        .decimal_width(decimal_width)
        .build()
    )
    assert_table_and_meta_eq(
        make_table(pa_decimal),
        plc.io.parquet.read_parquet(options),
        check_field_nullability=False,
    )
