/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import ai.rapids.cudf.ast.CompiledExpression;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Experimental Parquet hybrid-scan reader.
 *
 * <p>This class is the Java binding for
 * {@code cudf::io::parquet::experimental::hybrid_scan_reader}. It is designed for highly
 * selective filter expressions over Parquet files and exposes the multi-step pipeline that
 * the C++ reader uses internally:
 * <ol>
 *   <li>Read the Parquet footer (and optional page index) to drive row-group / page-level
 *       pruning.</li>
 *   <li>Filter the row groups using statistics, bloom filters, and dictionary pages.</li>
 *   <li>Materialize the <em>filter</em> columns; the reader builds an initial row mask
 *       (all true or seeded from page index stats when page-level pruning is enabled)
 *       and then mutates it down to only the rows that survive the AST filter.</li>
 *   <li>Materialize the <em>payload</em> columns using the surviving row mask.</li>
 * </ol>
 *
 * <p>A two-step convenience flow is provided for selective filters
 * ({@link #materializeFilterColumns(int[], DeviceMemoryBuffer[], boolean)} then
 * {@link #materializePayloadColumns(int[], DeviceMemoryBuffer[], ColumnVector, boolean)}),
 * and a one-shot {@link #materializeAllColumns(int[], DeviceMemoryBuffer[])} is provided
 * for small files or broad filters.
 *
 * <p>Chunked / streaming materialization is also supported via the
 * {@code setupChunkingFor*} + {@code materialize*Chunk} family of methods, mirroring the C++
 * chunked reader pipeline.
 *
 * <p>The filter and payload materialization paths accept a boolean that toggles
 * page-level pruning: skips decode of pages the filter (or row mask) proves empty. Enable when the
 * workload prunes many pages. Pruning requirements for the two column materializations differ:
 * <ul>
 *   <li>With page-level pruning enabled, filter columns require
 *       {@link #setupPageIndex(HostMemoryBuffer)} to seed the row mask from page-index
 *       statistics.</li>
 *   <li>Once a row mask exists, filter and payload columns use page row boundaries from the
 *       {@code OffsetIndex} when available, otherwise from decoded page headers.</li>
 * </ul>
 *
 * <p>The reader is created with no filter expression installed. Filter-related APIs
 * behave as though nothing has been filtered out unless a filter is first supplied via
 * {@link #setFilter(CompiledExpression)}.
 *
 * <p>The APIs in this file are experimental and subject to change.
 */
@Experimental
public class HybridScanReader implements AutoCloseable {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  /** Column selection used when constructing row-group passes. */
  public enum ReadColumnsMode {
    /** Only the filter columns. */
    FILTER_COLUMNS(0),
    /** Only the payload columns. */
    PAYLOAD_COLUMNS(1),
    /** All selected columns. */
    ALL_COLUMNS(2);

    private final int nativeId;

    ReadColumnsMode(int nativeId) {
      this.nativeId = nativeId;
    }
  }

  /**
   * A materialized {@link Table} and the names of its columns, in the same order. The table is
   * owned by this object; close via try-with-resources to release it.
   */
  public static final class TableWithColumnNames implements AutoCloseable {
    private final Table table;
    private final String[] columnNames;
    private boolean closed = false;

    TableWithColumnNames(Table table, String[] columnNames) {
      this.table = table;
      this.columnNames = columnNames;
    }

    /** @return the materialized table. */
    public Table table() { return table; }

    /** @return the names of the columns of {@link #table()}, in the same order. */
    public String[] columnNames() { return columnNames; }

    @Override
    public synchronized void close() {
      if (closed) return;
      try { table.close(); } finally { closed = true; }
    }
  }

  /**
   * The result of a combined row-mask-build + filter-column-materialization call.
   *
   * <p>Both the filter {@link TableWithColumnNames} and the mutated row {@link ColumnVector}
   * mask are owned by this object. Close via try-with-resources to release both.
   */
  public static final class FilterMaterializationResult implements AutoCloseable {
    private final TableWithColumnNames tableWithColumnNames;
    private final ColumnVector rowMask;
    private boolean closed = false;

    FilterMaterializationResult(TableWithColumnNames tableWithColumnNames,
                                ColumnVector rowMask) {
      this.tableWithColumnNames = tableWithColumnNames;
      this.rowMask = rowMask;
    }

    /** @return the materialized filter column table with its column names. */
    public TableWithColumnNames tableWithColumnNames() { return tableWithColumnNames; }

    /** @return the (mutated) row mask after the filter expression was applied. */
    public ColumnVector rowMask() { return rowMask; }

    @Override
    public synchronized void close() {
      if (closed) return;
      try { tableWithColumnNames.close(); } finally {
        try { rowMask.close(); } finally { closed = true; }
      }
    }
  }

  private static final Logger log = LoggerFactory.getLogger(HybridScanReader.class);

  /**
   * Subclasses {@link MemoryCleaner.Cleaner} (the standard cudf-java pattern for native-backed
   * resources) so the native reader is destroyed exactly once on {@link #close()} and is
   * reported as a leak if reclaimed by the garbage collector without being closed.
   */
  private static final class HybridScanReaderCleaner extends MemoryCleaner.Cleaner {
    private long nativeHandle;

    HybridScanReaderCleaner(long nativeHandle) {
      this.nativeHandle = nativeHandle;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      long origAddress = nativeHandle;
      boolean neededCleanup = nativeHandle != 0;
      if (neededCleanup) {
        try {
          destroy(nativeHandle);
        } finally {
          nativeHandle = 0;
        }
        if (logErrorIfNotClean) {
          log.error("A HYBRID SCAN READER WAS LEAKED (ID: {} {})", id,
              Long.toHexString(origAddress));
        }
      }
      return neededCleanup;
    }

    @Override
    public boolean isClean() {
      return nativeHandle == 0;
    }
  }

  private final HybridScanReaderCleaner cleaner;

  private CompiledExpression filter = null;
  private boolean isClosed = false;

  /**
   * Create a hybrid scan reader from the bytes of a Parquet file footer.
   *
   * <p>The {@code footerBuffer} can be obtained by reading the last few bytes of a Parquet
   * file. See the {@code hybrid_scan_io} example for a helper that does exactly that.
   *
   * <p>The reader is created with no filter expression installed. Filter-related APIs
   * (e.g. {@link #filterRowGroupsWithStats(int[])},
   * {@link #materializeFilterColumns(int[], DeviceMemoryBuffer[], boolean)}) behave as
   * though nothing has been filtered out unless a filter is first supplied via
   * {@link #setFilter(CompiledExpression)}.
   *
   * @param footerBuffer host-resident footer bytes (must remain valid until this constructor
   *                     returns; the JNI reads the bytes synchronously)
   * @param opts         Parquet reader options. {@link ParquetOptions#DEFAULT} by default.
   *                     {@link ParquetOptions.Builder#withDict32EncodedColumns(String...)} is
   *                     not supported because the hybrid scan pipeline cannot honor it.
   * @throws IllegalArgumentException if {@code opts} requests dictionary output columns.
   */
  public HybridScanReader(HostMemoryBuffer footerBuffer, ParquetOptions opts) {
    if (footerBuffer == null) {
      throw new IllegalArgumentException("footerBuffer must not be null");
    }
    if (opts == null) {
      opts = ParquetOptions.DEFAULT;
    }
    rejectDict32EncodedColumns(opts);
    String[] columnNames = opts.getIncludeColumnNames();
    boolean[] readBinaryAsString = opts.getReadBinaryAsString();
    DType timeUnit = opts.timeUnit();
    long handle = createFromFooter(
        footerBuffer.getAddress(),
        footerBuffer.getLength(),
        columnNames,
        readBinaryAsString,
        timeUnit.getTypeId().getNativeId());
    this.cleaner = new HybridScanReaderCleaner(handle);
    MemoryCleaner.register(this, cleaner);
    cleaner.addRef();
  }

  /**
   * Create a hybrid scan reader from an already parsed Parquet file footer.
   *
   * <p>The reader shares the parsed footer with {@code metadata} rather than parsing it again,
   * and keeps it alive on its own, so {@code metadata} may be closed before this reader.
   * Otherwise behaves as {@link #HybridScanReader(HostMemoryBuffer, ParquetOptions)}.
   * See {@link HybridScanMetadata} for thread safety when sharing it across readers.
   *
   * @param metadata the parsed footer
   * @param opts     Parquet reader options. {@link ParquetOptions#DEFAULT} by default.
   *                 {@link ParquetOptions.Builder#withDict32EncodedColumns(String...)} is not
   *                 supported because the hybrid scan pipeline cannot honor it.
   * @throws IllegalArgumentException if {@code opts} requests dictionary output columns.
   */
  public HybridScanReader(HybridScanMetadata metadata, ParquetOptions opts) {
    if (metadata == null) {
      throw new IllegalArgumentException("metadata must not be null");
    }
    if (opts == null) {
      opts = ParquetOptions.DEFAULT;
    }
    rejectDict32EncodedColumns(opts);
    long handle = createFromMetadata(
        metadata.getNativeHandle(),
        opts.getIncludeColumnNames(),
        opts.getReadBinaryAsString(),
        opts.timeUnit().getTypeId().getNativeId());
    this.cleaner = new HybridScanReaderCleaner(handle);
    MemoryCleaner.register(this, cleaner);
    cleaner.addRef();
  }

  private static void rejectDict32EncodedColumns(ParquetOptions opts) {
    if (opts.getDict32EncodedColumns() != null) {
      throw new IllegalArgumentException(
          "dict32EncodedColumns is not supported by the hybrid scan reader");
    }
  }

  /**
   * Install or replace the filter expression used by all subsequent filter-related APIs on
   * this reader; pass {@code null} to clear. Cheap to call, so callers can sweep the same
   * file with several candidate predicates in a loop.
   *
   * <p>The caller retains ownership of any previously installed {@code CompiledExpression}
   * and must close it themselves — this method replaces this reader's strong reference only.
   *
   * @param filter the new filter expression, or {@code null} to clear
   */
  public void setFilter(CompiledExpression filter) {
    assertNotClosed();
    long filterHandle = 0;
    if (filter != null) {
      filterHandle = filter.getNativeHandle();
      if (filterHandle == 0) {
        throw new IllegalStateException("filter is closed");
      }
    }
    setFilter(cleaner.nativeHandle, filterHandle);
    this.filter = filter;
  }

  // ----------------------------------------------------------------------
  // Metadata
  // ----------------------------------------------------------------------

  /** @return the byte range of the page index in the Parquet file. */
  public ByteRange pageIndexByteRange() {
    assertNotClosed();
    long[] offsetSize = pageIndexByteRange(cleaner.nativeHandle);
    return new ByteRange(offsetSize[0], offsetSize[1]);
  }

  /**
   * Materialize the {@code ColumnIndex} / {@code OffsetIndex} structs (collectively, the page
   * index) from the supplied bytes. Required before any filter column materialization with
   * {@code usePageLevelPruning == true}.
   *
   * @param pageIndexBuffer host-resident page index bytes
   */
  public void setupPageIndex(HostMemoryBuffer pageIndexBuffer) {
    assertNotClosed();
    if (pageIndexBuffer == null) {
      throw new IllegalArgumentException("pageIndexBuffer must not be null");
    }
    setupPageIndex(cleaner.nativeHandle,
        pageIndexBuffer.getAddress(),
        pageIndexBuffer.getLength());
  }

  // ----------------------------------------------------------------------
  // Row group enumeration
  // ----------------------------------------------------------------------

  /** @return all row group indices in the Parquet file. */
  public int[] allRowGroups() {
    assertNotClosed();
    return allRowGroups(cleaner.nativeHandle);
  }

  /** @return the total number of top-level rows in the supplied row groups. */
  public long totalRowsInRowGroups(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return totalRowsInRowGroups(cleaner.nativeHandle, rowGroupIndices);
  }

  // ----------------------------------------------------------------------
  // Row group filtering
  // ----------------------------------------------------------------------

  /** Filter row groups using column-chunk statistics from the file footer. */
  public int[] filterRowGroupsWithStats(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return filterRowGroupsWithStats(cleaner.nativeHandle, rowGroupIndices);
  }

  /**
   * Get the byte ranges in the source file that hold the column-chunk bloom filter data
   * needed for the next round of row-group pruning.
   *
   * <p>The ordering follows the C++ reader's ordering and is meaningful: the i-th entry
   * corresponds to the i-th column chunk needing a bloom filter. The result may be empty.
   *
   * <p>Each byte range spans a complete bloom filter, including its header. Row-group
   * pruning with bloom filters needs the header-stripped, 32-byte aligned bitsets that
   * the C++ {@code cudf::io::parquet::fetch_bloom_filters_to_device} returns, not the raw
   * bytes of these ranges.
   */
  public ByteRange[] bloomFiltersByteRanges(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return decodeRanges(bloomFiltersByteRanges(cleaner.nativeHandle, rowGroupIndices));
  }

  /**
   * Get the byte ranges in the source file that hold the column-chunk dictionary page
   * data used for row-group pruning of (in)equality predicates.
   *
   * <p>The ordering follows the C++ reader's ordering and is meaningful: the i-th entry
   * corresponds to the i-th column chunk needing a dictionary page. The result may be empty.
   */
  public ByteRange[] dictionaryPagesByteRanges(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return decodeRanges(dictionaryPagesByteRanges(cleaner.nativeHandle, rowGroupIndices));
  }

  /**
   * Like {@link #dictionaryPagesByteRanges(int[])} but also returns a range for a column chunk
   * whose footer does not pin its dictionary page down exactly.
   *
   * <p>Such a range only bounds a page that may not be there: some writers omit
   * {@code dictionary_page_offset} even with a dictionary page present. A caller that opts into
   * these ranges caps how much of each it reads with
   * {@link DictionaryByteRange#byteRangeToRead(long)}, cuts what it read down to the one page with
   * {@link #dictionaryPageLengths(HostMemoryBuffer[])}, and passes an empty buffer for a chunk whose
   * page turns out not to be there.
   *
   * <p>The ordering follows the C++ reader's ordering and is meaningful: the i-th entry corresponds
   * to the i-th column chunk needing a dictionary page. The result may be empty.
   */
  public DictionaryByteRange[] dictionaryPagesByteRangesIncludeUnbounded(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    long[] packed =
        dictionaryPagesByteRangesIncludeUnbounded(cleaner.nativeHandle, rowGroupIndices);
    if (packed == null || packed.length == 0) {
      return new DictionaryByteRange[0];
    }
    // Layout: [off0, size0, isExact0, off1, size1, isExact1, ...]
    if (packed.length % 3 != 0) {
      throw new IllegalStateException(
          "Expected dictionary page ranges packed in threes, got " + packed.length + " longs");
    }
    int n = packed.length / 3;
    DictionaryByteRange[] out = new DictionaryByteRange[n];
    for (int i = 0; i < n; i++) {
      out[i] = new DictionaryByteRange(new ByteRange(packed[3 * i], packed[3 * i + 1]),
          packed[3 * i + 2] != 0);
    }
    return out;
  }

  /**
   * The length of the dictionary page at the front of each buffer, its page header included, or 0
   * for a buffer that does not begin with a whole dictionary page.
   *
   * <p>What was read of a range that only bounds its dictionary page begins at that page and runs
   * past it, so it has to be cut down to the page before
   * {@link #filterRowGroupsWithDictionaryPages} is given it. The page's own header says how long
   * the page is, and this reads that header off the front of each buffer. A 0 means the chunk
   * cannot be pruned with what was read, either because a writer claimed dictionary encoding and
   * wrote no dictionary page, or because the page is longer than what was read; such a chunk is
   * passed on as an empty buffer.
   *
   * <p>The buffers are read on the host, and nothing here touches the GPU.
   *
   * @param pageData one buffer per dictionary page range, read from the start of the range
   * @return the length of the page in each buffer, in the order the buffers were given
   */
  public static long[] dictionaryPageLengths(HostMemoryBuffer[] pageData) {
    if (pageData == null) {
      throw new IllegalArgumentException("pageData must not be null");
    }
    try {
      return dictionaryPageLengths(bufferAddrs(pageData), bufferLens(pageData));
    } finally {
      synchronized (pageData) {
        // The monitor operation is a Java 8 reachability fence.
      }
    }
  }

  // TODO: add filterRowGroupsWithBloomFilters(int[] rowGroups) once the Java Parquet
  //       writer can emit bloom filter blocks. The C++ writer exposes this via
  //       parquet_writer_options::set_column_chunks_bloom_filter_params, which has not
  //       yet been surfaced in ParquetWriterOptions / TableJni.cpp. Until then, any
  //       file written from Java contains no bloom filter blocks and the method would
  //       always return the input row groups unchanged.

  /** Filter row groups using column-chunk dictionary pages loaded into device memory. */
  public int[] filterRowGroupsWithDictionaryPages(DeviceMemoryBuffer[] dictionaryPageData,
                                                  int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    if (dictionaryPageData == null) {
      throw new IllegalArgumentException("dictionaryPageData must not be null");
    }
    long[] addrs = new long[dictionaryPageData.length];
    long[] lens = new long[dictionaryPageData.length];
    for (int i = 0; i < dictionaryPageData.length; i++) {
      addrs[i] = dictionaryPageData[i].getAddress();
      lens[i] = dictionaryPageData[i].getLength();
    }
    return filterRowGroupsWithDictionaryPages(cleaner.nativeHandle, addrs, lens,
        rowGroupIndices);
  }

  // ----------------------------------------------------------------------
  // Byte ranges
  // ----------------------------------------------------------------------

  /** @return byte ranges for the column chunks of <em>filter</em> columns. */
  public ByteRange[] filterColumnChunksByteRanges(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return decodeRanges(filterColumnChunksByteRanges(cleaner.nativeHandle, rowGroupIndices));
  }

  /**
   * @return byte ranges for the column chunks of <em>payload</em> columns.
   *
   * <p>If a filter is set, the columns referenced by the filter are always excluded, regardless
   * of whether any filter column methods have been called on this reader. Without a filter,
   * the ranges cover the full set of columns that would be read i.e. the columns projected via
   * {@link ParquetOptions}, or all columns in the file when no projection was set.
   */
  public ByteRange[] payloadColumnChunksByteRanges(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return decodeRanges(payloadColumnChunksByteRanges(cleaner.nativeHandle, rowGroupIndices));
  }

  /** @return byte ranges for all column chunks (filter + payload) of the selected columns. */
  public ByteRange[] allColumnChunksByteRanges(int[] rowGroupIndices) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    return decodeRanges(allColumnChunksByteRanges(cleaner.nativeHandle, rowGroupIndices));
  }

  // ----------------------------------------------------------------------
  // Two-step materialize (filter + payload)
  // ----------------------------------------------------------------------

  /**
   * Build the initial row mask, materialize the filter columns, and evaluate the compiled
   * filter expression against them. The row mask and the resulting filter table are returned
   * together as a {@link FilterMaterializationResult}; close it via try-with-resources.
   *
   * <p>Set {@code usePageLevelPruning = true} to skip decompression and decode of pages
   * the filter proves empty. Requires prior {@link #setupPageIndex(HostMemoryBuffer)}.
   *
   * <p>Cost: a per-page stats scan of filter columns and a carried row-mask column.
   * Payoff: pruned pages are skipped entirely, typically the dominant read cost. Enable
   * when a meaningful fraction of pages can be pruned; otherwise leave {@code false}.
   *
   * @param rowGroupIndices        row groups to read
   * @param columnChunkData        device buffers holding the filter column chunks, in the
   *                               order returned by {@link #filterColumnChunksByteRanges(int[])}
   * @param usePageLevelPruning    seed the row mask from page-index stats and enable the
   *                               data page mask; requires prior
   *                               {@link #setupPageIndex(HostMemoryBuffer)}
   * @return combined filter table and mutated row mask; caller must close this result
   */
  public FilterMaterializationResult materializeFilterColumns(int[] rowGroupIndices,
                                                              DeviceMemoryBuffer[] columnChunkData,
                                                              boolean usePageLevelPruning) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    long[] handles = materializeFilterColumns(cleaner.nativeHandle, rowGroupIndices,
        addrs, lens, usePageLevelPruning);
    TableWithColumnNames tableWithColumnNames;
    try {
      tableWithColumnNames = toTableWithColumnNames(handles[1]);
    } catch (Throwable t) {
      try {
        ColumnVector.deleteCudfColumn(handles[0]);
      } catch (Throwable s) {
        t.addSuppressed(s);
      }
      throw t;
    }
    ColumnVector rowMask = null;
    try {
      rowMask = new ColumnVector(handles[0]);
      return new FilterMaterializationResult(tableWithColumnNames, rowMask);
    } catch (Throwable t) {
      try {
        tableWithColumnNames.close();
      } catch (Throwable s) {
        t.addSuppressed(s);
      }
      if (rowMask != null) {
        try {
          rowMask.close();
        } catch (Throwable s) {
          t.addSuppressed(s);
        }
      }
      throw t;
    }
  }

  /**
   * Materialize only the payload columns, applying the supplied row mask to the output.
   *
   * <p>Set {@code usePageLevelPruning = true} to skip decompression and decode of pages
   * containing no rows surviving {@code rowMask}. Adds a small mask-build cost; wins
   * when {@code rowMask} prunes a meaningful fraction of pages.
   *
   * @param rowGroupIndices  row groups to read
   * @param columnChunkData  device buffers holding the payload column chunks, in the order
   *                         returned by {@link #payloadColumnChunksByteRanges(int[])}
   * @param rowMask          row mask (read-only)
   * @param usePageLevelPruning  enable the data page mask to skip decode of pages the row
   *                             mask proves empty
   * @return the materialized payload column table with its column names; caller must close
   */
  public TableWithColumnNames materializePayloadColumns(int[] rowGroupIndices,
                                                        DeviceMemoryBuffer[] columnChunkData,
                                                        ColumnVector rowMask,
                                                        boolean usePageLevelPruning) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    requireNonNullRowMask(rowMask);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    return toTableWithColumnNames(materializePayloadColumns(cleaner.nativeHandle,
        rowGroupIndices, addrs, lens, rowMask.getNativeView(), usePageLevelPruning));
  }

  /** Takes ownership of a native {@code table_with_metadata} handle. */
  private static TableWithColumnNames toTableWithColumnNames(long tableWithMetaHandle) {
    Table table = null;
    try (TableWithMeta tableWithMeta = new TableWithMeta(tableWithMetaHandle)) {
      String[] columnNames = tableWithMeta.getColumnNames();
      table = tableWithMeta.releaseTable();
      return new TableWithColumnNames(table, columnNames);
    } catch (Throwable t) {
      if (table != null) {
        try {
          table.close();
        } catch (Throwable s) {
          t.addSuppressed(s);
        }
      }
      throw t;
    }
  }

  // ----------------------------------------------------------------------
  // One-shot materialize (all columns)
  // ----------------------------------------------------------------------

  /**
   * Materialize all (or selected) columns in a single pass. The filter expression is applied
   * <em>after</em> reading, so this is most efficient for small files or when most rows
   * survive the filter. For highly-selective filters, prefer the explicit two-step flow.
   */
  public Table materializeAllColumns(int[] rowGroupIndices,
                                     DeviceMemoryBuffer[] columnChunkData) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    long[] handles = materializeAllColumns(cleaner.nativeHandle, rowGroupIndices, addrs, lens);
    return Table.fromRowCountAndColumns(handles);
  }

  // ----------------------------------------------------------------------
  // Chunked materialize
  // ----------------------------------------------------------------------

  /**
   * Build the initial row mask and set up chunking state for filter-column materialization.
   * The row mask is owned internally by the reader for the duration of the chunked filter
   * pipeline; subsequent calls to {@link #materializeFilterColumnsChunk()} mutate it in
   * place. After all chunks are drained, call {@link #takeFilterRowMask()} to transfer
   * ownership of the row mask to the caller (typically to feed it into
   * {@link #materializePayloadColumns(int[], DeviceMemoryBuffer[], ColumnVector, boolean)}).
   *
   * <p>Set {@code usePageLevelPruning = true} to skip decompression and decode of pages
   * the filter proves empty. Requires prior {@link #setupPageIndex(HostMemoryBuffer)}.
   *
   * <p>Cost: a per-page stats scan of filter columns and a carried row-mask column.
   * Payoff: pruned pages are skipped entirely, typically the dominant read cost. Enable
   * when a meaningful fraction of pages can be pruned; otherwise leave {@code false}.
   *
   * <p>Calling this method again before {@link #takeFilterRowMask()} discards the previous
   * chunked-filter row mask.
   *
   * <p>Caller must keep {@code columnChunkData} open until {@link #takeFilterRowMask()} (or
   * a re-setup); the native reader holds references to it across chunk calls.
   *
   * @param chunkReadLimit         soft limit (in bytes) on each output chunk returned by
   *                               the matching {@code materialize*Chunk} call, or 0 for no limit
   * @param passReadLimit          soft limit (in bytes) on the working memory used to
   *                               decompress and decode a single subpass (a page-level slice
   *                               of the selected row groups), or 0 for no limit. Hybrid scan
   *                               hardcodes the number of row-group passes to 1, so this
   *                               parameter only bounds the subpass (decode) working set;
   *                               it does not repartition row groups. To split row groups
   *                               across multiple passes up front, call
   *                               {@link #constructRowGroupPasses(ReadColumnsMode, int[], long)}
   *                               with {@link ReadColumnsMode#FILTER_COLUMNS} first and issue a
   *                               separate chunked run per returned partition.
   * @param rowGroupIndices        row groups to read
   * @param usePageLevelPruning    seed the row mask from page-index stats and enable the
   *                               data page mask; requires prior
   *                               {@link #setupPageIndex(HostMemoryBuffer)}
   * @param columnChunkData        device buffers holding the filter column chunks, in the
   *                               order returned by {@link #filterColumnChunksByteRanges(int[])}
   */
  public void setupChunkingForFilterColumns(long chunkReadLimit,
                                            long passReadLimit,
                                            int[] rowGroupIndices,
                                            boolean usePageLevelPruning,
                                            DeviceMemoryBuffer[] columnChunkData) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    setupChunkingForFilterColumns(cleaner.nativeHandle,
        chunkReadLimit, passReadLimit, rowGroupIndices, usePageLevelPruning,
        addrs, lens);
  }

  /**
   * @return the next filter-column chunk; throws if no chunk is available or if no chunked
   *         filter pipeline is active. The internal row mask owned by this reader is
   *         updated in place.
   */
  public Table materializeFilterColumnsChunk() {
    assertNotClosed();
    long[] handles = materializeFilterColumnsChunk(cleaner.nativeHandle);
    return Table.fromRowCountAndColumns(handles);
  }

  /**
   * Transfer ownership of the row mask produced by the chunked filter-column materialization
   * to the caller. Typically called after all {@link #materializeFilterColumnsChunk()} calls
   * complete and immediately before
   * {@link #materializePayloadColumns(int[], DeviceMemoryBuffer[], ColumnVector, boolean)}.
   *
   * <p>After this call the reader has no chunked-filter row mask; subsequent
   * {@link #materializeFilterColumnsChunk()} calls will fail until
   * {@link #setupChunkingForFilterColumns(long, long, int[], boolean, DeviceMemoryBuffer[])}
   * is invoked again. If never called, the row mask is freed when the reader is closed.
   *
   * @return the owned row mask {@link ColumnVector}; caller must close it.
   */
  public ColumnVector takeFilterRowMask() {
    assertNotClosed();
    return new ColumnVector(takeFilterRowMask(cleaner.nativeHandle));
  }

  /**
   * Set up chunking state for payload-column materialization. Subsequent calls to
   * {@link #materializePayloadColumnsChunk(ColumnVector)} will yield successive chunks.
   *
   * <p>Set {@code usePageLevelPruning = true} to skip decompression and decode of pages
   * containing no rows surviving {@code rowMask}. Adds a small mask-build cost; wins
   * when {@code rowMask} prunes a meaningful fraction of pages.
   *
   * <p>Caller must keep {@code columnChunkData} open until {@link #hasNextTableChunk()}
   * returns {@code false}; the native reader holds references to it across chunk calls.
   *
   * @param chunkReadLimit   soft limit (in bytes) on each output chunk returned by the
   *                         matching {@code materialize*Chunk} call, or 0 for no limit
   * @param passReadLimit    soft limit (in bytes) on the working memory used to decompress
   *                         and decode a single subpass (a page-level slice of the selected
   *                         row groups), or 0 for no limit. Hybrid scan hardcodes the
   *                         number of row-group passes to 1, so this parameter only bounds
   *                         the subpass (decode) working set; it does not repartition row
   *                         groups. To split row groups across multiple passes up front,
   *                         call {@link #constructRowGroupPasses(ReadColumnsMode, int[], long)}
   *                         with {@link ReadColumnsMode#PAYLOAD_COLUMNS} first and issue a
   *                         separate chunked run per returned partition.
   * @param rowGroupIndices  row groups to read
   * @param rowMask          row mask (read-only)
   * @param usePageLevelPruning  enable the data page mask to skip decode of pages the row
   *                             mask proves empty
   * @param columnChunkData  device buffers holding the payload column chunks, in the order
   *                         returned by {@link #payloadColumnChunksByteRanges(int[])}
   */
  public void setupChunkingForPayloadColumns(long chunkReadLimit,
                                             long passReadLimit,
                                             int[] rowGroupIndices,
                                             ColumnVector rowMask,
                                             boolean usePageLevelPruning,
                                             DeviceMemoryBuffer[] columnChunkData) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    requireNonNullRowMask(rowMask);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    setupChunkingForPayloadColumns(cleaner.nativeHandle, chunkReadLimit, passReadLimit,
        rowGroupIndices, rowMask.getNativeView(), usePageLevelPruning, addrs, lens);
  }

  /** @return the next payload-column chunk; throws if no chunk is available. */
  public Table materializePayloadColumnsChunk(ColumnVector rowMask) {
    assertNotClosed();
    requireNonNullRowMask(rowMask);
    long[] handles = materializePayloadColumnsChunk(cleaner.nativeHandle,
        rowMask.getNativeView());
    return Table.fromRowCountAndColumns(handles);
  }

  /**
   * Set up chunking state for all-column materialization (single-pass mode). Subsequent calls
   * to {@link #materializeAllColumnsChunk()} will yield successive chunks.
   *
   * <p>Caller must keep {@code columnChunkData} open until {@link #hasNextTableChunk()}
   * returns {@code false}; the native reader holds references to it across chunk calls.
   *
   * @param chunkReadLimit   soft limit (in bytes) on each output chunk returned by the
   *                         matching {@code materialize*Chunk} call, or 0 for no limit
   * @param passReadLimit    soft limit (in bytes) on the working memory used to decompress
   *                         and decode a single subpass (a page-level slice of the selected
   *                         row groups), or 0 for no limit. Hybrid scan hardcodes the
   *                         number of row-group passes to 1, so this parameter only bounds
   *                         the subpass (decode) working set; it does not repartition row
   *                         groups. To split row groups across multiple passes up front,
   *                         call {@link #constructRowGroupPasses(ReadColumnsMode, int[], long)}
   *                         with {@link ReadColumnsMode#ALL_COLUMNS} first
   *                         and issue a separate chunked run per returned partition.
   * @param rowGroupIndices  row groups to read
   * @param columnChunkData  device buffers holding all column chunks, in the order returned
   *                         by {@link #allColumnChunksByteRanges(int[])}
   */
  public void setupChunkingForAllColumns(long chunkReadLimit,
                                         long passReadLimit,
                                         int[] rowGroupIndices,
                                         DeviceMemoryBuffer[] columnChunkData) {
    assertNotClosed();
    requireNonNullRowGroups(rowGroupIndices);
    long[] addrs = bufferAddrs(columnChunkData);
    long[] lens = bufferLens(columnChunkData);
    setupChunkingForAllColumns(cleaner.nativeHandle, chunkReadLimit, passReadLimit,
        rowGroupIndices, addrs, lens);
  }

  /** @return the next all-columns chunk; throws if no chunk is available. */
  public Table materializeAllColumnsChunk() {
    assertNotClosed();
    long[] handles = materializeAllColumnsChunk(cleaner.nativeHandle);
    return Table.fromRowCountAndColumns(handles);
  }

  /** @return {@code true} when a subsequent {@code materialize*Chunk} call would return data. */
  public boolean hasNextTableChunk() {
    assertNotClosed();
    return hasNextTableChunk(cleaner.nativeHandle);
  }

  /**
   * Partition the supplied row groups into passes whose estimated uncompressed size over the
   * selected columns is bounded by the given limit. The limit is a hint, not a strict memory
   * bound: a pass always contains whole row groups, so a single row group larger than the limit
   * still constitutes its own pass. The returned array contains one inner array per pass.
   *
   * @param columnsMode     columns selection to use for pass memory estimation
   * @param rowGroupIndices row groups to partition
   * @param passReadLimit   limit on the memory used by a single pass, or 0 for no limit.
   *                        Each returned pass can then be fed to a
   *                        {@code setupChunkingFor*} call, which will further stream that pass in
   *                        subpass-sized chunks bounded by its own
   *                        {@code passReadLimit} argument.
   * @return an array of arrays of row group indices, one per pass
   */
  public int[][] constructRowGroupPasses(ReadColumnsMode columnsMode,
                                         int[] rowGroupIndices,
                                         long passReadLimit) {
    assertNotClosed();
    requireNonNullColumnsMode(columnsMode);
    requireNonNullRowGroups(rowGroupIndices);
    return constructRowGroupPasses(
        cleaner.nativeHandle, columnsMode.nativeId, rowGroupIndices, passReadLimit);
  }

  // ----------------------------------------------------------------------
  // Lifecycle
  // ----------------------------------------------------------------------

  @Override
  public synchronized void close() {
    if (isClosed) {
      return;
    }
    cleaner.delRef();
    cleaner.clean(false);
    isClosed = true;
  }

  // ----------------------------------------------------------------------
  // Helpers
  // ----------------------------------------------------------------------

  private void assertNotClosed() {
    if (isClosed) {
      throw new IllegalStateException("HybridScanReader has been closed");
    }
  }

  private static void requireNonNullRowGroups(int[] rowGroupIndices) {
    if (rowGroupIndices == null) {
      throw new IllegalArgumentException("rowGroupIndices must not be null");
    }
  }

  private static void requireNonNullColumnsMode(ReadColumnsMode columnsMode) {
    if (columnsMode == null) {
      throw new IllegalArgumentException("columnsMode must not be null");
    }
  }

  private static void requireNonNullRowMask(ColumnVector rowMask) {
    if (rowMask == null) {
      throw new IllegalArgumentException("rowMask must not be null");
    }
  }

  private static long[] bufferAddrs(MemoryBuffer[] buffers) {
    if (buffers == null) {
      throw new IllegalArgumentException("buffers must not be null");
    }
    long[] addrs = new long[buffers.length];
    for (int i = 0; i < buffers.length; i++) {
      if (buffers[i] == null) {
        throw new IllegalArgumentException("buffers[" + i + "] must not be null");
      }
      addrs[i] = buffers[i].getAddress();
    }
    return addrs;
  }

  private static long[] bufferLens(MemoryBuffer[] buffers) {
    if (buffers == null) {
      throw new IllegalArgumentException("buffers must not be null");
    }
    long[] lens = new long[buffers.length];
    for (int i = 0; i < buffers.length; i++) {
      if (buffers[i] == null) {
        throw new IllegalArgumentException("buffers[" + i + "] must not be null");
      }
      lens[i] = buffers[i].getLength();
    }
    return lens;
  }

  private static ByteRange[] decodeRanges(long[] packed) {
    if (packed == null || packed.length == 0) {
      return new ByteRange[0];
    }
    int n = packed.length / 2;
    ByteRange[] out = new ByteRange[n];
    for (int i = 0; i < n; i++) {
      out[i] = new ByteRange(packed[2 * i], packed[2 * i + 1]);
    }
    return out;
  }

  // ----------------------------------------------------------------------
  // Native methods
  // ----------------------------------------------------------------------

  private static native long createFromFooter(long footerAddress,
                                              long footerLength,
                                              String[] columnNames,
                                              boolean[] readBinaryAsString,
                                              int timeUnitTypeId);

  private static native long createFromMetadata(long metadataHandle,
                                                String[] columnNames,
                                                boolean[] readBinaryAsString,
                                                int timeUnitTypeId);

  private static native void setFilter(long handle, long filterHandle);

  private static native void destroy(long handle);

  // Metadata
  private static native long[] pageIndexByteRange(long handle);
  private static native void setupPageIndex(long handle, long bufferAddress, long bufferLength);

  // Row group enumeration
  private static native int[] allRowGroups(long handle);
  private static native long totalRowsInRowGroups(long handle, int[] rowGroupIndices);

  // Filtering
  private static native int[] filterRowGroupsWithStats(long handle, int[] rowGroupIndices);
  private static native long[] bloomFiltersByteRanges(long handle, int[] rowGroupIndices);
  private static native long[] dictionaryPagesByteRanges(long handle, int[] rowGroupIndices);
  private static native long[] dictionaryPagesByteRangesIncludeUnbounded(long handle,
                                                                          int[] rowGroupIndices);
  private static native long[] dictionaryPageLengths(long[] bufferAddresses, long[] bufferLengths);
  private static native int[] filterRowGroupsWithDictionaryPages(long handle,
                                                                 long[] bufferAddresses,
                                                                 long[] bufferLengths,
                                                                 int[] rowGroupIndices);

  // Byte ranges
  private static native long[] filterColumnChunksByteRanges(long handle, int[] rowGroupIndices);
  private static native long[] payloadColumnChunksByteRanges(long handle, int[] rowGroupIndices);
  private static native long[] allColumnChunksByteRanges(long handle, int[] rowGroupIndices);

  // Two-step materialize (filter + payload)
  // Returns: [row_mask_col_handle, table_with_metadata_handle]
  private static native long[] materializeFilterColumns(long handle,
                                                        int[] rowGroupIndices,
                                                        long[] bufferAddresses,
                                                        long[] bufferLengths,
                                                        boolean usePageLevelPruning);
  // Returns: table_with_metadata_handle
  private static native long materializePayloadColumns(long handle,
                                                       int[] rowGroupIndices,
                                                       long[] bufferAddresses,
                                                       long[] bufferLengths,
                                                       long rowMaskViewHandle,
                                                       boolean usePageLevelPruning);

  // One-shot materialize (all columns)
  private static native long[] materializeAllColumns(long handle,
                                                     int[] rowGroupIndices,
                                                     long[] bufferAddresses,
                                                     long[] bufferLengths);

  // Chunked
  // Builds the row mask, sets up chunking state, and stores the owned row mask column on
  // the C++ wrapper. Subsequent materializeFilterColumnsChunk calls mutate that column in
  // place; takeFilterRowMask transfers it out to Java.
  private static native void setupChunkingForFilterColumns(long handle,
                                                           long chunkReadLimit,
                                                           long passReadLimit,
                                                           int[] rowGroupIndices,
                                                           boolean usePageLevelPruning,
                                                           long[] bufferAddresses,
                                                           long[] bufferLengths);
  private static native long[] materializeFilterColumnsChunk(long handle);
  private static native long takeFilterRowMask(long handle);
  private static native void setupChunkingForPayloadColumns(long handle,
                                                            long chunkReadLimit,
                                                            long passReadLimit,
                                                            int[] rowGroupIndices,
                                                            long rowMaskViewHandle,
                                                            boolean usePageLevelPruning,
                                                            long[] bufferAddresses,
                                                            long[] bufferLengths);
  private static native long[] materializePayloadColumnsChunk(long handle,
                                                              long rowMaskViewHandle);
  private static native void setupChunkingForAllColumns(long handle,
                                                        long chunkReadLimit,
                                                        long passReadLimit,
                                                        int[] rowGroupIndices,
                                                        long[] bufferAddresses,
                                                        long[] bufferLengths);
  private static native long[] materializeAllColumnsChunk(long handle);
  private static native boolean hasNextTableChunk(long handle);
  private static native int[][] constructRowGroupPasses(long handle,
                                                        int columnsMode,
                                                        int[] rowGroupIndices,
                                                        long passReadLimit);
}
