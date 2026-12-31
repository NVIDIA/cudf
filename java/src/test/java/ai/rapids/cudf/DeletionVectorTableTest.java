/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

import ai.rapids.cudf.TableTestUtils.HostMemoryBufferArray;
import ai.rapids.cudf.DeletionVector.DeletionVectorInfo;
import ai.rapids.cudf.DeletionVector.ParquetChunkedReader;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.io.File;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static ai.rapids.cudf.AssertUtils.assertTableTypes;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;


class DeletionVectorTableTest extends CudfTestBase {
  private static final File TEST_FILE1 = TestUtils.getResourceAsFile("acq.parquet");
  private static final File TEST_FILE2 = TestUtils.getResourceAsFile("splittable-multi-rgs.parquet"); // 4 row groups, 10000 rows per rg
  private static final File DELETED_ROWS_FILE1 = TestUtils.getResourceAsFile("acq-deleted.bin");
  private static final int DELETED_ROWS_COUNT1 = 50;
  private static final File DELETED_ROWS_FILE2 = TestUtils.getResourceAsFile("splittable-deleted.bin");
  private static final int DELETED_ROWS_COUNT2 = 3959;
  private static final int DELETED_ROWS_COUNT2_RGS_1_AND_3 = 1974;

  @ParameterizedTest(name = "isRetention={0}")
  @CsvSource({"false", "true"})
  void testReadParquetReadAllRowGroups(boolean isRetention) throws IOException {
    ParquetOptions opts = ParquetOptions.builder()
            .includeColumn("loan_id")
            .includeColumn("zip")
            .includeColumn("num_units")
            .build();
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(TEST_FILE1), 10);
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE1);
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(new byte[][] { bitmapData })) {
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(
          bitmapArray.buffers[0], isRetention, null, null);
      try (Table table = DeletionVector.readParquet(opts, array.buffers, new DeletionVectorInfo[] { dvInfo })) {
        long expectedRows =
            isRetention ? DELETED_ROWS_COUNT1 : 1000 - DELETED_ROWS_COUNT1;
        assertEquals(expectedRows, table.getRowCount());
        assertTableTypes(new DType[]{DType.UINT64, DType.INT64, DType.INT32, DType.INT32}, table);
      }
    }
  }

  @Test
  void testReadParquetReadSomeRowGroups() throws IOException {
    ParquetOptions opts = ParquetOptions.DEFAULT;
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(TEST_FILE2), 1);
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    int[][] rowGroups = new int[][] { {1, 3} };
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(new byte[][] { bitmapData })) {
      long[] rowGroupOffsets = Arrays.stream(rowGroups[0]).mapToLong(i -> i * 10000L).toArray();
      int[] rowGroupNumRows = Arrays.stream(rowGroups[0]).map(i -> 10000).toArray();
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(bitmapArray.buffers[0], false, rowGroupOffsets, rowGroupNumRows);
      try (Table table = DeletionVector.readParquet(opts, array.buffers, rowGroups, new DeletionVectorInfo[] { dvInfo })) {
        long rows = table.getRowCount();
        assertEquals(20000 - DELETED_ROWS_COUNT2_RGS_1_AND_3, rows);
        System.err.println("Table schema: " + Arrays.stream(table.getColumns()).map(c -> c.getType().toString()).reduce((a, b) -> a + ", " + b).orElse(""));
        assertTableTypes(new DType[]{DType.UINT64, DType.INT32, DType.INT64}, table);
      }
    }
  }

  /**
   * Writes a Parquet file with the 1000 rows that DELETED_ROWS_FILE1 covers: a nullable STRING
   * column "s" of repeated values, then an INT32 column "i".
   */
  private static File writeStringTestFile(Path dir) {
    int numRows = 1000;
    String[] strs = new String[numRows];
    Integer[] ints = new Integer[numRows];
    for (int i = 0; i < numRows; i++) {
      strs[i] = (i % 7 == 0) ? null : "value_" + (i % 13);
      ints[i] = i;
    }
    File file = dir.resolve("strings.parquet").toFile();
    ParquetWriterOptions options = ParquetWriterOptions.builder()
        .withColumns(true, "s", "i")
        .build();
    try (Table table = new Table.TestBuilder().column(strs).column(ints).build();
         TableWriter writer = Table.writeParquetChunked(options, file)) {
      writer.write(table);
    }
    return file;
  }

  @Test
  void testReadParquetDict32EncodedColumns(@TempDir Path tmp) throws IOException {
    File file = writeStringTestFile(tmp);
    ParquetOptions dictOpts = ParquetOptions.builder().withDict32EncodedColumns("s").build();
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(file), 10);
    byte[][] bitmapData = new byte[][] { TableTestUtils.arrayFrom(DELETED_ROWS_FILE1) };
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(bitmapData)) {
      DeletionVectorInfo[] dvInfos = new DeletionVectorInfo[] {
          new DeletionVectorInfo(bitmapArray.buffers[0], false, null, null) };
      try (Table expected =
               DeletionVector.readParquet(ParquetOptions.DEFAULT, array.buffers, dvInfos);
           Table actual = DeletionVector.readParquet(dictOpts, array.buffers, dvInfos)) {
        assertTableTypes(new DType[]{DType.UINT64, DType.STRING, DType.INT32}, expected);
        assertTableTypes(new DType[]{DType.UINT64, DType.DICTIONARY32, DType.INT32}, actual);
        assertEquals(1000 - DELETED_ROWS_COUNT1, actual.getRowCount());
        assertColumnsAreEqual(expected.getColumn(0), actual.getColumn(0));
        assertColumnsAreEqual(expected.getColumn(2), actual.getColumn(2));
        try (ColumnVector decoded = actual.getColumn(1).dictionaryDecode()) {
          assertColumnsAreEqual(expected.getColumn(1), decoded);
        }
      }
    }
  }

  @Test
  void testChunkedReadParquetDict32EncodedColumns(@TempDir Path tmp) throws Exception {
    File file = writeStringTestFile(tmp);
    ParquetOptions dictOpts = ParquetOptions.builder().withDict32EncodedColumns("s").build();
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(file), 2);
    byte[][] bitmapData = new byte[][] { TableTestUtils.arrayFrom(DELETED_ROWS_FILE1) };
    List<ColumnVector> decodedChunks = new ArrayList<>();
    List<ColumnVector> intChunks = new ArrayList<>();
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(bitmapData)) {
      DeletionVectorInfo[] dvInfos = new DeletionVectorInfo[] {
          new DeletionVectorInfo(bitmapArray.buffers[0], false, null, null) };
      try (Table expected =
               DeletionVector.readParquet(ParquetOptions.DEFAULT, array.buffers, dvInfos);
           ParquetChunkedReader reader = DeletionVector.newParquetChunkedReader(4096, 0, dictOpts,
               array.buffers, dvInfos)) {
        while (reader.hasNext()) {
          try (Table chunk = reader.readChunk()) {
            assertTableTypes(new DType[]{DType.UINT64, DType.DICTIONARY32, DType.INT32}, chunk);
            decodedChunks.add(chunk.getColumn(1).dictionaryDecode());
            intChunks.add(chunk.getColumn(2).incRefCount());
          }
        }
        assertFalse(decodedChunks.isEmpty());
        try (ColumnVector decoded = concatenateChunks(decodedChunks);
             ColumnVector ints = concatenateChunks(intChunks)) {
          assertColumnsAreEqual(expected.getColumn(1), decoded);
          assertColumnsAreEqual(expected.getColumn(2), ints);
        }
      }
    } finally {
      decodedChunks.forEach(ColumnVector::close);
      intChunks.forEach(ColumnVector::close);
    }
  }

  private static ColumnVector concatenateChunks(List<ColumnVector> chunks) {
    return chunks.size() == 1 ? chunks.get(0).incRefCount() :
        ColumnVector.concatenate(chunks.toArray(new ColumnVector[0]));
  }

  @Test
  void testChunkedReadParquetAllRowGroups() throws Exception {
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(TEST_FILE2), 2);
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(new byte[][] { bitmapData })) {
      ParquetOptions opts = ParquetOptions.DEFAULT;
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(bitmapArray.buffers[0], false, null, null);
      try (ParquetChunkedReader reader = DeletionVector.newParquetChunkedReader(240000, 0, opts, array.buffers,
              new DeletionVectorInfo[] { dvInfo })) {
        int numChunks = 0;
        long totalRows = 0;
        while(reader.hasNext()) {
          ++numChunks;
          try(Table chunk = reader.readChunk()) {
            totalRows += chunk.getRowCount();
            assertTableTypes(new DType[]{DType.UINT64, DType.INT32, DType.INT64}, chunk);
          }
        }
        assertEquals(2, numChunks);
        assertEquals(40000 - DELETED_ROWS_COUNT2, totalRows);
      }
    }
  }

  @ParameterizedTest(name = "isRetention={0}")
  @CsvSource({"false", "true"})
  void testChunkedReadParquetSomeRowGroups(boolean isRetention) throws Exception {
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(TEST_FILE2), 2);
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    int[][] rowGroups = new int[][] { {1, 3} };
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(new byte[][] { bitmapData })) {
      ParquetOptions opts = ParquetOptions.DEFAULT;
      long[] rowGroupOffsets = Arrays.stream(rowGroups[0]).mapToLong(i -> i * 10000L).toArray();
      int[] rowGroupNumRows = Arrays.stream(rowGroups[0]).map(i -> 10000).toArray();
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(
          bitmapArray.buffers[0], isRetention, rowGroupOffsets, rowGroupNumRows);
      try (ParquetChunkedReader reader = DeletionVector.newParquetChunkedReader(120000, 0, opts, array.buffers,
        rowGroups, new DeletionVectorInfo[] { dvInfo })) {
        int numChunks = 0;
        long totalRows = 0;
        while(reader.hasNext()) {
          ++numChunks;
          try(Table chunk = reader.readChunk()) {
            totalRows += chunk.getRowCount();
            assertTableTypes(new DType[]{DType.UINT64, DType.INT32, DType.INT64}, chunk);
          }
        }
        assertEquals(2, numChunks);
        long expectedRows = isRetention
            ? DELETED_ROWS_COUNT2_RGS_1_AND_3
            : 20000 - DELETED_ROWS_COUNT2_RGS_1_AND_3;
        assertEquals(expectedRows, totalRows);
      }
    }
  }

  @Test
  void testChunkedReadParquetMultiFiles() throws Exception {
    byte[][] bitmaps = new byte[2][];
    bitmaps[0] = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    bitmaps[1] = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    int[][] rowGroups = new int[][] { {3}, {1} };
    try (HostMemoryBufferArray bitmapArray = TableTestUtils.buffersFrom(bitmaps)) {
      ParquetOptions opts = ParquetOptions.DEFAULT;
      long[] rowGroupOffsets = new long[] { 30000L, 10000L };
      int[] rowGroupNumRows = new int[] { 10000, 10000 };
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(bitmapArray.buffers[0], false, rowGroupOffsets, rowGroupNumRows);
      try (ParquetChunkedReader reader = DeletionVector.newParquetChunkedReader(120000, 0, opts, new String[] {
              TEST_FILE2.getAbsolutePath(),
              TEST_FILE2.getAbsolutePath()
          },
        rowGroups, new DeletionVectorInfo[] { dvInfo })) {
        int numChunks = 0;
        long totalRows = 0;
        while(reader.hasNext()) {
          ++numChunks;
          try(Table chunk = reader.readChunk()) {
            totalRows += chunk.getRowCount();
            assertTableTypes(new DType[]{DType.UINT64, DType.INT32, DType.INT64}, chunk);
          }
        }
        assertEquals(2, numChunks);
        assertEquals(20000 - DELETED_ROWS_COUNT2_RGS_1_AND_3, totalRows);
      }
    }
  }

  @ParameterizedTest(name = "isRetention={0}")
  @CsvSource({"false", "true"})
  void testComputeNumDeletedRows(boolean isRetention) throws IOException {
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    long[] rowGroupOffsets = new long[] {10000L, 30000L};
    int[] rowGroupNumRows = new int[] {10000, 10000};
    try (HostMemoryBufferArray bitmapArray =
             TableTestUtils.buffersFrom(new byte[][] {bitmapData})) {
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(
          bitmapArray.buffers[0], isRetention, rowGroupOffsets, rowGroupNumRows);
      long expectedRowsDeleted = isRetention
          ? 20000 - DELETED_ROWS_COUNT2_RGS_1_AND_3
          : DELETED_ROWS_COUNT2_RGS_1_AND_3;
      assertEquals(expectedRowsDeleted, DeletionVector.computeNumDeletedRows(dvInfo, 5000));
    }
  }

  /**
   * Verifies batched row counting for chunked deletion and retention vectors.
   *
   * @param isRetention whether the input bitmaps identify retained rows
   */
  @ParameterizedTest(name = "isRetention={0}")
  @CsvSource({"false", "true"})
  void testComputeNumDeletedRowsBatch(boolean isRetention) throws IOException {
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE2);
    long[] rowGroupOffsets = new long[] {10000L, 30000L};
    int[] rowGroupNumRows = new int[] {10000, 10000};
    try (HostMemoryBufferArray bitmapArray =
             TableTestUtils.buffersFrom(new byte[][] {bitmapData, bitmapData})) {
      DeletionVectorInfo[] dvInfos = Arrays.stream(bitmapArray.buffers)
          .map(bitmap -> new DeletionVectorInfo(
              bitmap, isRetention, rowGroupOffsets, rowGroupNumRows))
          .toArray(DeletionVectorInfo[]::new);
      long expectedRowsDeletedPerVector = isRetention
          ? 20000 - DELETED_ROWS_COUNT2_RGS_1_AND_3
          : DELETED_ROWS_COUNT2_RGS_1_AND_3;
      assertEquals(2 * expectedRowsDeletedPerVector,
          DeletionVector.computeNumDeletedRows(dvInfos, 5000));
    }
  }

  /**
   * Verifies invalid row-count arguments are rejected with the expected messages.
   */
  @Test
  void testComputeNumDeletedRowsInvalidArguments() throws IOException {
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE1);
    try (HostMemoryBufferArray bitmapArray =
             TableTestUtils.buffersFrom(new byte[][] {bitmapData})) {
      DeletionVectorInfo dvInfo = new DeletionVectorInfo(
          bitmapArray.buffers[0], false, new long[] {0}, new int[] {1000});
      DeletionVectorInfo missingMetadata = new DeletionVectorInfo(
          bitmapArray.buffers[0], false, null, null);
      DeletionVectorInfo emptyMetadata = new DeletionVectorInfo(
          bitmapArray.buffers[0], false, new long[0], new int[0]);
      DeletionVectorInfo negativeOffset = new DeletionVectorInfo(
          bitmapArray.buffers[0], false, new long[] {-1}, new int[] {1000});
      DeletionVectorInfo negativeRowCount = new DeletionVectorInfo(
          bitmapArray.buffers[0], false, new long[] {0}, new int[] {-1});
      DeletionVectorInfo retentionInfo = new DeletionVectorInfo(
          bitmapArray.buffers[0], true, new long[] {0}, new int[] {1000});
      assertEquals("Expected non-null deletionVectorInfo", assertThrows(NullPointerException.class,
          () -> DeletionVector.computeNumDeletedRows(
              (DeletionVectorInfo) null, 1000)).getMessage());
      assertEquals("Expected non-null deletionVectorInfos",
          assertThrows(NullPointerException.class,
              () -> DeletionVector.computeNumDeletedRows(
                  (DeletionVectorInfo[]) null, 1000)).getMessage());
      assertEquals("deletionVectorInfos must be non-empty",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(
                  new DeletionVectorInfo[0], 1000)).getMessage());
      assertEquals("maxChunkRows must be positive", assertThrows(IllegalArgumentException.class,
          () -> DeletionVector.computeNumDeletedRows(dvInfo, 0)).getMessage());
      assertEquals("row-group metadata must be non-empty",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(missingMetadata, 1000)).getMessage());
      assertEquals("row-group metadata must be non-empty",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(emptyMetadata, 1000)).getMessage());
      assertEquals("row-group metadata values must be non-negative",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(negativeOffset, 1000)).getMessage());
      assertEquals("row-group metadata values must be non-negative",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(negativeRowCount, 1000)).getMessage());
      assertEquals("All DeletionVectorInfo objects must have the same isRetention value.",
          assertThrows(IllegalArgumentException.class,
              () -> DeletionVector.computeNumDeletedRows(
                  new DeletionVectorInfo[] {dvInfo, retentionInfo}, 1000)).getMessage());
    }
  }

  @Test
  void testMixedDeletionAndRetentionVectorsRejected() throws IOException {
    byte[][] data = TableTestUtils.sliceBytes(TableTestUtils.arrayFrom(TEST_FILE1), 10);
    byte[] bitmapData = TableTestUtils.arrayFrom(DELETED_ROWS_FILE1);
    try (HostMemoryBufferArray array = TableTestUtils.buffersFrom(data);
         HostMemoryBufferArray bitmapArray =
             TableTestUtils.buffersFrom(new byte[][] { bitmapData })) {
      DeletionVectorInfo[] mixedVectorInfos = new DeletionVectorInfo[] {
          new DeletionVectorInfo(bitmapArray.buffers[0], false, null, null),
          new DeletionVectorInfo(bitmapArray.buffers[0], true, null, null)
      };

      assertThrows(IllegalArgumentException.class,
          () -> DeletionVector.readParquet(
              ParquetOptions.DEFAULT, array.buffers, mixedVectorInfos));
      assertThrows(IllegalArgumentException.class,
          () -> DeletionVector.newParquetChunkedReader(
              0, 0, ParquetOptions.DEFAULT, array.buffers, mixedVectorInfos));
    }
  }
}
