/*
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.IOException;

import org.junit.jupiter.api.Test;

import static ai.rapids.cudf.AssertUtils.assertThrowsWithMessageMatching;
import static ai.rapids.cudf.AssertUtils.assertTablesAreEqual;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for concatenating serialized tables where a single column's combined
 * offset range (string character data bytes, or the child row count a LIST
 * column's offsets refer to) exceeds what 32-bit offsets can represent. The
 * overflow cases use crafted providers that claim offsets without backing
 * allocations, so multi-gigabyte sizes are reachable without allocating them.
 *
 * <p>To confirm the overflow tests bind to the guard and not to a tautology,
 * revert only the guard in {@code JCudfSerialization} (the
 * {@code checkConcatOffsetsFit} helper and its two call sites, keeping the
 * package-private {@code calcConcatHeader} seam), rebuild, and re-run this
 * class: the two overflow tests must fail with "Expected
 * IllegalArgumentException to be thrown, but nothing was thrown". They fail
 * to compile against a fully unpatched file, so the seam must stay in place
 * for this check.</p>
 */
public class JCudfSerializationConcatTest extends CudfTestBase {

  /**
   * Two of these summed cross Integer.MAX_VALUE, while each on its own stays
   * within the representable range.
   */
  private static final long PER_TABLE_LENGTH = (Integer.MAX_VALUE / 2) + 1;

  /** The exact limit the guard enforces, mirrored here to pin the message text. */
  private static final long MAX_CONCAT_OFFSETS = Integer.MAX_VALUE;

  /**
   * A provider that claims offsets without backing data allocations. Only the
   * header size calculation touches it: getOffset returns 0 for the first
   * index and the claimed end offset for every other index, which is all
   * getRawStringDataLength and the LIST child-row logic read. The size
   * calculation never calls getHostBufferFor in either the reject or the
   * accept path, so returning null there keeps these multi-gigabyte claims
   * allocation-free.
   */
  private static final class FakeOffsetsProvider extends JCudfSerialization.ColumnBufferProvider {
    private final DType dtype;
    private final long rowCount;
    private final long endOffset;
    private final JCudfSerialization.ColumnBufferProvider[] children;

    FakeOffsetsProvider(DType dtype, long rowCount, long endOffset) {
      this.dtype = dtype;
      this.rowCount = rowCount;
      this.endOffset = endOffset;
      // A nested provider must expose a real child for the children
      // traversal in the size calculation, which the accept-path tests
      // reach; the reject path throws before that traversal. The child
      // mirrors the parent's row count: a zero-row LIST has a zero-row
      // child, matching the real layout.
      this.children = dtype.isNestedType()
          ? new JCudfSerialization.ColumnBufferProvider[]{
              new FakeOffsetsProvider(DType.STRING, rowCount, 0)}
          : null;
    }

    @Override
    public DType getType() {
      return dtype;
    }

    @Override
    public long getNullCount() {
      return 0;
    }

    @Override
    public long getOffset(long index) {
      return index == 0 ? 0 : endOffset;
    }

    @Override
    public long getRowCount() {
      return rowCount;
    }

    @Override
    public HostMemoryBuffer getHostBufferFor(BufferType buffType) {
      // Not touched by the header size calculation, which is all these tests drive.
      return null;
    }

    @Override
    public long getBufferStartOffset(BufferType buffType) {
      return 0;
    }

    @Override
    public JCudfSerialization.ColumnBufferProvider[] getChildProviders() {
      return children;
    }

    @Override
    public void close() {
      // NOOP
    }
  }

  private static JCudfSerialization.SerializedTableHeader singleStringColumnHeader() {
    JCudfSerialization.SerializedColumnHeader column =
        new JCudfSerialization.SerializedColumnHeader(DType.STRING, 1, 0, null);
    return new JCudfSerialization.SerializedTableHeader(
        new JCudfSerialization.SerializedColumnHeader[]{column}, 1, 0);
  }

  /**
   * A single-column LIST table header whose declared row count must match the
   * provider row counts the test pairs with it: calcConcatHeader asserts
   * rowCount == headers.get(columnIdx).getRowCount() (sum of table-header
   * rows vs sum of provider rows).
   */
  private static JCudfSerialization.SerializedTableHeader singleListColumnHeader(long numRows) {
    JCudfSerialization.SerializedColumnHeader column =
        new JCudfSerialization.SerializedColumnHeader(DType.LIST, numRows, 0,
            new JCudfSerialization.SerializedColumnHeader[]{
                new JCudfSerialization.SerializedColumnHeader(DType.STRING, numRows, 0, null)});
    return new JCudfSerialization.SerializedTableHeader(
        new JCudfSerialization.SerializedColumnHeader[]{column}, (int) numRows, 0);
  }

  private static JCudfSerialization.SerializedTableHeader singleListColumnHeader() {
    return singleListColumnHeader(1);
  }

  /** Two STRING tables whose combined character-data bytes exceed the offset limit are rejected. */
  @Test
  public void testConcatStringDataLengthOverflowThrows() {
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleStringColumnHeader(), singleStringColumnHeader()};
    try (
         FakeOffsetsProvider first = new FakeOffsetsProvider(DType.STRING, 1, PER_TABLE_LENGTH);
         FakeOffsetsProvider second = new FakeOffsetsProvider(DType.STRING, 1, PER_TABLE_LENGTH)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(2 * PER_TABLE_LENGTH > MAX_CONCAT_OFFSETS);
      assertThrowsWithMessageMatching(IllegalArgumentException.class,
          "Concatenated STRING column 0 offsets are too large to serialize: 2147483648 bytes, "
              + "maximum supported is " + MAX_CONCAT_OFFSETS,
          () -> JCudfSerialization.calcConcatHeader(headers, providersPerColumn));
    }
  }

  /** Two LIST tables whose combined child row count exceeds the offset limit are rejected. */
  @Test
  public void testConcatListChildRowCountOverflowThrows() {
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleListColumnHeader(), singleListColumnHeader()};
    try (
         FakeOffsetsProvider first = new FakeOffsetsProvider(DType.LIST, 1, PER_TABLE_LENGTH);
         FakeOffsetsProvider second = new FakeOffsetsProvider(DType.LIST, 1, PER_TABLE_LENGTH)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(2 * PER_TABLE_LENGTH > MAX_CONCAT_OFFSETS);
      assertThrowsWithMessageMatching(IllegalArgumentException.class,
          "Concatenated LIST column 0 offsets are too large to serialize: 2147483648 child rows, "
              + "maximum supported is " + MAX_CONCAT_OFFSETS,
          () -> JCudfSerialization.calcConcatHeader(headers, providersPerColumn));
    }
  }

  /** STRING tables whose combined character-data bytes sit just under the limit concatenate. */
  @Test
  public void testConcatStringDataLengthBoundarySucceeds() {
    // The sum of string character-data bytes just under the limit is the
    // largest total the guard must still accept; the providers claim offsets
    // without backing allocations, so the full combined size is reachable
    // without the JVM ever allocating multi-gigabyte buffers.
    long bigLen = MAX_CONCAT_OFFSETS - 1;
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleStringColumnHeader(), singleStringColumnHeader()};
    try (
         FakeOffsetsProvider first = new FakeOffsetsProvider(DType.STRING, 1, bigLen / 2);
         FakeOffsetsProvider second =
             new FakeOffsetsProvider(DType.STRING, 1, bigLen - bigLen / 2)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(bigLen == MAX_CONCAT_OFFSETS - 1);
      JCudfSerialization.SerializedTableHeader result =
          JCudfSerialization.calcConcatHeader(headers, providersPerColumn);
      assertEquals(1, result.getNumColumns());
      assertEquals(2, result.getNumRows());
    }
  }

  /** Two multi-column tables with nulls round-trip through the real write/concat/read path. */
  @Test
  public void testConcatHappyPathRoundTrips() throws IOException {
    try (Table tableA = new Table.TestBuilder()
             .column("a", "b")
             .column(1L, null)
             .column(10L, 20L)
             .build();
         Table tableB = new Table.TestBuilder()
             .column((String) null, "c")
             .column(3L, null)
             .column(30L, 40L)
             .build()) {
      ByteArrayOutputStream bout = new ByteArrayOutputStream();
      JCudfSerialization.writeToStream(tableA, bout, 0, tableA.getRowCount());
      JCudfSerialization.writeToStream(tableB, bout, 0, tableB.getRowCount());
      DataInputStream din =
          new DataInputStream(new ByteArrayInputStream(bout.toByteArray()));
      JCudfSerialization.SerializedTableHeader[] headers =
          new JCudfSerialization.SerializedTableHeader[2];
      HostMemoryBuffer[] buffers = new HostMemoryBuffer[2];
      try {
        for (int i = 0; i < 2; i++) {
          headers[i] = new JCudfSerialization.SerializedTableHeader(din);
          buffers[i] = HostMemoryBuffer.allocate(headers[i].getDataLen());
          JCudfSerialization.readTableIntoBuffer(din, headers[i], buffers[i]);
        }
        try (Table expected = new Table.TestBuilder()
                 .column("a", "b", null, "c")
                 .column(1L, null, 3L, null)
                 .column(10L, 20L, 30L, 40L)
                 .build();
             Table result = JCudfSerialization.readAndConcat(headers, buffers)) {
          assertTablesAreEqual(expected, result);
        }
      } finally {
        for (HostMemoryBuffer buffer : buffers) {
          if (buffer != null) {
            buffer.close();
          }
        }
      }
    }
  }

  /** A single-table concat copies the first chunk verbatim and must round-trip unchanged. */
  @Test
  public void testConcatSingleTableRoundTrips() throws IOException {
    try (Table table = new Table.TestBuilder().column("a", "b", "c").build()) {
      ByteArrayOutputStream bout = new ByteArrayOutputStream();
      JCudfSerialization.writeToStream(table, bout, 0, table.getRowCount());
      DataInputStream din =
          new DataInputStream(new ByteArrayInputStream(bout.toByteArray()));
      JCudfSerialization.SerializedTableHeader[] headers =
          new JCudfSerialization.SerializedTableHeader[1];
      HostMemoryBuffer[] buffers = new HostMemoryBuffer[1];
      try {
        headers[0] = new JCudfSerialization.SerializedTableHeader(din);
        buffers[0] = HostMemoryBuffer.allocate(headers[0].getDataLen());
        JCudfSerialization.readTableIntoBuffer(din, headers[0], buffers[0]);
        try (Table result = JCudfSerialization.readAndConcat(headers, buffers)) {
          assertTablesAreEqual(table, result);
        }
      } finally {
        for (HostMemoryBuffer buffer : buffers) {
          if (buffer != null) {
            buffer.close();
          }
        }
      }
    }
  }

  /** LIST tables whose combined child row count sits just under the limit concatenate. */
  @Test
  public void testConcatListChildRowCountBoundarySucceeds() {
    // Split the boundary across two providers so each stays individually
    // representable, mirroring the STRING boundary test's shape.
    long bigLen = MAX_CONCAT_OFFSETS - 1;
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleListColumnHeader(), singleListColumnHeader()};
    try (
         FakeOffsetsProvider first = new FakeOffsetsProvider(DType.LIST, 1, bigLen / 2);
         FakeOffsetsProvider second =
             new FakeOffsetsProvider(DType.LIST, 1, bigLen - bigLen / 2)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(bigLen == MAX_CONCAT_OFFSETS - 1);
      JCudfSerialization.SerializedTableHeader result =
          JCudfSerialization.calcConcatHeader(headers, providersPerColumn);
      assertEquals(1, result.getNumColumns());
      assertEquals(2, result.getNumRows());
    }
  }

  /** A zero-row LIST provider contributes nothing to the child row count and must not reject. */
  @Test
  public void testConcatZeroRowCountListProviderDoesNotOverflow() {
    // A zero-row provider has no serialized offsets buffer, so its end offset
    // would be read from unrelated buffer bytes; the sum must ignore it and
    // stay under the limit, mirroring copyConcatOffsets skipping zero-row
    // providers.
    long bigLen = MAX_CONCAT_OFFSETS - 1;
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleListColumnHeader(0), singleListColumnHeader(1)};
    try (
         FakeOffsetsProvider zeroRow = new FakeOffsetsProvider(DType.LIST, 0, 0);
         FakeOffsetsProvider nearLimit = new FakeOffsetsProvider(DType.LIST, 1, bigLen)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{zeroRow, nearLimit}};
      assertTrue(bigLen < MAX_CONCAT_OFFSETS);
      JCudfSerialization.SerializedTableHeader result =
          JCudfSerialization.calcConcatHeader(headers, providersPerColumn);
      assertEquals(1, result.getNumColumns());
      assertEquals(1, result.getNumRows());
    }
  }

  /** Zero-row STRING tables skip the offsets handling entirely and concat cleanly. */
  @Test
  public void testConcatZeroRowCountStrings() throws IOException {
    try (ColumnVector emptyStrings = ColumnVector.fromStrings();
         Table table = new Table(emptyStrings)) {
      ByteArrayOutputStream bout = new ByteArrayOutputStream();
      JCudfSerialization.writeToStream(table, bout, 0, 0);
      JCudfSerialization.writeToStream(table, bout, 0, 0);
      DataInputStream din =
          new DataInputStream(new ByteArrayInputStream(bout.toByteArray()));
      JCudfSerialization.SerializedTableHeader[] headers =
          new JCudfSerialization.SerializedTableHeader[2];
      HostMemoryBuffer[] buffers = new HostMemoryBuffer[2];
      try {
        for (int i = 0; i < 2; i++) {
          headers[i] = new JCudfSerialization.SerializedTableHeader(din);
          buffers[i] = HostMemoryBuffer.allocate(headers[i].getDataLen());
          JCudfSerialization.readTableIntoBuffer(din, headers[i], buffers[i]);
        }
        try (Table result = JCudfSerialization.readAndConcat(headers, buffers)) {
          assertEquals(0, result.getRowCount());
          assertEquals(1, result.getNumberOfColumns());
          assertEquals(DType.STRING, result.getColumn(0).getType());
        }
      } finally {
        for (HostMemoryBuffer buffer : buffers) {
          if (buffer != null) {
            buffer.close();
          }
        }
      }
    }
  }
}
