/*
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Tests for concatenating serialized tables where a single column's combined
 * offset range (string character data bytes, or the child row count a LIST
 * column's offsets refer to) exceeds what 32-bit offsets can represent. The
 * overflow cases use crafted providers that claim offsets without backing
 * allocations, so multi-gigabyte sizes are reachable without allocating them.
 */
public class JCudfSerializationConcatTest extends CudfTestBase {

  /**
   * Two of these summed cross Integer.MAX_VALUE, while each on its own stays
   * within the representable range.
   */
  private static final long PER_TABLE_LENGTH = (Integer.MAX_VALUE / 2) + 1;

  /**
   * The exact limit the guard enforces: sums strictly greater than this are
   * rejected, so this value itself is accepted.
   */
  private static final long MAX_CONCAT_OFFSETS = Integer.MAX_VALUE;

  /**
   * A provider that claims offsets without backing data allocations. Only the
   * header size calculation touches it: getOffset returns 0 for the first
   * index and the claimed end offset for every other index, which is all
   * getRawStringDataLength reads; a nested provider's child carries its own
   * row count and end offset, set independently of the parent's. The size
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
      this(dtype, rowCount, endOffset, rowCount);
    }

    FakeOffsetsProvider(DType dtype, long rowCount, long endOffset, long childRowCount) {
      this.dtype = dtype;
      this.rowCount = rowCount;
      this.endOffset = endOffset;
      // A nested provider must expose a real child for the children
      // traversal in the size calculation, which the accept-path tests
      // reach; the reject path throws before that traversal. The child
      // carries the independently claimed row count so the child-recursion
      // row-count guard is reachable without oversized parents.
      this.children = dtype.isNestedType()
          ? new JCudfSerialization.ColumnBufferProvider[]{
              new FakeOffsetsProvider(DType.STRING, childRowCount, 0)}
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

  /**
   * A single-column table header whose declared row count must match the
   * provider row counts the test pairs with it: calcConcatHeader asserts
   * rowCount == headers.get(columnIdx).getRowCount() (sum of table-header
   * rows vs sum of provider rows). The column headers themselves are unused
   * by calcConcatHeader.
   */
  private static JCudfSerialization.SerializedTableHeader singleColumnTableHeader(int numRows) {
    return new JCudfSerialization.SerializedTableHeader(
        new JCudfSerialization.SerializedColumnHeader[0], numRows, 0);
  }

  /** Two STRING tables whose combined character-data bytes exceed the offset limit are rejected. */
  @Test
  public void testConcatStringDataLengthOverflowThrows() {
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleColumnTableHeader(1), singleColumnTableHeader(1)};
    try (FakeOffsetsProvider first = new FakeOffsetsProvider(DType.STRING, 1, PER_TABLE_LENGTH);
         FakeOffsetsProvider second = new FakeOffsetsProvider(DType.STRING, 1, PER_TABLE_LENGTH)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(2 * PER_TABLE_LENGTH > MAX_CONCAT_OFFSETS);
      IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
          () -> JCudfSerialization.calcConcatHeader(headers, providersPerColumn));
      assertEquals("Concatenated STRING column 0 offsets are too large to serialize: 2147483648 bytes, "
              + "maximum supported is " + MAX_CONCAT_OFFSETS,
          e.getMessage());
    }
  }

  /**
   * LIST tables whose children's combined row count exceeds the batch row
   * limit are rejected by the child recursion's own row-count check, with
   * the child column named in the message.
   */
  @Test
  public void testConcatListChildRowCountOverflowThrows() {
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleColumnTableHeader(1), singleColumnTableHeader(1)};
    try (FakeOffsetsProvider first =
             new FakeOffsetsProvider(DType.LIST, 1, PER_TABLE_LENGTH, PER_TABLE_LENGTH);
         FakeOffsetsProvider second =
             new FakeOffsetsProvider(DType.LIST, 1, PER_TABLE_LENGTH, PER_TABLE_LENGTH)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{first, second}};
      assertTrue(2 * PER_TABLE_LENGTH > MAX_CONCAT_OFFSETS);
      IllegalArgumentException e = assertThrows(IllegalArgumentException.class,
          () -> JCudfSerialization.calcConcatHeader(headers, providersPerColumn));
      assertEquals("Cannot build a batch larger than 2147483647 rows: column 0.0",
          e.getMessage());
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
        singleColumnTableHeader(1), singleColumnTableHeader(1)};
    try (FakeOffsetsProvider first = new FakeOffsetsProvider(DType.STRING, 1, bigLen / 2);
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

  /**
   * A zero-row LIST provider's child carries zero rows, so the child
   * row-count sum ignores it and a near-limit sibling still concatenates.
   */
  @Test
  public void testConcatZeroRowCountListProviderDoesNotOverflow() {
    // A zero-row nested provider must survive the child traversal and the
    // accept path alongside a sibling whose child sits just under the limit.
    long bigLen = MAX_CONCAT_OFFSETS - 1;
    JCudfSerialization.SerializedTableHeader[] headers = {
        singleColumnTableHeader(0), singleColumnTableHeader(1)};
    try (FakeOffsetsProvider zeroRow = new FakeOffsetsProvider(DType.LIST, 0, 0);
         FakeOffsetsProvider nearLimit =
             new FakeOffsetsProvider(DType.LIST, 1, bigLen)) {
      JCudfSerialization.ColumnBufferProvider[][] providersPerColumn = {{zeroRow, nearLimit}};
      assertTrue(bigLen < MAX_CONCAT_OFFSETS);
      JCudfSerialization.SerializedTableHeader result =
          JCudfSerialization.calcConcatHeader(headers, providersPerColumn);
      assertEquals(1, result.getNumColumns());
      assertEquals(1, result.getNumRows());
    }
  }
}
