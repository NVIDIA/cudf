/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;

/**
 * Exercises the selection-parameterized groupby aggregate JNI end to end: sources, column
 * bindings, and row selections built on device buffers, mirroring the workload shape of four
 * group keys with four SUM partials over two sources.
 */
public class SelectedAggregateTest extends CudfTestBase {

  private static DeviceMemoryBuffer intBuffer(int[] values) {
    DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate((long) values.length * 4);
    try (HostMemoryBuffer host = HostMemoryBuffer.allocate((long) values.length * 4)) {
      for (int i = 0; i < values.length; i++) {
        host.setInt(i * 4L, values[i]);
      }
      Cuda.memcpy(dev.getAddress(), host.getAddress(), dev.getLength(),
                  CudaMemcpyKind.HOST_TO_DEVICE);
    }
    return dev;
  }

  private static DeviceMemoryBuffer presenceBuffer(boolean[] present) {
    int words = (present.length + 31) / 32;
    DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate((long) words * 4);
    try (HostMemoryBuffer host = HostMemoryBuffer.allocate((long) words * 4)) {
      for (int w = 0; w < words; w++) {
        int mask = 0;
        for (int b = 0; b < 32 && w * 32 + b < present.length; b++) {
          if (present[w * 32 + b]) {
            mask |= (1 << b);
          }
        }
        host.setInt(w * 4L, mask);
      }
      Cuda.memcpy(dev.getAddress(), host.getAddress(), dev.getLength(),
                  CudaMemcpyKind.HOST_TO_DEVICE);
    }
    return dev;
  }

  private static void assertTablesEqual(Table expected, Table actual) {
    assertEquals(expected.getNumberOfColumns(), actual.getNumberOfColumns());
    assertEquals(expected.getRowCount(), actual.getRowCount());
    for (int i = 0; i < expected.getNumberOfColumns(); i++) {
      assertColumnsAreEqual(expected.getColumn(i), actual.getColumn(i), "column " + i);
    }
  }

  /**
   * The workload shape: four group keys spread over two sources plus SUM partials for three
   * INT64 and one FLOAT64 measure. A duplicate key pair crosses rows, and one selection row is
   * absent on its second axis so its measure contribution is null.
   */
  @Test
  void testWorkloadShapeFourKeysFourSumsTwoSources() {
    try (Table s0 = new Table.TestBuilder()
            .column(10L, 20L, 30L, 30L, 40L)
            .column(1, 1, 2, 2, 2)
            .column(100, 100, 200, 200, 200)
            .column(1L, 2L, 4L, 8L, 16L)
            .column(10L, 20L, 40L, 80L, 160L)
            .column(100L, 200L, 400L, 800L, 1600L)
            .build();
         Table s1 = new Table.TestBuilder()
            .column(7, 8, 9, 10)
            .column(0.5, 1.5, 2.5, 3.5)
            .build();
         Selection rows = Selection.explicitMap(
                               intBuffer(new int[]{0, 1, 2, 2}),
                               presenceBuffer(new boolean[]{true, true, true, true}), true)
                               .addExplicitAxis(intBuffer(new int[]{0, 1, 2, 2}),
                                   presenceBuffer(new boolean[]{true, true, false, true}), true);
         SelectedTable selected = new SelectedTable(new Table[]{s0, s1},
             new int[]{0, 0, 0, 1, 0, 0, 0, 1}, new int[]{0, 1, 2, 0, 3, 4, 5, 1}, rows);
         Table result = Table.groupByAggregateSelected(selected,
             new int[]{0, 1, 2, 3}, false,
             GroupByAggregation.sum().onColumn(4),
             GroupByAggregation.sum().onColumn(5),
             GroupByAggregation.sum().onColumn(6),
             GroupByAggregation.sum().onColumn(7));
         Table sorted = result.orderBy(OrderByArg.asc(0), OrderByArg.asc(1),
                                       OrderByArg.asc(2), OrderByArg.asc(3, true));
         Table expected = new Table.TestBuilder()
             .column(10L, 20L, 30L, 30L)
             .column(1, 1, 2, 2)
             .column(100, 100, 200, 200)
             .column(7, 8, (Integer) null, 9)
             .column(1L, 2L, 4L, 4L)
             .column(10L, 20L, 40L, 40L)
             .column(100L, 200L, 400L, 400L)
             .column(0.5, 1.5, (Double) null, 2.5)
             .build()) {
        assertEquals(8, result.getNumberOfColumns());
        assertEquals(4, result.getRowCount());
        assertTablesEqual(expected, sorted);
      }
  }

  /**
   * A selection row absent on its only axis reads as null in every bound column: the null key
   * still forms a group under the default null policy, and its all-null measure sums to null
   * rather than zero.
   */
  @Test
  void testAllAbsentRowYieldsNullKeyAndNullSum() {
    try (Table s = new Table.TestBuilder()
            .column(5)
            .column(7L)
            .build();
         Selection rows = Selection.explicitMap(intBuffer(new int[]{0}),
                                                presenceBuffer(new boolean[]{false}), false);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows);
         Table result = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.sum().onColumn(1));
         Table sorted = result.orderBy(OrderByArg.asc(1));
         Table expected = new Table.TestBuilder()
             .column((Integer) null)
             .column((Long) null)
             .build()) {
        assertEquals(2, result.getNumberOfColumns());
        assertTablesEqual(expected, sorted);
      }
  }

  /**
   * An absent selection row counts in COUNT_ALL but not in COUNT_VALID.
   */
  @Test
  void testCountAllVersusCountValidOverAbsentRows() {
    try (Table s = new Table.TestBuilder()
            .column(1, 2)
            .column(10L, 20L)
            .build();
         Selection rows = Selection.explicitMap(intBuffer(new int[]{0, 1}),
                                                presenceBuffer(new boolean[]{false, true}),
                                                false);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows);
         Table countAll = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.count(NullPolicy.INCLUDE).onColumn(1));
         Table countValid = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.count().onColumn(1));
         Table expectedAll = new Table.TestBuilder()
             .column((Integer) null, 2)
             .column(1, 1)
             .build();
         Table expectedValid = new Table.TestBuilder()
             .column((Integer) null, 2)
             .column(0, 1)
             .build()) {
      assertEquals(2, countAll.getNumberOfColumns());
      assertEquals(2, countValid.getNumberOfColumns());
      assertTablesEqual(expectedAll, countAll.orderBy(OrderByArg.asc(0, true)));
      assertTablesEqual(expectedValid, countValid.orderBy(OrderByArg.asc(0, true)));
    }
  }

  /**
   * Null keys stay grouped under the default policy and drop out when ignored; the selection
   * is a plain identity over one source.
   */
  @Test
  void testIdentitySelectionNullKeyPolicy() {
    try (Table s = new Table.TestBuilder()
            .column(1, (Integer) null, 2)
            .column(1L, 2L, 3L)
            .build();
         Selection rows = Selection.identity(3);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows);
         Table included = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.sum().onColumn(1));
         Table includedSorted = included.orderBy(OrderByArg.asc(1));
         Table expectedIncluded = new Table.TestBuilder()
             .column(1, (Integer) null, 2)
             .column(1L, 2L, 3L)
             .build();
         Table excluded = Table.groupByAggregateSelected(selected, new int[]{0}, true,
             GroupByAggregation.sum().onColumn(1));
         Table excludedSorted = excluded.orderBy(OrderByArg.asc(1));
         Table expectedExcluded = new Table.TestBuilder()
             .column(1, 2)
             .column(1L, 3L)
             .build()) {
      assertTablesEqual(expectedIncluded, includedSorted);
      assertTablesEqual(expectedExcluded, excludedSorted);
    }
  }

  /**
   * The call is stateless: repeated invocations on the same sources and selection return the
   * same partial buffer.
   */
  @Test
  void testRepeatedCallsAreStateless() {
    try (Table s = new Table.TestBuilder()
            .column(1, 2, 1)
            .column(5L, 6L, 7L)
            .build();
         Selection rows = Selection.identity(3);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows);
         Table first = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.sum().onColumn(1));
         Table second = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.sum().onColumn(1));
         Table expected = new Table.TestBuilder()
             .column(1, 2)
             .column(12L, 6L)
             .build()) {
      assertTablesEqual(expected, first.orderBy(OrderByArg.asc(0)));
      assertTablesEqual(expected, second.orderBy(OrderByArg.asc(0)));
    }
  }

  /**
   * An unsupported aggregation on the selected path is rejected rather than silently computed.
   */
  @Test
  void testUnsupportedAggregationRejected() {
    try (Table s = new Table.TestBuilder()
            .column(1, 2)
            .column(5L, 6L)
            .build();
         Selection rows = Selection.identity(2);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows)) {
      assertThrows(CudfException.class, () -> {
        try (Table ignored = Table.groupByAggregateSelected(selected, new int[]{0}, false,
            GroupByAggregation.mean().onColumn(1))) {
        }
      });
    }
  }

  /**
   * An empty selection yields zero groups rather than an error, with the full partial schema
   * still present.
   */
  @Test
  void testEmptySelectionYieldsZeroGroups() {
    try (Table s = new Table.TestBuilder()
            .column(new Integer[0])
            .column(new Long[0])
            .build();
         Selection rows = Selection.explicitMap(intBuffer(new int[0]), null, false);
         SelectedTable selected = new SelectedTable(new Table[]{s}, new int[]{0, 0},
                                                    new int[]{0, 1}, rows);
         Table result = Table.groupByAggregateSelected(selected, new int[]{0}, false,
             GroupByAggregation.sum().onColumn(1))) {
      assertEquals(2, result.getNumberOfColumns());
      assertEquals(0, result.getRowCount());
    }
  }

  /**
   * Malformed selections are rejected before any native work: a binding naming a nonexistent
   * source, or a selection whose axis count does not match the source count.
   */
  @Test
  void testMalformedSelectedTableRejected() {
    try (Table s = new Table.TestBuilder()
            .column(1)
            .column(5L)
            .build()) {
      assertThrows(IllegalArgumentException.class, () -> {
        Selection rows = Selection.identity(1);
        new SelectedTable(new Table[]{s}, new int[]{2, 0}, new int[]{0, 1}, rows).close();
      });
      assertThrows(IllegalArgumentException.class, () -> {
        Selection rows = Selection.identity(1).addIdentityAxis();
        new SelectedTable(new Table[]{s}, new int[]{0, 0}, new int[]{0, 1}, rows).close();
      });
    }
  }
}
