/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class NvtxTest {
  @Test
  public void testNvtxStartEndEnclosed() {
    NvtxUniqueRange range1 = new NvtxUniqueRange("start/end", NvtxColor.RED);
    NvtxUniqueRange range2 = new NvtxUniqueRange("enclosed start/end", NvtxColor.BLUE);
    range2.close();
    range1.close();
  }

  @Test
  public void testNvtxStartEndCloseOutOfOrder() {
    NvtxUniqueRange range1 = new NvtxUniqueRange("start/end closes first", NvtxColor.RED);
    NvtxUniqueRange range2 = new NvtxUniqueRange("start/end closes later", NvtxColor.BLUE);
    range1.close();
    range2.close();
  }

  @Test
  public void testNvtxPushPop() {
    try(NvtxRange range1 = new NvtxRange("push/pop", NvtxColor.RED)) {
      try(NvtxRange range2 = new NvtxRange("enclosed push/pop", NvtxColor.BLUE)) {
      }
    }
  }

  @Test
  public void testNvtxPushPopEnclosingStartEnd() {
    try(NvtxRange range1 = new NvtxRange("push/pop", NvtxColor.RED)) {
      NvtxUniqueRange range2 = new NvtxUniqueRange("enclosed start/end", NvtxColor.BLUE);
      range2.close();
    }
  }

  @Test
  public void testNvtxPushPopAndStartEndCloseOutOfOrder() {
    NvtxUniqueRange range2;
    try(NvtxRange range1 = new NvtxRange("push/pop closes first", NvtxColor.RED)) {
      range2 = new NvtxUniqueRange("start/end closes later", NvtxColor.BLUE);
    }
    range2.close();
  }

  @Test
  public void testNvtxUniqueRangeCloseMultipleTimes() {
    NvtxUniqueRange range = new NvtxUniqueRange("range", NvtxColor.RED);
    range.close();
    assertThrows(IllegalStateException.class, () -> {
      range.close();
    });
  }

  // Only exercises the API. Whether the scopes and counter samples reach a profiler can only be
  // checked by running under nsys, which these tests do not do.
  @Test
  public void testNvtxCountersInNestedScopes() {
    NvtxScope parent = new NvtxScope("test scope");
    NvtxScope child = new NvtxScope("child", parent);
    NvtxCounter ints = child.makeCounter("ints");
    NvtxCounter doubles = child.makeCounter("doubles", NvtxCounter.Type.FLOAT64);
    assertEquals(NvtxCounter.Type.INT64, ints.getType());
    assertEquals(NvtxCounter.Type.FLOAT64, doubles.getType());
    for (int i = 0; i < 10; i++) {
      ints.sample(i);
      doubles.sample(i / 2.0);
    }
    assertThrows(AssertionError.class, () -> ints.sample(1.0));
    assertThrows(AssertionError.class, () -> doubles.sample(1L));
  }
}
