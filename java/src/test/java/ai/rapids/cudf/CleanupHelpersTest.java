/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class CleanupHelpersTest extends CudfTestBase {

  @Test
  void closeAndSuppressSkipsNullAndSelfSuppression() {
    RuntimeException primary = new IllegalStateException("primary");
    CleanupHelpers.closeAndSuppress(null, primary);
    CleanupHelpers.closeAndSuppress(() -> {
      throw primary;
    }, primary);
    RuntimeException other = new IllegalArgumentException("other");
    CleanupHelpers.closeAndSuppress(() -> {
      throw other;
    }, primary);
    assertArrayEquals(new Throwable[] {other}, primary.getSuppressed());
  }

  @Test
  void closeAndSuppressRejectsNullPrimaryBeforeClosing() {
    try (ColumnVector column = ColumnVector.fromInts(1)) {
      assertEquals("primary", assertThrows(NullPointerException.class,
          () -> CleanupHelpers.closeAndSuppress(column, null)).getMessage());
      assertEquals(1, column.getRefCount());
    }
  }

  @Test
  void closeAllAndSuppressRejectsNullArgumentsBeforeClosing() {
    try (ColumnVector column = ColumnVector.fromInts(1)) {
      ColumnVector[] columns = {column};
      assertEquals("primary", assertThrows(NullPointerException.class,
          () -> CleanupHelpers.closeAllAndSuppress(columns, null)).getMessage());
      // Checked up front, even when there is nothing to close.
      assertEquals("primary", assertThrows(NullPointerException.class,
          () -> CleanupHelpers.closeAllAndSuppress(new ColumnVector[0], null)).getMessage());
      assertEquals("resources", assertThrows(NullPointerException.class,
          () -> CleanupHelpers.closeAllAndSuppress(null, new IllegalStateException()))
          .getMessage());
      // Nothing was closed.
      assertEquals(1, column.getRefCount());
    }
  }

  @Test
  void closeAllAndSuppressStartsAtFrom() {
    try (ColumnVector kept = ColumnVector.fromInts(1)) {
      ColumnVector closed = ColumnVector.fromInts(2);
      try {
        RuntimeException primary = new IllegalStateException("primary");
        ColumnVector[] columns = {kept, closed};
        // Starting at the end closes nothing.
        CleanupHelpers.closeAllAndSuppress(columns, columns.length, primary);
        assertEquals(1, closed.getRefCount());
        CleanupHelpers.closeAllAndSuppress(columns, 1, primary);
        assertEquals(1, kept.getRefCount());
        assertEquals(0, closed.getRefCount());
        assertEquals(0, primary.getSuppressed().length);
      } finally {
        if (closed.getRefCount() > 0) {
          closed.close();
        }
      }
    }
  }

  @Test
  void closeAllAndSuppressContinuesPastFailingCloses() {
    // Each event handler runs after its column is freed, so a throwing handler models a close that
    // fails after releasing the memory.
    RuntimeException primary = new IllegalStateException("primary");
    RuntimeException first = new IllegalStateException("first close");
    RuntimeException middle = new IllegalArgumentException("middle close");
    AssertionError last = new AssertionError("last close");
    Throwable[] failures = {first, null, null, middle, primary, last};
    long before = Rmm.getTotalBytesAllocated();
    ColumnVector[] columns = new ColumnVector[failures.length];
    try {
      for (int i = 0; i < columns.length; i++) {
        // Slot 1 stays null and must be skipped.
        if (i != 1) {
          columns[i] = ColumnVector.fromInts(i);
        }
        Throwable failure = failures[i];
        if (failure != null) {
          columns[i].setEventHandler((column, refCount) -> {
            if (failure instanceof Error) {
              throw (Error) failure;
            }
            throw (RuntimeException) failure;
          });
        }
      }
      assertTrue(Rmm.getTotalBytesAllocated() > before);
      CleanupHelpers.closeAllAndSuppress(columns, primary);
      for (ColumnVector column : columns) {
        if (column != null) {
          assertEquals(0, column.getRefCount());
        }
      }
      assertEquals(before, Rmm.getTotalBytesAllocated());
      // Every failure other than primary is collected, in order; primary never suppresses itself.
      assertArrayEquals(new Throwable[] {first, middle, last}, primary.getSuppressed());
    } finally {
      // Also clean up if the loop stopped early.
      for (ColumnVector column : columns) {
        if (column != null) {
          column.setEventHandler(null);
          if (column.getRefCount() > 0) {
            column.close();
          }
        }
      }
    }
  }
}
