/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

public class TableCloseTest extends CudfTestBase {

  @Test
  void closeContinuesPastFailingColumnsAndRetryIsANoOp() {
    // Try-with-resources so the columns are released even if a later initializer
    // (the second column, or the table) throws during setup.
    try (ColumnVector first = ColumnVector.fromInts(1);
         ColumnVector second = ColumnVector.fromInts(2);
         Table table = new Table(first, second)) {
      AssertionError primary = new AssertionError("first column close");
      RuntimeException secondary = new IllegalStateException("second column close");
      try {
        // Each event handler runs as its column is closed, so a throwing handler models a close
        // that fails partway through teardown. The table holds one reference to each column on
        // top of the reference held here, so a closed-by-the-table column is back to a refcount
        // of 1.
        first.setEventHandler((column, refCount) -> {
          throw primary;
        });
        second.setEventHandler((column, refCount) -> {
          throw secondary;
        });

        AssertionError thrown = assertThrows(AssertionError.class, table::close);
        assertSame(primary, thrown);
        assertArrayEquals(new Throwable[] {secondary}, thrown.getSuppressed());
        // The second column was closed even though the first one failed.
        assertEquals(1, first.getRefCount());
        assertEquals(1, second.getRefCount());

        // Retrying neither throws nor closes anything again.
        table.close();
        assertEquals(1, first.getRefCount());
        assertEquals(1, second.getRefCount());
      } finally {
        // Reset before the try-with-resources closes second/first, so those closes
        // do not throw the handlers' failures again.
        first.setEventHandler(null);
        second.setEventHandler(null);
      }
    }
  }
}
