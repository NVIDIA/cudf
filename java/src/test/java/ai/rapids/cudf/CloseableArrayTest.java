/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Pure-Java tests for {@link CloseableArray}: no native resources are involved, so this does not
 * extend {@code CudfTestBase} and can run without a GPU.
 */
public class CloseableArrayTest {

  private static final class TrackingCloseable implements AutoCloseable {
    private final Throwable failure;
    private int closes;

    TrackingCloseable(Throwable failure) {
      this.failure = failure;
    }

    @Override
    public void close() throws Exception {
      closes++;
      if (failure instanceof Error) {
        throw (Error) failure;
      } else if (failure instanceof Exception) {
        throw (Exception) failure;
      }
    }
  }

  @Test
  void errorFromOneElementDoesNotLeakTheRest() {
    AssertionError primary = new AssertionError("first close");
    RuntimeException secondary = new IllegalStateException("second close");
    TrackingCloseable first = new TrackingCloseable(primary);
    TrackingCloseable second = new TrackingCloseable(secondary);
    TrackingCloseable third = new TrackingCloseable(null);
    TrackingCloseable[] backing = new TrackingCloseable[] {first, null, second, third};
    CloseableArray<TrackingCloseable> array = CloseableArray.wrap(backing);

    AssertionError thrown = assertThrows(AssertionError.class, array::close);
    // The caller's backing array is not cleared: they may track separately
    // retained references through it.
    assertArrayEquals(new TrackingCloseable[] {first, null, second, third}, backing);
    assertSame(primary, thrown);
    assertArrayEquals(new Throwable[] {secondary}, thrown.getSuppressed());
    assertEquals(1, first.closes);
    assertEquals(1, second.closes);
    assertEquals(1, third.closes);

    // Retrying is a no-op: nothing is closed a second time.
    array.close();
    assertEquals(1, first.closes);
    assertEquals(1, second.closes);
    assertEquals(1, third.closes);
  }

  @Test
  void pendingErrorIsPreservedWhenAnElementThrowsAnError() {
    RuntimeException pending = new IllegalStateException("pending");
    AssertionError elementFailure = new AssertionError("element close");
    TrackingCloseable first = new TrackingCloseable(elementFailure);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    RuntimeException thrown = assertThrows(RuntimeException.class, () -> array.close(pending));
    assertSame(pending, thrown);
    assertArrayEquals(new Throwable[] {elementFailure}, thrown.getSuppressed());
    assertEquals(1, first.closes);
    assertEquals(1, second.closes);
  }

  @Test
  void pendingErrorAsThrowableIsRethrownAsIs() {
    AssertionError pending = new AssertionError("pending");
    RuntimeException elementFailure = new IllegalStateException("element close");
    TrackingCloseable first = new TrackingCloseable(elementFailure);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    AssertionError thrown =
        assertThrows(AssertionError.class, () -> array.close((Throwable) pending));
    assertSame(pending, thrown);
    assertArrayEquals(new Throwable[] {elementFailure}, thrown.getSuppressed());
    assertEquals(1, second.closes);
  }

  @Test
  void checkedFailuresAreWrappedAndDoNotStopCleanup() {
    Exception checked = new Exception("checked close");
    AssertionError later = new AssertionError("later close");
    TrackingCloseable first = new TrackingCloseable(checked);
    TrackingCloseable second = new TrackingCloseable(later);
    TrackingCloseable third = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second, third});

    RuntimeException thrown = assertThrows(RuntimeException.class, array::close);
    assertSame(checked, thrown.getCause());
    assertArrayEquals(new Throwable[] {later}, thrown.getSuppressed());
    assertEquals(1, third.closes);
  }

  @Test
  void checkedPendingErrorIsWrappedWithElementFailuresSuppressed() {
    Exception pending = new Exception("pending");
    AssertionError elementFailure = new AssertionError("element close");
    TrackingCloseable first = new TrackingCloseable(elementFailure);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    RuntimeException thrown = assertThrows(RuntimeException.class, () -> array.close(pending));
    assertSame(pending, thrown.getCause());
    assertArrayEquals(new Throwable[] {elementFailure}, thrown.getSuppressed());
    assertEquals(1, second.closes);
  }

  @Test
  void elementThrowingThePendingErrorDoesNotSelfSuppress() {
    RuntimeException pending = new IllegalStateException("pending");
    TrackingCloseable first = new TrackingCloseable(pending);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    RuntimeException thrown = assertThrows(RuntimeException.class, () -> array.close(pending));
    assertSame(pending, thrown);
    assertEquals(0, thrown.getSuppressed().length);
    assertEquals(1, second.closes);
  }

  @Test
  void closeWithPendingErrorAfterReleaseReturnsWithoutClosing() {
    TrackingCloseable only = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {only});
    TrackingCloseable[] released = array.release();
    assertEquals(1, released.length);

    // Ownership transferred: close(pending) is a no-op, as before this change,
    // and the pending error remains the caller's to propagate.
    array.close(new IllegalStateException("pending"));
    array.close();
    assertEquals(0, only.closes);
  }

  @Test
  void checkedThrowableWithThrowingToStringDoesNotStopCleanup() {
    Throwable pending =
        new Throwable("pending") {
          @Override
          public String toString() {
            throw new IllegalStateException("broken toString");
          }
        };
    TrackingCloseable first = new TrackingCloseable(null);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    RuntimeException thrown =
        assertThrows(RuntimeException.class, () -> array.close(pending));
    assertSame(pending, thrown.getCause());
    assertEquals(1, first.closes);
    assertEquals(1, second.closes);
  }


  @Test
  void elementThrowingTheCheckedPendingErrorIsNotAlsoSuppressed() {
    Exception pending = new Exception("pending");
    TrackingCloseable first = new TrackingCloseable(pending);
    TrackingCloseable second = new TrackingCloseable(null);
    CloseableArray<TrackingCloseable> array =
        CloseableArray.wrap(new TrackingCloseable[] {first, second});

    RuntimeException thrown = assertThrows(RuntimeException.class, () -> array.close(pending));
    assertSame(pending, thrown.getCause());
    assertEquals(0, thrown.getSuppressed().length);
    assertEquals(1, second.closes);
  }

  @Test
  void closeAtSkipsNullSlotsAndWrapsCheckedFailures() {
    Exception checked =
        new Exception("checked close") {
          @Override
          public String toString() {
            throw new IllegalStateException("broken toString");
          }
        };
    TrackingCloseable only = new TrackingCloseable(checked);
    TrackingCloseable[] backing = new TrackingCloseable[] {null, only};
    CloseableArray<TrackingCloseable> array = CloseableArray.wrap(backing);

    array.closeAt(0);
    RuntimeException thrown = assertThrows(RuntimeException.class, () -> array.closeAt(1));
    assertSame(checked, thrown.getCause());
    assertEquals(1, only.closes);
    assertNull(backing[1]);
    // The slot was cleared before closing, so closing it again is a no-op.
    array.closeAt(1);
    assertEquals(1, only.closes);
  }
}
