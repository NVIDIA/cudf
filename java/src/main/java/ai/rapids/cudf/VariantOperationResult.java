/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Objects;

/**
 * Owning result of a status-aware Variant extraction or cast.
 *
 * <p>The value and status columns have the same row count. The status column is a non-nullable
 * {@link DType#UINT8} column containing IDs defined by {@link VariantOperationStatus}. Both columns
 * are owned by this result and remain valid until it is closed. Callers must not close the returned
 * columns separately unless they first increment their reference counts with
 * {@link ColumnVector#incRefCount()}. A retained reference must then be closed separately.
 * Repeated or concurrent closes do not release either column more than once. A concurrent close
 * can return before another caller finishes cleanup. Reading or retaining columns must not race
 * with closing this result. After this result is closed, {@link #getValue()} and
 * {@link #getStatus()} throw {@link IllegalStateException}.
 * Both columns are closed even if a close callback throws. The first failure is rethrown and
 * subsequent distinct failures are suppressed.
 */
@Experimental
public final class VariantOperationResult implements AutoCloseable {
  private static final int VALUE_COLUMN_INDEX = 0;
  private static final int STATUS_COLUMN_INDEX = 1;

  // Volatile so that a getter called after close, on any thread, throws instead of returning a
  // closed column.
  private volatile ColumnVector[] columns;

  /**
   * Take ownership of a value handle followed by a status handle from native code. If this throws,
   * every handle has been freed and zeroed.
   *
   * @throws NullPointerException if {@code columnHandles} is null
   * @throws IllegalStateException unless exactly two handles are given
   */
  VariantOperationResult(long[] columnHandles) {
    Objects.requireNonNull(columnHandles, "columnHandles");
    columns = VariantUtils.toColumns(columnHandles, 2);
  }

  /**
   * On success, take ownership of {@code value} and {@code status}, which must be distinct; the
   * caller must not close them. If this throws, the caller still owns them.
   *
   * @throws NullPointerException if {@code value} or {@code status} is null
   * @throws IllegalArgumentException if {@code value} and {@code status} are the same column
   */
  VariantOperationResult(ColumnVector value, ColumnVector status) {
    Objects.requireNonNull(value, "value");
    Objects.requireNonNull(status, "status");
    if (value == status) {
      throw new IllegalArgumentException("value and status must be distinct columns");
    }
    columns = new ColumnVector[] {value, status};
  }

  /**
   * Return the operation value column.
   *
   * @return the value column, owned by this result
   * @throws IllegalStateException if this result is closed
   */
  public ColumnVector getValue() {
    return column(VALUE_COLUMN_INDEX);
  }

  /**
   * Return the non-nullable UINT8 operation status column.
   *
   * @return the status column, owned by this result
   * @throws IllegalStateException if this result is closed
   */
  public ColumnVector getStatus() {
    return column(STATUS_COLUMN_INDEX);
  }

  private ColumnVector column(int index) {
    ColumnVector[] current = columns;
    if (current == null) {
      throw new IllegalStateException("Variant operation result is closed");
    }
    return current[index];
  }

  @Override
  public void close() {
    // Detach atomically, but never hold the result monitor while invoking column callbacks.
    ColumnVector[] toClose;
    synchronized (this) {
      toClose = columns;
      columns = null;
    }
    if (toClose == null) {
      return;
    }
    for (int i = 0; i < toClose.length; i++) {
      try {
        toClose[i].close();
      } catch (Throwable failure) {
        // The first failure propagates, carrying the failures of the remaining closes.
        CleanupHelpers.closeAllAndSuppress(toClose, i + 1, failure);
        throw failure;
      }
    }
  }
}
