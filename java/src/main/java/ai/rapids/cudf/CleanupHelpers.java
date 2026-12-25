/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Objects;

/** Utility methods for cleaning up resources during exception handling. */
final class CleanupHelpers {
  private CleanupHelpers() {}

  /**
   * Attach {@code secondary} to {@code primary} as a suppressed exception, unless it is {@code
   * primary} itself. Recording a suppressed exception allocates, so it can fail with {@link
   * OutOfMemoryError} when the heap is exhausted. That reporting failure is swallowed here so it
   * can neither mask {@code primary} nor stop the remaining cleanup attempts. The secondary
   * failure is dropped in that case, which is preferable to leaking the resources that have not
   * been closed yet.
   */
  static void addSuppressed(Throwable primary, Throwable secondary) {
    if (secondary != null && secondary != primary) {
      try {
        primary.addSuppressed(secondary);
      } catch (OutOfMemoryError reportingFailure) {
        // See above: failure reporting must not prevent the remaining closes.
      }
    }
  }

  /**
   * Close {@code resource} on a cleanup path, attaching any close-time failure
   * as a suppressed exception on {@code primary} so the original cause is
   * preserved. A close that throws {@code primary} itself adds nothing, since an
   * exception cannot suppress itself. No-op if {@code resource} is null.
   *
   * @throws NullPointerException if {@code primary} is null, before {@code resource} is closed
   */
  static void closeAndSuppress(AutoCloseable resource, Throwable primary) {
    Objects.requireNonNull(primary, "primary");
    if (resource == null) {
      return;
    }
    try {
      resource.close();
    } catch (Throwable closeFailure) {
      addSuppressed(primary, closeFailure);
    }
  }

  /**
   * Close every non-null element of {@code resources} on a cleanup path, even if an earlier close
   * fails, as {@link #closeAndSuppress} does for one resource. Close failures are added to
   * {@code primary} as suppressed exceptions, in order.
   *
   * @throws NullPointerException if {@code resources} or {@code primary} is null, before anything
   *         is closed
   */
  static void closeAllAndSuppress(AutoCloseable[] resources, Throwable primary) {
    closeAllAndSuppress(resources, 0, primary);
  }

  /**
   * Like {@link #closeAllAndSuppress(AutoCloseable[], Throwable)}, but only for the elements from
   * index {@code from} on, where {@code 0 <= from <= resources.length}.
   *
   * @throws NullPointerException if {@code resources} or {@code primary} is null, before anything
   *         is closed
   */
  static void closeAllAndSuppress(AutoCloseable[] resources, int from, Throwable primary) {
    Objects.requireNonNull(resources, "resources");
    Objects.requireNonNull(primary, "primary");
    for (int i = from; i < resources.length; i++) {
      closeAndSuppress(resources[i], primary);
    }
  }
}
