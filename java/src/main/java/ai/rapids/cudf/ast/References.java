/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

final class References {
  private References() {}

  /**
   * Keeps {@code object} strongly reachable until this point, so GC cannot reclaim it and run its
   * finalization ({@code Object#finalize}, or a {@code ReferenceQueue} as in
   * {@link ai.rapids.cudf.MemoryCleaner}) while a native call still uses memory it owns. Call it
   * after any native call given a handle or address owned by {@code object}, usually in a
   * {@code finally} block to cover all exit paths.
   * See {@code java.lang.ref.Reference#reachabilityFence} for details.
   */
  static void reachabilityFence(Object object) {
    if (object != null) {
      synchronized (object) {
        // The monitor operation is a Java 8 reachability fence.
        // TODO replace with java.lang.ref.Reference.reachabilityFence when we move to Java 9+.
      }
    }
  }
}
