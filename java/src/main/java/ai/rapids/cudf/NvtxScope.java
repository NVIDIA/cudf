/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

/**
 * An NVTX scope groups a set of {@link NvtxCounter}s under a named, hierarchical
 * path (a "category"), e.g. "compressor". Counters are created from the scope via
 * {@link #makeCounter(String)} / {@link #makeCounter(String, NvtxCounter.Type)} and
 * are shown grouped under it in tools such as Nsight Systems.
 *
 * <p>Scopes and counters are registered once and live for the lifetime of the process
 * (NVTX provides no way to unregister them), so there is intentionally no close/lifecycle:
 * create a scope and its counters once and sample the counters over the run.
 *
 * <pre>
 *   NvtxScope compressor = new NvtxScope("compressor");
 *   NvtxCounter reqQueue   = compressor.makeCounter("req queue (in MB)");
 *   NvtxCounter throughput = compressor.makeCounter("throughput (MB/sec)",
 *                                                   NvtxCounter.Type.FLOAT64);
 *   ...
 *   reqQueue.sample(queuedMB);
 *   throughput.sample(mbPerSec);
 * </pre>
 *
 * <p>Nested categories are created by passing a parent scope:
 * {@code new NvtxScope("zstd", compressor)} registers path {@code "compressor/zstd"}.
 *
 * <p>All NVTX Java functionality is gated by the {@code ai.rapids.cudf.nvtx.enabled}
 * system property; when disabled these operations are no-ops.
 */
public class NvtxScope {
  private static final boolean isEnabled = Boolean.getBoolean("ai.rapids.cudf.nvtx.enabled");

  static {
    if (isEnabled) {
      NativeDepsLoader.loadNativeDeps();
    }
  }

  private final long scopeId;

  /** Register a top-level scope (child of the NVTX root). */
  public NvtxScope(String path) {
    this(path, 0L);
  }

  /** Register a scope whose {@code path} is relative to {@code parent}. */
  public NvtxScope(String path, NvtxScope parent) {
    this(path, parent == null ? 0L : parent.scopeId);
  }

  private NvtxScope(String path, long parentScopeId) {
    this.scopeId = isEnabled ? register(path, parentScopeId) : 0L;
  }

  /** The registered NVTX scope id, used when registering counters against this scope. */
  long getScopeId() {
    return scopeId;
  }

  /** Create an {@link NvtxCounter.Type#INT64} counter named {@code name} in this scope. */
  public NvtxCounter makeCounter(String name) {
    return makeCounter(name, NvtxCounter.Type.INT64);
  }

  /** Create a counter named {@code name} of the given {@code type} in this scope. */
  public NvtxCounter makeCounter(String name, NvtxCounter.Type type) {
    return new NvtxCounter(name, this, type);
  }

  private static native long register(String path, long parentScopeId);
}
