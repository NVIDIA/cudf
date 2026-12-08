/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

/**
 * An NVTX counter reports a named numeric value over time within an
 * {@link NvtxScope} (category). Create it via {@link NvtxScope#makeCounter(String)} /
 * {@link NvtxScope#makeCounter(String, Type)}. Each call to {@code sample} records the
 * counter's current value at the current time, shown as a counter track in tools such
 * as Nsight Systems:
 * <pre>
 *   NvtxScope compressor = new NvtxScope("compressor");
 *   NvtxCounter reqQueue   = compressor.makeCounter("req queue (in MB)");
 *   NvtxCounter throughput = compressor.makeCounter("throughput (MB/sec)", NvtxCounter.Type.FLOAT64);
 *   ...
 *   reqQueue.sample(queuedMB);      // int64 value
 *   throughput.sample(mbPerSec);    // float64 value
 * </pre>
 *
 * <p>Counters are registered once and live for the lifetime of the process (NVTX
 * provides no way to unregister them), so there is intentionally no close/lifecycle.
 *
 * <p>All NVTX Java functionality is gated by the {@code ai.rapids.cudf.nvtx.enabled}
 * system property. When it is disabled these operations do not call NVTX.
 *
 * <p>Call {@code sample(long)} on an {@link Type#INT64} counter and {@code sample(double)} on a
 * {@link Type#FLOAT64} counter. A mismatch fails a Java assertion whether or not NVTX is enabled,
 * so it is caught by tests, which run with NVTX disabled.
 */
public class NvtxCounter {
  /** Value type of the counter. */
  public enum Type { INT64, FLOAT64 }

  private static final boolean isEnabled = Boolean.getBoolean("ai.rapids.cudf.nvtx.enabled");

  static {
    if (isEnabled) {
      NativeDepsLoader.loadNativeDeps();
    }
  }

  private final long counterId;
  private final Type type;

  /**
   * Package-private: counters are created through {@link NvtxScope#makeCounter(String)} /
   * {@link NvtxScope#makeCounter(String, Type)}.
   */
  NvtxCounter(String name, NvtxScope scope, Type type) {
    this.type = type;
    long scopeId = (scope == null) ? 0L : scope.getScopeId();
    this.counterId = isEnabled ? register(name, scopeId, type == Type.FLOAT64) : 0L;
  }

  /** The value type this counter was registered with. */
  public Type getType() {
    return type;
  }

  /** Record the current integer value of this counter. */
  public void sample(long value) {
    assert type == Type.INT64 : "sample(long) on a " + type + " counter";
    if (isEnabled) {
      sampleInt64(counterId, value);
    }
  }

  /** Record the current floating-point value of this counter. */
  public void sample(double value) {
    assert type == Type.FLOAT64 : "sample(double) on a " + type + " counter";
    if (isEnabled) {
      sampleFloat64(counterId, value);
    }
  }

  private static native long register(String name, long scopeId, boolean isFloat);
  private static native void sampleInt64(long counterId, long value);
  private static native void sampleFloat64(long counterId, double value);
}
