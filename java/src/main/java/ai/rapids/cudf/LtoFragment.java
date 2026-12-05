/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Objects;

/**
 * A compiled device module to link into a JIT kernel.
 *
 * The byte array is retained and must not be modified while the fragment is in use.
 */
public final class LtoFragment {
  private final LtoBinaryType binaryType;
  private final byte[] data;

  /** Create a fragment retaining the supplied module bytes in the given binary format. */
  public LtoFragment(LtoBinaryType binaryType, byte[] data) {
    this.binaryType = Objects.requireNonNull(binaryType, "binaryType");
    this.data = Objects.requireNonNull(data, "data");
  }

  /** Compile CUDA device source with C++20 and automatic precompiled headers. */
  public static LtoFragment compileCudaToLtoIr(String source) {
    return compileCudaToLtoIr(source, new String[0], new String[0], new String[0],
        true);
  }

  /**
   * Compile CUDA device source with explicit options.
   *
   * When PCH is enabled, headers used to build it must remain unchanged while it may be reused.
   *
   * @param source CUDA device source; include {@code <cudf/udf_includes.hpp>} for common UDF types
   * @param includeNames in-memory header names
   * @param includes matching header contents
   * @param includePaths include directories, searched before bundled headers
   * @param usePch whether to enable automatic precompiled headers
   * @return the compiled LTO IR fragment
   * @throws NullPointerException if any string, array, or array element is null
   * @throws IllegalArgumentException if header names and contents have different lengths
   * @throws CudfException if compilation fails
   */
  public static LtoFragment compileCudaToLtoIr(String source, String[] includeNames,
      String[] includes, String[] includePaths, boolean usePch) {
    Objects.requireNonNull(source, "source");
    requireNonNullStrings(includeNames, "includeNames");
    requireNonNullStrings(includes, "includes");
    requireNonNullStrings(includePaths, "includePaths");
    if (includeNames.length != includes.length) {
      throw new IllegalArgumentException("Header names and contents must have the same size");
    }
    NativeDepsLoader.loadNativeDeps();
    return new LtoFragment(LtoBinaryType.LTO_IR,
        compileCudaToLtoIrNative(source, includeNames, includes, includePaths, usePch));
  }

  private static void requireNonNullStrings(String[] values, String name) {
    Objects.requireNonNull(values, name);
    for (String value : values) {
      Objects.requireNonNull(value, name + " element");
    }
  }

  private static native byte[] compileCudaToLtoIrNative(String source, String[] includeNames,
      String[] includes, String[] includePaths, boolean usePch);

  /** @return the fragment's binary format */
  public LtoBinaryType getBinaryType() {
    return binaryType;
  }

  /** @return the retained fragment byte array */
  public byte[] getData() {
    return data;
  }
}
