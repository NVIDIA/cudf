/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Objects;

/** A named device function and its fragments, following the CUDF UDF ABI. */
public final class TransformUDF {
  private final String symbol;
  private final LtoFragment[] fragments;
  private final boolean nullAware;
  private final boolean indexed;

  /** Create a non-null-aware, unindexed UDF from its exported symbol and fragments. */
  public TransformUDF(String symbol, LtoFragment... fragments) {
    this(symbol, false, false, fragments);
  }

  /**
   * Create a UDF with explicit null-awareness and indexing.
   * @param symbol exact exported device symbol, expressible as a CUDA identifier
   * @param nullAware whether column and output values use {@code cuda::std::optional}
   * @param indexed whether a logical row index is the first input after the output pointer
   * @param fragments compiled fragments defining the function and its dependencies
   */
  public TransformUDF(String symbol, boolean nullAware, boolean indexed,
                      LtoFragment... fragments) {
    this.symbol = Objects.requireNonNull(symbol, "symbol");
    Objects.requireNonNull(fragments, "fragments");
    this.fragments = fragments.clone();
    for (LtoFragment fragment : this.fragments) {
      Objects.requireNonNull(fragment, "fragment");
    }
    this.nullAware = nullAware;
    this.indexed = indexed;
  }

  /** @return the device symbol */
  public String getSymbol() {
    return symbol;
  }

  /** @return a copy of the fragments */
  public LtoFragment[] getFragments() {
    return fragments.clone();
  }

  /** @return whether column and output values use {@code cuda::std::optional} */
  public boolean isNullAware() {
    return nullAware;
  }

  /** @return whether a logical row index is the first input after the output pointer */
  public boolean isIndexed() {
    return indexed;
  }
}
