/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/** Null-mask policy for an individual transform output. */
public enum OutputNullability {
  /** Preserve null results, allocating a null mask when needed. */
  PRESERVE(0),
  /** Omit the null mask; the UDF must produce a valid value for every output row. */
  ALL_VALID(1);

  final int nativeId;

  OutputNullability(int nativeId) {
    this.nativeId = nativeId;
  }
}
