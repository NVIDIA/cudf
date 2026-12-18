/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

/**
 * Widths of the intermediate value that decimal division rescales the dividend into.
 *
 * NOTE: This must be kept in sync with `cudf::decimal_intermediate` in
 * cudf/fixed_point/math_ops.hpp!
 */
public enum DecimalIntermediate {
  /**
   * 64 bits if both inputs and the output are DECIMAL32, otherwise 128 bits. A row fails if the
   * magnitude of its rescaled dividend overflows this width, even if the quotient would fit in
   * the output type.
   */
  STANDARD(0),
  /**
   * 256 bits, used only as a fallback. Each row is first computed at the {@link #STANDARD} width,
   * and only a row whose rescaled dividend overflows it is recomputed in 256 bits. Rows that
   * succeed with {@link #STANDARD} give the same result either way. A row fails only if the
   * divisor is zero or the quotient doesn't fit in the output type.
   */
  WIDE(1);

  final int nativeId;

  DecimalIntermediate(int nativeId) { this.nativeId = nativeId; }
}
