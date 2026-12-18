/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

/**
 * How an operation handles rows that fail, such as a division by zero or an overflow.
 *
 * NOTE: This must be kept in sync with `cudf::error_policy` in cudf/types.hpp!
 */
public enum ErrorPolicy {
  /** The operation throws a {@link CudfException} if any row fails. */
  PROPAGATE(0),
  /** Rows that fail are null in the output. */
  NULLIFY(1);

  final int nativeId;

  ErrorPolicy(int nativeId) { this.nativeId = nativeId; }
}
