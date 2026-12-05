/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/** Binary formats for device code linked into a JIT kernel. */
public enum LtoBinaryType {
  LTO_IR(0),
  FATBIN(1),
  PTX(2);

  private final int nativeId;

  LtoBinaryType(int nativeId) {
    this.nativeId = nativeId;
  }

  public int getNativeId() {
    return nativeId;
  }
}
