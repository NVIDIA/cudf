/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

/**
 * Rounding modes supported by decimal division.
 *
 * NOTE: This must be kept in sync with `cudf::rounding_method` in cudf/round.hpp!
 */
public enum RoundMode {
  /**
   * Round towards the nearest neighbor. If both neighbors are equidistant, round away from zero.
   * This is the same rounding as {@link java.math.RoundingMode#HALF_UP}.
   */
  HALF_UP(0),
  /**
   * Round towards the nearest neighbor. If both neighbors are equidistant, round towards the even
   * neighbor. This is the same rounding as {@link java.math.RoundingMode#HALF_EVEN}.
   */
  HALF_EVEN(1);

  final int nativeId;

  RoundMode(int nativeId) { this.nativeId = nativeId; }
}
