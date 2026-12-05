/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.Objects;

/**
 * Type, null-mask policy, and optional string offsets for one output of
 * {@link Table#transform(TransformUDF, ColumnView[], TransformOutput...)}.
 * Offsets are borrowed and must remain open until the transform returns; this descriptor does
 * not own them. The result receives its own copy.
 */
public final class TransformOutput {
  private final DType type;
  private final OutputNullability nullability;
  private final ColumnView stringOffsets;

  /**
   * Create an output that preserves null results and lets the UDF return string views.
   * @param type output column type
   */
  public TransformOutput(DType type) {
    this(type, OutputNullability.PRESERVE, null);
  }

  /**
   * Create an output with an explicit null-mask policy.
   * @param type output column type
   * @param nullability output null-mask policy
   */
  public TransformOutput(DType type, OutputNullability nullability) {
    this(type, nullability, null);
  }

  /**
   * Create an output, optionally supplying the offsets of a STRING column. With offsets the
   * UDF receives a {@code cudf::mutable_string_view*} (wrapped in {@code cuda::std::optional}
   * for null-aware UDFs) pointing into the result's characters. It must fill the entire slot.
   * Offsets must start at zero and be non-decreasing; their values are not checked. Slots for
   * null results must have zero length. Without offsets, the UDF returns a
   * {@code cudf::string_view} whose device characters are copied into the result.
   * @param type output column type
   * @param nullability output null-mask policy
   * @param stringOffsets optional INT32 offsets with no nulls and one more row than the result
   * @throws IllegalArgumentException for unsupported output types or invalid offsets metadata
   */
  public TransformOutput(DType type, OutputNullability nullability, ColumnView stringOffsets) {
    this.type = Objects.requireNonNull(type, "type");
    this.nullability = Objects.requireNonNull(nullability, "nullability");
    if (type.getSizeInBytes() == 0 && !type.equals(DType.STRING)) {
      throw new IllegalArgumentException(
          "transform only supports fixed-width and STRING output types, got " + type);
    }
    if (stringOffsets != null) {
      if (stringOffsets.getNativeView() == 0) {
        throw new IllegalStateException("String offsets are closed");
      }
      if (!type.equals(DType.STRING)) {
        throw new IllegalArgumentException(
            "string offsets are only supported for STRING output, got " + type);
      }
      // Java's string accessors currently require INT32 offsets.
      if (!stringOffsets.getType().equals(DType.INT32)) {
        throw new IllegalArgumentException(
            "string offsets must be INT32, got " + stringOffsets.getType());
      }
      if (stringOffsets.getNullCount() != 0) {
        throw new IllegalArgumentException("string offsets must not have nulls");
      }
    }
    this.stringOffsets = stringOffsets;
  }

  /** @return the output column type */
  public DType getType() {
    return type;
  }

  /** @return the output null-mask policy */
  public OutputNullability getNullability() {
    return nullability;
  }

  /** @return the borrowed string offsets, or null */
  public ColumnView getStringOffsets() {
    return stringOffsets;
  }
}
