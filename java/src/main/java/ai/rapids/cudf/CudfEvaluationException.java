/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package ai.rapids.cudf;

/** A row evaluation error reported by libcudf, with context when available. */
public final class CudfEvaluationException extends CudfException {
  // Values from cudf::errc. Keep unknown and user-defined codes intact.
  public static final int DIVISION_BY_ZERO = 1;
  public static final int ARITHMETIC_OVERFLOW = 2;

  private final int errorCode;
  private final int rowIndex;
  private final String operatorName;
  private final Integer expressionId;

  CudfEvaluationException(String message, int errorCode, int rowIndex, String operatorName,
                          boolean hasExpressionId, int expressionId) {
    super(message);
    this.errorCode = errorCode;
    this.rowIndex = rowIndex;
    this.operatorName = operatorName;
    this.expressionId = hasExpressionId ? expressionId : null;
  }

  /** @return the libcudf error code */
  public int getErrorCode() {
    return errorCode;
  }

  /** @return the zero-based logical input row (left row for joins), or -1 if unavailable */
  public int getRowIndex() {
    return rowIndex;
  }

  /** @return the operator name or UDF symbol, or null if unavailable */
  public String getOperatorName() {
    return operatorName;
  }

  /** @return the caller-provided expression ID, or null if none was provided */
  public Integer getExpressionId() {
    return expressionId;
  }
}
