/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

import java.util.EnumSet;
import java.util.Objects;

import static ai.rapids.cudf.References.reachabilityFence;

/**
 * Utility methods for cuDF's experimental Parquet Variant extraction APIs.
 */
public class VariantUtils {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  // Keep in sync with the target types accepted by cuDF Variant extraction/cast:
  // cpp/include/cudf/io/experimental/variant.hpp and
  // cpp/src/io/parquet/experimental/variant_extract.cu:is_variant_castable.
  private static final EnumSet<DType.DTypeEnum> SUPPORTED_TYPE_IDS = EnumSet.of(
      DType.DTypeEnum.STRING, DType.DTypeEnum.INT8, DType.DTypeEnum.INT16,
      DType.DTypeEnum.INT32, DType.DTypeEnum.INT64, DType.DTypeEnum.FLOAT32,
      DType.DTypeEnum.FLOAT64, DType.DTypeEnum.BOOL8, DType.DTypeEnum.DECIMAL32,
      DType.DTypeEnum.DECIMAL64, DType.DTypeEnum.DECIMAL128,
      DType.DTypeEnum.TIMESTAMP_MICROSECONDS, DType.DTypeEnum.TIMESTAMP_NANOSECONDS);

  private VariantUtils() {}

  private static void validateTargetType(DType targetType) {
    Objects.requireNonNull(targetType, "targetType");
    if (!SUPPORTED_TYPE_IDS.contains(targetType.getTypeId())) {
      throw new IllegalArgumentException("unsupported Variant target type: " + targetType +
          "; supported type IDs are " + SUPPORTED_TYPE_IDS);
    }
  }

  /**
   * Calls native code on {@code priorStatus}'s view, so callers must run it inside the {@code try}
   * whose {@code finally} fences {@code priorStatus}.
   */
  private static void validatePriorStatus(ColumnView values, ColumnView priorStatus) {
    Objects.requireNonNull(priorStatus, "priorStatus");
    if (!DType.UINT8.equals(priorStatus.getType())) {
      throw new IllegalArgumentException(
          "prior Variant status must have type UINT8, found " + priorStatus.getType());
    }
    if (values.getRowCount() != priorStatus.getRowCount()) {
      throw new IllegalArgumentException(
          "prior Variant status row count must match the value row count");
    }
    if (ColumnView.getNativeValidityAddress(priorStatus.getNativeView()) != 0) {
      throw new IllegalArgumentException(
          "prior Variant status must not have a validity buffer, even when all rows are valid");
    }
  }

  private static void validatePaths(String[] paths) {
    Objects.requireNonNull(paths, "paths");
    for (int i = 0; i < paths.length; i++) {
      // Not requireNonNull: that would build the message for every element.
      if (paths[i] == null) {
        throw new NullPointerException("paths[" + i + "]");
      }
    }
  }

  /** Native type ids and scales of validated target types, parallel to the paths. */
  private static final class NativeTypes {
    final int[] typeIds;
    final int[] scales;

    NativeTypes(int count) {
      typeIds = new int[count];
      scales = new int[count];
    }
  }

  /** Validate {@code targetTypes} and return each type's native id and scale. */
  private static NativeTypes validateTargetTypes(DType[] targetTypes, int numPaths) {
    Objects.requireNonNull(targetTypes, "targetTypes");
    if (targetTypes.length != numPaths) {
      throw new IllegalArgumentException("targetTypes length " + targetTypes.length +
          " does not match paths length " + numPaths);
    }
    NativeTypes types = new NativeTypes(numPaths);
    for (int i = 0; i < targetTypes.length; i++) {
      DType targetType = targetTypes[i];
      // Not requireNonNull: that would build the message for every element.
      if (targetType == null) {
        throw new NullPointerException("targetTypes[" + i + "]");
      }
      validateTargetType(targetType);
      types.typeIds[i] = targetType.getTypeId().getNativeId();
      types.scales[i] = targetType.getScale();
    }
    return types;
  }

  /**
   * Wrap {@code columnHandles} into owning columns, freeing every handle if wrapping fails or the
   * count is not {@code expectedCount}. Package-private for {@link VariantOperationResult} and
   * tests.
   *
   * @throws IllegalStateException if libcudf returned a different number of columns
   */
  static ColumnVector[] toColumns(long[] columnHandles, long expectedCount) {
    ColumnVector[] columns = ColumnVector.getColumnVectorsFromPointers(columnHandles);
    if (columns.length != expectedCount) {
      IllegalStateException error = new IllegalStateException("expected " + expectedCount +
          " Variant result columns, found " + columns.length);
      CleanupHelpers.closeAllAndSuppress(columns, error);
      throw error;
    }
    return columns;
  }

  /**
   * Wrap {@code numPaths} value handles followed by {@code numPaths} status handles into one
   * result per path. On failure every handle is freed exactly once before the exception
   * propagates. Package-private for tests.
   *
   * @throws IllegalStateException if libcudf returned other than {@code 2 * numPaths} columns
   */
  static VariantOperationResult[] toResults(long[] columnHandles, int numPaths) {
    ColumnVector[] columns = toColumns(columnHandles, 2L * numPaths);
    try {
      VariantOperationResult[] results = new VariantOperationResult[numPaths];
      for (int i = 0; i < numPaths; i++) {
        results[i] = new VariantOperationResult(columns[i], columns[numPaths + i]);
      }
      return results;
    } catch (Throwable t) {
      // The results share these columns, so close the columns rather than the results.
      CleanupHelpers.closeAllAndSuppress(columns, t);
      throw t;
    }
  }

  /**
   * Extract raw Variant-encoded value bytes at {@code path} from a Variant struct column.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param path JSONPath-like path accepted by cuDF's Variant extractor. Object-field steps use
   *             dot notation and zero-based array-index steps use bracket notation, for example
   *             {@code x}, {@code $.x.y}, {@code $[0]}, or {@code $.a[0].b}. Missing fields,
   *             out-of-bounds indices, and container mismatches produce null rows. Wildcards,
   *             negative indices, and quoted names inside brackets are not supported.
   * @return LIST&lt;UINT8&gt; column of raw encoded Variant values
   * @throws NullPointerException if {@code variantStruct} or {@code path} is null
   * @throws CudfException if the path is empty or malformed, the input is not a Variant struct,
   *         or a result exceeds libcudf's size limits
   */
  public static ColumnVector getVariantFieldValue(ColumnView variantStruct, String path) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    try {
      return new ColumnVector(getVariantFieldValue(variantStruct.getNativeView(), path));
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract raw Variant-encoded value bytes and return a per-row operation status.
   *
   * <p>The value result has the same behavior as {@link #getVariantFieldValue(ColumnView, String)}.
   * A terminal encoded Variant null remains a valid raw value and has
   * {@link VariantOperationStatus#VARIANT_NULL} status. Other statuses distinguish SQL-null rows,
   * missing paths, and malformed encodings.
   *
   * @param variantStruct Variant materialization
   * @param path JSONPath-like path accepted by cuDF's Variant extractor
   * @return owning value and status columns
   * @throws NullPointerException if {@code variantStruct} or {@code path} is null
   * @throws CudfException if the path is empty or malformed, the input is not a Variant struct,
   *         or a result exceeds libcudf's size limits
   */
  public static VariantOperationResult getVariantFieldValueWithStatus(
      ColumnView variantStruct, String path) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    try {
      return new VariantOperationResult(
          getVariantFieldValueWithStatus(variantStruct.getNativeView(), path));
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Return the logical type ID of each raw Variant-encoded value.
   *
   * <p>The input must be a LIST&lt;UINT8&gt; column. The result is a UINT8 column containing the
   * IDs defined by {@link VariantLogicalType}. A result row is null when the input row is null,
   * the value blob is empty, or its header is unrecognized. An encoded Variant null is represented
   * by a valid {@link VariantLogicalType#NULL_VALUE} row. Only the header byte is inspected, so a
   * recognized header is classified even if the remaining payload is truncated.
   * Timestamp logical IDs distinguish timezone-adjusted from NTZ encodings, but do not
   * distinguish microsecond from nanosecond units.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @return owning UINT8 column of logical type IDs
   * @throws NullPointerException if {@code valueBytes} is null
   * @throws CudfException if libcudf rejects the input
   */
  public static ColumnVector getVariantTypeId(ColumnView valueBytes) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    try {
      return new ColumnVector(getVariantTypeId(valueBytes.getNativeView()));
    } finally {
      reachabilityFence(valueBytes);
    }
  }

  /**
   * Decode raw Variant-encoded value bytes into {@code targetType}. Supported target types are
   * {@link DType#STRING}, {@link DType#INT8}, {@link DType#INT16}, {@link DType#INT32},
   * {@link DType#INT64}, {@link DType#FLOAT32}, {@link DType#FLOAT64}, {@link DType#BOOL8},
   * {@link DType#TIMESTAMP_MICROSECONDS}, {@link DType#TIMESTAMP_NANOSECONDS},
   * and decimal types created with {@link DType#create(DType.DTypeEnum, int)} using
   * {@link DType.DTypeEnum#DECIMAL32}, {@link DType.DTypeEnum#DECIMAL64}, or
   * {@link DType.DTypeEnum#DECIMAL128}. Any encoded integer width can be decoded to any supported
   * integer width, sign-extended. Except for the timestamp encodings described below, other
   * non-decimal decoding requires the encoded physical type to exactly match {@code targetType};
   * no numeric conversions are performed. Any encoded decimal width can be decoded to any
   * supported decimal width. Decimal values are rescaled to the target scale, truncating toward
   * zero when fractional digits are discarded. Input nulls,
   * encoded Variant nulls, physical-type mismatches, malformed values, and integer and decimal
   * overflows produce null output rows.
   *
   * <p>The target decimal scale uses cuDF's base-10 exponent convention: scale {@code -2}
   * represents hundredths, while scale {@code 2} represents hundreds. Overflow is checked against
   * the target's integer storage width; no declared decimal precision is enforced.
   *
   * <p>Timestamp targets accept both timezone-adjusted and NTZ encodings of the same unit
   * and preserve the signed 64-bit payload unchanged. No timezone or unit conversion is
   * performed. Mismatched units and truncated timestamp payloads produce null rows.
   *
   * @param valueBytes raw Variant-encoded value bytes, LIST&lt;UINT8&gt;
   * @param targetType decoded output type
   * @return the decoded column; the caller must close it
   * @throws NullPointerException if {@code valueBytes} or {@code targetType} is null
   * @throws IllegalArgumentException if {@code targetType} is unsupported
   * @throws CudfException if libcudf rejects the input
   */
  public static ColumnVector castVariantValue(ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    try {
      return new ColumnVector(castVariantValue(
          valueBytes.getNativeView(), targetType.getTypeId().getNativeId(), targetType.getScale()));
    } finally {
      reachabilityFence(valueBytes);
    }
  }

  /**
   * Decode raw Variant values and return a per-row operation status.
   *
   * <p>The status distinguishes successful decoding, SQL-null input, encoded Variant null,
   * physical-type mismatch, malformed input, and integer or decimal overflow
   * ({@link VariantOperationStatus#OVERFLOW}). The status column is initialized to
   * {@link VariantOperationStatus#SUCCESS} before the native cast.
   *
   * <p>Supported target types and decoding semantics match
   * {@link #castVariantValue(ColumnView, DType)}.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType decoded output type
   * @return owning value and status columns
   * @throws NullPointerException if {@code valueBytes} or {@code targetType} is null
   * @throws IllegalArgumentException if {@code targetType} is unsupported
   * @throws CudfException if libcudf rejects the input
   */
  public static VariantOperationResult castVariantValueWithStatus(
      ColumnView valueBytes, DType targetType) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    try {
      return new VariantOperationResult(castVariantValueWithStatus(
          valueBytes.getNativeView(), targetType.getTypeId().getNativeId(),
          targetType.getScale(), 0));
    } finally {
      reachabilityFence(valueBytes);
    }
  }

  /**
   * Decode raw Variant values while propagating status from an earlier raw extraction.
   *
   * <p>The incoming status is copied before decoding and is never modified. Rows whose
   * incoming status is not {@link VariantOperationStatus#SUCCESS} are not decoded; their status is
   * propagated and their value is null.
   *
   * <p>Supported target types and decoding semantics match
   * {@link #castVariantValue(ColumnView, DType)}.
   *
   * @param valueBytes LIST&lt;UINT8&gt; column of raw Variant-encoded values
   * @param targetType decoded output type
   * @param priorStatus UINT8 status column aligned with {@code valueBytes}, with no validity
   *                    buffer (an all-valid mask is also rejected)
   * @return owning value and final status columns
   * @throws NullPointerException if {@code valueBytes}, {@code targetType} or {@code priorStatus}
   *         is null
   * @throws IllegalArgumentException if {@code targetType} is unsupported, or {@code priorStatus}
   *         is not UINT8, has a different row count from {@code valueBytes}, or has a validity
   *         buffer
   * @throws CudfException if libcudf rejects the input
   */
  public static VariantOperationResult castVariantValueWithStatus(
      ColumnView valueBytes, DType targetType, ColumnView priorStatus) {
    Objects.requireNonNull(valueBytes, "valueBytes");
    validateTargetType(targetType);
    try {
      validatePriorStatus(valueBytes, priorStatus);
      return new VariantOperationResult(castVariantValueWithStatus(
          valueBytes.getNativeView(), targetType.getTypeId().getNativeId(),
          targetType.getScale(), priorStatus.getNativeView()));
    } finally {
      reachabilityFence(valueBytes);
      reachabilityFence(priorStatus);
    }
  }

  /**
   * Extract a Variant field and decode it into {@code targetType} in one native call.
   * Supported target types are {@link DType#STRING}, {@link DType#INT8}, {@link DType#INT16},
   * {@link DType#INT32}, {@link DType#INT64}, {@link DType#FLOAT32}, {@link DType#FLOAT64}, and
   * {@link DType#BOOL8}, {@link DType#TIMESTAMP_MICROSECONDS},
   * {@link DType#TIMESTAMP_NANOSECONDS}, plus decimal types created with
   * {@link DType#create(DType.DTypeEnum, int)} using {@link DType.DTypeEnum#DECIMAL32},
   * {@link DType.DTypeEnum#DECIMAL64}, or {@link DType.DTypeEnum#DECIMAL128}.
   * Any encoded integer width can be decoded to any supported integer width, sign-extended.
   * Except for the timestamp encodings described below, other non-decimal decoding requires the
   * encoded physical type to exactly
   * match {@code targetType}; no numeric conversions are performed. Any encoded decimal width can
   * be decoded to any supported decimal width.
   * Decimal values are rescaled to the target scale, truncating toward zero when fractional digits
   * are discarded. Missing fields, input nulls, encoded Variant nulls, physical-type mismatches,
   * malformed values, and integer and decimal overflows produce null output rows.
   *
   * <p>The target decimal scale uses cuDF's base-10 exponent convention: scale {@code -2}
   * represents hundredths, while scale {@code 2} represents hundreds. Overflow is checked against
   * the target's integer storage width; no declared decimal precision is enforced.
   *
   * <p>Timestamp targets accept both timezone-adjusted and NTZ encodings of the same unit
   * and preserve the signed 64-bit payload unchanged. No timezone or unit conversion is
   * performed. Mismatched units and truncated timestamp payloads produce null rows.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param path JSONPath-like path accepted by cuDF's Variant extractor. Object-field steps use
   *             dot notation and zero-based array-index steps use bracket notation, for example
   *             {@code x}, {@code $.x.y}, {@code $[0]}, or {@code $.a[0].b}. Missing fields,
   *             out-of-bounds indices, and container mismatches produce null rows. Wildcards,
   *             negative indices, and quoted names inside brackets are not supported.
   * @param targetType decoded output type
   * @return the decoded column; the caller must close it
   * @throws NullPointerException if {@code variantStruct}, {@code path} or {@code targetType} is
   *         null
   * @throws IllegalArgumentException if {@code targetType} is unsupported
   * @throws CudfException if the path is empty or malformed, the input is not a Variant struct,
   *         or a result exceeds libcudf's size limits
   */
  public static ColumnVector extractVariantField(
      ColumnView variantStruct, String path, DType targetType) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    validateTargetType(targetType);
    try {
      return new ColumnVector(extractVariantField(
          variantStruct.getNativeView(), path, targetType.getTypeId().getNativeId(),
          targetType.getScale()));
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract and decode a Variant field and return a per-row operation status.
   *
   * <p>The value column has the same target type and row order as
   * {@link #extractVariantField(ColumnView, String, DType)}. Status values distinguish successful
   * extraction and decoding from SQL-null input, missing paths, encoded Variant null,
   * physical-type mismatch, malformed input, and integer or decimal overflow
   * ({@link VariantOperationStatus#OVERFLOW}).
   *
   * @param variantStruct Variant materialization
   * @param path JSONPath-like path accepted by cuDF's Variant extractor
   * @param targetType decoded output type
   * @return owning value and status columns
   * @throws NullPointerException if {@code variantStruct}, {@code path} or {@code targetType} is
   *         null
   * @throws IllegalArgumentException if {@code targetType} is unsupported
   * @throws CudfException if the path is empty or malformed, the input is not a Variant struct,
   *         or a result exceeds libcudf's size limits
   */
  public static VariantOperationResult extractVariantFieldWithStatus(
      ColumnView variantStruct, String path, DType targetType) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    Objects.requireNonNull(path, "path");
    validateTargetType(targetType);
    try {
      return new VariantOperationResult(extractVariantFieldWithStatus(
          variantStruct.getNativeView(), path, targetType.getTypeId().getNativeId(),
          targetType.getScale()));
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract raw Variant-encoded value bytes at each of {@code paths} in one pass.
   *
   * <p>Equivalent to calling {@link #getVariantFieldValue(ColumnView, String)} once per path, but
   * a prefix shared by several paths is resolved once per row. Element {@code i} of the result
   * corresponds to {@code paths[i]}. Duplicate and overlapping paths are allowed; each duplicate is
   * a separate, fully materialized column, so deduplicate paths when possible.
   *
   * <p>Temporary device memory grows with the number of (path, row) pairs; see the libcudf
   * {@code get_variant_fields} documentation. Extracting many paths from a large column can be
   * split into several calls over subsets of the paths to bound peak memory.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization: STRUCT(metadata LIST&lt;UINT8&gt;,
   *                      value LIST&lt;UINT8&gt;, optional shredded children...)
   * @param paths non-null array of non-null paths, each with the syntax accepted by
   *              {@link #getVariantFieldValue(ColumnView, String)}; may be empty
   * @return one owning LIST&lt;UINT8&gt; column per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if {@code variantStruct}, {@code paths}, or any path is null
   * @throws CudfException if any path is empty or malformed, the input is not a Variant
   *         struct, the paths total more than 2 GiB
   *         (<a href="https://github.com/NVIDIA/cudf/issues/26171">cudf#26171</a>), or a result
   *         exceeds libcudf's size limits
   */
  public static ColumnVector[] getVariantFieldValues(ColumnView variantStruct, String[] paths) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    try {
      return toColumns(getVariantFieldValues(variantStruct.getNativeView(), paths, false),
          paths.length);
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract raw Variant-encoded value bytes at each of {@code paths} in one pass and return a
   * per-row operation status for each path.
   *
   * <p>Values match {@link #getVariantFieldValues(ColumnView, String[])}, and each status has the
   * same meaning as in {@link #getVariantFieldValueWithStatus(ColumnView, String)}. Each status
   * column is a non-nullable UINT8 column with no validity buffer, so it can be passed as the
   * prior status to {@link #castVariantValueWithStatus(ColumnView, DType, ColumnView)}. The status
   * columns, one byte per (path, row) pair, are allocated before extraction starts.
   *
   * <p>Statuses equal those of {@link #getVariantFieldValueWithStatus(ColumnView, String)}
   * with one known exception in libcudf
   * (<a href="https://github.com/NVIDIA/cudf/issues/26172">cudf#26172</a>): when the batch shares
   * a prefix made only of array-index steps, such as {@code $[0]}, a row holds an encoded Variant
   * null at that prefix, and the row's metadata is malformed, a path whose next step below the
   * null is a field name, such as {@code $[0].b}, reports
   * {@link VariantOperationStatus#MALFORMED_VARIANT} where the single-path call reports
   * {@link VariantOperationStatus#MISSING_PATH}. Values are not affected.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @return one owning value and status result per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if {@code variantStruct}, {@code paths}, or any path is null
   * @throws CudfException if any path is empty or malformed, the input is not a Variant
   *         struct, the paths total more than 2 GiB
   *         (<a href="https://github.com/NVIDIA/cudf/issues/26171">cudf#26171</a>), or a result
   *         exceeds libcudf's size limits
   */
  public static VariantOperationResult[] getVariantFieldValuesWithStatus(
      ColumnView variantStruct, String[] paths) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    try {
      return toResults(getVariantFieldValues(variantStruct.getNativeView(), paths, true),
          paths.length);
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract each of {@code paths} and decode it into the matching {@code targetTypes} element.
   *
   * <p>Equivalent to calling {@link #extractVariantField(ColumnView, String, DType)} once per
   * path, but a prefix shared by several paths is resolved once per row. Element {@code i} of the
   * result corresponds to {@code paths[i]} and has type {@code targetTypes[i]}. Every target type
   * is validated before any GPU work. Peak device memory includes the raw bytes of every path
   * until all paths are decoded.
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array with the same length as {@code paths}; each element is a
   *                    target type supported by {@link #castVariantValue(ColumnView, DType)}
   * @return one owning typed column per path, in path order; the caller must close each element
   * @throws NullPointerException if any argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ or a target type is unsupported
   * @throws CudfException if any path is empty or malformed, the input is not a Variant
   *         struct, the paths total more than 2 GiB
   *         (<a href="https://github.com/NVIDIA/cudf/issues/26171">cudf#26171</a>), or a result
   *         exceeds libcudf's size limits
   */
  public static ColumnVector[] extractVariantFields(
      ColumnView variantStruct, String[] paths, DType[] targetTypes) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    NativeTypes types = validateTargetTypes(targetTypes, paths.length);
    try {
      return toColumns(extractVariantFields(
          variantStruct.getNativeView(), paths, types.typeIds, types.scales, false), paths.length);
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  /**
   * Extract and decode each of {@code paths} and return the final per-row operation status for
   * each path.
   *
   * <p>Values match {@link #extractVariantFields(ColumnView, String[], DType[])}, and each status
   * has the same meaning as in {@link #extractVariantFieldWithStatus(ColumnView, String, DType)}.
   * The status columns, one byte per (path, row) pair, are allocated before extraction starts.
   *
   * <p>Statuses equal those of {@link #extractVariantFieldWithStatus(ColumnView, String, DType)},
   * with the known libcudf exception described on
   * {@link #getVariantFieldValuesWithStatus(ColumnView, String[])}
   * (<a href="https://github.com/NVIDIA/cudf/issues/26172">cudf#26172</a>).
   *
   * <p>This API mirrors an experimental libcudf API and is subject to change.
   *
   * @param variantStruct Variant materialization
   * @param paths non-null array of non-null paths; may be empty
   * @param targetTypes non-null array of supported target types, parallel to {@code paths}
   * @return one owning value and status result per path, in path order; the caller must close
   *         each element
   * @throws NullPointerException if any argument or array element is null
   * @throws IllegalArgumentException if the array lengths differ or a target type is unsupported
   * @throws CudfException if any path is empty or malformed, the input is not a Variant
   *         struct, the paths total more than 2 GiB
   *         (<a href="https://github.com/NVIDIA/cudf/issues/26171">cudf#26171</a>), or a result
   *         exceeds libcudf's size limits
   */
  public static VariantOperationResult[] extractVariantFieldsWithStatus(
      ColumnView variantStruct, String[] paths, DType[] targetTypes) {
    Objects.requireNonNull(variantStruct, "variantStruct");
    validatePaths(paths);
    NativeTypes types = validateTargetTypes(targetTypes, paths.length);
    try {
      return toResults(extractVariantFields(
          variantStruct.getNativeView(), paths, types.typeIds, types.scales, true), paths.length);
    } finally {
      reachabilityFence(variantStruct);
    }
  }

  private static native long getVariantFieldValue(long variantStructHandle, String path);

  private static native long[] getVariantFieldValueWithStatus(
      long variantStructHandle, String path);

  private static native long getVariantTypeId(long valueBytesHandle);

  private static native long castVariantValue(
      long valueBytesHandle, int cudfTypeId, int scale);

  private static native long[] castVariantValueWithStatus(
      long valueBytesHandle, int cudfTypeId, int scale, long priorStatusHandle);

  private static native long extractVariantField(
      long variantStructHandle, String path, int cudfTypeId, int scale);

  private static native long[] extractVariantFieldWithStatus(
      long variantStructHandle, String path, int cudfTypeId, int scale);

  // Returns paths.length value handles, followed by paths.length status handles when withStatus.
  // Package-private so that tests can reach the native argument checks directly.
  static native long[] getVariantFieldValues(
      long variantStructHandle, String[] paths, boolean withStatus);

  // Returns paths.length value handles, followed by paths.length status handles when withStatus.
  // Package-private so that tests can reach the native argument checks directly.
  static native long[] extractVariantFields(
      long variantStructHandle, String[] paths, int[] cudfTypeIds, int[] scales,
      boolean withStatus);
}
