/*
 *
 *  SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *  SPDX-License-Identifier: Apache-2.0
 *
 */

package ai.rapids.cudf;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.List;

/**
 * Options for reading a parquet file
 */
public class ParquetOptions extends ColumnFilterOptions {

  public static ParquetOptions DEFAULT = new ParquetOptions(new Builder());

  /**
   * What to do when a timestamp does not fit in the output timestamp type. This applies to INT64
   * timestamps that are upscaled to a finer unit and to INT96 timestamps that are converted to the
   * output unit (nanoseconds by default).
   */
  public enum OverflowPolicy {
    /** Wrap around using two's complement arithmetic. This is the default. */
    WRAP(0),
    /** Clamp to the minimum or maximum value of the output type. */
    SATURATE(1),
    /** Fail the read with a CudfException. */
    THROW(2);

    final int nativeId;

    OverflowPolicy(int nativeId) {
      this.nativeId = nativeId;
    }
  }

  private final DType unit;
  private final OverflowPolicy overflowPolicy;
  private final boolean[] readBinaryAsString;
  private final String[] dict32EncodedColumns;

  private ParquetOptions(Builder builder) {
    super(builder);
    unit = builder.unit;
    overflowPolicy = builder.overflowPolicy;
    dict32EncodedColumns = builder.dict32EncodedColumns == null ? null :
        builder.dict32EncodedColumns.toArray(new String[0]);
    readBinaryAsString = new boolean[builder.binaryAsStringColumns.size()];
    for (int i = 0 ; i < builder.binaryAsStringColumns.size() ; i++) {
      readBinaryAsString[i] = builder.binaryAsStringColumns.get(i);
    }
  }

  DType timeUnit() {
    return unit;
  }

  int timestampOverflowPolicy() {
    return overflowPolicy.nativeId;
  }

  boolean[] getReadBinaryAsString() {
    return readBinaryAsString;
  }

  /**
   * Names of the top-level STRING columns to return as DICTIONARY32: null for none, empty for all.
   * @see Builder#withDict32EncodedColumns(String...)
   */
  String[] getDict32EncodedColumns() {
    return dict32EncodedColumns;
  }

  public static ParquetOptions.Builder builder() {
    return new Builder();
  }

  public static class Builder extends ColumnFilterOptions.Builder<Builder> {
    private DType unit = DType.EMPTY;
    private OverflowPolicy overflowPolicy = OverflowPolicy.WRAP;
    final List<Boolean> binaryAsStringColumns = new ArrayList<>();
    private List<String> dict32EncodedColumns = null;

    /**
     * Specify the time unit to use when returning timestamps.
     * TIMESTAMP_DAYS resolution is not supported; cast the returned column to get it.
     * @param unit default unit of time specified by the user
     * @return builder for chaining
     * @throws IllegalArgumentException if {@code unit} is TIMESTAMP_DAYS or neither
     *     DType.EMPTY nor a timestamp type
     */
    public Builder withTimeUnit(DType unit) {
      if (unit == null || (unit != DType.EMPTY && !unit.hasTimeResolution())) {
        throw new IllegalArgumentException("Unsupported time unit: " + unit);
      }
      this.unit = unit;
      return this;
    }

    /**
     * Specify what to do when a timestamp does not fit in the output timestamp type. This applies
     * to INT64 timestamps that are upscaled to a finer unit and to INT96 timestamps that are
     * converted to the output unit (nanoseconds by default). The default is
     * {@link OverflowPolicy#WRAP}.
     * @param policy the overflow policy
     * @return builder for chaining
     * @throws IllegalArgumentException if {@code policy} is null
     */
    public Builder withTimestampOverflowPolicy(OverflowPolicy policy) {
      if (policy == null) {
        throw new IllegalArgumentException("Overflow policy must not be null");
      }
      this.overflowPolicy = policy;
      return this;
    }

    /**
     * Specify which top-level STRING columns to return as DICTIONARY32 columns, with INT32
     * indices and STRING keys, instead of STRING. With no names, every top-level STRING column
     * is returned as DICTIONARY32. Strings nested inside LIST or STRUCT columns are always
     * returned as STRING. By default no column is returned as DICTIONARY32.
     *
     * <p>Names are matched case-sensitively against the columns being read. A name that matches
     * no column being read is ignored, so a misspelled name silently leaves its column as
     * STRING. A name that matches a column other than a STRING column makes the read throw a
     * {@link CudfException}. Each call replaces the names given by any earlier call.
     * {@link HybridScanReader} does not support this option and throws if it is set.
     *
     * @param names names of the top-level STRING columns to return as DICTIONARY32, or none for
     *              all of them
     * @return builder for chaining
     * @throws IllegalArgumentException if {@code names} or any name in it is null
     */
    public Builder withDict32EncodedColumns(String... names) {
      if (names == null) {
        throw new IllegalArgumentException("Column names must not be null");
      }
      return withDict32EncodedColumns(Arrays.asList(names));
    }

    /**
     * Specify which top-level STRING columns to return as DICTIONARY32 columns. An empty
     * collection selects every top-level STRING column.
     * @see #withDict32EncodedColumns(String...)
     * @param names names of the top-level STRING columns to return as DICTIONARY32
     * @return builder for chaining
     * @throws IllegalArgumentException if {@code names} or any name in it is null
     */
    public Builder withDict32EncodedColumns(Collection<String> names) {
      if (names == null) {
        throw new IllegalArgumentException("Column names must not be null");
      }
      List<String> copy = new ArrayList<>(names);
      if (copy.contains(null)) {
        throw new IllegalArgumentException("Column names must not be null");
      }
      this.dict32EncodedColumns = copy;
      return this;
    }

    /**
     * Include one or more specific columns.  Any column not included will not be read.
     * @param names the name of the column, or more than one if you want.
     */
    @Override
    public Builder includeColumn(String... names) {
      super.includeColumn(names);
      for (int i = 0 ; i < names.length ; i++) {
        binaryAsStringColumns.add(true);
      }
      return this;
    }

    /**
     * Include this column.
     * @param name the name of the column
     * @param isBinary whether this column is to be read in as binary
     */
    public Builder includeColumn(String name, boolean isBinary) {
      includeColumnNames.add(name);
      binaryAsStringColumns.add(!isBinary);
      return this;
    }

    /**
     * Include one or more specific columns.  Any column not included will not be read.
     * @param names the name of the column, or more than one if you want.
     */
    @Override
    public Builder includeColumn(Collection<String> names) {
      super.includeColumn(names);
      for (int i = 0 ; i < names.size() ; i++) {
        binaryAsStringColumns.add(true);
      }
      return this;
    }

    public ParquetOptions build() {
      return new ParquetOptions(this);
    }
  }
}
