/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf;

/**
 * Sources, logical column bindings, and a row selection that together name an unmaterialized
 * table: output column j of the selected table is column bindingColumns[j] of source
 * bindingSources[j] at the selection's rows.
 *
 * The sources are referenced, not owned; the caller keeps them alive for as long as this
 * instance and any operation consuming it are used. The selection is owned and closed by
 * {@link #close()}.
 */
public final class SelectedTable implements AutoCloseable {
  private final Table[] sources;
  private final int[] bindingSources;
  private final int[] bindingColumns;
  private final Selection rows;
  private boolean closed = false;

  /**
   * Binds rows to sources with the given output column bindings.
   * @param sources referenced source tables
   * @param bindingSources source index of each output column, in output order
   * @param bindingColumns column index within that source of each output column, in output
   *        order
   * @param rows row selection; must expose one axis per source
   * @throws IllegalArgumentException if the binding arrays differ in length, a binding names
   *         a nonexistent source, or rows has a different axis count than sources
   */
  public SelectedTable(Table[] sources, int[] bindingSources, int[] bindingColumns,
                       Selection rows) {
    if (sources == null || sources.length == 0) {
      throw new IllegalArgumentException("sources must not be empty");
    }
    if (rows == null) {
      throw new IllegalArgumentException("rows must not be null");
    }
    if (bindingSources == null || bindingColumns == null ||
        bindingSources.length != bindingColumns.length) {
      throw new IllegalArgumentException("binding_sources and binding_columns must be the same "
                                         + "non-null length");
    }
    if (rows.getNumAxes() != sources.length) {
      throw new IllegalArgumentException("selection axis count must match the source count");
    }
    for (int i = 0; i < bindingSources.length; i++) {
      if (bindingSources[i] < 0 || bindingSources[i] >= sources.length) {
        throw new IllegalArgumentException("binding names a nonexistent source: "
                                           + bindingSources[i]);
      }
    }
    this.sources = sources;
    this.bindingSources = bindingSources;
    this.bindingColumns = bindingColumns;
    this.rows = rows;
  }

  /** Returns the number of output columns of the selected table. */
  public int getNumColumns() {
    ensureOpen();
    return bindingSources.length;
  }

  /** Returns the number of selected rows. */
  public int getNumRows() {
    ensureOpen();
    return rows.getNumRows();
  }

  /** Returns the referenced source table at the given index. */
  public Table getSource(int index) {
    ensureOpen();
    return sources[index];
  }

  private void ensureOpen() {
    if (closed) {
      throw new IllegalStateException("selected table is closed");
    }
  }

  // Package-private accessors handing the raw view to Table.groupByAggregateSelected.

  Selection getSelection() {
    ensureOpen();
    return rows;
  }

  int[] getBindingSources() {
    ensureOpen();
    return bindingSources;
  }

  int[] getBindingColumns() {
    ensureOpen();
    return bindingColumns;
  }

  @Override
  public void close() {
    if (closed) {
      return;
    }
    closed = true;
    rows.close();
  }
}
