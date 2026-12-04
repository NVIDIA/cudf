/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.MemoryCleaner;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Objects;

/**
 * A reusable AST JIT program specialized to an input schema.
 * Construction lowers the expressions and retrieves their JIT kernel. Subsequent calls reuse that
 * kernel with tables whose referenced columns have compatible types and nullability.
 * Callers must ensure that {@link #close()} does not overlap with {@link #computeTable(Table)}
 * or {@link #computeTable(ColumnView[])}.
 */
public final class AstJitProgram implements AutoCloseable {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private static final Logger log = LoggerFactory.getLogger(AstJitProgram.class);

  private static final class AstJitProgramCleaner extends MemoryCleaner.Cleaner {
    private long nativeHandle;

    AstJitProgramCleaner(long nativeHandle) {
      this.nativeHandle = nativeHandle;
    }

    @Override
    protected synchronized boolean cleanImpl(boolean logErrorIfNotClean) {
      boolean alreadyClean = nativeHandle == 0;
      if (alreadyClean) {
        return false;
      }
      long origAddress = nativeHandle;
      try {
        destroy(nativeHandle);
      } finally {
        nativeHandle = 0;
      }
      if (logErrorIfNotClean) {
        log.error("AN AST JIT PROGRAM WAS LEAKED (ID: {} {})", id,
            Long.toHexString(origAddress));
      }
      return true;
    }

    @Override
    public boolean isClean() {
      return nativeHandle == 0;
    }
  }

  private final AstJitProgramCleaner cleaner;
  private boolean isClosed = false;

  private AstJitProgram(long nativeHandle) {
    AstJitProgramCleaner newCleaner = null;
    try {
      newCleaner = new AstJitProgramCleaner(nativeHandle);
      MemoryCleaner.register(this, newCleaner);
      newCleaner.addRef();
      cleaner = newCleaner;
    } catch (Throwable t) {
      try {
        if (newCleaner == null) {
          destroy(nativeHandle);
        } else {
          newCleaner.clean(false);
        }
      } catch (Throwable cleanupFailure) {
        t.addSuppressed(cleanupFailure);
      }
      throw t;
    }
  }

  /**
   * Compile a reusable program from one or more JIT-compiled expressions.
   * The schema table and expressions are inspected during construction but are not retained. The
   * returned program owns any literal values required by later evaluations.
   *
   * @param schemaTable table whose referenced column schema is used to compile the program
   * @param expressions non-empty JIT-compiled expressions in output order
   * @return a reusable AST JIT program
   * @throws NullPointerException if the table, expression array, or an expression is null
   * @throws IllegalArgumentException if no expressions are provided or an expression was not
   *         produced by {@link AstExpression#compileJit()}
   * @throws IllegalStateException if the table or an expression is closed
   * @throws ai.rapids.cudf.CudfException if JIT compilation fails
   */
  public static AstJitProgram compile(Table schemaTable, CompiledExpression... expressions) {
    long tableHandle = Objects.requireNonNull(schemaTable, "schemaTable").getNativeView();
    CompiledExpression.JitExpressionArgs expressionArgs =
        CompiledExpression.getJitExpressionArgs(expressions, tableHandle);

    try {
      return new AstJitProgram(create(expressionArgs.nativeHandles, tableHandle));
    } finally {
      CompiledExpression.reachabilityFence(schemaTable);
      CompiledExpression.reachabilityFence(expressionArgs.expressionRefs);
    }
  }

  /**
   * Compile a reusable program from one or more JIT-compiled expressions, using the specified
   * columns as the schema, without copying them into a {@link Table}. Behaves like
   * {@link #compile(Table, CompiledExpression...)} on a table whose column {@code i} is
   * {@code schemaColumns[i]}. The columns are borrowed, not retained: they, and the column vectors
   * backing any derived views, must stay open until this method returns.
   *
   * @param schemaColumns non-empty columns whose referenced schema is used to compile the program,
   *        all with the same row count
   * @param expressions non-empty JIT-compiled expressions in output order
   * @return a reusable AST JIT program
   * @throws NullPointerException if the column array, a column, the expression array, or an
   *         expression is null
   * @throws IllegalArgumentException if no columns or no expressions are provided, the column row
   *         counts differ, or an expression was not produced by {@link AstExpression#compileJit()}
   * @throws IllegalStateException if a column or an expression is closed
   * @throws ai.rapids.cudf.CudfException if JIT compilation fails
   */
  public static AstJitProgram compile(ColumnView[] schemaColumns,
      CompiledExpression... expressions) {
    long[] columnViewHandles = CompiledExpression.getColumnViewHandles(schemaColumns);
    CompiledExpression.JitExpressionArgs expressionArgs =
        CompiledExpression.getJitExpressionArgs(expressions);

    try {
      return new AstJitProgram(createOverViews(expressionArgs.nativeHandles, columnViewHandles));
    } finally {
      CompiledExpression.reachabilityFence(schemaColumns);
      CompiledExpression.reachabilityFence(expressionArgs.expressionRefs);
    }
  }

  /**
   * Evaluate this program on a table with a compatible referenced-column schema.
   * The row count and unreferenced columns may differ from the schema table used at compilation.
   * Calling {@link #close()} while an evaluation is in progress is unsupported.
   *
   * @param table input table for expression evaluation
   * @return table containing the program outputs in expression order
   * @throws NullPointerException if the table is null
   * @throws IllegalStateException if the program or table is closed
   * @throws ai.rapids.cudf.CudfException if the referenced-column schema is incompatible or
   *         evaluation fails
   */
  public Table computeTable(Table table) {
    long tableHandle = Objects.requireNonNull(table, "table").getNativeView();
    long programHandle = cleaner.nativeHandle;
    if (programHandle == 0) {
      throw new IllegalStateException("AST JIT program is closed");
    }
    if (tableHandle == 0) {
      throw new IllegalStateException("Table is closed");
    }

    try {
      return new Table(computeTableNative(programHandle, tableHandle));
    } finally {
      CompiledExpression.reachabilityFence(this);
      CompiledExpression.reachabilityFence(table);
    }
  }

  /**
   * Evaluate this program on the specified columns, without copying them into a {@link Table}.
   * Behaves like {@link #computeTable(Table)} on a table whose column {@code i} is
   * {@code columns[i]}. The columns are borrowed, not retained: they, and the column vectors
   * backing any derived views, must stay open until this method returns.
   *
   * @param columns non-empty input columns, all with the same row count
   * @return table containing the program outputs in expression order
   * @throws NullPointerException if the column array or a column is null
   * @throws IllegalArgumentException if no columns are provided or their row counts differ
   * @throws IllegalStateException if the program or a column is closed
   * @throws ai.rapids.cudf.CudfException if the referenced-column schema is incompatible or
   *         evaluation fails
   */
  public Table computeTable(ColumnView... columns) {
    try {
      long[] columnViewHandles = CompiledExpression.getColumnViewHandles(columns);
      long programHandle = cleaner.nativeHandle;
      if (programHandle == 0) {
        throw new IllegalStateException("AST JIT program is closed");
      }
      return new Table(computeTableOverViews(programHandle, columnViewHandles));
    } finally {
      CompiledExpression.reachabilityFence(this);
      CompiledExpression.reachabilityFence(columns);
    }
  }

  @Override
  public synchronized void close() {
    cleaner.delRef();
    if (isClosed) {
      cleaner.logRefCountDebug("double free " + this);
      throw new IllegalStateException("Close called too many times " + this);
    }
    cleaner.clean(false);
    isClosed = true;
  }

  private static native long create(long[] astHandles, long tableHandle);
  private static native long createOverViews(long[] astHandles, long[] columnViewHandles);
  private static native long[] computeTableNative(long programHandle, long tableHandle);
  private static native long[] computeTableOverViews(long programHandle,
      long[] columnViewHandles);
  private static native void destroy(long handle);
}
