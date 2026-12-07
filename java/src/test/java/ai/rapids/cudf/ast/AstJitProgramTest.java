/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import ai.rapids.cudf.CloseableArray;
import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.CudfException;
import ai.rapids.cudf.CudfTestBase;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.Table;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static ai.rapids.cudf.AssertUtils.assertTablesAreEqual;

public class AstJitProgramTest extends CudfTestBase {
  @Test
  void testReusesMultiOutputProgramAndOwnsLiterals() {
    AstExpression shared = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), new ColumnReference(1));
    AstExpression multiply = new JitOperation(JitOperator.MUL, shared, Literal.ofInt(2));
    AstExpression sum = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), new ColumnReference(1));

    AstJitProgram program;
    try (Table schemaTable = new Table.TestBuilder()
             .column(1, 2, 3)
             .column(10, 20, 30)
             .column(100, 200, 300)
             .build();
         CompiledExpression multiplyCompiled = multiply.compileJit();
         CompiledExpression sumCompiled = sum.compileJit()) {
      program = AstJitProgram.compile(
          schemaTable, multiplyCompiled, sumCompiled, sumCompiled);
    }

    try (AstJitProgram closeableProgram = program;
         Table firstInput = new Table.TestBuilder()
             .column(4, 5)
             .column(40, 50)
             .build();
         Table firstResult = closeableProgram.computeTable(firstInput);
         ColumnVector firstMultiply = ColumnVector.fromInts(88, 110);
         ColumnVector firstSum = ColumnVector.fromInts(44, 55);
         Table secondInput = new Table.TestBuilder()
             .column(6, 7, 8, 9)
             .column(60, 70, 80, 90)
             .column(600L, 700L, 800L, 900L)
             .build();
         Table secondResult = closeableProgram.computeTable(secondInput);
         ColumnVector secondMultiply = ColumnVector.fromInts(132, 154, 176, 198);
         ColumnVector secondSum = ColumnVector.fromInts(66, 77, 88, 99)) {
      Assertions.assertEquals(3, firstResult.getNumberOfColumns());
      assertColumnsAreEqual(firstMultiply, firstResult.getColumn(0));
      assertColumnsAreEqual(firstSum, firstResult.getColumn(1));
      assertColumnsAreEqual(firstSum, firstResult.getColumn(2));
      Assertions.assertEquals(3, secondResult.getNumberOfColumns());
      assertColumnsAreEqual(secondMultiply, secondResult.getColumn(0));
      assertColumnsAreEqual(secondSum, secondResult.getColumn(1));
      assertColumnsAreEqual(secondSum, secondResult.getColumn(2));
    }
  }

  @Test
  void testReusesSingleOutputProgram() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit();
         AstJitProgram program = AstJitProgram.compile(schemaTable, compiled);
         Table firstInput = new Table.TestBuilder().column(4, 5).build();
         Table firstResult = program.computeTable(firstInput);
         ColumnVector firstExpected = ColumnVector.fromInts(5, 6);
         Table secondInput = new Table.TestBuilder().column(6, 7, 8, 9).build();
         Table secondResult = program.computeTable(secondInput);
         ColumnVector secondExpected = ColumnVector.fromInts(7, 8, 9, 10)) {
      Assertions.assertEquals(1, firstResult.getNumberOfColumns());
      assertColumnsAreEqual(firstExpected, firstResult.getColumn(0));
      Assertions.assertEquals(1, secondResult.getNumberOfColumns());
      assertColumnsAreEqual(secondExpected, secondResult.getColumn(0));
    }
  }

  @Test
  void testReusesProgramWithStringLiteral() {
    AstExpression expression = new BinaryOperation(BinaryOperator.LESS,
        new ColumnReference(0), Literal.ofString("ccc"));

    AstJitProgram program;
    try (Table schemaTable = new Table.TestBuilder().column("a", "ccc").build();
         CompiledExpression compiled = expression.compileJit()) {
      program = AstJitProgram.compile(schemaTable, compiled);
    }

    try (AstJitProgram closeableProgram = program;
         Table input = new Table.TestBuilder().column("a", "ccc", "dddd").build();
         Table result = closeableProgram.computeTable(input);
         ColumnVector expected = ColumnVector.fromBooleans(true, false, false);
         Table secondInput = new Table.TestBuilder().column("zzz", "b").build();
         Table secondResult = closeableProgram.computeTable(secondInput);
         ColumnVector secondExpected = ColumnVector.fromBooleans(false, true)) {
      assertColumnsAreEqual(expected, result.getColumn(0));
      assertColumnsAreEqual(secondExpected, secondResult.getColumn(0));
    }
  }

  @Test
  void testComputeTableOverColumnViews() {
    AstExpression sum = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), new ColumnReference(1));
    AstExpression isNull = new UnaryOperation(UnaryOperator.IS_NULL, new ColumnReference(1));
    try (ColumnVector first = ColumnVector.fromInts(1, 2, 3);
         ColumnVector second = ColumnVector.fromBoxedInts(10, null, 30);
         Table table = new Table(first, second);
         CompiledExpression sumCompiled = sum.compileJit();
         CompiledExpression isNullCompiled = isNull.compileJit();
         AstJitProgram program = AstJitProgram.compile(table, sumCompiled, isNullCompiled);
         Table expected = program.computeTable(table);
         ColumnView firstView = first.bitCastTo(DType.INT32);
         ColumnView secondView = second.bitCastTo(DType.INT32);
         Table actual = program.computeTable(firstView, secondView)) {
      assertTablesAreEqual(expected, actual);
    }
  }

  @Test
  void testComputeTableOverSlices() {
    AstExpression sum = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), new ColumnReference(1));
    AstExpression isNull = new UnaryOperation(UnaryOperator.IS_NULL, new ColumnReference(1));
    try (ColumnVector first = ColumnVector.fromInts(1, 2, 3, 4, 5);
         ColumnVector second = ColumnVector.fromBoxedInts(10, null, 30, null, 50);
         Table table = new Table(first, second);
         CompiledExpression sumCompiled = sum.compileJit();
         CompiledExpression isNullCompiled = isNull.compileJit();
         AstJitProgram program = AstJitProgram.compile(table, sumCompiled, isNullCompiled);
         CloseableArray<ColumnView> firstSlices = CloseableArray.wrap(first.splitAsViews(2));
         CloseableArray<ColumnView> secondSlices = CloseableArray.wrap(second.splitAsViews(2));
         ColumnVector headMask = ColumnVector.fromBooleans(true, true, false, false, false);
         ColumnVector tailMask = ColumnVector.fromBooleans(false, false, true, true, true);
         Table headTable = table.filter(headMask);
         Table tailTable = table.filter(tailMask);
         Table expectedHead = program.computeTable(headTable);
         Table expectedTail = program.computeTable(tailTable);
         Table actualHead = program.computeTable(firstSlices.get(0), secondSlices.get(0));
         Table actualTail = program.computeTable(firstSlices.get(1), secondSlices.get(1))) {
      assertTablesAreEqual(expectedHead, actualHead);
      assertTablesAreEqual(expectedTail, actualTail);
    }
  }

  @Test
  void testComputeTableOverColumnViewsValidation() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit();
         ColumnVector column = ColumnVector.fromInts(1, 2, 3);
         ColumnVector shorter = ColumnVector.fromInts(1, 2);
         ColumnVector wrongType = ColumnVector.fromLongs(1L, 2L, 3L)) {
      AstJitProgram closedProgram;
      try (AstJitProgram program = AstJitProgram.compile(schemaTable, compiled)) {
        Assertions.assertThrows(NullPointerException.class,
            () -> program.computeTable((ColumnView[]) null));
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> program.computeTable(new ColumnView[0]));
        Assertions.assertThrows(NullPointerException.class,
            () -> program.computeTable(column, null));
        Assertions.assertThrows(IllegalArgumentException.class,
            () -> program.computeTable(column, shorter));
        Assertions.assertThrows(CudfException.class,
            () -> program.computeTable(wrongType).close());

        ColumnVector closed = ColumnVector.fromInts(1, 2, 3);
        closed.close();
        Assertions.assertThrows(IllegalStateException.class,
            () -> program.computeTable(closed));

        closedProgram = program; // about to be closed by the try-with-resources
      }
      IllegalStateException ex = Assertions.assertThrows(
          IllegalStateException.class, () -> closedProgram.computeTable(column));
      Assertions.assertEquals("AST JIT program is closed", ex.getMessage());
    }
  }

  @Test
  void testCompileOverColumnViews() {
    AstExpression sum = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), new ColumnReference(1));
    AstExpression isNull = new UnaryOperation(UnaryOperator.IS_NULL, new ColumnReference(1));
    try (ColumnVector first = ColumnVector.fromInts(1, 2, 3);
         ColumnVector second = ColumnVector.fromBoxedInts(10, null, 30);
         Table table = new Table(first, second);
         ColumnView firstView = first.bitCastTo(DType.INT32);
         ColumnView secondView = second.bitCastTo(DType.INT32);
         CompiledExpression sumCompiled = sum.compileJit();
         CompiledExpression isNullCompiled = isNull.compileJit();
         AstJitProgram tableProgram = AstJitProgram.compile(table, sumCompiled, isNullCompiled);
         AstJitProgram viewProgram = AstJitProgram.compile(
             new ColumnView[] {firstView, secondView}, sumCompiled, isNullCompiled);
         Table expected = tableProgram.computeTable(table);
         Table actual = viewProgram.computeTable(table)) {
      assertTablesAreEqual(expected, actual);
    }
  }

  @Test
  void testCompileOverColumnViewsValidation() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    AstExpression defaultExpression = new BinaryOperation(BinaryOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (CompiledExpression compiled = expression.compileJit();
         CompiledExpression nonJitExpression = defaultExpression.compile();
         ColumnVector column = ColumnVector.fromInts(1, 2, 3);
         ColumnVector shorter = ColumnVector.fromInts(1, 2)) {
      ColumnView[] columns = {column};
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile((ColumnView[]) null, compiled));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(new ColumnView[0], compiled));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(new ColumnView[] {column, null}, compiled));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(new ColumnView[] {column, shorter}, compiled));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(columns, (CompiledExpression[]) null));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(columns));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(columns, compiled, null));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(columns, nonJitExpression));

      ColumnVector closed = ColumnVector.fromInts(1, 2, 3);
      closed.close();
      IllegalStateException closedColumn = Assertions.assertThrows(IllegalStateException.class,
          () -> AstJitProgram.compile(new ColumnView[] {closed}, compiled));
      Assertions.assertEquals("Column 0 is closed", closedColumn.getMessage());

      CompiledExpression closedExpression = expression.compileJit();
      closedExpression.close();
      IllegalStateException closedExpressionError = Assertions.assertThrows(
          IllegalStateException.class, () -> AstJitProgram.compile(columns, closedExpression));
      Assertions.assertEquals("Expression 0 is closed", closedExpressionError.getMessage());

      // Columns are validated before expressions.
      IllegalStateException closedBoth = Assertions.assertThrows(IllegalStateException.class,
          () -> AstJitProgram.compile(new ColumnView[] {closed}, closedExpression, null));
      Assertions.assertEquals("Column 0 is closed", closedBoth.getMessage());
    }
  }

  @Test
  void testRejectsIncompatibleReferencedColumnSchema() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit();
         AstJitProgram program = AstJitProgram.compile(schemaTable, compiled);
         Table wrongType = new Table.TestBuilder().column(1L, 2L, 3L).build();
         Table nullable = new Table.TestBuilder().column(1, null, 3).build()) {
      Assertions.assertThrows(CudfException.class, () -> program.computeTable(wrongType).close());
      Assertions.assertThrows(CudfException.class, () -> program.computeTable(nullable).close());
    }
  }

  @Test
  void testValidation() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit()) {
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile((Table) null, compiled));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(schemaTable, (CompiledExpression[]) null));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(schemaTable));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(schemaTable, compiled, null));
    }

    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build()) {
      CompiledExpression closedExpression = expression.compileJit();
      closedExpression.close();
      Assertions.assertThrows(IllegalStateException.class,
          () -> AstJitProgram.compile(schemaTable, closedExpression));
    }

    AstExpression defaultExpression = new BinaryOperation(BinaryOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression nonJitExpression = defaultExpression.compile()) {
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(schemaTable, nonJitExpression));
    }

    try (Table closedTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit()) {
      closedTable.close();  // idempotent
      Assertions.assertThrows(IllegalStateException.class,
          () -> AstJitProgram.compile(closedTable, compiled));
      Assertions.assertThrows(NullPointerException.class,
          () -> AstJitProgram.compile(closedTable, (CompiledExpression[]) null));
      Assertions.assertThrows(IllegalArgumentException.class,
          () -> AstJitProgram.compile(closedTable));
      Assertions.assertThrows(IllegalStateException.class,
          () -> AstJitProgram.compile(closedTable, compiled, null));
      try (CompiledExpression nonJitExpression = defaultExpression.compile()) {
        Assertions.assertThrows(IllegalStateException.class,
            () -> AstJitProgram.compile(closedTable, nonJitExpression));
      }
    }
  }

  @Test
  void testClosedInputs() {
    AstExpression expression = new JitOperation(JitOperator.ADD,
        new ColumnReference(0), Literal.ofInt(1));
    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit()) {
      AstJitProgram program = AstJitProgram.compile(schemaTable, compiled);
      Assertions.assertThrows(NullPointerException.class, () -> program.computeTable((Table) null));
      program.close();
      Assertions.assertThrows(IllegalStateException.class, () -> program.computeTable(schemaTable));
      Assertions.assertThrows(IllegalStateException.class, program::close);
    }

    try (Table schemaTable = new Table.TestBuilder().column(1, 2, 3).build();
         CompiledExpression compiled = expression.compileJit();
         AstJitProgram program = AstJitProgram.compile(schemaTable, compiled);
         Table closedTable = new Table.TestBuilder().column(4, 5, 6).build()) {
      closedTable.close();
      Assertions.assertThrows(IllegalStateException.class,
          () -> program.computeTable(closedTable));
    }
  }
}
