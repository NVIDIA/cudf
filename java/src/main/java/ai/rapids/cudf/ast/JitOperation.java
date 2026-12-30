/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import java.nio.ByteBuffer;
import java.util.Objects;

/**
 * A libcudf JIT operation. Expressions containing a JIT operation must be compiled with
 * {@link AstExpression#compileJit()}.
 * Operator arity, error policy, and target-scale constraints are validated when the expression
 * is compiled.
 */
public final class JitOperation extends AstExpression {
  private final JitOperator op;
  private final JitErrorPolicy errorPolicy;
  private final AstExpression[] inputs;
  private final Integer targetScale;
  private final Integer expressionId;

  /**
   * Construct an operation that propagates evaluation errors.
   *
   * @param op operator to apply
   * @param inputs operator inputs
   * @throws NullPointerException if {@code op}, {@code inputs}, or an input is null
   */
  public JitOperation(JitOperator op, AstExpression... inputs) {
    this(op, JitErrorPolicy.PROPAGATE, null, null, inputs);
  }

  /**
   * Construct an operation with an explicit error policy.
   *
   * @param op operator to apply
   * @param errorPolicy error handling policy
   * @param inputs operator inputs
   * @throws NullPointerException if any argument or input is null
   */
  public JitOperation(JitOperator op, JitErrorPolicy errorPolicy, AstExpression... inputs) {
    this(op, errorPolicy, null, null, inputs);
  }

  /**
   * Construct a target-scale operation that propagates evaluation errors.
   * The target scale is valid only for {@link JitOperator#RESCALE}.
   *
   * @param op operator to apply
   * @param targetScale target fixed-point scale
   * @param inputs operator inputs
   * @throws NullPointerException if {@code op}, {@code inputs}, or an input is null
   */
  public JitOperation(JitOperator op, int targetScale, AstExpression... inputs) {
    this(op, JitErrorPolicy.PROPAGATE, targetScale, null, inputs);
  }

  private JitOperation(
      JitOperator op,
      JitErrorPolicy errorPolicy,
      Integer targetScale,
      Integer expressionId,
      AstExpression... inputs) {
    this.op = Objects.requireNonNull(op, "op is null");
    this.errorPolicy = Objects.requireNonNull(errorPolicy, "errorPolicy is null");
    this.inputs = Objects.requireNonNull(inputs, "inputs is null").clone();
    this.targetScale = targetScale;
    this.expressionId = expressionId;
    for (int i = 0; i < this.inputs.length; i++) {
      Objects.requireNonNull(this.inputs[i], "input " + i + " is null");
    }
  }

  /**
   * Return a copy tagged with a caller ID for {@link ai.rapids.cudf.CudfEvaluationException}.
   * IDs do not affect common subexpression elimination. If equivalent expressions are merged,
   * the error reports the ID of the retained expression.
   *
   * @param id caller-defined identifier, local to this computation
   * @return the tagged operation
   */
  public JitOperation withExpressionId(int id) {
    return new JitOperation(op, errorPolicy, targetScale, id, inputs);
  }

  @Override
  int getSerializedSize() {
    int size = ExpressionType.JIT_EXPRESSION.getSerializedSize() +
        op.getSerializedSize() +
        errorPolicy.getSerializedSize() +
        Byte.BYTES +  // targetScale present
        Byte.BYTES;   // inputs.length
    if (expressionId != null) {
      size += Integer.BYTES;
    }
    if (targetScale != null) {
      size += Integer.BYTES;
    }
    for (AstExpression input : inputs) {
      size += input.getSerializedSize();
    }
    return size;
  }

  @Override
  void serialize(ByteBuffer bb) {
    if (expressionId == null) {
      ExpressionType.JIT_EXPRESSION.serialize(bb);
    } else {
      ExpressionType.JIT_EXPRESSION_WITH_ID.serialize(bb);
      bb.putInt(expressionId);
    }
    op.serialize(bb);
    errorPolicy.serialize(bb);
    bb.put((byte) (targetScale == null ? 0 : 1));
    if (targetScale != null) {
      bb.putInt(targetScale);
    }
    bb.put((byte) inputs.length);
    for (AstExpression input : inputs) {
      input.serialize(bb);
    }
  }

  @Override
  public String toString() {
    StringBuilder ret = new StringBuilder(op.toString());
    if (errorPolicy != JitErrorPolicy.PROPAGATE) {
      ret.append("[").append(errorPolicy).append("]");
    }
    ret.append("(");
    for (int i = 0; i < inputs.length; i++) {
      if (i > 0) {
        ret.append(", ");
      }
      ret.append(inputs[i]);
    }
    if (targetScale != null) {
      if (inputs.length > 0) {
        ret.append(", ");
      }
      ret.append("scale=").append(targetScale);
    }
    return ret.append(")").toString();
  }
}
