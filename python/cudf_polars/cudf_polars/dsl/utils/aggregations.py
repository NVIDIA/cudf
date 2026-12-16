# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for rewriting aggregations."""

from __future__ import annotations

import itertools
from decimal import Decimal
from functools import partial
from typing import TYPE_CHECKING, Any

import polars as pl

import pylibcudf as plc

from cudf_polars.containers import DataType
from cudf_polars.dsl import expr, ir
from cudf_polars.dsl.expressions.base import ExecutionContext
from cudf_polars.dsl.traversal import CachingVisitor, reuse_if_unchanged, traversal
from cudf_polars.utils.versions import POLARS_VERSION_LT_22

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Mapping, Sequence

    from cudf_polars.typing import GenericTransformer, Schema

__all__ = ["apply_pre_evaluation", "decompose_aggs", "decompose_single_agg"]


_WINDOW_ONLY_UNARY_FUNCTIONS = frozenset(
    {"rank", "fill_null_with_strategy", "cum_sum", "diff", "shift", "shift_and_fill"}
)
_SINGLE_VALUE_REDUCTIONS = frozenset(
    {
        "first",
        "first_non_null",
        "last",
        "max",
        "mean",
        "median",
        "min",
        "n_unique",
        "quantile",
    }
)


def _contains_fixed_size_rolling_window(value: expr.Expr) -> bool:
    return any(
        isinstance(node, expr.FixedSizeRollingWindow) for node in traversal([value])
    )


def _contains_range_rolling_window(value: expr.Expr) -> bool:
    return any(isinstance(node, expr.RollingWindow) for node in traversal([value]))


def _contains_window_only_unary(value: expr.Expr) -> bool:
    return any(
        isinstance(node, expr.UnaryFunction)
        and node.name in _WINDOW_ONLY_UNARY_FUNCTIONS
        for node in traversal([value])
    )


def _is_literal_column_expr(value: expr.Expr) -> bool:
    saw_literal_column = False
    for node in traversal([value]):
        if node.children:
            continue
        if isinstance(node, expr.LiteralColumn):
            saw_literal_column = True
        elif not isinstance(node, expr.Literal):
            return False
    return saw_literal_column


def _is_single_value_literal_agg(agg: expr.Expr, context: ExecutionContext) -> bool:
    # A one-element literal is broadcast to every row of the group, and
    # these aggregations do not depend on how many rows repeat the value.
    if context != ExecutionContext.GROUPBY:
        return False
    if not isinstance(agg, expr.Agg) or agg.name not in _SINGLE_VALUE_REDUCTIONS:
        return False
    return all(
        len(node.value) == 1
        for node in traversal(agg.children)
        if isinstance(node, expr.LiteralColumn)
    )


def _is_list_elements_literal(node: expr.LiteralColumn) -> bool:
    # Literals of list elements (e.g. the values of ``is_in``) are not
    # evaluated row by row.
    return isinstance(node.dtype.polars_type, pl.List) and not isinstance(
        node.value.dtype, pl.List
    )


def _is_row_preserving(node: expr.Expr, context: ExecutionContext) -> bool:
    if node.is_pointwise:
        return True
    return context == ExecutionContext.WINDOW and (
        isinstance(node, (expr.FixedSizeRollingWindow, expr.RollingWindow))
        or (
            isinstance(node, expr.UnaryFunction)
            and node.name in _WINDOW_ONLY_UNARY_FUNCTIONS
        )
    )


def _row_preserving_traversal(
    value: expr.Expr, context: ExecutionContext
) -> Generator[tuple[expr.Expr, bool], None, None]:
    is_row_preserving = _is_row_preserving(value, context)
    yield value, is_row_preserving
    if is_row_preserving:
        for child in value.children:
            yield from _row_preserving_traversal(child, context)


def _combines_aggregation_with_literal_column(
    value: expr.Expr, context: ExecutionContext
) -> bool:
    saw_aggregation = False
    saw_literal_column = False
    for node, is_row_preserving in _row_preserving_traversal(value, context):
        saw_aggregation = saw_aggregation or not is_row_preserving
        saw_literal_column = saw_literal_column or (
            isinstance(node, expr.LiteralColumn) and not _is_list_elements_literal(node)
        )
        if saw_aggregation and saw_literal_column:
            return True
    return False


def _contains_aggregation_and_literal_column(value: expr.Expr) -> bool:
    saw_aggregation = False
    saw_literal_column = False
    for node in traversal([value]):
        saw_aggregation = saw_aggregation or not node.is_pointwise
        saw_literal_column = saw_literal_column or isinstance(node, expr.LiteralColumn)
        if saw_aggregation and saw_literal_column:
            return True
    return False


def _combines_columns_with_non_singleton_literal(value: expr.Expr) -> bool:
    saw_non_singleton_literal = False
    saw_non_literal_leaf = False
    for node in traversal([value]):
        saw_non_singleton_literal = saw_non_singleton_literal or (
            isinstance(node, expr.LiteralColumn)
            and len(node.value) != 1
            and not _is_list_elements_literal(node)
        )
        saw_non_literal_leaf = saw_non_literal_leaf or (
            not node.children
            and not isinstance(node, (expr.Literal, expr.LiteralColumn))
        )
        if saw_non_singleton_literal and saw_non_literal_leaf:
            return True
    return False


def _has_literal_column_ternary_branch(
    value: expr.Expr, context: ExecutionContext
) -> bool:
    return any(
        isinstance(node, expr.Ternary)
        and any(
            _is_literal_column_expr(branch)
            and not _is_single_value_literal_agg(branch, context)
            for branch in node.children[1:]
        )
        for node in traversal([value])
    )


def replace_nulls(col: expr.Expr, value: Any, *, is_top: bool) -> expr.Expr:
    """
    Replace nulls with the given scalar if at top level.

    Parameters
    ----------
    col
        Expression to replace nulls in.
    value
        Scalar replacement
    is_top
        Is this top-level (should replacement be performed).

    Returns
    -------
    Massaged expression.
    """
    if not is_top:
        return col
    if isinstance(value, int) and value == 0:
        dtype = col.dtype.plc_type
        value = (
            Decimal(0).scaleb(dtype.scale()) if plc.traits.is_fixed_point(dtype) else 0
        )
    return expr.UnaryFunction(
        col.dtype, "fill_null", (), col, expr.Literal(col.dtype, value)
    )


def _replace_slice_with_agg(
    node: expr.Expr,
    rec: GenericTransformer[expr.Expr, expr.Expr, Mapping[str, expr.Agg]],
) -> expr.Expr:
    agg = rec.state["agg"]
    if (
        isinstance(node, expr.Slice)
        and isinstance(node.children[0], expr.Col)
        and (node.offset, node.length) == (0 if agg.name == "first" else -1, 1)
    ):
        (child,) = node.children
        return expr.Agg(node.dtype, agg.name, agg.options, agg.context, child)
    if isinstance(node, expr.UnaryFunction) and node.name == "set_sorted":
        # Sortedness within a group does not imply sortedness across groups.
        return node
    if node.is_pointwise and all(
        isinstance(c, expr.Literal) for c in node.children[1:]
    ):
        return reuse_if_unchanged(node, rec)
    return node


def decompose_single_agg(
    named_expr: expr.NamedExpr,
    name_generator: Generator[str, None, None],
    *,
    is_top: bool,
    context: ExecutionContext,
) -> tuple[list[tuple[expr.NamedExpr, bool]], expr.NamedExpr]:
    """
    Decompose a single named aggregation.

    Parameters
    ----------
    named_expr
        The named aggregation to decompose
    name_generator
        Generator of unique names for temporaries introduced during decomposition.
    is_top
        Is this the top of an aggregation expression?
    context
        ExecutionContext in which the aggregation will run.

    Returns
    -------
    aggregations
        Pairs of expressions to apply as grouped aggregations (whose children
        may be evaluated pointwise) and flags indicating if the
        expression contained nested aggregations.
    post_aggregate
        Single expression to apply to post-process the grouped
        aggregations.

    Raises
    ------
    NotImplementedError
        If the expression contains nested aggregations or unsupported
        operations in a grouped aggregation context.
    """
    agg = named_expr.value
    name = named_expr.name
    if (
        not agg.is_pointwise
        and any(map(_is_literal_column_expr, agg.children))
        and not _is_single_value_literal_agg(agg, context)
    ):
        raise NotImplementedError(
            "Aggregating a list or Series literal in groupby/rolling/over"
        )
    if is_top:
        if _combines_columns_with_non_singleton_literal(agg):
            raise NotImplementedError(
                "Combining columns with a list or Series literal that does not have "
                "exactly one element in groupby/rolling/over"
            )
        if context in {
            ExecutionContext.ROLLING,
            ExecutionContext.WINDOW,
        } and _combines_aggregation_with_literal_column(agg, context):
            raise NotImplementedError(
                "Combining aggregations with a list or Series literal in rolling or over"
            )
        if _has_literal_column_ternary_branch(agg, context):
            raise NotImplementedError(
                "A list or Series literal as a when/then/otherwise branch in groupby/rolling/over"
            )
    if isinstance(agg, expr.UnaryFunction) and agg.name in {"max_by", "min_by"}:
        if context != ExecutionContext.GROUPBY:
            raise NotImplementedError(
                f"{agg.name} is only supported in groupby context"
            )
        val, by = agg.children
        for child in (val, by):
            child_aggs, _ = decompose_single_agg(
                expr.NamedExpr(next(name_generator), child),
                name_generator,
                is_top=False,
                context=context,
            )
            if any(nested_agg for _, nested_agg in child_aggs):
                raise NotImplementedError("Nested aggs in groupby not supported")
        if any(isinstance(node, expr.LiteralColumn) for node in traversal([val, by])):
            raise NotImplementedError(
                f"{agg.name} in groupby not supported with a literal column"
            )
        if not any(isinstance(node, expr.Col) for node in traversal([by])):
            raise NotImplementedError(
                f"{agg.name} in groupby requires 'by' to reference a column"
            )
        is_null = expr.BooleanFunction(
            DataType(pl.Boolean()),
            expr.BooleanFunction.Name.IsNull,
            (),
            by,
        )
        val = expr.Ternary(
            val.dtype,
            is_null,
            expr.Literal(val.dtype, None),
            val,
        )
        descending = agg.name == "max_by"
        if plc.traits.is_floating_point(by.dtype.plc_type):
            sorted_agg = expr.SortedAgg(
                agg.dtype,
                "first",
                (False, (True, True), (descending, descending)),
                val,
                expr.UnaryFunction(by.dtype, "mask_nans", (), by),
                by,
            )
        else:
            sorted_agg = expr.SortedAgg(
                agg.dtype,
                "first",
                (False, (True,), (descending,)),
                val,
                by,
            )
        return [(named_expr.reconstruct(sorted_agg), True)], named_expr.reconstruct(
            expr.Col(agg.dtype, name)
        )
    if isinstance(agg, expr.UnaryFunction) and agg.name in _WINDOW_ONLY_UNARY_FUNCTIONS:
        if context != ExecutionContext.WINDOW:
            raise NotImplementedError(
                f"{agg.name} is not supported in groupby or rolling context"
            )
        if _contains_fixed_size_rolling_window(agg.children[0]):
            raise NotImplementedError(
                f"{agg.name} over a window does not support nested fixed-size rolling"
            )
        if agg.name in {"diff", "shift", "shift_and_fill"}:
            if not isinstance(agg.children[1], expr.Literal):
                raise NotImplementedError(
                    f"{agg.name} over a window only supports a literal offset"
                )
            if agg.name == "shift_and_fill" and not isinstance(
                agg.children[2], expr.Literal
            ):
                raise NotImplementedError(
                    "shift over a window only supports a literal fill_value"
                )
        if agg.name == "diff" and agg.options[0] != "ignore":
            raise NotImplementedError(
                "diff over a window only supports null_behavior='ignore'"
            )
        if agg.name == "fill_null_with_strategy" and (
            strategy := agg.options[0]
        ) not in {"forward", "backward"}:
            raise NotImplementedError(
                f"fill_null({strategy=}) not supported in a groupy or rolling context"
            )
        # Ensure Polars semantics for dtype:
        # - average -> Float64
        # - min/max/dense/ordinal -> IDX_DTYPE (UInt32/UInt64)
        post_col: expr.Expr = expr.Col(agg.dtype, name)
        if agg.name == "rank":
            post_col = expr.Cast(agg.dtype, True, post_col)  # noqa: FBT003

        return [(named_expr, True)], named_expr.reconstruct(post_col)
    if isinstance(agg, expr.FixedSizeRollingWindow):
        if context != ExecutionContext.WINDOW:
            raise NotImplementedError(
                "Fixed-size rolling is not supported in groupby or rolling context"
            )
        if _contains_window_only_unary(agg.children[0]):
            raise NotImplementedError(
                "Fixed-size rolling over a window does not support nested "
                "window-only unary expressions"
            )
        return [(named_expr, True)], named_expr.reconstruct(expr.Col(agg.dtype, name))
    if isinstance(agg, expr.RollingWindow):
        if context != ExecutionContext.WINDOW:
            raise NotImplementedError(
                "Range rolling is not supported in groupby or rolling context"
            )
        if _contains_window_only_unary(agg.children[0]) or (
            _contains_fixed_size_rolling_window(agg.children[0])
            or _contains_range_rolling_window(agg.children[0])
        ):
            raise NotImplementedError(
                "Range rolling over a window does not support nested window expressions"
            )
        return [(named_expr, True)], named_expr.reconstruct(expr.Col(agg.dtype, name))
    if isinstance(agg, expr.UnaryFunction) and agg.name == "null_count":
        (child,) = agg.children

        is_null_bool = expr.BooleanFunction(
            DataType(pl.Boolean()),
            expr.BooleanFunction.Name.IsNull,
            (),
            child,
        )
        dtype = agg.dtype
        sum_name = next(name_generator)
        sum_agg = expr.NamedExpr(
            sum_name,
            expr.Agg(
                dtype,
                "sum",
                (),
                context,
                expr.Cast(dtype, True, is_null_bool),  # noqa: FBT003
            ),
        )
        return [(sum_agg, True)], named_expr.reconstruct(
            expr.Cast(dtype, True, expr.Col(dtype, sum_name))  # noqa: FBT003
        )
    if (
        isinstance(agg, expr.BooleanFunction)
        and agg.name == expr.BooleanFunction.Name.HasNulls
    ):
        (child,) = agg.children

        is_null_bool = expr.BooleanFunction(
            DataType(pl.Boolean()),
            expr.BooleanFunction.Name.IsNull,
            (),
            child,
        )
        count_dtype = DataType(pl.UInt32())
        sum_name = next(name_generator)
        sum_agg = expr.NamedExpr(
            sum_name,
            expr.Agg(
                count_dtype,
                "sum",
                (),
                context,
                expr.Cast(count_dtype, True, is_null_bool),  # noqa: FBT003
            ),
        )
        # The sum is null for an empty group or window, which has no nulls.
        null_count = expr.UnaryFunction(
            count_dtype,
            "fill_null",
            (),
            expr.Cast(count_dtype, True, expr.Col(count_dtype, sum_name)),  # noqa: FBT003
            expr.Literal(count_dtype, 0),
        )
        has_nulls = expr.BinOp(
            agg.dtype,
            plc.binaryop.BinaryOperator.GREATER,
            null_count,
            expr.Literal(count_dtype, 0),
        )
        return [(sum_agg, True)], named_expr.reconstruct(has_nulls)
    if isinstance(agg, expr.Col):
        # TODO: collect_list produces null for empty group in libcudf, empty list in polars.
        # But we need the nested value type, so need to track proper dtypes in our DSL.
        return [(named_expr, False)], named_expr.reconstruct(expr.Col(agg.dtype, name))
    if is_top and isinstance(agg, expr.Cast) and isinstance(agg.children[0], expr.Len):
        # Special case to fill nulls with zeros for empty group length calculations
        (child,) = agg.children
        child_agg, post = decompose_single_agg(
            expr.NamedExpr(next(name_generator), child),
            name_generator,
            is_top=True,
            context=context,
        )
        return child_agg, named_expr.reconstruct(
            replace_nulls(
                agg.reconstruct([post.value]),
                0,
                is_top=True,
            )
        )
    if isinstance(agg, expr.Len):
        return [(named_expr, True)], named_expr.reconstruct(expr.Col(agg.dtype, name))
    if isinstance(agg, (expr.Literal, expr.LiteralColumn)):
        return [], named_expr
    if isinstance(agg, expr.Agg):
        if agg.name == "quantile":
            # Second child the requested quantile (which is asserted
            # to be a literal on construction)
            child = agg.children[0]
        else:
            (child,) = agg.children
        if context == ExecutionContext.GROUPBY and agg.name in {"first", "last"}:
            # Polars plans x.f().first() as x.slice(0, 1).f().first(). Rewrite
            # it as f(x.first()), so f runs on the same row as in Polars.
            value = CachingVisitor(_replace_slice_with_agg, state={"agg": agg})(child)
            if value != child:
                return decompose_single_agg(
                    named_expr.reconstruct(value),
                    name_generator,
                    is_top=is_top,
                    context=context,
                )
        if (
            context == ExecutionContext.GROUPBY
            and agg.name in {"first", "last"}
            and isinstance(child, expr.SortBy)
        ):
            for sort_child in child.children:
                child_aggs, _ = decompose_single_agg(
                    expr.NamedExpr(next(name_generator), sort_child),
                    name_generator,
                    is_top=False,
                    context=context,
                )
                if any(
                    nested_agg for _, nested_agg in child_aggs
                ):  # pragma: no cover; polars 2.1 drops scalar sort keys
                    raise NotImplementedError(
                        "Nested aggs in sorted groupby aggregation not supported"
                    )
            return [
                (
                    named_expr.reconstruct(
                        expr.SortedAgg(
                            agg.dtype, agg.name, child.options, *child.children
                        )
                    ),
                    True,
                )
            ], named_expr.reconstruct(expr.Col(agg.dtype, name))
        # These reductions ignore nulls, so mask_nans gives the same result.
        if (
            context == ExecutionContext.GROUPBY
            and (
                agg.name
                in {
                    "max",
                    "mean",
                    "median",
                    "min",
                    "product",
                    "quantile",
                    "std",
                    "sum",
                    "var",
                }
                or (agg.name == "count" and not agg.options)
            )
            and isinstance(child, expr.UnaryFunction)
            and child.name == "drop_nans"
            and plc.traits.is_floating_point(child.children[0].dtype.plc_type)
        ):
            (child,) = child.children
            child = expr.UnaryFunction(child.dtype, "mask_nans", (), child)
        # Fuse drop_nulls().n_unique() into nunique(null_handling=EXCLUDE)
        # rather than materializing a filtered intermediate column.
        if (
            agg.name == "n_unique"
            and isinstance(child, expr.UnaryFunction)
            and child.name == "drop_nulls"
        ):
            (child,) = child.children
            agg = expr.Agg(agg.dtype, "n_unique", (True,), agg.context, child)
            named_expr = named_expr.reconstruct(agg)
        if agg.name == "item":
            if context != ExecutionContext.GROUPBY:
                raise NotImplementedError("item is only supported in groupby context")

            count_dtype = DataType(pl.Int32())
            allow_empty = agg.options
            assert isinstance(allow_empty, bool)
            count_name = next(name_generator)

            if isinstance(child, expr.Filter):
                value, predicate = child.children
                predicate = expr.UnaryFunction(
                    predicate.dtype,
                    "fill_null",
                    (),
                    predicate,
                    expr.Literal(predicate.dtype, value=False),
                )
                selected = expr.Ternary(
                    value.dtype,
                    predicate,
                    value,
                    expr.Literal(value.dtype, None),
                )

                # item() needs both the selected value and the number of
                # matching rows. Mask non-matching rows to null so
                # first_non_null extracts the selected value, and separately
                # sum the predicate to validate item cardinality.
                # TODO: Use libcudf predicated aggregations when available:
                # https://github.com/NVIDIA/cudf/issues/22947
                aggs, _ = decompose_single_agg(
                    expr.NamedExpr(next(name_generator), selected),
                    name_generator,
                    is_top=False,
                    context=context,
                )
                if any(has_agg for _, has_agg in aggs):
                    raise NotImplementedError("Nested aggs in groupby not supported")

                item_agg = expr.NamedExpr(
                    name,
                    expr.Agg(
                        agg.dtype,
                        "first_non_null",
                        None,
                        context,
                        selected,
                    ),
                )
                count_agg = expr.NamedExpr(
                    count_name,
                    expr.Agg(
                        count_dtype,
                        "sum",
                        None,
                        context,
                        expr.Cast(count_dtype, False, predicate),  # noqa: FBT003
                    ),
                )
            else:
                aggs, _ = decompose_single_agg(
                    expr.NamedExpr(next(name_generator), child),
                    name_generator,
                    is_top=False,
                    context=context,
                )
                if any(has_agg for _, has_agg in aggs):
                    raise NotImplementedError("Nested aggs in groupby not supported")

                item_agg = named_expr
                count_agg = expr.NamedExpr(count_name, expr.Len(count_dtype))

            return [(item_agg, True), (count_agg, True)], named_expr.reconstruct(
                expr.Item(
                    agg.dtype,
                    allow_empty,
                    expr.Col(agg.dtype, name),
                    expr.Col(count_dtype, count_name),
                )
            )
        needs_masking = agg.name in {"min", "max"} and plc.traits.is_floating_point(
            child.dtype.plc_type
        )
        if needs_masking and agg.options:
            # pl.col("a").nan_max or nan_min
            raise NotImplementedError("Nan propagation in groupby for min/max")
        aggs, _ = decompose_single_agg(
            expr.NamedExpr(next(name_generator), child),
            name_generator,
            is_top=False,
            context=context,
        )
        if any(has_agg for _, has_agg in aggs):
            raise NotImplementedError("Nested aggs in groupby not supported")

        child_dtype = child.dtype.plc_type
        req = agg.agg_request
        is_median = agg.name == "median"
        is_quantile = agg.name == "quantile"

        # quantile agg on decimal: unsupported -> keep dtype Decimal
        # mean/median on decimal: Polars returns float -> pre-cast
        decimal_unsupported = False
        if plc.traits.is_fixed_point(child_dtype):
            cast_for_quantile = is_quantile
            cast_for_mean_or_median = (
                agg.name in {"mean", "median"}
            ) and plc.traits.is_floating_point(agg.dtype.plc_type)

            if cast_for_quantile or cast_for_mean_or_median:
                child = expr.Cast(
                    agg.dtype
                    if plc.traits.is_floating_point(agg.dtype.plc_type)
                    else DataType(pl.Float64()),
                    True,  # noqa: FBT003
                    child,
                )
                child_dtype = child.dtype.plc_type
        is_group_quantile_supported = plc.traits.is_integral(
            child_dtype
        ) or plc.traits.is_floating_point(child_dtype)

        unsupported = (
            decimal_unsupported
            or ((is_median or is_quantile) and not is_group_quantile_supported)
        ) or (not plc.aggregation.is_valid_aggregation(child_dtype, req))
        if unsupported:
            if POLARS_VERSION_LT_22:  # pragma: no cover; legacy Polars behavior
                return [], named_expr.reconstruct(expr.Literal(child.dtype, None))
            raise NotImplementedError(
                f"Groupby aggregation {agg.name!r} does not support {child.dtype.polars_type}"
            )
        if needs_masking:
            child = expr.UnaryFunction(child.dtype, "mask_nans", (), child)
            # The aggregation is just reconstructed with the new
            # (potentially masked) child. This is safe because we recursed
            # to ensure there are no nested aggregations.

        # rebuild the agg with the transformed child
        new_children = [child] if not is_quantile else [child, agg.children[1]]
        named_expr = named_expr.reconstruct(agg.reconstruct(new_children))

        if agg.name in {"sum", "product"}:
            col = (
                expr.Cast(
                    agg.dtype,
                    True,  # noqa: FBT003
                    expr.Col(DataType(pl.datatypes.Int64()), name),
                )
                if (
                    plc.traits.is_integral(agg.dtype.plc_type)
                    and agg.dtype.id() != plc.TypeId.INT64
                )
                else expr.Col(agg.dtype, name)
            )
            if agg.name == "sum" and agg.options:
                return [(named_expr, True)], expr.NamedExpr(name, col)
            # Polars semantics for sum differ by context:
            # - GROUPBY: sum(all-null group) => 0; sum(empty group) => 0  (fill-null)
            # - ROLLING: sum(all-null window) => null; sum(empty window) => 0 (fill only if empty)
            #
            # Must post-process because libcudf returns null for both empty and all-null windows/groups
            # product uses an identity of 1 (empty/all-null product is 1 in polars).
            identity = 1 if agg.name == "product" else 0
            return [(named_expr, True)], expr.NamedExpr(
                name,
                replace_nulls(
                    col, identity, is_top=is_top or context == ExecutionContext.GROUPBY
                ),
            )
        elif agg.name in {"mean", "median", "quantile", "std", "var"}:
            post_agg_col: expr.Expr = expr.Col(
                DataType(pl.Float64()), name
            )  # libcudf promotes to float64
            if agg.dtype.plc_type.id() == plc.TypeId.FLOAT32:
                # Cast back to float32 to match Polars
                post_agg_col = expr.Cast(agg.dtype, True, post_agg_col)  # noqa: FBT003
            return [(named_expr, True)], named_expr.reconstruct(post_agg_col)
        else:
            return [(named_expr, True)], named_expr.reconstruct(
                expr.Col(agg.dtype, name)
            )
    if isinstance(agg, expr.Ternary):
        when, then, otherwise = agg.children

        when_aggs, when_post = decompose_single_agg(
            expr.NamedExpr(next(name_generator), when),
            name_generator,
            is_top=False,
            context=context,
        )
        then_aggs, then_post = decompose_single_agg(
            expr.NamedExpr(next(name_generator), then),
            name_generator,
            is_top=False,
            context=context,
        )
        otherwise_aggs, otherwise_post = decompose_single_agg(
            expr.NamedExpr(next(name_generator), otherwise),
            name_generator,
            is_top=False,
            context=context,
        )

        when_has = any(h for _, h in when_aggs)
        then_has = any(h for _, h in then_aggs)
        otherwise_has = any(h for _, h in otherwise_aggs)

        if is_top and not (when_has or then_has or otherwise_has):
            raise NotImplementedError(
                "Broadcasted ternary with list output in groupby is not supported"
            )

        for post, has in (
            (when_post, when_has),
            (then_post, then_has),
            (otherwise_post, otherwise_has),
        ):
            if is_top and not has and not isinstance(post.value, expr.Literal):
                raise NotImplementedError(
                    "Broadcasting aggregated expressions in groupby/rolling"
                )

        return [*when_aggs, *then_aggs, *otherwise_aggs], named_expr.reconstruct(
            agg.reconstruct([when_post.value, then_post.value, otherwise_post.value])
        )
    if not agg.is_pointwise and isinstance(agg, expr.BooleanFunction):
        raise NotImplementedError(
            f"Non pointwise boolean function {agg.name!r} not supported in groupby or rolling context"
        )
    if agg.is_pointwise:
        aggs, posts = _decompose_aggs(
            (expr.NamedExpr(next(name_generator), child) for child in agg.children),
            name_generator,
            is_top=False,
            context=context,
        )
        if any(has_agg for _, has_agg in aggs):
            if not all(
                has_agg or isinstance(agg.value, expr.Literal) for agg, has_agg in aggs
            ):
                raise NotImplementedError(
                    "Broadcasting aggregated expressions in groupby/rolling"
                )
            # Any pointwise expression can be handled either by
            # post-evaluation (if outside an aggregation).
            return (
                aggs,
                named_expr.reconstruct(agg.reconstruct([p.value for p in posts])),
            )
        elif all(
            isinstance(node, expr.Literal)
            for node in traversal([agg])
            if not node.children
        ) and (is_top or agg.all_pointwise()):
            # Keep scalar expressions available for post-evaluation, including
            # when they are operands of another grouped expression.
            return [], named_expr
        elif is_top and _is_literal_column_expr(agg):
            raise NotImplementedError(
                "Expressions of only list or Series literals in groupby/rolling/over"
            )
        else:
            # Or pre-evaluation if inside an aggregation.
            return (
                [(named_expr, False)],
                named_expr.reconstruct(expr.Col(agg.dtype, name)),
            )
    raise NotImplementedError(f"No support for {type(agg)} in groupby/rolling")


def _decompose_aggs(
    aggs: Iterable[expr.NamedExpr],
    name_generator: Generator[str, None, None],
    *,
    is_top: bool,
    context: ExecutionContext,
) -> tuple[list[tuple[expr.NamedExpr, bool]], Sequence[expr.NamedExpr]]:
    new_aggs, post = zip(
        *(
            decompose_single_agg(agg, name_generator, is_top=is_top, context=context)
            for agg in aggs
        ),
        strict=True,
    )
    return list(itertools.chain.from_iterable(new_aggs)), post


def decompose_aggs(
    aggs: Iterable[expr.NamedExpr],
    name_generator: Generator[str, None, None],
    *,
    context: ExecutionContext,
) -> tuple[list[expr.NamedExpr], Sequence[expr.NamedExpr]]:
    """
    Process arbitrary aggregations into a form we can handle in grouped aggregations.

    Parameters
    ----------
    aggs
        List of aggregation expressions
    name_generator
        Generator of unique names for temporaries introduced during decomposition.
    context
        ExecutionContext in which the aggregation will run.

    Returns
    -------
    aggregations
        Aggregations to apply in the groupby node.
    post_aggregations
        Expressions to apply after aggregating (as a ``Select``).

    Notes
    -----
    The aggregation expressions are guaranteed to either be
    expressions that can be pointwise evaluated before the groupby
    operation, or aggregations of such expressions.

    Raises
    ------
    NotImplementedError
        For unsupported aggregation combinations.
    """
    new_aggs, post = _decompose_aggs(aggs, name_generator, is_top=True, context=context)
    return [agg for agg, _ in new_aggs], post


def apply_pre_evaluation(
    output_schema: Schema,
    keys: Sequence[expr.NamedExpr],
    original_aggs: Sequence[expr.NamedExpr],
    name_generator: Generator[str, None, None],
    context: ExecutionContext,
    *extra_columns: expr.NamedExpr,
) -> tuple[Sequence[expr.NamedExpr], Schema, Callable[[ir.IR], ir.IR]]:
    """
    Apply pre-evaluation to aggregations in a grouped or rolling context.

    Parameters
    ----------
    output_schema
        Schema of the plan node we're rewriting.
    keys
        Grouping keys (may be empty).
    original_aggs
        Aggregation expressions to rewrite.
    name_generator
        Generator of unique names for temporaries introduced during decomposition.
    context
        ExecutionContext in which the aggregation will run.
    extra_columns
        Any additional columns to be included in the output (only
        relevant for rolling aggregations). Columns will appear in the
        order `keys, extra_columns, original_aggs`.

    Returns
    -------
    aggregations
        The required aggregations.
    schema
        The new schema of the aggregation node
    post_process
        Function to apply to the aggregation node to apply any
        post-processing.

    Raises
    ------
    NotImplementedError
        If the aggregations are somehow unsupported.
    """
    for named_agg in original_aggs:
        # Polars collects an aggregation combined with a Series literal into
        # a list per group, which the aggregation does not produce.
        if (
            output_schema[named_agg.name].id() == plc.TypeId.LIST
            and named_agg.value.dtype.id() != plc.TypeId.LIST
            and _contains_aggregation_and_literal_column(named_agg.value)
        ):
            raise NotImplementedError(
                "Combining aggregations with a list or Series literal in groupby/rolling"
            )
    aggs, post = decompose_aggs(original_aggs, name_generator, context=context)
    assert len(post) == len(original_aggs), (
        f"Unexpected number of post-aggs {len(post)=} {len(original_aggs)=}"
    )
    # Order-preserving unique
    aggs = list(dict.fromkeys(aggs).keys())
    if any(not isinstance(e.value, expr.Col) for e in post):
        selection = [
            *(key.reconstruct(expr.Col(key.value.dtype, key.name)) for key in keys),
            *extra_columns,
            *post,
        ]
        inter_schema = {
            e.name: e.value.dtype for e in itertools.chain(keys, extra_columns, aggs)
        }
        return (
            aggs,
            inter_schema,
            partial(ir.Select, output_schema, selection, True),  # noqa: FBT003
        )
    else:
        return aggs, output_schema, lambda inp: inp
