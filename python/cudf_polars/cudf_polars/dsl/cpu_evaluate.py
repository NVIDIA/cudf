# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Evaluate IR nodes on the CPU with Polars.

The functions in this module rebuild a Polars query from a single IR node
and its expressions, run it with the Polars CPU engine, and move the result
back to the device. They are used by the streaming executor when
``rank_local_cpu_compute`` is enabled.
"""

from __future__ import annotations

import functools
import operator
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, cast

import polars as pl
import polars.selectors as cs

import pylibcudf as plc
from rapidsmpf.statistics import Formatter

from cudf_polars.containers import DataFrame
from cudf_polars.dsl import expr, ir
from cudf_polars.dsl.expressions.base import ExecutionContext
from cudf_polars.utils.config import RankLocalCPUComputeMode

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cudf_polars.containers import DataType
    from cudf_polars.dsl.ir import IR, IRExecutionContext
    from cudf_polars.typing import Schema

__all__ = ["cpu_evaluate", "evaluate_ir", "expr_to_polars", "is_cpu_capable"]

type JoinStrategy = Literal["inner", "left", "right", "full", "semi", "anti", "cross"]


@functools.singledispatch
def expr_to_polars(e: expr.Expr) -> pl.Expr:
    """
    Convert an expression to a Polars expression.

    Parameters
    ----------
    e
        The expression to convert.

    Returns
    -------
    A Polars expression with the same semantics as ``e``.

    Raises
    ------
    NotImplementedError
        If ``e`` or one of its children has no Polars conversion.
    """
    raise NotImplementedError(f"No Polars conversion for {type(e).__name__}")


def _col(name: str) -> pl.Expr:
    """Select the column ``name``, which ``pl.col`` reads as a regex if it is ``^...$``."""
    return cs.by_name(name).as_expr()


@expr_to_polars.register
def _(e: expr.Col) -> pl.Expr:
    return _col(e.name)


@expr_to_polars.register
def _(e: expr.Literal) -> pl.Expr:
    return pl.lit(e.value, dtype=e.dtype.polars_type)


@expr_to_polars.register
def _(e: expr.LiteralColumn) -> pl.Expr:
    # do_evaluate broadcasts a column of length one like a scalar.
    return pl.lit(e.value).first() if len(e.value) == 1 else pl.lit(e.value)


@expr_to_polars.register
def _(e: expr.Cast) -> pl.Expr:
    (child,) = e.children
    if plc.traits.is_floating_point(child.dtype.plc_type) and isinstance(
        e.dtype.polars_type, pl.String
    ):
        # libcudf formats floats with a fixed number of digits.
        raise NotImplementedError("Cast from float to string")
    if (
        e.strict
        and plc.traits.is_integral_not_bool(child.dtype.plc_type)
        and plc.traits.is_integral_not_bool(e.dtype.plc_type)
    ):
        # libcudf wraps out of range integers instead of raising.
        return expr_to_polars(child).cast(
            e.dtype.polars_type, strict=False, wrap_numerical=True
        )
    return expr_to_polars(child).cast(e.dtype.polars_type, strict=e.strict)


@expr_to_polars.register
def _(e: expr.Len) -> pl.Expr:
    return pl.len()


@expr_to_polars.register
def _(e: expr.Ternary) -> pl.Expr:
    if any(isinstance(c, (expr.Slice, expr.Filter)) for c in e.children):
        # do_evaluate raises for branches of different lengths, Polars may not.
        raise NotImplementedError("Ternary with a branch that changes length")
    when, then, otherwise = (expr_to_polars(c) for c in e.children)
    return pl.when(when).then(then).otherwise(otherwise)


# The Polars expression of each unary function in ``UnaryFunction._OP_MAPPING``,
# applied after casting the operand to the result type as do_evaluate does.
UNARY_OPS: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "sin": pl.Expr.sin,
    "cos": pl.Expr.cos,
    "tan": pl.Expr.tan,
    "arcsin": pl.Expr.arcsin,
    "arccos": pl.Expr.arccos,
    "arctan": pl.Expr.arctan,
    "sinh": pl.Expr.sinh,
    "cosh": pl.Expr.cosh,
    "tanh": pl.Expr.tanh,
    "arcsinh": pl.Expr.arcsinh,
    "arccosh": pl.Expr.arccosh,
    "arctanh": pl.Expr.arctanh,
    "exp": pl.Expr.exp,
    "sqrt": pl.Expr.sqrt,
    "cbrt": pl.Expr.cbrt,
    "ceil": pl.Expr.ceil,
    "floor": pl.Expr.floor,
    "abs": pl.Expr.abs,
    "bit_invert": operator.invert,
    "not": operator.invert,
    "negate": operator.neg,
    # Not a Polars function, only built by cudf-polars.
    "rint": functools.partial(pl.Expr.round, decimals=0, mode="half_to_even"),
}


# The Polars expression of the binary operators that do_evaluate passes to
# ``plc.binaryop.binary_operation``.
BINARY_OPS: dict[plc.binaryop.BinaryOperator, Callable[[pl.Expr, pl.Expr], pl.Expr]] = {
    plc.binaryop.BinaryOperator.EQUAL: operator.eq,
    plc.binaryop.BinaryOperator.NULL_EQUALS: pl.Expr.eq_missing,
    plc.binaryop.BinaryOperator.NOT_EQUAL: operator.ne,
    plc.binaryop.BinaryOperator.NULL_NOT_EQUALS: pl.Expr.ne_missing,
    plc.binaryop.BinaryOperator.LESS: operator.lt,
    plc.binaryop.BinaryOperator.LESS_EQUAL: operator.le,
    plc.binaryop.BinaryOperator.GREATER: operator.gt,
    plc.binaryop.BinaryOperator.GREATER_EQUAL: operator.ge,
    plc.binaryop.BinaryOperator.ADD: operator.add,
    plc.binaryop.BinaryOperator.SUB: operator.sub,
    plc.binaryop.BinaryOperator.MUL: operator.mul,
    plc.binaryop.BinaryOperator.TRUE_DIV: operator.truediv,
    plc.binaryop.BinaryOperator.FLOOR_DIV: operator.floordiv,
    plc.binaryop.BinaryOperator.PYMOD: operator.mod,
    plc.binaryop.BinaryOperator.NULL_LOGICAL_AND: operator.and_,
    plc.binaryop.BinaryOperator.NULL_LOGICAL_OR: operator.or_,
    plc.binaryop.BinaryOperator.BITWISE_AND: operator.and_,
    plc.binaryop.BinaryOperator.BITWISE_OR: operator.or_,
    plc.binaryop.BinaryOperator.BITWISE_XOR: operator.xor,
    plc.binaryop.BinaryOperator.POW: operator.pow,
    plc.binaryop.BinaryOperator.INT_POW: operator.pow,
    plc.binaryop.BinaryOperator.LOG_BASE: pl.Expr.log,
    plc.binaryop.BinaryOperator.ATAN2: pl.arctan2,
}


@expr_to_polars.register
def _(e: expr.BinOp) -> pl.Expr:
    left, right = (expr_to_polars(c) for c in e.children)
    if e.op == plc.binaryop.BinaryOperator.DIV:
        # DIV is true division only for a floating point result.
        if not plc.traits.is_floating_point(e.dtype.plc_type):
            raise NotImplementedError(f"DIV with result type {e.dtype}")
        return (left / right).cast(e.dtype.polars_type)
    try:
        op = BINARY_OPS[e.op]
    except KeyError:
        raise NotImplementedError(f"Binary operator {e.op.name}") from None
    if (
        e.op in expr.BinOp._NAN_AWARE_COMPARISONS
        and sum(plc.traits.is_floating_point(c.dtype.plc_type) for c in e.children) == 1
    ):
        # With one floating point operand, libcudf compares NaN as IEEE 754
        # does, while Polars orders NaN above every other value.
        raise NotImplementedError("Comparison of a floating point operand")
    return op(left, right).cast(e.dtype.polars_type)


_BOOLEAN_FUNCTIONS: dict[expr.BooleanFunction.Name, Callable[[pl.Expr], pl.Expr]] = {
    expr.BooleanFunction.Name.IsNull: pl.Expr.is_null,
    expr.BooleanFunction.Name.IsNotNull: pl.Expr.is_not_null,
    expr.BooleanFunction.Name.Not: pl.Expr.not_,
    expr.BooleanFunction.Name.IsNan: pl.Expr.is_nan,
    expr.BooleanFunction.Name.IsNotNan: pl.Expr.is_not_nan,
    expr.BooleanFunction.Name.IsFinite: pl.Expr.is_finite,
    expr.BooleanFunction.Name.IsInfinite: pl.Expr.is_infinite,
    expr.BooleanFunction.Name.IsDuplicated: pl.Expr.is_duplicated,
    expr.BooleanFunction.Name.IsUnique: pl.Expr.is_unique,
    expr.BooleanFunction.Name.IsFirstDistinct: pl.Expr.is_first_distinct,
    expr.BooleanFunction.Name.IsLastDistinct: pl.Expr.is_last_distinct,
    expr.BooleanFunction.Name.HasNulls: pl.Expr.has_nulls,
    expr.BooleanFunction.Name.IsEmpty: lambda value: value.len() == 0,
}


@expr_to_polars.register
def _(e: expr.BooleanFunction) -> pl.Expr:
    args = [expr_to_polars(c) for c in e.children]
    Name = expr.BooleanFunction.Name
    if e.name in _BOOLEAN_FUNCTIONS:
        (value,) = args
        return _BOOLEAN_FUNCTIONS[e.name](value)
    if e.name in (Name.Any, Name.All):
        ((value,), (ignore_nulls,)) = args, e.options
        return (
            value.any(ignore_nulls=ignore_nulls)
            if e.name is Name.Any
            else value.all(ignore_nulls=ignore_nulls)
        )
    if e.name is Name.AnyHorizontal:  # pragma: no cover; polars plans these as BinOp
        return pl.any_horizontal(args)
    if e.name is Name.AllHorizontal:  # pragma: no cover; polars plans these as BinOp
        return pl.all_horizontal(args)
    if e.name is Name.IsIn:
        needles, haystack = args
        (nulls_equal,) = e.options
        return needles.is_in(haystack, nulls_equal=nulls_equal)
    if e.name is Name.IsClose:
        value, other = args
        abs_tol, rel_tol, nans_equal = e.options
        return value.is_close(
            other, abs_tol=abs_tol, rel_tol=rel_tol, nans_equal=nans_equal
        )
    if e.name is Name.IsSorted:
        # Not an expression in Polars, so it stays on the GPU.
        raise NotImplementedError("Boolean function IsSorted")
    raise NotImplementedError(f"Boolean function {e.name.name}")


# The aggregation converters follow ``Agg.do_evaluate`` (FRAME context) and
# libcudf grouped aggregation (GROUPBY context), which is not always Polars.
# Translation and the streaming planner rely on this, for example a grouped
# sum is null for an all-null group and a later expression fills in zero.


def _agg_min_max(name: Literal["min", "max"], value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """
    Convert a ``min`` or ``max`` aggregation, as given by ``name``.

    With ``propagate_nans`` in ``e.options``, a NaN gives NaN. Otherwise NaNs
    are ignored, so only NaN values give null.
    """
    if e.options:  # propagate_nans
        return value.nan_min() if name == "min" else value.nan_max()
    if plc.traits.is_floating_point(e.children[0].dtype.plc_type):
        # NaNs are ignored, so only NaNs give null.
        value = value.fill_nan(None)
    return value.min() if name == "min" else value.max()


def _agg_sum(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """
    Convert a ``sum`` aggregation.

    The sum of an empty or all-null input is null in a group by, as in
    libcudf, and when ``e.options`` is set, as in ``Agg.do_evaluate``.
    Otherwise it is zero.

    The sum accumulates in the libcudf type: 64-bit integers for an integer
    group by sum, and the result type for a reduction.
    """
    if e.context == ExecutionContext.GROUPBY:
        child_type = e.children[0].dtype.plc_type
        if plc.traits.is_integral_not_bool(child_type):
            value = value.cast(
                pl.UInt64 if plc.traits.is_unsigned(child_type) else pl.Int64
            )
    else:
        value = value.cast(e.dtype.polars_type)
    if e.options or e.context == ExecutionContext.GROUPBY:
        return pl.when(value.count() > 0).then(value.sum())
    return value.sum()


def _agg_product(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """Convert a ``product`` aggregation, which is null for an all-null group."""
    if e.context == ExecutionContext.GROUPBY:
        return pl.when(value.count() > 0).then(value.product())
    return value.product()


def _agg_count(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """Convert a ``count`` aggregation, which counts nulls if ``e.options`` is set."""
    return value.len() if e.options else value.count()  # options is include_nulls


def _agg_n_unique(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """Convert an ``n_unique`` aggregation, ignoring nulls if ``e.options`` is set."""
    return value.drop_nulls().n_unique() if e.options else value.n_unique()


def _agg_std(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """Convert a ``std`` aggregation, with the delta degrees of freedom in ``e.options``."""
    return value.std(ddof=e.options)


def _agg_var(value: pl.Expr, e: expr.Agg) -> pl.Expr:
    """Convert a ``var`` aggregation, with the delta degrees of freedom in ``e.options``."""
    return value.var(ddof=e.options)


_AGGS: dict[str, Callable[[pl.Expr, expr.Agg], pl.Expr]] = {
    "min": functools.partial(_agg_min_max, "min"),
    "max": functools.partial(_agg_min_max, "max"),
    "sum": _agg_sum,
    "product": _agg_product,
    "count": _agg_count,
    "n_unique": _agg_n_unique,
    "std": _agg_std,
    "var": _agg_var,
    "mean": lambda value, _: value.mean(),
    "median": lambda value, _: value.median(),
    "first": lambda value, _: value.first(),
    "last": lambda value, _: value.last(),
    # Without options, as in a group by, do_evaluate takes the first value.
    "item": lambda value, e: (
        value.first() if e.options is None else value.item(allow_empty=e.options)
    ),
    "first_non_null": lambda value, _: value.drop_nulls().first(),
    "implode": lambda value, _: value.implode(),
}


@expr_to_polars.register
def _(e: expr.Agg) -> pl.Expr:
    if e.context not in (ExecutionContext.FRAME, ExecutionContext.GROUPBY):
        raise NotImplementedError(f"Aggregation in {e.context.name} context")
    if e.name == "quantile":
        child, quantile = e.children
        assert isinstance(quantile, expr.Literal)
        return (
            expr_to_polars(child)
            .quantile(quantile.value, interpolation=e.options)
            .cast(e.dtype.polars_type)
        )
    try:
        func = _AGGS[e.name]
    except KeyError:
        raise NotImplementedError(f"Aggregation {e.name}") from None
    (child,) = e.children
    # Like libcudf, wrap an integer result that is out of range of e.dtype,
    # such as a grouped Int32 sum.
    return func(expr_to_polars(child), e).cast(e.dtype.polars_type, wrap_numerical=True)


def _int_value(e: expr.Expr) -> int:
    """
    Return the value of an integer argument of a function.

    Parameters
    ----------
    e
        The argument.

    Returns
    -------
    The value of ``e``.

    Raises
    ------
    NotImplementedError
        If ``e`` is not a literal. Polars takes a scalar for these arguments.
    """
    if not isinstance(e, expr.Literal):
        raise NotImplementedError("Non-literal integer argument")
    return e.value


# Functions without options whose single operand maps to the Polars method of
# the same name.
_UNARY_NO_OPTIONS = frozenset(
    {
        "approx_n_unique",
        "arg_max",
        "arg_min",
        "arg_unique",
        "drop_nans",
        "mode",
        "null_count",
        "reverse",
        "unique_counts",
    }
)


@expr_to_polars.register
def _unary_function(e: expr.UnaryFunction) -> pl.Expr:
    """
    Convert a unary function to a Polars expression.

    Parameters
    ----------
    e
        The unary function.

    Returns
    -------
    The Polars expression of ``e``.

    Raises
    ------
    NotImplementedError
        If ``e`` has no Polars conversion, or its CPU result would differ from
        ``do_evaluate``.
    """
    name = e.name
    children = [expr_to_polars(c) for c in e.children]
    if name == "mask_nans":
        return children[0].fill_nan(None)
    if name == "set_sorted":
        # options: descending, and a flag that do_evaluate ignores.
        ((value,), (descending, _)) = children, e.options  # pyrefly: ignore[bad-unpacking]
        return value.set_sorted(descending=descending)  # pyrefly: ignore[bad-argument-type]
    if name == "drop_nulls":
        return children[0].drop_nulls()
    if name == "fill_null":
        value, fill = children
        return value.fill_null(fill).cast(e.dtype.polars_type)
    if name in UNARY_OPS:
        (value,) = children
        return UNARY_OPS[name](value.cast(e.dtype.polars_type))
    if name in {"cot", "degrees", "log1p", "radians", "sign"}:
        (value,) = children
        return getattr(value.cast(e.dtype.polars_type), name)()
    if name in _UNARY_NO_OPTIONS:
        (value,) = children
        return getattr(value, name)()
    if name in {"cum_count", "cum_max", "cum_min", "cum_prod", "cum_sum"}:
        ((value,), (reverse,)) = children, e.options
        return getattr(value, name)(reverse=reverse)
    if name == "round":
        (value,) = children
        decimals, mode = e.options  # pyrefly: ignore[bad-unpacking]
        return value.round(decimals, mode=mode)  # pyrefly: ignore[bad-argument-type]
    if name in {"round_sig_figs", "truncate"}:
        # do_evaluate gives NaN for an infinite value, Polars keeps it.
        raise NotImplementedError(f"Unary function {name}")
    if name == "diff":
        # children: value, n. options: null_behavior.
        (null_behavior,) = e.options
        return children[0].diff(_int_value(e.children[1]), null_behavior)  # pyrefly: ignore[bad-argument-type]
    if name == "pct_change":
        # children: value, n.
        return children[0].pct_change(_int_value(e.children[1]))
    if name == "shift":
        # children: value, n.
        return children[0].shift(_int_value(e.children[1]))
    if name == "shift_and_fill":
        # children: value, n, fill_value.
        return children[0].shift(_int_value(e.children[1]), fill_value=children[2])
    if name == "extend_constant":
        # children: value, fill_value, n.
        value, fill, n = children
        return value.extend_constant(fill, _int_value(e.children[2]))
    if name == "gather_every":
        # options: offset, n, the reverse of the Polars argument order.
        (value,) = children
        offset, n = e.options  # pyrefly: ignore[bad-unpacking]
        return value.gather_every(n, offset)  # pyrefly: ignore[bad-argument-type]
    if name == "unique":
        if e.dtype != e.children[0].dtype:
            # The streaming planner gives the result the dtype of its count,
            # which do_evaluate ignores.
            raise NotImplementedError("unique with a different result dtype")
        ((value,), (maintain_order,)) = children, e.options
        return value.unique(maintain_order=maintain_order)  # pyrefly: ignore[bad-argument-type]
    if name == "arg_sort":
        (value,) = children
        descending, nulls_last = e.options  # pyrefly: ignore[bad-unpacking]
        return value.arg_sort(descending=descending, nulls_last=nulls_last)  # pyrefly: ignore[bad-argument-type]
    if name == "argwhere":
        return pl.arg_where(children[0])
    if name == "entropy":
        (value,) = children
        base, normalize = e.options  # pyrefly: ignore[bad-unpacking]
        if not normalize:
            # do_evaluate differs from Polars for a single value.
            raise NotImplementedError("entropy without normalization")
        return value.entropy(base=base, normalize=normalize)  # pyrefly: ignore[bad-argument-type]
    if name == "value_counts":
        (value,) = children
        sort, parallel, count_name, normalize = e.options  # pyrefly: ignore[bad-unpacking]
        return value.value_counts(
            sort=sort,  # pyrefly: ignore[bad-argument-type]
            parallel=parallel,
            name=count_name,
            normalize=normalize,
        )
    if name == "search_sorted":
        value, needles = children
        side, descending = e.options  # pyrefly: ignore[bad-unpacking]
        return value.search_sorted(needles, side=side, descending=descending)  # pyrefly: ignore[bad-argument-type]
    if name == "fill_null_with_strategy":
        (value,) = children
        strategy, limit = e.options  # pyrefly: ignore[bad-unpacking]
        return value.fill_null(strategy=strategy, limit=limit)  # pyrefly: ignore[bad-argument-type]
    if name == "rank":
        (value,) = children
        method, descending, seed = e.options  # pyrefly: ignore[bad-unpacking]
        return value.rank(method, descending=descending, seed=seed)  # pyrefly: ignore[bad-argument-type]
    if name == "top_k":
        # children: value, k. options: reverse, which makes it bottom_k.
        ((value, _), (reverse,)) = children, e.options
        k = _int_value(e.children[1])
        return value.bottom_k(k) if reverse else value.top_k(k)
    if name == "top_k_by":
        # children: value, k, keys. options: a descending flag per key.
        if not all(c.is_pointwise for c in e.children[2:]):
            # do_evaluate broadcasts a scalar key, Polars raises.
            raise NotImplementedError("top_k_by with a non-pointwise key")
        value, _, *keys = children
        (descending,) = e.options
        return value.top_k_by(keys, _int_value(e.children[1]), reverse=descending)
    if name in {"max_by", "min_by"}:
        value, key = children
        return getattr(value, name)(key)
    if name == "clip":
        # options: whether a lower and an upper bound follow in children.
        value, *bounds = children
        has_min, has_max = e.options  # pyrefly: ignore[bad-unpacking]
        it = iter(bounds)
        lower = next(it) if has_min else None
        upper = next(it) if has_max else None
        return value.clip(lower, upper)
    if name == "coalesce":
        return pl.coalesce(children).cast(e.dtype.polars_type)
    if name in {"max_horizontal", "min_horizontal"}:
        return getattr(pl, name)(children).cast(e.dtype.polars_type)
    if name in {"mean_horizontal", "sum_horizontal"}:
        (ignore_nulls,) = e.options
        return getattr(pl, name)(children, ignore_nulls=ignore_nulls).cast(
            e.dtype.polars_type
        )
    if name == "repeat_by":
        value, counts = children
        return value.repeat_by(counts)
    if name == "index_of":
        value, needle = children
        return value.index_of(needle)
    raise NotImplementedError(f"Unary function {name}")


@expr_to_polars.register
def _(e: expr.Sort) -> pl.Expr:
    (child,) = e.children
    _, nulls_last, descending = e.options
    # A stable sort is a valid result for an unstable one.
    return expr_to_polars(child).sort(descending=descending, nulls_last=nulls_last)


@expr_to_polars.register
def _(e: expr.SortBy) -> pl.Expr:
    value, *by = (expr_to_polars(c) for c in e.children)
    _, nulls_last, descending = e.options
    return value.sort_by(
        by, descending=descending, nulls_last=nulls_last, maintain_order=True
    )


@expr_to_polars.register
def _(e: expr.Filter) -> pl.Expr:
    values, mask = (expr_to_polars(c) for c in e.children)
    return values.filter(mask)


@expr_to_polars.register
def _(e: expr.Slice) -> pl.Expr:
    (child,) = e.children
    return expr_to_polars(child).slice(e.offset, e.length)


def _named(exprs: tuple[expr.NamedExpr, ...]) -> list[pl.Expr]:
    """Convert named expressions to Polars expressions with the same names."""
    return [expr_to_polars(ne.value).alias(ne.name) for ne in exprs]


def _select(df: pl.LazyFrame, exprs: Sequence[pl.Expr | str]) -> pl.LazyFrame:
    """
    Select ``exprs`` from ``df``, keeping the row count when ``exprs`` is empty.

    ``LazyFrame.select`` with no expressions gives a frame without rows.
    """
    return df.select(exprs) if exprs else df.drop(cs.all())


def _conform(df: pl.LazyFrame, schema: Schema) -> pl.LazyFrame:
    """
    Select the columns of ``schema`` in order, cast to their dtypes.

    A grouped pointwise expression produces a list column, while ``schema``
    records the element dtype, as in ``GroupBy.do_evaluate``. Such columns
    are not cast.
    """
    actual = df.collect_schema()
    return _select(
        df,
        [
            _col(name)
            if isinstance(actual[name], pl.List)
            and not isinstance(dtype.polars_type, pl.List)
            else _col(name).cast(dtype.polars_type)
            for name, dtype in schema.items()
        ],
    )


@functools.singledispatch
def _ir_to_cpu_polars(node: IR) -> Callable[..., pl.LazyFrame]:  # pragma: no cover
    """
    Return a function that evaluates ``node`` on Polars lazy frames.

    The function takes one lazy frame per child of ``node``. Raises
    ``NotImplementedError`` if ``node`` or one of its expressions has no
    Polars conversion.
    """
    raise NotImplementedError(f"No Polars evaluation for {type(node).__name__}")


@_ir_to_cpu_polars.register
def _(node: ir.Select) -> Callable[..., pl.LazyFrame]:
    exprs = _named(node.exprs)
    return lambda df: _select(df, exprs)


@_ir_to_cpu_polars.register
def _(node: ir.HStack) -> Callable[..., pl.LazyFrame]:
    exprs = _named(node.columns)
    return lambda df: df.with_columns(exprs)


@_ir_to_cpu_polars.register
def _(node: ir.Filter) -> Callable[..., pl.LazyFrame]:
    mask = expr_to_polars(node.mask.value)
    return lambda df: df.filter(mask)


@_ir_to_cpu_polars.register
def _(node: ir.Projection) -> Callable[..., pl.LazyFrame]:
    columns = [_col(name) for name in node.schema]
    return lambda df: _select(df, columns)


@_ir_to_cpu_polars.register
def _(node: ir.GroupBy) -> Callable[..., pl.LazyFrame]:
    keys = _named(node.keys)
    aggs = _named(node.agg_requests)
    maintain_order = node.maintain_order
    zlice = node.zlice

    def apply(df: pl.LazyFrame) -> pl.LazyFrame:
        result = df.group_by(keys, maintain_order=maintain_order).agg(aggs)
        return result if zlice is None else result.slice(*zlice)

    return apply


@_ir_to_cpu_polars.register
def _(node: ir.Sort) -> Callable[..., pl.LazyFrame]:
    by = [expr_to_polars(ne.value) for ne in node.by]
    descending = [o == plc.types.Order.DESCENDING for o in node.order]
    # libcudf places nulls relative to the sort order, Polars absolutely.
    nulls_last = [
        (n == plc.types.NullOrder.AFTER) != d
        for n, d in zip(node.null_order, descending, strict=True)
    ]
    stable = node.stable
    zlice = node.zlice

    def apply(df: pl.LazyFrame) -> pl.LazyFrame:
        result = df.sort(
            by, descending=descending, nulls_last=nulls_last, maintain_order=stable
        )
        return result if zlice is None else result.slice(*zlice)

    return apply


@_ir_to_cpu_polars.register
def _(node: ir.Distinct) -> Callable[..., pl.LazyFrame]:
    subset = None if node.subset is None else sorted(node.subset)
    # The Polars name of the keep option, the inverse of Distinct._KEEP_MAP.
    keep = {option: name for name, option in ir.Distinct._KEEP_MAP.items()}[node.keep]
    stable = node.stable
    zlice = node.zlice

    def apply(df: pl.LazyFrame) -> pl.LazyFrame:
        result = df.unique(subset=subset, keep=keep, maintain_order=stable)  # pyrefly: ignore[bad-argument-type]
        return result if zlice is None else result.slice(*zlice)

    return apply


@_ir_to_cpu_polars.register
def _(node: ir.Slice) -> Callable[..., pl.LazyFrame]:
    offset, length = node.offset, node.length
    return lambda df: df.slice(offset, length)


@_ir_to_cpu_polars.register
def _(node: ir.HConcat) -> Callable[..., pl.LazyFrame]:
    if node.should_broadcast:
        raise NotImplementedError("HConcat with broadcasting")
    # A non-strict concatenation extends shorter frames with nulls.
    how: Literal["horizontal", "horizontal_extend"] = (
        "horizontal" if node.strict else "horizontal_extend"
    )

    def apply(*dfs: pl.LazyFrame) -> pl.LazyFrame:
        return pl.concat(dfs, how=how)

    return apply


def _convert_colrefs_to_column_exprs(
    node: expr.Expr,
    names: dict[plc.expressions.TableReference, dict[str, str]],
    casts: dict[plc.expressions.TableReference, dict[str, DataType]],
) -> expr.Expr:
    """
    Convert the column references of a join predicate to column expressions.

    The predicate of a ``ConditionalJoin`` refers to columns of the left and
    right inputs with ``ColRef``, which have no Polars conversion. This
    replaces each ``ColRef`` by a ``Col`` named as the column is named in the
    result of the Polars cross join, so the predicate converts to a regular
    Polars predicate that can filter that result.

    Parameters
    ----------
    node
        The predicate, or a subexpression of it.
    names
        For each table, a map from a column name to its name in the joined
        frame. Columns not in the map keep their name.
    casts
        For each table, a map from a column name to the type that
        ``do_evaluate`` casts it to before evaluating the predicate.

    Returns
    -------
    The predicate with each column reference replaced by a column of the
    joined frame, cast if the column is in ``casts``.
    """
    if isinstance(node, expr.ColRef):
        (col,) = node.children
        assert isinstance(col, expr.Col)
        result: expr.Expr = expr.Col(
            col.dtype, names[node.table_ref].get(col.name, col.name)
        )
        target = casts[node.table_ref].get(col.name)
        if target is not None:
            result = expr.Cast(target, True, result)  # noqa: FBT003
        return result
    if not node.children:
        return node
    return node.reconstruct(
        [
            _convert_colrefs_to_column_exprs(child, names, casts)
            for child in node.children
        ]
    )


def _polars_join(
    node: ir.Join | ir.ConditionalJoin,
    how: JoinStrategy,
    left_on: list[pl.Expr],
    right_on: list[pl.Expr],
    mask: pl.Expr | None,
) -> Callable[[pl.LazyFrame, pl.LazyFrame], pl.LazyFrame]:
    """
    Return a function that evaluates a join with Polars.

    Parameters
    ----------
    node
        The join node. Its options give the null equality, slice, suffix,
        coalescing and row order of the join.
    how
        The Polars join type.
    left_on
        The keys of the left input. Empty for a cross join.
    right_on
        The keys of the right input. Empty for a cross join.
    mask
        A condition over the output columns of the join, or None to keep all
        joined rows.

    Returns
    -------
    A function from the left and right lazy frames to the result of the join.
    """
    _, nulls_equal, zlice, suffix, coalesce, maintain_order = node.options

    def apply(left: pl.LazyFrame, right: pl.LazyFrame) -> pl.LazyFrame:
        if how == "cross":
            joined = left.join(
                right, how="cross", suffix=suffix, maintain_order=maintain_order
            )
        else:
            joined = left.join(
                right,
                how=how,
                left_on=left_on,
                right_on=right_on,
                suffix=suffix,
                coalesce=coalesce,
                nulls_equal=nulls_equal,
                maintain_order=maintain_order,
            )
        if mask is not None:
            joined = joined.filter(mask)
        return joined if zlice is None else joined.slice(*zlice)

    return apply


def _join_keys(
    keys: Sequence[expr.NamedExpr], *, coalesce: bool
) -> tuple[list[pl.Expr], list[pl.Expr]]:
    """
    Convert the keys of one input of a join.

    Polars coalesces only keys that are columns. When ``coalesce`` is set, a
    key that is a cast of a column replaces that column, and the join is on
    the column.

    Parameters
    ----------
    keys
        The keys of the input.
    coalesce
        Whether the join coalesces its keys.

    Returns
    -------
    The columns to add to the input before the join, and the keys to join on.

    Raises
    ------
    NotImplementedError
        If ``coalesce`` is set and a key is neither a column nor a cast of a
        column with the same name.
    """
    if not coalesce:
        return [], [expr_to_polars(ne.value) for ne in keys]
    columns: list[pl.Expr] = []
    for ne in keys:
        if isinstance(ne.value, expr.Col):
            continue
        # Polars turns off coalescing for other expression keys, so a
        # coalescing join only has the casts Polars adds to give the keys of
        # the two inputs a common type.
        (child,) = ne.value.children if isinstance(ne.value, expr.Cast) else (None,)
        if not (
            isinstance(child, expr.Col) and child.name == ne.name
        ):  # pragma: no cover; polars disables coalescing for expression keys
            raise NotImplementedError("Coalescing join on an expression key")
        columns.append(expr_to_polars(ne.value).alias(ne.name))
    return columns, [_col(ne.name) for ne in keys]


@_ir_to_cpu_polars.register
def _(node: ir.Join) -> Callable[..., pl.LazyFrame]:
    coalesce = node.options[4]
    left_columns, left_on = _join_keys(node.left_on, coalesce=coalesce)
    right_columns, right_on = _join_keys(node.right_on, coalesce=coalesce)
    join = _polars_join(
        node,
        cast("JoinStrategy", node.options[0].lower()),
        left_on,
        right_on,
        None if node.predicate is None else expr_to_polars(node.predicate.mask),
    )
    return lambda left, right: join(
        left.with_columns(left_columns), right.with_columns(right_columns)
    )


@_ir_to_cpu_polars.register
def _(node: ir.ConditionalJoin) -> Callable[..., pl.LazyFrame]:
    # A cross join followed by a filter, which Polars turns into a nonequi
    # join. The right columns that clash with left ones get the suffix.
    suffix = node.options[3]
    left_names = set(node.children[0].schema)
    left_casts, right_casts = ir._collect_decimal_binop_casts(node.predicate)
    mask = _convert_colrefs_to_column_exprs(
        node.predicate,
        {
            plc.expressions.TableReference.LEFT: {},
            plc.expressions.TableReference.RIGHT: {
                name: f"{name}{suffix}"
                for name in node.children[1].schema
                if name in left_names
            },
        },
        {
            plc.expressions.TableReference.LEFT: left_casts,
            plc.expressions.TableReference.RIGHT: right_casts,
        },
    )
    return _polars_join(node, "cross", [], [], expr_to_polars(mask))


def _ir_to_cpu_polars_or_none(node: IR) -> Callable[..., pl.LazyFrame] | None:
    """
    Convert ``node`` with :func:`_ir_to_cpu_polars`, or return None if it cannot be converted.

    The function is not cached, since a cache keyed on the node would keep the
    node and its children, including their data, alive after the query.
    """
    # Exact type match, streaming specific subclasses are not supported.
    if type(node) not in _ir_to_cpu_polars.registry:
        return None
    if any(isinstance(dtype.polars_type, pl.Time) for dtype in node.schema.values()):
        # DataFrame.from_polars does not import Time columns.
        return None
    try:
        return _ir_to_cpu_polars(node)
    except NotImplementedError:
        return None


def is_cpu_capable(node: IR) -> bool:
    """
    Whether ``node`` can be evaluated on the CPU with Polars.

    Parameters
    ----------
    node
        The IR node.

    Returns
    -------
    True if :func:`cpu_evaluate` supports ``node`` and all its expressions.
    """
    return _ir_to_cpu_polars_or_none(node) is not None


def cpu_evaluate(node: IR, *dfs: DataFrame, context: IRExecutionContext) -> DataFrame:
    """
    Evaluate an IR node on the CPU with Polars.

    The inputs are copied to host memory, evaluated with the Polars CPU
    engine, and the result is copied back to the device.

    Parameters
    ----------
    node
        The IR node, which must satisfy :func:`is_cpu_capable`.
    dfs
        The evaluated children of ``node``, in order.
    context
        The execution context.

    Returns
    -------
    The result, on a stream from ``context``.
    """
    apply = _ir_to_cpu_polars_or_none(node)
    if apply is None:
        raise ValueError(f"{type(node).__name__} is not CPU capable")
    inputs = [df.to_polars().lazy() for df in dfs]
    result = _conform(apply(*inputs), node.schema).collect(engine="in-memory")
    return DataFrame.from_polars(result, stream=context.get_cuda_stream())


def evaluate_ir(node: IR, *dfs: DataFrame, context: IRExecutionContext) -> DataFrame:
    """
    Evaluate an IR node given its evaluated children.

    Depending on ``context.rank_local_cpu_compute``:

    - ``"never"``: calls ``node.do_evaluate``.
    - ``"always"``: calls :func:`cpu_evaluate` if ``node`` is CPU capable,
      otherwise ``node.do_evaluate``.
    - ``"on_oom"``: calls ``node.do_evaluate``, and :func:`cpu_evaluate` if that
      raises ``MemoryError`` and ``node`` is CPU capable.

    A node is not CPU capable when it, or one of its expressions, has no
    Polars conversion. The fallback still applies to the other nodes.

    Each evaluation on the CPU adds to two statistics of ``context.statistics``:

    - ``rank-local-cpu-compute-time``: the seconds spent in :func:`cpu_evaluate`.
    - ``rank-local-cpu-compute-bytes``: the bytes copied between device and host,
      that is, the size of the inputs and the result.

    The count of either statistic is the number of evaluations on the CPU.

    Parameters
    ----------
    node
        The IR node.
    dfs
        The evaluated children of ``node``, in order.
    context
        The execution context.

    Returns
    -------
    The result of evaluating ``node``.
    """
    mode = context.rank_local_cpu_compute
    # is_cpu_capable and cpu_evaluate each convert the node to Polars. That
    # is cheap compared to copying the data to the host and back.
    gpu_error: str | None = None
    if mode == RankLocalCPUComputeMode.ON_OOM:
        try:
            return node.do_evaluate(*node._non_child_args, *dfs, context=context)
        except MemoryError as e:
            if not is_cpu_capable(node):
                raise
            # Keep only the message, so the frames of the GPU attempt are released.
            gpu_error = str(e)
    elif mode == RankLocalCPUComputeMode.NEVER or not is_cpu_capable(node):
        return node.do_evaluate(*node._non_child_args, *dfs, context=context)

    # At this point, the GPU ran out of memory or the mode is "always".
    start = time.perf_counter()
    try:
        ret = cpu_evaluate(node, *dfs, context=context)
    except Exception as e:
        if gpu_error is not None:
            e.add_note(
                f"Raised while evaluating {type(node).__name__} on the CPU after "
                f"the GPU ran out of memory: {gpu_error}"
            )
        raise
    stats = context.statistics
    if stats is not None and stats.enabled:
        stats.add_report_entry(
            "rank-local-cpu-compute-time",
            ["rank-local-cpu-compute-time"],
            Formatter.Duration,
        )
        stats.add_report_entry(
            "rank-local-cpu-compute-bytes",
            ["rank-local-cpu-compute-bytes"],
            Formatter.Bytes,
        )
        stats.add_stat("rank-local-cpu-compute-time", time.perf_counter() - start)
        stats.add_stat(
            "rank-local-cpu-compute-bytes",
            sum(df._size_bytes for df in dfs) + ret._size_bytes,
        )
    return ret
