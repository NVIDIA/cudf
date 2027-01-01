# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate polars IR representation to ours."""

from __future__ import annotations

import dataclasses
import functools
import json
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import singledispatch
from pathlib import Path
from typing import TYPE_CHECKING, Any, assert_never, cast

import polars as pl

# polars._plr is not a part of the public API,
# so we cannot rely on importing it directly
# See https://github.com/pola-rs/polars/issues/24826
from polars import _plr as plrs

import pylibcudf as plc

from cudf_polars.containers import DataType
from cudf_polars.containers.datatype import _contains_dtype
from cudf_polars.dsl import expr, ir
from cudf_polars.dsl.expressions.base import ExecutionContext
from cudf_polars.dsl.expressions.rolling import grouped_cumulative_expr
from cudf_polars.dsl.to_ast import insert_colrefs, split_join_predicate
from cudf_polars.dsl.traversal import CachingVisitor, traversal
from cudf_polars.dsl.utils.aggregations import decompose_single_agg
from cudf_polars.dsl.utils.groupby import rewrite_groupby
from cudf_polars.dsl.utils.groupby_dynamic import rewrite_groupby_dynamic
from cudf_polars.dsl.utils.lake import LakehouseScanOptions
from cudf_polars.dsl.utils.naming import unique_names
from cudf_polars.dsl.utils.per_path import PerPathValues
from cudf_polars.dsl.utils.replace import replace
from cudf_polars.dsl.utils.rolling import rewrite_rolling
from cudf_polars.typing import Schema
from cudf_polars.utils import config, sorting
from cudf_polars.utils.uri import strip_file_uri
from cudf_polars.utils.versions import POLARS_VERSION_LT_22

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from polars import GPUEngine

    from cudf_polars.typing import GenericTransformer, NodeTraverser, Slice as Zlice

_ARRAY_PASSTHROUGH_ERROR = "Only pass-through of Array columns is supported"
_NULL_PASSTHROUGH_ERROR = "Only pass-through of Null columns is supported"
# IR nodes that may carry a Time or Null column without computing on it.
_PASSTHROUGH_NODES = (
    plrs._ir_nodes.Select,
    plrs._ir_nodes.HStack,
    plrs._ir_nodes.Filter,
    plrs._ir_nodes.Slice,
    plrs._ir_nodes.Sort,
    plrs._ir_nodes.Cache,
    plrs._ir_nodes.SimpleProjection,
    plrs._ir_nodes.Union,
    plrs._ir_nodes.HConcat,
    plrs._ir_nodes.Join,
    plrs._ir_nodes.GroupBy,
)
_NULL_PASSTHROUGH_NODES = (
    *_PASSTHROUGH_NODES,
    plrs._ir_nodes.DataFrameScan,
    plrs._ir_nodes.Distinct,
)

__all__ = ["Translator", "translate_named_expr"]


def _align_decimal_float_for_comparison(
    *operands: expr.Expr,
) -> tuple[expr.Expr, ...]:
    """
    Cast Decimal operands to Float64 when mixed with Float operands.

    libcudf does not produce correct results for Decimal vs Float
    comparisons. This matches Polars' supertype resolution where
    Decimal + Float yields Float64.
    """
    has_decimal = any(plc.traits.is_fixed_point(op.dtype.plc_type) for op in operands)
    has_float = any(plc.traits.is_floating_point(op.dtype.plc_type) for op in operands)
    if has_decimal and has_float:  # pragma: no cover
        # Polars now inserts this cast itself under the latest supported
        # version (coverage only runs against latest), but older supported
        # versions still need this workaround.
        f64 = DataType(pl.Float64())
        return tuple(
            expr.Cast(f64, False, op)  # noqa: FBT003
            if plc.traits.is_fixed_point(op.dtype.plc_type)
            else op
            for op in operands
        )
    return operands


def _has_array_input(
    node: expr.Expr, rec: GenericTransformer[expr.Expr, bool, None]
) -> bool:
    """Return whether a descendant of ``node`` is an Array-typed input."""
    # Array columns that are direct inputs of an ArrayFunction are consumed by it.
    is_array_function = isinstance(node, expr.ArrayFunction)
    return any(
        (
            _contains_dtype(child.dtype.polars_type, (pl.Array,))
            and not (is_array_function and isinstance(child, expr.Col))
        )
        or rec(child)
        for child in node.children
    )


def _has_null_column_input(
    node: expr.Expr, rec: GenericTransformer[expr.Expr, bool, None]
) -> bool:
    """Return whether an expression reads a column of the Null dtype."""
    return (
        isinstance(node, expr.Col) and isinstance(node.dtype.polars_type, pl.Null)
    ) or any(rec(child) for child in node.children)


def _has_categorical_input(
    node: expr.Expr, rec: GenericTransformer[expr.Expr, bool, None]
) -> bool:
    """Return whether an expression consumes a Categorical or Enum input."""
    return _contains_dtype(node.dtype.polars_type, (pl.Categorical, pl.Enum)) or any(
        rec(child) for child in node.children
    )


def _has_time_input(
    node: expr.Expr, rec: GenericTransformer[expr.Expr, bool, None]
) -> bool:
    """
    Whether a descendant of ``node`` is a Time expression used as an input.

    Inputs of ``dt.time()`` and ``dt.combine()`` are not checked, since
    they were validated when those expressions were translated.
    """
    is_time_consumer = isinstance(node, expr.TemporalFunction) and node.name in {
        expr.TemporalFunction.Name.Time,
        expr.TemporalFunction.Name.Combine,
    }
    return any(
        (not is_time_consumer and _contains_dtype(child.dtype.polars_type, (pl.Time,)))
        or rec(child)
        for child in node.children
    )


def _contains_categorical_key(keys: Sequence[expr.NamedExpr]) -> bool:
    return any(
        _contains_dtype(k.value.dtype.polars_type, (pl.Categorical, pl.Enum))
        for k in keys
    )


def _check_compression(data: bytes) -> str | None:
    # Vendored from Polars' SupportedCompression::check in
    # polars-io/src/utils/compression.rs

    # TODO: Make polars hand us the compression info in the plan
    if len(data) < 4:
        return None

    # See https://en.wikipedia.org/wiki/List_of_file_signatures
    # for the specific hex signatures.
    if data[:2] == b"\x1f\x8b":
        return "gzip"

    if data[0] == 0x78 and data[1] in (0x01, 0x5E, 0x9C, 0xDA):
        return "zlib"

    if data[:4] == b"\x28\xb5\x2f\xfd":
        return "zstd"

    return None


def _read_file_bytes(path: Path, num_bytes: int = 4) -> bytes:
    with path.open("rb") as f:
        return f.read(num_bytes)


def _unsupported_fill_over_window(value: expr.Expr) -> bool:
    """Check if a fill_null_with_strategy over a window function is unsupported."""
    if not (
        isinstance(value, expr.UnaryFunction)
        and value.name == "fill_null_with_strategy"
    ):
        return False
    windowed = [
        node
        for node in traversal([value])
        if isinstance(node, expr.UnaryFunction)
        and node.name in {"rank", "cum_sum", "cum_max", "shift", "shift_and_fill"}
    ]
    if not windowed:
        return False
    cumulative = grouped_cumulative_expr(value)
    if len(windowed) != 1 or windowed[0] is not cumulative:
        return True
    assert cumulative is not None
    return cumulative.name == "cum_max" and (
        # A series literal can carry values sized for an individual group.
        any(
            not node.is_pointwise
            or isinstance(node, expr.LiteralColumn)
            # A fill reads other rows, so it cannot run on each group's rows.
            or (
                isinstance(node, expr.UnaryFunction)
                and node.name == "fill_null_with_strategy"
            )
            for node in traversal(cumulative.children)
        )
        or not (
            plc.traits.is_fixed_width(cumulative.dtype.plc_type)
            or cumulative.dtype.id() == plc.TypeId.STRING
        )
    )


def _is_len_sum_uint128_node(visitor: NodeTraverser, node: Any) -> bool:
    """
    Whether ``node`` is part of polars' ``col("len").cast(UInt128).sum()``.

    polars rewrites ``concat(...).select(len())`` into
    ``col("len").cast(UInt128).sum().cast(IDX_DTYPE)``. Both the ``sum`` and
    its ``"len"`` cast independently report a ``UInt128`` dtype during
    translation, so both must be recognized here.
    """
    # TODO: this matches the exact shape of that one rewrite, not UInt128 in
    # general; if polars changes it, or introduces UInt128 elsewhere, this
    # will stop matching (and fall back to CPU / raise cleanly, not silently
    # misbehave, since general UInt128 use is still unconditionally rejected
    # elsewhere). See https://github.com/NVIDIA/cudf/issues/24108.
    if isinstance(node, plrs._expr_nodes.Agg):
        return node.name == "sum"
    if isinstance(node, plrs._expr_nodes.Cast):
        child = visitor.view_expression(node.expr)
        return isinstance(child, plrs._expr_nodes.Column) and child.name == "len"
    return False  # pragma: no cover


@dataclasses.dataclass(frozen=True)
class ExprScope:
    """
    Settings that a parent passes down to the expressions it translates.

    Parameters
    ----------
    context
        Execution context of the expressions.
    list_literals_as_elements
        Whether list literals are translated to a column of their elements.
    implode_unwrap_error
        If not ``None``, the message of the error to raise instead of
        unwrapping an ``implode`` in group_by or rolling.
    internal_name_gen
        Generator of internal names shared by sibling expressions.
    """

    context: ExecutionContext = ExecutionContext.FRAME
    list_literals_as_elements: bool = False
    implode_unwrap_error: str | None = None
    internal_name_gen: Generator[str, None, None] | None = None


class Translator:
    """
    Translates polars-internal IR nodes and expressions to our representation.

    Parameters
    ----------
    visitor
        Polars NodeTraverser object
    engine
        GPU engine configuration.
    """

    def __init__(self, visitor: NodeTraverser, engine: GPUEngine):
        self.visitor = visitor
        self._root_node = visitor.get_node()
        self.config_options = config.ConfigOptions.from_polars_engine(engine)
        self.errors: list[Exception] = []
        self._cache_nodes: dict[int, ir.Cache] = {}
        self.scope = ExprScope()
        self._has_array_input: GenericTransformer[expr.Expr, bool, None] = (
            CachingVisitor(_has_array_input, state=None)
        )
        self._has_categorical_input: GenericTransformer[expr.Expr, bool, None] = (
            CachingVisitor(_has_categorical_input, state=None)
        )
        self._has_time_input: GenericTransformer[expr.Expr, bool, None] = (
            CachingVisitor(_has_time_input, state=None)
        )
        self._has_null_column_input: GenericTransformer[expr.Expr, bool, None] = (
            CachingVisitor(_has_null_column_input, state=None)
        )

    @contextmanager
    def scoped(self, **changes: Any) -> Generator[None, None, None]:
        """
        Run a block with fields of the current scope replaced.

        Parameters
        ----------
        changes
            Fields of :class:`ExprScope` to replace.

        Notes
        -----
        The previous scope is restored when the block exits, even if it raises.
        """
        previous = self.scope
        self.scope = dataclasses.replace(previous, **changes)
        try:
            yield
        finally:
            self.scope = previous

    def translate_ir(self, *, n: int | None = None) -> ir.IR:
        """
        Translate a polars-internal IR node to our representation.

        Parameters
        ----------
        visitor
            Polars NodeTraverser object
        n
            Optional node to start traversing from, if not provided uses
            current polars-internal node.

        Returns
        -------
        Translated IR object

        Raises
        ------
        NotImplementedError
            If the version of Polars IR is unsupported.

        Notes
        -----
        Any expression nodes that cannot be translated are replaced by
        :class:`expr.ErrorNode` nodes and collected in the the `errors` attribute.
        After translation is complete, this list of errors should be inspected
        to determine if the query is supported.
        """
        ctx: AbstractContextManager[None] = (
            set_node(self.visitor, n) if n is not None else noop_context
        )
        # IR is versioned with major.minor, minor is bumped for backwards
        # compatible changes (e.g. adding new nodes), major is bumped for
        # incompatible changes (e.g. renaming nodes).
        if (version := self.visitor.version()) >= (16, 3):
            e = NotImplementedError(
                f"No support for polars IR {version=}"
            )  # pragma: no cover; no such version for now.
            self.errors.append(e)  # pragma: no cover
            raise e  # pragma: no cover

        with ctx:
            polars_schema = self.visitor.get_schema()
            try:
                schema = {k: DataType(v) for k, v in polars_schema.items()}
            except Exception as e:
                self.errors.append(NotImplementedError(str(e)))
                return ir.ErrorNode({}, str(e))
            try:
                node = self.visitor.view_current_node()
            except Exception as e:
                self.errors.append(e)
                return ir.ErrorNode(schema, str(e))
            try:
                result = _translate_ir(node, self, schema)
            except Exception as e:
                self.errors.append(e)
                return ir.ErrorNode(schema, str(e))
            if not isinstance(node, _PASSTHROUGH_NODES) and any(
                _contains_dtype(dtype.polars_type, (pl.Time,))
                for ir_node in (result, *result.children)
                for dtype in ir_node.schema.values()
            ):
                error = NotImplementedError(
                    "Only dt.time() and pass-through of Time columns are supported; "
                    f"unsupported node {type(node).__name__}"
                )
                self.errors.append(error)
                return ir.ErrorNode(schema, str(error))
            # A Null column may pass through, but not be nested in another dtype.
            null_dtypes = [
                dtype.polars_type
                for ir_node in (result, *result.children)
                for dtype in ir_node.schema.values()
                if _contains_dtype(dtype.polars_type, (pl.Null,))
            ]
            if null_dtypes and not (
                isinstance(node, _NULL_PASSTHROUGH_NODES)
                and all(isinstance(dtype, pl.Null) for dtype in null_dtypes)
            ):
                error = NotImplementedError(
                    f"{_NULL_PASSTHROUGH_ERROR}; unsupported node {type(node).__name__}"
                )
                self.errors.append(error)
                return ir.ErrorNode(schema, str(error))

            return result

    def unsupported_operations_error(self) -> NotImplementedError | None:
        """
        Build an error describing unsupported operations during translation.

        Returns
        -------
        A `NotImplementedError` whose message (``args[0]``) is safe to surface
        to users and whose second argument contains the deduplicated underlying
        errors, or ``None`` if no translation errors were recorded.
        """
        if not self.errors:
            return None
        unique_errors = sorted({str(e): e for e in self.errors}.values(), key=str)
        # TODO: Display these errors in user-friendly way, tracked in
        # https://github.com/NVIDIA/cudf/issues/17051
        formatted_errors = "\n".join(
            f"- {e.__class__.__name__}: {e}" for e in unique_errors
        )
        message = (
            "Query execution with GPU not possible: unsupported operations."
            f"\nThe errors were:\n{formatted_errors}"
        )
        return NotImplementedError(message, unique_errors)

    def translate_expr(
        self, *, n: int, schema: Schema, allow_passthrough: bool = False
    ) -> expr.Expr:
        """
        Translate a polars-internal expression IR into our representation.

        Parameters
        ----------
        n
            Node to translate, an integer referencing a polars internal node.
        schema
            Schema of the IR node this expression uses as evaluation context.
        allow_passthrough
            Whether a direct Array, Null or Time column, or a ``dt.time()`` result, may be
            returned. Also allows a direct cast of a Null column to String.

        Returns
        -------
        Translated IR object.

        Notes
        -----
        Any expression nodes that cannot be translated are replaced by
        :class:`expr.ErrorExpr` nodes and collected in the the `errors` attribute.
        After translation is complete, this list of errors should be inspected
        to determine if the query is supported.
        """
        node = self.visitor.view_expression(n)
        if (
            not POLARS_VERSION_LT_22
            and isinstance(node, plrs._expr_nodes.Function)
            and node.function_data[0] in ("row_encode_ordered", "row_encode_unordered")
        ):
            # The Polars 2.2 visitor panics converting the BinaryOffset dtype to
            # Python. Polars 2.1 already raises NotImplementedError("row_encode").
            raise NotImplementedError("row_encode")
        polars_dtype = self.visitor.get_dtype(n)
        if isinstance(polars_dtype, pl.UInt128) and _is_len_sum_uint128_node(
            self.visitor, node
        ):
            # libcudf has no 128-bit integer type (size_type is 32-bit today;
            # see https://github.com/NVIDIA/cudf/issues/13159). polars
            # rewrites concat(...).select(len()) into
            # col("len").cast(UInt128).sum().cast(IDX_DTYPE), widening before
            # the sum so it can't overflow, then narrowing back down. This
            # value is never materialized as real UInt128 data, so represent
            # it as UInt64 instead: no libcudf table can hold anywhere near
            # 2**64 rows, so the sum can't overflow it either.
            polars_dtype = pl.UInt64()
        dtype = DataType(polars_dtype)
        is_array_passthrough = (
            allow_passthrough
            and isinstance(dtype.polars_type, pl.Array)
            and isinstance(node, plrs._expr_nodes.Column)
        )
        if isinstance(dtype.polars_type, pl.Array) and not is_array_passthrough:
            error = NotImplementedError(_ARRAY_PASSTHROUGH_ERROR)
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        is_column = isinstance(node, plrs._expr_nodes.Column)
        if not is_column and _contains_dtype(
            dtype.polars_type, (pl.Categorical, pl.Enum)
        ):
            error = NotImplementedError(
                "Only pass-through of Categorical/Enum columns is supported"
            )
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        try:
            translated = _translate_expr(node, self, dtype, schema)
        except Exception as e:
            self.errors.append(e)
            return expr.ErrorExpr(dtype, str(e))
        if not is_array_passthrough and (
            _contains_dtype(translated.dtype.polars_type, (pl.Array,))
            or self._has_array_input(translated)
        ):
            error = NotImplementedError(_ARRAY_PASSTHROUGH_ERROR)
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        if not is_column and self._has_categorical_input(translated):
            error = NotImplementedError(
                "Only pass-through of Categorical/Enum columns is supported"
            )
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        is_time_function = (
            isinstance(translated, expr.TemporalFunction)
            and translated.name is expr.TemporalFunction.Name.Time
        )
        is_time_passthrough = (
            allow_passthrough
            and isinstance(dtype.polars_type, pl.Time)
            and (isinstance(translated, expr.Col) or is_time_function)
        )
        if (
            _contains_dtype(dtype.polars_type, (pl.Time,)) and not is_time_passthrough
        ) or self._has_time_input(translated):
            error = NotImplementedError(
                "Only dt.time(), dt.combine() and pass-through of Time columns "
                "are supported"
            )
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        is_null_passthrough = allow_passthrough and (
            isinstance(translated, expr.Col)
            or (
                isinstance(translated, expr.Cast)
                and isinstance(dtype.polars_type, pl.String)
                and isinstance(translated.children[0], expr.Col)
            )
        )
        if not is_null_passthrough and self._has_null_column_input(translated):
            error = NotImplementedError(_NULL_PASSTHROUGH_ERROR)
            self.errors.append(error)
            return expr.ErrorExpr(dtype, str(error))
        return translated


class set_node(AbstractContextManager[None]):
    """
    Run a block with current node set in the visitor.

    Parameters
    ----------
    visitor
        The internal Rust visitor object
    n
        The node to set as the current root.

    Notes
    -----
    This is useful for translating expressions with a given node
    active, restoring the node when the block exits.
    """

    __slots__ = ("n", "visitor")
    visitor: NodeTraverser

    n: int

    def __init__(self, visitor: NodeTraverser, n: int) -> None:
        self.visitor = visitor
        self.n = n

    def __enter__(self) -> None:
        n = self.visitor.get_node()
        self.visitor.set_node(self.n)
        self.n = n

    def __exit__(self, *args: Any) -> None:
        self.visitor.set_node(self.n)


noop_context: nullcontext[None] = nullcontext()


def _drop_dyn_pred_hints(
    translator: Translator, n: int, schema: Schema
) -> expr.Expr | None:
    try:
        node = translator.visitor.view_expression(n)
    except Exception as e:  # pragma: no cover
        if str(e) == "dynamic_pred":
            return None
        raise
    if (
        isinstance(node, plrs._expr_nodes.Function)
        and node.function_data[0] == "dynamic_pred"
    ):
        return None
    if isinstance(node, plrs._expr_nodes.BinaryExpr) and node.op in (
        plrs._expr_nodes.Operator.And,
        plrs._expr_nodes.Operator.LogicalAnd,
    ):
        left = _drop_dyn_pred_hints(translator, node.left, schema)
        right = _drop_dyn_pred_hints(translator, node.right, schema)
        # Which branch is taken depends on where the dynamic predicate lands in
        # the AND tree, which is nondeterministic.
        if left is None:  # pragma: no cover
            return right
        if right is None:  # pragma: no cover
            return left
        return expr.BinOp(
            DataType(translator.visitor.get_dtype(n)),
            expr.BinOp._MAPPING[node.op],
            left,
            right,
        )
    return translator.translate_expr(n=n, schema=schema)


def translate_predicate(
    translator: Translator, *, n: int, output_name: str, schema: Schema
) -> expr.NamedExpr | None:
    """Translate predicate, dropping Polars' dynamic predicate hints."""
    mask = _drop_dyn_pred_hints(translator, n, schema)
    if mask is None:
        return None
    return expr.NamedExpr(output_name, mask)


@singledispatch
def _translate_ir(node: Any, translator: Translator, schema: Schema) -> ir.IR:
    raise NotImplementedError(
        f"Translation for {type(node).__name__}"
    )  # pragma: no cover


@_translate_ir.register
def _(node: plrs._ir_nodes.PythonScan, translator: Translator, schema: Schema) -> ir.IR:
    scan_fn, with_columns, source_type, raw_predicate, nrows = node.options
    if source_type != "io_plugin":
        # cudf-polars supports register_io_source plugins (and pl.defer), which
        # report source_type "io_plugin". Other sources, notably pyarrow-dataset
        # scans ("pyarrow"), are not supported and fall back to the CPU engine.
        raise NotImplementedError(
            f"Unsupported PythonScan source type: {source_type!r}"
        )
    if nrows is not None:
        # A global row limit cannot be enforced independently per rank; tracked
        # in https://github.com/NVIDIA/cudf/issues/22918.
        raise NotImplementedError(
            "A row limit (head/limit) on a PythonScan source is not supported."
        )
    # Reused sources share the same ``scan_fn`` object, so capture the Polars
    # node index to keep occurrences distinct in our IR identity (hash/eq).
    # The index is deterministic across ranks.
    ir_node_index = translator.visitor.get_node()
    options = (scan_fn, with_columns, source_type, ir_node_index)
    if raw_predicate is None:
        predicate = None
    elif isinstance(raw_predicate, tuple) and raw_predicate[0] == "polars":
        predicate = translate_predicate(
            translator, n=raw_predicate[1], output_name="_predicate", schema=schema
        )
    else:  # pragma: no cover
        # The only other form is a pyarrow predicate, ("pyarrow", ...), which
        # Polars only emits for pyarrow-dataset scans, never for an
        # ``register_io_source`` plugin.
        assert_never(raw_predicate)
    return ir.PythonScan(schema, options, predicate)


def _scan_may_need_struct_field_projection(
    translator: Translator, schema: Schema
) -> bool:
    struct_names = {
        name
        for name, dtype in schema.items()
        if _contains_dtype(dtype.polars_type, (pl.Struct,))
    }
    scan_index = translator.visitor.get_node()
    if not struct_names or scan_index == translator._root_node:
        return False
    with set_node(translator.visitor, translator._root_node):
        root = translator.visitor.view_current_node()
    # A root HStack directly above the scan keeps every struct it does not replace.
    return not (
        isinstance(root, plrs._ir_nodes.HStack)
        and root.input == scan_index
        and struct_names.isdisjoint(e.output_name for e in root.exprs)
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Scan, translator: Translator, schema: Schema) -> ir.IR:
    typ, *options = node.scan_type
    if any(
        _contains_dtype(dtype.polars_type, (pl.Categorical, pl.Enum))
        for dtype in schema.values()
    ):
        raise NotImplementedError("Reading Categorical/Enum columns is not supported")
    paths = [strip_file_uri(p) for p in node.paths]
    # Polars can produce a Scan with an empty ``node.paths`` (eg. the native
    # Iceberg reader on a table with no data files yet). In this case, polars returns an
    # empty DataFrame with the declared schema. Mirror that here by
    # replacing the Scan with an Empty IR node.
    if not paths:  # pragma: no cover
        return ir.Empty(schema)
    if (
        not POLARS_VERSION_LT_22
        and typ in ("parquet", "ndjson")
        and _scan_may_need_struct_field_projection(translator, schema)
    ):
        # The visitor exposes only top-level columns.
        # https://github.com/pola-rs/polars/pull/30598
        raise NotImplementedError(
            f"{typ.upper()} scan of struct columns below a projection or other plan node"
        )
    if typ == "ndjson":
        (reader_options,) = map(json.loads, options)
        cloud_options = None
    else:
        reader_options, cloud_options = map(json.loads, options)
    file_options = node.file_options
    if typ == "csv":
        # Not part of the CSV reader options, but needed to read the files.
        reader_options["extra_columns"] = file_options.extra_columns_policy
    with_columns = file_options.with_columns
    row_index = file_options.row_index
    include_file_paths = file_options.include_file_paths
    hive_parts = (
        None
        if node.hive_parts is None
        else PerPathValues.from_polars(pl.DataFrame._from_pydf(node.hive_parts))
    )
    lake_options = LakehouseScanOptions.from_file_options(file_options, node.paths)
    if lake_options is not None:
        lake_options.check_field_ids(paths)
    config_options = translator.config_options
    parquet_options = config_options.parquet_options

    pre_slice = file_options.n_rows
    if pre_slice is None:
        n_rows = -1
        skip_rows = 0
    else:
        skip_rows, n_rows = pre_slice
        if (n_rows == 2**32 - 1) or (n_rows == 2**64 - 1):
            # Polars translates slice(10, None) -> (10, u32/64max)
            n_rows = -1
        if lake_options is not None and lake_options.partition_errors:
            raise NotImplementedError(
                "Sliced Iceberg scan with partition values polars cannot supply"
            )

    # TODO: Get compression info from Polars plan
    if typ in ("csv", "ndjson"):
        for p in paths:
            if plc.io.SourceInfo._is_remote_uri(p):
                continue  # pragma: no cover
            data = _read_file_bytes(Path(p))
            compression = _check_compression(data)
            if compression is not None:
                raise NotImplementedError(
                    f"Reading compressed {typ.upper()} files is not supported."
                )

    return ir.Scan(
        schema,
        typ,
        reader_options,
        cloud_options,
        paths,
        with_columns,
        skip_rows,
        n_rows,
        row_index,
        include_file_paths,
        (
            None
            if node.predicate is None
            else translate_predicate(
                translator,
                n=node.predicate.node,
                output_name=node.predicate.output_name,
                schema=schema,
            )
        ),
        parquet_options,
        hive_parts=hive_parts,
        cached_parquet_info=None,
        lake_options=lake_options,
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Cache, translator: Translator, schema: Schema) -> ir.IR:
    # Make sure Cache nodes with the same id_
    # are actually the same object.
    if node.id_ not in translator._cache_nodes:
        translator._cache_nodes[node.id_] = ir.Cache(
            schema,
            node.id_,
            None,
            translator.translate_ir(n=node.input),
        )
    return translator._cache_nodes[node.id_]


@_translate_ir.register
def _(
    node: plrs._ir_nodes.DataFrameScan, translator: Translator, schema: Schema
) -> ir.IR:
    return ir.DataFrameScan(
        schema,
        node.df,
        node.projection,
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Select, translator: Translator, schema: Schema) -> ir.IR:
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        with translator.scoped(internal_name_gen=unique_names(inp.schema)):
            exprs = [
                translate_named_expr(
                    translator,
                    n=e,
                    schema=inp.schema,
                    allow_passthrough=True,
                )
                for e in node.expr
            ]
    return ir.Select(schema, exprs, node.should_broadcast, inp)


@_translate_ir.register
def _(node: plrs._ir_nodes.GroupBy, translator: Translator, schema: Schema) -> ir.IR:
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        keys = [
            translate_named_expr(translator, n=e, schema=inp.schema) for e in node.keys
        ]
        with translator.scoped(context=ExecutionContext.GROUPBY):
            original_aggs = [
                translate_named_expr(translator, n=e, schema=inp.schema)
                for e in node.aggs
            ]
    if _contains_categorical_key(keys):
        raise NotImplementedError("Grouping by Categorical/Enum keys is not supported")
    is_rolling = node.options.rolling is not None
    is_dynamic = node.options.dynamic is not None
    if is_dynamic:
        return rewrite_groupby_dynamic(schema, keys, original_aggs, inp, node.options)
    elif is_rolling:
        return rewrite_rolling(
            node.options, schema, keys, original_aggs, translator.config_options, inp
        )
    else:
        # TODO: Investigate whether polars can raise ahead of time
        return rewrite_groupby(
            schema,
            keys,
            original_aggs,
            inp,
            maintain_order=node.maintain_order,
            zlice=node.options.slice,
        )


@_translate_ir.register
def _(node: plrs._ir_nodes.Join, translator: Translator, schema: Schema) -> ir.IR:
    # Join key dtypes are dependent on the schema of the left and
    # right inputs, so these must be translated with the relevant
    # input active.
    with set_node(translator.visitor, node.input_left):
        inp_left = translator.translate_ir(n=None)
        left_on = [
            translate_named_expr(translator, n=e, schema=inp_left.schema)
            for e in node.left_on
        ]
    with set_node(translator.visitor, node.input_right):
        inp_right = translator.translate_ir(n=None)
        right_on = [
            translate_named_expr(translator, n=e, schema=inp_right.schema)
            for e in node.right_on
        ]
    if isinstance(how := node.options[0], tuple) and how[0] == "AsOf":
        (
            _,
            strategy,
            tolerance,
            tolerance_str,
            left_by,
            right_by,
            exact_matches,
            check_sortedness,
        ) = how
        if (
            strategy != "backward"
            or tolerance is not None
            or tolerance_str is not None
            or not exact_matches
        ):
            raise NotImplementedError(
                "Only backward as-of joins with exact matches and no tolerance "
                "are supported"
            )
        if len(left_on) != 1 or len(right_on) != 1:  # pragma: no cover
            raise NotImplementedError("As-of joins require one ordered key per side")
        left_by = tuple(left_by or ())
        right_by = tuple(right_by or ())
        if len(left_by) != len(right_by):  # pragma: no cover
            raise NotImplementedError("As-of grouping keys must match on both sides")
        if not all(
            plc.traits.is_integral_not_bool(key.value.dtype.plc_type)
            or plc.traits.is_timestamp(key.value.dtype.plc_type)
            or plc.traits.is_duration(key.value.dtype.plc_type)
            for key in (left_on[0], right_on[0])
        ):
            raise NotImplementedError("Unsupported as-of ordered key dtype")
        if left_on[0].value.dtype != right_on[0].value.dtype:  # pragma: no cover
            raise NotImplementedError("As-of ordered key dtypes must match")
        if any(
            inp_left.schema[left_name] != inp_right.schema[right_name]
            or not (
                plc.traits.is_fixed_width(inp_left.schema[left_name].plc_type)
                or inp_left.schema[left_name].plc_type.id() == plc.types.TypeId.STRING
            )
            for left_name, right_name in zip(left_by, right_by, strict=True)
        ):
            raise NotImplementedError("Unsupported as-of grouping key dtype")
        _, _, zlice, suffix, coalesce, _maintain_order = node.options
        return ir.AsofJoin(
            schema,
            left_on[0],
            right_on[0],
            left_by,
            right_by,
            (zlice, suffix, coalesce, check_sortedness),
            inp_left,
            inp_right,
        )

    if _contains_categorical_key(left_on) or _contains_categorical_key(right_on):
        raise NotImplementedError("Joining on Categorical/Enum keys is not supported")

    if how in {
        "Inner",
        "Left",
        "Right",
        "Full",
        "Cross",
        "Semi",
        "Anti",
    }:
        if how != "Cross" and not left_on:  # pragma: no cover; polars 2.0 only
            raise NotImplementedError(
                "Joins without keys carry a predicate that polars does not expose"
            )
        return ir.Join(
            schema,
            left_on,
            right_on,
            node.options,
            None,
            inp_left,
            inp_right,
        )
    elif len(how) == 2 and how[1] == "cross_and_filter":
        return _translate_cross_and_filter(
            node, translator, schema, inp_left, inp_right, left_on, right_on
        )
    elif len(how) == 2 and how[1] == "fused_predicate":
        return _translate_fused_predicate(
            node, translator, schema, inp_left, inp_right, left_on, right_on
        )
    else:
        if how[0] != "IEJoin":  # pragma: no cover
            raise NotImplementedError(f"Unsupported join type {how}")
        _, op1, op2 = how
        if op2 is None:
            ops = [op1]
        else:
            ops = [op1, op2]

        dtype = DataType(pl.datatypes.Boolean())
        predicate = functools.reduce(
            functools.partial(
                expr.BinOp, dtype, plc.binaryop.BinaryOperator.LOGICAL_AND
            ),
            (
                expr.BinOp(
                    dtype,
                    expr.BinOp._MAPPING[op],
                    insert_colrefs(
                        left_ne.value,
                        table_ref=plc.expressions.TableReference.LEFT,
                        name_to_index={
                            name: i for i, name in enumerate(inp_left.schema)
                        },
                    ),
                    insert_colrefs(
                        right_ne.value,
                        table_ref=plc.expressions.TableReference.RIGHT,
                        name_to_index={
                            name: i for i, name in enumerate(inp_right.schema)
                        },
                    ),
                )
                for op, left_ne, right_ne in zip(ops, left_on, right_on, strict=True)
            ),
        )

        return ir.ConditionalJoin(schema, predicate, node.options, inp_left, inp_right)


def _translate_cross_and_filter(
    node: plrs._ir_nodes.Join,
    translator: Translator,
    schema: Schema,
    inp_left: ir.IR,
    inp_right: ir.IR,
    left_on: list[expr.NamedExpr],
    right_on: list[expr.NamedExpr],
) -> ir.IR:
    """
    Translate a join that Polars plans as a nested loop join.

    The join type is ``(<how>, "cross_and_filter")`` and ``node.predicate`` is the
    condition that is applied to the cross product, for example from
    ``x NOT IN (SELECT ...)`` in SQL. A cross join followed by a filter is supported;
    Left and Right joins need outer join semantics and fall back to the CPU, see
    https://github.com/NVIDIA/cudf/issues/24693.
    """
    how, nulls_equal, zlice, suffix, coalesce, maintain_order = node.options
    if how[0] != "Cross":
        raise NotImplementedError(f"Unsupported join type {how}")
    if zlice is not None:  # pragma: no cover
        # polars does not push a slice into this join
        raise NotImplementedError("Slice in a nested loop join")
    mask = translate_predicate(
        translator,
        n=node.predicate.node,
        output_name=node.predicate.output_name,
        schema=schema,
    )
    if mask is None:  # pragma: no cover
        # polars does not put dynamic predicate hints in a join predicate
        raise NotImplementedError("Dynamic predicate hint in a nested loop join")
    cross = ir.Join(
        schema,
        left_on,
        right_on,
        ("Cross", nulls_equal, None, suffix, coalesce, maintain_order),
        None,
        inp_left,
        inp_right,
    )
    return ir.Filter(schema, mask, cross)


def _translate_fused_predicate(
    node: plrs._ir_nodes.Join,
    translator: Translator,
    schema: Schema,
    inp_left: ir.IR,
    inp_right: ir.IR,
    left_on: list[expr.NamedExpr],
    right_on: list[expr.NamedExpr],
) -> ir.IR:
    """
    Translate an equi join that Polars plans with an extra, fused predicate.

    The join type is ``(<how>, "fused_predicate")``, ``left_on`` and ``right_on`` are
    the equality keys and ``node.predicate`` is the extra condition. For an inner
    join the predicate is evaluated while matching rows, so rows it rejects are
    never materialized.
    """
    how, nulls_equal, zlice, suffix, coalesce, maintain_order = node.options
    if (
        how[0] != "Inner"
    ):  # pragma: no cover; polars only fuses a predicate into an inner join
        raise NotImplementedError(f"Unsupported join type {how}")
    if (
        zlice is not None
    ):  # pragma: no cover; polars does not push a slice into this join
        raise NotImplementedError("Slice in a join with a fused predicate")
    mask = translate_predicate(
        translator,
        n=node.predicate.node,
        output_name=node.predicate.output_name,
        schema=schema,
    )
    # polars does not put dynamic predicate hints in a join predicate
    assert mask is not None
    # The predicate is over the output schema, so find which input each
    # column comes from. A right column that clashes with a left column
    # is suffixed in the output.
    columns: dict[str, tuple[plc.expressions.TableReference, str]] = {
        (f"{name}{suffix}" if name in inp_left.schema else name): (
            plc.expressions.TableReference.RIGHT,
            name,
        )
        for name in inp_right.schema
    }
    columns |= {
        name: (plc.expressions.TableReference.LEFT, name) for name in inp_left.schema
    }
    predicate = split_join_predicate(
        mask.value,
        columns=columns,
        left_names=list(inp_left.schema),
        right_names=list(inp_right.schema),
    )
    return ir.Join(
        schema,
        left_on,
        right_on,
        ("Inner", nulls_equal, None, suffix, coalesce, maintain_order),
        predicate,
        inp_left,
        inp_right,
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.HStack, translator: Translator, schema: Schema) -> ir.IR:
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        with translator.scoped(internal_name_gen=unique_names(inp.schema)):
            exprs = [
                translate_named_expr(
                    translator,
                    n=e,
                    schema=inp.schema,
                    allow_passthrough=True,
                )
                for e in node.exprs
            ]
    return ir.HStack(schema, exprs, node.should_broadcast, inp)


@_translate_ir.register
def _(
    node: plrs._ir_nodes.Reduce, translator: Translator, schema: Schema
) -> ir.IR:  # pragma: no cover; polars doesn't emit this node yet
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        exprs = [
            translate_named_expr(translator, n=e, schema=inp.schema) for e in node.expr
        ]
    return ir.Reduce(schema, exprs, inp)


@_translate_ir.register
def _(node: plrs._ir_nodes.Distinct, translator: Translator, schema: Schema) -> ir.IR:
    (keep, subset, maintain_order, zlice) = node.options
    keep = ir.Distinct._KEEP_MAP[keep]
    subset = frozenset(subset) if subset is not None else None
    inp = translator.translate_ir(n=node.input)
    keys = inp.schema if subset is None else subset
    if any(_contains_dtype(inp.schema[name].polars_type, (pl.Array,)) for name in keys):
        raise NotImplementedError(_ARRAY_PASSTHROUGH_ERROR)
    if any(
        _contains_dtype(inp.schema[name].polars_type, (pl.Categorical, pl.Enum))
        for name in keys
    ):
        raise NotImplementedError(
            "Distinct on Categorical/Enum columns is not supported"
        )
    return ir.Distinct(
        schema,
        keep,
        subset,
        zlice,
        maintain_order,
        inp,
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Sort, translator: Translator, schema: Schema) -> ir.IR:
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        by = [
            translate_named_expr(
                translator,
                n=e,
                schema=inp.schema,
                allow_passthrough=isinstance(
                    translator.visitor.get_dtype(e.node), pl.Time
                ),
            )
            for e in node.by_column
        ]
    if _contains_categorical_key(by):
        raise NotImplementedError("Sorting by Categorical/Enum keys is not supported")
    stable, nulls_last, descending = node.sort_options
    order, null_order = sorting.sort_order(
        descending, nulls_last=nulls_last, num_keys=len(by)
    )
    # CPU Polars allows duplicate keys, but they may break streaming
    # GPU code (see https://github.com/pola-rs/polars/issues/30116).
    # Repeated columns cannot break ties left by their first occurrence.
    # Keep the first occurrence's direction and null placement.
    seen: set[str] = set()
    unique_by = []
    unique_order = []
    unique_null_order = []
    for key, key_order, key_null_order in zip(by, order, null_order, strict=True):
        if isinstance(key.value, expr.Col):
            if key.value.name in seen:  # pragma: no cover; polars 2.0 only
                continue
            seen.add(key.value.name)
        unique_by.append(key)
        unique_order.append(key_order)
        unique_null_order.append(key_null_order)
    by = unique_by
    order = unique_order
    null_order = unique_null_order
    # TODO: use the DynamicPred hint from node.slice (offset, length,
    # dynamic_pred_id). dynamic_pred_id is an int (u128 UUID) matching a
    # DynamicPred Function node in an upstream scan. The sort actor could
    # set a threshold predicate on it (e.g. col < max_seen) to prune rows
    # at the source.
    if node.slice is not None:
        offset, length, *_ = node.slice
        zlice: Zlice | None = (offset, length)
    else:
        zlice = node.slice
    return ir.Sort(schema, by, order, null_order, stable, zlice, inp)


@_translate_ir.register
def _(node: plrs._ir_nodes.Slice, translator: Translator, schema: Schema) -> ir.IR:
    return ir.Slice(
        schema, node.offset, node.len, translator.translate_ir(n=node.input)
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Filter, translator: Translator, schema: Schema) -> ir.IR:
    with set_node(translator.visitor, node.input):
        inp = translator.translate_ir(n=None)
        mask = translate_predicate(
            translator,
            n=node.predicate.node,
            output_name=node.predicate.output_name,
            schema=inp.schema,
        )
        if mask is None:
            return inp
    return ir.Filter(schema, mask, inp)


@_translate_ir.register
def _(
    node: plrs._ir_nodes.SimpleProjection, translator: Translator, schema: Schema
) -> ir.IR:
    return ir.Projection(schema, translator.translate_ir(n=node.input))


@_translate_ir.register
def _(
    node: plrs._ir_nodes.MergeSorted, translator: Translator, schema: Schema
) -> ir.IR:
    key = node.key
    if len(key) != 1:
        raise NotImplementedError("Merging on multiple keys is not supported")
    key = key[0]
    inp_left = translator.translate_ir(n=node.input_left)
    inp_right = translator.translate_ir(n=node.input_right)
    if _contains_dtype(inp_left.schema[key].polars_type, (pl.Categorical, pl.Enum)):
        raise NotImplementedError("Merging on Categorical/Enum keys is not supported")
    return ir.MergeSorted(
        schema,
        key,
        inp_left,
        inp_right,
    )


@_translate_ir.register
def _(
    node: plrs._ir_nodes.MapFunction, translator: Translator, schema: Schema
) -> ir.IR:
    name, *options = node.function
    return ir.MapFunction(
        schema,
        name,
        options,
        translator.translate_ir(n=node.input),
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Union, translator: Translator, schema: Schema) -> ir.IR:
    children = tuple(translator.translate_ir(n=n) for n in node.inputs)
    # polars supports pl.concat(tables) with mixed dtypes when one of the dtypes is
    # Null. We support that by inserting a Cast node to cast the Null column to
    # the non-null, output dtype.
    normalized_children: list[ir.IR] = []
    for child in children:
        exprs: list[expr.NamedExpr] = []
        needs_normalization = False
        for (name, dtype), (child_name, child_dtype) in zip(
            schema.items(), child.schema.items(), strict=True
        ):
            value: expr.Expr = expr.Col(child_dtype, child_name)
            if isinstance(child_dtype.polars_type, pl.Null) and not isinstance(
                dtype.polars_type, pl.Null
            ):
                if plc.traits.is_nested(dtype.plc_type):
                    raise NotImplementedError(
                        "Concatenating a Null column with a nested dtype is not supported"
                    )
                value = expr.Cast(dtype, True, value)  # noqa: FBT003
                needs_normalization = True
            exprs.append(expr.NamedExpr(name, value))
        normalized_children.append(
            ir.Select(schema, exprs, False, child)  # noqa: FBT003
            if needs_normalization
            else child
        )
    return ir.Union(
        schema,
        node.slice,
        node.maintain_order,
        *normalized_children,
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.HConcat, translator: Translator, schema: Schema) -> ir.IR:
    _, strict, broadcast_unit_length = node.options
    return ir.HConcat(
        schema,
        broadcast_unit_length,
        strict,
        False,  # noqa: FBT003
        *(translator.translate_ir(n=n) for n in node.inputs),
    )


@_translate_ir.register
def _(node: plrs._ir_nodes.Sink, translator: Translator, schema: Schema) -> ir.IR:
    payload = json.loads(node.payload)
    if callback := payload.get("Callback"):
        return ir.CallbackSink(
            schema,
            bytes(callback["function"]),
            callback["chunk_size"],
            callback["maintain_order"],
            translator.translate_ir(n=node.input),
        )
    try:
        file = payload["File"]
        sink_kind_options = file["file_format"]
    except KeyError as err:  # pragma: no cover
        raise NotImplementedError("Unsupported payload structure") from err
    if isinstance(sink_kind_options, dict):
        if len(sink_kind_options) != 1:  # pragma: no cover; not sure if this can happen
            raise NotImplementedError("Sink options dict with more than one entry.")
        sink_kind, format_options = next(iter(sink_kind_options.items()))
    else:
        raise NotImplementedError(
            "Unsupported sink options structure"
        )  # pragma: no cover

    unified_args = file.get("unified_sink_args", {})
    cloud_options = unified_args.get("cloud_options")
    options = {} if sink_kind == "NDJson" else format_options.copy()

    for k, v in unified_args.items():
        if k in {"mkdir", "maintain_order", "sync_on_close"}:
            options[k] = v

    if sink_kind in ("Csv", "NDJson"):
        compression = format_options.get("compression")
        if compression and compression != "Uncompressed":
            raise NotImplementedError(
                f"{sink_kind} compression ('{compression}') is not supported."
            )

    path = file["target"]["inner"]

    df = translator.translate_ir(n=node.input)
    if any(
        _contains_dtype(dtype.polars_type, (pl.Array,)) for dtype in df.schema.values()
    ):
        raise NotImplementedError(_ARRAY_PASSTHROUGH_ERROR)
    if any(
        _contains_dtype(dtype.polars_type, (pl.Categorical, pl.Enum))
        for dtype in df.schema.values()
    ):
        raise NotImplementedError("Writing Categorical/Enum columns is not supported")

    return ir.Sink(
        schema=schema,
        kind=sink_kind,
        path=path,
        parquet_options=translator.config_options.parquet_options,
        options=options,
        cloud_options=cloud_options,
        df=df,
    )


def translate_named_expr(
    translator: Translator,
    *,
    n: plrs._expr_nodes.PyExprIR,
    schema: Schema,
    allow_passthrough: bool = False,
) -> expr.NamedExpr:
    """
    Translate a polars-internal named expression IR object into our representation.

    Parameters
    ----------
    translator
        Translator object
    n
        Node to translate, a named expression node.
    schema
        Schema of the IR node this expression uses as evaluation context.
    allow_passthrough
        Whether a direct Array, Null or Time column, or a ``dt.time()`` result, may be
        returned.

    Returns
    -------
    Translated IR object.

    Notes
    -----
    The datatype of the internal expression will be obtained from the
    visitor by calling ``get_dtype``, for this to work properly, the
    caller should arrange that the expression is translated with the
    node that it references "active" for the visitor (see :class:`set_node`).

    Raises
    ------
    NotImplementedError
        If any translation fails due to unsupported functionality.
    """
    return expr.NamedExpr(
        n.output_name,
        translator.translate_expr(
            n=n.node,
            schema=schema,
            allow_passthrough=allow_passthrough,
        ),
    )


def _contains_nested_lists(val: Any) -> bool:
    if not val:
        return False
    return any(isinstance(_, list) for _ in val)


_LIST_LITERAL_CONSUMERS = frozenset(
    {
        "replace",
        "replace_strict",
        plrs._expr_nodes.BooleanFunction.IsIn,
        plrs._expr_nodes.StringFunction.ContainsAny,
        plrs._expr_nodes.StringFunction.ReplaceMany,
    }
)


@singledispatch
def _translate_expr(
    node: Any, translator: Translator, dtype: DataType, schema: Schema
) -> expr.Expr:
    raise NotImplementedError(
        f"Translation for {type(node).__name__}"
    )  # pragma: no cover


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Function,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    name = node.function_data[0]
    with translator.scoped(list_literals_as_elements=name in _LIST_LITERAL_CONSUMERS):
        return _translate_function(node, translator, dtype, schema)


def _prepare_atan2_operand(operand: expr.Expr, dtype: DataType) -> expr.Expr:
    """
    Cast an ``atan2`` operand to ``dtype`` when libcudf cannot handle it.

    libcudf rejects Decimal and chrono inputs, and widens Float32+Float64 to
    double instead of narrowing. Leave String uncast so BinOp falls back to CPU
    instead of using libcudf's permissive float parser.
    """
    plc_type = operand.dtype.plc_type
    if (
        plc.traits.is_fixed_point(plc_type)
        or plc.traits.is_chrono(plc_type)
        or (
            plc.traits.is_floating_point(plc_type)
            and plc.types.size_of(plc_type) > plc.types.size_of(dtype.plc_type)
        )
    ):
        if isinstance(operand, expr.Literal):
            return operand.astype(dtype)
        return expr.Cast(dtype, strict=False, value=operand)
    return operand


def _translate_function(
    node: plrs._expr_nodes.Function,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    name, *options = node.function_data
    options = tuple(options)
    if isinstance(name, plrs._expr_nodes.StringFunction):
        if name is plrs._expr_nodes.StringFunction.Format:
            format_string, offsets = options
            with translator.scoped(
                implode_unwrap_error=(
                    "Formatting an implode in group_by or rolling is not supported"
                )
            ):
                input_exprs = [
                    translator.translate_expr(n=n, schema=schema) for n in node.input
                ]
            string_dtype = DataType(pl.String())
            segments: list[expr.Expr] = []
            text = format_string.encode("utf-8")
            previous_offset = 0
            is_streaming = isinstance(
                translator.config_options.executor, config.StreamingExecutor
            )
            has_streaming_unsupported_input = False
            for offset, child in zip(offsets, input_exprs, strict=True):
                literal = text[previous_offset:offset].decode("utf-8")
                if literal:
                    segments.append(expr.Literal(string_dtype, literal))
                for operand in traversal([child]):
                    if plc.traits.is_floating_point(operand.dtype.plc_type):
                        raise NotImplementedError(
                            "Formatting floating-point values is not supported"
                        )
                    if is_streaming and (
                        isinstance(operand, expr.LiteralColumn)
                        or (
                            isinstance(operand, expr.UnaryFunction)
                            and operand.name in {"drop_nulls", "unique"}
                        )
                    ):
                        has_streaming_unsupported_input = True
                formatted_child: expr.Expr
                if child.dtype != string_dtype:
                    formatted_child = expr.Cast(string_dtype, strict=False, value=child)
                else:
                    formatted_child = child
                segments.append(formatted_child)
                previous_offset = offset
            literal = text[previous_offset:].decode("utf-8")
            if literal:
                segments.append(expr.Literal(string_dtype, literal))
            formatted_expr = expr.StringFunction(
                dtype,
                expr.StringFunction.Name.ConcatHorizontal,
                ("", False, True),
                *segments,
            )
            if has_streaming_unsupported_input:
                raise NotImplementedError(
                    "Formatting Series literals or length-changing expressions "
                    "is not supported by the streaming executor"
                )
            return formatted_expr
        if name in {
            plrs._expr_nodes.StringFunction.StripChars,
            plrs._expr_nodes.StringFunction.StripCharsStart,
            plrs._expr_nodes.StringFunction.StripCharsEnd,
        }:
            column, chars = (
                translator.translate_expr(n=n, schema=schema) for n in node.input
            )
            if isinstance(chars, expr.Literal):
                # We check for null first because we want to use the
                # chars type, but it is invalid to try and
                # produce a string scalar with a null dtype.
                if chars.value is None:
                    # Polars uses None to mean "strip all whitespace"
                    chars = expr.Literal(column.dtype, "")
                elif chars.value == "":
                    # No-op in polars, but libcudf uses empty string
                    # as signifier to remove whitespace.
                    return column
            return expr.StringFunction(
                dtype,
                expr.StringFunction.Name.from_polars(name),
                options,
                column,
                chars,
            )
        return expr.StringFunction(
            dtype,
            expr.StringFunction.Name.from_polars(name),
            options,
            *(translator.translate_expr(n=n, schema=schema) for n in node.input),
        )
    elif isinstance(name, plrs._expr_nodes.BooleanFunction):
        if name == plrs._expr_nodes.BooleanFunction.IsBetween:
            column, lo, hi = _int128_comparison_operands(
                translator, node.input, schema
            ) or (translator.translate_expr(n=n, schema=schema) for n in node.input)
            (closed,) = options
            lop, rop = expr.BooleanFunction._BETWEEN_OPS[closed]
            # IsBetween type coercion does not
            # insert casts for Decimal/Float comparisons.
            column, lo, hi = _align_decimal_float_for_comparison(column, lo, hi)
            return expr.BinOp(
                dtype,
                plc.binaryop.BinaryOperator.LOGICAL_AND,
                expr.BinOp(dtype, lop, column, lo),
                expr.BinOp(dtype, rop, column, hi),
            )
        return expr.BooleanFunction(
            dtype,
            expr.BooleanFunction.Name.from_polars(name),
            options,
            *(translator.translate_expr(n=n, schema=schema) for n in node.input),
        )
    elif isinstance(name, plrs._expr_nodes.TemporalFunction):
        # functions for which evaluation of the expression may not return
        # the same dtype as polars, either due to libcudf returning a different
        # dtype, or due to our internal processing affecting what libcudf returns
        needs_cast = {
            plrs._expr_nodes.TemporalFunction.Year,
            plrs._expr_nodes.TemporalFunction.Month,
            plrs._expr_nodes.TemporalFunction.Day,
            plrs._expr_nodes.TemporalFunction.WeekDay,
            plrs._expr_nodes.TemporalFunction.Hour,
            plrs._expr_nodes.TemporalFunction.Minute,
            plrs._expr_nodes.TemporalFunction.Second,
            plrs._expr_nodes.TemporalFunction.Millisecond,
        }
        if name == plrs._expr_nodes.TemporalFunction.Combine:
            date, time = node.input
            time_node = translator.visitor.view_expression(time)
            if (
                isinstance(time_node, plrs._expr_nodes.Literal)
                and not isinstance(time_node.value, plrs.PySeries)
                and isinstance(translator.visitor.get_dtype(time), pl.Time)
            ):
                time_expr: expr.Expr = expr.Literal(
                    DataType(pl.Time()), time_node.value
                ).astype(DataType(pl.Duration("ns")))
            else:
                time_expr = translator.translate_expr(
                    n=time, schema=schema, allow_passthrough=True
                )
            return expr.TemporalFunction(
                dtype,
                expr.TemporalFunction.Name.Combine,
                options,
                translator.translate_expr(n=date, schema=schema),
                time_expr,
            )
        result_expr = expr.TemporalFunction(
            dtype,
            expr.TemporalFunction.Name.from_polars(name),
            options,
            *(
                translator.translate_expr(
                    n=n,
                    schema=schema,
                    allow_passthrough=name == plrs._expr_nodes.TemporalFunction.Time,
                )
                for n in node.input
            ),
        )
        if name in needs_cast:
            return expr.Cast(dtype, True, result_expr)  # noqa: FBT003
        return result_expr
    elif isinstance(name, plrs._expr_nodes.StructFunction):
        if name in {
            getattr(plrs._expr_nodes.StructFunction, "DropFields", None),
            getattr(plrs._expr_nodes.StructFunction, "Drop", None),
        }:
            # The output dtype describes the retained fields; the original
            # options may contain a list and are not hashable IR metadata.
            options = ()
        elif name == plrs._expr_nodes.StructFunction.RenameFields:
            (new_field_names,) = options
            options = (tuple(new_field_names),)
        elif name == plrs._expr_nodes.StructFunction.MapFieldNames:
            options = ()
        return expr.StructFunction(
            dtype,
            expr.StructFunction.Name.from_polars(name),
            options,
            *(translator.translate_expr(n=n, schema=schema) for n in node.input),
        )
    # Polars exposes the enum value but not RangeFunction on _expr_nodes.
    elif str(name) == "RangeFunction.IntRanges":
        return expr.IntRanges(
            dtype,
            *(translator.translate_expr(n=n, schema=schema) for n in node.input),
        )
    elif isinstance(name, plrs._expr_nodes.ArrayFunction):
        return expr.ArrayFunction(
            dtype,
            expr.ArrayFunction.Name.from_polars(name),
            options,
            *(
                translator.translate_expr(n=n, schema=schema, allow_passthrough=True)
                for n in node.input
            ),
        )
    elif isinstance(name, plrs._expr_nodes.ListFunction):
        # Unwrapping an implode in group_by or rolling turns its list input
        # into the element-wise column, so list functions above it would
        # operate on the wrong values.
        with translator.scoped(
            implode_unwrap_error=(
                f"{name} is not supported for implode in group_by or rolling"
            )
        ):
            list_inputs = [
                translator.translate_expr(n=n, schema=schema) for n in node.input
            ]
        if translator.scope.context in (
            ExecutionContext.GROUPBY,
            ExecutionContext.ROLLING,
        ) and any(isinstance(e, expr.LiteralColumn) for e in traversal(list_inputs)):
            raise NotImplementedError(
                f"{name} is not supported for list literals in group_by or rolling"
            )
        return expr.ListFunction(
            dtype,
            expr.ListFunction.Name.from_polars(name),
            options,
            *list_inputs,
        )
    # Polars does not register BitwiseFunction in _expr_nodes (crates/polars-python/src/c_api/mod.rs)
    elif type(name).__name__ == "BitwiseFunction":
        return expr.BitwiseFunction(
            dtype,
            expr.BitwiseFunction.Name.from_polars(name),
            options,
            *(translator.translate_expr(n=n, schema=schema) for n in node.input),
        )
    elif isinstance(name, plrs._expr_nodes.RollingFunction):
        window_size, min_periods, weights, center, fn_params = options
        if weights is not None:
            raise NotImplementedError("Weighted rolling windows")
        RF = plrs._expr_nodes.RollingFunction
        agg_names = {
            RF.Sum: "sum",
            RF.Min: "min",
            RF.Max: "max",
            RF.Mean: "mean",
            RF.Var: "var",
            RF.Std: "std",
        }
        agg_name = agg_names.get(name)
        if agg_name is None:
            raise NotImplementedError(f"Unsupported rolling function: {name}")
        # Convert center + window_size to preceding/following for libcudf.
        # libcudf rolling_window semantics: element i uses elements
        # [i - preceding + 1, i + following].
        if center:
            following = (window_size - 1) // 2
            preceding = window_size - following
        else:
            preceding = window_size
            following = 0
        # Polars produces null when count <= ddof for var/std, but
        # libcudf produces NaN. Raise min_periods so that libcudf
        # returns null instead.
        if agg_name in ("var", "std"):
            (ddof,) = fn_params
            min_periods = max(min_periods, ddof + 1)
        (child,) = (translator.translate_expr(n=n, schema=schema) for n in node.input)
        return expr.FixedSizeRollingWindow(
            dtype, agg_name, preceding, following, min_periods, fn_params, child
        )
    elif isinstance(name, str):
        children = (translator.translate_expr(n=n, schema=schema) for n in node.input)
        if name == "fused":
            # TODO: fuse into a single kernel via JIT transform, see
            # https://github.com/NVIDIA/cudf/issues/21456. We don't use
            # libcudf AST here because it widens the dtype for integer types
            # narrower than int32 (e.g. int8*int8 to int32), then fails
            # with a type mismatch when doing the add/sub with the third operand.
            (flavor,) = options
            a, b, c = children
            mul = plc.binaryop.BinaryOperator.MUL
            add = plc.binaryop.BinaryOperator.ADD
            sub = plc.binaryop.BinaryOperator.SUB
            match flavor:
                case "fma":
                    return expr.BinOp(dtype, add, expr.BinOp(dtype, mul, a, b), c)
                case "fsm":
                    return expr.BinOp(dtype, sub, a, expr.BinOp(dtype, mul, b, c))
                case "fms":
                    return expr.BinOp(dtype, sub, expr.BinOp(dtype, mul, a, b), c)
                case _:  # pragma: no cover
                    raise NotImplementedError(f"Unsupported fused expression {flavor=}")
        if name == "log" or (
            name == "l"
            and isinstance(options[0], str)
            and "".join((name, *options)) == "log"
        ):
            (child, base) = children
            assert isinstance(base, expr.Literal)
            return expr.BinOp(
                dtype,
                plc.binaryop.BinaryOperator.LOG_BASE,
                child,
                expr.Literal(dtype, base.value),
            )
        elif name == "pow":
            base, exponent = children
            # POW computes in double, which cannot hold every integer above
            # 2**53. Polars multiplies in the base's integer type, as INT_POW does.
            integer_pow = (
                dtype == base.dtype
                and plc.traits.is_integral_not_bool(dtype.plc_type)
                and plc.traits.is_integral_not_bool(exponent.dtype.plc_type)
            )
            return expr.BinOp(
                dtype,
                plc.binaryop.BinaryOperator.INT_POW
                if integer_pow
                else plc.binaryop.BinaryOperator.POW,
                base,
                exponent,
            )
        elif name == "atan2":
            y, x = children
            return expr.BinOp(
                dtype,
                plc.binaryop.BinaryOperator.ATAN2,
                _prepare_atan2_operand(y, dtype),
                _prepare_atan2_operand(x, dtype),
            )
        elif name == "decimal_mul":
            return expr.BinOp(dtype, plc.binaryop.BinaryOperator.MUL, *children)
        elif name == "product":
            return expr.Agg(dtype, "product", None, translator.scope.context, *children)
        elif name == "corr":
            if options == ("pearson",):
                agg_name, agg_options = "corr", None
            elif len(options) == 2 and options[0] == "covariance":
                agg_name, agg_options = "cov", options[1]
            else:
                raise NotImplementedError(
                    "Only Pearson correlation and covariance are supported"
                )
            if translator.scope.context != ExecutionContext.GROUPBY:
                raise NotImplementedError(
                    "Correlation and covariance are currently only supported "
                    "in groupby context"
                )
            intermediate_dtype = DataType(pl.Float64())
            operands = tuple(children)
            left, right = (
                expr.Cast(intermediate_dtype, True, child)  # noqa: FBT003
                if child.dtype.polars_type == pl.Float32()
                else child
                for child in operands
            )
            pair_dtype = DataType(
                pl.Struct(
                    [
                        pl.Field("left", left.dtype.polars_type),
                        pl.Field("right", right.dtype.polars_type),
                    ]
                )
            )
            aggregation = expr.Agg(
                intermediate_dtype,
                agg_name,
                agg_options,
                translator.scope.context,
                expr.UnaryFunction(pair_dtype, "as_struct", (), left, right),
            )
            result: expr.Expr = aggregation
            if agg_name == "corr":
                undefined: expr.Expr = expr.Literal(intermediate_dtype, float("nan"))
                if not POLARS_VERSION_LT_22:
                    # libcudf returns null for fewer than two valid pairs. Polars
                    # 2.2 returns NaN for one valid pair and null for no pairs.
                    bool_dtype = DataType(pl.Boolean())
                    valid_pair = expr.BinOp(
                        bool_dtype,
                        plc.binaryop.BinaryOperator.LOGICAL_AND,
                        *(
                            expr.BooleanFunction(
                                bool_dtype,
                                expr.BooleanFunction.Name.IsNotNull,
                                (),
                                child,
                            )
                            for child in operands
                        ),
                    )
                    has_pair = expr.Agg(
                        bool_dtype,
                        "max",
                        False,  # noqa: FBT003
                        translator.scope.context,
                        valid_pair,
                    )
                    undefined = expr.Ternary(
                        intermediate_dtype,
                        has_pair,
                        undefined,
                        expr.Literal(intermediate_dtype, None),
                    )
                result = expr.UnaryFunction(
                    intermediate_dtype,
                    "fill_null",
                    (),
                    aggregation,
                    undefined,
                )
            return (
                result
                if dtype == intermediate_dtype
                else expr.Cast(dtype, True, result)  # noqa: FBT003
            )
        elif name == "quantile":
            # quantile is emitted as a string-named Function expression
            # (function_data=("quantile", interpolation)) with the column
            # and quantile value as inputs.
            (interp,) = options
            return expr.Agg(
                dtype, "quantile", interp, translator.scope.context, *children
            )
        if name == "skew":
            (bias,) = options
            return expr.Skew(dtype, bias, *children)
        if name == "kurtosis":
            fisher, bias = options
            return expr.Kurtosis(dtype, fisher, bias, *children)
        if name == "decimal_div":
            # libcudf division yields scale s1 - s2 and truncates, so divide
            # with one extra digit of scale and then round to the output scale.
            # TODO: Replace with a libcudf decimal division that takes an output
            # scale and rounds half to even:
            # https://github.com/NVIDIA/cudf/issues/24774
            left, right = children
            out_type = dtype.polars_type
            right_type = right.dtype.polars_type
            assert isinstance(out_type, pl.Decimal)
            assert isinstance(right_type, pl.Decimal)
            out_scale = out_type.scale
            return expr.UnaryFunction(
                dtype,
                "round",
                (out_scale, "half_away_from_zero"),
                expr.BinOp(
                    DataType(pl.Decimal(38, out_scale + 1)),
                    plc.binaryop.BinaryOperator.DIV,
                    expr.Cast(
                        DataType(pl.Decimal(38, out_scale + 1 + right_type.scale)),
                        True,  # noqa: FBT003
                        left,
                    ),
                    right,
                ),
            )
        if name == "arg_max" and len(options) == 2:
            # IRFunctionExpr::ArgSort is exposed as ("arg_max", descending, nulls_last)
            name = "arg_sort"
        return expr.UnaryFunction(dtype, name, options, *children)
    raise NotImplementedError(
        f"No handler for Expr function node with {name=}"
    )  # pragma: no cover; polars raises on the rust side for now


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Window,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    if isinstance(
        node.options, plrs._expr_nodes.RollingGroupOptions
    ):  # pragma: no cover; polars uses AExpr::Rolling now
        with translator.scoped(context=ExecutionContext.ROLLING):
            agg = translator.translate_expr(n=node.function, schema=schema)
        name_generator = translator.scope.internal_name_gen or unique_names(schema)
        aggs, named_post_agg = decompose_single_agg(
            expr.NamedExpr(next(name_generator), agg),
            name_generator,
            is_top=True,
            context=ExecutionContext.ROLLING,
        )
        named_aggs = [agg for agg, _ in aggs]
        orderby = node.options.index_column
        orderby_dtype = schema[orderby].plc_type
        if plc.traits.is_integral(orderby_dtype):
            # Integer orderby column is cast in implementation to int64 in polars
            orderby_dtype = plc.DataType(plc.TypeId.INT64)
        closed_window = node.options.closed_window
        if isinstance(named_post_agg.value, expr.Col):
            (named_agg,) = named_aggs
            return expr.RollingWindow(
                named_agg.value.dtype,
                orderby_dtype,
                node.options.offset,
                node.options.period,
                closed_window,
                orderby,
                named_agg.value,
            )
        replacements: dict[expr.Expr, expr.Expr] = {
            expr.Col(agg.value.dtype, agg.name): expr.RollingWindow(
                agg.value.dtype,
                orderby_dtype,
                node.options.offset,
                node.options.period,
                closed_window,
                orderby,
                agg.value,
            )
            for agg in named_aggs
        }
        return replace([named_post_agg.value], replacements)[0]
    elif isinstance(node.options, plrs._expr_nodes.WindowMapping):
        # pl.col("a").over(...)
        # Note: pl.col("a").rolling(...).over("g") also lands here.
        with translator.scoped(context=ExecutionContext.WINDOW):
            agg = translator.translate_expr(n=node.function, schema=schema)
        name_gen = translator.scope.internal_name_gen or unique_names(schema)
        aggs, post = decompose_single_agg(
            expr.NamedExpr(next(name_gen), agg),
            name_gen,
            is_top=True,
            context=ExecutionContext.WINDOW,
        )
        if not POLARS_VERSION_LT_22 and not aggs:
            # A scalar post-expression produces one value, while Polars
            # broadcasts it to every input row in the window.
            raise NotImplementedError("Scalar-only window expressions")

        mapping = node.options.kind
        has_order_by = node.order_by is not None
        descending = bool(getattr(node, "order_by_descending", False))
        nulls_last = bool(getattr(node, "order_by_nulls_last", False))

        if mapping != "groups_to_rows":
            raise NotImplementedError(
                f"over(mapping_strategy) not supported yet: {mapping=}; "
                f"expected 'groups_to_rows'"
            )

        order_by_expr = (
            translator.translate_expr(n=node.order_by, schema=schema)
            if has_order_by
            else None
        )

        named_aggs = [agg for agg, _ in aggs]

        for named_agg in named_aggs:
            if has_order_by and isinstance(named_agg.value, expr.RollingWindow):
                raise NotImplementedError(
                    "rolling(...).over(..., order_by=...) is not supported"
                )
            if _unsupported_fill_over_window(named_agg.value):
                raise NotImplementedError(
                    "fill_null with strategy over a window requires a supported "
                    "cumulative expression as its direct input"
                )

        by_exprs = [
            translator.translate_expr(n=n, schema=schema) for n in node.partition_by
        ]

        child_deps: list[expr.Expr] = []
        for ne in named_aggs:
            v = ne.value
            if cumulative := grouped_cumulative_expr(v):
                child_deps.append(cumulative.children[0])
            elif isinstance(v, expr.RollingWindow):
                child_deps.append(v.children[0])
                child_deps.append(expr.Col(schema[v.orderby], v.orderby))
            elif isinstance(v, (expr.FixedSizeRollingWindow, expr.Agg)) or (
                isinstance(v, expr.UnaryFunction)
                and v.name
                in {
                    "rank",
                    "fill_null_with_strategy",
                    "diff",
                    "shift",
                    "shift_and_fill",
                }
            ):
                child_deps.append(v.children[0])
        children = (*by_exprs, *((order_by_expr,) if has_order_by else ()), *child_deps)
        return expr.GroupedWindow(
            dtype,
            (mapping, has_order_by, descending, nulls_last),
            named_aggs,
            post,
            len(by_exprs),
            *children,
        )
    assert_never(node.options)


def _translate_rolling(
    node: plrs._expr_nodes.Rolling,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    # pl.col("a").rolling(...)
    with translator.scoped(context=ExecutionContext.ROLLING):
        agg_expr = translator.translate_expr(n=node.function, schema=schema)
    orderby = translator.visitor.view_expression(node.index_column).name
    orderby_dtype = schema[orderby].plc_type
    if plc.traits.is_integral(orderby_dtype):
        orderby_dtype = plc.DataType(plc.TypeId.INT64)
    name_generator = unique_names(schema)
    aggs, named_post_agg = decompose_single_agg(
        expr.NamedExpr(next(name_generator), agg_expr),
        name_generator,
        is_top=True,
        context=ExecutionContext.ROLLING,
    )
    named_aggs = [a for a, _ in aggs]
    closed_window = node.closed_window
    if isinstance(named_post_agg.value, expr.Col):
        (named_agg,) = named_aggs
        return expr.RollingWindow(
            named_agg.value.dtype,
            orderby_dtype,
            node.offset,
            node.period,
            closed_window,
            orderby,
            named_agg.value,
        )
    replacements: dict[expr.Expr, expr.Expr] = {
        expr.Col(a.value.dtype, a.name): expr.RollingWindow(
            a.value.dtype,
            orderby_dtype,
            node.offset,
            node.period,
            closed_window,
            orderby,
            a.value,
        )
        for a in named_aggs
    }
    return replace([named_post_agg.value], replacements)[0]


_translate_expr.register(plrs._expr_nodes.Rolling)(_translate_rolling)


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Literal,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    if isinstance(node.value, plrs.PySeries):
        return expr.LiteralColumn(dtype, pl.Series._from_pyseries(node.value))
    if dtype.id() == plc.TypeId.LIST:
        # TODO: Remove once pylibcudf.Scalar supports lists
        if translator.scope.list_literals_as_elements and not _contains_nested_lists(
            node.value
        ):
            return expr.LiteralColumn(
                dtype,
                pl.Series(node.value, dtype=cast("pl.List", dtype.polars_type).inner),
            )
        if isinstance(cast("pl.List", dtype.polars_type).inner, pl.Null):
            raise NotImplementedError("List literals of null values are not supported")
        return expr.LiteralColumn(
            dtype, pl.Series([node.value], dtype=dtype.polars_type)
        )
    if dtype.id() == plc.TypeId.STRUCT:
        raise NotImplementedError("Struct literals are not supported")
    return expr.Literal(dtype, node.value)


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Sort, translator: Translator, dtype: DataType, schema: Schema
) -> expr.Expr:
    # TODO: raise in groupby
    return expr.Sort(
        dtype, node.options, translator.translate_expr(n=node.expr, schema=schema)
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.SortBy,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    options = node.sort_options
    return expr.SortBy(
        dtype,
        (options[0], tuple(options[1]), tuple(options[2])),
        translator.translate_expr(n=node.expr, schema=schema),
        *(translator.translate_expr(n=n, schema=schema) for n in node.by),
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Slice,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    offset = translator.translate_expr(n=node.offset, schema=schema)
    length = translator.translate_expr(n=node.length, schema=schema)
    assert isinstance(offset, expr.Literal)
    assert isinstance(length, expr.Literal)
    if isinstance(length.value, int) and length.value < 0:
        raise pl.exceptions.ComputeError(
            "unable to extract length from a negative value"
        )
    return expr.Slice(
        dtype,
        offset.value,
        length.value,
        translator.translate_expr(n=node.input, schema=schema),
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Gather,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    return expr.Gather(
        dtype,
        translator.translate_expr(n=node.expr, schema=schema),
        translator.translate_expr(n=node.idx, schema=schema),
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Filter,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    return expr.Filter(
        dtype,
        translator.translate_expr(n=node.input, schema=schema),
        translator.translate_expr(n=node.by, schema=schema),
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Cast, translator: Translator, dtype: DataType, schema: Schema
) -> expr.Expr:
    # TODO: node.options can be 2 meaning wrap_numerical=True
    # don't necessarily raise because wrapping isn't always needed, but it's unhandled
    strict = node.options != 1
    # SQL UNION ALL can coerce an untyped NULL branch to String in a projection.
    inner = translator.translate_expr(
        n=node.expr,
        schema=schema,
        allow_passthrough=isinstance(dtype.polars_type, pl.String)
        and isinstance(translator.visitor.get_dtype(node.expr), pl.Null),
    )

    if isinstance(inner.dtype.polars_type, pl.Array):
        raise NotImplementedError("Casting from Array is not supported")

    if plc.traits.is_floating_point(inner.dtype.plc_type) and plc.traits.is_fixed_point(
        dtype.plc_type
    ):
        return expr.Cast(
            dtype,
            strict,
            expr.UnaryFunction(
                inner.dtype, "round", (-dtype.plc_type.scale(), "half_to_even"), inner
            ),
        )

    # Push casts into literals so we can handle Cast(Literal(Null))
    if isinstance(inner, expr.Literal) and not (
        isinstance(dtype.polars_type, pl.Null) and inner.value is not None
    ):
        if dtype.id() == plc.TypeId.LIST:
            # TODO: Remove once pylibcudf.Scalar supports lists
            if inner.value is not None:  # pragma: no cover; polars rejects this cast
                raise NotImplementedError("Casting a non-null literal to a list")
            return expr.LiteralColumn(dtype, pl.Series([None], dtype=dtype.polars_type))
        return inner.astype(dtype)
    else:
        return expr.Cast(dtype, strict, inner)


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Column,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    return expr.Col(dtype, node.name)


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Agg, translator: Translator, dtype: DataType, schema: Schema
) -> expr.Expr:
    agg_name = node.name
    args = [translator.translate_expr(n=arg, schema=schema) for arg in node.arguments]

    if agg_name == "implode" and translator.scope.context in (
        ExecutionContext.GROUPBY,
        ExecutionContext.ROLLING,
    ):
        # An element-wise expression inside a groupby/rolling aggregation is
        # wrapped in an explicit ``implode`` node. Unwrap it so the existing
        # pointwise-collect path handles it.
        if translator.scope.implode_unwrap_error is not None:
            raise NotImplementedError(translator.scope.implode_unwrap_error)
        (child,) = args
        return child

    # libcudf does not support std/var on decimal types; cast to float first.
    if agg_name in {"std", "var"} and dtype.plc_type.id() in {
        plc.TypeId.FLOAT32,
        plc.TypeId.FLOAT64,
    }:
        args = [
            expr.Cast(dtype, True, arg)  # noqa: FBT003
            if plc.traits.is_fixed_point(arg.dtype.plc_type)
            else arg
            for arg in args
        ]

    value = expr.Agg(dtype, agg_name, node.options, translator.scope.context, *args)

    if agg_name in ("count", "n_unique") and value.dtype.id() != plc.TypeId.INT32:
        return expr.Cast(value.dtype, True, value)  # noqa: FBT003
    return value


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Ternary,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    return expr.Ternary(
        dtype,
        translator.translate_expr(n=node.predicate, schema=schema),
        translator.translate_expr(n=node.truthy, schema=schema),
        translator.translate_expr(n=node.falsy, schema=schema),
    )


_INT128_COMPARISON_OPS = frozenset(
    {
        plrs._expr_nodes.Operator.Eq,
        plrs._expr_nodes.Operator.EqValidity,
        plrs._expr_nodes.Operator.NotEq,
        plrs._expr_nodes.Operator.NotEqValidity,
        plrs._expr_nodes.Operator.Lt,
        plrs._expr_nodes.Operator.LtEq,
        plrs._expr_nodes.Operator.Gt,
        plrs._expr_nodes.Operator.GtEq,
    }
)
_NARROW_INTEGER_DTYPES = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)


def _int128_comparison_operands(
    translator: Translator, nodes: Sequence[int], schema: Schema
) -> list[expr.Expr] | None:
    """
    Translate the operands of a comparison that polars widened to Int128.

    Polars has no 64-bit type that holds both a UInt64 and an Int64 value, so
    when it compares them (for example a ``pl.len()`` count from the 64-bit
    runtime with an Int64 column) it casts every operand to Int128. libcudf has
    no 128-bit integer type, but Decimal(38, 0) holds every such value exactly,
    so compare the operands as that. Int128 is not otherwise supported, so this
    only recognizes casts of integers, and integer literals next to them, and
    returns None for anything else.
    """
    visitor = translator.visitor
    # (the input expression node, or the value of a literal), and whether it is a literal
    operands: list[tuple[int, bool]] = []
    for n in nodes:
        node = visitor.view_expression(n)
        if not isinstance(visitor.get_dtype(n), pl.Int128):
            return None
        if isinstance(node, plrs._expr_nodes.Cast) and isinstance(
            visitor.get_dtype(node.expr), _NARROW_INTEGER_DTYPES
        ):
            operands.append((node.expr, False))
        elif isinstance(node, plrs._expr_nodes.Literal) and type(node.value) is int:
            operands.append((node.value, True))
        else:
            return None
    decimal = DataType(pl.Decimal(38, 0))
    result: list[expr.Expr] = []
    for operand, is_literal in operands:
        if is_literal:
            # polars drops literals outside the 64-bit range from a comparison
            if -(2**63) <= operand < 2**63:
                literal_dtype = DataType(pl.Int64())
            elif 0 <= operand < 2**64:
                literal_dtype = DataType(pl.UInt64())
            else:  # pragma: no cover; polars simplifies these away
                raise NotImplementedError(f"Int128 literal {operand}")
            translated: expr.Expr = expr.Literal(literal_dtype, operand)
        else:
            translated = translator.translate_expr(n=operand, schema=schema)
        result.append(expr.Cast(decimal, True, translated))  # noqa: FBT003
    return result


@_translate_expr.register
def _(
    node: plrs._expr_nodes.BinaryExpr,
    translator: Translator,
    dtype: DataType,
    schema: Schema,
) -> expr.Expr:
    if node.op in _INT128_COMPARISON_OPS and (
        operands := _int128_comparison_operands(
            translator, (node.left, node.right), schema
        )
    ):
        return expr.BinOp(dtype, expr.BinOp._MAPPING[node.op], *operands)
    left = translator.translate_expr(n=node.left, schema=schema)
    right = translator.translate_expr(n=node.right, schema=schema)
    if isinstance(left.dtype.polars_type, pl.Array) or isinstance(
        right.dtype.polars_type, pl.Array
    ):
        raise NotImplementedError("Binary operations on Array are not supported")
    if node.op == plrs._expr_nodes.Operator.TrueDivide and (
        plc.traits.is_fixed_point(left.dtype.plc_type)
        or plc.traits.is_fixed_point(right.dtype.plc_type)
    ):
        f64 = DataType(pl.Float64())
        return expr.Cast(
            dtype,
            True,  # noqa: FBT003
            expr.BinOp(
                f64,
                expr.BinOp._MAPPING[node.op],
                expr.Cast(f64, True, left),  # noqa: FBT003
                expr.Cast(f64, True, right),  # noqa: FBT003
            ),
        )

    if (
        node.op == plrs._expr_nodes.Operator.Multiply
        and plc.traits.is_fixed_point(left.dtype.plc_type)
        and plc.traits.is_fixed_point(right.dtype.plc_type)
    ):
        left_scale = -left.dtype.plc_type.scale()
        right_scale = -right.dtype.plc_type.scale()
        out_scale = max(left_scale, right_scale)

        return expr.UnaryFunction(
            DataType(pl.Decimal(38, out_scale)),
            "round",
            (out_scale, "half_to_even"),
            expr.BinOp(
                DataType(pl.Decimal(38, left_scale + right_scale)),
                expr.BinOp._MAPPING[node.op],
                left,
                right,
            ),
        )

    return expr.BinOp.from_polars(
        dtype,
        expr.BinOp._MAPPING[node.op],
        left,
        right,
    )


@_translate_expr.register
def _(
    node: plrs._expr_nodes.Len, translator: Translator, dtype: DataType, schema: Schema
) -> expr.Expr:
    value = expr.Len(dtype)
    if dtype.id() != plc.TypeId.INT32:
        return expr.Cast(dtype, True, value)  # noqa: FBT003
    return value  # pragma: no cover; never reached since polars len has uint32 dtype
