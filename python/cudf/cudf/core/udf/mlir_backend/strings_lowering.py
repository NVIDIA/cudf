# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typing and lowering for ``mlir_string`` operations.

Covers ``len`` (UTF-8 character count), the string comparison operators
(``==``/``!=``/``<``/``<=``/``>``/``>=``), the affix/search/predicate methods,
``+`` (concatenation), ``strip``/``lstrip``/``rstrip``, ``s[i]``/``s[a:b]``
(character indexing and slicing), ``replace`` and ``upper``/``lower`` --- the
string-*producing* ops, which allocate a new buffer via NRT --- over
``mlir_string``, ``Masked(mlir_string)`` and
string-literal operands; masked operands yield a ``Masked`` result whose validity
is the AND of the operand validity bits. All lowerings are pure MLIR (see
:mod:`cudf.core.udf.mlir_backend.string_lowering_impl`). Registered with
``numba_cuda_mlir`` at import time via :func:`_register`.
"""

from __future__ import annotations

import ctypes
import operator
from typing import TYPE_CHECKING

from cuda.bindings import driver as _cuda_drv
from numba_cuda_mlir import types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, func, llvm
from numba_cuda_mlir.extending import lowering_registry, typing_registry
from numba_cuda_mlir.lowering_utilities import (
    GEP_DYNAMIC_INDEX,
    DeferredMethodCall,
    convert,
    get_or_insert_function,
)
from numba_cuda_mlir.numba_cuda.types import slice2_type
from numba_cuda_mlir.numba_cuda.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
    Signature,
)
from numba_cuda_mlir.typing import signature as nb_signature

from pylibcudf.strings.char_types import (
    get_character_cases_table,
    get_character_flags_table_ptr,
    get_special_case_mapping_table,
)

from cudf.core.udf.mlir_backend import string_lowering_impl as _impl
from cudf.core.udf.mlir_backend.masked_lowering import (
    _extract_masked_value_valid,
    _pack_masked,
)
from cudf.core.udf.mlir_backend.masked_typing import MaskedType
from cudf.core.udf.mlir_backend.strings_typing import (
    MLIRStringType,
    NRT_decref,
    mlir_string,
)

if TYPE_CHECKING:
    from numba_cuda_mlir.mlir_lowering import MLIRLower
    from numba_cuda_mlir.numba_cuda.core.ir import Var

# libcudf size_type; the width of a string length result.
size_type = types.int32

# The single ``Masked(mlir_string)`` instance used as a typing/lowering key.
_masked_string = MaskedType(mlir_string)

# comparison operator -> the arith.cmpi predicate applied to the signed
# ``_impl._lower_compare`` result against zero.
_CMPOP_PREDICATES = {
    operator.eq: arith.CmpIPredicate.eq,
    operator.ne: arith.CmpIPredicate.ne,
    operator.lt: arith.CmpIPredicate.slt,
    operator.le: arith.CmpIPredicate.sle,
    operator.gt: arith.CmpIPredicate.sgt,
    operator.ge: arith.CmpIPredicate.sge,
}

# Operand-type combinations each comparison lowering is registered for
# (plain-plain, plain-literal and the masked variants).
_STR_COMBOS = (
    (MLIRStringType, MLIRStringType),
    (MLIRStringType, types.StringLiteral),
    (types.StringLiteral, MLIRStringType),
    (_masked_string, _masked_string),
    (_masked_string, types.StringLiteral),
    (types.StringLiteral, _masked_string),
    (_masked_string, MLIRStringType),
    (MLIRStringType, _masked_string),
)

# affix method name -> its pure-MLIR impl (one string arg -> boolean).
_BOOL_METHODS = {
    "startswith": _impl._lower_startswith,
    "endswith": _impl._lower_endswith,
}

# search method name -> its pure-MLIR impl (one string arg -> int32).
_INT_METHODS = {
    "find": _impl._lower_find,
    "rfind": _impl._lower_rfind,
    "count": _impl._lower_count,
}

# strip method name -> its pure-MLIR impl (optional chars arg -> mlir_string).
_STRIP_METHODS = {
    "strip": _impl.lower_strip,
    "lstrip": _impl.lower_lstrip,
    "rstrip": _impl.lower_rstrip,
}

# case-conversion method name -> its pure-MLIR impl (no arg -> mlir_string).
_CASE_METHODS = {
    "upper": _impl.lower_upper,
    "lower": _impl.lower_lower,
}

# character-class predicate method name -> its pure-MLIR impl (no arg -> bool).
_IS_METHODS = {
    "isalpha": _impl._lower_isalpha,
    "isalnum": _impl._lower_isalnum,
    "isdecimal": _impl._lower_isdecimal,
    "isdigit": _impl._lower_isdigit,
    "isupper": _impl._lower_isupper,
    "islower": _impl._lower_islower,
    "isspace": _impl._lower_isspace,
    "isnumeric": _impl._lower_isnumeric,
    "istitle": _impl._lower_istitle,
}


def _is_plain_string(ty: types.Type) -> bool:
    """Whether ``ty`` is an ``mlir_string`` or a compile-time string literal."""
    return isinstance(ty, (MLIRStringType, types.StringLiteral))


def _is_masked_string(ty: types.Type) -> bool:
    """Whether ``ty`` is a ``Masked(mlir_string)``."""
    return isinstance(ty, MaskedType) and isinstance(
        ty.value_type, MLIRStringType
    )


def _is_string_arg(ty: types.Type) -> bool:
    """Whether ``ty`` is any string operand: plain, literal or masked."""
    return _is_plain_string(ty) or _is_masked_string(ty)


class LenMLIRStringTemplate(AbstractTemplate):
    """``len`` over strings.

    ``len(mlir_string)`` -> ``int32`` (UTF-8 character count), and
    ``len(Masked(mlir_string))`` -> ``Masked(int32)`` (validity carried from the
    operand). ``int32`` matches libcudf's ``size_type`` for string lengths.
    """

    key = len

    def generic(
        self, args: tuple[types.Type, ...], kws: dict
    ) -> Signature | None:
        """Resolve ``len`` over a (masked) ``mlir_string``.

        Parameters
        ----------
        args : tuple of types.Type
            Positional argument types.
        kws : dict
            Keyword argument types (must be empty).

        Returns
        -------
        Signature or None
            ``int32`` for a bare ``mlir_string``, ``Masked(int32)`` for a
            ``Masked(mlir_string)``, else ``None``.
        """
        if len(args) != 1 or kws:
            return None
        arg = args[0]
        if isinstance(arg, MLIRStringType):
            return nb_signature(size_type, mlir_string)
        if _is_masked_string(arg):
            return nb_signature(MaskedType(size_type), arg)
        return None


def _make_cmpop_template(cmpop: object) -> type[AbstractTemplate]:
    """Build the typing template for a string comparison operator.

    Parameters
    ----------
    cmpop : object
        The comparison operator (e.g. ``operator.eq``).

    Returns
    -------
    type
        An ``AbstractTemplate`` subclass resolving the operator to ``boolean``
        (all-plain operands) or ``Masked(boolean)`` (any masked operand).
    """

    class _CmpOpTemplate(AbstractTemplate):
        key = cmpop

        def generic(self, args, kws):
            """Resolve ``a <cmp> b`` for string operands."""
            if len(args) != 2 or kws:
                return None
            a, b = args
            if not (_is_string_arg(a) and _is_string_arg(b)):
                return None
            if _is_masked_string(a) or _is_masked_string(b):
                return nb_signature(MaskedType(types.boolean), a, b)
            if isinstance(a, MLIRStringType) or isinstance(b, MLIRStringType):
                return nb_signature(types.boolean, a, b)
            return None

    return _CmpOpTemplate


def _make_is_attr(attrname: str, masked: bool) -> object:
    """Build a ``resolve_<isX>`` for a no-argument predicate method.

    Parameters
    ----------
    attrname : str
        Predicate name (e.g. ``"isalpha"``).
    masked : bool
        Whether the receiver is ``Masked(mlir_string)`` (wraps the result).

    Returns
    -------
    callable
        A ``resolve_`` function for the attribute template.
    """
    result_ty = MaskedType(types.boolean) if masked else types.boolean
    recvr = _masked_string if masked else mlir_string

    class _IsTemplate(AbstractTemplate):
        key = f"MLIRString.{attrname}.{'m' if masked else 's'}"

        def generic(self, args, kws):
            """Resolve ``s.<isX>()`` -> ``boolean`` / ``Masked(boolean)``."""
            if not args and not kws:
                return nb_signature(result_ty, recvr=self.this)
            return None

    def resolve(self, mod):
        return types.BoundFunction(_IsTemplate, recvr)

    return resolve


def _make_method_attr(
    attrname: str, retty: types.Type, masked: bool
) -> object:
    """Build a ``resolve_<method>`` for a one-string-arg method.

    Parameters
    ----------
    attrname : str
        Method name (e.g. ``"startswith"``).
    retty : types.Type
        The unmasked return type.
    masked : bool
        Whether the receiver is ``Masked(mlir_string)`` (wraps the result).

    Returns
    -------
    callable
        A ``resolve_`` function for the attribute template.
    """
    recvr = _masked_string if masked else mlir_string

    class _MethodTemplate(AbstractTemplate):
        key = f"MLIRString.{attrname}.{'m' if masked else 's'}"

        def generic(self, args, kws):
            """Resolve ``s.<method>(other)`` for a string ``other``.

            The result is ``Masked`` when *either* the receiver or the argument
            is masked, so an invalid argument never yields a valid plain result.
            The argument's string-ness is not gated here: a ``StringLiteral``
            argument isn't recognized by ``isinstance`` inside a ``BoundFunction``
            template, and the lowering handles the operand kinds.
            """
            if len(args) == 1 and not kws:
                result_ty = (
                    MaskedType(retty)
                    if masked or _is_masked_string(args[0])
                    else retty
                )
                return nb_signature(result_ty, args[0], recvr=self.this)
            return None

    def resolve(self, mod):
        return types.BoundFunction(_MethodTemplate, recvr)

    return resolve


def _make_strip_attr(attrname: str, masked: bool) -> object:
    """Build a ``resolve_<strip>`` for an optional-arg method returning a string.

    Parameters
    ----------
    attrname : str
        Method name (``"strip"``/``"lstrip"``/``"rstrip"``).
    masked : bool
        Whether the receiver is ``Masked(mlir_string)`` (wraps the result).

    Returns
    -------
    callable
        A ``resolve_`` function for the attribute template.
    """
    recvr = _masked_string if masked else mlir_string

    class _StripTemplate(AbstractTemplate):
        key = f"MLIRString.{attrname}.{'m' if masked else 's'}"

        def generic(self, args, kws):
            """Resolve ``s.strip()`` / ``s.strip(chars)``.

            Zero args (whitespace mode) or one string arg (chars set); the
            result is ``Masked(mlir_string)`` when the receiver or the argument
            is masked, else ``mlir_string``.
            """
            if kws or len(args) > 1:
                return None
            arg_masked = len(args) == 1 and _is_masked_string(args[0])
            result_ty = (
                MaskedType(mlir_string)
                if masked or arg_masked
                else mlir_string
            )
            if len(args) == 0:
                return nb_signature(result_ty, recvr=self.this)
            return nb_signature(result_ty, args[0], recvr=self.this)

    def resolve(self, mod):
        return types.BoundFunction(_StripTemplate, recvr)

    return resolve


def _make_replace_attr(masked: bool) -> object:
    """Build ``resolve_replace`` for ``s.replace(old, new)`` -> string.

    Parameters
    ----------
    masked : bool
        Whether the receiver is ``Masked(mlir_string)`` (wraps the result).

    Returns
    -------
    callable
        A ``resolve_`` function for the attribute template.
    """
    recvr = _masked_string if masked else mlir_string

    class _ReplaceTemplate(AbstractTemplate):
        key = f"MLIRString.replace.{'m' if masked else 's'}"

        def generic(self, args, kws):
            """Resolve ``s.replace(old, new)``.

            Both ``old`` and ``new`` are string operands; the result is
            ``Masked(mlir_string)`` when the receiver or either argument is
            masked, else ``mlir_string``.
            """
            if len(args) != 2 or kws:
                return None
            is_masked = (
                masked
                or _is_masked_string(args[0])
                or _is_masked_string(args[1])
            )
            result_ty = MaskedType(mlir_string) if is_masked else mlir_string
            return nb_signature(result_ty, args[0], args[1], recvr=self.this)

    def resolve(self, mod):
        return types.BoundFunction(_ReplaceTemplate, recvr)

    return resolve


def _make_case_attr(attrname: str, masked: bool) -> object:
    """Build a ``resolve_<upper/lower>`` for a no-arg method returning a string.

    Parameters
    ----------
    attrname : str
        Method name (``"upper"`` or ``"lower"``).
    masked : bool
        Whether the receiver is ``Masked(mlir_string)`` (wraps the result).

    Returns
    -------
    callable
        A ``resolve_`` function for the attribute template.
    """
    recvr = _masked_string if masked else mlir_string
    result_ty = MaskedType(mlir_string) if masked else mlir_string

    class _CaseTemplate(AbstractTemplate):
        key = f"MLIRString.{attrname}.{'m' if masked else 's'}"

        def generic(self, args, kws):
            """Resolve ``s.upper()`` / ``s.lower()`` -> (masked) mlir_string."""
            if not args and not kws:
                return nb_signature(result_ty, recvr=self.this)
            return None

    def resolve(self, mod):
        return types.BoundFunction(_CaseTemplate, recvr)

    return resolve


@typing_registry.register_attr
class MLIRStringAttrs(AttributeTemplate):
    """Attribute typing for ``mlir_string`` methods."""

    key = mlir_string


@typing_registry.register_attr
class MaskedMLIRStringAttrs(AttributeTemplate):
    """Attribute typing for ``Masked(mlir_string)``.

    An instance-keyed attribute template shadows the class-keyed
    :class:`MaskedTypeAttrs`, and numba resolves ``resolve_*`` only from the
    template's own class, so ``.value``/``.valid`` are redefined here alongside
    the string methods.
    """

    key = _masked_string

    def resolve_value(self, typ: MaskedType) -> types.Type:
        """Resolve ``Masked(mlir_string).value``.

        Parameters
        ----------
        typ : MaskedType
            The ``Masked(mlir_string)`` receiver type.

        Returns
        -------
        types.Type
            The wrapped value type (``mlir_string``).
        """
        return typ.value_type

    def resolve_valid(self, typ: MaskedType) -> types.Type:
        """Resolve ``Masked(mlir_string).valid``.

        Parameters
        ----------
        typ : MaskedType
            The ``Masked(mlir_string)`` receiver type.

        Returns
        -------
        types.Type
            ``boolean``.
        """
        return types.boolean


for _name in _BOOL_METHODS:
    setattr(
        MLIRStringAttrs,
        f"resolve_{_name}",
        _make_method_attr(_name, types.boolean, masked=False),
    )
    setattr(
        MaskedMLIRStringAttrs,
        f"resolve_{_name}",
        _make_method_attr(_name, types.boolean, masked=True),
    )
for _name in _INT_METHODS:
    setattr(
        MLIRStringAttrs,
        f"resolve_{_name}",
        _make_method_attr(_name, size_type, masked=False),
    )
    setattr(
        MaskedMLIRStringAttrs,
        f"resolve_{_name}",
        _make_method_attr(_name, size_type, masked=True),
    )
for _name in _IS_METHODS:
    setattr(
        MLIRStringAttrs, f"resolve_{_name}", _make_is_attr(_name, masked=False)
    )
    setattr(
        MaskedMLIRStringAttrs,
        f"resolve_{_name}",
        _make_is_attr(_name, masked=True),
    )
for _name in _STRIP_METHODS:
    setattr(
        MLIRStringAttrs,
        f"resolve_{_name}",
        _make_strip_attr(_name, masked=False),
    )
    setattr(
        MaskedMLIRStringAttrs,
        f"resolve_{_name}",
        _make_strip_attr(_name, masked=True),
    )
setattr(MLIRStringAttrs, "resolve_replace", _make_replace_attr(masked=False))
setattr(
    MaskedMLIRStringAttrs, "resolve_replace", _make_replace_attr(masked=True)
)
for _name in _CASE_METHODS:
    setattr(
        MLIRStringAttrs,
        f"resolve_{_name}",
        _make_case_attr(_name, masked=False),
    )
    setattr(
        MaskedMLIRStringAttrs,
        f"resolve_{_name}",
        _make_case_attr(_name, masked=True),
    )


class ConcatMLIRStringTemplate(AbstractTemplate):
    """``a + b`` (``operator.add``) over (masked) strings.

    Produces a newly allocated ``mlir_string`` (``Masked(mlir_string)`` when
    either operand is masked, with validity the AND of the operand bits). At
    least one operand must be a real ``mlir_string``; two literals are not
    concatenated here.
    """

    key = operator.add

    def generic(
        self, args: tuple[types.Type, ...], kws: dict
    ) -> Signature | None:
        """Resolve ``a + b`` for string operands.

        Parameters
        ----------
        args : tuple of types.Type
            ``(lhs, rhs)`` types.
        kws : dict
            Keyword argument types (must be empty).

        Returns
        -------
        Signature or None
            ``mlir_string`` (all-plain) or ``Masked(mlir_string)`` (any masked),
            else ``None``.
        """
        if len(args) != 2 or kws:
            return None
        a, b = args
        if not (_is_string_arg(a) and _is_string_arg(b)):
            return None
        if _is_masked_string(a) or _is_masked_string(b):
            return nb_signature(MaskedType(mlir_string), a, b)
        if isinstance(a, MLIRStringType) or isinstance(b, MLIRStringType):
            return nb_signature(mlir_string, a, b)
        return None


class GetitemMLIRStringTemplate(AbstractTemplate):
    """``s[i]``/``s[a:b]`` (``operator.getitem``) over (masked) strings."""

    key = operator.getitem

    def generic(
        self, args: tuple[types.Type, ...], kws: dict
    ) -> Signature | None:
        """Resolve ``s[i]`` (integer index) or ``s[a:b]`` (2-element slice).

        Parameters
        ----------
        args : tuple of types.Type
            ``(string, index_or_slice)`` types.
        kws : dict
            Keyword argument types (must be empty).

        Returns
        -------
        Signature or None
            ``mlir_string`` (plain receiver) or ``Masked(mlir_string)`` (masked
            receiver). Strided slices (``s[a:b:c]``) are not supported.
        """
        if len(args) != 2 or kws:
            return None
        a, b = args
        if not (isinstance(b, types.Integer) or b == slice2_type):
            return None
        if isinstance(a, MLIRStringType):
            return nb_signature(mlir_string, a, b)
        if _is_masked_string(a):
            return nb_signature(MaskedType(mlir_string), a, b)
        return None


class ContainsMLIRStringTemplate(AbstractTemplate):
    """``item in container`` (``operator.contains``) over (masked) strings."""

    key = operator.contains

    def generic(
        self, args: tuple[types.Type, ...], kws: dict
    ) -> Signature | None:
        """Resolve ``operator.contains`` for string operands.

        Parameters
        ----------
        args : tuple of types.Type
            ``(container, item)`` types.
        kws : dict
            Keyword argument types (must be empty).

        Returns
        -------
        Signature or None
            ``boolean`` (all-plain) or ``Masked(boolean)`` (any masked), else
            ``None``.
        """
        if len(args) != 2 or kws:
            return None
        a, b = args
        if not (_is_string_arg(a) and _is_string_arg(b)):
            return None
        if _is_masked_string(a) or _is_masked_string(b):
            return nb_signature(MaskedType(types.boolean), a, b)
        if isinstance(a, MLIRStringType) or isinstance(b, MLIRStringType):
            return nb_signature(types.boolean, a, b)
        return None


def _lower_len(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``len(mlir_string)``: count UTF-8 characters, returned as ``int32``."""
    view = _impl._mlir_string_to_view(builder.load_var(args[0]))
    builder.store_var(target, _impl._lower_len(view))


def _lower_masked_len(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``len(Masked(mlir_string))``: character count packed with the operand's
    validity bit (``Masked(int32)``).

    The payload is scanned unconditionally; this is safe because null rows carry
    ``nbytes == 0`` (the marshaller leaves a null ``data`` pointer with zero
    length), so the count loop never dereferences ``data`` for a null row. The
    resulting count is discarded anyway when ``m_valid`` is false.
    """
    m = builder.load_var(args[0])
    st = llvm.StructType(m.type)
    ms_val, m_valid = _extract_masked_value_valid(m, st.body[0], st.body[1])
    count = _impl._lower_len(_impl._mlir_string_to_view(ms_val))
    target_type = builder.get_numba_type(target.name)
    packed = _pack_masked(builder, target_type, count, m_valid)
    builder.store_var(target, packed)


def _literal_to_view(builder: MLIRLower, literal_var: Var) -> ir.Value:
    """Materialize a ``StringLiteral`` as a view ``{ptr, i32 nbytes, i32 len}``.

    ``builder.load_var`` yields numba-cuda-mlir's materialized unicode struct
    (``{ptr data, i64 length, ...}``); field 0 is the byte-buffer pointer. Only
    ASCII literals are currently supported: for ASCII that buffer is
    byte-identical to UTF-8, so it compares correctly against ``mlir_string``
    (which stores UTF-8). Non-ASCII string literals are presently rejected
    upstream by numba-cuda-mlir's string-constant materialization, so no explicit
    guard is added here.
    """
    literal_value = builder.get_numba_type(literal_var.name).literal_value
    data_struct = builder.load_var(literal_var)
    ptr_ty = llvm.PointerType.get()
    i32 = ir.IntegerType.get_signless(32)
    view_ty = llvm.StructType.get_literal([ptr_ty, i32, i32])
    val = llvm.UndefOp(view_ty)
    val = llvm.insertvalue(
        container=val,
        value=llvm.extractvalue(ptr_ty, data_struct, [0]),
        position=ir.DenseI64ArrayAttr.get([0]),
    )
    val = llvm.insertvalue(
        container=val,
        value=arith.constant(i32, len(literal_value.encode("utf-8"))),
        position=ir.DenseI64ArrayAttr.get([1]),
    )
    return llvm.insertvalue(
        container=val,
        value=arith.constant(i32, len(literal_value)),
        position=ir.DenseI64ArrayAttr.get([2]),
    )


def _view_and_valid(
    builder: MLIRLower, var: Var, true_val: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """``(view, valid)`` for a string operand var (plain, literal or masked).

    Non-masked operands report validity ``true_val``; a ``Masked(mlir_string)``
    reports its stored validity bit.
    """
    ty = builder.get_numba_type(var.name)
    if isinstance(ty, types.StringLiteral):
        return _literal_to_view(builder, var), true_val
    val = builder.load_var(var)
    if _is_masked_string(ty):
        st = llvm.StructType(val.type)
        ms_val, valid = _extract_masked_value_valid(
            val, st.body[0], st.body[1]
        )
        return _impl._mlir_string_to_view(ms_val), valid
    return _impl._mlir_string_to_view(val), true_val


def _store_maybe_masked(
    builder: MLIRLower, target: Var, result: ir.Value, valid: ir.Value
) -> None:
    """Store ``result`` at ``target``, packing a ``Masked`` value if required."""
    target_type = builder.get_numba_type(target.name)
    if isinstance(target_type, MaskedType):
        builder.store_var(
            target, _pack_masked(builder, target_type, result, valid)
        )
    else:
        builder.store_var(target, result)


def _make_lower_cmpop(predicate: arith.CmpIPredicate) -> object:
    """Build a comparison lowering for the given ``cmpi`` predicate.

    The lowering handles plain, literal and masked operands uniformly and packs
    a ``Masked`` result when the target is masked.

    Parameters
    ----------
    predicate : arith.CmpIPredicate
        Predicate applied to the signed compare result against zero.

    Returns
    -------
    callable
        A lowering ``(builder, target, args, kwargs) -> None``.
    """

    def _lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        lhs, vl = _view_and_valid(builder, args[0], true_val)
        rhs, vr = _view_and_valid(builder, args[1], true_val)
        zero = arith.constant(ir.IntegerType.get_signless(32), 0)
        result = arith.cmpi(predicate, _impl._lower_compare(lhs, rhs), zero)
        _store_maybe_masked(builder, target, result, arith.andi(vl, vr))

    return _lower


def _make_lower_binary(impl_fn: object) -> object:
    """Build the ``lower_getattr`` for a one-string-arg method (startswith/endswith).

    The returned getattr defers to a method lowering that handles plain, literal
    and masked operands uniformly and packs a ``Masked`` result when required.
    """

    def _impl_lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        recv, vr = _view_and_valid(builder, args[0], true_val)
        other, vo = _view_and_valid(builder, args[1], true_val)
        result = impl_fn(recv, other)
        _store_maybe_masked(builder, target, result, arith.andi(vr, vo))

    def _getattr(context, builder, target, value, attr=None):
        builder.store_var(target, DeferredMethodCall(value, _impl_lower))

    return _getattr


_CHAR_FLAGS_TABLE_SYM = "__cudf_char_flags_table"
_CHAR_CASES_TABLE_SYM = "__cudf_char_cases_table"
_CHAR_SPECIAL_TABLE_SYM = "__cudf_char_special_table"

_UNICODE_TABLE_GLOBALS = (
    (_CHAR_FLAGS_TABLE_SYM.encode("ascii"), get_character_flags_table_ptr),
    (_CHAR_CASES_TABLE_SYM.encode("ascii"), get_character_cases_table),
    (_CHAR_SPECIAL_TABLE_SYM.encode("ascii"), get_special_case_mapping_table),
)


def cudf_unicode_tables_setup_callback(loaded_module) -> None:
    """Populate libcudf Unicode table pointer globals in a loaded CUlibrary.

    Invoked by ``MLIRDispatcher`` post-load hooks so compiled CUBINs never bake
    process-local device pointers and remain portable across processes.

    Parameters
    ----------
    loaded_module : Any
        Loaded CUDA library wrapper exposing a ``handle`` attribute.
    """
    lib = loaded_module.handle
    for sym_name, getter in _UNICODE_TABLE_GLOBALS:
        err, dptr, _ = _cuda_drv.cuLibraryGetGlobal(lib, sym_name)
        if err == _cuda_drv.CUresult.CUDA_SUCCESS:
            val = ctypes.c_uint64(int(getter()))
            (copy_err,) = _cuda_drv.cuMemcpyHtoD(
                dptr, ctypes.addressof(val), ctypes.sizeof(val)
            )
            if copy_err != _cuda_drv.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemcpyHtoD failed for {sym_name!r}: {copy_err}"
                )


def _table_ptr_global(gpu_module, sym_name: str) -> ir.Value:
    """Load a libcudf device-table pointer from an externally initialized global."""
    i64 = ir.IntegerType.get_signless(64)
    symtab = ir.SymbolTable(gpu_module)
    if sym_name not in symtab:
        body = gpu_module.regions[0].blocks[0]
        with ir.InsertionPoint.at_block_begin(body):
            llvm.GlobalOp(
                i64,
                sym_name,
                ir.Attribute.parse("#llvm.linkage<external>"),
                addr_space=1,
                externally_initialized=True,
                value=ir.IntegerAttr.get(i64, 0),
                alignment=8,
            )
    ptr_g = llvm.AddressOfOp(llvm.PointerType.get(1), sym_name).result
    val_i64 = llvm.LoadOp(i64, ptr_g).result
    return llvm.inttoptr(llvm.PointerType.get(), val_i64)


def _flags_table_ptr(gpu_module) -> ir.Value:
    return _table_ptr_global(gpu_module, _CHAR_FLAGS_TABLE_SYM)


def _cases_table_ptr(gpu_module) -> ir.Value:
    return _table_ptr_global(gpu_module, _CHAR_CASES_TABLE_SYM)


def _special_table_ptr(gpu_module) -> ir.Value:
    return _table_ptr_global(gpu_module, _CHAR_SPECIAL_TABLE_SYM)


def _make_lower_is(impl_fn: object) -> object:
    """Build the ``lower_getattr`` for a no-arg predicate method (isalpha ...)."""

    def _impl_lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        view, valid = _view_and_valid(builder, args[0], true_val)
        result = impl_fn(view, _flags_table_ptr(builder.mlir_gpu_module))
        _store_maybe_masked(builder, target, result, valid)

    def _getattr(context, builder, target, value, attr=None):
        builder.store_var(target, DeferredMethodCall(value, _impl_lower))

    return _getattr


def _make_lower_strip(impl_fn: object) -> object:
    """Build the ``lower_getattr`` for a strip method (optional chars arg).

    With no argument the strip set is empty (whitespace mode); with one string
    argument the argument supplies the strip set. A ``Masked`` result is packed
    when the receiver or the argument is masked.
    """

    def _impl_lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        recv, vr = _view_and_valid(builder, args[0], true_val)
        if len(args) == 2:
            strip_view, vo = _view_and_valid(builder, args[1], true_val)
            valid = arith.andi(vr, vo)
        else:
            strip_view = _impl._empty_view()
            valid = vr
        result = impl_fn(builder.mlir_gpu_module, recv, strip_view)
        _store_maybe_masked(builder, target, result, valid)

    def _getattr(context, builder, target, value, attr=None):
        builder.store_var(target, DeferredMethodCall(value, _impl_lower))

    return _getattr


def _make_lower_replace() -> object:
    """Build the ``lower_getattr`` for ``s.replace(old, new)``.

    Packs a ``Masked`` result when the receiver or either argument is masked;
    validity is the AND of the three operand validity bits.
    """

    def _impl_lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        src, vs = _view_and_valid(builder, args[0], true_val)
        old, vo = _view_and_valid(builder, args[1], true_val)
        new, vn = _view_and_valid(builder, args[2], true_val)
        result = _impl.lower_replace(builder.mlir_gpu_module, src, old, new)
        _store_maybe_masked(
            builder, target, result, arith.andi(arith.andi(vs, vo), vn)
        )

    def _getattr(context, builder, target, value, attr=None):
        builder.store_var(target, DeferredMethodCall(value, _impl_lower))

    return _getattr


def _make_lower_case(impl_fn: object) -> object:
    """Build the ``lower_getattr`` for ``s.upper()`` / ``s.lower()``.

    Passes the flags, cases, and special-case device-table pointers through to
    the case-conversion impl; packs a ``Masked`` result when the receiver is
    masked.
    """

    def _impl_lower(builder, target, args, kwargs):
        valid_ty = builder.get_mlir_type(types.boolean)
        true_val = arith.constant(valid_ty, 1)
        view, valid = _view_and_valid(builder, args[0], true_val)
        result = impl_fn(
            builder.mlir_gpu_module,
            view,
            _flags_table_ptr(builder.mlir_gpu_module),
            _cases_table_ptr(builder.mlir_gpu_module),
            _special_table_ptr(builder.mlir_gpu_module),
        )
        _store_maybe_masked(builder, target, result, valid)

    def _getattr(context, builder, target, value, attr=None):
        builder.store_var(target, DeferredMethodCall(value, _impl_lower))

    return _getattr


def _lower_contains_op(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``item in container`` -> ``boolean`` / ``Masked(boolean)``."""
    valid_ty = builder.get_mlir_type(types.boolean)
    true_val = arith.constant(valid_ty, 1)
    container, vc = _view_and_valid(builder, args[0], true_val)
    item, vi = _view_and_valid(builder, args[1], true_val)
    result = _impl._lower_contains(container, item)
    _store_maybe_masked(builder, target, result, arith.andi(vc, vi))


def _lower_concat_op(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``a + b`` -> newly allocated ``mlir_string`` / ``Masked(mlir_string)``.

    The result buffer is allocated via NRT (see
    :func:`string_lowering_impl.lower_concat`); numba's reference counting then
    owns and eventually frees it.
    """
    valid_ty = builder.get_mlir_type(types.boolean)
    true_val = arith.constant(valid_ty, 1)
    lhs, vl = _view_and_valid(builder, args[0], true_val)
    rhs, vr = _view_and_valid(builder, args[1], true_val)
    result = _impl.lower_concat(builder.mlir_gpu_module, lhs, rhs)
    _store_maybe_masked(builder, target, result, arith.andi(vl, vr))


class NRTDecrefMLIRStringTemplate(AbstractTemplate):
    """``NRT_decref(mlir_string)`` -> ``void`` (release one reference)."""

    key = NRT_decref

    def generic(
        self, args: tuple[types.Type, ...], kws: dict
    ) -> Signature | None:
        """Resolve ``NRT_decref(mlir_string)``.

        Parameters
        ----------
        args : tuple of types.Type
            A single ``mlir_string`` argument.
        kws : dict
            Keyword argument types (must be empty).

        Returns
        -------
        Signature or None
            ``void(mlir_string)``, else ``None``.
        """
        if len(args) == 1 and not kws and isinstance(args[0], MLIRStringType):
            return nb_signature(types.void, mlir_string)
        return None


def _lower_nrt_decref(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``NRT_decref(s)``: drop one reference on ``s``'s ``MemInfo``.

    When the count reaches zero the varsize destructor frees the buffer (a
    no-op under the arena allocator).
    """
    ms_val = builder.load_var(args[0])
    ptr_ty = llvm.PointerType.get()
    meminfo = llvm.extractvalue(ptr_ty, ms_val, [0])
    decref_ty = ir.FunctionType.get([ptr_ty], [])
    callee = get_or_insert_function(
        "NRT_decref", decref_ty, builder.mlir_gpu_module
    )
    func.call(result=[], callee=callee.name.value, operands_=[meminfo])


def _lower_getitem_int_op(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``s[i]`` -> single-character ``mlir_string`` / ``Masked(mlir_string)``.

    Validity comes from the receiver only (the integer index is always valid).
    """
    valid_ty = builder.get_mlir_type(types.boolean)
    true_val = arith.constant(valid_ty, 1)
    view, valid = _view_and_valid(builder, args[0], true_val)
    # Preserve the index's signedness when widening to i64: an unsigned index
    # must be zero-extended, not sign-extended, so large unsigned values are
    # not reinterpreted as negative.
    idx_ty = builder.get_numba_type(args[1].name)
    idx_signed = getattr(idx_ty, "signed", True)
    idx_i64 = convert(
        builder.load_var(args[1]),
        ir.IntegerType.get_signless(64),
        signed=idx_signed,
    )
    result = _impl.lower_getitem_int(builder.mlir_gpu_module, view, idx_i64)
    _store_maybe_masked(builder, target, result, valid)


def _lower_getitem_slice_op(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``s[a:b]`` -> substring ``mlir_string`` / ``Masked(mlir_string)``.

    Extracts the slice's ``start``/``stop`` (``index`` type) and casts them to
    ``i64``; validity comes from the receiver only.
    """
    valid_ty = builder.get_mlir_type(types.boolean)
    true_val = arith.constant(valid_ty, 1)
    view, valid = _view_and_valid(builder, args[0], true_val)
    slice_val = builder.load_var(args[1])
    i64 = ir.IntegerType.get_signless(64)
    start = arith.index_cast(i64, slice_val.start)
    stop = arith.index_cast(i64, slice_val.stop)
    result = _impl.lower_getitem_slice(
        builder.mlir_gpu_module, view, start, stop
    )
    _store_maybe_masked(builder, target, result, valid)


def _lower_setitem_cpointer_mlir_string(
    builder: MLIRLower, target: Var, args: list[Var], kwargs: list
) -> None:
    """``out[i] = s`` for ``out: CPointer(mlir_string)``, ``s: mlir_string``.

    Stores the value struct into the output array and increfs its ``MemInfo``,
    so the produced string survives past the kernel (the numba-inserted decref
    of the local at scope exit would otherwise free it). This is how a
    string-returning UDF marshals its result into the output buffer.
    """
    ptr, idx, val = (builder.load_var(a) for a in args)
    ptr_ty = llvm.PointerType.get()
    ms_ty = builder.get_mlir_type(mlir_string)
    idx_i64 = convert(idx, ir.IntegerType.get_signless(64))
    elem_ptr = llvm.getelementptr(
        ptr_ty, ptr, [idx_i64], [GEP_DYNAMIC_INDEX], ms_ty, None
    )
    llvm.store(value=val, addr=elem_ptr)
    meminfo = llvm.extractvalue(ptr_ty, val, [0])
    incref_ty = ir.FunctionType.get([ptr_ty], [])
    callee = get_or_insert_function(
        "NRT_incref", incref_ty, builder.mlir_gpu_module
    )
    func.call(result=[], callee=callee.name.value, operands_=[meminfo])


def _register() -> None:
    """Register string op typing and lowering with ``numba_cuda_mlir``."""
    typing_registry.register_global(len)(LenMLIRStringTemplate)
    lowering_registry.lower(len, mlir_string)(_lower_len)
    lowering_registry.lower(len, MaskedType)(_lower_masked_len)

    for cmp_op, predicate in _CMPOP_PREDICATES.items():
        typing_registry.register_global(cmp_op)(_make_cmpop_template(cmp_op))
        impl = _make_lower_cmpop(predicate)
        for lhs_ty, rhs_ty in _STR_COMBOS:
            lowering_registry.lower(cmp_op, lhs_ty, rhs_ty)(impl)

    # ``in`` (substring membership)
    typing_registry.register_global(operator.contains)(
        ContainsMLIRStringTemplate
    )
    for lhs_ty, rhs_ty in _STR_COMBOS:
        lowering_registry.lower(operator.contains, lhs_ty, rhs_ty)(
            _lower_contains_op
        )

    # ``+`` (concatenation): the first string-producing op, allocates via NRT
    typing_registry.register_global(operator.add)(ConcatMLIRStringTemplate)
    for lhs_ty, rhs_ty in _STR_COMBOS:
        lowering_registry.lower(operator.add, lhs_ty, rhs_ty)(_lower_concat_op)

    # ``s[i]`` (integer index) -> single-character (masked) mlir_string
    typing_registry.register_global(operator.getitem)(
        GetitemMLIRStringTemplate
    )
    lowering_registry.lower(operator.getitem, mlir_string, types.Integer)(
        _lower_getitem_int_op
    )
    lowering_registry.lower(operator.getitem, _masked_string, types.Integer)(
        _lower_getitem_int_op
    )
    lowering_registry.lower(operator.getitem, mlir_string, slice2_type)(
        _lower_getitem_slice_op
    )
    lowering_registry.lower(operator.getitem, _masked_string, slice2_type)(
        _lower_getitem_slice_op
    )

    # ``out[i] = s`` marshalling a produced string into an output array
    lowering_registry.lower(
        operator.setitem,
        types.CPointer(mlir_string),
        types.Integer,
        types.Any,
    )(_lower_setitem_cpointer_mlir_string)

    # ``NRT_decref(s)`` for the teardown/freeing kernel
    typing_registry.register_global(NRT_decref)(NRTDecrefMLIRStringTemplate)
    lowering_registry.lower(NRT_decref, mlir_string)(_lower_nrt_decref)

    # one-string-arg methods on mlir_string and Masked(mlir_string):
    # startswith/endswith (-> bool) and find/rfind/count (-> int32)
    for name, impl_fn in {**_BOOL_METHODS, **_INT_METHODS}.items():
        getattr_fn = _make_lower_binary(impl_fn)
        lowering_registry.lower_getattr(mlir_string, name)(getattr_fn)
        lowering_registry.lower_getattr(_masked_string, name)(getattr_fn)

    # no-arg character-class predicates (isalpha ...) -> bool / Masked(bool)
    for name, impl_fn in _IS_METHODS.items():
        getattr_fn = _make_lower_is(impl_fn)
        lowering_registry.lower_getattr(mlir_string, name)(getattr_fn)
        lowering_registry.lower_getattr(_masked_string, name)(getattr_fn)

    # strip/lstrip/rstrip (optional chars arg) -> (masked) mlir_string
    for name, strip_impl in _STRIP_METHODS.items():
        strip_getattr = _make_lower_strip(strip_impl)
        lowering_registry.lower_getattr(mlir_string, name)(strip_getattr)
        lowering_registry.lower_getattr(_masked_string, name)(strip_getattr)

    # replace(old, new) -> (masked) mlir_string
    replace_getattr = _make_lower_replace()
    lowering_registry.lower_getattr(mlir_string, "replace")(replace_getattr)
    lowering_registry.lower_getattr(_masked_string, "replace")(replace_getattr)

    # upper/lower (no arg) -> (masked) mlir_string
    for name, case_impl in _CASE_METHODS.items():
        case_getattr = _make_lower_case(case_impl)
        lowering_registry.lower_getattr(mlir_string, name)(case_getattr)
        lowering_registry.lower_getattr(_masked_string, name)(case_getattr)


_register()
