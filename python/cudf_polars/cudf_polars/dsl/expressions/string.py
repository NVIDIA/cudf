# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# TODO: Document StringFunction to remove noqa
# ruff: noqa: D101
"""DSL nodes for string operations."""

from __future__ import annotations

import functools
import re
import string
from datetime import datetime
from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar, cast

from polars import Struct as pl_Struct  # noqa: TC002 (used in runtime cast())
from polars.exceptions import ComputeError, InvalidOperationError

import pylibcudf as plc

from cudf_polars.containers import Column
from cudf_polars.containers.column import with_mask_from
from cudf_polars.dsl.expressions.base import ExecutionContext, Expr
from cudf_polars.dsl.expressions.literal import Literal, LiteralColumn
from cudf_polars.dsl.utils.reshape import broadcast
from cudf_polars.utils.dtypes import make_all_null_column, make_empty_column

if TYPE_CHECKING:
    from typing import Self

    from polars import _plr as polars

    from rmm.pylibrmm.stream import Stream

    from cudf_polars.containers import DataFrame, DataType

__all__ = ["StringFunction"]

JsonDecodeType = list[tuple[str, plc.DataType, "JsonDecodeType"]]


def _has_unsupported_extract_all_syntax(pattern: str) -> bool:
    """Return True if *pattern* uses regex syntax unsupported by libcudf findall."""
    if "\x00" in pattern:
        return True
    in_class = False
    class_start = False
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 < n:
                nxt = pattern[i + 1]
                # \b/\B can match empty without matching ""; \Z and octal escapes
                # are rejected by Rust regex; \N/\U/\u/\v/\x are unsupported or
                # misparsed in libcudf.
                if nxt in ("b", "B", "Z", "N", "U", "u", "v", "x") or "0" <= nxt <= "7":
                    return True
            i += 2
            class_start = False
            continue
        if in_class:
            if ch == "]" and not class_start:
                in_class = False
            elif ch == "[" or (
                ch in ("&", "-", "~", "|") and i + 1 < n and pattern[i + 1] == ch
            ):
                # Rust nested/POSIX character classes and set operators (also
                # avoids Python re FutureWarning without mutating global filters).
                return True
            elif ch == "-" and not class_start and i + 1 < n and pattern[i + 1] == "\\":
                # libcudf build_cclass does not decode escapes on range RHS.
                return True
            else:
                class_start = False
        elif ch == "[":
            in_class = True
            class_start = True
            if i + 1 < n and pattern[i + 1] == "^":
                i += 1
        elif ch == "$":
            # libcudf non-multiline '$' also matches before a trailing '\n'.
            return True
        i += 1
    return False


def _dtypes_for_json_decode(dtype: DataType) -> JsonDecodeType:
    """Get the dtypes for json decode."""
    # Type checker doesn't narrow polars_type through dtype.id() check
    if dtype.id() == plc.TypeId.STRUCT:
        return [
            (field.name, child.plc_type, _dtypes_for_json_decode(child))
            for field, child in zip(
                cast("pl_Struct", dtype.polars_type).fields,
                dtype.children,
                strict=True,
            )
        ]
    else:
        return []


class StringFunction(Expr):
    class Name(IntEnum):
        """Internal and picklable representation of polars' `StringFunction`."""

        Base64Decode = auto()
        Base64Encode = auto()
        ConcatHorizontal = auto()
        ConcatVertical = auto()
        Contains = auto()
        ContainsAny = auto()
        CountMatches = auto()
        EndsWith = auto()
        EscapeRegex = auto()
        Extract = auto()
        ExtractAll = auto()
        ExtractGroups = auto()
        ExtractMany = auto()
        Find = auto()
        FindMany = auto()
        Format = auto()
        Head = auto()
        HexDecode = auto()
        HexEncode = auto()
        JsonDecode = auto()
        JsonPathMatch = auto()
        LenBytes = auto()
        LenChars = auto()
        Lowercase = auto()
        Normalize = auto()
        PadEnd = auto()
        PadStart = auto()
        Replace = auto()
        ReplaceMany = auto()
        Reverse = auto()
        Slice = auto()
        Split = auto()
        SplitExact = auto()
        SplitN = auto()
        SplitRegex = auto()
        StartsWith = auto()
        StripChars = auto()
        StripCharsEnd = auto()
        StripCharsStart = auto()
        StripPrefix = auto()
        StripSuffix = auto()
        Strptime = auto()
        Tail = auto()
        Titlecase = auto()
        ToDecimal = auto()
        ToInteger = auto()
        Uppercase = auto()
        ZFill = auto()

        @classmethod
        def from_polars(cls, obj: polars._expr_nodes.StringFunction) -> Self:
            """Convert from polars' `StringFunction`."""
            try:
                function, name = str(obj).split(".", maxsplit=1)
            except ValueError:
                # Failed to unpack string
                function = None
            if function != "StringFunction":
                raise ValueError("StringFunction required")
            return getattr(cls, name)

    _valid_ops: ClassVar[set[Name]] = {
        Name.ConcatHorizontal,
        Name.ConcatVertical,
        Name.ContainsAny,
        Name.Contains,
        Name.CountMatches,
        Name.EndsWith,
        Name.EscapeRegex,
        Name.Extract,
        Name.ExtractAll,
        Name.ExtractGroups,
        Name.Find,
        Name.Head,
        Name.JsonDecode,
        Name.JsonPathMatch,
        Name.LenBytes,
        Name.LenChars,
        Name.Lowercase,
        Name.PadEnd,
        Name.PadStart,
        Name.Replace,
        Name.ReplaceMany,
        Name.Slice,
        Name.SplitN,
        Name.SplitExact,
        Name.SplitRegex,
        Name.Strptime,
        Name.StartsWith,
        Name.StripChars,
        Name.StripCharsStart,
        Name.StripCharsEnd,
        Name.StripPrefix,
        Name.StripSuffix,
        Name.ToDecimal,
        Name.ToInteger,
        Name.Uppercase,
        Name.Reverse,
        Name.Tail,
        Name.Titlecase,
        Name.ZFill,
    }
    # Regex meta characters escaped by ``str.escape_regex`` (matching polars'
    # ``regex_syntax::escape``). Each matched character is prefixed with a
    # backslash via a back-reference replacement template.
    _ESCAPE_REGEX_PATTERN: ClassVar[str] = r"([#$&()*+\-.?\[\\\]\^{|}~])"
    _ESCAPE_REGEX_REPLACEMENT: ClassVar[str] = r"\\1"
    # strptime format specifiers that libcudf parses the same way as polars.
    # libcudf does not support some other specifiers, such as %b, %.f and %T.
    # Others parse differently in libcudf. %f reads the digits as a fraction
    # of a second, but polars reads them as nanoseconds. libcudf ignores %j,
    # reads year 69 as 1969 instead of 2069 for %y, and fails on a "+05:45"
    # offset for %z.
    _STRPTIME_SUPPORTED_SPECIFIERS: ClassVar[frozenset[str]] = frozenset("YmdHMSIp")
    __slots__ = ("_empty_regex", "_invalid_regex", "_regex_program", "name", "options")
    _non_child = ("dtype", "name", "options")

    def __init__(
        self,
        dtype: DataType,
        name: StringFunction.Name,
        options: tuple[Any, ...],
        *children: Expr,
    ) -> None:
        self.dtype = dtype
        self.options = options
        self.name = name
        self.children = children
        self.is_pointwise = self.name != StringFunction.Name.ConcatVertical
        self._empty_regex = False
        self._invalid_regex = False
        self._validate_input()

    def _validate_input(self) -> None:
        if self.name not in self._valid_ops:
            raise NotImplementedError(f"String function {self.name!r}")
        if self.name is StringFunction.Name.CountMatches:
            (literal,) = self.options
            literal_expr = self.children[1]
            assert isinstance(literal_expr, Literal)
            pattern = literal_expr.value
            if literal:
                # libcudf has no literal count; escape the pattern so the
                # regex engine matches it verbatim.
                pattern = re.escape(pattern)
            self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.Contains:
            literal, strict = self.options
            if not literal:
                if not isinstance(self.children[1], Literal):
                    raise NotImplementedError(
                        "Regex contains only supports a scalar pattern"
                    )
                pattern = self.children[1].value
                if pattern == "":
                    self._empty_regex = True
                elif strict:
                    self._regex_program = self._create_regex_program(pattern)
                else:
                    try:
                        re.compile(pattern)
                    except re.error:
                        self._invalid_regex = True
                    else:
                        self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.EscapeRegex:
            self._regex_program = self._create_regex_program(self._ESCAPE_REGEX_PATTERN)
        elif self.name is StringFunction.Name.Extract:
            (group_index,) = self.options
            literal_expr = self.children[1]
            assert isinstance(literal_expr, Literal)
            pattern = literal_expr.value
            if group_index == 0:
                # libcudf can only extract capture groups, so wrap the whole
                # pattern in an outer group to emulate extracting group 0
                # (the entire match).
                pattern = f"({pattern})"
            self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.ExtractAll:
            if (
                not isinstance(self.children[1], Literal)
                or self.children[0].dtype.id() != plc.TypeId.STRING
                or self.children[1].dtype.id() != plc.TypeId.STRING
            ):
                raise NotImplementedError(
                    "extract_all only supports a scalar string pattern on string input"
                )
            pattern = self.children[1].value
            if pattern is not None:
                if _has_unsupported_extract_all_syntax(pattern):
                    raise NotImplementedError(
                        f"Unsupported regex {pattern} for GPU engine."
                    )
                try:
                    compiled = re.compile(pattern)
                except re.error as e:
                    raise NotImplementedError(
                        f"Unsupported regex {pattern} for GPU engine."
                    ) from e
                if compiled.groups > 0:
                    raise NotImplementedError(
                        "Regex patterns with capture groups are not supported for extract_all"
                    )
                if compiled.search("") is not None:
                    raise NotImplementedError(
                        "Regex patterns matching empty strings are not supported for extract_all"
                    )
                self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.ExtractGroups:
            (_, pattern) = self.options
            self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.Find:
            literal, strict = self.options
            if not literal:
                if not isinstance(self.children[1], Literal):
                    raise NotImplementedError(
                        "Regex contains only supports a scalar pattern"
                    )
                pattern = self.children[1].value
                if pattern == "":
                    self._empty_regex = True
                elif strict:
                    self._regex_program = self._create_regex_program(pattern)
                else:
                    try:
                        re.compile(pattern)
                    except re.error:
                        self._invalid_regex = True
                    else:
                        self._regex_program = self._create_regex_program(pattern)
        elif self.name is StringFunction.Name.Replace:
            _, literal = self.options
            if not literal:
                raise NotImplementedError("literal=False is not supported for replace")
            if not all(isinstance(expr, Literal) for expr in self.children[1:]):
                raise NotImplementedError("replace only supports scalar target")
            target = self.children[1]
            # Above, we raise NotImplementedError if the target is not a Literal,
            # so we can safely access .value here.
            if target.value == "":  # type: ignore[attr-defined]
                raise NotImplementedError(
                    "libcudf replace does not support empty strings"
                )
        elif self.name is StringFunction.Name.ReplaceMany:
            ascii_case_insensitive, leftmost = self.options
            if leftmost:
                raise NotImplementedError(
                    "leftmost=True not implemented for replace_many"
                )
            if ascii_case_insensitive:
                raise NotImplementedError(
                    "ascii_case_insensitive not implemented for replace_many"
                )
            if not all(
                isinstance(expr, (LiteralColumn, Literal)) for expr in self.children[1:]
            ):
                raise NotImplementedError("replace_many only supports literal inputs")
            target = self.children[1]
            # Above, we raise NotImplementedError if the target is not a Literal,
            # so we can safely access .value here.
            if (isinstance(target, Literal) and target.value == "") or (
                isinstance(target, LiteralColumn) and (target.value == "").any()
            ):
                raise NotImplementedError(
                    "libcudf replace_many is implemented differently from polars "
                    "for empty strings"
                )
        elif self.name is StringFunction.Name.Slice:
            offsets = [
                child for child in self.children[1:] if isinstance(child, Literal)
            ]
            if len(offsets) != len(self.children) - 1:
                raise NotImplementedError(
                    "Slice only supports literal start and stop values"
                )
            if any(isinstance(child.value, float) for child in offsets):
                raise NotImplementedError(
                    "Slice does not support float literal start and stop values"
                )
        elif self.name is StringFunction.Name.SplitExact:
            (_, inclusive) = self.options
            if inclusive:
                raise NotImplementedError(f"{inclusive=} is not supported for split")
        elif self.name is StringFunction.Name.SplitRegex:
            # See https://github.com/pola-rs/polars/pull/26060
            raise NotImplementedError(
                "String split with regex (literal=False) is not supported."
            )
        elif self.name is StringFunction.Name.Strptime:
            format, strict, exact, cache = self.options
            if format == "":
                # libcudf raises ValueError for an empty format at evaluation
                # time, too late to fall back.
                raise NotImplementedError("Strptime does not support an empty format")
            if format is not None and "\x00" in format:
                # libcudf reads a regex pattern up to its first NUL, so the
                # layout regex would ignore the rest of the format. Escaping
                # the NUL doesn't help, because the regex engine reads a NUL
                # at the end of each value, so it would match there.
                raise NotImplementedError(
                    "Strptime does not support a NUL character in the format"
                )
            if format is None and not strict:
                raise NotImplementedError("format inference requires strict checking")
            if cache:
                raise NotImplementedError("Strptime cache is a CPU feature")
            if not exact:
                raise NotImplementedError("Strptime does not support exact=False")
            if format is not None:
                # "%%" is a literal "%", not a specifier, so it is skipped.
                # This also rejects chrono flags such as "%#z", which libcudf
                # would only reject at evaluation time, too late to fall back.
                specs = [s for s in re.findall(r"%(.?)", format) if s != "%"]
                unsupported = {
                    spec
                    for spec in specs
                    if spec not in self._STRPTIME_SUPPORTED_SPECIFIERS
                }
                if unsupported:
                    raise NotImplementedError(
                        "Strptime does not support format specifiers "
                        + ", ".join(sorted(f"%{s}" for s in unsupported))
                    )
                if len(specs) != len(set(specs)):
                    # libcudf and polars can read a repeated specifier
                    # differently. With "%I:%M %p %I" on "03:30 PM 03",
                    # polars returns 15:30 and libcudf returns 03:30.
                    raise NotImplementedError(
                        "Strptime does not support a repeated format specifier"
                    )
                if ("I" in specs or "p" in specs) and (
                    "I" not in specs
                    or "p" not in specs
                    or specs.index("p") < specs.index("I")
                    or "H" in specs
                ):
                    # libcudf handles PM by adding 12 to the hour parsed
                    # before %p. If %p comes first, %I then overwrites the
                    # hour and the PM is lost. polars rejects the other
                    # combinations: %I without %p, %p without %I, and %H
                    # with %p.
                    raise NotImplementedError(
                        "Strptime only supports %p after %I, without %H"
                    )
            time_zone = getattr(self.dtype.polars_type, "time_zone", None)
            if time_zone not in {None, "UTC"}:
                # polars reads the strings as local times in time_zone, but
                # libcudf reads them as UTC.
                raise NotImplementedError(
                    f"Strptime to a datetime with time zone {time_zone!r}"
                )
            if time_zone is not None and format is None:
                # polars can infer formats with UTC offsets such as "+10:00"
                # and "Z". _infer_datetime_format does not support them.
                raise NotImplementedError(
                    "Strptime format inference to a datetime with a time zone"
                )
        elif self.name in {
            StringFunction.Name.StripChars,
            StringFunction.Name.StripCharsStart,
            StringFunction.Name.StripCharsEnd,
        }:
            if not isinstance(self.children[1], Literal):
                raise NotImplementedError(
                    "strip operations only support scalar patterns"
                )
        elif self.name is StringFunction.Name.ToInteger:
            base = self.children[1]
            if not isinstance(base, Literal) or base.value != 10:
                raise NotImplementedError(
                    "str.to_integer only supports base 10 on the GPU engine"
                )

    @staticmethod
    def _create_regex_program(
        pattern: str,
        flags: plc.strings.regex_flags.RegexFlags = plc.strings.regex_flags.RegexFlags.DEFAULT,
    ) -> plc.strings.regex_program.RegexProgram:
        if pattern == "":
            raise NotImplementedError("Empty regex pattern is not yet supported")
        try:
            return plc.strings.regex_program.RegexProgram.create(
                pattern,
                flags=flags,
            )
        except RuntimeError as e:
            raise NotImplementedError(
                f"Unsupported regex {pattern} for GPU engine."
            ) from e

    def do_evaluate(
        self, df: DataFrame, *, context: ExecutionContext = ExecutionContext.FRAME
    ) -> Column:
        """Evaluate this expression given a dataframe for context."""
        if self.name is StringFunction.Name.ConcatHorizontal:
            columns = [
                Column(
                    child.evaluate(df, context=context).obj, dtype=child.dtype
                ).astype(self.dtype, stream=df.stream)
                for child in self.children
            ]
            if len(columns) == 1:
                return columns[0]

            non_unit_sizes = [c.size for c in columns if c.size != 1]
            broadcasted = broadcast(
                *columns,
                target_length=max(non_unit_sizes) if non_unit_sizes else None,
                stream=df.stream,
            )

            delimiter, ignore_nulls = self.options

            return Column(
                plc.strings.combine.concatenate(
                    plc.Table([col.obj for col in broadcasted]),
                    plc.Scalar.from_py(
                        delimiter, self.dtype.plc_type, stream=df.stream
                    ),
                    None
                    if ignore_nulls
                    else plc.Scalar.from_py(
                        None, self.dtype.plc_type, stream=df.stream
                    ),
                    None,
                    plc.strings.combine.SeparatorOnNulls.NO,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ConcatVertical:
            (child,) = self.children
            column = child.evaluate(df, context=context).astype(
                self.dtype, stream=df.stream
            )
            delimiter, ignore_nulls = self.options
            if column.null_count > 0 and not ignore_nulls:
                return Column(
                    plc.Column.all_null_like(column.obj, 1, stream=df.stream),
                    dtype=self.dtype,
                )
            return Column(
                plc.strings.combine.join_strings(
                    column.obj,
                    plc.Scalar.from_py(
                        delimiter, self.dtype.plc_type, stream=df.stream
                    ),
                    plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ZFill:
            # TODO: expensive validation
            # polars pads based on bytes, libcudf by visual width
            # only pass chars if the visual width matches the byte length
            column = self.children[0].evaluate(df, context=context)
            col_len_bytes = plc.strings.attributes.count_bytes(
                column.obj, stream=df.stream
            )
            col_len_chars = plc.strings.attributes.count_characters(
                column.obj, stream=df.stream
            )
            equal = plc.binaryop.binary_operation(
                col_len_bytes,
                col_len_chars,
                plc.binaryop.BinaryOperator.NULL_EQUALS,
                plc.DataType(plc.TypeId.BOOL8),
                stream=df.stream,
            )
            if not plc.reduce.reduce(
                equal,
                plc.aggregation.all(),
                plc.DataType(plc.TypeId.BOOL8),
                stream=df.stream,
            ).to_py(stream=df.stream):
                raise InvalidOperationError(
                    "zfill only supports ascii strings with no unicode characters"
                )
            if isinstance(self.children[1], Literal):
                width = self.children[1]
                assert isinstance(width, Literal)
                if width.value is None:
                    return Column(
                        plc.Column.from_scalar(
                            plc.Scalar.from_py(
                                None, self.dtype.plc_type, stream=df.stream
                            ),
                            column.size,
                            stream=df.stream,
                        ),
                        self.dtype,
                    )
                return Column(
                    plc.strings.padding.zfill(
                        column.obj, width.value, stream=df.stream
                    ),
                    self.dtype,
                )
            else:
                col_width = self.children[1].evaluate(df, context=context)
                assert isinstance(col_width, Column)
                widths = col_width.obj
                return Column(
                    plc.strings.padding.zfill_by_widths(
                        column.obj, widths, stream=df.stream
                    ),
                    self.dtype,
                )

        elif self.name is StringFunction.Name.Contains:
            child, arg = self.children
            column = child.evaluate(df, context=context)

            literal, _ = self.options
            if literal:
                pat = arg.evaluate(df, context=context)
                pattern = (
                    pat.obj_scalar(stream=df.stream)
                    if pat.is_scalar and pat.size != column.size
                    else pat.obj
                )
                return Column(
                    plc.strings.find.contains(column.obj, pattern, stream=df.stream),
                    dtype=self.dtype,
                )
            elif self._invalid_regex:
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        column.size,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            elif self._empty_regex:
                result = plc.Column.from_scalar(
                    plc.Scalar.from_py(
                        py_val=True, dtype=self.dtype.plc_type, stream=df.stream
                    ),
                    column.size,
                    stream=df.stream,
                )
                result = with_mask_from(result, column, df.stream)
                return Column(result, dtype=self.dtype)
            else:
                return Column(
                    plc.strings.contains.contains_re(
                        column.obj, self._regex_program, stream=df.stream
                    ),
                    dtype=self.dtype,
                )
        elif self.name is StringFunction.Name.ContainsAny:
            (ascii_case_insensitive,) = self.options
            child, arg = self.children
            plc_column = child.evaluate(df, context=context).obj
            plc_targets = arg.evaluate(df, context=context).obj
            if ascii_case_insensitive:
                plc_column = plc.strings.case.to_lower(plc_column, stream=df.stream)
                plc_targets = plc.strings.case.to_lower(plc_targets, stream=df.stream)
            contains = plc.strings.find_multiple.contains_multiple(
                plc_column,
                plc_targets,
                stream=df.stream,
            )
            binary_or = functools.partial(
                plc.binaryop.binary_operation,
                op=plc.binaryop.BinaryOperator.BITWISE_OR,
                output_type=self.dtype.plc_type,
                stream=df.stream,
            )
            return Column(
                functools.reduce(binary_or, contains.columns()),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.CountMatches:
            (child, _) = self.children
            plc_column = child.evaluate(df, context=context).obj
            return Column(
                plc.unary.cast(
                    plc.strings.contains.count_re(
                        plc_column, self._regex_program, stream=df.stream
                    ),
                    self.dtype.plc_type,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Extract:
            (group_index,) = self.options
            plc_column = self.children[0].evaluate(df, context=context).obj
            # group_index 0 wraps the pattern in an outer group (see __init__),
            # so the whole match is the first (0-indexed) libcudf capture group.
            group = 0 if group_index == 0 else group_index - 1
            return Column(
                plc.strings.extract.extract_single(
                    plc_column, self._regex_program, group, stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ExtractAll:
            child, expr = self.children
            assert isinstance(expr, Literal)
            column = child.evaluate(df, context=context)
            if expr.value is None:
                return Column(
                    make_all_null_column(self.dtype, column.size, df.stream),
                    dtype=self.dtype,
                )
            return Column(
                plc.strings.findall.findall(
                    column.obj, self._regex_program, stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ExtractGroups:
            plc_column = self.children[0].evaluate(df, context=context).obj
            plc_table = plc.strings.extract.extract(
                plc_column, self._regex_program, stream=df.stream
            )
            return Column(
                plc.Column.struct_from_children(plc_table.columns()),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Find:
            literal, _ = self.options
            (child, expr) = self.children
            column = child.evaluate(df, context=context)
            plc_column = column.obj
            if literal:
                assert isinstance(expr, Literal)
                plc_column = plc.strings.find.find(
                    plc_column,
                    plc.Scalar.from_py(
                        expr.value, expr.dtype.plc_type, stream=df.stream
                    ),
                    stream=df.stream,
                )
            elif self._invalid_regex:
                plc_column = plc.Column.from_scalar(
                    plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                    plc_column.size(),
                    stream=df.stream,
                )
                return Column(plc_column, dtype=self.dtype)
            elif self._empty_regex:
                plc_column = plc.Column.from_scalar(
                    plc.Scalar.from_py(0, self.dtype.plc_type, stream=df.stream),
                    plc_column.size(),
                    stream=df.stream,
                )
                return Column(
                    with_mask_from(plc_column, column, df.stream), dtype=self.dtype
                )
            else:
                plc_column = plc.strings.findall.find_re(
                    plc_column, self._regex_program, stream=df.stream
                )
            # Polars returns None for not found, libcudf returns -1
            new_mask, null_count = plc.transform.bools_to_mask(
                plc.binaryop.binary_operation(
                    plc_column,
                    plc.Scalar.from_py(-1, plc_column.type(), stream=df.stream),
                    plc.binaryop.BinaryOperator.NOT_EQUAL,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                ),
                stream=df.stream,
            )
            plc_column = plc.unary.cast(
                plc_column.with_mask(new_mask, null_count),
                self.dtype.plc_type,
                stream=df.stream,
            )
            return Column(plc_column, dtype=self.dtype)
        elif self.name is StringFunction.Name.JsonDecode:
            plc_column = self.children[0].evaluate(df, context=context).obj
            if plc_column.size() == 0:
                # read_json_from_string_column raises
                # "Generated token count exceeds the expected token count"
                # on empty input. Return a typed empty struct column directly.
                return Column(
                    make_empty_column(self.dtype, df.stream),
                    dtype=self.dtype,
                )
            plc_table_with_metadata = plc.io.json.read_json_from_string_column(
                plc_column,
                plc.Scalar.from_py("\n", stream=df.stream),
                plc.Scalar.from_py("NULL", stream=df.stream),
                _dtypes_for_json_decode(self.dtype),
                stream=df.stream,
            )
            return Column(
                plc.Column.struct_from_children(plc_table_with_metadata.columns),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.JsonPathMatch:
            (child, expr) = self.children
            plc_column = child.evaluate(df, context=context).obj
            assert isinstance(expr, Literal)
            json_path = plc.Scalar.from_py(
                expr.value, expr.dtype.plc_type, stream=df.stream
            )
            return Column(
                plc.json.get_json_object(plc_column, json_path, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ToInteger:
            (strict,) = self.options
            plc_column = self.children[0].evaluate(df, context=context).obj
            parse_ok = plc.strings.convert.convert_integers.is_integer(
                plc_column, self.dtype.plc_type, stream=df.stream
            )
            if parse_ok.null_count() > 0:
                parse_ok = plc.replace.replace_nulls(
                    parse_ok,
                    plc.Scalar.from_py(
                        False,  # noqa: FBT003
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    ),
                    stream=df.stream,
                )
            if strict:
                is_null = plc.unary.is_null(plc_column, stream=df.stream)
                ok_or_null = plc.binaryop.binary_operation(
                    parse_ok,
                    is_null,
                    plc.binaryop.BinaryOperator.LOGICAL_OR,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                )
                if not plc.reduce.reduce(
                    ok_or_null,
                    plc.aggregation.all(),
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                ).to_py(stream=df.stream):
                    raise InvalidOperationError("conversion from `str` failed.")
            result = plc.strings.convert.convert_integers.to_integers(
                plc_column, self.dtype.plc_type, stream=df.stream
            )
            new_mask, null_count = plc.transform.bools_to_mask(
                parse_ok, stream=df.stream
            )
            return Column(
                result.with_mask(new_mask, null_count),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.LenBytes:
            plc_column = self.children[0].evaluate(df, context=context).obj
            return Column(
                plc.unary.cast(
                    plc.strings.attributes.count_bytes(plc_column, stream=df.stream),
                    self.dtype.plc_type,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.LenChars:
            plc_column = self.children[0].evaluate(df, context=context).obj
            return Column(
                plc.unary.cast(
                    plc.strings.attributes.count_characters(
                        plc_column, stream=df.stream
                    ),
                    self.dtype.plc_type,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ToDecimal:
            plc_column = self.children[0].evaluate(df, context=context).obj
            valid = plc.strings.convert.convert_fixed_point.is_fixed_point(
                plc_column, self.dtype.plc_type, stream=df.stream
            )
            decimal_column = plc.strings.convert.convert_fixed_point.to_fixed_point(
                plc_column, self.dtype.plc_type, stream=df.stream
            )
            return Column(
                plc.copying.copy_if_else(
                    decimal_column,
                    plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                    valid,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Slice:
            child, expr_offset, expr_length = self.children
            assert isinstance(expr_offset, Literal)
            assert isinstance(expr_length, Literal)

            column = child.evaluate(df, context=context)
            # libcudf slices via [start,stop).
            # polars slices with offset + length where start == offset
            # stop = start + length. Negative values for start look backward
            # from the last element of the string. If the end index would be
            # below zero, an empty string is returned.
            # Do this maths on the host
            start = expr_offset.value
            length = expr_length.value

            if length == 0:
                stop = start
            else:
                # No length indicates a scan to the end
                # The libcudf equivalent is a null stop
                stop = start + length if length else None
                if length and start < 0 and length >= -start:
                    stop = None
            return Column(
                plc.strings.slice.slice_strings(
                    column.obj,
                    start,
                    stop,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name in {
            StringFunction.Name.SplitExact,
            StringFunction.Name.SplitN,
        }:
            is_split_n = self.name is StringFunction.Name.SplitN
            n = self.options[0]
            child, expr = self.children
            column = child.evaluate(df, context=context)
            if n == 1 and self.name is StringFunction.Name.SplitN:
                plc_column = plc.Column(
                    self.dtype.plc_type,
                    column.obj.size(),
                    None,
                    None,
                    0,
                    column.obj.offset(),
                    [column.obj],
                )
            else:
                assert isinstance(expr, Literal)
                by = plc.Scalar.from_py(
                    expr.value, expr.dtype.plc_type, stream=df.stream
                )
                # See https://github.com/pola-rs/polars/issues/11640
                # for SplitN vs SplitExact edge case behaviors
                max_splits = n if is_split_n else 0
                plc_table = plc.strings.split.split.split(
                    column.obj,
                    by,
                    max_splits - 1,
                    stream=df.stream,
                )
                children = plc_table.release()
                ref_column = children[0]
                if (remainder := n + int(not is_split_n) - len(children)) > 0:
                    # Reach expected number of splits by padding with nulls
                    children.extend(
                        plc.Column.all_null_like(
                            ref_column, ref_column.size(), stream=df.stream
                        )
                        for _ in range(remainder)
                    )
                if not is_split_n:
                    children = children[: n + 1]
                # TODO: Use plc.Column.struct_from_children once it is generalized
                # to handle columns that don't share the same null_mask/null_count
                plc_column = plc.Column(
                    self.dtype.plc_type,
                    ref_column.size(),
                    None,
                    None,
                    0,
                    ref_column.offset(),
                    children,
                )
            return Column(plc_column, dtype=self.dtype)
        elif self.name in {
            StringFunction.Name.StripPrefix,
            StringFunction.Name.StripSuffix,
        }:
            child, expr = self.children
            plc_column = child.evaluate(df, context=context).obj
            assert isinstance(expr, Literal)
            target = plc.Scalar.from_py(
                expr.value, expr.dtype.plc_type, stream=df.stream
            )
            if self.name == StringFunction.Name.StripPrefix:
                find = plc.strings.find.starts_with
                start = len(expr.value)
                end: int | None = None
            else:
                find = plc.strings.find.ends_with
                start = 0
                end = -len(expr.value)

            mask = find(plc_column, target, stream=df.stream)
            sliced = plc.strings.slice.slice_strings(
                plc_column,
                start,
                end,
                stream=df.stream,
            )
            return Column(
                plc.copying.copy_if_else(
                    sliced,
                    plc_column,
                    mask,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name in {
            StringFunction.Name.StripChars,
            StringFunction.Name.StripCharsStart,
            StringFunction.Name.StripCharsEnd,
        }:
            column, chars = (c.evaluate(df, context=context) for c in self.children)
            if self.name is StringFunction.Name.StripCharsStart:
                side = plc.strings.SideType.LEFT
            elif self.name is StringFunction.Name.StripCharsEnd:
                side = plc.strings.SideType.RIGHT
            else:
                side = plc.strings.SideType.BOTH
            return Column(
                plc.strings.strip.strip(
                    column.obj,
                    side,
                    chars.obj_scalar(stream=df.stream),
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )

        elif self.name in {StringFunction.Name.Head, StringFunction.Name.Tail}:
            column = self.children[0].evaluate(df, context=context)
            n_expr = self.children[1]

            if not isinstance(n_expr, Literal):
                n_col = n_expr.evaluate(df, context=context)
                if column.size == 0 or column.null_count == column.size:
                    return column
                if n_col.null_count == n_col.size:
                    return Column(
                        plc.Column.from_scalar(
                            plc.Scalar.from_py(
                                None, self.dtype.plc_type, stream=df.stream
                            ),
                            column.size,
                            stream=df.stream,
                        ),
                        self.dtype,
                    )

                zero = plc.Scalar.from_py(0, n_col.obj.type(), stream=df.stream)
                n = (
                    plc.replace.replace_nulls(n_col.obj, zero, stream=df.stream)
                    if n_col.null_count > 0
                    else n_col.obj
                )
                char_count = plc.unary.cast(
                    plc.strings.attributes.count_characters(
                        column.obj, stream=df.stream
                    ),
                    n_col.obj.type(),
                    stream=df.stream,
                )
                if column.null_count > 0:
                    char_count = plc.replace.replace_nulls(
                        char_count, zero, stream=df.stream
                    )
                n_is_negative = plc.binaryop.binary_operation(
                    n,
                    zero,
                    plc.binaryop.BinaryOperator.LESS,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=df.stream,
                )
                if self.name is StringFunction.Name.Tail:
                    start = plc.binaryop.binary_operation(
                        char_count,
                        n,
                        plc.binaryop.BinaryOperator.SUB,
                        n_col.obj.type(),
                        stream=df.stream,
                    )
                    negative_start = plc.binaryop.binary_operation(
                        zero,
                        n,
                        plc.binaryop.BinaryOperator.SUB,
                        n_col.obj.type(),
                        stream=df.stream,
                    )
                    start = plc.copying.copy_if_else(
                        negative_start, start, n_is_negative, stream=df.stream
                    )
                    start = plc.binaryop.binary_operation(
                        start,
                        zero,
                        plc.binaryop.BinaryOperator.NULL_MAX,
                        n_col.obj.type(),
                        stream=df.stream,
                    )
                    stop = char_count
                else:
                    stop = plc.binaryop.binary_operation(
                        char_count,
                        n,
                        plc.binaryop.BinaryOperator.ADD,
                        n_col.obj.type(),
                        stream=df.stream,
                    )
                    stop = plc.copying.copy_if_else(
                        stop, n, n_is_negative, stream=df.stream
                    )
                    stop = plc.binaryop.binary_operation(
                        stop,
                        zero,
                        plc.binaryop.BinaryOperator.NULL_MAX,
                        n_col.obj.type(),
                        stream=df.stream,
                    )
                    start = plc.Column.from_scalar(zero, n_col.size, stream=df.stream)
                result = plc.strings.slice.slice_strings(
                    column.obj, start, stop, stream=df.stream
                )
                if n_col.null_count > 0:
                    combined_mask, null_count = plc.null_mask.bitmask_and(
                        [column.obj, n_col.obj], stream=df.stream
                    )
                    result = result.with_mask(combined_mask, null_count)
                return Column(result, self.dtype)

            if n_expr.value is None:
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        column.size,
                        stream=df.stream,
                    ),
                    self.dtype,
                )
            if n_expr.value == 0:
                result = plc.Column.from_scalar(
                    plc.Scalar.from_py("", self.dtype.plc_type, stream=df.stream),
                    column.size,
                    stream=df.stream,
                )
                result = with_mask_from(result, column, df.stream)
                return Column(result, self.dtype)

            if self.name is StringFunction.Name.Tail:
                start = -n_expr.value
                stop = 2**31 - 1
            else:
                start = 0
                stop = n_expr.value
            return Column(
                plc.strings.slice.slice_strings(
                    column.obj,
                    start,
                    stop,
                    stream=df.stream,
                ),
                self.dtype,
            )

        columns = [child.evaluate(df, context=context) for child in self.children]
        if self.name is StringFunction.Name.Lowercase:
            (column,) = columns
            return Column(
                plc.strings.case.to_lower(column.obj, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Uppercase:
            (column,) = columns
            return Column(
                plc.strings.case.to_upper(column.obj, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.EndsWith:
            column, suffix = columns
            if suffix.is_scalar and suffix.null_count:
                # libcudf requires a valid target; a null suffix matches nothing
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        column.size,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            return Column(
                plc.strings.find.ends_with(
                    column.obj,
                    suffix.obj_scalar(stream=df.stream)
                    if column.size != suffix.size and suffix.is_scalar
                    else suffix.obj,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.StartsWith:
            column, prefix = columns
            if prefix.is_scalar and prefix.null_count:
                # libcudf requires a valid target; a null prefix matches nothing
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        column.size,
                        stream=df.stream,
                    ),
                    dtype=self.dtype,
                )
            return Column(
                plc.strings.find.starts_with(
                    column.obj,
                    prefix.obj_scalar(stream=df.stream)
                    if column.size != prefix.size and prefix.is_scalar
                    else prefix.obj,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Strptime:
            # TODO: ignores ambiguous
            format, strict, _, _ = self.options
            col = self.children[0].evaluate(df, context=context)
            plc_col = col.obj
            if plc_col.null_count() == plc_col.size():
                return Column(
                    plc.Column.from_scalar(
                        plc.Scalar.from_py(None, self.dtype.plc_type, stream=df.stream),
                        plc_col.size(),
                        stream=df.stream,
                    ),
                    self.dtype,
                )
            if format is None:
                # Polars begins inference with the first non null value
                if plc_col.null_mask() is not None:
                    boolmask = plc.unary.is_valid(plc_col, stream=df.stream)
                    table = plc.stream_compaction.apply_retention_mask(
                        plc.Table([plc_col]), boolmask, stream=df.stream
                    )
                    valid = table.columns()[0]
                else:
                    valid = plc_col
                first_valid_data = plc.copying.get_element(
                    valid, 0, stream=df.stream
                ).to_py(stream=df.stream)

                date_only = self.dtype.plc_type.id() == plc.TypeId.TIMESTAMP_DAYS
                # See https://github.com/NVIDIA/cudf/issues/20202 for we type ignore
                format = _infer_datetime_format(
                    first_valid_data,  # type: ignore[arg-type]
                    date_only=date_only,
                )
                if not format:
                    # polars guesses the format from the first value it can
                    # parse, so a later value can set the format. Then the
                    # first value fails the strict check. If no value can set
                    # the format, or the first value that can has a time zone,
                    # polars raises ComputeError instead.
                    first_naive = _first_value_inferring_format(
                        valid, date_only=date_only, time_zone=False, stream=df.stream
                    )
                    first_tz = _first_value_inferring_format(
                        valid, date_only=date_only, time_zone=True, stream=df.stream
                    )
                    if first_naive is not None and (
                        first_tz is None or first_naive < first_tz
                    ):
                        raise InvalidOperationError(
                            "Unable to infer datetime format from data"
                        )
                    if first_tz is not None:
                        raise ComputeError(_STRPTIME_TIME_ZONE_IN_DATA)
                    raise ComputeError(
                        "could not find an appropriate format to parse dates, "
                        "please define a format"
                    )
                if "%z" in format:
                    raise ComputeError(_STRPTIME_TIME_ZONE_IN_DATA)
                # polars parses each value with any format in the family of
                # the inferred format, so "2024-01-01" and "2024/01/02" can be
                # in one column. A value matches the layout of at most one of
                # these formats, so each value is parsed with the format it
                # matches. The inferred format is tried first.
                family = next(f for f in _INFER_FORMATS.values() if format in f)
                formats = [format] + [
                    fmt
                    for fmt in family
                    if fmt != format and not (date_only and "%H" in fmt)
                ]
            else:
                formats = [format]

            # A value that matches no format is null in timestamps.
            is_timestamps, timestamps = _parse_with_format(
                plc_col, formats[0], self.dtype.plc_type, stream=df.stream
            )
            # Only format inference has more than one format, and it is
            # always strict, so this is the only check in the usual case.
            all_valid = (strict or len(formats) > 1) and _all_true(
                is_timestamps, stream=df.stream
            )
            if not all_valid and len(formats) > 1:
                for fmt in formats[1:]:
                    matches, parsed = _parse_with_format(
                        plc_col, fmt, self.dtype.plc_type, stream=df.stream
                    )
                    timestamps = plc.copying.copy_if_else(
                        parsed, timestamps, matches, stream=df.stream
                    )
                    is_timestamps = plc.binaryop.binary_operation(
                        is_timestamps,
                        matches,
                        plc.binaryop.BinaryOperator.LOGICAL_OR,
                        plc.DataType(plc.TypeId.BOOL8),
                        stream=df.stream,
                    )
                all_valid = _all_true(is_timestamps, stream=df.stream)
            if strict and not all_valid:
                raise InvalidOperationError(
                    "conversion from `str` to "
                    f"`{self.dtype.polars_type._string_repr()}` failed"
                )
            return Column(timestamps, dtype=self.dtype)
        elif self.name is StringFunction.Name.Replace:
            col_column, col_target, col_repl = columns
            n, _ = self.options
            return Column(
                plc.strings.replace.replace(
                    col_column.obj,
                    col_target.obj_scalar(stream=df.stream),
                    col_repl.obj_scalar(stream=df.stream),
                    maxrepl=n,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.ReplaceMany:
            col_column, col_target, col_repl = columns
            return Column(
                plc.strings.replace.replace_multiple(
                    col_column.obj, col_target.obj, col_repl.obj, stream=df.stream
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.PadStart:
            (column, width_col) = columns
            (char,) = self.options
            # TODO: Maybe accept a string scalar in
            # cudf::strings::pad to avoid DtoH transfer
            # See https://github.com/NVIDIA/cudf/issues/20202
            width_py = width_col.obj.to_scalar(stream=df.stream).to_py(stream=df.stream)
            assert width_py is not None
            pad_width = int(width_py)

            return Column(
                plc.strings.padding.pad(
                    column.obj,
                    pad_width,
                    plc.strings.SideType.LEFT,
                    char,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.PadEnd:
            (column, width_col) = columns
            (char,) = self.options
            # TODO: Maybe accept a string scalar in
            # cudf::strings::pad to avoid DtoH transfer
            width_py = width_col.obj.to_scalar(stream=df.stream).to_py(stream=df.stream)
            assert width_py is not None
            pad_width = int(width_py)

            return Column(
                plc.strings.padding.pad(
                    column.obj,
                    pad_width,
                    plc.strings.SideType.RIGHT,
                    char,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Reverse:
            (column,) = columns
            return Column(
                plc.strings.reverse.reverse(column.obj, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.Titlecase:
            (column,) = columns
            return Column(
                plc.strings.capitalize.title(column.obj, stream=df.stream),
                dtype=self.dtype,
            )
        elif self.name is StringFunction.Name.EscapeRegex:
            (column,) = columns
            return Column(
                plc.strings.replace_re.replace_with_backrefs(
                    column.obj,
                    self._regex_program,
                    self._ESCAPE_REGEX_REPLACEMENT,
                    stream=df.stream,
                ),
                dtype=self.dtype,
            )
        raise NotImplementedError(
            f"StringFunction {self.name}"
        )  # pragma: no cover; handled by init raising


# polars raises this when it infers a format with a UTC offset, but the
# dtype has no time zone.
_STRPTIME_TIME_ZONE_IN_DATA = (
    "`strptime` / `to_datetime` was called with no format and no time zone, "
    "but a time zone is part of the data"
)

_INFER_FORMATS: dict[str, list[str]] = {
    "DATETIME_DMY": [
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%d.%m.%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%d.%m.%Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S.%f",
        "%d/%m/%Y %H:%M:%S.%f",
        "%d.%m.%Y %H:%M:%S.%f",
    ],
    "DATETIME_YMD": [
        "%Y/%m/%d",
        "%Y-%m-%d",
        "%Y.%m.%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y.%m.%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y.%m.%d %H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%f",
    ],
    "DATETIME_YMDZ": [
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S.%f%z",
    ],
}


# Maps ASCII lowercase letters to uppercase. Works with str.translate and
# plc.strings.translate.translate.
_ASCII_UPPER: dict[int | str, int | str] = {
    ord(c): ord(c.upper()) for c in string.ascii_lowercase
}


def _parse_with_format(
    column: plc.Column,
    fmt: str,
    dtype: plc.DataType,
    *,
    stream: Stream,
) -> tuple[plc.Column, plc.Column]:
    """
    Parse a strings column with a strptime format.

    Return a boolean column that is True where the value matches fmt, and
    the parsed timestamps, which are null where it is not True. column must
    be valid on stream, and the results are valid on stream. This
    synchronizes stream with the host, because libcudf copies the regex and
    the format to the device.
    """
    # is_timestamp ignores any text after the format, so it accepts
    # "2024-01-01junk" for "%Y-%m-%d". With "%9f" it also accepts
    # "12:00:00." with no digits. polars rejects both, so the whole value
    # must also match the layout of the format.
    matches_layout = plc.strings.contains.contains_re(
        column,
        plc.strings.regex_program.RegexProgram.create(
            _format_regex(fmt, year=r"-?[0-9]{1,4}"),
            plc.strings.regex_flags.RegexFlags.DEFAULT,
        ),
        stream=stream,
    )
    if fmt.endswith(".%f"):
        # libcudf reads only 6 digits for %f. %9f reads up to 9 digits, so
        # nanoseconds keep full precision.
        fmt = fmt.removesuffix("%f") + "%9f"
    # re.split puts the letter after each "%" at the odd positions.
    parts = re.split(r"%(.)", fmt)
    if "p" in parts[1::2]:
        # polars reads the meridiem in any case, such as "Am", but libcudf
        # reads only "AM", "am", "PM" and "pm". So ASCII letters in the
        # values and in the literal text of the format are uppercased. Other
        # characters are left as they are, so both sides still match. The
        # layout check above ran on the original values, so the case of
        # literal text is still checked.
        column = plc.strings.translate.translate(column, _ASCII_UPPER, stream=stream)
        fmt = "".join(
            f"%{part}" if i % 2 else part.translate(_ASCII_UPPER)
            for i, part in enumerate(parts)
        )
    matches = _is_timestamp_in_layout(column, matches_layout, fmt, stream=stream)
    # to_timestamps expects values that match the format. It can read past
    # the end of a short value, such as "%p" on a value that ends in "P".
    # So every other value is null before it is parsed.
    column = plc.copying.copy_if_else(
        column,
        plc.Scalar.from_py(None, column.type(), stream=stream),
        matches,
        stream=stream,
    )
    return matches, plc.strings.convert.convert_datetime.to_timestamps(
        column, dtype, fmt, stream=stream
    )


def _is_timestamp_in_layout(
    column: plc.Column, layout: plc.Column, fmt: str, *, stream: Stream
) -> plc.Column:
    """
    Return a boolean column that is True where a value is a timestamp in fmt.

    layout says which values match the layout of fmt, from _format_regex.
    Only those values are passed to is_timestamp. The others are False, and
    null values stay null. column and layout must be valid on stream, and the
    result is valid on stream. This synchronizes stream with the host,
    because libcudf copies the format to the device.
    """
    # A value that matches the layout has every field of fmt. The other
    # values are False in the result, so they are null before is_timestamp
    # runs and it checks only values in the layout.
    masked = plc.copying.copy_if_else(
        column,
        plc.Scalar.from_py(None, column.type(), stream=stream),
        layout,
        stream=stream,
    )
    # Where layout is False, the result is False, not the null that
    # is_timestamp returns for the masked value. A strict check reduces with
    # all(), which skips nulls.
    return plc.copying.copy_if_else(
        plc.strings.convert.convert_datetime.is_timestamp(masked, fmt, stream=stream),
        layout,
        layout,
        stream=stream,
    )


def _all_true(column: plc.Column, *, stream: Stream) -> bool:
    """
    Return whether every non-null value in a boolean column is True.

    column must be valid on stream. This synchronizes stream with the host to
    read the result.
    """
    return bool(
        plc.reduce.reduce(
            column, plc.aggregation.all(), plc.DataType(plc.TypeId.BOOL8), stream=stream
        ).to_py(stream=stream)
    )


def _format_regex(fmt: str, *, year: str = r"[0-9]{4}") -> str:
    """Return a regex that matches a whole string in the layout of fmt."""
    # The regexes use [0-9] because \d also matches other digits, such as
    # the fullwidth digit two (U+FF12), which polars and is_timestamp do not
    # read.
    specifiers = {
        "Y": year,
        # Any number of fraction digits matches. When polars converts, it
        # ignores digits after the ninth, and so does is_timestamp with %9f.
        "f": r"[0-9]+",
        "p": "[AaPp][Mm]",
        # polars rejects offset minutes above 59.
        "z": r"([+-][0-9]{2}(:?[0-5][0-9])?|Z)",
        "%": "%",
    }
    # re.split puts the letter after each "%" at the odd positions.
    parts = re.split(r"%(.)", fmt)
    # "$" also matches before a newline at the end, so "2024-01-01\n" would
    # match "%Y-%m-%d". "\Z" matches only at the end of the string.
    return (
        r"\A"
        + "".join(
            specifiers.get(part, r"[0-9]{1,2}")
            if i % 2
            else re.sub(StringFunction._ESCAPE_REGEX_PATTERN, r"\\\1", part)
            for i, part in enumerate(parts)
        )
        + r"\Z"
    )


def _first_value_inferring_format(
    column: plc.Column, *, date_only: bool, time_zone: bool, stream: Stream
) -> int | None:
    """
    Return the index of the first value that parses with a format from _INFER_FORMATS.

    Only formats with a UTC offset are checked if time_zone is True, and only
    formats without one otherwise. Return None if no value parses. column
    must be valid on stream. This synchronizes stream with the host to read
    the index.
    """
    any_match: plc.Column | None = None
    for formats in _INFER_FORMATS.values():
        for fmt in formats:
            if (date_only and "%H" in fmt) or (("%z" in fmt) != time_zone):
                continue
            candidate = column
            if "%z" in fmt:
                # libcudf's %z reads only "+HHMM" and "Z", but polars also
                # infers "+HH:MM" and "+HH". The regex below checks the
                # offset, so is_timestamp checks the rest without it.
                candidate = plc.strings.replace_re.replace_re(
                    column,
                    plc.strings.regex_program.RegexProgram.create(
                        _format_regex("%z").removeprefix(r"\A"),
                        plc.strings.regex_flags.RegexFlags.DEFAULT,
                    ),
                    plc.Scalar.from_py("", stream=stream),
                    stream=stream,
                )
            # is_timestamp ignores characters after the format, so the regex
            # checks that the value has no extra text.
            matches = _is_timestamp_in_layout(
                candidate,
                plc.strings.contains.contains_re(
                    column,
                    plc.strings.regex_program.RegexProgram.create(
                        _format_regex(fmt), plc.strings.regex_flags.RegexFlags.DEFAULT
                    ),
                    stream=stream,
                ),
                fmt.removesuffix("%z").replace("%f", "%9f"),
                stream=stream,
            )
            any_match = (
                matches
                if any_match is None
                else plc.binaryop.binary_operation(
                    any_match,
                    matches,
                    plc.binaryop.BinaryOperator.LOGICAL_OR,
                    plc.DataType(plc.TypeId.BOOL8),
                    stream=stream,
                )
            )
    if any_match is None:
        # date_only with time_zone leaves no formats to check.
        return None
    size_type = plc.DataType(plc.TypeId.INT32)
    indices = plc.filling.sequence(
        column.size(),
        plc.Scalar.from_py(0, size_type, stream=stream),
        plc.Scalar.from_py(1, size_type, stream=stream),
        stream=stream,
    )
    (matching,) = plc.stream_compaction.apply_retention_mask(
        plc.Table([indices]), any_match, stream=stream
    ).columns()
    # Reduce on the GPU, so only one value is copied to the host.
    return cast(
        "int | None",
        plc.reduce.reduce(
            matching, plc.aggregation.min(), size_type, stream=stream
        ).to_py(stream=stream),
    )


def _infer_datetime_format(val: str, *, date_only: bool) -> str | None:
    # port of parts of infer.rs and patterns.rs from polars rust
    DATETIME_DMY_RE = re.compile(
        r"""
        ^
        ['"]?
        (\d{1,2})
        [-/\.]
        (?P<month>[01]?\d{1})
        [-/\.]
        (\d{4,})
        (
            [T\ ]
            (\d{1,2})
            :?
            (\d{1,2})
            (
                :?
                (\d{1,2})
                (
                    \.(\d{1,9})
                )?
            )?
        )?
        ['"]?
        \Z
    """,
        re.VERBOSE | re.ASCII,
    )

    DATETIME_YMD_RE = re.compile(
        r"""
        ^
        ['"]?
        (\d{4,})
        [-/\.]
        (?P<month>[01]?\d{1})
        [-/\.]
        (\d{1,2})
        (
            [T\ ]
            (\d{1,2})
            :?
            (\d{1,2})
            (
                :?
                (\d{1,2})
                (
                    \.(\d{1,9})
                )?
            )?
        )?
        ['"]?
        \Z
    """,
        re.VERBOSE | re.ASCII,
    )

    DATETIME_YMDZ_RE = re.compile(
        r"""
        ^
        ['"]?
        (\d{4,})
        [-/\.]
        (?P<month>[01]?\d{1})
        [-/\.]
        (\d{1,2})
        [T\ ]
        (\d{2})
        :?
        (\d{2})
        (
            :?
            (\d{2})
            (
                \.(\d{1,9})
            )?
        )?
        (
            [+-](\d{2})(:?(\d{2}))? | Z
        )
        ['"]?
        \Z
    """,
        re.VERBOSE | re.ASCII,
    )
    for pattern_name, regex in [
        ("DATETIME_DMY", DATETIME_DMY_RE),
        ("DATETIME_YMD", DATETIME_YMD_RE),
        ("DATETIME_YMDZ", DATETIME_YMDZ_RE),
    ]:
        m = regex.match(val)
        if m:
            month = int(m.group("month"))
            if not (1 <= month <= 12):
                continue
            # datetime.strptime reads at most 6 digits for %f, but the
            # regexes above allow up to 9. Drop the extra digits for this
            # check only.
            check_val = re.sub(r"(\.\d{6})\d+", r"\1", val)
            # Python's datetime rejects a leap second, but polars and
            # libcudf accept a second of 60. Read it as 59 for this check
            # only, so a leap-second value can set the format. The seconds
            # follow the hour and minute, and end the value or precede a
            # fraction, a time zone, or a closing quote.
            check_val = re.sub(
                r"(\d{1,2}:\d{1,2}:)60(?=$|[\.+Z'\"]|-)",
                r"\g<1>59",
                check_val,
            )
            for fmt in _INFER_FORMATS[pattern_name]:
                if date_only and "%H" in fmt:
                    # polars guesses only formats without a time, such as
                    # "%Y-%m-%d", when it parses to a date.
                    continue
                try:
                    datetime.strptime(check_val, fmt)
                except ValueError:
                    continue
                else:
                    return fmt
    return None
