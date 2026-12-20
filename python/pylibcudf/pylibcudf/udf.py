# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compiled device functions and borrowed device pointers for row transforms."""

from dataclasses import dataclass
from enum import IntEnum


class LTOBinaryType(IntEnum):
    """Binary format of a device fragment to link into a JIT kernel."""

    #: LTO-IR binary.
    LTO_IR = 0
    #: FATBIN binary.
    FATBIN = 1
    #: PTX source.
    PTX = 2


@dataclass(frozen=True)
class LTOFragment:
    """A device module retaining nonempty immutable bytes in the specified format.

    Modules may define multiple functions and reference other supplied fragments.
    PTX does not require a null terminator.
    """

    type: LTOBinaryType
    data: bytes


@dataclass(frozen=True)
class UserData:
    """A borrowed device pointer, passed as a raw ``void*`` UDF argument."""

    ptr: int = 0
    owner: object = None


@dataclass(frozen=True)
class RowIndex:
    """The current transform/reduction row as a non-nullable ``cudf::size_type``."""


@dataclass(frozen=True)
class TransformUDF:
    """A named function and its fragments, following the CUDF transform ABI.

    Null-aware functions use optional column values and output values. Index
    pseudo-inputs supply plain indices in their requested input positions.
    """

    symbol: str
    fragments: tuple[LTOFragment, ...]
    is_null_aware: bool = False
