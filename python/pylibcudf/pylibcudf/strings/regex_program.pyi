# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from enum import IntEnum

from pylibcudf.strings.regex_flags import RegexFlags

class RegexBackend(IntEnum):
    INTERPRETER = ...
    EXPERIMENTAL_JIT = ...

class RegexProgram:
    def __init__(self): ...
    @staticmethod
    def create(
        pattern: str,
        flags: RegexFlags,
        backend: RegexBackend = RegexBackend.INTERPRETER,
    ) -> RegexProgram: ...
