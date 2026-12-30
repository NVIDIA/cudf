# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Static type checks, run by ty and never by pytest.

The ty configuration sets ``import-not-found = "ignore"``, so a package
whose types ty cannot find becomes ``Any`` without any error. Code using it
then passes the ty hook unchecked. The checks in this file fail the hook
when that happens to a package that cudf-polars relies on.

Two kinds of checks work for this:

- ``assert_type(expr, T)``, where ``T`` does not come from the package under
  test, such as a builtin or a type from another package. If the package
  becomes ``Any``, ``expr`` is ``Any`` and the check fails. Comparing against
  a type from the same package, as in ``assert_type(chunk, TableChunk)``,
  does not work, because both sides become ``Any``.
- A misuse silenced with ``# ty: ignore[<rule>]``. If the package becomes
  ``Any``, the error disappears, and ``unused-ignore-comment`` fails the hook.
  This form also checks that the types reject a misuse.

pytest does not collect this file, because its name does not start with
``test_``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_type

import pylibcudf as plc
from cudf_streaming.table_chunk import TableChunk

if TYPE_CHECKING:
    from cudf_streaming.table_chunk import AvailableTableChunk


def _check_table_chunk(chunk: TableChunk, available: AvailableTableChunk) -> None:
    assert_type(TableChunk.is_available(chunk), bool)  # ty: ignore[assert-type-unspellable-subtype]
    assert_type(chunk.shape, tuple[int, int])
    chunk.no_such_method()  # ty: ignore[missing-attribute]
    assert_type(available.table_view(), plc.Table)
    # A chunk that may be spilled has no ``table_view``.
    chunk.table_view()  # ty: ignore[missing-attribute]
    if TableChunk.is_available(chunk):
        assert_type(chunk.table_view(), plc.Table)
