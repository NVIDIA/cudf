# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

import pandas as pd

from cudf.core._compat import PANDAS_GE_31

if TYPE_CHECKING:
    from types import FrameType


_pending_deprecations: ContextVar[list[str] | None] = ContextVar(
    "_pending_deprecations", default=None
)


_delivered_deprecations: ContextVar[list[str] | None] = ContextVar(
    "_delivered_deprecations", default=None
)


@contextmanager
def _skip_delivered_deprecations(messages: list[str]):
    token = _delivered_deprecations.set(messages.copy())
    try:
        yield
    finally:
        _delivered_deprecations.reset(token)


def _is_deferring_deprecations() -> bool:
    return _pending_deprecations.get() is not None


@contextmanager
def _defer_pandas_31_deprecations():
    messages: list[str] = []
    token = _pending_deprecations.set(messages)
    try:
        yield messages
    finally:
        _pending_deprecations.reset(token)


def _warn_pandas_31_deprecation(message: str) -> None:
    if PANDAS_GE_31:
        delivered = _delivered_deprecations.get()
        if delivered is not None and message in delivered:
            delivered.remove(message)
            return
        if (pending := _pending_deprecations.get()) is not None:
            pending.append(message)
            return
        frame: FrameType | None = sys._getframe(1)
        stacklevel = 2
        while (
            frame is not None
            and frame.f_globals.get("__name__", "").startswith("cudf.")
            and not frame.f_globals.get("__name__", "").startswith(
                "cudf.tests."
            )
        ):
            stacklevel += 1
            frame = frame.f_back
        warnings.warn(message, pd.errors.Pandas4Warning, stacklevel=stacklevel)


_reindex_promotion_warning = ContextVar(
    "_reindex_promotion_warning", default=_warn_pandas_31_deprecation
)
