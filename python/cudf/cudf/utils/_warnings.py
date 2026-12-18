# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import warnings
from contextvars import ContextVar
from typing import TYPE_CHECKING

import pandas as pd

from cudf.core._compat import PANDAS_GE_31

if TYPE_CHECKING:
    from types import FrameType


def _warn_pandas_31_deprecation(message: str) -> None:
    if PANDAS_GE_31:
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
