# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers for formatting index and column labels with prefixes and suffixes."""

from __future__ import annotations

import pandas as pd


def _format_label(label, affix, *, prefix: bool) -> str:
    """Format a label with a prefix or suffix, as pandas does."""
    return f"{affix}{label}" if prefix else f"{label}{affix}"


def _add_affix_to_index(index, affix, *, prefix: bool):
    """Update every index level without losing metadata or missing labels."""
    import cudf
    from cudf.core.multiindex import MultiIndex

    def format_level(level):
        # GPU string casts preserve nulls and may lose timezone offsets.
        # Format these less-common labels as scalars, like pandas does.
        if level.hasnans or isinstance(level.dtype, pd.DatetimeTZDtype):
            return cudf.Index(
                [
                    _format_label(label, affix, prefix=prefix)
                    for label in level.to_pandas()
                ],
                name=level.name,
            )

        rendered = level.astype(str)
        result = str(affix) + rendered if prefix else rendered + str(affix)
        result.name = level.name
        return result

    if isinstance(index, MultiIndex):
        return MultiIndex.from_arrays(
            [
                format_level(index.get_level_values(index._column_names[i]))
                for i in range(index.nlevels)
            ],
            names=index.names,
        )
    return format_level(index)


def _add_affix_to_columns(columns: pd.Index, affix, *, prefix: bool) -> pd.Index:
    """Update scalar or MultiIndex column labels while keeping their names."""
    if isinstance(columns, pd.MultiIndex):
        return pd.MultiIndex.from_tuples(
            [
                tuple(
                    _format_label(part, affix, prefix=prefix) for part in label
                )
                for label in columns
            ],
            names=columns.names,
        )
    return pd.Index(
        [_format_label(label, affix, prefix=prefix) for label in columns],
        name=columns.name,
    )
