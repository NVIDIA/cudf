# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

from cudf.api.types import is_dtype_equal
from cudf.core.column import (
    CategoricalColumn,
    IntervalColumn,
    as_column,
    column_empty,
)
from cudf.core.dtype.validators import (
    is_dtype_obj_numeric,
    is_dtype_obj_string,
)
from cudf.core.dtypes import (
    CategoricalDtype,
    Decimal32Dtype,
    Decimal64Dtype,
    Decimal128Dtype,
    IntervalDtype,
)
from cudf.utils.dtypes import (
    find_common_type,
    get_dtype_of_same_kind,
)

if TYPE_CHECKING:
    from cudf._typing import DtypeObj
    from cudf.core.column import ColumnBase
    from cudf.core.dataframe import DataFrame


class _Indexer:
    # Indexer into a column (either a data column or index level).
    #
    # >>> df
    #    a
    # b
    # 4  1
    # 5  2
    # 6  3
    # >>> _Indexer("a", column=True).get(df)  # returns column "a" of df
    # >>> _Indexer("b", index=True).get(df)  # returns index level "b" of df

    def __init__(self, name: Any):
        self.name = name


class _ColumnIndexer(_Indexer):
    def get(self, obj: DataFrame) -> ColumnBase:
        return obj._data[self.name]

    def set(self, obj: DataFrame, value: ColumnBase):
        obj._data.set_by_label(self.name, value)


class _IndexIndexer(_Indexer):
    def get(self, obj: DataFrame) -> ColumnBase:
        return obj.index._data[self.name]

    def set(self, obj: DataFrame, value: ColumnBase):
        if isinstance(obj.index.dtype, CategoricalDtype):
            # We need to update the categories of the index as well as the
            # codes when setting a new column on a categorical index. The
            # categories are stored in the dtype of the index, so we need to
            # update the dtype of the index to reflect the new categories.
            obj.index = obj.index._from_data_like_self({self.name: value})
        else:
            obj.index._data.set_by_label(self.name, value)


def _value_dtype(dtype: DtypeObj) -> DtypeObj:
    if isinstance(dtype, CategoricalDtype):
        dtype = dtype.categories.dtype
    if isinstance(dtype, IntervalDtype) and dtype.subtype is not None:
        return dtype.subtype
    return dtype


def _decode_categorical_key(col: CategoricalColumn) -> ColumnBase:
    # All-null categoricals otherwise decode to integer codes, losing the
    # interval endpoints and closure needed for matching.
    if col.is_all_null and isinstance(col.categories.dtype, IntervalDtype):
        return column_empty(len(col), dtype=col.categories.dtype)
    return col._get_decategorized_column()


def _integer_float_rounding_mask(values: ColumnBase) -> ColumnBase:
    if values.null_count:
        values = values.fillna(0)
    floats = values.astype(np.dtype("float64"))
    # The largest integer rounds up, then saturates on conversion back.
    upper_bound = 2.0 ** (63 if values.dtype.kind == "i" else 64)
    return (floats.astype(values.dtype) != values) | (floats >= upper_bound)


def _categorical_precision_keys(
    lcol: ColumnBase, rcol: ColumnBase
) -> tuple[ColumnBase, ColumnBase] | None:
    """Prevent rounded integers from matching floats in categorical joins."""
    if not isinstance(lcol, CategoricalColumn) and not isinstance(
        rcol, CategoricalColumn
    ):
        return None

    left = lcol.categories if isinstance(lcol, CategoricalColumn) else lcol
    right = rcol.categories if isinstance(rcol, CategoricalColumn) else rcol
    ltype, rtype = left.dtype, right.dtype
    if isinstance(left, IntervalColumn) and isinstance(right, IntervalColumn):
        ltype, rtype = left.subtype, right.subtype

    if ltype.kind in "iu" and ltype.itemsize == 8 and rtype.kind == "f":
        integers, other, values = lcol, rcol, left
    elif rtype.kind in "iu" and rtype.itemsize == 8 and ltype.kind == "f":
        integers, other, values = rcol, lcol, right
    else:
        return None

    if isinstance(values, IntervalColumn):
        mask = _integer_float_rounding_mask(
            values.left
        ) | _integer_float_rounding_mask(values.right)
    else:
        mask = _integer_float_rounding_mask(values)
    if not mask.any():
        return None

    # A rounded integer cannot equal any float. Nulls can still match.
    if isinstance(integers, CategoricalColumn):
        mask = mask.take(integers.codes.fillna(0), check_bounds=False)
    if integers.null_count:
        mask = mask & integers.notnull()
    other_mask = as_column(False, length=len(other))
    return (mask, other_mask) if integers is lcol else (other_mask, mask)


def _match_join_keys(
    lcol: ColumnBase, rcol: ColumnBase, how: str
) -> tuple[ColumnBase, ColumnBase]:
    # Casts lcol and rcol to a common dtype for use as join keys. If no casting
    # is necessary, they are returned as is.
    common_type: DtypeObj | None = None

    # cast the keys lcol and rcol to a common dtype
    ltype = lcol.dtype
    rtype = rcol.dtype

    left_is_categorical = isinstance(ltype, CategoricalDtype)
    right_is_categorical = isinstance(rtype, CategoricalDtype)
    if left_is_categorical and right_is_categorical:
        return _match_categorical_dtypes_both(lcol, rcol, how)  # type: ignore[arg-type]
    elif left_is_categorical or right_is_categorical:
        cat, other = (lcol, rcol) if left_is_categorical else (rcol, lcol)
        assert isinstance(cat, CategoricalColumn)
        categories = cat.categories.dtype

        # Avoid truncating fractional keys or introducing spurious nulls
        # in semi/anti joins. Integral floats can use the exact integer type.
        promote = left_is_categorical and how in {"leftsemi", "leftanti"}
        if categories.kind in "iu" and other.dtype.kind == "f":
            # Arrow dtypes do not support the modulo in can_cast_safely.
            floats = other.astype(
                getattr(other.dtype, "numpy_dtype", other.dtype)
            )
            with floats.access(mode="read", scope="internal"):
                promote = not (
                    floats.is_all_null or floats.can_cast_safely(categories)
                )
        if isinstance(other, IntervalColumn) and isinstance(
            cat.categories, IntervalColumn
        ):
            if cat.categories.closed != other.closed:
                raise ValueError(
                    "Cannot match intervals with different closures"
                )
            # Casting to integer endpoints could truncate a fractional bound.
            subtype = find_common_type((cat.categories.subtype, other.subtype))
            common_type = IntervalDtype(subtype, other.closed)
        elif promote or (categories.kind == "f" and other.dtype.kind in "iu"):
            # A narrow float category cannot represent all integer keys.
            common_type = find_common_type((categories, other.dtype))
        else:
            common_type = get_dtype_of_same_kind(other.dtype, categories)

        # Decode first to retain the mask on nullable integer categories.
        decoded = _decode_categorical_key(cat).astype(common_type)
        other = other.astype(common_type)
        return (decoded, other) if left_is_categorical else (other, decoded)

    if is_dtype_equal(ltype, rtype):
        return lcol, rcol

    if isinstance(
        ltype, (Decimal32Dtype, Decimal64Dtype, Decimal128Dtype)
    ) or isinstance(rtype, (Decimal32Dtype, Decimal64Dtype, Decimal128Dtype)):
        raise TypeError(
            "Decimal columns can only be merged with decimal columns "
            "of the same precision and scale"
        )

    if (
        is_dtype_obj_numeric(ltype)
        and is_dtype_obj_numeric(rtype)
        and not (ltype.kind == "m" or rtype.kind == "m")
    ):
        if ltype.kind == rtype.kind:
            try:
                common_type = max(ltype, rtype)
            except TypeError:
                # e.g. numpy bool and pandas BooleanDtype both have kind "b"
                # but are not orderable via ``>``; fall back to the
                # type-promotion helper that understands extension dtypes.
                common_type = find_common_type((ltype, rtype))
        else:
            common_type = find_common_type((ltype, rtype))
    elif (ltype.kind == "M" and rtype.kind == "M") or (
        ltype.kind == "m" and rtype.kind == "m"
    ):
        # An empty key can adopt the other unit without risking overflow.
        if not len(rcol):
            return lcol, rcol.astype(ltype)
        if not len(lcol):
            return lcol.astype(rtype), rcol
        # Compare at the finer resolution without filling NaT with an integer.
        common_type = max(ltype, rtype)
        return lcol.astype(common_type), rcol.astype(common_type)
    elif ltype.kind in "mM" and not rcol.fillna(0).can_cast_safely(ltype):
        raise TypeError(
            f"Cannot join between {ltype} and {rtype}, please type-cast both "
            "columns to the same type."
        )
    elif rtype.kind in "mM" and not lcol.fillna(0).can_cast_safely(rtype):
        raise TypeError(
            f"Cannot join between {rtype} and {ltype}, please type-cast both "
            "columns to the same type."
        )

    if how == "left" and rcol.fillna(0).can_cast_safely(ltype):
        return lcol, rcol.astype(ltype)
    if common_type is None:
        if is_dtype_obj_string(ltype) and is_dtype_obj_string(rtype):
            common_type = find_common_type((ltype, rtype))
        else:
            common_type = np.dtype(np.float64)
    return lcol.astype(common_type), rcol.astype(common_type)


def _match_categorical_dtypes_both(
    lcol: CategoricalColumn, rcol: CategoricalColumn, how: str
) -> tuple[ColumnBase, ColumnBase]:
    ltype, rtype = lcol.dtype, rcol.dtype

    # when both are ordered and both have the same categories,
    # no casting required:
    if ltype._internal_eq(rtype):
        return lcol, rcol

    # Merging categorical variables when only one side is ordered is
    # ambiguous and not allowed.
    if ltype.ordered != rtype.ordered:
        raise TypeError(
            "Merging on categorical variables with mismatched"
            " ordering is ambiguous"
        )

    if ltype.ordered and rtype.ordered:
        # if we get to here, categories must be what causes the
        # dtype equality check to fail. And we can never merge
        # two ordered categoricals with different categories
        raise TypeError(
            f"{how} merge between categoricals with "
            "different categories is only valid when "
            "neither side is ordered"
        )

    if (
        isinstance(lcol.categories, IntervalColumn)
        and isinstance(rcol.categories, IntervalColumn)
        and lcol.categories.dtype != rcol.categories.dtype
    ):
        # Decode one side to reuse the interval closure and endpoint checks.
        return _match_join_keys(_decode_categorical_key(lcol), rcol, how)

    if how in {"leftsemi", "leftanti"}:
        # These join types have no pandas equivalent; decategorize both sides
        # to a common type to compare values.
        return _match_join_keys(
            lcol._get_decategorized_column(),
            rcol._get_decategorized_column(),
            how,
        )

    if ltype._internal_eq(rtype, strict=False):
        # Categories match up to permutation (same set, both unordered).
        # pandas keeps the result categorical; re-encode both to a unified
        # CategoricalDtype so the join compares by value rather than by code.
        # Decategorize first: a categorical->categorical astype is a no-op
        # here because ``CategoricalDtype.__eq__`` treats permuted categories
        # as equal, which would leave the codes (and thus the join) misaligned.
        common = find_common_type((ltype, rtype))
        return (
            lcol._get_decategorized_column().astype(common),
            rcol._get_decategorized_column().astype(common),
        )

    # Different category sets: pandas decategorizes both sides to their common
    # categories dtype (the result is not categorical), for every join type.
    common_type = find_common_type(
        (ltype.categories.dtype, rtype.categories.dtype)
    )
    return (
        lcol._get_decategorized_column().astype(common_type),
        rcol._get_decategorized_column().astype(common_type),
    )


def _coerce_to_tuple(obj):
    if isinstance(obj, Iterable) and not isinstance(obj, str):
        return tuple(obj)
    else:
        return (obj,)
