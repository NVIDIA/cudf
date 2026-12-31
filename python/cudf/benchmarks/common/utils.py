# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Common utilities for fixture creation and benchmarking."""

import inspect
import string
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any

import pytest
from config import (
    NUM_COLS,
    NUM_COLS_FIXTURES,
    NUM_ROWS,
    NUM_ROWS_FIXTURES,
    cudf,
    cupy,
)

random_state = cupy.random.RandomState(42)
column_generators: Mapping[str, Callable[[int], Any]] = MappingProxyType(
    {
        "int": lambda nr: random_state.randint(low=0, high=100, size=nr),
        "float": lambda nr: random_state.rand(nr),
    }
)

_CLASS_EXPANSION: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "column": ("column",),
        "series": ("series",),
        "index": ("index",),
        "dataframe": ("dataframe",),
        "indexedframe": ("series", "dataframe"),
        "frame_or_index": ("series", "dataframe", "index"),
    }
)


@dataclass(frozen=True, slots=True)
class _ObjectSpec:
    cls: str
    dtype: str
    nulls: bool
    cols: int | None
    rows: int

    def param_id(self) -> str:
        null_str = "true" if self.nulls else "false"
        col_str = f"_cols_{self.cols}" if self.cols is not None else ""
        return (
            f"{self.cls}_dtype_{self.dtype}_nulls_{null_str}"
            f"{col_str}_rows_{self.rows}"
        )


def make_gather_map(len_gather_map: Real, len_column: Real, how: str) -> Any:
    """Create a gather map based on "how" you'd like to gather from input.
    - sequence: gather the first `len_gather_map` rows, the first thread
                collects the first element
    - reverse:  gather the last `len_gather_map` rows, the first thread
                collects the last element
    - random:   create a pseudorandom gather map

    `len_gather_map`, `len_column` gets rounded to integer.
    """
    n_gather = round(float(len_gather_map))
    n_column = round(float(len_column))

    rstate = cupy.random.RandomState(seed=0)
    if how == "sequence":
        return cudf.Series(cupy.arange(0, n_gather))
    elif how == "reverse":
        return cudf.Series(
            cupy.arange(n_column - 1, n_column - n_gather - 1, -1)
        )
    elif how == "random":
        return cudf.Series(rstate.randint(0, n_column, n_gather))
    raise ValueError(
        f"Unsupported value for 'how': {how!r}. "
        "'how' must be 'sequence', 'reverse', or 'random'. "
        "Pass one of those values."
    )


def make_boolean_mask_column(size: int) -> Any:
    rstate = cupy.random.RandomState(seed=0)
    return cudf.core.column.as_column(rstate.randint(0, 2, size).astype(bool))


def build_object(spec: _ObjectSpec) -> Any:
    """Construct a fresh cuDF/pandas benchmark object from an `_ObjectSpec`."""
    column_generator = column_generators[spec.dtype]
    if spec.cls == "series":
        s = cudf.Series(column_generator(spec.rows))
        if spec.nulls:
            s.iloc[::2] = None
        return s
    if spec.cls == "index":
        if spec.nulls:
            raise ValueError(
                "Unsupported spec for 'index': nulls=True. "
                "Index fixtures do not support nullable data. "
                "Pass nulls=False."
            )
        return cudf.Index(column_generator(spec.rows))
    if spec.cls == "dataframe":
        if spec.cols is None:
            raise ValueError(
                "Unsupported spec for 'dataframe': cols=None. "
                "DataFrame fixtures require an explicit column count. "
                "Pass a positive integer for 'cols'."
            )
        if spec.cols > len(string.ascii_lowercase):
            raise ValueError(
                f"Unsupported value for 'cols': {spec.cols}. "
                f"DataFrame fixtures support at most "
                f"{len(string.ascii_lowercase)} columns. "
                f"Pass cols <= {len(string.ascii_lowercase)}."
            )
        df = cudf.DataFrame(
            {
                string.ascii_lowercase[i]: column_generator(spec.rows)
                for i in range(spec.cols)
            }
        )
        if spec.nulls:
            df.iloc[::2, :] = None
        return df
    raise ValueError(
        f"Unsupported object class {spec.cls!r} in build_object. "
        "build_object only supports 'series', 'index', and 'dataframe'. "
        "Use the 'column' fixture in internal/conftest.py for 'column' "
        "objects."
    )


def _iter_specs(
    cls_name: str,
    dtypes: Sequence[str],
    nulls: bool | None,
    col_values: Sequence[int],
    row_values: Sequence[int],
) -> Iterator[_ObjectSpec]:
    for target_cls in _CLASS_EXPANSION[cls_name]:
        null_values = (
            (False,)
            if target_cls == "index"
            else ((False, True) if nulls is None else (nulls,))
        )
        target_cols: Sequence[int | None] = (
            col_values if target_cls == "dataframe" else (None,)
        )
        for dt in dtypes:
            for null_flag in null_values:
                for nc in target_cols:
                    for nr in row_values:
                        yield _ObjectSpec(
                            cls=target_cls,
                            dtype=dt,
                            nulls=null_flag,
                            cols=nc,
                            rows=nr,
                        )


def benchmark_with_object(
    cls: str | type,
    *,
    dtype: str | Iterable[str] = "int",
    nulls: bool | None = None,
    cols: int | None = None,
    rows: int | None = None,
) -> pytest.MarkDecorator:
    """Parametrize a benchmark over standard cuDF/pandas object fixtures.

    Expands the requested object properties into lightweight specifications
    and returns a ``pytest.mark.parametrize(..., indirect=True)`` decorator
    targeting the fixture named ``cls`` (defined in ``conftest.py`` or
    ``internal/conftest.py``). Actual objects are constructed lazily inside
    function-scoped fixtures so each benchmark invocation receives a fresh
    object.

    Parameters
    ----------
    cls : str or type
        The class of object to test. May either be specified as the type
        itself, or using the name (as a string). If a string, the case is
        irrelevant as the string will be converted to all lowercase.
    dtype : str or Iterable[str], default 'int'
        The dtype or iterable of dtypes to use.
    nulls : bool, optional
        Whether to test nullable or non-nullable data. If None, both nullable
        and non-nullable data are included (except for Index, which only
        supports non-nullable data).
    cols : int, optional
        The number of columns. Only valid if cls == 'dataframe'. If None, use
        ``NUM_COLS`` from ``config.py``. Specifying multiple values is
        unsupported.
    rows : int, optional
        The number of rows. If None, use ``NUM_ROWS`` from ``config.py``.
        Specifying multiple values is unsupported.

    Raises
    ------
    ValueError
        If any argument is unsupported or incompatible with ``cls``.

    Examples
    --------
    # Note: As an internal function, this example is not meant for doctesting.

    @benchmark_with_object("dataframe", dtype="int", nulls=False)
    def bench_columns(benchmark, dataframe):
        benchmark(dataframe.columns)
    """
    if inspect.isclass(cls):
        cls_name = cls.__name__.lower()
    elif isinstance(cls, str):
        cls_name = cls.lower()
    else:
        supported = ", ".join(repr(c) for c in _CLASS_EXPANSION)
        raise ValueError(
            f"Unsupported type for 'cls': {type(cls).__name__} ({cls!r}). "
            f"'cls' must be a class or one of {supported}. "
            "Pass a supported class or class name."
        )

    if cls_name not in _CLASS_EXPANSION:
        supported = ", ".join(repr(c) for c in _CLASS_EXPANSION)
        raise ValueError(
            f"Unsupported value for 'cls': {cls_name!r}. "
            f"'cls' must be one of {supported}. "
            "Pass one of those names or the corresponding class."
        )

    dtypes = (
        (dtype,) if isinstance(dtype, str) else tuple(dict.fromkeys(dtype))
    )
    if not dtypes:
        supported = ", ".join(repr(k) for k in column_generators)
        raise ValueError(
            "Empty value for 'dtype': expected at least one dtype. "
            f"Supported dtypes are {supported}. "
            f"Pass one or more of {supported}."
        )
    invalid_dtypes = tuple(dt for dt in dtypes if dt not in column_generators)
    if invalid_dtypes:
        supported = ", ".join(repr(k) for k in column_generators)
        invalid_str = ", ".join(repr(dt) for dt in invalid_dtypes)
        raise ValueError(
            f"Unsupported value(s) for 'dtype': {invalid_str}. "
            f"Supported dtypes are {supported}. "
            f"Pass one or more of {supported}."
        )

    if nulls is not None and not isinstance(nulls, bool):
        raise ValueError(
            f"Unsupported value for 'nulls': {nulls!r}. "
            "'nulls' must be True, False, or None. "
            "Pass a bool or None."
        )
    if cls_name in ("index", "frame_or_index") and nulls is True:
        raise ValueError(
            f"Unsupported combination: cls={cls_name!r} with nulls=True. "
            "Index fixtures do not support nullable data. "
            "Pass nulls=False or nulls=None."
        )

    if cols is not None:
        if cls_name != "dataframe":
            raise ValueError(
                f"Unsupported argument 'cols={cols}' for cls={cls_name!r}. "
                "'cols' is only valid when cls == 'dataframe'. "
                "Remove 'cols' or pass cls='dataframe'."
            )
        if (
            not isinstance(cols, int)
            or isinstance(cols, bool)
            or cols not in NUM_COLS_FIXTURES
        ):
            valid_cols = ", ".join(str(x) for x in NUM_COLS_FIXTURES)
            raise ValueError(
                f"Unsupported value for 'cols': {cols!r}. "
                f"DataFrame fixtures only support cols in ({valid_cols}). "
                f"Pass one of {valid_cols} or None."
            )
        col_values: tuple[int, ...] = (cols,)
    else:
        col_values = tuple(NUM_COLS)

    if rows is not None:
        if (
            not isinstance(rows, int)
            or isinstance(rows, bool)
            or rows not in NUM_ROWS_FIXTURES
        ):
            valid_rows = ", ".join(str(x) for x in NUM_ROWS_FIXTURES)
            raise ValueError(
                f"Unsupported value for 'rows': {rows!r}. "
                f"{cls_name!r} fixtures only support rows in ({valid_rows}). "
                f"Pass one of {valid_rows} or None."
            )
        row_values: tuple[int, ...] = (rows,)
    else:
        row_values = tuple(NUM_ROWS)

    params = tuple(
        pytest.param(spec, id=spec.param_id())
        for spec in _iter_specs(
            cls_name, dtypes, nulls, col_values, row_values
        )
    )
    return pytest.mark.parametrize(cls_name, params, indirect=True)
