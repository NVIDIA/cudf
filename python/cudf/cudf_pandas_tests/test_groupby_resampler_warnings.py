# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings
from contextlib import nullcontext

import numpy as np
import pandas as xpd
import pytest

import cudf
from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize(
    "tuple_column",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not PANDAS_GE_31,
                reason="pandas 3.1 Resampler tuple validation",
            ),
        ),
    ],
)
def test_resampler_tuple_warning(tuple_column, monkeypatch):
    recorded = []
    results = []
    for module in (pd, xpd):
        data = (
            {("a", "b"): [1, 2]}
            if tuple_column
            else {"a": [1, 2], "b": [3, 4]}
        )
        source = module.DataFrame(
            data, index=module.date_range("2020-01-01", periods=2)
        )
        # A literal tuple label whose components are absent raises in both
        # backends. Allow fallback there to compare pandas' public error.
        if module is xpd and PANDAS_GE_31 and not tuple_column:
            monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = source.resample("2D")[("a", "b")].sum()
            except TypeError as error:
                result = (type(error), str(error))
        results.append(result)
        recorded.append([(type(w.message), str(w.message)) for w in caught])
    assert recorded[0] == recorded[1]
    if tuple_column:
        assert results[0] == results[1]
    else:
        assert_eq(results[0], results[1]._fsproxy_slow)


def test_groupby_duplicate_level_name_warning(monkeypatch):
    if PANDAS_GE_31:
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    recorded = []
    results = []
    for module in (pd, xpd):
        index = module.MultiIndex.from_tuples(
            [(1, 10), (1, 20), (2, 30)], names=[1, 0]
        )
        index.names = ["f", "f"]
        source = module.DataFrame(
            {"a": [1, 1, 2], "b": [3, 4, 5]}, index=index
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = source.groupby("f").sum()
        results.append(result)
        recorded.append([(type(w.message), str(w.message)) for w in caught])
    assert recorded[0] == recorded[1]
    assert_eq(results[0], results[1]._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="tuple selection on a resampler")
@pytest.mark.parametrize(
    "rows, freq, error",
    [(2, "2D", None), (2, "1D", IndexError), (3, "2D", ValueError)],
)
def test_resampler_tuple_boolean_labels(rows, freq, error):
    def select(module):
        data = {True: range(rows), False: range(5, 5 + rows)}
        frame = module.DataFrame(
            data, index=module.date_range("2024-01-01", periods=rows)
        )
        with pytest.warns(pd.errors.Pandas4Warning, match="tuple"):
            return frame.resample(freq)[(False, True)].sum()

    if error is None:
        assert_eq(select(pd), select(xpd)._fsproxy_slow, check_freq=False)
    else:
        for module in (pd, xpd):
            with pytest.raises(error):
                select(module)


@pytest.mark.skipif(not PANDAS_GE_31, reason="tuple selection on a resampler")
@pytest.mark.parametrize("warning_filter", ["always", "error"])
def test_resampler_tuple_missing_column_labels(warning_filter):
    results = []
    index = pd.date_range("2024-01-01", periods=2).to_numpy()
    for module in (pd, xpd):
        source = module.DataFrame({"a": [1, 2]}, index=index)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter(warning_filter, pd.errors.Pandas4Warning)
            expected = (
                pd.errors.Pandas4Warning
                if warning_filter == "error"
                else KeyError
            )
            with pytest.raises(expected) as exc:
                source.resample("2D")[(True, True)]
        results.append(
            (str(exc.value), [(w.category, str(w.message)) for w in caught])
        )
    assert results[0] == results[1]


@pytest.mark.skipif(not PANDAS_GE_31, reason="tuple selection on a resampler")
def test_series_resampler_tuple_is_not_column_selection():
    for module in (pd, xpd):
        index = module.date_range("2024-01-01", periods=2)
        with (
            pytest.warns(pd.errors.Pandas4Warning, match="tuple"),
            pytest.raises(AttributeError, match="columns"),
        ):
            module.Series([1, 2], index=index).resample("1D")[
                (index[1], index[0])
            ]


def test_resampler_literal_tuple_with_compatibility_disabled(monkeypatch):
    key = ("a", "b")
    data = {"a": [1, 2], "b": [3, 4], "c": [10, 20]}
    columns = pd.Index(["a", "b", key], tupleize_cols=False)
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    with cudf.option_context("mode.pandas_compatible", False):
        source = xpd.DataFrame(data, index=dates)
        native = cudf.DataFrame(data, index=dates)
        native.columns = columns
        source.columns = columns
        expected = native.resample("2D")[key].sum()
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = source.resample("2D")[key].sum()
        assert_eq(result.as_gpu_object(), expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 tuple selection")
@pytest.mark.parametrize("components", [False, True])
def test_resampler_literal_tuple_matches_pandas(components, monkeypatch):
    from cudf.pandas import _logger

    key = ("a", "b")
    columns = pd.Index(
        ["a", "b", key] if components else [key], tupleize_cols=False
    )
    values = [[1, 2, 10], [3, 4, 20]] if components else [[10], [20]]
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    logged = []
    monkeypatch.setattr(
        _logger, "log_fallback", lambda *args: logged.append(args)
    )

    def select(module):
        source = module.DataFrame(values, columns=columns, index=dates)
        grouped = source.resample("2D")
        with (
            monkeypatch.context() as context,
            pytest.warns(pd.errors.Pandas4Warning, match="tuple"),
        ):
            context.setenv("LOG_FAST_FALLBACK", "1")
            if not components:
                with pytest.raises(KeyError) as err:
                    grouped[key]
                return str(err.value)
            return grouped[key].sum()

    expected = select(pd)
    actual = select(xpd)
    assert not logged
    if components:
        assert_eq(expected, actual._fsproxy_slow)
    else:
        assert expected == actual


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("box", [list, tuple, np.array, "Series", "Index"])
@pytest.mark.parametrize(
    "mask,op",
    [
        ([False, True], "sum"),
        ([False, True], "count"),
        ([False, False], "size"),
        ([False, True, True, True], "sum"),
        ([False, True, True, True], "size"),
        ([False, True, True, True], "mean"),
    ],
)
def test_resampler_boolean_row_subset_keeps_bins(box, mask, op, monkeypatch):
    dates = pd.date_range("2024-01-01", periods=len(mask)).to_numpy()
    if len(mask) > 2:
        dates = dates[::-1].copy()
    data = {True: range(len(mask)), False: range(5, 5 + len(mask))}

    def select(module):
        source = module.DataFrame(data, index=dates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
            key = (
                getattr(module, box)(mask)
                if isinstance(box, str)
                else box(mask)
            )
            return getattr(source.resample("2D")[key], op)()

    expected = select(pd)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = select(xpd)
    assert_eq(expected, result._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize(
    "key,error_type",
    [
        (("a", "b"), TypeError),
        (["a"], TypeError),
        (np.array(["a"]), TypeError),
        ("Index", KeyError),
        ("Series", TypeError),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_resampler_prefix_validated_before_dispatch(
    monkeypatch, key, error_type, strict
):
    from cudf.pandas import _logger

    logged = []
    columns = pd.MultiIndex.from_tuples([("a", "b", "x"), ("a", "b", "y")])
    dates = pd.date_range("2024-01-01", periods=2).to_numpy()
    errors = []
    for module in (pd, xpd):
        source = module.DataFrame(
            [[1, 2], [3, 4]], columns=columns, index=dates
        )
        grouped = source.resample("2D")
        labels = getattr(module, key)(["a"]) if isinstance(key, str) else key
        with (
            monkeypatch.context() as context,
            pytest.warns(pd.errors.Pandas4Warning, match="tuple")
            if isinstance(key, tuple)
            else nullcontext(),
            pytest.raises(error_type) as error,
        ):
            context.setattr(
                _logger, "log_fallback", lambda *args: logged.append(args)
            )
            context.setenv("LOG_FAST_FALLBACK", "1")
            context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", str(int(strict)))
            grouped[labels]
        errors.append(str(error.value))
    assert errors[0] == errors[1]
    assert not logged


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("op", ["cumsum", "cumprod", "cummin", "cummax"])
def test_masked_resampler_null_scan(monkeypatch, op):
    dates = pd.date_range("2026-01-01", periods=3, freq="h").to_numpy()
    data = {True: [1.0, np.nan, 3.0], False: [4.0, 5.0, 6.0]}

    def scan(module):
        frame = module.DataFrame(data, index=dates)
        return frame.resample("D")[[True, True, False]].agg(op)

    expected = scan(pd)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = scan(xpd)
    assert_eq(expected, result._fsproxy_slow)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 resampler selection")
@pytest.mark.parametrize("op", ["first", "last"])
@pytest.mark.parametrize(
    "dtype", ["int64[pyarrow]", "string[python]", "string[pyarrow]"]
)
def test_masked_resampler_first_last_extensions(monkeypatch, op, dtype):
    index = pd.date_range("2026-01-01", periods=3, freq="h").to_numpy()

    data = {True: [1, 2, 3], False: [4, 5, 6]}
    frame = pd.DataFrame(data, dtype=dtype, index=index)
    expected = getattr(frame.iloc[:2].resample("D"), op)()
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        source = xpd.DataFrame(data, dtype=dtype, index=index)
        result = getattr(source.resample("D")[[True, True, False]], op)()
    assert_eq(expected, result._fsproxy_slow)
