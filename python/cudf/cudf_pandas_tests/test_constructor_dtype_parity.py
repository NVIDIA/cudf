# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import NotImplementedFallbackError, _State
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("dtype", [">i4", ">i8", ">f8"])
@pytest.mark.parametrize("box", ["series", "frame", "dict"])
def test_non_native_byteorder_constructor(dtype, box):
    def construct(module):
        values = np.array([0, 256], dtype=dtype)
        series = module.Series(values, dtype=dtype)
        if box == "series":
            return series
        if box == "dict":
            return module.DataFrame({"a": series, "b": series.copy()})
        return module.DataFrame(pd.DataFrame({"a": pd.Series(values)}))

    expected = construct(pd)
    actual = construct(xpd)
    assert_eq(actual._fsproxy_slow, expected)
    assert_eq(
        actual.as_gpu_object(),
        expected.astype(np.dtype(dtype).newbyteorder("=")),
    )
    selected = actual if box == "series" else actual["a"]
    expected_selected = expected if box == "series" else expected["a"]
    assert selected.dtype == expected_selected.dtype
    assert selected.tolist() == [0, 256]


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 constructor axis isolation"
)
def test_shared_constructor_axes_have_independent_names(monkeypatch):
    labels = xpd.Index(["a", "b"])
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = xpd.DataFrame([[1, 2], [3, 4]], index=labels, columns=labels)
    result.index.name = "rows"
    assert result.columns.name is None
    assert labels.name is None


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion policy"
)
def test_from_arrow_uses_pandas_conversion_policy(monkeypatch):
    table = pa.table({"a": pa.array(["a", "b", None])})
    with ExitStack() as stack:
        with pytest.warns(
            pd.errors.Pandas4Warning, match="future.infer_string"
        ):
            stack.enter_context(
                pd.option_context("future.infer_string", False)
            )
        with disable_module_accelerator():
            expected = pd.DataFrame.from_arrow(table)
        with monkeypatch.context() as patch:
            patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
            with pytest.raises(
                NotImplementedFallbackError, match="pandas dtype handling"
            ):
                xpd.DataFrame.from_arrow(table)
        monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = xpd.DataFrame.from_arrow(table)
        assert actual._fsproxy_state is _State.SLOW
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
    assert actual["a"].dtype == expected["a"].dtype


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion policy"
)
@pytest.mark.parametrize("values", [[1, 2], [1, None], ["a", None]])
def test_from_arrow_supported_stays_on_gpu(values, monkeypatch):
    table = pa.table({"a": values})
    with disable_module_accelerator():
        expected = pd.DataFrame.from_arrow(table)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(table)
    assert actual._fsproxy_state is _State.FAST
    assert actual._fsproxy_wrapped["a"].dtype == expected["a"].dtype
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("box", ["frame", "series"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_pandas_byteorder_native_override_stays_on_gpu(
    box, wrapped, monkeypatch
):
    source = pd.Series(np.array([1, 256], dtype=">i4"), name="a")
    if box == "frame":
        source = source.to_frame()
    expected = pd.DataFrame(source, dtype="float64")
    if wrapped:
        with monkeypatch.context() as setup:
            setup.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
            source = (
                xpd.DataFrame(source) if box == "frame" else xpd.Series(source)
            )
        assert source._fsproxy_state is _State.SLOW
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(source, dtype="float64")
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
def test_from_arrow_preserves_duplicate_names(monkeypatch):
    table = pa.Table.from_arrays([[1, 2], [3, 4]], names=["a", "a"])
    with disable_module_accelerator():
        expected = pd.DataFrame.from_arrow(table)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with pytest.raises(
            NotImplementedFallbackError, match="unique column names"
        ):
            xpd.DataFrame.from_arrow(table)
    with monkeypatch.context() as fallback:
        fallback.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = xpd.DataFrame.from_arrow(table)
    assert actual._fsproxy_state is _State.SLOW
    assert_eq(actual._fsproxy_wrapped, expected)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("columns", [["ok"], ["missing", "ok"], []])
def test_frame_projection_skips_non_native_column(
    wrapped, columns, monkeypatch
):
    source = pd.DataFrame(
        {"be": np.array([1, 256], dtype=">i4"), "ok": [2, 3]}
    )
    expected = pd.DataFrame(source, columns=columns)
    if wrapped:
        with monkeypatch.context() as setup:
            setup.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
            source = xpd.DataFrame(source)
        assert source._fsproxy_state is _State.SLOW
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame(source, columns=columns)
    assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize(
    "index,columns", [(None, ["b"]), ([10], ["b"]), (None, []), ([10], [])]
)
def test_frame_projection_skips_non_native_series(
    wrapped, index, columns, monkeypatch
):
    source = pd.Series(np.array([1, 256], dtype=">i4"), index=[4, 8], name="a")
    expected = pd.DataFrame(source, index=index, columns=columns)
    if wrapped:
        with monkeypatch.context() as setup:
            setup.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
            source = xpd.Series(source)
        assert source._fsproxy_state is _State.SLOW
    if index is not None and columns:
        # pandas pads the object column with NaN, which cuDF cannot store.
        monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = xpd.DataFrame(source, index=index, columns=columns)
        assert actual._fsproxy_state is _State.SLOW
    else:
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.DataFrame(source, index=index, columns=columns)
        assert actual._fsproxy_state is _State.FAST
    assert_eq(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(6, 10, 2, name="rows"),
        pd.Index([9, 3], name="rows"),
        pd.Index([9, 3]),
        pd.Index([True, False], name="rows"),
        pd.DatetimeIndex(["2001-01-01", "2024-01-01"], name="rows"),
    ],
)
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_from_arrow_index_metadata(index, unit, monkeypatch):
    with disable_module_accelerator():
        source = pd.DataFrame(
            {
                "value": [1.5, 2.5],
                "flag": [True, False],
                "time": np.array(
                    ["2024-01-01T12:00:12.987654321", "NaT"],
                    dtype=f"M8[{unit}]",
                ),
            },
            index=index,
        )
        source.columns.name = "columns"
        table = pa.Table.from_pandas(source)
        expected = pd.DataFrame.from_arrow(data=table)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(data=table)
    assert actual._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize(
    "source",
    [
        pd.DataFrame({"a": pd.array([1, None], dtype="Int64")}),
        pd.DataFrame({"a": pd.array([True, False], dtype="boolean")}),
        pd.DataFrame({"a": pd.array([True, None], dtype="boolean")}),
        pd.DataFrame({4: [1, 2]}),
    ],
)
def test_from_arrow_requires_metadata_conversion(source, monkeypatch):
    with disable_module_accelerator():
        table = pa.Table.from_pandas(source)
        expected = pd.DataFrame.from_arrow(table)
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    actual = xpd.DataFrame.from_arrow(table)
    assert actual._fsproxy_state is _State.SLOW
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(NotImplementedFallbackError, match="schema handling"):
        xpd.DataFrame.from_arrow(table)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("as_index", [False, True])
def test_from_arrow_restores_timezone_from_pandas_metadata(
    as_index, monkeypatch
):
    with disable_module_accelerator():
        frame = pd.DataFrame(
            {
                "time": pd.date_range(
                    "2001", periods=2, tz="US/Eastern", unit="ns"
                ),
                "value": [1, 2],
            }
        )
        if as_index:
            frame = frame.set_index("time")
        table = pa.Table.from_pandas(frame)
        i = table.schema.get_field_index("time")
        table = table.set_column(
            i, "time", table.column(i).cast(pa.timestamp("ns"))
        )
        expected = pd.DataFrame.from_arrow(table)
    with monkeypatch.context() as fallback:
        fallback.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = xpd.DataFrame.from_arrow(table)
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("convert", ["as_gpu_object", "from_pandas"])
def test_non_native_frame_explicit_gpu_handoff(convert):
    import cudf

    source = pd.DataFrame(
        {
            "foreign": np.array([1, 256], dtype=">i4"),
            "native": [5, 8],
        },
        index=[8, 2],
    )
    frame = xpd.DataFrame(source)
    assert frame._fsproxy_state is _State.SLOW
    actual = (
        frame.as_gpu_object()
        if convert == "as_gpu_object"
        else cudf.from_pandas(frame)
    )
    assert isinstance(actual, cudf.DataFrame)
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(
            actual.to_pandas(), source.astype({"foreign": "=i4"})
        )
        pd.testing.assert_frame_equal(frame._fsproxy_slow, source)
    assert frame._fsproxy_state is _State.SLOW


@pytest.mark.parametrize(
    "wall,policy",
    [("2024-03-31 02:30", "nonexistent"), ("2024-10-27 02:30", "ambiguous")],
)
def test_datetime_index_default_localization_errors(wall, policy, monkeypatch):
    zone = "Europe/Paris"
    other_policy = "ambiguous" if policy == "nonexistent" else "nonexistent"
    for module in (pd, xpd):
        idx = module.DatetimeIndex([wall])
        with pytest.raises(ValueError):
            idx.tz_localize(zone)
        with pytest.raises(ValueError):
            idx.tz_localize(zone, **{other_policy: "NaT"})
    expected = pd.DatetimeIndex([wall]).tz_localize(zone, **{policy: "NaT"})
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    idx = xpd.DatetimeIndex([wall])
    with pytest.raises(
        NotImplementedFallbackError, match="offending local timestamp"
    ):
        idx.tz_localize(zone, **{other_policy: "NaT"})
    actual = idx.tz_localize(zone, **{policy: "NaT"})
    assert actual._fsproxy_state is _State.FAST
    assert_eq(expected, actual._fsproxy_slow)


@pytest.mark.parametrize(
    "left_order,right_order",
    [
        ([0, 1, 1, 2], [0, 1, 1, 2]),
        ([0, 1, 1, 2], [2, 1, 3, 1]),
        ([], [2, 1, 1]),
        ([0, 0, 4], [0, 1, 4]),
        ([4, 1, 4], []),
        ([1, 3, 0, 2], [1, 3, 0, 2]),
        ([3, 2, 1, 0], [3, 2, 1, 0]),
    ],
)
def test_irregular_mixed_timezone_arithmetic(
    left_order, right_order, monkeypatch
):
    import cudf

    with disable_module_accelerator():
        idx = pd.date_range(
            "2024-03-09", periods=4, freq="24h", tz="US/Eastern"
        )
        if 4 in left_order or 4 in right_order:
            idx = idx.insert(len(idx), pd.NaT)
        left = pd.DataFrame(
            {"a": range(len(left_order))},
            index=idx.take(left_order).rename("left"),
        )
        right = pd.DataFrame(
            {"a": np.arange(len(right_order)) * 10},
            index=idx.take(right_order)
            .tz_convert("Europe/Moscow")
            .rename("right"),
        )
        expected = left + right
    left_gpu = xpd.DataFrame._fsproxy_wrap(cudf.from_pandas(left), None)
    right_gpu = xpd.DataFrame._fsproxy_wrap(cudf.from_pandas(right), None)
    with monkeypatch.context() as patch:
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = left_gpu + right_gpu
    assert result._fsproxy_state is _State.FAST
    pd.testing.assert_frame_equal(result._fsproxy_slow, expected)


@pytest.mark.parametrize("kind", ["Index", "Series", "DataFrame"])
def test_frequency_bearing_pandas_proxy_explicit_gpu_transfer(kind):
    import cudf

    index = pd.date_range("2024-01-01", periods=4, freq="12h", name="when")
    if kind == "Series":
        source = pd.Series(range(4), index=index, name="value")
    elif kind == "DataFrame":
        source = pd.DataFrame({"value": range(4)}, index=index)
    else:
        source = index
    proxy = getattr(xpd, type(source).__name__)._fsproxy_wrap(source, None)
    if kind != "Index":
        actual = proxy.loc["2024-01-01"]
        assert_eq(actual._fsproxy_slow, source.loc["2024-01-01"])
    direct = proxy.as_gpu_object()
    assert_eq(direct, source)
    assert (direct if kind == "Index" else direct.index).freq == index.freq
    assert_eq(cudf.from_pandas(proxy), source)
    assert proxy._fsproxy_state is _State.SLOW


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("offset", ["ME", "custom"])
def test_pandas_backed_reduction_preserves_frequency(
    axis, offset, monkeypatch
):
    if offset == "custom":
        offset = pd.offsets.CustomBusinessDay(holidays=["2024-03-11"])
    labels = pd.date_range(
        "2024-03-08", periods=4, freq=offset, tz="US/Eastern", name="when"
    )
    values = np.arange(16).reshape(4, 4)
    source = pd.DataFrame(
        values,
        columns=labels if axis == 0 else None,
        index=labels if axis == 1 else None,
    )
    proxy = xpd.DataFrame._fsproxy_wrap(source, None)
    with monkeypatch.context() as patch:
        patch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
        actual = proxy.sum(axis=axis)._fsproxy_slow
    with disable_module_accelerator():
        pd.testing.assert_series_equal(actual, source.sum(axis=axis))
    assert actual.index.freq == labels.freq
    assert proxy._fsproxy_state is _State.SLOW


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("offset,size", [(0, 3), (1, 2), (0, 0)])
def test_from_arrow_keeps_rows_without_columns(offset, size, monkeypatch):
    table = pa.table({"a": [0, 1, 2]}).select([]).slice(offset, size)
    with disable_module_accelerator():
        expected = pd.DataFrame.from_arrow(data=table)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(data=table)
    assert actual._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
