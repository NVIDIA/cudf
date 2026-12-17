# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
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
    "name",
    ["__index_level_0__", "__index_level_1__", "__index_level_x__", "rows"],
)
@pytest.mark.parametrize("kind", ["range", "named", "unnamed"])
def test_from_arrow_logical_index_name(name, kind, monkeypatch):
    with disable_module_accelerator():
        index = (
            pd.RangeIndex(5, 9, 2, name=name)
            if kind == "range"
            else pd.Index([9, 3], name=name)
        )
        table = pa.Table.from_pandas(pd.DataFrame({"a": [1, 2]}, index=index))
        if kind == "unnamed":
            metadata = table.schema.pandas_metadata
            metadata["columns"][-1]["name"] = None
            table = table.replace_schema_metadata(
                {b"pandas": json.dumps(metadata)}
            )
        expected = pd.DataFrame.from_arrow(table)
        expected_reset = expected.reset_index()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(table)
    assert actual._fsproxy_state is _State.FAST
    reset = actual.reset_index()
    assert reset._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
        pd.testing.assert_frame_equal(reset._fsproxy_slow, expected_reset)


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


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("dtype", [object, str])
def test_from_arrow_unicode_column_axis(dtype, monkeypatch):
    with disable_module_accelerator():
        source = pd.DataFrame([[1]], columns=pd.Index(["a"], dtype=dtype))
        table = pa.Table.from_pandas(source)
        expected = pd.DataFrame.from_arrow(data=table)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(data=table)
    assert actual._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_index_equal(
            actual._fsproxy_slow.columns, expected.columns, exact=True
        )
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("values", [[1], [True, None]])
@pytest.mark.parametrize("strict", [False, True])
def test_from_arrow_rejects_table_keyword(values, strict, monkeypatch):
    table = pa.table({"a": values})
    if strict:
        monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    else:
        monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    for kwargs in ({"table": table}, {"data": table, "table": table}):
        with disable_module_accelerator(), pytest.raises(TypeError):
            pd.DataFrame.from_arrow(**kwargs)
        with pytest.raises(TypeError, match="table"):
            xpd.DataFrame.from_arrow(**kwargs)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
def test_from_arrow_nullable_boolean_keyword(monkeypatch):
    table = pa.table({"a": [True, None]})
    with disable_module_accelerator():
        expected = pd.DataFrame.from_arrow(table)
    monkeypatch.delenv("CUDF_PANDAS_FAIL_ON_FALLBACK", raising=False)
    actual = xpd.DataFrame.from_arrow(data=table)
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("resolved", [False, True])
def test_from_arrow_restore_after_patch(monkeypatch, resolved):
    original = pd.DataFrame.__dict__["from_arrow"]
    saved = (
        xpd.DataFrame.from_arrow
        if resolved
        else xpd.DataFrame.__dict__["from_arrow"]
    )
    with monkeypatch.context() as patch:
        patch.setattr(xpd.DataFrame, "from_arrow", lambda data: None)
        assert pd.DataFrame.from_arrow(None) is None
        xpd.DataFrame.from_arrow = saved
        assert pd.DataFrame.__dict__["from_arrow"] is original

        # A native pandas call must stay outside the accelerator even for
        # data that would require fallback through the proxy.
        table = pa.table({"a": [True, None]})
        patch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        with disable_module_accelerator():
            assert type(pd.DataFrame.from_arrow(table)) is pd.DataFrame


@pytest.mark.skipif(not PANDAS_GE_31, reason="pandas 3.1 Arrow conversion")
@pytest.mark.parametrize("label", ["a", 7])
def test_from_arrow_column_label_promotion(label, monkeypatch):
    with disable_module_accelerator():
        table = pa.Table.from_pandas(pd.DataFrame())
        expected = pd.DataFrame.from_arrow(table)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    actual = xpd.DataFrame.from_arrow(table)
    for key in (label, 7 if label == "a" else "a"):
        actual[key] = []
        assert actual._fsproxy_state is _State.FAST
        with disable_module_accelerator():
            expected[key] = []
            pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
