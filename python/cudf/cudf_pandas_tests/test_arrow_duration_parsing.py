# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas.fast_slow_proxy import (
    FallbackError,
    NotImplementedFallbackError,
    _slow_arg,
    _State,
)
from cudf.pandas.module_accelerator import disable_module_accelerator

_FAST_INTEGERS = (
    "42",
    "-7",
    "+7",
    "+1000000001",
    str(2**53 - 1),
    str(-(2**53 - 1)),
)
_FAST_CLOCKS = ("2 days 01:02:03", "1 days 00:00:00.0", "1 days 00:00:00.5")


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize(
    "value",
    [
        *_FAST_INTEGERS,
        *_FAST_CLOCKS,
        "1 day",
        "1.5",
        "1_000",
        "-92233720368547758080",
        str(2**53 + 1),
        str(2**63 - 1),
        str(-(2**63)),
        str(2**63),
        str(2**64 + 1),
        str(-(2**64) - 1),
    ],
)
def test_arrow_duration_parser_boundaries_match_pandas(unit, value):
    def convert():
        return (
            pd.Series(["11", value, None], dtype="string[pyarrow]")
            .iloc[1:]
            .astype(pd.ArrowDtype(pa.duration(unit)))
        )

    try:
        with disable_module_accelerator():
            expected = convert()
    except Exception as error:
        with pytest.raises(type(error)):
            convert()
        return

    actual = convert()
    if value in _FAST_CLOCKS or (PANDAS_GE_31 and value in _FAST_INTEGERS):
        assert actual._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("value", ["1 day", str(2**53 + 1), "invalid"])
@pytest.mark.parametrize("as_frame", [False, True])
def test_arrow_duration_ignore_uses_pandas_parser(value, as_frame):
    def convert():
        dtype = pd.ArrowDtype(pa.duration("ns"))
        data = pd.Series([value, None], dtype="string[pyarrow]")
        if as_frame:
            data = pd.DataFrame({"duration": data, "count": ["1", "2"]})
            dtype = {"duration": dtype, "count": "int64"}
        return data.astype(dtype, errors="ignore")

    with disable_module_accelerator():
        expected = convert()
    actual = convert()
    assert actual._fsproxy_state is _State.SLOW
    with disable_module_accelerator():
        if as_frame:
            pd.testing.assert_frame_equal(_slow_arg(actual), expected)
        else:
            pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("as_frame", [False, True])
def test_ignore_unsupported_list_cast_uses_pandas(as_frame):
    def convert():
        values = pd.Series(
            [[1], None], dtype=pd.ArrowDtype(pa.list_(pa.int64()))
        )
        if as_frame:
            values = values.to_frame()
        return values.astype(
            pd.ArrowDtype(pa.list_(pa.float64())), errors="ignore"
        )

    with disable_module_accelerator():
        expected = convert()
    actual = convert()
    assert actual._fsproxy_state is _State.SLOW
    with disable_module_accelerator():
        if as_frame:
            pd.testing.assert_frame_equal(_slow_arg(actual), expected)
        else:
            pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("copy", [None, True, False])
def test_astype_ignore_preserves_copy_warning(valid, copy):
    def convert():
        data = pd.Series(["1" if valid else "bad"])
        return data.astype("int64", copy, "ignore")

    with (
        disable_module_accelerator(),
        pytest.warns(pd.errors.Pandas4Warning) as reference,
    ):
        expected = convert()
    with pytest.warns(pd.errors.Pandas4Warning) as emitted:
        actual = convert()
    assert [str(w.message) for w in emitted] == [
        str(w.message) for w in reference
    ]
    assert emitted[0].filename == reference[0].filename
    assert emitted[0].lineno == reference[0].lineno
    assert actual._fsproxy_state is (_State.FAST if valid else _State.SLOW)
    with disable_module_accelerator():
        pd.testing.assert_series_equal(_slow_arg(actual), expected)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize(
    "value, state",
    [
        ("1 days 1:02:03", _State.FAST),
        ("0000001 days 00:00:00", _State.FAST),
        ("00000106751 days 23:47:16", _State.FAST),
        ("00000106751 days 23:47:17", _State.SLOW),
        ("000000000001 days 00:00:00", _State.SLOW),
        ("99999 days 23:59:59", _State.FAST),
        ("100000 days 00:00:00", _State.FAST),
        ("106751 days 23:47:16", _State.FAST),
        ("106751 days 23:47:17", _State.SLOW),
        ("1 days 24:00:00", _State.FAST),
        ("106751 days 24:00:00", _State.SLOW),
        ("-1 days 00:00:00", _State.FAST),
        ("-1 days 00:00:00.000", _State.FAST),
        ("-1 days 23:59:59", _State.SLOW),
    ],
)
def test_duration_clock_boundaries(monkeypatch, unit, as_frame, value, state):
    with disable_module_accelerator():
        dtype = pd.ArrowDtype(pa.duration(unit))

    def source():
        data = pd.Series(
            ["1 days 00:00:00", None, value],
            dtype="string[pyarrow]",
            name="clock",
        )
        return data.to_frame() if as_frame else data

    target = {"clock": dtype} if as_frame else dtype
    with disable_module_accelerator():
        expected = source().astype(target, errors="ignore")
    data = source()
    with monkeypatch.context() as strict:
        if state is _State.FAST:
            strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = data.astype(target, errors="ignore")
    assert result._fsproxy_state is state
    with disable_module_accelerator():
        if as_frame:
            pd.testing.assert_frame_equal(result._fsproxy_slow, expected)
        else:
            pd.testing.assert_series_equal(result._fsproxy_slow, expected)


@pytest.mark.parametrize(
    "source_dtype", [object, "string[python]", "string[pyarrow]"]
)
@pytest.mark.parametrize(
    "value", ["1 days", "-1 days", "1 days 1:02:03", "-1 days 23:59:59", "42"]
)
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_arrow_duration_uses_source_dtype(
    monkeypatch, source_dtype, value, unit
):
    with disable_module_accelerator():
        dtype = pd.ArrowDtype(pa.duration(unit))
        expected = pd.Series([value, None], dtype=source_dtype).astype(
            dtype, errors="ignore"
        )
    data = pd.Series([value, None], dtype=source_dtype)
    fast = (
        source_dtype == "string[pyarrow]"
        or (source_dtype == "string[python]" and unit == "ns")
    ) and (
        value in {"1 days", "-1 days", "1 days 1:02:03"}
        or (PANDAS_GE_31 and value == "42")
    )
    with monkeypatch.context() as strict:
        if fast:
            strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = data.astype(dtype, errors="ignore")
    assert actual._fsproxy_state is (_State.FAST if fast else _State.SLOW)
    with disable_module_accelerator():
        pd.testing.assert_series_equal(actual._fsproxy_slow, expected)


@pytest.mark.parametrize("as_frame", [False, True])
def test_strict_list_cast_keeps_input_on_gpu(as_frame, monkeypatch):
    values = pd.Series([[1], None], dtype=pd.ArrowDtype(pa.list_(pa.int64())))
    if as_frame:
        values = values.to_frame()
    values.as_gpu_object()
    assert values._fsproxy_state is _State.FAST
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(NotImplementedFallbackError):
        values.astype(pd.ArrowDtype(pa.list_(pa.float64())), errors="ignore")
    assert values._fsproxy_state is _State.FAST


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_empty_object_to_arrow_duration(monkeypatch, unit):
    with disable_module_accelerator():
        dtype = pd.ArrowDtype(pa.duration(unit))
        expected = pd.Series([], dtype=object).astype(dtype)
    source = pd.Series([], dtype=object)
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        result = source.astype(dtype)
    assert result._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_series_equal(result._fsproxy_slow, expected)


def test_astype_no_columns(monkeypatch):
    frame = pd.DataFrame()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = frame.astype("complex128")
    assert result._fsproxy_state is _State.FAST
    assert result.shape == (0, 0)


@pytest.mark.parametrize("mapping", [False, True])
@pytest.mark.parametrize("source", ["string[pyarrow]", "string[python]"])
def test_empty_frame_to_arrow_duration(monkeypatch, source, mapping):
    def make_frame():
        return pd.DataFrame({"a": pd.Series([], dtype=source)})

    with disable_module_accelerator():
        dtype = pd.ArrowDtype(pa.duration("s"))
        target = {"a": dtype} if mapping else dtype
        if source == "string[pyarrow]":
            expected = make_frame().astype(target)
    frame = make_frame()
    with monkeypatch.context() as strict:
        strict.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        if source == "string[python]":
            with pytest.raises(NotImplementedFallbackError):
                frame.astype(target)
            return
        result = frame.astype(target)
    assert result._fsproxy_state is _State.FAST
    with disable_module_accelerator():
        pd.testing.assert_frame_equal(result._fsproxy_slow, expected)


@pytest.mark.parametrize("include_existing", [False, True])
def test_empty_frame_astype_missing_key(monkeypatch, include_existing):
    with disable_module_accelerator():
        dtype = pd.ArrowDtype(pa.duration("s"))
    frame = pd.DataFrame({"a": pd.Series([], dtype="string[python]")})
    target = {"a": dtype} if include_existing else {}
    target["missing"] = dtype
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(FallbackError) as caught:
        frame.astype(target)
    assert isinstance(caught.value.__cause__, KeyError)
    assert "Only a column name" in str(caught.value.__cause__)
