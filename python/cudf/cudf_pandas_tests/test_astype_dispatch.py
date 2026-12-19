# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pyarrow as pa
import pytest

from cudf.pandas.fast_slow_proxy import (
    FallbackError,
    NotImplementedFallbackError,
    _slow_arg,
    _State,
)
from cudf.pandas.module_accelerator import disable_module_accelerator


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


def test_astype_no_columns(monkeypatch):
    frame = pd.DataFrame()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = frame.astype("complex128")
    assert result._fsproxy_state is _State.FAST
    assert result.shape == (0, 0)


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
