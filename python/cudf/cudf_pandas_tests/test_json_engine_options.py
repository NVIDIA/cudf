# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as xpd
import pytest

from cudf.pandas import LOADED
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.fixture
def json_lines_path(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('{"a":1,"b":2}\n{"a":3,"b":4}\n', encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "options",
    [
        {"typ": "series"},
        {"convert_axes": True},
        {"convert_axes": False},
        {"convert_dates": False},
        {"convert_dates": ["a"]},
        {"keep_default_dates": False},
        {"precise_float": True},
        {"date_unit": "s"},
        {"dtype": True},
        {"dtype": False},
        {"dtype": "float64"},
        {"dtype": {"a": "int64[pyarrow]", "b": "float64"}},
        {"encoding": "latin-1"},
        {"encoding_errors": "ignore"},
        {"nrows": 1},
        {"chunksize": 1},
    ],
)
def test_pyarrow_json_engine_options(json_lines_path, options):
    kwargs = {"engine": "pyarrow", "lines": True, **options}
    try:
        expected = pd.read_json(json_lines_path, **kwargs)
    except (ValueError, NotImplementedError) as err:
        with pytest.raises(type(err)) as actual:
            xpd.read_json(json_lines_path, **kwargs)
        assert str(actual.value) == str(err)
    else:
        result = xpd.read_json(json_lines_path, **kwargs)
        assert_eq(expected, result._fsproxy_slow)


def test_pyarrow_json_engine_preserves_leading_zeros(tmp_path):
    path = tmp_path / "codes.json"
    path.write_text('{"code":"001"}\n', encoding="utf-8")
    expected = pd.read_json(path, lines=True, engine="pyarrow")
    actual = xpd.read_json(path, lines=True, engine="pyarrow")
    assert_eq(expected, actual._fsproxy_slow)


def test_default_json_engine_stays_on_gpu(json_lines_path, monkeypatch):
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual = xpd.read_json(json_lines_path, lines=True)
    expected = pd.DataFrame({"a": [1, 3], "b": [2, 4]})
    assert_eq(expected, actual._fsproxy_slow)
