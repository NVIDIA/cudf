# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.module_accelerator import disable_module_accelerator
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


def test_join_omitted_suffixes_is_quiet(monkeypatch):
    left = xpd.DataFrame({"a": [1.0]})
    right = xpd.DataFrame({"b": [2.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with monkeypatch.context() as context:
            context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
            result = left.join(right)
    assert not caught
    assert result.to_dict() == {"a": {0: 1.0}, "b": {0: 2.0}}


def test_pipe_unbound_join(monkeypatch):
    left = pd.DataFrame({"a": [1]})
    right = pd.DataFrame({"b": [2]})
    expected = left.pipe(pd.DataFrame.join, right)
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = xpd.DataFrame(left).pipe(xpd.DataFrame.join, xpd.DataFrame(right))
    assert_eq(result._fsproxy_fast, expected)


@pytest.mark.skipif(not PANDAS_GE_31, reason="legacy join suffix warnings")
def test_pipe_join_warning_as_error(monkeypatch):
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    for module in (pd, xpd):
        left = module.DataFrame({"a": [1]})
        right = module.DataFrame({"b": [2]})
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.Pandas4Warning)
            with pytest.raises(pd.errors.Pandas4Warning, match="lsuffix"):
                left.pipe(module.DataFrame.join, right, lsuffix="_left")


def _join_with_warnings(module, kwargs, call="direct"):
    left = module.DataFrame({"key": [0, 1], "a": [1.0, 2.0]})
    right_name = "b" if kwargs.get("other_list") else "a"
    right = module.DataFrame({right_name: [3.0, 4.0]})
    if kwargs.get("other_list"):
        other = [right]
        kwargs = {
            key: value for key, value in kwargs.items() if key != "other_list"
        }
    else:
        other = right
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if call == "lambda":
            result = left.pipe(lambda frame: frame.join(other, **kwargs))
        elif call == "pipe":
            result = left.pipe(module.DataFrame.join, other, **kwargs)
        else:
            result = left.join(other, **kwargs)
    return result, [
        (warning.category, str(warning.message)) for warning in caught
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lsuffix": "_left", "rsuffix": "_right"},
        {"lsuffix": "_left", "on": "key"},
        {"lsuffix": "_left", "validate": "one_to_one"},
        {"other_list": True, "lsuffix": ""},
    ],
)
@pytest.mark.parametrize("call", ["direct", "pipe", "lambda"])
def test_join_legacy_warning_count_including_cpu_fallback(kwargs, call):
    with disable_module_accelerator():
        expected, expected_warnings = _join_with_warnings(pd, kwargs, call)
    actual, actual_warnings = _join_with_warnings(xpd, kwargs, call)
    assert_eq(actual._fsproxy_slow, expected)
    assert actual_warnings == expected_warnings
    assert len(actual_warnings) == int(PANDAS_GE_31)


@pytest.mark.parametrize(
    "suffixes",
    [
        ("_left", "_right"),
        (None, "_right"),
        np.array(["_left", "_right"]),
        pd.Index(["_left", "_right"]),
    ],
)
def test_join_preferred_suffixes(suffixes, monkeypatch):
    kwargs = {"suffixes": suffixes}
    if not PANDAS_GE_31:
        with pytest.raises(
            TypeError, match="unexpected keyword argument 'suffixes'"
        ):
            _join_with_warnings(xpd, kwargs)
        return
    with disable_module_accelerator():
        expected, expected_warnings = _join_with_warnings(pd, kwargs)
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        actual, actual_warnings = _join_with_warnings(xpd, kwargs)
    assert_eq(actual._fsproxy_slow, expected)
    assert actual_warnings == expected_warnings == []


@pytest.mark.parametrize("legacy", [{"lsuffix": ""}, {"rsuffix": "_right"}])
def test_join_suffix_conflict_has_no_warning(legacy):
    error = ValueError if PANDAS_GE_31 else TypeError
    frame = xpd.DataFrame({"a": [1.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(error):
            frame.join(frame, suffixes=("_left", "_right"), **legacy)
    assert not caught


def test_pipe_unbound_join_backend_frame(monkeypatch):
    left = pd.DataFrame({"a": [1]})
    right = pd.DataFrame({"b": [2]})
    expected = left.join(right)
    gpu_left = xpd.DataFrame(left).as_gpu_object()
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    result = gpu_left.pipe(xpd.DataFrame.join, xpd.DataFrame(right))
    assert_eq(result._fsproxy_fast, expected)


def test_unbound_join_delegated_from_pandas_subclass():
    class Frame(pd.DataFrame):
        def join(self, other):
            return xpd.DataFrame.join(self, other, on="key")

    left = Frame({"key": [0], "a": [1]})
    right = pd.DataFrame({"b": [2]})
    expected = pd.DataFrame.join(left, right, on="key")
    assert_eq(left.join(xpd.DataFrame(right))._fsproxy_slow, expected)


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(
            "join",
            marks=pytest.mark.skipif(
                not PANDAS_GE_31, reason="join suffixes keyword"
            ),
        ),
        "merge",
        "top_level",
        "positional",
    ],
)
@pytest.mark.parametrize("overlap", [False, True])
def test_one_shot_suffixes_on_fallback(overlap, method):
    class Suffixes:
        def __init__(self):
            self.values = iter(["_x", "_x"])

        def __iter__(self):
            return self.values

    def join(module):
        left = module.DataFrame({"a": [1]})
        right = module.DataFrame({"a" if overlap else "b": [2]})
        suffixes = Suffixes()
        if method == "top_level":
            result = module.merge(
                left,
                right,
                left_index=True,
                right_index=True,
                suffixes=suffixes,
            )
        elif method == "positional":
            result = left.merge(
                right, "inner", None, None, None, True, True, False, suffixes
            )
        elif method == "merge":
            result = left.merge(
                right, left_index=True, right_index=True, suffixes=suffixes
            )
        else:
            result = left.join(right, suffixes=suffixes)
        return result, list(suffixes)

    with disable_module_accelerator():
        expected, remaining = join(pd)
    actual, actual_remaining = join(xpd)
    pd.testing.assert_frame_equal(actual._fsproxy_slow, expected)
    assert actual_remaining == remaining


@pytest.mark.skipif(not PANDAS_GE_31, reason="legacy join suffix warnings")
def test_failing_join_warns_once_before_fallback():
    for module in (pd, xpd):
        frame = module.DataFrame({"x": [1]})
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="columns overlap"):
                frame.join(frame, lsuffix="")
        assert len(seen) == 1
        assert seen[0].category is pd.errors.Pandas4Warning
