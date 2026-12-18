# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re

import numpy as np
import pandas as xpd
import pyarrow as pa
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import NotImplementedFallbackError, _State
from cudf.testing import assert_eq

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("na_value", [pd.NA, np.nan])
@pytest.mark.parametrize(
    "pattern",
    [
        r"\u20AC",
        r"\U000020AC",
        r"\N{EURO SIGN}",
        r"[\u0e00-\u0e7f]",
        r"\\u20AC",
    ],
)
@pytest.mark.parametrize("compiled", [False, True])
def test_unicode_regex_escape_parity(storage, na_value, pattern, compiled):
    dtype = pd.StringDtype(storage=storage, na_value=na_value)
    values = ["a", "€", "ก", None, r"\u20AC"]
    expected = pd.Series(values, dtype=dtype)
    actual = xpd.Series(values, dtype=dtype)
    escaped_literal = pattern == r"\\u20AC"
    if compiled:
        pattern = re.compile(pattern)
    try:
        expected_result = expected.str.contains(pattern)
    except Exception as error:
        with pytest.raises(type(error), match=re.escape(str(error))):
            actual.str.contains(pattern)
    else:
        result = actual.str.contains(pattern)
        if escaped_literal:
            assert result._fsproxy_state is _State.FAST
        assert_eq(result._fsproxy_slow, expected_result)


def test_regex_refusal_leaves_input_on_gpu(monkeypatch):
    series = xpd.Series(["€"], dtype=pd.StringDtype(storage="python"))
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
    with pytest.raises(
        NotImplementedFallbackError, match="The function called was contains"
    ):
        series.str.contains(r"\u20ac")
    assert series._fsproxy_state is _State.FAST


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="pandas 3.1 match case validation"
)
@pytest.mark.parametrize("box", ["Series", "Index"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "pattern,kwargs",
    [
        ("ab", {"case": True, "flags": re.IGNORECASE}),
        (re.compile("ab", re.IGNORECASE), {"case": True}),
        (re.compile("ab"), {"case": False}),
    ],
)
def test_match_invalid_case_preserves_gpu_backing(
    monkeypatch, box, strict, pattern, kwargs
):
    expected = getattr(pd, box)(["AB", "cd"])
    actual = getattr(xpd, box)(["AB", "cd"])
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", str(int(strict)))
    with pytest.raises(ValueError) as error:
        expected.str.match(pattern, **kwargs)
    wrapped = actual._fsproxy_wrapped
    assert actual._fsproxy_state is _State.FAST
    with pytest.raises(ValueError, match=re.escape(str(error.value))):
        actual.str.match(pattern, **kwargs)
    assert actual._fsproxy_wrapped is wrapped


@pytest.mark.parametrize("box", ["Series", "Index"])
@pytest.mark.parametrize("values", [[], ["u"]])
@pytest.mark.parametrize(
    "dtype",
    [
        object,
        pd.StringDtype(storage="python"),
        pd.StringDtype(storage="pyarrow"),
        pd.ArrowDtype(pa.string()),
    ],
)
def test_malformed_regex_preserves_gpu_backing(box, values, dtype):
    expected = getattr(pd, box)(values, dtype=dtype)
    actual = getattr(xpd, box)(values, dtype=dtype)
    wrapped = actual._fsproxy_wrapped
    assert actual._fsproxy_state is _State.FAST
    pattern = r"[\u20]"
    try:
        result = expected.str.contains(pattern)
    except (re.error, pa.ArrowInvalid) as error:
        with pytest.raises(type(error), match=re.escape(str(error))):
            actual.str.contains(pattern)
        assert actual._fsproxy_wrapped is wrapped
    else:
        assert_eq(
            pd.Series(result),
            pd.Series(actual.str.contains(pattern)._fsproxy_slow),
        )


@pytest.mark.parametrize("box", ["Series", "Index"])
def test_malformed_regex_after_retained_accessor_fallback(box):
    values = getattr(xpd, box)(["a", "b"], dtype=object)
    accessor = values.str
    accessor.encode("utf-16")
    assert accessor._fsproxy_state is _State.SLOW
    values.str.len()
    assert values._fsproxy_state is _State.FAST
    wrapped = values._fsproxy_wrapped
    with pytest.raises(re.error):
        accessor.contains(r"[\u20]")
    assert values._fsproxy_wrapped is wrapped


@pytest.mark.parametrize("flags", [re.VERBOSE, 0])
def test_categorical_contains_verbose_comment(flags):
    values = ["a", "b", None]
    pattern = r"a # \u"
    source = xpd.Series(values, dtype="category")
    assert source._fsproxy_state is _State.FAST
    reference = pd.Series(values, dtype="category")
    if flags:
        result = source.str.contains(pattern, flags=flags)
        assert_eq(
            result._fsproxy_slow, reference.str.contains(pattern, flags=flags)
        )
    else:
        with pytest.raises(re.error):
            reference.str.contains(pattern)
        with pytest.raises(re.error):
            source.str.contains(pattern)
        assert source._fsproxy_state is _State.FAST
