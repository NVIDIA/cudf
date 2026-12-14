# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pickle

import pandas as xpd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas import LOADED
from cudf.pandas.fast_slow_proxy import _State, as_proxy_object

if not LOADED:
    raise ImportError("These tests must be run with cudf.pandas loaded")

pd = xpd._fsproxy_slow


@pytest.mark.skipif(
    not PANDAS_GE_31, reason="New pandas 3.1 tolerance precision"
)
@pytest.mark.parametrize("kind", ["Series", "Index", "DataFrame"])
@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64"])
@pytest.mark.parametrize("atol", [0.5, 1.0])
def test_explicit_tolerance_preserves_integer_precision(kind, dtype, atol):
    left = getattr(xpd, kind)([2**60 + 1], dtype=dtype)
    right = getattr(xpd, kind)([float(2**60)], dtype="float64")
    name = "frame" if kind == "DataFrame" else kind.lower()
    compare = getattr(xpd.testing, f"assert_{name}_equal")
    kwargs = {"exact": False} if kind == "Index" else {"check_dtype": False}
    if atol < 1:
        with pytest.raises(AssertionError):
            compare(
                left, right, check_exact=False, rtol=0, atol=atol, **kwargs
            )
    else:
        compare(left, right, check_exact=False, rtol=0, atol=atol, **kwargs)


@pytest.mark.parametrize("kind", ["Series", "Index", "DataFrame"])
@pytest.mark.parametrize(
    "pickle_roundtrip", [False, True], ids=["direct", "pickled"]
)
def test_float_tolerance_keeps_gpu_execution(
    monkeypatch, kind, pickle_roundtrip
):
    left = getattr(xpd, kind)([1.0, 2.0])
    right = getattr(xpd, kind)([1.0, 2.0 + 1e-8])
    name = "frame" if kind == "DataFrame" else kind.lower()
    compare = getattr(xpd.testing, f"assert_{name}_equal")
    if pickle_roundtrip:
        compare = pickle.loads(pickle.dumps(compare))
    with monkeypatch.context() as context:
        context.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "1")
        compare(left, right, check_exact=False, rtol=1e-6, atol=0)


def test_resident_assertions_preserve_comparison_results():
    pdf = pd.Series([100_000_000, 1])
    left = as_proxy_object(pdf)
    equal = as_proxy_object(pdf.copy())
    close = as_proxy_object(pd.Series([100_000_001, 1]))
    different = as_proxy_object(pd.Series([100_010_000, 1]))

    xpd.testing.assert_series_equal(left, equal)
    assert left._fsproxy_state is equal._fsproxy_state is _State.SLOW

    xpd.testing.assert_series_equal(left, close)
    with pytest.raises(AssertionError):
        xpd.testing.assert_series_equal(left, different)


def test_resident_assertions_do_not_build_index_engines():
    index = pd.Index([3, 1, 2])
    left = as_proxy_object(pd.Series([1, 2, 3], index=index))
    right = as_proxy_object(pd.Series([1, 2, 3], index=pd.Index([3, 1, 2])))
    left.force_state(_State.SLOW)
    right.force_state(_State.SLOW)

    xpd.testing.assert_series_equal(left, right)

    assert "is_unique" not in index._cache
    assert "is_unique" not in right._fsproxy_wrapped.index._cache


def test_resident_assertions_do_not_hash_object_index():
    class Key:
        def __eq__(self, other):
            return isinstance(other, Key)

        def __hash__(self):
            raise RuntimeError("Cannot hash label")

    left = as_proxy_object(pd.Index([Key(), Key()], dtype=object))
    right = as_proxy_object(pd.Index([Key(), Key()], dtype=object))

    xpd.testing.assert_index_equal(left, right)


@pytest.mark.parametrize("force_slow", [False, True])
def test_resident_assertions_do_not_repeat_pandas_comparison(force_slow):
    class Value:
        comparisons = 0

        def __eq__(self, other):
            Value.comparisons += 1
            if Value.comparisons == 1:
                raise RuntimeError("Cannot compare value")
            return True

    left = as_proxy_object(pd.Series([Value()], dtype=object))
    right = as_proxy_object(pd.Series([Value()], dtype=object))
    if force_slow:
        left.force_state(_State.SLOW)
        right.force_state(_State.SLOW)

    with pytest.raises(RuntimeError, match="Cannot compare value"):
        xpd.testing.assert_series_equal(left, right, check_exact=True)

    assert Value.comparisons == 1
