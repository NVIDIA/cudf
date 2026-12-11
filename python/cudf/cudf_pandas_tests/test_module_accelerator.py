# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
import warnings
import weakref

import numpy as np
import pandas as pd
import pytest

from cudf.core._compat import PANDAS_GE_31
from cudf.pandas.fast_slow_proxy import _Unusable
from cudf.pandas.module_accelerator import ModuleAccelerator


def test_module_constant_without_hashing(monkeypatch):
    dtype = pd.SparseDtype("float64")

    def unexpected_hash(self):
        raise AssertionError("Module constants must not be hashed")

    monkeypatch.setattr(type(dtype), "__hash__", unexpected_hash)
    loader = ModuleAccelerator._instance
    assert loader._wrap_attribute(dtype, _Unusable(), "dtype") is dtype
    assert (
        loader.getattr_real_or_wrapped(
            "dtype", real={"dtype": dtype}, wrapped_objs={}, loader=loader
        )
        is dtype
    )


@pytest.mark.parametrize("value", [np.add, np.where, object()])
def test_registered_module_callable_or_constant(value, monkeypatch):
    loader = ModuleAccelerator._instance
    proxy = object()
    wrapped_objs = {id(value): (value, proxy)}
    monkeypatch.setattr(loader, "_wrapped_objs", wrapped_objs)
    assert loader._wrap_attribute(value, _Unusable(), "value") is proxy
    assert (
        loader.getattr_real_or_wrapped(
            "value",
            real={"value": value},
            wrapped_objs=wrapped_objs,
            loader=loader,
        )
        is proxy
    )


def test_registered_constant_uses_identity_without_hashing(monkeypatch):
    class Constant:
        def __hash__(self):
            raise AssertionError("Registered constants must not be hashed")

        def __eq__(self, other):
            raise AssertionError("Registered constants must not be compared")

    value = Constant()
    proxy = object()
    loader = ModuleAccelerator._instance
    wrapped_objs = {id(value): (value, proxy)}
    monkeypatch.setattr(loader, "_wrapped_objs", wrapped_objs)
    assert loader._wrap_attribute(value, _Unusable(), "value") is proxy
    assert (
        loader.getattr_real_or_wrapped(
            "value",
            real={"value": value},
            wrapped_objs=wrapped_objs,
            loader=loader,
        )
        is proxy
    )
    assert (
        loader._wrap_attribute(Constant(), _Unusable(), "other") is not proxy
    )

    reference = weakref.ref(value)
    del value
    assert reference() is not None


def test_pandas_na_keeps_singleton_identity():
    assert pd.NA is pd._fsproxy_slow.NA


def test_public_module_aliases_and_numpy_ufunc_dispatch(monkeypatch):
    monkeypatch.setenv("CUDF_PANDAS_FAIL_ON_FALLBACK", "True")
    assert pd.Series is pd.core.series.Series
    assert pd.Index is pd.core.indexes.base.Index
    result = np.add(pd.Series([1, 2, 3]), 1)
    pd._fsproxy_slow.testing.assert_series_equal(
        result._fsproxy_slow, pd._fsproxy_slow.Series([2, 3, 4])
    )


@pytest.mark.skipif(not PANDAS_GE_31, reason="Alias deprecated in pandas 3.1")
def test_deprecated_attribute_uses_caller_warning_filter():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        warnings.filterwarnings(
            "always",
            category=pd.errors.Pandas4Warning,
            module=re.escape(__name__),
        )
        _ = pd.api.typing.RollingGroupby

    assert len(caught) == 1
    assert caught[0].category is pd.errors.Pandas4Warning
    assert caught[0].filename == __file__
