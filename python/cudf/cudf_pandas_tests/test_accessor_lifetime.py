# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import weakref

import pandas as pd
import pytest


@pytest.mark.parametrize("kind", ["Series", "DataFrame", "Index"])
def test_registered_accessor_does_not_retain_parent(kind):
    class Accessor:
        def __init__(self, obj):
            self.obj = obj

    cls = getattr(pd, kind)
    name = "_test_no_reference_cycle"
    registrar = getattr(pd.api.extensions, f"register_{kind.lower()}_accessor")
    registrar(name)(Accessor)
    try:
        obj = cls([0])
        reference = weakref.ref(obj)
        assert getattr(obj, name).obj is obj
        del obj
        assert reference() is None
    finally:
        delattr(cls, name)
        cls._accessors.discard(name)
