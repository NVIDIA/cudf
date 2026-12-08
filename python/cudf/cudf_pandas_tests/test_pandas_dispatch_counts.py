# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

from cudf.pandas.fast_slow_proxy import (
    _fast_function_call,
    _slow_function_call,
)


def test_dispatch_count_survives_profile_reset(monkeypatch):
    plugin = importlib.import_module(
        "cudf.pandas.scripts.pandas-testing-plugin"
    )
    counts = defaultdict(Counter)
    monkeypatch.setattr(plugin, "function_call_counts", counts)

    # Attribute calls as if they came from an upstream pandas test module.
    code = compile(
        "_fast_function_call()\n"
        "sys.setprofile(lambda *args: None)\n"
        "sys.setprofile(None)\n"
        "_slow_function_call()\n",
        "/pandas-testing/pandas-tests/tests/test_dispatch.py",
        "exec",
    )
    with ExitStack() as stack:
        stack.callback(sys.setprofile, sys.getprofile())
        config = SimpleNamespace(
            add_cleanup=stack.callback,
            getoption=lambda name, default: default,
        )
        plugin.pytest_sessionstart(SimpleNamespace(config=config))
        exec(
            code,
            dict(
                sys=sys,
                _fast_function_call=_fast_function_call,
                _slow_function_call=_slow_function_call,
            ),
        )

    assert counts == {
        "tests/test_dispatch.py": {
            "_fast_function_call": 1,
            "_slow_function_call": 1,
        }
    }
