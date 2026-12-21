# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import operator
import os
import subprocess
import sys

import numpy as np

import cudf
from cudf.core.udf.mlir_backend import persistent_cache
from cudf.core.udf.mlir_backend.udf_kernel_base import _compile_kernel_cached


def _run_subprocess(code: str, cache_dir: str | None) -> dict:
    env = os.environ.copy()
    if cache_dir is None:
        env.pop("CUDF_UDF_CACHE_DIR", None)
    else:
        env["CUDF_UDF_CACHE_DIR"] = cache_dir
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise AssertionError(f"Missing JSON output:\n{proc.stdout}\n{proc.stderr}")


def test_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("CUDF_UDF_CACHE_DIR", raising=False)
    persistent_cache.reset_cache_stats()
    _compile_kernel_cached.cache_clear()

    s = cudf.Series([1, 2, None, 4], dtype="int64")
    res = s.apply(lambda x: x + 3)
    assert res.to_arrow().to_pylist() == [4, 5, None, 7]
    stats = persistent_cache.get_cache_stats()
    assert stats == {
        "hits": 0,
        "misses": 0,
        "saves": 0,
        "bypassed": 0,
        "errors": 0,
    }


def test_fresh_process_hits_series_dataframe_rolling(tmp_path):
    code = """
import json
import cudf
from cudf.core.udf.mlir_backend import persistent_cache

persistent_cache.reset_cache_stats()

s = cudf.Series([1, 2, None, 4], dtype="int64")
r_s = s.apply(lambda x: x * 2 + 1).to_arrow().to_pylist()

df = cudf.DataFrame({"a": [1, 2, None, 4], "b": [10, 20, 30, 40]})
r_df = df.apply(lambda row: row["a"] + row["b"], axis=1).to_arrow().to_pylist()

rs = cudf.Series([1.0, 2.0, 3.0, 4.0, 5.0])
def roll_sum(arr):
    total = 0.0
    for i in range(len(arr)):
        total += arr[i]
    return total
r_roll = rs.rolling(2).apply(roll_sum).to_arrow().to_pylist()

print("JSON:" + json.dumps({
    "series": r_s,
    "df": r_df,
    "rolling": r_roll,
    "stats": persistent_cache.get_cache_stats(),
}))
"""
    cdir = str(tmp_path / "cache")
    cold = _run_subprocess(code, cdir)
    assert cold["series"] == [3, 5, None, 9]
    assert cold["df"] == [11, 22, None, 44]
    assert cold["rolling"] == [None, 3.0, 5.0, 7.0, 9.0]
    assert cold["stats"]["hits"] == 0
    assert cold["stats"]["misses"] == 3
    assert cold["stats"]["saves"] == 3
    assert cold["stats"]["errors"] == 0

    warm = _run_subprocess(code, cdir)
    assert warm["series"] == cold["series"]
    assert warm["df"] == cold["df"]
    assert warm["rolling"] == cold["rolling"]
    assert warm["stats"]["hits"] == 3
    assert warm["stats"]["misses"] == 0
    assert warm["stats"]["saves"] == 0
    assert warm["stats"]["errors"] == 0


def test_semantic_invalidation_closures_defaults_globals_helpers_columns(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CUDF_UDF_CACHE_DIR", str(tmp_path / "cache"))
    persistent_cache.reset_cache_stats()

    s = cudf.Series([1, 2, 3], dtype="int64")

    # 1. Closure values & scalar dtype distinction (int64 vs float64)
    def make_adder(c):
        def f(x):
            return x + c

        return f

    _compile_kernel_cached.cache_clear()
    r1 = s.apply(make_adder(np.int64(1)))
    _compile_kernel_cached.cache_clear()
    r2 = s.apply(make_adder(np.float64(1.0)))
    assert r1.dtype == np.dtype("int64")
    assert r2.dtype == np.dtype("float64")
    assert r1.to_arrow().to_pylist() == [2, 3, 4]
    assert r2.to_arrow().to_pylist() == [2.0, 3.0, 4.0]

    # 2. Default & kwonly-default arguments (fingerprint key distinction)
    def make_default(val):
        def f(x, c=val):
            return x + c

        return f

    def make_kwdefault(val):
        def f(x, *, c=val):
            return x + c

        return f

    from cudf.core.udf.mlir_backend.scalar_function import SeriesApplyKernel

    k_def1 = persistent_cache.compute_apply_cache_key(
        SeriesApplyKernel(s, make_default(10), ())
    )
    k_def2 = persistent_cache.compute_apply_cache_key(
        SeriesApplyKernel(s, make_default(20), ())
    )
    assert k_def1 is not None and k_def2 is not None and k_def1 != k_def2

    k_kw1 = persistent_cache.compute_apply_cache_key(
        SeriesApplyKernel(s, make_kwdefault(10), ())
    )
    k_kw2 = persistent_cache.compute_apply_cache_key(
        SeriesApplyKernel(s, make_kwdefault(20), ())
    )
    assert k_kw1 is not None and k_kw2 is not None and k_kw1 != k_kw2

    # 3. Operator closure (historical stale-cache failure pattern)
    def make_op(op):
        def f(x):
            return op(x, 2)

        return f

    expected_ops = [
        (operator.add, [3, 4, 5]),
        (operator.mul, [2, 4, 6]),
        (operator.pow, [1, 4, 9]),
        (operator.mod, [1, 0, 1]),
    ]
    for op, expected in expected_ops:
        _compile_kernel_cached.cache_clear()
        assert s.apply(make_op(op)).to_arrow().to_pylist() == expected

    # 4. DataFrame column names with identical dtypes
    df_ab = cudf.DataFrame({"a": [1, 2], "b": [10, 20]})
    df_ba = cudf.DataFrame({"b": [1, 2], "a": [10, 20]})

    def sub_ab(row):
        return row["a"] - row["b"]

    _compile_kernel_cached.cache_clear()
    assert df_ab.apply(sub_ab, axis=1).to_arrow().to_pylist() == [-9, -18]
    _compile_kernel_cached.cache_clear()
    assert df_ba.apply(sub_ab, axis=1).to_arrow().to_pylist() == [9, 18]


def test_referenced_global_and_transitive_helper_invalidation(tmp_path):
    cdir = str(tmp_path / "cache")

    def run_with_global_and_helper(g_val: int, mult: int) -> list:
        code = f"""
import json
from numba_cuda_mlir import cuda
import cudf

G = {g_val}

@cuda.jit(device=True)
def helper(v):
    return v * {mult}

def udf(x):
    return helper(x) + G

s = cudf.Series([1, 2, 3], dtype="int64")
print("JSON:" + json.dumps({{"res": s.apply(udf).to_arrow().to_pylist()}}))
"""
        return _run_subprocess(code, cdir)["res"]

    assert run_with_global_and_helper(1, 2) == [3, 5, 7]
    assert run_with_global_and_helper(10, 2) == [12, 14, 16]
    assert run_with_global_and_helper(10, 5) == [15, 20, 25]


def test_string_udfs_fresh_process_hits(tmp_path):
    code = """
import json
import cudf
from cudf.core.udf.mlir_backend import persistent_cache

persistent_cache.reset_cache_stats()
s = cudf.Series(["hello", "123", "AbC", "ß", None, "a b"])
res = {
    "isalpha": s.apply(lambda x: x.isalpha()).to_arrow().to_pylist(),
    "isdigit": s.apply(lambda x: x.isdigit()).to_arrow().to_pylist(),
    "upper": s.apply(lambda x: x.upper()).to_arrow().to_pylist(),
    "lower": s.apply(lambda x: x.lower()).to_arrow().to_pylist(),
    "replace": s.apply(lambda x: x.replace("a", "Z")).to_arrow().to_pylist(),
    "stats": persistent_cache.get_cache_stats(),
}
print("JSON:" + json.dumps(res))
"""
    cdir = str(tmp_path / "cache")
    cold = _run_subprocess(code, cdir)
    assert cold["isalpha"] == [True, False, True, True, None, False]
    assert cold["isdigit"] == [False, True, False, False, None, False]
    assert cold["upper"] == ["HELLO", "123", "ABC", "SS", None, "A B"]
    assert cold["lower"] == ["hello", "123", "abc", "ß", None, "a b"]
    assert cold["replace"] == ["hello", "123", "AbC", "ß", None, "Z b"]
    assert cold["stats"]["hits"] == 0
    assert cold["stats"]["misses"] == 5
    assert cold["stats"]["saves"] == 5
    assert cold["stats"]["errors"] == 0

    warm = _run_subprocess(code, cdir)
    for k in ("isalpha", "isdigit", "upper", "lower", "replace"):
        assert warm[k] == cold[k]
    assert warm["stats"]["hits"] == 5
    assert warm["stats"]["misses"] == 0
    assert warm["stats"]["saves"] == 0
    assert warm["stats"]["errors"] == 0


def test_fail_closed_bypass_and_corrupted_entry_recovery(
    monkeypatch, tmp_path
):
    cdir = tmp_path / "cache"
    monkeypatch.setenv("CUDF_UDF_CACHE_DIR", str(cdir))
    persistent_cache.reset_cache_stats()
    _compile_kernel_cached.cache_clear()

    # GroupBy apply links a cooperative reduction PTX shim -> must be bypassed
    df_gb = cudf.DataFrame({"k": [1, 1, 2, 2], "v": [10, 20, 30, 40]})
    gb_res = df_gb.groupby("k").apply(lambda g: g["v"].sum())
    assert len(gb_res) == 2
    stats = persistent_cache.get_cache_stats()
    assert stats["saves"] == 0

    # Numeric entry saved, then corrupted on disk -> must recover cleanly
    persistent_cache.reset_cache_stats()
    _compile_kernel_cached.cache_clear()
    s_num = cudf.Series([10, 20, 30], dtype="int64")
    fn = lambda x: x + 7  # noqa: E731
    assert s_num.apply(fn).to_arrow().to_pylist() == [17, 27, 37]
    assert persistent_cache.get_cache_stats()["saves"] == 1

    pkl_files = list(cdir.rglob("*.cudf_udf.pkl"))
    assert len(pkl_files) == 1
    pkl_files[0].write_bytes(b"corrupted-not-a-pickle")

    _compile_kernel_cached.cache_clear()
    assert s_num.apply(fn).to_arrow().to_pylist() == [17, 27, 37]
    assert persistent_cache.get_cache_stats()["errors"] == 1
    assert persistent_cache.get_cache_stats()["saves"] == 2


def test_concurrent_multiprocess_writers(tmp_path):
    cdir = str(tmp_path / "cache")
    code = """
import json
import cudf

s = cudf.Series([1, 2, 3, 4], dtype="int64")
r1 = s.apply(lambda x: x + 11).to_arrow().to_pylist()
r2 = s.apply(lambda x: x * 3).to_arrow().to_pylist()
df = cudf.DataFrame({"a": [1, 2], "b": [3, 4]})
r3 = df.apply(lambda row: row["a"] * row["b"], axis=1).to_arrow().to_pylist()
print("JSON:" + json.dumps({"r1": r1, "r2": r2, "r3": r3}))
"""
    env = os.environ.copy()
    env["CUDF_UDF_CACHE_DIR"] = cdir
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(4)
    ]
    for p in procs:
        stdout, stderr = p.communicate(timeout=120)
        assert p.returncode == 0, f"Worker failed:\n{stdout}\n{stderr}"
        line = [ln for ln in stdout.splitlines() if ln.startswith("JSON:")][-1]
        data = json.loads(line[5:])
        assert data == {
            "r1": [12, 13, 14, 15],
            "r2": [3, 6, 9, 12],
            "r3": [3, 8],
        }


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
