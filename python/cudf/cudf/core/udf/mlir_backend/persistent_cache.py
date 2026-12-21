# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, fail-closed persistent disk cache for numeric MLIR UDF kernels.

Enabled only when ``CUDF_UDF_CACHE_DIR`` is set to a non-empty path.
Stores one atomic content-addressed file per semantic ``UDFCompileSpec`` hash
containing both the inferred NumPy return dtype and the serialized
``numba_cuda_mlir`` compile result so a warm hit bypasses both return-type
inference (Stage 1) and wrapper kernel compilation (Stage 2).
"""

from __future__ import annotations

import builtins
import dis
import functools
import hashlib
import math
import os
import pickle
import struct
import sys
import types
import uuid
from typing import Any

import numpy as np
from numba_cuda_mlir import __version__ as _MLIR_VERSION, cuda
from numba_cuda_mlir.caching import MLIRCacheImpl
from numba_cuda_mlir.compiler import CompileResult
from numba_cuda_mlir.descriptor import _planner_registry, mlir_target
from numba_cuda_mlir.mlir_optimization import _nrt_memsys_setup_callback
from numba_cuda_mlir.numba_cuda.typing.typeof import typeof
from numba_cuda_mlir.tools import (
    get_cuda_runtime_version,
    get_gpu_compute_capability,
    resolve_gpu_target,
)

from cudf._version import __version__ as _CUDF_VERSION
from cudf.api.types import is_string_dtype as _is_string_dtype
from cudf.core.missing import NA as _CUDF_NA
from cudf.core.udf.mlir_backend.strings_lowering import (
    cudf_unicode_tables_setup_callback,
)
from cudf.core.udf.mlir_backend.strings_typing import mlir_string_arg_handler
from cudf.core.udf.utils import (
    JIT_SUPPORTED_TYPES,
    _all_dtypes_from_frame,
    _supported_cols_from_frame,
)

_CACHE_FORMAT_VERSION = 1

_SAFE_MODULES = frozenset(
    {
        "builtins",
        "cmath",
        "cudf",
        "math",
        "numba_cuda_mlir",
        "numpy",
        "operator",
    }
)

_GLOBAL_LOAD_OPNAMES = frozenset({"LOAD_GLOBAL", "LOAD_NAME"})

# In-process diagnostic counters (read/reset by tests and benchmarks).
_STATS: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "saves": 0,
    "bypassed": 0,
    "errors": 0,
}


def get_cache_stats() -> dict[str, int]:
    """Return a copy of the in-process persistent UDF cache counters.

    Returns
    -------
    dict[str, int]
        Counters for hits, misses, saves, bypassed, and errors.
    """
    return dict(_STATS)


def reset_cache_stats() -> None:
    """Reset the in-process persistent UDF cache counters."""
    for k in _STATS:
        _STATS[k] = 0


def get_cache_dir() -> str | None:
    """Return the configured persistent cache directory, or None if disabled.

    Returns
    -------
    str | None
        Cache directory path when enabled, otherwise ``None``.
    """
    val = os.environ.get("CUDF_UDF_CACHE_DIR", "").strip()
    return val or None


class _UncacheableUDFError(Exception):
    """Raised when a UDF or its dependencies cannot be safely fingerprinted."""


@functools.cache
def _backend_sources_digest() -> str:
    """Hash cuDF's MLIR UDF backend source files so local edits invalidate cache."""
    here = os.path.dirname(os.path.abspath(__file__))
    udf_dir = os.path.dirname(here)
    paths = [
        os.path.join(here, "persistent_cache.py"),
        os.path.join(here, "udf_kernel_base.py"),
        os.path.join(here, "scalar_function.py"),
        os.path.join(here, "row_function.py"),
        os.path.join(here, "masked_typing.py"),
        os.path.join(here, "masked_lowering.py"),
        os.path.join(here, "strings_typing.py"),
        os.path.join(here, "strings_lowering.py"),
        os.path.join(here, "string_lowering_impl.py"),
        os.path.join(udf_dir, "rolling_utils.py"),
        os.path.join(udf_dir, "utils.py"),
        os.path.join(udf_dir, "api.py"),
    ]
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode("utf-8"))
        try:
            with open(p, "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


@functools.cache
def _env_fingerprint() -> tuple[Any, ...]:
    """Return the target/runtime environment portion of the cache key."""
    cc = get_gpu_compute_capability(tuple)
    cuda_rt = get_cuda_runtime_version()
    gpu_target = resolve_gpu_target({})
    return (
        _CACHE_FORMAT_VERSION,
        _CUDF_VERSION,
        _backend_sources_digest(),
        _MLIR_VERSION,
        sys.version_info[:3],
        cuda_rt,
        (cc.major, cc.minor) if hasattr(cc, "major") else tuple(cc),
        gpu_target.get("chip"),
    )


def _iter_referenced_globals(code: types.CodeType) -> set[str]:
    """Return global symbol names loaded by ``code`` and any nested code objects."""
    names: set[str] = set()
    for instr in dis.get_instructions(code):
        if instr.opname in _GLOBAL_LOAD_OPNAMES and isinstance(
            instr.argval, str
        ):
            names.add(instr.argval)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names.update(_iter_referenced_globals(const))
    return names


def _fingerprint_code(
    code: types.CodeType, seen: dict[int, int]
) -> tuple[Any, ...]:
    return (
        "code",
        code.co_code,
        tuple(_fingerprint_value(c, seen) for c in code.co_consts),
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
    )


def _fingerprint_function(
    fn: types.FunctionType, seen: dict[int, int]
) -> tuple[Any, ...]:
    obj_id = id(fn)
    if obj_id in seen:
        return ("fn_ref", seen[obj_id])
    idx = len(seen)
    seen[obj_id] = idx

    code_fp = _fingerprint_code(fn.__code__, seen)

    defaults_fp = (
        None
        if fn.__defaults__ is None
        else tuple(_fingerprint_value(v, seen) for v in fn.__defaults__)
    )
    kwdefaults_fp = (
        None
        if fn.__kwdefaults__ is None
        else tuple(
            (k, _fingerprint_value(v, seen))
            for k, v in sorted(fn.__kwdefaults__.items())
        )
    )

    closure_fp: tuple[Any, ...] | None
    if fn.__closure__ is None:
        closure_fp = None
    else:
        cells = []
        for cell in fn.__closure__:
            try:
                val = cell.cell_contents
            except ValueError as e:
                raise _UncacheableUDFError("empty closure cell") from e
            cells.append(_fingerprint_value(val, seen))
        closure_fp = tuple(cells)

    global_names = sorted(_iter_referenced_globals(fn.__code__))
    globals_fp: list[tuple[Any, ...]] = []
    fn_globals = fn.__globals__
    for name in global_names:
        if name in fn_globals:
            globals_fp.append(
                (name, "global", _fingerprint_value(fn_globals[name], seen))
            )
        elif hasattr(builtins, name):
            globals_fp.append((name, "builtin"))
        else:
            globals_fp.append((name, "unbound"))

    return (
        "function",
        idx,
        code_fp,
        defaults_fp,
        kwdefaults_fp,
        closure_fp,
        tuple(globals_fp),
    )


def _fingerprint_value(val: Any, seen: dict[int, int]) -> Any:
    if val is None or val is Ellipsis:
        return (type(val).__name__,)
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, float):
        if math.isnan(val):
            return ("float_nan",)
        return ("float", struct.pack("!d", val))
    if isinstance(val, complex):
        return (
            "complex",
            _fingerprint_value(val.real, seen),
            _fingerprint_value(val.imag, seen),
        )
    if isinstance(val, (str, bytes)):
        return (type(val).__name__, val)
    if isinstance(val, slice):
        return (
            "slice",
            _fingerprint_value(val.start, seen),
            _fingerprint_value(val.stop, seen),
            _fingerprint_value(val.step, seen),
        )
    if val is _CUDF_NA:
        return ("cudf.NA",)
    if isinstance(val, np.generic):
        return (
            "np_scalar",
            type(val).__qualname__,
            str(val.dtype),
            val.tobytes(),
        )
    if isinstance(val, np.dtype):
        return ("np_dtype", str(val))
    if isinstance(val, np.ufunc):
        return ("np_ufunc", val.__name__, val.nin, val.nout)
    if isinstance(val, types.CodeType):
        return _fingerprint_code(val, seen)
    if isinstance(val, types.FunctionType):
        return _fingerprint_function(val, seen)
    if isinstance(val, (tuple, list)):
        return (
            type(val).__name__,
            tuple(_fingerprint_value(x, seen) for x in val),
        )
    if isinstance(val, frozenset):
        items = [_fingerprint_value(x, seen) for x in val]
        items.sort(key=repr)
        return ("frozenset", tuple(items))
    if isinstance(val, type):
        mod = getattr(val, "__module__", None)
        top_mod = mod.split(".")[0] if isinstance(mod, str) else None
        if top_mod not in _SAFE_MODULES:
            raise _UncacheableUDFError(f"unsupported type global: {val!r}")
        return ("type", mod, val.__qualname__)
    if isinstance(val, types.ModuleType):
        top_mod = val.__name__.split(".")[0]
        if top_mod not in _SAFE_MODULES:
            raise _UncacheableUDFError(
                f"unsupported module global: {val.__name__}"
            )
        return ("module", val.__name__, getattr(val, "__version__", None))
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        self_obj = getattr(val, "__self__", None)
        if self_obj is not None and not isinstance(self_obj, types.ModuleType):
            raise _UncacheableUDFError(f"bound builtin method: {val!r}")
        return (
            "builtin_fn",
            getattr(val, "__module__", None),
            getattr(val, "__qualname__", None),
        )

    # Support @cuda.jit(device=True) MLIRDispatcher callees.
    py_func = getattr(val, "py_func", None)
    targetoptions = getattr(val, "targetoptions", None)
    if (
        isinstance(py_func, types.FunctionType)
        and isinstance(targetoptions, dict)
        and type(val).__module__.startswith("numba_cuda_mlir")
    ):
        if targetoptions.get("link"):
            raise _UncacheableUDFError("dispatcher callee has link objects")
        safe_opts = tuple(
            (k, _fingerprint_value(v, seen))
            for k, v in sorted(targetoptions.items())
            if k
            in ("device", "inline", "fastmath", "opt", "lineinfo", "debug")
        )
        return (
            "mlir_dispatcher",
            _fingerprint_function(py_func, seen),
            safe_opts,
        )

    raise _UncacheableUDFError(
        f"unsupported value in UDF dependency graph: {type(val).__module__}.{type(val).__qualname__}"
    )


def _hash_spec(spec: tuple[Any, ...]) -> str:
    payload = pickle.dumps(spec, protocol=pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(payload).hexdigest()


def compute_apply_cache_key(kernel_obj: Any) -> str | None:
    """Compute a content-addressed SHA-256 key for an apply kernel.

    Parameters
    ----------
    kernel_obj : ApplyKernelBase
        Kernel wrapper instance describing the frame, UDF, and extra args.

    Returns
    -------
    str | None
        Hex SHA-256 digest, or ``None`` if the kernel is ineligible.
    """
    if kernel_obj.kernel_type not in ("series_apply", "dataframe_apply"):
        return None
    if kernel_obj._extra_link():
        return None
    if _planner_registry._planners:
        return None

    frame = kernel_obj.frame
    supported_cols = _supported_cols_from_frame(frame)

    if kernel_obj.kernel_type == "series_apply":
        schema_fp: Any = ("series", str(frame.dtype))
    else:
        poison_fields = {
            name
            for name, col in frame._column_labels_and_values
            if str(col.dtype) not in JIT_SUPPORTED_TYPES
            and not _is_string_dtype(col.dtype)
        }
        all_dtypes = _all_dtypes_from_frame(frame)
        schema_fp = (
            "dataframe",
            tuple(
                (name, str(dt), name in poison_fields)
                for name, dt in all_dtypes.items()
            ),
            tuple(supported_cols.keys()),
        )

    extra_types = tuple(repr(typeof(arg)) for arg in kernel_obj.args)

    try:
        func_fp = _fingerprint_value(kernel_obj.func, {})
    except _UncacheableUDFError:
        return None

    spec = (
        "cudf_apply",
        _env_fingerprint(),
        kernel_obj.kernel_type,
        schema_fp,
        extra_types,
        func_fp,
    )
    return _hash_spec(spec)


def compute_rolling_cache_key(
    func: Any,
    value_dtype: np.dtype,
    start_dtype: np.dtype,
    end_dtype: np.dtype,
) -> str | None:
    """Compute a content-addressed SHA-256 key for a rolling UDF.

    Parameters
    ----------
    func : Callable
        User-defined rolling window function.
    value_dtype : np.dtype
        Input column dtype.
    start_dtype : np.dtype
        Window start-index array dtype.
    end_dtype : np.dtype
        Window end-index array dtype.

    Returns
    -------
    str | None
        Hex SHA-256 digest, or ``None`` if the UDF is ineligible.
    """
    if _planner_registry._planners:
        return None
    if _is_string_dtype(value_dtype):
        return None
    try:
        func_fp = _fingerprint_value(func, {})
    except _UncacheableUDFError:
        return None

    spec = (
        "cudf_rolling",
        _env_fingerprint(),
        str(np.dtype(value_dtype)),
        str(np.dtype(start_dtype)),
        str(np.dtype(end_dtype)),
        func_fp,
    )
    return _hash_spec(spec)


def _entry_path(cache_dir: str, key_hash: str) -> str:
    return os.path.join(cache_dir, key_hash[:2], f"{key_hash}.cudf_udf.pkl")


def _make_shell_func(arity: int) -> Any:
    if arity == 4:

        def _cached_kernel_4(a0, a1, a2, a3):
            return None

        return _cached_kernel_4
    if arity == 6:

        def _cached_kernel_6(a0, a1, a2, a3, a4, a5):
            return None

        return _cached_kernel_6

    def _cached_kernel_varargs(*args: Any) -> None:
        return None

    return _cached_kernel_varargs


def _rebuild_dispatcher(
    reduced: dict[str, Any], *, extensions: list[Any] | None = None
) -> Any | None:
    mlir_target.ensure_initialized()
    impl = MLIRCacheImpl.__new__(MLIRCacheImpl)
    cres = impl.rebuild(mlir_target.target_context, reduced)
    if cres is None or cres.metadata.get("cubin") is None:
        return None

    shell = _make_shell_func(len(cres.signature.args))
    jit_kwargs: dict[str, Any] = {}
    if extensions:
        jit_kwargs["extensions"] = extensions
    disp = cuda.jit(**jit_kwargs)(shell)
    disp._ensure_dispatcher_state()
    disp._resolve_target_options()
    setup_callbacks: list[Any] = [cudf_unicode_tables_setup_callback]
    if cres.metadata.get("needs_nrt"):
        setup_callbacks.append(_nrt_memsys_setup_callback)
    disp._propagate_compile_callbacks({"setup_callbacks": setup_callbacks})
    disp.overloads[cres.signature.args] = CompileResult(cres)
    disp.disable_compile()
    return disp


def try_load_kernel(
    key_hash: str | None, *, extensions: list[Any] | None = None
) -> tuple[Any, np.dtype] | None:
    """Attempt to load a cached kernel and NumPy return dtype from disk.

    Parameters
    ----------
    key_hash : str | None
        Content-addressed cache key, or ``None`` when bypassed.
    extensions : list[Any] | None, optional
        Numba-CUDA-MLIR dispatcher extensions to attach on rebuild.

    Returns
    -------
    tuple[Any, np.dtype] | None
        Rebuilt dispatcher and NumPy return dtype on hit, otherwise ``None``.
    """
    cache_dir = get_cache_dir()
    if cache_dir is None:
        return None
    if key_hash is None:
        _STATS["bypassed"] += 1
        return None

    path = _entry_path(cache_dir, key_hash)
    if not os.path.exists(path):
        _STATS["misses"] += 1
        return None

    try:
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if (
            not isinstance(blob, dict)
            or blob.get("format_version") != _CACHE_FORMAT_VERSION
            or blob.get("key_hash") != key_hash
        ):
            _STATS["misses"] += 1
            return None
        kernel = _rebuild_dispatcher(blob["reduced"], extensions=extensions)
        if kernel is None:
            _STATS["misses"] += 1
            return None
        np_ret = np.dtype(blob["np_return_dtype"])
        _STATS["hits"] += 1
        return kernel, np_ret
    except Exception:
        _STATS["errors"] += 1
        return None


def try_save_kernel(
    key_hash: str | None, kernel: Any, np_return_dtype: np.dtype
) -> bool:
    """Atomically save a compiled kernel and return dtype to disk.

    Parameters
    ----------
    key_hash : str | None
        Content-addressed cache key, or ``None`` when bypassed.
    kernel : Any
        Compiled MLIR dispatcher with a single cached overload.
    np_return_dtype : np.dtype
        Inferred NumPy return dtype of the UDF.

    Returns
    -------
    bool
        ``True`` if the entry was written, otherwise ``False``.
    """
    cache_dir = get_cache_dir()
    if cache_dir is None or key_hash is None:
        return False
    if _planner_registry._planners:
        return False

    overloads = getattr(kernel, "overloads", None)
    if not overloads or len(overloads) != 1:
        return False
    wrapped = next(iter(overloads.values()))
    meta = getattr(wrapped, "metadata", None)
    if not isinstance(meta, dict):
        return False
    if meta.get("cubin") is None:
        return False
    if meta.get("targetoptions", {}).get("link"):
        return False

    impl = MLIRCacheImpl.__new__(MLIRCacheImpl)
    try:
        if not impl.check_cachable(wrapped):
            return False
        reduced = impl.reduce(wrapped)
        blob = {
            "format_version": _CACHE_FORMAT_VERSION,
            "key_hash": key_hash,
            "np_return_dtype": str(np.dtype(np_return_dtype)),
            "reduced": reduced,
        }
        payload = pickle.dumps(blob, protocol=pickle.HIGHEST_PROTOCOL)

        final_path = _entry_path(cache_dir, key_hash)
        parent = os.path.dirname(final_path)
        os.makedirs(parent, exist_ok=True)
        tmp_path = os.path.join(
            parent, f".{key_hash}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with open(tmp_path, "wb") as f:
                f.write(payload)
            os.replace(tmp_path, final_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        _STATS["saves"] += 1
        return True
    except Exception:
        _STATS["errors"] += 1
        return False


def try_load_apply_kernel(
    kernel_obj: Any,
) -> tuple[str | None, tuple[Any, np.dtype] | None]:
    """Compute apply key and try to load from persistent cache.

    Parameters
    ----------
    kernel_obj : ApplyKernelBase
        Kernel wrapper instance describing the frame, UDF, and extra args.

    Returns
    -------
    tuple[str | None, tuple[Any, np.dtype] | None]
        Tuple of ``(key_hash, loaded)`` where ``loaded`` is ``None`` on miss.
    """
    if get_cache_dir() is None:
        return None, None
    key_hash = compute_apply_cache_key(kernel_obj)
    loaded = try_load_kernel(key_hash, extensions=[mlir_string_arg_handler])
    return key_hash, loaded
