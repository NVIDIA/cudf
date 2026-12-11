# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional cuCascade-backed reads of remote parquet files."""

from __future__ import annotations

import ctypes
import errno
import importlib
import os
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version

import pylibcudf as plc

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "check_single_rank",
    "configure_cucascade",
    "enabled",
    "register_layouts",
    "register_layouts_from_sources",
    "wrap_sources",
]

_MAX_OPEN_THREADS = 32
_EXTENSION = "cudf_polars_cucascade"
# io_uring_setup has this number on every Linux architecture.
_SYS_IO_URING_SETUP = 425
# sizeof(struct io_uring_params)
_IO_URING_PARAMS_BYTES = 120

_lock = threading.Lock()
_cache: Any = None
_registered: set[str] = set()


def _installed_cudf_version() -> tuple[int, int] | None:
    """
    The (major, minor) of the libcudf in use, from the installed pylibcudf, or None.

    Read from the version file pylibcudf ships, not from package metadata: the
    distribution is named ``pylibcudf-cu12`` or ``pylibcudf-cu13`` when installed
    with pip.
    """
    try:
        from pylibcudf._version import __version__

        installed = Version(__version__)
    except (ImportError, OSError, InvalidVersion):
        return None
    return installed.major, installed.minor


def _load_extension() -> types.ModuleType:
    """Import the extension and check it was built against the libcudf that is in use."""
    try:
        module = importlib.import_module(_EXTENSION)
    except ImportError as err:
        raise ImportError(
            f"cucascade_cache_bytes is set but the {_EXTENSION} extension cannot be "
            "imported. It is built from source, against the libcudf of the environment it "
            "runs in. From the root of the cudf repository, run\n\n"
            "    pip install --no-build-isolation --no-deps ./python/cudf_polars/cucascade\n\n"
            "See python/cudf_polars/cucascade/README.md."
        ) from err
    built = tuple(module.built_against_cudf_version[:2])
    running = _installed_cudf_version()
    if running is not None and built != running:
        raise ImportError(
            f"{_EXTENSION} was built against libcudf {built[0]}.{built[1]}, but libcudf "
            f"{running[0]}.{running[1]} is installed. It subclasses libcudf types, so it only "
            "works with the libcudf it was built against: rebuild it with the command in "
            "python/cudf_polars/cucascade/README.md."
        )
    return module


def _io_uring_errno() -> int:
    """Create and close a one-entry io_uring; return 0, or the errno if that fails."""
    libc = ctypes.CDLL(None, use_errno=True)
    params = ctypes.create_string_buffer(_IO_URING_PARAMS_BYTES)
    fd = libc.syscall(_SYS_IO_URING_SETUP, ctypes.c_uint(1), params)
    if fd < 0:
        return ctypes.get_errno()
    os.close(fd)
    return 0


def _check_io_uring() -> None:
    """
    Refuse the cache in a process that cannot use io_uring.

    cuCascade reads S3 over io_uring and has no other transport. Without this
    check the cache is created, its reactors fail to start on their own threads,
    and the error surfaces at the first read. NVIDIA/cuCascade#317 proposes a
    check in cuCascade that would replace this one.
    """
    err = _io_uring_errno()
    if err == 0:
        return
    if err == errno.EPERM:
        reason = (
            "io_uring is not permitted in this process. The usual cause is a "
            "container seccomp profile that blocks it: the default profiles of "
            "Docker 25 and later and of containerd (Kubernetes' RuntimeDefault) do. "
            "Run with a profile that allows io_uring_setup, io_uring_enter and "
            "io_uring_register. The kernel.io_uring_disabled sysctl causes the same "
            "error."
        )
    elif err == errno.ENOSYS:
        reason = "this kernel does not support io_uring."
    else:
        reason = f"io_uring_setup failed: {os.strerror(err)}."
    raise RuntimeError(
        f"cucascade_cache_bytes is set, but the cache reads S3 over io_uring and {reason} "
        "Set cucascade_cache_bytes to 0 to read without the cache."
    )


def check_single_rank(cache_bytes: int, nranks: int) -> None:
    """
    Refuse the cache for an engine with more than one rank.

    Each rank would pin its own cache, and whether a rank reads the same files
    from one query to the next, which is what makes a cache pay off, has not been
    measured.

    Parameters
    ----------
    cache_bytes
        The requested cache size in bytes.
    nranks
        Number of ranks of the engine.

    Raises
    ------
    ValueError
        If ``cache_bytes`` is nonzero and ``nranks`` is greater than one.
    """
    if cache_bytes > 0 and nranks > 1:
        raise ValueError(
            "cucascade_cache_bytes is only supported with a single rank, but this "
            f"engine has {nranks} ranks. Set it to 0 to read without the cache."
        )


def configure_cucascade(cache_bytes: int) -> None:
    """
    Create the cuCascade cache for this process.

    The cache is process-global and is created once, so a later call with a
    different size has no effect.

    Parameters
    ----------
    cache_bytes
        Size of the host-memory cache in bytes. The memory is pinned here, at
        engine start, so the first query does not pay for it. 0 leaves the
        cache off.
    """
    global _cache  # noqa: PLW0603
    if cache_bytes == 0:
        return
    with _lock:
        if _cache is not None:
            return
        module = _load_extension()
        _check_io_uring()
        _cache = module.ScanCache(
            module.ScanCacheConfig(cache_bytes=cache_bytes, **_s3_settings())
        )


def _s3_settings() -> dict[str, str]:
    """
    Endpoint, region and credentials for the cache's S3 requests, from the environment.

    Only static credentials are read, once: an expiring ``AWS_SESSION_TOKEN`` is not
    refreshed, and profiles and instance roles are not used.
    """
    missing = [
        name
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
        if not os.environ.get(name)
    ]
    if missing:
        raise ValueError(
            "cucascade_cache_bytes is set, but the cache reads its S3 credentials from "
            "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN, and "
            f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set. "
            "Profiles and instance roles are not supported."
        )
    region = (
        os.environ.get("AWS_DEFAULT_REGION")
        or os.environ.get("AWS_REGION")
        or "us-east-1"
    )
    # AWS_ENDPOINT_URL points at another S3-compatible store, as it does for kvikio's
    # reads on the standard path; requests use path-style URLs.
    endpoint = (
        os.environ.get("AWS_ENDPOINT_URL") or f"https://s3.{region}.amazonaws.com"
    )
    return {
        "endpoint": endpoint.rstrip("/"),
        "region": region,
        "access_key": os.environ["AWS_ACCESS_KEY_ID"],
        "secret_key": os.environ["AWS_SECRET_ACCESS_KEY"],
        "session_token": os.environ.get("AWS_SESSION_TOKEN", ""),
    }


def enabled() -> bool:
    """Whether this process has a cuCascade cache."""
    return _cache is not None


def _is_s3(path: str) -> bool:
    # cuCascade reads only ``s3://`` objects; other remote schemes take the standard path.
    return str(path).startswith("s3://")


def _layout(info: Any) -> tuple[list[str], list[int], list[int], list[int]]:
    """
    Byte ranges of every column chunk of one parquet file.

    Parameters
    ----------
    info
        An object with ``path``, ``size`` and the parsed ``file_metadata``.

    Returns
    -------
    Column names, then for each column chunk its column index, offset and size.
    """
    file_metadata = info.file_metadata
    source = plc.io.SourceInfo([plc.io.types.FilepathSource(info.path, info.size)])

    def options(columns: list[str] | None) -> Any:
        opts = plc.io.parquet.ParquetReaderOptions.builder(source).build()
        if columns is not None:
            opts.set_column_names(columns)
        return opts

    def reader(opts: Any) -> Any:
        return plc.io.experimental.HybridScanReader.from_metadata(
            plc.io.experimental.HybridScanMetadata.from_parquet_metadata(
                file_metadata, opts
            )
        )

    base = options(None)
    row_groups = reader(base).all_row_groups(base)
    columns = list(file_metadata.columnchunk_metadata.keys())
    # The columns are the leaves (``s.x``, ``l.list.element``), so selecting all of them
    # returns one chunk per column per row group, row-group-major.
    all_opts = options(columns)
    ranges = reader(all_opts).all_column_chunks_byte_ranges(row_groups, all_opts)
    assert len(ranges) == len(row_groups) * len(columns)
    col_index = [k % len(columns) for k in range(len(ranges))]
    offsets = [rng.offset for rng in ranges]
    sizes = [rng.size for rng in ranges]
    return columns, col_index, offsets, sizes


def register_layouts(infos: Sequence[Any]) -> None:
    """
    Tell the cache where each column chunk of the given files lives.

    The cache uses the layout to rank columns by how often queries read them and
    to admit only the hot ones.

    Parameters
    ----------
    infos
        Objects with ``path``, ``size`` and the parsed ``file_metadata``.
    """
    if _cache is None:
        return
    for info in infos:
        path = str(info.path)
        if not _is_s3(path):
            continue
        with _lock:
            if path in _registered:
                continue
            _registered.add(path)
        columns, col_index, offsets, sizes = _layout(info)
        _cache.register_layout(
            path, path.rsplit("/", 1)[0], columns, col_index, offsets, sizes
        )


def register_layouts_from_sources(paths: Sequence[str], sources: Sequence[Any]) -> None:
    """
    Register the layout of files whose footers the engine did not read.

    Parameters
    ----------
    paths
        File paths.
    sources
        The sources returned by :func:`wrap_sources` for ``paths``.
    """
    if _cache is None:
        return
    with _lock:
        todo = [
            (p, s)
            for p, s in zip(paths, sources, strict=True)
            if str(p) not in _registered and _is_s3(str(p))
        ]
    if not todo:
        return
    footers = plc.io.parquet_metadata.read_parquet_footers(
        plc.io.types.SourceInfo([s for _, s in todo])
    )
    register_layouts(
        [
            types.SimpleNamespace(path=str(p), size=s.nbytes(), file_metadata=fm)
            for (p, s), fm in zip(todo, footers, strict=True)
        ]
    )


def wrap_sources(paths: Sequence[str]) -> list[Any] | None:
    """
    Return cuCascade-backed data sources for ``paths``.

    Opening a file the first time resolves its size and footer with one request;
    later opens of it need none.

    Parameters
    ----------
    paths
        File paths.

    Returns
    -------
    One source per path, or None when the cache is off or any path is not an
    ``s3://`` path, in which case the caller uses the standard read path. The
    caller must keep the returned list alive for as long as the sources are read.
    """
    if _cache is None or not paths or not all(_is_s3(p) for p in paths):
        return None
    if len(paths) == 1:
        return [_cache.open(str(paths[0]))]
    # Opening a source (size lookup plus footer read) releases the GIL.
    with ThreadPoolExecutor(min(_MAX_OPEN_THREADS, len(paths))) as pool:
        return list(pool.map(lambda p: _cache.open(str(p)), paths))
