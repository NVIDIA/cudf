# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for StreamingOptions."""

from __future__ import annotations

import argparse
import json
import os

import pytest

import polars as pl

import cudf_polars.engine.options as options_module
from cudf_polars.engine.hardware_binding import HardwareBindingPolicy
from cudf_polars.engine.options import (
    UNSPECIFIED,
    StreamingOptions,
    Unspecified,
    _parse_memory_resource_config,
)
from cudf_polars.utils.config import (
    ConfigOptions,
    DynamicPlanningOptions,
    MemoryResourceConfig,
    StreamingExecutor,
)


@pytest.fixture(autouse=True)
def _clean_rapidsmpf_env(clean_rapidsmpf_env: pytest.MonkeyPatch) -> None:
    """Keep ``RAPIDSMPF_*`` variables from the calling shell out of these tests."""


# ---------------------------------------------------------------------------
# Sentinel
# ---------------------------------------------------------------------------


def test_unspecified_is_singleton() -> None:
    assert Unspecified() is UNSPECIFIED


def test_unspecified_repr() -> None:
    assert repr(UNSPECIFIED) == "UNSPECIFIED"


# ---------------------------------------------------------------------------
# Default construction
# ---------------------------------------------------------------------------


def test_fields_are_keyword_only() -> None:
    with pytest.raises(TypeError, match="positional argument"):
        StreamingOptions(4)  # type: ignore[call-arg]


def test_all_fields_unspecified_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # Clear all env vars that StreamingOptions reads so every field stays UNSPECIFIED.
    for key in list(os.environ):
        if key.startswith(("RAPIDSMPF_", "CUDF_POLARS__")):
            monkeypatch.delenv(key, raising=False)
    opts = StreamingOptions()
    # Fields with no env var are always UNSPECIFIED.
    assert isinstance(opts.max_concurrent_io_tasks, Unspecified)
    assert isinstance(opts.raise_on_fail, Unspecified)
    assert isinstance(opts.parquet_options, Unspecified)
    # Fields whose env vars were cleared are also UNSPECIFIED.
    assert isinstance(opts.fallback_mode, Unspecified)
    assert isinstance(opts.log, Unspecified)
    assert opts.to_executor_options() == {}


# ---------------------------------------------------------------------------
# to_executor_options
# ---------------------------------------------------------------------------


def test_executor_options_includes_set_fields() -> None:
    opts = StreamingOptions(fallback_mode="raise", max_rows_per_partition=500_000)
    result = opts.to_executor_options()
    assert result["fallback_mode"] == "raise"
    assert result["max_rows_per_partition"] == 500_000
    assert "log" not in result


def test_executor_options_num_py_executors() -> None:
    result = StreamingOptions(num_py_executors=4).to_executor_options()
    assert result["num_py_executors"] == 4


@pytest.mark.parametrize(
    "value",
    [6, {"local": 3, "remote": 7}, {"remote": 7}, None],
)
def test_executor_options_max_concurrent_io_tasks(
    value: int | dict[str, int] | None,
) -> None:
    result = StreamingOptions(max_concurrent_io_tasks=value).to_executor_options()
    assert result["max_concurrent_io_tasks"] == value


@pytest.mark.parametrize(
    "env, expected",
    [
        ('{"local": 2, "remote": 7}', {"local": 2, "remote": 7}),
        ('{"remote": 7}', {"remote": 7}),
    ],
)
def test_executor_options_max_concurrent_io_tasks_env(
    monkeypatch: pytest.MonkeyPatch,
    env: str,
    expected: dict[str, int],
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS", env)
    opts = StreamingOptions()
    assert opts.max_concurrent_io_tasks == expected
    assert opts.to_executor_options()["max_concurrent_io_tasks"] == expected


def test_executor_options_max_concurrent_io_tasks_env_rejects_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__MAX_CONCURRENT_IO_TASKS", "auto")
    with pytest.raises(json.JSONDecodeError):
        StreamingOptions()


def test_executor_options_kvikio_nthreads() -> None:
    result = StreamingOptions(kvikio_nthreads=128).to_executor_options()
    assert result["kvikio_nthreads"] == 128


@pytest.mark.parametrize("value", [True, False])
def test_executor_options_sink_to_directory(*, value: bool) -> None:
    result = StreamingOptions(sink_to_directory=value).to_executor_options()
    assert result["sink_to_directory"] is value


def test_executor_options_sink_to_directory_absent_when_unspecified() -> None:
    assert "sink_to_directory" not in StreamingOptions().to_executor_options()


def test_executor_options_parallel_sink_batches_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__PARALLEL_SINK_BATCHES", "1")
    assert StreamingOptions().to_executor_options()["parallel_sink_batches"] is True
    assert (
        StreamingOptions(parallel_sink_batches=False).to_executor_options()[
            "parallel_sink_batches"
        ]
        is False
    )


def test_executor_options_join_filter_pushdown_disabled() -> None:
    result = StreamingOptions(join_filter_pushdown=None).to_executor_options()
    assert result["join_filter_pushdown"] is None


# ---------------------------------------------------------------------------
# to_engine_options
# ---------------------------------------------------------------------------


def test_engine_options_empty_when_all_unspecified() -> None:
    assert StreamingOptions().to_engine_options() == {}


def test_engine_options_includes_set_fields() -> None:
    result = StreamingOptions(raise_on_fail=True).to_engine_options()
    assert result["raise_on_fail"] is True
    assert "log" not in result


# ---------------------------------------------------------------------------
# to_rapidsmpf_options
# ---------------------------------------------------------------------------


def test_rapidsmpf_options_serialized() -> None:
    opts = StreamingOptions(
        statistics=True,
        pinned_memory=False,
        num_streaming_threads=8,
        ucxx_progress_mode="thread-polling",
        log="DEBUG",
        pinned_max_pool_size="4GiB",
        experimental_unbounded_file_read_cache="host",
        max_reservation_events=123,
    )
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings["statistics"] == "True"
    assert strings["pinned_memory"] == "False"
    assert strings["num_streaming_threads"] == "8"
    assert strings["ucxx_progress_mode"] == "thread-polling"
    assert strings["log"] == "DEBUG"
    assert strings["pinned_max_pool_size"] == "4GiB"
    assert strings["experimental_unbounded_file_read_cache"] == "host"
    assert strings["max_reservation_events"] == "123"


def test_rapidsmpf_options_unspecified_fields_absent() -> None:
    env_backup = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("RAPIDSMPF_")
    }
    try:
        assert StreamingOptions().to_rapidsmpf_options().get_strings() == {}
    finally:
        os.environ.update(env_backup)


def test_rapidsmpf_options_picks_up_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDSMPF_LOG", "TRACE")
    assert StreamingOptions().to_rapidsmpf_options().get_strings()["log"] == "TRACE"


def test_rapidsmpf_options_explicit_overrides_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAPIDSMPF_LOG", "TRACE")
    strings = StreamingOptions(log="WARN").to_rapidsmpf_options().get_strings()
    assert strings["log"] == "WARN"


def test_rapidsmpf_options_env_var_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDSMPF_LOG", raising=False)
    assert "log" not in StreamingOptions().to_rapidsmpf_options().get_strings()


def test_max_reservation_events_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDSMPF_MAX_RESERVATION_EVENTS", "456")
    options = StreamingOptions()

    assert options.max_reservation_events == 456
    assert (
        options.to_rapidsmpf_options().get_strings()["max_reservation_events"] == "456"
    )


def test_max_reservation_events_cli() -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)

    options = StreamingOptions._from_argparse(
        parser.parse_args(["--max-reservation-events", "789"])
    )

    assert options.max_reservation_events == 789


def test_ucxx_progress_mode_picks_up_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAPIDSMPF_UCXX_PROGRESS_MODE", "polling")
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings["ucxx_progress_mode"] == "polling"


def test_ucxx_progress_mode_explicit_overrides_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAPIDSMPF_UCXX_PROGRESS_MODE", "polling")
    strings = (
        StreamingOptions(ucxx_progress_mode="thread-polling")
        .to_rapidsmpf_options()
        .get_strings()
    )
    assert strings["ucxx_progress_mode"] == "thread-polling"


def test_ucxx_progress_mode_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDSMPF_UCXX_PROGRESS_MODE", raising=False)
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert "ucxx_progress_mode" not in strings


def test_pinned_max_pool_size_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDSMPF_PINNED_MAX_POOL_SIZE", "4GiB")
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings["pinned_max_pool_size"] == "4GiB"


def test_unbounded_file_read_cache_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE", "host")
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings["experimental_unbounded_file_read_cache"] == "host"


# ---------------------------------------------------------------------------
# memory_resource_config forwarding
# ---------------------------------------------------------------------------


def test_parse_memory_resource_config() -> None:
    """_parse_memory_resource_config converts a JSON string to MemoryResourceConfig."""
    config = _parse_memory_resource_config('{"qualname": "rmm.mr.CudaMemoryResource"}')
    assert isinstance(config, MemoryResourceConfig)
    assert config.qualname == "rmm.mr.CudaMemoryResource"


def test_from_argparse_memory_resource_config_passthrough() -> None:
    """MemoryResourceConfig instances pass through _from_argparse unchanged."""
    config = MemoryResourceConfig(qualname="rmm.mr.CudaMemoryResource")
    ns = argparse.Namespace(memory_resource_config=config)
    opts = StreamingOptions._from_argparse(ns)
    assert opts.memory_resource_config is config


def test_cli_memory_resource_config_roundtrip() -> None:
    """--memory-resource-config JSON roundtrips through CLI parsing."""
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    args = parser.parse_args(
        ["--memory-resource-config", '{"qualname": "rmm.mr.CudaAsyncMemoryResource"}']
    )
    opts = StreamingOptions._from_argparse(args)
    assert isinstance(opts.memory_resource_config, MemoryResourceConfig)
    assert opts.memory_resource_config.qualname == "rmm.mr.CudaAsyncMemoryResource"


def test_memory_resource_config_in_engine_options() -> None:
    """memory_resource_config is included in to_engine_options() when set."""
    config = MemoryResourceConfig(qualname="rmm.mr.CudaMemoryResource")
    opts = StreamingOptions(memory_resource_config=config)
    assert opts.to_engine_options()["memory_resource_config"] is config


# ---------------------------------------------------------------------------
# from_dict
# ---------------------------------------------------------------------------


def test_from_dict_empty_equals_default() -> None:
    assert StreamingOptions.from_dict({}) == StreamingOptions()


def test_from_dict_maps_known_fields() -> None:
    opts = StreamingOptions.from_dict(
        {"fallback_mode": "raise", "num_streaming_threads": 8}
    )
    assert opts.fallback_mode == "raise"
    assert opts.num_streaming_threads == 8
    assert isinstance(opts.log, Unspecified)


def test_from_dict_none_value_is_unspecified() -> None:
    opts = StreamingOptions.from_dict(
        {"fallback_mode": None, "max_concurrent_io_tasks": None}
    )
    assert isinstance(opts.fallback_mode, Unspecified)
    assert isinstance(opts.max_concurrent_io_tasks, Unspecified)


def test_from_dict_unknown_key_raises() -> None:
    with pytest.raises(TypeError):
        StreamingOptions.from_dict({"no_such_field": 42})


def test_from_dict_roundtrip() -> None:
    original = StreamingOptions(fallback_mode="silent", num_streaming_threads=4)
    reconstructed = StreamingOptions.from_dict(
        {"fallback_mode": "silent", "num_streaming_threads": 4}
    )
    assert reconstructed == original


# ---------------------------------------------------------------------------
# _from_argparse
# ---------------------------------------------------------------------------


def test_from_argparse_empty_namespace_equals_default() -> None:
    assert StreamingOptions._from_argparse(argparse.Namespace()) == StreamingOptions()


def test_from_argparse_direct_fields() -> None:
    opts = StreamingOptions._from_argparse(
        argparse.Namespace(fallback_mode="raise", max_rows_per_partition=500_000)
    )
    assert opts.fallback_mode == "raise"
    assert opts.max_rows_per_partition == 500_000


def test_from_argparse_renames() -> None:
    opts = StreamingOptions._from_argparse(
        argparse.Namespace(
            rapidsmpf_log="DEBUG",
            rapidsmpf_statistics=True,
            blocksize=1_000_000,
        )
    )
    assert opts.log == "DEBUG"
    assert opts.statistics is True
    assert opts.target_partition_size == 1_000_000


@pytest.mark.parametrize("flag", ["--dynamic-planning", "--no-dynamic-planning"])
def test_dynamic_planning_cli_removed(flag) -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([flag])


def test_from_dict_dynamic_planning_none_is_unspecified() -> None:
    assert isinstance(
        StreamingOptions.from_dict({"dynamic_planning": None}).dynamic_planning,
        Unspecified,
    )


# ---------------------------------------------------------------------------
# _add_cli_args
# ---------------------------------------------------------------------------


def test_add_cli_args_then_from_argparse_roundtrip() -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    args = parser.parse_args(
        [
            "--num-streaming-threads",
            "8",
            "--rapidsmpf-log",
            "DEBUG",
            "--raise-on-fail",
            "--pinned-max-pool-size",
            "4GiB",
            "--experimental-unbounded-file-read-cache",
            "host",
            "--max-concurrent-io-tasks",
            "6",
        ]
    )
    opts = StreamingOptions._from_argparse(args)
    assert opts.num_streaming_threads == 8
    assert opts.log == "DEBUG"
    assert opts.raise_on_fail is True
    assert opts.pinned_max_pool_size == "4GiB"
    assert opts.experimental_unbounded_file_read_cache == "host"
    assert opts.max_concurrent_io_tasks == 6
    # Unprovided args default to None → UNSPECIFIED
    assert isinstance(opts.fallback_mode, Unspecified)


def test_from_argparse_omitted_flag_still_picks_up_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__NUM_PY_EXECUTORS", "16")
    monkeypatch.setenv("RAPIDSMPF_NUM_STREAMING_THREADS", "16")

    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    args = parser.parse_args([])
    opts = StreamingOptions._from_argparse(args)

    assert opts.num_py_executors == 16
    assert opts.to_executor_options()["num_py_executors"] == 16
    assert opts.num_streaming_threads == 16


# ---------------------------------------------------------------------------
# to_dict / roundtrip
# ---------------------------------------------------------------------------


def test_to_dict_contains_only_set_fields() -> None:
    opts = StreamingOptions(
        fallback_mode="silent",
        num_streaming_threads=4,
        max_concurrent_io_tasks=6,
    )
    assert opts.to_dict() == {
        "fallback_mode": "silent",
        "num_streaming_threads": 4,
        "max_concurrent_io_tasks": 6,
    }


def test_to_dict_roundtrip() -> None:
    original = StreamingOptions(
        fallback_mode="silent",
        num_streaming_threads=4,
        log="DEBUG",
        raise_on_fail=True,
    )
    assert StreamingOptions.from_dict(original.to_dict()) == original


def test_to_dict_roundtrip_empty() -> None:
    opts = StreamingOptions()
    assert StreamingOptions.from_dict(opts.to_dict()) == opts


# ---------------------------------------------------------------------------
# hardware_binding
# ---------------------------------------------------------------------------


def test_hardware_binding_in_engine_options() -> None:
    result = StreamingOptions(
        hardware_binding=HardwareBindingPolicy(enabled=False)
    ).to_engine_options()
    assert result["hardware_binding"] == HardwareBindingPolicy(enabled=False)


def test_hardware_binding_env_var_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDF_POLARS__HARDWARE_BINDING", '{"enabled": false}')
    result = StreamingOptions().to_engine_options()
    assert result["hardware_binding"] == HardwareBindingPolicy(enabled=False)


def test_hardware_binding_cli_json() -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    args = parser.parse_args(["--hardware-binding", '{"raise_on_fail": true}'])
    opts = StreamingOptions._from_argparse(args)
    assert opts.hardware_binding == HardwareBindingPolicy(raise_on_fail=True)


def test_hardware_binding_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDF_POLARS__HARDWARE_BINDING", "not json")
    with pytest.raises(json.JSONDecodeError):
        StreamingOptions()


def test_hardware_binding_cli_disabled() -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    args = parser.parse_args(["--hardware-binding", '{"enabled": false}'])
    opts = StreamingOptions._from_argparse(args)
    assert opts.hardware_binding == HardwareBindingPolicy(enabled=False)


def test_rapidsmpf_options_disk_spill_dir(tmp_path) -> None:
    opts = StreamingOptions(disk_spill_dir=str(tmp_path))
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings["disk_spill_dir"] == str(tmp_path)


def test_rapidsmpf_options_disk_spill_dir_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("RAPIDSMPF_DISK_SPILL_DIR", str(tmp_path))
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings["disk_spill_dir"] == str(tmp_path)


def test_rapidsmpf_options_disk_spill_dir_cli(tmp_path) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    opts = StreamingOptions._from_argparse(
        parser.parse_args(["--disk-spill-dir", str(tmp_path)])
    )
    assert opts.disk_spill_dir == str(tmp_path)


def test_rapidsmpf_options_spill_host_limit() -> None:
    opts = StreamingOptions(spill_host_limit="96GiB")
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings["spill_host_limit"] == "96GiB"
    assert (
        "spill_host_limit"
        not in StreamingOptions().to_rapidsmpf_options().get_strings()
    )


def test_rapidsmpf_options_spill_host_limit_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAPIDSMPF_SPILL_HOST_LIMIT", "10%")
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings["spill_host_limit"] == "10%"


def test_rapidsmpf_options_spill_host_limit_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    opts = StreamingOptions._from_argparse(
        parser.parse_args(["--spill-host-limit", "64GiB"])
    )
    assert opts.spill_host_limit == "64GiB"


def test_executor_options_sort_strategy() -> None:
    opts = StreamingOptions(sort_strategy="external")
    assert opts.to_executor_options()["sort_strategy"] == "external"
    assert "sort_strategy" not in StreamingOptions().to_executor_options()


def test_executor_options_sort_strategy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__SORT_STRATEGY", "external")
    assert StreamingOptions().to_executor_options()["sort_strategy"] == "external"


def test_executor_options_sort_strategy_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    opts = StreamingOptions._from_argparse(
        parser.parse_args(["--sort-strategy", "external"])
    )
    assert opts.sort_strategy == "external"
    with pytest.raises(SystemExit):
        parser.parse_args(["--sort-strategy", "bogus"])


# ---------------------------------------------------------------------------
# RAPIDSMPF_* environment variables without a field
# ---------------------------------------------------------------------------

UNKNOWN_VAR = "RAPIDSMPF_NOT_A_REAL_OPTION"
KNOWN_VAR = "RAPIDSMPF_KNOWN_WITHOUT_FIELD"


@pytest.fixture(autouse=True)
def _known_option_without_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """Add an option to rapidsmpf's ``DEFAULTS`` that has no field."""
    monkeypatch.setattr(
        options_module,
        "_RAPIDSMPF_DEFAULTS",
        {**options_module._RAPIDSMPF_DEFAULTS, "known_without_field": "0"},
    )


def test_rapidsmpf_env_without_field_is_forwarded(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    clean_rapidsmpf_env.setenv(KNOWN_VAR, "42")
    strings = StreamingOptions().to_rapidsmpf_options().get_strings()
    assert strings == {"known_without_field": "42"}


def test_rapidsmpf_env_field_name_is_case_insensitive(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    clean_rapidsmpf_env.setenv("RAPIDSMPF_log", "TRACE")
    opts = StreamingOptions()
    assert opts.log == "TRACE"
    assert opts.to_rapidsmpf_options().get_strings() == {"log": "TRACE"}


@pytest.mark.parametrize(
    "var", ["RAPIDSMPF_NUM_STREAMING_THREADS", "RAPIDSMPF_num_streaming_threads"]
)
def test_rapidsmpf_env_explicit_unspecified_field_is_omitted(
    clean_rapidsmpf_env: pytest.MonkeyPatch, var: str
) -> None:
    clean_rapidsmpf_env.setenv(var, "8")
    opts = StreamingOptions.from_dict({"num_streaming_threads": None})
    assert isinstance(opts.num_streaming_threads, Unspecified)
    assert opts.to_rapidsmpf_options().get_strings() == {}


def test_rapidsmpf_env_duplicate_names_raise(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    clean_rapidsmpf_env.setenv("RAPIDSMPF_LOG", "TRACE")
    clean_rapidsmpf_env.setenv("RAPIDSMPF_log", "DEBUG")
    with pytest.raises(ValueError, match="both set the rapidsmpf option 'log'"):
        StreamingOptions()


def test_extra_rapidsmpf_options_read_at_construction(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    opts = StreamingOptions()
    clean_rapidsmpf_env.setenv(KNOWN_VAR, "42")
    assert isinstance(opts.extra_rapidsmpf_options, Unspecified)
    assert opts.to_rapidsmpf_options().get_strings() == {}


def test_extra_rapidsmpf_options_in_dict_and_eq(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    without_env = StreamingOptions(fallback_mode="silent")
    clean_rapidsmpf_env.setenv(KNOWN_VAR, "42")
    with_env = StreamingOptions(fallback_mode="silent")
    assert with_env.extra_rapidsmpf_options == {"known_without_field": "42"}
    assert with_env != without_env
    assert with_env.to_dict() == {
        "fallback_mode": "silent",
        "extra_rapidsmpf_options": {"known_without_field": "42"},
    }
    assert StreamingOptions.from_dict(with_env.to_dict()) == with_env


def test_extra_rapidsmpf_options_explicit() -> None:
    opts = StreamingOptions(
        extra_rapidsmpf_options={"Known_Without_Field": "42", "log": "DEBUG"},
        log="TRACE",
    )
    assert opts.to_rapidsmpf_options().get_strings() == {
        "known_without_field": "42",
        "log": "TRACE",
    }
    opts = StreamingOptions(extra_rapidsmpf_options={"not_a_real_option": "x"})
    with pytest.raises(ValueError, match=UNKNOWN_VAR):
        opts.to_rapidsmpf_options()


@pytest.mark.parametrize(
    "mode,source",
    [
        ("raise", "default"),
        ("raise", "explicit"),
        ("warn", "explicit"),
        ("forward", "explicit"),
        ("drop", "explicit"),
        ("drop", "env"),
    ],
)
def test_unknown_rapidsmpf_env_mode(
    clean_rapidsmpf_env: pytest.MonkeyPatch, mode: str, source: str
) -> None:
    clean_rapidsmpf_env.setenv(UNKNOWN_VAR, "x")
    clean_rapidsmpf_env.setenv(KNOWN_VAR, "42")
    if source == "explicit":
        opts = StreamingOptions(unknown_rapidsmpf_env_mode=mode)  # type: ignore[arg-type]
    else:
        if source == "env":
            clean_rapidsmpf_env.setenv("CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE", mode)
        opts = StreamingOptions()
    if mode == "raise":
        with pytest.raises(ValueError, match=UNKNOWN_VAR):
            opts.to_rapidsmpf_options()
    elif mode == "drop":
        strings = opts.to_rapidsmpf_options().get_strings()
        assert strings == {"known_without_field": "42"}
    elif mode == "forward":
        # No warning: pytest turns warnings into errors.
        strings = opts.to_rapidsmpf_options().get_strings()
        assert strings == {"known_without_field": "42", "not_a_real_option": "x"}
    else:
        with pytest.warns(UserWarning, match=UNKNOWN_VAR):
            strings = opts.to_rapidsmpf_options().get_strings()
        assert strings == {"known_without_field": "42", "not_a_real_option": "x"}


def test_to_rapidsmpf_options_mode_override(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    clean_rapidsmpf_env.setenv(UNKNOWN_VAR, "x")
    opts = StreamingOptions(unknown_rapidsmpf_env_mode="raise")
    strings = opts.to_rapidsmpf_options(
        unknown_rapidsmpf_env_mode="forward"
    ).get_strings()
    assert strings == {"not_a_real_option": "x"}
    with pytest.raises(ValueError, match=UNKNOWN_VAR):
        opts.to_rapidsmpf_options()


def test_unknown_rapidsmpf_env_mode_invalid(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="unknown_rapidsmpf_env_mode"):
        StreamingOptions(unknown_rapidsmpf_env_mode="bogus").to_rapidsmpf_options()  # type: ignore[arg-type]


def test_unknown_rapidsmpf_env_mode_cli(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    opts = StreamingOptions._from_argparse(
        parser.parse_args(["--unknown-rapidsmpf-env-mode", "drop"])
    )
    assert opts.unknown_rapidsmpf_env_mode == "drop"
    assert opts.to_rapidsmpf_options().get_strings() == {}


def test_resolve_rapidsmpf_options_does_not_modify_input() -> None:
    from rapidsmpf.config import Options

    from cudf_polars.engine.core import resolve_rapidsmpf_options

    options = Options({"log": "WARN"})
    resolved = resolve_rapidsmpf_options(options).get_strings()
    assert resolved["log"] == "WARN"
    assert "num_streaming_threads" in resolved
    assert options.get_strings() == {"log": "WARN"}


def test_rapidsmpf_env_prefixed_name_of_non_rapidsmpf_field_is_forwarded(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    # The field reads CUDF_POLARS__EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE, so the
    # RAPIDSMPF_ variable with the same option name goes through the policy.
    clean_rapidsmpf_env.setenv(
        "RAPIDSMPF_EXPERIMENTAL_UNBOUNDED_FILE_READ_CACHE", "host"
    )
    opts = StreamingOptions(unknown_rapidsmpf_env_mode="forward")
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings == {"experimental_unbounded_file_read_cache": "host"}


def test_resolve_rapidsmpf_options_none_raises(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    from cudf_polars.engine.core import resolve_rapidsmpf_options

    clean_rapidsmpf_env.setenv(UNKNOWN_VAR, "x")
    with pytest.raises(ValueError, match=UNKNOWN_VAR):
        resolve_rapidsmpf_options(None)


def test_resolve_rapidsmpf_options_none_reads_mode_from_env(
    clean_rapidsmpf_env: pytest.MonkeyPatch,
) -> None:
    from cudf_polars.engine.core import resolve_rapidsmpf_options

    clean_rapidsmpf_env.setenv(UNKNOWN_VAR, "x")
    clean_rapidsmpf_env.setenv(KNOWN_VAR, "42")
    clean_rapidsmpf_env.setenv("CUDF_POLARS__UNKNOWN_RAPIDSMPF_ENV_MODE", "warn")
    with pytest.warns(UserWarning, match=UNKNOWN_VAR):
        strings = resolve_rapidsmpf_options(None).get_strings()
    assert strings["not_a_real_option"] == "x"
    assert strings["known_without_field"] == "42"


def test_rapidsmpf_options_memory_reserve_spill_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RAPIDSMPF_MEMORY_RESERVE_SPILL_ON_TIMEOUT", raising=False)
    opts = StreamingOptions(memory_reserve_spill_on_timeout=True)
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings["memory_reserve_spill_on_timeout"] == "True"
    assert (
        "memory_reserve_spill_on_timeout"
        not in StreamingOptions().to_rapidsmpf_options().get_strings()
    )


@pytest.mark.parametrize(
    "value,expected", [("true", True), ("1", True), ("false", False)]
)
def test_rapidsmpf_options_memory_reserve_spill_on_timeout_env(
    monkeypatch: pytest.MonkeyPatch, value: str, *, expected: bool
) -> None:
    monkeypatch.setenv("RAPIDSMPF_MEMORY_RESERVE_SPILL_ON_TIMEOUT", value)
    opts = StreamingOptions()
    assert opts.memory_reserve_spill_on_timeout is expected
    strings = opts.to_rapidsmpf_options().get_strings()
    assert strings["memory_reserve_spill_on_timeout"] == str(expected)


@pytest.mark.parametrize(
    "flag,expected",
    [
        ("--memory-reserve-spill-on-timeout", True),
        ("--no-memory-reserve-spill-on-timeout", False),
    ],
)
def test_rapidsmpf_options_memory_reserve_spill_on_timeout_cli(
    flag: str, *, expected: bool
) -> None:
    parser = argparse.ArgumentParser()
    StreamingOptions._add_cli_args(parser)
    opts = StreamingOptions._from_argparse(parser.parse_args([flag]))
    assert opts.memory_reserve_spill_on_timeout is expected


@pytest.mark.parametrize("value", ["0", "false", "1", "true", "unused"])
@pytest.mark.parametrize("direct", [False, True])
def test_dynamic_planning_env_is_ignored(monkeypatch, value, direct) -> None:
    monkeypatch.setenv("CUDF_POLARS__EXECUTOR__DYNAMIC_PLANNING", value)
    if direct:
        executor = StreamingExecutor()
    else:
        executor = ConfigOptions.from_polars_engine(
            pl.GPUEngine(executor_options={"min_device_size": 8_000_000_000})
        ).executor
    assert isinstance(executor.dynamic_planning, DynamicPlanningOptions)


@pytest.mark.parametrize("value", [None, False, 0, "off", [], object()])
@pytest.mark.parametrize("direct", [False, True])
def test_dynamic_planning_invalid_type(value, direct) -> None:
    match = f"dynamic_planning must be .* instance or dict, got {type(value).__name__}"
    if direct:
        with pytest.raises(TypeError, match=match):
            StreamingExecutor(dynamic_planning=value)
    else:
        with pytest.raises(TypeError, match=match):
            ConfigOptions.from_polars_engine(
                pl.GPUEngine(
                    executor_options={
                        "min_device_size": 8_000_000_000,
                        "dynamic_planning": value,
                    }
                )
            )
