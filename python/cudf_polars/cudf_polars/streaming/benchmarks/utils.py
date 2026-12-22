# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark utilities for the RapidsMPF SPMD and Ray frontends."""

from __future__ import annotations

import argparse
import dataclasses
import enum
import importlib
import importlib.util
import json
import os
import pprint
import re
import shlex
import sys
import textwrap
import time
import traceback
import uuid
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import nvtx

import polars as pl

__all__: list[str] = [
    "COUNT_DTYPE",
    "FailedRecord",
    "QueryResult",
    "QueryRunResult",
    "RunConfig",
    "RunOptions",
    "SuccessRecord",
    "ValidationMethod",
    "_add_dataset_args",
    "build_parser",
    "duckdb_query_connection",
    "get_data",
    "parse_args",
    "run_duckdb",
    "run_polars",
    "run_polars_query",
]

# The dtype for count() aggregations depends on the presence
# of the polars-runtime-64 package (`polars[rt64]`).
HAS_POLARS_RT_64 = pl.config.plr.RUNTIME_REPR == "rt64"
COUNT_DTYPE = pl.UInt64() if HAS_POLARS_RT_64 else pl.UInt32()

try:
    import psutil
except ImportError:
    psutil = None

try:
    import duckdb

    duckdb_err = None
except ImportError as e:
    duckdb = None
    duckdb_err = e

try:
    import pynvml
except ImportError:
    pynvml = None


try:
    import cudf_polars.quent
    from cudf_polars.dsl.ir import IRExecutionContext
    from cudf_polars.dsl.translate import Translator
    from cudf_polars.engine.core import StreamingEngine
    from cudf_polars.quent._export import (
        write_quent_browser_bundle,
        write_quent_export,
    )
    from cudf_polars.streaming.benchmarks.asserts import (
        ValidationError,
        assert_tpch_result_equal,
    )
    from cudf_polars.streaming.explain import explain_query
    from cudf_polars.streaming.parallel import evaluate_streaming
    from cudf_polars.utils.config import ConfigOptions

    CUDF_POLARS_AVAILABLE = True
except ImportError:
    CUDF_POLARS_AVAILABLE = False

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    from cudf_polars.engine.options import StreamingOptions
    from cudf_polars.quent import QuentConfig
    from cudf_polars.quent._export import BrowserBundleInfo

POLARS_VALIDATION_OPTIONS: dict[str, Any] = {
    "check_row_order": True,
    "check_column_order": True,
    "check_dtypes": True,
    "check_exact": False,
    "rel_tol": 1e-5,
    "abs_tol": 1e-2,
}


@dataclasses.dataclass(kw_only=True)
class RunOptions:
    """
    Options controlling a benchmark run, decoupled from argparse.

    Construct directly for programmatic / test callers, or use
    :meth:`from_args` to build from a parsed :class:`argparse.Namespace`.
    """

    debug: bool = False
    explain: bool = False
    explain_logical: bool = False
    explain_partition_plan: bool = False
    print_plans: bool = False
    print_results: bool = False
    summarize: bool = False
    output: Path | None = None
    output_expected_directory: Path | None = None
    results_directory: Path | None = None
    validation_abs_tol: float = POLARS_VALIDATION_OPTIONS["abs_tol"]

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> RunOptions:
        """Create a RunOptions from a parsed argparse.Namespace."""
        return cls(
            debug=args.debug,
            explain=args.explain,
            explain_logical=args.explain_logical,
            explain_partition_plan=args.explain_partition_plan,
            print_plans=args.print_plans,
            print_results=args.print_results,
            summarize=args.summarize,
            output=args.output,
            output_expected_directory=args.output_expected_directory,
            results_directory=args.results_directory,
            validation_abs_tol=args.validation_abs_tol,
        )


def get_validation_options(run_options: RunOptions) -> dict[str, Any]:
    """Get validation options dict from RunOptions."""
    return {
        **POLARS_VALIDATION_OPTIONS,
        "abs_tol": run_options.validation_abs_tol,
    }


class QueryMode(enum.Enum):
    """How benchmark queries are defined."""

    DATAFRAME = "dataframe"
    SQL = "sql"


_STREAMING_FRONTENDS = frozenset({"dask", "ray", "spmd"})
_CPU_ENGINES = frozenset({"polars-cpu", "duckdb"})

EXIT_SUCCESS = 0
EXIT_QUERY_FAILURE = 3
EXIT_VALIDATION_FAILURE = 4
EXIT_OUTPUT_FAILURE = 5


def benchmark_exit_code(
    query_failures: list[tuple[int, int]],
    validation_failures: list[int],
    *,
    output_failed: bool = False,
) -> int:
    """Map a run's failures to the process exit code."""
    if query_failures:
        return EXIT_QUERY_FAILURE
    if validation_failures:
        return EXIT_VALIDATION_FAILURE
    if output_failed:
        return EXIT_OUTPUT_FAILURE
    return EXIT_SUCCESS


@dataclasses.dataclass
class NightlyRole:
    """Role indicating a nightly benchmark run."""

    type: Literal["nightly"] = dataclasses.field(default="nightly", init=False)
    date: str = dataclasses.field(
        default_factory=lambda: datetime.now(UTC).date().isoformat()
    )


@dataclasses.dataclass
class NsysRole:
    """Role indicating a benchmark run with nsys profiling enabled."""

    type: Literal["nsys"] = dataclasses.field(default="nsys", init=False)


@dataclasses.dataclass
class QuentRole:
    type: Literal["quent"] = dataclasses.field(default="quent", init=False)
    filename: str


@dataclasses.dataclass
class QuentBrowserRole:
    """Role indicating a serverless Quent browser payload."""

    type: Literal["quent-browser"] = dataclasses.field(
        default="quent-browser", init=False
    )
    filename: str
    engine_id: str
    schema_digest: str
    format_version: int
    context_count: int
    event_count: int
    quent_revision: str
    model_name: Literal["cudf-polars"] = dataclasses.field(
        default="cudf-polars", init=False
    )


Role = NightlyRole | NsysRole | QuentRole | QuentBrowserRole


@dataclasses.dataclass
class ValidationResult:
    """
    Result of a validation run.

    Parameters
    ----------
    status
        The status of the validation. Either 'Passed' or 'Failed'.
    message
        The message from the validation. This should be ``None`` if
        the validation passed, and a string describing the failure otherwise.
    details
        Additional details about the validation failure.
    """

    status: Literal["Passed", "Failed"]
    message: str | None
    details: dict[str, Any] | None = None

    @classmethod
    def from_error(cls, error: Exception) -> ValidationResult:
        """
        Create a ValidationResult from some exception.

        Parameters
        ----------
        error : Exception
            The error to create a ValidationResult from.

            This will correctly propagate "message" and "details" from
            ``cudf_polars.testing.asserts.ValidationError``.

        Returns
        -------
        ValidationResult
            The ValidationResult created from the error.
        """
        match error:
            case ValidationError(message=message, details=details):
                return cls(status="Failed", message=message, details=details)
            case _:
                return cls(status="Failed", message=str(error))


@dataclasses.dataclass
class ValidationMethod:
    """
    Information about how the validation was performed.

    Parameters
    ----------
    expected_source
        A name indicating the source of the expected results.

        - 'polars-cpu': Run polars against the same data
        - 'duckdb': Run duckdb against the same data
        - 'duckdb-disk': Compare to duckdb pregenerated results on disk

    comparison_method
        How the comparison was performed. Currently, only
        'polars' is supported, which indicates that ``polars.testing.assert_frame_equal``
        was used.

    comparison_options
        Additional options passed to the comparison method, controlling
        things like the tolerance for floating point comparisons.

    expected_location
        Optional path to disk-based expected results, must be provided if
        source is "duckdb-disk".
    """

    expected_source: Literal["polars-cpu", "duckdb", "duckdb-disk"]
    comparison_method: Literal["polars"]
    comparison_options: dict[str, Any]
    expected_location: str | None

    def expected_file(self, q_id: int) -> str:
        """Return path to disk-based result for the given query."""
        if self.expected_location is None:
            raise RuntimeError("No expected location given")

        return self.expected_location.rstrip("/") + f"/q*{q_id:02d}.parquet"


@dataclasses.dataclass(kw_only=True)
class FailedRecord:
    """Records a failed query iteration."""

    query: int
    iteration: int
    status: Literal["error"] = "error"
    traceback: str


@dataclasses.dataclass(kw_only=True)
class SuccessRecord:
    """Results for a single run of a single PDS-H query."""

    query: int
    iteration: int
    duration: float
    statistics: dict[str, Any] | None = None
    io_summaries: dict[str, dict[str, Any]] | None = None
    validation_result: ValidationResult | None = None
    status: Literal["success"] = "success"

    @classmethod
    def new(
        cls,
        query: int,
        iteration: int,
        duration: float,
        statistics: dict[str, Any] | None = None,
        io_summaries: dict[str, dict[str, Any]] | None = None,
    ) -> SuccessRecord:
        """Create a Record from plain data."""
        return cls(
            query=query,
            iteration=iteration,
            duration=duration,
            statistics=statistics,
            io_summaries=io_summaries,
        )


@dataclasses.dataclass
class QueryRunResult:
    """Result of running a single query (all iterations)."""

    query_records: list[SuccessRecord | FailedRecord]
    iteration_failures: list[tuple[int, int]]
    validation_failed: bool
    partition_plan_rows: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class VersionInfo:
    """Information about the commit of the software used to run the query."""

    version: str
    commit: str


@dataclasses.dataclass
class PackageVersions:
    """Information about the versions of the software used to run the query."""

    cudf_polars: VersionInfo
    polars: str
    python: str
    rapidsmpf: str | VersionInfo | None
    duckdb: str | None

    @classmethod
    def collect(cls) -> PackageVersions:
        """Collect the versions of the software used to run the query."""
        packages = [
            "cudf_polars",
            "duckdb",
            "polars",
            "rapidsmpf",
        ]
        versions: dict[str, str | VersionInfo | None] = {}
        for name in packages:
            try:
                package = importlib.import_module(name)
            except (AttributeError, ImportError):
                versions[name] = None
            else:
                if name in ("cudf_polars", "rapidsmpf"):
                    versions[name] = VersionInfo(
                        version=package.__version__,
                        commit=package.__git_commit__,
                    )
                else:
                    versions[name] = package.__version__

        versions["python"] = ".".join(str(v) for v in sys.version_info[:3])
        # we manually ensure that only cudf-polars and rapidsmpf have a VersionInfo
        return cls(**versions)  # type: ignore[arg-type]


@dataclasses.dataclass
class GPUInfo:
    """Information about a specific GPU."""

    name: str
    index: int
    free_memory: int | None
    used_memory: int | None
    total_memory: int | None

    @classmethod
    def from_index(cls, index: int) -> GPUInfo:
        """Create a GPUInfo from an index."""
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        try:
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return cls(
                name=pynvml.nvmlDeviceGetName(handle),
                index=index,
                free_memory=memory.free,
                used_memory=memory.used,
                total_memory=memory.total,
            )
        except pynvml.NVMLError_NotSupported:
            # Happens on systems without traditional GPU memory (e.g., Grace Hopper),
            # where nvmlDeviceGetMemoryInfo is not supported.
            # See: https://github.com/NVIDIA/cudf/issues/19427
            return cls(
                name=pynvml.nvmlDeviceGetName(handle),
                index=index,
                free_memory=None,
                used_memory=None,
                total_memory=None,
            )


@dataclasses.dataclass
class CPUInfo:
    """Information about the host CPU."""

    model: str | None
    physical_cores: int | None
    logical_cores: int | None

    @classmethod
    def collect(cls) -> CPUInfo:
        """Collect CPU information."""
        model: str | None = None
        try:
            with Path("/proc/cpuinfo").open() as f:
                for line in f:
                    if line.startswith("model name"):
                        model = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        physical_cores: int | None = None
        logical_cores: int | None = None
        if psutil is not None:
            physical_cores = psutil.cpu_count(logical=False)
            logical_cores = psutil.cpu_count(logical=True)
        return cls(
            model=model, physical_cores=physical_cores, logical_cores=logical_cores
        )


@dataclasses.dataclass
class HardwareInfo:
    """Information about the hardware used to run the query."""

    gpus: list[GPUInfo]
    cpu: CPUInfo
    # TODO: ucx

    @classmethod
    def collect(cls, *, collect_gpus: bool = True) -> HardwareInfo:
        """
        Collect the hardware information.

        Parameters
        ----------
        collect_gpus : bool, optional
            Whether to collect GPU information.

        Returns
        -------
        HardwareInfo
            The hardware information.
        """
        if collect_gpus and pynvml is not None:
            pynvml.nvmlInit()
            gpus = [GPUInfo.from_index(i) for i in range(pynvml.nvmlDeviceGetCount())]
        else:
            # No GPUs -- CPU-only frontend or NVML unavailable
            gpus = []
        return cls(gpus=gpus, cpu=CPUInfo.collect())


def get_data(path: str | Path, table_name: str, suffix: str = "") -> pl.LazyFrame:
    """
    Get table from dataset.

    Supports both single-file (e.g. ``supplier.parquet``) and
    directory-based (e.g. ``supplier/``) parquet layouts.
    When the file ``{path}/{table_name}{suffix}`` does not exist on the
    local filesystem, falls back to scanning ``{path}/{table_name}`` as a
    directory of parquet files.
    """
    file_path = str(path).removesuffix("/") + f"/{table_name}{suffix}"
    return pl.scan_parquet(file_path)


def _infer_scale_factor(name: str, path: str | Path, suffix: str) -> int | float:
    if "pdsh" in name:
        supplier = get_data(path, "supplier", suffix)
        num_rows = supplier.select(pl.len()).collect().item(0, 0)
        return num_rows / 10_000

    elif "pdsds" in name:
        # TODO: Keep a map of SF-row_count because of nonlinear scaling
        # See: https://www.tpc.org/TPC_Documents_Current_Versions/pdf/TPC-DS_v4.0.0.pdf pg.46
        customer = get_data(path, "promotion", suffix)
        num_rows = customer.select(pl.len()).collect().item(0, 0)
        return num_rows / 300

    else:
        raise ValueError(f"Invalid benchmark script name: '{name}'.")


def record_from_dict(data: dict[str, Any]) -> SuccessRecord | FailedRecord:
    """
    Read one iteration record back from its serialized form.

    Parameters
    ----------
    data
        One entry of a run's ``records``.

    Returns
    -------
    The record, typed by its ``status``.

    Raises
    ------
    ValueError
        If the status is unrecognized.
    """
    status = data["status"]
    if status == "success":
        validation = data.get("validation_result")
        return SuccessRecord(
            query=data["query"],
            iteration=data["iteration"],
            duration=data["duration"],
            statistics=data.get("statistics"),
            io_summaries=data.get("io_summaries"),
            validation_result=(
                ValidationResult(**validation) if validation is not None else None
            ),
        )
    if status == "error":
        return FailedRecord(
            query=data["query"],
            iteration=data["iteration"],
            traceback=data["traceback"],
        )
    raise ValueError(f"Unrecognized iteration status: {status!r}")


@dataclasses.dataclass(kw_only=True)
class RunConfig:
    """Benchmark run configuration for SPMD / Ray / DuckDB frontends."""

    engine_name: Literal["polars-cpu", "cudf-polars", "duckdb"]
    # Query selection & dataset
    queries: list[int]
    query_set: str
    dataset_path: str | Path
    scale_factor: int | float
    suffix: str
    qualification: bool = False
    query_mode: QueryMode = QueryMode.DATAFRAME
    sql_directory: Path | None = None

    # Execution mode
    frontend: Literal["dask", "duckdb", "in-memory", "polars-cpu", "ray", "spmd"]
    connect: str | None = None
    num_gpus: int | None = None

    # Run parameters
    iterations: int
    sleep_between_iterations: float = 0
    io_mode: Literal["cold", "lukewarm", "hot"] = "lukewarm"
    collect_traces: bool = False
    # All streaming/rapidsmpf/engine knobs
    streaming_options: StreamingOptions = dataclasses.field(
        default_factory=lambda: __import__(
            "cudf_polars.engine.options",
            fromlist=["StreamingOptions"],
        ).StreamingOptions()
    )

    # Validation
    validation_method: ValidationMethod | None = None

    # DuckDB configuration
    duckdb_threads: int | None = None
    duckdb_memory_limit: str | None = None
    duckdb_temp_dir: str | None = None

    # Metadata / output (populated at runtime)
    n_workers: int = 1
    extra_info: dict[str, Any] = dataclasses.field(default_factory=dict)
    versions: PackageVersions = dataclasses.field(
        default_factory=PackageVersions.collect
    )
    records: dict[int, list[SuccessRecord | FailedRecord]] = dataclasses.field(
        default_factory=dict
    )
    hardware: HardwareInfo = dataclasses.field(default_factory=HardwareInfo.collect)
    run_id: uuid.UUID = dataclasses.field(default_factory=uuid.uuid4)
    timestamp: str = dataclasses.field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    command_line: str
    capture_env_vars: str
    roles: list[Role] = dataclasses.field(default_factory=list)
    sku_name: str | None = None
    storage_configuration_name: str | None = None
    benchmark_definition_name: str | None = None
    node_count: int | None = None

    def __post_init__(self) -> None:  # noqa: D105
        if self.io_mode == "hot" and self.iterations < 2:
            raise ValueError(
                "--io-mode hot requires at least 2 iterations: "
                "iteration 0 warms the cache, iterations 1+ are the hot measurements."
            )

        # Update `extra_info.environment` with the captured environment variables.
        self.extra_info.setdefault("environment", {})
        for var in self.capture_env_vars.split(","):
            var_ = var.strip()
            if var_:
                self.extra_info["environment"][var_] = os.environ.get(var_)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> RunConfig:
        """Create a RunConfig from command line arguments."""
        from cudf_polars.engine.options import StreamingOptions

        streaming_options = StreamingOptions._from_argparse(args)
        # Fail on unknown rapidsmpf options at startup, also for runs that
        # build no engine, such as DuckDB.
        streaming_options.to_rapidsmpf_options()

        path = args.path
        name = args.query_set
        scale_factor = args.scale

        if args.qualification and "pdsds" not in name:
            raise ValueError("--qualification can only be used with PDS-DS benchmarks.")

        if scale_factor is None:
            if "pdsds" in name:
                raise ValueError(
                    "--scale is required for PDS-DS benchmarks.\n"
                    "TODO: This will be inferred once we maintain a map of scale factors to row counts."
                )
            if path is None:
                raise ValueError(
                    "Must specify --root and --scale if --path is not specified."
                )
            # For PDS-H, infer scale factor based on row count
            scale_factor = _infer_scale_factor(name, path, args.suffix)
        if path is None:
            path = f"{args.root}/scale-{scale_factor}"

        scale_factor = float(scale_factor)
        try:
            scale_factor_int = int(scale_factor)
        except ValueError:
            pass
        else:
            if scale_factor_int == scale_factor:
                scale_factor = scale_factor_int

        skip_scale_factor_inference = (
            "LIBCUDF_IO_REROUTE_LOCAL_DIR_PATTERN" in os.environ
        ) and ("LIBCUDF_IO_REROUTE_REMOTE_DIR_PATTERN" in os.environ)

        if (
            "pdsh" in name
            and args.scale is not None
            and skip_scale_factor_inference is False
        ):
            # Validate the user-supplied scale factor
            sf_inf = _infer_scale_factor(name, path, args.suffix)
            rel_error = abs((scale_factor - sf_inf) / sf_inf)
            if rel_error > 0.01:
                raise ValueError(
                    f"Specified scale factor is {args.scale}, "
                    f"but the inferred scale factor is {sf_inf}."
                )

        if args.validate_directory is not None:
            validation_method = ValidationMethod(
                expected_source="duckdb-disk",
                comparison_method="polars",
                comparison_options=get_validation_options(RunOptions.from_args(args)),
                expected_location=args.validate_directory,
            )
        elif args.validate_against is not None:
            validation_method = ValidationMethod(
                args.validate_against,
                comparison_method="polars",
                comparison_options=get_validation_options(RunOptions.from_args(args)),
                expected_location=None,
            )
        else:
            validation_method = None

        engine_name: Literal["polars-cpu", "cudf-polars", "duckdb"]
        if args.frontend == "duckdb":
            engine_name = "duckdb"
        elif args.frontend == "polars-cpu":
            engine_name = "polars-cpu"
        else:
            engine_name = "cudf-polars"

        roles: list[Role] = []
        if args.role_nightly:
            roles.append(NightlyRole())
        if args.role_nsys:
            roles.append(NsysRole())

        return cls(
            engine_name=engine_name,
            queries=args.query,
            query_set=name,
            dataset_path=path,
            scale_factor=scale_factor,
            suffix=args.suffix if args.suffix is not None else ".parquet",
            qualification=args.qualification,
            query_mode=args.query_mode,
            sql_directory=args.sql_directory,
            frontend=args.frontend,
            iterations=args.iterations,
            sleep_between_iterations=args.sleep_between_iterations,
            io_mode=args.io_mode,
            collect_traces=args.collect_traces,
            streaming_options=streaming_options,
            connect=args.connect,
            num_gpus=args.num_gpus,
            validation_method=validation_method,
            extra_info=args.extra_info,
            duckdb_threads=args.duckdb_threads,
            duckdb_memory_limit=args.duckdb_memory_limit,
            duckdb_temp_dir=args.duckdb_temp_dir,
            command_line=shlex.join(sys.argv),
            capture_env_vars=args.capture_env_vars,
            sku_name=args.sku_name,
            storage_configuration_name=args.storage_configuration_name,
            benchmark_definition_name=args.benchmark_definition_name,
            node_count=args.node_count,
            hardware=HardwareInfo.collect(
                collect_gpus=args.frontend not in _CPU_ENGINES
            ),
            roles=roles,
        )

    def serialize(
        self,
        engine: pl.GPUEngine | None,
        quent_archive: Path | None,
        *,
        output_path: Path | None = None,
    ) -> dict:
        """
        Serialize this run in the version-2 benchmark interchange format.

        Parameters
        ----------
        engine
            The engine that was used to run the benchmark.
        quent_archive
            The path to the Quent archive that was written during the benchmark, if any.
        output_path
            Results file receiving this record. Artifact paths are made relative to
            its directory when supplied.
        """
        opts = self.streaming_options
        user_extra_info = dict(self.extra_info)
        environment = user_extra_info.pop("environment", {})
        roles = list(self.roles)
        artifacts: list[dict[str, Any]] = []
        if quent_archive is not None:
            roles.append(QuentRole(filename=quent_archive.name))
            archive_path = quent_archive.resolve()
            if output_path is not None:
                artifact_path = os.path.relpath(
                    archive_path, start=output_path.resolve().parent
                )
            else:
                artifact_path = str(archive_path)
            artifacts.append(
                {
                    "path": artifact_path,
                    "filename": quent_archive.name,
                    "title": "Quent Archive",
                    "description": "ZIP archive containing Quent execution traces.",
                    "media_type": "application/zip",
                }
            )

        query_logs: list[dict[str, Any]] = []
        for execution_order, (query, record) in enumerate(
            (query, record)
            for query, records in self.records.items()
            for record in records
        ):
            record_extra_info: dict[str, Any] = {"iteration": record.iteration}
            query_log: dict[str, Any] = {
                "query_name": str(query),
                "execution_order": execution_order,
                "status": record.status,
                "extra_info": record_extra_info,
            }
            if isinstance(record, SuccessRecord):
                query_log["runtime_ms"] = record.duration * 1000
                if record.validation_result is not None:
                    validation_result = dataclasses.asdict(record.validation_result)
                    validation_result["status"] = validation_result["status"].lower()
                    query_log["validation_result"] = validation_result
                else:
                    query_log["validation_result"] = None
                if record.statistics is not None:
                    record_extra_info["statistics"] = record.statistics
                    query_log["engine_metrics"] = {
                        f"{statistic}.{field}": value
                        for statistic, values in record.statistics.items()
                        for field, value in values.items()
                        if isinstance(value, int | float)
                        and not isinstance(value, bool)
                    }
                if record.io_summaries is not None:
                    record_extra_info["io_summaries"] = record.io_summaries
            else:
                record_extra_info["traceback"] = record.traceback
                query_log["validation_result"] = None
            query_logs.append(query_log)

        validation_results = [
            record.validation_result
            for records in self.records.values()
            for record in records
            if isinstance(record, SuccessRecord)
        ]
        records = [record for records in self.records.values() for record in records]
        if any(
            result is not None and result.status == "Failed"
            for result in validation_results
        ):
            validation_status = "failed"
        elif (
            records
            and all(isinstance(record, SuccessRecord) for record in records)
            and all(result is not None for result in validation_results)
        ):
            validation_status = "passed"
        else:
            validation_status = "not-validated"

        if self.engine_name == "cudf-polars":
            version = self.versions.cudf_polars.version
            commit_hash = self.versions.cudf_polars.commit
        elif self.engine_name == "polars-cpu":
            version = self.versions.polars
            commit_hash = "N/A"
        else:
            version = self.versions.duckdb or "unknown"
            commit_hash = "N/A"

        engine_config: dict[str, Any] = {}
        if engine is not None:
            config_options = ConfigOptions.from_polars_engine(engine)
            config_options = config_options.drop_unserializable()
            engine_config["config_options"] = dataclasses.asdict(
                config_options, dict_factory=ConfigOptions.dict_factory
            )
            if isinstance(engine, StreamingEngine):
                engine_config["rapidsmpf_options"] = (
                    engine.rapidsmpf_options.get_strings()
                )
            engine_config["config_options"]["executor"].pop("quent_context", None)

        benchmark_info = {
            "queries": self.queries,
            "query_set": self.query_set,
            "dataset_path": str(self.dataset_path),
            "scale_factor": self.scale_factor,
            "suffix": self.suffix,
            "qualification": self.qualification,
            "query_mode": self.query_mode.value,
            "sql_directory": (
                str(self.sql_directory.resolve())
                if self.sql_directory is not None
                else None
            ),
            "frontend": self.frontend,
            "iterations": self.iterations,
            "collect_traces": self.collect_traces,
            "n_workers": self.n_workers,
            "streaming_options": {
                "rapidsmpf": opts.to_rapidsmpf_options().get_strings(),
                "executor": opts.to_executor_options(),
                "engine": {k: str(v) for k, v in opts.to_engine_options().items()},
            },
        }
        result: dict[str, Any] = {
            "schema_version": 2,
            "run_id": str(self.run_id),
            "run_at": self.timestamp,
            "cache_state": self.io_mode,
            "gpu_count": 0 if self.frontend in _CPU_ENGINES else self.n_workers,
            "query_engine": {
                "engine_name": self.engine_name,
                "version": version,
                "commit_hash": commit_hash,
            },
            "query_logs": query_logs,
            "concurrency_streams": 1,
            "engine_config": engine_config,
            "extra_info": {
                "benchmark": benchmark_info,
                "versions": dataclasses.asdict(self.versions),
                "hardware": dataclasses.asdict(self.hardware),
                "validation_method": (
                    dataclasses.asdict(self.validation_method)
                    if self.validation_method
                    else None
                ),
                "user": user_extra_info,
            },
            "validation_status": validation_status,
            "command_line": self.command_line,
            "environment": [
                {"key": key, "value": "" if value is None else str(value)}
                for key, value in environment.items()
            ],
            "roles": [dataclasses.asdict(role) for role in roles],
            "artifacts": artifacts,
        }
        optional_submission_fields = {
            "sku_name": self.sku_name,
            "storage_configuration_name": self.storage_configuration_name,
            "benchmark_definition_name": self.benchmark_definition_name,
            "node_count": self.node_count,
        }
        result.update(
            {
                key: value
                for key, value in optional_submission_fields.items()
                if value is not None
            }
        )
        return result

    def summarize(self) -> None:
        """Print a summary of the results."""
        print("Iteration Summary")
        print("=======================================")

        total_mean_time = 0.0
        for query, records in self.records.items():
            print(f"query: {query}")
            print(f"path: {self.dataset_path}")
            print(f"scale_factor: {self.scale_factor}")
            print(f"frontend: {self.frontend}")
            if self.frontend in _STREAMING_FRONTENDS:
                opts = self.streaming_options.to_executor_options()
                print(f"n_workers: {self.n_workers}")
                print(f"target_partition_size: {opts.get('target_partition_size')}")
                print(f"broadcast_limit: {opts.get('broadcast_limit')}")
                print(f"dynamic_planning: {opts.get('dynamic_planning', 'default')}")
            valid_durations = [
                record.duration for record in records if record.status == "success"
            ]
            if len(valid_durations) > 0:
                mean_time = mean(valid_durations)
                total_mean_time += mean_time
                print(f"iterations: {self.iterations}")
                print("---------------------------------------")
                print(f"min time : {min(valid_durations):0.4f}")
                print(f"max time : {max(valid_durations):0.4f}")
                print(f"mean time: {mean_time:0.4f}")
                print("=======================================")

        if total_mean_time > 0:
            print(f"Total mean time across all queries: {total_mean_time:.4f} seconds")
        else:
            print("No successful queries")


def get_executor_options(
    run_config: RunConfig, benchmark: Any = None
) -> dict[str, Any]:
    """Generate executor_options for GPUEngine."""
    executor_options: dict[str, Any] = (
        run_config.streaming_options.to_executor_options()
    )
    if run_config.collect_traces:
        executor_options["quent_context"] = cudf_polars.quent.QuentConfig(
            engine_id=run_config.run_id
        )

    return executor_options


def print_query_plan(
    q_id: int,
    q: pl.LazyFrame,
    run_options: RunOptions,
    run_config: RunConfig,
    engine: pl.GPUEngine | None = None,
    *,
    print_plans: bool = True,
) -> tuple[str | None, str | None]:
    """Print the query plan."""
    logical_plan = plan = None
    if run_config.frontend == "polars-cpu":
        if run_options.explain_logical:
            logical_plan = q.explain()
        if run_options.explain:
            plan = q.show_graph(engine="streaming", plan_stage="physical")
    elif CUDF_POLARS_AVAILABLE:
        assert isinstance(engine, pl.GPUEngine)
        if run_options.explain_logical:
            logical_plan = explain_query(
                q,
                engine,
                optimized=run_config.frontend in _STREAMING_FRONTENDS,
                physical=False,
            )
        if run_options.explain and run_config.frontend in _STREAMING_FRONTENDS:
            plan = explain_query(q, engine)
    else:
        raise RuntimeError(
            "Cannot provide the logical or physical plan because cudf_polars is not installed."
        )

    if print_plans:
        if logical_plan:
            print(f"\nQuery {q_id} - Logical plan\n")
            print(logical_plan)
        if plan:
            print(f"\nQuery {q_id} - Physical plan\n")
            print(plan)

    return logical_plan, plan


def is_remote_path(path: os.PathLike | str) -> bool:
    """Return True if `path` is an S3 URL rather than a local path."""
    return str(path).startswith("s3://")


def drop_file_page_cache_recursively(path: os.PathLike | str) -> None:
    """Drop the Linux page cache for all local files under `path`."""
    if is_remote_path(path):
        return
    try:
        import kvikio
    except ImportError as err:
        raise RuntimeError(
            "kvikio is required for cold-run page cache dropping. "
            "Install it or switch to --io-mode lukewarm."
        ) from err
    p = Path(path).expanduser()
    if p.is_file():
        kvikio.drop_file_page_cache(p)
        return
    for f in p.rglob("*"):
        if f.is_file():
            kvikio.drop_file_page_cache(f)


def execute_query(
    q_id: int,
    i: int,
    q: pl.LazyFrame,
    run_config: RunConfig,
    run_options: RunOptions,
    engine: pl.GPUEngine | None = None,
) -> tuple[pl.DataFrame, float]:
    """Execute a query with NVTX annotation."""
    if run_config.io_mode == "cold":
        drop_file_page_cache_recursively(run_config.dataset_path)

    with nvtx.annotate(
        message=f"Query {q_id} - Iteration {i}",
        domain="cudf_polars",
        color="green",
    ):
        if run_config.frontend == "polars-cpu":
            t0 = time.monotonic()
            result = q.collect(engine="streaming")
            t1 = time.monotonic()

        elif CUDF_POLARS_AVAILABLE:
            assert isinstance(engine, pl.GPUEngine)
            if run_options.debug:
                translator = Translator(q._ldf.visit(), engine)
                ir = translator.translate_ir()
                context = IRExecutionContext()
                if run_config.frontend == "in-memory":
                    t0 = time.monotonic()
                    result = ir.evaluate(cache={}, context=context).to_polars()
                    t1 = time.monotonic()
                elif run_config.frontend in _STREAMING_FRONTENDS:
                    t0 = time.monotonic()
                    result = evaluate_streaming(
                        ir,
                        translator.config_options,
                    )
                    t1 = time.monotonic()
                else:
                    raise ValueError(
                        f"--debug is not supported with --frontend {run_config.frontend}"
                    )
            else:
                t0 = time.monotonic()
                result = q.collect(engine=engine)
                t1 = time.monotonic()

        else:
            raise RuntimeError("The requested engine is not supported.")

        return result, t1 - t0


def validate_result(
    result: pl.DataFrame,
    expected: pl.DataFrame,
    sort_by: list[tuple[str, bool]] | None,
    limit: int | None = None,
    sort_keys: list[tuple[pl.Expr, bool]] | None = None,
    **kwargs: Any,
) -> ValidationResult:
    """
    Validate the computed result against the expected answer.

    This takes care of special handling for validating TPC-H queries,
    where multiple results might be considered correct.

    See Also
    --------
    cudf_polars.testing.asserts.assert_tpch_result_equal
    """
    try:
        assert_tpch_result_equal(
            result,
            expected,
            sort_by=sort_by,
            limit=limit,
            sort_keys=sort_keys,
            **kwargs,
        )
    except Exception as e:
        return ValidationResult.from_error(e)
    else:
        return ValidationResult(status="Passed", message=None)


@dataclasses.dataclass
class QueryResult:
    """
    Representation of a query's result.

    Parameters
    ----------
    frame: pl.LazyFrame
        The result of the query.
    sort_by: list[tuple[str, bool]] | None
        The columns that the query sorts by. Each tuple contains (column_name, descending_flag).
        Used for the ties/limit boundary logic in validation. ``None`` means the sort
        order is unknown, and validation compares rows in the order they were returned.
    nulls_last: bool | Sequence[bool]
        NULL placement for the sort keys, either a single bool or one per key.
    sort_keys: list[tuple[pl.Expr, bool]] | None
        Optional Polars expressions for the sortedness check. Use this when the query
        sorts by a conditional expression (e.g. ``CASE WHEN lochierarchy = 0 THEN i_category END``)
        that cannot be represented as a plain column name in ``sort_by``. When provided,
        these expressions are evaluated against the output and used only for the sortedness
        check; ``sort_by`` still drives the ties/limit boundary logic.
    limit: int | None
        The limit of the query, if any.

    """

    frame: pl.LazyFrame
    sort_by: list[tuple[str, bool]] | None
    limit: int | None = None
    nulls_last: bool | Sequence[bool] = True
    sort_keys: list[tuple[pl.Expr, bool]] | None = None


_QUERY_ATTRIBUTE = re.compile(r"q\d+")


def _sql_query_path(directory: Path, q_id: int) -> Path:
    """Return the SQL file path for a query, preferring the zero-padded name."""
    padded = directory / f"q{q_id:02d}.sql"
    if padded.exists():
        return padded
    return directory / f"q{q_id}.sql"


@dataclasses.dataclass(frozen=True)
class SQLQueryFiles:
    """
    SQL text for benchmark queries, read from one file per query.

    Parameters
    ----------
    name
        The query set name, ``"pdsh"`` or ``"pdsds"``.
    directory
        Directory containing ``qNN.sql`` (zero-padded) or ``qN.sql`` files.
    """

    name: str
    directory: Path

    def path(self, q_id: int) -> Path:
        """Return the SQL file path for a query, preferring the zero-padded name."""
        return _sql_query_path(self.directory, q_id)

    def __getattr__(self, attr: str) -> Callable[[RunConfig], str]:
        """Query lookup."""
        if _QUERY_ATTRIBUTE.fullmatch(attr) is None:
            raise AttributeError(attr)
        path = self.path(int(attr[1:]))

        def query(run_config: RunConfig) -> str:
            return path.read_text(encoding="utf-8")

        return query


class SQLQueries:
    """
    Benchmark queries read from SQL files and run with ``polars.SQLContext``.

    Parameters
    ----------
    name
        The query set name, ``"pdsh"`` or ``"pdsds"``. Selects the tables to register.
    sql_directory
        Directory containing one SQL file per query.
    """

    EXPECTED_CASTS: ClassVar[Mapping[int, list[pl.Expr]]] = MappingProxyType({})
    EXPECTED_CASTS_DECIMAL: ClassVar[Mapping[int, list[pl.Expr]]] = MappingProxyType({})
    EXPECTED_CASTS_TIMESTAMP: ClassVar[Mapping[int, list[pl.Expr]]] = MappingProxyType(
        {}
    )

    def __init__(self, name: str, sql_directory: Path) -> None:
        self.name = name
        self.duckdb_queries = SQLQueryFiles(name=name, directory=sql_directory)

    def __call__(self) -> SQLQueries:
        """Return this instance, matching the ``benchmark()`` calls made on query classes."""
        return self

    def __getattr__(self, attr: str) -> Callable[[RunConfig], QueryResult]:
        """Query lookup."""
        if _QUERY_ATTRIBUTE.fullmatch(attr) is None:
            raise AttributeError(attr)
        get_sql = getattr(self.duckdb_queries, attr)
        table_names = PDSDS_TABLE_NAMES if self.name == "pdsds" else PDSH_TABLE_NAMES

        def query(run_config: RunConfig) -> QueryResult:
            context = pl.SQLContext(
                {
                    table: get_data(run_config.dataset_path, table, run_config.suffix)
                    for table in table_names
                }
            )
            return QueryResult(frame=context.execute(get_sql(run_config)), sort_by=None)

        return query


def _collect_statistics(engine: pl.GPUEngine | None) -> dict[str, Any] | None:
    """Gather + clear per-rank rapidsmpf statistics into a merged dict."""
    if engine is None:
        return None
    if not isinstance(engine, StreamingEngine):
        return None
    return engine.global_statistics(clear=True).to_dict()


def _collect_io_summaries(
    engine: pl.GPUEngine | None,
) -> dict[str, dict[str, Any]] | None:
    """Gather + clear kvikio I/O statistics, keyed by rank."""
    if engine is None:
        return None
    if not isinstance(engine, StreamingEngine):
        return None
    # String keys, since the record is written as JSON. Empty when no rank is
    # counting, which the report reads as "not collected".
    summaries = {
        str(rank): dataclasses.asdict(summary)
        for rank, summary in engine.gather_io_summary(clear=True).items()
    }
    return summaries or None


def run_polars_query_iteration(
    q_id: int,
    iteration: int,
    q: pl.LazyFrame,
    run_config: RunConfig,
    run_options: RunOptions,
    engine: pl.GPUEngine | None,
    expected: pl.DataFrame | None,
    query_result: Any,
    prepare_validation_result: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
    result_casts: list[pl.Expr] | None = None,
) -> SuccessRecord:
    """Run a single query iteration. Caller must wrap in try/except."""
    result, duration = execute_query(
        q_id, iteration, q, run_config, run_options, engine
    )

    if expected is not None and prepare_validation_result is not None:
        result = prepare_validation_result(result)

    if expected is not None and result_casts:
        # Applying the casts to the polars result is
        # a workaround we need because of a polars bug
        # See https://github.com/pola-rs/polars/issues/27269
        # Once we support polars 1.40, we should remove this
        result = result.with_columns(*result_casts)

    # I/O first: gathering it is itself a RapidsMPF collective, so doing it after
    # `_collect_statistics` would leave those events in the freshly cleared
    # counters and report them against the next iteration.
    io_summaries = _collect_io_summaries(engine)
    statistics = _collect_statistics(engine)

    if expected is not None:
        validation_result = validate_result(
            result,
            expected,
            query_result.sort_by,
            limit=query_result.limit,
            nulls_last=query_result.nulls_last,
            sort_keys=query_result.sort_keys,
            **get_validation_options(run_options),
        )
    else:
        validation_result = None

    if run_options.print_results:
        print(result)

    if run_options.results_directory is not None and iteration == 0:
        results_dir = Path(run_options.results_directory)
        results_dir.mkdir(parents=True, exist_ok=True)
        output_path = results_dir / f"q_{q_id:02d}.parquet"
        result.write_parquet(output_path)

    return SuccessRecord(
        query=q_id,
        iteration=iteration,
        duration=duration,
        statistics=statistics,
        io_summaries=io_summaries,
        validation_result=validation_result,
    )


def run_polars_query(
    q_id: int,
    query_result: QueryResult,
    benchmark: Any,
    run_config: RunConfig,
    run_options: RunOptions,
    engine: pl.GPUEngine | None,
    numeric_type: str,
    date_type: str,
    prepare_validation_result: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
    *,
    duckdb_connection: duckdb.DuckDBPyConnection | None = None,
) -> QueryRunResult:
    """Run all iterations for a single query. Caller must wrap in try/except."""
    q = query_result.frame

    print_query_plan(
        q_id, q, run_options, run_config, engine, print_plans=run_options.print_plans
    )

    part_plan_rows = []
    if (
        run_options.explain_partition_plan
        and engine is not None
        and run_config.frontend in _STREAMING_FRONTENDS
    ):
        from cudf_polars.streaming.explain import collect_partition_plan

        part_plan_rows = collect_partition_plan(q, engine, q_id)

    casts = benchmark.EXPECTED_CASTS.get(q_id, [])
    if numeric_type == "decimal":
        casts.extend(benchmark.EXPECTED_CASTS_DECIMAL.get(q_id, []))
    if date_type == "timestamp":
        casts.extend(benchmark.EXPECTED_CASTS_TIMESTAMP.get(q_id, []))

    expected: pl.DataFrame | None = None
    validation_method = run_config.validation_method
    if validation_method is not None:
        match validation_method.expected_source:
            case "polars-cpu":
                expected = q.collect()
            case "duckdb":
                duckdb_queries_cls = benchmark().duckdb_queries
                get_ddb = getattr(duckdb_queries_cls, f"q{q_id}")
                base_sql = get_ddb(run_config)
                expected = execute_duckdb_query(
                    base_sql,
                    run_config.dataset_path,
                    query_set=duckdb_queries_cls.name,
                    suffix=run_config.suffix,
                    run_config=run_config,
                    connection=duckdb_connection,
                ).with_columns(*casts)
            case "duckdb-disk":
                expected = pl.read_parquet(
                    validation_method.expected_file(q_id)
                ).with_columns(*casts)
            case baseline:
                raise ValueError(f"Invalid baseline: {baseline}")

    if run_options.output_expected_directory is not None:
        assert expected is not None, (
            "Expected result must be computed before writing to disk."
        )
        expected_dir = Path(run_options.output_expected_directory)
        expected_dir.mkdir(parents=True, exist_ok=True)
        expected.write_parquet(expected_dir / f"q_{q_id:02d}.parquet")

    query_records: list[SuccessRecord | FailedRecord] = []
    iteration_failures: list[tuple[int, int]] = []
    validation_failed = False
    record: SuccessRecord | FailedRecord

    for i in range(run_config.iterations):
        if i > 0 and run_config.sleep_between_iterations > 0:
            print(
                f"==> Sleeping {run_config.sleep_between_iterations} seconds "
                "between iterations",
                flush=True,
            )
            time.sleep(run_config.sleep_between_iterations)

        if run_config.collect_traces and isinstance(engine, StreamingEngine):
            quent_context: QuentConfig | None = engine.config["executor_options"].get(
                "quent_context"
            )
            if quent_context is not None:
                engine.config["executor_options"]["quent_context"] = (
                    dataclasses.replace(
                        quent_context,
                        query=dataclasses.replace(
                            quent_context.query,
                            query_name=f"Q{q_id:02d} Iteration {i + 1}",
                        ),
                    )
                )
        try:
            record = run_polars_query_iteration(
                q_id=q_id,
                iteration=i,
                q=q,
                run_config=run_config,
                run_options=run_options,
                engine=engine,
                expected=expected,
                query_result=query_result,
                prepare_validation_result=prepare_validation_result,
                result_casts=casts if casts else None,
            )
        except Exception:
            print(f"❌ query={q_id} iteration={i} failed!")
            print(traceback.format_exc())
            iteration_failures.append((q_id, i))
            record = FailedRecord(
                query=q_id,
                iteration=i,
                status="error",
                traceback=traceback.format_exc(),
            )

        else:
            if record.validation_result and record.validation_result.status == "Failed":
                validation_failed = True
                print(
                    f"❌ Query {q_id} failed validation!\n{record.validation_result.message}"
                )
                if record.validation_result.details:
                    pprint.pprint(record.validation_result.details)
            else:
                prefix = "✅ " if record.validation_result else ""
                print(
                    f"{prefix}Query {q_id} - Iteration {i} finished in {record.duration:0.4f}s",
                    flush=True,
                )

        query_records.append(record)

    return QueryRunResult(
        query_records=query_records,
        iteration_failures=iteration_failures,
        validation_failed=validation_failed,
        partition_plan_rows=part_plan_rows,
    )


def _run_query_loop(
    benchmark: Any,
    run_options: RunOptions,
    run_config: RunConfig,
    engine: pl.GPUEngine | None,
    numeric_type: str,
    date_type: str,
    prepare_validation_result: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> tuple[
    defaultdict[int, list[SuccessRecord | FailedRecord]],
    list[int],
    list[tuple[int, int]],
]:
    """Execute all queries in ``run_config`` and return accumulated results."""
    records: defaultdict[int, list[SuccessRecord | FailedRecord]] = defaultdict(list)
    validation_failures: list[int] = []
    query_failures: list[tuple[int, int]] = []
    all_partition_plan_rows: list = []

    # lukewarm: drop once before query 1 so the run starts from a known cold
    # state, then let the cache warm naturally across queries and iterations.
    if run_config.io_mode == "lukewarm":
        drop_file_page_cache_recursively(run_config.dataset_path)

    for q_id in run_config.queries:
        if engine is not None:
            quent_context: QuentConfig | None = engine.config.get(
                "executor_options", {}
            ).get("quent_context")
            if quent_context is not None:
                engine.config["executor_options"]["quent_context"] = (
                    dataclasses.replace(
                        quent_context,
                        query=dataclasses.replace(
                            quent_context.query,
                            query_group_id=uuid.uuid4(),
                            query_group_name=f"Query {q_id}",
                        ),
                    )
                )

        known_failures: dict[int, str] = {
            **getattr(benchmark, "EXPECTED_FAILURES_TPCDS", {}),
            **getattr(benchmark, "EXPECTED_FAILURES_TPCH", {}),
        }

        try:
            query_result: QueryResult = getattr(benchmark, f"q{q_id}")(run_config)

            result = run_polars_query(
                q_id=q_id,
                query_result=query_result,
                benchmark=benchmark,
                run_config=run_config,
                run_options=run_options,
                engine=engine,
                numeric_type=numeric_type,
                date_type=date_type,
                prepare_validation_result=prepare_validation_result,
            )
        except Exception:
            if q_id in known_failures:
                print(f"⚠️  query={q_id} failed (known issue): {known_failures[q_id]}")
            else:
                print(f"❌ query={q_id} failed (setup or execution)!")
                query_failures.append((q_id, -1))
            print(traceback.format_exc())
            record = FailedRecord(
                query=q_id,
                iteration=-1,
                traceback=traceback.format_exc(),
            )
            result = QueryRunResult(
                query_records=[record],
                iteration_failures=[],
                validation_failed=False,
            )

        records[q_id] = result.query_records
        for iteration_failure in result.iteration_failures:
            if iteration_failure[0] in known_failures:
                print(
                    f"⚠️  query={iteration_failure[0]} iteration {iteration_failure[1]} failed "
                    f"(known issue): {known_failures[iteration_failure[0]]}"
                )
            else:
                query_failures.append(iteration_failure)
        if result.validation_failed:
            if q_id in known_failures:
                print(
                    f"⚠️  query={q_id} failed validation (known issue): {known_failures[q_id]}"
                )
            else:
                validation_failures.append(q_id)
        all_partition_plan_rows.extend(result.partition_plan_rows)

    if all_partition_plan_rows and run_options.explain_partition_plan:
        from cudf_polars.streaming.explain import format_partition_plan_table

        print(format_partition_plan_table(all_partition_plan_rows), flush=True)

    return records, validation_failures, query_failures


def _elapsed_ms(begin: float) -> float:
    """Return milliseconds elapsed since ``begin`` (a ``time.monotonic()`` timestamp)."""
    return (time.monotonic() - begin) * 1000


def _finalize_benchmark_run(
    run_options: RunOptions,
    run_config: RunConfig,
    validation_failures: list[int],
    query_failures: list[tuple[int, int]],
    serializable_engine_config: dict[str, Any],
    startup_duration_ms: float | None,
    shutdown_duration_ms: float | None,
    artifact_error: Exception | None = None,
) -> None:
    """
    Summarize, serialize, and exit after a benchmark run.

    ``artifact_error`` is a failure while writing Quent traces. The run summary
    is still written before that error is re-raised.
    """
    if run_options.summarize:
        run_config.summarize()
    if (
        run_config.validation_method is not None
        and run_config.frontend not in _CPU_ENGINES
    ):
        print("\nValidation Summary")
        print("==================")
        if validation_failures:
            print(
                f"{len(validation_failures)} queries failed validation: "
                f"{sorted(set(validation_failures))}"
            )
        if query_failures:
            print(
                "⚠️  Validation was skipped for queries that failed to run: "
                f"{sorted({q_id for q_id, _ in query_failures})}"
            )
        if not validation_failures and not query_failures:
            print("✅ All validated queries passed.")

    # We modify the serialized engine config here to record the engine's
    # start/end duration. We have to do it here, rather than in `RunConfig.serialize()`
    # since serialize() needs to run before the engine is shutdown.
    serializable_engine_config = dict(serializable_engine_config)
    serializable_engine_config["startup_duration_ms"] = startup_duration_ms
    serializable_engine_config["shutdown_duration_ms"] = shutdown_duration_ms

    output_errors = [artifact_error] if artifact_error is not None else []
    if run_options.output is not None:
        try:
            with run_options.output.open("a") as f:
                f.write(json.dumps(serializable_engine_config))
                f.write("\n")
        except Exception as error_:
            output_errors.append(error_)
    for error in output_errors:
        traceback.print_exception(error)
    sys.exit(
        benchmark_exit_code(
            query_failures,
            validation_failures,
            output_failed=bool(output_errors),
        )
    )


def run_polars_cpu(
    benchmark: Any,
    args: argparse.Namespace,
    run_config: RunConfig,
    numeric_type: str,
    date_type: str,
) -> None:
    """Run benchmark queries using the Polars CPU streaming engine."""
    run_options = RunOptions.from_args(args)
    records, validation_failures, query_failures = _run_query_loop(
        benchmark,
        run_options,
        run_config,
        engine=None,
        numeric_type=numeric_type,
        date_type=date_type,
    )
    run_config = dataclasses.replace(run_config, records=dict(records))
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures,
        query_failures,
        serializable_engine_config=run_config.serialize(
            engine=None, quent_archive=None, output_path=run_options.output
        ),
        startup_duration_ms=None,
        shutdown_duration_ms=None,
    )


def run_polars_in_memory(
    benchmark: Any,
    args: argparse.Namespace,
    run_config: RunConfig,
    parquet_options: dict[str, Any],
    numeric_type: str,
    date_type: str,
) -> None:
    """Run benchmark queries using a single-process GPU in-memory engine."""
    run_options = RunOptions.from_args(args)
    engine_options = {
        **run_config.streaming_options.to_engine_options(),
        "parquet_options": parquet_options,
    }
    engine_options.setdefault("raise_on_fail", True)
    start_time_begin = time.monotonic()
    engine = pl.GPUEngine(
        executor="in-memory",
        **engine_options,
    )
    startup_duration_ms = _elapsed_ms(start_time_begin)
    records, validation_failures, query_failures = _run_query_loop(
        benchmark,
        run_options,
        run_config,
        engine=engine,
        numeric_type=numeric_type,
        date_type=date_type,
    )
    run_config = dataclasses.replace(run_config, records=dict(records))
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures,
        query_failures,
        serializable_engine_config=run_config.serialize(
            engine=engine, quent_archive=None, output_path=run_options.output
        ),
        startup_duration_ms=startup_duration_ms,
        shutdown_duration_ms=None,
    )


def run_polars_spmd(
    benchmark: Any,
    args: argparse.Namespace,
    run_config: RunConfig,
    parquet_options: dict[str, Any],
    numeric_type: str,
    date_type: str,
) -> None:
    """Run benchmark queries using SPMD execution via the ``rrun`` launcher."""
    from cudf_polars.engine.spmd import SPMDEngine

    run_options = RunOptions.from_args(args)
    executor_options = get_executor_options(run_config, benchmark=benchmark)
    # "cluster" is reserved — SPMDEngine sets it
    executor_options.pop("cluster", None)
    engine_options = {
        **run_config.streaming_options.to_engine_options(),
        "parquet_options": parquet_options,
    }
    engine_options.setdefault("raise_on_fail", True)
    start_time_begin = time.monotonic()
    with SPMDEngine(
        rapidsmpf_options=run_config.streaming_options.to_rapidsmpf_options(),
        executor_options=executor_options,
        engine_options=engine_options,
    ) as engine:
        startup_duration_ms = _elapsed_ms(start_time_begin)
        from cudf_polars.engine.spmd import (
            allgather_polars_dataframe,
        )
        from cudf_polars.streaming.actor_graph.collectives.common import reserve_op_id

        is_rank_0 = engine.rank == 0

        def _allgather_result(df: pl.DataFrame) -> pl.DataFrame:
            with reserve_op_id() as op_id:
                return allgather_polars_dataframe(
                    engine=engine,
                    local_df=df,
                    op_id=op_id,
                )

        run_config = dataclasses.replace(run_config, n_workers=engine.nranks)
        records, validation_failures, query_failures = _run_query_loop(
            benchmark,
            run_options,
            run_config,
            engine,
            numeric_type,
            date_type,
            prepare_validation_result=_allgather_result,
        )
        if engine.rank > 0:
            sys.exit(benchmark_exit_code(query_failures, validation_failures))
        run_config = dataclasses.replace(run_config, records=dict(records))
        # We need to create this before StreamingEngine.shutdown(), which clears engine.config
        if run_config.collect_traces:
            quent_archive = Path("logs") / f"{run_config.run_id}.zip"
        else:
            quent_archive = None
        serializable_engine_config = run_config.serialize(
            engine=engine,
            quent_archive=quent_archive,
            output_path=run_options.output,
        )
        shutdown_time_begin = time.monotonic()

    artifact_error = None
    if is_rank_0 and quent_archive is not None:
        artifact_error = _write_quent_traces(
            engine=engine,
            run_id=run_config.run_id,
            quent_archive=quent_archive,
            serializable_engine_config=serializable_engine_config,
        )
    shutdown_duration_ms = _elapsed_ms(shutdown_time_begin)
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures,
        query_failures,
        serializable_engine_config=serializable_engine_config,
        startup_duration_ms=startup_duration_ms,
        shutdown_duration_ms=shutdown_duration_ms,
        artifact_error=artifact_error,
    )


def run_polars_ray(
    benchmark: Any,
    args: argparse.Namespace,
    run_config: RunConfig,
    parquet_options: dict[str, Any],
    numeric_type: str,
    date_type: str,
) -> None:
    """Run benchmark queries using Ray actor-based distributed execution."""
    from cudf_polars.engine.ray import RayEngine

    run_options = RunOptions.from_args(args)
    executor_options = get_executor_options(run_config, benchmark=benchmark)
    # "cluster" is reserved — RayEngine sets it
    executor_options.pop("cluster", None)
    engine_options: dict[str, Any] = {
        **run_config.streaming_options.to_engine_options(),
        "parquet_options": parquet_options,
    }
    engine_options.setdefault("raise_on_fail", True)
    ray_init_options: dict[str, Any] = {}
    if run_config.connect is not None:
        ray_init_options["address"] = run_config.connect
    if run_config.num_gpus is not None:
        ray_init_options["num_gpus"] = run_config.num_gpus

    start_time_begin = time.monotonic()
    with RayEngine(
        rapidsmpf_options=run_config.streaming_options.to_rapidsmpf_options(),
        executor_options=executor_options,
        engine_options=engine_options,
        ray_init_options=ray_init_options,
    ) as engine:
        startup_duration_ms = _elapsed_ms(start_time_begin)
        run_config = dataclasses.replace(run_config, n_workers=engine.nranks)
        records, validation_failures, query_failures = _run_query_loop(
            benchmark,
            run_options,
            run_config,
            engine,
            numeric_type,
            date_type,
        )
        run_config = dataclasses.replace(run_config, records=dict(records))
        # We need to create this before StreamingEngine.shutdown(), which clears engine.config
        if run_config.collect_traces:
            quent_archive = Path("logs") / f"{run_config.run_id}.zip"
        else:
            quent_archive = None

        serializable_engine_config = run_config.serialize(
            engine=engine,
            quent_archive=quent_archive,
            output_path=run_options.output,
        )
        shutdown_time_begin = time.monotonic()

    artifact_error = None
    if quent_archive is not None:
        artifact_error = _write_quent_traces(
            engine=engine,
            run_id=run_config.run_id,
            quent_archive=quent_archive,
            serializable_engine_config=serializable_engine_config,
        )
    shutdown_duration_ms = _elapsed_ms(shutdown_time_begin)
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures,
        query_failures,
        serializable_engine_config=serializable_engine_config,
        startup_duration_ms=startup_duration_ms,
        shutdown_duration_ms=shutdown_duration_ms,
        artifact_error=artifact_error,
    )


def run_polars_dask(
    benchmark: Any,
    args: argparse.Namespace,
    run_config: RunConfig,
    parquet_options: dict[str, Any],
    numeric_type: str,
    date_type: str,
) -> None:
    """Run benchmark queries using Dask distributed execution."""
    import distributed

    from cudf_polars.engine.dask import DaskEngine

    run_options = RunOptions.from_args(args)
    executor_options = get_executor_options(run_config, benchmark=benchmark)
    # "cluster" is reserved — DaskEngine sets it
    executor_options.pop("cluster", None)
    engine_options: dict[str, Any] = {
        **run_config.streaming_options.to_engine_options(),
        "parquet_options": parquet_options,
    }
    engine_options.setdefault("raise_on_fail", True)
    dask_client = None
    if run_config.connect is not None:
        if Path(run_config.connect).is_file():
            dask_client = distributed.Client(scheduler_file=run_config.connect)
        else:
            dask_client = distributed.Client(address=run_config.connect)

    if run_config.num_gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            str(i) for i in range(run_config.num_gpus)
        )

    start_time_begin = time.monotonic()
    artifact_error = None
    try:
        with DaskEngine(
            rapidsmpf_options=run_config.streaming_options.to_rapidsmpf_options(),
            executor_options=executor_options,
            engine_options=engine_options,
            dask_client=dask_client,
        ) as engine:
            startup_duration_ms = _elapsed_ms(start_time_begin)
            run_config = dataclasses.replace(run_config, n_workers=engine.nranks)
            records, validation_failures, query_failures = _run_query_loop(
                benchmark, run_options, run_config, engine, numeric_type, date_type
            )
            run_config = dataclasses.replace(run_config, records=dict(records))
            # We need to create this before StreamingEngine.shutdown(), which clears engine.config
            if run_config.collect_traces:
                quent_archive = Path("logs") / f"{run_config.run_id}.zip"
            else:
                quent_archive = None
            serializable_engine_config = run_config.serialize(
                engine=engine,
                quent_archive=quent_archive,
                output_path=run_options.output,
            )
            shutdown_time_begin = time.monotonic()

        if quent_archive is not None:
            artifact_error = _write_quent_traces(
                engine=engine,
                run_id=run_config.run_id,
                quent_archive=quent_archive,
                serializable_engine_config=serializable_engine_config,
            )
    finally:
        if dask_client is not None:
            dask_client.close()
    shutdown_duration_ms = _elapsed_ms(shutdown_time_begin)
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures,
        query_failures,
        serializable_engine_config=serializable_engine_config,
        startup_duration_ms=startup_duration_ms,
        shutdown_duration_ms=shutdown_duration_ms,
        artifact_error=artifact_error,
    )


def _write_quent_traces(
    engine: StreamingEngine,
    run_id: uuid.UUID,
    *,
    quent_archive: Path,
    serializable_engine_config: dict[str, Any],
) -> Exception | None:
    """
    Write the Quent ZIP, then the browser bundle derived from that ZIP.

    The ZIP writer removes the collector directory, so the bundle is generated
    from the archive. A bundle failure leaves the ZIP in place. The failure is
    returned so the caller can still record the run and exit non-zero.
    """
    export_root = engine._quent_output_root
    if export_root is None:
        return None
    try:
        _check_quent_output_root(export_root, run_id)
        output_path = write_quent_export(export_root, quent_archive)
        print(f"Wrote Quent trace archive to {output_path}")
        bundle_info = write_quent_browser_bundle(
            output_path, quent_archive.with_suffix(".quent-browser")
        )
        print(f"Wrote Quent browser bundle to {bundle_info.path}")
        _add_browser_bundle_metadata(serializable_engine_config, bundle_info)
    except Exception as exc:
        return exc
    return None


def _check_quent_output_root(export_root: Path, run_id: uuid.UUID) -> None:
    """Raise if the collector directory does not belong to ``run_id``."""
    if export_root.name != str(run_id):
        raise ValueError(f"Quent output {export_root} does not match run {run_id}")


def _add_browser_bundle_metadata(
    serializable_engine_config: dict[str, Any],
    bundle: BrowserBundleInfo,
) -> None:
    """Add a generated browser bundle to benchmark output metadata."""
    recorded = dataclasses.asdict(bundle)
    path = Path(recorded.pop("path"))
    role = QuentBrowserRole(filename=path.name, **recorded)
    serializable_engine_config["roles"].append(dataclasses.asdict(role))
    serializable_engine_config["extra_info"]["quent-browser-bundle"] = str(
        path.absolute()
    )


PDSDS_TABLE_NAMES: list[str] = [
    "call_center",
    "catalog_page",
    "catalog_returns",
    "catalog_sales",
    "customer",
    "customer_address",
    "customer_demographics",
    "date_dim",
    "household_demographics",
    "income_band",
    "inventory",
    "item",
    "promotion",
    "reason",
    "ship_mode",
    "store",
    "store_returns",
    "store_sales",
    "time_dim",
    "warehouse",
    "web_page",
    "web_returns",
    "web_sales",
    "web_site",
]

PDSH_TABLE_NAMES: list[str] = [
    "customer",
    "lineitem",
    "nation",
    "orders",
    "part",
    "partsupp",
    "region",
    "supplier",
]


def _make_duckdb_config(run_config: RunConfig | None) -> dict[str, Any]:
    """Build a DuckDB connection config dict from a RunConfig."""
    config: dict[str, Any] = {
        "threads": run_config.duckdb_threads
        if (run_config and run_config.duckdb_threads is not None)
        else os.cpu_count(),
    }
    if run_config and run_config.duckdb_memory_limit is not None:
        config["memory_limit"] = run_config.duckdb_memory_limit
    if run_config and run_config.duckdb_temp_dir is not None:
        config["temp_directory"] = run_config.duckdb_temp_dir
    return config


def _duckdb_register_views(
    conn: duckdb.DuckDBPyConnection,
    dataset_path: str | Path,
    suffix: str,
    query_set: str,
) -> None:
    """Register one view per table in the query set over `dataset_path`."""
    if is_remote_path(dataset_path):
        # Object-storage reads go through httpfs, and each caller opens its own
        # connection, so the extension and credentials are set up per connection.
        conn.execute("INSTALL httpfs")
        conn.execute("LOAD httpfs")
        conn.execute("CREATE OR REPLACE SECRET (TYPE s3, PROVIDER credential_chain)")

    tbl_names = PDSDS_TABLE_NAMES if query_set == "pdsds" else PDSH_TABLE_NAMES
    for name in tbl_names:
        pattern = str(dataset_path).removesuffix("/") + f"/{name}{suffix}"
        conn.execute(
            f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM parquet_scan('{pattern}');"
        )


def print_duckdb_plan(
    q_id: int,
    sql: str,
    dataset_path: str | Path,
    suffix: str,
    query_set: str,
    args: argparse.Namespace,
    run_config: RunConfig | None = None,
) -> None:
    """Print DuckDB query plan using EXPLAIN."""
    with duckdb_query_connection(
        dataset_path, suffix=suffix, query_set=query_set, run_config=run_config
    ) as conn:
        if args.explain_logical and args.explain:
            conn.execute("PRAGMA explain_output = 'all';")
        elif args.explain_logical:
            conn.execute("PRAGMA explain_output = 'optimized_only';")
        else:
            conn.execute("PRAGMA explain_output = 'physical_only';")

        print(f"\nDuckDB Query {q_id} - Plan\n")

        plan_rows = conn.execute(f"EXPLAIN {sql}").fetchall()
        for _, line in plan_rows:
            print(line)


@contextmanager
def duckdb_query_connection(
    dataset_path: str | Path,
    *,
    suffix: str = ".parquet",
    query_set: str = "pdsh",
    run_config: RunConfig | None = None,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a DuckDB connection with views over the dataset."""
    if duckdb is None:
        raise ImportError(duckdb_err)
    with duckdb.connect(config=_make_duckdb_config(run_config)) as conn:
        _duckdb_register_views(conn, dataset_path, suffix, query_set)
        yield conn


def execute_duckdb_query(
    query: str,
    dataset_path: str | Path,
    *,
    suffix: str = ".parquet",
    query_set: str = "pdsh",
    run_config: RunConfig | None = None,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pl.DataFrame:
    """Execute a query, optionally borrowing a connection with dataset views."""
    with (
        duckdb_query_connection(
            dataset_path, suffix=suffix, query_set=query_set, run_config=run_config
        )
        if connection is None
        else nullcontext(connection)
    ) as conn:
        result = conn.sql(query).pl()
        assert isinstance(result, pl.DataFrame)
        return result


def run_duckdb(duckdb_queries_cls: Any, args: argparse.Namespace) -> None:
    """Run the benchmark with DuckDB."""
    vars(args).update({"query_set": duckdb_queries_cls.name})
    run_options = RunOptions.from_args(args)
    run_config = RunConfig.from_args(args)
    records: defaultdict[int, list[SuccessRecord | FailedRecord]] = defaultdict(list)

    # lukewarm: drop once before query 1 so the run starts from a known cold
    # state, then let the cache warm naturally across queries and iterations.
    if run_config.io_mode == "lukewarm":
        drop_file_page_cache_recursively(run_config.dataset_path)

    for q_id in run_config.queries:
        try:
            get_q = getattr(duckdb_queries_cls, f"q{q_id}")
        except AttributeError as err:
            raise NotImplementedError(f"Query {q_id} not implemented.") from err

        sql = get_q(run_config)

        if args.explain or args.explain_logical:
            print_duckdb_plan(
                q_id=q_id,
                sql=sql,
                dataset_path=run_config.dataset_path,
                suffix=run_config.suffix,
                query_set=duckdb_queries_cls.name,
                args=args,
                run_config=run_config,
            )

        print(f"DuckDB Executing: {q_id}")
        records[q_id] = []

        for i in range(run_config.iterations):
            if run_config.io_mode == "cold":
                drop_file_page_cache_recursively(run_config.dataset_path)
            t0 = time.time()
            result = execute_duckdb_query(
                sql,
                run_config.dataset_path,
                suffix=run_config.suffix,
                query_set=duckdb_queries_cls.name,
                run_config=run_config,
            )
            t1 = time.time()
            record = SuccessRecord(query=q_id, iteration=i, duration=t1 - t0)
            if run_options.print_results:
                print(result)
            print(f"Query {q_id} - Iteration {i} finished in {record.duration:0.4f}s")
            records[q_id].append(record)
            if i == 0 and run_options.output_expected_directory is not None:
                expected_dir = Path(run_options.output_expected_directory)
                expected_dir.mkdir(parents=True, exist_ok=True)
                result.write_parquet(expected_dir / f"q_{q_id:02d}.parquet")

    run_config = dataclasses.replace(run_config, records=dict(records))
    _finalize_benchmark_run(
        run_options,
        run_config,
        validation_failures=[],
        query_failures=[],
        serializable_engine_config=run_config.serialize(
            engine=None, quent_archive=None, output_path=run_options.output
        ),
        startup_duration_ms=None,
        shutdown_duration_ms=None,
    )


def check_input_data_type(
    run_config: RunConfig,
) -> tuple[Literal["decimal", "float"], Literal["date", "timestamp"]]:
    """
    Check the input data types for columns with variable data types.

    Our queries might be run on datasets that use different data types for different
    types of columns. Our validation supports:

    1. 'decimal' or 'float' for non-integer numeric columns (e.g. 'c_acctbal')
    2. 'date' or 'timestamp' for date type columns (e.g. 'o_orderdate')

    For PDS-H, this is determined by the ``c_acctbal`` column in the customer table.
    For PDS-DS, we use ``i_current_price`` from the item table.
    """
    if run_config.query_set == "pdsds":
        table, col = "item", "i_current_price"
    else:
        table, col = "customer", "c_acctbal"
    t = (
        get_data(run_config.dataset_path, table, run_config.suffix)
        .select(pl.col(col))
        .collect_schema()[col]
    )

    num_type: Literal["decimal", "float"]
    date_type: Literal["date", "timestamp"]
    if t.is_decimal():
        num_type = "decimal"
    else:
        num_type = "float"

    if run_config.query_set == "pdsds":
        date_type = "date"
    else:
        t = (
            get_data(run_config.dataset_path, "orders", run_config.suffix)
            .select(pl.col("o_orderdate"))
            .collect_schema()["o_orderdate"]
        )
        if t.to_python().__name__ == "date":
            date_type = "date"
        else:
            date_type = "timestamp"

    return num_type, date_type


def _query_type(num_queries: int) -> Any:
    def parse(query: str | int) -> list[int]:
        if isinstance(query, int):
            return [query]
        if query == "all":
            return list(range(1, num_queries + 1))
        result: set[int] = set()
        for part in query.split(","):
            if "-" in part:
                start, end = part.split("-")
                result.update(range(int(start), int(end) + 1))
            else:
                result.add(int(part))
        return sorted(result)

    return parse


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    """Register dataset path and format arguments on *parser*."""
    parser.add_argument(
        "--path",
        type=str,
        default=os.environ.get("PDSH_DATASET_PATH"),
        help=textwrap.dedent("""\
            Path to the root directory of the PDS-H dataset.
            Defaults to the PDSH_DATASET_PATH environment variable."""),
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.environ.get("PDSH_DATASET_ROOT"),
        help="Root PDS-H dataset directory (ignored if --path is used).",
    )
    parser.add_argument(
        "--scale",
        type=str,
        default=None,
        help="Dataset scale factor.",
    )
    parser.add_argument(
        "--qualification",
        action="store_true",
        help="Use TPC-DS qualification parameters from specification Appendix B (PDS-DS only).",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
        help=textwrap.dedent("""\
            File suffix for input table files.
            Default: .parquet"""),
    )
    parser.add_argument(
        "--io-mode",
        dest="io_mode",
        default="lukewarm",
        choices=["cold", "lukewarm", "hot"],
        help=textwrap.dedent("""\
            Cache state control for each timed iteration:
                - cold     : Drop Linux page cache before each iteration (requires kvikio)
                - lukewarm : Drop once before the first query, then let cache warm naturally (default)
                - hot      : One untimed warmup iteration to populate cache before measured runs"""),
    )
    parser.add_argument(
        "--validation-abs-tol",
        dest="validation_abs_tol",
        type=float,
        default=POLARS_VALIDATION_OPTIONS["abs_tol"],
        help=f"Absolute tolerance for validation comparisons (default: {POLARS_VALIDATION_OPTIONS['abs_tol']}).",
    )


def build_parser(num_queries: int = 22) -> argparse.ArgumentParser:
    """Build the argument parser for PDS-H/PDS-DS benchmarks."""
    from cudf_polars.engine.options import StreamingOptions

    parser = argparse.ArgumentParser(
        prog="Cudf-Polars PDS-H/PDS-DS Benchmarks",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "query",
        type=_query_type(num_queries),
        help=textwrap.dedent(f"""\
            Query to run. One of the following:
            - A single number (e.g. 11)
            - A comma-separated list of query numbers (e.g. 1,3,7)
            - A range of query numbers (e.g. 1-11,23-34)
            - The string 'all' to run all queries (1 through {num_queries})"""),
    )
    _add_dataset_args(parser)
    parser.add_argument(
        "--query-mode",
        dest="query_mode",
        default=QueryMode.DATAFRAME,
        type=QueryMode,
        choices=tuple(QueryMode),
        metavar="{" + ",".join(mode.value for mode in QueryMode) + "}",
        help=textwrap.dedent("""\
            How queries are defined:
                - dataframe : Polars LazyFrame queries built into the benchmark (default)
                - sql       : SQL files from --sql-directory, run with polars.SQLContext
            In sql mode, --validate-against duckdb does not align result dtypes or
            column names, so validation may fail on schema differences alone."""),
    )
    parser.add_argument(
        "--sql-directory",
        dest="sql_directory",
        type=Path,
        default=None,
        help=textwrap.dedent("""\
            Local directory with one SQL file per query, named qNN.sql (e.g. q01.sql)
            or qN.sql (e.g. q1.sql). Required with --query-mode sql."""),
    )
    parser.add_argument(
        "--frontend",
        required=True,
        type=str,
        choices=["dask", "duckdb", "in-memory", "polars-cpu", "ray", "spmd"],
        help=textwrap.dedent("""\
            Execution frontend:
                - dask       : Dask distributed multi-GPU execution
                - duckdb     : DuckDB CPU execution
                - in-memory  : Single-process GPU, in-memory evaluation
                - polars-cpu : Polars CPU streaming engine (no GPU)
                - ray        : Ray actor-based multi-GPU execution
                - spmd       : SPMD execution via rrun launcher"""),
    )
    parser.add_argument(
        "--connect",
        dest="connect",
        default=None,
        type=str,
        help=textwrap.dedent("""\
            Connect to an existing cluster instead of creating a local one.
            Only supported with --frontend dask or ray:
                - dask : a TCP address (e.g. tcp://host:8786) or a scheduler file path
                - ray  : a Ray address (e.g. ray://host:10001 or "auto")"""),
    )
    parser.add_argument(
        "--num-gpus",
        dest="num_gpus",
        default=None,
        type=int,
        help="Number of GPUs for local cluster creation (--frontend ray/dask only). "
        "Cannot be used with --connect. Defaults to all visible GPUs.",
    )
    parser.add_argument(
        "--iterations",
        default=1,
        type=int,
        help="Number of times to run the same query.",
    )
    parser.add_argument(
        "--sleep-between-iterations",
        default=0,
        type=float,
        dest="sleep_between_iterations",
        metavar="SECONDS",
        help="Sleep this many seconds between iterations (default: 0).",
    )
    parser.add_argument(
        "--collect-traces",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect data tracing cudf-polars execution.",
    )
    parser.add_argument(
        "--debug",
        default=False,
        action="store_true",
        help="Debug run.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("pdsh_results.jsonl"),
        help="Output file path.",
    )
    parser.add_argument(
        "--summarize",
        action=argparse.BooleanOptionalAction,
        help="Summarize the results.",
        default=True,
    )
    parser.add_argument(
        "--print-results",
        action=argparse.BooleanOptionalAction,
        help="Print the query results.",
        default=True,
    )
    parser.add_argument(
        "--explain",
        action=argparse.BooleanOptionalAction,
        help="Print an outline of the physical plan.",
        default=False,
    )
    parser.add_argument(
        "--explain-logical",
        action=argparse.BooleanOptionalAction,
        help="Print an outline of the logical plan.",
        default=False,
    )
    parser.add_argument(
        "--explain-partition-plan",
        action=argparse.BooleanOptionalAction,
        help="Print a combined partition plan summary table across all queries.",
        default=False,
    )
    parser.add_argument(
        "--print-plans",
        action=argparse.BooleanOptionalAction,
        help="Print the query plans.",
        default=True,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--validate-against",
        choices=["duckdb", "polars-cpu"],
        default=None,
        help=(
            "Validate the result against CPU execution. This will "
            "run the query, collect the results in memory and validate against a result from the "
            "selected CPU engine (CPU polars or DuckDB), comparing them using polars'. "
            "At larger scale factors, computing the expected result can be slow so "
            "--validate-directory should be used instead."
        ),
    )
    group.add_argument(
        "--validate-directory",
        type=str,
        default=None,
        help=(
            "Validate the results against a directory or object-storage prefix with a pre-computed set "
            "of 'golden' results. The directory should contain one parquet file per query, "
            "named 'q_DD.parquet', or `qDD.parquet` where DD is the zero-padded query number."
        ),
    )
    parser.add_argument(
        "--results-directory",
        type=Path,
        default=None,
        help="Optional directory to write query results as parquet files.",
    )
    parser.add_argument(
        "--output-expected-directory",
        type=Path,
        default=None,
        help="Optional directory to write expected results as parquet files.",
    )
    parser.add_argument(
        "--extra-info",
        type=json.loads,
        default={},
        help="Extra information to add to the output file (must be JSON-serializable).",
    )
    parser.add_argument(
        "--sku-name",
        default=None,
        help="Optional hardware SKU name to include in the output.",
    )
    parser.add_argument(
        "--storage-configuration-name",
        default=None,
        help="Optional storage configuration name to include in the output.",
    )
    parser.add_argument(
        "--benchmark-definition-name",
        default=None,
        help="Optional benchmark definition name to include in the output.",
    )
    parser.add_argument(
        "--node-count",
        type=int,
        default=None,
        help="Optional number of participating nodes to include in the output.",
    )

    parser.add_argument(
        "--duckdb-threads",
        type=int,
        default=None,
        help="Number of threads for DuckDB to use. Defaults to os.cpu_count().",
    )
    parser.add_argument(
        "--duckdb-memory-limit",
        type=str,
        default=None,
        help="DuckDB memory limit (e.g. '500GB'). If unset, DuckDB uses its default.",
    )
    parser.add_argument(
        "--duckdb-temp-dir",
        type=str,
        default=None,
        help="Directory for DuckDB to spill temporary data to disk.",
    )
    parser.add_argument(
        "--capture-env-vars",
        type=str,
        default="DASK_DISTRIBUTED__COMM__TIMEOUTS__CONNECT,DASK_DISTRIBUTED__COMM__UCX__CONNECT_TIMEOUT,KVIKIO_NTHREADS,LIBCUDF_NUM_HOST_WORKERS,OMP_NUM_THREADS,POLARS_MAX_THREADS,RAPIDSMPF_NUM_STREAMING_THREADS,UCX_MAX_RNDV_RAILS,UCX_PROTO_ENABLE,UCX_RNDV_FRAG_MEM_TYPES,UCX_RNDV_MTYPE_WORKER_FC_ENABLE,UCX_RNDV_MTYPE_WORKER_MAX_MEM,UCX_RNDV_PIPELINE_ERROR_HANDLING",
        help="Comma-separated list of environment variables to capture. Written to ``extra_info.environment``.",
    )
    parser.add_argument(
        "--role-nightly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add the 'nightly' role to the benchmark run output.",
    )
    parser.add_argument(
        "--role-nsys",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add the 'nsys' role to the benchmark run output.",
    )

    StreamingOptions._add_cli_args(parser)

    # Trap legacy flags so we can emit clear errors.
    parser.add_argument(
        "--spill-device",
        dest="spill_device",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--blocksize",
        dest="blocksize",
        default=None,
        help=argparse.SUPPRESS,
    )

    return parser


def parse_args(
    args: Any = None,
    num_queries: int = 22,
    parser: argparse.ArgumentParser | None = None,
) -> argparse.Namespace:
    """Parse command line arguments."""
    if parser is None:
        parser = build_parser(num_queries)
    parsed_args = parser.parse_args(args)

    if parsed_args.spill_device is not None:
        parser.error(
            "--spill-device is not supported with --frontend; "
            "use --spill-device-limit instead, which takes a "
            'percentage, not a fraction (e.g. "80%").'
        )
    if parsed_args.blocksize is not None:
        parser.error(
            "--blocksize is not supported with --frontend; "
            "use --target-partition-size instead."
        )
    if parsed_args.query_mode is QueryMode.SQL and parsed_args.sql_directory is None:
        parser.error("--query-mode sql requires --sql-directory.")
    if (
        parsed_args.query_mode is QueryMode.DATAFRAME
        and parsed_args.sql_directory is not None
    ):
        parser.error("--sql-directory is only supported with --query-mode sql.")
    if parsed_args.query_mode is QueryMode.SQL and parsed_args.qualification:
        parser.error("--qualification is not supported with --query-mode sql.")
    if parsed_args.sql_directory is not None and not parsed_args.sql_directory.is_dir():
        parser.error(
            f"--sql-directory {parsed_args.sql_directory} is not a local directory."
        )
    if parsed_args.sql_directory is not None:
        missing = tuple(
            f"q{q_id:02d}.sql or q{q_id}.sql"
            for q_id in parsed_args.query
            if not _sql_query_path(parsed_args.sql_directory, q_id).exists()
        )
        if missing:
            parser.error(
                f"--sql-directory {parsed_args.sql_directory} has no SQL file for "
                f"the requested queries: {', '.join(missing)}."
            )

    if (
        parsed_args.suffix
        and not parsed_args.suffix.startswith(".")
        and not parsed_args.suffix.startswith("/")
    ):
        parsed_args.suffix = f".{parsed_args.suffix}"

    return parsed_args


def run_polars(benchmark: Any, args: argparse.Namespace) -> None:
    """Run the queries using the given benchmark and frontend."""
    if args.query_mode is QueryMode.SQL:
        benchmark = SQLQueries(benchmark.name, args.sql_directory)
    vars(args).update({"query_set": benchmark.name})
    run_config = RunConfig.from_args(args)

    if run_config.connect is not None and run_config.frontend not in ("dask", "ray"):
        raise ValueError("--connect is only supported with --frontend ray or dask.")

    if run_config.collect_traces and run_config.frontend in _CPU_ENGINES:
        raise ValueError(
            f"--collect-traces is not supported with --frontend {run_config.frontend}; "
            "cudf-polars tracing only applies to GPU frontends "
            "(dask, ray, spmd)."
        )
    elif run_config.collect_traces and run_config.frontend == "in-memory":
        raise ValueError(
            "--collect-traces is not yet supported with --frontend in-memory; "
            "use dask, ray, or spmd."
        )

    elif (
        run_config.collect_traces
        and importlib.util.find_spec("cudf_polars_quent") is None
    ):
        raise RuntimeError(
            "cudf_polars_quent is not installed. Please install it enable --collect-traces."
        )

    if run_config.validation_method is not None:
        validate_against = run_config.validation_method.expected_source
        if validate_against == run_config.frontend:
            raise ValueError(
                f"--validate-against {validate_against} is not supported with --frontend "
                f"{run_config.frontend}; validation compares a candidate engine against "
                "a baseline, so it only applies when the two are different."
            )
        if run_config.frontend == "duckdb":
            raise ValueError(
                "Validation is not currently supported with --frontend duckdb"
            )

    if args.debug and run_config.frontend in _CPU_ENGINES:
        raise ValueError(
            f"--debug is not supported with --frontend {run_config.frontend}; "
            "debug mode only applies to GPU frontends (in-memory, dask, ray, spmd)."
        )

    if run_config.num_gpus is not None:
        if run_config.connect is not None:
            raise ValueError("--num-gpus cannot be used with --connect.")
        if run_config.frontend not in ("dask", "ray"):
            raise ValueError(
                "--num-gpus is only supported with --frontend ray or dask."
            )
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            raise ValueError(
                "--num-gpus cannot be used when CUDA_VISIBLE_DEVICES is already set. "
                "Unset CUDA_VISIBLE_DEVICES or use it directly to control GPU visibility."
            )

    parquet_options: dict[str, Any] = {}
    numeric_type, date_type = check_input_data_type(run_config)
    match args.frontend:
        case "dask":
            run_polars_dask(
                benchmark, args, run_config, parquet_options, numeric_type, date_type
            )
        case "duckdb":
            run_duckdb(benchmark().duckdb_queries, args)
        case "in-memory":
            run_polars_in_memory(
                benchmark, args, run_config, parquet_options, numeric_type, date_type
            )
        case "polars-cpu":
            run_polars_cpu(benchmark, args, run_config, numeric_type, date_type)
        case "ray":
            run_polars_ray(
                benchmark, args, run_config, parquet_options, numeric_type, date_type
            )
        case "spmd":
            run_polars_spmd(
                benchmark, args, run_config, parquet_options, numeric_type, date_type
            )
        case _:
            raise ValueError(f"Unknown --frontend: {args.frontend!r}")
