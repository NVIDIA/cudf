# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker and runner tracing for the cuDF-Polars H100 experiment."""

import functools
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

import pytest
from cudf_polars_pcie import LINK_FIELDS, gpu_paths, read, snapshot
from xdist.scheduler import WorkStealingScheduling


def pytest_configure(config):
    config.pluginmanager.register(Trace(config))


def cgroup_directories():
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        mounts = (
            [root / name for name in controllers.split(",")]
            if controllers
            else [root]
        )
        for mount in mounts:
            leaf = mount / relative.lstrip("/")
            for directory in (leaf, *leaf.parents):
                if directory != mount and mount not in directory.parents:
                    break
                if directory.is_dir():
                    yield directory


class Trace:
    def __init__(self, config):
        self.worker = getattr(config, "workerinput", {}).get(
            "workerid", "controller"
        )
        self.output = (
            Path(os.environ["CUDF_POLARS_CI_TRACE"]) / f"{self.worker}.jsonl"
        ).open("w", buffering=131072)
        self.nodeid = None
        self.phases = []
        self.stop = threading.Event()
        self.pcie_paths = {}
        self.sampler = None

    def write(self, event, **fields):
        self.output.write(
            json.dumps({"event": event, **fields}, separators=(",", ":"))
            + "\n"
        )

    def pytest_sessionstart(self, session):
        self.write("session_start", time=time.time(), pid=os.getpid())
        if self.worker != "controller":
            return

        self.pcie_paths = gpu_paths(
            os.environ.get("CUDF_POLARS_PCI_BUS_IDS", "")
        )
        if self.pcie_paths:
            self.write_pcie_snapshot("before")

        directories = tuple(dict.fromkeys(cgroup_directories()))
        config_files = (
            "cpu.max",
            "cpuset.cpus.effective",
            "cpu.cfs_quota_us",
            "cpu.cfs_period_us",
            "cpuset.cpus",
        )
        self.write(
            "runner",
            affinity=sorted(os.sched_getaffinity(0)),
            cgroup=read("/proc/self/cgroup"),
            limits={
                str(directory / name): value
                for directory in directories
                for name in config_files
                if (value := read(directory / name)) is not None
            },
        )

        freq_files = sorted(
            Path("/sys/devices/system/cpu/cpufreq").glob(
                "policy*/scaling_cur_freq"
            )
        )

        link_files = tuple(
            dict.fromkeys(
                device / field
                for path in self.pcie_paths.values()
                for device in path
                for field in LINK_FIELDS
            )
        )

        def sample():
            cgroup_files = (
                "cpu.stat",
                "cpu.pressure",
                "cpuacct.usage",
                "io.stat",
                "io.pressure",
                "memory.current",
                "memory.pressure",
            )
            host_files = (
                "/proc/stat",
                "/proc/pressure/cpu",
                "/proc/pressure/io",
                "/proc/pressure/memory",
                "/proc/self/net/dev",
                "/proc/diskstats",
            )
            # Collection can take several seconds. Delay the middle snapshot so
            # it reflects the workload rather than GPU idle power management.
            snapshot_at = (
                time.monotonic() + 60 if self.pcie_paths else float("inf")
            )
            with (
                Path(os.environ["CUDF_POLARS_CI_TRACE"]) / "load.jsonl"
            ).open("w") as output:
                while not self.stop.is_set():
                    if time.monotonic() >= snapshot_at:
                        self.write_pcie_snapshot("running")
                        snapshot_at = float("inf")
                    values = {name: read(name) for name in host_files}
                    if values["/proc/stat"]:
                        values["/proc/stat"] = values[
                            "/proc/stat"
                        ].splitlines()[0]
                    values.update(
                        (str(path), read(path))
                        for path in (*freq_files, *link_files)
                    )
                    values.update(
                        (str(directory / name), value)
                        for directory in directories
                        for name in cgroup_files
                        if (value := read(directory / name)) is not None
                    )
                    output.write(
                        json.dumps({"time": time.time(), "values": values})
                        + "\n"
                    )
                    self.stop.wait(2)

        self.sampler = threading.Thread(target=sample, daemon=True)
        self.sampler.start()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        if self.worker == "controller" or not session.items:
            return
        # These modules are already loaded by collection in the full suite.
        # Wrapping them here preserves their import order and times only runtime work.
        self.wrap("ray", "init", "ray.init")
        self.wrap("cudf_polars.engine.ray", "RayEngine.__init__", "ray.engine")
        self.wrap(
            "cudf_polars.engine.dask", "DaskEngine.__init__", "dask.engine"
        )
        self.wrap("distributed", "SpecCluster.__init__", "dask.cluster")
        self.write(
            "collection_end", time=time.time(), count=len(session.items)
        )

    def wrap(self, module_name, attribute, label):
        owner = sys.modules.get(module_name)
        if owner is None:
            self.write("backend_hook_missing", target=label)
            return
        parts = attribute.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        name = parts[-1]
        original = getattr(owner, name)

        @functools.wraps(original)
        def record(*args, **kwargs):
            start = time.time()
            ok = False
            try:
                result = original(*args, **kwargs)
                ok = True
                return result
            finally:
                end = time.time()
                self.write(
                    "backend",
                    target=label,
                    nodeid=self.nodeid,
                    start=start,
                    end=end,
                    ok=ok,
                )

        setattr(owner, name, record)

    @pytest.hookimpl(optionalhook=True, tryfirst=True)
    def pytest_xdist_make_scheduler(self, config, log):
        if config.getoption("dist") != "worksteal":
            return None

        trace = self

        class TracedWorkStealing(WorkStealingScheduling):
            def remove_pending_tests_from_node(self, node, indices):
                trace.write(
                    "steal",
                    time=time.time(),
                    donor=node.gateway.id,
                    count=len(indices),
                )
                return super().remove_pending_tests_from_node(node, indices)

        return TracedWorkStealing(config, log)

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item, nextitem):
        self.nodeid = item.nodeid
        self.phases = []
        start = time.time()
        yield
        end = time.time()
        callspec = getattr(item, "callspec", None)
        engine = callspec.params.get("_engine_param") if callspec else None
        self.write(
            "test",
            nodeid=self.nodeid,
            engine=engine,
            start=start,
            end=end,
            phases=self.phases,
        )
        self.nodeid = None

    def pytest_runtest_logreport(self, report):
        if self.worker != "controller":
            self.phases.append(
                [report.when, report.start, report.stop, report.outcome]
            )

    def write_pcie_snapshot(self, phase):
        output = (
            Path(os.environ["CUDF_POLARS_CI_TRACE"]) / f"pcie-{phase}.json"
        )
        output.write_text(
            json.dumps(
                {"time": time.time(), **snapshot(self.pcie_paths)}, indent=2
            )
            + "\n"
        )

    def pytest_sessionfinish(self, session, exitstatus):
        self.stop.set()
        if self.sampler is not None:
            self.sampler.join()
        if self.pcie_paths:
            self.write_pcie_snapshot("after")
        if self.worker != "controller":
            # Query after tests to avoid initializing the Polars pool earlier than usual.
            polars = sys.modules.get("polars")
            if polars is not None:
                self.write(
                    "polars",
                    threads=polars.thread_pool_size(),
                    override=os.environ.get("POLARS_MAX_THREADS"),
                )
        usage = resource.getrusage(resource.RUSAGE_SELF)
        self.write(
            "session_end",
            time=time.time(),
            exitstatus=int(exitstatus),
            user_cpu_s=usage.ru_utime,
            system_cpu_s=usage.ru_stime,
            voluntary_context_switches=usage.ru_nvcsw,
            involuntary_context_switches=usage.ru_nivcsw,
        )
        self.output.flush()
