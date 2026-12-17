# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-work controls for interpreting H100 runner traces."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor


def hash_probe(iterations):
    start = time.perf_counter()
    cpu_start = time.process_time()
    hashlib.pbkdf2_hmac("sha256", b"cudf-polars", b"runner-probe", iterations)
    return {
        "wall_s": time.perf_counter() - start,
        "cpu_s": time.process_time() - cpu_start,
    }


def cpu_probes():
    iterations = 1_000_000
    with ProcessPoolExecutor(max_workers=4) as workers:
        start = time.perf_counter()
        concurrent = list(workers.map(hash_probe, [iterations] * 4))
        wall = time.perf_counter() - start
    return {
        "affinity": sorted(os.sched_getaffinity(0)),
        "iterations": iterations,
        "serial": [hash_probe(iterations) for _ in range(3)],
        "four_process": concurrent,
        "four_process_wall_s": wall,
    }


def gpu_probes():
    import cupy as cp

    nbytes = 32 * 1024**2
    size = nbytes // 4
    host = cp.cuda.alloc_pinned_memory(nbytes)
    source = cp.ones(size, dtype=cp.float32)
    target = cp.empty_like(source)
    stream = cp.cuda.get_current_stream()

    def time_on_gpu(action, repeats):
        # Warm up kernel compilation and CUDA context creation before timing.
        action()
        stream.synchronize()
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        begin.record()
        for _ in range(repeats):
            action()
        end.record()
        end.synchronize()
        return cp.cuda.get_elapsed_time(begin, end) / repeats

    def multiply():
        cp.multiply(source, source, out=target)

    def copy_host_to_device():
        cp.cuda.runtime.memcpyAsync(
            target.data.ptr,
            host.ptr,
            nbytes,
            cp.cuda.runtime.memcpyHostToDevice,
            stream.ptr,
        )

    return {
        "bytes": nbytes,
        "multiply_ms_per_call": time_on_gpu(multiply, 100),
        "pinned_h2d_ms_per_copy": time_on_gpu(copy_host_to_device, 48),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    results = {"cpu": cpu_probes()}
    if not args.cpu_only:
        results["gpu"] = gpu_probes()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
