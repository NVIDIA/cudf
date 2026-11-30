<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cudf-benchmarks

End-to-end workload benchmarks (TPC-H / TPC-DS) for cudf-polars and cudf.pandas.

These are whole-engine benchmarks that run at scale and compare against CPU engines
(polars, DuckDB, pandas).

The benchmarks ship as two wheels so they work on both GPU and CPU-only machines:

- `cudf-benchmarks`: CUDA-suffixed (e.g. `cudf-benchmarks-cu12`). Its extras install the
  matching-nightly RAPIDS packages, so the benchmark version is tied to the engine it measures.
- `cudf-benchmarks-cpu`: a CUDA-free wheel (polars, DuckDB, pandas) for machines
  with no GPU.

The wheels are published nightly-only. The GPU extras on `cudf-benchmarks` are:

| Extra | Installs |
|-------|----------|
| `polars` | cudf-polars, rapidsmpf, kvikio, duckdb, tpchgen-cli |
| `pandas` | cudf, pandas, tpchgen-cli |
| `dask` | rapids-dask-dependency (multi-GPU / multi-node, with `polars`) |
| `ray` | ray (multi-GPU / multi-node, with `polars`) |

## Status

This package is a copy of the benchmarks in `cudf_polars.streaming.benchmarks` and
`cudf.pandas._benchmarks`, which are still in place. Install it from source
(`pip install -e python/cudf_benchmarks[polars]` or `[pandas]`) or from a nightly wheel, and run
the benchmarks as `python -m cudf_benchmarks.polars.pdsh` or
`python -m cudf_benchmarks.pandas.pdsh`. The copies in the library packages will be removed once
these wheels have been tested.
