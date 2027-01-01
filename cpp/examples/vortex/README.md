# Read and write Vortex files with libcudf

[Vortex](https://github.com/vortex-data/vortex) is a state-of-the-art columnar
file format and toolkit designed for high-performance data processing.
This example reads selected columns on the GPU and converts Parquet to
GPU-readable Vortex files.

## Compare GPU reads on NDS-H data

You need Linux and an NVIDIA GPU with a CUDA 13-compatible driver. The script
uses [Pixi](#setup) and asks before installing it. No cuDF build is needed.

To compare Parquet and Vortex reads on the NDS-H `lineitem` table, run this
from the cuDF root:

```bash
./cpp/examples/vortex/run.sh --ndsh --compare
```

The script generates and caches `lineitem` at scale factor 10. It checks the
results against Parquet and times the full table, then each of its 16 columns
separately. These are read times, not query runtimes.

- `Vortex scan` processes GPU batches as they arrive.
- `Vortex table` combines the batches with one `cudf::concatenate` call.
  Compare this time with `Parquet` if you need a single cuDF table.

Times average five warm reads. Omit `--compare` to time only Vortex.

## Read your own Vortex files

Use files written with GPU-compatible encodings. Each file is timed separately.
Put `--columns` last to select the same columns from every file.

```bash
./cpp/examples/vortex/run.sh --scan orders.vortex
./cpp/examples/vortex/run.sh --scan jan.vortex feb.vortex
./cpp/examples/vortex/run.sh --scan data/*.vortex --columns price quantity
```

## Convert Parquet to Vortex

`--convert` writes a new file without reading it back. It never overwrites an
existing file. Use `--compare` to check the data and time both reads.

```bash
./cpp/examples/vortex/run.sh --convert orders.parquet orders.vortex
./cpp/examples/vortex/run.sh --compare orders.parquet orders.vortex
```

To check a round trip without keeping the output, use `--roundtrip`. It writes
a temporary Vortex file, reads it back on the GPU and compares it with the
input. Both write commands require a nonempty table without lists or structs.

```bash
./cpp/examples/vortex/run.sh --roundtrip orders.parquet
./cpp/examples/vortex/run.sh --roundtrip orders.vortex
```

## Scan and write options

```bash
./cpp/examples/vortex/run.sh --ndsh --compare --cold
./cpp/examples/vortex/run.sh --ndsh --compare --preview
```

- `--cold` evicts the input from the Linux page cache before each timed read.
  It fails if pages remain cached and leaves storage device caches alone.
- `--preview` lets the writer use experimental encodings. The script caches
  preview files separately for each Vortex revision.
- `--workers N` sets the number of Vortex background workers. Use `auto` for
  all but one hardware thread. Writes default to `auto`, reads to `0`.

For your own files, use `--cold` with `--scan` or `--compare` and `--preview`
with `--convert` or `--roundtrip`.

## Setup

[Pixi](https://pixi.sh/latest/installation/) provides libcudf, the CUDA toolkit
and Rust. If Pixi is missing, type `y` at the prompt to install it in
`~/.pixi/bin` without changing your shell settings. To install it yourself:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

The script checks for the latest stable Vortex release on each run and reuses
the build for the same commit. Pass `--ref` to try a branch, tag or full SHA.

```bash
./cpp/examples/vortex/run.sh --ndsh --ref develop
```

After `--ndsh --compare`, you can run the binary directly:

```bash
cd cpp/examples/vortex/build
./vortex --scan lineitem-sf10.vortex --columns l_shipdate
./vortex --compare lineitem-sf10.parquet lineitem-sf10.vortex --columns l_shipdate
```

## Read Vortex on the GPU in C++

Use [`vortex_example::scan`](vortex.hpp) to count distinct ship dates in each
batch of rows from the NDS-H example:

```cpp
#include "vortex.hpp"
#include <cudf/reduction/distinct_count.hpp>
#include <iostream>

int main()
{
  auto session = vortex_example::make_session();
  vx_view const columns[] = {vx_view_from_cstr("l_shipdate")};
  auto count_dates = [](cudf::table_view batch) {
    std::cout << cudf::distinct_count(batch) << " distinct ship dates in this batch\n";
  };
  auto const* path = "cpp/examples/vortex/build/lineitem-sf10.vortex";
  vortex_example::scan(session.get(), path, count_dates, columns);
}
```

Vortex decodes `l_shipdate` on the GPU and shares it with libcudf through the
Arrow C Device Interface. When the layouts match, `cudf::from_arrow_device`
creates a table view without copying the data.

The view is valid only while `count_dates` runs. Use libcudf's default CUDA
stream for GPU work in the callback. To keep a batch, copy it into a
`cudf::table` before returning. Reuse the session across scans to keep
Vortex's GPU allocation pool.

### Batch size and performance

For small inputs, data transfers and kernel launches can cost more than
decoding on the CPU. Large batches spread that cost over more rows.

The GPU-compatible writer uses large row blocks (8,388,608 rows by default
in Vortex 0.97.0). Each block shares one set of column statistics. The
example reads along block boundaries (`batch_rows = 0`). Changing the read
batch size doesn't change the statistics stored in the file.

## Write a GPU-readable Vortex file in C++

Pass a `cudf::table_view` and a `std::vector<std::string>` of column names
in table order:

```cpp
auto session = vortex_example::make_session();
vortex_example::write(session.get(), "output.vortex", table, names);
```

[`vortex_example::write`](vortex.hpp) copies the table to host memory and
encodes it on the CPU. `vx_cuda_array_sink_open_file` limits compression to
schemes the GPU can decode. Unlike `--convert`, `write` overwrites an existing
file.
