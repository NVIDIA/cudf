# Read and write Vortex files with libcudf

[Vortex](https://github.com/vortex-data/vortex) is a state-of-the-art columnar
file format and toolkit designed for high-performance data processing.

This example uses libcudf to convert Parquet to Vortex, write GPU-readable
Vortex files and read selected columns on the GPU.

## Compare Parquet and Vortex reads on NDS-H data

You need Linux and an NVIDIA GPU with a CUDA 13-compatible driver.

To compare Parquet and Vortex read times for the NDS-H `lineitem` table,
run this command from the cuDF root:

```bash
./cpp/examples/vortex/run.sh --ndsh --compare
```

The script generates `lineitem` at scale factor 10 and caches both formats.
It checks that both formats return the same data and times GPU reads of the
full table, then each of the 16 columns separately. It does not run queries.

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

`--convert` writes a new GPU-readable Vortex file without reading it back.
It never overwrites an existing file. Use `--compare` to check that the two
files contain the same data and compare read times.

```bash
./cpp/examples/vortex/run.sh --convert orders.parquet orders.vortex
./cpp/examples/vortex/run.sh --compare orders.parquet orders.vortex
```

## Check a round trip

`--roundtrip` writes Parquet or GPU-readable Vortex data to a temporary
Vortex file. It reads the file back on the GPU, checks it against the input
and deletes the temporary file.

```bash
./cpp/examples/vortex/run.sh --roundtrip orders.parquet
./cpp/examples/vortex/run.sh --roundtrip orders.vortex
```

Both `--convert` and `--roundtrip` require a nonempty table without list or
struct columns.

## Run the executable directly

To read just the ship dates from the files saved by `--ndsh --compare`:

```bash
cd cpp/examples/vortex/build
./vortex --scan lineitem-sf10.vortex --columns l_shipdate
./vortex --compare lineitem-sf10.parquet lineitem-sf10.vortex --columns l_shipdate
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

The script uses the latest stable Vortex release. Pass `--ref` to try a
branch, tag or full commit SHA with the same saved data files.

```bash
./cpp/examples/vortex/run.sh --ndsh --ref develop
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

Vortex decodes `l_shipdate` on the GPU and shares the data with libcudf
through Apache Arrow. When the data layouts match, `cudf::from_arrow_device`
creates a table view without copying the data.

The view is valid only while `count_dates` runs. Use libcudf's default
CUDA stream. To keep a batch, copy it into a `cudf::table` before returning.

## Write a GPU-readable Vortex file in C++

Pass a `cudf::table_view` and a `std::vector<std::string>` of column names
in table order:

```cpp
auto session = vortex_example::make_session();
vortex_example::write(session.get(), "output.vortex", table, names);
```

[`vortex_example::write`](vortex.hpp) uses `vx_cuda_array_sink_open_file` to
limit compression to schemes the GPU can decode. Vortex encodes the data on
the CPU. Unlike `--convert`, `write` overwrites an existing file.
