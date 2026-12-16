# Read and write Vortex files with libcudf

[Vortex](https://github.com/vortex-data/vortex) is a state-of-the-art columnar
file format and toolkit designed for high-performance data processing.

This example uses libcudf, cuDF's C++ library, to convert Parquet to Vortex,
write GPU-readable Vortex files and read selected columns on the GPU.

## Run the example

You need Linux and an NVIDIA GPU with a CUDA 13-compatible driver.
Run this from the cuDF root:

```bash
./cpp/examples/vortex/run.sh
```

If [Pixi](https://pixi.sh/latest/installation/) is missing, type `y` at the
prompt to install it with `curl` in `~/.pixi/bin`. The script leaves your
shell settings unchanged. To install Pixi yourself instead:

```bash
curl -fsSL https://pixi.sh/install.sh | sh
```

Pixi provides libcudf, the CUDA toolkit and Rust. The script builds the
example, converts the sample Parquet file to Vortex, verifies the result
on the GPU and times a scan.

The script uses the latest stable Vortex release. To use a branch, tag or
full commit SHA instead, pass `--ref` to either demo:

```bash
./cpp/examples/vortex/run.sh --ref develop
```

## Convert Parquet to Vortex and scan it on the GPU

The demo leaves `sample.parquet` next to the executable. From the cuDF root:

```bash
cd cpp/examples/vortex/build
./vortex --convert sample.parquet sample.vortex
./vortex --scan sample.vortex
./vortex --compare sample.parquet sample.vortex
```

To use your own Parquet file, replace `sample.parquet` with its path.
The table must be nonempty and have no list or struct columns. `--convert`
verifies the output and never overwrites an existing file.

## Compare Parquet and Vortex reads

Add `--compare` to either demo to check that both formats return the same
rows and columns before timing the reads. From the cuDF root:

```bash
./cpp/examples/vortex/run.sh --compare
./cpp/examples/vortex/run.sh --ndsh --compare
```

The output shows the mean of five warm reads. A ratio of `2x` means the
read took half as long as Parquet.

- **Parquet** reads the selected columns into one cuDF table.
- **Vortex scan** processes each GPU batch without keeping it.
- **Vortex table** includes copying and combining the batches into one cuDF
  table. Use this number if you need the whole result at once.

## Scan NDS-H data

From the cuDF root:

```bash
./cpp/examples/vortex/run.sh --ndsh
```

The demo generates `lineitem` at scale factor 10. **All columns** reads the
entire table as a baseline. The next five rows read only the columns used by
[Q1, Q5, Q6, Q9 and Q10](../../benchmarks/ndsh/README.md), without running
the queries.

The demo reuses the Vortex file even if you change `--ref`. With `--compare`,
it also keeps the Parquet file.

To read just the ship dates, pass the column name after the file paths.
The second command needs the Parquet file from `--ndsh --compare`.

```bash
cd cpp/examples/vortex/build
./vortex --scan lineitem-sf10.vortex l_shipdate
./vortex --compare lineitem-sf10.parquet lineitem-sf10.vortex l_shipdate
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

**The view is valid only while `count_dates` runs.** Use libcudf's default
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
the CPU. Unlike `--convert`, `write` **overwrites an existing file**.
