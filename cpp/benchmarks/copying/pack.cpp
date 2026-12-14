/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <benchmarks/common/generate_input.hpp>
#include <benchmarks/common/memory_stats.hpp>

#include <cudf/contiguous_split.hpp>
#include <cudf/fused_for.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <nvbench/nvbench.cuh>

#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

namespace {

/**
 * @brief Registers the default CUDA stream on `state` and builds the input table of `type` columns
 * from the axis parameters.
 */
std::unique_ptr<cudf::table> setup_bench(nvbench::state& state, cudf::type_id type)
{
  state.set_cuda_stream(nvbench::make_cuda_stream_view(cudf::get_default_stream().get()));

  auto const num_rows = static_cast<cudf::size_type>(state.get_int64("num_rows"));
  auto const num_cols = static_cast<cudf::size_type>(state.get_int64("num_cols"));
  auto const nulls    = state.get_float64("nulls");
  return create_sequence_table(cycle_dtypes({type}, num_cols), row_count{num_rows}, nulls);
}

/**
 * @brief Shared body for the pack benchmarks. `pack(table_view, stream, mr)` packs the table into a
 * buffer from `mr`, the pinned host resource if `host_output`, else the current device resource.
 *
 * A pack reads the table and writes the packed bytes. Unpack allocates no device memory, so
 * annotating it would misreport bandwidth.
 */
template <typename Pack>
void run_pack(nvbench::state& state, bool host_output, Pack pack)
{
  auto const table      = setup_bench(state, cudf::type_to_id<int64_t>());
  auto const table_view = table->view();
  auto stream           = cudf::get_default_stream();

  rmm::mr::pinned_host_memory_resource phmr;
  auto const mem_stats_logger = cudf::memory_stats_logger();
  auto const output_mr =
    host_output ? rmm::device_async_resource_ref{phmr} : cudf::get_current_device_resource_ref();
  state.add_global_memory_reads<nvbench::int8_t>(table->alloc_size());
  state.add_global_memory_writes<nvbench::int8_t>(
    pack(table_view, stream, output_mr).gpu_data->size());

  state.exec(nvbench::exec_tag::sync,
             [&](nvbench::launch&) { std::ignore = pack(table_view, stream, output_mr); });

  state.add_buffer_size(
    mem_stats_logger.peak_memory_usage(), "peak_memory_usage", "peak_memory_usage");
}

auto const plain_pack = [](auto const& table, auto stream, auto mr) {
  return cudf::pack(table, stream, mr);
};

auto const fused_for_pack = [](auto const& table, auto stream, auto mr) {
  return cudf::experimental::pack_fused_for(table, {}, stream, mr);
};

/**
 * @brief Packs a device table into a device-backed buffer.
 */
void bench_device_pack(nvbench::state& state) { run_pack(state, false, plain_pack); }

/**
 * @brief Packs a device table into a pinned-host-backed buffer.
 */
void bench_host_pack(nvbench::state& state) { run_pack(state, true, plain_pack); }

/**
 * @brief Packs a device table with the fused frame-of-reference transform. Small tables show the
 * fixed cost of a pack.
 */
void bench_fused_for_pack(nvbench::state& state) { run_pack(state, false, fused_for_pack); }

/**
 * @brief Decodes a fused frame-of-reference payload into ordinary packed columns.
 */
void bench_fused_for_decode(nvbench::state& state)
{
  // INT64 sequences narrow, while FLOAT64 values are stored and decoded raw.
  auto const table = setup_bench(
    state, state.get_string("dtype") == "float64" ? cudf::type_id::FLOAT64 : cudf::type_id::INT64);
  auto stream       = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto const packed = cudf::experimental::pack_fused_for(table->view(), {}, stream, mr);
  state.add_global_memory_reads<nvbench::int8_t>(packed.gpu_data->size());
  state.add_global_memory_writes<nvbench::int8_t>(
    cudf::experimental::get_fused_for_info(*packed.metadata).decoded_size);

  state.exec(nvbench::exec_tag::sync | nvbench::exec_tag::timer,
             [&](nvbench::launch&, auto& timer) {
               // The decode takes its payload, so each run decodes a copy made before the timer.
               cudf::packed_columns payload{
                 std::make_unique<std::vector<std::uint8_t>>(*packed.metadata),
                 std::make_unique<rmm::device_buffer>(*packed.gpu_data, stream, mr)};
               timer.start();
               std::ignore = cudf::experimental::decode_fused_for(std::move(payload), stream, mr);
               timer.stop();
             });
}

}  // namespace

auto const pack_num_rows_axis = std::vector<nvbench::int64_t>{4096, 32768, 262144};
auto const pack_num_cols_axis = std::vector<nvbench::int64_t>{64, 512, 1024};
auto const pack_nulls_axis    = std::vector<nvbench::float64_t>{0.0, 0.3};

NVBENCH_BENCH(bench_device_pack)
  .set_name("device_pack")
  .add_int64_axis("num_rows", pack_num_rows_axis)
  .add_int64_axis("num_cols", pack_num_cols_axis)
  .add_float64_axis("nulls", pack_nulls_axis);

NVBENCH_BENCH(bench_host_pack)
  .set_name("host_pack")
  .add_int64_axis("num_rows", pack_num_rows_axis)
  .add_int64_axis("num_cols", pack_num_cols_axis)
  .add_float64_axis("nulls", pack_nulls_axis);

NVBENCH_BENCH(bench_fused_for_pack)
  .set_name("fused_for_pack")
  .add_int64_axis("num_rows", {1024, 16384, 262144, 4194304})
  .add_int64_axis("num_cols", {1, 8})
  .add_float64_axis("nulls", {0.0, 0.3});

NVBENCH_BENCH(bench_fused_for_decode)
  .set_name("fused_for_decode")
  .add_int64_axis("num_rows", {1024, 16384, 262144, 4194304})
  .add_int64_axis("num_cols", {1, 8})
  .add_float64_axis("nulls", {0.0, 0.3})
  .add_string_axis("dtype", {"int64", "float64"});
