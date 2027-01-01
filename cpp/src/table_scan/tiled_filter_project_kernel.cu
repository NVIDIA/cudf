/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "jit/kernel_reflection.hpp"
#include "tiled_filter_project_kernel.hpp"

#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <jit/helpers.hpp>
#include <jit/tile/functions/exclusive_scan.cuh>
#include <jit/tile/functions/scatter_bits.cuh>
#include <jit/tile/functions/selection_offsets.cuh>

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cudf::detail {
namespace {

CUDF_KERNEL void initialize_filter_prefix(tile::exclusive_scan<int64_t>::state_type prefix_state,
                                          int32_t tiles,
                                          int64_t* __restrict__ tile_counter)
{
  prefix_state.InitializeStatus(tiles);

  if (blockIdx.x == 0 && threadIdx.x == 0) { *tile_counter = 0; }
}

kernel compile_tiled_filter_project_kernel(transform_udf const& predicate,
                                           transform_udf const& project,
                                           std::span<encoded_column_view const> inputs,
                                           std::span<int32_t const> evaluation_columns,
                                           std::span<tiled_output_spec const> outputs,
                                           column_tiling_plan const& plan)
{
  bool const predicate_null_aware = predicate.is_null_aware == null_aware::YES;
  bool const project_null_aware   = project.is_null_aware == null_aware::YES;

  auto reflection =
    kernel_reflection::reflect(inputs, evaluation_columns, plan, predicate_null_aware);
  auto binder    = kernel_reflection::get_codec_binder_fragment(inputs, reflection.codec_bindings);
  auto fragments = kernel_reflection::collect_fragments(inputs);

  if (binder) { fragments.push_back({lto_binary_type::LTO_IR, (*binder)->view()}); }

  std::vector<std::string> indexed_outputs;
  std::vector<std::string> project_parameters;

  for (size_t i = 0; i < outputs.size(); ++i) {
    auto type = std::string{cxx_name_of(outputs[i].type.value_type())};
    indexed_outputs.push_back(
      rtcx::reflect_template("cudf::detail::indexed", std::to_string(i), type));
    project_parameters.push_back(project_null_aware ? std::format("cudf::optional<{}>*", type)
                                                    : type + "*");
  }

  for (size_t i = 0; i < inputs.size(); ++i) {
    auto& type = reflection.value_types[i];
    project_parameters.push_back(
      project_null_aware && inputs[i].accessor() != encoded_column_view::accessor_type::USER_DATA
        ? std::format("cudf::optional<{}>", type)
        : type);
  }

  auto instance =
    rtcx::reflect_template("cudf::detail::tiled_filter_project_kernel",
                           rtcx::reflect(predicate_null_aware),
                           rtcx::reflect(project_null_aware),
                           reflection.evaluation_accessors,
                           reflection.input_accessors,
                           rtcx::reflect_template("cudf::jit::type_list", indexed_outputs));

  auto config = std::format(R"CUDA(
#define CUDF_KERNEL_INSTANCE {}
#define CUDF_PREDICATE_UDF_TYPE cudf::errc({})
#define CUDF_PROJECT_UDF_TYPE cudf::errc({})
)CUDA",
                            instance,
                            string_join(reflection.predicate_parameters, {}, ", "),
                            string_join(project_parameters, {}, ", "));

  std::array const header_names{"cudf/detail/kernel_instance.cuh"};
  std::array const headers{config.c_str()};

  constexpr auto path = "cudf/cpp/src/table_scan/tiled_filter_project_kernel_instance.cu";
  auto fragment       = get_kernel_fragment(path, path, header_names, headers, instance, false);

  std::vector<rtcx::memory_fragment> link_inputs{
    jit::as_rtcx_fragment({lto_binary_type::LTO_IR, fragment->view()})};

  std::vector<udf_adapter> callbacks{
    {predicate.symbol, "__cudf_predicate", reflection.predicate_parameters},
    {project.symbol, "__cudf_project", project_parameters}};

  auto adapter = get_udf_adapter(callbacks);
  if (adapter) {
    link_inputs.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, adapter->view()}));
  }

  for (auto& module : predicate.fragments) {
    link_inputs.push_back(jit::as_rtcx_fragment(module));
  }
  for (auto& module : project.fragments) {
    link_inputs.push_back(jit::as_rtcx_fragment(module));
  }
  for (auto& module : fragments) {
    link_inputs.push_back(jit::as_rtcx_fragment(module));
  }

  return get_lto_linked_kernel(path, {}, link_inputs);
}

}  // namespace

std::tuple<kernel, column_tiling_plan> build_tiled_filter_project_kernel(
  transform_udf const& predicate,
  transform_udf const& project,
  std::span<encoded_column_view const> inputs,
  std::span<int32_t const> evaluation_columns,
  std::span<tiled_output_spec const> outputs)
{
  using prefix = tile::exclusive_scan<int64_t>;

  auto temporary = std::max(sizeof(prefix::shmem), sizeof(tile::selection_offsets::shmem));
  auto nullable  = std::ranges::any_of(outputs, [](auto const& output) { return output.nullable; });
  auto tilings   = table_scan_kernel_tilings(inputs, true);

  for (auto& cfg : tilings) {
    auto words = static_cast<size_t>(codec::detail::num_mask_words(cfg.rows_per_tile));
    cfg.shmem_scratch_bytes =
      round_up_safe(temporary + words * sizeof(bitmask_type), alignof(int64_t)) +
      words * sizeof(int64_t);
    if (nullable) {
      cfg.shmem_scratch_bytes +=
        outputs.size() * tile::scatter_bits::shared_memory_bytes(cfg.rows_per_tile);
    }
  }

  return build_tiled_kernel(
    tilings, inputs, std::nullopt, true, [&](column_tiling_plan const& plan) {
      return compile_tiled_filter_project_kernel(
        predicate, project, inputs, evaluation_columns, outputs, plan);
    });
}

tiled_filter_project_state tiled_filter_project_state::make(int64_t rows,
                                                            column_tiling_plan const& plan,
                                                            cuda::stream_ref stream,
                                                            memory_resources mr)
{
  CUDF_EXPECTS(rows >= 0 && plan.rows_per_tile > 0,
               "Invalid tiled filter row count or tile size",
               std::invalid_argument);

  // Bound the CUB state allocation while retaining 64-bit row positions across batches.
  constexpr int64_t max_batch_tiles = 1 << 20;
  auto tiles                        = div_rounding_up_safe(rows, plan.rows_per_tile);
  auto tiles_per_batch              = static_cast<int32_t>(std::min(tiles, max_batch_tiles));
  size_t prefix_bytes;
  CUDF_CUDA_TRY(
    tile::exclusive_scan<int64_t>::state_type::AllocationSize(tiles_per_batch, prefix_bytes));

  auto temporary = mr.get_temporary_mr();

  constexpr auto prefix_alignment =
    cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};

  tiled_filter_project_state state{
    tiles_per_batch,
    cuda::device_buffer<std::byte>{
      stream, temporary, prefix_bytes, cuda::no_init, prefix_alignment},
    cuda::device_buffer<int64_t>{stream, temporary, 1, cuda::no_init},
    cuda::device_buffer<int64_t>{stream, temporary, 1, cuda::no_init},
    cuda::host_buffer<packed_evaluation_status>{
      stream, get_pinned_memory_resource(), 1, cuda::no_init},
    cuda::device_buffer<packed_evaluation_status>{stream, temporary, 1, cuda::no_init}};

  sync_stream(stream);
  *state.host_status.data() = evaluation_status::success;
  cuda_memcpy_async<packed_evaluation_status>(
    state.status,
    host_span<packed_evaluation_status const>{state.host_status.data(), 1, true},
    stream);
  return state;
}

void launch_tiled_filter_project_kernel(kernel_ref const& kernel,
                                        column_tiling_plan const& plan,
                                        int64_t first_row,
                                        int64_t rows,
                                        int64_t output_offset,
                                        int64_t output_capacity,
                                        encoded_column_device_view const* inputs,
                                        uint32_t const* varying,
                                        column_tile const* column_tiles,
                                        column_output* outputs,
                                        device_span<std::byte> prefix_storage,
                                        int64_t* tile_counter,
                                        int64_t* num_selected,
                                        packed_evaluation_status* status,
                                        cuda::stream_ref stream)
{
  CUDF_EXPECTS(rows > 0 && plan.rows_per_tile > 0,
               "Invalid tiled filter row count or tile size",
               std::invalid_argument);

  auto tiles = div_rounding_up_safe(rows, plan.rows_per_tile);

  // CUB uses signed indices for both the tile states and the initialization threads.
  CUDF_EXPECTS(tiles <= std::numeric_limits<int32_t>::max() - plan.threads_per_block,
               "Tiled filter batch exceeds the CUB tile index range",
               std::overflow_error);

  auto batch_tiles = static_cast<int32_t>(tiles);
  size_t prefix_bytes;
  CUDF_CUDA_TRY(
    tile::exclusive_scan<int64_t>::state_type::AllocationSize(batch_tiles, prefix_bytes));

  CUDF_EXPECTS(prefix_storage.size_bytes() >= prefix_bytes,
               "Insufficient prefix storage for tiled filter batch",
               std::invalid_argument);

  tile::exclusive_scan<int64_t>::state_type prefix_state;
  CUDF_CUDA_TRY(prefix_state.Init(batch_tiles, prefix_storage.data(), prefix_storage.size_bytes()));
  auto initialization_blocks = div_rounding_up_safe<int64_t>(tiles, plan.threads_per_block);
  initialize_filter_prefix<<<initialization_blocks, plan.threads_per_block, 0, stream.get()>>>(
    prefix_state, batch_tiles, tile_counter);
  CUDF_CUDA_TRY(cudaGetLastError());

  kernel.launch_with({static_cast<uint32_t>(tiles)},
                     {static_cast<uint32_t>(plan.threads_per_block)},
                     plan.shared_memory_bytes,
                     stream,
                     rows,
                     plan.rows_per_tile,
                     first_row,
                     output_offset,
                     output_capacity,
                     inputs,
                     varying,
                     column_tiles,
                     outputs,
                     prefix_state,
                     tile_counter,
                     num_selected,
                     status,
                     plan.scratch_offset);
}

}  // namespace cudf::detail
