/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "jit/cache.hpp"
#include "jit/column_output.cuh"
#include "jit/column_tile.hpp"
#include "jit/error.hpp"
#include "materialize.hpp"
#include "tiled_decode_kernel.hpp"
#include "tiled_encode_kernel.hpp"
#include "tiled_filter_project_kernel.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/encoded_type.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table_scan.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/buffer>
#include <cuda/std/cstdint>

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf {

namespace {

filter_result run_filter(encoded_table_view const& input,
                         std::span<int32_t const> predicate_columns,
                         std::span<detail::tiled_output_spec const> outputs,
                         transform_udf const& predicate,
                         transform_udf const& project,
                         std::optional<int64_t> max_output,
                         cuda::stream_ref stream,
                         memory_resources mr)
{
  CUDF_EXPECTS(!input.is_empty(), "Filter inputs must not be empty", std::invalid_argument);
  CUDF_EXPECTS(
    !outputs.empty(), "Filter projection must produce at least one output", std::invalid_argument);
  CUDF_EXPECTS(
    !predicate.symbol.empty(), "Filter UDF symbol must not be empty", std::invalid_argument);
  CUDF_EXPECTS(
    !project.symbol.empty(), "Project UDF symbol must not be empty", std::invalid_argument);
  CUDF_EXPECTS(!max_output.has_value() || *max_output >= 0,
               "Filter output capacity must be nonnegative",
               std::invalid_argument);
  for (auto index : predicate_columns) {
    CUDF_EXPECTS(index >= 0 && index < input.num_columns(),
                 "Predicate column index is out of range",
                 std::invalid_argument);
  }
  for (auto& output : outputs) {
    output.type.validate();
    auto native = decoded_type_of(output.type);
    CUDF_EXPECTS(
      is_fixed_width(native) || native.id() == type_id::STRING || native.id() == type_id::LIST,
      "Filter outputs must be fixed-width, STRING, or LIST",
      std::invalid_argument);
  }

  auto rows             = input.num_rows();
  auto columns          = std::span<encoded_column_view const>{input.begin(), input.end()};
  auto [compiled, tile] = detail::build_tiled_filter_project_kernel(
    predicate, project, columns, predicate_columns, outputs);
  auto capacity =
    std::min({rows, max_output.value_or(rows), int64_t{std::numeric_limits<size_type>::max()}});
  auto buffers =
    detail::tiled_buffers::make(input, tile, outputs, capacity, /*zero_validity=*/true, stream, mr);
  auto state = detail::tiled_filter_project_state::make(rows, tile, stream, mr);

  int64_t selected  = 0;
  int64_t first_row = 0;

  // Process at most state.tiles_per_batch tiles per launch to bound CUB look-back storage.
  // Reuse that storage, advancing the input row and carrying the cumulative output offset.
  while (first_row < rows) {
    auto remaining   = rows - first_row;
    auto batch_tiles = std::min<int64_t>(
      detail::div_rounding_up_safe(remaining, tile.rows_per_tile), state.tiles_per_batch);
    auto batch_rows =
      batch_tiles > remaining / tile.rows_per_tile ? remaining : batch_tiles * tile.rows_per_tile;
    detail::launch_tiled_filter_project_kernel(compiled,
                                               tile,
                                               first_row,
                                               batch_rows,
                                               selected,
                                               capacity,
                                               buffers.inputs.columns().data(),
                                               buffers.inputs.varying().data(),
                                               buffers.column_tiles.data(),
                                               buffers.outputs.data(),
                                               state.prefix_storage,
                                               state.tile_counter.data(),
                                               state.num_selected.data(),
                                               state.status.data(),
                                               stream);
    detail::cuda_memcpy<int64_t>(host_span<int64_t>{&selected, 1}, state.num_selected, stream);
    first_row += batch_rows;
  }

  detail::cuda_memcpy_async<detail::packed_evaluation_status>(
    host_span<detail::packed_evaluation_status>{state.host_status.data(), 1, true},
    state.status,
    stream);
  auto host_outputs = detail::make_pinned_vector_async(buffers.outputs, stream);
  detail::sync_stream(stream);
  detail::handle_evaluation_status(*state.host_status.data(), {}, "Filter/project UDF evaluation");

  auto output_rows = std::min<int64_t>(selected, capacity);

  std::vector<std::unique_ptr<column>> result;

  for (size_t i = 0; i < buffers.output_columns.size(); ++i) {
    auto& output = buffers.output_columns[i];
    auto nulls   = output.validity.empty() ? int64_t{0} : host_outputs[i].null_count;

    result.push_back(detail::materialize(outputs[i].type,
                                         output_rows,
                                         nulls,
                                         host_outputs[i].sizes,
                                         std::move(output.values),
                                         std::move(output.validity),
                                         stream,
                                         mr));
  }

  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  return filter_result{std::make_unique<table>(std::move(result), output_rows), selected};
}

}  // namespace

std::unique_ptr<column> decode(encoded_column_view const& input,
                               cuda::stream_ref stream,
                               memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto rows = input.size();

  if (rows == 0) {
    auto type = input.decoded_type();

    if (input.type().is_list()) {
      auto child_type = encoded_type{input.type().element_type(), input.type().scale()};
      return make_empty_lists_column(decoded_type_of(child_type));
    }

    return make_empty_column(type);
  }

  auto [kernel, plan] = detail::build_tiled_decode_kernel(input);
  detail::tiled_output_spec const output_spec{input.type(), input.has_nulls()};
  auto buffers = detail::tiled_buffers::make(encoded_table_view{std::span{&input, 1}},
                                             plan,
                                             std::span{&output_spec, 1},
                                             rows,
                                             /*zero_validity=*/false,
                                             stream,
                                             mr);

  detail::launch_tiled_decode_kernel(kernel,
                                     plan,
                                     rows,
                                     buffers.inputs.columns().data(),
                                     buffers.inputs.varying().data(),
                                     buffers.column_tiles.data(),
                                     buffers.outputs.data(),
                                     stream);

  auto host_output = detail::make_pinned_vector(buffers.outputs, stream);
  auto& output     = buffers.output_columns.front();

  auto result = detail::materialize(input.type(),
                                    rows,
                                    host_output[0].null_count,
                                    host_output[0].sizes,
                                    std::move(output.values),
                                    std::move(output.validity),
                                    stream,
                                    mr);

  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  return result;
}

void encode(encoded_column_view const& input,
            encoder const& descriptor,
            void* output,
            cuda::stream_ref stream,
            memory_resources mr)
{
  CUDF_FUNC_RANGE();

  if (input.is_empty()) { return; }

  auto [kernel, plan] = detail::build_tiled_encode_kernel(input, descriptor);
  auto buffers        = detail::tiled_buffers::make(
    encoded_table_view{std::span{&input, 1}}, plan, {}, 0, /*zero_validity=*/false, stream, mr);

  detail::launch_tiled_encode_kernel(kernel,
                                     plan,
                                     input.size(),
                                     buffers.inputs.columns().data(),
                                     buffers.inputs.varying().data(),
                                     buffers.column_tiles.data(),
                                     output,
                                     stream);

  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
}

cuda::device_buffer<cuda::std::byte> encode(encoded_column_view const& input,
                                            encoder const& descriptor,
                                            size_t output_size_bytes,
                                            cuda::stream_ref stream,
                                            memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto alignment =
    cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};
  cuda::device_buffer<cuda::std::byte> output{
    stream, mr.get_output_mr(), output_size_bytes, cuda::no_init, alignment};

  encode(input, descriptor, output.data(), stream, mr.as_temporary());

  return output;
}

filter_result filter_project(encoded_table_view const& input,
                             transform_udf const& predicate,
                             transform_udf const& project,
                             std::span<encoded_type const> output_types,
                             std::span<int32_t const> predicate_columns,
                             std::optional<size_type> max_output,
                             cuda::stream_ref stream,
                             memory_resources mr)
{
  CUDF_FUNC_RANGE();
  bool const nullable = project.is_null_aware == null_aware::YES ||
                        std::ranges::any_of(input, [](auto& column) { return column.has_nulls(); });

  std::vector<detail::tiled_output_spec> outputs;

  for (auto& type : output_types) {
    outputs.push_back({type, nullable});
  }

  return run_filter(input, predicate_columns, outputs, predicate, project, max_output, stream, mr);
}

}  // namespace cudf
