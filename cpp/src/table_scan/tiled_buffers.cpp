/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tiled_buffers.hpp"

#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/cstddef>

#include <limits>
#include <stdexcept>
#include <utility>

namespace cudf::detail {

tiled_buffers tiled_buffers::make(encoded_table_view const& input,
                                  column_tiling_plan const& plan,
                                  std::span<tiled_output_spec const> specs,
                                  int64_t output_capacity,
                                  bool zero_validity,
                                  cuda::stream_ref stream,
                                  memory_resources mr)
{
  CUDF_EXPECTS(plan.columns.size() == static_cast<size_t>(input.num_columns()),
               "Tiled inputs require one layout per column",
               std::invalid_argument);
  CUDF_EXPECTS(
    output_capacity >= 0, "Tiled output capacity must be nonnegative", std::invalid_argument);

  auto temporary = mr.get_temporary_mr();
  auto alignment =
    cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};
  auto inputs = input.to_device(stream, mr.as_temporary());
  cuda::device_buffer<column_tile> column_tiles{
    stream, temporary, plan.columns.size(), cuda::no_init};
  cuda::device_buffer<column_output> outputs{stream, temporary, specs.size(), cuda::no_init};
  std::vector<tiled_output> output_columns;
  auto host_outputs = make_empty_pinned_vector<column_output>(specs.size(), stream);

  auto rows = static_cast<size_t>(output_capacity);

  for (auto const& spec : specs) {
    auto value_bytes = encoded_type_dispatcher(
      spec.type, []<typename T> { return sizeof(device_storage_type_t<T>); });
    CUDF_EXPECTS(rows <= std::numeric_limits<size_t>::max() / value_bytes,
                 "Tiled output allocation exceeds the address range",
                 std::overflow_error);

    cuda::device_buffer<std::byte> values{
      stream, temporary, rows * value_bytes, cuda::no_init, alignment};
    auto validity_words = spec.nullable ? codec::detail::num_mask_words(output_capacity) : 0;
    cuda::device_buffer<bitmask_type> validity{
      stream, mr.get_output_mr(), static_cast<size_t>(validity_words), cuda::no_init};
    if (zero_validity && !validity.empty()) {
      CUDF_CUDA_TRY(
        cudaMemsetAsync(validity.data(), 0, validity.size() * sizeof(bitmask_type), stream.get()));
    }

    auto& output =
      output_columns.emplace_back(tiled_output{std::move(values), std::move(validity)});
    host_outputs.push_back(column_output{
      output.values.data(), output.validity.empty() ? nullptr : output.validity.data(), 0, {}});
  }

  cuda_memcpy_async<column_tile>(column_tiles, plan.columns, stream);
  cuda_memcpy_async<column_output>(outputs, host_outputs, stream);
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  return tiled_buffers{
    std::move(inputs), std::move(column_tiles), std::move(outputs), std::move(output_columns)};
}

}  // namespace cudf::detail
