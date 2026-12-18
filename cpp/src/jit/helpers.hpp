/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/udf.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <jit/cache.hpp>

#include <algorithm>
#include <functional>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace jit {

inline column_view as_column_view(scalar_column_view const& scalar)
{
  return scalar.as_column_view();
}

inline column_view as_column_view(column_view const& column) { return column; }

/// @brief Returns the column view of a column or scalar-column input.
inline column_view as_column_view(transform_input const& input)
{
  if (auto const* column = std::get_if<column_view>(&input)) { return *column; }
  return std::get<scalar_column_view>(input).as_column_view();
}

/// @brief The UDF symbol the transform and join kernels call.
inline constexpr std::string_view udf_entry_point = "__cudf_transform";

/// @brief The symbol of AST-generated UDFs, which an adapter forwards `udf_entry_point` to.
inline constexpr std::string_view ast_function_name = "__cudf_ast_transform";

/// @brief Names a kernel fragment by its instance, UDF type, and indexing for kernel lookups.
std::string udf_kernel_fragment_name(std::string_view kernel_name,
                                     std::string_view udf_type,
                                     bool indexed);

size_type get_projection_size(std::span<transform_input const> inputs);

template <typename DeviceView, typename ColumnView>
std::tuple<std::vector<std::unique_ptr<DeviceView, std::function<void(DeviceView*)>>>,
           cuda::device_buffer<DeviceView>>
column_views_to_device(std::span<ColumnView const> views,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr)
{
  std::vector<std::unique_ptr<DeviceView, std::function<void(DeviceView*)>>> handles;

  std::ranges::transform(views, std::back_inserter(handles), [&](auto const& view) {
    return DeviceView::create(view, stream);
  });

  // Use pinned host memory so cuda_memcpy_async takes the device-accessible
  // path instead of cudaMemcpyBatchAsync with deferred source reads.
  auto host_array = detail::make_empty_pinned_vector<DeviceView>(handles.size(), stream);
  for (auto const& h : handles) {
    host_array.push_back(*h);
  }

  cuda::device_buffer<DeviceView> device_array{
    stream, mr.get_output_mr(), handles.size(), cuda::no_init};
  cudf::detail::cuda_memcpy<DeviceView>(device_array, host_array, stream);

  return std::make_tuple(std::move(handles), std::move(device_array));
}

rtcx::blob get_udf_kernel_fragment(std::string const& source_file,
                                   std::string const& kernel_name,
                                   std::string const& udf_type,
                                   bool indexed = false);

/**
 * @brief Convert an LTO binary type to an RTCX binary type.
 *
 * @param type The LTO binary type to convert
 * @return The corresponding RTCX binary type
 */
rtcx::binary_type as_rtcx_binary_type(lto_binary_type type);

/**
 * @brief Convert an LTO fragment to an unnamed RTCX memory fragment.
 *
 * @param fragment The LTO fragment to convert
 * @return The corresponding RTCX memory fragment, hashed by its binary
 */
rtcx::memory_fragment as_rtcx_fragment(lto_fragment const& fragment);

}  // namespace jit
}  // namespace cudf
