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
#include <cudf/udf_input.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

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

inline column_view as_column_view(user_data const& value)
{
  return {data_type{type_id::INT8}, 0, value.data, nullptr, 0};
}

/// @brief Index pseudo-inputs carry an empty, non-nullable descriptor without value storage.
inline column_view as_column_view(concepts::index_input auto const&)
{
  return {data_type{type_to_id<cudf::size_type>()}, 0, nullptr, nullptr, 0};
}

/// @brief Returns the storage view or placeholder descriptor of a UDF input.
inline column_view as_column_view(udf_input const& input)
{
  return std::visit([](auto const& value) { return as_column_view(value); }, input);
}

/// @brief The UDF symbol the transform and join kernels call.
inline constexpr std::string_view transform_entry_point = "__cudf_transform";

/// @brief The entry point exported by linked kernel fragments.
inline constexpr std::string_view kernel_entry_point = "__cudf_kernel";

/// @brief Names a kernel fragment by its instance and physical UDF type.
std::string kernel_fragment_name(std::string_view kernel_name, std::string_view udf_type);

size_type get_projection_size(std::span<udf_input const> inputs);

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
                                   std::string const& udf_type);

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
