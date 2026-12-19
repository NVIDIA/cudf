/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "helpers.hpp"

#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/export.hpp>

#include <cuda/iterator>

#include <jit/cache.hpp>
#include <rtcx/rtcx.hpp>

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cudf {
namespace jit {

size_type get_projection_size(column_view const& col) { return col.size(); }

/// @brief Scalar columns don't contribute to the row-size of a transform.
size_type get_projection_size(scalar_column_view const& col) { return 0; }

/// @brief Opaque pointers do not contribute to the row count.
size_type get_projection_size(user_data const&) { return 0; }

size_type get_projection_size(std::span<transform_input const> inputs)
{
  CUDF_EXPECTS(
    !inputs.empty(), "Transform must have at least 1 input column", std::invalid_argument);

  auto get_size = [](auto const& var) {
    return std::visit([](auto& a) { return get_projection_size(a); }, var);
  };

  return *std::max_element(cuda::transform_iterator(inputs.begin(), get_size),
                           cuda::transform_iterator(inputs.end(), get_size));
}

CUDF_EXPORT rtcx::blob get_udf_kernel_fragment(std::string const& source_file,
                                               std::string const& kernel_name,
                                               std::string const& udf_type,
                                               bool indexed)
{
  auto kernel_instance_source = std::format(R"CUDA(
#define CUDF_KERNEL_INSTANCE {}
#define CUDF_TRANSFORM_UDF_TYPE {}
#define CUDF_TRANSFORM_UDF_INDEXED {})CUDA",
                                            kernel_name,
                                            udf_type,
                                            indexed ? 1 : 0);
  std::array include_names{"cudf/detail/kernel_instance.cuh"};
  std::array include_headers{kernel_instance_source.c_str()};

  return get_kernel_fragment(source_file, source_file, include_names, include_headers, kernel_name);
}

std::string udf_kernel_fragment_name(std::string_view kernel_name,
                                     std::string_view udf_type,
                                     bool indexed)
{
  return std::format("{}\n{}\nindexed={}", kernel_name, udf_type, indexed);
}

rtcx::binary_type as_rtcx_binary_type(lto_binary_type type)
{
  switch (type) {
    case lto_binary_type::LTO_IR: return rtcx::binary_type::LTO_IR;
    case lto_binary_type::FATBIN: return rtcx::binary_type::FATBIN;
    case lto_binary_type::PTX: return rtcx::binary_type::PTX;
    default:
      CUDF_FAIL(std::format("Unrecognized LTO binary type {}", static_cast<int>(type)),
                std::invalid_argument);
  }
}

CUDF_EXPORT rtcx::memory_fragment as_rtcx_fragment(lto_fragment const& fragment)
{
  return {.data = fragment.data, .type = as_rtcx_binary_type(fragment.type), .name = nullptr};
}

}  // namespace jit
}  // namespace cudf
