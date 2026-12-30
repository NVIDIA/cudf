/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tiled_decode_kernel.hpp"

#include "jit/kernel_reflection.hpp"

#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/std/cstdint>

#include <jit/helpers.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudf::detail {

static kernel compile_tiled_decode_kernel(encoded_column_view const& input,
                                          column_tiling_plan const& plan)
{
  auto accessor =
    kernel_reflection::reflect_accessor(input, 0, plan.codecs[0], true, plan.load_validity);

  auto bindings = accessor.binding ? std::span{&*accessor.binding, 1}
                                   : std::span<kernel_reflection::codec_binding const>{};

  auto binder    = kernel_reflection::get_codec_binder_fragment(std::span{&input, 1}, bindings);
  auto fragments = kernel_reflection::collect_fragments(std::span{&input, 1});

  if (binder) { fragments.push_back({lto_binary_type::LTO_IR, (*binder)->view()}); }

  auto instance = rtcx::reflect_template("cudf::detail::tiled_decode_kernel", accessor.name);
  auto config   = "#define CUDF_KERNEL_INSTANCE " + instance;

  std::array const header_names{"cudf/detail/kernel_instance.cuh"};
  std::array const headers{config.c_str()};

  constexpr auto path = "cudf/cpp/src/table_scan/tiled_decode_kernel_instance.cu";

  auto fragment = get_kernel_fragment(path, path, header_names, headers, instance);

  std::vector<rtcx::memory_fragment> link_inputs{
    jit::as_rtcx_fragment({lto_binary_type::LTO_IR, fragment->view()})};

  for (auto& module : fragments) {
    link_inputs.push_back(jit::as_rtcx_fragment(module));
  }

  return get_lto_linked_kernel(path, {}, link_inputs);
}

std::tuple<kernel, column_tiling_plan> build_tiled_decode_kernel(encoded_column_view const& input)
{
  CUDF_EXPECTS(input.accessor() != encoded_column_view::accessor_type::USER_DATA,
               "Tiled decode requires an encoded value column",
               std::invalid_argument);

  CUDF_EXPECTS(input.accessor() != encoded_column_view::accessor_type::USER_DEFINED ||
                 (input.value_decoder() && input.validity_decoder()),
               "Encoded decode requires value and validity descriptors",
               std::invalid_argument);

  auto tilings = table_scan_kernel_tilings(std::span{&input, 1}, true);

  return build_tiled_kernel(
    tilings, std::span{&input, 1}, std::nullopt, true, [&](column_tiling_plan const& plan) {
      return compile_tiled_decode_kernel(input, plan);
    });
}

void launch_tiled_decode_kernel(kernel_ref const& kernel,
                                column_tiling_plan const& plan,
                                int64_t rows,
                                encoded_column_device_view const* input,
                                uint32_t const* varying,
                                column_tile const* column_tiles,
                                column_output* output,
                                cuda::stream_ref stream)
{
  if (rows == 0) { return; }

  CUDF_EXPECTS(rows > 0 && plan.rows_per_tile > 0,
               "Invalid tiled decode row count or tile size",
               std::invalid_argument);

  auto tiles = div_rounding_up_safe(rows, plan.rows_per_tile);

  CUDF_EXPECTS(tiles <= std::numeric_limits<int32_t>::max(),
               "Tiled decode exceeds the CUDA grid limit",
               std::overflow_error);

  kernel.launch_with({static_cast<uint32_t>(tiles)},
                     {static_cast<uint32_t>(plan.threads_per_block)},
                     plan.shared_memory_bytes,
                     stream,
                     input,
                     varying,
                     column_tiles,
                     rows,
                     plan.rows_per_tile,
                     output,
                     plan.scratch_offset);
}

}  // namespace cudf::detail
