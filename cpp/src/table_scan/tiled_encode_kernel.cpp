/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "tiled_encode_kernel.hpp"

#include "jit/column_tile.hpp"
#include "jit/kernel_reflection.hpp"

#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <jit/helpers.hpp>

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace cudf::detail {

static kernel compile_tiled_encode_kernel(encoded_column_view const& input,
                                          encoder const& descriptor,
                                          column_tiling_plan const& plan)
{
  auto const& symbol = descriptor.encode();
  auto const& config = plan.output;

  auto accessor = kernel_reflection::reflect_accessor(input, 0, plan.codecs[0], true, false);
  auto bindings = accessor.binding ? std::span{&*accessor.binding, 1}
                                   : std::span<kernel_reflection::codec_binding const>{};
  auto binder   = kernel_reflection::get_codec_binder_fragment(std::span{&input, 1}, bindings);
  auto fragments =
    kernel_reflection::collect_fragments(std::span{&input, 1}, std::span{&descriptor, 1});

  if (binder) { fragments.push_back({lto_binary_type::LTO_IR, (*binder)->view()}); }

  auto source = std::format(R"CUDA(
#include <cudf/detail/codec_abi.cuh>
#pragma nv_hdrstop
CUDF_ABI_BIND_ENCODER({}, {}, {})
)CUDA",
                            *symbol,
                            config.rows_per_tile,
                            config.tile_dim);

  auto encode_adapter =
    get_user_fragment("cudf_encode_binding.cu", source.c_str(), {}, {}, {}, true);

  auto instance = rtcx::reflect_template(
    "cudf::detail::tiled_encode_kernel", accessor.name, rtcx::reflect(config.tile_dim));
  auto kernel_instance =
    std::format("#define CUDF_KERNEL_INSTANCE {}\n#define CUDF_ENCODE_FUNCTION_TYPE {}",
                instance,
                "cudf::abi::encode");

  std::array const header_names{"cudf/detail/kernel_instance.cuh"};
  std::array const headers{kernel_instance.c_str()};
  constexpr auto path = "cudf/cpp/src/table_scan/tiled_encode_kernel_instance.cu";

  auto fragment = get_kernel_fragment(path, path, header_names, headers, instance);
  std::vector<rtcx::memory_fragment> link_inputs{
    jit::as_rtcx_fragment({lto_binary_type::LTO_IR, fragment->view()})};

  link_inputs.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, encode_adapter->view()}));

  for (auto& module : fragments) {
    link_inputs.push_back(jit::as_rtcx_fragment(module));
  }

  return get_lto_linked_kernel(path, {}, link_inputs);
}

std::tuple<kernel, column_tiling_plan> build_tiled_encode_kernel(encoded_column_view const& input,
                                                                 encoder const& descriptor)
{
  CUDF_EXPECTS(input.accessor() != encoded_column_view::accessor_type::USER_DATA,
               "Tiled encode requires an encoded value column",
               std::invalid_argument);
  auto lookahead = descriptor.encode_lookahead_rows();
  CUDF_EXPECTS(lookahead >= 0 && lookahead <= input.size(),
               "Encoder lookahead exceeds the input row count",
               std::invalid_argument);

  auto decimal    = is_fixed_point(input.decoded_type());
  auto value_size = decimal ? size_of(input.decoded_type()) : size_of(input.type());
  std::vector<codec_tiling> tilings;

  auto append = [&](codec_tiling cfg) {
    if (cfg.rows_per_tile > std::numeric_limits<int64_t>::max() - lookahead) { return; }
    auto rows          = static_cast<size_t>(cfg.rows_per_tile + lookahead);
    auto encode_tiling = descriptor.get_tiling(cfg.tile_dim);
    auto collective    = encode_tiling.has_value() && encode_tiling->tile_dim > 1 &&
                      encode_tiling->rows_per_tile == cfg.rows_per_tile;
    auto const& decoder     = input.value_decoder();
    auto decode_tiled       = decoder && cfg.tile_dim > 1 && decoder->has_tiling(cfg.tile_dim);
    cfg.shmem_scratch_bytes = 0;
    if (collective && (decimal || !decode_tiled)) {
      if (rows > std::numeric_limits<size_t>::max() / value_size) { return; }
      cfg.shmem_scratch_bytes = rows * value_size;
    }
    tilings.push_back(cfg);
  };

  for (auto const& cfg : descriptor.get_tilings()) {
    if (cfg.tile_dim == 1) {
      for (auto const& scalar : table_scan_kernel_tilings(std::span{&input, 1}, false)) {
        append(scalar);
      }
    } else {
      append(cfg);
    }
  }

  return build_tiled_kernel(tilings,
                            std::span{&input, 1},
                            std::cref(descriptor),
                            false,
                            [&](column_tiling_plan const& plan) {
                              return compile_tiled_encode_kernel(input, descriptor, plan);
                            });
}

void launch_tiled_encode_kernel(kernel_ref const& kernel,
                                column_tiling_plan const& plan,
                                int64_t rows,
                                encoded_column_device_view const* input,
                                uint32_t const* varying,
                                column_tile const* column_tiles,
                                void* output,
                                cuda::stream_ref stream)
{
  if (rows == 0) { return; }

  auto encoded_rows = rows - plan.lookahead_rows;
  auto tiles        = std::max(int64_t{1}, div_rounding_up_safe(encoded_rows, plan.rows_per_tile));

  for (int64_t first_tile = 0; first_tile < tiles;) {
    auto blocks = std::min<int64_t>(tiles - first_tile, std::numeric_limits<int32_t>::max());
    kernel.launch_with({static_cast<uint32_t>(blocks)},
                       {static_cast<uint32_t>(plan.threads_per_block)},
                       plan.shared_memory_bytes,
                       stream,
                       input,
                       varying,
                       column_tiles,
                       rows,
                       plan.rows_per_tile,
                       first_tile,
                       plan.lookahead_rows,
                       output,
                       int64_t{0},
                       plan.scratch_offset);
    first_tile += blocks;
  }
}

}  // namespace cudf::detail
