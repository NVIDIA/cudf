/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/contiguous_split.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/buffer>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cudf::test {

inline std::vector<cudf::packed_table> do_chunked_pack(cudf::table_view const& input)
{
  auto mr = cudf::get_current_device_resource_ref();

  cuda::device_buffer<std::byte> bounce_buff(
    cudf::get_default_stream(), mr, 1 * 1024 * 1024, cuda::no_init);
  auto bounce_buff_span =
    cudf::device_span<uint8_t>(reinterpret_cast<uint8_t*>(bounce_buff.data()), bounce_buff.size());

  auto chunked_pack =
    cudf::chunked_pack::create(input, bounce_buff_span.size(), cudf::get_default_stream());

  // right size the final buffer
  rmm::device_buffer final_buff(
    chunked_pack->get_total_contiguous_size(), cudf::get_default_stream(), mr);

  std::size_t final_buff_offset = 0;
  while (chunked_pack->has_next()) {
    auto bytes_copied = chunked_pack->next(bounce_buff_span);
    cudaMemcpyAsync((uint8_t*)final_buff.data() + final_buff_offset,
                    bounce_buff.data(),
                    bytes_copied,
                    cudaMemcpyDefault,
                    cudf::get_default_stream().get());
    final_buff_offset += bytes_copied;
  }

  auto packed_column_metas = chunked_pack->build_metadata();
  // for chunked contig split, this is going to be a size 1 vector if we have
  // results, or a size 0 if the original table was empty (no columns)
  std::vector<cudf::packed_table> result;
  if (packed_column_metas) {
    result  = std::vector<cudf::packed_table>(1);
    auto pc = cudf::packed_columns(std::move(packed_column_metas),
                                   std::make_unique<rmm::device_buffer>(std::move(final_buff)));

    auto unpacked = cudf::unpack(pc);
    cudf::packed_table pt{std::move(unpacked), std::move(pc)};
    result[0] = std::move(pt);
  }
  return result;
}

}  // namespace cudf::test
