/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/hashing.hpp>
#include <cudf/hashing/detail/hash_combine.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace cudf {
namespace hashing::detail {

std::unique_ptr<column> murmurhash3_x86_32(table_view const& input,
                                           uint32_t seed,
                                           cuda::stream_ref,
                                           cudf::memory_resources mr);

std::unique_ptr<column> spark_murmurhash3_x86_32(table_view const& input,
                                                 uint32_t seed,
                                                 cuda::stream_ref,
                                                 cudf::memory_resources mr);

std::unique_ptr<table> murmurhash3_x64_128(table_view const& input,
                                           uint64_t seed,
                                           cuda::stream_ref,
                                           cudf::memory_resources mr);

std::unique_ptr<column> md5(table_view const& input,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr);

std::unique_ptr<column> sha1(table_view const& input,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr);

std::unique_ptr<column> sha224(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

std::unique_ptr<column> sha256(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

std::unique_ptr<column> sha384(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

std::unique_ptr<column> sha512(table_view const& input,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr);

std::unique_ptr<column> xxhash_32(table_view const& input,
                                  uint64_t seed,
                                  cuda::stream_ref,
                                  cudf::memory_resources mr);

std::unique_ptr<column> xxhash_64(table_view const& input,
                                  uint64_t seed,
                                  cuda::stream_ref,
                                  cudf::memory_resources mr);

}  // namespace hashing::detail
}  // namespace cudf

// specialization of std::hash for cudf::data_type
namespace std {
template <>
struct hash<cudf::data_type> {
  std::size_t operator()(cudf::data_type const& type) const noexcept
  {
    return cudf::hashing::detail::hash_combine(
      std::hash<int32_t>{}(static_cast<int32_t>(type.id())), std::hash<int32_t>{}(type.scale()));
  }
};
}  // namespace std
