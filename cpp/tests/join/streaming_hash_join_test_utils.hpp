/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream>

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace streaming_hash_join_test {

using cudf::size_type;

using join_match = std::tuple<size_type, size_type, size_type>;

// The slot table holds at most 2^32 slots in a prime number of 8-slot buckets, so it has at most
// 2^29 - 3 buckets, the largest prime below 2^29. At the default load factor of 0.5, half of the 8
// slots of each bucket can hold a row.
constexpr size_type max_buckets                     = (size_type{1} << 29) - 3;
constexpr size_type max_rows_at_default_load_factor = max_buckets * (8 / 2);

inline std::vector<join_match> to_sorted_host_matches(
  cudf::device_span<size_type const> left_indices,
  cudf::device_span<size_type const> batch_indices,
  cudf::device_span<size_type const> row_indices,
  cuda::stream_ref stream)
{
  auto const h_left  = cudf::detail::make_host_vector(left_indices, stream);
  auto const h_batch = cudf::detail::make_host_vector(batch_indices, stream);
  auto const h_row   = cudf::detail::make_host_vector(row_indices, stream);

  std::vector<join_match> matches;
  matches.reserve(h_left.size());
  for (std::size_t i = 0; i < h_left.size(); ++i) {
    matches.emplace_back(h_left[i], h_batch[i], h_row[i]);
  }
  std::sort(matches.begin(), matches.end());
  return matches;
}

}  // namespace streaming_hash_join_test
