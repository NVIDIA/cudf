/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/join/hash_join.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

namespace cudf::detail {

template <typename Hasher>
cudf::join_match_context hash_join<Hasher>::left_join_match_context(cudf::table_view const& left,
                                                                    cuda::stream_ref stream,
                                                                    cudf::memory_resources mr) const
{
  cudf::scoped_range range{"hash_join::left_join_match_context"};
  return make_match_context(join_kind::LEFT_JOIN, left, stream, mr);
}

template cudf::join_match_context cudf::hash_join::impl_type::left_join_match_context(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr) const;

}  // namespace cudf::detail
