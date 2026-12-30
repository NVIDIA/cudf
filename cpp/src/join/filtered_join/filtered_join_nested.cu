/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "filtered_join_common.cuh"
#include "hash/murmurhash3_x86_32.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view_base.cuh>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/join/filtered_join.cuh>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/hashing.hpp>
#include <cudf/hashing/detail/hashing.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuco/operator.hpp>
#include <cuco/static_set_ref.cuh>
#include <cuco/utility/cuda_thread_scope.cuh>
#include <cuda/stream>

namespace cudf::detail {

void filtered_join::insert_right_table_nested(cuda::stream_ref stream)
{
  auto const comparator =
    // Nulls are equal here so identical rows are stored once; the probe comparator decides matches
    cudf::detail::row::equality::self_comparator{_preprocessed_right}.equal_to<true>(
      nullate::YES{},
      null_equality::EQUAL,
      cudf::detail::row::equality::nan_equal_physical_equality_comparator{});
  cuco::static_set_ref set_ref{empty_sentinel_key,
                               insertion_adapter{comparator},
                               nested_probing_scheme{},
                               cuco::thread_scope_device,
                               _bucket_storage.ref()};
  auto const hashes =
    cudf::hashing::detail::murmurhash3_x86_32(_preprocessed_right,
                                              _right.num_rows(),
                                              hashing::detail::DEFAULT_ALGORITHM_HASH_SEED,
                                              stream,
                                              _mr.as_temporary());
  auto const hasher = precomputed_hash{hashes->view().data<hash_value_type>()};
  auto const iter   = cudf::detail::make_counting_transform_iterator(
    size_type{0}, key_pair_fn<lhs_index_type, decltype(hasher)>{hasher});
  insert_right_table<nested_probing_scheme::cg_size>(
    iter, set_ref.rebind_operators(cuco::insert), stream);
}

}  // namespace cudf::detail
