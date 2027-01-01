/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compute_single_pass_aggs.hpp"
#include "grouped_reductions.cuh"
#include "single_pass_reductions.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/functional>
#include <cuda/stream>
#include <thrust/adjacent_difference.h>
#include <thrust/transform_reduce.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace cudf::groupby::detail::hash {

// Count only the group bits; padding remains valid after atomic mask updates.
size_type count_group_nulls(bitmask_type const* mask,
                            size_type num_groups,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr)
{
  auto const temp_mr = mr.get_temporary_mr();
  return thrust::transform_reduce(
    rmm::exec_policy_nosync(stream, temp_mr),
    mask,
    mask + cudf::num_bitmask_words(num_groups),
    [] __device__(bitmask_type word) -> size_type { return __popc(~word); },
    size_type{0},
    cuda::std::plus<size_type>{});
}

std::unique_ptr<column> count_groups(reduction_context const& ctx,
                                     bool valid_only,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  auto result = make_fixed_width_column(data_type{type_to_id<size_type>()},
                                        ctx.num_groups,
                                        mask_state::UNALLOCATED,
                                        stream,
                                        mr.get_output_mr());
  if (ctx.num_groups == 0) { return result; }

  if (valid_only && ctx.values.has_nulls()) {
    auto const valid_counts = cuda::transform_iterator{
      cuda::make_permutation_iterator(cudf::detail::make_validity_iterator(ctx.d_values),
                                      ctx.grouped.rows.begin()),
      [] __device__(bool valid) -> size_type { return static_cast<size_type>(valid); }};
    reduce_groups(ctx.grouped,
                  valid_counts,
                  result->mutable_view().begin<size_type>(),
                  cuda::std::plus<size_type>{},
                  size_type{0},
                  stream,
                  mr);
  } else {
    thrust::adjacent_difference(cudf::detail::exec_policy_nosync(stream, mr),
                                ctx.grouped.offsets.begin() + 1,
                                ctx.grouped.offsets.end(),
                                result->mutable_view().begin<size_type>());
  }
  return result;
}

}  // namespace cudf::groupby::detail::hash
