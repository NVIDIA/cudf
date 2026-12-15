/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "reductions/nested_types_extrema_utils.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/structs/detail/scan.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/scan.h>

#include <vector>

namespace cudf {
namespace structs {
namespace detail {
namespace {

}  // namespace

template <typename Op>
std::unique_ptr<column> scan_inclusive(column_view const& input,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  // Create a gather map containing indices of the prefix min/max elements.
  cuda::device_buffer<size_type> gather_map(
    stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
  cudf::memory_resources mrs(mr);
  auto const binop_generator = cudf::reduction::detail::arg_minmax_binop_generator::create<Op>(
    input, stream, mrs.as_temporary());
  thrust::inclusive_scan(cudf::detail::exec_policy_nosync(stream, mr),
                         cuda::counting_iterator<size_type>{0},
                         cuda::counting_iterator<size_type>{input.size()},
                         gather_map.begin(),
                         binop_generator.binop());

  // Gather the children columns of the input column. Must use `get_sliced_child` to properly
  // handle input in case it is a sliced view.
  auto const structs_view   = structs_column_view{input};
  auto const input_children = [&] {
    auto const it = cudf::detail::make_counting_transform_iterator(
      0, [&structs_view, &stream](auto const child_idx) {
        return structs_view.get_sliced_child(child_idx, stream);
      });
    return std::vector<column_view>(it, it + input.num_children());
  }();

  // Gather the children elements of the prefix min/max struct elements for the output.
  auto scanned_children = cudf::detail::gather(table_view{input_children},
                                               gather_map,
                                               cudf::out_of_bounds_policy::DONT_CHECK,
                                               cudf::negative_index_policy::NOT_ALLOWED,
                                               stream,
                                               mr)
                            ->release();

  // Don't need to set a null mask because that will be handled at the caller.
  return make_structs_column(input.size(),
                             std::move(scanned_children),
                             0,
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                             stream,
                             mr);
}

template std::unique_ptr<column> scan_inclusive<DeviceMin>(column_view const& input_view,
                                                           cuda::stream_ref stream,
                                                           cudf::memory_resources mr);

template std::unique_ptr<column> scan_inclusive<DeviceMax>(column_view const& input_view,
                                                           cuda::stream_ref stream,
                                                           cudf::memory_resources mr);

}  // namespace detail
}  // namespace structs
}  // namespace cudf
