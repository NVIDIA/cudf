/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scan.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/functional>
#include <cuda/stream>
#include <thrust/scan.h>

namespace cudf {
namespace detail {
namespace {

/**
 * @brief Dispatcher for running a scan operation on an input column
 *
 * @tparam Op device binary operator (e.g. min, max, sum)
 */
template <typename Op>
struct scan_dispatcher {
 public:
  /**
   * @brief Creates a new column from input column by applying exclusive scan operation
   *
   * @tparam T type of input column
   *
   * @param input  Input column view
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param mr Device memory resource used to allocate the returned column's device memory
   * @return Output column with scan results
   */
  template <cudf::concepts::arithmetic T>
  std::unique_ptr<column> operator()(column_view const& input,
                                     bitmask_type const*,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    auto output_column =
      detail::allocate_like(input, input.size(), mask_allocation_policy::NEVER, stream, mr);
    mutable_column_view output = output_column->mutable_view();

    auto d_input  = column_device_view::create(input, stream);
    auto identity = Op::template identity<T>();

    auto begin = make_null_replacement_iterator(*d_input, identity, input.has_nulls());

    // CUB 2.0.0 requires that the binary operator returns the same type as the identity.
    auto const binary_op = cudf::detail::cast_functor<T>(Op{});
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                           begin,
                           begin + input.size(),
                           output.data<T>(),
                           identity,
                           binary_op);

    CUDF_CHECK_CUDA(stream.get());
    return output_column;
  }

  template <typename T, typename... Args>
  std::unique_ptr<column> operator()(Args&&...)
    requires(not cudf::concepts::arithmetic<T>)
  {
    CUDF_FAIL("Non-arithmetic types not supported for exclusive scan");
  }
};

/**
 * @brief Computes an exclusive count scan
 *
 * The output element at `i` is the number of rows in the range `[0, i)` whose bit is set
 * in `mask`, or simply `i` if `mask` is null. The output type is always `size_type`.
 *
 * The output null mask of the scan is passed here so a `column_device_view` of the input
 * is not needed. For compound inputs (e.g. dictionary or strings) creating one would
 * synchronize the stream. This gives the same results as counting the input's valid rows:
 * with `null_policy::EXCLUDE` the output mask is a copy of the input's null mask, and with
 * `null_policy::INCLUDE` every row in `[0, i)` of a valid output row `i` is valid in the input.
 *
 * @param size Number of rows in the input
 * @param mask Output null mask with no offset, or nullptr to count all rows
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return Output column with the count scan results
 */
std::unique_ptr<column> count_scan(size_type size,
                                   bitmask_type const* mask,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  auto output_column = make_numeric_column(
    data_type{type_to_id<size_type>()}, size, cudf::mask_state::UNALLOCATED, stream, mr);
  if (size == 0) { return output_column; }

  auto const begin = make_counting_transform_iterator(
    0, cuda::proclaim_return_type<size_type>([mask] __device__(size_type idx) -> size_type {
      return static_cast<size_type>(mask == nullptr || bit_is_set(mask, idx));
    }));

  thrust::exclusive_scan(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         begin,
                         begin + size,
                         output_column->mutable_view().data<size_type>(),
                         size_type{0});

  CUDF_CHECK_CUDA(stream.get());
  return output_column;
}

}  // namespace

std::unique_ptr<column> scan_exclusive(column_view const& input,
                                       scan_aggregation const& agg,
                                       null_policy null_handling,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto [mask, null_count] = [&] {
    if (null_handling == null_policy::EXCLUDE) {
      return std::make_pair(std::move(detail::copy_bitmask(input, stream, mr)), input.null_count());
    } else if (input.nullable()) {
      return mask_scan(input, scan_type::EXCLUSIVE, stream, mr);
    }
    return std::make_pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), size_type{0});
  }();

  // The count aggregations are computed from the validity rather than the input values
  auto output = agg.kind == aggregation::COUNT_ALL ? count_scan(input.size(), nullptr, stream, mr)
                : agg.kind == aggregation::COUNT_VALID
                  ? count_scan(input.size(), mask.data(), stream, mr)
                  : scan_agg_dispatch<scan_dispatcher>(input, agg, mask.data(), stream, mr);
  output->set_null_mask(std::move(mask), null_count);

  return output;
}

}  // namespace detail

}  // namespace cudf
