/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/equality.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/unique_count.hpp>
#include <cudf/reduction/unique_count.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/cmath>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <thrust/count.h>

namespace cudf {
namespace detail {
namespace {
/**
 * @brief A functor to be used along with device type_dispatcher to check if
 * the row `index` of `column_device_view` is `NaN`.
 */
struct check_nan {
  template <cuda::std::floating_point T>
  __device__ inline bool operator()(column_device_view const& input, size_type index)
  {
    return cuda::std::isnan(input.data<T>()[index]);
  }
  template <typename T>
  __device__ inline bool operator()(column_device_view const&, size_type)
  {
    return false;
  }
};

template <typename Comparator>
struct is_unique_fn {
  bool count_nulls;
  bool nan_is_null;
  bool should_check_nan;
  column_device_view device_view;
  Comparator comp;

  __device__ bool operator()(cudf::size_type i) const
  {
    auto const is_null = device_view.is_null(i);
    auto const is_nan  = nan_is_null and should_check_nan and
                        cudf::type_dispatcher(device_view.type(), check_nan{}, device_view, i);
    if (not count_nulls and (is_null or (nan_is_null and is_nan))) { return false; }
    if (i == 0) { return true; }
    if (count_nulls and nan_is_null and (is_nan or is_null)) {
      auto const prev_is_nan =
        should_check_nan and
        cudf::type_dispatcher(device_view.type(), check_nan{}, device_view, i - 1);
      return not(prev_is_nan or device_view.is_null(i - 1));
    }
    return not comp(i, i - 1);
  }
};
}  // namespace

cudf::size_type unique_count(column_view const& input,
                             null_policy null_handling,
                             nan_policy nan_handling,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  auto const num_rows = input.size();

  if (num_rows == 0) { return 0; }
  if (num_rows == input.null_count()) {
    return static_cast<size_type>(null_handling == null_policy::INCLUDE);
  }

  auto const count_nulls      = null_handling == null_policy::INCLUDE;
  auto const nan_is_null      = nan_handling == nan_policy::NAN_IS_NULL;
  auto const should_check_nan = cudf::is_floating_point(input.type());
  auto const temp_mr          = mr.get_temporary_mr();
  auto input_device_view      = cudf::column_device_view::create(input, stream, mr.as_temporary());
  auto device_view            = *input_device_view;
  auto input_table_view       = table_view{{input}};
  auto const comparator =
    cudf::detail::row::equality::self_comparator{input_table_view, stream, temp_mr};
  auto const has_nulls = nullate::DYNAMIC{cudf::has_nested_nulls(input_table_view)};

  auto const count_unique = [&](auto const comp) {
    return thrust::count_if(
      cudf::detail::exec_policy_nosync(stream, mr),
      cuda::counting_iterator<cudf::size_type>{0},
      cuda::counting_iterator<cudf::size_type>{num_rows},
      is_unique_fn<decltype(comp)>{count_nulls, nan_is_null, should_check_nan, device_view, comp});
  };

  if (cudf::detail::has_nested_columns(input_table_view)) {
    return count_unique(comparator.equal_to<true>(
      has_nulls,
      null_equality::EQUAL,
      cudf::detail::row::equality::nan_equal_physical_equality_comparator{}));
  }
  return count_unique(comparator.equal_to<false>(
    has_nulls,
    null_equality::EQUAL,
    cudf::detail::row::equality::nan_equal_physical_equality_comparator{}));
}
}  // namespace detail

cudf::size_type unique_count(column_view const& input,
                             null_policy null_handling,
                             nan_policy nan_handling,
                             cuda::stream_ref stream,
                             cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::unique_count(input, null_handling, nan_handling, stream, mr);
}

}  // namespace cudf
