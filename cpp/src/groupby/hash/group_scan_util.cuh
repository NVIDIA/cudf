/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/aggregation/aggregation.cuh>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/stream>
#include <thrust/scan.h>

#include <memory>
#include <type_traits>
#include <utility>

namespace cudf {
namespace groupby {
namespace detail {
// Error case when no other overload or specialization is available
template <aggregation::Kind K, typename T>
struct group_scan_functor {
  template <typename... Args>
  static std::unique_ptr<column> invoke(Args&&...)
  {
    CUDF_FAIL("Unsupported groupby scan type-agg combination.");
  }
};

template <aggregation::Kind K>
struct group_scan_dispatcher {
  template <typename T>
  std::unique_ptr<column> operator()(column_view const& values,
                                     cudf::device_span<cudf::size_type const> group_labels,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
  {
    return group_scan_functor<K, T>::invoke(values, group_labels, stream, mr);
  }
};

/**
 * @brief Check if the given aggregation K with data type T is supported in groupby scan.
 */
template <aggregation::Kind K, typename T>
static constexpr bool is_group_scan_supported()
{
  if (K == aggregation::SUM)
    return cudf::is_numeric<T>() || cudf::is_duration<T>() || cudf::is_fixed_point<T>();
  else if (K == aggregation::PRODUCT)
    return cudf::is_numeric<T>();
  else
    return false;
}

template <aggregation::Kind K, typename T>
  requires(is_group_scan_supported<K, T>())
struct group_scan_functor<K, T> {
  static std::unique_ptr<column> invoke(column_view const& values,
                                        cudf::device_span<cudf::size_type const> group_labels,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
  {
    using DeviceType       = device_storage_type_t<T>;
    using OpType           = cudf::detail::corresponding_operator_t<K>;
    using ResultType       = cudf::detail::target_type_t<T, K>;
    using ResultDeviceType = device_storage_type_t<ResultType>;

    auto result_type = is_fixed_point<T>()
                         ? data_type{type_to_id<ResultType>(), values.type().scale()}
                         : data_type{type_to_id<ResultType>()};

    std::unique_ptr<column> result = make_fixed_width_column(
      result_type, values.size(), mask_state::UNALLOCATED, stream, mr.get_output_mr());

    if (values.is_empty()) { return result; }

    auto result_view =
      mutable_column_device_view::create(result->mutable_view(), stream, mr.get_temporary_mr());
    auto values_view = column_device_view::create(values, stream, mr.get_temporary_mr());

    // Perform segmented scan.
    auto const do_scan = [&](auto const& inp_iter, auto const& out_iter, auto const& binop) {
      thrust::inclusive_scan_by_key(cudf::detail::exec_policy_nosync(stream, mr),
                                    group_labels.begin(),
                                    group_labels.end(),
                                    inp_iter,
                                    out_iter,
                                    cuda::std::equal_to{},
                                    binop);
    };

    if (values.has_nulls()) {
      auto input = cuda::transform_iterator(
        make_null_replacement_iterator(*values_view, OpType::template identity<DeviceType>()),
        cudf::detail::cast_fn<ResultDeviceType>{});
      do_scan(input, result_view->begin<ResultDeviceType>(), OpType{});
      result->set_null_mask(cudf::detail::copy_bitmask(values, stream, mr), values.null_count());
    } else {
      auto input = cuda::transform_iterator(values_view->begin<DeviceType>(),
                                            cudf::detail::cast_fn<ResultDeviceType>{});
      do_scan(input, result_view->begin<ResultDeviceType>(), OpType{});
    }
    return result;
  }
};

}  // namespace detail
}  // namespace groupby
}  // namespace cudf
