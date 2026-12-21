/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "groupby/common/group_struct_minmax_scan.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/structs/utilities.hpp>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/structs/struct_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/std/functional>
#include <cuda/stream>
#include <thrust/scan.h>

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf {
namespace groupby {
namespace detail {
namespace {

// Unify MIN and MAX groupby scans into a single DeviceScanByKey instantiation per type (2x -> 1x)
// to reduce binary size and compile time. `is_max` has the same value for every thread in a launch,
// so the runtime branch adds negligible overhead.
struct runtime_minmax_op {
  bool is_max;

  template <typename T>
  __device__ T operator()(T const& a, T const& b) const
  {
    return is_max ? cudf::DeviceMax{}(a, b) : cudf::DeviceMin{}(a, b);
  }
};

template <typename T>
constexpr bool is_group_minmax_scan_supported()
{
  return not cudf::is_dictionary<T>() and
         (is_relationally_comparable<T, T>() or std::is_same_v<T, cudf::struct_view>);
}

// Struct scans stay on their own path because `scan_struct_argminmax` already dispatches min vs max
// via a runtime boolean without duplicating device kernels.
std::unique_ptr<column> struct_minmax_scan(column_view const& values,
                                           cudf::device_span<size_type const> group_labels,
                                           bool is_max,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  if (values.is_empty()) { return cudf::empty_like(values); }

  cuda::device_buffer<size_type> gather_map(
    stream, mr.get_temporary_mr(), values.size(), cuda::no_init);

  scan_struct_argminmax(values, group_labels, gather_map.data(), !is_max, stream, mr);

  auto const structs_values = structs_column_view{values};
  auto sliced_children      = std::vector<column_view>{};
  for (size_type i = 0; i < values.num_children(); ++i) {
    sliced_children.push_back(structs_values.get_sliced_child(i, stream));
  }
  auto scanned_children = cudf::detail::gather(table_view(sliced_children),
                                               gather_map,
                                               cudf::out_of_bounds_policy::DONT_CHECK,
                                               cudf::negative_index_policy::NOT_ALLOWED,
                                               stream,
                                               mr)
                            ->release();

  auto null_mask = cudf::detail::copy_bitmask(values, stream, mr);
  if (values.has_nulls()) {
    for (std::unique_ptr<column>& child : scanned_children) {
      child = structs::detail::superimpose_and_sanitize_nulls(
        null_mask.data(), values.null_count(), std::move(child), stream, mr);
    }
  }

  return create_structs_hierarchy(values.size(),
                                  std::move(scanned_children),
                                  values.null_count(),
                                  std::move(null_mask),
                                  stream,
                                  mr);
}

struct group_minmax_scan_dispatcher {
  template <typename T>
    requires(is_group_minmax_scan_supported<T>())
  std::unique_ptr<column> operator()(column_view const& values,
                                     cudf::device_span<size_type const> group_labels,
                                     bool is_max,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    if constexpr (std::is_same_v<T, cudf::struct_view>) {
      return struct_minmax_scan(values, group_labels, is_max, stream, mr);
    } else {
      auto const has_nulls = values.has_nulls();
      auto const binop     = runtime_minmax_op{is_max};
      auto const do_scan   = [&](auto const& inp_iter, auto const& out_iter) {
        thrust::inclusive_scan_by_key(cudf::detail::exec_policy_nosync(stream, mr),
                                      group_labels.begin(),
                                      group_labels.end(),
                                      inp_iter,
                                      out_iter,
                                      cuda::std::equal_to{},
                                      binop);
      };

      if constexpr (std::is_same_v<T, cudf::string_view>) {
        if (values.is_empty()) { return cudf::make_empty_column(cudf::type_id::STRING); }
        auto results_vector = cuda::device_buffer<string_view>(
          stream, mr.get_temporary_mr(), values.size(), cuda::no_init);
        auto values_view = column_device_view::create(values, stream, mr.get_temporary_mr());
        if (has_nulls) {
          auto const id = is_max ? cudf::DeviceMax::identity<string_view>()
                                 : cudf::DeviceMin::identity<string_view>();
          do_scan(make_null_replacement_iterator(*values_view, id), results_vector.begin());
        } else {
          do_scan(values_view->begin<string_view>(), results_vector.begin());
        }
        auto results =
          make_strings_column(results_vector, string_view{}, stream, mr.get_output_mr());
        if (has_nulls) {
          results->set_null_mask(cudf::detail::copy_bitmask(values, stream, mr.get_output_mr()),
                                 values.null_count());
        }
        return results;
      } else {
        using DeviceType = device_storage_type_t<T>;
        auto result_type = is_fixed_point<T>() ? data_type{type_to_id<T>(), values.type().scale()}
                                               : data_type{type_to_id<T>()};
        auto result      = make_fixed_width_column(
          result_type, values.size(), mask_state::UNALLOCATED, stream, mr.get_output_mr());
        if (values.is_empty()) { return result; }
        auto result_view =
          mutable_column_device_view::create(result->mutable_view(), stream, mr.get_temporary_mr());
        auto values_view = column_device_view::create(values, stream, mr.get_temporary_mr());
        if (has_nulls) {
          auto const id = is_max ? cudf::DeviceMax::identity<DeviceType>()
                                 : cudf::DeviceMin::identity<DeviceType>();
          do_scan(make_null_replacement_iterator(*values_view, id),
                  result_view->begin<DeviceType>());
          result->set_null_mask(cudf::detail::copy_bitmask(values, stream, mr.get_output_mr()),
                                values.null_count());
        } else {
          do_scan(values_view->begin<DeviceType>(), result_view->begin<DeviceType>());
        }
        return result;
      }
    }
  }

  template <typename T>
  std::unique_ptr<column> operator()(column_view const&,
                                     cudf::device_span<size_type const>,
                                     bool,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
  {
    CUDF_FAIL("Unsupported groupby scan type-agg combination.");
  }
};

}  // namespace

std::unique_ptr<column> min_scan(column_view const& values,
                                 cudf::device_span<size_type const> group_labels,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  return type_dispatcher(
    values.type(), group_minmax_scan_dispatcher{}, values, group_labels, false, stream, mr);
}

std::unique_ptr<column> max_scan(column_view const& values,
                                 cudf::device_span<size_type const> group_labels,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  return type_dispatcher(
    values.type(), group_minmax_scan_dispatcher{}, values, group_labels, true, stream, mr);
}

}  // namespace detail
}  // namespace groupby
}  // namespace cudf
