/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "groupby/hash/group_reductions.hpp"
#include "groupby/hash/grouped_reductions.cuh"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/aggregation/aggregation.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/structs/structs_column_device_view.cuh>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/iterator>
#include <cuda/std/cmath>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <thrust/transform.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf {
namespace groupby {
namespace detail {
namespace {

template <typename T>
constexpr bool is_double_convertible()
{
  return std::is_convertible_v<T, double> || std::is_constructible_v<double, T>;
}

struct is_double_convertible_impl {
  template <typename T>
  bool operator()()
  {
    return is_double_convertible<T>();
  }
};

/**
 * @brief Typecasts each element of the column to `CastType`
 */
template <typename CastType>
struct type_casted_accessor {
  template <typename Element>
  __device__ inline CastType operator()(cudf::size_type i, column_device_view const& col) const
  {
    if constexpr (column_device_view::has_element_accessor<Element>() and
                  std::is_convertible_v<Element, CastType>)
      return static_cast<CastType>(col.element<Element>(i));
    (void)i;
    (void)col;
    return {};
  }
};

template <typename ResultType>
__device__ ResultType read_value(column_device_view const& view, size_type i)
{
  bool const is_dict = view.type().id() == type_id::DICTIONARY32;
  i                  = is_dict ? static_cast<size_type>(view.element<dictionary32>(i)) : i;
  auto values_col    = is_dict ? view.child(dictionary_column_view::keys_column_index) : view;
  return type_dispatcher(values_col.type(), type_casted_accessor<ResultType>{}, i, values_col);
}

/// The centered product of the two values at a grouped position, zero when either is null.
template <typename ResultType>
struct covariance_transform {
  column_device_view const d_values_0, d_values_1;
  ResultType const *d_means_0, *d_means_1;
  size_type const* d_grouped_rows;
  size_type const* d_group_labels;

  __device__ ResultType operator()(size_type position) const
  {
    auto const i = d_grouped_rows[position];
    if (d_values_0.is_null(i) or d_values_1.is_null(i)) return 0.0;

    // This has to be device dispatch because x and y type may differ
    auto const x = read_value<ResultType>(d_values_0, i);
    auto const y = read_value<ResultType>(d_values_1, i);

    size_type const group_idx = d_group_labels[position];
    ResultType const xmean    = d_means_0[group_idx];
    ResultType const ymean    = d_means_1[group_idx];
    return (x - xmean) * (y - ymean);
  }
};

/// Divides the summed products of a group by its degrees of freedom.
template <typename ResultType>
struct covariance_finalizer {
  ResultType* d_result;
  size_type const* d_group_sizes;
  size_type ddof;

  __device__ void operator()(cuda::std::ptrdiff_t group_idx, ResultType sum) const
  {
    size_type const group_size = d_group_sizes[group_idx];
    // prevent divide by zero error
    d_result[group_idx] =
      (group_size == 0 or group_size - ddof <= 0) ? 0.0 : sum / (group_size - ddof);
  }
};

struct comoment_state {
  int64_t count;
  double mean_x, mean_y, m2_x, m2_y, c_xy;
};

struct comoment_pairs {
  structs_column_device_view values;

  __device__ comoment_state operator()(size_type row) const
  {
    auto const xs = values.get_sliced_child(0);
    auto const ys = values.get_sliced_child(1);
    if (values.is_null(row) || xs.is_null(row) || ys.is_null(row)) { return {}; }
    auto const x       = read_value<double>(xs, row);
    auto const y       = read_value<double>(ys, row);
    auto constexpr nan = cuda::std::numeric_limits<double>::quiet_NaN();
    auto const m2_x    = cuda::std::isfinite(x) ? 0.0 : nan;
    auto const m2_y    = cuda::std::isfinite(y) ? 0.0 : nan;
    return {1, x, y, m2_x, m2_y, m2_x + m2_y};
  }
};

struct comoment_partials {
  structs_column_device_view values;

  __device__ comoment_state operator()(size_type row) const
  {
    if (values.is_null(row)) { return {}; }
    for (int i = 0; i < 6; ++i) {
      if (values.get_sliced_child(i).is_null(row)) { return {}; }
    }
    auto const n = values.get_sliced_child(0).element<int64_t>(row);
    if (n == 0) { return {}; }
    return {n,
            values.get_sliced_child(1).element<double>(row),
            values.get_sliced_child(2).element<double>(row),
            values.get_sliced_child(3).element<double>(row),
            values.get_sliced_child(4).element<double>(row),
            values.get_sliced_child(5).element<double>(row)};
  }
};

// Pébay (2008), SAND2008-6212. A single observation is just a partial with count one.
struct merge_comoment {
  struct axis {
    double mean;
    double delta;
    double scale;
  };

  __device__ static axis combine(double a, double b, double wa, double wb)
  {
    auto const d = b - a;
    if (cuda::std::isfinite(d)) { return {a + d * wb, d, 1.0}; }
    if (!cuda::std::isfinite(a) || !cuda::std::isfinite(b)) {
      return {a + b, cuda::std::numeric_limits<double>::quiet_NaN(), 1.0};
    }
    // Opposite finite extremes overflow both the difference and M2. Halve the difference
    // and restore its scale after the cross product so a constant partner still gives zero.
    return {a * wa + b * wb, b * 0.5 - a * 0.5, 2.0};
  }

  __device__ comoment_state operator()(comoment_state const& lhs, comoment_state const& rhs) const
  {
    if (lhs.count == 0) { return rhs; }
    if (rhs.count == 0) { return lhs; }
    // Anchor on the heavier partition so the smaller weight scales the mean difference.
    auto const& a     = lhs.count < rhs.count ? rhs : lhs;
    auto const& b     = lhs.count < rhs.count ? lhs : rhs;
    auto const n      = a.count + b.count;
    auto const inv_n  = __drcp_rn(static_cast<double>(n));
    auto const wa     = a.count * inv_n;
    auto const wb     = b.count * inv_n;
    auto const x      = combine(a.mean_x, b.mean_x, wa, wb);
    auto const y      = combine(a.mean_y, b.mean_y, wa, wb);
    auto const weight = static_cast<double>(a.count) * b.count * inv_n;
    auto const dx     = x.delta * weight;
    auto const dy     = y.delta * weight;
    // Scale the larger difference down or the smaller one up. Scaling the other way
    // can lose a finite cross product to underflow or turn a zero into inf * 0.
    auto const larger_x = cuda::std::abs(x.delta) > cuda::std::abs(y.delta);
    auto const scale_x  = (weight < 1.0) == larger_x;
    auto const xy       = scale_x ? dx * y.delta : x.delta * dy;
    auto c_xy           = a.c_xy + b.c_xy + xy * x.scale * y.scale;
    if (!cuda::std::isfinite(c_xy)) {
      // Recover finite c_xy when a.c_xy + b.c_xy or the cross-moment correction overflows.
      auto const qxy = scale_x ? (dx * 0.5) * (y.delta * 0.5) : (x.delta * 0.5) * (dy * 0.5);
      c_xy           = ((a.c_xy * 0.25 + b.c_xy * 0.25) + qxy * x.scale * y.scale) * 4.0;
    }
    return {
      n, x.mean, y.mean, a.m2_x + b.m2_x + x.delta * dx, a.m2_y + b.m2_y + y.delta * dy, c_xy};
  }
};

}  // namespace

std::unique_ptr<column> make_comoment_column(column_view const& values,
                                             aggregation::Kind kind,
                                             size_type num_groups,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  constexpr std::array types{type_id::INT64,
                             type_id::FLOAT64,
                             type_id::FLOAT64,
                             type_id::FLOAT64,
                             type_id::FLOAT64,
                             type_id::FLOAT64};
  if (kind == aggregation::COMOMENT) {
    auto const numeric = [](column_view const& child) {
      if (!is_dictionary(child.type())) { return is_numeric(child.type()); }
      return (child.is_empty() && child.num_children() == 0) ||
             is_numeric(dictionary_column_view{child}.keys_type());
    };
    CUDF_EXPECTS(values.num_children() == 2 && numeric(values.child(0)) && numeric(values.child(1)),
                 "COMOMENT requires a struct of two numeric columns");
  } else {
    CUDF_EXPECTS(
      std::equal(values.child_begin(),
                 values.child_end(),
                 types.begin(),
                 types.end(),
                 [](column_view const& child, type_id id) { return child.type().id() == id; }),
      "MERGE_COMOMENT requires a struct of one INT64 and five FLOAT64 columns");
  }

  std::vector<std::unique_ptr<column>> children;
  children.reserve(types.size());
  for (auto id : types) {
    children.push_back(make_numeric_column(
      data_type{id}, num_groups, mask_state::UNALLOCATED, stream, mr.get_output_mr()));
  }
  return make_structs_column(num_groups,
                             std::move(children),
                             0,
                             create_null_mask(0, mask_state::UNALLOCATED, stream, mr),
                             stream,
                             mr);
}

std::unique_ptr<column> group_comoment(column_view const& values,
                                       aggregation::Kind kind,
                                       hash::grouped_rows const& grouped,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto const num_groups = static_cast<size_type>(grouped.offsets.size() - 1);
  auto result           = make_comoment_column(values, kind, num_groups, stream, mr);
  if (num_groups == 0) { return result; }

  auto const input  = column_device_view::create(values, stream, mr.get_temporary_mr());
  auto const output = cuda::transform_output_iterator{
    cuda::make_zip_iterator(result->child(0).mutable_view().begin<int64_t>(),
                            result->child(1).mutable_view().begin<double>(),
                            result->child(2).mutable_view().begin<double>(),
                            result->child(3).mutable_view().begin<double>(),
                            result->child(4).mutable_view().begin<double>(),
                            result->child(5).mutable_view().begin<double>()),
    [] __device__(comoment_state const& s)
      -> cuda::std::tuple<int64_t, double, double, double, double, double> {
      return {s.count, s.mean_x, s.mean_y, s.m2_x, s.m2_y, s.c_xy};
    }};
  auto const reduce = [&](auto load) {
    auto const states = cuda::transform_iterator{grouped.rows.data(), load};
    hash::reduce_groups(grouped, states, output, merge_comoment{}, comoment_state{}, stream, mr);
  };
  if (kind == aggregation::COMOMENT) {
    reduce(comoment_pairs{*input});
  } else {
    reduce(comoment_partials{*input});
  }
  return result;
}

std::unique_ptr<column> group_covariance(column_view const& values_0,
                                         column_view const& values_1,
                                         hash::grouped_rows const& grouped,
                                         cudf::device_span<size_type const> group_labels,
                                         column_view const& count,
                                         column_view const& mean_0,
                                         column_view const& mean_1,
                                         size_type min_periods,
                                         size_type ddof,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  using result_type = id_to_type<type_id::FLOAT64>;
  static_assert(
    std::is_same_v<cudf::detail::target_type_t<result_type, aggregation::Kind::CORRELATION>,
                   result_type>);
  auto const num_groups = static_cast<size_type>(grouped.offsets.size() - 1);

  // check if each child type can be converted to float64.
  auto get_base_type = [](auto const& col) {
    return (col.type().id() == type_id::DICTIONARY32
              ? col.child(dictionary_column_view::keys_column_index)
              : col)
      .type();
  };
  bool const is_convertible =
    type_dispatcher(get_base_type(values_0), is_double_convertible_impl{}) and
    type_dispatcher(get_base_type(values_1), is_double_convertible_impl{});

  CUDF_EXPECTS(is_convertible,
               "Input to `group_correlation` must be columns of type convertible to float64.");

  auto mean0_ptr = mean_0.begin<result_type>();
  auto mean1_ptr = mean_1.begin<result_type>();

  auto d_values_0 = column_device_view::create(values_0, stream, mr.get_temporary_mr());
  auto d_values_1 = column_device_view::create(values_1, stream, mr.get_temporary_mr());
  covariance_transform<result_type> covariance_transform_op{
    *d_values_0, *d_values_1, mean0_ptr, mean1_ptr, grouped.rows.data(), group_labels.data()};

  auto result   = make_numeric_column(data_type(type_to_id<result_type>()),
                                    num_groups,
                                    mask_state::UNALLOCATED,
                                    stream,
                                    mr.get_output_mr());
  auto d_result = result->mutable_view().begin<result_type>();

  // One pass over the grouped rows sums the centered products of each group directly from the
  // input columns; the division by the degrees of freedom happens once per group on the output.
  auto corr_iter =
    cudf::detail::make_counting_transform_iterator(cudf::size_type{0}, covariance_transform_op);
  auto const outputs = cuda::tabulate_output_iterator{
    covariance_finalizer<result_type>{d_result, count.data<size_type>(), ddof}};
  hash::reduce_groups(
    grouped, corr_iter, outputs, cuda::std::plus<result_type>(), result_type{0}, stream, mr);

  auto is_null = [ddof, min_periods] __device__(size_type group_size) {
    return not(group_size == 0 or group_size - ddof <= 0 or group_size < min_periods);
  };
  auto [new_nullmask, null_count] =
    cudf::detail::valid_if(count.begin<size_type>(), count.end<size_type>(), is_null, stream, mr);
  if (null_count != 0) { result->set_null_mask(std::move(new_nullmask), null_count); }
  return result;
}

std::unique_ptr<column> group_correlation(column_view const& covariance,
                                          column_view const& stddev_0,
                                          column_view const& stddev_1,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  using result_type = id_to_type<type_id::FLOAT64>;
  CUDF_EXPECTS(covariance.type().id() == type_id::FLOAT64, "Covariance result must be FLOAT64");
  auto stddev0_ptr = stddev_0.begin<result_type>();
  auto stddev1_ptr = stddev_1.begin<result_type>();
  auto stddev_iter = cuda::make_zip_iterator(cuda::std::make_tuple(stddev0_ptr, stddev1_ptr));
  auto result      = make_numeric_column(covariance.type(),
                                    covariance.size(),
                                    cudf::detail::copy_bitmask(covariance, stream, mr),
                                    covariance.null_count(),
                                    stream,
                                    mr);
  auto d_result    = result->mutable_view().begin<result_type>();
  thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                    covariance.begin<result_type>(),
                    covariance.end<result_type>(),
                    stddev_iter,
                    d_result,
                    [] __device__(auto const covariance, auto const stddev) {
                      return covariance / cuda::std::get<0>(stddev) / cuda::std::get<1>(stddev);
                    });

  result->set_null_count(covariance.null_count());

  return result;
}

}  // namespace detail
}  // namespace groupby
}  // namespace cudf
