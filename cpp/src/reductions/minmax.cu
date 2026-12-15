/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/aggregation/algebra/compose.hpp>
#include <cudf/detail/aggregation/algebra/monoids.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/detail/reduction.cuh>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <cuda/std/utility>
#include <cuda/stream>

namespace cudf {
namespace reduction {
namespace detail {

namespace {

/// The minimum and the maximum of `T` elements, reduced together
template <typename T>
using minmax_leaf = algebra::direct_product<algebra::min<T, T>, algebra::max<T, T>>;

/// Reduces a column, or the keys of a dictionary column, to its minimum and maximum
template <typename T>
auto reduce_minmax(column_view const& col, cuda::stream_ref stream, cudf::memory_resources mr)
{
  using State        = typename minmax_leaf<T>::state_type;
  auto const leaf    = minmax_leaf<T>{};
  auto const temp_mr = mr.get_temporary_mr();
  auto d_col         = column_device_view::create(col, stream, temp_mr);
  cudf::detail::device_scalar<State> result{leaf.identity(), stream, temp_mr};
  if (col.has_nulls() or cudf::is_dictionary(col.type())) {
    reduce_states(make_row_state_iterator(col, *d_col, leaf),
                  col.size(),
                  leaf,
                  leaf.identity(),
                  result.data(),
                  stream,
                  mr);
  } else {
    reduce_states(
      cuda::transform_iterator(d_col->begin<T>(), algebra::lift_fn<minmax_leaf<T>>{leaf}),
      col.size(),
      leaf,
      leaf.identity(),
      result.data(),
      stream,
      mr);
  }
  return result;
}

/// Copies the two components of a reduced state to the scalars for the minimum and maximum
template <typename T>
struct assign_min_max {
  __device__ void operator()()
  {
    *min_data = cuda::std::get<0>(*result);
    *max_data = cuda::std::get<1>(*result);
  }

  typename minmax_leaf<T>::state_type const* result;
  T* min_data;
  T* max_data;
};

template <typename T>
std::unique_ptr<cudf::scalar_type_t<T>> make_minmax_scalar(cudf::data_type type,
                                                           cuda::stream_ref stream,
                                                           cudf::memory_resources mr)
{
  if constexpr (cudf::is_fixed_point<T>()) {
    return std::make_unique<cudf::scalar_type_t<T>>(
      device_storage_type_t<T>{}, numeric::scale_type{type.scale()}, true, stream, mr);
  }
  return std::make_unique<cudf::scalar_type_t<T>>(T{}, true, stream, mr);
}

/// Dispatched on the type of the elements: the keys of a dictionary column
struct minmax_functor {
  template <cudf::concepts::fixed_width T>
  std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> operator()(
    cudf::column_view const& col,
    data_type element_type,
    cuda::stream_ref stream,
    cudf::memory_resources mr)
  {
    using storage_type = device_storage_type_t<T>;
    auto dev_result    = reduce_minmax<storage_type>(col, stream, mr);
    auto minimum       = make_minmax_scalar<T>(element_type, stream, mr);
    auto maximum       = make_minmax_scalar<T>(element_type, stream, mr);
    cudf::detail::device_single_thread(
      assign_min_max<storage_type>{dev_result.data(), minimum->data(), maximum->data()}, stream);
    return {std::move(minimum), std::move(maximum)};
  }

  template <cudf::concepts::string_view T>
  std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> operator()(
    cudf::column_view const& col, data_type, cuda::stream_ref stream, cudf::memory_resources mr)
  {
    auto dev_result = reduce_minmax<cudf::string_view>(col, stream, mr);
    // copy the state to the host; does not copy the strings
    auto const host_result = dev_result.value(stream);
    // strings are copied to create the scalars here
    return {std::make_unique<string_scalar>(cuda::std::get<0>(host_result), true, stream, mr),
            std::make_unique<string_scalar>(cuda::std::get<1>(host_result), true, stream, mr)};
  }

  template <typename T>
  std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> operator()(cudf::column_view const&,
                                                                         data_type,
                                                                         cuda::stream_ref,
                                                                         cudf::memory_resources)
  {
    CUDF_FAIL("type not supported for minmax() operation");
  }
};

}  // namespace

/**
 * @copydoc cudf::minmax
 *
 * @param stream CUDA stream used for device memory operations and kernel launches.
 */
std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> minmax(cudf::column_view const& col,
                                                                   cuda::stream_ref stream,
                                                                   cudf::memory_resources mr)
{
  auto const element_type =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
  if (col.null_count() == col.size()) {
    // this handles empty and all-null columns; return scalars with valid==false.
    return {make_default_constructed_scalar(element_type, stream, mr),
            make_default_constructed_scalar(element_type, stream, mr)};
  }
  return type_dispatcher(element_type, minmax_functor{}, col, element_type, stream, mr);
}

}  // namespace detail
}  // namespace reduction

std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> minmax(column_view const& col,
                                                                   cuda::stream_ref stream,
                                                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return reduction::detail::minmax(col, stream, mr);
}

}  // namespace cudf
