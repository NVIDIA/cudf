/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "nested_types_extrema_utils.cuh"
#include "simple.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/detail/encode.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/reduce.h>

#include <functional>
#include <memory>
#include <optional>
#include <type_traits>

namespace cudf {
namespace reduction {
namespace detail {
namespace {

// Unify min and max into a single DeviceReduce instantiation per type and iterator form (2x -> 1x)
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
struct null_replacing_minmax_fn {
  T identity;

  __device__ T operator()(cudf::detail::value_and_validity<T> const& p) const
  {
    return p.is_valid ? p.value : identity;
  }
};

template <typename ElementType>
std::unique_ptr<scalar> reduce_minmax_element(column_view const& col,
                                              std::optional<ElementType> init_value,
                                              bool init_valid,
                                              bool is_max,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  auto const dcol = cudf::column_device_view::create(col, stream, mr.as_temporary());
  auto const identity =
    is_max ? cudf::DeviceMax::identity<ElementType>() : cudf::DeviceMin::identity<ElementType>();
  auto const initial_value = init_value.value_or(identity);
  auto const binary_op     = cudf::detail::cast_functor<ElementType>(runtime_minmax_op{is_max});
  auto const is_valid      = col.null_count() < col.size() && init_valid;

  auto const run_reduce = [&](auto* d_out) {
    if (col.has_nulls()) {
      auto it = cuda::transform_iterator(dcol->pair_begin<ElementType, true>(),
                                         null_replacing_minmax_fn<ElementType>{identity});
      CUDF_CUDA_TRY(cub::DeviceReduce::Reduce(
        it, d_out, col.size(), binary_op, initial_value, cudf::detail::make_env(stream, mr)));
    } else {
      CUDF_CUDA_TRY(cub::DeviceReduce::Reduce(dcol->begin<ElementType>(),
                                              d_out,
                                              col.size(),
                                              binary_op,
                                              initial_value,
                                              cudf::detail::make_env(stream, mr)));
    }
  };

  if constexpr (std::is_same_v<ElementType, cudf::string_view>) {
    auto dev_result =
      cudf::detail::device_scalar<string_view>{initial_value, stream, mr.get_temporary_mr()};
    run_reduce(dev_result.data());
    auto result = std::make_unique<cudf::string_scalar>(dev_result.value(stream), true, stream, mr);
    result->set_valid_async(is_valid, stream);
    return result;
  } else {
    using ScalarType = cudf::scalar_type_t<ElementType>;
    auto result      = std::make_unique<ScalarType>(initial_value, true, stream, mr);
    run_reduce(result->data());
    result->set_valid_async(is_valid, stream);
    return result;
  }
}

struct minmax_element_dispatcher {
  template <cudf::concepts::nested ElementType>
  std::unique_ptr<scalar> operator()(column_view const& input,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     bool is_max,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    CUDF_EXPECTS(!init.has_value(), "Initial value not supported for nested type reductions");
    if (input.is_empty()) { return cudf::make_empty_scalar_like(input, stream, mr); }
    auto const run_nested = [&]<typename Op>() {
      auto const binop_generator = cudf::reduction::detail::arg_minmax_binop_generator::create<Op>(
        input, stream, mr.as_temporary());
      auto const binary_op  = cudf::detail::cast_functor<size_type>(binop_generator.binop());
      auto const minmax_idx = thrust::reduce(cudf::detail::exec_policy_nosync(stream, mr),
                                             cuda::counting_iterator<size_type>{0},
                                             cuda::counting_iterator{input.size()},
                                             size_type{0},
                                             binary_op);
      return cudf::detail::get_element(input, minmax_idx, stream, mr);
    };
    return is_max ? run_nested.template operator()<op::max>()
                  : run_nested.template operator()<op::min>();
  }

  // Fixed-point columns reduce over their underlying signed integer representation to share
  // DeviceReduce instantiations with integer types, then re-wrap the scalar with the column scale.
  template <cudf::concepts::fixed_point DecimalXX>
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     bool is_max,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    using RepType         = device_storage_type_t<DecimalXX>;
    auto const has_init   = init.has_value();
    auto const init_valid = !has_init || init.value().get().is_valid(stream);
    std::optional<RepType> init_value;
    if (has_init && init_valid) {
      init_value =
        static_cast<fixed_point_scalar<DecimalXX> const&>(init.value().get()).value(stream);
    }

    auto const res = reduce_minmax_element<RepType>(
      col, init_value, init_valid, is_max, stream, mr.as_temporary());
    auto const val = static_cast<numeric_scalar<RepType> const&>(*res).value(stream);
    auto out       = cudf::make_fixed_point_scalar<DecimalXX>(
      val, numeric::scale_type{col.type().scale()}, stream, mr);
    out->set_valid_async(col.null_count() < col.size() && init_valid, stream);
    return out;
  }

  template <typename ElementType>
    requires(!cudf::is_dictionary<ElementType>() && !std::is_same_v<ElementType, void> &&
             !cudf::concepts::nested<ElementType> && !cudf::concepts::fixed_point<ElementType>)
  std::unique_ptr<scalar> operator()(column_view const& col,
                                     std::optional<std::reference_wrapper<scalar const>> init,
                                     bool is_max,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr) const
  {
    if (cudf::is_dictionary(col.type())) {
      // Dictionary min/max routes through `minmax()` to avoid duplicating dictionary iterators
      // here.
      auto mm = cudf::reduction::detail::minmax(col, stream, mr);
      return is_max ? std::move(mm.second) : std::move(mm.first);
    }

    auto const has_init   = init.has_value();
    auto const init_valid = !has_init || init.value().get().is_valid(stream);
    std::optional<ElementType> init_value;
    if (has_init && init_valid) {
      using ScalarType = cudf::scalar_type_t<ElementType>;
      init_value       = static_cast<ScalarType const&>(init.value().get()).value(stream);
    }
    return reduce_minmax_element<ElementType>(col, init_value, init_valid, is_max, stream, mr);
  }

  template <typename ElementType>
  std::unique_ptr<scalar> operator()(column_view const&,
                                     std::optional<std::reference_wrapper<scalar const>>,
                                     bool,
                                     cuda::stream_ref,
                                     cudf::memory_resources) const
  {
    CUDF_FAIL("Reduction operator not supported for this type");
  }
};

std::unique_ptr<cudf::scalar> minmax_element(
  column_view const& col,
  data_type const output_dtype,
  std::optional<std::reference_wrapper<scalar const>> init,
  bool is_max,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const input_type =
    cudf::is_dictionary(col.type()) ? cudf::dictionary_column_view(col).keys().type() : col.type();
  CUDF_EXPECTS(input_type == output_dtype,
               is_max ? "max() operation requires matching output type"
                      : "min() operation requires matching output type");

  return cudf::type_dispatcher(
    input_type, minmax_element_dispatcher{}, col, init, is_max, stream, mr);
}

}  // namespace

std::unique_ptr<cudf::scalar> min(column_view const& col,
                                  data_type const output_dtype,
                                  std::optional<std::reference_wrapper<scalar const>> init,
                                  nan_semantics semantics,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  auto const input_type =
    cudf::is_dictionary(col.type()) ? cudf::dictionary_column_view(col).keys().type() : col.type();
  CUDF_EXPECTS(input_type == output_dtype, "min() operation requires matching output type");

  // TOTALLY_ORDERED only applies to float/double min and stays on its own compile-time path so it
  // does not add NaN-ordering branches to the shared IEEE min/max DeviceReduce kernels. A
  // dictionary column is decoded first since the dictionary reduction uses the IEEE 754 minimum.
  if (semantics == nan_semantics::TOTALLY_ORDERED &&
      (input_type.id() == type_id::FLOAT32 || input_type.id() == type_id::FLOAT64)) {
    auto const decoded =
      cudf::is_dictionary(col.type())
        ? cudf::dictionary::detail::decode(dictionary_column_view(col), stream, mr.as_temporary())
        : nullptr;
    auto const input      = decoded ? decoded->view() : col;
    using ordered_reducer = simple::detail::same_element_type_dispatcher<op::min_totally_ordered>;
    return input_type.id() == type_id::FLOAT32
             ? ordered_reducer{}.template operator()<float>(input, init, stream, mr)
             : ordered_reducer{}.template operator()<double>(input, init, stream, mr);
  }

  return minmax_element(col, output_dtype, init, false, stream, mr);
}

std::unique_ptr<cudf::scalar> max(column_view const& col,
                                  cudf::data_type const output_dtype,
                                  std::optional<std::reference_wrapper<scalar const>> init,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  return minmax_element(col, output_dtype, init, true, stream, mr);
}
}  // namespace detail
}  // namespace reduction
}  // namespace cudf
