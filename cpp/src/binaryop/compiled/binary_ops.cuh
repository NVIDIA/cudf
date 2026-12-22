/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "binary_ops.hpp"
#include "operation.cuh"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/operators/casts.cuh>
#include <cudf/detail/utilities/assert.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/unary.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/type_traits>
#include <cuda/stream>

namespace cudf {
namespace binops {
namespace compiled {

template <typename BinaryOperator, typename TypeLhs, typename TypeRhs>
CUDF_HOST_DEVICE constexpr bool is_bool_result()
{
  using ReturnType = cuda::std::invoke_result_t<BinaryOperator, TypeLhs, TypeRhs>;
  return cuda::std::is_same_v<bool, ReturnType>;
}

/**
 * @brief Type casts each element of the column to `CastType`
 *
 */
// get_common_type never selects a floating common type for fixed-point inputs,
// so fixed-to-floating conversions cannot be reached by this input accessor.
template <typename CastType>
struct type_casted_accessor {
  template <typename Element>
  __device__ inline CastType operator()(cudf::size_type i,
                                        column_device_view const& col,
                                        bool is_scalar) const
  {
    if constexpr (column_device_view::has_element_accessor<Element>()) {
      auto const element = col.element<Element>(is_scalar ? 0 : i);
      if constexpr (cuda::std::is_convertible_v<Element, CastType> ||
                    (is_fixed_point<Element>() && cuda::std::is_floating_point_v<CastType>)) {
        return cudf::detail::ops::cast<CastType>(element);
      } else if constexpr (is_fixed_point<CastType>() && cuda::std::is_floating_point_v<Element>) {
        return cudf::detail::ops::cast<CastType>(element, numeric::scale_type{0});
      }
    }
    return {};
  }
};

/**
 * @brief Type casts value to column type and stores in `i`th row of the column
 *
 */
template <typename FromType>
struct typed_casted_writer {
  template <typename Element>
  __device__ inline void operator()(cudf::size_type i,
                                    mutable_column_device_view const& col,
                                    FromType val) const
  {
    if constexpr (mutable_column_device_view::has_element_accessor<Element>() and
                  cuda::std::is_constructible_v<Element, FromType>) {
      col.element<Element>(i) = cudf::detail::ops::cast<Element>(val);
    } else if constexpr (is_fixed_point<Element>()) {
      auto const scale = numeric::scale_type{col.type().scale()};
      if constexpr (is_fixed_point<FromType>()) {
        col.data<typename Element::rep>()[i] =
          cudf::detail::ops::rescale(val, static_cast<int32_t>(scale)).value();
      } else if constexpr (cuda::std::is_constructible_v<Element, FromType> ||
                           cuda::std::is_floating_point_v<FromType>) {
        col.data<typename Element::rep>()[i] = cudf::detail::ops::cast<Element>(val, scale).value();
      }
    } else if constexpr (cuda::std::is_floating_point_v<Element> and is_fixed_point<FromType>()) {
      col.data<Element>()[i] = cudf::detail::ops::cast<Element>(val);
    }
  }
};

/**
 * @brief Constructs `BinaryOperator` with `semantics` if it compares floating-point values,
 * otherwise default constructs it
 */
template <typename BinaryOperator>
__device__ inline BinaryOperator make_binary_operator(nan_semantics semantics)
{
  if constexpr (requires(nan_semantics s) { BinaryOperator{s}; }) {
    return BinaryOperator{semantics};
  } else {
    return BinaryOperator{};
  }
}

/**
 * @brief Row `row` of `col` as `Element`, or `Element{}` where a null-aware operator's operand is
 * invalid. Those operators use an operand only where it is valid, and the payload under a null row
 * is unspecified, so it is not loaded.
 */
template <typename BinaryOperator, typename Element>
__forceinline__ __device__ Element operand_element(column_device_view const& col, size_type row)
{
  if constexpr (ops::null_aware_operator<BinaryOperator>) {
    if (!col.is_valid(row)) { return Element{}; }
  }
  return col.element<Element>(row);
}

/**
 * @brief Row `i` of `col` (row 0 of a scalar) cast to `CastType`, or `CastType{}` where a
 * null-aware operator's operand is invalid, as for `operand_element`
 */
template <typename BinaryOperator, typename CastType>
__forceinline__ __device__ CastType casted_operand(column_device_view const& col,
                                                   size_type i,
                                                   bool is_scalar)
{
  if constexpr (ops::null_aware_operator<BinaryOperator>) {
    if (!col.is_valid(is_scalar ? 0 : i)) { return CastType{}; }
  }
  return type_dispatcher(col.type(), type_casted_accessor<CastType>{}, i, col, is_scalar);
}

// Functors to launch only defined operations.

// Host fixed-point validation rejects these operations before kernel launch,
// even when conversion operators make the functor invocable.
template <typename BinaryOperator, typename TypeLhs, typename TypeRhs>
inline constexpr bool is_unsupported_fixed_point_op =
  (is_fixed_point<TypeLhs>() or is_fixed_point<TypeRhs>()) and
  (cuda::std::is_same_v<BinaryOperator, ops::LogicalAnd> or
   cuda::std::is_same_v<BinaryOperator, ops::LogicalOr> or
   cuda::std::is_same_v<BinaryOperator, ops::NullLogicalAnd> or
   cuda::std::is_same_v<BinaryOperator, ops::NullLogicalOr> or
   cuda::std::is_same_v<BinaryOperator, ops::TrueDiv>);

/**
 * @brief Functor to launch only defined operations with common type.
 *
 * @tparam BinaryOperator binary operator functor
 */
template <typename BinaryOperator>
struct ops_wrapper {
  mutable_column_device_view& out;
  column_device_view const& lhs;
  column_device_view const& rhs;
  bool const& is_lhs_scalar;
  bool const& is_rhs_scalar;
  nan_semantics semantics;
  // With bit_width, nvcc 13.3 can outline decimal128 conversions and add local memory setup
  // before type dispatch, slowing float ADD. Keep this wrapper inline to avoid that setup.
  template <typename TypeCommon>
  __forceinline__ __device__ void operator()(size_type i)
  {
    if constexpr (not is_unsupported_fixed_point_op<BinaryOperator, TypeCommon, TypeCommon> and
                  cuda::std::is_invocable_v<BinaryOperator, TypeCommon, TypeCommon>) {
      // The output validity of a strict LogicalAnd is set before the kernel; an invalid row's
      // operands are not read.
      if constexpr (cuda::std::is_same_v<BinaryOperator, ops::LogicalAnd>) {
        if (!out.is_valid(i)) return;
      }
      TypeCommon x = casted_operand<BinaryOperator, TypeCommon>(lhs, i, is_lhs_scalar);
      TypeCommon y = casted_operand<BinaryOperator, TypeCommon>(rhs, i, is_rhs_scalar);
      if constexpr (cuda::std::is_same_v<BinaryOperator, ops::TrueDiv> and
                    cuda::std::is_same_v<TypeCommon, float>) {
        // TrueDiv divides in double. When the result is stored as float anyway, a float division
        // is bit-identical (double rounding is innocuous for division because 53 >= 2 * 24 + 2)
        // and avoids the low-throughput fp64 division sequence.
        if (out.type().id() == type_id::FLOAT32) {
          out.element<float>(i) = x / y;
          return;
        }
      }
      auto result = [&]() {
        if constexpr (ops::null_aware_operator<BinaryOperator>) {
          bool output_valid = false;
          auto result =
            make_binary_operator<BinaryOperator>(semantics)
              .template operator()<TypeCommon, TypeCommon>(x,
                                                           y,
                                                           lhs.is_valid(is_lhs_scalar ? 0 : i),
                                                           rhs.is_valid(is_rhs_scalar ? 0 : i),
                                                           output_valid);
          if (out.nullable() && !output_valid) out.set_null(i);
          return result;
        } else {
          return make_binary_operator<BinaryOperator>(semantics)
            .template operator()<TypeCommon, TypeCommon>(x, y);
        }
        // To suppress nvcc warning
        return cuda::std::invoke_result_t<BinaryOperator, TypeCommon, TypeCommon>{};
      }();
      if constexpr (is_bool_result<BinaryOperator, TypeCommon, TypeCommon>())
        out.element<decltype(result)>(i) = result;
      else
        type_dispatcher(out.type(), typed_casted_writer<decltype(result)>{}, i, out, result);
    } else if constexpr (is_unsupported_fixed_point_op<BinaryOperator, TypeCommon, TypeCommon>) {
      cudf_assert(false && "Unsupported fixed-point operation passed host validation");
    }
    (void)i;
  }
};

/**
 * @brief Functor to launch only defined operations without common type.
 *
 * @tparam BinaryOperator binary operator functor
 */
template <typename BinaryOperator>
struct ops2_wrapper {
  mutable_column_device_view& out;
  column_device_view const& lhs;
  column_device_view const& rhs;
  bool const& is_lhs_scalar;
  bool const& is_rhs_scalar;
  nan_semantics semantics;
  template <typename TypeLhs, typename TypeRhs>
  __device__ void operator()(size_type i)
  {
    if constexpr (not is_unsupported_fixed_point_op<BinaryOperator, TypeLhs, TypeRhs> and
                  not has_common_type_v<TypeLhs, TypeRhs> and
                  cuda::std::is_invocable_v<BinaryOperator, TypeLhs, TypeRhs>) {
      if constexpr (cuda::std::is_same_v<BinaryOperator, ops::LogicalAnd>) {
        if (!out.is_valid(i)) return;
      }
      TypeLhs x   = operand_element<BinaryOperator, TypeLhs>(lhs, is_lhs_scalar ? 0 : i);
      TypeRhs y   = operand_element<BinaryOperator, TypeRhs>(rhs, is_rhs_scalar ? 0 : i);
      auto result = [&]() {
        if constexpr (ops::null_aware_operator<BinaryOperator>) {
          bool output_valid = false;
          auto result =
            make_binary_operator<BinaryOperator>(semantics).template operator()<TypeLhs, TypeRhs>(
              x,
              y,
              lhs.is_valid(is_lhs_scalar ? 0 : i),
              rhs.is_valid(is_rhs_scalar ? 0 : i),
              output_valid);
          if (out.nullable() && !output_valid) out.set_null(i);
          return result;
        } else {
          return make_binary_operator<BinaryOperator>(semantics)
            .template operator()<TypeLhs, TypeRhs>(x, y);
        }
        // To suppress nvcc warning
        return cuda::std::invoke_result_t<BinaryOperator, TypeLhs, TypeRhs>{};
      }();
      if constexpr (is_bool_result<BinaryOperator, TypeLhs, TypeRhs>())
        out.element<decltype(result)>(i) = result;
      else
        type_dispatcher(out.type(), typed_casted_writer<decltype(result)>{}, i, out, result);
    } else if constexpr (is_unsupported_fixed_point_op<BinaryOperator, TypeLhs, TypeRhs>) {
      cudf_assert(false && "Unsupported fixed-point operation passed host validation");
    }
    (void)i;
  }
};

/**
 * @brief Functor which does single type dispatcher in device code
 *
 * single type dispatcher for lhs and rhs with common types.
 *
 * @tparam BinaryOperator binary operator functor
 */
template <class BinaryOperator>
struct binary_op_device_dispatcher {
  data_type common_data_type;
  mutable_column_device_view out;
  column_device_view lhs;
  column_device_view rhs;
  bool is_lhs_scalar;
  bool is_rhs_scalar;
  nan_semantics semantics;

  __forceinline__ __device__ void operator()(size_type i)
  {
    type_dispatcher(
      common_data_type,
      ops_wrapper<BinaryOperator>{out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics},
      i);
  }
};

/**
 * @brief Functor which does double type dispatcher in device code
 *
 * double type dispatcher for lhs and rhs without common types.
 *
 * @tparam BinaryOperator binary operator functor
 */
template <class BinaryOperator>
struct binary_op_double_device_dispatcher {
  mutable_column_device_view out;
  column_device_view lhs;
  column_device_view rhs;
  bool is_lhs_scalar;
  bool is_rhs_scalar;
  nan_semantics semantics;

  __forceinline__ __device__ void operator()(size_type i)
  {
    double_type_dispatcher(
      lhs.type(),
      rhs.type(),
      ops2_wrapper<BinaryOperator>{out, lhs, rhs, is_lhs_scalar, is_rhs_scalar, semantics},
      i);
  }
};

template <class BinaryOperator>
void apply_binary_op(mutable_column_view& out,
                     column_view const& lhs,
                     column_view const& rhs,
                     bool is_lhs_scalar,
                     bool is_rhs_scalar,
                     nan_semantics semantics,
                     cuda::stream_ref stream)
{
  auto common_dtype = detail::get_common_type(out.type(), lhs.type(), rhs.type());

  auto lhsd = column_device_view::create(lhs, stream);
  auto rhsd = column_device_view::create(rhs, stream);
  auto outd = mutable_column_device_view::create(out, stream);
  // Create binop functor instance
  if (common_dtype) {
    // Execute it on every element
    thrust::for_each_n(
      rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
      cuda::counting_iterator<size_type>{0},
      out.size(),
      binary_op_device_dispatcher<BinaryOperator>{
        *common_dtype, *outd, *lhsd, *rhsd, is_lhs_scalar, is_rhs_scalar, semantics});
  } else {
    // Execute it on every element
    thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       cuda::counting_iterator<size_type>{0},
                       out.size(),
                       binary_op_double_device_dispatcher<BinaryOperator>{
                         *outd, *lhsd, *rhsd, is_lhs_scalar, is_rhs_scalar, semantics});
  }
}

}  // namespace compiled
}  // namespace binops
}  // namespace cudf
