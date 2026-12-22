/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/iterator.cuh>
#include <cudf/detail/operators/aggregations/moments.cuh>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/device_operators.cuh>
#include <cudf/detail/utilities/transform_unary_functions.cuh>
#include <cudf/types.hpp>  //for CUDF_HOST_DEVICE

#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <nv/target>

namespace cudf {
namespace reduction {
namespace detail {

template <typename ResultType>
struct var_std {
  ResultType running_mean;
  ResultType running_square_deviations;
  size_type count;
  CUDF_HOST_DEVICE var_std(ResultType mean = 0, ResultType m2 = 0, size_type n = 0)
    : running_mean(mean), running_square_deviations(m2), count(n)
  {
  }
  CUDF_HOST_DEVICE var_std operator+(var_std const& other) const
  {
    auto [mean, m2, n] = cudf::detail::ops::aggregations::moment2_state<ResultType>::merge(
      running_mean,
      running_square_deviations,
      count,
      other.running_mean,
      other.running_square_deviations,
      other.count);
    return {mean, m2, n};
  }
};

// transformer for `struct var_std` in order to compute `var`, `std`
template <typename ResultType>
struct transformer_var_std {
  using OutputType = var_std<ResultType>;

  CUDF_HOST_DEVICE inline OutputType operator()(ResultType const& value) { return {value, 0, 1}; };
};

// ------------------------------------------------------------------------
// Definitions of device struct for reduction operation
// all `op::xxx` must have `op` and `transformer`
// `op`  is used to compute the reduction at device
// `transformer` is used to convert elements for computing the reduction at device.
// By default `transformer` is static type conversion to ResultType.
// In some cases, it could be square or abs or complex operations
namespace op {
/**
 * @brief  Simple reduction operator CRTP Base class
 *
 * @tparam Derived operator with simple_op interface
 */
template <typename Derived>
struct simple_op {
  /**
   * @brief Get binary operator functor for reduction
   *
   * @return binary operator functor object
   */
  auto get_binary_op()
  {
    using binary_op = typename Derived::op;
    return binary_op{};
  }

  /**
   * @brief Get transformer functor for transforming input column
   * which inturn is used by reduction binary operator
   *
   * @tparam ResultType output type for element transformer
   *
   * @return element transformer functor object
   */
  template <typename ResultType>
  auto get_element_transformer()
  {
    using element_transformer = typename Derived::transformer<ResultType>;
    return element_transformer{};
  }

  /**
   * @brief Get transformer functor for transforming input column pair iterator
   * which is used by reduction binary operator
   *
   * @tparam ResultType output type for element transformer
   *
   * @return element transformer functor object
   */
  template <typename ResultType>
  auto get_null_replacing_element_transformer()
  {
    using element_transformer = typename Derived::transformer<ResultType>;
    return null_replacing_transformer<ResultType, element_transformer>{get_identity<ResultType>(),
                                                                       element_transformer{}};
  }

  /**
   * @brief get identity value of type `T` for binary reduction operator
   *
   * @tparam T data type of identity value
   *
   * @return identity value
   */
  template <typename T>
  constexpr T get_identity()
  {
    return Derived::op::template identity<T>();
  }
};

// `sum`, `product`, `sum_of_squares`, `min`, `max` are used at simple_reduction
// interface is defined by CRTP class simple_op

// operator for `sum`
struct sum : public simple_op<sum> {
  using op = cudf::DeviceSum;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `product`
struct product : public simple_op<product> {
  using op = cudf::DeviceProduct;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `sum_of_squares`
struct sum_of_squares : public simple_op<sum_of_squares> {
  using op = cudf::DeviceSum;

  template <typename ResultType>
  using transformer = cudf::transformer_squared<ResultType>;
};

// operator for `min`
struct min : public simple_op<min> {
  using op = cudf::DeviceMin;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `min` with `nan_semantics::TOTALLY_ORDERED` ordering of floating-point values
struct min_totally_ordered : public simple_op<min_totally_ordered> {
  using op = cudf::DeviceMinTotallyOrdered;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `max`
struct max : public simple_op<max> {
  using op = cudf::DeviceMax;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `bit_and`
struct bit_and : public simple_op<bit_and> {
  using op = cudf::DeviceBitAnd;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `bit_or`
struct bit_or : public simple_op<bit_or> {
  using op = cudf::DeviceBitOr;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

// operator for `bit_xor`
struct bit_xor : public simple_op<bit_xor> {
  using op = cudf::DeviceBitXor;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;
};

/**
 * @brief  Compound reduction operator CRTP Base class
 * This template class defines the interface for compound operators
 * In addition to interface defined by simple_op CRTP, this class defines
 * interface for final result transformation.
 *
 * @tparam Derived compound operators derived from compound_op
 */
template <typename Derived>
struct compound_op : public simple_op<Derived> {
  /**
   * @copydoc simple_op<Derived>::template get_null_replacing_element_transformer<ResultType>()
   */
  template <typename ResultType>
  auto get_null_replacing_element_transformer()
  {
    using element_transformer = typename Derived::transformer<ResultType>;
    using OutputType          = typename Derived::intermediate<ResultType>::IntermediateType;
    return null_replacing_transformer<OutputType, element_transformer>{
      simple_op<Derived>::template get_identity<OutputType>(), element_transformer{}};
  }
  /**
   * @brief  computes the transformed result from result of simple operator.
   *
   * @tparam ResultType output type of compound reduction operator
   * @tparam IntermediateType output type of simple reduction operator
   * @param input output of simple reduction as input for result transformation
   * @param count validity count
   * @param ddof  `ddof` parameter used by variance and standard deviation
   *
   * @return transformed output result of compound operator
   */
  template <typename ResultType, typename IntermediateType>
  CUDF_HOST_DEVICE inline static ResultType compute_result(IntermediateType const& input,
                                                           cudf::size_type const& count,
                                                           cudf::size_type const& ddof)
  {
    // Enforced interface
    return Derived::template intermediate<ResultType>::compute_result(input, count, ddof);
  }
};

// `mean`, `variance`, `standard_deviation` are used at compound_reduction
// compound_reduction requires intermediate::IntermediateType and
// intermediate::compute_result IntermediateType is the intermediate data
// structure type of a single reduction call, it is also used as OutputType of
// cudf::reduction::detail::reduce at compound_reduction. compute_result
// computes the final ResultType from the IntermediateType.
// intermediate::compute_result method is enforced by CRTP base class compound_op

// operator for `mean`
struct mean : public compound_op<mean> {
  using op = cudf::DeviceSum;

  template <typename ResultType>
  using transformer = cudf::detail::cast_fn<ResultType>;

  template <typename ResultType>
  struct intermediate {
    using IntermediateType = ResultType;  // sum value

    // compute `mean` from intermediate type `IntermediateType`
    CUDF_HOST_DEVICE inline static ResultType compute_result(IntermediateType const& input,
                                                             cudf::size_type const& count,
                                                             cudf::size_type const& ddof)
    {
      return (input / count);
    };
  };
};

// operator for `variance`
struct variance : public compound_op<variance> {
  using op = cudf::DeviceSum;

  template <typename ResultType>
  using transformer = cudf::reduction::detail::transformer_var_std<ResultType>;

  template <typename ResultType>
  struct intermediate {
    using IntermediateType = var_std<ResultType>;  // with mean, M2, and count

    // compute `variance` from intermediate type `IntermediateType`
    CUDF_HOST_DEVICE inline static ResultType compute_result(IntermediateType const& input,
                                                             cudf::size_type const& count,
                                                             cudf::size_type const& ddof)
    {
      return input.running_square_deviations / (count - ddof);
    };
  };
};

// operator for `standard deviation`
struct standard_deviation : public compound_op<standard_deviation> {
  using op = cudf::DeviceSum;

  template <typename ResultType>
  using transformer = cudf::reduction::detail::transformer_var_std<ResultType>;

  template <typename ResultType>
  struct intermediate {
    using IntermediateType = var_std<ResultType>;  // with mean, M2, and count

    // compute `standard deviation` from intermediate type `IntermediateType`
    CUDF_HOST_DEVICE inline static ResultType compute_result(IntermediateType const& input,
                                                             cudf::size_type const& count,
                                                             cudf::size_type const& ddof)
    {
      using intermediateOp = variance::template intermediate<ResultType>;
      ResultType var       = intermediateOp::compute_result(input, count, ddof);

      return static_cast<ResultType>(std::sqrt(var));
    };
  };
};
}  // namespace op
}  // namespace detail
}  // namespace reduction
}  // namespace cudf
