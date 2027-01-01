/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/errc.hpp>

#include <cuda/std/cstddef>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace cudf::detail::row_ir {

/// Convert the reduction ABI's nullable fields to an operator's native state tuple.
template <typename Operation>
struct aggregation_adapter {
  using state_type = decltype(Operation::init());

  template <typename Expected, typename Actual>
  __device__ static Expected field(Actual const& value)
  {
    if constexpr (cuda::std::is_same_v<Expected, Actual>) {
      return value;
    } else {
      return value.value();
    }
  }

  template <typename Tuple, cuda::std::size_t... I>
  __device__ static state_type state(Tuple const& values, cuda::std::index_sequence<I...>)
  {
    return {field<cuda::std::tuple_element_t<I, state_type>>(cuda::std::get<I>(values))...};
  }

  template <typename Tuple>
  __device__ static state_type state(Tuple const& values)
  {
    return state(values, cuda::std::make_index_sequence<cuda::std::tuple_size_v<state_type>>{});
  }

  template <bool NullAware, typename Tuple, typename... Inputs>
  __device__ static state_type update(Tuple const& values, Inputs... inputs)
  {
    auto current = state(values);
    if constexpr (NullAware) {
      return cuda::std::apply(
        [&](auto... fields) { return Operation::update(fields..., inputs...); }, current);
    } else {
      if ((inputs.has_value() && ...)) {
        return cuda::std::apply(
          [&](auto... fields) { return Operation::update(fields..., inputs.value()...); }, current);
      }
      return current;
    }
  }

  template <typename Tuple, typename Other>
  __device__ static state_type merge(Tuple const& values, Other const& other)
  {
    return cuda::std::apply([](auto... fields) { return Operation::merge(fields...); },
                            cuda::std::tuple_cat(state(values), state(other)));
  }

  template <typename Tuple>
  __device__ static auto finalize(Tuple const& values)
  {
    return cuda::std::apply([](auto... fields) { return Operation::finalize(fields...); },
                            state(values));
  }
};

}  // namespace cudf::detail::row_ir

// Parameters and Targets are parenthesized lists; the expression returns a tuple of results.
#define CUDF_ROW_IR_AGGREGATION_CALLBACK(Name, Parameters, Targets, ...) \
  extern "C" __device__ ::cudf::errc Name Parameters                     \
  {                                                                      \
    ::cuda::std::tie Targets = (__VA_ARGS__);                            \
    return ::cudf::errc::SUCCESS;                                        \
  }
