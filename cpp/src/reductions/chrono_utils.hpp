/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/stream>

#include <functional>
#include <optional>

namespace cudf::reduction::detail {

/**
 * @brief Copies an optional chrono initial value into a scalar of its integer representation.
 *
 * Chrono reductions forward to the rep type to avoid separate chrono kernel instantiations. The
 * value and validity are copied on device so they need not round-trip through the host.
 *
 * @tparam ChronoType The timestamp or duration type of `init`
 * @param init Optional initial value of the reduction
 * @param stream CUDA stream used for device memory operations
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @return A scalar of `ChronoType::rep` holding the bits of `init`, or `std::nullopt`
 */
template <cudf::concepts::chrono ChronoType>
std::optional<numeric_scalar<typename ChronoType::rep>> make_rep_init(
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  using RepType = typename ChronoType::rep;
  static_assert(sizeof(ChronoType) == sizeof(RepType));
  if (!init.has_value()) { return std::nullopt; }
  auto const& chrono_init = static_cast<scalar_type_t<ChronoType> const&>(init.value().get());
  numeric_scalar<RepType> rep_init{RepType{}, true, stream, mr};
  CUDF_CUDA_TRY(
    cudf::detail::memcpy_async(rep_init.data(), chrono_init.data(), sizeof(RepType), stream));
  CUDF_CUDA_TRY(cudf::detail::memcpy_async(
    rep_init.validity_data(), chrono_init.validity_data(), sizeof(bool), stream));
  return rep_init;
}

}  // namespace cudf::reduction::detail
