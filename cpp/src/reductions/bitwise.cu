/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "algebraic_reduction.cuh"

namespace cudf::reduction::detail {

template <>
struct reduce_special_case<aggregation::BITWISE_AGG> {
  static std::unique_ptr<scalar> reduce(column_view const& col,
                                        data_type,
                                        std::optional<std::reference_wrapper<scalar const>>,
                                        reduce_aggregation const&,
                                        cuda::stream_ref,
                                        cudf::memory_resources)
  {
    CUDF_EXPECTS(not cudf::is_dictionary(col.type()),
                 "Bitwise aggregation is not supported for dictionary columns",
                 std::invalid_argument);
    return nullptr;
  }
};

template std::unique_ptr<scalar> algebraic_reduce<aggregation::BITWISE_AGG>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail
