/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "algebraic_reduction.cuh"
#include "minmax_special_case.cuh"

namespace cudf::reduction::detail {

template <>
struct reduce_special_case<aggregation::MIN> : minmax_special_case<aggregation::MIN> {};

template std::unique_ptr<scalar> algebraic_reduce<aggregation::MIN>(
  column_view const&,
  data_type,
  std::optional<std::reference_wrapper<scalar const>>,
  reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail
