/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "algebraic_segmented_reduction.cuh"

namespace cudf::reduction::detail {

template std::unique_ptr<column> algebraic_segmented_reduce<aggregation::SUM_OF_SQUARES>(
  column_view const&,
  device_span<size_type const>,
  data_type,
  null_policy,
  std::optional<std::reference_wrapper<scalar const>>,
  segmented_reduce_aggregation const&,
  cuda::stream_ref,
  cudf::memory_resources);

}  // namespace cudf::reduction::detail
