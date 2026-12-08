/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/stream>

#include <functional>
#include <memory>
#include <optional>

namespace cudf::reduction::detail {

// Both operations use the same comparator type; one CUDA owner avoids duplicate device kernels.
std::unique_ptr<column> string_segmented_minmax(column_view const& col,
                                                device_span<size_type const> offsets,
                                                bool is_argmin,
                                                null_policy null_handling,
                                                cuda::stream_ref stream,
                                                cudf::memory_resources mr);

template <aggregation::Kind K>
  requires(K == aggregation::MIN or K == aggregation::MAX)
struct segmented_minmax_special_case {
  static std::unique_ptr<column> reduce(column_view const& col,
                                        device_span<size_type const> offsets,
                                        data_type output_dtype,
                                        null_policy null_handling,
                                        std::optional<std::reference_wrapper<scalar const>> init,
                                        segmented_reduce_aggregation const&,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
  {
    if (not cudf::is_compound(col.type()) or col.type().id() != type_id::STRING) { return nullptr; }
    CUDF_EXPECTS(col.type() == output_dtype,
                 "segmented_min/max() operation requires matching output type");
    CUDF_EXPECTS(!init.has_value(), "Initial value not supported for strings");
    return string_segmented_minmax(col, offsets, K == aggregation::MIN, null_handling, stream, mr);
  }
};

}  // namespace cudf::reduction::detail
