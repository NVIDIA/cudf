/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column_view.hpp>
#include <cudf/column/scalar_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/export.hpp>

#include <variant>

namespace CUDF_EXPORT cudf {

/**
 * @brief A UDF input supplying column values, a broadcast scalar, user data, or a logical index.
 *
 * @ingroup udfs
 *
 * Referenced device memory must remain alive until the operation completes on its stream.
 */
using udf_input = std::variant<column_view,
                               scalar_column_view,
                               user_data,
                               row_index,
                               left_row_index,
                               right_row_index,
                               segment_index>;

}  // namespace CUDF_EXPORT cudf
