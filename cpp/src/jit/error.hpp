/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/detail/evaluation_status.hpp>

#include <span>
#include <string_view>

namespace cudf::detail {

struct error_operator;

void handle_evaluation_status(packed_evaluation_status packed,
                              std::span<error_operator const> operators,
                              std::string_view operation,
                              std::string_view row_label = "row");

}  // namespace cudf::detail
