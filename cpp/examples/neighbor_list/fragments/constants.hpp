/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/errc.hpp>

/**
 * @file constants.hpp
 * @brief Constants shared by the UDF fragments and the host code
 */

/// Spatial dimensions of the particle positions
constexpr int num_dimensions = 3;

/// Error the `nl_bin_particle_*` UDFs report for a particle outside the periodic box. User error
/// codes lie at or above `USER_RESERVED`.
constexpr auto out_of_box_error =
  static_cast<cudf::errc>(static_cast<cudf::error_int>(cudf::errc::USER_RESERVED) + 1);
