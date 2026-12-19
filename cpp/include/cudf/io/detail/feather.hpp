/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/io/feather.hpp>
#include <cudf/utilities/error.hpp>

namespace CUDF_EXPORT cudf {
namespace io {

namespace feather::detail {

/** @brief A recognized Feather feature that requires an alternative reader. */
struct unsupported_feather : cudf::logic_error {
  using cudf::logic_error::logic_error;
};

/**
 * @brief Read a Feather table.
 * @param options Reader options
 * @param stream Stream for device operations
 * @param mr Output and temporary memory resources
 * @return Table and schema metadata
 */
table_with_metadata read_feather(feather_reader_options const& options,
                                 cuda::stream_ref stream,
                                 memory_resources mr);

}  // namespace feather::detail
}  // namespace io
}  // namespace CUDF_EXPORT cudf
