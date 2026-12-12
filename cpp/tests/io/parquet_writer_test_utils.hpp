/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/filling.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace parquet_writer_test {

/**
 * @brief Create a list column with `num_rows` rows of `rows_per_row` values each.
 */
template <cudf::concepts::integral_not_bool T>
std::unique_ptr<cudf::column> make_wide_list_column(cudf::size_type num_rows,
                                                    cudf::size_type rows_per_row)
{
  // Compute in int64_t and validate before narrowing to cudf::size_type to avoid overflow
  auto const total_values = static_cast<int64_t>(num_rows) * static_cast<int64_t>(rows_per_row);
  CUDF_EXPECTS(total_values <= std::numeric_limits<cudf::size_type>::max(),
               "Total list values exceeds cudf::size_type");
  auto const offsets =
    cudf::detail::make_counting_transform_iterator(cudf::size_type{0}, [rows_per_row](auto row) {
      return static_cast<cudf::size_type>(static_cast<int64_t>(rows_per_row) * row);
    });
  auto child = cudf::sequence(static_cast<cudf::size_type>(total_values),
                              cudf::numeric_scalar<T>(0),
                              cudf::numeric_scalar<T>(1));

  return cudf::make_lists_column(
    num_rows,
    cudf::test::fixed_width_column_wrapper<cudf::size_type>(offsets, offsets + num_rows + 1)
      .release(),
    std::move(child),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));
}

}  // namespace parquet_writer_test
