/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <memory>
#include <optional>
#include <utility>

namespace cudf::detail {

constexpr int DEFAULT_JOIN_BLOCK_SIZE = 128;

/**
 * @brief Validates and returns a hash-table load factor.
 *
 * @param load_factor The load factor to validate
 * @return The validated load factor
 * @throws std::invalid_argument if `load_factor` is not in (0, 1]
 */
double checked_load_factor(double load_factor);

/**
 * @brief Validates the probe-side input to a hash join.
 *
 * @param right Build-side join keys
 * @param left Probe-side join keys
 * @param has_nulls Whether the build-side hash table supports nulls
 */
void validate_hash_join_probe(table_view const& right, table_view const& left, bool has_nulls);

// Convenient alias for a pair of unique pointers to device buffers.
using VectorPair = std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                             std::unique_ptr<cuda::device_buffer<size_type>>>;

/**
 * @brief Computes the trivial left join operation for the case when the
 * right table is empty.
 *
 * In this case all the valid indices of the left table
 * are returned with their corresponding right indices being set to
 * `JoinNoMatch`, i.e. `cuda::std::numeric_limits<size_type>::min()`.
 *
 * @param left Table of left columns to join
 * @param left_offset Index of the first left row, used when `left` is a partition of a larger table
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the result
 *
 * @return Join output indices vector pair
 */
VectorPair get_trivial_left_join_indices(table_view const& left,
                                         size_type left_offset,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr);

// Select left row indices from a cached match mask.
std::unique_ptr<cuda::device_buffer<size_type>> gather_join_matches(device_span<bool const> matches,
                                                                    bool keep_matches,
                                                                    cuda::stream_ref stream,
                                                                    memory_resources mr);

/**
 * @brief Return a gather map containing the first `size` entries.
 */
std::unique_ptr<cuda::device_buffer<size_type>> truncate_join_indices(
  std::unique_ptr<cuda::device_buffer<size_type>> indices,
  std::size_t size,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Append unmatched right rows to a full-join result with a preallocated tail.
 *
 * The first `match_total` entries contain the left-join output. The remaining entries
 * must equal the number of unmatched right rows.
 */
void append_full_join_complement(VectorPair const& output,
                                 std::size_t match_total,
                                 size_type right_rows,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr);

/**
 * @brief Finalize a full-join result from a single left-join index pair.
 */
VectorPair finalize_full_join(VectorPair&& indices,
                              size_type left_table_num_rows,
                              size_type right_table_num_rows,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr);

/**
 * @brief Finalize a full-join result from per-partition index spans.
 *
 * Concatenates every `(left_partials[i], right_partials[i])` pair into the head of the output
 * and appends the complement (unmatched right rows paired with `JoinNoMatch`) into the tail.
 *
 * Used by `cudf::hash_join::finalize_partitioned_full_join` for partitioned full joins where the
 * partials live in separate buffers and must be gathered.
 *
 * @param left_partials Per-partition left index spans.
 * @param right_partials Per-partition right index spans.
 * @param left_table_num_rows Number of rows in the left table.
 * @param right_table_num_rows Number of rows in the right table.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the returned vectors.
 *
 * @return `[left_indices, right_indices]` sized `sum(left_partials[i].size()) + num_unmatched`.
 */
VectorPair finalize_full_join(
  cudf::host_span<cudf::device_span<size_type const> const> left_partials,
  cudf::host_span<cudf::device_span<size_type const> const> right_partials,
  size_type left_table_num_rows,
  size_type right_table_num_rows,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

}  // namespace cudf::detail
