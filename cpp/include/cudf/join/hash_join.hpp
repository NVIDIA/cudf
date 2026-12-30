/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/hashing.hpp>
#include <cudf/join/join.hpp>
#include <cudf/selection.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <optional>
#include <utility>

/**
 * @file
 * @brief Class definition for hash join, which builds a hash table with the right table and
 * probes it with left tables.
 */

namespace CUDF_EXPORT cudf {

/**
 * @addtogroup column_join
 * @{
 */

// forward declaration
namespace hashing::detail {
/**
 * @brief Forward declaration for our Murmur Hash 3 implementation
 */
template <typename T>
class MurmurHash3_x86_32;
}  // namespace hashing::detail

namespace detail {
/**
 * @brief Forward declaration for our hash join
 */
template <typename T>
class hash_join;
}  // namespace detail

/**
 * @brief Hash join that builds a hash table with the right table on construction and probes
 * results in subsequent `*_join` member functions.
 *
 * This class enables the hash join scheme that builds with the right table once and probes
 * with many left tables (possibly in parallel).
 */
class hash_join {
 public:
  using impl_type = typename cudf::detail::hash_join<
    cudf::hashing::detail::MurmurHash3_x86_32<cudf::hash_value_type>>;  ///< Implementation type

  hash_join() = delete;
  ~hash_join();
  hash_join(hash_join const&)            = delete;
  hash_join(hash_join&&)                 = delete;
  hash_join& operator=(hash_join const&) = delete;
  hash_join& operator=(hash_join&&)      = delete;

  /**
   * @brief Construct a hash join object for subsequent probe calls.
   *
   * @note The `hash_join` object must not outlive the table viewed by `right`, else behavior is
   * undefined.
   *
   * @throws std::invalid_argument if the right table has no columns
   *
   * @param right The right table, from which the hash table is built
   * @param compare_nulls Controls whether null join-key values should match or not
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used by the join object. The output resource backs allocations that
   * live as long as the join object, such as the hash table; the temporary resource backs scratch
   * used during construction. Both are non-owning references, so the resources they refer to must
   * outlive the join object.
   */
  hash_join(cudf::table_view const& right,
            null_equality compare_nulls,
            cuda::stream_ref stream   = cudf::get_default_stream(),
            cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Construct a hash join object for subsequent probe calls.
   *
   * @note The `hash_join` object must not outlive the table viewed by `right`, else behavior is
   * undefined.
   *
   * @throws std::invalid_argument if the right table has no columns
   * @throws std::invalid_argument if load_factor is not greater than 0 and less than or equal to 1
   *
   * @param right The right table, from which the hash table is built
   * @param has_nulls Flag to indicate if there exists any nulls in the `right` table or
   *                  any `left` table that will be used later for join
   * @param compare_nulls Controls whether null join-key values should match or not
   * @param load_factor The hash table occupancy ratio in (0,1]. A value of 0.5 means 50% desired
   * occupancy.
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used by the join object. The output resource backs allocations that
   * live as long as the join object, such as the hash table; the temporary resource backs scratch
   * used during construction. Both are non-owning references, so the resources they refer to must
   * outlive the join object.
   */
  hash_join(cudf::table_view const& right,
            nullable_join has_nulls,
            null_equality compare_nulls,
            double load_factor,
            cuda::stream_ref stream   = cudf::get_default_stream(),
            cudf::memory_resources mr = cudf::get_current_device_resource_ref());

  /**
   * @brief Probes the build keys with the selected rows of `left_keys` and returns the
   * chain link of an inner join: one output row per match, in selection-position space.
   *
   * `positions` maps each output row to its `left_selection` row (no absence); `right_map`
   * maps each output row to its matched build row (no absence). Duplicate matches are
   * preserved with full multiplicity. The result feeds `join_chain::advance` with
   * `chain_join_type::INNER`.
   *
   * @throws As `probe_selected`.
   *
   * @return The inner-join chain link.
   */
  selected_join_output probe_selected_chain(
    cudf::table_view const& left_keys,
    cudf::selection_view const& left_selection,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;
  /**
   * @brief Probes the build keys with the selected rows of `left_keys` and returns the
   * chain link of a left-outer join.
   *
   * The output has one row per `left_selection` row in selection order (the chain's fact
   * axis is preserved 1:1): `positions` is the identity selection over the selection rows
   * and `right_map` carries, per selection row, the build row of the first match in
   * unspecified order with a clear presence bit when the row matched nothing — the absence
   * that the boundary gather turns into the SQL NULL fill. Duplicate build matches appear
   * once per output row; the multiplicity-preserving inner probe is
   * `probe_selected_chain`/`probe_selected`.
   *
   * @throws As `probe_selected`.
   *
   * @return The left-outer chain link.
   */
  selected_join_output left_join_selected(
    cudf::table_view const& left_keys,
    cudf::selection_view const& left_selection,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;
  /**
   * @brief Probes the build keys with the selected rows of `left_keys` and returns the
   * chain link of a right-outer join (chain-final use only).
   *
   * The output is right-major: matched rows first (one per match, in selection order),
   * then unmatched build rows in build-row order. `positions` maps each matched output row
   * to its `left_selection` row and marks the unmatched tail absent; `right_map` maps every
   * output row to its build row. The chain reindexes the accumulated axes by `positions`
   * (absence conjoins), matching stock right-outer semantics.
   *
   * @throws As `probe_selected`.
   *
   * @return The right-outer chain link.
   */
  selected_join_output right_join_selected(
    cudf::table_view const& left_keys,
    cudf::selection_view const& left_selection,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;
  /**
   * @brief Probes the build keys with the selected rows of `left_keys` and returns the
   * chain link of a full-outer join (chain-final use only).
   *
   * The output follows stock full-join row order: matched rows (one per match, in
   * selection order), then unmatched selection rows (one per row, in selection order,
   * right side absent), then unmatched build rows in build-row order (left side absent).
   * `positions` carries the selection row of the first two populations and marks the
   * unmatched-build tail absent; `right_map` carries the build row everywhere except the
   * unmatched-selection population.
   *
   * @throws As `probe_selected`.
   *
   * @return The full-outer chain link.
   */
  selected_join_output full_join_selected(
    cudf::table_view const& left_keys,
    cudf::selection_view const& left_selection,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;
  /**
   * Returns the row indices that can be used to construct the result of performing
   * an inner join between two tables. @see cudf::inner_join().
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   * @throw cudf::logic_error If `output_size` is provided and does not equal the actual output
   * size.
   *
   * @param left The left table, from which the tuples are probed
   * @param output_size Optional value which allows users to specify the exact output size.
   * Supplying it no longer avoids any work: the output size is always computed internally and
   * the supplied value is only validated against it.  Prefer omitting it; it will be deprecated
   * and removed in a future release.
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the returned table and columns' device
   * memory.
   *
   * @return A pair of columns [`left_indices`, `right_indices`] that can be used to construct
   * the result of performing an inner join between two tables with `left` and `right`
   * as the join keys .
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  inner_join(cudf::table_view const& left,
             std::optional<std::size_t> output_size = {},
             cuda::stream_ref stream                = cudf::get_default_stream(),
             cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the row indices that can be used to construct the result of performing an inner
   * join between a selected subset of the left keys and the build table.
   *
   * The probe rows are the output rows of `left_selection` rather than the rows of
   * `left_keys`: selection output row `i` addresses its resolved source row of `left_keys`,
   * and a row whose presence bit is clear is absent. Absent rows produce no output pairs, so
   * the result is an inner join of exactly the present rows. Out-of-bounds resolved rows also
   * match nothing.
   *
   * The returned `left_indices` are SOURCE-row indices into `left_keys` (not selection
   * positions), so they compose with downstream selection operations without an extra
   * indirection. The build side is untouched; this handle may keep probing after the call.
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object
   * was not constructed with null check.
   * @throw std::invalid_argument If `left_keys` has a different number of columns or column
   * types than the build keys.
   * @throw cudf::logic_error If `left_selection` is malformed or is not a single-axis
   * selection over the rows of `left_keys`.
   *
   * @param left_keys The left key columns, whose rows `left_selection` addresses; it must stay
   * alive for the duration of the call
   * @param left_selection Single-axis selection over the rows of `left_keys`
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the returned indices' device memory.
   *
   * @return A pair of columns [`left_indices`, `right_indices`] that can be used to construct
   * the result of performing an inner join between the selected rows of `left_keys` and the
   * build keys.
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  probe_selected(cudf::table_view const& left_keys,
                 cudf::selection_view const& left_selection,
                 cuda::stream_ref stream   = cudf::get_default_stream(),
                 cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the row indices that can be used to construct the result of performing
   * a left join between two tables. @see cudf::left_join().
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   * @throw cudf::logic_error If `output_size` is provided and does not equal the actual output
   * size.
   *
   * @param left The left table, from which the tuples are probed
   * @param output_size Optional value which allows users to specify the exact output size.
   * Supplying it no longer avoids any work: the output size is always computed internally and
   * the supplied value is only validated against it.  Prefer omitting it; it will be deprecated
   * and removed in a future release.
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the returned table and columns' device
   * memory.
   *
   * @return A pair of columns [`left_indices`, `right_indices`] that can be used to construct
   * the result of performing a left join between two tables with `left` and `right`
   * as the join keys.
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  left_join(cudf::table_view const& left,
            std::optional<std::size_t> output_size = {},
            cuda::stream_ref stream                = cudf::get_default_stream(),
            cudf::memory_resources mr              = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the row indices that can be used to construct the result of performing
   * a full join between two tables. @see cudf::full_join().
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   * @throw cudf::logic_error If `output_size` is provided and does not equal the actual output
   * size.
   *
   * @param left The left table, from which the tuples are probed
   * @param output_size Optional value which allows users to specify the exact output size.
   * Supplying it no longer avoids any work: the output size is always computed internally and
   * the supplied value is only validated against it.  Prefer omitting it; it will be deprecated
   * and removed in a future release.
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the returned table and columns' device
   * memory.
   *
   * @return A pair of columns [`left_indices`, `right_indices`] that can be used to construct
   * the result of performing a full join between two tables with `left` and `right`
   * as the join keys .
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  full_join(cudf::table_view const& left,
            std::optional<std::size_t> output_size = {},
            cuda::stream_ref stream                = cudf::get_default_stream(),
            cudf::memory_resources mr              = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the exact number of matches (rows) when performing an inner join with the specified
   * left table.
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table, from which the tuples are probed
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   *
   * @return The exact number of output when performing an inner join between two tables with
   * `left` and `right` as the join keys .
   */
  [[nodiscard]] std::size_t inner_join_size(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the exact number of matches (rows) when performing a left join with the specified left
   * table.
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table, from which the tuples are probed
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Memory resources used for temporary allocations
   *
   * @return The exact number of output when performing a left join between two tables with `left`
   * and `right` as the join keys .
   */
  [[nodiscard]] std::size_t left_join_size(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * Returns the exact number of matches (rows) when performing a full join with the specified left
   * table.
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table, from which the tuples are probed
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the intermediate table and columns' device
   * memory.
   *
   * @return The exact number of output when performing a full join between two tables with `left`
   * and `right` as the join keys .
   */
  [[nodiscard]] std::size_t full_join_size(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Returns context information about matches between the left and right tables.
   *
   * This method computes, for each row in the left table, how many matching rows exist in
   * the right table according to inner join semantics, and returns the number of matches through a
   * join_match_context object.
   *
   * This is particularly useful for:
   * - Determining the total size of a potential join result without materializing it
   * - Planning partitioned join operations for large datasets
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table to join with the pre-processed right table
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the result device memory
   *
   * @return A join_match_context holding the per-row match counts and caching the matching
   *         groups that partitioned_inner_join() reuses
   */
  [[nodiscard]] cudf::join_match_context inner_join_match_context(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Returns context information about matches between the left and right tables.
   *
   * This method computes, for each row in the left table, how many matching rows exist in
   * the right table according to left join semantics, and returns the number of matches through a
   * join_match_context object.
   *
   * For left join, every row in the left table will have at least one match (either with a
   * matching row from the right table or with a null placeholder).
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table to join with the pre-processed right table
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the result device memory
   *
   * @return A join_match_context holding the per-row match counts and caching the matching
   *         groups that partitioned_left_join() reuses
   */
  [[nodiscard]] cudf::join_match_context left_join_match_context(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Returns context information about matches between the left and right tables.
   *
   * This method computes, for each row in the left table, how many matching rows exist in
   * the right table according to full join semantics, and returns the number of matches through a
   * join_match_context object.
   *
   * For full join, this includes matches for left table rows, and the result may need to be
   * combined with unmatched rows from the right table to get the complete picture.
   *
   * @throw std::invalid_argument If the input left table has nulls while this hash_join object was
   * not constructed with null check.
   *
   * @param left The left table to join with the pre-processed right table
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the result device memory
   *
   * @return A join_match_context holding the per-row match counts and caching the matching
   *         groups that partitioned_full_join() reuses
   */
  [[nodiscard]] cudf::join_match_context full_join_match_context(
    cudf::table_view const& left,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Performs an inner join on a partition of the probe table.
   *
   * This method executes an inner join between a specific partition of the probe table
   * (defined by the join_partition_context) and the build table. The context must have been
   * previously created by calling inner_join_match_context().
   *
   * The returned left_indices are relative to the original complete probe table, not just the
   * partition, so they can be used directly with the original probe table.
   *
   * @throw std::invalid_argument If `context.left_table_context` is null, has no match counts,
   * or was created by another join object or join kind, or if `[left_start_idx, left_end_idx)`
   * is outside the bounds of the left table.
   *
   * @param context The partition context containing match information and partition bounds
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the join indices' device memory
   *
   * @return A pair of device buffers [`left_indices`, `right_indices`] for this partition
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  partitioned_inner_join(cudf::join_partition_context const& context,
                         cuda::stream_ref stream   = cudf::get_default_stream(),
                         cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Performs a left join on a partition of the probe table.
   *
   * This method executes a left join between a specific partition of the probe table
   * (defined by the join_partition_context) and the build table. The context must have been
   * previously created by calling left_join_match_context().
   *
   * The returned left_indices are relative to the original complete probe table.
   *
   * @throw std::invalid_argument If `context.left_table_context` is null, has no match counts,
   * or was created by another join object or join kind, or if `[left_start_idx, left_end_idx)`
   * is outside the bounds of the left table.
   *
   * @param context The partition context containing match information and partition bounds
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the join indices' device memory
   *
   * @return A pair of device buffers [`left_indices`, `right_indices`] for this partition
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  partitioned_left_join(cudf::join_partition_context const& context,
                        cuda::stream_ref stream   = cudf::get_default_stream(),
                        cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Performs a full join probe on a partition of the probe table.
   *
   * This method executes the probe-side of a full join between a specific partition of the probe
   * table (defined by the join_partition_context) and the build table. The context must have been
   * previously created by calling full_join_match_context().
   *
   * @note This method does NOT include unmatched build rows (the complement).  After all
   * partitions have been processed, pass the collected results to
   * `finalize_partitioned_full_join()` to obtain the complete full join output.
   *
   * The returned left_indices are relative to the original complete probe table.
   *
   * @throw std::invalid_argument If `context.left_table_context` is null, has no match counts,
   * or was created by another join object or join kind, or if `[left_start_idx, left_end_idx)`
   * is outside the bounds of the left table.
   *
   * @param context The partition context containing match information and partition bounds
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the join indices' device memory
   *
   * @return A pair of device buffers [`left_indices`, `right_indices`] for this partition
   */
  [[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                          std::unique_ptr<cuda::device_buffer<size_type>>>
  partitioned_full_join(cudf::join_partition_context const& context,
                        cuda::stream_ref stream   = cudf::get_default_stream(),
                        cudf::memory_resources mr = cudf::get_current_device_resource_ref()) const;

  /**
   * @brief Finalizes a partitioned full join by concatenating all per-partition results
   * and appending the unmatched right rows (the complement).
   *
   * Call this method after calling `partitioned_full_join()` for every partition.  It combines
   * the per-partition indices with the unmatched right row indices (a global property
   * across all partitions) and returns a single `(left_indices, right_indices)` pair equivalent
   * to the output of `full_join()`.
   *
   * @param left_partials Per-partition `left_indices` views produced by `partitioned_full_join()`
   * @param right_partials Per-partition `right_indices` views produced by `partitioned_full_join()`
   * @param left_table_num_rows Total number of rows in the original left table
   * @param right_table_num_rows Total number of rows in the right table
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resource used to allocate the result device memory
   *
   * @return A pair of device buffers [`left_indices`, `right_indices`] representing the full
   *         join output.
   */
  [[nodiscard]] static std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                                 std::unique_ptr<cuda::device_buffer<size_type>>>
  finalize_partitioned_full_join(
    cudf::host_span<cudf::device_span<size_type const> const> left_partials,
    cudf::host_span<cudf::device_span<size_type const> const> right_partials,
    size_type left_table_num_rows,
    size_type right_table_num_rows,
    cuda::stream_ref stream   = cudf::get_default_stream(),
    cudf::memory_resources mr = cudf::get_current_device_resource_ref());

 private:
  std::unique_ptr<impl_type const> _impl;
};

/** @} */  // end of group

}  // namespace CUDF_EXPORT cudf
