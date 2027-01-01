/*
 * SPDX-FileCopyrightText: Copyright (c) 2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/udf_input.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <memory>
#include <span>
#include <string_view>
#include <utility>

namespace CUDF_EXPORT cudf {

/**
 * @brief Optional callbacks for a one-shot JIT equijoin.
 *
 * Each callback uses the transform UDF ABI, with one Boolean output. `left_filter` and
 * `right_filter` receive their side's `filter_inputs`. `predicate` receives the left
 * `predicate_inputs` followed by the right `predicate_inputs`. Empty symbols omit that stage.
 * All callbacks share `fragments` and `is_null_aware`.
 *
 * Row filters remove rows before joining. The pair predicate is part of the join condition:
 * a retained left row with no passing pairs produces an unmatched row in a left join.
 * Non-null-aware callbacks are skipped when any of their inputs is null. Null Boolean outputs
 * select nothing. Key null equality is independent of callback null awareness.
 *
 * Callbacks must be deterministic and have no externally observable side effects. Pair predicates
 * may run twice, for sizing and emission. Callback errors throw `cudf::evaluation_error`; their
 * row identifies the left input, except for right-filter errors, which identify the right input.
 */
struct join_udf {
  lto_fragments fragments{};                  ///< Modules defining all callbacks
  std::string_view left_filter{};             ///< Optional left-row filter symbol
  std::string_view right_filter{};            ///< Optional right-row filter symbol
  std::string_view predicate{};               ///< Optional candidate-pair predicate symbol
  null_aware is_null_aware = null_aware::NO;  ///< Whether callback values use optional types
};

/**
 * @brief One logical side of a JIT join, without materializing filtered input columns.
 *
 * Keys must be fixed-width or STRING columns. Nested and dictionary keys are unsupported.
 * Callback columns must have the same row count as `keys`; scalars broadcast. Values may be
 * fixed-width, STRING, user data, or the side's `left_row_index`/`right_row_index` pseudo-input.
 *
 * An empty selection means all rows. Otherwise, bit `i` selects logical row `i` of the supplied
 * key table, and the span must contain at least `ceil(keys.num_rows() / 32)` words. Padding bits
 * are ignored. Selection is applied before the row filter. Returned indices refer to the supplied
 * views, including when their underlying columns are sliced. Input storage must remain alive
 * until execution on the supplied stream completes.
 */
struct join_input {
  table_view keys;                                ///< Equality key columns
  std::span<udf_input const> predicate_inputs{};  ///< Inputs for the pair predicate
  std::span<udf_input const> filter_inputs{};     ///< Inputs for this side's row filter
  device_span<bitmask_type const> selection{};    ///< Optional selection bitmask
};

/**
 * @brief Performs a one-shot JIT inner equijoin using HashCSR and optional fused filters.
 *
 * Key counts and corresponding logical types, including decimal scales, must match. Null key
 * equality follows `compare_nulls`; NaNs compare equal and signed zeros compare equal.
 * Output ordering is unspecified. Output lengths may exceed the cuDF column row limit, while
 * each input table retains that limit.
 *
 * @param udf Optional row and pair callbacks
 * @param left Left/probe input
 * @param right Right/build input
 * @param compare_nulls Whether null key values compare equal
 * @param stream CUDA stream for all work
 * @param mr Output and temporary memory resources
 * @return Left and right row-index buffers, with equal lengths
 * @throws std::invalid_argument for invalid schemas, inputs, selections or callback specifications
 * @throws std::overflow_error if an allocation size is not representable
 * @throws cudf::evaluation_error if a callback fails
 */
[[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                        std::unique_ptr<cuda::device_buffer<size_type>>>
inner_join_jit(join_udf const& udf,
               join_input const& left,
               join_input const& right,
               null_equality compare_nulls = null_equality::EQUAL,
               cuda::stream_ref stream     = get_default_stream(),
               memory_resources mr         = get_current_device_resource_ref());

/**
 * @copydoc inner_join_jit
 * @brief Performs a one-shot JIT left equijoin, using `JoinNoMatch` as the right index for
 * unmatched left rows.
 */
[[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                        std::unique_ptr<cuda::device_buffer<size_type>>>
left_join_jit(join_udf const& udf,
              join_input const& left,
              join_input const& right,
              null_equality compare_nulls = null_equality::EQUAL,
              cuda::stream_ref stream     = get_default_stream(),
              memory_resources mr         = get_current_device_resource_ref());

/**
 * @brief Performs a JIT inner join using direct CSR addressing for bounded integer key tuples.
 *
 * The filter and result contracts are those of `inner_join_jit`. Keys must be integral or Boolean
 * and contain no nulls. `key_bounds` contains inclusive `[min, max]` pairs in key-column order.
 * Bounds must be representable by their key types. Every retained right key must lie within its
 * bounds; violating this precondition is undefined behavior. Left keys outside the bounds do not
 * match. Duplicate keys and absent key combinations are supported.
 *
 * Lookup storage is proportional to the product of the range widths, including absent tuples.
 * This explicit specialization does not infer bounds or fall back to hashing.
 *
 * @param udf Optional row and pair callbacks
 * @param left Left/probe input
 * @param right Right/build input
 * @param key_bounds Inclusive minimum and maximum for each key column
 * @param stream CUDA stream for all work
 * @param mr Output and temporary memory resources
 * @return Left and right row-index buffers
 * @throws std::invalid_argument for invalid inputs, types, or bounds
 * @throws std::overflow_error if the domain or an allocation size is not representable
 * @throws cudf::evaluation_error if a callback fails
 */
[[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                        std::unique_ptr<cuda::device_buffer<size_type>>>
direct_inner_join_jit(join_udf const& udf,
                      join_input const& left,
                      join_input const& right,
                      std::span<__int128_t const> key_bounds,
                      cuda::stream_ref stream = get_default_stream(),
                      memory_resources mr     = get_current_device_resource_ref());

/**
 * @copydoc direct_inner_join_jit
 * @brief Performs a bounded-key JIT left join, retaining unmatched selected left rows.
 */
[[nodiscard]] std::pair<std::unique_ptr<cuda::device_buffer<size_type>>,
                        std::unique_ptr<cuda::device_buffer<size_type>>>
direct_left_join_jit(join_udf const& udf,
                     join_input const& left,
                     join_input const& right,
                     std::span<__int128_t const> key_bounds,
                     cuda::stream_ref stream = get_default_stream(),
                     memory_resources mr     = get_current_device_resource_ref());

}  // namespace CUDF_EXPORT cudf
