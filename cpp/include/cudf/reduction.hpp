/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/encoded_column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/udf.hpp>
#include <cudf/udf_input.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

/**
 * @file
 * @brief APIs for computing reductions and scans over columns.
 */

namespace CUDF_EXPORT cudf {
/**
 * @addtogroup aggregation_reduction
 * @{
 */

/**
 *  @brief Enum to describe scan operation type
 */
enum class scan_type : bool { INCLUSIVE, EXCLUSIVE };

// clang-format off
/**
 * @brief  Computes the reduction of the values in all rows of a column.
 *
 * This function does not detect overflows in reductions except for the `SUM_OVERFLOW`
 * aggregation. When `output_type` does not match the `col.type()`, their values may be promoted to
 * `int64_t` or `double` for computing aggregations and then cast to `output_type` before returning.
 *
 * The `SUM_OVERFLOW` aggregation is a special case that detects integer
 * overflow during summation of signed integer or decimal values and returns a struct
 * containing both the sum result and an overflow flag. On overflow the sum value
 * is unspecified; the boolean flag is the source of truth.
 *
 * Only `min` and `max` ops are supported for reduction of non-arithmetic
 * types (e.g. timestamp or string).
 *
 * Any null values are skipped for the operation.
 * If the reduction fails, the output scalar returns with `%is_valid()==false`.
 *
 * For empty or all-null input, the result is generally an invalid scalar except for specific
 * aggregations where the aggregation has a well-defined output.
 *
 * If the input column is an arithmetic type, the `output_type` can be any arithmetic
 * type. If the input column is a non-arithmetic type (e.g. timestamp or string)
 * the `output_type` must match the `col.type()`. If the reduction type is `any` or
 * `all`, the `output_type` must be type BOOL8.
 *
 * | Aggregation | Output Type | Init Value | Empty Input | Comments |
 * | :---------: | ----------- | :--------: | ----------- | -------- |
 * | SUM/PRODUCT | output_type | yes | NA | Input accumulated into output_type variable |
 * | SUM_OVERFLOW | STRUCT{col.type,BOOL8} | yes | {null,false} | {sum, overflow_flag}, input must be signed integer or decimal |
 * | SUM_OF_SQUARES | output_type | no | NA | Input accumulated into output_type variable |
 * | MIN/MAX | col.type | yes | NA | Supports arithmetic, timestamp, duration, string types only |
 * | ANY/ALL | BOOL8 | yes | True for ALL only | Checks for non-zero elements |
 * | MEAN/VARIANCE/STD | FLOAT32/FLOAT64 | no | NA | output_type must be a float type |
 * | MEDIAN/QUANTILE | output_type | no | NA | Exact value if output_type is FLOAT64. See @ref cudf::quantile |
 * | NUNIQUE | output_type | no | 1 if all-nulls | May process null rows |
 * | NTH_ELEMENT | col.type | no | NA |  |
 * | BITWISE_AGG | col.type | no | NA | Supports only integral types |
 * | HISTOGRAM/MERGE_HISTOGRAM | LIST of col.type | no | empty list returned |  |
 * | COLLECT_LIST/COLLECT_SET | LIST of col.type | no | empty list returned |  |
 * | TDIGEST/MERGE_TDIGEST | STRUCT | no | empty struct returned | tdigest scalar is returned |
 * | HOST_UDF | output_type | yes | NA | Custom UDF could ignore output_type |
 *
 * The NA in the table indicates an output scalar with `%is_valid()==false`
 *
 * @throw std::invalid_argument if reduction is called for non-arithmetic output
 * type and operator other than `min` and `max`.
 * @throw std::invalid_argument if input column data type is not convertible to `output_type`.
 * @throw std::invalid_argument if `min` or `max` reduction is called and the
 * output type does not match the input column data type.
 * @throw std::invalid_argument if `any` or `all` reduction is called and the output type is not BOOL8.
 * @throw std::invalid_argument if `mean`, `var`, or `std` reduction is called and
 * the `output_type` is not floating point.
 * @throw std::invalid_argument if `sum_overflow` reduction is called and the
 * input column type is not a signed integer or decimal, or the `output_type` is not `STRUCT`.
 *
 * @param col Input column view
 * @param agg Aggregation operator applied by the reduction
 * @param output_type The output scalar type
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar with reduce result
 */
std::unique_ptr<scalar> reduce(
  column_view const& col,
  reduce_aggregation const& agg,
  data_type output_type,
  cuda::stream_ref stream      = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());
// clang-format on

/**
 * @brief  Computes the reduction of the values in all rows of a column with an initial value
 *
 * Only `sum`, `product`, `min`, `max`, `any`, `all`, and `sum_overflow` reductions are
 * supported. For `sum_overflow`, the initial value is added to the sum and overflow
 * detection is performed throughout the entire computation.
 *
 * @see cudf::reduce(column_view const&,reduce_aggregation
 * const&,data_type,cuda::stream_ref,cudf::memory_resources) for more details
 *
 * @throw std::invalid_argument if reduction is not `sum`, `product`, `min`, `max`, `any`, `all`,
 * or `sum_overflow` and `init` is specified.
 *
 * @param col Input column view
 * @param agg Aggregation operator applied by the reduction
 * @param output_type The output scalar type
 * @param init The initial value of the reduction
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @returns Output scalar with reduce result
 */
std::unique_ptr<scalar> reduce(column_view const& col,
                               reduce_aggregation const& agg,
                               data_type output_type,
                               std::optional<std::reference_wrapper<scalar const>> init,
                               cuda::stream_ref stream   = cudf::get_default_stream(),
                               cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief  Compute reduction of each segment in the input column
 *
 * This function does not detect overflows in reductions. When `output_type`
 * does not match the `segmented_values.type()`, their values may be promoted to
 * `int64_t` or `double` for computing aggregations and then cast to
 * `output_type` before returning.
 *
 * Null values are treated as identities during reduction.
 *
 * If the segment is empty, the row corresponding to the result of the
 * segment is null.
 *
 * If any index in `offsets` is out of bound of `segmented_values`, the behavior
 * is undefined.
 *
 * If the input column has arithmetic type, `output_type` can be any arithmetic
 * type. If the input column has non-arithmetic type, e.g. timestamp, the same
 * output type must be specified.
 *
 * If input is not empty, the result is always nullable.
 *
 * @throw cudf::logic_error if reduction is called for non-arithmetic output
 * type and operator other than `min` and `max`.
 * @throw cudf::logic_error if input column data type is not convertible to
 * `output_type` type.
 * @throw cudf::logic_error if `min` or `max` reduction is called and the
 * `output_type` does not match the input column data type.
 * @throw cudf::logic_error if `any` or `all` reduction is called and the
 * `output_type` is not BOOL8.
 *
 * @param segmented_values Column view of segmented inputs
 * @param offsets Each segment's offset of `segmented_values`. A list of offsets with size
 * `num_segments + 1`. The size of `i`th segment is `offsets[i+1] - offsets[i]`.
 * @param agg Aggregation operator applied by the reduction
 * @param output_type  The output column type
 * @param null_handling If `INCLUDE`, the reduction is valid if all elements in a segment are valid,
 * otherwise null. If `EXCLUDE`, the reduction is valid if any element in the segment is valid,
 * otherwise null.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @returns Output column with results of segmented reduction
 */
std::unique_ptr<column> segmented_reduce(
  column_view const& segmented_values,
  device_span<size_type const> offsets,
  segmented_reduce_aggregation const& agg,
  data_type output_type,
  null_policy null_handling,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief  Compute reduction of each segment in the input column with an initial value. Only SUM,
 * PRODUCT, MIN, MAX, ANY, and ALL aggregations are supported.
 *
 * @param segmented_values Column view of segmented inputs
 * @param offsets Each segment's offset of `segmented_values`. A list of offsets with size
 * `num_segments + 1`. The size of `i`th segment is `offsets[i+1] - offsets[i]`.
 * @param agg Aggregation operator applied by the reduction
 * @param output_type  The output column type
 * @param null_handling If `INCLUDE`, the reduction is valid if all elements in a segment are valid,
 * otherwise null. If `EXCLUDE`, the reduction is valid if any element in the segment is valid,
 * otherwise null.
 * @param init The initial value of the reduction
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned scalar's device memory
 * @returns Output column with results of segmented reduction.
 */
std::unique_ptr<column> segmented_reduce(
  column_view const& segmented_values,
  device_span<size_type const> offsets,
  segmented_reduce_aggregation const& agg,
  data_type output_type,
  null_policy null_handling,
  std::optional<std::reference_wrapper<scalar const>> init,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief  Computes the scan of a column.
 *
 * The null values are skipped for the operation, and if an input element
 * at `i` is null, then the output element at `i` will also be null.
 *
 * The COUNT_ALL and COUNT_VALID aggregations support any input type and produce a
 * `size_type` column. For an inclusive scan, the output element at `i` is the number of
 * (valid) rows in `[0, i]`; for an exclusive scan it is the number of (valid) rows in `[0, i)`.
 *
 * @throws cudf::logic_error if column datatype is not numeric type.
 *
 * @param[in] input The input column view for the scan
 * @param[in] agg unique_ptr to aggregation operator applied by the scan
 * @param[in] inclusive The flag for applying an inclusive scan if scan_type::INCLUSIVE, an
 * exclusive scan if scan_type::EXCLUSIVE.
 * @param[in] null_handling Exclude null values when computing the result if null_policy::EXCLUDE.
 * Include nulls if null_policy::INCLUDE. Any operation with a null results in a null.
 * @param[in] stream CUDA stream used for device memory operations and kernel launches
 * @param[in] mr Device memory resource used to allocate the returned scalar's device memory
 * @returns Scanned output column
 */
std::unique_ptr<column> scan(column_view const& input,
                             scan_aggregation const& agg,
                             scan_type inclusive,
                             null_policy null_handling = null_policy::EXCLUDE,
                             cuda::stream_ref stream   = cudf::get_default_stream(),
                             cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Determines the minimum and maximum values of a column.
 *
 * Floating-point values follow the IEEE 754-2019 `minimum` and `maximum` operations: both results
 * are NaN if any value is NaN, and -0.0 is less than +0.0. The sign and payload of a NaN result
 * are not specified and may differ from those of the input NaNs.
 *
 * @param col column to compute minmax
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return A std::pair of scalars with the first scalar being the minimum value and the second
 * scalar being the maximum value of the input column.
 */
std::pair<std::unique_ptr<scalar>, std::unique_ptr<scalar>> minmax(
  column_view const& col,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Reduction namespace
 */
namespace reduction {
/**
 * @brief Indicate if a reduction is supported for a source datatype.
 *
 * @param source The source data type.
 * @param kind The reduction aggregation.
 * @returns true if the reduction is supported.
 */
bool is_valid_aggregation(data_type source, aggregation::Kind kind);
}  // namespace reduction

/// @brief Inputs accepted by user-defined reductions.
using reduce_input = udf_input;

/**
 * @brief Device callbacks that define a user-defined reduction.
 *
 * Each callback returns a `cudf::errc` and takes the parameters below. An ellipsis stands for one
 * parameter per field, in the order the fields are given.
 *
 * | Callback | Parameters |
 * |----------|------------|
 * | init | state pointers... |
 * | filter | bool* selected, filter input values... |
 * | update | state pointers..., input values... |
 * | merge | destination state pointers..., source state values... |
 * | finalize | output pointers..., state values... |
 *
 * The `init` callback must set every state field to the identity of the reduction, even when it
 * returns an error. The `update` and `merge` callbacks must be associative and commutative, because
 * rows and partial states are combined in an unspecified order.
 *
 * The `filter` callback selects the rows passed to `update`. When it is empty, every row is
 * selected and no filter inputs may be given. A row is skipped when the filter returns an error or
 * does not select it.
 *
 * An error does not stop later callbacks, so callbacks must always leave the state valid. The error
 * is thrown after the reduction completes, with the row index for filter and update errors.
 *
 * Dictionary inputs pass their key values, and string inputs pass `cudf::string_view`. Scalars and
 * user data are passed to every row. A `row_index` pseudo-input supplies its logical row as a
 * non-nullable `size_type` argument in the input order. The row count comes from the first column
 * in `inputs`, or else from the first column in `filter_inputs`. With no column inputs, there are
 * no rows and the result is the identity state.
 *
 * State and output types must be fixed-width or strings. String state and outputs are views of
 * device memory that the caller or the callbacks own, and that memory must stay alive until the
 * work on `stream` completes.
 *
 * With `null_aware::YES`, inputs, state and outputs are passed as `cuda::std::optional<T>`, and an
 * empty optional is a null. Row indices, user data and `selected` are never optional. With
 * `null_aware::NO`, values are passed as plain types, rows with a null input are skipped, and the
 * outputs have no null mask.
 *
 * Callbacks are linked by symbol name only, so a callback whose signature does not match the
 * parameters above causes undefined behavior.
 */
struct reduce_udf {
  lto_fragments fragments{};                  ///< Fragments that define the callbacks
  std::string_view init{};                    ///< Symbol that initializes the state
  std::string_view update{};                  ///< Symbol that adds a row to the state
  std::string_view merge{};                   ///< Symbol that merges two states
  std::string_view finalize{};                ///< Symbol that writes the outputs from the state
  std::string_view filter{};                  ///< Optional symbol that selects rows
  null_aware is_null_aware = null_aware::NO;  ///< Whether values are passed as optionals
};

/**
 * @brief Reduces the input rows to a single-row table with one column per output type.
 *
 * @throws std::invalid_argument if input lengths differ, a type is unsupported, or filter inputs
 * are given without a filter
 * @throws cudf::evaluation_error if a callback returns an error
 * @param udf Callbacks that define the reduction
 * @param inputs Inputs passed to `update`
 * @param state_types Types of the state fields
 * @param outputs Types of the output columns
 * @param filter_inputs Inputs passed to `filter`
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used to allocate the returned columns and temporary memory
 * @return A single-row table with columns in output type order
 */
std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::span<reduce_input const> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> outputs,
                              std::span<reduce_input const> filter_inputs = {},
                              cuda::stream_ref stream   = cudf::get_default_stream(),
                              cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Reduces encoded inputs using scalar (TileDim 1) decoding.
 *
 * All inputs, including broadcasts, must have the same logical row count. Physical broadcast
 * storage contains one value. The existing cuDF row limit and reduction callback contract apply.
 *
 * @throws std::invalid_argument if an input codec does not support TileDim 1
 * @param udf Reduction callbacks
 * @param inputs Inputs passed to `update`
 * @param state_types State field types
 * @param outputs Output column types
 * @param filter_inputs Inputs passed to `filter`
 * @param stream Execution stream
 * @param mr Output and temporary memory resources
 * @return A single-row table
 */
std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::span<encoded_column_view const> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> outputs,
                              std::span<encoded_column_view const> filter_inputs = {},
                              cuda::stream_ref stream = cudf::get_default_stream(),
                              memory_resources mr     = cudf::get_current_device_resource_ref());

// Preserve calls with an empty braced input list.
std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::initializer_list<reduce_input> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> outputs,
                              std::span<reduce_input const> filter_inputs = {},
                              cuda::stream_ref stream = cudf::get_default_stream(),
                              memory_resources mr     = cudf::get_current_device_resource_ref());

/**
 * @brief Reduces each segment to a row in a table with one column per output type.
 *
 * Segment `i` covers positions from `offsets[i]` up to the exclusive end `offsets[i + 1]`.
 * The nonempty `row_indices` array lists the original input rows in segment order.
 * At each position `p`, `row_indices[p]` selects the input row to reduce. Row numbers may
 * be unsorted or repeated.
 *
 * Offsets must contain at least one entry. They must be nonnegative, nondecreasing, and within
 * `row_indices.size()`. The first offset may be nonzero, and the last may be smaller than
 * `row_indices.size()`. Each referenced row number must be nonnegative and within the input
 * column bounds when columns are present.
 *
 * The returned table has `offsets.size() - 1` rows, even when no output types are requested.
 * Row `i` holds the result for segment `i`. Equal consecutive offsets define an empty segment.
 * A single offset defines zero segments and returns one empty column of each requested output
 * type. Empty segments and segments whose rows are all filtered out finalize the initial state.
 *
 * A `row_index` pseudo-input in `inputs` or `filter_inputs` supplies the original input row
 * number as a non-nullable `cudf::size_type`. Errors from filter and update callbacks report
 * that same row number. Init, merge, and finalize use the signatures described in @ref reduce.
 * Broadcast scalars, user data, and other callback requirements also follow @ref reduce.
 *
 * @throws std::invalid_argument for mismatched lengths, unsupported state/output types,
 * empty row indices, empty/oversized offsets, or a negative maximum-length hint
 * @throws cudf::evaluation_error for callback failures
 * @param udf Compiled fragments and callback symbols
 * @param inputs Inputs in callback order
 * @param offsets Segment start positions and the exclusive end of the last segment
 * @param row_indices Nonempty device array of original input row numbers in segment order
 * @param state_types State fields in callback order
 * @param outputs Returned types in finalization order
 * @param filter_inputs Inputs for the filter callback
 * @param max_segment_size Upper bound on every segment length, or std::nullopt when unknown
 * @param stream Execution stream
 * @param mr Output and temporary memory resources
 * @return A table with columns in output type order and rows in segment order
 */
std::unique_ptr<table> segmented_reduce(
  reduce_udf const& udf,
  std::span<reduce_input const> inputs,
  device_span<size_type const> offsets,
  device_span<size_type const> row_indices,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<reduce_input const> filter_inputs = {},
  std::optional<size_type> max_segment_size   = std::nullopt,
  cuda::stream_ref stream                     = cudf::get_default_stream(),
  cudf::memory_resources mr                   = cudf::get_current_device_resource_ref());

std::unique_ptr<table> segmented_reduce(
  reduce_udf const& udf,
  std::span<encoded_column_view const> inputs,
  device_span<size_type const> offsets,
  device_span<size_type const> row_indices,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<encoded_column_view const> filter_inputs = {},
  std::optional<size_type> max_segment_size          = std::nullopt,
  cuda::stream_ref stream                            = cudf::get_default_stream(),
  cudf::memory_resources mr                          = cudf::get_current_device_resource_ref());

std::unique_ptr<table> segmented_reduce(
  reduce_udf const& udf,
  std::initializer_list<reduce_input> inputs,
  device_span<size_type const> offsets,
  device_span<size_type const> row_indices,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<reduce_input const> filter_inputs = {},
  std::optional<size_type> max_segment_size   = std::nullopt,
  cuda::stream_ref stream                     = cudf::get_default_stream(),
  cudf::memory_resources mr                   = cudf::get_current_device_resource_ref());

/**
 * @brief Reduces rows with equal tuples of integer or boolean keys.
 *
 * Output rows cover the Cartesian product of the inclusive key ranges in lexicographic order,
 * with the last key varying fastest. Missing combinations and groups whose rows are all filtered
 * out finalize the initial state. Pass a one-column table for a single key. Empty input produces
 * zero rows.
 *
 * Small key ranges and states may be reduced by mapping the key tuple to a group inside the
 * reduction kernel. The bounds can represent all signed and unsigned 64-bit keys.
 * Boolean bounds use `0` for `false` and `1` for `true`.
 *
 * A `row_index` pseudo-input supplies the original input row. See @ref reduce for the callback
 * contracts.
 *
 * @pre Each bound must equal the corresponding key column's minimum or maximum when the input
 * is nonempty. A mismatch results in undefined behavior.
 * @throws std::invalid_argument if the inputs or bounds are invalid or the total key range
 * requires more rows than `size_type` can represent
 * @throws cudf::evaluation_error for callback failures
 * @param udf Compiled fragments and callback symbols
 * @param inputs Inputs in callback order
 * @param keys One or more columns of non-nullable integer or boolean keys
 * @param min_keys Exact minimum of each key column
 * @param max_keys Exact maximum of each key column
 * @param state_types State fields in callback order
 * @param outputs Returned types in finalization order
 * @param filter_inputs Inputs for the filter callback
 * @param max_segment_size Upper bound on every group size, or std::nullopt when unknown
 * @param stream Execution stream
 * @param mr Output and temporary memory resources
 * @return A table with columns in output type order and rows in lexicographic key order
 */
std::unique_ptr<table> reduce_by_key(
  reduce_udf const& udf,
  std::span<reduce_input const> inputs,
  table_view const& keys,
  std::span<__int128_t const> min_keys,
  std::span<__int128_t const> max_keys,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<reduce_input const> filter_inputs = {},
  std::optional<size_type> max_segment_size   = std::nullopt,
  cuda::stream_ref stream                     = cudf::get_default_stream(),
  cudf::memory_resources mr                   = cudf::get_current_device_resource_ref());

std::unique_ptr<table> reduce_by_key(
  reduce_udf const& udf,
  std::span<encoded_column_view const> inputs,
  table_view const& keys,
  std::span<__int128_t const> min_keys,
  std::span<__int128_t const> max_keys,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<encoded_column_view const> filter_inputs = {},
  std::optional<size_type> max_segment_size          = std::nullopt,
  cuda::stream_ref stream                            = cudf::get_default_stream(),
  cudf::memory_resources mr                          = cudf::get_current_device_resource_ref());

std::unique_ptr<table> reduce_by_key(
  reduce_udf const& udf,
  std::initializer_list<reduce_input> inputs,
  table_view const& keys,
  std::span<__int128_t const> min_keys,
  std::span<__int128_t const> max_keys,
  std::span<data_type const> state_types,
  std::span<data_type const> outputs,
  std::span<reduce_input const> filter_inputs = {},
  std::optional<size_type> max_segment_size   = std::nullopt,
  cuda::stream_ref stream                     = cudf::get_default_stream(),
  cudf::memory_resources mr                   = cudf::get_current_device_resource_ref());

/** @} */  // end of group

}  // namespace CUDF_EXPORT cudf
