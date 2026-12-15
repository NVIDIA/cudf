/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "decimal_decode_utils.cuh"
#include "expression_transform_helpers.hpp"
#include "timestamp_utils.cuh"

#include <cudf/ast/detail/expression_transformer.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/std/concepts>
#include <cuda/std/utility>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <numeric>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace cudf::io::parquet::detail {

/// Initial capacity for the chars host vector in host_column
constexpr size_t initial_chars_capacity = 1024;

/// Number of statistics columns per input table column: min, max, all-nulls and has-NaN
auto constexpr stats_cols_per_column = 4;

/**
 * @brief Returns whether any `NaN` is present, or std::nullopt if `nan_count` is absent or negative
 */
[[nodiscard]] std::optional<bool> has_nans(std::optional<int64_t> nan_count);

/**
 * @brief Checks whether a column chunk is INT96 without `INT96_TIMESTAMP_ORDER`
 *
 * @param metadata File metadata
 * @param physical_type Physical type of the column chunk
 * @param leaf_idx Leaf column index
 * @return Whether the column chunk's min/max statistics must be ignored
 */
[[nodiscard]] bool is_unordered_int96(FileMetaData const& metadata,
                                      Type physical_type,
                                      std::size_t leaf_idx);

/**
 * @brief Base utilities for converting and casting stats values
 *
 * Derived classes handle row group or page-level statistics as needed.
 *
 */
class stats_caster_base {
 protected:
  template <cudf::concepts::integral_not_bool T>
  static inline T decode_fixed_width_decimal(uint8_t const* stats_val, size_t stats_size)
  {
    // Decimal statistics with physical BYTE_ARRAY or FIXED_LEN_BYTE_ARRAY are stored as
    // signed two's-complement values using big-endian byte order. Sign extend if the physical
    // width is smaller than the cudf storage width, or keep the low bytes to narrow.

    CUDF_EXPECTS(cudf::is_signed<T>(),
                 "FLBA/BYTE_ARRAY decimals must have signed representation types");
    CUDF_EXPECTS(stats_size > 0, "Parquet reader encountered an empty decimal statistics vector");

    return decode_big_endian_decimal<T>(stats_val, static_cast<int32_t>(stats_size));
  }

  template <typename T>
  static inline T decode_fixed_width_value(uint8_t const* stats_val, size_t stats_size)
    requires(cudf::concepts::integral_not_bool<T> or cudf::concepts::chrono<T>)
  {
    CUDF_EXPECTS(stats_size == sizeof(T),
                 "Parquet reader encountered a mismatch in size of statistics vector and the cudf "
                 "storage type");
    auto value = T{};
    std::memcpy(&value, stats_val, std::min(stats_size, sizeof(T)));
    return value;
  }

  /// Decodes an INT96 statistics value into nanoseconds of the day and Julian day
  static inline cuda::std::pair<int64_t, int32_t> decode_int96_value(uint8_t const* stats_val,
                                                                     size_t stats_size)
  {
    CUDF_EXPECTS(stats_size == static_cast<size_t>(int96_size),
                 "Parquet reader encountered an invalid INT96 statistics vector size");
    auto nanos = int64_t{};
    auto days  = int32_t{};
    std::memcpy(&nanos, stats_val, sizeof(nanos));
    std::memcpy(&days, stats_val + sizeof(nanos), sizeof(days));
    return {nanos, days};
  }

  /**
   * @brief Checks whether timestamp min/max statistics cannot bound the timestamps of type `T`
   *
   * For INT96, this is the case if either bound is missing, has nanoseconds outside of a day so
   * that it no longer orders like the converted values, or overflows `T` so that its rows would
   * wrap around. For INT64 upscaled by `ts_scale`, it is the case if either bound is missing or
   * overflows, as a single bound does not show that the other values fit. The bounds are taken as
   * spans so that calling this for every page does not copy them.
   */
  template <typename T>
  [[nodiscard]] static bool timestamp_minmax_unusable(Type type,
                                                      int32_t ts_scale,
                                                      std::optional<std::span<uint8_t const>> min,
                                                      std::optional<std::span<uint8_t const>> max)
  {
    if constexpr (cudf::is_timestamp<T>()) {
      if (type == Type::INT64) {
        return std::ranges::any_of(std::array{&min, &max}, [ts_scale](auto const* value) {
          if (not value->has_value()) { return ts_scale > 0; }
          return scale_timestamp(
                   decode_fixed_width_value<int64_t>(value->value().data(), value->value().size()),
                   ts_scale,
                   cudf::io::overflow_policy::THROW)
            .overflow;
        });
      }
      if (type != Type::INT96) { return false; }
      return std::ranges::any_of(std::array{&min, &max}, [](auto const* value) {
        if (not value->has_value()) { return true; }
        auto const [nanos, days] = decode_int96_value(value->value().data(), value->value().size());
        auto const nanos_per_day =
          cuda::std::chrono::duration_cast<cudf::duration_ns>(cudf::duration_D{1}).count();
        return nanos < 0 or nanos >= nanos_per_day or
               not int96_fits_duration<typename T::duration>(nanos, days);
      });
    } else {
      return false;
    }
  }

  /**
   * @brief Computes the parameters to convert the statistics values of a column to `T`
   *
   * @param schema Schema element of the column in a source
   * @return Pair of the timestamp scale and whether values may be truncated to `T`, e.g. decimals
   * read with a narrower `decimal_width`
   */
  template <typename T>
  [[nodiscard]] static inline cuda::std::pair<int32_t, bool> compute_conversion_info(
    SchemaElement const& schema)
  {
    auto const ts_scale = [&] {
      if constexpr (cudf::is_timestamp<T>()) {
        return calc_timestamp_scale(schema.logical_type, static_cast<int32_t>(T::period::den));
      }
      return 0;
    }();
    auto const is_narrowing_column =
      cuda::std::signed_integral<T> and
      is_column_wider_than(schema.type, schema.type_length, sizeof(T));
    return {ts_scale, is_narrowing_column};
  }

  template <typename ToType, typename FromType>
  static inline ToType target_type(FromType value, int32_t ts_scale = 0)
  {
    if constexpr (cudf::is_timestamp<ToType>()) {
      if (ts_scale != 0) { value = apply_ts_scale(value, ts_scale); }
      return static_cast<ToType>(
        typename ToType::duration{static_cast<typename ToType::rep>(value)});
    } else if constexpr (std::is_same_v<ToType, string_view>) {
      return ToType{nullptr, 0};
    } else {
      return static_cast<ToType>(value);
    }
  }

  // uses storage type as T
  template <typename T>
  static inline T convert(uint8_t const* stats_val,
                          size_t stats_size,
                          Type const type,
                          int32_t ts_scale = 0)
    requires(cudf::concepts::dictionary<T> or cudf::concepts::nested<T>)
  {
    CUDF_FAIL("Unsupported type for stats casting");
  }

  template <cudf::concepts::boolean T>
  static inline T convert(uint8_t const* stats_val,
                          size_t stats_size,
                          Type const type,
                          int32_t ts_scale = 0)
  {
    CUDF_EXPECTS(type == Type::BOOLEAN, "Invalid type and stats combination");
    return stats_caster_base::target_type<T>(*reinterpret_cast<bool const*>(stats_val));
  }

  // integral but not boolean, and fixed_point, and chrono.
  template <typename T>
  static inline T convert(uint8_t const* stats_val,
                          size_t stats_size,
                          Type const type,
                          int32_t ts_scale = 0)
    requires(cudf::concepts::integral_not_bool<T> or cudf::concepts::fixed_point<T> or
             cudf::concepts::chrono<T>)
  {
    switch (type) {
      case Type::INT32:
        return stats_caster_base::target_type<T>(
          decode_fixed_width_value<int32_t>(stats_val, stats_size), ts_scale);
      case Type::INT64:
        return stats_caster_base::target_type<T>(
          decode_fixed_width_value<int64_t>(stats_val, stats_size), ts_scale);
      case Type::INT96:  // Deprecated in parquet specification
        if constexpr (cudf::is_timestamp<T>()) {
          auto const [nanos, days] = decode_int96_value(stats_val, stats_size);
          return T{typename T::duration{int96_to_duration<typename T::duration>(nanos, days)}};
        } else {
          CUDF_FAIL("INT96 statistics are only supported for timestamp columns");
        }
      case Type::BYTE_ARRAY: [[fallthrough]];
      case Type::FIXED_LEN_BYTE_ARRAY:
        // Handle chronos, decimals and UUIDs here
        if constexpr (cudf::is_chrono<T>()) {
          // Chrono
          return stats_caster_base::target_type<T>(
            decode_fixed_width_value<typename T::rep>(stats_val, stats_size), ts_scale);
        } else {
          // Decimals (32, 64, 128), 256 bit not yet supported
          if constexpr (cudf::is_fixed_point<T>()) {
            // Using T::rep as raw stats are always decoded as the underlying storage type
            // before conversion
            return stats_caster_base::target_type<T>(
              decode_fixed_width_decimal<typename T::rep>(stats_val, stats_size), ts_scale);
          } else {
            return stats_caster_base::target_type<T>(
              decode_fixed_width_decimal<T>(stats_val, stats_size), ts_scale);
          }
        }
        // TODO(mh): add support for `UUID` (big-endian but no sign extension) here
      default:
        // unsupported type
        CUDF_FAIL("Invalid type and stats combination");
    }
  }

  template <cuda::std::floating_point T>
  static inline T convert(uint8_t const* stats_val,
                          size_t stats_size,
                          Type const type,
                          int32_t ts_scale = 0)
  {
    switch (type) {
      case Type::FLOAT:
        return stats_caster_base::target_type<T>(*reinterpret_cast<float const*>(stats_val));
      case Type::DOUBLE:
        return stats_caster_base::target_type<T>(*reinterpret_cast<double const*>(stats_val));
      default: CUDF_FAIL("Invalid type and stats combination");
    }
  }

  template <cudf::concepts::string_view T>
  static inline T convert(uint8_t const* stats_val,
                          size_t stats_size,
                          Type const type,
                          int32_t ts_scale = 0)
  {
    switch (type) {
      case Type::BYTE_ARRAY: [[fallthrough]];
      case Type::FIXED_LEN_BYTE_ARRAY:
        return string_view(reinterpret_cast<char const*>(stats_val), stats_size);
      default: CUDF_FAIL("Invalid type and stats combination");
    }
  }

  /**
   * @brief Local struct to hold host columns during stats based filtering
   *
   * @tparam T Type of the column
   */
  template <typename T>
  struct host_column {
    // using thrust::host_vector because std::vector<bool> uses bitmap instead of byte per bool.
    cudf::detail::host_vector<T> val;
    cudf::detail::host_vector<char> chars;
    std::vector<bitmask_type> null_mask;
    cudf::size_type null_count = 0;

    host_column(size_type total_row_groups, cuda::stream_ref stream)
      : val{cudf::detail::make_host_vector<T>(total_row_groups, stream)},
        chars{cudf::detail::make_empty_host_vector<char>(initial_chars_capacity, stream)},
        null_mask(cudf::bitmask_allocation_size_words(total_row_groups), ~bitmask_type{0})
    {
    }

    /**
     * @brief Sets the min and max statistics
     *
     * Values truncated to `T` (e.g. decimals read with a narrower `decimal_width`) lose their
     * order, so if the column can truncate, both are nulled unless both are present and fit in `T`
     *
     * @param min Min statistics column
     * @param max Max statistics column
     * @param index Row of the column chunk or page in this column
     * @param min_value Optional binary min value
     * @param max_value Optional binary max value
     * @param is_narrowing_column Whether values may be truncated to `T`
     * @param type Parquet physical type
     * @param ts_scale Timestamp scale
     */
    static inline void set_min_max(host_column& min,
                                   host_column& max,
                                   size_type index,
                                   std::optional<std::span<uint8_t const>> min_value,
                                   std::optional<std::span<uint8_t const>> max_value,
                                   bool is_narrowing_column,
                                   Type const type,
                                   int32_t ts_scale = 0)
    {
      // Truncated values lose their order, so use the stats only if both bounds are present and fit
      auto const value_fits_in_type = [&](auto const& value) {
        if constexpr (cuda::std::signed_integral<T>) {
          return value.has_value() and
                 cuda::std::in_range<T>(convert<__int128_t>(value->data(), value->size(), type));
        }
        return true;
      };

      auto const are_stats_usable = not is_narrowing_column or (value_fits_in_type(min_value) and
                                                                value_fits_in_type(max_value));
      if (are_stats_usable) {
        min.set_index(index, min_value, type, ts_scale);
        max.set_index(index, max_value, type, ts_scale);
      } else {
        min.set_index(index, std::nullopt, type);
        max.set_index(index, std::nullopt, type);
      }
    }

    /**
     * @brief Sets a boolean value, or null if it is std::nullopt
     *
     * @param index Row of the column chunk or page in this column
     * @param value Optional value to set
     */
    void inline set_value(size_type index, std::optional<bool> value)
      requires std::same_as<T, bool>
    {
      if (value.has_value()) {
        val[index] = value.value();
      } else {
        set_index(index, std::nullopt, {});
      }
    }

    /**
     * @brief Sets whether all values are null: true if all are, false if none are, and null if
     * only some are or `null_count` is absent
     *
     * @param index Row of the column chunk or page in this column
     * @param null_count Optional number of nulls
     * @param num_values Number of values
     */
    void inline set_all_null(size_type index, std::optional<int64_t> null_count, int64_t num_values)
      requires std::same_as<T, bool>
    {
      if (not null_count.has_value()) {
        set_value(index, std::nullopt);
      } else if (null_count == 0) {
        val[index] = false;
      } else if (null_count < num_values) {
        set_value(index, std::nullopt);
      } else if (null_count == num_values) {
        val[index] = true;
      } else {
        CUDF_FAIL("Invalid null count");
      }
    }

    /**
     * @brief Copies host strings to device as chars, offsets and sizes buffers
     *
     * @param host_strings Host strings to copy
     * @param host_chars Host chars of strings, taken as a `host_span` to preserve the pinned memory
     * property
     * @param stream CUDA stream used for device memory operations and kernel launches
     * @param mr Memory resources used to allocate the returned device buffers
     * @return Device buffers of the chars, offsets and sizes
     */
    static inline std::tuple<cuda::device_buffer<char>,
                             cuda::device_buffer<size_type>,
                             cuda::device_buffer<size_type>>
    make_strings_children(cudf::host_span<cudf::string_view const> host_strings,
                          cudf::host_span<char const> host_chars,
                          cuda::stream_ref stream,
                          cudf::memory_resources mr)
    {
      auto offsets =
        cudf::detail::make_empty_host_vector<cudf::size_type>(host_strings.size() + 1, stream);
      auto sizes =
        cudf::detail::make_empty_host_vector<cudf::size_type>(host_strings.size(), stream);
      offsets.push_back(0);
      for (auto const& str : host_strings) {
        offsets.push_back(offsets.back() + str.size_bytes());
        sizes.push_back(str.size_bytes());
      }
      auto d_chars = cudf::detail::make_device_buffer_async(host_chars, stream, mr.get_output_mr());
      auto d_offsets = cudf::detail::make_device_buffer_async(offsets, stream, mr.get_output_mr());
      auto d_sizes   = cudf::detail::make_device_buffer_async(sizes, stream, mr);
      stream.sync();  // ensures the vectors are not destroyed before the copy is completed
      return {std::move(d_chars), std::move(d_offsets), std::move(d_sizes)};
    }

    [[nodiscard]] std::unique_ptr<column> inline to_device(cudf::data_type dtype,
                                                           cuda::stream_ref stream,
                                                           cudf::memory_resources mr) const
    {
      if constexpr (std::is_same_v<T, string_view>) {
        auto [d_chars, d_offsets, _] = make_strings_children(val, chars, stream, mr);
        auto null_mask_buffer =
          cudf::create_null_mask(val.size(), cudf::mask_state::UNINITIALIZED, stream, mr);
        CUDF_CUDA_TRY(cudf::detail::memcpy_async(null_mask_buffer.data(),
                                                 null_mask.data(),
                                                 null_mask_buffer.size() * sizeof(bitmask_type),
                                                 stream));
        stream.sync();
        return cudf::make_strings_column(
          val.size(),
          std::make_unique<column>(
            std::move(d_offsets),
            cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
            0),
          std::move(d_chars),
          null_count,
          std::move(null_mask_buffer));
      }
      auto data = cudf::detail::make_device_buffer_async(val, stream, mr.get_output_mr());
      auto null_mask_buffer =
        cudf::create_null_mask(val.size(), cudf::mask_state::UNINITIALIZED, stream, mr);
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(null_mask_buffer.data(),
                                               null_mask.data(),
                                               null_mask_buffer.size() * sizeof(bitmask_type),
                                               stream));
      stream.sync();
      return std::make_unique<column>(
        dtype, val.size(), std::move(data), std::move(null_mask_buffer), null_count);
    }

   private:
    void inline set_index(size_type index,
                          std::optional<std::span<uint8_t const>> binary_value,
                          Type const type,
                          int32_t ts_scale = 0)
    {
      // Helper to set the stat value to null (ignore)
      auto const set_to_null = [&] {
        clear_bit_unsafe(null_mask.data(), index);
        null_count++;
      };

      // Return early if the binary value isn't set
      if (not binary_value.has_value()) {
        set_to_null();
        return;
      }

      // For strings, also insert the characters
      if constexpr (std::is_same_v<T, string_view>) {
        // Create a temporary string view from the binary value
        std::string_view input_value{reinterpret_cast<char const*>(binary_value.value().data()),
                                     binary_value.value().size()};
        // Current offset into the chars vector
        auto const current_chars_offset = chars.size();
        chars.insert(chars.end(), input_value.begin(), input_value.end());
        // Convert to the target type
        val[index] = stats_caster_base::convert<T>(
          reinterpret_cast<uint8_t const*>(chars.data()) + current_chars_offset,
          binary_value.value().size(),
          type);
      } else {
        val[index] = stats_caster_base::convert<T>(
          binary_value.value().data(), binary_value.value().size(), type, ts_scale);
        // Per Parquet spec, a `NaN` stats value must be ignored (set to null)
        if constexpr (cudf::is_floating_point<T>()) {
          if (std::isnan(val[index])) {
            val[index] = T{};  // No non-empty nulls
            set_to_null();
            return;
          }
        }
      }
    }
  };
};

/**
 * @brief Constructs a boolean mask indicating which input columns can participate in statistics
 * (StatsAST) based filtering
 */
class stats_columns_collector final : public parquet_expression_simplifier {
 public:
  stats_columns_collector(ast::expression const& expr,
                          std::span<cudf::data_type const> output_dtypes);

  /**
   * @brief Return a boolean vector indicating which input columns can participate in stats based
   * filtering
   *
   * @return Boolean vector indicating input columns that can participate in stats based filtering
   */
  thrust::host_vector<bool> get_stats_columns_mask() &&;

 protected:
  /**
   * @copydoc parquet_expression_simplifier::simplify_comparison
   */
  [[nodiscard]] simplified_expression_opt simplify_comparison(ast::ast_operator op,
                                                              ast::column_reference const& col_ref,
                                                              ast::literal const& literal) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_unary_op
   */
  [[nodiscard]] simplified_expression_opt simplify_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_negated_unary_op
   */
  [[nodiscard]] simplified_expression_opt simplify_negated_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_negated_comparison
   */
  [[nodiscard]] simplified_expression_opt simplify_negated_comparison(
    ast::ast_operator op,
    ast::column_reference const& col_ref,
    ast::literal const& literal) override;

 private:
  /**
   * @brief Collects the columns referenced by the simplified expression
   *
   * @param simplified_expr Simplified expression whose leaves are column references
   */
  void collect_surviving_predicates(ast::expression const& simplified_expr);

  thrust::host_vector<bool> _columns_mask;
};

/**
 * @brief Converts AST expression to StatsAST for comparing with column statistics
 *
 * This is used in row group filtering based on predicate.
 * statistics min value of a column is referenced by column_index*stats_cols_per_column
 * statistics max value of a column is referenced by column_index*stats_cols_per_column+1
 * statistics all_nulls value of a column is referenced by column_index*stats_cols_per_column+2
 * statistics has_nan value of a column is referenced by column_index*stats_cols_per_column+3
 */
class stats_expression_converter final : public parquet_expression_simplifier {
 public:
  stats_expression_converter(ast::expression const& expr,
                             std::span<cudf::data_type const> output_dtypes);

  /**
   * @brief Returns the AST to apply on column chunk statistics
   *
   * @return The statistics expression, or std::nullopt if no row group can be pruned
   */
  [[nodiscard]] simplified_expression_opt get_stats_expr() const;

 protected:
  /**
   * @copydoc parquet_expression_simplifier::simplify_comparison
   */
  [[nodiscard]] simplified_expression_opt simplify_comparison(ast::ast_operator op,
                                                              ast::column_reference const& col_ref,
                                                              ast::literal const& literal) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_unary_op
   *
   * `IS_NULL` is the only unary operation statistics can evaluate via the all-nulls column.
   */
  [[nodiscard]] simplified_expression_opt simplify_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_negated_unary_op
   *
   * The three-state all-nulls value can be safely negated for `NOT(IS_NULL(col))`.
   */
  [[nodiscard]] simplified_expression_opt simplify_negated_unary_op(
    ast::ast_operator op, ast::column_reference const& col_ref) override;

  /**
   * @copydoc parquet_expression_simplifier::simplify_negated_comparison
   *
   * `NOT(col < val)` is converted to `col >= val` instead of negating `vmin < val`.
   */
  [[nodiscard]] simplified_expression_opt simplify_negated_comparison(
    ast::ast_operator op,
    ast::column_reference const& col_ref,
    ast::literal const& literal) override;

 private:
  /**
   * @brief Returns `not_all_null AND stats_expr` for a column, so that a chunk holding nothing but
   * nulls is pruned by a predicate needing a non-null value to match, rather than kept because its
   * absent min and max leave the comparison null
   *
   * @param col_index Index of the column in the input table
   * @param stats_expr Statistics expression to guard, already pushed onto the tree
   * @return The guarded statistics expression
   */
  [[nodiscard]] ast::expression const& push_non_null_guard(size_type col_index,
                                                           ast::expression const& stats_expr);

  /**
   * @brief Wraps `stats_expr` so that a chunk is kept if a `NaN` may satisfy the comparison
   *
   * Min/max statistics exclude `NaN`s, and the statistics expression compares per IEEE-754. For a
   * floating-point column, this function wraps `stats_expr` as `nan_matches OR stats_expr`, where
   * `nan_matches` depends on the comparison and the NaN semantics, and is built from:
   * - `literal != literal`, which is true only for a `NaN` literal
   * - `has_nan`, which is true if the NaN count is > 0, false if 0, and null if absent, which
   * keeps the chunk
   *
   * Returns `stats_expr` unchanged for other column types. An all-null chunk holds no `NaN`, so
   * the caller's non-null guard around the result still prunes it.
   *
   * @param op Prunable comparison operator
   * @param negated Whether the comparison is the negation of another comparison
   * @param col_index Index of the column in the input table
   * @param literal Literal the column is compared against, already pushed onto the tree
   * @param stats_expr Statistics expression to guard, already pushed onto the tree
   * @return The guarded statistics expression
   */
  [[nodiscard]] ast::expression const& push_nan_guard(ast::ast_operator op,
                                                      bool negated,
                                                      size_type col_index,
                                                      ast::expression const& literal,
                                                      ast::expression const& stats_expr);

  /**
   * @brief Converts a prunable comparison to its statistics expression
   *
   * Returns `not_all_null AND (nan_matches OR stats_expr)`, where `nan_matches` is only included
   * if a `NaN` may satisfy the comparison. For example, with `nan_semantics::UNORDERED`:
   * - `col < 5`      --> `stats_expr = vmin < 5`
   * - `col != 5`     --> `stats_expr = vmin != vmax OR vmax != 5`, with `nan_matches`
   * - `NOT(col < 5)` --> `stats_expr = vmax >= 5` (`op` is `>=`), with `nan_matches`
   *
   * @param op Prunable comparison operator
   * @param col_index Input table column index
   * @param literal_ref Reference to the literal
   * @param negated Whether the comparison is the negation of another comparison
   * @return Converted statistics expression
   */
  [[nodiscard]] ast::expression const& push_comparison(ast::ast_operator op,
                                                       size_type col_index,
                                                       ast::literal const& literal_ref,
                                                       bool negated);

  simplified_expression_opt _stats_expr;
};

}  // namespace cudf::io::parquet::detail
