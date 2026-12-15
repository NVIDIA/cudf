/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compact_protocol_reader.hpp"
#include "expression_transform_helpers.hpp"
#include "io/utilities/time_utils.hpp"
#include "reader_impl_helpers.hpp"
#include "timestamp_utils.cuh"

#include <cudf/ast/detail/operators.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/detail/cuco_helpers.hpp>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/hashing/detail/xxhash_64.cuh>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/logger.hpp>
#include <cudf/reduction/bloom_filter.cuh>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_checks.hpp>

#include <cuco/bloom_filter_ref.cuh>
#include <cuco/extent.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/bit>
#include <cuda/std/chrono>
#include <cuda/std/climits>
#include <cuda/std/concepts>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/transform.h>
#include <thrust/uninitialized_fill.h>

#include <algorithm>
#include <functional>
#include <future>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <utility>

namespace cudf::io::parquet::detail {
namespace {

/**
 * @brief Policy describing the Apache Arrow Block-Split Bloom Filter, hashing keys with cudf's
 * `XXHash_64` (so that `cudf::string_view` and other cudf types are hashed by content, matching the
 * Apache Parquet/Arrow bloom filter specification).
 *
 * Uses cuco's `bloom_filter_policy` with the Apache Arrow layout: 256-bit blocks (8 x
 * `uint32_t`), 8 fingerprint bits per key, fully horizontal add (Theta=8) and fully vertical
 * contains (Phi=8). This layout is bit-compatible with Apache Arrow, as verified by cuCollections
 * `tests/bloom_filter/arrow_compat_test.cu`.
 *
 * @tparam Key The type of the values to generate a fingerprint for.
 */
template <class Key>
using arrow_filter_policy =
  cudf::arrow_bloom_filter_policy<Key, cudf::hashing::detail::XXHash_64<Key>>;

/**
 * @brief Type hashed into the bloom filter. INT32, INT64, FLOAT and DOUBLE values are hashed as
 * their physical type, while INT96, BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY values are hashed as
 * cudf::string_view.
 */
template <Type physical_type>
constexpr auto bloom_filter_key_type()
{
  if constexpr (physical_type == Type::INT32) {
    return cuda::std::type_identity<int32_t>{};
  } else if constexpr (physical_type == Type::INT64) {
    return cuda::std::type_identity<int64_t>{};
  } else if constexpr (physical_type == Type::FLOAT) {
    return cuda::std::type_identity<float>{};
  } else if constexpr (physical_type == Type::DOUBLE) {
    return cuda::std::type_identity<double>{};
  } else {
    return cuda::std::type_identity<cudf::string_view>{};
  }
}

template <Type physical_type>
using bloom_filter_key = typename decltype(bloom_filter_key_type<physical_type>())::type;

/**
 * @brief Probes a bloom filter for the literal encoded as `physical_type`
 *
 * @tparam Rep Type the literal is stored as
 * @tparam physical_type Parquet physical type of the column
 * @tparam BloomFilter Type of the bloom filter view
 *
 * @param filter Bloom filter view of a column chunk
 * @param literal Literal to probe for
 * @param type_length Byte length of a FIXED_LEN_BYTE_ARRAY column
 * @return Whether the literal may be present in the column chunk
 */
template <typename Rep, Type physical_type, typename BloomFilter>
__device__ bool probe_key(BloomFilter const& filter,
                          ast::generic_scalar_device_view const& literal,
                          int32_t type_length)
{
  // +0.0 and -0.0 compare equal but hash differently, so a zero literal probes both
  if constexpr (physical_type == Type::FLOAT or physical_type == Type::DOUBLE) {
    auto const value = literal.value<Rep>();
    if (value == Rep{0}) { return filter.contains(Rep{0}) or filter.contains(-Rep{0}); }
    return filter.contains(value);
  }

  // INT96 is the nanoseconds since midnight (8 bytes) followed by the Julian day (4 bytes)
  else if constexpr (physical_type == Type::INT96) {
    auto const [time_of_day, julian_day] = duration_to_int96(duration_ns{literal.value<Rep>()});
    char bytes[int96_size];
    cuda::std::memcpy(bytes, &time_of_day, sizeof(time_of_day));
    cuda::std::memcpy(bytes + sizeof(time_of_day), &julian_day, sizeof(julian_day));
    return filter.contains(cudf::string_view{bytes, int96_size});
  }

  // Decimals are big-endian two's complement, sign-extended to the column's `type_length`,
  // so the value is the trailing `type_length` bytes of the byte-swapped 128-bit integer
  else if constexpr (physical_type == Type::FIXED_LEN_BYTE_ARRAY) {
    auto const value = static_cast<__int128_t>(literal.value<Rep>());
    // No stored value can equal a wider literal that does not fit in `type_length` bytes
    auto const magnitude = static_cast<__uint128_t>(value < 0 ? ~value : value);
    if (cuda::std::bit_width(magnitude) >= type_length * CHAR_BIT) { return false; }
    auto const big_endian = cuda::std::byteswap(value);
    auto const bytes      = reinterpret_cast<char const*>(&big_endian);
    return filter.contains(
      cudf::string_view{bytes + sizeof(__int128_t) - type_length, type_length});
  }

  // INT32, INT64 and BYTE_ARRAY
  else {
    using key_type   = typename BloomFilter::key_type;
    auto const value = literal.value<Rep>();
    // No stored value can equal a wider literal that does not fit the physical type
    if constexpr (cuda::std::is_integral_v<key_type> and sizeof(Rep) > sizeof(key_type)) {
      if (not cuda::std::in_range<key_type>(value)) { return false; }
    }
    return filter.contains(static_cast<key_type>(value));
  }
}

/**
 * @brief Converts bloom filter membership results (for each column chunk) to a device column.
 *
 */
struct bloom_filter_caster {
  cudf::device_span<cudf::device_span<cuda::std::byte const> const> bloom_filter_spans;
  std::span<Type const> parquet_types;
  std::span<int32_t const> parquet_type_lengths;
  std::size_t total_row_groups;
  std::size_t num_equality_columns;

  /**
   * @brief Queries the bloom filter of each row group for the literal encoded as `physical_type`
   *
   * @tparam Rep Type the literal is stored as
   * @tparam physical_type Parquet physical type of the column
   */
  template <typename Rep, Type physical_type>
  std::unique_ptr<cudf::column> query_bloom_filter(cudf::size_type equality_col_idx,
                                                   ast::generic_scalar_device_view literal,
                                                   cuda::stream_ref stream,
                                                   cudf::memory_resources mr) const
  {
    using key_type = bloom_filter_key<physical_type>;

    using policy_type       = arrow_filter_policy<key_type>;
    using bloom_filter_type = cuco::
      bloom_filter_ref<key_type, cuco::extent<std::size_t>, cuco::thread_scope_thread, policy_type>;
    using filter_block_type = typename bloom_filter_type::filter_block_type;
    using word_type         = typename policy_type::word_type;

    auto results =
      cuda::device_buffer<bool>{stream, mr.get_output_mr(), total_row_groups, cuda::no_init};

    // Filter properties
    auto constexpr bytes_per_block = sizeof(word_type) * policy_type::words_per_block;

    // Query literal in bloom filters from each column chunk (row group).
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<std::size_t>{0},
                      cuda::counting_iterator{total_row_groups},
                      results.begin(),
                      [filter_span          = bloom_filter_spans.data(),
                       literal              = literal,
                       type_length          = parquet_type_lengths[equality_col_idx],
                       col_idx              = equality_col_idx,
                       num_equality_columns = num_equality_columns] __device__(auto row_group_idx) {
                        // Filter bitset buffer index
                        auto const filter_idx  = col_idx + (num_equality_columns * row_group_idx);
                        auto const filter_size = filter_span[filter_idx].size();

                        // If no bloom filter, then fill in `true` as membership cannot be
                        // determined
                        if (filter_size == 0) { return true; }

                        // Number of filter blocks
                        auto const num_filter_blocks = filter_size / bytes_per_block;

                        // Create a bloom filter view. `const_cast` is needed because bloom filter
                        // view expects a mutable view.
                        bloom_filter_type filter{
                          reinterpret_cast<filter_block_type*>(
                            const_cast<cuda::std::byte*>(filter_span[filter_idx].data())),
                          num_filter_blocks,
                          {},   // Thread scope as the same literal is being searched across
                                // different bitsets per thread
                          {}};  // Arrow policy with XXHash_64 seeded
                                // with 0 for Arrow compatibility

                        return probe_key<Rep, physical_type>(filter, literal, type_length);
                      });

    return std::make_unique<cudf::column>(
      std::move(results), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr), 0);
  }

  // Booleans and compound types are not supported
  template <typename T>
  std::unique_ptr<cudf::column> operator()(cudf::size_type,
                                           cudf::data_type,
                                           ast::literal const* const,
                                           cuda::stream_ref,
                                           cudf::memory_resources) const
  {
    CUDF_UNREACHABLE("Bloom filters cannot be queried for boolean or compound types");
  }

  // BYTE_ARRAYS are probed as their bytes
  template <cudf::concepts::string_view T>
  std::unique_ptr<cudf::column> operator()(cudf::size_type equality_col_idx,
                                           cudf::data_type,
                                           ast::literal const* const literal,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr) const
  {
    return query_bloom_filter<T, Type::BYTE_ARRAY>(
      equality_col_idx, literal->get_value(), stream, mr);
  }

  // Floating point types are probed as their physical type
  template <cuda::std::floating_point T>
  std::unique_ptr<cudf::column> operator()(cudf::size_type equality_col_idx,
                                           cudf::data_type,
                                           ast::literal const* const literal,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr) const
  {
    constexpr auto physical_type = cuda::std::is_same_v<T, float> ? Type::FLOAT : Type::DOUBLE;
    return query_bloom_filter<T, physical_type>(equality_col_idx, literal->get_value(), stream, mr);
  }

  // Integers, decimal storage types and chrono types are probed as their physical type
  template <typename T>
    requires(cudf::concepts::integral_not_bool<T> or cudf::concepts::chrono<T>)
  std::unique_ptr<cudf::column> operator()(cudf::size_type equality_col_idx,
                                           cudf::data_type dtype,
                                           ast::literal const* const literal,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr) const
  {
    using rep_type = typename cuda::std::
      conditional_t<cudf::is_chrono<T>(), T, cuda::std::chrono::duration<T>>::rep;

    auto const physical_type = parquet_types[equality_col_idx];
    auto const d_literal     = literal->get_value();

    // INT32 also stores 8 and 16-bit integers, TIME(MILLIS) which is read as a 64-bit duration and
    // decimals read with a wider `decimal_width`
    if constexpr (sizeof(rep_type) <= sizeof(int32_t) or cudf::is_duration<T>() or
                  cuda::std::signed_integral<T>) {
      if (physical_type == Type::INT32 and
          (sizeof(rep_type) <= sizeof(int32_t) or cudf::is_duration<T>() or
           cudf::is_fixed_point(dtype))) {
        return query_bloom_filter<rep_type, Type::INT32>(equality_col_idx, d_literal, stream, mr);
      }
    }
    // INT64 also stores decimals read with a wider `decimal_width`
    if constexpr (sizeof(rep_type) >= sizeof(int64_t)) {
      if (physical_type == Type::INT64) {
        return query_bloom_filter<rep_type, Type::INT64>(equality_col_idx, d_literal, stream, mr);
      }
    }
    // INT96 values have nanosecond precision, so a coarser literal cannot be encoded as one
    if constexpr (cuda::std::is_same_v<T, cudf::timestamp_ns>) {
      if (physical_type == Type::INT96) {
        return query_bloom_filter<rep_type, Type::INT96>(equality_col_idx, d_literal, stream, mr);
      }
    }
    // Decimals are probed as their storage type
    if constexpr (cuda::std::is_same_v<T, cudf::device_storage_type_t<numeric::decimal32>> or
                  cuda::std::is_same_v<T, cudf::device_storage_type_t<numeric::decimal64>> or
                  cuda::std::is_same_v<T, cudf::device_storage_type_t<numeric::decimal128>>) {
      if (cudf::is_fixed_point(dtype) and physical_type == Type::FIXED_LEN_BYTE_ARRAY) {
        auto const type_len = parquet_type_lengths[equality_col_idx];
        CUDF_EXPECTS(type_len > 0 and cuda::std::cmp_less_equal(
                                        type_len, static_cast<int32_t>(sizeof(__int128_t))),
                     "Invalid type length for decimal type",
                     std::invalid_argument);
        return query_bloom_filter<T, Type::FIXED_LEN_BYTE_ARRAY>(
          equality_col_idx, d_literal, stream, mr);
      }
    }

    // Decimals stored as BYTE_ARRAY and INT96 read as a coarser timestamp cannot be queried
    auto true_scalar = cudf::numeric_scalar<bool>(true, true, stream, mr.as_temporary());
    return cudf::make_column_from_scalar(true_scalar, total_row_groups, stream, mr);
  }
};

/**
 * @brief Whether a bloom filter can be queried for a `col op lit` predicate
 *
 * @throws cudf::logic_error if the column and literal types mismatch
 *
 * @param op Comparison operator
 * @param col_idx Output column index
 * @param literal Literal compared against the column
 * @param output_dtypes Output data types of columns
 * @param bloom_hash_mismatch_mask Boolean span indicating if an output column cannot use bloom
 * filters
 * @return Whether the bloom filter can be queried
 */
[[nodiscard]] bool is_bloom_filterable(ast::ast_operator op,
                                       cudf::size_type col_idx,
                                       ast::literal const& literal,
                                       std::span<cudf::data_type const> output_dtypes,
                                       std::span<bool const> bloom_hash_mismatch_mask)
{
  // A bloom filter only answers "value may be present", so only equality can be evaluated
  if (op != ast::ast_operator::EQUAL) { return false; }

  // A timestamp literal of another precision, or a narrowed decimal literal, may not match the
  // values hashed into the bloom filters
  if (not bloom_hash_mismatch_mask.empty() and bloom_hash_mismatch_mask[col_idx]) { return false; }

  return is_membership_queryable(output_dtypes[col_idx], literal);
}

/**
 * @brief Converts AST expression to bloom filter membership (BloomfilterAST) expression.
 * This is used in row group filtering based on equality predicate.
 */
class bloom_filter_expression_converter final : public parquet_expression_simplifier {
 public:
  bloom_filter_expression_converter(ast::expression const& expr,
                                    std::span<cudf::data_type const> output_dtypes,
                                    std::span<std::vector<ast::literal*> const> equality_literals,
                                    std::span<std::vector<ast::ast_operator> const> operators)
    : parquet_expression_simplifier{output_dtypes},
      _equality_literals{equality_literals},
      _operators{operators}
  {
    // Compute and store columns literals offsets
    _col_literals_offsets.reserve(static_cast<cudf::size_type>(_output_dtypes.size()) + 1);
    _col_literals_offsets.emplace_back(0);

    std::transform(equality_literals.begin(),
                   equality_literals.end(),
                   std::back_inserter(_col_literals_offsets),
                   [&](auto const& col_literal_map) {
                     return _col_literals_offsets.back() +
                            static_cast<cudf::size_type>(col_literal_map.size());
                   });

    _bloom_filter_expr = simplify_expr(expr);
  }

  /**
   * @brief Returns the AST to apply on bloom filter membership
   *
   * @return The membership expression, or std::nullopt if no row group can be pruned
   */
  [[nodiscard]] simplified_expression_opt get_bloom_filter_expr() const
  {
    return _bloom_filter_expr;
  }

 protected:
  /**
   * @copydoc parquet_expression_simplifier::simplify_comparison
   *
   * A bloom filter answers only "might this value be present", so equality is the one comparison
   * it can evaluate. Every other node relaxes via the base class defaults, including `NOT`, whose
   * membership answer cannot be complemented: `¬(some row is 5)` means "no row is 5", not "some
   * row is not 5".
   */
  [[nodiscard]] simplified_expression_opt simplify_comparison(ast::ast_operator op,
                                                              ast::column_reference const& col_ref,
                                                              ast::literal const& literal) override
  {
    using cudf::ast::ast_operator;

    auto const col_idx             = col_ref.get_column_index();
    auto const& equality_literals  = _equality_literals[col_idx];
    auto const& equality_operators = _operators[col_idx];
    auto const literal_indices     = std::views::iota(std::size_t{0}, equality_literals.size());

    // A literal may be shared by multiple comparisons, so the operator must match as well
    auto const literal_iter = std::ranges::find_if(literal_indices, [&](auto idx) {
      return equality_literals[idx] == &literal and equality_operators[idx] == op;
    });

    // Unsupported comparisons and those in discarded OR branches were not collected
    if (literal_iter == literal_indices.end()) { return std::nullopt; }

    auto const col_literal_offset =
      _col_literals_offsets[col_idx] + static_cast<cudf::size_type>(*literal_iter);
    auto const& value = _tree.push(ast::column_reference{col_literal_offset});
    return push_nan_equality_guard(
      col_ref, literal, _tree.push(ast::operation{ast_operator::IDENTITY, value}));
  }

 private:
  std::vector<cudf::size_type> _col_literals_offsets;
  std::span<std::vector<ast::literal*> const> _equality_literals;
  std::span<std::vector<ast::ast_operator> const> _operators;
  simplified_expression_opt _bloom_filter_expr;
};

}  // namespace

std::optional<std::pair<int64_t, std::size_t>> parse_bloom_filter_header(
  host_span<uint8_t const> bytes)
{
  using policy_type              = arrow_filter_policy<cuda::std::byte>;
  using word_type                = typename policy_type::word_type;
  auto constexpr bytes_per_block = sizeof(word_type) * policy_type::words_per_block;

  // Deserialize the bloom filter header from the front of the buffer
  BloomFilterHeader header;
  CompactProtocolReader cp{bytes.data(), bytes.size()};
  cp.read(&header);

  // Check if the bloom filter header is valid
  auto const is_header_valid =
    (header.num_bytes % bytes_per_block) == 0 and
    header.compression.compression == BloomFilterCompression::UNCOMPRESSED and
    header.algorithm.algorithm == BloomFilterAlgorithm::SPLIT_BLOCK and
    header.hash.hash == BloomFilterHash::XXHASH;
  if (not is_header_valid) { return std::nullopt; }

  return std::pair{static_cast<int64_t>(cp.bytecount()),
                   static_cast<std::size_t>(header.num_bytes)};
}

std::pair<std::vector<cuda::device_buffer<uint8_t>>,
          std::vector<cudf::device_span<cuda::std::byte const>>>
aggregate_reader_metadata::read_bloom_filters(
  std::span<std::unique_ptr<datasource> const> sources,
  std::span<std::vector<size_type> const> row_group_indices,
  std::span<int const> column_schemas,
  size_type total_row_groups,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  // Descriptors for all the chunks that make up the selected columns
  auto const num_input_columns = column_schemas.size();
  auto const num_chunks        = total_row_groups * num_input_columns;

  // Flag to check if we have at least one valid bloom filter offset
  auto have_bloom_filters = false;
  // Speculatively read when a bloom filter's length is absent, enough to cover the header (and
  // often the whole bitset).
  auto constexpr speculative_read_size = int64_t{256};
  // Build complete bloom filter byte ranges (header + bitset) for every column chunk
  std::vector<std::vector<cudf::io::text::byte_range_info>> bloom_filter_byte_ranges_per_source(
    row_group_indices.size());
  // For all data sources
  std::for_each(
    cuda::counting_iterator<std::size_t>{0},
    cuda::counting_iterator{row_group_indices.size()},
    [&](auto const src_index) {
      auto const& rg_indices = row_group_indices[src_index];
      auto& source_ranges    = bloom_filter_byte_ranges_per_source[src_index];
      auto const source_size = static_cast<int64_t>(sources[src_index]->size());
      source_ranges.reserve(rg_indices.size() * num_input_columns);
      // For all row groups in the source
      std::for_each(rg_indices.cbegin(), rg_indices.cend(), [&](auto const rg_index) {
        // For all column chunks in the row group
        std::for_each(column_schemas.begin(), column_schemas.end(), [&](auto const schema_idx) {
          auto const& col_meta = get_column_metadata(rg_index, src_index, schema_idx);
          if (col_meta.bloom_filter_offset.has_value()) {
            have_bloom_filters = true;
            auto const offset  = col_meta.bloom_filter_offset.value();
            CUDF_EXPECTS(offset >= 0 and offset < source_size,
                         "Bloom filter offset is out of datasource bounds");
            // Length absent: speculatively read enough to recover the header, clamped at EOF
            auto const length = col_meta.bloom_filter_length.has_value()
                                  ? static_cast<int64_t>(col_meta.bloom_filter_length.value())
                                  : std::min(speculative_read_size, source_size - offset);
            CUDF_EXPECTS(length >= 0 and offset + length <= source_size,
                         "Bloom filter length is out of datasource bounds");
            source_ranges.push_back({offset, length});
          } else {
            source_ranges.push_back({0, 0});
          }
        });
      });
    });

  // Exit early if we don't have any bloom filters
  if (not have_bloom_filters) { return {}; }

  // Fetch the header-stripped, 32-byte-aligned bloom filter bitsets to device
  std::vector<std::reference_wrapper<datasource>> datasource_refs;
  datasource_refs.reserve(sources.size());
  std::transform(
    sources.begin(), sources.end(), std::back_inserter(datasource_refs), [](auto const& source) {
      return std::ref(*source);
    });

  auto [bloom_filter_buffers, bitset_spans_per_source] =
    fetch_bloom_filters_to_device(datasource_refs,
                                  bloom_filter_byte_ranges_per_source,
                                  io_submission_policy::INTERLEAVE,
                                  stream,
                                  mr);

  // Flatten the per-source bitset spans into per-chunk order
  std::vector<cudf::device_span<cuda::std::byte const>> bloom_filter_data;
  bloom_filter_data.reserve(num_chunks);
  auto flat_bitset_spans = bitset_spans_per_source | std::views::join;
  std::transform(flat_bitset_spans.begin(),
                 flat_bitset_spans.end(),
                 std::back_inserter(bloom_filter_data),
                 [](auto const& span) { return cuda::std::as_bytes(span); });

  return {std::move(bloom_filter_buffers), std::move(bloom_filter_data)};
}

thrust::host_vector<bool> aggregate_reader_metadata::calc_bloom_hash_mismatch_mask(
  std::span<data_type const> output_dtypes, std::span<int const> output_column_schemas) const
{
  CUDF_EXPECTS(output_column_schemas.size() == output_dtypes.size(),
               "output_column_schemas must have the same size as output_dtypes");

  thrust::host_vector<bool> mismatched(output_dtypes.size(), false);
  for (std::size_t col_idx = 0; col_idx < output_dtypes.size(); ++col_idx) {
    auto const dtype = output_dtypes[col_idx];
    if (not cudf::is_timestamp(dtype) and not cudf::is_fixed_point(dtype)) { continue; }
    auto const width = cudf::size_of(dtype);
    // Sources may store the column with different precisions or widths across sources
    mismatched[col_idx] =
      std::any_of(cuda::counting_iterator<std::size_t>{0},
                  cuda::counting_iterator{per_file_metadata.size()},
                  [&](auto const src_idx) {
                    auto const& schema = get_schema(
                      map_schema_index(output_column_schemas[col_idx], static_cast<int>(src_idx)),
                      static_cast<int>(src_idx));
                    // Narrowing may truncate values to the literal, but their hashes won't match
                    if (cudf::is_fixed_point(dtype)) {
                      return is_column_wider_than(schema.type, schema.type_length, width);
                    }
                    return schema.logical_type.has_value() and
                           calc_timestamp_scale(schema.logical_type,
                                                cudf::io::detail::to_clockrate(dtype.id())) != 0;
                  });
  }
  return mismatched;
}

std::optional<std::vector<std::vector<size_type>>> aggregate_reader_metadata::apply_bloom_filters(
  std::span<cudf::device_span<cuda::std::byte const> const> bloom_filter_data,
  std::span<std::vector<size_type> const> input_row_group_indices,
  std::span<std::vector<ast::literal*> const> literals,
  std::span<std::vector<ast::ast_operator> const> operators,
  size_type total_row_groups,
  std::span<data_type const> output_dtypes,
  std::span<cudf::size_type const> bloom_filter_col_schemas,
  std::reference_wrapper<ast::expression const> filter,
  cuda::stream_ref stream,
  cudf::memory_resources mr) const
{
  // Convert AST to BloomfilterAST expression with reference to bloom filter membership
  // in above `bloom_filter_membership_table`
  bloom_filter_expression_converter bloom_filter_expr_converter{
    filter.get(), output_dtypes, literals, operators};

  // Return early if bloom filters cannot prune any row groups using the filter
  auto const bloom_filter_expr = bloom_filter_expr_converter.get_bloom_filter_expr();
  if (not bloom_filter_expr.has_value()) { return std::nullopt; }

  // Number of input table columns
  auto const num_input_columns = static_cast<cudf::size_type>(output_dtypes.size());

  // Get parquet types for the predicate columns
  auto const parquet_types = get_parquet_types(bloom_filter_col_schemas);

  // Byte lengths of the FIXED_LEN_BYTE_ARRAY predicate columns
  std::vector<int32_t> parquet_type_lengths(bloom_filter_col_schemas.size());
  std::ranges::transform(bloom_filter_col_schemas,
                         parquet_type_lengths.begin(),
                         [&](auto const schema_idx) { return get_schema(schema_idx).type_length; });

  // The membership table is only used within this function
  auto const temp_mr = mr.as_temporary();

  // Copy bloom filter bitset spans to device
  auto const device_bloom_filter_data =
    cudf::detail::make_device_buffer_async(bloom_filter_data, stream, mr.as_temporary());

  // Create a bloom filter query table caster
  bloom_filter_caster const bloom_filter_col{device_bloom_filter_data,
                                             parquet_types,
                                             parquet_type_lengths,
                                             static_cast<std::size_t>(total_row_groups),
                                             bloom_filter_col_schemas.size()};

  // Converts bloom filter membership for equality predicate columns to a table
  // containing a column for each `col[i] == literal` predicate to be evaluated.
  // The table contains #sources * #column_chunks_per_src rows.
  std::vector<std::unique_ptr<cudf::column>> bloom_filter_membership_columns;
  std::size_t equality_col_idx = 0;
  std::for_each(
    cuda::counting_iterator<std::size_t>{0},
    cuda::counting_iterator{output_dtypes.size()},
    [&](auto input_col_idx) {
      auto const& dtype = output_dtypes[input_col_idx];

      // Skip if no equality literals for this column
      if (literals[input_col_idx].empty()) { return; }

      // Add a column for all literals associated with an equality column
      for (auto const& literal : literals[input_col_idx]) {
        bloom_filter_membership_columns.emplace_back(cudf::type_dispatcher<dispatch_storage_type>(
          dtype, bloom_filter_col, equality_col_idx, dtype, literal, stream, temp_mr));
      }
      equality_col_idx++;
    });

  // Create a table from columns
  auto bloom_filter_membership_table = cudf::table(std::move(bloom_filter_membership_columns));

  // Filter bloom filter membership table with the BloomfilterAST expression and collect
  // filtered row group indices
  return collect_filtered_row_group_indices(
    bloom_filter_membership_table, bloom_filter_expr.value(), input_row_group_indices, stream, mr);
}

equality_literals_collector::equality_literals_collector(
  std::span<cudf::data_type const> output_dtypes, std::span<bool const> bloom_hash_mismatch_mask)
  : parquet_expression_simplifier{output_dtypes},
    _bloom_hash_mismatch_mask{bloom_hash_mismatch_mask}
{
  CUDF_EXPECTS(
    _bloom_hash_mismatch_mask.empty() or _bloom_hash_mismatch_mask.size() == output_dtypes.size(),
    "bloom_hash_mismatch_mask must have the same size as output_dtypes when provided");
  _literals.resize(static_cast<size_type>(output_dtypes.size()));
  _operators.resize(static_cast<size_type>(output_dtypes.size()));
}

equality_literals_collector::equality_literals_collector(
  ast::expression const& expr,
  std::span<cudf::data_type const> output_dtypes,
  std::span<bool const> bloom_hash_mismatch_mask)
  : equality_literals_collector{output_dtypes, bloom_hash_mismatch_mask}
{
  collect(expr);
}

void equality_literals_collector::collect(ast::expression const& expr)
{
  auto const simplified_expr = simplify_expr(expr);
  _can_filter                = simplified_expr.has_value();
  if (not _can_filter) { return; }

  // Walk the simplified tree and collect literals and operators
  collect_surviving_predicates(simplified_expr.value().get());
}

void equality_literals_collector::collect_surviving_predicates(
  ast::expression const& simplified_expr)
{
  auto const& operation = dynamic_cast<ast::operation const&>(simplified_expr);
  auto const op         = operation.get_operator();
  auto const& operands  = operation.get_operands();
  if (op == ast::ast_operator::NULL_LOGICAL_AND or op == ast::ast_operator::NULL_LOGICAL_OR) {
    for (auto const& operand : operands) {
      collect_surviving_predicates(operand.get());
    }
    return;
  }
  auto const col_idx =
    dynamic_cast<ast::column_reference const&>(operands.front().get()).get_column_index();
  _literals[col_idx].emplace_back(
    const_cast<ast::literal*>(&dynamic_cast<ast::literal const&>(operands.back().get())));
  _operators[col_idx].emplace_back(op);
}

bool equality_literals_collector::can_filter() const { return _can_filter; }

simplified_expression_opt equality_literals_collector::simplify_comparison(
  ast::ast_operator op, ast::column_reference const& col_ref, ast::literal const& literal)
{
  auto const col_idx = col_ref.get_column_index();

  // Do not collect non-bloom-filterable literals
  if (not is_bloom_filterable(op, col_idx, literal, _output_dtypes, _bloom_hash_mismatch_mask)) {
    return std::nullopt;
  }

  return _tree.push(ast::operation{op, col_ref, literal});
}

std::pair<std::vector<std::vector<ast::literal*>>, std::vector<std::vector<ast::ast_operator>>>
equality_literals_collector::get_literals_and_operators() &&
{
  return {std::move(_literals), std::move(_operators)};
}

}  // namespace cudf::io::parquet::detail
