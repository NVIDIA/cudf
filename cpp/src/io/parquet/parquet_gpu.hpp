/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "io/comp/compression.hpp"
#include "io/parquet/parquet_common.hpp"
#include "io/statistics/statistics.cuh"
#include "io/utilities/column_buffer.hpp"
#include "io/utilities/kernel_error.hpp"

#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/detail/codec.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/types.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/iterator>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/optional>
#include <cuda/stream>
#include <cuda_runtime.h>

#include <climits>
#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf::io::parquet::detail {

using cudf::io::detail::string_index_pair;

// Parquet stores a page's `uncompressed_page_size` and `compressed_page_size` as
// thrift `i32`, so writer must emit pages smaller than this.
constexpr size_t MAX_PARQUET_PAGE_SIZE = cuda::std::numeric_limits<int32_t>::max();

// Largest number of bits to use for dictionary keys
constexpr int MAX_DICT_BITS = 24;

// Total number of unsigned 24 bit values
constexpr size_type MAX_DICT_SIZE = (1 << MAX_DICT_BITS) - 1;

// level decode buffer size.
constexpr int LEVEL_DECODE_BUF_SIZE = 2048;

template <int rolling_size>
CUDF_HOST_DEVICE constexpr int rolling_index(int index)
{
  // rolling_size == 0 marks unused arrays (never actually indexed).
  // rolling_size == INT_MAX is used by paths that treat the output buffer as
  // non-rolling (e.g. chunked-expand level decoding), and we short-circuit
  // both cases to avoid a modulo (which for non-power-of-two divisors would
  // compile to a real integer division on device).
  if constexpr (rolling_size == 0 || rolling_size == cuda::std::numeric_limits<int>::max()) {
    return index;
  } else {
    return index % rolling_size;
  }
}

// PARQUET-2261 allows for not writing the level histograms in certain cases.
// The repetition level histogram may be omitted when max_rep_level equals 0. The definition
// level histogram may be omitted when max_def_level equals 0 or 1. In the case of
// max_rep_level == 0, the rep histogram would have a single value equal to num_rows. In the
// case of max_def_level == 0, the def histogram would have a single value equal to num_values,
// and when max_def_level == 1, the histogram would be {num_nulls, num_values - num_nulls}.
//
// These constants control libcudf's behavior. Currently, each histogram will be written when
// max level is greater than 0. Even though this leads to some redundancy in the max_def_level == 1
// case, having the histogram data relieves the reader from having to reconstruct it from the
// OffsetIndex and ColumnMetaData.
constexpr uint8_t REP_LVL_HIST_CUTOFF = 0;
constexpr uint8_t DEF_LVL_HIST_CUTOFF = 0;

// see setup_local_page_info() in page_decode.cuh for supported page encodings
CUDF_HOST_DEVICE constexpr bool is_supported_encoding(Encoding enc)
{
  switch (enc) {
    case Encoding::PLAIN:
    case Encoding::PLAIN_DICTIONARY:
    case Encoding::RLE:
    case Encoding::RLE_DICTIONARY:
    case Encoding::DELTA_BINARY_PACKED:
    case Encoding::DELTA_LENGTH_BYTE_ARRAY:
    case Encoding::DELTA_BYTE_ARRAY:
    case Encoding::BYTE_STREAM_SPLIT: return true;
    default: return false;
  }
}

/**
 * @brief Whether a page encoding references a dictionary page.
 *
 * Both PLAIN_DICTIONARY (legacy) and RLE_DICTIONARY mark a data page whose values are indices into
 * the column chunk's dictionary page.
 */
CUDF_HOST_DEVICE constexpr bool is_dictionary_encoding(Encoding enc)
{
  return enc == Encoding::PLAIN_DICTIONARY or enc == Encoding::RLE_DICTIONARY;
}

/**
 * @brief Atomically OR `error` into `error_code`.
 */
__device__ constexpr void set_error(kernel_error::value_type error,
                                    kernel_error::pointer error_code)
{
  if (error != 0) {
    cuda::atomic_ref<kernel_error::value_type, cuda::thread_scope_device> ref{*error_code};
    ref.fetch_or(error, cuda::std::memory_order_relaxed);
  }
}

/**
 * @brief Enum for the different types of errors that can occur during decoding.
 *
 * These values are used as bitmasks, so they must be powers of 2.
 */
enum class decode_error : kernel_error::value_type {
  DATA_STREAM_OVERRUN            = 0x1,
  LEVEL_STREAM_OVERRUN           = 0x2,
  UNSUPPORTED_ENCODING           = 0x4,
  INVALID_LEVEL_RUN              = 0x8,
  INVALID_DATA_TYPE              = 0x10,
  EMPTY_PAGE                     = 0x20,
  INVALID_DICT_WIDTH             = 0x40,
  DELTA_PARAM_MISMATCH           = 0x80,
  DELTA_PARAMS_UNSUPPORTED       = 0x100,
  INVALID_PAGE_TYPE              = 0x200,
  INVALID_PAGE_HEADER            = 0x400,
  INVALID_BYTE_STREAM_SPLIT_SIZE = 0x800,
  STRING_DATA_OVERRUN            = 0x1000,
  PAGE_STRING_SIZE_OVERFLOW      = 0x2000,
  TIMESTAMP_OVERFLOW             = 0x4000,
};

/**
 * @brief Enum for the different types of errors that can occur during encoding.
 *
 * These values are used as bitmasks, so they must be powers of 2.
 */
enum class encode_error : kernel_error::value_type {
  PAGE_SIZE_OVERFLOW         = 0x1,
  COLUMN_CHUNK_SIZE_OVERFLOW = 0x2,
  PAGE_DATA_OVERRUN          = 0x4,
};

/**
 * @brief Struct representing an input column in the file.
 */
struct input_column_info {
  int schema_idx;
  std::string name;
  bool has_repetition;
  // size == nesting depth. the associated real output
  // buffer index in the dest column for each level of nesting.
  std::vector<int> nesting;

  input_column_info(int _schema_idx, std::string _name, bool _has_repetition)
    : schema_idx(_schema_idx), name(std::move(_name)), has_repetition(_has_repetition)
  {
  }

  [[nodiscard]] auto nesting_depth() const { return nesting.size(); }
};

// The delta encodings use ULEB128 integers, but parquet only uses max 64 bits.
using uleb128_t   = uint64_t;
using zigzag128_t = int64_t;

// this is in C++23
#if !defined(__cpp_lib_is_scoped_enum)
template <typename Enum, bool = std::is_enum_v<Enum>>
struct is_scoped_enum {
  static bool const value = not std::is_convertible_v<Enum, std::underlying_type_t<Enum>>;
};

template <typename Enum>
struct is_scoped_enum<Enum, false> {
  static bool const value = false;
};
#else
using std::is_scoped_enum;
#endif

template <typename T>
concept bit_flag = std::same_as<T, std::uint32_t> || is_scoped_enum<T>::value;

// helpers to do bit operations on scoped enums
template <bit_flag... Ts>
CUDF_HOST_DEVICE constexpr std::uint32_t BitAnd(Ts... bits)
{
  return (... & static_cast<std::uint32_t>(bits));
}

template <bit_flag... Ts>
CUDF_HOST_DEVICE constexpr std::uint32_t BitOr(Ts... bits)
{
  return (... | static_cast<std::uint32_t>(bits));
}

/**
 * @brief Enums for the flags in the page header
 */
enum {
  PAGEINFO_FLAGS_DICTIONARY = (1 << 0),  // Indicates a dictionary page
  PAGEINFO_FLAGS_V2         = (1 << 1),  // V2 page header
};

/**
 * @brief Enum for the two encoding streams
 */
enum level_type {
  DEFINITION = 0,
  REPETITION,

  NUM_LEVEL_TYPES
};

/**
 * @brief Enum of mask bits for the PageInfo kernel_mask
 *
 * Used to control which decode kernels to run.
 */
enum class decode_kernel_mask {
  NONE                = 0,
  GENERAL             = (1 << 0),  // Run catch-all decode kernel
  STRING              = (1 << 1),  // Run decode kernel for string data
  DELTA_BINARY        = (1 << 2),  // Run decode kernel for DELTA_BINARY_PACKED data
  DELTA_BYTE_ARRAY    = (1 << 3),  // Run decode kernel for DELTA_BYTE_ARRAY encoded data
  DELTA_LENGTH_BA     = (1 << 4),  // Run decode kernel for DELTA_LENGTH_BYTE_ARRAY encoded data
  FIXED_WIDTH_NO_DICT = (1 << 5),  // Run decode kernel for fixed width non-dictionary pages
  FIXED_WIDTH_DICT    = (1 << 6),  // Run decode kernel for fixed width dictionary pages
  BYTE_STREAM_SPLIT   = (1 << 7),  // Run decode kernel for BYTE_STREAM_SPLIT encoded data
  BYTE_STREAM_SPLIT_FIXED_WIDTH_FLAT = (1 << 8),  // Same as above but for flat, fixed-width data
  BYTE_STREAM_SPLIT_FIXED_WIDTH_NESTED =
    (1 << 9),                              // Same as above but for nested, fixed-width data
  FIXED_WIDTH_NO_DICT_NESTED = (1 << 10),  // Run decode kernel for fixed width non-dictionary pages
  FIXED_WIDTH_DICT_NESTED    = (1 << 11),  // Run decode kernel for fixed width dictionary pages
  FIXED_WIDTH_DICT_LIST      = (1 << 12),  // Run decode kernel for fixed width dictionary pages
  FIXED_WIDTH_NO_DICT_LIST   = (1 << 13),  // Run decode kernel for fixed width non-dictionary pages
  BYTE_STREAM_SPLIT_FIXED_WIDTH_LIST =
    (1 << 14),  // Run decode kernel for BYTE_STREAM_SPLIT encoded data for fixed width lists
  BOOLEAN             = (1 << 15),  // Run decode kernel for boolean data
  BOOLEAN_NESTED      = (1 << 16),  // Run decode kernel for nested boolean data
  BOOLEAN_LIST        = (1 << 17),  // Run decode kernel for list boolean data
  STRING_NESTED       = (1 << 18),  // Run decode kernel for nested string data
  STRING_LIST         = (1 << 19),  // Run decode kernel for list string data
  STRING_DICT         = (1 << 20),  // Run decode kernel for dictionary string data
  STRING_DICT_NESTED  = (1 << 21),  // Run decode kernel for nested dictionary string data
  STRING_DICT_LIST    = (1 << 22),  // Run decode kernel for list dictionary string data
  STRING_STREAM_SPLIT = (1 << 23),  // Run decode kernel for BYTE_STREAM_SPLIT string data
  STRING_STREAM_SPLIT_NESTED =
    (1 << 24),  // Run decode kernel for nested BYTE_STREAM_SPLIT string data
  STRING_STREAM_SPLIT_LIST = (1 << 25),  // Run decode kernel for list BYTE_STREAM_SPLIT string data
  DICT_INT32               = (1 << 26),  // Run decode kernel for dict string → INT32 indices
};

constexpr uint32_t STRINGS_MASK_NON_DELTA = BitOr(decode_kernel_mask::STRING,
                                                  decode_kernel_mask::STRING_NESTED,
                                                  decode_kernel_mask::STRING_LIST,
                                                  decode_kernel_mask::STRING_DICT,
                                                  decode_kernel_mask::STRING_DICT_NESTED,
                                                  decode_kernel_mask::STRING_DICT_LIST,
                                                  decode_kernel_mask::STRING_STREAM_SPLIT,
                                                  decode_kernel_mask::STRING_STREAM_SPLIT_NESTED,
                                                  decode_kernel_mask::STRING_STREAM_SPLIT_LIST);

// mask representing all the ways in which a string can be encoded
constexpr uint32_t STRINGS_MASK = BitOr(decode_kernel_mask::DELTA_BYTE_ARRAY,
                                        decode_kernel_mask::DELTA_LENGTH_BA,
                                        STRINGS_MASK_NON_DELTA);

/**
 * @brief Nesting information specifically needed by the decode and preprocessing
 * kernels.
 *
 * This data is kept separate from PageNestingInfo to keep it as small as possible.
 * It is used in a cached form in shared memory when possible.
 */
struct PageNestingDecodeInfo {
  // set up prior to decoding
  int32_t max_def_level;
  // input repetition/definition levels are remapped with these values
  // into the corresponding real output nesting depths.
  int32_t start_depth;
  int32_t end_depth;

  // computed during preprocessing
  int32_t page_start_value;

  // computed during decoding
  int32_t null_count;

  // used internally during decoding
  int32_t valid_map_offset;
  int32_t valid_count;
  int32_t value_count;
  uint8_t* data_out;
  uint8_t* string_out;
  bitmask_type* valid_map;
};

// Use up to 512 bytes of shared memory as a cache for nesting information.
// As of 1/20/23, this gives us a max nesting depth of 10 (after which it falls back to
// global memory). This handles all but the most extreme cases.
constexpr int max_cacheable_nesting_decode_info = (512) / sizeof(PageNestingDecodeInfo);

/**
 * @brief Nesting information
 *
 * This struct serves two purposes:
 *
 * - It stores information about output (cudf) columns
 * - It provides a mapping from input column depth to output column depth via
 * the start_depth and end_depth fields.
 *
 */
struct PageNestingInfo {
  // set at initialization (see start_offset_output_iterator in reader_impl_preprocess.cu)
  cudf::type_id type;  // type of the corresponding cudf output column
  bool nullable;

  // TODO: these fields might make sense to move into PageNestingDecodeInfo for memory performance
  // reasons.
  int32_t size;  // this page/nesting-level's row count contribution to the output column, if fully
                 // decoded
  int32_t batch_size;  // the size of the page for this batch
};

/**
 * @brief Which nz map consumer a page uses, or NONE to decode without precomputed validity
 * data.
 *
 * The nz map producer walks a page's definition levels once up front and precomputes a valid-rank
 * map, so that the decode kernel can place values without decoding levels
 * itself. The DELTA encodings and flat dictionary-encoded string columns have a consumer for the
 * map. See `classify_nz_map_kind` in reader_impl_chunking_utils.cuh.
 *
 * uint8_t to minimize the overhead in PageInfo
 */
enum class nz_map_kind : uint8_t {
  NONE         = 0,
  DELTA_FLAT   = 1,
  DELTA_STRUCT = 2,  // leaf of non-repeated structs: one value per row, like DELTA_FLAT
  DICT_FLAT    = 3,  // flat STRING_DICT page, decoded by `decode_string_dict_page_data`
};

/**
 * @brief Per-page nz map scratch
 *
 * Contains a valid-rank map computed from the definition levels for later decode kernels to use
 *
 * Reached through a pointer on `PageInfo`, like `PageNestingInfo`, rather than copied into a
 * per-kernel shared-memory struct: the map is indexed by rank straight out of global memory.
 */
struct page_nz_map {
  // `nz_count` value meaning "this page has a map, but the producer has not run yet".
  static constexpr int32_t not_yet_produced = -1;

  // Valid-rank map: `nz_idx[rank]` is the input position of the rank-th valid value. Null for a
  // required page, whose map is the identity and is synthesized by the consumer.
  uint32_t* nz_idx{};
  // Each nesting depth's null count over the rows this page contributes, read only for the depths
  // whose null mask this page's leaf writes. Null for a flat or required page.
  int32_t* level_null_counts{};
  // Negative until the producer runs; the page's valid count afterwards.
  int32_t nz_count{not_yet_produced};
};

/**
 * @brief Struct describing a particular page of column chunk data
 */
struct PageInfo {
  uint8_t* page_data;  // Compressed page data before decompression, or uncompressed data after
                       // decompression
  size_t str_offset;   // offset into string data for this page
  // nesting information (input/output) for each page. this array contains
  // input column nesting information, output column nesting information and
  // mappings between the two. the length of the array, nesting_info_size is
  // max(num_output_nesting_levels, max_definition_levels + 1)
  PageNestingInfo* nesting;
  PageNestingDecodeInfo* nesting_decode;
  // level decode buffers
  uint8_t* lvl_decode_buf[level_type::NUM_LEVEL_TYPES];  // NOLINT
  // temporary space for decoding DELTA_BYTE_ARRAY encoded strings
  int64_t temp_string_size;
  uint8_t* temp_string_buf;

  int32_t compressed_page_size;    // compressed data size in bytes
  int32_t uncompressed_page_size;  // uncompressed data size in bytes
  // for V2 pages, the def and rep level data is not compressed, and lacks the 4-byte length
  // indicator. instead the lengths for these are stored in the header.
  int32_t                                    // NOLINT
    lvl_bytes[level_type::NUM_LEVEL_TYPES];  // length of the rep/def levels (V2 header)
  // Number of values in this data page or dictionary.
  // Important : the # of input values does not necessarily
  // correspond to the number of rows in the output. It just reflects the number
  // of values in the input stream.
  // - In the case of a flat schema, it will correspond to the # of output rows
  // - In the case of a nested schema, you have to decode the repetition and definition
  //   levels to extract actual column values
  int32_t num_input_values;
  int32_t chunk_row;  // starting row of this page relative to the start of the chunk
  int32_t num_rows;   // number of rows in this page
  // the next four are calculated in compute_page_string_sizes_kernel
  int32_t num_nulls;   // number of null values (V2 header), but recalculated for string cols
  int32_t num_valids;  // number of non-null values, taking into account skip_rows/num_rows
  int32_t start_val;   // index of first value of the string data stream to use
  int32_t end_val;     // index of last value in string data stream
  // number of non-null values in the entire page, ignoring skip_rows/num_rows. used to validate
  // fixed-width FLBA payloads, which must hold exactly one record per non-null value.
  int32_t num_valids_all{};
  int32_t chunk_idx;       // column chunk this page belongs to
  int32_t src_col_schema;  // schema index of this column
  // for nested types, we run a preprocess step in order to determine output
  // column sizes. Because of this, we can jump directly to the position in the
  // input data to start decoding instead of reading all of the data and discarding
  // rows we don't care about.
  //
  // NOTE: for flat hierarchies we do not do the preprocess step, so skipped_values and
  // skipped_leaf_values will always be 0.
  //
  // # of values skipped in the repetition/definition level stream
  int32_t skipped_values;
  // # of values skipped in the actual data stream.
  int32_t skipped_leaf_values;
  // for string columns only, the size of all the chars in the string for
  // this page. only valid/computed during the base preprocess pass
  int32_t str_bytes;      // in the case where we have selected a subset of rows, this will
                          // reflect the subset
  int32_t str_bytes_all;  // this reflects all rows
  int32_t num_output_nesting_levels;
  int32_t nesting_info_size;
  // Number of level values actually decoded (may be less than num_input_values when using
  // skip_rows/num_rows). Kernels must clamp level buffer accesses to this.
  int32_t num_decoded_level_values{};
  // str_bytes from page index. because str_bytes needs to be reset each iteration
  // while doing chunked reads, persist the value from the page index here.
  int32_t str_bytes_from_index;
  decode_kernel_mask kernel_mask;

  bool is_num_rows_adjusted;  // Flag to indicate if the number of rows of this page have been
                              // adjusted to compensate for the list row size estimates.
  uint8_t flags;              // PAGEINFO_FLAGS_XXX
  Encoding encoding;          // Encoding for data or dictionary page
  Encoding definition_level_encoding;  // Encoding used for definition levels (data page)
  Encoding repetition_level_encoding;  // Encoding used for repetition levels (data page)
  bool is_compressed;                  // Whether the page is compressed (V2 header)
  bool has_value_info;  // true if str_bytes, num_valids, etc are derivable from page indexes

  // map_kind indicates which nz map consumer a page uses.
  // `nz_map` is null when `classify_nz_map_kind` selected no consumer for this page --
  // non-null *is* the selection flag.
  nz_map_kind map_kind{nz_map_kind::NONE};
  page_nz_map* nz_map{};

  /**
   * @brief True when this page carries an nz map of kind @p kind.
   *
   * @param kind Map kind to test against
   * @return True if the page carries nz map scratch of kind @p kind
   */
  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool has_nz_map(nz_map_kind kind) const
  {
    return nz_map != nullptr && map_kind == kind;
  }

  /**
   * @brief True when this page carries an nz map that the delta decode kernels read.
   *
   * @return True if the page carries a `DELTA_FLAT` or `DELTA_STRUCT` nz map
   */
  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool has_delta_nz_map() const
  {
    return has_nz_map(nz_map_kind::DELTA_FLAT) || has_nz_map(nz_map_kind::DELTA_STRUCT);
  }

  /**
   * @brief True when this page carries a flat nz map, which the flat producer computes.
   *
   * @return True if the page carries a `DELTA_FLAT` or `DICT_FLAT` nz map
   */
  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool has_flat_nz_map() const
  {
    return has_nz_map(nz_map_kind::DELTA_FLAT) || has_nz_map(nz_map_kind::DICT_FLAT);
  }
};

// forward declaration
struct column_chunk_info;

/**
 * @brief Return the column schema id as the key for a PageInfo struct.
 */
struct get_page_key {
  __device__ int32_t operator()(PageInfo const& page) const { return page.src_col_schema; }
};

/**
 * @brief Return an iterator that returns they keys for a vector of pages.
 */
inline auto make_page_key_iterator(device_span<PageInfo const> pages)
{
  return cuda::transform_iterator(pages.begin(), get_page_key{});
}

/**
 * @brief Struct describing a particular chunk of column data
 */
struct ColumnChunkDesc {
  CUDF_HOST_DEVICE constexpr ColumnChunkDesc() noexcept {};
  explicit ColumnChunkDesc(size_t compressed_size_,
                           uint8_t* compressed_data_,
                           size_t num_values_,
                           Type datatype_,
                           int32_t datatype_length_,
                           size_t start_row_,
                           uint32_t num_rows_,
                           int16_t max_definition_level_,
                           int16_t max_repetition_level_,
                           int16_t max_nesting_depth_,
                           uint8_t def_level_bits_,
                           uint8_t rep_level_bits_,
                           Compression codec_,
                           cuda::std::optional<LogicalType> logical_type_,
                           int32_t ts_clock_rate_,
                           int32_t src_col_index_,
                           int32_t src_col_schema_,
                           column_chunk_info const* chunk_info_,
                           float list_bytes_per_row_est_,
                           bool strings_to_categorical_,
                           int32_t src_file_idx_,
                           cudf::io::overflow_policy ts_overflow_policy_)
    : compressed_data(compressed_data_),
      compressed_size(compressed_size_),
      num_values(num_values_),
      start_row(start_row_),
      num_rows(num_rows_),
      max_level{max_definition_level_, max_repetition_level_},
      max_nesting_depth{max_nesting_depth_},
      type_length(datatype_length_),
      physical_type(datatype_),
      level_bits{def_level_bits_, rep_level_bits_},

      codec(codec_),
      logical_type(logical_type_),
      ts_clock_rate(ts_clock_rate_),
      ts_overflow_policy(ts_overflow_policy_),
      src_col_index(src_col_index_),
      src_col_schema(src_col_schema_),
      h_chunk_info(chunk_info_),
      list_bytes_per_row_est(list_bytes_per_row_est_),
      is_strings_to_cat(strings_to_categorical_),
      src_file_idx(src_file_idx_)

  {
  }

  uint8_t const* compressed_data{};  // pointer to compressed column chunk data
  size_t compressed_size{};          // total compressed data size for this chunk
  size_t num_values{};               // total number of values in this column
  size_t start_row{};                // file-wide, absolute starting row of this chunk
  uint32_t num_rows{};               // number of rows in this chunk
  int16_t max_level[level_type::NUM_LEVEL_TYPES]{};   // max definition/repetition level  // NOLINT
  int16_t max_nesting_depth{};                        // max nesting depth of the output
  int32_t type_length{};                              // type length from schema (for FLBA only)
  Type physical_type{};                               // parquet physical data type
  uint8_t level_bits[level_type::NUM_LEVEL_TYPES]{};  // bits to encode max   // NOLINT
                                                      // definition/repetition levels
  int32_t num_data_pages{};                           // number of data pages
  int32_t num_dict_pages{};                           // number of dictionary pages
  PageInfo const* dict_page{};
  string_index_pair* str_dict_index{};    // index for string dictionary
  bitmask_type** valid_map_base{};        // base pointers of valid bit map for this column
  void** column_data_base{};              // base pointers of column data
  void** column_string_base{};            // base pointers of column string data
  uint32_t* column_string_offset_base{};  // base pointer of column string offset data
  Compression codec{};                    // compressed codec enum
  cuda::std::optional<LogicalType> logical_type{};  // logical type
  int32_t ts_clock_rate{};  // output timestamp clock frequency (0=default, 1000=ms, 1000000000=ns)
  cudf::io::overflow_policy ts_overflow_policy{};  // policy for overflowing timestamps

  int32_t src_col_index{};   // my input column index
  int32_t src_col_schema{};  // my schema index in the file

  // pointer to column_chunk_info struct for this chunk (host only)
  column_chunk_info const* h_chunk_info{};

  float list_bytes_per_row_est{};  // for LIST columns, an estimate on number of bytes per row

  bool is_strings_to_cat{};    // convert strings to hashes
  bool is_large_string_col{};  // `true` if string data uses 64-bit offsets
  int32_t src_file_idx{};      // source file index
};

/**
 * @brief Utility struct to record page discovery progress across column chunks
 */
struct chunk_page_info {
  uint8_t const* cursor;  ///< Cursor to next page header to discover, or end of last page once done
  size_t num_values_found;  ///< Number of values in the pages before `cursor`
  uint32_t num_data_pages;  ///< Number of data pages before `cursor`
  uint32_t num_dict_pages;  ///< Number of dictionary pages before `cursor`
  bool is_done;             ///< Whether all chunk pages have been recorded
};

/**
 * @brief Struct describing an encoder column
 */
struct parquet_column_device_view : stats_column_desc {
  Type physical_type;            //!< physical data type
  ConvertedType converted_type;  //!< logical data type
  int32_t type_length;           //!< length of fixed_length_byte_array data
  uint8_t level_bits;  //!< bits to encode max definition (lower nibble) & repetition (upper nibble)
                       //!< levels
  [[nodiscard]] CUDF_HOST_DEVICE constexpr uint8_t num_def_level_bits() const
  {
    return level_bits & 0xf;
  }
  [[nodiscard]] CUDF_HOST_DEVICE constexpr uint8_t num_rep_level_bits() const
  {
    return level_bits >> 4;
  }
  uint8_t max_def_level;  //!< needed for SizeStatistics calculation
  uint8_t max_rep_level;

  size_type const* level_offsets;  //!< Offset array for per-row pre-calculated rep/def level values
  uint8_t const* rep_values;       //!< Pre-calculated repetition level values
  uint8_t const* def_values;       //!< Pre-calculated definition level values
  uint8_t const* nullability;  //!< Array of nullability of each nesting level. e.g. nullable[0] is
                               //!< nullability of parent_column. May be different from
                               //!< col.nullable() in case of chunked writing.
  bool output_as_byte_array;   //!< Indicates this list column is being written as a byte array
  bool skip_compression;       //!< Skip compression for this column
  column_encoding requested_encoding;  //!< User specified encoding for this column.
};

struct EncColumnChunk;

/**
 * @brief Struct describing an encoder page fragment
 */
struct PageFragment {
  size_t fragment_data_size;  //!< Size of fragment data in bytes
  uint32_t dict_data_size;    //!< Size of dictionary for this fragment
  uint32_t num_values;  //!< Number of values in fragment. Different from num_rows for nested type
  uint32_t start_value_idx;
  uint32_t num_leaf_values;  //!< Number of leaf values in fragment. Does not include nulls at
                             //!< non-leaf level
  uint32_t num_valid;        //<! Number of non-null leaf values
  size_type start_row;       //!< First row in fragment
  size_type num_rows;        //!< Number of rows in fragment
  size_type num_dict_vals;   //!< Number of unique dictionary entries
  EncColumnChunk* chunk;     //!< The chunk that this fragment belongs to
};

/**
 * @brief Worst-case size, in bytes, of an RLE/bit-packed hybrid run of `num_values` values.
 *
 * @param value_bit_width Bit width of a single value, 0 if the level is not encoded
 * @param num_values Number of values in the run
 */
CUDF_HOST_DEVICE constexpr inline size_t max_RLE_page_size(uint8_t value_bit_width,
                                                           size_t num_values)
{
  if (value_bit_width == 0) { return 0; }

  // Run length = 4, max(rle/bitpack header) = 5. Bitpacking costs one byte every 8 values (because
  // bitpacked runs are a multiple of 8) plus the data itself. The final bitpacked run is padded
  // with up to 7 values, which the `num_values + 7` term covers. The minimum repeat-run lengths in
  // `rle_run_mask` keep RLE runs from costing more than bitpacking the same values, so they do not
  // raise the bound.
  return 4 + 5 + cuda::ceil_div<size_t, size_t>((num_values + 7) * value_bit_width, 8) +
         (num_values / 8);
}

// Bytes needed for the RLE length field
constexpr uint32_t RLE_LENGTH_FIELD_LEN = sizeof(uint32_t);

// Maximum size of a thrift field holding a varint of `value_bits` bits. Each varint byte carries
// seven payload bits. Equal to 1 (field header byte) + ceil(value_bits / 7).
CUDF_HOST_DEVICE constexpr size_t max_thrift_field_size(size_t value_bits)
{
  return 1 + cuda::ceil_div<size_t, size_t>(value_bits, 7);
}

// Max V2 page header size excluding statistics. Equal to size of 9 `i32` fields + 2 bool fields
// (is_compressed and nested struct) + 2 stop bytes.
constexpr size_t MAX_V2_HDR_SIZE =
  9 * max_thrift_field_size(sizeof(int32_t) * CHAR_BIT) + 2 * sizeof(bool) + 2;

/**
 * @brief Maximum size, in bytes, of a page holding a single fragment's data and levels.
 *
 * A fragment is never split across pages, so a fragment whose page size exceeds
 * `MAX_PARQUET_PAGE_SIZE` has to be broken into fragments spanning fewer rows.
 *
 * @param data_size Plain-encoded size of the fragment's data
 * @param num_values Number of repetition/definition level values in the fragment
 * @param col Description of the column the fragment belongs to
 */
CUDF_HOST_DEVICE constexpr size_t max_fragment_page_size(size_t data_size,
                                                         size_t num_values,
                                                         parquet_column_device_view const& col)
{
  // Bytes reserved within a page for its header and the level length prefixes, neither of which is
  // included in a fragment's data size.
  constexpr size_t PAGE_OVERHEAD_RESERVE = MAX_V2_HDR_SIZE + 2 * RLE_LENGTH_FIELD_LEN;
  return data_size + max_RLE_page_size(col.num_def_level_bits(), num_values) +
         max_RLE_page_size(col.num_rep_level_bits(), num_values) + PAGE_OVERHEAD_RESERVE;
}

/// Size of hash used for building dictionaries
constexpr unsigned int kDictHashBits = 16;
constexpr size_t kDictScratchSize    = (1 << kDictHashBits) * sizeof(uint32_t);

struct EncPage;

// convert Encoding to a mask value
CUDF_HOST_DEVICE constexpr uint32_t encoding_to_mask(Encoding encoding)
{
  return 1 << static_cast<uint32_t>(encoding);
}

/**
 * @brief Enum of mask bits for the EncPage kernel_mask
 *
 * Used to control which encode kernels to run.
 */
enum class encode_kernel_mask {
  PLAIN             = (1 << 0),  // Run plain encoding kernel
  DICTIONARY        = (1 << 1),  // Run dictionary encoding kernel
  DELTA_BINARY      = (1 << 2),  // Run DELTA_BINARY_PACKED encoding kernel
  DELTA_LENGTH_BA   = (1 << 3),  // Run DELTA_LENGTH_BYTE_ARRAY encoding kernel
  DELTA_BYTE_ARRAY  = (1 << 4),  // Run DELTA_BYtE_ARRAY encoding kernel
  BYTE_STREAM_SPLIT = (1 << 5)   // Run plain encoding kernel, but split streams
};

/**
 * @brief Struct describing an encoder column chunk
 */
struct EncColumnChunk {
  parquet_column_device_view const* col_desc;  //!< Column description
  size_type col_desc_id;
  PageFragment* fragments;        //!< First fragment in chunk
  uint8_t* uncompressed_bfr;      //!< Uncompressed page data
  uint8_t* compressed_bfr;        //!< Compressed page data
  statistics_chunk const* stats;  //!< Fragment statistics
  uint32_t bfr_size;              //!< Uncompressed buffer size
  uint32_t compressed_size;       //!< Compressed buffer size
  uint32_t max_page_data_size;    //!< Max data size (excluding header) of any page in this chunk
  uint32_t page_headers_size;     //!< Sum of size of all page headers
  size_type start_row;            //!< First row of chunk
  uint32_t num_rows;              //!< Number of rows in chunk
  size_type num_values;     //!< Number of values in chunk. Different from num_rows for nested types
  uint32_t first_fragment;  //!< First fragment of chunk
  uint32_t num_fragments;   //!< Number of fragments in chunk
  EncPage* pages;           //!< Ptr to pages that belong to this chunk
  uint32_t first_page;      //!< First page of chunk
  uint32_t num_pages;       //!< Number of pages in chunk
  uint8_t is_compressed;    //!< Nonzero if the chunk uses compression
  uint32_t dictionary_size;    //!< Size of dictionary page including header
  uint32_t ck_stat_size;       //!< Size of chunk-level statistics (included in 1st page header)
  uint32_t dict_map_offset;    //!< Offset of the hash map storage for calculating dict encoding for
                               //!< this chunk
  size_type dict_map_size;     //!< Size of dict_map_slots
  size_type dict_entry_limit;  //!< Max number of dictionary entries to insert before giving up on
                               //!< dictionary encoding for this chunk
  size_type num_dict_entries;  //!< Total number of entries in dictionary
  size_type
    uniq_data_size;  //!< Size of dictionary page (set of all unique values) if dict enc is used
  size_t plain_data_size;  //!< Size of data in this chunk if plain encoding is used
  size_type* dict_data;    //!< Dictionary data (unique row indices)
  size_type* dict_index;  //!< Index of value in dictionary page. column[dict_data[dict_index[row]]]
  uint8_t dict_rle_bits;  //!< Bit size for encoding dictionary indices
  bool use_dictionary;    //!< True if the chunk uses dictionary encoding
  uint8_t* column_index_blob;    //!< Binary blob containing encoded column index for this chunk
  uint32_t column_index_size;    //!< Size of column index blob
  uint32_t encodings;            //!< Mask representing the set of encodings used for this chunk
  uint32_t* def_histogram_data;  //!< Buffers for size histograms. One for chunk and one per page.
  uint32_t* rep_histogram_data;  //!< Size is (max(level) + 1) * (num_data_pages + 1).
  size_t var_bytes_size;         //!< Sum of var_bytes_size from the pages (byte arrays only)

  /// Maximum buffer size in EncColumnChunk, imposed by `bfr_size` and `compressed_size`. Parquet
  /// itself stores column chunk sizes as `i64`, so this is not a format limit; row groups are split
  /// so that it holds.
  static_assert(cuda::std::is_same_v<decltype(EncColumnChunk::compressed_size), decltype(bfr_size)>,
                "EncColumnChunk fields `compressed_size` and `bfr_size` must be the same type");
  static constexpr size_t max_buffer_size =
    cuda::std::numeric_limits<decltype(EncColumnChunk::bfr_size)>::max();

  [[nodiscard]] CUDF_HOST_DEVICE constexpr uint32_t num_dict_pages() const
  {
    return use_dictionary ? 1 : 0;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr uint32_t num_data_pages() const
  {
    return num_pages - num_dict_pages();
  }
};

/**
 * @brief Struct describing an encoder data page
 */
struct EncPage {
  // all pointers at the top to keep things properly aligned
  uint8_t* page_data;                             //!< Ptr to uncompressed page
  uint8_t* compressed_data;                       //!< Ptr to compressed page
  EncColumnChunk* chunk;                          //!< Chunk that this page belongs to
  cudf::io::detail::codec_exec_result* comp_res;  //!< Ptr to compression result
  uint32_t* def_histogram;                        //!< Histogram of counts for each definition level
  uint32_t* rep_histogram;                        //!< Histogram of counts for each repetition level
  // put this here in case it's ever made 64-bit
  encode_kernel_mask kernel_mask;  //!< Mask used to control which encoding kernels to run
  // the rest can be 4 byte aligned
  uint32_t chunk_id;         //!< Index in chunk array
  uint32_t hdr_size;         //!< Actual size of encoded page header
  uint32_t max_hdr_size;     //!< Maximum size of page header
  uint32_t max_data_size;    //!< Maximum size of encoded page data (excluding header)
  uint32_t data_size;        //!< Actual size of encoded page data (includes level data)
  uint32_t comp_data_size;   //!< Actual size of compressed page data
  uint32_t start_row;        //!< First row of page
  uint32_t num_rows;         //!< Rows in page
  uint32_t num_leaf_values;  //!< Values in page. Different from num_rows in case of nested types
  uint32_t num_values;  //!< Number of def/rep level values in page. Includes null/empty elements in
                        //!< non-leaf levels
  uint32_t def_lvl_bytes;   //!< Number of bytes of encoded definition level data
  uint32_t rep_lvl_bytes;   //!< Number of bytes of encoded repetition level data
  uint32_t max_lvl_size;    //!< Maximum size of level data (V2 only, 0 for V1)
  uint32_t num_nulls;       //!< Number of null values
  uint32_t num_valid;       //!< Number of valid leaf values
  uint32_t var_bytes_size;  //!< Number of variable length bytes in the page (byte arrays only)
  // enums and smaller stuff down here
  PageType page_type;      //!< Page type
  Encoding encoding;       //!< Encoding used for page data
  uint16_t num_fragments;  //!< Number of fragments in page
  bool is_compressed;      //!< Whether this page is compressed (for V2 page-level compression)
  uint8_t dict_rle_bits;   //!< RLE bit width for this data page's dict indices

  [[nodiscard]] CUDF_HOST_DEVICE constexpr bool is_v2() const
  {
    return page_type == PageType::DATA_PAGE_V2;
  }

  [[nodiscard]] CUDF_HOST_DEVICE constexpr auto level_bytes() const
  {
    return def_lvl_bytes + rep_lvl_bytes;
  }
};

/**
 * @brief Test if the given column chunk is in a string column
 */
CUDF_HOST_DEVICE constexpr bool is_string_col(ColumnChunkDesc const& chunk)
{
  // return true for non-hashed byte_array and fixed_len_byte_array that isn't representing
  // a decimal.
  if (chunk.logical_type.has_value() and chunk.logical_type->type == LogicalType::DECIMAL) {
    return false;
  }

  auto const non_hashed_byte_array =
    chunk.physical_type == Type::BYTE_ARRAY and not chunk.is_strings_to_cat;
  auto const fixed_len_byte_array = chunk.physical_type == Type::FIXED_LEN_BYTE_ARRAY;
  return non_hashed_byte_array or fixed_len_byte_array;
}

/**
 * @brief Test if the page stores FIXED_LEN_BYTE_ARRAY values as fixed-width records
 *
 * PLAIN and BYTE_STREAM_SPLIT non-decimal FLBA pages encode exactly one
 * `type_length`-byte record per non-null value, so the value payload must hold
 * (whole-page non-null count) * type_length bytes.
 */
CUDF_HOST_DEVICE constexpr bool is_flba_fixed_width_page(PageInfo const& page,
                                                         ColumnChunkDesc const& chunk)
{
  return (page.encoding == Encoding::PLAIN or page.encoding == Encoding::BYTE_STREAM_SPLIT) and
         chunk.physical_type == Type::FIXED_LEN_BYTE_ARRAY and is_string_col(chunk);
}

/**
 * @brief Return true if the run with header run_header is a literal RLE run
 */
__device__ inline bool is_literal_run(int const run_header) { return (run_header & 1) == 1; }

/**
 * @brief Return true if the run with header run_header is a repeated RLE run
 */
__device__ inline bool is_repeated_run(int const run_header) { return !is_literal_run(run_header); }

/**
 * @brief Launches kernel for counting page headers and recording where each page header starts
 *
 * Skips chunks that are done. Chunks that run out of page address slots keep counting and save
 * where recording stopped so a later launch can resume.
 *
 * @param[in,out] chunks Device span of column chunks
 * @param[in,out] chunk_page_infos Device span of chunk page discovery progress
 * @param[out] page_starts Page header addresses, in no particular order
 * @param[in,out] num_consumed_slots Number of page address slots consumed so far
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void discover_page_headers(cudf::device_span<ColumnChunkDesc> chunks,
                           cudf::device_span<chunk_page_info> chunk_page_infos,
                           cudf::device_span<cuda::std::uintptr_t> page_starts,
                           size_t* num_consumed_slots,
                           kernel_error::pointer error_code,
                           cuda::stream_ref stream);

/**
 * @brief Page metadata from the page index to be applied to pages during header parsing.
 */
struct page_index_info {
  int32_t num_rows;
  int32_t chunk_row;
  int32_t num_nulls;
  int32_t num_valids;
  int32_t str_bytes;
  bool has_value_info;
};

/**
 * @brief Decode page headers from corresponding specified page data spans.
 *
 * Empty spans initialize the corresponding logical page descriptor but are not decoded.
 *
 * @param[in] chunks Device span of column chunks
 * @param[out] pages Device span of pages
 * @param[in] page_data Device span of page data
 * @param[in] chunk_page_offsets List of running count of page locations per column chunk
 * @param[in] page_indexes Device span of metadata from page index for each logical page.
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void decode_page_headers_from_page_data(
  cudf::device_span<ColumnChunkDesc const> chunks,
  cudf::device_span<PageInfo> pages,
  cudf::device_span<cudf::device_span<uint8_t const> const> page_data,
  cudf::device_span<size_type const> chunk_page_offsets,
  cudf::device_span<page_index_info const> page_indexes,
  kernel_error::pointer error_code,
  cuda::stream_ref stream);

/**
 * @brief Launches kernel for building the dictionary index for the column
 * chunks
 *
 * @param[in] chunks List of column chunks
 * @param[in] num_chunks Number of column chunks
 * @param[out] error_code Pointer to the error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void build_string_dictionary_index(ColumnChunkDesc* chunks,
                                   int32_t num_chunks,
                                   kernel_error::pointer error_code,
                                   cuda::stream_ref stream);

/**
 * @brief Get the set of kernels that need to be invoked on these pages as a bitmask.
 *
 * This function performs a bitwise OR on all of the individual `kernel_mask` fields on the pages
 * passed in.
 *
 * @param[in] pages List of pages to aggregate
 * @param[in] stream CUDA stream to use
 * @param[in] mr Memory resources used to allocate temporary device memory
 * @return Bitwise OR of all page `kernel_mask` values
 */
uint32_t get_aggregated_decode_kernel_mask(cudf::detail::hostdevice_span<PageInfo const> pages,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr);

/**
 * @brief Compute page output size information.
 *
 * When dealing with nested hierarchies (those that contain lists), or when doing a chunked
 * read, we need to obtain more information up front than we have with just the row counts.
 *
 * - We need to determine the sizes of each output cudf column per page
 * - We need to determine information about where to start decoding the value stream
 *   if we are using custom user bounds (skip_rows / num_rows)
 * - We need to determine actual number of top level rows per page
 *
 *
 * @param pages All pages to be decoded
 * @param chunks All chunks to be decoded
 * @param page_mask Boolean vector indicating if a page needs to be decoded or is pruned
 * @param min_row crop all rows below min_row
 * @param num_rows Maximum number of rows to read
 * @param compute_num_rows If set to true, the num_rows field in PageInfo will be
 * computed
 * @param level_type_size Size in bytes of the type for level decoding
 * @param stream CUDA stream to use
 */
void compute_page_sizes(cudf::detail::hostdevice_span<PageInfo> pages,
                        cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                        cudf::device_span<bool const> page_mask,
                        size_t min_row,
                        size_t num_rows,
                        bool compute_num_rows,
                        int level_type_size,
                        cuda::stream_ref stream);

/**
 * @brief Compute string page output size information.
 *
 * String columns need accurate data size information to preallocate memory in the column buffer to
 * store the char data. This calls a kernel to calculate information needed by the string decoding
 * kernel. On exit, the `str_bytes`, `num_nulls`, and `num_valids` fields of the
 * PageInfo struct are updated. This call ignores non-string pages.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] page_mask Boolean vector indicating if a page needs to be decoded or is pruned
 * @param[out] page_string_offset_indices Temporary space needed for decoding DELTA_BYTE_ARRAY
 * strings
 * @param[in] min_row crop all rows below min_row
 * @param[in] num_rows Maximum number of rows to read
 * @param[in] kernel_mask Mask of kernels to run
 * @param[in] all_rows If true, all rows will be read, regardless of `min_row` and `num_rows`
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[out] error_code Error code set to `PAGE_STRING_SIZE_OVERFLOW` if a page's string data
 * size does not fit in `PageInfo::str_bytes`
 * @param[in] stream CUDA stream to use
 */
void compute_page_string_sizes_pass1(cudf::detail::hostdevice_span<PageInfo> pages,
                                     cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                     cudf::device_span<bool const> page_mask,
                                     cudf::device_span<size_t const> page_string_offset_indices,
                                     size_t min_row,
                                     size_t num_rows,
                                     uint32_t kernel_mask,
                                     bool all_rows,
                                     int level_type_size,
                                     kernel_error::pointer error_code,
                                     cuda::stream_ref stream);

/**
 * @brief Compute temp string information for decoding.
 *
 * Using string size information computed in compute_page_string_sizes_pass1, this function
 * allocates the temp string buffer and sets the appropriate offsets into the buffer for
 * all relevant string pages.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[out] temp_string_buf Temporary space needed for decoding DELTA_BYTE_ARRAY strings
 * @param[in] stream CUDA stream to use
 * @param[in] mr Memory resources used to allocate temporary device memory
 */
void compute_page_string_sizes_pass2(cudf::detail::hostdevice_span<PageInfo> pages,
                                     cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                     cuda::device_buffer<uint8_t>& temp_string_buf,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr);

/**
 * @brief Launches kernel for reading the column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void decode_page_data(cudf::detail::hostdevice_span<PageInfo> pages,
                      cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                      size_t num_rows,
                      size_t min_row,
                      int level_type_size,
                      cudf::device_span<bool const> page_mask,
                      kernel_error::pointer error_code,
                      cuda::stream_ref stream);

/**
 * @brief Launches kernel for reading the BYTE_STREAM_SPLIT column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void decode_split_page_data(cudf::detail::hostdevice_span<PageInfo> pages,
                            cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                            size_t num_rows,
                            size_t min_row,
                            int level_type_size,
                            cudf::device_span<bool const> page_mask,
                            kernel_error::pointer error_code,
                            cuda::stream_ref stream);

/**
 * @brief Writes the final offsets to the corresponding list and string buffer end addresses in a
 * batched manner.
 *
 * @param offsets Host span of final offsets
 * @param buff_addrs Host span of corresponding output col buffer end addresses
 * @param stream CUDA stream to use
 * @param mr Memory resources used to allocate temporary device memory
 */
void write_final_offsets(host_span<size_type const> offsets,
                         host_span<size_type* const> buff_addrs,
                         cuda::stream_ref stream,
                         cudf::memory_resources mr);

/**
 * @brief Launches kernel for reading the DELTA_BINARY_PACKED column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[in] has_mapped_pages Whether any DELTA_BINARY page of this subpass carries an nz map
 * @param[in] needs_level_decoder Whether any DELTA_BINARY page of this subpass lacks an nz map
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream for the level-decoding kernel
 * @param[in] consumer_stream Stream for the nz map consumer, ordered after the producer
 */
void decode_delta_binary(cudf::detail::hostdevice_span<PageInfo> pages,
                         cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                         size_t num_rows,
                         size_t min_row,
                         int level_type_size,
                         cudf::device_span<bool const> page_mask,
                         bool has_mapped_pages,
                         bool needs_level_decoder,
                         kernel_error::pointer error_code,
                         cuda::stream_ref stream,
                         cuda::stream_ref consumer_stream);

/**
 * @brief Launches kernel for reading the DELTA_BYTE_ARRAY column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[in] has_mapped_pages Whether any DELTA_BYTE_ARRAY page of this subpass carries an nz map
 * @param[in] needs_level_decoder Whether any DELTA_BYTE_ARRAY page of this subpass lacks an nz map
 * @param[out] initial_str_offsets Vector to store the initial offsets for large nested string cols
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream for the level-decoding kernel
 * @param[in] consumer_stream Stream for the nz map consumer, ordered after the producer
 */
void decode_delta_byte_array(cudf::detail::hostdevice_span<PageInfo> pages,
                             cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                             size_t num_rows,
                             size_t min_row,
                             int level_type_size,
                             cudf::device_span<bool const> page_mask,
                             bool has_mapped_pages,
                             bool needs_level_decoder,
                             cudf::device_span<size_t> initial_str_offsets,
                             kernel_error::pointer error_code,
                             cuda::stream_ref stream,
                             cuda::stream_ref consumer_stream);

/**
 * @brief Launches kernel for reading the DELTA_LENGTH_BYTE_ARRAY column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[in] has_mapped_pages Whether any DELTA_LENGTH_BYTE_ARRAY page of this subpass carries
 * an nz map
 * @param[in] needs_level_decoder Whether any DELTA_LENGTH_BYTE_ARRAY page of this subpass lacks
 * an nz map
 * @param[out] initial_str_offsets Vector to store the initial offsets for large nested string cols
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream for the level-decoding kernel
 * @param[in] consumer_stream Stream for the nz map consumer, ordered after the producer
 */
void decode_delta_length_byte_array(cudf::detail::hostdevice_span<PageInfo> pages,
                                    cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                    size_t num_rows,
                                    size_t min_row,
                                    int level_type_size,
                                    cudf::device_span<bool const> page_mask,
                                    bool has_mapped_pages,
                                    bool needs_level_decoder,
                                    cudf::device_span<size_t> initial_str_offsets,
                                    kernel_error::pointer error_code,
                                    cuda::stream_ref stream,
                                    cuda::stream_ref consumer_stream);

/**
 * @brief Launches pre-processing kernel to fill string offsets for non-dictionary columns
 *
 * This kernel runs before the main decode kernel to pre-compute string offsets
 * for columns that use plain encoding without dictionaries.
 *
 * @param[in,out] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_string_offset_indices Device span of page string offset indices
 * @param[in] page_mask Boolean vector indicating which pages need to be processed
 * @param[in] min_row Minimum row index to read
 * @param[in] num_rows Number of rows to read starting from min_row
 * @param[out] error_code Error code to set if string data is corrupted
 * @param[in] stream CUDA stream to use
 */
void preprocess_string_offsets(cudf::detail::hostdevice_span<PageInfo> pages,
                               cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                               cudf::device_span<size_t const> page_string_offset_indices,
                               cudf::device_span<bool const> page_mask,
                               size_t min_row,
                               size_t num_rows,
                               kernel_error::pointer error_code,
                               cuda::stream_ref stream);

/**
 * @brief Launches pre-processing kernel to decode definition and repetition levels
 *
 * This kernel runs before most preprocessing to pre-decode all definition and
 * repetition levels, storing them in the pre-allocated level decode buffers. This
 * allows other kernels to skip RLE decoding and directly access decoded levels.
 *
 * @param[in,out] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_mask Boolean vector indicating which pages need to be processed
 * @param[in] min_row Minimum row index to read
 * @param[in] num_rows Number of rows to read starting from min_row
 * @param[in] level_type_size Size in bytes of the type for level decoding (1 or 2)
 * @param[in] stream CUDA stream to use
 */
void preprocess_levels(cudf::detail::hostdevice_span<PageInfo> pages,
                       cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                       cudf::device_span<bool const> page_mask,
                       size_t min_row,
                       size_t num_rows,
                       int level_type_size,
                       cuda::stream_ref stream);

/**
 * @brief Launches the kernels that compute the flat and struct nz maps
 *
 * Runs once per output chunk, before the decode kernels, over the pages `classify_nz_map_kind`
 * selected a consumer for. Writes `page_nz_map::nz_idx` / `nz_count` and the leaf column's null
 * mask, so that the matching decode kernel can place values without walking definition levels
 * itself. A subpass may yield several output chunks, each with its own `min_row` / `num_rows`, and
 * the map covers one chunk's range at a time — unlike the allocation, which is sized once per
 * subpass over the pass's row range.
 *
 * A struct page also gets every nesting depth's null mask and `level_null_counts`.
 *
 * @param[in,out] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_mask Boolean vector indicating which pages need to be processed
 * @param[in] min_row Minimum row index to read
 * @param[in] num_rows Number of rows to read starting from min_row
 * @param[in] level_type_size Size in bytes of the type for level decoding (1 or 2)
 * @param[in] has_flat_map Whether any page has a `DELTA_FLAT` or `DICT_FLAT` map
 * @param[in] has_struct_map Whether any page has a `DELTA_STRUCT` map
 * @param[in] stream CUDA stream to use
 */
void precompute_nz_map(cudf::detail::hostdevice_span<PageInfo> pages,
                       cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                       cudf::device_span<bool const> page_mask,
                       size_t min_row,
                       size_t num_rows,
                       int level_type_size,
                       bool has_flat_map,
                       bool has_struct_map,
                       cuda::stream_ref stream);

/**
 * @brief Launches the decoder for flat STRING_DICT pages with an nz map
 *
 * One block decodes one page: it walks the dictionary-index runs in batches, scans the batch's
 * string lengths, writes each row's offset (or length, for a large-string column) through the
 * page's `DICT_FLAT` nz map, filling null rows on the way, and copies the batch's characters. Must
 * run after `precompute_nz_map`, which also writes the column's null mask.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[in] page_list Indices of the STRING_DICT pages with a `DICT_FLAT` nz map
 * @param[out] initial_str_offsets Vector to store the initial offsets for large string columns
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use, ordered after the nz map producer
 */
void decode_string_dict_page_data(cudf::detail::hostdevice_span<PageInfo> pages,
                                  cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                                  size_t num_rows,
                                  size_t min_row,
                                  cudf::device_span<bool const> page_mask,
                                  cudf::device_span<int32_t const> page_list,
                                  cudf::device_span<size_t> initial_str_offsets,
                                  kernel_error::pointer error_code,
                                  cuda::stream_ref stream);

/**
 * @brief Fills output offset entries for pruned string and list pages
 *
 * @param[in] pages All pages to be processed
 * @param[in] chunks All chunks to be processed
 * @param[in] page_mask Boolean vector indicating which pages are decoded
 * @param[in,out] initial_str_offsets Initial offsets used to construct large nested strings
 * @param[in] skip_rows Number of rows to skip
 * @param[in] num_rows Number of rows to read
 * @param[in] stream CUDA stream to use
 */
void fill_pruned_offsets(cudf::device_span<PageInfo> pages,
                         cudf::device_span<ColumnChunkDesc const> chunks,
                         cudf::device_span<bool const> page_mask,
                         cudf::device_span<size_t> initial_str_offsets,
                         size_t skip_rows,
                         size_t num_rows,
                         cuda::stream_ref stream);

/**
 * @brief Launches kernel for reading non-dictionary fixed width column data stored in the pages
 *
 * The page data will be written to the output pointed to in the page's
 * associated column chunk.
 *
 * @param[in,out] pages All pages to be decoded
 * @param[in] chunks All chunks to be decoded
 * @param[in] num_rows Total number of rows to read
 * @param[in] min_row Minimum number of rows to read
 * @param[in] level_type_size Size in bytes of the type for level decoding
 * @param[in] kernel_mask Mask indicating the type of decoding kernel to launch.
 * @param[in] page_mask Boolean vector indicating which pages need to be decoded
 * @param[out] initial_str_offsets Vector to store the initial offsets for large nested string cols
 * @param[in] page_string_offset_indices Device span of page string offset indices
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void decode_page_data(cudf::detail::hostdevice_span<PageInfo> pages,
                      cudf::detail::hostdevice_span<ColumnChunkDesc const> chunks,
                      size_t num_rows,
                      size_t min_row,
                      int level_type_size,
                      decode_kernel_mask kernel_mask,
                      cudf::device_span<bool const> page_mask,
                      cudf::device_span<size_t> initial_str_offsets,
                      cudf::device_span<size_t const> page_string_offset_indices,
                      kernel_error::pointer error_code,
                      cuda::stream_ref stream);

/**
 * @brief Launches kernel for initializing encoder row group fragments
 *
 * These fragments are used to calculate row group boundaries.
 * Based on the number of rows in each fragment, populates the value count, the size of data in the
 * fragment, the number of unique values, and the data size of unique values.
 *
 * @param[out] frag Fragment array [column_id][fragment_id]
 * @param[in] col_desc Column description array [column_id]
 * @param[in] partitions Information about partitioning of table
 * @param[in] first_frag_in_part A Partition's offset into fragment array
 * @param[in] fragment_size Number of rows per fragment
 * @param[in] stream CUDA stream to use
 */
void InitRowGroupFragments(cudf::detail::device_2dspan<PageFragment> frag,
                           device_span<parquet_column_device_view const> col_desc,
                           device_span<partition_info const> partitions,
                           device_span<int const> first_frag_in_part,
                           uint32_t fragment_size,
                           cuda::stream_ref stream);

/**
 * @brief Launches kernel for calculating encoder page fragments with variable fragment sizes
 *
 * Based on the number of rows in each fragment, populates the value count, the size of data in the
 * fragment, the number of unique values, and the data size of unique values.
 *
 * This assumes an initial call to InitRowGroupFragments has been made.
 *
 * @param[out] frag Fragment array [fragment_id]
 * @param[in] column_frag_sizes Number of rows per fragment per column [column_id]
 * @param[in] stream CUDA stream to use
 */
void CalculatePageFragments(device_span<PageFragment> frag,
                            device_span<size_type const> column_frag_sizes,
                            cuda::stream_ref stream);

/**
 * @brief Launches kernel for initializing fragment statistics groups with variable fragment sizes
 *
 * @param[out] groups Statistics groups [total_fragments]
 * @param[in] fragments Page fragments [total_fragments]
 * @param[in] stream CUDA stream to use
 */
void InitFragmentStatistics(device_span<statistics_group> groups,
                            device_span<PageFragment const> fragments,
                            cuda::stream_ref stream);

/**
 * @brief Launches kernel for initializing encoder data pages
 *
 * @param[in,out] chunks Column chunks [rowgroup][column]
 * @param[out] pages Encode page array (null if just counting pages)
 * @param[out] page_sizes Page sizes in bytes
 * @param[in] comp_page_sizes Compressed page sizes in bytes
 * @param[in] col_desc Column description array [column_id]
 * @param[in] num_columns Number of columns
 * @param[in] max_page_size_bytes Maximum uncompressed page size in bytes
 * @param[in] max_page_size_rows Maximum number of rows per page
 * @param[in] page_align Required alignment for uncompressed pages
 * @param[in] write_v2_headers True if V2 page headers should be written
 * @param[in] write_page_stats True if statistics are to be written to the data page headers. When
 * false, no space is reserved for them in the page headers
 * @param[in] stats_len_limit Max length of the string/binary min/max values encoded in any
 * statistics, used to bound the space reserved for them. 0 if unbounded
 * @param[in] page_grstats Setup for page-level stats
 * @param[in] chunk_grstats Setup for chunk-level stats
 * @param[out] error_code Error code for kernel failures
 * @param[in] stream CUDA stream to use
 */
void InitEncoderPages(cudf::detail::device_2dspan<EncColumnChunk> chunks,
                      device_span<EncPage> pages,
                      device_span<size_type> page_sizes,
                      device_span<size_type const> comp_page_sizes,
                      device_span<parquet_column_device_view const> col_desc,
                      int32_t num_columns,
                      size_t max_page_size_bytes,
                      size_type max_page_size_rows,
                      uint32_t page_align,
                      bool write_v2_headers,
                      bool write_page_stats,
                      int32_t stats_len_limit,
                      statistics_merge_group* page_grstats,
                      statistics_merge_group* chunk_grstats,
                      kernel_error::pointer error_code,
                      cuda::stream_ref stream);

/**
 * @brief Launches kernel for packing column data into parquet pages
 *
 * If compression is to be used, `comp_in`, `comp_out`, and `comp_res` will be initialized for
 * use in subsequent compression operations.
 *
 * @param[in,out] pages Device array of EncPages (unordered)
 * @param[in] write_v2_headers True if V2 page headers should be written
 * @param[out] comp_in Compressor input buffers
 * @param[out] comp_out Compressor output buffers
 * @param[out] comp_res Compressor results
 * @param[out] error_code Error code set to `PAGE_DATA_OVERRUN` if a page's encoded data exceeds
 * its buffer
 * @param[in] stream CUDA stream to use
 * @param[in] mr Memory resources used for temporary allocations
 */
void EncodePages(device_span<EncPage> pages,
                 bool write_v2_headers,
                 device_span<device_span<uint8_t const>> comp_in,
                 device_span<device_span<uint8_t>> comp_out,
                 device_span<cudf::io::detail::codec_exec_result> comp_res,
                 kernel_error::pointer error_code,
                 cuda::stream_ref stream,
                 cudf::memory_resources mr);

/**
 * @brief Launches kernel to make the compressed vs uncompressed chunk-level decision
 *
 * Also calculates the set of page encodings used for each chunk.
 *
 * @param[in,out] chunks Column chunks (updated with actual compressed/uncompressed sizes)
 * @param[in] page_level_compression If true, V2 pages can independently decide compression
 * @param[in] stream CUDA stream to use
 */
void decide_compression(device_span<EncColumnChunk> chunks,
                        bool page_level_compression,
                        cuda::stream_ref stream);

/**
 * @brief Launches kernel to encode page headers
 *
 * @param[in,out] pages Device array of EncPages
 * @param[in] comp_res Compressor status
 * @param[in] page_stats Optional page-level statistics to be included in page header
 * @param[in] chunk_stats Optional chunk-level statistics to be encoded
 * @param[in] statistics_truncate_length Max length of min/max values in chunk and page statistics
 * @param[in] stream CUDA stream to use
 */
void EncodePageHeaders(device_span<EncPage> pages,
                       device_span<cudf::io::detail::codec_exec_result const> comp_res,
                       device_span<statistics_chunk const> page_stats,
                       statistics_chunk const* chunk_stats,
                       int32_t statistics_truncate_length,
                       cuda::stream_ref stream);

/**
 * @brief Launches kernel to gather pages to a single contiguous block per chunk
 *
 * @param[in,out] chunks Column chunks
 * @param[in] stream CUDA stream to use
 */
void GatherPages(device_span<EncColumnChunk> chunks, cuda::stream_ref stream);

/**
 * @brief Launches kernel to calculate ColumnIndex information per chunk
 *
 * @param[in,out] chunks Column chunks
 * @param[in] column_stats Page-level statistics to be encoded
 * @param[in] column_index_truncate_length Max length of min/max values
 * @param[in] statistics_truncate_length Max length of min/max values in chunk and page statistics,
 * used to omit the column index of fixed-length values too wide for the chunk statistics
 * @param[in] stats_len_limit Max length of the min/max values reserved for in any statistics, used
 * to write a max in full if it cannot be truncated to a valid upper bound
 * @param[in] stream CUDA stream to use
 */
void EncodeColumnIndexes(device_span<EncColumnChunk> chunks,
                         device_span<statistics_chunk const> column_stats,
                         int32_t column_index_truncate_length,
                         int32_t statistics_truncate_length,
                         int32_t stats_len_limit,
                         cuda::stream_ref stream);

}  // namespace cudf::io::parquet::detail
