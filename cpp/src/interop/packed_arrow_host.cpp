/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "arrow_utilities.hpp"

#include <cudf/contiguous_split.hpp>
#include <cudf/detail/contiguous_split.hpp>
#include <cudf/detail/interop.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/cmath>
#include <cuda/std/concepts>

#include <nanoarrow/nanoarrow.h>
#include <nanoarrow/nanoarrow.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cudf::experimental {
namespace {

using cudf::detail::chars_buffer_idx;
using cudf::detail::fixed_width_data_buffer_idx;
using cudf::detail::validity_buffer_idx;
using metadata_column = packed_metadata_view::column_view;

/**
 * @brief Return the regions of a packed table, which must all be uncompressed.
 *
 * @throw std::invalid_argument if a region is compressed
 *
 * @param metadata The packed metadata
 * @return The regions from `get_packed_region_info`
 */
std::vector<pack_region> uncompressed_regions(std::span<uint8_t const> metadata)
{
  auto regions = get_packed_region_info(metadata);
  CUDF_EXPECTS(
    std::ranges::all_of(regions,
                        [](auto const& region) { return region.codec == pack_compression::none; }),
    "Compressed packed data is not supported",
    std::invalid_argument);
  return regions;
}

/**
 * @brief Check that the row and null counts of `col` are consistent.
 *
 * @throw std::invalid_argument if a count is negative, the null count exceeds the row count, or
 * the column has nulls but no null mask
 *
 * @param col Metadata of the column
 */
void check_counts(metadata_column const& col)
{
  CUDF_EXPECTS(
    col.num_rows() >= 0 && col.null_count() >= 0 && col.null_count() <= col.num_rows() &&
      (col.null_count() == 0 || cudf::detail::packed_metadata_access::null_mask_offset(col) != -1),
    "Packed metadata is malformed",
    std::invalid_argument);
}

/**
 * @brief Check that the children of `col` match its type.
 *
 * A strings column with rows has one child, and its offsets child, if any, is INT32 or INT64.
 * A dictionary column has no children, or an indices child of an index type with as many rows as
 * `col`, and a keys child. A lists column has no children, or an INT32 offsets child and an
 * element child. Offsets and dictionary indices have no nulls. The children of a structs column
 * have as many rows as `col`.
 *
 * @throw std::invalid_argument if the children of `col` do not match its type
 *
 * @param col Metadata of the column
 */
void check_children(metadata_column const& col)
{
  switch (col.type().id()) {
    case type_id::STRING:
      CUDF_EXPECTS(col.num_rows() == 0 || col.num_children() == 1,
                   "Packed metadata is malformed",
                   std::invalid_argument);
      if (col.num_children() > 0) {
        auto const offsets      = col.child(strings_column_view::offsets_column_index);
        auto const offsets_type = offsets.type().id();
        CUDF_EXPECTS((offsets_type == type_id::INT32 || offsets_type == type_id::INT64) &&
                       offsets.null_count() == 0,
                     "Packed metadata is malformed",
                     std::invalid_argument);
      }
      break;
    case type_id::DICTIONARY32:
      CUDF_EXPECTS(col.num_children() == 0 || col.num_children() == 2,
                   "Packed metadata is malformed",
                   std::invalid_argument);
      if (col.num_children() == 2) {
        auto const indices = col.child(0);
        CUDF_EXPECTS(is_index_type(indices.type()) && indices.num_rows() == col.num_rows() &&
                       indices.null_count() == 0,
                     "Packed metadata is malformed",
                     std::invalid_argument);
      }
      break;
    case type_id::LIST:
      CUDF_EXPECTS(col.num_children() == 0 || col.num_children() == 2,
                   "Packed metadata is malformed",
                   std::invalid_argument);
      if (col.num_children() > 0) {
        auto const offsets = col.child(lists_column_view::offsets_column_index);
        CUDF_EXPECTS(offsets.type().id() == type_id::INT32 && offsets.null_count() == 0,
                     "Packed metadata is malformed",
                     std::invalid_argument);
      }
      break;
    case type_id::STRUCT:
      std::ranges::for_each(std::views::iota(0, col.num_children()), [&](size_type i) {
        CUDF_EXPECTS(col.child(i).num_rows() == col.num_rows(),
                     "Packed metadata is malformed",
                     std::invalid_argument);
      });
      break;
    default: break;
  }
}

/**
 * @brief Check that the non-null dictionary indices of an Arrow array are in `[0, num_keys)`.
 */
struct check_dictionary_indices_fn {
  /**
   * @brief Check the indices of `out`, of type `T`.
   *
   * @throw std::invalid_argument if a non-null index is outside of the keys
   *
   * @param out The dictionary array, with its indices and validity
   * @param nulls The number of nulls of `out`
   * @param num_keys The number of keys
   */
  template <cudf::concepts::index_type T>
  void operator()(ArrowArray* out, size_type nulls, size_type num_keys) const
  {
    if (out->length == 0) { return; }
    auto const* indices =
      reinterpret_cast<T const*>(ArrowArrayBuffer(out, fixed_width_data_buffer_idx)->data);
    auto const* valid = nulls > 0 ? ArrowArrayValidityBitmap(out)->buffer.data : nullptr;
    CUDF_EXPECTS(std::ranges::all_of(std::views::iota(int64_t{0}, out->length),
                                     [&](int64_t i) {
                                       return (valid != nullptr && !ArrowBitGet(valid, i)) ||
                                              (std::cmp_greater_equal(indices[i], 0) &&
                                               std::cmp_less(indices[i], num_keys));
                                     }),
                 "Packed data has a dictionary index outside of the keys",
                 std::invalid_argument);
  }

  /**
   * @brief Reject indices of a type that is not an index type, which `check_children` prevents.
   */
  template <typename T>
  void operator()(ArrowArray*, size_type, size_type) const
    requires(!cudf::concepts::index_type<T>)
  {
    CUDF_FAIL("Dictionary indices must have an index type");
  }
};

/**
 * @brief The regions of a packed table in host memory, by column path and kind.
 */
class packed_regions {
 public:
  /**
   * @brief Read the regions of a packed table from its metadata.
   *
   * @throw std::invalid_argument if a region is compressed
   * @throw std::invalid_argument if two regions have the same column path and kind
   *
   * @param metadata The packed metadata
   * @param data The packed payload in host memory
   */
  packed_regions(std::span<uint8_t const> metadata, std::span<uint8_t const> data) : _data{data}
  {
    for (auto const& region : uncompressed_regions(metadata)) {
      auto const& info = region.info();
      [[maybe_unused]] auto const [_, inserted] =
        _regions.emplace(std::tuple{info.column_path, info.kind}, info);
      CUDF_EXPECTS(inserted, "Packed metadata is malformed", std::invalid_argument);
    }
  }

  /**
   * @brief Return the first `bytes` bytes of the region of `kind` of the column at `path`.
   *
   * @throw cudf::logic_error if `bytes` is zero, since a buffer without bytes has no region
   * @throw std::invalid_argument if the metadata has no such region
   * @throw std::out_of_range if the bytes are outside of the region or of the payload
   *
   * @param path Path of the column, as in `pack_region_info::column_path`
   * @param kind Kind of the region
   * @param bytes Number of bytes to read
   * @return Pointer to the bytes in the payload
   */
  [[nodiscard]] uint8_t const* buffer(std::vector<size_type> const& path,
                                      pack_region_kind kind,
                                      std::size_t bytes) const
  {
    CUDF_EXPECTS(bytes > 0, "A buffer without bytes has no region");
    auto const it = _regions.find(std::tie(path, kind));
    CUDF_EXPECTS(it != _regions.end(), "Packed metadata is malformed", std::invalid_argument);
    auto const offset = it->second.uncompressed_offset;
    CUDF_EXPECTS(bytes <= it->second.uncompressed_bytes && offset <= _data.size() &&
                   bytes <= _data.size() - offset,
                 "Packed metadata refers to bytes outside of the packed data",
                 std::out_of_range);
    return _data.data() + offset;
  }

 private:
  std::span<uint8_t const> _data;
  // `std::less<>` looks up a `std::tie` of a path and kind without copying the path
  std::map<std::tuple<std::vector<size_type>, pack_region_kind>, pack_region_info, std::less<>>
    _regions;
};

/**
 * @brief Builds Arrow host arrays from the metadata and regions of a packed table.
 *
 * Produces the same arrays as `cudf::to_arrow_host`.
 *
 * Every buffer is copied as is, except booleans, which are converted to bits.
 *
 * When `empty` is true, the column and its children are converted with no rows. This is used for
 * the keys of an empty dictionary.
 */
class packed_to_arrow {
 public:
  /**
   * @brief Construct a converter that reads from `regions`.
   *
   * @param regions The regions of the packed table
   */
  explicit packed_to_arrow(packed_regions const& regions) : _regions{regions} {}

  /**
   * @brief Convert the column `col` at `path` to `out`.
   *
   * Dispatches on the type of `col` to the private converters.
   *
   * @param col Metadata of the column
   * @param path Path of the column
   * @param empty Whether to convert the column without rows
   * @param out The array to fill
   */
  void convert(metadata_column const& col,
               std::vector<size_type> const& path,
               bool empty,
               ArrowArray* out) const
  {
    check_counts(col);
    check_children(col);
    auto const rows  = empty ? 0 : col.num_rows();
    auto const nulls = empty ? 0 : col.null_count();
    switch (col.type().id()) {
      case type_id::EMPTY: init(out, NANOARROW_TYPE_NA, rows, nulls); break;
      case type_id::BOOL8: bools(path, rows, nulls, out); break;
      case type_id::STRING: strings(col, path, rows, nulls, out); break;
      case type_id::LIST: lists(col, path, rows, nulls, empty, out); break;
      case type_id::STRUCT: structs(col, path, rows, nulls, empty, out); break;
      case type_id::DICTIONARY32: dictionary(col, path, rows, nulls, out); break;
      default: fixed_width(col.type(), path, rows, nulls, out); break;
    }
  }

 private:
  /**
   * @brief Initialize `out` as an Arrow array of `type` with `rows` rows and `nulls` nulls.
   *
   * @param out The array to initialize
   * @param type The Arrow storage type
   * @param rows The number of rows
   * @param nulls The number of nulls
   */
  static void init(ArrowArray* out, ArrowType type, size_type rows, size_type nulls)
  {
    NANOARROW_THROW_NOT_OK(ArrowArrayInitFromType(out, type));
    out->length     = rows;
    out->null_count = nulls;
  }

  /**
   * @brief Append the first `bytes` bytes of a region to `buffer`.
   *
   * Appends nothing if `bytes` is zero.
   *
   * @param buffer The buffer to append to
   * @param path Path of the column
   * @param kind Kind of the region
   * @param bytes The number of bytes
   */
  void copy_to(ArrowBuffer* buffer,
               std::vector<size_type> const& path,
               pack_region_kind kind,
               std::size_t bytes) const
  {
    if (bytes > 0) {
      NANOARROW_THROW_NOT_OK(
        ArrowBufferAppend(buffer, _regions.buffer(path, kind, bytes), static_cast<int64_t>(bytes)));
    }
  }

  /**
   * @brief Copy the null mask of the column at `path` into the validity bitmap of `out`.
   *
   * Does nothing if the column has no nulls.
   *
   * @throw std::invalid_argument if the null mask does not have `nulls` nulls
   *
   * @param path Path of the column
   * @param rows The number of rows
   * @param nulls The number of nulls
   * @param out The array to fill
   */
  void validity(std::vector<size_type> const& path,
                size_type rows,
                size_type nulls,
                ArrowArray* out) const
  {
    if (nulls == 0) { return; }
    auto const bytes = cuda::ceil_div(static_cast<std::size_t>(rows), std::size_t{8});
    auto const* src  = _regions.buffer(path, pack_region_kind::validity, bytes);
    auto* bitmap     = ArrowArrayValidityBitmap(out);
    NANOARROW_THROW_NOT_OK(ArrowBitmapResize(bitmap, rows, 0));
    std::memcpy(bitmap->buffer.data, src, bytes);
    CUDF_EXPECTS(rows - ArrowBitCountSet(bitmap->buffer.data, 0, rows) == nulls,
                 "Packed data has a null mask that does not match its null count",
                 std::invalid_argument);
  }

  /**
   * @brief Copy the `rows + 1` offsets of the column at `path` into the offsets buffer of `out`.
   *
   * With no rows, writes a single zero offset, as `cudf::to_arrow_host` does.
   *
   * @throw std::invalid_argument if the first offset is negative or the offsets decrease
   *
   * @tparam T The offset type
   * @param path Path of the column
   * @param rows The number of rows
   * @param out The array to fill
   * @return The last offset
   */
  template <cuda::std::integral T>
  T offsets(std::vector<size_type> const& path, size_type rows, ArrowArray* out) const
  {
    auto* buffer = ArrowArrayBuffer(out, fixed_width_data_buffer_idx);
    if (rows == 0) {
      T const zero{0};
      NANOARROW_THROW_NOT_OK(ArrowBufferAppend(buffer, &zero, sizeof(T)));
      return zero;
    }
    auto const num_offsets = static_cast<std::size_t>(rows) + 1;
    copy_to(buffer, path, pack_region_kind::offsets, num_offsets * sizeof(T));
    auto const values = std::span<T const>{reinterpret_cast<T const*>(buffer->data), num_offsets};
    CUDF_EXPECTS(values.front() >= 0 && std::ranges::is_sorted(values),
                 "Packed data has negative or decreasing offsets",
                 std::invalid_argument);
    return values.back();
  }

  /**
   * @brief Convert the fixed-width column at `path`.
   */
  void fixed_width(data_type type,
                   std::vector<size_type> const& path,
                   size_type rows,
                   size_type nulls,
                   ArrowArray* out) const
  {
    CUDF_EXPECTS(is_fixed_width(type), "Packed metadata is malformed", std::invalid_argument);
    init(out, detail::id_to_arrow_storage_type(type.id()), rows, nulls);
    validity(path, rows, nulls, out);
    auto const bytes = static_cast<std::size_t>(rows) * size_of(type);
    copy_to(
      ArrowArrayBuffer(out, fixed_width_data_buffer_idx), path, pack_region_kind::data, bytes);
  }

  /**
   * @brief Convert the boolean column at `path`, one bit per value.
   */
  void bools(std::vector<size_type> const& path,
             size_type rows,
             size_type nulls,
             ArrowArray* out) const
  {
    init(out, NANOARROW_TYPE_BOOL, rows, nulls);
    validity(path, rows, nulls, out);
    auto const num_rows = static_cast<std::size_t>(rows);
    if (num_rows == 0) { return; }
    auto const* src = _regions.buffer(path, pack_region_kind::data, num_rows);
    auto* buffer    = ArrowArrayBuffer(out, fixed_width_data_buffer_idx);
    NANOARROW_THROW_NOT_OK(
      ArrowBufferResize(buffer, static_cast<int64_t>(cuda::ceil_div(num_rows, std::size_t{8})), 0));
    std::memset(buffer->data, 0, static_cast<std::size_t>(buffer->size_bytes));
    std::ranges::for_each(std::views::iota(std::size_t{0}, num_rows), [&](std::size_t i) {
      if (src[i] != 0) { ArrowBitSet(buffer->data, static_cast<int64_t>(i)); }
    });
  }

  /**
   * @brief Convert the strings column at `path` to a string or large string array.
   */
  void strings(metadata_column const& col,
               std::vector<size_type> const& path,
               size_type rows,
               size_type nulls,
               ArrowArray* out) const
  {
    auto const large =
      col.num_children() > 0 &&
      col.child(strings_column_view::offsets_column_index).type().id() == type_id::INT64;
    init(out, large ? NANOARROW_TYPE_LARGE_STRING : NANOARROW_TYPE_STRING, rows, nulls);
    validity(path, rows, nulls, out);
    auto const chars_size = large ? offsets<int64_t>(path, rows, out)
                                  : static_cast<int64_t>(offsets<int32_t>(path, rows, out));
    copy_to(ArrowArrayBuffer(out, chars_buffer_idx),
            path,
            pack_region_kind::string_characters,
            static_cast<std::size_t>(chars_size));
  }

  /**
   * @brief Convert the lists column at `path` and its child.
   */
  void lists(metadata_column const& col,
             std::vector<size_type> const& path,
             size_type rows,
             size_type nulls,
             bool empty,
             ArrowArray* out) const
  {
    init(out, NANOARROW_TYPE_LIST, rows, nulls);
    NANOARROW_THROW_NOT_OK(ArrowArrayAllocateChildren(out, 1));
    validity(path, rows, nulls, out);
    auto const last_offset = offsets<int32_t>(path, rows, out);
    CUDF_EXPECTS(last_offset <= col.child(lists_column_view::child_column_index).num_rows(),
                 "Packed data has a list offset outside of the child",
                 std::invalid_argument);
    convert_child(col, lists_column_view::child_column_index, path, empty, out->children[0]);
  }

  /**
   * @brief Convert the structs column at `path` and its children.
   */
  void structs(metadata_column const& col,
               std::vector<size_type> const& path,
               size_type rows,
               size_type nulls,
               bool empty,
               ArrowArray* out) const
  {
    init(out, NANOARROW_TYPE_STRUCT, rows, nulls);
    NANOARROW_THROW_NOT_OK(ArrowArrayAllocateChildren(out, col.num_children()));
    validity(path, rows, nulls, out);
    std::ranges::for_each(std::views::iota(0, col.num_children()), [&](size_type i) {
      convert_child(col, i, path, empty, out->children[i]);
    });
  }

  /**
   * @brief Convert the dictionary column at `path`, with the keys as its dictionary.
   */
  void dictionary(metadata_column const& col,
                  std::vector<size_type> const& path,
                  size_type rows,
                  size_type nulls,
                  ArrowArray* out) const
  {
    auto const has_children = col.num_children() == 2;
    auto const indices_type = has_children ? col.child(0).type() : data_type{type_id::INT32};
    init(out, detail::id_to_arrow_type(indices_type.id()), rows, nulls);
    NANOARROW_THROW_NOT_OK(ArrowArrayAllocateDictionary(out));
    validity(path, rows, nulls, out);
    auto const bytes  = static_cast<std::size_t>(rows) * size_of(indices_type);
    auto indices_path = path;
    if (has_children) { indices_path.push_back(0); }
    copy_to(ArrowArrayBuffer(out, fixed_width_data_buffer_idx),
            indices_path,
            pack_region_kind::data,
            bytes);
    if (!has_children) {
      init(out->dictionary, NANOARROW_TYPE_INT64, 0, 0);
      return;
    }
    type_dispatcher(
      indices_type, check_dictionary_indices_fn{}, out, nulls, col.child(1).num_rows());
    // Like `cudf::to_arrow_host`, an empty column has no keys
    convert_child(col, 1, path, rows == 0, out->dictionary);
  }

  /**
   * @brief Convert child `i` of the column `col` at `path`.
   */
  void convert_child(metadata_column const& col,
                     size_type i,
                     std::vector<size_type> const& path,
                     bool empty,
                     ArrowArray* out) const
  {
    auto child_path = path;
    child_path.push_back(i);
    convert(col.child(i), child_path, empty, out);
  }

  packed_regions const& _regions;
};

/**
 * @brief A range of rows of an Arrow array, checked by `ArrowArrayViewSetArray`.
 */
struct arrow_slice {
  ArrowArrayView const* view = nullptr;  ///< The checked view of the array
  int64_t offset             = 0;  ///< First row in the buffers, including the array's own offset
  int64_t length             = 0;  ///< Number of rows
};

/**
 * @brief What a column writes into its data buffer.
 */
enum class data_kind : uint8_t {
  fixed_width        = 0,  ///< The fixed-width values
  boolean            = 1,  ///< Arrow bits unpacked to one byte per row
  string             = 2,  ///< The chars of an Arrow string or large string array
  string_view        = 3,  ///< The chars of an Arrow string view array, where null rows have none
  offsets            = 4,  ///< The offsets of a string or list column, rebased to start at zero
  parent             = 5,  ///< Nothing, the data is in the children
  dictionary_indices = 6,  ///< The dictionary indices, converted to a signed type
};

/**
 * @brief Where the values of an offsets column come from.
 */
enum class offsets_source : uint8_t {
  int32       = 0,  ///< The INT32 offsets of an Arrow string or list array
  int64       = 1,  ///< The INT64 offsets of an Arrow large string or large list array
  fixed_size  = 2,  ///< Computed from the width of an Arrow fixed-size list
  string_view = 3,  ///< Computed from the lengths of an Arrow string view array
};

/**
 * @brief A column of the packed table, with its Arrow source and its place in the payload.
 *
 * The buffers of the packed payload follow the order of `cudf::pack`: for every column in
 * depth-first order, its null mask (if any), then its data, then its children. Every buffer
 * starts at a multiple of `cudf::detail::split_align`.
 */
struct column_node {
  data_kind kind{};                ///< What the column writes into its data buffer
  data_type type{type_id::EMPTY};  ///< Type recorded in the metadata
  arrow_slice slice{};             ///< Rows of the Arrow source
  size_type size{};                ///< Row count recorded in the metadata
  size_type null_count{};          ///< Null count recorded in the metadata
  bool has_mask{};                 ///< Write a null mask
  std::vector<uint8_t> mask;       ///< The null mask, if not the Arrow validity of `slice`
  bool skip_nulls{};               ///< For string views and their offsets: null rows have no chars
  std::size_t data_bytes{};        ///< Size of the data buffer, without padding
  offsets_source source{};         ///< For offsets columns
  int32_t width{};                 ///< For the offsets of a fixed-size list
  data_type storage{type_id::EMPTY};  ///< For dictionary indices: the Arrow indices type
  int64_t chars_begin{};              ///< For strings: the first byte of the chars
  std::vector<column_node> children;  ///< Child columns, in the order of `cudf::pack`
  std::size_t mask_offset{};          ///< Offset of the null mask in the payload
  std::size_t data_offset{};          ///< Offset of the data buffer in the payload
};

/**
 * @brief Buffer `i` of `p`, indexed from the physical start of the buffers.
 */
uint8_t const* arrow_buffer(arrow_slice const& p, int i)
{
  return p.view->buffer_views[i].data.as_uint8;
}

/**
 * @brief The number of nulls in `p`.
 */
int64_t null_count(arrow_slice const& p)
{
  auto const* bits = arrow_buffer(p, validity_buffer_idx);
  if (p.length == 0 || bits == nullptr || p.view->null_count == 0) { return 0; }
  return p.length - ArrowBitCountSet(bits, p.offset, p.length);
}

/**
 * @brief Copy `length` bits from bit `src_bit` of `src` to the start of `dst`.
 *
 * An Arrow array, such as a slice of a Polars frame, can start at any row, so its validity is
 * shifted to start at bit zero. libcudf's `copy_bitmask` does this on the device and nanoarrow
 * only sets single bits, so this shifts a byte at a time on the host. The bits of `dst` after
 * `length` are cleared.
 */
void copy_bits(uint8_t* dst, uint8_t const* src, int64_t src_bit, int64_t length)
{
  if (length == 0) { return; }
  auto const* in       = src + src_bit / 8;
  auto const shift     = static_cast<int>(src_bit % 8);
  auto const out_bytes = cuda::ceil_div(length, int64_t{8});
  if (shift == 0) {
    std::memcpy(dst, in, static_cast<std::size_t>(out_bytes));
  } else {
    // The input is not read past its last bit, which can be in the last byte of the buffer
    auto const in_bytes = cuda::ceil_div(shift + length, int64_t{8});
    std::ranges::for_each(std::views::iota(int64_t{0}, out_bytes), [&](int64_t i) {
      auto const high = i + 1 < in_bytes ? in[i + 1] << (8 - shift) : 0;
      dst[i]          = static_cast<uint8_t>((in[i] >> shift) | high);
    });
  }
  if (length % 8 != 0) { dst[out_bytes - 1] &= static_cast<uint8_t>((1 << (length % 8)) - 1); }
}

/**
 * @brief The validity of `slice` as a bitmask that starts at bit zero.
 */
std::vector<uint8_t> validity_bits(arrow_slice const& slice)
{
  std::vector<uint8_t> out(static_cast<std::size_t>(cuda::ceil_div(slice.length, int64_t{8})));
  copy_bits(out.data(), arrow_buffer(slice, validity_buffer_idx), slice.offset, slice.length);
  return out;
}

/**
 * @brief Offset `i` of a string or list array, indexed from the physical start of the buffers.
 */
int64_t offset_at(arrow_slice const& p, int64_t i, bool large)
{
  auto const& offsets = p.view->buffer_views[fixed_width_data_buffer_idx].data;
  return large ? offsets.as_int64[i] : static_cast<int64_t>(offsets.as_int32[i]);
}

/**
 * @brief The begin and end of the child or chars range of a slice of a string or list array.
 */
std::pair<int64_t, int64_t> child_range(arrow_slice const& p, bool large)
{
  if (p.length == 0) { return {0, 0}; }
  auto const begin = offset_at(p, p.offset, large);
  auto const end   = offset_at(p, p.offset + p.length, large);
  // nanoarrow checks the first and last offsets of the whole array, not of a slice of it
  CUDF_EXPECTS(0 <= begin && begin <= end, "Arrow offsets are out of order", std::invalid_argument);
  return {begin, end};
}

/**
 * @brief The bytes of row `i` of a slice of a string view array, counting from its first row, or
 * none for a null row when `skip_nulls`.
 */
ArrowStringView view_string(arrow_slice const& p, int64_t i, bool skip_nulls)
{
  auto const row = p.offset - p.view->offset + i;
  if (skip_nulls && ArrowArrayViewIsNull(p.view, row)) { return {nullptr, 0}; }
  // nanoarrow does not check the views, so each must name a data buffer and stay within it
  auto const& view = p.view->buffer_views[1].data.as_binary_view[p.offset + i];
  auto const valid = [&] {
    if (view.inlined.size < 0) { return false; }
    if (view.inlined.size <= NANOARROW_BINARY_VIEW_INLINE_SIZE) { return true; }
    auto const index = view.ref.buffer_index;
    return index >= 0 && index < p.view->n_variadic_buffers && view.ref.offset >= 0 &&
           p.view->variadic_buffers[index] != nullptr && p.view->variadic_buffer_sizes != nullptr &&
           int64_t{view.ref.offset} + view.ref.size <= p.view->variadic_buffer_sizes[index];
  }();
  CUDF_EXPECTS(valid, "A string view is outside of its data buffers", std::invalid_argument);
  return ArrowArrayViewGetStringUnsafe(p.view, row);
}

/**
 * @brief Plan the offsets child of a string or list column.
 *
 * @param src The rows of the parent column
 * @param rows The row count of the parent column
 * @param id The type of the offsets
 * @param source Where the values of the offsets come from
 * @param width For a fixed-size list, the number of child rows per row
 */
column_node make_offsets_node(
  arrow_slice const& src, size_type rows, type_id id, offsets_source source, int32_t width = 0)
{
  column_node node;
  node.kind       = data_kind::offsets;
  node.type       = data_type{id};
  node.slice      = src;
  node.size       = rows > 0 ? rows + 1 : 0;
  node.source     = source;
  node.width      = width;
  node.data_bytes = static_cast<std::size_t>(node.size) * size_of(node.type);
  return node;
}

/**
 * @brief Whether `pack_from_arrow_host` can pack an Arrow array of type `type`.
 *
 * Lists the Arrow types whose layout `plan_column` handles, so a type that
 * `cudf::detail::arrow_to_cudf_type` learns later is rejected until it is handled here.
 */
bool is_packable_arrow_type(ArrowType type)
{
  switch (type) {
    case NANOARROW_TYPE_BOOL:
    case NANOARROW_TYPE_INT8:
    case NANOARROW_TYPE_INT16:
    case NANOARROW_TYPE_INT32:
    case NANOARROW_TYPE_INT64:
    case NANOARROW_TYPE_UINT8:
    case NANOARROW_TYPE_UINT16:
    case NANOARROW_TYPE_UINT32:
    case NANOARROW_TYPE_UINT64:
    case NANOARROW_TYPE_FLOAT:
    case NANOARROW_TYPE_DOUBLE:
    case NANOARROW_TYPE_DATE32:
    case NANOARROW_TYPE_TIMESTAMP:
    case NANOARROW_TYPE_DURATION:
    case NANOARROW_TYPE_DECIMAL32:
    case NANOARROW_TYPE_DECIMAL64:
    case NANOARROW_TYPE_DECIMAL128:
    case NANOARROW_TYPE_STRING:
    case NANOARROW_TYPE_LARGE_STRING:
    case NANOARROW_TYPE_STRING_VIEW:
    case NANOARROW_TYPE_LIST:
    case NANOARROW_TYPE_LARGE_LIST:
    case NANOARROW_TYPE_FIXED_SIZE_LIST:
    case NANOARROW_TYPE_STRUCT:
    case NANOARROW_TYPE_DICTIONARY: return true;
    default: return false;
  }
}

/**
 * @brief Plan a column from its Arrow schema and rows.
 *
 * Follows the choices of `cudf::from_arrow_host` for the type of offsets and dictionary
 * indices and how children are sliced, so that the packed data is the same as `cudf::pack` of
 * the table that `cudf::from_arrow_host` returns. Unlike `cudf::from_arrow_host`, a column has
 * a null mask only if it has nulls.
 *
 * @param schema The Arrow schema of the column
 * @param src The rows of the column
 * @param skip_mask Ignore the Arrow validity, as for dictionary keys
 * @param empty Plan the column of a table without rows, as `cudf::pack` does with `empty_like`
 * @param parent_mask For a child of a struct with nulls, the null mask of the struct, starting
 * at bit zero, and empty otherwise
 */
column_node plan_column(ArrowSchema const* schema,
                        arrow_slice src,
                        bool skip_mask,
                        bool empty,
                        std::span<uint8_t const> parent_mask = {})
{
  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));
  CUDF_EXPECTS(
    is_packable_arrow_type(view.type),
    std::string{"Unsupported Arrow type for pack_from_arrow_host: "} + ArrowTypeString(view.type),
    cudf::data_type_error);
  auto const type = detail::arrow_to_cudf_type(&view);

  column_node node;
  node.type       = type;
  node.slice      = src;
  node.size       = detail::checked_row_count(src.length,
                                        type.id() == type_id::STRING || type.id() == type_id::LIST);
  node.null_count = skip_mask ? 0 : static_cast<size_type>(null_count(src));
  if (!parent_mask.empty()) {
    // `cudf::make_structs_column` gives the children of a struct the nulls of the struct
    node.mask.assign(parent_mask.begin(), parent_mask.end());
    if (node.null_count > 0) {
      std::ranges::transform(node.mask, validity_bits(src), node.mask.begin(), std::bit_and{});
    }
    node.null_count =
      static_cast<size_type>(src.length - ArrowBitCountSet(node.mask.data(), 0, src.length));
  } else if (type.id() == type_id::STRUCT && node.null_count > 0) {
    // The children of a struct get its nulls
    node.mask = validity_bits(src);
  }
  node.has_mask = node.null_count > 0;
  if (!node.has_mask) { node.mask.clear(); }

  switch (type.id()) {
    case type_id::BOOL8:
      node.kind       = data_kind::boolean;
      node.data_bytes = static_cast<std::size_t>(node.size);
      break;
    case type_id::STRING: {
      if (node.size == 0) {
        // `cudf::make_empty_column` has no offsets child
        node.kind = data_kind::string;
        break;
      }
      int64_t chars{0};
      if (view.type == NANOARROW_TYPE_STRING_VIEW) {
        node.kind       = data_kind::string_view;
        node.skip_nulls = node.has_mask;
        auto const rows = std::views::iota(int64_t{0}, src.length);
        chars =
          std::transform_reduce(rows.begin(), rows.end(), int64_t{0}, std::plus{}, [&](int64_t i) {
            return view_string(src, i, node.skip_nulls).size_bytes;
          });
      } else {
        node.kind               = data_kind::string;
        auto const large        = view.type == NANOARROW_TYPE_LARGE_STRING;
        auto const [begin, end] = child_range(src, large);
        // nanoarrow checks the chars up to the last offset of the whole array
        CUDF_EXPECTS(end <= offset_at(src, src.view->offset + src.view->length, large),
                     "String offsets are past the end of the chars",
                     std::invalid_argument);
        node.chars_begin = begin;
        chars            = end - begin;
      }
      // Arrow strings keep their offsets type, and string views get the offsets type of
      // `cudf::make_strings_column`
      auto const large_offsets = view.type == NANOARROW_TYPE_LARGE_STRING ||
                                 (view.type == NANOARROW_TYPE_STRING_VIEW &&
                                  chars >= cudf::strings::get_offset64_threshold());
      CUDF_EXPECTS(view.type != NANOARROW_TYPE_STRING_VIEW || !large_offsets ||
                     cudf::strings::is_large_strings_enabled(),
                   "Size of output exceeds the column size limit",
                   std::overflow_error);
      node.data_bytes   = static_cast<std::size_t>(chars);
      auto const source = view.type == NANOARROW_TYPE_STRING_VIEW    ? offsets_source::string_view
                          : view.type == NANOARROW_TYPE_LARGE_STRING ? offsets_source::int64
                                                                     : offsets_source::int32;
      node.children.push_back(
        make_offsets_node(src, node.size, large_offsets ? type_id::INT64 : type_id::INT32, source));
      // the string view sizes skip null rows the same way as the chars
      node.children.back().skip_nulls = node.skip_nulls;
      break;
    }
    case type_id::LIST: {
      node.kind              = data_kind::parent;
      auto const fixed_size  = detail::is_fixed_size_list(&view);
      auto const* child_view = src.view->children[0];
      arrow_slice child{child_view, 0, 0};
      if (fixed_size) {
        ArrowArray sliced = *src.view->array;
        sliced.offset     = src.offset;
        sliced.length     = src.length;
        auto const layout = detail::get_fixed_size_list_layout(&view, &sliced);
        child.offset      = child_view->offset + layout.child_offset;
        child.length      = layout.child_length;
      } else {
        auto const [begin, end] = child_range(src, view.type == NANOARROW_TYPE_LARGE_LIST);
        CUDF_EXPECTS(end <= child_view->length,
                     "List offsets are past the end of the child",
                     std::invalid_argument);
        child.offset = child_view->offset + begin;
        child.length = end - begin;
      }
      CUDF_EXPECTS(child.length <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                   "list offsets exceed 32-bit integer bounds",
                   std::overflow_error);
      auto const source = fixed_size                               ? offsets_source::fixed_size
                          : view.type == NANOARROW_TYPE_LARGE_LIST ? offsets_source::int64
                                                                   : offsets_source::int32;
      node.children.push_back(make_offsets_node(
        src, node.size, type_id::INT32, source, fixed_size ? view.fixed_size : 0));
      node.children.push_back(plan_column(schema->children[0], child, skip_mask, empty));
      break;
    }
    case type_id::STRUCT:
      node.kind = data_kind::parent;
      std::ranges::transform(std::views::iota(int64_t{0}, schema->n_children),
                             std::back_inserter(node.children),
                             [&](int64_t c) {
                               auto const* child = src.view->children[c];
                               return plan_column(schema->children[c],
                                                  {child, child->offset + src.offset, src.length},
                                                  false,
                                                  empty,
                                                  node.mask);
                             });
      break;
    case type_id::DICTIONARY32: {
      node.kind           = data_kind::parent;
      auto const* keys    = src.view->dictionary;
      auto const num_keys = detail::checked_row_count(keys->length);
      auto const types    = detail::get_dictionary_indices_types(view.storage_type, num_keys);
      // The keys of a cudf dictionary are not null, and the values of null Arrow string views
      // need not point into the data
      CUDF_EXPECTS(null_count({keys, keys->offset, keys->length}) == 0,
                   "Dictionary keys must not be null",
                   std::invalid_argument);
      column_node indices;
      indices.kind       = data_kind::dictionary_indices;
      indices.type       = types.output;
      indices.storage    = types.storage;
      indices.slice      = src;
      indices.size       = node.size;
      indices.data_bytes = static_cast<std::size_t>(node.size) * size_of(indices.type);
      node.children.push_back(std::move(indices));

      node.children.push_back(plan_column(
        schema->dictionary, {keys, keys->offset, empty ? 0 : keys->length}, true, empty));
      break;
    }
    default:
      CUDF_EXPECTS(
        is_fixed_width(type), "Unsupported type for pack_from_arrow_host", cudf::data_type_error);
      node.kind       = data_kind::fixed_width;
      node.data_bytes = static_cast<std::size_t>(node.size) * size_of(type);
      break;
  }
  return node;
}

/**
 * @brief Assign the payload offsets of the buffers of `node` and its children.
 */
void assign_offsets(column_node& node, std::size_t& cursor)
{
  // String views can point many rows at the same chars, so the payload can be far larger than
  // the input. The offsets in the metadata are `int64_t`.
  auto const advance = [&](std::size_t bytes) {
    CUDF_EXPECTS(bytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()) - cursor,
                 "Size of the packed data exceeds the size limit",
                 std::overflow_error);
    cursor += bytes;
  };
  if (node.has_mask) {
    node.mask_offset = cursor;
    advance(bitmask_allocation_size_bytes(node.size, detail::split_align));
  }
  node.data_offset = cursor;
  advance(cudf::detail::round_up_safe(node.data_bytes, detail::split_align));
  for (auto& child : node.children) {
    assign_offsets(child, cursor);
  }
}

/**
 * @brief Add the metadata of `node` and its children, as `cudf::pack` does.
 */
void add_metadata(column_node const& node, detail::metadata_builder& builder)
{
  // Parent columns have no data buffer, and other columns have one only if it is not empty
  builder.add_column_info_to_meta(node.type,
                                  node.size,
                                  node.null_count,
                                  node.data_bytes > 0 ? static_cast<int64_t>(node.data_offset) : -1,
                                  node.has_mask ? static_cast<int64_t>(node.mask_offset) : -1,
                                  static_cast<size_type>(node.children.size()));
  for (auto const& child : node.children) {
    add_metadata(child, builder);
  }
}

/**
 * @brief Copy the fixed-width values of `p`, each `size` bytes, to `dst`.
 */
void copy_values(uint8_t* dst, arrow_slice const& p, std::size_t size)
{
  auto const bytes = static_cast<std::size_t>(p.length) * size;
  if (bytes == 0) { return; }
  std::memcpy(dst, arrow_buffer(p, fixed_width_data_buffer_idx) + p.offset * size, bytes);
}

/**
 * @brief Write the offsets of `node`, rebased to start at zero.
 */
template <typename Out>
void write_offsets(column_node const& node, uint8_t* dst)
{
  if (node.size == 0) { return; }
  auto* out    = reinterpret_cast<Out*>(dst);
  auto const p = node.slice;
  switch (node.source) {
    case offsets_source::int32:
      detail::rebase_offsets(
        p.view->buffer_views[fixed_width_data_buffer_idx].data.as_int32, p.offset, p.length, out);
      break;
    case offsets_source::int64:
      detail::rebase_offsets(
        p.view->buffer_views[fixed_width_data_buffer_idx].data.as_int64, p.offset, p.length, out);
      break;
    case offsets_source::fixed_size:
      std::ranges::transform(std::views::iota(int64_t{0}, p.length + 1), out, [&](int64_t i) {
        return static_cast<Out>(i * node.width);
      });
      break;
    case offsets_source::string_view: {
      auto const rows = std::views::iota(int64_t{0}, p.length);
      out[0]          = 0;
      std::transform_inclusive_scan(rows.begin(), rows.end(), out + 1, std::plus{}, [&](int64_t i) {
        return static_cast<Out>(view_string(p, i, node.skip_nulls).size_bytes);
      });
      break;
    }
  }
}

/**
 * @brief Write the unsigned dictionary indices of `node`, of type `In`, as signed `Out`.
 */
template <typename In, typename Out>
void write_indices(column_node const& node, uint8_t* dst)
{
  auto const p = node.slice;
  auto const* in =
    reinterpret_cast<In const*>(arrow_buffer(p, fixed_width_data_buffer_idx)) + p.offset;
  std::ranges::transform(in, in + p.length, reinterpret_cast<Out*>(dst), [](In index) {
    return static_cast<Out>(index);
  });
}

/**
 * @brief Write the unsigned dictionary indices of `node` as signed `Out`.
 */
template <typename Out>
void write_indices(column_node const& node, uint8_t* dst)
{
  switch (node.storage.id()) {
    case type_id::UINT8: write_indices<uint8_t, Out>(node, dst); break;
    case type_id::UINT16: write_indices<uint16_t, Out>(node, dst); break;
    // `get_dictionary_indices_types` converts only UINT8 and UINT16 indices
    default: CUDF_FAIL("Unsupported dictionary indices conversion");
  }
}

/**
 * @brief Write the buffers of `node` and its children into `dst`, zeroing the padding.
 */
void write_column(column_node const& node, uint8_t* dst)
{
  auto const p = node.slice;
  if (node.has_mask) {
    auto* mask = dst + node.mask_offset;
    std::memset(mask, 0, bitmask_allocation_size_bytes(node.size, detail::split_align));
    if (node.mask.empty()) {
      copy_bits(mask, arrow_buffer(p, validity_buffer_idx), p.offset, p.length);
    } else {
      std::memcpy(mask, node.mask.data(), node.mask.size());
    }
  }

  auto* data = dst + node.data_offset;
  switch (node.kind) {
    case data_kind::fixed_width: copy_values(data, p, size_of(node.type)); break;
    case data_kind::boolean:
      ArrowBitsUnpackInt8(arrow_buffer(p, fixed_width_data_buffer_idx),
                          p.offset,
                          p.length,
                          reinterpret_cast<int8_t*>(data));
      break;
    case data_kind::string:
      if (node.data_bytes > 0) {
        std::memcpy(data, arrow_buffer(p, chars_buffer_idx) + node.chars_begin, node.data_bytes);
      }
      break;
    case data_kind::string_view: {
      std::size_t pos = 0;
      std::ranges::for_each(std::views::iota(int64_t{0}, p.length), [&](int64_t i) {
        auto const value = view_string(p, i, node.skip_nulls);
        if (value.size_bytes == 0) { return; }
        std::memcpy(data + pos, value.data, static_cast<std::size_t>(value.size_bytes));
        pos += static_cast<std::size_t>(value.size_bytes);
      });
      break;
    }
    case data_kind::offsets:
      if (node.type.id() == type_id::INT64) {
        write_offsets<int64_t>(node, data);
      } else {
        write_offsets<int32_t>(node, data);
      }
      break;
    case data_kind::dictionary_indices:
      if (size_of(node.storage) == size_of(node.type)) {
        // Every valid index fits in the signed type of the same width
        copy_values(data, p, size_of(node.type));
      } else if (node.type.id() == type_id::INT16) {
        write_indices<int16_t>(node, data);
      } else {
        write_indices<int32_t>(node, data);
      }
      break;
    case data_kind::parent: break;
  }
  auto const padded_bytes = cudf::detail::round_up_safe(node.data_bytes, detail::split_align);
  std::memset(data + node.data_bytes, 0, padded_bytes - node.data_bytes);

  for (auto const& child : node.children) {
    write_column(child, dst);
  }
}

/**
 * @brief The packed layout of a table given as an Arrow struct array.
 */
struct packed_plan {
  nanoarrow::UniqueArrayView input;  ///< Checked views of the input, which the columns point into
  std::vector<column_node> columns;  ///< The columns of the table
  size_type num_rows{};              ///< Number of rows of the table
  std::size_t data_bytes{};          ///< Size of the payload
};

/**
 * @brief The deepest nesting of an Arrow schema, as in Arrow C++'s IPC reader.
 */
constexpr int max_schema_depth = 64;

/**
 * @brief Check that `schema` and its descendants have the children and dictionary they claim.
 *
 * nanoarrow checks each child of a schema, but not the array of the children itself, and it reads
 * a dictionary's schema while reading its parent, so the whole tree is checked first. The depth is
 * limited, which also rejects a schema that contains itself, since every later step recurses
 * through the schema.
 *
 * @throw std::invalid_argument if `schema` is malformed or nested too deeply
 */
void check_schema_pointers(ArrowSchema const* schema, int depth = 0)
{
  CUDF_EXPECTS(depth <= max_schema_depth,
               "The Arrow schema is nested too deeply or contains itself",
               std::invalid_argument);
  CUDF_EXPECTS(schema != nullptr && schema->n_children >= 0 &&
                 (schema->n_children == 0 || schema->children != nullptr),
               "The Arrow schema is malformed",
               std::invalid_argument);
  std::ranges::for_each(std::views::iota(int64_t{0}, schema->n_children),
                        [&](int64_t i) { check_schema_pointers(schema->children[i], depth + 1); });
  if (schema->dictionary != nullptr) { check_schema_pointers(schema->dictionary, depth + 1); }
}

/**
 * @brief Check that nanoarrow can read `schema` and its descendants.
 *
 * A schema that nanoarrow cannot read is malformed, which is different from a well-formed schema
 * with a type that cannot be packed. nanoarrow does not check the width of a fixed-size list.
 *
 * @throw std::invalid_argument if `schema` is malformed
 */
void check_schema_formats(ArrowSchema const* schema)
{
  ArrowSchemaView view;
  ArrowError error;
  if (ArrowSchemaViewInit(&view, schema, &error) != NANOARROW_OK) {
    throw std::invalid_argument(std::string{"Invalid Arrow schema: "} + error.message);
  }
  CUDF_EXPECTS(view.type != NANOARROW_TYPE_FIXED_SIZE_LIST || view.fixed_size >= 0,
               "The width of an Arrow fixed-size list is negative",
               std::invalid_argument);
  std::ranges::for_each(std::views::iota(int64_t{0}, schema->n_children),
                        [&](int64_t i) { check_schema_formats(schema->children[i]); });
  if (schema->dictionary != nullptr) { check_schema_formats(schema->dictionary); }
}

/**
 * @brief Check that `array` has the buffers, children and dictionary that `view` expects.
 *
 * `ArrowArrayViewSetArray` reads the buffers that the schema expects before it checks how many
 * the array has, so an array that does not match its schema is checked first.
 *
 * @throw std::invalid_argument if `array` does not match `view`
 */
void check_array_shape(ArrowArrayView const* view, ArrowArray const* array)
{
  CUDF_EXPECTS(
    array != nullptr, "The Arrow array does not match its schema", std::invalid_argument);
  auto const views = view->storage_type == NANOARROW_TYPE_STRING_VIEW ||
                     view->storage_type == NANOARROW_TYPE_BINARY_VIEW;
  auto const max_fixed = views ? NANOARROW_BINARY_VIEW_FIXED_BUFFERS : NANOARROW_MAX_FIXED_BUFFERS;
  int64_t fixed        = 0;
  int64_t max_bits     = 1;
  while (fixed < max_fixed && view->layout.buffer_type[fixed] != NANOARROW_BUFFER_TYPE_NONE) {
    max_bits = std::max(max_bits, view->layout.element_size_bits[fixed]);
    ++fixed;
  }
  // nanoarrow computes the end of the rows, the size of each buffer, which is up to the bits per
  // element times one more than the end, rounded up to whole bytes by adding 7, and the end of a
  // fixed-size list's child, without checking for overflow
  auto constexpr max_value = std::numeric_limits<int64_t>::max();
  CUDF_EXPECTS(array->offset >= 0 && array->length >= 0,
               "The Arrow array has a negative offset or length",
               std::invalid_argument);
  auto const width = view->storage_type == NANOARROW_TYPE_FIXED_SIZE_LIST
                       ? int64_t{view->layout.child_size_elements}
                       : int64_t{1};
  CUDF_EXPECTS(array->offset < max_value - array->length &&
                 array->offset + array->length + 1 <= (max_value - 7) / max_bits &&
                 (width == 0 || array->offset + array->length <= max_value / width),
               "The Arrow array exceeds the row limit",
               std::overflow_error);
  // String views also have their data buffers and a buffer of their sizes
  auto const buffers_match = views ? array->n_buffers >= fixed + 1 : array->n_buffers == fixed;
  CUDF_EXPECTS(buffers_match && (array->n_buffers == 0 || array->buffers != nullptr) &&
                 array->n_children == view->n_children &&
                 (array->n_children == 0 || array->children != nullptr) &&
                 (array->dictionary == nullptr) == (view->dictionary == nullptr),
               "The Arrow array does not match its schema",
               std::invalid_argument);
  std::ranges::for_each(std::views::iota(int64_t{0}, array->n_children), [&](int64_t i) {
    check_array_shape(view->children[i], array->children[i]);
  });
  if (view->dictionary != nullptr) { check_array_shape(view->dictionary, array->dictionary); }
}

/**
 * @brief Plan the packed layout of a table given as an Arrow struct array.
 *
 * @throw cudf::data_type_error if `schema` is not a struct or contains a type that cannot be
 * packed
 * @throw std::invalid_argument if `input` does not match `schema`
 * @throw std::overflow_error if `input` exceeds the row or size limits of cudf
 *
 * @param schema Arrow schema of `input`, a struct with one child per column
 * @param input Arrow host array of type `schema`
 */
packed_plan plan_table(ArrowSchema const* schema, ArrowArray const* input)
{
  CUDF_EXPECTS(schema != nullptr, "input ArrowSchema must not be NULL", std::invalid_argument);
  check_schema_pointers(schema);
  check_schema_formats(schema);
  CUDF_EXPECTS(input != nullptr, "input ArrowArray must not be NULL", std::invalid_argument);
  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));
  CUDF_EXPECTS(view.type == NANOARROW_TYPE_STRUCT,
               "Must pass a struct to `pack_from_arrow_host`",
               cudf::data_type_error);

  packed_plan plan;
  ArrowError error;
  if (ArrowArrayViewInitFromSchema(plan.input.get(), schema, &error) != NANOARROW_OK) {
    CUDF_FAIL(std::string{"Unsupported Arrow schema: "} + error.message, cudf::data_type_error);
  }
  check_array_shape(plan.input.get(), input);
  // Checks the lengths and offsets of the arrays against each other, for example that a struct
  // child is long enough and that the offsets of a list stay within its child. The C data
  // interface does not record buffer sizes, so they are not checked.
  if (ArrowArrayViewSetArray(plan.input.get(), input, &error) != NANOARROW_OK) {
    throw std::invalid_argument(std::string{"Invalid Arrow array: "} + error.message);
  }

  plan.num_rows = detail::checked_row_count(input->length);
  std::ranges::transform(std::views::iota(int64_t{0}, schema->n_children),
                         std::back_inserter(plan.columns),
                         [&](int64_t c) {
                           auto const* child = plan.input->children[c];
                           return plan_column(schema->children[c],
                                              {child, child->offset + input->offset, input->length},
                                              false,
                                              plan.num_rows == 0);
                         });

  std::size_t cursor = 0;
  for (auto& column : plan.columns) {
    assign_offsets(column, cursor);
  }
  plan.data_bytes = cursor;
  return plan;
}

/**
 * @brief Return the properties of `col` that determine its Arrow schema.
 *
 * @param col Metadata of the column
 * @return The properties of `col` and its children
 */
cudf::detail::arrow_schema_column to_arrow_schema_column(metadata_column const& col)
{
  check_counts(col);
  check_children(col);
  cudf::detail::arrow_schema_column result{
    col.type(),
    cudf::detail::packed_metadata_access::null_mask_offset(col) != -1,
    col.null_count() > 0,
    {}};
  result.children.reserve(col.num_children());
  std::ranges::transform(std::views::iota(0, col.num_children()),
                         std::back_inserter(result.children),
                         [&](size_type i) { return to_arrow_schema_column(col.child(i)); });
  return result;
}

}  // namespace

unique_device_array_t unpack_to_arrow_host(std::span<uint8_t const> metadata,
                                           std::span<uint8_t const> data)
{
  CUDF_FUNC_RANGE();
  // Compressed metadata starts with a header that `packed_metadata_view` cannot read, so the
  // regions, which reject compressed data, come first
  auto const regions = packed_regions{metadata, data};
  auto const packed  = packed_metadata_view{metadata};

  nanoarrow::UniqueArray tmp;
  NANOARROW_THROW_NOT_OK(ArrowArrayInitFromType(tmp.get(), NANOARROW_TYPE_STRUCT));
  NANOARROW_THROW_NOT_OK(ArrowArrayAllocateChildren(tmp.get(), packed.num_columns()));
  tmp->length     = packed.num_rows();
  tmp->null_count = 0;

  auto const converter = packed_to_arrow{regions};
  std::ranges::for_each(std::views::iota(0, packed.num_columns()), [&](size_type i) {
    converter.convert(packed.column(i), {i}, false, tmp->children[i]);
  });

  return cudf::detail::create_device_array(std::move(tmp));
}

unique_schema_t unpack_to_arrow_schema(std::span<uint8_t const> metadata,
                                       std::span<column_metadata const> columns_metadata)
{
  CUDF_FUNC_RANGE();
  // Compressed metadata starts with a header that `packed_metadata_view` cannot read
  std::ignore       = uncompressed_regions(metadata);
  auto const packed = packed_metadata_view{metadata};
  std::vector<cudf::detail::arrow_schema_column> columns;
  columns.reserve(packed.num_columns());
  std::ranges::transform(std::views::iota(0, packed.num_columns()),
                         std::back_inserter(columns),
                         [&](size_type i) { return to_arrow_schema_column(packed.column(i)); });
  return cudf::detail::to_arrow_schema(columns, columns_metadata);
}

std::size_t packed_size_from_arrow_host(ArrowSchema const* schema, ArrowArray const* input)
{
  CUDF_FUNC_RANGE();
  return plan_table(schema, input).data_bytes;
}

std::vector<uint8_t> pack_from_arrow_host(ArrowSchema const* schema,
                                          ArrowArray const* input,
                                          std::span<uint8_t> destination)
{
  CUDF_FUNC_RANGE();
  auto const plan = plan_table(schema, input);
  CUDF_EXPECTS(destination.size() >= plan.data_bytes,
               "destination is smaller than the packed data",
               std::invalid_argument);
  // Offsets and dictionary indices are stored as integers of up to 8 bytes
  CUDF_EXPECTS(destination.data() == nullptr ||
                 reinterpret_cast<std::uintptr_t>(destination.data()) % alignof(std::int64_t) == 0,
               "destination must be aligned to 8 bytes",
               std::invalid_argument);

  // The metadata is built first, so `destination` is left unchanged if building it throws.
  // An empty table has empty metadata, a table without columns records its row count.
  auto metadata = [&] {
    if (plan.columns.empty()) {
      return plan.num_rows > 0 ? detail::metadata_builder(0, plan.num_rows).build()
                               : std::vector<uint8_t>{};
    }
    auto builder =
      detail::metadata_builder(static_cast<size_type>(plan.columns.size()), std::nullopt);
    std::ranges::for_each(plan.columns,
                          [&](column_node const& column) { add_metadata(column, builder); });
    return builder.build();
  }();

  // A table without payload, for example with columns of zero rows, writes nothing, and
  // `destination` may then be empty
  if (plan.data_bytes > 0) {
    std::ranges::for_each(
      plan.columns, [&](column_node const& column) { write_column(column, destination.data()); });
  }
  return metadata;
}

}  // namespace cudf::experimental
