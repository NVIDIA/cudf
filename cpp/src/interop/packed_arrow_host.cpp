/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "arrow_utilities.hpp"

#include <cudf/contiguous_split.hpp>
#include <cudf/detail/contiguous_split.hpp>
#include <cudf/detail/interop.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/interop.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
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
#include <map>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace cudf::experimental {
namespace {

using cudf::detail::chars_buffer_idx;
using cudf::detail::fixed_width_data_buffer_idx;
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

}  // namespace cudf::experimental
