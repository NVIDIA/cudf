/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "arrow_utilities.hpp"
#include "from_arrow_host.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/copy.hpp>
#include <cudf/detail/interop.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/interop.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/buffer>
#include <cuda/stream>
#include <thrust/sequence.h>

#include <nanoarrow/nanoarrow.h>
#include <nanoarrow/nanoarrow.hpp>
#include <nanoarrow/nanoarrow_device.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace cudf {
namespace detail {

namespace {

/**
 * @brief Return bitmask word at the given index in the source
 *
 * This is a 64-bit version of cudf::detail::get_mask_offset_word
 * since the source may have a range more than max(int) bits.
 */
__device__ inline bitmask_type get_mask_word(bitmask_type const* __restrict__ source,
                                             int64_t destination_word_index,
                                             int64_t source_begin_bit,
                                             int64_t source_end_bit)
{
  constexpr auto bitmask_bits = size_in_bits<bitmask_type>();
  auto const word_index       = destination_word_index + (source_begin_bit / bitmask_bits);
  auto const curr_word        = source[word_index];
  auto const end_index        = (source_end_bit - 1) / bitmask_bits;
  auto const next_word        = (end_index > word_index) ? source[word_index + 1] : bitmask_type{0};
  auto const shift            = static_cast<bitmask_type>(source_begin_bit % bitmask_bits);
  return __funnelshift_r(curr_word, next_word, shift);
}

/**
 * @brief Copy a shifted bitmask in device memory
 *
 * Called by get_mask_buffer below when a bit-shift within a bitmask_type is required.
 *
 * @param destination The destination bitmask.
 * @param source The source bitmask.
 * @param source_begin_bit The beginning bit of the source bitmask.
 * @param source_end_bit The end bit of the source bitmask.
 * @param number_of_mask_words The number of mask words.
 */
CUDF_KERNEL void copy_shifted_bitmask(bitmask_type* __restrict__ destination,
                                      bitmask_type const* __restrict__ source,
                                      int64_t source_begin_bit,
                                      int64_t source_end_bit,
                                      size_type number_of_mask_words)
{
  auto const stride = cudf::detail::grid_1d::grid_stride();
  for (thread_index_type destination_word_index = grid_1d::global_thread_id();
       destination_word_index < number_of_mask_words;
       destination_word_index += stride) {
    destination[destination_word_index] =
      detail::get_mask_word(source, destination_word_index, source_begin_bit, source_end_bit);
  }
}

// copies the bitmask to device and automatically applies the offset
std::pair<std::unique_ptr<cuda::device_buffer<cudf::bitmask_type>>, size_type> get_mask_buffer(
  ArrowArray const* input, cuda::stream_ref stream, cudf::memory_resources mr)
{
  if (input->length == 0) {
    return {std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)),
            0};
  }

  auto bitmap = static_cast<uint8_t const*>(input->buffers[validity_buffer_idx]);
  if (bitmap == nullptr || input->null_count == 0) {
    return {std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)),
            0};
  }

  constexpr auto bits_in_byte = static_cast<int64_t>(size_in_bits<uint8_t>());

  auto const num_rows     = static_cast<size_type>(input->length);
  auto const offset_index = input->offset / bits_in_byte;
  auto const mask_words   = num_bitmask_words(num_rows);
  auto const padded_words = bitmask_allocation_size_words(num_rows);
  auto const bit_index    = input->offset % bits_in_byte;
  auto const copy_size    = cudf::detail::div_rounding_up_safe(num_rows + bit_index, bits_in_byte);

  auto mask =
    cuda::device_buffer<bitmask_type>(stream, mr.get_temporary_mr(), padded_words, cuda::no_init);
  CUDF_CUDA_TRY(cudf::detail::memcpy_async(mask.data(), bitmap + offset_index, copy_size, stream));

  if (mask_words > 0 && bit_index > 0) {
    auto dest_mask =
      cuda::device_buffer<bitmask_type>(stream, mr.get_temporary_mr(), padded_words, cuda::no_init);
    cudf::detail::grid_1d config(mask_words, 256);
    copy_shifted_bitmask<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
      dest_mask.data(), mask.data(), bit_index, bit_index + num_rows, mask_words);
    CUDF_CHECK_CUDA(stream.get());
    mask = std::move(dest_mask);
  }

  auto const null_count =
    mask_words > 0 ? cudf::detail::count_unset_bits(mask.data(), 0, num_rows, stream) : 0;

  return {std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
            cudf::detail::copy_bitmask(mask.data(), 0, num_rows, stream, mr)),
          null_count};
}

std::unique_ptr<column> get_column_copy(ArrowSchemaView const* schema,
                                        ArrowArray const* input,
                                        data_type type,
                                        bool skip_mask,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr);

struct dispatch_copy_from_arrow_host {
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  template <typename T>
    requires(not cudf::concepts::rep_layout_compatible<T> and not cudf::concepts::fixed_point<T>)
  std::unique_ptr<column> operator()(ArrowSchemaView const*, ArrowArray const*, data_type, bool)
  {
    CUDF_FAIL("Unsupported type in copy_from_arrow_host.");
  }

  template <typename T>
    requires(cudf::concepts::rep_layout_compatible<T> or cudf::concepts::fixed_point<T>)
  std::unique_ptr<column> operator()(ArrowSchemaView const*,
                                     ArrowArray const* input,
                                     data_type type,
                                     bool skip_mask)
  {
    using DeviceType = device_storage_type_t<T>;

    auto const num_rows = static_cast<size_type>(input->length);
    auto const data_buffer =
      static_cast<DeviceType const*>(input->buffers[fixed_width_data_buffer_idx]);

    auto col = make_fixed_width_column(type, num_rows, mask_state::UNALLOCATED, stream, mr);
    auto mutable_column_view = col->mutable_view();
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(mutable_column_view.data<DeviceType>(),
                                             data_buffer + input->offset,
                                             sizeof(DeviceType) * num_rows,
                                             stream));

    if (!skip_mask) {
      auto [mask, null_count] = get_mask_buffer(input, stream, mr);
      col->set_null_mask(std::move(*mask), null_count);
    }

    return col;
  }
};

template <>
std::unique_ptr<column> dispatch_copy_from_arrow_host::operator()<bool>(ArrowSchemaView const*,
                                                                        ArrowArray const* input,
                                                                        data_type type,
                                                                        bool skip_mask)
{
  auto data_buffer = static_cast<uint8_t const*>(input->buffers[fixed_width_data_buffer_idx]);

  constexpr auto bits_in_byte = static_cast<int64_t>(size_in_bits<uint8_t>());

  auto const num_rows     = static_cast<size_type>(input->length);
  auto const offset_index = input->offset / bits_in_byte;
  auto const data_words   = num_bitmask_words(num_rows);
  auto const bit_index    = input->offset % bits_in_byte;
  auto const copy_size    = cudf::detail::div_rounding_up_safe(num_rows + bit_index, bits_in_byte);

  auto data =
    cuda::device_buffer<bitmask_type>(stream, mr.get_temporary_mr(), data_words, cuda::no_init);
  CUDF_CUDA_TRY(
    cudf::detail::memcpy_async(data.data(), data_buffer + offset_index, copy_size, stream));

  if (data_words > 0 && bit_index > 0) {
    auto dest_data =
      cuda::device_buffer<bitmask_type>(stream, mr.get_temporary_mr(), data_words, cuda::no_init);
    cudf::detail::grid_1d config(data_words, 256);
    copy_shifted_bitmask<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
      dest_data.data(), data.data(), bit_index, bit_index + num_rows, data_words);
    CUDF_CHECK_CUDA(stream.get());
    data = std::move(dest_data);
  }

  auto out_col =
    cudf::detail::mask_to_bools(static_cast<bitmask_type*>(data.data()), 0, num_rows, stream, mr);

  if (!skip_mask) {
    auto [out_mask, null_count] = get_mask_buffer(input, stream, mr);
    out_col->set_null_mask(std::move(*out_mask), null_count);
  }

  return out_col;
}

template <>
std::unique_ptr<column> dispatch_copy_from_arrow_host::operator()<cudf::string_view>(
  ArrowSchemaView const* schema, ArrowArray const* input, data_type type, bool skip_mask)
{
  checked_row_count(input->length, true);

  if (input->length == 0) { return make_empty_column(type_id::STRING); }
  auto [mask, null_count] =
    !skip_mask ? get_mask_buffer(input, stream, mr)
               : std::pair{std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)),
                           0};
  return string_column_from_arrow_host(schema, input, std::move(mask), null_count, stream, mr);
}

template <>
std::unique_ptr<column> dispatch_copy_from_arrow_host::operator()<cudf::dictionary32>(
  ArrowSchemaView const* schema, ArrowArray const* input, data_type type, bool skip_mask)
{
  ArrowSchemaView keys_schema_view;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaViewInit(&keys_schema_view, schema->schema->dictionary, nullptr));

  auto const keys_type = arrow_to_cudf_type(&keys_schema_view);
  auto keys_column =
    get_column_copy(&keys_schema_view, input->dictionary, keys_type, true, stream, mr);

  auto const indices_type =
    get_dictionary_indices_types(schema->storage_type, input->dictionary->length).storage;
  auto indices_column = get_column_copy(schema, input, indices_type, skip_mask, stream, mr);

  return make_dictionary_column(std::move(keys_column), std::move(indices_column), stream, mr);
}

template <>
std::unique_ptr<column> dispatch_copy_from_arrow_host::operator()<cudf::struct_view>(
  ArrowSchemaView const* schema, ArrowArray const* input, data_type type, bool skip_mask)
{
  std::vector<std::unique_ptr<column>> child_columns;
  std::transform(input->children,
                 input->children + input->n_children,
                 schema->schema->children,
                 std::back_inserter(child_columns),
                 [this, input](ArrowArray const* child, ArrowSchema const* child_schema) {
                   ArrowSchemaView view;
                   NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, child_schema, nullptr));
                   auto child_type = arrow_to_cudf_type(&view);

                   ArrowArray child_array(*child);
                   child_array.offset += input->offset;
                   child_array.length = std::min(input->length, child_array.length);

                   return get_column_copy(&view, &child_array, child_type, false, stream, mr);
                 });

  auto [out_mask, null_count] =
    !skip_mask ? get_mask_buffer(input, stream, mr)
               : std::pair{std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)),
                           0};

  return make_structs_column(
    input->length, std::move(child_columns), null_count, std::move(*out_mask), stream, mr);
}

/**
 * @brief Synthesize the offsets column and child bounds for a fixed-size-list array
 *
 * Mirrors the (offsets, child-offset, child-length) contract of `get_offsets_column`.
 * Fixed-size-list arrays carry no offsets buffer, so `buffers[fixed_width_data_buffer_idx]`
 * is never read here. The returned offsets are normalized to start at zero, matching
 * `copy_offsets_column`; the absolute start of the child range is returned separately.
 */
std::tuple<std::unique_ptr<column>, int64_t, int64_t> get_fixed_size_list_offsets(
  ArrowSchemaView const* schema,
  ArrowArray const* input,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const layout = get_fixed_size_list_layout(schema, input);
  CUDF_EXPECTS(input->children[0]->length >= layout.child_end,
               "fixed-size-list child is shorter than its parent layout requires",
               std::invalid_argument);

  return std::tuple{make_fixed_size_list_offsets(layout.num_rows + 1, layout.width, stream, mr),
                    layout.child_offset,
                    layout.child_length};
}

template <>
std::unique_ptr<column> dispatch_copy_from_arrow_host::operator()<cudf::list_view>(
  ArrowSchemaView const* schema, ArrowArray const* input, data_type type, bool skip_mask)
{
  checked_row_count(input->length, true);

  auto const fixed_size                 = is_fixed_size_list(schema);
  auto [offsets_column, offset, length] = fixed_size
                                            ? get_fixed_size_list_offsets(schema, input, stream, mr)
                                            : get_offsets_column(schema, input, stream, mr);

  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema->schema->children[0], nullptr));
  auto child_type = arrow_to_cudf_type(&view);

  ArrowArray child_array(*input->children[0]);
  if (fixed_size) {
    CUDF_EXPECTS(child_array.offset >= 0,
                 "fixed-size-list child offset must be non-negative",
                 std::invalid_argument);
    CUDF_EXPECTS(offset <= std::numeric_limits<int64_t>::max() - child_array.offset,
                 "fixed-size-list child offset overflows Arrow's int64 representation",
                 std::overflow_error);
  }
  child_array.offset += offset;
  child_array.length = fixed_size ? length : std::min(length, child_array.length);

  auto child_column = get_column_copy(&view, &child_array, child_type, skip_mask, stream, mr);

  auto [out_mask, null_count] =
    !skip_mask ? get_mask_buffer(input, stream, mr)
               : std::pair{std::make_unique<cuda::device_buffer<cudf::bitmask_type>>(
                             cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)),
                           0};

  return make_lists_column(static_cast<size_type>(input->length),
                           std::move(offsets_column),
                           std::move(child_column),
                           null_count,
                           std::move(*out_mask));
}

/**
 * @brief Convert ArrowArray to cudf column utility
 *
 * This function is simply a convenience wrapper around the dispatch functor with
 * some extra handling to avoid having to reproduce it for all of the nested types.
 * It also allows us to centralize the location where the recursive calls happen
 * so that we only need to forward declare this one function, rather than multiple
 * functions which handle the overloads for nested types (list, struct, etc.)
 *
 * @param schema Arrow schema includes the column type
 * @param input Column data, nulls, offset
 * @param type The cudf column type to map input to
 * @param skip_mask True if the mask is handled by the caller
 * @param stream CUDA stream used for device memory operations
 * @param mr Device memory resource to use for all device memory allocations
 */
std::unique_ptr<column> get_column_copy(ArrowSchemaView const* schema,
                                        ArrowArray const* input,
                                        data_type type,
                                        bool skip_mask,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
{
  checked_row_count(input->length);

  if (type.id() == type_id::EMPTY) {
    return std::make_unique<column>(data_type(type_id::EMPTY),
                                    input->length,
                                    cuda::device_buffer<std::byte>{stream, mr.get_output_mr()},
                                    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
                                    input->length);
  }

  auto result = type_dispatcher(
    type, dispatch_copy_from_arrow_host{stream, mr}, schema, input, type, skip_mask);
  if (!result->has_nulls() && !result->nullable() &&           // no nulls, not nullable
      ((schema->schema->flags & ARROW_FLAG_NULLABLE) != 0)) {  // but arrow wants nullable
    result->set_null_mask(
      cudf::detail::create_null_mask(result->size(), cudf::mask_state::ALL_VALID, stream, mr), 0);
  }
  return result;
}

/**
 * @brief Utility to copy and normalize the offsets in the given array
 */
template <typename OffsetType>
std::tuple<std::unique_ptr<column>, int64_t, int64_t> copy_offsets_column(
  ArrowSchemaView const* schema,
  ArrowArray const* offsets,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto offsets_buffer =
    static_cast<OffsetType const*>(offsets->buffers[fixed_width_data_buffer_idx]);
  auto const offset = offsets_buffer[offsets->offset];
  auto const length = offsets_buffer[offsets->offset + offsets->length - 1] - offset;

  // dispatch directly since we know the type
  auto result = dispatch_copy_from_arrow_host{stream, mr}.template operator()<OffsetType>(
    schema, offsets, data_type{type_to_id<OffsetType>()}, true);
  if (offset != 0) {
    auto begin = result->mutable_view().template begin<OffsetType>();
    auto end   = begin + offsets->length;
    thrust::transform(
      cudf::detail::exec_policy_nosync(stream, mr), begin, end, begin, [offset] __device__(auto o) {
        return o - offset;
      });
  }
  return std::tuple{std::move(result), offset, length};
}

/**
 * @brief Purge non-empty nulls from a copied top-level column
 *
 * Arrow lets null lists and strings span child values. libcudf requires them to be empty,
 * so this function provides a mechanism to produce libcudf-compatible columns.
 * Purging the top-level column also purges its descendants. Gather does not support `EMPTY`
 * columns yet, see https://github.com/NVIDIA/cudf/issues/12477, so a struct with `EMPTY`
 * descendants purges its other children around them, and other columns with `EMPTY` descendants
 * keep their non-empty nulls.
 */
std::unique_ptr<column> sanitize_nulls(std::unique_ptr<column>&& col,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  // Whether the column or any of its descendants is `EMPTY`
  auto const has_empty_type = [](auto const& self, column_view const& c) -> bool {
    return c.type().id() == type_id::EMPTY ||
           std::ranges::any_of(
             c.child_begin(), c.child_end(), [&](auto const& child) { return self(self, child); });
  };

  // Gather drops all-valid masks of list children, so restore the nullability of the input
  auto const restore_masks = [&](auto const& self, column_view const& in, column& out) -> void {
    if (in.nullable() and not out.nullable()) {
      out.set_null_mask(
        cudf::detail::create_null_mask(out.size(), mask_state::ALL_VALID, stream, mr), 0);
    }
    for (size_type i = 0; i < out.num_children(); ++i) {
      self(self, in.child(i), out.child(i));
    }
  };

  if (not cudf::detail::has_nonempty_nulls(col->view(), stream, mr.as_temporary())) {
    return std::move(col);
  }

  // Purge only dirty columns that gather can handle
  if (not has_empty_type(has_empty_type, col->view())) {
    auto result = cudf::detail::purge_nonempty_nulls(col->view(), stream, mr);
    restore_masks(restore_masks, col->view(), *result);
    return result;
  }

  // A struct sets aside its children with `EMPTY` descendants, purges the others together as
  // one struct, then puts the set aside children back in their slots
  if (col->type().id() == type_id::STRUCT) {
    auto const size       = col->size();
    auto const null_count = col->null_count();
    auto contents         = col->release();
    std::vector<std::unique_ptr<column>> others;
    for (auto& child : contents.children) {
      if (child->type().id() == type_id::EMPTY) { continue; }
      if (has_empty_type(has_empty_type, child->view())) {
        child = sanitize_nulls(std::move(child), stream, mr);
        continue;
      }
      others.push_back(std::move(child));
    }
    auto others_struct =
      std::make_unique<column>(data_type{type_id::STRUCT},
                               size,
                               cuda::device_buffer<std::byte>{stream, mr.get_output_mr()},
                               cudf::create_null_mask(0, mask_state::UNALLOCATED),
                               0,
                               std::move(others));
    auto purged       = sanitize_nulls(std::move(others_struct), stream, mr)->release();
    auto purged_child = purged.children.begin();
    for (auto& child : contents.children) {
      if (child == nullptr) { child = std::move(*purged_child++); }
    }
    return std::make_unique<column>(data_type{type_id::STRUCT},
                                    size,
                                    std::move(*contents.data),
                                    std::move(*contents.null_mask),
                                    null_count,
                                    std::move(contents.children));
  }
  return std::move(col);
}

}  // namespace

std::unique_ptr<column> make_fixed_size_list_offsets(size_type num_offsets,
                                                     int32_t width,
                                                     cuda::stream_ref stream,
                                                     cudf::memory_resources mr)
{
  auto offsets = make_numeric_column(
    data_type{type_id::INT32}, num_offsets, mask_state::UNALLOCATED, stream, mr);
  auto d_offsets = offsets->mutable_view().begin<int32_t>();
  thrust::sequence(cudf::detail::exec_policy_nosync(stream, mr),
                   d_offsets,
                   d_offsets + num_offsets,
                   int32_t{0},
                   width);
  return offsets;
}

/**
 * @brief Utility to copy the offsets from the given input (strings or list) to a
 * cudf column
 *
 * @note This requires `input` to carry an offsets buffer at
 * `fixed_width_data_buffer_idx`, which it reads before inspecting `schema->type`.
 * Fixed-size-list arrays have no offsets buffer (`n_buffers == 1`), so they must be
 * routed to `get_fixed_size_list_offsets` instead.
 */
std::tuple<std::unique_ptr<column>, int64_t, int64_t> get_offsets_column(
  ArrowSchemaView const* schema,
  ArrowArray const* input,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  void const* offsets_buffer     = input->buffers[fixed_width_data_buffer_idx];
  void const* offsets_buffers[2] = {nullptr, offsets_buffer};
  ArrowArray offsets_array       = {
          .length     = input->length + 1,
          .null_count = 0,
          .offset     = input->offset,
          .n_buffers  = 2,
          .n_children = 0,
          .buffers    = offsets_buffers,
  };

  if (schema->type == NANOARROW_TYPE_STRING || schema->type == NANOARROW_TYPE_LIST) {
    return copy_offsets_column<int32_t>(schema, &offsets_array, stream, mr);
  }
  if (schema->type == NANOARROW_TYPE_LARGE_STRING) {
    return copy_offsets_column<int64_t>(schema, &offsets_array, stream, mr);
  }

  CUDF_EXPECTS(schema->type == NANOARROW_TYPE_LARGE_LIST, "Unknown offsets parent type");

  // Large-lists must be copied to int32 column
  auto int64_offsets = static_cast<int64_t const*>(offsets_buffer);
  auto const offset  = int64_offsets[input->offset];
  // Left uninitialized, rebase_offsets checks the bounds and then writes every entry
  auto int32_offsets = std::make_unique_for_overwrite<int32_t[]>(input->length + 1);
  rebase_offsets(int64_offsets, input->offset, input->length, int32_offsets.get());
  // The last rebased offset is the length of the child range
  auto const length = static_cast<int64_t>(int32_offsets[input->length]);

  offsets_buffers[fixed_width_data_buffer_idx] = int32_offsets.get();
  offsets_array.offset                         = 0;  // already accounted for by rebase_offsets
  auto result = dispatch_copy_from_arrow_host{stream, mr}.template operator()<int32_t>(
    schema, &offsets_array, data_type(type_id::INT32), true);
  cudf::detail::sync_stream(stream);
  return std::tuple{std::move(result), offset, length};
}

std::unique_ptr<table> from_arrow_host(ArrowSchema const* schema,
                                       ArrowDeviceArray const* input,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_EXPECTS(schema != nullptr && input != nullptr,
               "input ArrowSchema and ArrowDeviceArray must not be NULL",
               std::invalid_argument);
  CUDF_EXPECTS(input->device_type == ARROW_DEVICE_CPU,
               "ArrowDeviceArray must have CPU device type for `from_arrow_host`",
               std::invalid_argument);

  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));

  std::vector<std::unique_ptr<column>> columns;

  auto type = arrow_to_cudf_type(&view);
  CUDF_EXPECTS(type == data_type(type_id::STRUCT),
               "Must pass a struct to `from_arrow_host`",
               cudf::data_type_error);

  std::transform(input->array.children,
                 input->array.children + input->array.n_children,
                 view.schema->children,
                 std::back_inserter(columns),
                 [&stream, &mr](ArrowArray const* child, ArrowSchema const* child_schema) {
                   ArrowSchemaView view;
                   NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, child_schema, nullptr));
                   auto type = arrow_to_cudf_type(&view);
                   return sanitize_nulls(
                     get_column_copy(&view, child, type, false, stream, mr), stream, mr);
                 });

  // A zero-column struct still has a length, preserve it as the table row count.
  if (columns.empty()) {
    return std::make_unique<table>(std::move(columns), checked_row_count(input->array.length));
  }
  cudf::detail::sync_stream(stream);
  return std::make_unique<table>(std::move(columns));
}

std::unique_ptr<column> from_arrow_host_column(ArrowSchema const* schema,
                                               ArrowDeviceArray const* input,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr)
{
  CUDF_EXPECTS(schema != nullptr && input != nullptr,
               "input ArrowSchema and ArrowDeviceArray must not be NULL",
               std::invalid_argument);
  CUDF_EXPECTS(input->device_type == ARROW_DEVICE_CPU,
               "ArrowDeviceArray must have CPU device type for `from_arrow_host_column`",
               std::invalid_argument);

  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));

  auto type = arrow_to_cudf_type(&view);
  auto result =
    sanitize_nulls(get_column_copy(&view, &input->array, type, false, stream, mr), stream, mr);
  cudf::detail::sync_stream(stream);
  return result;
}

std::unique_ptr<column> get_column_from_host_copy(ArrowSchemaView const* schema,
                                                  ArrowArray const* input,
                                                  data_type type,
                                                  bool skip_mask,
                                                  cuda::stream_ref stream,
                                                  cudf::memory_resources mr)
{
  return get_column_copy(schema, input, type, skip_mask, stream, mr);
}

}  // namespace detail

std::unique_ptr<table> from_arrow_host(ArrowSchema const* schema,
                                       ArrowDeviceArray const* input,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  return detail::from_arrow_host(schema, input, stream, mr);
}

std::unique_ptr<column> from_arrow_host_column(ArrowSchema const* schema,
                                               ArrowDeviceArray const* input,
                                               cuda::stream_ref stream,
                                               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  return detail::from_arrow_host_column(schema, input, stream, mr);
}

std::unique_ptr<table> from_arrow(ArrowSchema const* schema,
                                  ArrowArray const* input,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  ArrowDeviceArray const device_input = {
    .array       = *input,
    .device_id   = -1,
    .device_type = ARROW_DEVICE_CPU,
  };
  return detail::from_arrow_host(schema, &device_input, stream, mr);
}

std::unique_ptr<column> from_arrow_column(ArrowSchema const* schema,
                                          ArrowArray const* input,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  ArrowDeviceArray const device_input = {
    .array       = *input,
    .device_id   = -1,
    .device_type = ARROW_DEVICE_CPU,
  };
  return detail::from_arrow_host_column(schema, &device_input, stream, mr);
}

}  // namespace cudf
