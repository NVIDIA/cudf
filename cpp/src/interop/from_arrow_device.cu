/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "arrow_utilities.hpp"
#include "from_arrow_host.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/get_value.cuh>
#include <cudf/detail/interop.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/unary.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/interop.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

#include <nanoarrow/nanoarrow.h>
#include <nanoarrow/nanoarrow.hpp>
#include <nanoarrow/nanoarrow_device.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cudf {

namespace detail {

namespace {

using dispatch_tuple_t = std::tuple<column_view, owned_columns_t>;

struct dispatch_from_arrow_device {
  template <typename T>
    requires(not cudf::concepts::rep_layout_compatible<T> and not cudf::concepts::fixed_point<T>)
  dispatch_tuple_t operator()(
    ArrowSchemaView*, ArrowArray const*, data_type, bool, cuda::stream_ref, cudf::memory_resources)
  {
    CUDF_FAIL("Unsupported type in from_arrow_device", cudf::data_type_error);
  }

  template <typename T>
    requires(cudf::concepts::rep_layout_compatible<T> or cudf::concepts::fixed_point<T>)
  dispatch_tuple_t operator()(ArrowSchemaView* schema,
                              ArrowArray const* input,
                              data_type type,
                              bool skip_mask,
                              cuda::stream_ref,
                              cudf::memory_resources mr)
  {
    size_type const num_rows   = input->length;
    size_type const offset     = input->offset;
    size_type const null_count = input->null_count;
    bitmask_type const* null_mask =
      skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]);
    auto data_buffer = input->buffers[fixed_width_data_buffer_idx];
    return std::make_tuple<column_view, owned_columns_t>(
      {type, num_rows, data_buffer, null_mask, null_count, offset}, {});
  }
};

// forward declaration is needed because `type_dispatch` instantiates the
// dispatch_from_arrow_device struct causing a recursive situation for struct,
// dictionary and list_view types.
dispatch_tuple_t get_column(ArrowSchemaView* schema,
                            ArrowArray const* input,
                            data_type type,
                            bool skip_mask,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr);

template <>
dispatch_tuple_t dispatch_from_arrow_device::operator()<bool>(ArrowSchemaView* schema,
                                                              ArrowArray const* input,
                                                              data_type type,
                                                              bool skip_mask,
                                                              cuda::stream_ref stream,
                                                              cudf::memory_resources mr)
{
  if (input->length == 0) {
    return std::make_tuple<column_view, owned_columns_t>(
      {type,
       0,
       nullptr,
       skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
       0},
      {});
  }

  auto out_col = cudf::detail::mask_to_bools(
    static_cast<bitmask_type const*>(input->buffers[fixed_width_data_buffer_idx]),
    input->offset,
    input->offset + input->length,
    stream,
    mr);
  auto const has_nulls = skip_mask ? false : input->buffers[validity_buffer_idx] != nullptr;
  if (has_nulls) {
    auto out_mask = cudf::detail::copy_bitmask(
      static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
      input->offset,
      input->offset + input->length,
      stream,
      mr);
    out_col->set_null_mask(std::move(out_mask), input->null_count);
  }

  auto out_view = out_col->view();
  owned_columns_t owned;
  owned.emplace_back(std::move(out_col));
  return std::make_tuple<column_view, owned_columns_t>(std::move(out_view), std::move(owned));
}

struct binary_view_to_string_index_pair {
  ArrowBinaryView const* d_items;
  char const** d_ptrs;
  bitmask_type const* d_mask;  // real mask to make sure data is not read
  bool skip_mask;              // skip_mask to return empty string instead of nullptr

  __device__ cudf::strings::detail::string_index_pair operator()(size_type idx) const
  {
    if (d_mask && !bit_is_set(d_mask, idx)) {
      return cudf::strings::detail::string_index_pair{skip_mask ? "" : nullptr, 0};
    }
    auto const& item = d_items[idx];
    auto const size  = static_cast<cudf::size_type>(item.inlined.size);
    auto const data  = (size <= NANOARROW_BINARY_VIEW_INLINE_SIZE)
                         ? reinterpret_cast<char const*>(item.inlined.data)
                         : d_ptrs[item.ref.buffer_index] + item.ref.offset;
    return {data, size};
  }
};

template <>
dispatch_tuple_t dispatch_from_arrow_device::operator()<cudf::string_view>(
  ArrowSchemaView* schema,
  ArrowArray const* input,
  data_type type,
  bool skip_mask,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto null_mask =
    skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]);
  if (input->length == 0) {
    return std::make_tuple<column_view, owned_columns_t>({type, 0, nullptr, null_mask, 0}, {});
  }

  auto const size       = static_cast<size_type>(input->length);
  auto const null_count = static_cast<size_type>(input->null_count);
  auto const offset     = static_cast<size_type>(input->offset);

  owned_columns_t owned;

  if (schema->type == NANOARROW_TYPE_STRING_VIEW) {
    ArrowArrayView view;
    NANOARROW_THROW_NOT_OK(ArrowArrayViewInitFromSchema(&view, schema->schema, nullptr));
    NANOARROW_THROW_NOT_OK(ArrowArrayViewSetArray(&view, input, nullptr));

    auto const d_items = view.buffer_views[stringview_vector_idx].data.as_binary_view;
    auto variadic_ptrs = std::vector<char const*>();
    for (auto i = 0L; i < view.n_variadic_buffers; ++i) {
      variadic_ptrs.push_back(reinterpret_cast<char const*>(view.variadic_buffers[i]));
    }
    auto d_variadic_ptrs =
      cudf::detail::make_device_buffer_async(variadic_ptrs, stream, mr.get_temporary_mr());
    auto d_ptrs       = d_variadic_ptrs.data();
    auto const d_mask = static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]);
    // build strings into gather input form
    auto d_indices = cuda::device_buffer<cudf::strings::detail::string_index_pair>(
      stream, mr.get_temporary_mr(), size, cuda::no_init);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<cudf::size_type>{offset},
                      cuda::counting_iterator<cudf::size_type>{offset + size},
                      d_indices.begin(),
                      binary_view_to_string_index_pair{d_items, d_ptrs, d_mask, skip_mask});
    // gather strings into output column
    auto out_col = cudf::make_strings_column(d_indices, stream, mr);
    owned.emplace_back(std::move(out_col));
    cudf::detail::sync_stream(stream);
    return std::make_tuple<column_view, owned_columns_t>(owned.front()->view(), std::move(owned));
  }

  // expects TYPE_STRING and TYPE_LARGE_STRING types
  data_type offsets_type(type_id::INT32);
  if (schema->type == NANOARROW_TYPE_LARGE_STRING) { offsets_type = data_type(type_id::INT64); }
  auto offsets_view = column_view{offsets_type,
                                  static_cast<size_type>(input->offset + input->length) + 1,
                                  input->buffers[fixed_width_data_buffer_idx],
                                  nullptr,
                                  0,
                                  0};

  return std::make_tuple<column_view, owned_columns_t>(
    {type, size, input->buffers[chars_buffer_idx], null_mask, null_count, offset, {offsets_view}},
    std::move(owned));
}

template <>
dispatch_tuple_t dispatch_from_arrow_device::operator()<cudf::dictionary32>(
  ArrowSchemaView* schema,
  ArrowArray const* input,
  data_type type,
  bool skip_mask,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  ArrowSchemaView keys_schema_view;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaViewInit(&keys_schema_view, schema->schema->dictionary, nullptr));

  auto const keys_type = arrow_to_cudf_type(&keys_schema_view);
  auto [keys_view, owned_cols] =
    get_column(&keys_schema_view, input->dictionary, keys_type, true, stream, mr);

  auto const indices_types =
    get_dictionary_indices_types(schema->storage_type, input->dictionary->length);

  size_type const num_rows   = input->length;
  size_type const offset     = input->offset;
  size_type const null_count = input->null_count;
  column_view indices_view   = column_view{indices_types.storage,
                                         offset + num_rows,
                                         input->buffers[fixed_width_data_buffer_idx],
                                         nullptr,
                                         0,
                                         0};
  // Widen the full [0, offset + num_rows) range since the parent offset applies to the indices
  if (indices_types.storage != indices_types.output) {
    auto widened = cudf::detail::cast(indices_view, indices_types.output, stream, mr);
    indices_view = widened->view();
    owned_cols.emplace_back(std::move(widened));
  }

  return std::make_tuple<column_view, owned_columns_t>(
    {type,
     num_rows,
     nullptr,
     skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
     null_count,
     offset,
     {indices_view, keys_view}},
    std::move(owned_cols));
}

template <>
dispatch_tuple_t dispatch_from_arrow_device::operator()<cudf::struct_view>(
  ArrowSchemaView* schema,
  ArrowArray const* input,
  data_type type,
  bool skip_mask,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  std::vector<column_view> children;
  owned_columns_t out_owned_cols;
  std::transform(
    input->children,
    input->children + input->n_children,
    schema->schema->children,
    std::back_inserter(children),
    [&out_owned_cols, &stream, &mr](ArrowArray const* child, ArrowSchema const* child_schema) {
      ArrowSchemaView view;
      NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, child_schema, nullptr));
      auto type              = arrow_to_cudf_type(&view);
      auto [out_view, owned] = get_column(&view, child, type, false, stream, mr);
      if (out_owned_cols.empty()) {
        out_owned_cols = std::move(owned);
      } else {
        out_owned_cols.insert(std::end(out_owned_cols),
                              std::make_move_iterator(std::begin(owned)),
                              std::make_move_iterator(std::end(owned)));
      }
      return out_view;
    });

  size_type const num_rows   = input->length;
  size_type const offset     = input->offset;
  size_type const null_count = input->null_count;
  return std::make_tuple<column_view, owned_columns_t>(
    {type,
     num_rows,
     nullptr,
     skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
     null_count,
     offset,
     std::move(children)},
    std::move(out_owned_cols));
}

template <>
dispatch_tuple_t dispatch_from_arrow_device::operator()<cudf::list_view>(ArrowSchemaView* schema,
                                                                         ArrowArray const* input,
                                                                         data_type type,
                                                                         bool skip_mask,
                                                                         cuda::stream_ref stream,
                                                                         cudf::memory_resources mr)
{
  CUDF_EXPECTS(schema->type != NANOARROW_TYPE_LARGE_LIST,
               "Large list types are not supported",
               cudf::data_type_error);
  auto const fixed_size = is_fixed_size_list(schema);
  auto const layout =
    fixed_size ? get_fixed_size_list_layout(schema, input) : fixed_size_list_layout{};

  if (fixed_size) {
    constexpr auto max_row_count = static_cast<int64_t>(std::numeric_limits<size_type>::max()) - 1;
    CUDF_EXPECTS(layout.row_end <= max_row_count,
                 "fixed-size-list device row bounds exceed cuDF's maximum supported row count "
                 "(cudf::size_type)",
                 std::overflow_error);
    CUDF_EXPECTS(layout.child_end <= std::numeric_limits<int32_t>::max(),
                 "fixed-size-list device child bounds exceed the INT32 LIST offset range",
                 std::overflow_error);
    CUDF_EXPECTS(input->children[0]->length >= layout.child_end,
                 "fixed-size-list child is shorter than its parent layout requires",
                 std::invalid_argument);
  }
  size_type const num_rows = fixed_size ? layout.num_rows : input->length;
  size_type const offset   = fixed_size ? static_cast<size_type>(layout.row_offset) : input->offset;
  size_type const null_count = input->null_count;

  ArrowSchemaView child_schema_view;
  NANOARROW_THROW_NOT_OK(
    ArrowSchemaViewInit(&child_schema_view, schema->schema->children[0], nullptr));
  auto child_type = arrow_to_cudf_type(&child_schema_view);
  auto [child_view, owned] =
    get_column(&child_schema_view, input->children[0], child_type, false, stream, mr);

  // in the scenario where we were sliced and there are more elements in the child_view
  // than can be referenced by the sliced offsets, we need to slice the child_view
  // so that when `get_sliced_child` is called, we still produce the right result
  column_view offsets_view;
  size_type max_child_offset = 0;
  if (fixed_size) {
    // fixed-size-list arrays carry no offsets buffer, so synthesize {0, w, 2w, ...}.
    // these are absolute rather than normalized because the outer column_view applies a
    // single offset to both the null mask and the children.
    max_child_offset = (num_rows == 0) ? 0 : static_cast<size_type>(layout.child_end);
    if (num_rows == 0) {
      offsets_view = column_view{data_type{type_id::INT32}, 0, nullptr, nullptr, 0, 0};
    } else {
      owned.emplace_back(make_fixed_size_list_offsets(
        static_cast<size_type>(layout.row_end) + 1, layout.width, stream, mr));
      offsets_view = owned.back()->view();
    }
  } else {
    offsets_view = column_view{data_type(type_id::INT32),
                               (num_rows == 0) ? 0 : (offset + num_rows + 1),
                               input->buffers[fixed_width_data_buffer_idx],
                               nullptr,
                               0,
                               0};
    max_child_offset =
      num_rows == 0 ? 0 : cudf::detail::get_value<int32_t>(offsets_view, offset + num_rows, stream);
  }
  child_view = cudf::slice(child_view, {0, max_child_offset}, stream).front();

  return std::make_tuple<column_view, owned_columns_t>(
    {type,
     num_rows,
     nullptr,
     skip_mask ? nullptr : static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
     null_count,
     offset,
     {offsets_view, child_view}},
    std::move(owned));
}

dispatch_tuple_t get_column(ArrowSchemaView* schema,
                            ArrowArray const* input,
                            data_type type,
                            bool skip_mask,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr)
{
  CUDF_EXPECTS(
    input->length <= static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max()),
    "Number of rows exceeds cuDF's maximum supported row count (cudf::size_type).",
    std::overflow_error);

  ArrowArray normalized = *input;
  if (skip_mask) {
    normalized.null_count = 0;
    input                 = &normalized;
  } else if (type.id() != type_id::EMPTY && input->null_count == -1) {
    CUDF_EXPECTS(
      input->offset >= 0 && input->length >= 0 &&
        std::in_range<size_type>(static_cast<std::uint64_t>(input->offset) + input->length),
      "Arrow bitmap range exceeds cuDF's supported row bounds",
      std::overflow_error);
    normalized.null_count = cudf::detail::null_count(
      static_cast<bitmask_type const*>(input->buffers[validity_buffer_idx]),
      static_cast<size_type>(input->offset),
      static_cast<size_type>(input->offset + input->length),
      stream,
      mr.as_temporary());
    input = &normalized;
  }

  return type.id() != type_id::EMPTY
           ? std::move(type_dispatcher(
               type, dispatch_from_arrow_device{}, schema, input, type, skip_mask, stream, mr))
           : std::make_tuple<column_view, owned_columns_t>({data_type(type_id::EMPTY),
                                                            static_cast<size_type>(input->length),
                                                            nullptr,
                                                            nullptr,
                                                            static_cast<size_type>(input->length)},
                                                           {});
}

}  // namespace

unique_table_view_t from_arrow_device(ArrowSchema const* schema,
                                      ArrowDeviceArray const* input,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  CUDF_EXPECTS(schema != nullptr && input != nullptr,
               "input ArrowSchema and ArrowDeviceArray must not be NULL",
               std::invalid_argument);
  CUDF_EXPECTS(input->device_type == ARROW_DEVICE_CUDA ||
                 input->device_type == ARROW_DEVICE_CUDA_HOST ||
                 input->device_type == ARROW_DEVICE_CUDA_MANAGED,
               "ArrowDeviceArray memory must be accessible to CUDA",
               std::invalid_argument);

  rmm::cuda_set_device_raii dev(
    rmm::cuda_device_id{static_cast<rmm::cuda_device_id::value_type>(input->device_id)});
  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));

  if (input->sync_event != nullptr) {
    CUDF_CUDA_TRY(
      cudaStreamWaitEvent(stream.get(), *reinterpret_cast<cudaEvent_t*>(input->sync_event)));
  }

  std::vector<column_view> columns;
  owned_columns_t owned_mem;

  auto type = arrow_to_cudf_type(&view);
  CUDF_EXPECTS(type == data_type(type_id::STRUCT),
               "Must pass a struct to `from_arrow_device`",
               cudf::data_type_error);
  std::transform(
    input->array.children,
    input->array.children + input->array.n_children,
    view.schema->children,
    std::back_inserter(columns),
    [&owned_mem, &stream, &mr](ArrowArray const* child, ArrowSchema const* child_schema) {
      ArrowSchemaView view;
      NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, child_schema, nullptr));
      auto type              = arrow_to_cudf_type(&view);
      auto [out_view, owned] = get_column(&view, child, type, false, stream, mr);
      if (owned_mem.empty()) {
        owned_mem = std::move(owned);
      } else {
        owned_mem.insert(std::end(owned_mem),
                         std::make_move_iterator(std::begin(owned)),
                         std::make_move_iterator(std::end(owned)));
      }
      return out_view;
    });

  // A zero-column struct still has a length, preserve it as the table row count.
  table_view* table_view_ptr = nullptr;
  if (columns.empty()) {
    CUDF_EXPECTS(
      input->array.length <= static_cast<std::int64_t>(std::numeric_limits<cudf::size_type>::max()),
      "Number of rows exceeds cuDF's maximum supported row count (cudf::size_type).",
      std::overflow_error);
    table_view_ptr =
      new table_view{std::vector<column_view>{}, static_cast<size_type>(input->array.length)};
  } else {
    table_view_ptr = new table_view{columns};
  }
  return unique_table_view_t{table_view_ptr,
                             custom_view_deleter<cudf::table_view>{std::move(owned_mem)}};
}

unique_column_view_t from_arrow_device_column(ArrowSchema const* schema,
                                              ArrowDeviceArray const* input,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_EXPECTS(schema != nullptr && input != nullptr,
               "input ArrowSchema and ArrowDeviceArray must not be NULL",
               std::invalid_argument);
  CUDF_EXPECTS(input->device_type == ARROW_DEVICE_CUDA ||
                 input->device_type == ARROW_DEVICE_CUDA_HOST ||
                 input->device_type == ARROW_DEVICE_CUDA_MANAGED,
               "ArrowDeviceArray must be accessible to CUDA",
               std::invalid_argument);

  rmm::cuda_set_device_raii dev(
    rmm::cuda_device_id{static_cast<rmm::cuda_device_id::value_type>(input->device_id)});
  ArrowSchemaView view;
  NANOARROW_THROW_NOT_OK(ArrowSchemaViewInit(&view, schema, nullptr));

  if (input->sync_event != nullptr) {
    CUDF_CUDA_TRY(
      cudaStreamWaitEvent(stream.get(), *reinterpret_cast<cudaEvent_t*>(input->sync_event)));
  }

  auto type             = arrow_to_cudf_type(&view);
  auto [colview, owned] = get_column(&view, &input->array, type, false, stream, mr);
  return unique_column_view_t{new column_view{colview},
                              custom_view_deleter<cudf::column_view>{std::move(owned)}};
}

}  // namespace detail

unique_table_view_t from_arrow_device(ArrowSchema const* schema,
                                      ArrowDeviceArray const* input,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  return detail::from_arrow_device(schema, input, stream, mr);
}

unique_column_view_t from_arrow_device_column(ArrowSchema const* schema,
                                              ArrowDeviceArray const* input,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  return detail::from_arrow_device_column(schema, input, stream, mr);
}

}  // namespace cudf
