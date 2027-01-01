/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "materialize.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/labeling/label_segments.cuh>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/encoded_type_dispatch.hpp>
#include <cudf/lists/values_view.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cub/device/device_for.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/utility>

#include <limits>
#include <stdexcept>
#include <utility>

namespace cudf::detail {

namespace {

template <typename SizesIterator>
void scan_offsets(SizesIterator sizes,
                  int64_t rows,
                  mutable_column_view const& offsets,
                  cuda::stream_ref stream,
                  memory_resources mr)
{
  auto input = make_counting_transform_iterator(
    size_type{0}, [sizes, rows] __device__(size_type i) -> int64_t {
      return i < rows ? static_cast<int64_t>(sizes[i]) : int64_t{0};
    });
  auto output  = offsetalator_factory::make_output_iterator(offsets);
  auto mr_prop = cuda::std::execution::prop{cuda::mr::get_memory_resource, mr.get_temporary_mr()};
  auto env     = cuda::std::execution::env{stream, mr_prop};
  CUDF_CUDA_TRY(
    cub::DeviceScan::ExclusiveScan(input, output, cuda::std::plus<>{}, int64_t{0}, rows + 1, env));
}

template <typename StringIterator>
std::unique_ptr<column> materialize_strings(StringIterator strings,
                                            int64_t count,
                                            cuda::device_buffer<uint32_t> mask,
                                            int64_t nulls,
                                            int64_t bytes,
                                            cuda::stream_ref stream,
                                            memory_resources mr)
{
  if (count == 0) { return make_empty_column(type_id::STRING); }

  auto pairs = make_counting_transform_iterator(
    size_type{0}, [strings] __device__(size_type i) -> cuda::std::pair<char const*, size_type> {
      auto value = strings[i];
      return cuda::std::pair<char const*, size_type>{value.data(), value.size_bytes()};
    });

  auto sizes = make_counting_transform_iterator(
    size_type{0}, [pairs] __device__(size_type i) -> size_type { return pairs[i].second; });

  auto offsets = strings::detail::create_offsets_child_column(bytes, count + 1, stream, mr);
  scan_offsets(sizes, count, offsets->mutable_view(), stream, mr);

  auto chars = strings::detail::make_chars_buffer(offsets->view(), bytes, pairs, count, stream, mr);

  return make_strings_column(count, std::move(offsets), std::move(chars), nulls, std::move(mask));
}

template <concepts::fixed_width T>
std::unique_ptr<column> materialize_fixed_width_list_child(values_view<T> const* lists,
                                                           data_type child_type,
                                                           int64_t rows,
                                                           int64_t elements,
                                                           input_offsetalator positions,
                                                           cuda::stream_ref stream,
                                                           memory_resources mr)
{
  if (elements == 0) { return make_empty_column(child_type); }

  auto child   = make_fixed_width_column(child_type, elements, mask_state::UNALLOCATED, stream, mr);
  using Rep    = device_storage_type_t<T>;
  auto* output = child->mutable_view().data<Rep>();

  auto mr_prop = cuda::std::execution::prop{cuda::mr::get_memory_resource, mr.get_temporary_mr()};
  auto env     = cuda::std::execution::env{stream, mr_prop};
  CUDF_CUDA_TRY(cub::DeviceFor::Bulk(
    rows,
    [lists, positions, output] __device__(size_type row) {
      auto first = positions[row];
      auto size  = positions[row + 1] - first;

      if (size != 0) {
        auto& list = lists[row];
        memcpy(output + first, list.data(), static_cast<size_t>(size) * sizeof(Rep));
      }
    },
    env));
  return child;
}

template <concepts::string_view T>
std::unique_ptr<column> materialize_string_list_child(values_view<T> const* lists,
                                                      int64_t rows,
                                                      int64_t elements,
                                                      input_offsetalator positions,
                                                      int64_t bytes,
                                                      cuda::stream_ref stream,
                                                      memory_resources mr)
{
  if (elements == 0) { return make_empty_column(type_id::STRING); }

  cuda::device_buffer<size_type> labels{
    stream, mr.get_temporary_mr(), static_cast<size_t>(elements), cuda::no_init};
  label_segments(
    positions, positions + rows + 1, labels.data(), labels.data() + elements, stream, mr);
  auto* owners = labels.data();
  auto strings = make_counting_transform_iterator(
    size_type{0}, [lists, owners, positions] __device__(size_type i) -> string_view {
      auto row = owners[i];
      return lists[row].element(i - positions[row]);
    });

  return materialize_strings(strings,
                             elements,
                             create_null_mask(0, mask_state::UNALLOCATED, stream, mr),
                             0,
                             bytes,
                             stream,
                             mr);
}

template <typename T>
std::unique_ptr<column> materialize_lists(encoded_type type,
                                          int64_t rows,
                                          int64_t null_count,
                                          column_output::sizing sizes,
                                          values_view<T> const* lists,
                                          cuda::device_buffer<uint32_t> validity,
                                          cuda::stream_ref stream,
                                          memory_resources mr)
{
  auto list_sizes = make_counting_transform_iterator(
    size_type{0}, [lists] __device__(size_type i) -> int64_t { return lists[i].size(); });
  auto offsets =
    make_numeric_column(data_type{type_id::INT32}, rows + 1, mask_state::UNALLOCATED, stream, mr);
  scan_offsets(list_sizes, rows, offsets->mutable_view(), stream, mr);

  auto positions = offsetalator_factory::make_input_iterator(offsets->view());
  std::unique_ptr<column> child;
  if constexpr (concepts::fixed_width<T>) {
    auto child_type = decoded_type_of(encoded_type{type.element_type(), type.scale()});
    child           = materialize_fixed_width_list_child(
      lists, child_type, rows, sizes.list.elements, positions, stream, mr);
  } else {
    child = materialize_string_list_child(
      lists, rows, sizes.string_list.elements, positions, sizes.string_list.chars, stream, mr);
  }
  return make_lists_column(
    rows, std::move(offsets), std::move(child), null_count, std::move(validity));
}

struct materialize_column {
  encoded_type type;
  int64_t rows;
  int64_t null_count;
  column_output::sizing sizes;
  cuda::device_buffer<std::byte> values;
  cuda::device_buffer<uint32_t> validity;
  cuda::stream_ref stream;
  memory_resources mr;

  template <concepts::fixed_width T>
  std::unique_ptr<column> operator()()
  {
    return std::make_unique<column>(
      decoded_type_of(type), rows, std::move(values), std::move(validity), null_count);
  }

  template <concepts::values_view T>
    requires(concepts::fixed_width<typename T::value_type> ||
             concepts::string_view<typename T::value_type>)
  std::unique_ptr<column> operator()()
  {
    return materialize_lists(type,
                             rows,
                             null_count,
                             sizes,
                             reinterpret_cast<T const*>(values.data()),
                             std::move(validity),
                             stream,
                             mr);
  }

  template <concepts::string_view T>
  std::unique_ptr<column> operator()()
  {
    return materialize_strings(reinterpret_cast<T const*>(values.data()),
                               rows,
                               std::move(validity),
                               null_count,
                               sizes.string.chars,
                               stream,
                               mr);
  }

  template <typename T>
  std::unique_ptr<column> operator()()
  {
    CUDF_FAIL("Unsupported decoded value materialization", std::invalid_argument);
  }
};

}  // namespace

std::unique_ptr<column> materialize(encoded_type type,
                                    int64_t rows,
                                    int64_t null_count,
                                    column_output::sizing sizes,
                                    cuda::device_buffer<std::byte> values,
                                    cuda::device_buffer<uint32_t> validity,
                                    cuda::stream_ref stream,
                                    memory_resources mr)
{
  CUDF_EXPECTS(rows >= 0 && rows <= std::numeric_limits<size_type>::max(),
               "Materialized output exceeds the cuDF row limit",
               std::overflow_error);
  CUDF_EXPECTS(null_count >= 0 && null_count <= rows,
               "Decoded null count must be within the row count",
               std::invalid_argument);

  if (type.is_list() || type.value_type() == encoded_value_type::STRING_VIEW) {
    CUDF_EXPECTS(rows < std::numeric_limits<size_type>::max(),
                 "Decoded values require space for a terminal offset",
                 std::overflow_error);
  }

  if (type.is_list()) {
    auto const strings  = type.element_type() == encoded_value_type::STRING_VIEW;
    auto const elements = strings ? sizes.string_list.elements : sizes.list.elements;
    CUDF_EXPECTS(elements >= 0, "Decoded list size exceeds the address range", std::overflow_error);
    CUDF_EXPECTS(elements <= std::numeric_limits<size_type>::max(),
                 "Decoded list child exceeds the cuDF row limit",
                 std::overflow_error);

    if (strings) {
      CUDF_EXPECTS(sizes.string_list.chars >= 0,
                   "Decoded string list bytes exceed the address range",
                   std::overflow_error);
      CUDF_EXPECTS(elements < std::numeric_limits<size_type>::max(),
                   "Decoded string list child requires space for a terminal offset",
                   std::overflow_error);
    }
  } else if (type.value_type() == encoded_value_type::STRING_VIEW) {
    CUDF_EXPECTS(sizes.string.chars >= 0,
                 "Decoded string bytes exceed the address range",
                 std::overflow_error);
  }

  return encoded_type_dispatcher(
    type,
    materialize_column{
      type, rows, null_count, sizes, std::move(values), std::move(validity), stream, mr});
}

}  // namespace cudf::detail
