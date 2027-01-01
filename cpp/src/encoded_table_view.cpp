/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/detail/codec_null_mask.hpp>
#include <cudf/detail/encoded_column_device_view.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/visitor_overload.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <cuda/std/cstddef>
#include <cuda/std/cstdint>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cudf {

namespace {

using host_view        = encoded_column_view;
using host_header      = host_view::header;
using device_component = host_view::device_component;
using device_header    = encoded_column_device_view::header;

size_t inline_component_size(host_view::component const& component)
{
  if (auto* source = std::get_if<host_view::inline_component>(&component)) {
    return detail::round_up_safe<size_t>((*source)->size(), alignof(cuda::std::max_align_t));
  }

  return 0;
}

size_t inline_component_size(host_header::storage const& header)
{
  return std::visit(
    detail::visitor_overload{
      [](host_header::fixed_width const& h) {
        return inline_component_size(h.values) + inline_component_size(h.nullmask);
      },
      [](host_header::string const& h) {
        return inline_component_size(h.string_offsets) + inline_component_size(h.chars) +
               inline_component_size(h.nullmask);
      },
      [](host_header::fixed_width_dictionary const& h) {
        return inline_component_size(h.indices) + inline_component_size(h.values) +
               inline_component_size(h.nullmask);
      },
      [](host_header::string_dictionary const& h) {
        return inline_component_size(h.indices) + inline_component_size(h.string_offsets) +
               inline_component_size(h.chars) + inline_component_size(h.nullmask);
      },
      [](host_header::fixed_width_list const& h) {
        return inline_component_size(h.list_offsets) + inline_component_size(h.values) +
               inline_component_size(h.nullmask) + inline_component_size(h.element_nullmask);
      },
      [](host_header::string_list const& h) {
        return inline_component_size(h.list_offsets) + inline_component_size(h.string_offsets) +
               inline_component_size(h.chars) + inline_component_size(h.nullmask) +
               inline_component_size(h.element_nullmask);
      },
      [](host_header::user_defined const& h) {
        return inline_component_size(h.values) + inline_component_size(h.validity);
      },
      [](host_header::user_data const& h) { return inline_component_size(h.data); },
      [](host_header::indexed const&) { return size_t{0}; },
    },
    header);
}

size_t inline_component_size(encoded_table_view const& input)
{
  size_t bytes = 0;
  for (auto const& column : input) {
    bytes += inline_component_size(column.get_header());
  }
  return bytes;
}

encoded_column_device_view stage_header(encoded_column_view const& input,
                                        std::byte* host,
                                        std::byte* device,
                                        size_t& cursor)
{
  auto stage = [&](host_view::component const& component) -> void const* {
    if (auto* source = std::get_if<device_component>(&component)) { return source->data; }

    auto& bytes   = *std::get<host_view::inline_component>(component);
    auto* pointer = device + cursor;
    memcpy(host + cursor, bytes.data(), bytes.size());
    cursor += detail::round_up_safe<size_t>(bytes.size(), alignof(cuda::std::max_align_t));
    return pointer;
  };

  auto make       = [](auto header) { return encoded_column_device_view{header}; };
  auto row_offset = input.offset();
  auto scale      = input.type().scale();
  auto visitor    = detail::visitor_overload{
    [&](host_header::fixed_width const& h) {
      struct device_header::fixed_width header{
        row_offset, stage(h.values), static_cast<bitmask_type const*>(stage(h.nullmask)), scale};
      return make(header);
    },
    [&](host_header::string const& h) {
      struct device_header::string header{row_offset,
                                          h.string_offsets_offset,
                                          stage(h.string_offsets),
                                          static_cast<char const*>(stage(h.chars)),
                                          static_cast<bitmask_type const*>(stage(h.nullmask))};
      return make(header);
    },
    [&](host_header::fixed_width_dictionary const& h) {
      struct device_header::fixed_width_dictionary header{
        row_offset,
        h.indices_offset,
        h.values_offset,
        stage(h.indices),
        stage(h.values),
        static_cast<bitmask_type const*>(stage(h.nullmask)),
        scale};
      return make(header);
    },
    [&](host_header::string_dictionary const& h) {
      struct device_header::string_dictionary header{
        row_offset,
        h.indices_offset,
        h.values_offset,
        h.string_offsets_offset,
        stage(h.indices),
        stage(h.string_offsets),
        static_cast<char const*>(stage(h.chars)),
        static_cast<bitmask_type const*>(stage(h.nullmask))};
      return make(header);
    },
    [&](host_header::fixed_width_list const& h) {
      struct device_header::fixed_width_list header{
        row_offset,
        h.list_offsets_offset,
        h.values_offset,
        stage(h.list_offsets),
        stage(h.values),
        static_cast<bitmask_type const*>(stage(h.nullmask)),
        static_cast<bitmask_type const*>(stage(h.element_nullmask)),
        scale};
      return make(header);
    },
    [&](host_header::string_list const& h) {
      struct device_header::string_list header{
        row_offset,
        h.list_offsets_offset,
        h.values_offset,
        h.string_offsets_offset,
        stage(h.list_offsets),
        stage(h.string_offsets),
        static_cast<char const*>(stage(h.chars)),
        static_cast<bitmask_type const*>(stage(h.nullmask)),
        static_cast<bitmask_type const*>(stage(h.element_nullmask))};
      return make(header);
    },
    [&](host_header::user_defined const& h) {
      struct device_header::user_defined header{row_offset, stage(h.values), stage(h.validity)};
      return make(header);
    },
    [&](host_header::user_data const& h) {
      struct device_header::user_data header{stage(h.data)};
      return make(header);
    },
    [&](host_header::indexed const&) {
      struct device_header::indexed header{row_offset};
      return make(header);
    },
  };

  return std::visit(visitor, input.get_header());
}

}  // namespace

encoded_table_view::encoded_table_view(table_view const& table) : _num_rows{table.num_rows()}
{
  for (auto const& column : table) {
    _columns.push_back(encoded_column_view::from_column_view(column, _num_rows, true));
  }
}

encoded_table_view::encoded_table_view(std::vector<encoded_column_view> columns)
  : _columns{std::move(columns)}, _num_rows{_columns.empty() ? 0 : _columns.front().size()}
{
  validate();
}

encoded_table_view::encoded_table_view(std::span<encoded_column_view const> columns)
  : encoded_table_view(std::vector<encoded_column_view>{columns.begin(), columns.end()})
{
}

void encoded_table_view::validate() const
{
  CUDF_EXPECTS(_columns.size() <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
               "Too many encoded table columns",
               std::invalid_argument);
  CUDF_EXPECTS(
    std::ranges::all_of(_columns, [this](auto& column) { return column.size() == _num_rows; }),
    "Encoded table columns must have equal logical row counts",
    std::invalid_argument);
}

encoded_table_view::device_buffer encoded_table_view::to_device(cuda::stream_ref stream,
                                                                memory_resources mr) const
{
  return device_buffer{*this, stream, mr};
}

constexpr auto inline_components_alignment = cuda::std::execution::prop{
  cuda::allocation_alignment, std::max(alignof(cuda::std::max_align_t), size_t{256})};

encoded_table_view::device_buffer::device_buffer(encoded_table_view const& input,
                                                 cuda::stream_ref stream,
                                                 memory_resources mr)
  : _stream{stream},
    _columns{stream, mr.get_output_mr(), static_cast<size_t>(input.num_columns()), cuda::no_init},
    _host_columns{stream, get_pinned_memory_resource(), _columns.size(), cuda::no_init},
    _varying{stream,
             mr.get_output_mr(),
             static_cast<size_t>(codec::detail::num_mask_words(input.num_columns())),
             cuda::no_init},
    _host_varying{stream, get_pinned_memory_resource(), _varying.size(), cuda::no_init},
    _inline_components{stream,
                       mr.get_output_mr(),
                       inline_component_size(input),
                       cuda::no_init,
                       inline_components_alignment},
    _host_inline_components{stream,
                            get_pinned_memory_resource(),
                            _inline_components.size(),
                            cuda::no_init,
                            inline_components_alignment},
    _num_columns{input.num_columns()}
{
  if (input.is_empty()) { return; }

  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  std::fill_n(_host_varying.data(), _host_varying.size(), bitmask_type{0});
  size_t cursor = 0;

  for (int64_t i = 0; i < _num_columns; ++i) {
    if (input.column(i).is_varying()) { codec::detail::set_mask(_host_varying.data(), i); }

    _host_columns.data()[i] = stage_header(
      input.column(i), _host_inline_components.data(), _inline_components.data(), cursor);
  }

  CUDF_EXPECTS(cursor == _inline_components.size(), "Invalid encoded component extent");

  detail::cuda_memcpy_async<encoded_column_device_view>(
    _columns,
    host_span<encoded_column_device_view const>{_host_columns.data(), _host_columns.size(), true},
    stream);
  detail::cuda_memcpy_async<bitmask_type>(
    _varying,
    host_span<bitmask_type const>{_host_varying.data(), _host_varying.size(), true},
    stream);
  detail::cuda_memcpy_async<std::byte>(
    _inline_components,
    host_span<std::byte const>{
      _host_inline_components.data(), _host_inline_components.size(), true},
    stream);
}

encoded_table_view::device_buffer::device_buffer(device_buffer&& other) noexcept
  : _stream{other._stream},
    _columns{std::move(other._columns)},
    _host_columns{std::move(other._host_columns)},
    _varying{std::move(other._varying)},
    _host_varying{std::move(other._host_varying)},
    _inline_components{std::move(other._inline_components)},
    _host_inline_components{std::move(other._host_inline_components)},
    _num_columns{std::exchange(other._num_columns, 0)}
{
}

encoded_table_view::device_buffer::~device_buffer()
{
  // Host staging must outlive pending uploads, including exceptions in later input uploads.
  if (_num_columns != 0) { (void)cudaStreamSynchronize(_stream.get()); }
}

device_span<encoded_column_device_view const> encoded_table_view::device_buffer::columns()
  const noexcept
{
  return {_columns.data(), _columns.size()};
}

device_span<bitmask_type const> encoded_table_view::device_buffer::varying() const noexcept
{
  return {_varying.data(), _varying.size()};
}

}  // namespace cudf
