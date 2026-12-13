/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "row_selection.hpp"

#include <cudf/copying.hpp>
#include <cudf/detail/gather.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/selection.cuh>
#include <cudf/detail/utilities/assert.cuh>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/selection.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/atomic>
#include <cuda/buffer>
#include <cuda/iterator>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/transform.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cudf {

selection::selection(size_type num_rows) : _num_rows{num_rows}
{
  CUDF_EXPECTS(num_rows >= 0, "Selection row count must be non-negative");
  _view.kind = row_map_kind::IDENTITY;
  _views     = {_view};
}

selection::selection(size_type offset, size_type stride, size_type num_rows) : _num_rows{num_rows}
{
  CUDF_EXPECTS(num_rows >= 0, "Selection row count must be non-negative");
  CUDF_EXPECTS(stride >= 1, "Strided selection requires a positive stride");
  CUDF_EXPECTS(
    num_rows == 0 || static_cast<int64_t>(offset) + static_cast<int64_t>(num_rows - 1) * stride <=
                       std::numeric_limits<size_type>::max(),
    "Strided selection exceeds the size_type index range");
  _view.kind   = row_map_kind::STRIDED;
  _view.offset = offset;
  _view.stride = stride;
  _views       = {_view};
}

selection::selection(cuda::device_buffer<size_type>&& map, bool sorted)
  : _num_rows{static_cast<size_type>(map.size())}, _map{std::move(map)}
{
  CUDF_EXPECTS(_map->size() <= static_cast<size_t>(std::numeric_limits<size_type>::max()),
               "Explicit selection exceeds the size_type row count");
  _view.kind   = row_map_kind::EXPLICIT;
  _view.map    = device_span<size_type const>(_map->data(), _map->size());
  _view.sorted = sorted;
  _views       = {_view};
}

selection::selection(cuda::device_buffer<size_type>&& map,
                     cuda::device_buffer<bitmask_type>&& presence,
                     bool sorted)
  : _num_rows{static_cast<size_type>(map.size())},
    _map{std::move(map)},
    _presence{std::move(presence)}
{
  CUDF_EXPECTS(_map->size() <= static_cast<size_t>(std::numeric_limits<size_type>::max()),
               "Explicit selection exceeds the size_type row count");
  CUDF_EXPECTS(
    _presence->empty() || _presence->size() >= (static_cast<size_t>(_num_rows) + 31) / 32,
    "Presence bitmask does not cover the selection row count");
  _view.kind     = row_map_kind::EXPLICIT;
  _view.map      = device_span<size_type const>(_map->data(), _map->size());
  _view.presence = device_span<bitmask_type const>(_presence->data(), _presence->size());
  _view.sorted   = sorted;
  _views         = {_view};
}

void selection::set_segments(cuda::device_buffer<size_type>&& segments)
{
  _segments = std::move(segments);
}

selection_view selection::view() const
{
  auto segments_span = _segments.has_value()
                         ? device_span<size_type const>(_segments->data(), _segments->size())
                         : device_span<size_type const>{};
  return {_num_rows, std::span<row_map_view const>(_views), segments_span};
}

selected_table::selected_table(std::vector<table_view>&& sources,
                               std::vector<column_binding>&& columns,
                               std::unique_ptr<selection>&& rows)
  : _sources{std::move(sources)}, _columns{std::move(columns)}, _rows{std::move(rows)}
{
  CUDF_EXPECTS(_rows != nullptr, "Row selection must not be null");
  CUDF_EXPECTS(_rows->view().maps.size() == _sources.size(),
               "One row-map axis per source is required");
  for (auto const& binding : _columns) {
    CUDF_EXPECTS(binding.source >= 0 and binding.source < static_cast<size_type>(_sources.size()),
                 "Column binding source index out of range");
    CUDF_EXPECTS(binding.column >= 0 and binding.column < _sources[binding.source].num_columns(),
                 "Column binding column index out of range");
  }
}

selected_table_view selected_table::view() const
{
  return {std::span<table_view const>(_sources),
          std::span<column_binding const>(_columns),
          _rows->view()};
}

size_type selected_table::num_rows() const { return _rows->size(); }

namespace detail {

namespace {

constexpr size_type compose_threads_per_block{128};

/**
 * @brief Host-side validation of one axis; data-dependent properties (map values,
 * offset ordering) are call-side contracts per the no-introspection policy.
 */
void validate_row_map(row_map_view const& view, size_type num_rows)
{
  switch (view.kind) {
    case row_map_kind::EXPLICIT:
      CUDF_EXPECTS(view.map.size() == static_cast<size_t>(num_rows),
                   "Explicit row map size must match the selection row count");
      CUDF_EXPECTS(
        view.presence.empty() || view.presence.size() >= (static_cast<size_t>(num_rows) + 31) / 32,
        "Presence bitmask does not cover the selection row count");
      break;
    case row_map_kind::IDENTITY: break;
    case row_map_kind::STRIDED:
      CUDF_EXPECTS(view.stride >= 1, "Strided row map requires a positive stride");
      CUDF_EXPECTS(num_rows == 0 || static_cast<int64_t>(view.offset) +
                                        static_cast<int64_t>(num_rows - 1) * view.stride <=
                                      std::numeric_limits<size_type>::max(),
                   "Strided row map exceeds the size_type index range");
      break;
    default: CUDF_FAIL("Invalid row_map_kind");
  }
}

}  // namespace

void validate_selection_view(selection_view const& rows)
{
  CUDF_EXPECTS(rows.num_rows >= 0, "Selection row count must be non-negative");
  for (auto const& map : rows.maps) {
    validate_row_map(map, rows.num_rows);
  }
}

rmm::device_uvector<size_type> resolve_rows(row_map_view const& map_view,
                                            size_type num_rows,
                                            size_type absent_sentinel,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref temp_mr)
{
  validate_row_map(map_view, num_rows);
  auto out = rmm::device_uvector<size_type>(num_rows, stream, temp_mr);
  if (num_rows == 0) { return out; }

  auto const counting = cuda::counting_iterator<size_type>{0};
  thrust::transform(rmm::exec_policy_nosync(stream, temp_mr),
                    counting,
                    counting + num_rows,
                    out.begin(),
                    [map_view, absent_sentinel] __device__(size_type i) -> size_type {
                      return row_is_present(map_view, i) ? resolved_row(map_view, i)
                                                         : absent_sentinel;
                    });
  return out;
}

std::unique_ptr<selection> select_if(selection_view const& rows,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  validate_selection_view(rows);
  CUDF_EXPECTS(rows.maps.size() == 1, "Multi-axis selections are not supported yet");
  CUDF_EXPECTS(boolean_mask.type().id() == type_id::BOOL8,
               "Selection predicate must be of type BOOL8",
               cudf::data_type_error);
  CUDF_EXPECTS(boolean_mask.size() == rows.num_rows,
               "Selection predicate size must match the selection row count");

  auto const num_rows = rows.num_rows;
  auto const temp_mr  = mr.get_temporary_mr();
  auto const out_mr   = mr.get_output_mr();
  if (num_rows == 0) { return std::make_unique<selection>(0); }

  auto const policy   = rmm::exec_policy_nosync(stream, temp_mr);
  auto const counting = cuda::counting_iterator<size_type>{0};

  // Survival is decided by the predicate alone; per-axis absence travels into the
  // compacted presence bits below so an absent row stays absent, never a value.
  auto flags = rmm::device_uvector<int8_t>(num_rows, stream, temp_mr);
  {
    auto const mask_data   = boolean_mask.data<bool>();
    auto const mask_valid  = boolean_mask.null_mask();
    auto const mask_offset = boolean_mask.offset();  // null_mask() does not account for offset()
    thrust::transform(policy,
                      counting,
                      counting + num_rows,
                      flags.begin(),
                      [mask_data, mask_valid, mask_offset] __device__(size_type i) -> int8_t {
                        if (mask_valid != nullptr and
                            ((mask_valid[(i + mask_offset) / 32] >> ((i + mask_offset) % 32)) &
                             bitmask_type{1}) == 0) {
                          return int8_t{0};
                        }
                        return mask_data[i] ? int8_t{1} : int8_t{0};
                      });
  }

  auto surviving   = rmm::device_uvector<size_type>(num_rows, stream, temp_mr);
  auto const end   = thrust::copy_if(policy,
                                   counting,
                                   counting + num_rows,
                                   flags.begin(),
                                   surviving.begin(),
                                   [] __device__(int8_t flag) -> bool { return flag != 0; });
  auto const count = static_cast<size_type>(end - surviving.begin());

  auto const axis = rows.maps[0];
  auto map_out    = cuda::device_buffer<size_type>(stream, out_mr, count, cuda::no_init);
  if (count > 0) {
    thrust::transform(policy,
                      surviving.begin(),
                      surviving.begin() + count,
                      map_out.begin(),
                      [axis] __device__(size_type i) -> size_type {
                        // Unspecified at absent rows; the output presence bit governs.
                        return row_is_present(axis, i) ? resolved_row(axis, i) : size_type{0};
                      });
  }

  std::optional<cuda::device_buffer<bitmask_type>> presence_out;
  if (not axis.presence.empty() and count > 0) {
    auto const words = (static_cast<size_t>(count) + 31) / 32;
    presence_out =
      cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(words, stream, out_mr);
    thrust::for_each(
      policy,
      counting,
      counting + count,
      [axis, surviving_data = surviving.data(), presence_data = presence_out->data()] __device__(
        size_type j) {
        auto const input_row = surviving_data[j];
        if (row_is_present(axis, input_row)) {
          cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{presence_data[j / 32]};
          ref.fetch_or(bitmask_type{1} << (j % 32));
        }
      });
  }

  // Preserve the run structure: prefix sums of the survival flags give the surviving
  // count at every original boundary, so empty runs stay empty in the output.
  std::optional<cuda::device_buffer<size_type>> segments_out;
  if (not rows.segments.empty()) {
    auto const num_runs = static_cast<size_type>(rows.segments.size()) - 1;
    auto prefix         = rmm::device_uvector<size_type>(num_rows + 1, stream, temp_mr);
    thrust::exclusive_scan(policy, flags.begin(), flags.end(), prefix.begin(), size_type{0});
    thrust::fill(policy, prefix.begin() + num_rows, prefix.begin() + num_rows + 1, count);
    segments_out = cuda::device_buffer<size_type>(stream, out_mr, num_runs + 1, cuda::no_init);
    thrust::transform(policy,
                      counting,
                      counting + (num_runs + 1),
                      segments_out->begin(),
                      [prefix_data = prefix.data(), segments = rows.segments] __device__(
                        size_type run) -> size_type { return prefix_data[segments[run]]; });
  }

  auto result = std::make_unique<selection>(std::move(map_out),
                                            presence_out.has_value()
                                              ? std::move(*presence_out)
                                              : cuda::device_buffer<bitmask_type>{stream, out_mr},
                                            axis.sorted);
  if (segments_out.has_value()) { result->set_segments(std::move(*segments_out)); }
  return result;
}

std::unique_ptr<selection> select_ranges(selection_view const& parent,
                                         device_span<size_type const> offsets,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  validate_selection_view(parent);
  CUDF_EXPECTS(parent.maps.size() == 1, "Multi-axis selections are not supported yet");
  CUDF_EXPECTS(offsets.size() == static_cast<size_t>(parent.num_rows) + 1,
               "Range offsets must provide one begin/end pair per parent output row");

  auto const temp_mr  = mr.get_temporary_mr();
  auto const out_mr   = mr.get_output_mr();
  auto const policy   = rmm::exec_policy_nosync(stream, temp_mr);
  auto const counting = cuda::counting_iterator<size_type>{0};
  auto const axis     = parent.maps[0];

  // Masked run lengths: absent parents contribute empty runs, never synthetic rows.
  auto lengths = rmm::device_uvector<size_type>(parent.num_rows, stream, temp_mr);
  if (parent.num_rows > 0) {
    thrust::transform(policy,
                      counting,
                      counting + parent.num_rows,
                      lengths.begin(),
                      [offsets_data = offsets.data(), axis] __device__(size_type i) -> size_type {
                        return row_is_present(axis, i) ? offsets_data[i + 1] - offsets_data[i]
                                                       : size_type{0};
                      });
  }

  // Run starts double as the output segments; the trailing entry is the total.
  auto run_starts = cudf::detail::make_zeroed_device_buffer_async<size_type>(
    static_cast<size_t>(parent.num_rows) + 1, stream, out_mr);
  if (parent.num_rows > 0) {
    // The exclusive scan of the lengths IS the run-start array (start_i = sum of the
    // lengths before i); only the trailing slot is overwritten with the total.
    thrust::exclusive_scan(
      policy, lengths.begin(), lengths.end(), run_starts.begin(), size_type{0});
  }
  auto const total = thrust::reduce(policy, lengths.begin(), lengths.end(), size_type{0});
  cudf::detail::cuda_memcpy_async<size_type>(
    cudf::device_span<size_type>{run_starts.data() + parent.num_rows, 1},
    cudf::host_span<size_type const>{&total, 1},
    stream);

  auto map = cuda::device_buffer<size_type>(stream, out_mr, total, cuda::no_init);
  if (total > 0) {
    auto const run_starts_data = run_starts.data();
    auto const offsets_data    = offsets.data();
    thrust::transform(policy,
                      counting,
                      counting + total,
                      map.begin(),
                      [run_starts_data, offsets_data, num_parents = parent.num_rows] __device__(
                        size_type j) -> size_type {
                        // Last run whose start is <= j: skips empty runs sharing a start.
                        auto const run =
                          static_cast<size_type>(
                            thrust::upper_bound(
                              thrust::seq, run_starts_data, run_starts_data + num_parents + 1, j) -
                            run_starts_data) -
                          1;
                        return offsets_data[run] + static_cast<size_type>(j - run_starts_data[run]);
                      });
  }

  auto result = std::make_unique<selection>(std::move(map), /*sorted=*/true);
  result->set_segments(std::move(run_starts));
  return result;
}

}  // namespace detail

std::unique_ptr<selection> select_if(selection_view const& rows,
                                     column_view const& boolean_mask,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::select_if(rows, boolean_mask, stream, mr);
}

std::unique_ptr<selection> select_ranges(selection_view const& parent,
                                         device_span<size_type const> offsets,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::select_ranges(parent, offsets, stream, mr);
}

std::unique_ptr<selection> compose(selection_view const& level2,
                                   selection_view const& level1,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::compose(level2, level1, stream, mr);
}

std::unique_ptr<table> gather(selected_table_view const& selected,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::gather(selected, stream, mr);
}

}  // namespace cudf
