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
    // lengths before i); the padded scan writes the trailing total device-side, so no
    // host-to-device copy ever reads stack-local memory after the frame exits.
    thrust::exclusive_scan(
      policy, lengths.begin(), lengths.end(), run_starts.begin(), size_type{0});
  }
  auto const total = thrust::reduce(policy, lengths.begin(), lengths.end(), size_type{0});
  thrust::fill_n(policy, run_starts.begin() + parent.num_rows, 1, total);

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

namespace {

/**
 * @brief Reindexes one axis by an index map in the same row space: output row j addresses
 * `base` through `index_map[j]`, and row j is absent when `index_map` marks it absent,
 * `index_map` resolves out of bounds, or the base row was absent.
 *
 * The base axis may be any kind; the result is always EXPLICIT.
 */
CUDF_KERNEL void reindex_axis_kernel(row_map_view base,
                                     row_map_view index_map,
                                     size_type base_num_rows,
                                     size_type* out_map,
                                     bitmask_type* out_presence,
                                     size_type num_rows)
{
  auto const tid    = cuda::gpu_thread.index_as<thread_index_type>(cuda::grid).x;
  auto const stride = cuda::gpu_thread.dims_as<thread_index_type>(cuda::grid).x;
  auto const n      = static_cast<thread_index_type>(num_rows);
  for (auto j = tid; j < n; j += stride) {
    auto const row = static_cast<size_type>(j);
    if (not row_is_present(index_map, row)) { continue; }
    auto const idx = resolved_row(index_map, row);
    if (idx < 0 or idx >= base_num_rows) { continue; }
    if (not row_is_present(base, idx)) { continue; }
    out_map[row] = resolved_row(base, idx);
    if (out_presence != nullptr) {
      cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{out_presence[row / 32]};
      ref.fetch_or(bitmask_type{1} << (row % 32));
    }
  }
}

// Reindexes one accumulated axis by an index map, producing an owning EXPLICIT axis.
// The presence buffer exists only when some row ends up absent, so an all-present
// result stays indistinguishable from a non-nullable stock gather.
struct reindexed_axis {
  cuda::device_buffer<size_type> map;
  std::optional<cuda::device_buffer<bitmask_type>> presence;  ///< Empty = every row present
};

reindexed_axis reindex_axis(row_map_view const& base,
                            size_type base_num_rows,
                            row_map_view const& index_map,
                            size_type num_rows,
                            cuda::stream_ref stream,
                            cudf::memory_resources mr)
{
  auto const out_mr = mr.get_output_mr();
  auto result       = reindexed_axis{
    cuda::device_buffer<size_type>(stream, out_mr, num_rows, cuda::no_init), std::nullopt};
  if (num_rows == 0) { return result; }
  result.presence = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
    (static_cast<size_t>(num_rows) + 31) / 32, stream, mr);
  auto const config = grid_1d(num_rows, compose_threads_per_block);
  reindex_axis_kernel<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
    base, index_map, base_num_rows, result.map.data(), result.presence->data(), num_rows);

  auto const counting = cuda::counting_iterator<size_type>{0};
  auto const absent   = thrust::transform_reduce(
    rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
    counting,
    counting + num_rows,
    [presence_data = result.presence->data()] __device__(size_type i) -> size_type {
      return ((presence_data[i / 32] >> (i % 32)) & bitmask_type{1}) == 0 ? size_type{1}
                                                                            : size_type{0};
    },
    size_type{0},
    thrust::plus<size_type>{});
  size_type host_absent = static_cast<size_type>(absent);
  cudf::detail::sync_stream(stream);
  if (host_absent == 0) { result.presence.reset(); }
  return result;
}

}  // namespace

std::unique_ptr<selection> compose(selection_view const& level2,
                                   selection_view const& level1,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  validate_selection_view(level2);
  validate_selection_view(level1);
  CUDF_EXPECTS(level2.maps.size() == 1 and level1.maps.size() == 1,
               "Multi-axis selections are not supported yet");

  auto const out_mr   = mr.get_output_mr();
  auto const temp_mr  = mr.get_temporary_mr();
  auto const num_rows = level2.num_rows;
  auto const& m2      = level2.maps[0];
  auto const& m1      = level1.maps[0];

  auto map = cuda::device_buffer<size_type>(stream, out_mr, num_rows, cuda::no_init);

  // An EXPLICIT level may carry out-of-bounds entries even with an empty presence span;
  // the kernel records such rows as absent, so the presence buffer must exist to hold them.
  auto const need_presence = m2.kind == row_map_kind::EXPLICIT or m1.kind == row_map_kind::EXPLICIT;
  std::optional<cuda::device_buffer<bitmask_type>> presence;
  if (need_presence and num_rows > 0) {
    presence = cudf::detail::make_zeroed_device_buffer_async<bitmask_type>(
      (static_cast<size_t>(num_rows) + 31) / 32, stream, out_mr);
  }

  if (num_rows > 0) {
    auto const config = grid_1d(num_rows, compose_threads_per_block);
    compose_rows_kernel<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
      m2, m1, level1.num_rows, map.data(), need_presence ? presence->data() : nullptr, num_rows);

    if (need_presence) {
      // Drop the presence buffer when no row was actually absent: an all-present chain must
      // stay indistinguishable from a stock gather, whose output is non-nullable.
      auto const counting = cuda::counting_iterator<size_type>{0};
      auto const absent   = thrust::transform_reduce(
        rmm::exec_policy_nosync(stream, temp_mr),
        counting,
        counting + num_rows,
        [presence_data = presence->data()] __device__(size_type i) -> size_type {
          return ((presence_data[i / 32] >> (i % 32)) & bitmask_type{1}) == 0 ? size_type{1}
                                                                                : size_type{0};
        },
        size_type{0},
        thrust::plus<size_type>{});
      cudf::detail::sync_stream(stream);
      if (absent == 0) { presence.reset(); }
    }
  }

  auto result = std::make_unique<selection>(
    std::move(map),
    presence.has_value() ? std::move(*presence) : cuda::device_buffer<bitmask_type>{stream, out_mr},
    m2.sorted and m1.sorted);

  // The output rows are level2's rows, so its run structure carries over.
  if (not level2.segments.empty()) {
    auto segments =
      cuda::device_buffer<size_type>(stream, out_mr, level2.segments.size(), cuda::no_init);
    thrust::copy(rmm::exec_policy_nosync(stream, temp_mr),
                 level2.segments.begin(),
                 level2.segments.end(),
                 segments.begin());
    result->set_segments(std::move(segments));
  }
  return result;
}

std::unique_ptr<table> gather(selected_table_view const& selected,
                              cuda::stream_ref stream,
                              cudf::memory_resources mr)
{
  auto const& rows = selected.rows;
  validate_selection_view(rows);
  CUDF_EXPECTS(rows.maps.size() == selected.sources.size(),
               "One row-map axis per source is required");
  for (auto const& binding : selected.columns) {
    CUDF_EXPECTS(
      binding.source >= 0 and binding.source < static_cast<size_type>(selected.sources.size()),
      "Column binding source index out of range");
    CUDF_EXPECTS(
      binding.column >= 0 and binding.column < selected.sources[binding.source].num_columns(),
      "Column binding column index out of range");
  }

  auto const temp_mr  = mr.get_temporary_mr();
  auto const num_rows = rows.num_rows;
  auto out            = std::vector<std::unique_ptr<column>>(selected.columns.size());

  for (size_t s = 0; s < selected.sources.size(); ++s) {
    auto positions = std::vector<size_type>{};
    auto bound     = std::vector<column_view>{};
    for (size_t b = 0; b < selected.columns.size(); ++b) {
      if (selected.columns[b].source == static_cast<size_type>(s)) {
        positions.push_back(static_cast<size_type>(b));
        bound.push_back(selected.sources[s].column(selected.columns[b].column));
      }
    }
    if (bound.empty()) { continue; }

    if (rows.maps[s].kind == row_map_kind::IDENTITY and
        num_rows == selected.sources[s].num_rows()) {
      // Output row i IS source row i and the row counts coincide: the gathered column IS
      // the source column, so no index resolution and no gather.
      for (size_t i = 0; i < positions.size(); ++i) {
        out[positions[i]] = std::make_unique<column>(bound[i], stream, mr);
      }
      continue;
    }

    // Zero-copy axes: a presence-free EXPLICIT map resolves to its own map span (map values
    // at absent rows never materialize), and an IDENTITY map over a source subrange resolves
    // to the counting sequence. Both skip resolve_rows' allocation + transform kernel and
    // gather straight from iterators over existing elements. STRIDED and presence-carrying
    // EXPLICIT axes keep resolve_rows.
    auto const& map_axis = rows.maps[s];
    auto const zero_copy =
      (map_axis.kind == row_map_kind::EXPLICIT and map_axis.presence.empty()) or
      (map_axis.kind == row_map_kind::IDENTITY and num_rows != selected.sources[s].num_rows());
    if (zero_copy) {
      if (map_axis.kind == row_map_kind::EXPLICIT) {
        auto resolved = gather(table_view{bound},
                               map_axis.map.begin(),
                               map_axis.map.end(),
                               out_of_bounds_policy::DONT_CHECK,
                               stream,
                               mr);
        auto released = resolved->release();
        for (size_t i = 0; i < positions.size(); ++i) {
          out[positions[i]] = std::move(released[i]);
        }
      } else {
        auto resolved = gather(table_view{bound},
                               cuda::counting_iterator<size_type>{0},
                               cuda::counting_iterator<size_type>{0} + num_rows,
                               out_of_bounds_policy::DONT_CHECK,
                               stream,
                               mr);
        auto released = resolved->release();
        for (size_t i = 0; i < positions.size(); ++i) {
          out[positions[i]] = std::move(released[i]);
        }
      }
      continue;
    }

    // Out-of-bounds sentinel for absent rows under NULLIFY; never negative.
    auto const absent_sentinel = selected.sources[s].num_rows();
    auto map = resolve_rows(rows.maps[s], num_rows, absent_sentinel, stream, temp_mr);
    // Absence is carried only by the presence bit, so an empty presence vector means every
    // resolved entry is in-bounds and the output must keep stock-gather nullability (a
    // nullable source still propagates its nulls under DONT_CHECK).
    auto const bounds = rows.maps[s].presence.empty() ? out_of_bounds_policy::DONT_CHECK
                                                      : out_of_bounds_policy::NULLIFY;
    auto gathered =
      gather(table_view{bound}, map.begin(), map.begin() + num_rows, bounds, stream, mr);
    auto released = gathered->release();
    for (size_t i = 0; i < positions.size(); ++i) {
      out[positions[i]] = std::move(released[i]);
    }
  }
  return std::make_unique<table>(std::move(out), num_rows);
}

void advance_join_chain(join_chain& chain,
                        chain_join_type join_type,
                        selected_join_output&& output,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  CUDF_EXPECTS(output.right_map != nullptr, "Join output must carry the right-map axis");
  CUDF_EXPECTS(static_cast<size_type>(output.right_map->size()) == output.num_rows,
               "Join output axes must match the output row count");
  CUDF_EXPECTS(output.positions != nullptr or output.positions_identity,
               "A non-identity join output must carry the positions axis");
  CUDF_EXPECTS(output.positions == nullptr or
                 static_cast<size_type>(output.positions->size()) == output.num_rows,
               "Join output axes must match the output row count");
  CUDF_EXPECTS(not chain._finalized, "No link may follow the chain's right/full outer final link");

  auto const positions_axis =
    output.positions_identity
      ? row_map_view{row_map_kind::IDENTITY, 0, 1, {}, {}, false}
      : row_map_view{
          row_map_kind::EXPLICIT,
          0,
          1,
          device_span<size_type const>(output.positions->data(), output.positions->size()),
          output.positions_presence
            ? device_span<bitmask_type const>(output.positions_presence->data(),
                                              output.positions_presence->size())
            : device_span<bitmask_type const>{},
          false};

  auto const num_rows = output.num_rows;
  if (chain._views.empty()) {
    // Fresh chain: the positions map becomes the fact axis (output rows -> fact source
    // rows). An identity positions map keeps the fact axis IDENTITY over num_rows.
    if (output.positions_identity) {
      chain._num_rows      = num_rows;
      chain._fact_identity = true;
      chain._views.push_back(row_map_view{row_map_kind::IDENTITY, 0, 1, {}, {}, false});
    } else {
      chain._maps.insert(chain._maps.begin(), std::move(*output.positions));
      chain._presences.insert(
        chain._presences.begin(),
        output.positions_presence
          ? std::optional<cuda::device_buffer<bitmask_type>>{std::move(*output.positions_presence)}
          : std::nullopt);
      chain._fact_identity = false;
    }
  } else if (not output.positions_identity) {
    // The link reshapes the output row space: reindex every accumulated axis by the new
    // positions map, conjoining absence. An IDENTITY fact axis reindexed by `positions`
    // IS `positions` itself, so it adopts the buffer; the dim axes must still be reindexed
    // into the output row space.
    if (chain._fact_identity) {
      // An identity fact has no map buffer, so every _maps entry is a dim axis and all of
      // them must move into the new output row space.
      for (size_t i = 0; i < chain._maps.size(); ++i) {
        auto const view = row_map_view{
          row_map_kind::EXPLICIT,
          0,
          1,
          device_span<size_type const>(chain._maps[i]->data(), chain._maps[i]->size()),
          chain._presences[i] ? device_span<bitmask_type const>(chain._presences[i]->data(),
                                                                chain._presences[i]->size())
                              : device_span<bitmask_type const>{},
          false};
        auto reindexed = reindex_axis(view, chain._num_rows, positions_axis, num_rows, stream, mr);
        chain._maps[i] = std::move(reindexed.map);
        chain._presences[i] = std::move(reindexed.presence);
      }
      chain._maps.insert(chain._maps.begin(), std::move(*output.positions));
      chain._presences.insert(
        chain._presences.begin(),
        output.positions_presence
          ? std::optional<cuda::device_buffer<bitmask_type>>{std::move(*output.positions_presence)}
          : std::nullopt);
      chain._fact_identity = false;
    } else {
      for (size_t i = 0; i < chain._maps.size(); ++i) {
        auto const view = row_map_view{
          row_map_kind::EXPLICIT,
          0,
          1,
          device_span<size_type const>(chain._maps[i]->data(), chain._maps[i]->size()),
          chain._presences[i] ? device_span<bitmask_type const>(chain._presences[i]->data(),
                                                                chain._presences[i]->size())
                              : device_span<bitmask_type const>{},
          false};
        auto reindexed = reindex_axis(view, chain._num_rows, positions_axis, num_rows, stream, mr);
        chain._maps[i] = std::move(reindexed.map);
        chain._presences[i] = std::move(reindexed.presence);
      }
    }
  } else {
    // Identity composition: output row j is selection row j, so the accumulated axes carry
    // over unchanged and the output must cover exactly the chain's rows.
    CUDF_EXPECTS(num_rows == chain._num_rows,
                 "An identity join output must cover the chain's current rows");
  }
  chain._num_rows = num_rows;

  // Every join type appends its dim axis; a 1:1 LEFT_OUTER additionally keeps the fact axis
  // IDENTITY (handled above by leaving it untouched).
  chain._maps.push_back(std::move(*output.right_map));
  chain._presences.push_back(
    output.right_map_presence
      ? std::optional<cuda::device_buffer<bitmask_type>>{std::move(*output.right_map_presence)}
      : std::nullopt);

  chain._views.clear();
  if (chain._fact_identity) {
    chain._views.push_back(row_map_view{row_map_kind::IDENTITY, 0, 1, {}, {}, false});
  }
  for (size_t i = 0; i < chain._maps.size(); ++i) {
    auto& map      = *chain._maps[i];
    auto& presence = chain._presences[i];
    chain._views.push_back(
      row_map_view{row_map_kind::EXPLICIT,
                   0,
                   1,
                   device_span<size_type const>(map.data(), map.size()),
                   presence ? device_span<bitmask_type const>(presence->data(), presence->size())
                            : device_span<bitmask_type const>{},
                   false});
  }
  if (join_type == chain_join_type::RIGHT_OUTER or join_type == chain_join_type::FULL_OUTER) {
    chain._finalized = true;
  }
}

selection_view join_chain_view(join_chain const& chain)
{
  return {chain._num_rows, std::span<row_map_view const>(chain._views), {}};
}

}  // namespace detail

namespace {
// A member function cannot carry an extended __device__ lambda (nvcc requires the enclosing
// class to allow its address to be taken), so the seed-clone helper lives at namespace scope.
struct strided_seed_fn {
  size_type offset;
  size_type stride;
  __device__ size_type operator()(size_type row) const { return offset + row * stride; }
};
}  // namespace

join_chain::join_chain(selection_view const& initial_fact,
                       cuda::stream_ref stream,
                       cudf::memory_resources mr)
{
  cudf::detail::validate_selection_view(initial_fact);
  CUDF_EXPECTS(initial_fact.maps.size() == 1,
               "A chain seed requires a single-axis selection over the fact table");
  CUDF_EXPECTS(initial_fact.num_rows > 0, "A chain seed selection must be non-empty");

  auto const& axis = initial_fact.maps.front();
  if (axis.kind == row_map_kind::IDENTITY) {
    // Identity seed: no map buffer to clone; the fact axis is the identity over the seed's
    // row count and carries the seed's presence.
    _num_rows      = initial_fact.num_rows;
    _fact_identity = true;
    _views.push_back(row_map_view{row_map_kind::IDENTITY, 0, 1, {}, {}, false});
    return;
  }

  // Clone the axis into owning buffers: the caller's selection may die after construction.
  auto map = cuda::device_buffer<size_type>(
    stream, mr.get_output_mr(), static_cast<std::size_t>(initial_fact.num_rows), cuda::no_init);
  if (axis.kind == row_map_kind::STRIDED) {
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{initial_fact.num_rows},
                      map.begin(),
                      strided_seed_fn{axis.offset, axis.stride});
  } else {
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(
      map.data(), axis.map.data(), map.size() * sizeof(size_type), stream.get()));
    cudf::detail::sync_stream(stream);
  }
  std::optional<cuda::device_buffer<bitmask_type>> presence;
  if (not axis.presence.empty()) {
    presence = cuda::device_buffer<bitmask_type>(
      stream, mr.get_output_mr(), axis.presence.size(), cuda::no_init);
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(presence->data(),
                                             axis.presence.data(),
                                             presence->size() * sizeof(bitmask_type),
                                             stream.get()));
    cudf::detail::sync_stream(stream);
  }
  _maps.push_back(std::move(map));
  _presences.push_back(std::move(presence));
  _num_rows      = initial_fact.num_rows;
  _fact_identity = false;
  _views.push_back(row_map_view{
    row_map_kind::EXPLICIT,
    0,
    1,
    device_span<size_type const>(_maps[0]->data(), _maps[0]->size()),
    _presences[0] ? device_span<bitmask_type const>(_presences[0]->data(), _presences[0]->size())
                  : device_span<bitmask_type const>{},
    false});
}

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
