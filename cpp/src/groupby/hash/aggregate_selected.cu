/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../selection/row_selection.hpp"
#include "compute_single_pass_aggs.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/copying.hpp>
#include <cudf/detail/gather.cuh>
#include <cudf/detail/groupby/groupby_helper.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/selection.cuh>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/atomic>
#include <cuda/hierarchy>
#include <thrust/gather.h>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace cudf {

namespace {

constexpr size_type validity_threads_per_block{128};

// TEMPORARY PROTOTYPE KNOBS - lever-attribution measurement only; remove before landing.
// A non-empty value other than "0" forces the corresponding committed-path behavior:
// DISABLE_SOURCE_CSR keeps the dictionary accessors (the dense-mask elision still applies);
// DISABLE_DENSE_MASK additionally rebuilds checked presence-ANDed masks (committed baseline).
bool prototype_knob_disabled(char const* name)
{
  auto const* raw = std::getenv(name);
  return raw != nullptr and raw[0] != '\0' and raw[0] != '0';
}

/**
 * @brief Whether every present row of `source`'s axis resolves to an in-bounds source row
 * with no device-side check, so dense index-space assumptions hold for the axis.
 *
 * IDENTITY/STRIDED are decided from host metadata alone; EXPLICIT is accepted only when a
 * key column is bound to the axis, since those keys are already gathered with DONT_CHECK
 * when presence is empty and thus already assume the map's legal-index contract. A
 * nonempty presence span means absence is possible, so nothing is assumed. No device scan.
 */
bool axis_dense_indices_legal(selected_table_view const& selected, size_type source, bool key_bound)
{
  auto const& axis    = selected.rows.maps[source];
  auto const src_rows = selected.sources[source].num_rows();
  auto const n        = static_cast<int64_t>(selected.rows.num_rows);
  if (not axis.presence.empty()) { return false; }
  switch (axis.kind) {
    case row_map_kind::IDENTITY: return n <= src_rows;
    case row_map_kind::STRIDED:
      return axis.offset >= 0 && static_cast<int64_t>(axis.offset) +
                                     static_cast<int64_t>(n > 0 ? n - 1 : 0) * axis.stride <
                                   src_rows;
    case row_map_kind::EXPLICIT: return key_bound;
    default: return false;
  }
}

/**
 * @brief Computes the per-selection-row validity of one bound measure column: the
 * presence bit of the binding's row-map axis ANDed with the source validity at the
 * resolved source row.
 *
 * Rows that are absent, resolve out of bounds, or read a null source element stay
 * clear in `out_mask`; every other row gets its bit set. `out_mask` must be
 * zero-initialized.
 */
CUDF_KERNEL void measure_validity_kernel(row_map_view map_view,
                                         column_device_view d_source,
                                         size_type const* resolved_rows,
                                         bitmask_type* out_mask,
                                         size_type num_rows)
{
  auto const tid    = cuda::gpu_thread.index_as<thread_index_type>(cuda::grid).x;
  auto const stride = cuda::gpu_thread.dims_as<thread_index_type>(cuda::grid).x;
  auto const n      = static_cast<thread_index_type>(num_rows);
  for (auto i = tid; i < n; i += stride) {
    auto const row = static_cast<size_type>(i);
    if (not cudf::detail::row_is_present(map_view, row)) { continue; }
    auto const idx = resolved_rows[row];
    // Bounds are re-checked: explicit maps may carry out-of-bounds entries at rows
    // their presence span considers present.
    if (idx < 0 or idx >= d_source.size()) { continue; }
    if (d_source.is_valid(idx)) {
      cuda::atomic_ref<bitmask_type, cuda::thread_scope_device> ref{out_mask[row / 32]};
      ref.fetch_or(bitmask_type{1} << (row % 32));
    }
  }
}

/**
 * @brief Validates the bindings of `selected` (source and column ranges).
 */
void validate_bindings(selected_table_view const& selected)
{
  CUDF_EXPECTS(selected.rows.maps.size() == selected.sources.size(),
               "One row-map axis per source is required");
  for (auto const& binding : selected.columns) {
    CUDF_EXPECTS(
      binding.source >= 0 and binding.source < static_cast<size_type>(selected.sources.size()),
      "Column binding source index out of range");
    CUDF_EXPECTS(
      binding.column >= 0 and binding.column < selected.sources[binding.source].num_columns(),
      "Column binding column index out of range");
  }
}

/**
 * @brief Wraps one bound measure column in a dictionary-style view whose indices are
 * the selection's resolved source rows and whose null mask is the presence-ANDed
 * source validity per selection row.
 *
 * The single-pass reducers read values as `value_accessor{d_values}(grouped_rows[i])` and
 * validity as `d_values.is_null_nocheck(grouped_rows[i])`. A dictionary column
 * device view resolves `element<dictionary32>` through its indices child, so with
 * `grouped_rows` holding selection-row indices, the accessor reads the measure
 * through the selection map while validity consults the presence-ANDed mask - the
 * map read itself, with no measure materialization.
 *
 * With `dense_all_valid` (no absence is possible and the source measure has no nulls),
 * the mask is omitted entirely - nullptr mask, zero null count, no validity kernel and
 * no count readback.
 */
using measure_device_view_ptr =
  std::unique_ptr<column_device_view, std::function<void(column_device_view*)>>;

std::tuple<column_view, rmm::device_uvector<bitmask_type>, measure_device_view_ptr>
make_measure_accessor(selected_table_view const& selected,
                      column_binding const& binding,
                      rmm::device_uvector<size_type> const& resolved_rows,
                      bool dense_all_valid,
                      size_type num_rows,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  auto const temp_mr  = mr.get_temporary_mr();
  auto const& measure = selected.sources[binding.source].column(binding.column);
  auto const& axis    = selected.rows.maps[binding.source];

  rmm::device_uvector<bitmask_type> mask(0, stream, temp_mr);
  measure_device_view_ptr d_measure;
  if (not dense_all_valid and num_rows > 0) {
    // The device view must outlive the pending kernel launch.
    mask = cudf::detail::make_zeroed_device_uvector_async<bitmask_type>(
      static_cast<std::size_t>(cudf::num_bitmask_words(num_rows)), stream, temp_mr);
    d_measure         = column_device_view::create(measure, stream, temp_mr);
    auto const config = cudf::detail::grid_1d(num_rows, validity_threads_per_block);
    measure_validity_kernel<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
      axis, *d_measure, resolved_rows.data(), mask.data(), num_rows);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  auto const null_count = (dense_all_valid or num_rows == 0)
                            ? size_type{0}
                            : cudf::detail::null_count(mask.data(), 0, num_rows, stream, mr);

  // Resolved rows are logical positions; the device view's data() is already
  // offset-adjusted (head + offset), so the dict accessor's keys.element<T>(index)
  // lands on the logical element with no extra shift.
  auto const indices =
    column_view{data_type{type_id::INT32}, num_rows, resolved_rows.data(), nullptr, 0, 0, {}};
  auto const view = column_view{data_type{type_id::DICTIONARY32},
                                num_rows,
                                nullptr,
                                null_count > 0 ? mask.data() : nullptr,
                                null_count,
                                0,
                                {indices, measure}};
  return {view, std::move(mask), std::move(d_measure)};
}

}  // namespace

std::pair<std::unique_ptr<table>, std::vector<groupby::aggregation_result>>
groupby::groupby::aggregate_selected(selected_table_view const& selected,
                                     host_span<size_type const> key_columns,
                                     std::span<selected_aggregation_request const> requests,
                                     null_policy null_handling,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto const temp_mr  = mr.get_temporary_mr();
  auto const num_rows = selected.rows.num_rows;

  cudf::detail::validate_selection_view(selected.rows);
  validate_bindings(selected);
  CUDF_EXPECTS(!key_columns.empty(), "At least one key column is required");
  for (auto const key : key_columns) {
    CUDF_EXPECTS(key >= 0 and key < static_cast<size_type>(selected.columns.size()),
                 "Key column index out of range");
  }
  for (auto const& request : requests) {
    CUDF_EXPECTS(
      request.column >= 0 and request.column < static_cast<size_type>(selected.columns.size()),
      "Aggregation column index out of range");
  }

  // Resolve each referenced source axis once; the key gather and the measure
  // accessors share the arrays. Absent rows take an out-of-bounds sentinel that the
  // gather NULLIFYs and the accessors never dereference (their mask bit is clear).
  std::vector<rmm::device_uvector<size_type>> resolved;
  resolved.reserve(selected.sources.size());
  auto key_bound = std::vector<bool>(selected.sources.size(), false);
  for (auto const key : key_columns) {
    key_bound[selected.columns[key].source] = true;
  }
  {
    auto needed = std::vector<bool>(selected.sources.size(), false);
    for (auto const& binding : selected.columns) {
      needed[binding.source] = true;
    }
    for (size_t s = 0; s < selected.sources.size(); ++s) {
      if (not needed[s]) {
        resolved.emplace_back(0, stream);
        continue;
      }
      resolved.emplace_back(cudf::detail::resolve_rows(
        selected.rows.maps[s], num_rows, selected.sources[s].num_rows(), stream, temp_mr));
    }
  }

  // Materialize the key columns: absent rows become null, mirroring the selection
  // gather; an axis without presence bits keeps stock-gather nullability.
  std::vector<std::unique_ptr<column>> gathered_keys(key_columns.size());
  for (size_t s = 0; s < selected.sources.size(); ++s) {
    auto positions = std::vector<size_type>{};
    auto bound     = std::vector<column_view>{};
    for (size_t k = 0; k < key_columns.size(); ++k) {
      auto const& binding = selected.columns[key_columns[k]];
      if (binding.source == static_cast<size_type>(s)) {
        positions.push_back(static_cast<size_type>(k));
        bound.push_back(selected.sources[s].column(binding.column));
      }
    }
    if (bound.empty()) { continue; }
    auto const bounds = selected.rows.maps[s].presence.empty() ? out_of_bounds_policy::DONT_CHECK
                                                               : out_of_bounds_policy::NULLIFY;
    auto const& map   = resolved[s];
    auto gathered     = cudf::detail::gather(
      table_view{bound}, map.begin(), map.begin() + num_rows, bounds, stream, mr);
    auto released = gathered->release();
    for (size_t i = 0; i < positions.size(); ++i) {
      gathered_keys[positions[i]] = std::move(released[i]);
    }
  }
  auto keys_table = std::make_unique<table>(std::move(gathered_keys), num_rows);
  cudf::groupby::detail::groupby_helper helper{keys_table->view(), null_handling, sorted::NO};

  // Dense-index eligibility per source axis, from host metadata only.
  auto const dense_mask_on = not prototype_knob_disabled("AGG_SELECTED_DISABLE_DENSE_MASK");
  auto dense_ok            = std::vector<bool>(selected.sources.size(), false);
  for (size_t s = 0; s < selected.sources.size(); ++s) {
    dense_ok[s] =
      dense_mask_on and axis_dense_indices_legal(selected, static_cast<size_type>(s), key_bound[s]);
  }

  // Validate every request up front; both the dictionary and the source-CSR path rely on it.
  std::vector<aggregation::Kind> agg_kinds;
  std::vector<int8_t> agg_intermediate;
  agg_kinds.reserve(requests.size());
  agg_intermediate.reserve(requests.size());
  bool source_csr    = not prototype_knob_disabled("AGG_SELECTED_DISABLE_SOURCE_CSR");
  size_type csr_axis = -1;
  for (auto const& request : requests) {
    auto const& binding = selected.columns[request.column];
    auto const& measure = selected.sources[binding.source].column(binding.column);
    CUDF_EXPECTS(measure.type().id() != type_id::DICTIONARY32,
                 "Dictionary measure columns are not supported");
    for (auto const& agg : request.aggregations) {
      CUDF_EXPECTS(agg != nullptr, "Aggregation must not be null");
      CUDF_EXPECTS(
        cudf::groupby::detail::hash::is_single_pass_agg_supported(measure.type(), agg->kind),
        "Unsupported aggregation for aggregate_selected");
      // Source rows replace selection rows in the CSR schedule; index-sensitive kinds
      // (ARGMIN/ARGMAX report input positions) must not be remapped, so this prototype
      // keeps only SUM on the fast path.
      if (agg->kind != aggregation::SUM) { source_csr = false; }
    }
    // Exact-zero null count is indistinguishable from unknown via has_nulls(), so it
    // must take the checked path; a null-summed fast path would silently drop validity.
    if (not dense_ok[binding.source] or measure.null_count() != 0) { source_csr = false; }
    if (csr_axis < 0) {
      csr_axis = binding.source;
    } else if (csr_axis != binding.source) {
      // One composed schedule per axis; mixed axes keep separate dictionary accessors.
      source_csr = false;
    }
    for (auto const& agg : request.aggregations) {
      agg_kinds.push_back(agg->kind);
      agg_intermediate.push_back(0);  // v1 has no compound aggregations to feed
    }
  }

  std::vector<cudf::groupby::aggregation_result> results;
  results.reserve(requests.size());
  auto unpack_results = [&results, &requests](std::vector<std::unique_ptr<column>>& flat) {
    auto next = flat.begin();
    for (auto const& request : requests) {
      auto result = cudf::groupby::aggregation_result{};
      result.results.reserve(request.aggregations.size());
      for (std::size_t i = 0; i < request.aggregations.size(); ++i) {
        result.results.push_back(std::move(*next++));
      }
      results.push_back(std::move(result));
    }
  };

  if (!agg_kinds.empty() and source_csr) {
    // Source-CSR fast path: compose the grouped selection rows to source rows once and
    // reduce the primitive source measures directly - no dictionary accessors, no
    // per-measure validity builds, no dictionary-child descriptor uploads. Group offsets
    // are unchanged, so every duplicate and every group boundary is preserved. Only the
    // unstable order + offsets are requested: the selection-index schedule that
    // reduction_groups() would build is discarded unused, so it is never paid for.
    auto const& grouped_rows = helper.unordered_grouped_order(stream, mr);
    auto const& offsets      = helper.group_offsets(stream, mr);
    auto const& axis_rows    = resolved[csr_axis];
    auto source_rows         = rmm::device_uvector<size_type>(grouped_rows.size(), stream, temp_mr);
    thrust::gather(rmm::exec_policy_nosync(stream, temp_mr),
                   grouped_rows.begin(),
                   grouped_rows.end(),
                   axis_rows.begin(),
                   source_rows.begin());
    auto const source_grouped = cudf::groupby::detail::hash::make_grouped_rows(
      device_span<size_type const>{source_rows.data(), source_rows.size()}, offsets, stream, mr);
    auto agg_values = std::vector<column_view>{};
    agg_values.reserve(agg_kinds.size());
    for (auto const& request : requests) {
      auto const& binding = selected.columns[request.column];
      auto const& measure = selected.sources[binding.source].column(binding.column);
      agg_values.insert(agg_values.end(), request.aggregations.size(), measure);
    }
    auto flat_results = cudf::groupby::detail::hash::compute_single_pass_aggs(
      table_view{agg_values},
      host_span<aggregation::Kind const>{agg_kinds.data(), agg_kinds.size()},
      agg_intermediate,
      source_grouped,
      stream,
      mr);
    unpack_results(flat_results);
  } else if (!agg_kinds.empty()) {
    // One dictionary-style accessor per request, reused across the request's
    // aggregations so same-column kinds can fuse exactly like the stock path.
    std::vector<column_view> agg_values;
    std::vector<rmm::device_uvector<bitmask_type>> accessor_masks;  // owns the masks
    std::vector<measure_device_view_ptr> accessor_device_views;
    agg_values.reserve(agg_kinds.size());
    for (auto const& request : requests) {
      auto const& binding        = selected.columns[request.column];
      auto const& measure        = selected.sources[binding.source].column(binding.column);
      auto const dense_all_valid = dense_ok[binding.source] and measure.null_count() == 0;
      auto [accessor_view, mask, d_measure] = make_measure_accessor(
        selected, binding, resolved[binding.source], dense_all_valid, num_rows, stream, mr);
      accessor_masks.push_back(std::move(mask));
      accessor_device_views.push_back(std::move(d_measure));
      for (std::size_t i = 0; i < request.aggregations.size(); ++i) {
        agg_values.push_back(accessor_view);
      }
    }
    auto const& grouped = helper.reduction_groups(stream, mr);
    auto flat_results   = cudf::groupby::detail::hash::compute_single_pass_aggs(
      table_view{agg_values},
      host_span<aggregation::Kind const>{agg_kinds.data(), agg_kinds.size()},
      agg_intermediate,
      grouped,
      stream,
      mr);
    unpack_results(flat_results);
  } else {
    results.resize(requests.size());
  }

  // Group offsets and labels survive any row reordering distinct_keys performs, so
  // the results stay aligned with the returned key rows.
  return {helper.distinct_keys(stream, mr), std::move(results)};
}

}  // namespace cudf
