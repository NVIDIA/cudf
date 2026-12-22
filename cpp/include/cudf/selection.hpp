/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace CUDF_EXPORT cudf {

/**
 * @brief Encoding of one row-selection axis.
 *
 * A selection maps its output rows to rows of a source table. Each axis of a
 * `selection_view` uses one encoding:
 *
 * - `IDENTITY`: output row i addresses source row i.
 * - `EXPLICIT`: output row i addresses source row `map[i]`; row i is absent when
 *   the corresponding `presence` bit is clear. An absent row addresses no source
 *   row; it is distinct from a present row that gathers a null source value.
 * - `STRIDED`: output row i addresses source row `offset + i * stride`.
 */
enum class row_map_kind : int8_t { IDENTITY, EXPLICIT, STRIDED };

/**
 * @brief One row-selection axis: a mapping from output rows to rows of one source.
 *
 * For `EXPLICIT`, `map` has one entry per output row and `presence`, when non-empty,
 * has one bit per output row (bit i set means output row i is present). An empty
 * `presence` span means every row is present. The map value at an absent row is
 * unspecified; the presence bit is authoritative. Absence is never encoded by a
 * negative index: negative values wrap under `negative_index_policy::ALLOWED`.
 *
 * `offset` and `stride` are used by `IDENTITY` and `STRIDED`. `map` and `presence`
 * are used by `EXPLICIT`. `sorted` records whether present rows ascend in source-row
 * order; it is metadata for consumers that can exploit ordered input.
 */
struct row_map_view {
  row_map_kind kind = row_map_kind::IDENTITY;
  size_type offset  = 0;               ///< First source row for `IDENTITY`/`STRIDED`.
  size_type stride  = 1;               ///< Source-row increment per output row for `STRIDED`.
  device_span<size_type const> map{};  ///< Output row to source row, for `EXPLICIT`.
  device_span<bitmask_type const> presence{};  ///< Per-output-row presence bits, for `EXPLICIT`.
  bool sorted = false;  ///< True when present rows ascend in source-row order.
};

/**
 * @brief Non-owning view of a row selection.
 *
 * `maps` holds one axis per source; sources may differ in row count, so each axis
 * resolves against its own source. `segments`, when non-empty, holds `runs + 1`
 * boundaries grouping the output rows into ordered runs (e.g. the elements of each
 * exploded parent row); the position of output row j within its run is
 * `j - segments[run_of_j]`.
 */
struct selection_view {
  size_type num_rows = 0;                   ///< Number of output rows.
  std::span<row_map_view const> maps{};     ///< One axis per source.
  device_span<size_type const> segments{};  ///< Optional run boundaries; empty when unsegmented.
};

/**
 * @brief Binding of one output column to a `(source, column)` pair of a selection's sources.
 */
struct column_binding {
  size_type source = 0;  ///< Index into `selected_table_view::sources`.
  size_type column = 0;  ///< Column index within that source.
};

/**
 * @brief Non-owning view of sources, logical column bindings, and the row selection
 * that produces a materialized table.
 */
struct selected_table_view {
  std::span<table_view const> sources{};      ///< Referenced source tables.
  std::span<column_binding const> columns{};  ///< Output column bindings, in output order.
  selection_view rows{};  ///< Row selection; `rows.maps.size()` must equal `sources.size()`.
};

/**
 * @brief Resource bounds a selection-producing or consuming operation may be required
 * to respect. Enforcement is added by the consuming steps (probe, aggregate).
 */
struct selection_budget {
  size_type max_output_rows     = std::numeric_limits<size_type>::max();
  std::size_t max_working_bytes = std::numeric_limits<std::size_t>::max();
};

/**
 * @brief Owning row selection.
 *
 * Holds the device buffers backing one row-selection axis (v1; multi-axis selections
 * arrive with zip-style producers) and hands out a `selection_view` whose spans stay
 * valid for the lifetime of this object. Sources are not owned here; callers keep
 * them alive separately.
 */
class selection {
 public:
  // Copies would dangle: the view spans are captured against this object's own buffers at
  // construction. Moves are safe (the buffer allocation transfers, pointers unchanged).
  selection(selection const&)            = delete;
  selection& operator=(selection const&) = delete;

  /**
   * @brief Identity selection over `num_rows` rows: output row i addresses source row i.
   *
   * @param num_rows Number of output rows.
   * @throws cudf::logic_error if `num_rows` is negative.
   */
  explicit selection(size_type num_rows);

  /**
   * @brief Strided selection: output row i addresses source row `offset + i * stride`.
   *
   * @param offset Source row addressed by output row 0.
   * @param stride Source-row increment per output row.
   * @param num_rows Number of output rows.
   * @throws cudf::logic_error if `stride == 0` or the last resolved row would
   * overflow `size_type`.
   */
  selection(size_type offset, size_type stride, size_type num_rows);

  /**
   * @brief Explicit selection from an owned map; every row is present.
   *
   * @param map Output row to source row; its size becomes the selection row count.
   * @param sorted Whether present rows ascend in source-row order.
   */
  explicit selection(cuda::device_buffer<size_type>&& map, bool sorted = false);

  /**
   * @brief Explicit selection from an owned map with per-row presence bits.
   *
   * An empty `presence` means every row is present. The map value at an absent row is
   * unspecified; the presence bit is authoritative.
   *
   * @param map Output row to source row; its size becomes the selection row count.
   * @param presence Presence bits; when non-empty it must cover all rows.
   * @param sorted Whether present rows ascend in source-row order.
   * @throws cudf::logic_error if `presence` is non-empty and does not cover all rows.
   */
  selection(cuda::device_buffer<size_type>&& map,
            cuda::device_buffer<bitmask_type>&& presence,
            bool sorted = false);

  /**
   * @brief Attaches run boundaries grouping the output rows into ordered runs.
   *
   * @param segments `runs + 1` non-decreasing boundaries in `[0, num_rows]`.
   */
  void set_segments(cuda::device_buffer<size_type>&& segments);

  /**
   * @brief Returns a view whose spans stay valid for the lifetime of this object.
   */
  [[nodiscard]] selection_view view() const;

  /**
   * @brief Number of output rows.
   */
  [[nodiscard]] size_type size() const noexcept { return _num_rows; }

 private:
  size_type _num_rows{};
  row_map_view _view{};
  std::vector<row_map_view> _views;  ///< Stable storage backing the spans returned by view().
  // Optional wrappers: cuda::device_buffer has no default constructor, and the owning
  // constructors are the only sites that materialize these buffers.
  std::optional<cuda::device_buffer<size_type>> _map;
  std::optional<cuda::device_buffer<bitmask_type>> _presence;
  std::optional<cuda::device_buffer<size_type>> _segments;
};

/**
 * @brief Owning selection bound to source tables and column bindings.
 *
 * The sources are referenced, not owned; callers keep them alive for as long as this
 * object and any views handed out from it are used.
 */
class selected_table {
 public:
  /**
   * @brief Binds `rows` to `sources` with the given output column bindings.
   *
   * @param sources Referenced source tables.
   * @param columns Output column bindings, in output order.
   * @param rows Row selection; must expose one axis per source.
   * @throws cudf::logic_error if `rows` is null, the axis count does not match the
   * source count, or a binding names a nonexistent source or column.
   */
  selected_table(std::vector<table_view>&& sources,
                 std::vector<column_binding>&& columns,
                 std::unique_ptr<selection>&& rows);

  /**
   * @brief Returns a view whose spans stay valid for the lifetime of this object.
   */
  [[nodiscard]] selected_table_view view() const;

  /**
   * @brief Number of selected rows.
   */
  [[nodiscard]] size_type num_rows() const;

 private:
  std::vector<table_view> _sources;
  std::vector<column_binding> _columns;
  std::unique_ptr<selection> _rows;
};

/**
 * @brief Compacts the rows of `rows` by a boolean predicate.
 *
 * Produces an explicit selection over the same source space as `rows` keeping the
 * rows for which the predicate holds; per-axis absence is carried into the output
 * presence bits. Rows where the predicate is null are dropped. When `rows` is
 * segmented, the run structure is preserved: a run whose rows all fail contributes
 * zero output rows, never a synthetic null row.
 *
 * @param rows Selection whose output rows are filtered.
 * @param boolean_mask Boolean predicate aligned to `rows.num_rows`.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources for returned and temporary allocations.
 * @return Owning selection with the surviving rows.
 * @throws cudf::logic_error if `rows` is multi-axis or malformed.
 * @throws cudf::data_type_error if `boolean_mask` is not BOOL8.
 * @throws cudf::logic_error if `boolean_mask.size() != rows.num_rows`.
 */
std::unique_ptr<selection> select_if(
  selection_view const& rows,
  column_view const& boolean_mask,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Builds the child selection induced by per-parent-row ranges (explode-shaped).
 *
 * Parent output row i owns the child rows `[offsets[i], offsets[i+1])`. Absent parent
 * rows and empty ranges contribute empty runs, so they yield zero child rows rather
 * than synthetic rows. The output is an explicit selection over child-row space with
 * one run per parent output row; per-run positions of a child row j are
 * `j - segments[run_of_j]`.
 *
 * @param parent Selection whose output rows own the ranges.
 * @param offsets `parent.num_rows + 1` range boundaries into child-row space; entries
 * must be non-decreasing and within the bound child source's row count.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources for returned and temporary allocations.
 * @return Owning selection over child-row space.
 * @throws cudf::logic_error if `parent` is multi-axis or malformed, or if
 * `offsets.size() != parent.num_rows + 1`.
 */
std::unique_ptr<selection> select_ranges(
  selection_view const& parent,
  device_span<size_type const> offsets,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Chains two selections into one map pass over the inner level's source space.
 *
 * Output row i of the result resolves through `level2` to an output row of `level1`,
 * then through `level1` to a source row; the row is absent when either level is
 * absent, so absence conjoins. The run structure of `level2` is carried to the
 * result. No intermediate table is materialized.
 *
 * Every call emits a materialized explicit map over `level1`'s source space, so
 * chained calls cannot accumulate composition depth: a chain of any length collapses
 * to the flattened form at each step. The `composition depth <= 3 then flatten`
 * budget applies to a lazy composition edge, which v1 does not create.
 *
 * @param level2 Outer selection; its output rows index `level1`'s output rows.
 * @param level1 Inner selection over the target source space.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources for returned and temporary allocations.
 * @return Owning selection over `level1`'s source space.
 * @throws cudf::logic_error if either selection is multi-axis or malformed.
 */
std::unique_ptr<selection> compose(
  selection_view const& level2,
  selection_view const& level1,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());
/**
 * @brief The join type of one link in a join chain, driving the chain-state algebra.
 *
 * `INNER` produces one output row per match and reindexes the whole accumulated state;
 * `LEFT_OUTER` preserves the fact axis 1:1 and appends its right map with absence;
 * `RIGHT_OUTER` and `FULL_OUTER` are chain-final only (the caller materializes or falls
 * back to a stock join before them) and reindex the accumulated state by their output.
 */
enum class chain_join_type : int8_t { INNER, LEFT_OUTER, RIGHT_OUTER, FULL_OUTER };

/**
 * @brief The per-join link a selected probe returns: output rows in selection-position
 * space plus the matched build rows.
 *
 * `positions` maps each output row to its `left_selection` row; `right_map` maps each
 * output row to its matched build row. Each axis carries presence bits exactly when at
 * least one row is absent, mirroring `selection`'s contract.
 */
struct selected_join_output {
  std::unique_ptr<cuda::device_buffer<size_type>> positions;  ///< Selection row per output row
  std::unique_ptr<cuda::device_buffer<size_type>> right_map;  ///< Build row per output row
  std::unique_ptr<cuda::device_buffer<bitmask_type>> positions_presence;  ///< Empty = all present
  std::unique_ptr<cuda::device_buffer<bitmask_type>> right_map_presence;  ///< Empty = all present
  size_type num_rows = 0;                                                 ///< Number of output rows
  /**
   * @brief True when `positions` is the identity over `num_rows` rows.
   *
   * A 1:1 left-outer link emits output rows in selection order, so the positions map is
   * `i -> i` and the buffer is omitted entirely. `advance` then stores the fact axis as
   * IDENTITY, keeping subsequent probes and the boundary gather indirection-free.
   * `positions` is null exactly when this is true and `num_rows > 0`.
   */
  bool positions_identity = false;
};

class join_chain;

namespace detail {
void advance_join_chain(join_chain& chain,
                        chain_join_type join_type,
                        selected_join_output&& output,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr);
selection_view join_chain_view(join_chain const& chain);
}  // namespace detail

/**
 * @brief The accumulated state of a selected join chain.
 *
 * Holds the fact axis (resolves output rows to the fact source's rows) and one dim axis
 * per joined dimension (resolves output rows to that dim table's rows, absent where the
 * join produced no match). `advance` applies the per-join-type algebra: INNER composes
 * the fact axis and every accumulated dim axis by the new join's positions map and
 * appends the new dim axis; LEFT_OUTER preserves everything and appends; RIGHT_OUTER and
 * FULL_OUTER reindex by the new join's positions map (fact and dims) and append — they
 * are valid as the LAST advance of a chain only, since afterwards the output row space is
 * right-major and no further left-side join can be expressed.
 */
class join_chain {
 public:
  join_chain() = default;

  /**
   * @brief Seeds the chain with an initial fact selection.
   *
   * The first link's probe output positions are in `initial_fact`'s selection-position
   * space; seeding installs `initial_fact`'s axis as the fact axis so the first advance
   * resolves output rows back to fact source rows. The axis is copied into owning
   * device buffers, so `initial_fact`'s backing selection may die after construction.
   *
   * @param initial_fact The selection over the fact table the chain starts from.
   * @param stream CUDA stream used for the device copy.
   * @param mr Memory resources for the copied buffers.
   */
  join_chain(selection_view const& initial_fact,
             cuda::stream_ref stream,
             cudf::memory_resources mr);

  /**
   * @brief Applies one join's link to the chain state.
   *
   * The output is consumed: its axis buffers move into the chain, so the caller must not
   * reuse `output` afterwards.
   *
   * @param join_type The join kind of this link.
   * @param output The probe output of this join, in the chain's current selection space.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param mr Memory resources for returned and temporary allocations.
   * @throws cudf::logic_error if any link follows a finalized RIGHT_OUTER/FULL_OUTER
   * chain, or if `output` is malformed.
   */
  void advance(chain_join_type join_type,
               selected_join_output&& output,
               cuda::stream_ref stream,
               cudf::memory_resources mr)
  {
    detail::advance_join_chain(*this, join_type, std::move(output), stream, mr);
  }

  /**
   * @brief Returns a view whose spans stay valid for the lifetime of this object.
   *
   * The view has one map axis per accumulated source: axis 0 is the fact axis, axes 1..
   * are the dim axes in join order.
   */
  [[nodiscard]] selection_view view() const { return detail::join_chain_view(*this); }

  /**
   * @brief Number of output rows of the chain state.
   */
  [[nodiscard]] size_type size() const noexcept { return _num_rows; }

 private:
  friend void detail::advance_join_chain(
    join_chain&, chain_join_type, selected_join_output&&, cuda::stream_ref, memory_resources);
  friend selection_view detail::join_chain_view(join_chain const&);

  size_type _num_rows = 0;
  std::vector<row_map_view> _views;  ///< Fact axis first, then dim axes in join order.
  // Owning storage backing the views handed out by view(); buffers move in on advance.
  std::vector<std::optional<cuda::device_buffer<size_type>>> _maps;
  std::vector<std::optional<cuda::device_buffer<bitmask_type>>> _presences;
  bool _finalized     = false;  ///< True after a RIGHT_OUTER/FULL_OUTER advance.
  bool _fact_identity = false;  ///< True while the fact axis is the identity over all rows.
};

/**
 * @brief Materializes the bound columns of `selected` at its selected rows.
 *
 * Absent rows produce nulls in every bound column; present rows gather their bound
 * source column values (source nulls stay null). The output columns follow
 * `selected.columns` order and the output row count is `selected.rows.num_rows`.
 *
 * @param selected Sources, column bindings, and row selection to materialize.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Memory resources for returned and temporary allocations.
 * @return Owning table with the bound columns gathered at the selected rows.
 * @throws cudf::logic_error if the axis count does not match the source count, a
 * binding names a nonexistent source or column, or the selection is malformed.
 */
std::unique_ptr<table> gather(selected_table_view const& selected,
                              cuda::stream_ref stream   = cudf::get_default_stream(),
                              cudf::memory_resources mr = cudf::get_current_device_resource_ref());

}  // namespace CUDF_EXPORT cudf
