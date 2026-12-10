/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/join/join.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/buffer>

#include <memory>
#include <stdexcept>
#include <utility>

namespace cudf::detail {
/**
 * @brief State a join object caches in the join_match_context it creates
 */
struct join_match_state {
  join_match_state(void const* owner, join_kind kind) : owner{owner}, kind{kind} {}
  virtual ~join_match_state() = default;

  /**
   * @brief Creates a context that owns `state`
   */
  static join_match_context make_context(table_view const& left,
                                         std::unique_ptr<rmm::device_uvector<size_type>> counts,
                                         std::unique_ptr<join_match_state> state)
  {
    return join_match_context{left, std::move(counts), std::move(state)};
  }

  /**
   * @brief Returns the state cached in `context`
   *
   * @throw std::invalid_argument If `context` has no state or its state was created by another
   * join object or join kind
   */
  template <typename State>
  static State const& get(join_match_context const& context, void const* owner, join_kind kind)
  {
    auto const* state = context._state.get();
    CUDF_EXPECTS(
      state != nullptr, "join_match_context is missing its join state", std::invalid_argument);
    CUDF_EXPECTS(state->owner == owner && state->kind == kind,
                 "Match context belongs to a different join object or join kind",
                 std::invalid_argument);
    return static_cast<State const&>(*state);
  }

  void const* owner;  ///< Join object that created the context
  join_kind kind;     ///< Join kind of the context
};

/**
 * @brief Hash join state: the matching build-side group of each left row
 */
struct hash_join_match_state final : join_match_state {
  hash_join_match_state(void const* owner, join_kind kind, cuda::device_buffer<size_type> groups)
    : join_match_state{owner, kind}, groups{std::move(groups)}
  {
  }

  cuda::device_buffer<size_type> groups;  ///< Matching group of each left row
};
}  // namespace cudf::detail
