/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cudf_streaming/experimental/actor_graph.hpp>

namespace cudf_streaming::experimental {

enum class join_kind { INNER, LEFT, RIGHT };
enum class broadcast_side { LEFT, RIGHT };

// These actors currently use NO_MESSAGES. Collective inputs can be locally empty,
// but each stream needs at least one typed chunk globally to establish its schema.
// Use a graph-owned or dedicated communicator because collective failure may abort it.

// Hash partition on keys with one partition per rank, including typed empty outputs.
[[nodiscard]] transform_actor hash_shuffle(std::shared_ptr<rapidsmpf::Communicator> comm,
                                           std::vector<cudf::size_type> keys);

// Assemble one copy of the full input table per rank. The assembled table must fit on device.
[[nodiscard]] transform_actor allgather(std::shared_ptr<rapidsmpf::Communicator> comm);

// Join one typed chunk per partition on each side, in the same sequence order.
[[nodiscard]] binary_transform_actor join_partitioned(std::vector<cudf::size_type> left_keys,
                                                      std::vector<cudf::size_type> right_keys,
                                                      join_kind kind);

// Join a single replicated build table with the other input's chunks.
// An outer join preserves the probe side. Output columns are in logical left/right order.
[[nodiscard]] binary_transform_actor join_broadcasted(std::vector<cudf::size_type> left_keys,
                                                      std::vector<cudf::size_type> right_keys,
                                                      join_kind kind,
                                                      broadcast_side build_side);

}  // namespace cudf_streaming::experimental
