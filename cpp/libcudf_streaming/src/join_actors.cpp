/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "actor_graph_execution.hpp"

#include <cudf/copying.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cudf_streaming/experimental/join_actors.hpp>
#include <cudf_streaming/table_chunk.hpp>

#include <coro/when_all.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/memory_reserve_or_wait.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>

namespace cudf_streaming::experimental {
namespace {
using rapidsmpf::streaming::Actor;
using rapidsmpf::streaming::Message;

constexpr auto device = rapidsmpf::MemoryType::DEVICE;

struct join_options {
  std::vector<cudf::size_type> build_keys;
  std::vector<cudf::size_type> probe_keys;
  bool build_is_left;
  bool is_outer;
};

join_options make_options(std::vector<cudf::size_type> left_keys,
                          std::vector<cudf::size_type> right_keys,
                          join_kind kind,
                          broadcast_side side)
{
  CUDF_EXPECTS(!left_keys.empty() && left_keys.size() == right_keys.size(),
               "Join requires a nonempty, equally sized key list on each input");
  CUDF_EXPECTS(kind == join_kind::INNER || kind == join_kind::LEFT || kind == join_kind::RIGHT,
               "Invalid join kind");
  CUDF_EXPECTS(side == broadcast_side::LEFT || side == broadcast_side::RIGHT,
               "Invalid join build side");
  bool const build_is_left = side == broadcast_side::LEFT;
  CUDF_EXPECTS(kind == join_kind::INNER || (kind == join_kind::RIGHT) == build_is_left,
               "An outer join must build on the non-preserved side");
  if (build_is_left) {
    return {std::move(left_keys), std::move(right_keys), true, kind != join_kind::INNER};
  }
  return {std::move(right_keys), std::move(left_keys), false, kind != join_kind::INNER};
}

std::size_t add_bytes(std::size_t lhs, std::size_t rhs)
{
  CUDF_EXPECTS(rhs <= std::numeric_limits<std::size_t>::max() - lhs,
               "Join memory estimate overflow");
  return lhs + rhs;
}

std::size_t multiply_bytes(std::size_t bytes, std::size_t count)
{
  CUDF_EXPECTS(count == 0 || bytes <= std::numeric_limits<std::size_t>::max() / count,
               "Join memory estimate overflow");
  return bytes * count;
}

std::size_t hash_build_bytes(table_chunk const& chunk)
{
  // Estimate hash slots and nullable build scratch in addition to input reloads.
  return multiply_bytes(8 * sizeof(cudf::size_type), chunk.shape().first);
}

std::size_t gather_bytes(table_chunk const& chunk, cudf::size_type rows, bool may_nullify)
{
  auto const table = chunk.table_view();
  auto const mask  = cudf::bitmask_allocation_size_bytes(rows);
  std::size_t fixed_bytes{};
  for (auto const& column : table) {
    if (!cudf::is_fixed_width(column.type())) {
      // Use the whole table's average row width for variable-width layouts.
      auto const bytes = chunk.data_alloc_size(device);
      auto const count = std::max<std::size_t>(1, table.num_rows());
      return add_bytes(multiply_bytes(bytes / count + (bytes % count != 0), rows),
                       multiply_bytes(mask, table.num_columns()));
    }
    fixed_bytes = add_bytes(fixed_bytes, multiply_bytes(cudf::size_of(column.type()), rows));
    if (may_nullify || column.nullable()) { fixed_bytes = add_bytes(fixed_bytes, mask); }
  }
  return fixed_bytes;
}

auto reserve(actor_io const& io, std::size_t bytes)
{
  return rapidsmpf::streaming::reserve_memory(
    io.context, bytes, 0, device, rapidsmpf::AllowOverbooking::NO);
}

cudf::table_view select_keys(cudf::table_view table, std::vector<cudf::size_type> const& indices)
{
  CUDF_EXPECTS(
    std::ranges::all_of(indices, [&](auto i) { return i >= 0 && i < table.num_columns(); }),
    "Join key index is outside its input table");
  return table.select(indices);
}

coro::task<Message> probe_join(actor_io const& io,
                               join_options const& options,
                               table_chunk const& build,
                               cudf::hash_join const& joiner,
                               table_chunk const& probe,
                               std::uint64_t sequence,
                               rapidsmpf::CudaEvent& handoff)
{
  auto const stream    = build.stream();
  auto const mr        = io.context->br()->device_mr();
  auto const resources = cudf::memory_resources{mr, mr};
  auto const keys      = select_keys(probe.table_view(), options.probe_keys);
  rapidsmpf::cuda_stream_join(stream, probe.stream(), &handoff);
  auto input = io.observer ? std::optional{detail::trace_statistics(probe)} : std::nullopt;
  detail::chunk_trace trace{io, sequence, false, input};
  std::unique_ptr<table_chunk> result;
  try {
    auto const rows = options.is_outer ? joiner.left_join_size(keys, stream, resources)
                                       : joiner.inner_join_size(keys, stream, resources);
    CUDF_EXPECTS(rows <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
                 "Join output does not fit in one cuDF table");
    auto const result_rows  = static_cast<cudf::size_type>(rows);
    auto const output_bytes = add_bytes(gather_bytes(build, result_rows, options.is_outer),
                                        gather_bytes(probe, result_rows, false));
    auto reservation        = co_await reserve(
      io, add_bytes(output_bytes, multiply_bytes(2 * sizeof(cudf::size_type), rows)));
    if (!io.output->is_shutdown()) {
      auto [probe_indices, build_indices] = options.is_outer
                                              ? joiner.left_join(keys, {}, stream, resources)
                                              : joiner.inner_join(keys, {}, stream, resources);
      cudf::column_view probe_map = cudf::device_span<cudf::size_type const>(*probe_indices);
      cudf::column_view build_map = cudf::device_span<cudf::size_type const>(*build_indices);
      auto probe_columns =
        cudf::gather(
          probe.table_view(), probe_map, cudf::out_of_bounds_policy::DONT_CHECK, stream, resources)
          ->release();
      auto build_columns = cudf::gather(build.table_view(),
                                        build_map,
                                        options.is_outer ? cudf::out_of_bounds_policy::NULLIFY
                                                         : cudf::out_of_bounds_policy::DONT_CHECK,
                                        stream,
                                        resources)
                             ->release();
      auto& left_columns  = options.build_is_left ? build_columns : probe_columns;
      auto& right_columns = options.build_is_left ? probe_columns : build_columns;
      left_columns.reserve(left_columns.size() + right_columns.size());
      std::ranges::move(right_columns, std::back_inserter(left_columns));
      result = std::make_unique<table_chunk>(std::make_unique<cudf::table>(std::move(left_columns)),
                                             stream);
    }
    if (io.observer) {
      trace.finish(result ? detail::trace_statistics(*result) : chunk_statistics{});
    }
  } catch (...) {
    trace.finish({}, std::current_exception());
    // The input can be destroyed on its own stream even if a kernel launch threw.
    rapidsmpf::cuda_stream_join(probe.stream(), stream, &handoff);
    throw;
  }
  rapidsmpf::cuda_stream_join(probe.stream(), stream, &handoff);
  if (!result) { co_return Message{}; }
  co_return to_message(sequence, std::move(result));
}

Actor join_pairs(actor_io io, join_options const& options)
{
  co_await io.context->executor()->schedule();
  auto const& br = io.context->br();
  rapidsmpf::CudaEvent handoff;
  std::optional<std::uint64_t> last_partition;
  while (!io.output->is_shutdown()) {
    auto [left_result, right_result] =
      co_await coro::when_all(io.inputs[0]->receive(), io.inputs[1]->receive());
    auto left  = std::move(left_result.return_value());
    auto right = std::move(right_result.return_value());
    if (left.empty() || right.empty()) {
      CUDF_EXPECTS(left.empty() && right.empty(), "Partitioned join requires paired inputs");
      co_return;
    }
    auto const partition = left.sequence_number();
    CUDF_EXPECTS(
      partition == right.sequence_number() && (!last_partition || partition > *last_partition),
      "Partitioned join requires matching, increasing partition IDs");
    last_partition = partition;
    Message output;
    {
      auto build              = (options.build_is_left ? left : right).release<table_chunk>();
      auto probe              = (options.build_is_left ? right : left).release<table_chunk>();
      auto const reload_bytes = add_bytes(probe.make_available_cost(), build.make_available_cost());
      std::unique_ptr<cudf::hash_join> joiner;
      {
        auto reservation = co_await reserve(io, add_bytes(reload_bytes, hash_build_bytes(build)));
        if (io.output->is_shutdown()) { co_return; }
        build  = build.make_available(reservation);
        probe  = probe.make_available(reservation);
        joiner = std::make_unique<cudf::hash_join>(
          select_keys(build.table_view(), options.build_keys),
          cudf::null_equality::UNEQUAL,
          build.stream(),
          cudf::memory_resources{br->device_mr(), br->device_mr()});
      }
      output = co_await probe_join(io, options, build, *joiner, probe, partition, handoff);
    }
    if (output.empty() || !(co_await io.output->send(std::move(output)))) { co_return; }
  }
}

Actor join_broadcast(actor_io io, join_options const& options)
{
  co_await io.context->executor()->schedule();
  auto const& br    = io.context->br();
  auto const& small = io.inputs[options.build_is_left ? 0 : 1];
  auto const& large = io.inputs[options.build_is_left ? 1 : 0];
  auto build_msg    = co_await small->receive();
  if (io.output->is_shutdown()) { co_return; }
  CUDF_EXPECTS(!build_msg.empty(), "Broadcast join requires one typed build table");
  CUDF_EXPECTS((co_await small->receive()).empty(), "Broadcast join accepts one build table");
  auto build = build_msg.release<table_chunk>();
  std::unique_ptr<cudf::hash_join> joiner;
  {
    auto reservation =
      co_await reserve(io, add_bytes(build.make_available_cost(), hash_build_bytes(build)));
    if (io.output->is_shutdown()) { co_return; }
    build = build.make_available(reservation);
    joiner =
      std::make_unique<cudf::hash_join>(select_keys(build.table_view(), options.build_keys),
                                        cudf::null_equality::UNEQUAL,
                                        build.stream(),
                                        cudf::memory_resources{br->device_mr(), br->device_mr()});
  }
  rapidsmpf::CudaEvent handoff;
  while (!io.output->is_shutdown()) {
    auto msg = co_await large->receive();
    if (msg.empty()) { co_return; }
    auto const sequence = msg.sequence_number();
    Message output;
    {
      auto probe = msg.release<table_chunk>();
      {
        auto reservation = co_await reserve(io, probe.make_available_cost());
        if (io.output->is_shutdown()) { co_return; }
        probe = probe.make_available(reservation);
      }
      output = co_await probe_join(io, options, build, *joiner, probe, sequence, handoff);
    }
    if (output.empty() || !(co_await io.output->send(std::move(output)))) { co_return; }
  }
}
}  // namespace

binary_transform_actor join_partitioned(std::vector<cudf::size_type> left_keys,
                                        std::vector<cudf::size_type> right_keys,
                                        join_kind kind)
{
  auto options =
    make_options(std::move(left_keys),
                 std::move(right_keys),
                 kind,
                 kind == join_kind::RIGHT ? broadcast_side::LEFT : broadcast_side::RIGHT);
  return {
    [options = std::move(options)](actor_io io) { return join_pairs(std::move(io), options); },
    {.metadata = {metadata_mode::NO_MESSAGES}},
    {"Partitioned join", {}}};
}

binary_transform_actor join_broadcasted(std::vector<cudf::size_type> left_keys,
                                        std::vector<cudf::size_type> right_keys,
                                        join_kind kind,
                                        broadcast_side side)
{
  auto options = make_options(std::move(left_keys), std::move(right_keys), kind, side);
  return {
    [options = std::move(options)](actor_io io) { return join_broadcast(std::move(io), options); },
    {.metadata = {metadata_mode::NO_MESSAGES}},
    {"Broadcast join", {}}};
}

}  // namespace cudf_streaming::experimental
