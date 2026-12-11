/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cudf_streaming/channel_metadata.hpp>
#include <cudf_streaming/detail/actor_graph_bindings.hpp>
#include <cudf_streaming/experimental/graph_tracing.hpp>

#include <cuda_runtime_api.h>

#include <rapidsmpf/communicator/logger.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>
#include <rapidsmpf/streaming/core/fanout.hpp>

#include <algorithm>
#include <atomic>
#include <exception>
#include <unordered_set>
#include <utility>

namespace cudf_streaming::experimental {
namespace {
using rapidsmpf::streaming::Actor;
using rapidsmpf::streaming::Channel;
using rapidsmpf::streaming::Context;

Actor forward_initial_metadata(actor_io const& io,
                               Channel& output,
                               std::uint64_t sequence,
                               channel_metadata const& metadata)
{
  if (co_await output.send_metadata(
        to_message(sequence, std::make_unique<channel_metadata>(metadata)))) {
    co_await output.drain_metadata(io.context->executor());
  } else {
    // Stop the branch if its metadata queue rejects the initial message.
    co_await output.shutdown();
  }
}

Actor fanout_with_metadata(actor_io io, std::vector<std::shared_ptr<Channel>> outputs)
{
  rapidsmpf::streaming::ShutdownAtExit close_input{io.input};
  rapidsmpf::streaming::ShutdownAtExit close_outputs{outputs};
  {
    auto initial = co_await io.input->receive_metadata();
    CUDF_EXPECTS(initial.holds<channel_metadata>(), "Expected initial ChannelMetadata at fanout");
    auto const sequence = initial.sequence_number();
    auto const metadata = initial.release<channel_metadata>();
    std::vector<Actor> forward;
    forward.reserve(outputs.size());
    for (auto const& output : outputs) {
      forward.push_back(forward_initial_metadata(io, *output, sequence, metadata));
    }
    rapidsmpf::streaming::coro_results(co_await coro::when_all(std::move(forward)));
  }
  if (std::ranges::any_of(outputs, [](auto const& output) { return !output->is_shutdown(); })) {
    co_await rapidsmpf::streaming::actor::fanout(
      io.context, io.input, std::move(outputs), rapidsmpf::streaming::actor::FanoutPolicy::BOUNDED);
  }
}

struct run_state {
  std::vector<std::shared_ptr<Channel>> channels;
  graph_observer* observer{};
  std::atomic<bool> failed{false};
};

Actor complete_actor(actor_factory const& factory, actor_io io)
{
  co_await factory(io);
  if (io.input) { co_await io.input->shutdown(); }
  if (io.output) { co_await io.output->drain(io.context->executor()); }
}

Actor run_actor(actor_factory const& factory, actor_io io, run_state& state, std::size_t index)
{
  if (state.failed.load()) { co_return; }
  io.observer    = state.observer;
  io.actor_index = index;
  if (state.observer) { state.observer->actor_started(index); }
  std::exception_ptr error;
  try {
    co_await complete_actor(factory, io);
  } catch (...) {
    error = std::current_exception();
  }
  if (state.observer) { state.observer->actor_finished(index, io, error); }
  if (error && !state.failed.exchange(true)) {
    for (auto const& channel : state.channels) {
      co_await channel->shutdown();
    }
    for (auto type : rapidsmpf::MEMORY_TYPES) {
      co_await io.context->memory(type)->shutdown();
    }
    std::rethrow_exception(error);
  }
}
}  // namespace

actor_factory detail::make_bounded_fanout(std::vector<std::shared_ptr<Channel>> outputs)
{
  return [outputs = std::move(outputs)](actor_io io) {
    if (io.metadata == metadata_mode::SINGLE_MESSAGE_FIRST) {
      return fanout_with_metadata(std::move(io), outputs);
    }
    return rapidsmpf::streaming::actor::fanout(
      io.context, io.input, outputs, rapidsmpf::streaming::actor::FanoutPolicy::BOUNDED);
  };
}

Actor detail::bind_native_actor(actor_factory factory, actor_io io)
{
  std::exception_ptr error;
  try {
    co_await complete_actor(factory, io);
  } catch (...) {
    error = std::current_exception();
  }
  if (error) {
    if (io.input) { co_await io.input->shutdown(); }
    if (io.output) { co_await io.output->shutdown(); }
    std::rethrow_exception(error);
  }
}

data_reference::data_reference(std::shared_ptr<char const> owner, std::size_t port)
  : _owner{std::move(owner)}, _port{port}
{
}

actor_graph::actor_graph(std::vector<node> nodes, collective_ids ids, metadata_mode metadata)
  : _nodes{std::move(nodes)}, _ids{std::move(ids)}, _metadata{metadata}
{
}

std::size_t actor_graph_builder::add_node(actor_graph::node node)
{
  CUDF_EXPECTS(_identity, "Builder has already been consumed");
  CUDF_EXPECTS(!_reserving_collective_ids, "Cannot modify a builder while reserving IDs");
  auto const index = _nodes.size();
  _nodes.push_back(std::move(node));
  return index;
}

std::size_t actor_graph_builder::port(data_reference const& input) const
{
  CUDF_EXPECTS(_identity && input._owner == _identity, "Input belongs to a different builder");
  CUDF_EXPECTS(input._port < _nodes.size() && _nodes[input._port].has_output,
               "Input must refer to an actor output");
  return input._port;
}

data_reference actor_graph_builder::add(source_actor actor)
{
  CUDF_EXPECTS(actor.factory, "Actor needs a factory");
  return {
    _identity,
    add_node(
      {std::move(actor.factory), {}, true, actor.collective_id_count, std::move(actor.origin)})};
}

data_reference actor_graph_builder::add(transform_actor actor, data_reference const& input)
{
  CUDF_EXPECTS(actor.factory, "Actor needs a factory");
  return {_identity,
          add_node({std::move(actor.factory),
                    port(input),
                    true,
                    actor.collective_id_count,
                    std::move(actor.origin)})};
}

void actor_graph_builder::add(sink_actor actor, data_reference const& input)
{
  CUDF_EXPECTS(actor.factory, "Actor needs a factory");
  add_node({std::move(actor.factory),
            port(input),
            false,
            actor.collective_id_count,
            std::move(actor.origin)});
}

data_reference actor_graph_builder::add_external(data_reference const* input,
                                                 bool has_output,
                                                 std::size_t collective_id_count)
{
  auto source = input ? std::optional{port(*input)} : std::nullopt;
  return {_identity, add_node({{}, source, has_output, collective_id_count})};
}

actor_graph actor_graph_builder::build(reserve_collective_ids reserve, metadata_mode metadata)
{
  CUDF_EXPECTS(!_reserving_collective_ids, "Cannot build recursively while reserving IDs");
  CUDF_EXPECTS(!_nodes.empty(), "An actor graph must contain actors");
  std::vector<std::size_t> consumers(_nodes.size());
  std::vector<std::size_t> counts;
  constexpr auto max_ids = std::size_t{1} << rapidsmpf::Tag::op_id_bits;
  std::size_t count{};
  for (auto const& node : _nodes) {
    if (node.input) { ++consumers[*node.input]; }
    CUDF_EXPECTS(node.id_count <= max_ids - count, "Too many collective IDs");
    count += node.id_count;
    counts.push_back(node.id_count);
  }
  // Keep registered actor indices stable for external factories and tracing.
  std::vector<std::optional<std::size_t>> fanout_for(_nodes.size());
  std::vector<actor_graph::node> fanouts;
  for (std::size_t i = 0; i < _nodes.size(); ++i) {
    CUDF_EXPECTS(!_nodes[i].has_output || consumers[i] != 0, "Actor output has no consumer");
    if (consumers[i] > 1) {
      fanout_for[i] = _nodes.size() + fanouts.size();
      fanouts.push_back({{}, i, true, 0, actor_origin{"fanout", {}}, true});
      counts.push_back(0);
    }
  }

  CUDF_EXPECTS(count == 0 || reserve, "Collective actors need a coordinated ID reservation");
  collective_ids ids;
  if (reserve) {
    _reserving_collective_ids = true;
    try {
      ids = reserve(counts);
    } catch (...) {
      _reserving_collective_ids = false;
      throw;
    }
    _reserving_collective_ids = false;
  }
  CUDF_EXPECTS(ids.ids.size() == count, "Incorrect number of collective IDs");
  std::unordered_set<rapidsmpf::OpID> distinct;
  for (auto id : ids.ids) {
    static_cast<void>(rapidsmpf::Tag{id, 0});
    CUDF_EXPECTS(distinct.insert(id).second, "Duplicate collective ID");
  }

  _nodes.reserve(_nodes.size() + fanouts.size());
  for (auto& node : _nodes) {
    if (node.input && fanout_for[*node.input]) { node.input = fanout_for[*node.input]; }
  }
  for (auto& node : fanouts) {
    _nodes.push_back(std::move(node));
  }
  _identity.reset();
  return actor_graph{std::exchange(_nodes, {}), std::move(ids), metadata};
}

detail::graph_connections actor_graph::wire(Context const& context) const
{
  bool const metadata_first = _metadata == metadata_mode::SINGLE_MESSAGE_FIRST;
  detail::graph_connections connections;
  connections.actors.resize(_nodes.size());
  auto make_channel = [&] {
    auto channel = context.create_channel();
    if (!metadata_first) { coro::sync_wait(channel->shutdown_metadata()); }
    connections.channels.push_back(channel);
    return channel;
  };

  std::vector<std::vector<std::shared_ptr<Channel>>> outputs(_nodes.size());
  auto remaining_ids = std::span{_ids.ids};
  for (std::size_t i = 0; i < _nodes.size(); ++i) {
    auto ids = remaining_ids.first(_nodes[i].id_count);
    connections.actors[i].collective_ids.assign(ids.begin(), ids.end());
    remaining_ids = remaining_ids.subspan(ids.size());
    if (_nodes[i].input) {
      auto input                  = make_channel();
      connections.actors[i].input = input;
      outputs[*_nodes[i].input].push_back(std::move(input));
    }
  }
  for (std::size_t i = 0; i < _nodes.size(); ++i) {
    auto& edges = outputs[i];
    if (_nodes[i].is_fanout) {
      connections.fanouts.push_back({connections.actors[i].input, std::move(edges), i});
    } else if (!edges.empty()) {
      connections.actors[i].output = std::move(edges.front());
    }
  }
  return connections;
}

void detail::require_default_device()
{
  int device{};
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  // RapidsMPF executor threads start on the process's CUDA device 0.
  CUDF_EXPECTS(device == 0, "Expose the actor graph rank's GPU as CUDA device 0");
}

void actor_graph::run()
{
  run(rapidsmpf::config::Options{rapidsmpf::config::get_environment_variables()});
}

void actor_graph::run(rapidsmpf::config::Options options, graph_observer* observer)
{
  detail::require_default_device();
  CUDF_EXPECTS(!_started.exchange(true), "An actor graph can only run once");
  CUDF_EXPECTS(std::ranges::all_of(
                 _nodes, [](auto const& node) { return node.is_fanout || bool(node.factory); }),
               "External actors need an embedding runner");
  auto ctx = Context::from_options(
    cudf::get_current_device_resource_ref(), rapidsmpf::Logger::from_options(options), options);
  auto connections = wire(*ctx);
  run_state state{std::move(connections.channels), observer};
  auto nodes = std::exchange(_nodes, {});
  auto ids   = std::exchange(_ids, {});

  std::vector<actor_factory> fanouts;
  fanouts.reserve(connections.fanouts.size());
  std::vector<Actor> actors;
  for (auto& fanout : connections.fanouts) {
    fanouts.push_back(detail::make_bounded_fanout(std::move(fanout.outputs)));
    actors.push_back(run_actor(
      fanouts.back(), actor_io{ctx, fanout.input, nullptr, {}, _metadata}, state, fanout.index));
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].is_fanout) { continue; }
    auto const& ports = connections.actors[i];
    actors.push_back(
      run_actor(nodes[i].factory,
                actor_io{ctx, ports.input, ports.output, ports.collective_ids, _metadata},
                state,
                i));
  }
  try {
    if (observer) {
      std::vector<graph_actor_info> plan;
      plan.reserve(nodes.size());
      for (auto const& node : nodes) {
        plan.push_back({node.origin, node.input, node.has_output});
      }
      observer->graph_started(*ctx, plan);
    }
    rapidsmpf::streaming::run_actor_network(std::move(actors));
  } catch (...) {
    if (observer) {
      try {
        observer->graph_finished(std::current_exception());
      } catch (...) {
        // Preserve the execution failure if closing the trace also fails.
      }
    }
    throw;
  }
  if (observer) { observer->graph_finished({}); }
}

#ifndef CUDF_STREAMING_HAVE_QUENT
std::unique_ptr<graph_observer> trace_to_quent(quent_options)
{
  CUDF_FAIL("This build of libcudf_streaming has no native Quent bridge");
}
#endif

}  // namespace cudf_streaming::experimental
