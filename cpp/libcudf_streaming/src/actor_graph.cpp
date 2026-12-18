/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cudf_streaming/detail/actor_graph_bindings.hpp>
#include <cudf_streaming/experimental/graph_tracing.hpp>

#include <cuda_runtime_api.h>

#include <rapidsmpf/communicator/logger.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>

#include <array>
#include <atomic>
#include <exception>
#include <utility>

namespace cudf_streaming::experimental {
namespace {
using rapidsmpf::streaming::Actor;
using rapidsmpf::streaming::Channel;
using rapidsmpf::streaming::Context;

struct run_state {
  std::vector<std::shared_ptr<Channel>> channels;
  graph_observer* observer{};
  std::atomic<bool> failed{false};
};

Actor complete_actor(actor_factory const& factory, actor_io io)
{
  co_await factory(io);
  for (auto const& input : io.inputs) {
    co_await input->shutdown();
  }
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

actor_graph::actor_graph(std::vector<node> nodes, generic::graph_plan plan)
  : _nodes{std::move(nodes)}, _plan{std::move(plan)}, _metadata{_plan.metadata()}
{
}

data_reference actor_graph_builder::add_native(actor_factory factory,
                                               std::span<data_reference const* const> inputs,
                                               bool has_output,
                                               actor_requirements requirements,
                                               actor_origin origin)
{
  CUDF_EXPECTS(factory, "Actor needs a factory");
  auto reference = _builder.add(inputs, has_output, requirements);
  _nodes.push_back({std::move(factory), {}, has_output, std::move(origin)});
  return reference;
}

data_reference actor_graph_builder::add(source_actor actor)
{
  return add(std::move(actor), std::array<data_reference, 0>{});
}

data_reference actor_graph_builder::add(transform_actor actor, data_reference const& input)
{
  return add(std::move(actor), std::array{input});
}

data_reference actor_graph_builder::add(binary_transform_actor actor,
                                        data_reference const& left,
                                        data_reference const& right)
{
  return add(std::move(actor), std::array{left, right});
}

void actor_graph_builder::add(sink_actor actor, data_reference const& input)
{
  add(std::move(actor), std::array{input});
}

actor_graph actor_graph_builder::build(reserve_collective_ids reserve, metadata_mode metadata)
{
  auto plan            = _builder.build(std::move(reserve), metadata);
  auto const& topology = plan.nodes();
  _nodes.reserve(topology.size());
  while (_nodes.size() < topology.size()) {
    _nodes.push_back({{}, {}, true, actor_origin{"fanout", {}}});
  }
  for (std::size_t i = 0; i < topology.size(); ++i) {
    _nodes[i].inputs = topology[i].inputs;
    _nodes[i].fanout = topology[i].fanout;
  }
  return actor_graph{std::exchange(_nodes, {}), std::move(plan)};
}

detail::graph_connections actor_graph::wire(Context const& context) const
{
  return _plan.wire(context);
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
  auto ctx = Context::from_options(
    cudf::get_current_device_resource_ref(), rapidsmpf::Logger::from_options(options), options);
  auto connections = wire(*ctx);
  run_state state{std::move(connections.channels), observer};
  auto nodes = std::exchange(_nodes, {});
  // Release the collective ID lease when this execution finishes.
  auto plan = std::move(_plan);

  std::vector<actor_factory> fanouts;
  fanouts.reserve(connections.fanouts.size());
  std::vector<Actor> actors;
  for (auto& fanout : connections.fanouts) {
    fanouts.push_back(detail::make_fanout(std::move(fanout.outputs), fanout.bounded));
    actors.push_back(run_actor(
      fanouts.back(), actor_io{ctx, {fanout.input}, nullptr, {}, _metadata}, state, fanout.index));
  }
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i].fanout != fanout_kind::NONE) { continue; }
    auto const& ports = connections.actors[i];
    actors.push_back(
      run_actor(nodes[i].factory,
                actor_io{ctx, ports.inputs, ports.output, ports.collective_ids, _metadata},
                state,
                i));
  }
  try {
    if (observer) {
      std::vector<graph_actor_info> plan;
      plan.reserve(nodes.size());
      for (auto const& node : nodes) {
        plan.push_back({node.origin, node.inputs, node.has_output});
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
