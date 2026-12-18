/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/utilities/error.hpp>

#include <cudf_streaming/channel_metadata.hpp>
#include <cudf_streaming/detail/actor_graph_bindings.hpp>

#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/coro_utils.hpp>
#include <rapidsmpf/streaming/core/fanout.hpp>

#include <atomic>
#include <cstdint>
#include <exception>
#include <utility>

namespace cudf_streaming::experimental::detail {
namespace {
using rapidsmpf::streaming::Actor;
using rapidsmpf::streaming::Channel;
using rapidsmpf::streaming::Context;
using rapidsmpf::streaming::actor::FanoutPolicy;

Actor relay(std::shared_ptr<Context> context,
            std::shared_ptr<Channel> input,
            std::shared_ptr<Channel> output,
            std::uint64_t sequence,
            channel_metadata const& metadata)
{
  rapidsmpf::streaming::ShutdownAtExit close{input, output};
  if (!(co_await output->send_metadata(
        to_message(sequence, std::make_unique<channel_metadata>(metadata))))) {
    co_return;
  }
  co_await output->drain_metadata(context->executor());
  while (!output->is_shutdown()) {
    auto message = co_await input->receive();
    if (message.empty() || !(co_await output->send(std::move(message)))) { break; }
  }
  co_await output->drain(context->executor());
}

Actor run_member(Actor actor,
                 std::vector<std::shared_ptr<Channel>> const& channels,
                 std::atomic<bool>& failed)
{
  std::exception_ptr error;
  try {
    co_await std::move(actor);
  } catch (...) {
    error = std::current_exception();
  }
  // when_all waits for every member. Close the relay group when a member fails so
  // a peer waiting for its metadata or payload can return before we report the error.
  if (error && !failed.exchange(true)) {
    for (auto const& channel : channels) {
      co_await channel->shutdown();
    }
    std::rethrow_exception(error);
  }
}

Actor fanout_with_metadata(actor_io io,
                           std::vector<std::shared_ptr<Channel>> outputs,
                           FanoutPolicy policy)
{
  rapidsmpf::streaming::ShutdownAtExit close{io.input()};
  rapidsmpf::streaming::ShutdownAtExit close_outputs{outputs};
  auto initial = co_await io.input()->receive_metadata();
  CUDF_EXPECTS(initial.holds<channel_metadata>(), "Expected initial ChannelMetadata at fanout");
  auto const sequence = initial.sequence_number();
  auto const metadata = initial.release<channel_metadata>();

  std::vector<std::shared_ptr<Channel>> relay_inputs;
  relay_inputs.reserve(outputs.size());
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    auto input = io.context->create_channel();
    co_await input->shutdown_metadata();
    relay_inputs.push_back(std::move(input));
  }
  rapidsmpf::streaming::ShutdownAtExit close_relays{relay_inputs};
  auto channels = outputs;
  channels.push_back(io.input());
  channels.insert(channels.end(), relay_inputs.begin(), relay_inputs.end());
  std::atomic<bool> failed{false};
  std::vector<Actor> actors;
  actors.reserve(outputs.size() + 1);
  // A relay owns the real output's metadata and data lifetimes. The MPF data
  // fanout only drains the private input channels, which have no metadata.
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    actors.push_back(run_member(
      relay(io.context, relay_inputs[i], outputs[i], sequence, metadata), channels, failed));
  }
  actors.push_back(run_member(
    rapidsmpf::streaming::actor::fanout(io.context, io.input(), std::move(relay_inputs), policy),
    channels,
    failed));
  rapidsmpf::streaming::coro_results(co_await coro::when_all(std::move(actors)));
}
}  // namespace

actor_factory make_fanout(std::vector<std::shared_ptr<Channel>> outputs, bool bounded)
{
  auto const policy = bounded ? FanoutPolicy::BOUNDED : FanoutPolicy::UNBOUNDED;
  return [outputs = std::move(outputs), policy](actor_io io) {
    if (io.metadata == metadata_mode::MESSAGE_BEFORE) {
      return fanout_with_metadata(std::move(io), outputs, policy);
    }
    return rapidsmpf::streaming::actor::fanout(io.context, io.input(), outputs, policy);
  };
}

}  // namespace cudf_streaming::experimental::detail
