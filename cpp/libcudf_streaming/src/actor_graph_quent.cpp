/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/utilities/error.hpp>

#include <cudf_streaming/experimental/graph_tracing.hpp>

#include <cudf-streaming-quent-bridge/gen/quent.hpp>
#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>

#include <chrono>
#include <cstring>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>

namespace cudf_streaming::experimental {
namespace {
std::string error_message(std::exception_ptr failure)
{
  try {
    std::rethrow_exception(failure);
  } catch (std::exception const& error) {
    return error.what();
  } catch (...) {
    return "Unknown exception";
  }
}

auto gather(quent_spmd const& scope,
            rapidsmpf::BufferResource& br,
            rapidsmpf::OpID id,
            std::vector<std::uint8_t> bytes,
            std::chrono::milliseconds timeout)
{
  auto buffer = br.make_buffer(br.stream_pool()->get_stream(),
                               br.reserve_or_fail(0, rapidsmpf::MemoryType::HOST));
  rapidsmpf::PackedData data{std::make_unique<std::vector<std::uint8_t>>(std::move(bytes)),
                             std::move(buffer)};
  rapidsmpf::coll::AllGather exchange{scope.communicator, id, &br};
  auto result = [&] {
    try {
      exchange.insert(0, std::move(data));
      exchange.insert_finished();
      return exchange.wait_and_extract(rapidsmpf::coll::AllGather::Ordered::YES, timeout);
    } catch (...) {
      scope.communicator->abort("Quent control collective failed");
      try {
        // Let the progress thread record the abort before the collective is destroyed.
        exchange.wait();
      } catch (...) {
      }
      throw;
    }
  }();
  CUDF_EXPECTS(result.size() == static_cast<std::size_t>(scope.communicator->nranks()),
               "Missing Quent data from a rank");
  return result;
}

class quent_observer final : public graph_observer {
  using actor_run    = quent::FsmHandle<quent::Actor, quent::actor_state::Running>;
  using evaluate_run = quent::FsmHandle<quent::Evaluate, quent::evaluate_state::Running>;

  struct actor_state {
    quent::operator_::OperatorId op{quent::now_v7()};
    std::vector<quent::port::PortId> inputs;
    quent::port::PortId output{quent::now_v7()};
    std::string name;
    std::optional<actor_run> running;
    std::optional<evaluate_run> evaluating;
    std::uint64_t rows{};
    std::uint64_t chunks{};
  };

 public:
  explicit quent_observer(quent_options options)
    : _context{options.exporter == quent_export::NDJSON
                 ? quent::Context::ndjson(options.destination)
                 : quent::Context::collector(options.destination)},
      _logical_plan{std::move(options.logical_plan)},
      _spmd{std::move(options.spmd)},
      _destination{std::move(options.destination)},
      _exporter{options.exporter}
  {
    if (_spmd) {
      CUDF_EXPECTS(_spmd->communicator, "SPMD tracing requires a communicator");
      CUDF_EXPECTS(_spmd->setup_id != _spmd->completion_id,
                   "SPMD tracing requires distinct collective IDs");
      CUDF_EXPECTS(!_logical_plan.empty(), "SPMD tracing requires a common logical plan");
    }
  }

  void graph_started(rapidsmpf::streaming::Context const& context,
                     std::span<graph_actor_info const> plan) override
  {
    CUDF_EXPECTS(!_started, "A Quent graph observer can only run once");
    _started = true;
    std::unordered_map<std::string, actor_state> logical_nodes;
    for (auto const& node : _logical_plan) {
      CUDF_EXPECTS(!node.id.empty() && logical_nodes.try_emplace(node.id).second,
                   "Logical plan requires unique, nonempty node IDs");
    }
    for (auto const& node : _logical_plan) {
      for (auto const& input : node.inputs) {
        CUDF_EXPECTS(logical_nodes.contains(input), "Logical plan input ID is unknown");
      }
    }
    for (auto const& actor : plan) {
      for (auto const& id : actor.origin.logical_node_ids) {
        CUDF_EXPECTS(!id.empty() && (_logical_plan.empty() || logical_nodes.contains(id)),
                     "Actor refers to an unknown logical plan node");
        logical_nodes.try_emplace(id);
      }
    }

    auto const rank = _spmd ? _spmd->communicator->rank() : 0;
    auto ids        = synchronize_scope(*context.br(), rank);
    for (std::size_t i = 0; i < _logical_plan.size(); ++i) {
      logical_nodes.at(_logical_plan[i].id).op = quent::operator_::OperatorId{ids[4 + i]};
    }
    auto const engine_id  = quent::engine::EngineId{ids[0]};
    auto const group_id   = quent::query_group::QueryGroupId{ids[1]};
    auto const query_id   = quent::query::QueryId{ids[2]};
    auto const logical_id = quent::plan::PlanId{ids[3]};
    if (rank == 0) {
      _engine.emplace(_context.engine_observer()->handle(engine_id).init(
        {"libcudf_streaming", {"libcudf_streaming", "prototype", "RapidsMPF", {}}}));
      _context.query_group_observer()->handle(group_id).declared(
        {"libcudf_streaming graphs", engine_id});
      _query.emplace(_context.query_observer()
                       ->handle(query_id)
                       .initialized({"actor graph", group_id})
                       .planning()
                       .executing());
    }
    _worker.emplace(
      _context.worker_observer()->handle().init({"rank " + std::to_string(rank), engine_id}));
    auto const device_limit = context.br()->memory_limit(rapidsmpf::MemoryType::DEVICE);
    if (device_limit >= 0) {
      auto device = _context.device_memory_observer()->handle();
      device.declared(
        {"Device memory budget", _worker->id(), {static_cast<std::uint64_t>(device_limit)}});
      auto storage = _context.storage_observer()->handle();
      storage.declared({"Local Parquet files", _worker->id()});
      auto channel = _context.data_channel_observer()->handle();
      channel.declared(
        {"Parquet input", "disk-to-device", _worker->id(), storage.id().raw(), device.id().raw()});
      _scan_channel = channel.id();
    }
    auto pool = _context.thread_pool_observer()->handle();
    pool.declared({"RapidsMPF executor", _worker->id()});
    _thread_pool = pool.id();

    auto physical = _context.plan_observer()->handle();
    if (rank == 0) { declare_logical_plan(query_id, logical_id, logical_nodes); }
    _actors.resize(plan.size());
    std::vector<quent::records::PlanEdge> edges;
    for (std::size_t i = 0; i < plan.size(); ++i) {
      for (auto source : plan[i].inputs) {
        auto input = _actors[i].inputs.emplace_back(quent::now_v7());
        edges.push_back({_actors[source].output, input});
      }
    }
    physical.declared({"Actor graph", query_id, logical_id, _worker->id(), std::move(edges)});
    for (std::size_t i = 0; i < plan.size(); ++i) {
      auto& actor = _actors[i];
      actor.name  = plan[i].origin.name.empty() ? "actor" : plan[i].origin.name;
      std::vector<quent::operator_::OperatorId> parents;
      for (auto const& id : plan[i].origin.logical_node_ids) {
        parents.push_back(logical_nodes.at(id).op);
      }
      _context.operator_observer()->handle(actor.op).declared({physical.id(),
                                                               std::move(parents),
                                                               actor.name,
                                                               actor.name,
                                                               "actor-" + std::to_string(i),
                                                               {}});
      for (std::size_t port = 0; port < actor.inputs.size(); ++port) {
        _context.port_observer()
          ->handle(actor.inputs[port])
          .declared(
            {actor.op, actor.inputs.size() == 1 ? "input" : "input-" + std::to_string(port)});
      }
      if (plan[i].has_output) {
        _context.port_observer()->handle(actor.output).declared({actor.op, "output"});
      }
    }
  }

  void actor_started(std::size_t index) noexcept override
  {
    record([&] {
      auto& actor = _actors[index];
      actor.running.emplace(
        _context.actor_observer()->handle().started({actor.op, _worker->id()}).running());
    });
  }

  void actor_finished(std::size_t index,
                      actor_io const& io,
                      std::exception_ptr failure) noexcept override
  {
    record([&] {
      auto& actor = _actors[index];
      if (!actor.running) { return; }
      std::uint64_t input_bytes{};
      for (auto const& channel : io.inputs) {
        auto const bytes = channel->metrics().recv_bytes;
        input_bytes += std::accumulate(bytes.begin(), bytes.end(), std::uint64_t{});
      }
      auto const output = io.output ? io.output->metrics().send_bytes
                                    : rapidsmpf::streaming::Channel::MetricsSnapshot{}.send_bytes;
      quent::records::OperatorStatistics stats{
        input_bytes,
        std::accumulate(output.begin(), output.end(), std::uint64_t{}),
        actor.rows,
        actor.chunks,
        false,
        {}};
      auto running = std::move(*actor.running);
      actor.running.reset();
      if (failure) {
        std::move(running).failed({error_message(failure), stats});
      } else {
        std::move(running).completed({stats});
      }
      _context.operator_observer()->handle(actor.op).statistics({stats});
    });
  }

  void chunk_started(std::size_t index,
                     std::uint64_t sequence,
                     bool is_io,
                     std::optional<chunk_statistics> input,
                     std::optional<std::string> scan_task) noexcept override
  {
    record([&] {
      auto& actor = _actors[index];
      if (!actor.running) { return; }
      quent::records::EvaluateInput data{.sequence_number = sequence};
      if (input && !scan_task) { data.dataframes.push_back({{input->rows, input->columns}}); }
      auto channel =
        scan_task && input && _scan_channel
          ? std::optional{quent::refs::DataChannelUsageRef{*_scan_channel, {input->bytes}}}
          : std::nullopt;
      auto const input_bytes = input && !scan_task ? input->bytes : 0;
      auto task =
        scan_task
          ? std::optional{quent::records::EvaluateTask{std::move(*scan_task), "Parquet row group"}}
          : std::nullopt;
      actor.evaluating.emplace(
        _context.evaluate_observer()
          ->handle()
          .queued({actor.name, actor.running->id(), std::move(task)})
          .running({is_io, input_bytes, std::move(data), {current_processor(), {}}, channel}));
    });
  }

  void chunk_finished(std::size_t index,
                      chunk_statistics output,
                      std::exception_ptr failure) noexcept override
  {
    record([&] {
      auto& actor = _actors[index];
      if (!actor.evaluating) { return; }
      auto evaluating = std::move(*actor.evaluating);
      actor.evaluating.reset();
      if (failure) {
        std::move(evaluating).failed({error_message(failure)});
      } else {
        std::move(evaluating).completed({output.bytes, {{output.rows, output.columns}}});
        actor.rows += output.rows;
        ++actor.chunks;
      }
    });
  }

  void graph_finished(std::exception_ptr failure) override
  {
    record([&] {
      if (!_worker) { return; }
      auto worker = std::move(*_worker);
      _worker.reset();
      std::move(worker).exit();
    });
    if (!failure) { failure = _trace_error; }
    auto const local_failure = failure;
    if (auto* buffer = std::exchange(_scope_buffer, nullptr)) {
      try {
        auto const message = failure ? error_message(failure) : std::string{};
        std::vector<std::uint8_t> packet{static_cast<std::uint8_t>(bool(failure))};
        packet.insert(packet.end(), message.begin(), message.end());
        auto const completions = gather(
          *_spmd, *buffer, _spmd->completion_id, std::move(packet), _spmd->completion_timeout);
        for (std::size_t rank = 0; rank < completions.size() && !failure; ++rank) {
          auto const& status = *completions[rank].metadata;
          CUDF_EXPECTS(!status.empty(), "Missing Quent completion status");
          if (status.front()) {
            failure = std::make_exception_ptr(
              std::runtime_error{"Rank " + std::to_string(rank) + ": " +
                                 std::string(status.begin() + 1, status.end())});
          }
        }
      } catch (...) {
        _spmd->communicator->abort("Quent completion failed");
        if (!failure) { failure = std::current_exception(); }
      }
    } else if (failure && _spmd && _spmd->communicator->nranks() > 1) {
      _spmd->communicator->abort("Quent scope setup failed");
    }
    record([&] {
      if (!_query) { return; }
      auto query = std::move(*_query);
      _query.reset();
      if (failure) {
        std::move(query).failed({error_message(failure)});
      } else {
        std::move(query).completed();
      }
    });
    record([&] {
      if (!_engine) { return; }
      auto engine = std::move(*_engine);
      _engine.reset();
      std::move(engine).exit();
    });
    if (_trace_error) { std::rethrow_exception(_trace_error); }
    if (!local_failure && failure) { std::rethrow_exception(failure); }
  }

 private:
  std::vector<quent::Uuid> synchronize_scope(rapidsmpf::BufferResource& br, int rank)
  {
    static_assert(std::is_trivially_copyable_v<quent::Uuid>);
    std::vector<quent::Uuid> ids(4 + _logical_plan.size());
    if (rank == 0) {
      for (auto& id : ids) {
        id = quent::now_v7();
      }
    }
    if (!_spmd || _spmd->communicator->nranks() == 1) { return ids; }

    auto const id_bytes = ids.size() * sizeof(quent::Uuid);
    std::vector<std::uint8_t> packet(id_bytes);
    if (rank == 0) { std::memcpy(packet.data(), ids.data(), id_bytes); }
    auto append = [&](std::string const& text) {
      auto const encoded = std::to_string(text.size()) + ":" + text;
      packet.insert(packet.end(), encoded.begin(), encoded.end());
    };
    append(_destination);
    append(_exporter == quent_export::NDJSON ? "ndjson" : "collector");
    for (auto const& node : _logical_plan) {
      append(node.id);
      append(node.name);
      append(std::to_string(node.inputs.size()));
      for (auto const& input : node.inputs) {
        append(input);
      }
    }
    auto received = gather(*_spmd, br, _spmd->setup_id, packet, std::chrono::seconds{30});
    for (auto const& peer : received) {
      CUDF_EXPECTS(
        peer.metadata->size() == packet.size() &&
          std::equal(packet.begin() + id_bytes, packet.end(), peer.metadata->begin() + id_bytes),
        "Quent export settings or logical plans differ between ranks");
    }
    std::memcpy(ids.data(), received.front().metadata->data(), id_bytes);
    _scope_buffer = &br;
    return ids;
  }

  void declare_logical_plan(quent::query::QueryId query,
                            quent::plan::PlanId plan,
                            std::unordered_map<std::string, actor_state>& nodes)
  {
    std::vector<quent::records::PlanEdge> edges;
    for (auto const& node : _logical_plan) {
      auto& registered = nodes.at(node.id);
      registered.name  = node.name;
      for (std::size_t i = 0; i < node.inputs.size(); ++i) {
        auto port = _context.port_observer()->handle();
        port.declared({registered.op, "input-" + std::to_string(i)});
        edges.push_back({nodes.at(node.inputs[i]).output, port.id()});
      }
    }
    _context.plan_observer()->handle(plan).declared(
      {"Source plan", query, {}, {}, std::move(edges)});
    for (auto const& [id, node] : nodes) {
      auto const& name = node.name.empty() ? id : node.name;
      _context.operator_observer()->handle(node.op).declared({plan, {}, name, name, id, {}});
      _context.port_observer()->handle(node.output).declared({node.op, "output"});
    }
  }

  quent::processor::ProcessorId current_processor()
  {
    auto const thread = std::this_thread::get_id();
    std::lock_guard lock{_processors_mutex};
    if (auto const it = _processors.find(thread); it != _processors.end()) { return it->second; }
    auto processor = _context.processor_observer()->handle();
    std::ostringstream name;
    name << "Actor thread " << thread;
    processor.declared({name.str(), *_thread_pool});
    return _processors.emplace(thread, processor.id()).first->second;
  }

  void record(auto&& emit) noexcept
  {
    try {
      emit();
    } catch (...) {
      std::lock_guard lock{_error_mutex};
      if (!_trace_error) { _trace_error = std::current_exception(); }
    }
  }

  quent::Context _context;
  std::vector<logical_plan_node> _logical_plan;
  std::optional<quent_spmd> _spmd;
  std::string _destination;
  quent_export _exporter;
  rapidsmpf::BufferResource* _scope_buffer{};
  std::optional<quent::FsmHandle<quent::Engine, quent::engine_state::Init>> _engine;
  std::optional<quent::FsmHandle<quent::Worker, quent::worker_state::Init>> _worker;
  std::optional<quent::FsmHandle<quent::Query, quent::query_state::Executing>> _query;
  std::optional<quent::thread_pool::ThreadPoolId> _thread_pool;
  std::optional<quent::data_channel::DataChannelId> _scan_channel;
  std::unordered_map<std::thread::id, quent::processor::ProcessorId> _processors;
  std::mutex _processors_mutex;
  std::vector<actor_state> _actors;
  std::mutex _error_mutex;
  std::exception_ptr _trace_error;
  bool _started{};
};
}  // namespace

std::unique_ptr<graph_observer> trace_to_quent(quent_options options)
{
  return std::make_unique<quent_observer>(std::move(options));
}

}  // namespace cudf_streaming::experimental
