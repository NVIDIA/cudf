# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental Python bindings for assembling native and Python actors."""

from cpython.ref cimport PyObject, Py_INCREF
from cython.operator cimport dereference as deref
from libc.stddef cimport size_t
from libc.stdint cimport int32_t
from libcpp cimport bool as cpp_bool
from libcpp.memory cimport make_unique, shared_ptr, unique_ptr
from libcpp.string cimport string
from libcpp.utility cimport move
from libcpp.vector cimport vector

from rapidsmpf._detail.exception_handling cimport (
    CppExcept,
    ex_handler,
    throw_py_as_cpp_exception,
    translate_py_to_cpp_exception,
)
from rapidsmpf.owning_wrapper cimport cpp_OwningWrapper
from rapidsmpf.communicator.communicator cimport Communicator, cpp_Communicator
from rapidsmpf.streaming.chunks.utils cimport py_deleter
from rapidsmpf.streaming.core.actor cimport CppActor, cpp_Actor
from rapidsmpf.streaming.core.channel cimport Channel, cpp_Channel
from rapidsmpf.streaming.core.context cimport Context, cpp_Context

from collections.abc import Coroutine
from os import fsencode

from cudf_streaming.channel_metadata cimport ChannelMetadata, cpp_ChannelMetadata
from cudf_streaming.table_chunk cimport TableChunk, cpp_TableChunk
from rapidsmpf.streaming.core.actor import define_actor, run_actor_network
from rapidsmpf.streaming.core.cancellation import shutdown_channels
from rapidsmpf.streaming.core.message import Message

cdef extern from "<rapidsmpf/streaming/core/actor.hpp>" nogil:
    void run_native "rapidsmpf::streaming::run_actor_network"(vector[cpp_Actor]) except +ex_handler

cdef extern from "<cudf_streaming/detail/actor_graph_bindings.hpp>" nogil:
    cpdef enum class MetadataMode "cudf_streaming::experimental::metadata_mode":
        NO_MESSAGES
        SINGLE_MESSAGE_FIRST

    cpdef enum class MetadataSupport "cudf_streaming::experimental::metadata_support":
        BOTH
        NO_MESSAGES
        SINGLE_MESSAGE_FIRST

    cpdef enum class InputProgress "cudf_streaming::experimental::input_progress":
        UNSPECIFIED
        CHUNKWISE
        DRAIN_FIRST

    cdef cppclass cpp_actor_requirements "cudf_streaming::experimental::actor_requirements":
        size_t collective_id_count
        MetadataSupport metadata
        InputProgress progress

    cdef cppclass cpp_data_reference "cudf_streaming::experimental::data_reference":
        pass

    cdef cppclass cpp_actor_ports "cudf_streaming::experimental::detail::actor_ports":
        vector[shared_ptr[cpp_Channel]] inputs
        shared_ptr[cpp_Channel] output
        vector[int32_t] collective_ids

    cdef cppclass cpp_fanout_ports "cudf_streaming::experimental::detail::fanout_ports":
        pass

    cdef cppclass cpp_graph_connections "cudf_streaming::experimental::detail::graph_connections":
        vector[cpp_actor_ports] actors
        vector[cpp_fanout_ports] fanouts

    cdef cppclass cpp_actor_graph "cudf_streaming::experimental::actor_graph":
        pass

    cdef cppclass cpp_actor_graph_builder "cudf_streaming::experimental::actor_graph_builder":
        pass

    cdef cppclass cpp_actor_factory "cudf_streaming::experimental::actor_factory":
        pass

    void require_default_device "cudf_streaming::experimental::detail::require_default_device"() except +ex_handler
    cpp_bool supports_metadata "cudf_streaming::experimental::detail::supports_metadata"(
        MetadataSupport, MetadataMode,
    ) noexcept

cdef extern from "<cudf_streaming/experimental/join_actors.hpp>" nogil:
    cpdef enum class JoinKind "cudf_streaming::experimental::join_kind":
        INNER
        LEFT
        RIGHT

    cpdef enum class BroadcastSide "cudf_streaming::experimental::broadcast_side":
        LEFT
        RIGHT

cdef extern from * nogil:
    """
    #include <cudf/utilities/error.hpp>
    #include <cudf_streaming/detail/actor_graph_bindings.hpp>
    #include <cudf_streaming/experimental/join_actors.hpp>
    #include <cudf_streaming/experimental/table_actors.hpp>

    namespace {
    namespace graph = cudf_streaming::experimental;

    auto wire_graph(graph::actor_graph const& built, rapidsmpf::streaming::Context const& context)
    {
        return graph::detail::actor_graph_access::wire(built, context);
    }

    auto register_external(
        graph::actor_graph_builder& builder, std::vector<graph::data_reference const*> const& inputs,
        bool output, graph::actor_requirements requirements)
    {
        return std::make_unique<graph::data_reference>(
            graph::detail::actor_graph_access::add_external(
                builder, inputs, output, requirements));
    }

    auto freeze_graph(graph::actor_graph_builder& builder, std::vector<rapidsmpf::OpID> ids,
                      graph::metadata_mode metadata_mode)
    {
        return std::unique_ptr<graph::actor_graph>{new graph::actor_graph(
            builder.build([ids = std::move(ids)](auto counts) mutable {
                std::size_t needed{};
                for (auto count : counts) { needed += count; }
                CUDF_EXPECTS(needed <= ids.size(), "Not enough collective IDs");
                ids.resize(needed);
                return graph::collective_ids{std::move(ids), {}};
            }, metadata_mode))};
    }

    rapidsmpf::streaming::Actor bind_factory(
        graph::actor_factory factory, std::shared_ptr<rapidsmpf::streaming::Context> context,
        std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> inputs,
        std::shared_ptr<rapidsmpf::streaming::Channel> output,
        std::vector<rapidsmpf::OpID> ids, graph::metadata_mode metadata_mode)
    {
        co_await graph::detail::bind_native_actor(
            std::move(factory),
            {std::move(context), std::move(inputs), std::move(output), ids, metadata_mode});
    }

    struct native_actor_spec {
        graph::actor_factory factory;
        graph::actor_requirements requirements;
        std::size_t input_count;
        bool produces_output;
    };

    template <std::size_t NumInputs, bool HasOutput>
    auto erase_actor_spec(graph::actor_spec<NumInputs, HasOutput> actor)
    {
        return native_actor_spec{
            std::move(actor.factory), actor.requirements, NumInputs, HasOutput};
    }

    auto scan_factory(std::vector<std::string> paths, std::vector<std::string> columns)
    {
        return erase_actor_spec(graph::parquet_scan(std::move(paths), std::move(columns)));
    }

    rapidsmpf::streaming::Actor bind_fanout(
        std::shared_ptr<rapidsmpf::streaming::Context> context,
        graph::detail::fanout_ports const& ports, graph::metadata_mode metadata_mode)
    {
        return graph::detail::bind_native_actor(graph::detail::make_fanout(ports.outputs, ports.bounded),
            {std::move(context), {ports.input}, nullptr, {}, metadata_mode});
    }

    auto sink_factory(std::string directory, std::vector<std::string> names)
    {
        return erase_actor_spec(graph::parquet_directory_sink(std::move(directory), std::move(names)));
    }

    auto shuffle_factory(std::shared_ptr<rapidsmpf::Communicator> comm, std::vector<cudf::size_type> keys)
    {
        return erase_actor_spec(graph::hash_shuffle(std::move(comm), std::move(keys)));
    }

    auto allgather_factory(std::shared_ptr<rapidsmpf::Communicator> comm)
    {
        return erase_actor_spec(graph::allgather(std::move(comm)));
    }

    auto partitioned_join_factory(std::vector<cudf::size_type> left_keys,
                                  std::vector<cudf::size_type> right_keys, graph::join_kind kind)
    {
        return erase_actor_spec(graph::join_partitioned(std::move(left_keys), std::move(right_keys), kind));
    }

    auto broadcasted_join_factory(std::vector<cudf::size_type> left_keys,
                                  std::vector<cudf::size_type> right_keys, graph::join_kind kind,
                                  graph::broadcast_side build_side)
    {
        return erase_actor_spec(
            graph::join_broadcasted(std::move(left_keys), std::move(right_keys), kind, build_side));
    }

    template <typename Evaluate, typename Estimate, typename Metadata>
    auto sync_map_factory(rapidsmpf::OwningWrapper state, Evaluate evaluate,
                          Estimate estimate, Metadata metadata)
    {
        auto owner = std::make_shared<rapidsmpf::OwningWrapper>(std::move(state));
        return erase_actor_spec(graph::detail::make_chunk_map(
            [owner, evaluate](cudf_streaming::table_chunk chunk, graph::actor_io const&) {
                return evaluate(owner->get(),
                    std::make_unique<cudf_streaming::table_chunk>(std::move(chunk)));
            },
            [owner, estimate](std::size_t bytes) { return estimate(owner->get(), bytes); },
            [owner, metadata](cudf_streaming::channel_metadata input) {
                return *metadata(owner->get(),
                    std::make_unique<cudf_streaming::channel_metadata>(std::move(input)));
            }));
    }
    }  // namespace
    """
    unique_ptr[cpp_data_reference] register_external(
        cpp_actor_graph_builder&, const vector[const cpp_data_reference*]&, cpp_bool, cpp_actor_requirements
    ) except +ex_handler
    cpp_graph_connections wire_graph(const cpp_actor_graph&, const cpp_Context&) except +ex_handler
    unique_ptr[cpp_actor_graph] freeze_graph(
        cpp_actor_graph_builder&, vector[int32_t], MetadataMode
    ) except +ex_handler
    cpp_Actor bind_factory(
        cpp_actor_factory, shared_ptr[cpp_Context], vector[shared_ptr[cpp_Channel]],
        shared_ptr[cpp_Channel], vector[int32_t], MetadataMode
    ) except +ex_handler
    cpp_Actor bind_fanout(shared_ptr[cpp_Context], const cpp_fanout_ports&, MetadataMode) except +ex_handler
    cdef cppclass native_actor_spec:
        cpp_actor_factory factory
        cpp_actor_requirements requirements
        size_t input_count
        cpp_bool produces_output

    native_actor_spec scan_factory(vector[string], vector[string]) except +ex_handler
    native_actor_spec sink_factory(string, vector[string]) except +ex_handler
    native_actor_spec shuffle_factory(shared_ptr[cpp_Communicator], vector[int32_t]) except +ex_handler
    native_actor_spec allgather_factory(shared_ptr[cpp_Communicator]) except +ex_handler
    native_actor_spec partitioned_join_factory(vector[int32_t], vector[int32_t], JoinKind) except +ex_handler
    native_actor_spec broadcasted_join_factory(
        vector[int32_t], vector[int32_t], JoinKind, BroadcastSide
    ) except +ex_handler
    native_actor_spec sync_map_factory(
        cpp_OwningWrapper,
        unique_ptr[cpp_TableChunk] (*)(void*, unique_ptr[cpp_TableChunk]) noexcept nogil,
        size_t (*)(void*, size_t) noexcept nogil,
        unique_ptr[cpp_ChannelMetadata] (*)(void*, unique_ptr[cpp_ChannelMetadata]) noexcept nogil,
    ) except +ex_handler


cdef class DataReference:
    """A handle to an output port on one builder."""

    cdef unique_ptr[cpp_data_reference] _handle

    def __init__(self):
        raise TypeError("Use ActorGraphBuilder.add() to create a data reference")


cdef class ActorIO:
    """Channels and execution resources supplied to an actor's coroutine."""

    cdef readonly Context context
    cdef readonly tuple inputs, collective_ids
    cdef readonly Channel output
    cdef readonly MetadataMode metadata_mode

    def __init__(self, Context context not None, tuple inputs, Channel output,
                 tuple collective_ids, MetadataMode metadata_mode):
        self.context = context
        self.inputs = inputs
        self.output = output
        self.collective_ids = collective_ids
        self.metadata_mode = metadata_mode

    async def receive(self, size_t port=0):
        """Receive a sequence number and an owned chunk, or None at EOF."""
        message = await self.inputs[port].recv(self.context)
        if message is None:
            return None
        sequence = message.sequence_number
        return sequence, TableChunk.from_message(message, br=self.context.br())

    async def send(self, TableChunk chunk not None, *, sequence):
        """Transfer a chunk to the output; return False if the consumer closed it."""
        if self.output is None:
            raise ValueError("Actor has no output channel")
        return await self.output.send(self.context, Message(sequence, chunk))


cdef CppActor _bind_native(ActorIO io, cpp_actor_factory factory):
    cdef vector[shared_ptr[cpp_Channel]] inputs
    cdef shared_ptr[cpp_Channel] output_handle
    cdef Channel channel
    cdef vector[int32_t] ids = io.collective_ids
    require_default_device()
    for channel in io.inputs:
        inputs.push_back(channel._handle)
    if io.output is not None:
        output_handle = io.output._handle
    return CppActor.from_handle(make_unique[cpp_Actor](bind_factory(
        move(factory), io.context._handle, move(inputs), output_handle, move(ids), io.metadata_mode,
    )), owner=None)


cdef class ActorSpec:
    """Declare actor ports and requirements, then run ``execute(io)`` once per graph."""

    cdef native_actor_spec _spec
    cdef object _execute
    cdef bint _initialized

    def __init__(self, execute, *, size_t inputs, output=True, size_t collective_id_count=0,
                 MetadataSupport metadata=MetadataSupport.NO_MESSAGES,
                 InputProgress progress=InputProgress.UNSPECIFIED):
        if self._initialized:
            raise TypeError("ActorSpec has already been initialized")
        if not callable(execute):
            raise TypeError("Actor execute must be callable")
        self._spec.input_count = inputs
        self._spec.produces_output = bool(output)
        self._spec.requirements.collective_id_count = collective_id_count
        self._spec.requirements.metadata = metadata
        self._spec.requirements.progress = progress
        self._execute = execute
        self._initialized = True

    cdef object _bind(self, ActorIO io):
        if self._execute is not None:
            return self._execute(io)
        return _bind_native(io, self._spec.factory)


cdef ActorSpec _native_spec(native_actor_spec native):
    cdef ActorSpec spec = ActorSpec.__new__(ActorSpec)
    spec._spec = move(native)
    spec._initialized = True
    return spec


def parquet_scan(paths, *, columns=()):
    """Read local Parquet files, one nonempty physical row group per chunk."""
    return _native_spec(scan_factory(
        [fsencode(path) for path in paths], [name.encode() for name in columns]
    ))


def parquet_directory_sink(directory, column_names):
    """Write each input chunk to a separate local Parquet file."""
    return _native_spec(sink_factory(
        fsencode(directory), [name.encode() for name in column_names]
    ))


def hash_shuffle(Communicator communicator not None, keys):
    """Hash partition on key column indices, with one partition per rank."""
    return _native_spec(shuffle_factory(communicator._handle, list(keys)))


def allgather(Communicator communicator not None):
    """Combine the input into one replicated table per rank."""
    return _native_spec(allgather_factory(communicator._handle))


def join_partitioned(left_keys, right_keys, *, JoinKind kind):
    """Join typed left/right partitions with matching sequence IDs."""
    return _native_spec(partitioned_join_factory(list(left_keys), list(right_keys), kind))


def join_broadcasted(left_keys, right_keys, *, JoinKind kind, BroadcastSide build_side):
    """Join a replicated build table with chunks from the probe side."""
    return _native_spec(broadcasted_join_factory(list(left_keys), list(right_keys), kind, build_side))


async def _map_chunks(ctx, ch_in, ch_out, evaluate, transform_metadata, metadata_mode):
    input_metadata = None
    if metadata_mode == MetadataMode.SINGLE_MESSAGE_FIRST:
        initial = await ch_in.recv_metadata(ctx)
        if initial is None:
            raise ValueError("Expected initial ChannelMetadata")
        input_metadata = ChannelMetadata.from_message(initial)
        outgoing = input_metadata if transform_metadata is None else transform_metadata(ctx, input_metadata)
        if not isinstance(outgoing, ChannelMetadata):
            raise TypeError("Metadata transform must return ChannelMetadata")
        # Message takes ownership. Keep the input metadata available to evaluate().
        sent = await ch_out.send_metadata(ctx, Message(0, ChannelMetadata(
            local_count=outgoing.local_count,
            partitioning=outgoing.partitioning,
            duplicated=outgoing.duplicated,
        )))
        if sent is False:
            return
        await ch_out.drain_metadata(ctx)

    while (message := await ch_in.recv(ctx)) is not None:
        sequence = message.sequence_number
        result = await evaluate(ctx, TableChunk.from_message(message, br=ctx.br()), input_metadata)
        if not isinstance(result, TableChunk):
            raise TypeError("Map evaluator must return a TableChunk")
        if (await ch_out.send(ctx, Message(sequence, result))) is False:
            return
        del result


cdef MetadataSupport _map_metadata_policy(preserve_metadata, transform_metadata):
    if transform_metadata is not None and (preserve_metadata or not callable(transform_metadata)):
        raise ValueError("Choose either preserve_metadata or a metadata transform")
    return (
        MetadataSupport.BOTH if transform_metadata is not None or preserve_metadata
        else MetadataSupport.NO_MESSAGES
    )


def map(evaluate, *, preserve_metadata=False, transform_metadata=None):
    """Apply an async evaluator to each chunk, keeping its sequence number.

    ``evaluate(context, chunk, input_metadata)`` receives the surrendered chunk
    handle and owns input reload and memory reservation. An output may forward
    the chunk or reuse its backing allocations. Claim spillable ownership only
    when spilling the output can release the memory it accounts for.
    Return one chunk per call. The evaluator must be able to finish without
    waiting for input EOF or work on another graph branch.

    For metadata-first graphs, explicitly preserve the initial metadata or
    supply ``transform_metadata(context, input_metadata)``.
    """
    if not callable(evaluate):
        raise TypeError("Map evaluator must be callable")

    def bind(ActorIO io):
        return _map_chunks(
            io.context, io.inputs[0], io.output, evaluate, transform_metadata, io.metadata_mode,
        )

    return ActorSpec(
        bind, inputs=1, progress=InputProgress.CHUNKWISE,
        metadata=_map_metadata_policy(preserve_metadata, transform_metadata),
    )


cdef class _SyncMap:
    cdef Context context
    cdef object evaluate, estimate, transform
    cdef ChannelMetadata metadata

    cdef unique_ptr[cpp_TableChunk] apply(self, unique_ptr[cpp_TableChunk] handle) except *:
        result = self.evaluate(
            self.context, TableChunk.from_handle(move(handle), self.context._br), self.metadata,
        )
        if isinstance(result, Coroutine):
            result.close()
        if not isinstance(result, TableChunk):
            raise ValueError("Synchronous map evaluator must return a TableChunk")
        if (<TableChunk>result)._br is not self.context._br:
            raise ValueError("Map evaluator must use the graph context's buffer resource")
        return move((<TableChunk>result).release_handle())

    cdef unique_ptr[cpp_ChannelMetadata] apply_metadata(
        self, unique_ptr[cpp_ChannelMetadata] handle,
    ) except *:
        self.metadata = ChannelMetadata.from_handle(move(handle))
        outgoing = (
            self.metadata if self.transform is None
            else self.transform(self.context, self.metadata)
        )
        if isinstance(outgoing, Coroutine):
            outgoing.close()
        if not isinstance(outgoing, ChannelMetadata):
            raise ValueError("Metadata transform must return ChannelMetadata")
        return move(make_unique[cpp_ChannelMetadata](deref((<ChannelMetadata>outgoing).handle_ptr())))


cdef unique_ptr[cpp_TableChunk] _sync_evaluate(
    void* state, unique_ptr[cpp_TableChunk] handle,
) noexcept nogil:
    cdef CppExcept error
    with gil:
        try:
            return move((<_SyncMap><object>state).apply(move(handle)))
        except BaseException as exc:
            error = translate_py_to_cpp_exception(exc)
    throw_py_as_cpp_exception(error)


cdef size_t _sync_estimate(void* state, size_t bytes) noexcept nogil:
    cdef CppExcept error
    with gil:
        try:
            return (<_SyncMap><object>state).estimate(bytes)
        except BaseException as exc:
            error = translate_py_to_cpp_exception(exc)
    throw_py_as_cpp_exception(error)


cdef unique_ptr[cpp_ChannelMetadata] _sync_metadata(
    void* state, unique_ptr[cpp_ChannelMetadata] handle,
) noexcept nogil:
    cdef CppExcept error
    with gil:
        try:
            return move((<_SyncMap><object>state).apply_metadata(move(handle)))
        except BaseException as exc:
            error = translate_py_to_cpp_exception(exc)
    throw_py_as_cpp_exception(error)


def map_sync(evaluate, *, estimate_bytes, preserve_metadata=False, transform_metadata=None):
    """Apply a synchronous Python evaluator in a native map actor.

    The C++ actor reserves device memory and reloads chunks before invoking
    ``evaluate(context, chunk, input_metadata)`` on an executor thread. The
    evaluator receives ownership of an available chunk and returns an available
    chunk using the context's buffer resource. Allocate device memory through
    ``context.br().device_mr``. Use the input stream for work on the input.
    An output on a different stream must carry its own readiness.
    Do not retain a chunk or borrowed views after transferring ownership.
    Return one chunk per call. The evaluator must be able to finish without
    waiting for input EOF or work on another graph branch.

    ``estimate_bytes(input_bytes)`` returns the extra device bytes the
    evaluator needs. The actor separately accounts for reloading the input.
    Metadata is received once and passed to the evaluator as read-only state.
    For metadata-first graphs, preserve it explicitly or supply a synchronous
    ``transform_metadata(context, input_metadata)``.
    """
    if not callable(evaluate) or not callable(estimate_bytes):
        raise TypeError("Map evaluator and memory estimate must be callable")

    def bind(ActorIO io):
        cdef _SyncMap state = _SyncMap()
        state.context = io.context
        state.evaluate = evaluate
        state.estimate = estimate_bytes
        state.transform = transform_metadata
        Py_INCREF(state)
        cdef native_actor_spec native = sync_map_factory(
            move(cpp_OwningWrapper(<void*><PyObject*>state, py_deleter)),
            _sync_evaluate, _sync_estimate, _sync_metadata,
        )
        return _bind_native(io, move(native.factory))

    return ActorSpec(
        bind, inputs=1, progress=InputProgress.CHUNKWISE,
        metadata=_map_metadata_policy(preserve_metadata, transform_metadata),
    )


@define_actor()
async def _run_python_actor(context, actor, inputs, output):
    await actor
    await shutdown_channels(context, *inputs)
    if output is not None:
        await output.drain(context)


cdef class ActorGraph:
    """A graph bound once to the caller's RapidsMPF context."""

    cdef unique_ptr[cpp_actor_graph] _handle
    cdef tuple _factories
    cdef MetadataMode _metadata_mode

    def __init__(self):
        raise TypeError("Use ActorGraphBuilder.build() to create a graph")

    def instantiate(self, Context context not None):
        """Bind actors to a borrowed context for the existing RapidsMPF runner."""
        cdef unique_ptr[cpp_actor_graph] handle
        cdef cpp_graph_connections wiring
        cdef size_t j
        if not self._handle:
            raise ValueError("Graph has already been instantiated")
        handle = move(self._handle)
        with nogil:
            wiring = wire_graph(handle.get()[0], context._handle.get()[0])
        bound = []
        try:
            for i, factory in enumerate(self._factories):
                channels = []
                for j in range(wiring.actors[i].inputs.size()):
                    channels.append(Channel.from_handle(wiring.actors[i].inputs[j]))
                inputs = tuple(channels)
                ch_out = (
                    Channel.from_handle(wiring.actors[i].output)
                    if wiring.actors[i].output else None
                )
                ids = tuple(wiring.actors[i].collective_ids)
                if isinstance(factory, ActorSpec):
                    actor = (<ActorSpec>factory)._bind(ActorIO(context, inputs, ch_out, ids, self._metadata_mode))
                else:
                    ch_in = inputs if len(inputs) > 1 else (inputs[0] if inputs else None)
                    actor = factory(context, ch_in, ch_out, ids, self._metadata_mode)
                if not isinstance(actor, (CppActor, Coroutine)):
                    raise TypeError("Actor factory must return a coroutine or CppActor")
                bound.append((actor, inputs, ch_out))
            for i in range(wiring.fanouts.size()):
                actor = CppActor.from_handle(make_unique[cpp_Actor](
                    bind_fanout(context._handle, wiring.fanouts[i], self._metadata_mode)
                ), owner=None)
                bound.append((actor, None, None))
        except BaseException:
            for actor, _, _ in bound:
                if isinstance(actor, Coroutine):
                    actor.close()
            raise
        return [
            actor if isinstance(actor, CppActor)
            else _run_python_actor(context, actor, inputs, ch_out)
            for actor, inputs, ch_out in bound
        ]

    def run(self, Context context not None):
        """Instantiate and run the graph with a borrowed context."""
        cdef vector[cpp_Actor] handles
        actors = self.instantiate(context)
        if all(isinstance(actor, CppActor) for actor in actors):
            for actor in actors:
                handles.push_back(move(deref((<CppActor>actor).release_handle())))
            with nogil:
                run_native(move(handles))
        else:
            run_actor_network(context, actors=actors)


cdef class ActorGraphBuilder:
    """Build an experimental table graph with ordered actor inputs.

    An ``ActorSpec`` declares its ports and receives one ``ActorIO`` object.
    Legacy callable factories receive ``(context, input, output, collective_ids,
    metadata_mode)`` and return a coroutine or ``CppActor``. An absent port is passed
    as ``None``. Several input channels are passed as a tuple in registration order.
    Custom actors implement the graph's metadata protocol on their ports. In
    metadata-first mode, a consumer reads the initial message or closes its channel.
    A custom ``CppActor`` must obey the RapidsMPF channel drain and shutdown protocol.
    """

    cdef cpp_actor_graph_builder _handle
    cdef list _factories
    cdef MetadataMode _metadata_mode

    def __cinit__(self, *, MetadataMode metadata_mode=MetadataMode.NO_MESSAGES):
        self._factories = []
        self._metadata_mode = metadata_mode

    def add(self, factory, input=None, *, output=None, size_t collective_id_count=0):
        """Register an actor and return its output reference, if it has one.

        Use ``collective_id_count`` for legacy callables. An ``ActorSpec`` declares
        its own input, output, and collective ID requirements.
        """
        cdef vector[const cpp_data_reference*] references
        cdef ActorSpec spec
        cdef cpp_actor_requirements requirements
        cdef cpp_bool has_output
        cdef DataReference result, reference
        inputs = input if isinstance(input, tuple) else (() if input is None else (input,))
        if isinstance(factory, ActorSpec):
            spec = factory
            if not spec._initialized:
                raise ValueError("Uninitialized actor specification")
            if collective_id_count:
                raise ValueError("ActorSpec declares its own collective ID requirements")
            if len(inputs) != spec._spec.input_count:
                raise ValueError("Input does not match the actor specification")
            has_output = spec._spec.produces_output
            if output is not None and bool(output) != has_output:
                raise ValueError("Output does not match the actor specification")
            requirements = spec._spec.requirements
            if not supports_metadata(requirements.metadata, self._metadata_mode):
                raise ValueError("Actor needs a metadata policy compatible with the graph")
        else:
            if not callable(factory):
                raise TypeError("Actor must be an ActorSpec or callable factory")
            has_output = output is None or bool(output)
            requirements.collective_id_count = collective_id_count
            requirements.metadata = MetadataSupport.BOTH
        for reference in inputs:
            if reference is None:
                raise TypeError("Actor inputs must be data references")
            if not reference._handle:
                raise ValueError("Uninitialized data reference")
            references.push_back(reference._handle.get())
        result = DataReference.__new__(DataReference)
        result._handle = register_external(self._handle, references, has_output, requirements)
        self._factories.append(factory)
        return result if has_output else None

    def build(self, *, collective_ids=()):
        """Assign IDs from an ordered range the caller holds through execution."""
        cdef ActorGraph graph = ActorGraph.__new__(ActorGraph)
        cdef vector[int32_t] ids = list(collective_ids)
        graph._handle = freeze_graph(self._handle, move(ids), self._metadata_mode)
        graph._factories = tuple(self._factories)
        graph._metadata_mode = self._metadata_mode
        self._factories.clear()
        return graph
