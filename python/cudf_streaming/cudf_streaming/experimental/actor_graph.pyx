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
from rapidsmpf.streaming.chunks.utils cimport py_deleter
from rapidsmpf.streaming.core.actor cimport CppActor, cpp_Actor
from rapidsmpf.streaming.core.channel cimport Channel, cpp_Channel
from rapidsmpf.streaming.core.context cimport Context, cpp_Context

from collections.abc import Coroutine
from os import fsencode

from cudf_streaming.channel_metadata cimport ChannelMetadata, cpp_ChannelMetadata
from cudf_streaming.table_chunk cimport TableChunk, cpp_TableChunk
from rapidsmpf.streaming.core.actor import define_actor, run_actor_network
from rapidsmpf.streaming.core.message import Message

cdef extern from "<rapidsmpf/streaming/core/actor.hpp>" nogil:
    void run_native "rapidsmpf::streaming::run_actor_network"(vector[cpp_Actor]) except +ex_handler

cdef extern from "<cudf_streaming/detail/actor_graph_bindings.hpp>" nogil:
    cpdef enum class MetadataMode "cudf_streaming::experimental::metadata_mode":
        NO_MESSAGES
        SINGLE_MESSAGE_FIRST

    cdef cppclass cpp_data_reference "cudf_streaming::experimental::data_reference":
        pass

    cdef cppclass cpp_actor_ports "cudf_streaming::experimental::detail::actor_ports":
        shared_ptr[cpp_Channel] input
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

cdef extern from * nogil:
    """
    #include <cudf/utilities/error.hpp>
    #include <cudf_streaming/detail/actor_graph_bindings.hpp>
    #include <cudf_streaming/experimental/table_actors.hpp>

    namespace {
    namespace graph = cudf_streaming::experimental;

    auto wire_graph(graph::actor_graph const& built, rapidsmpf::streaming::Context const& context)
    {
        return graph::detail::actor_graph_access::wire(built, context);
    }

    auto register_external(
        graph::actor_graph_builder& builder, graph::data_reference const* input,
        bool output, std::size_t id_count)
    {
        return std::make_unique<graph::data_reference>(
            graph::detail::actor_graph_access::add_external(builder, input, output, id_count));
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
        std::shared_ptr<rapidsmpf::streaming::Channel> input,
        std::shared_ptr<rapidsmpf::streaming::Channel> output,
        std::vector<rapidsmpf::OpID> ids, graph::metadata_mode metadata_mode)
    {
        co_await graph::detail::bind_native_actor(
            std::move(factory),
            {std::move(context), std::move(input), std::move(output), ids, metadata_mode});
    }

    struct native_actor_spec {
        graph::actor_factory factory;
        std::size_t collective_id_count;
        bool takes_input;
        bool produces_output;
    };

    template <bool HasInput, bool HasOutput>
    auto erase_actor_spec(graph::actor_spec<HasInput, HasOutput> actor)
    {
        return std::make_unique<native_actor_spec>(
            std::move(actor.factory), actor.collective_id_count, HasInput, HasOutput);
    }

    auto scan_factory(std::vector<std::string> paths, std::vector<std::string> columns)
    {
        return erase_actor_spec(graph::parquet_scan(std::move(paths), std::move(columns)));
    }

    rapidsmpf::streaming::Actor bind_fanout(
        std::shared_ptr<rapidsmpf::streaming::Context> context,
        graph::detail::fanout_ports const& ports, graph::metadata_mode metadata_mode)
    {
        return graph::detail::bind_native_actor(graph::detail::make_bounded_fanout(ports.outputs),
            {std::move(context), ports.input, nullptr, {}, metadata_mode});
    }

    auto sink_factory(std::string directory, std::vector<std::string> names)
    {
        return erase_actor_spec(graph::parquet_directory_sink(std::move(directory), std::move(names)));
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
        cpp_actor_graph_builder&, const cpp_data_reference*, cpp_bool, size_t
    ) except +ex_handler
    cpp_graph_connections wire_graph(const cpp_actor_graph&, const cpp_Context&) except +ex_handler
    unique_ptr[cpp_actor_graph] freeze_graph(
        cpp_actor_graph_builder&, vector[int32_t], MetadataMode
    ) except +ex_handler
    cpp_Actor bind_factory(
        cpp_actor_factory, shared_ptr[cpp_Context], shared_ptr[cpp_Channel],
        shared_ptr[cpp_Channel], vector[int32_t], MetadataMode
    ) except +ex_handler
    cpp_Actor bind_fanout(shared_ptr[cpp_Context], const cpp_fanout_ports&, MetadataMode) except +ex_handler
    cdef cppclass native_actor_spec:
        cpp_actor_factory factory
        size_t collective_id_count
        cpp_bool takes_input
        cpp_bool produces_output

    unique_ptr[native_actor_spec] scan_factory(vector[string], vector[string]) except +ex_handler
    unique_ptr[native_actor_spec] sink_factory(string, vector[string]) except +ex_handler
    unique_ptr[native_actor_spec] sync_map_factory(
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


cdef class _NativeFactory:
    cdef unique_ptr[native_actor_spec] _spec

    def __call__(self, Context context not None, Channel ch_in, Channel ch_out, ids,
                 MetadataMode metadata_mode):
        cdef shared_ptr[cpp_Channel] input_handle
        cdef shared_ptr[cpp_Channel] output_handle
        cdef vector[int32_t] collective_ids = ids
        cdef const native_actor_spec* spec = self._spec.get()
        if spec == NULL or collective_ids.size() != spec.collective_id_count:
            raise ValueError("Collective IDs do not match the native actor specification")
        if (ch_in is not None) != spec.takes_input or (ch_out is not None) != spec.produces_output:
            raise ValueError("Channels do not match the native actor specification")
        require_default_device()
        if ch_in is not None:
            input_handle = ch_in._handle
        if ch_out is not None:
            output_handle = ch_out._handle
        return CppActor.from_handle(make_unique[cpp_Actor](bind_factory(
            spec.factory, context._handle, input_handle,
            output_handle, move(collective_ids), metadata_mode,
        )), owner=None)


def parquet_scan(paths, *, columns=()):
    """Read local Parquet files, one nonempty physical row group per chunk."""
    cdef _NativeFactory factory = _NativeFactory.__new__(_NativeFactory)
    factory._spec = scan_factory(
        [fsencode(path) for path in paths], [name.encode() for name in columns]
    )
    return factory


def parquet_directory_sink(directory, column_names):
    """Write each input chunk to a separate local Parquet file."""
    cdef _NativeFactory factory = _NativeFactory.__new__(_NativeFactory)
    factory._spec = sink_factory(
        fsencode(directory), [name.encode() for name in column_names]
    )
    return factory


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


cdef class _MapFactory:
    cdef object _bind
    cdef cpp_bool _has_metadata_policy

    def __cinit__(self, bind, preserve_metadata, transform_metadata):
        if transform_metadata is not None and (preserve_metadata or not callable(transform_metadata)):
            raise ValueError("Choose either preserve_metadata or a metadata transform")
        self._bind = bind
        self._has_metadata_policy = transform_metadata is not None or bool(preserve_metadata)

    cdef void _validate(self, bint has_input, bint has_output, bint has_ids, MetadataMode mode) except *:
        if not has_input or not has_output or has_ids:
            raise ValueError("Map needs an input, an output, and no collective IDs")
        if mode == MetadataMode.SINGLE_MESSAGE_FIRST and not self._has_metadata_policy:
            raise ValueError("Metadata-first map needs a metadata policy")

    def __call__(self, Context ctx not None, Channel ch_in, Channel ch_out, ids,
                 MetadataMode metadata_mode):
        self._validate(ch_in is not None, ch_out is not None, bool(ids), metadata_mode)
        return self._bind(ctx, ch_in, ch_out, ids, metadata_mode)


def map(evaluate, *, preserve_metadata=False, transform_metadata=None):
    """Apply an async evaluator to each chunk, keeping its sequence number.

    ``evaluate(context, chunk, input_metadata)`` receives the surrendered chunk
    handle and owns input reload and memory reservation. An output may forward
    the chunk or reuse its backing allocations. Claim spillable ownership only
    when spilling the output can release the memory it accounts for.

    For metadata-first graphs, explicitly preserve the initial metadata or
    supply ``transform_metadata(context, input_metadata)``.
    """
    if not callable(evaluate):
        raise TypeError("Map evaluator must be callable")

    def bind(ctx, ch_in, ch_out, ids, metadata_mode):
        return _map_chunks(ctx, ch_in, ch_out, evaluate, transform_metadata, metadata_mode)

    return _MapFactory(bind, preserve_metadata, transform_metadata)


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

    ``estimate_bytes(input_bytes)`` returns the extra device bytes the
    evaluator needs. The actor separately accounts for reloading the input.
    Metadata is received once and passed to the evaluator as read-only state.
    For metadata-first graphs, preserve it explicitly or supply a synchronous
    ``transform_metadata(context, input_metadata)``.
    """
    if not callable(evaluate) or not callable(estimate_bytes):
        raise TypeError("Map evaluator and memory estimate must be callable")

    def bind(Context ctx, ch_in, ch_out, ids, metadata_mode):
        cdef _SyncMap state = _SyncMap()
        state.context = ctx
        state.evaluate = evaluate
        state.estimate = estimate_bytes
        state.transform = transform_metadata
        cdef _NativeFactory factory = _NativeFactory.__new__(_NativeFactory)
        Py_INCREF(state)
        factory._spec = sync_map_factory(
            move(cpp_OwningWrapper(<void*><PyObject*>state, py_deleter)),
            _sync_evaluate, _sync_estimate, _sync_metadata,
        )
        return factory(ctx, ch_in, ch_out, ids, metadata_mode)

    return _MapFactory(bind, preserve_metadata, transform_metadata)


@define_actor()
async def _run_python_actor(context, actor, ch_in, ch_out):
    await actor
    if ch_out is not None:
        await ch_out.drain(context)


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
        if not self._handle:
            raise ValueError("Graph has already been instantiated")
        handle = move(self._handle)
        with nogil:
            wiring = wire_graph(handle.get()[0], context._handle.get()[0])
        bound = []
        try:
            for i, factory in enumerate(self._factories):
                ch_in = (
                    Channel.from_handle(wiring.actors[i].input)
                    if wiring.actors[i].input else None
                )
                ch_out = (
                    Channel.from_handle(wiring.actors[i].output)
                    if wiring.actors[i].output else None
                )
                actor = factory(
                    context, ch_in, ch_out, tuple(wiring.actors[i].collective_ids), self._metadata_mode
                )
                if not isinstance(actor, (CppActor, Coroutine)):
                    raise TypeError("Actor factory must return a coroutine or CppActor")
                bound.append((actor, ch_in, ch_out))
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
            else _run_python_actor(context, actor, ch_in, ch_out)
            for actor, ch_in, ch_out in bound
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
    """Build an experimental table graph with zero or one input per actor.

    Python factories receive ``(context, input, output, collective_ids, metadata_mode)``
    and return a coroutine or ``CppActor``. An absent port is passed as ``None``.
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

    def add(self, factory, DataReference input=None, *, output=None, size_t collective_id_count=0):
        """Register an actor and return its output reference, if it has one.

        Use ``collective_id_count`` for custom callables. Built-in factories declare
        their own input, output, and collective ID requirements.
        """
        cdef const cpp_data_reference* reference = NULL
        cdef const native_actor_spec* spec
        cdef cpp_bool has_output
        cdef DataReference result
        if not callable(factory):
            raise TypeError("Actor factory must be callable")
        if isinstance(factory, _MapFactory):
            (<_MapFactory>factory)._validate(
                input is not None, output is None or bool(output),
                collective_id_count != 0, self._metadata_mode,
            )
            output = True
        elif isinstance(factory, _NativeFactory):
            spec = (<_NativeFactory>factory)._spec.get()
            if spec == NULL:
                raise ValueError("Uninitialized native factory")
            if collective_id_count:
                raise ValueError("Native factories declare their own collective ID requirements")
            if (input is not None) != spec.takes_input:
                raise ValueError("Input does not match the native factory")
            if output is not None and bool(output) != spec.produces_output:
                raise ValueError("Output does not match the native factory")
            output = spec.produces_output
            collective_id_count = spec.collective_id_count
        elif output is None:
            output = True
        if input is not None:
            if not input._handle:
                raise ValueError("Uninitialized data reference")
            reference = input._handle.get()
        has_output = bool(output)
        result = DataReference.__new__(DataReference)
        result._handle = register_external(
            self._handle, reference, has_output, collective_id_count
        )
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
