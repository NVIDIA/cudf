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
from libcpp.set cimport set as cpp_set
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

from os import fsencode
from collections.abc import Coroutine

from cudf_streaming.channel_metadata cimport ChannelMetadata, cpp_ChannelMetadata
from cudf_streaming.table_chunk cimport TableChunk, cpp_TableChunk
from rapidsmpf.streaming.core.message import Message
from rapidsmpf.streaming.experimental.actor_graph cimport (
    MetadataMode as CMetadataMode,
    InputProgress as CInputProgress,
)
from rapidsmpf.streaming.experimental.actor_graph import (
    ActorGraphBuilder as _GraphBuilder, ActorSpec as _ActorSpec,
    MetadataMode, InputProgress,
)
from rapidsmpf.streaming.core.fanout import FanoutPolicy

cdef extern from "<cudf_streaming/detail/actor_graph_bindings.hpp>" nogil:
    cdef cppclass cpp_actor_requirements "cudf_streaming::experimental::actor_requirements":
        size_t collective_id_count
        cpp_set[CMetadataMode] metadata
        CInputProgress progress

    cdef cppclass cpp_actor_factory "cudf_streaming::experimental::actor_factory":
        pass

    void require_default_device "cudf_streaming::experimental::detail::require_default_device"() except +ex_handler

cdef extern from * nogil:
    """
    #include <cudf/utilities/error.hpp>
    #include <cudf_streaming/detail/actor_graph_bindings.hpp>
    #include <cudf_streaming/experimental/join_actors.hpp>
    #include <cudf_streaming/experimental/table_actors.hpp>

    namespace {
    namespace graph = cudf_streaming::experimental;

    rapidsmpf::streaming::Actor bind_factory(
        graph::actor_factory factory, std::shared_ptr<rapidsmpf::streaming::Context> context,
        std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> inputs,
        std::shared_ptr<rapidsmpf::streaming::Channel> output,
        std::vector<rapidsmpf::OpID> ids, graph::metadata_mode metadata_mode)
    {
        co_await factory(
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
        std::shared_ptr<rapidsmpf::streaming::Channel> input,
        std::vector<std::shared_ptr<rapidsmpf::streaming::Channel>> outputs,
        bool bounded, graph::metadata_mode metadata_mode)
    {
        return bind_factory(
            graph::detail::make_fanout(std::move(outputs), bounded),
            std::move(context), {std::move(input)}, nullptr, {}, metadata_mode);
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
    cpp_Actor bind_factory(
        cpp_actor_factory, shared_ptr[cpp_Context], vector[shared_ptr[cpp_Channel]],
        shared_ptr[cpp_Channel], vector[int32_t], CMetadataMode
    ) except +ex_handler
    cpp_Actor bind_fanout(
        shared_ptr[cpp_Context], shared_ptr[cpp_Channel], vector[shared_ptr[cpp_Channel]],
        cpp_bool, CMetadataMode,
    ) except +ex_handler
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


cdef class ActorIO:
    """Channels and execution resources supplied to an actor's coroutine."""

    cdef readonly Context context
    cdef readonly tuple inputs, outputs, collective_ids
    cdef readonly CMetadataMode metadata_mode

    def __init__(self, Context context not None, tuple inputs, tuple outputs,
                 tuple collective_ids, CMetadataMode metadata_mode):
        self.context = context
        self.inputs = inputs
        self.outputs = outputs
        self.collective_ids = collective_ids
        self.metadata_mode = metadata_mode

    @property
    def output(self):
        """Return the sole output, or None for a sink."""
        if len(self.outputs) > 1:
            raise ValueError("Actor has multiple output channels. Use outputs")
        return self.outputs[0] if self.outputs else None

    async def receive(self, size_t port=0):
        """Receive a sequence number and an owned chunk, or None at EOF."""
        message = await self.inputs[port].recv(self.context)
        if message is None:
            return None
        sequence = message.sequence_number
        return sequence, TableChunk.from_message(message, br=self.context.br())

    async def send(self, TableChunk chunk not None, *, sequence):
        """Transfer a chunk to the output. Return False if the consumer closed it."""
        if self.output is None:
            raise ValueError("Actor has no output channel")
        return await self.output.send(self.context, Message(sequence, chunk))


cdef CppActor _bind_native(io, cpp_actor_factory factory):
    cdef Context context = io.context
    cdef vector[shared_ptr[cpp_Channel]] inputs
    cdef shared_ptr[cpp_Channel] output_handle
    cdef Channel channel
    cdef Channel output = io.output
    cdef vector[int32_t] ids = io.collective_ids
    require_default_device()
    for channel in io.inputs:
        inputs.push_back(channel._handle)
    if output is not None:
        output_handle = output._handle
    return CppActor.from_handle(make_unique[cpp_Actor](bind_factory(
        move(factory), context._handle, move(inputs), output_handle, move(ids), io.metadata_mode,
    )), owner=None)


cdef class _NativeFactory:
    cdef native_actor_spec _spec

    def bind(self, io):
        return _bind_native(io, self._spec.factory)


cdef object _native_spec(native_actor_spec native):
    cdef _NativeFactory state = _NativeFactory.__new__(_NativeFactory)
    state._spec = move(native)
    return _ActorSpec(
        state.bind, inputs=state._spec.input_count,
        outputs=int(state._spec.produces_output),
        collective_id_count=state._spec.requirements.collective_id_count,
        metadata=state._spec.requirements.metadata,
        progress=state._spec.requirements.progress,
    )


def table_actor_spec(
    execute, *, inputs, outputs=1, collective_id_count=0,
    metadata=(MetadataMode.NO_MESSAGES,), progress=InputProgress.UNSPECIFIED,
):
    """Adapt a table coroutine to a RapidsMPF actor specification.

    The coroutine receives table-oriented ``ActorIO`` helpers. Use RapidsMPF's
    ``ActorSpec`` directly for actors that send and receive raw messages.
    """
    if not callable(execute):
        raise TypeError("Actor execute must be callable")

    def bind(io):
        return execute(ActorIO(
            io.context, io.inputs, io.outputs, io.collective_ids, io.metadata_mode,
        ))

    return _ActorSpec(
        bind, inputs=inputs, outputs=outputs, collective_id_count=collective_id_count,
        metadata=metadata, progress=progress,
    )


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
    if metadata_mode == MetadataMode.MESSAGE_BEFORE:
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


cdef object _map_metadata_policy(preserve_metadata, transform_metadata):
    if transform_metadata is not None and (preserve_metadata or not callable(transform_metadata)):
        raise ValueError("Choose either preserve_metadata or a metadata transform")
    return (
        frozenset({MetadataMode.NO_MESSAGES, MetadataMode.MESSAGE_BEFORE})
        if transform_metadata is not None or preserve_metadata
        else frozenset({MetadataMode.NO_MESSAGES})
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

    return table_actor_spec(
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

    return table_actor_spec(
        bind, inputs=1, progress=InputProgress.CHUNKWISE,
        metadata=_map_metadata_policy(preserve_metadata, transform_metadata),
    )


def table_fanout(io, policy, producer_index):
    """Bind table fanout with the graph's metadata protocol, without a builder."""
    cdef Context context = io.context
    cdef Channel input = io.inputs[0]
    cdef CMetadataMode metadata_mode = io.metadata_mode
    cdef vector[shared_ptr[cpp_Channel]] channels
    cdef Channel channel
    policy = FanoutPolicy(policy)
    for channel in io.outputs:
        channels.push_back(channel._handle)
    return CppActor.from_handle(make_unique[cpp_Actor](bind_fanout(
        context._handle, input._handle, move(channels),
        policy == FanoutPolicy.BOUNDED, metadata_mode,
    )), owner=None)


def ActorGraphBuilder(*, metadata_mode=MetadataMode.NO_MESSAGES):
    """Create a RapidsMPF builder configured for table metadata fanout."""
    return _GraphBuilder(metadata_mode=metadata_mode, fanout_factory=table_fanout)
