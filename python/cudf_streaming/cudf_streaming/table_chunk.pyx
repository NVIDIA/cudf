# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cpython.object cimport PyObject
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_New
from cython cimport no_gc_clear
from cython.operator cimport dereference as deref
from libc.stdint cimport int32_t, int64_t, uint64_t
from libcpp.memory cimport make_unique, unique_ptr
from libcpp.optional cimport optional
from libcpp.string cimport string
from libcpp.utility cimport move
from libcpp.vector cimport vector
from pylibcudf.libcudf.table.table_view cimport table_view as cpp_table_view
from pylibcudf.table cimport Table
from cudf_streaming.stream_ref cimport stream_ref

from rapidsmpf._detail.exception_handling cimport ex_handler
from rapidsmpf.memory.buffer_resource cimport BufferResource
from rapidsmpf.memory.memory_reservation cimport (MemoryReservation,
                                                  cpp_MemoryReservation)
from rapidsmpf.memory.packed_data cimport PackedData
from rapidsmpf.memory.reservation_events cimport ReservationContext
# Need the header include for inline C++ code
from rapidsmpf.owning_wrapper cimport cpp_OwningWrapper  # no-cython-lint
from rapidsmpf.streaming.chunks.utils cimport py_deleter
from rapidsmpf.streaming.core.context cimport Context
from rapidsmpf.streaming.core.message cimport Message, cpp_Message

from typing import Protocol

from pylibcudf.interop import ColumnMetadata
from rapidsmpf.memory.buffer import MemoryType as py_MemoryType
from rapidsmpf.streaming.core.memory_reserve_or_wait import reserve_memory


cdef extern from "<cudf_streaming/table_chunk.hpp>" nogil:
    cpp_Message cpp_to_message"cudf_streaming::to_message"\
        (uint64_t sequence_number, unique_ptr[cpp_TableChunk]) except +ex_handler


# The Arrow structs are opaque here, only libcudf_streaming reads them.
cdef extern from "<cudf/interop.hpp>" nogil:
    cdef struct ArrowSchema:
        pass

    cdef struct ArrowArray:
        pass

    cdef struct ArrowArrayStream:
        pass


cdef extern from "<cudf/interop.hpp>" nogil:
    cdef cppclass cpp_column_metadata "cudf::column_metadata":
        string name
        string timezone
        optional[int32_t] precision
        vector[cpp_column_metadata] children_meta


cdef extern from "<cudf_streaming/table_chunk.hpp>" nogil:
    cdef cppclass cpp_arrow_host_table "cudf_streaming::arrow_host_table":
        pass
    void cpp_delete_arrow_schema \
        "cudf_streaming::arrow_host_table::delete_schema"(ArrowSchema*) noexcept
    void cpp_delete_arrow_array \
        "cudf_streaming::arrow_host_table::delete_array"(ArrowArray*) noexcept


cdef extern from * nogil:
    """
    #include <cudf/interop.hpp>

    #include <cudf_streaming/table_chunk.hpp>

    #include <memory>
    #include <vector>

    namespace cudf_streaming {
    struct python_table_chunk_access {
        static std::unique_ptr<table_chunk> create(
            cudf::table_view view,
            cuda::stream_ref stream,
            PyObject *owner,
            void(*py_deleter)(void *),
            bool exclusive_view
        ) {
            Py_INCREF(owner);
            rapidsmpf::OwningWrapper backing(owner, py_deleter);
            auto chunk = std::make_unique<table_chunk>(
                view,
                stream,
                std::move(backing),
                exclusive_view ? table_chunk::exclusive_view::YES :
                                 table_chunk::exclusive_view::NO
            );
            chunk->has_python_table_owner_ = true;
            return chunk;
        }

        static PyObject* owner(table_chunk const& chunk) noexcept
        {
            if (!chunk.has_python_table_owner_ || !chunk.is_spillable_) {
                return nullptr;
            }
            return static_cast<PyObject*>(chunk.owner_.get());
        }
    };
    }  // namespace cudf_streaming

    namespace {
    using cudf_streaming::arrow_host_table;

    arrow_host_table* arrow_host_table_from_stream(ArrowArrayStream* input) {
      return new arrow_host_table(arrow_host_table::from_stream(input));
    }

    arrow_host_table* arrow_host_table_from_array(ArrowSchema* schema, ArrowArray* array) {
      return new arrow_host_table(arrow_host_table::from_array(schema, array));
    }

    void delete_arrow_host_table(arrow_host_table* input) { delete input; }

    std::size_t cpp_table_from_arrow_cost(arrow_host_table const* input) {
      return cudf_streaming::table_chunk::from_arrow_host_cost(*input);
    }

    std::unique_ptr<cudf_streaming::table_chunk>
    cpp_release_table_chunk_from_message(
        rapidsmpf::streaming::Message &&msg
    ) {
        return std::make_unique<cudf_streaming::table_chunk>(
            msg.release<cudf_streaming::table_chunk>()
        );
    }

    std::unique_ptr<cudf_streaming::table_chunk> cpp_table_make_available(
        std::unique_ptr<cudf_streaming::table_chunk> &&table,
        rapidsmpf::MemoryReservation* reservation
    ) {
        return std::make_unique<cudf_streaming::table_chunk>(
            table->make_available(*reservation)
        );
    }

    std::unique_ptr<cudf_streaming::table_chunk> cpp_table_from_arrow(
        arrow_host_table const* input,
        cuda::stream_ref stream,
        rapidsmpf::MemoryReservation* reservation
    ) {
        return std::make_unique<cudf_streaming::table_chunk>(
            cudf_streaming::table_chunk::from_arrow_host(*input, stream, *reservation)
        );
    }

    // Convert to Arrow host data, returning a schema and an array allocated with new,
    // which `arrow_host_table::delete_schema` and `delete_array` release and delete.
    void cpp_table_to_arrow(
        cudf_streaming::table_chunk const* chunk,
        std::vector<cudf::column_metadata> const& metadata,
        rapidsmpf::MemoryReservation* reservation,
        ArrowSchema** schema,
        ArrowArray** array
    ) {
        auto [out_schema, out_array] = chunk->to_arrow_host(metadata, *reservation).release();
        *schema = out_schema;
        *array = out_array;
    }

    std::unique_ptr<cudf_streaming::table_chunk> cpp_table_copy(
        std::unique_ptr<cudf_streaming::table_chunk> const& table,
        rapidsmpf::MemoryReservation* reservation
    ) {
        return std::make_unique<cudf_streaming::table_chunk>(
            table->copy(*reservation)
        );
    }
    }  // namespace
    """
    cpp_arrow_host_table* arrow_host_table_from_stream(
        ArrowArrayStream*
    ) except +ex_handler
    cpp_arrow_host_table* arrow_host_table_from_array(
        ArrowSchema*, ArrowArray*
    ) except +ex_handler
    void delete_arrow_host_table(cpp_arrow_host_table*) noexcept
    size_t cpp_table_from_arrow_cost(const cpp_arrow_host_table*) except +ex_handler
    unique_ptr[cpp_TableChunk] cpp_table_from_arrow(
        const cpp_arrow_host_table*,
        stream_ref,
        cpp_MemoryReservation*,
    ) except +ex_handler
    void cpp_table_to_arrow(
        const cpp_TableChunk*,
        const vector[cpp_column_metadata]&,
        cpp_MemoryReservation*,
        ArrowSchema**,
        ArrowArray**,
    ) except +ex_handler
    unique_ptr[cpp_TableChunk] cpp_release_table_chunk_from_message(
        cpp_Message
    ) except +ex_handler
    unique_ptr[cpp_TableChunk] cpp_from_table_view_with_owner\
        "cudf_streaming::python_table_chunk_access::create"(...) except +ex_handler
    PyObject* cpp_python_table_owner"cudf_streaming::python_table_chunk_access::owner"(const cpp_TableChunk&) noexcept
    unique_ptr[cpp_TableChunk] cpp_table_make_available(
        unique_ptr[cpp_TableChunk], cpp_MemoryReservation*
    ) except +ex_handler
    unique_ptr[cpp_TableChunk] cpp_table_copy(
        unique_ptr[cpp_TableChunk], cpp_MemoryReservation*
    ) except +ex_handler


class ArrowArrayExportable(Protocol):
    """An object implementing ``__arrow_c_array__`` of the Arrow PyCapsule
    interface, such as a ``pyarrow.RecordBatch``."""

    def __arrow_c_array__(self, requested_schema=None):
        ...


class ArrowStreamExportable(Protocol):
    """An object implementing ``__arrow_c_stream__`` of the Arrow PyCapsule
    interface, such as a ``pyarrow.Table`` or a ``polars.DataFrame``."""

    def __arrow_c_stream__(self, requested_schema=None):
        ...


cdef class ArrowHostArray:
    """
    Arrow host data to pack into a TableChunk with :meth:`TableChunk.from_arrow`.

    An Arrow stream can be read only once, so the data is imported once and
    held, for :meth:`TableChunk.from_arrow_cost` to give the size to reserve
    and :meth:`TableChunk.from_arrow` to pack it.

    Parameters
    ----------
    obj
        An object implementing ``__arrow_c_stream__``, such as a
        ``pyarrow.Table`` or a ``polars.DataFrame``, or ``__arrow_c_array__``,
        such as a ``pyarrow.RecordBatch``. Its type must be a struct, with one
        child per column. The validity of the struct itself is ignored. A
        stream must have at most one batch, for example a ``pyarrow.Table``
        with one chunk.

    Raises
    ------
    ValueError
        If the stream has more than one batch, or if the ArrowHostArray is
        already initialized.
    TypeError
        If ``obj`` implements neither ``__arrow_c_stream__`` nor
        ``__arrow_c_array__``.
    RuntimeError
        If ``obj`` fails to produce its schema or a batch.
    """
    cdef cpp_arrow_host_table* c_obj

    def __cinit__(self):
        self.c_obj = NULL

    def __dealloc__(self):
        if self.c_obj != NULL:
            with nogil:
                delete_arrow_host_table(self.c_obj)

    def __init__(self, obj):
        cdef ArrowArrayStream* c_stream
        cdef ArrowSchema* c_schema
        cdef ArrowArray* c_array
        if self.c_obj != NULL:
            raise ValueError("The ArrowHostArray is already initialized")
        if hasattr(obj, "__arrow_c_stream__"):
            capsule = obj.__arrow_c_stream__()
            c_stream = <ArrowArrayStream*>PyCapsule_GetPointer(
                capsule, "arrow_array_stream"
            )
            with nogil:
                self.c_obj = arrow_host_table_from_stream(c_stream)
        elif hasattr(obj, "__arrow_c_array__"):
            schema, array = obj.__arrow_c_array__()
            c_schema = <ArrowSchema*>PyCapsule_GetPointer(schema, "arrow_schema")
            c_array = <ArrowArray*>PyCapsule_GetPointer(array, "arrow_array")
            with nogil:
                self.c_obj = arrow_host_table_from_array(c_schema, c_array)
        else:
            raise TypeError(
                f"Object of type {type(obj)} implements neither "
                "__arrow_c_stream__ nor __arrow_c_array__"
            )


cdef void _delete_schema_capsule(object capsule) noexcept:
    """Release and delete the ArrowSchema of a PyCapsule."""
    cpp_delete_arrow_schema(
        <ArrowSchema*>PyCapsule_GetPointer(capsule, "arrow_schema")
    )


cdef void _delete_array_capsule(object capsule) noexcept:
    """Release and delete the ArrowArray of a PyCapsule."""
    cpp_delete_arrow_array(<ArrowArray*>PyCapsule_GetPointer(capsule, "arrow_array"))


cdef cpp_column_metadata _to_cpp_column_metadata(meta):
    """Convert a ``ColumnMetadata`` or a column name to ``cudf::column_metadata``."""
    cdef cpp_column_metadata ret
    if isinstance(meta, str):
        meta = ColumnMetadata(meta)
    ret.name = meta.name.encode()
    ret.timezone = meta.timezone.encode()
    if meta.precision is not None:
        ret.precision = <int32_t>meta.precision
    for child in meta.children_meta:
        ret.children_meta.push_back(_to_cpp_column_metadata(child))
    return ret


cdef class _ArrowHostData:
    """Arrow host data of a TableChunk, exported once through the Arrow
    PyCapsule interface."""
    cdef object _schema
    cdef object _array

    def __arrow_c_array__(self, requested_schema=None):
        # Schema requests are best effort in the Arrow PyCapsule interface, so the
        # data is exported as is
        if self._array is None:
            raise RuntimeError("The Arrow data has already been exported")
        result = (self._schema, self._array)
        self._schema = None
        self._array = None
        return result


@no_gc_clear
cdef class TableChunk:
    """
    A unit of table data in a streaming pipeline.

    Represents either an unpacked pylibcudf table, a packed (serialized) table,
    or `rapidsmpf.memory.packed_data.PackedData`.

    A TableChunk may be initially unavailable (e.g., if the data is packed or
    spilled), and can be made available (i.e., materialized to device memory)
    on demand.

    Use the factory functions `from_pylibcudf_table` and `from_message` to
    create a new table chunk.
    """
    def __init__(self):
        raise ValueError("use the `from_*` factory functions")

    def __dealloc__(self):
        with nogil:
            self._handle.reset()

    @staticmethod
    cdef TableChunk from_handle(
        unique_ptr[cpp_TableChunk] handle, BufferResource br,
    ):
        """
        Construct a TableChunk from an existing C++ handle.

        Parameters
        ----------
        handle
            A unique pointer to a C++ TableChunk.
        br
            A BufferResource to keep alive.

        Returns
        -------
        A new TableChunk wrapping the given handle.
        """
        cdef TableChunk ret = TableChunk.__new__(TableChunk)
        ret._handle = move(handle)
        ret._br = br
        return ret

    @staticmethod
    def from_pylibcudf_table(
        Table table not None,
        Stream stream not None,
        *,
        bool_t exclusive_view,
        BufferResource br not None,
    ):
        """
        Construct a TableChunk from a pylibcudf Table.

        Parameters
        ----------
        table
            A pylibcudf Table to wrap as a TableChunk.
        stream
            The CUDA stream on which this chunk was created.
        exclusive_view
            Indicates that this TableChunk has exclusive ownership semantics for the
            underlying table view.

            When ``True``, the following guarantees must hold:
              - The table owns every backing allocation, directly or through
                a chain of surrendered owners.
              - No independent reference can keep the accounted device memory
                alive when the chunk is released or spilled.

            These guarantees allow the TableChunk to be spillable and ensure that
            when the owner is destroyed, the underlying device memory is correctly
            freed.

        Returns
        -------
        A new TableChunk wrapping the given pylibcudf Table.

        Notes
        -----
        The returned TableChunk maintains a reference to ``table`` to ensure
        its underlying buffers remain valid for the lifetime of the chunk.
        This reference is managed by the underlying C++ object, so it
        persists even when the chunk is transferred through Channels.

        """
        cdef stream_ref _stream = stream.view()
        cdef cpp_table_view view = table.view()
        return TableChunk.from_handle(
            cpp_from_table_view_with_owner(
                view,
                _stream,
                <PyObject *>table,
                py_deleter,
                exclusive_view,
            ),
            br,
        )

    @staticmethod
    def from_packed_data(PackedData pd not None, BufferResource br not None):
        """
        Construct a TableChunk from packed data.

        Parameters
        ----------
        pd
            The PackedData object

        Returns
        -------
        A new TableChunk owning the packed data.

        Notes
        -----
        This takes ownership of the data in the PackedData object, which is left empty.
        """
        return TableChunk.from_handle(make_unique[cpp_TableChunk](move(pd.c_obj)), br)

    @staticmethod
    def from_arrow(
        obj,
        Stream stream not None,
        *,
        MemoryReservation reservation not None,
        BufferResource br not None,
    ):
        """
        Construct a TableChunk from Arrow host data, packed into host memory.

        The data of ``obj`` is packed into a buffer allocated from
        ``reservation``, without using the device. The new chunk holds
        packed data in host memory, like a chunk spilled to host memory, so it
        is unavailable until it is made available.

        Parameters
        ----------
        obj
            An :class:`ArrowHostArray`, or an object implementing
            ``__arrow_c_stream__`` or ``__arrow_c_array__``, such as a
            ``polars.DataFrame`` or a ``pyarrow.Table``. A stream must have at
            most one batch. Pass an ``ArrowHostArray`` to compute the size to
            reserve with :meth:`from_arrow_cost` first. A stream is consumed
            even if the call fails, so pass an ``ArrowHostArray`` to retry
            with a larger reservation.
        stream
            The CUDA stream to associate with the new chunk.
        reservation
            Host or pinned host memory reservation of at least
            :meth:`from_arrow_cost` bytes.
        br
            The buffer resource to keep alive with the chunk.

        Returns
        -------
        A new, unavailable TableChunk.

        Raises
        ------
        ValueError
            If ``reservation`` is not for host or pinned host memory, if the
            stream of ``obj`` has more than one batch, or if the data is not a
            struct, is invalid or has a type that cannot be packed.
        RuntimeError
            If ``obj`` fails to produce its schema or a batch.
        OverflowError
            If the data exceeds the row or size limits of cudf.
        ReservationError
            If ``reservation`` is too small.
        """
        cdef ArrowHostArray host = (
            obj if isinstance(obj, ArrowHostArray) else ArrowHostArray(obj)
        )
        if host.c_obj == NULL:
            raise ValueError("The ArrowHostArray is not initialized")
        cdef const cpp_arrow_host_table* c_host = host.c_obj
        cdef stream_ref _stream = stream.view()
        cdef cpp_MemoryReservation* res = reservation._handle.get()
        cdef unique_ptr[cpp_TableChunk] ret
        with nogil:
            ret = cpp_table_from_arrow(c_host, _stream, res)
        return TableChunk.from_handle(move(ret), br)

    @staticmethod
    def from_arrow_cost(ArrowHostArray host not None):
        """
        Return the host memory :meth:`from_arrow` reserves for the packed data.

        Parameters
        ----------
        host
            The Arrow host data to pack.

        Returns
        -------
        The cost in bytes.

        Raises
        ------
        ValueError
            If ``host`` is not initialized, or if the data is not a struct, is
            invalid or has a type that cannot be packed.
        OverflowError
            If the data exceeds the row or size limits of cudf.
        """
        if host.c_obj == NULL:
            raise ValueError("The ArrowHostArray is not initialized")
        cdef const cpp_arrow_host_table* c_host = host.c_obj
        cdef size_t ret
        with nogil:
            ret = cpp_table_from_arrow_cost(c_host)
        return ret

    @staticmethod
    def from_message(Message message not None, BufferResource br not None):
        """
        Construct a TableChunk by consuming a Message.

        Parameters
        ----------
        message
            Message containing a TableChunk. The message is released and is empty
            after this call.

        Returns
        -------
        A new TableChunk extracted from the given message.
        """
        return TableChunk.from_handle(
            cpp_release_table_chunk_from_message(move(message._handle)),
            br,
        )

    def into_message(self, uint64_t sequence_number, Message message not None):
        """
        Move this TableChunk into an empty Message.

        This method is not typically called directly. Instead, it is invoked by
        `Message.__init__()` when creating a new Message with this TableChunk as
        its payload.

        Parameters
        ----------
        sequence_number
            Ordering identifier for the message.
        message
            Message object that will take ownership of this TableChunk.

        Raises
        ------
        ValueError
            If the provided message is not empty.

        Warnings
        --------
        The original table chunk is released and must not be used after this call.
        """
        if not message.empty():
            raise ValueError("cannot move into a non-empty message")
        message._handle = cpp_to_message(
            sequence_number, move(self.release_handle())
        )

    cdef const cpp_TableChunk* handle_ptr(self):
        """
        Return a pointer to the underlying C++ TableChunk.

        Returns
        -------
        Raw pointer to the underlying C++ object.

        Raises
        ------
        ValueError
            If the TableChunk is uninitialized.
        """
        if not self._handle:
            raise ValueError("TableChunk is uninitialized, has it been released?")
        return self._handle.get()

    cdef unique_ptr[cpp_TableChunk] release_handle(self):
        """
        Release ownership of the underlying C++ TableChunk.

        After this call, the current object is in a moved-from state and
        must not be accessed.

        Returns
        -------
        Unique pointer to the underlying C++ object.

        Raises
        ------
        ValueError
            If the TableChunk is uninitialized.
        """
        if not self._handle:
            raise ValueError("TableChunk is uninitialized, has it been released?")
        return move(self._handle)

    @property
    def stream(self):
        """
        Return the CUDA stream on which this chunk was created.

        Returns
        -------
        Stream
            The CUDA stream.
        """
        return Stream._from_cudaStream_t(
            deref(self.handle_ptr()).stream().get()
        )

    def data_alloc_size(self, mem_type=None):
        """
        Number of bytes allocated for the data in the specified memory type.

        Parameters
        ----------
        mem_type
            The memory type to query. If None, returns the total size across
            all memory types.

        Returns
        -------
        Number of bytes allocated.
        """
        if mem_type is None:
            return sum(self.data_alloc_size(m) for m in py_MemoryType)
        return deref(self.handle_ptr()).data_alloc_size(mem_type)

    @staticmethod
    def is_available(TableChunk chunk not None):
        """
        Indicates whether the table data of a chunk is fully available in
        device memory.

        Type checkers narrow ``chunk`` to ``AvailableTableChunk`` when this
        returns true.

        Parameters
        ----------
        chunk
            The table chunk to check.

        Returns
        -------
        True if the table is already available; otherwise, False.
        """
        return deref(chunk.handle_ptr()).is_available()

    def make_available_cost(self):
        """
        Return the estimated cost (in bytes) of making the table available.

        Currently, only device memory usage is accounted for in this estimate.

        Returns
        -------
        The estimated cost in bytes.
        """
        return deref(self.handle_ptr()).make_available_cost()

    def make_available(self, MemoryReservation reservation not None):
        """
        Move this table chunk into a new one with its data made available.

        As part of the move, a copy or unpack operation may be performed,
        using the associated CUDA stream for execution.

        Parameters
        ----------
        reservation
            Memory reservation used for allocations, if making data available
            is needed.

        Returns
        -------
        A new table chunk with its data available on device.

        Warnings
        --------
        The original table chunk is released and must not be used after this call.
        """
        cdef cpp_MemoryReservation* res = reservation._handle.get()
        cdef unique_ptr[cpp_TableChunk] handle = self.release_handle()
        cdef unique_ptr[cpp_TableChunk] ret
        with nogil:
            ret = cpp_table_make_available(move(handle), res)
        return TableChunk.from_handle(move(ret), self._br)

    async def make_available_or_wait(
        self,
        Context ctx not None,
        *,
        int64_t net_memory_delta,
        ReservationContext reservation_context=None,
    ):
        """
        Move this table chunk into a new one with its data made available.

        This is an asynchronous variant of :meth:`make_available`. The coroutine may
        suspend if the required device memory is not immediately available and
        resumes once a memory reservation has been granted or an error condition is
        reached.

        Parameters
        ----------
        ctx
            Streaming context used to access the memory reservation mechanism.
        net_memory_delta
            Estimated change in memory usage after the reservation is granted and
            all work using the returned table chunk has completed.
        reservation_context
            Opaque telemetry context attached to the memory reservation request.

        Returns
        -------
        A new table chunk with its data available on device.

        Raises
        ------
        RuntimeError
            If shutdown occurs before the reservation can be processed.
        OverflowError
            If no progress is possible within the timeout and overbooking is
            disabled.

        Warnings
        --------
        The original table chunk is released and must not be used after this call.
        """
        return self.make_available(
            await reserve_memory(
                ctx,
                self.make_available_cost(),
                net_memory_delta=net_memory_delta,
                reservation_context=reservation_context,
            )
        )

    def make_available_and_spill(
        self,
        BufferResource br not None,
        *,
        allow_overbooking,
        ReservationContext reservation_context=None,
    ):
        """
        Make this table chunk available on device, spilling other data if necessary.

        Ensures that the data backing this table chunk is made available in device
        memory. If there is insufficient free memory to complete the operation, the
        buffer resource may spill other data until enough space has been freed.

        Parameters
        ----------
        br
            Buffer resource used for allocations and spill management.
        allow_overbooking
            Whether the memory reservation may temporarily exceed the current
            allocation limit.
        reservation_context
            Opaque telemetry context attached to the memory reservation request.

        Returns
        -------
        A new table chunk with its data made available on device.

        Raises
        ------
        ReservationError
            If the allocation or spilling process fails to free enough memory.

        Warnings
        --------
        The original table chunk is released and must not be used after this call.

        Examples
        --------
        >>> # Make the data of an existing chunk available on device
        >>> chunk = chunk.make_available_and_spill(br, allow_overbooking=False)
        >>> chunk.table_view()
        """

        cdef MemoryReservation res = br.reserve_device_memory_and_spill(
            self.make_available_cost(),
            allow_overbooking=allow_overbooking,
            reservation_context=reservation_context,
        )
        return self.make_available(res)

    def table_view(self):
        """
        Returns a view of the underlying pylibcudf table.

        The table must be available in device memory.

        Returns
        -------
        A view of the underlying table. The view holds a reference to this
        `TableChunk` to ensure it remains alive.

        Raises
        ------
        ValueError
            If ``TableChunk.is_available(self) is False``.
        """
        cdef const cpp_TableChunk* handle = self.handle_ptr()
        cdef cpp_table_view ret
        with nogil:
            ret = deref(handle).table_view()
        return Table.from_table_view_of_arbitrary(ret, owner=self, stream=self.stream)

    def _consumable_table(self):
        """Return the original Python table when the input can be surrendered."""
        cdef PyObject* owner = cpp_python_table_owner(deref(self.handle_ptr()))
        return None if owner == NULL else <object>owner

    def release(self):
        """
        Release the table chunk and the data it owns.

        Device memory the chunk owns is freed. Data the chunk shares with other
        owners, such as a pylibcudf Table that is still referenced, stays alive.

        Raises
        ------
        ValueError
            If the table chunk has already been released.

        Warnings
        --------
        The table chunk and any table returned by :meth:`table_view` must not be
        used after this call. Methods of a released table chunk raise
        ``ValueError``, but a table returned by :meth:`table_view` before the
        release refers to freed memory.
        """
        cdef unique_ptr[cpp_TableChunk] handle = self.release_handle()
        with nogil:
            handle.reset()

    def to_arrow_host_cost(self):
        """
        Return the host memory :meth:`to_arrow` reserves to read packed data from disk.

        Zero unless the packed data is on disk. Does not include the memory of
        the Arrow arrays.

        Returns
        -------
        The cost in bytes.
        """
        return deref(self.handle_ptr()).to_arrow_host_cost()

    def to_arrow(self, *, column_metadata, MemoryReservation reservation not None):
        """
        Copy the table to Arrow host data.

        Packed data in host memory is converted on the host, without device
        memory. An available table is copied from the device. Packed data on
        disk is first read into host memory from ``reservation``.

        The chunk is left unchanged.

        Parameters
        ----------
        column_metadata
            Names and other metadata of the columns, as a list of
            ``ColumnMetadata`` or ``str`` with one entry per column, as for
            :meth:`pylibcudf.Table.to_arrow`. A ``str`` gives only the name,
            so a timestamp column needs ``ColumnMetadata`` to keep its time
            zone, and a struct column needs it for the names of its fields.
        reservation
            Host memory reservation of at least :meth:`to_arrow_host_cost`
            bytes.

        Returns
        -------
        An object implementing ``__arrow_c_array__``, which returns a struct
        array with one child per column. It can be exported once, for example
        with ``polars.DataFrame(result)`` or ``pyarrow.table(result)``.

        Raises
        ------
        ValueError
            If the packed data is on disk and ``reservation`` is not for host
            or pinned host memory, or if the packed data is compressed.
        RuntimeError
            If ``column_metadata`` does not have one entry per column.
        ReservationError
            If ``reservation`` is too small.
        """
        cdef vector[cpp_column_metadata] c_metadata
        for meta in column_metadata:
            c_metadata.push_back(_to_cpp_column_metadata(meta))
        cdef cpp_MemoryReservation* res = reservation._handle.get()
        cdef const cpp_TableChunk* handle = self.handle_ptr()
        cdef ArrowSchema* schema
        cdef ArrowArray* array
        with nogil:
            cpp_table_to_arrow(handle, c_metadata, res, &schema, &array)
        cdef _ArrowHostData result
        try:
            schema_capsule = PyCapsule_New(
                <void*>schema, "arrow_schema", _delete_schema_capsule
            )
        except BaseException:
            cpp_delete_arrow_schema(schema)
            cpp_delete_arrow_array(array)
            raise
        try:
            array_capsule = PyCapsule_New(
                <void*>array, "arrow_array", _delete_array_capsule
            )
        except BaseException:
            cpp_delete_arrow_array(array)
            raise
        result = _ArrowHostData.__new__(_ArrowHostData)
        result._schema = schema_capsule
        result._array = array_capsule
        return result

    def is_spillable(self):
        """
        Indicates whether this chunk can be spilled.

        A chunk is considered spillable if it was created from one of the following:
          - A message (via ``.from_message()``).
          - An exclusive pylibcudf table (via
            ``.from_pylibcudf_table(..., exclusive_view=True)``).

        Both of these creation paths imply device-owning semantics, meaning the
        TableChunk owns its underlying memory and can safely be spilled to host memory.

        Returns
        -------
        True if the table chunk can be spilled, otherwise, False.
        """
        return deref(self.handle_ptr()).is_spillable()

    def copy(self, MemoryReservation reservation not None):
        """
        Create a deep copy of this table chunk.

        All buffers are allocated for the new table chunk using the provided
        memory reservation, which also determines the target memory type of
        the copy.

        Parameters
        ----------
        reservation
            Memory reservation to consume for allocating the buffers of the
            new table chunk.

        Returns
        -------
        TableChunk
            A new table chunk containing a deep copy of this chunk's data and
            metadata.
        """
        cdef unique_ptr[cpp_TableChunk] ret
        cdef cpp_MemoryReservation* res = reservation._handle.get()
        self.handle_ptr()  # Raises if the chunk has been released.
        with nogil:
            ret = cpp_table_copy(self._handle, res)
        return TableChunk.from_handle(move(ret), self._br)

    def into_packed_data_cost(self):
        """
        Return the device memory :meth:`into_packed_data` allocates.

        Zero when the data is already in packed form, since it is then moved out
        rather than serialized.

        Returns
        -------
        The cost in bytes.
        """
        return deref(self.handle_ptr()).into_packed_data_cost()

    def into_packed_data(self, MemoryReservation reservation not None):
        """
        Convert this table chunk to a PackedData, avoiding unnecessary copies.

        If the chunk's data is already in packed form (e.g., it arrived over the
        network or was constructed from a :class:`PackedData`), the packed data is
        moved out directly with no copy. Otherwise the table is serialized via
        ``cudf.pack()``, taking :meth:`into_packed_data_cost` bytes from
        ``reservation``.

        Parameters
        ----------
        reservation
            Device memory reservation covering the pack.

        Returns
        -------
        PackedData
            The resulting packed data.

        Raises
        ------
        ValueError
            If the data is not already packed and the table is not available
            (i.e., ``TableChunk.is_available(self) == False``).
        ReservationError
            If ``reservation`` is smaller than :meth:`into_packed_data_cost`.

        Warnings
        --------
        The original table chunk is released and must not be used after this call.
        """
        cdef unique_ptr[cpp_PackedData] result
        cdef cpp_MemoryReservation* res = reservation._handle.get()
        cdef unique_ptr[cpp_TableChunk] handle = self.release_handle()
        with nogil:
            result = move(deref(handle)).into_packed_data(deref(res))
        return PackedData.from_librapidsmpf(move(result), reservation.br)

    @property
    def shape(self):
        """Return the shape of the table in this TableChunk.

        Returns
        -------
        Tuple of shape ``(num_rows, num_columns)```.
        """
        return deref(self.handle_ptr()).shape()


async def make_table_chunks_available_or_wait(
    Context ctx not None,
    chunks,
    *,
    size_t reserve_extra,
    int64_t net_memory_delta,
    allow_overbooking=None,
    ReservationContext reservation_context=None,
):
    """
    Make one or more table chunks available, waiting on a memory reservation if needed.

    This helper combines :meth:`TableChunk.make_available` with :func:`reserve_memory`.
    It computes the device-memory cost of making the provided table chunks available,
    reserves that amount (plus ``reserve_extra``), and then returns new table chunks
    whose data are available on device.

    The coroutine may suspend if the required device memory is not immediately
    available and resumes once a memory reservation has been granted or an error
    condition is reached. The behavior when the progress timeout expires depends
    on whether overbooking is allowed.

    Parameters
    ----------
    ctx
        Streaming context used to access the memory reservation mechanism.
    chunks
        A table chunk or an iterable of table chunks to make available on device.
    reserve_extra
        Additional bytes to include in the reservation beyond the aggregated
        availability cost of ``chunks``.
    net_memory_delta
        Estimated change in memory usage after the reservation is granted and all
        work using the returned table chunks has completed. This value is used as
        a heuristic to prioritize eligible requests.
    allow_overbooking
        Whether to allow overbooking if no progress is possible.
          - If ``True``, the reservation may overbook memory when no further
            progress can be made. If ``False``, the call fails when no progress
            is possible.
          - If ``None``, the behavior is determined by the configuration option
            ``"allow_overbooking_by_default"``, which is read via ``ctx.options()``.
    reservation_context
        Opaque telemetry context attached to the memory reservation request.

    Returns
    -------
    A tuple containing:
      - If a chunk is provided: the new table chunk with its data available on device.
      - If multiple chunks are provided: a list of new table chunks with their data
        available on device.
      - The memory reservation used with a remaining size of @p reserve_extra.

    Raises
    ------
    RuntimeError
        If shutdown occurs before the reservation can be processed.
    OverflowError
        If no progress is possible within the timeout and overbooking is disabled.

    Warnings
    --------
    The original table chunks are released and must not be used after this call.
    """
    # Handle both single chunk and iterable of chunks
    input_chunks = chunks
    if isinstance(input_chunks, TableChunk):
        chunks = (input_chunks,)

    size = sum(chunk.make_available_cost() for chunk in chunks)
    res = await reserve_memory(
        ctx,
        size + reserve_extra,
        net_memory_delta=net_memory_delta,
        mem_type=MemoryType.DEVICE,
        allow_overbooking=allow_overbooking,
        reservation_context=reservation_context,
    )
    available_chunks = [chunk.make_available(res) for chunk in chunks]
    if isinstance(input_chunks, TableChunk):
        return available_chunks[0], res
    else:
        return available_chunks, res
