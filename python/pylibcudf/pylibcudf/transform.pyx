# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython.operator cimport dereference

from libcpp.memory cimport make_unique, unique_ptr
from libcpp.optional cimport optional
from libcpp.span cimport span
from libcpp.string cimport string
from libcpp.string_view cimport string_view
from libc.stdint cimport int8_t, int64_t, uint8_t, uintptr_t
from cpython.bytes cimport PyBytes_AsString
from libcpp.vector cimport vector
from libcpp.utility cimport move, pair

from pylibcudf.libcudf cimport transform as cpp_transform
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.table.table cimport table
from pylibcudf.libcudf.table.table_view cimport table_view
from pylibcudf.libcudf.types cimport (
    bitmask_type,
    size_type,
    type_id,
)

from rmm.pylibrmm.stream cimport Stream
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource

from .column cimport Column
from .expressions cimport Expression
from .gpumemoryview cimport gpumemoryview, _from_cuda_device_buffer
from pylibcudf.libcudf.utilities.device_buffer cimport device_buffer
from .types cimport DataType, null_aware, output_nullability
from .utils cimport _get_stream, _get_memory_resource
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .types import OutputNullability

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from cuda.bindings.cyruntime cimport cudaStream_t

ctypedef cpp_transform.const_uint8_t const_uint8_t
ctypedef const cpp_transform.transform_input const_transform_input
ctypedef const cpp_transform.transform_output const_transform_output

__all__ = [
    "bools_to_mask",
    "column_nans_to_nulls",
    "compute_column",
    "compute_column_jit",
    "encode",
    "mask_to_bools",
    "one_hot_encode",
    "transform",
]


cpdef Column column_nans_to_nulls(
    Column input,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Create a column with nans converted to nulls.

    For details, see :cpp:func:`column_nans_to_nulls`.

    Parameters
    ----------
    input : Column
        Column to convert nans to nulls.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        New column with nans converted to nulls.
    """
    cdef unique_ptr[column] c_result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        c_result = cpp_transform.column_nans_to_nulls(
            c_input, _cs, mr.get_mr()
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cpdef Column compute_column(
    Table input, Expression expr, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """Create a column by evaluating an expression on a table.

    For details see :cpp:func:`compute_column`.

    Parameters
    ----------
    input : Table
        Table used for expression evaluation
    expr : Expression
        Expression to evaluate
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column of the evaluated expression
    """
    cdef unique_ptr[column] c_result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef table_view c_input = input.view()
    with nogil:
        c_result = cpp_transform.compute_column(
            c_input, dereference(expr.c_obj.get()), _cs, mr.get_mr()
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cpdef Column compute_column_jit(
    Table input, Expression expr, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """
    Create a column by evaluating an expression on a table
    using a JIT-compiled kernel.

    For details see :cpp:func:`compute_column_jit`.

    Parameters
    ----------
    input : Table
        Table used for expression evaluation
    expr : Expression
        Expression to evaluate
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column of the evaluated expression
    """
    cdef unique_ptr[column] c_result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef table_view c_input = input.view()
    with nogil:
        c_result = cpp_transform.compute_column_jit(
            c_input, dereference(expr.c_obj.get()),
            span[cpp_transform.const_lto_fragment](), _cs, mr.get_mr()
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cpdef tuple[gpumemoryview, int] bools_to_mask(
    Column input,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Create a bitmask from a column of boolean elements

    Parameters
    ----------
    input : Column
        Column to produce new mask from.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned mask's device memory.

    Returns
    -------
    tuple[gpumemoryview, int]
        Two-tuple of a gpumemoryview wrapping the bitmask and the null count.
    """
    cdef pair[unique_ptr[device_buffer[bitmask_type]], size_type] c_result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    with nogil:
        c_result = cpp_transform.bools_to_mask(
            c_input, _cs, mr.get_mr()
        )

    return (
        _from_cuda_device_buffer(move(c_result.first), _stream, mr),
        c_result.second
    )


cpdef Column mask_to_bools(
    Py_ssize_t bitmask,
    int begin_bit,
    int end_bit,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Creates a boolean column from given bitmask.

    Parameters
    ----------
    bitmask : int
        Pointer to the bitmask which needs to be converted
    begin_bit : int
        Position of the bit from which the conversion should start
    end_bit : int
        Position of the bit before which the conversion should stop
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        Boolean column of the bitmask from [begin_bit, end_bit]
    """
    cdef unique_ptr[column] c_result
    cdef bitmask_type * bitmask_ptr = <bitmask_type*>bitmask

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    with nogil:
        c_result = cpp_transform.mask_to_bools(
            bitmask_ptr,
            begin_bit,
            end_bit,
            _cs,
            mr.get_mr()
        )

    return Column.from_libcudf(move(c_result), _stream, mr)


cdef vector[cpp_transform.lto_fragment] _to_lto_fragments(fragments):
    # The caller retains the bytes owning these non-owning spans.
    cdef vector[cpp_transform.lto_fragment] result
    cdef cpp_transform.lto_fragment fragment
    cdef bytes data
    cdef uint8_t binary_type
    for source in fragments:
        binary_type = source.type
        fragment.type = <cpp_transform.lto_binary_type>binary_type
        data = source.data
        fragment.data = span[const_uint8_t](
            <const uint8_t*>PyBytes_AsString(data), len(data)
        )
        result.push_back(fragment)
    return result


cpdef Table transform(
    inputs,
    udf,
    output_type,
    null_policy=OutputNullability.PRESERVE,
    object row_size=None,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
    string_offsets=None,
):
    """Create a table by applying a transform function against multiple inputs.

    Parameters
    ----------
    inputs : Sequence[Column | UserData]
        Ordered columns and borrowed pointers. Length-one columns broadcast.
    udf : TransformUDF
        User-defined function to apply.
        See :class:`pylibcudf.udf.TransformUDF` for the calling convention.
    output_type : DataType or list[DataType]
        The output types produced by ``udf``, in output-pointer order.
        A single type is equivalent to a one-item list.
    null_policy : OutputNullability or Sequence[OutputNullability], default PRESERVE
        One policy for all outputs, or one policy per output. ``PRESERVE``
        produces null masks when needed. ``ALL_VALID`` omits the null mask;
        the UDF must produce a valid value for that output on every row.
    row_size : int | None
        Explicit row count. Required when inputs contain no columns.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned columns' device memory.
    string_offsets : Sequence[Column | None] | None
        Optional offsets in output order, with ``None`` for non-string outputs
        or string outputs that return ``cudf::string_view`` values. Each supplied
        column must contain INT32 or INT64 offsets, have no nulls, and have
        ``row_size + 1`` entries. Offsets are copied on ``stream`` using ``mr``;
        the result owns the copy. All-valid masks on the source are discarded.
        With offsets, the corresponding UDF output is a
        ``cudf::mutable_string_view`` (optional-wrapped for null-aware UDFs),
        preinitialized to its writable slot. The UDF must fill the entire slot.
        Offsets must start at zero and be non-decreasing, with zero-length slots
        for null output rows. These value constraints are not checked.

    Returns
    -------
    Table
        The transformed columns, in output-pointer order.
    """
    cdef vector[cpp_transform.transform_input] c_inputs
    cdef unique_ptr[table] c_table_result
    cdef vector[unique_ptr[column]] c_string_offsets
    cdef unique_ptr[column] c_offsets_copy
    cdef vector[cpp_transform.transform_output] c_outputs
    cdef cpp_transform.transform_output c_output
    cdef unique_ptr[cpp_transform.scalar_column_view] c_scalar_input
    from .udf import TransformUDF, UserData

    cdef cpp_transform.transform_udf c_udf
    cdef vector[cpp_transform.lto_fragment] c_fragments
    cdef string symbol
    cdef optional[size_type] c_row_size
    cdef column_view input_view
    cdef cpp_transform.user_data c_user_data
    cdef size_type smallest_size
    cdef size_type largest_size
    cdef size_type base_size
    cdef list output_types
    cdef list null_policies
    cdef list offset_columns
    cdef int8_t policy_id
    cdef column_view offsets_view
    cdef size_t i

    if not isinstance(udf, TransformUDF):
        raise TypeError("udf must be a TransformUDF")
    if isinstance(output_type, DataType):
        output_types = [output_type]
    elif isinstance(output_type, list):
        output_types = output_type
    else:
        raise TypeError("output_type must be a DataType or a list of DataType")

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    columns = [value for value in inputs if not isinstance(value, UserData)]
    if row_size is not None:
        base_size = row_size
        c_row_size = base_size
    elif columns:
        sizes = [(<Column?>input).view().size() for input in columns]
        smallest_size = min(sizes)
        largest_size = max(sizes)

        base_size = 0 if largest_size == 1 and smallest_size == 0 else largest_size
        c_row_size = base_size
    else:
        raise ValueError("row_size is required when there are no column inputs")
    # The descriptor retains module bytes throughout linking and execution.
    symbol = udf.symbol.encode()
    c_fragments = _to_lto_fragments(udf.fragments)
    c_udf.is_null_aware = null_aware.YES if udf.is_null_aware else null_aware.NO
    c_udf.indexed = udf.indexed
    c_udf.symbol = string_view(symbol.data(), symbol.size())
    c_udf.fragments = span[cpp_transform.const_lto_fragment](c_fragments.data(), c_fragments.size())

    for input in inputs:
        if isinstance(input, UserData):
            c_user_data.data = <void*><uintptr_t>input.ptr
            c_inputs.push_back(cpp_transform.transform_input(c_user_data))
            continue
        input_view = (<Column?>input).view()
        if input_view.size() == 1 and input_view.size() != base_size:
            c_scalar_input.reset(
                new cpp_transform.scalar_column_view(input_view)
            )
            c_inputs.push_back(
                cpp_transform.transform_input(dereference(c_scalar_input))
            )
        else:
            c_inputs.push_back(cpp_transform.transform_input(input_view))

    if isinstance(null_policy, Sequence):
        null_policies = list(null_policy)
        if len(null_policies) != len(output_types):
            raise ValueError("null_policy must have one entry per output")
    else:
        null_policies = [null_policy] * len(output_types)
    for dtype, policy in zip(output_types, null_policies, strict=True):
        if not isinstance(dtype, DataType):
            raise TypeError("output_type entries must be DataType objects")
        policy_id = OutputNullability(policy)
        c_output.nullability = <output_nullability>policy_id
        c_output.type = (<DataType>dtype).c_obj
        c_outputs.push_back(c_output)

    if string_offsets is not None:
        # Materialize the sequence to retain every offsets owner through the copies.
        offset_columns = list(string_offsets)
        if len(offset_columns) != len(output_types):
            raise ValueError("string_offsets must have one entry per output")
        for i, offsets in enumerate(offset_columns):
            if offsets is None:
                c_string_offsets.push_back(unique_ptr[column]())
                continue
            offsets_view = (<Column?>offsets).view()
            if c_outputs[i].type.id() != type_id.STRING:
                raise ValueError("string offsets require a STRING output")
            if offsets_view.type().id() not in (type_id.INT32, type_id.INT64):
                raise ValueError("string offsets must have INT32 or INT64 type")
            if offsets_view.has_nulls():
                raise ValueError("string offsets must not contain nulls")
            if offsets_view.size() != <int64_t>base_size + 1:
                raise ValueError("string offsets must have row_size + 1 entries")
            # String construction requires non-nullable offsets, including when
            # the supplied column has a mask whose bits are all valid.
            offsets_view = column_view(
                offsets_view.type(), offsets_view.size(), offsets_view.head[void](),
                NULL, 0, offsets_view.offset(), vector[column_view]()
            )
            with nogil:
                c_offsets_copy = make_unique[column](offsets_view, _cs, mr.get_mr())
            c_string_offsets.push_back(move(c_offsets_copy))

    with nogil:
        c_table_result = cpp_transform.transform(
            c_udf,
            span[const_transform_input](c_inputs.data(), c_inputs.size()),
            span[const_transform_output](c_outputs.data(), c_outputs.size()),
            move(c_string_offsets),
            c_row_size,
            _cs,
            mr.get_mr()
        )

    return Table.from_libcudf(move(c_table_result), _stream, mr)

cpdef tuple[Table, Column] encode(
    Table input, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
):
    """Encode the rows of the given table as integers.

    Parameters
    ----------
    input : Table
        Table containing values to be encoded
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned objects' device memory.

    Returns
    -------
    tuple[Table, Column]
        The distinct row of the input table in sorted order,
        and a column of integer indices representing the encoded rows.
    """
    cdef pair[unique_ptr[table], unique_ptr[column]] c_result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef table_view c_input = input.view()
    with nogil:
        c_result = cpp_transform.encode(c_input, _cs, mr.get_mr())

    return (
        Table.from_libcudf(move(c_result.first), _stream, mr),
        Column.from_libcudf(move(c_result.second), _stream, mr)
    )

cpdef Table one_hot_encode(
    Column input,
    Column categories,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Encodes `input` by generating a new column
    for each value in `categories` indicating the presence
    of that value in `input`.

    Parameters
    ----------
    input : Column
        Column containing values to be encoded.
    categories : Column
        Column containing categories
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned table's device memory.

    Returns
    -------
    Column
        A table of the encoded values.
    """
    cdef pair[unique_ptr[column], table_view] c_result
    cdef Table owner_table

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    cdef column_view c_categories = categories.view()
    with nogil:
        c_result = cpp_transform.one_hot_encode(
            c_input,
            c_categories,
            _cs,
            mr.get_mr()
        )

    owner_table = Table(
        [Column.from_libcudf(move(c_result.first), _stream, mr)]
        * c_result.second.num_columns()
    )

    return Table.from_table_view(c_result.second, owner_table)
