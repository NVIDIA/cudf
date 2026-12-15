# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython.operator cimport dereference
from libcpp cimport bool
from libcpp.memory cimport make_unique, unique_ptr
from libcpp.pair cimport pair
from libcpp.utility cimport move
from libcpp.vector cimport vector
from pylibcudf.libcudf cimport rolling as cpp_rolling
from pylibcudf.libcudf.aggregation cimport rolling_aggregation
from pylibcudf.libcudf.column.column cimport column
from pylibcudf.libcudf.column.column_view cimport column_view
from pylibcudf.libcudf.table.table cimport table
from pylibcudf.libcudf.table.table_view cimport table_view
from pylibcudf.libcudf.types cimport size_type
from rmm.librmm.cuda_stream_ref cimport stream_ref
from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream

from .aggregation cimport Aggregation
from .column cimport Column
from .scalar cimport Scalar
from .types cimport DataType
from .utils cimport _get_stream, _get_memory_resource
import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.typing import CudaStreamLike
from cuda.bindings.cyruntime cimport cudaStream_t


__all__ = [
    "BoundedClosed",
    "BoundedOpen",
    "CurrentRow",
    "RollingRequest",
    "Unbounded",
    "aggregate_windows",
    "grouped_range_rolling_window",
    "is_valid_rolling_aggregation",
    "make_range_windows",
    "make_window_extents",
    "rolling_window",
]

cdef class Unbounded:
    """
    An unbounded rolling window.

    This window runs to the begin/end of the current row's group.
    """
    def __cinit__(self):
        self.c_obj = move(make_unique[cpp_rolling.unbounded]())

cdef class CurrentRow:
    """
    A current row rolling window.

    This window contains all rows that are equal to the current row in the group.
    """
    def __cinit__(self):
        self.c_obj = move(make_unique[cpp_rolling.current_row]())

cdef class BoundedClosed:
    """
    A bounded closed window.

    This window contains rows with delta of the current row, endpoints included.

    Parameters
    ----------
    delta
        Offset from current row, must be valid. If floating point must not be inf/nan.
    """
    def __cinit__(self, Scalar delta not None) -> None:
        self.delta = delta
        self.c_obj = move(
            make_unique[cpp_rolling.bounded_closed](dereference(delta.get()))
        )

cdef class BoundedOpen:
    """
    A bounded open window.

    This window contains rows with delta of the current row, endpoints excluded.

    Parameters
    ----------
    delta
        Offset from current row, must be valid. If floating point must not be inf/nan.
    """
    def __cinit__(self, Scalar delta not None) -> None:
        self.delta = delta
        self.c_obj = move(
            make_unique[cpp_rolling.bounded_open](dereference(delta.get()))
        )


cdef class RollingRequest:
    """
    A request for a rolling aggregation.

    Parameters
    ----------
    values
        The column of values to aggregate.
    min_periods
        The minimum number of observations required for a valid result
        in a given window.
    aggregation
        The aggregation to perform.
    """
    def __init__(
            self,
            Column values not None,
            size_type min_periods,
            Aggregation aggregation not None,
    ):
        self.values = values
        self.min_periods = min_periods
        self.aggregation = aggregation

    cdef rolling_request view(self) except *:
        cdef rolling_request c_obj
        c_obj.values = self.values.view()
        c_obj.min_periods = self.min_periods
        c_obj.aggregation = move(self.aggregation.clone_underlying_as_rolling())
        return move(c_obj)


cpdef Table grouped_range_rolling_window(
    Table group_keys,
    Column orderby,
    order order,
    null_order null_order,
    PrecedingRangeWindowType preceding,
    FollowingRangeWindowType following,
    list requests: list[RollingRequest],
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """
    Perform grouping-aware range-based rolling window aggregations on some columns.

    Parameters
    ----------
    group_keys
        Possibly empty table of sorted keys defining groups.
    orderby
        Column defining window ranges. Must be sorted, if
        ``group_keys`` is not empty, must be sorted groupwise.
    order
        Sort order of the ``orderby`` column.
    null_order
        Null sort order in the sorted ``orderby`` column
    preceding
        The type of the preceding window offset.
    following
        The type of the following window offset.
    requests
        List of :class:`RollingRequest` objects.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned table's device memory.

    Returns
    -------
    A table of results, one column per input request, in order of the
    input requests.
    """
    cdef vector[cpp_rolling.rolling_request] crequests
    cdef unique_ptr[table] result
    crequests.reserve(len(requests))
    for req in requests:
        crequests.push_back(move((<RollingRequest?>req).view()))

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef table_view c_group_keys = group_keys.view()
    cdef column_view c_orderby = orderby.view()
    with nogil:
        result = cpp_rolling.grouped_range_rolling_window(
            c_group_keys,
            c_orderby,
            order,
            null_order,
            dereference(preceding.c_obj.get()),
            dereference(following.c_obj.get()),
            crequests,
            _cs,
            mr.get_mr()
        )
    return Table.from_libcudf(move(result), _stream, mr)


cpdef Column rolling_window(
    Column source,
    WindowType preceding_window,
    WindowType following_window,
    size_type min_periods,
    Aggregation agg,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Perform a rolling window operation on a column

    For details, see ``cudf::rolling_window`` documentation.

    Parameters
    ----------
    source : Column
        The column to perform the rolling window operation on.
    preceding_window : Union[Column, size_type]
        The column containing the preceding window sizes or a scalar value
        indicating the sizes of all windows.

        .. deprecated:: 27.02
            Passing ``Column`` window sizes is deprecated and will be removed
            in a future release. Use :func:`aggregate_windows` with
            ``[start, end)`` window extents instead.
    following_window : Union[Column, size_type]
        The column containing the following window sizes or a scalar value
        indicating the sizes of all windows.

        .. deprecated:: 27.02
            Passing ``Column`` window sizes is deprecated and will be removed
            in a future release. Use :func:`aggregate_windows` with
            ``[start, end)`` window extents instead.
    min_periods : int
        The minimum number of periods to include in the result.
    agg : Aggregation
        The aggregation to perform.
    stream : Stream | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        The result of the rolling window operation.
    """
    cdef unique_ptr[column] result
    # TODO: Consider making all the conversion functions nogil functions that
    # reclaim the GIL internally for just the necessary scope like column.view()
    cdef const rolling_aggregation *c_agg = agg.view_underlying_as_rolling()

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef column_view c_source = source.view()
    cdef column_view c_preceding_window
    cdef column_view c_following_window
    if WindowType is Column:
        warnings.warn(
            "Passing Column window sizes to rolling_window is deprecated and "
            "will be removed in a future version of pylibcudf. Use "
            "aggregate_windows with [start, end) window extents instead.",
            FutureWarning,
            stacklevel=2,
        )
        c_preceding_window = preceding_window.view()
        c_following_window = following_window.view()
        with nogil:
            result = cpp_rolling.rolling_window(
                c_source,
                c_preceding_window,
                c_following_window,
                min_periods,
                dereference(c_agg),
                _cs,
                mr.get_mr()
            )
    else:
        with nogil:
            result = cpp_rolling.rolling_window(
                c_source,
                preceding_window,
                following_window,
                min_periods,
                dereference(c_agg),
                _cs,
                mr.get_mr()
            )

    return Column.from_libcudf(move(result), _stream, mr)


cpdef Column aggregate_windows(
    Column input,
    Column window_starts,
    Column window_ends,
    size_type min_periods,
    Aggregation agg,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """Aggregate values over contiguous windows of a column.

    For details, see ``cudf::aggregate_windows`` documentation.

    Parameters
    ----------
    input : Column
        The column of values to aggregate.
    window_starts : Column
        Non-nullable ``INT32`` column giving the (inclusive) start row index of
        each window.
    window_ends : Column
        Non-nullable ``INT32`` column giving the (exclusive) end row index of
        each window. A window whose start is at or after its end is empty.
    min_periods : int
        The minimum number of valid observations required in a window.
    agg : Aggregation
        The aggregation to perform.
    stream : CudaStreamLike | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned column's device memory.

    Returns
    -------
    Column
        A column with ``window_starts.size()`` rows containing the aggregated
        window results, which need not match the number of rows in ``input``;
        LEAD, LAG and ROW_NUMBER require exactly one window per row of
        ``input``.
    """
    cdef unique_ptr[column] result
    cdef const rolling_aggregation *c_agg = agg.view_underlying_as_rolling()

    cdef Stream _stream = _get_stream(stream)
    cdef stream_ref _cs = _stream.view()
    mr = _get_memory_resource(mr)

    cdef column_view c_input = input.view()
    cdef column_view c_window_starts = window_starts.view()
    cdef column_view c_window_ends = window_ends.view()
    with nogil:
        result = cpp_rolling.aggregate_windows(
            c_input,
            c_window_starts,
            c_window_ends,
            min_periods,
            dereference(c_agg),
            _cs,
            mr.get_mr()
        )

    return Column.from_libcudf(move(result), _stream, mr)


cpdef bool is_valid_rolling_aggregation(DataType source, Aggregation agg):
    """
    Return if a rolling aggregation is supported for a given datatype.

    Parameters
    ----------
    source
        The type of the column the aggregation is being performed on.
    agg
        The aggregation.

    Returns
    -------
    True if the aggregation is supported.
    """
    return cpp_rolling.is_valid_rolling_aggregation(source.c_obj, agg.kind())


cpdef tuple[Column, Column] make_window_extents(
    Table group_keys,
    Column orderby,
    order order,
    null_order null_order,
    PrecedingRangeWindowType preceding,
    FollowingRangeWindowType following,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """
    Construct window start and end columns given window range specifications.

    For details, see ``cudf::make_window_extents`` documentation.

    Parameters
    ----------
    group_keys
        Possibly empty table of sorted keys defining groups.
    orderby
        Column defining window ranges. Must be sorted; if ``group_keys`` is not
        empty, must be sorted groupwise.
    order
        Sort order of the ``orderby`` column.
    null_order
        Null sort order in the sorted ``orderby`` column.
    preceding
        Range bound used to compute each inclusive window start.
    following
        Range bound used to compute each exclusive window end.
    stream : CudaStreamLike | None
        CUDA stream on which to perform the operation.
    mr : DeviceMemoryResource | None
        Device memory resource used to allocate the returned columns' device memory.

    Returns
    -------
    tuple[Column, Column]
        A tuple ``(window_starts, window_ends)`` giving each row's window as
        absolute row indices ``[window_starts[i], window_ends[i])``, suitable
        for passing to :func:`aggregate_windows`.
    """
    cdef pair[unique_ptr[column], unique_ptr[column]] result

    cdef Stream _stream = _get_stream(stream)
    cdef stream_ref _cs = _stream.view()
    mr = _get_memory_resource(mr)

    cdef table_view c_group_keys = group_keys.view()
    cdef column_view c_orderby = orderby.view()
    with nogil:
        result = cpp_rolling.make_window_extents(
            c_group_keys,
            c_orderby,
            order,
            null_order,
            dereference(preceding.c_obj.get()),
            dereference(following.c_obj.get()),
            _cs,
            mr.get_mr()
        )
    return (
        Column.from_libcudf(move(result.first), _stream, mr),
        Column.from_libcudf(move(result.second), _stream, mr),
    )


cpdef tuple[Column, Column] make_range_windows(
    Table group_keys,
    Column orderby,
    order order,
    null_order null_order,
    PrecedingRangeWindowType preceding,
    FollowingRangeWindowType following,
    object stream: CudaStreamLike | None = None,
    DeviceMemoryResource mr=None,
):
    """
    Constructs preceding and following columns given window range specifications.

    .. deprecated:: 27.02
        ``make_range_windows`` is deprecated and will be removed in a future
        release. Use :func:`make_window_extents` instead.

    Parameters
    ----------
    group_keys
        Possibly empty table of sorted keys defining groups.
    orderby
        Column defining window ranges. Must be sorted, if
        ``group_keys`` is not empty, must be sorted groupwise.
    order
        Sort order of the ``orderby`` column.
    null_order
        Null sort order in the sorted ``orderby`` column
    preceding
        The type of the preceding window offset.
    following
        The type of the following window offset.

    Returns
    -------
    tuple[Column, Column]
        A tuple of preceding and following columns that define the window bounds
        for each row suitable for passing to ``rolling_window``.
    """
    warnings.warn(
        "make_range_windows is deprecated and will be removed in a future "
        "version of pylibcudf. Use make_window_extents instead.",
        FutureWarning,
        stacklevel=2,
    )
    cdef pair[unique_ptr[column], unique_ptr[column]] result

    cdef Stream _stream = _get_stream(stream)
    cdef cudaStream_t _cs = _stream.view().get()
    mr = _get_memory_resource(mr)

    cdef table_view c_group_keys = group_keys.view()
    cdef column_view c_orderby = orderby.view()
    with nogil:
        result = cpp_rolling.make_range_windows(
            c_group_keys,
            c_orderby,
            order,
            null_order,
            dereference(preceding.c_obj.get()),
            dereference(following.c_obj.get()),
            _cs,
            mr.get_mr()
        )
    return (
        Column.from_libcudf(move(result.first), _stream, mr),
        Column.from_libcudf(move(result.second), _stream, mr)
    )
