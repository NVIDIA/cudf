# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cython cimport no_gc_clear
from cython.operator cimport dereference
from libcpp.functional cimport reference_wrapper
from libcpp.memory cimport make_unique, unique_ptr
from libcpp.pair cimport pair
from libcpp.utility cimport move
from libcpp.vector cimport vector
from pylibcudf.libcudf.groupby cimport (
    aggregation_request,
    aggregation_result,
    groupby,
    groups,
    scan_request,
)
from pylibcudf.libcudf.replace cimport replace_policy
from pylibcudf.libcudf.scalar.scalar cimport scalar
from pylibcudf.libcudf.table.table cimport table
from pylibcudf.libcudf.table.table_view cimport table_view
from pylibcudf.libcudf.types cimport size_type

from rmm.pylibrmm.memory_resource cimport DeviceMemoryResource
from rmm.pylibrmm.stream cimport Stream

from .aggregation cimport Aggregation
from .column cimport Column
from .memory_resources cimport MemoryResources
from .table cimport Table
from .types cimport null_order, null_policy, order, sorted
from .utils cimport _as_vector, _get_stream, _get_memory_resource, _get_memory_resources
from .utils cimport _as_memory_resources
from cuda.bindings.cyruntime cimport cudaStream_t

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylibcudf.replace import ReplacePolicy
    from pylibcudf.scalar import Scalar
    from pylibcudf.typing import CudaStreamLike


__all__ = ["GroupBy", "GroupByRequest"]

cdef class GroupByRequest:
    """A request for a groupby aggregation or scan.

    This class is functionally polymorphic and can represent either an
    aggregation or a scan depending on the algorithm it is used with. For
    details on the libcudf types it converts to, see
    :cpp:class:`cudf::groupby::aggregation_request` and
    :cpp:class:`cudf::groupby::scan_request`.

    Parameters
    ----------
    values : Column
        The column to aggregate.
    aggregations : List[Aggregation]
        The list of aggregations to perform.
    """
    def __init__(
        self, Column values, list aggregations: list[Aggregation]
    ):
        self._values = values
        self._aggregations = aggregations

    __hash__ = None

    cdef aggregation_request _to_libcudf_agg_request(self) except *:
        """Convert to a libcudf aggregation_request object.

        This method is for internal use only. It creates a new libcudf
        :cpp:class:`cudf::groupby::aggregation_request` object each time it is
        called.
        """
        cdef aggregation_request c_obj
        c_obj.values = self._values.view()

        cdef Aggregation agg
        for agg in self._aggregations:
            c_obj.aggregations.push_back(move(agg.clone_underlying_as_groupby()))
        return move(c_obj)

    cdef scan_request _to_libcudf_scan_request(self) except *:
        """Convert to a libcudf scan_request object.

        This method is for internal use only. It creates a new libcudf
        :cpp:class:`cudf::groupby::scan_request` object each time it is
        called.
        """
        cdef scan_request c_obj
        c_obj.values = self._values.view()

        cdef Aggregation agg
        for agg in self._aggregations:
            c_obj.aggregations.push_back(move(agg.clone_underlying_as_groupby_scan()))
        return move(c_obj)


@no_gc_clear
cdef class _GroupByCache:
    pass


cdef class GroupBy:
    """Group values by keys and compute various aggregate quantities.

    For details, see :cpp:class:`cudf::groupby::groupby`.

    Parameters
    ----------
    keys : Table
        The columns to group by.
    null_handling : null_policy, optional
        Whether or not to include null rows in `keys`.
        Default is ``null_policy.EXCLUDE``.
    keys_are_sorted : sorted, optional
        Whether the keys are already sorted. Default is ``sorted.NO``.
    column_order : list[order]
        Indicates the order of each column. Default is ``order.ASCENDING``.
        Ignored if `keys_are_sorted` is ``sorted.NO``.
    null_precedence : list[null_order]
        Indicates the ordering of null values in each column.
        Default is ``null_order.AFTER``. Ignored if `keys_are_sorted` is ``sorted.NO``.
    """
    def __init__(
        self,
        Table keys,
        null_policy null_handling=null_policy.EXCLUDE,
        sorted keys_are_sorted=sorted.NO,
        list column_order=None,
        list null_precedence=None,
    ):
        self._column_order = make_unique[vector[order]]()
        self._null_precedence = make_unique[vector[null_order]]()
        if column_order is not None:
            for o in column_order:
                dereference(self._column_order).push_back(<order?>o)
        if null_precedence is not None:
            for o in null_precedence:
                dereference(self._null_precedence).push_back(<null_order?>o)

        # keep a reference to the keys table so it doesn't get
        # deallocated from under us:
        self._keys = keys
        self._null_handling = null_handling
        self._keys_are_sorted = keys_are_sorted
        self._cache = None

    cdef _GroupByCache _get_cache(self, DeviceMemoryResource temporary):
        # libcudf caches grouping metadata allocated from the temporary resource.
        # Keep each cache and its allocator together across calls without the GIL.
        cdef _GroupByCache cache = self._cache
        if cache is not None and cache.temporary is temporary:
            return cache

        cache = _GroupByCache()
        cache.temporary = temporary
        cache.c_obj.reset(
            new groupby(
                self._keys.view(),
                self._null_handling,
                self._keys_are_sorted,
                dereference(self._column_order.get()),
                dereference(self._null_precedence.get()),
            )
        )
        self._cache = cache
        return cache

    __hash__ = None

    @staticmethod
    cdef tuple[Table, list[Table]] _parse_outputs(
        pair[unique_ptr[table], vector[aggregation_result]] c_res,
        object stream,
        DeviceMemoryResource mr,
    ):
        # Convert libcudf aggregation/scan outputs into pylibcudf objects.
        # This function is for internal use only.
        cdef Stream _stream = <Stream>stream
        cdef Table group_keys = Table.from_libcudf(move(c_res.first), _stream, mr)

        cdef int i, j
        cdef list results = []
        cdef list inner_results
        for i in range(c_res.second.size()):
            inner_results = []
            for j in range(c_res.second[i].results.size()):
                inner_results.append(
                    Column.from_libcudf(move(c_res.second[i].results[j]), _stream, mr)
                )
            results.append(Table(inner_results))
        return group_keys, results

    cpdef tuple[Table, list[Table]] aggregate(
        self,
        list requests: list[GroupByRequest],
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None,
    ):
        """Compute aggregations on columns.

        For details, see :cpp:func:`cudf::groupby::groupby::aggregate`.

        Parameters
        ----------
        requests : List[GroupByRequest]
            The list of `~.pylibcudf.groupby.GroupByRequest` , each
            representing a set of aggregations to perform on a given column of values.
        stream : Stream | None
            CUDA stream on which to perform the operation.

        Returns
        -------
        Tuple[Table, List[Table, ...]]
            A tuple whose first element is the distinct keys and whose second
            element is a table of aggregation results. One table is returned
            for each aggregation request, with the columns corresponding to the
            sequence of aggregations in the request.
        """
        cdef GroupByRequest request
        cdef vector[aggregation_request] c_requests
        for request in requests:
            c_requests.push_back(move(request._to_libcudf_agg_request()))

        cdef pair[unique_ptr[table], vector[aggregation_result]] c_res
        cdef Stream _stream = _get_stream(stream)
        cdef cudaStream_t _cs = _stream.view().get()
        mr = _get_memory_resource(mr)
        cdef MemoryResources mrs = _as_memory_resources(mr)
        cdef _GroupByCache cache = self._get_cache(mrs.temporary)
        # TODO: Need to capture C++ exceptions indicating that an invalid type was used.
        # We rely on libcudf to tell us this rather than checking the types beforehand
        # ourselves.
        with nogil:
            c_res = dereference(cache.c_obj).aggregate(
                c_requests, _cs, _get_memory_resources(mrs)
            )
        return GroupBy._parse_outputs(move(c_res), _stream, mr)

    cpdef tuple[Table, list[Table]] scan(
        self,
        list requests: list[GroupByRequest],
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None,
    ):
        """Compute scans on columns.

        For details, see :cpp:func:`cudf::groupby::groupby::scan`.

        Parameters
        ----------
        requests : List[GroupByRequest]
            The list of `~.pylibcudf.groupby.GroupByRequest` , each
            representing a set of aggregations to perform on a given column of values.
        stream : Stream | None
            CUDA stream on which to perform the operation.

        Returns
        -------
        Tuple[Table, List[Table, ...]]
            A tuple whose first element is the distinct keys and whose second
            element is a table of aggregation results. One table is returned
            for each aggregation request, with the columns corresponding to the
            sequence of aggregations in the request.
        """
        cdef GroupByRequest request
        cdef vector[scan_request] c_requests
        for request in requests:
            c_requests.push_back(move(request._to_libcudf_scan_request()))

        cdef pair[unique_ptr[table], vector[aggregation_result]] c_res
        cdef Stream _stream = _get_stream(stream)
        cdef cudaStream_t _cs = _stream.view().get()
        mr = _get_memory_resource(mr)
        cdef MemoryResources mrs = _as_memory_resources(mr)
        cdef _GroupByCache cache = self._get_cache(mrs.temporary)
        with nogil:
            c_res = dereference(cache.c_obj).scan(
                c_requests,
                _cs,
                _get_memory_resources(mrs),
            )
        return GroupBy._parse_outputs(move(c_res), _stream, mr)

    cpdef tuple[Table, Table] shift(
        self,
        Table values,
        list offset: list[int],
        list fill_values: list[Scalar],
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None,
    ):
        """Compute shifts on columns.

        For details, see :cpp:func:`cudf::groupby::groupby::shift`.

        Parameters
        ----------
        values : Table
            The columns to shift.
        offset : List[int]
            The offsets to shift by.
        fill_values : List[Scalar]
            The values to use to fill in missing values.
        stream : Stream | None
            CUDA stream on which to perform the operation.

        Returns
        -------
        Tuple[Table, Table]
            A tuple whose first element is the group's keys and whose second
            element is a table of shifted values.
        """
        cdef table_view c_values

        cdef vector[reference_wrapper[const scalar]] c_fill_values = \
            _as_vector(fill_values)

        cdef vector[size_type] c_offset = offset
        cdef pair[unique_ptr[table], unique_ptr[table]] c_res
        cdef Stream _stream = _get_stream(stream)
        cdef cudaStream_t _cs = _stream.view().get()
        mr = _get_memory_resource(mr)
        cdef MemoryResources mrs = _as_memory_resources(mr)
        cdef _GroupByCache cache = self._get_cache(mrs.temporary)
        c_values = values.view()
        with nogil:
            c_res = dereference(cache.c_obj).shift(
                c_values,
                c_offset,
                c_fill_values,
                _cs,
                _get_memory_resources(mrs)
            )
        return (
            Table.from_libcudf(move(c_res.first), _stream, mr),
            Table.from_libcudf(move(c_res.second), _stream, mr),
        )

    cpdef tuple[Table, Table] replace_nulls(
        self,
        Table value,
        list replace_policies: list[ReplacePolicy],
        object stream: CudaStreamLike | None = None,
        DeviceMemoryResource mr=None,
    ):
        """Replace nulls in columns.

        For details, see :cpp:func:`cudf::groupby::groupby::replace_nulls`.

        Parameters
        ----------
        values : Table
            The columns to replace nulls in.
        replace_policies : List[replace_policy]
            The policies to use to replace nulls.
        stream : Stream | None
            CUDA stream on which to perform the operation.

        Returns
        -------
        Tuple[Table, Table]
            A tuple whose first element is the group's keys and whose second
            element is a table of values with nulls replaced.
        """
        cdef pair[unique_ptr[table], unique_ptr[table]] c_res
        cdef vector[replace_policy] c_replace_policies = replace_policies
        cdef Stream _stream = _get_stream(stream)
        cdef cudaStream_t _cs = _stream.view().get()
        mr = _get_memory_resource(mr)
        cdef MemoryResources mrs = _as_memory_resources(mr)
        cdef _GroupByCache cache = self._get_cache(mrs.temporary)
        cdef table_view c_value = value.view()
        with nogil:
            c_res = dereference(cache.c_obj).replace_nulls(
                c_value,
                c_replace_policies,
                _cs,
                _get_memory_resources(mrs)
            )
        return (
            Table.from_libcudf(move(c_res.first), _stream, mr),
            Table.from_libcudf(move(c_res.second), _stream, mr),
        )

    cpdef tuple[list[int], Table, object] get_groups(
        self, Table values=None, object stream: CudaStreamLike | None = None, DeviceMemoryResource mr=None
    ):
        """Get the grouped keys and values labels for each row.

        For details, see :cpp:func:`cudf::groupby::groupby::get_groups`.

        Parameters
        ----------
        values : Table, optional
            The columns to get group labels for. If not specified,
            `None` is returned for the group values.
        stream : Stream | None
            CUDA stream on which to perform the operation.

        Returns
        -------
        Tuple[List[int], Table, Table]
            A tuple of tables containing three items:
                - A list of integer offsets into the group keys/values
                - A table of group keys
                - A table of group values or None
        """

        cdef groups c_groups
        cdef table_view empty_view
        cdef Stream _stream = _get_stream(stream)
        mr = _get_memory_resource(mr)
        cdef MemoryResources mrs = _as_memory_resources(mr)
        cdef _GroupByCache cache = self._get_cache(mrs.temporary)
        if values:
            c_groups = dereference(cache.c_obj).get_groups(
                values.view(), _stream.view().get(), _get_memory_resources(mrs)
            )
            return (
                c_groups.offsets,
                Table.from_libcudf(move(c_groups.keys), _stream, mr),
                Table.from_libcudf(move(c_groups.values), _stream, mr),
            )
        else:
            # c_groups.values is nullptr - call get_groups with empty table view
            c_groups = dereference(cache.c_obj).get_groups(
                empty_view, _stream.view().get(), _get_memory_resources(mrs)
            )
            return (
                c_groups.offsets,
                Table.from_libcudf(move(c_groups.keys), _stream, mr),
                None,
            )
