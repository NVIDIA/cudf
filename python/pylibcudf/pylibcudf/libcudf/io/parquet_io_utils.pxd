# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from libc.stdint cimport uint8_t
from cuda.bindings.cyruntime cimport cudaStream_t
from libcpp.memory cimport unique_ptr
from libcpp.pair cimport pair
from libcpp.span cimport span as std_span
from libcpp.vector cimport vector

from rmm.librmm.memory_resource cimport device_async_resource_ref

from pylibcudf.exception_handler cimport libcudf_exception_handler
from pylibcudf.libcudf.io.datasource cimport datasource
from pylibcudf.libcudf.io.text cimport byte_range_info
from pylibcudf.libcudf.utilities.device_buffer cimport (
    device_buffer as cuda_device_buffer,
)
from pylibcudf.libcudf.utilities.span cimport device_span

ctypedef const uint8_t const_uint8_t
ctypedef const byte_range_info const_byte_range_info

cdef extern from "cudf/io/parquet_io_utils.hpp" \
        namespace "cudf::io::parquet" nogil:

    cpdef enum class io_submission_policy:
        SERIALIZE
        INTERLEAVE

cdef extern from * nogil:
    """
    #include <future>
    #include <cuda/stream>
    #include <cudf/io/parquet_io_utils.hpp>
    #include <cudf/utilities/error.hpp>

    static std::pair<std::unique_ptr<cuda::device_buffer<uint8_t>>,
                     std::vector<cudf::device_span<uint8_t const>>>
    cpp_fetch_bloom_filters_to_device(
        cudf::io::datasource& datasource,
        std::span<cudf::io::text::byte_range_info const> byte_ranges,
        cudf::io::parquet::io_submission_policy policy,
        cudaStream_t stream,
        rmm::device_async_resource_ref mr)
    {
        auto [buffers, spans] = cudf::io::parquet::fetch_bloom_filters_to_device(
            datasource, byte_ranges, policy, cuda::stream_ref{stream}, mr);
        CUDF_EXPECTS(buffers.size() == 1,
                     "Expected exactly one bloom filter device buffer");
        return {std::make_unique<cuda::device_buffer<uint8_t>>(
                    std::move(buffers.front())),
                std::move(spans)};
    }

    static std::pair<std::unique_ptr<cuda::device_buffer<uint8_t>>,
                     std::vector<cudf::device_span<uint8_t const>>>
    cpp_fetch_byte_ranges_to_device(
        cudf::io::datasource& datasource,
        std::span<cudf::io::text::byte_range_info const> byte_ranges,
        cudf::io::parquet::io_submission_policy policy,
        cudaStream_t stream,
        rmm::device_async_resource_ref mr)
    {
        auto [buffers, spans, fut] =
            cudf::io::parquet::fetch_byte_ranges_to_device_async(
                datasource,
                byte_ranges,
                policy,
                cuda::stream_ref{stream},
                mr);
        // Block until the async fetch completes so the returned buffers/spans
        // are fully populated. This also avoids exposing std::future to Cython.
        fut.get();
        CUDF_EXPECTS(buffers.size() == 1, "Expected exactly one byte-range device buffer");
        return {std::make_unique<cuda::device_buffer<uint8_t>>(
                    std::move(buffers.front())),
                std::move(spans)};
    }
    """
    pair[unique_ptr[cuda_device_buffer[uint8_t]], vector[device_span[const_uint8_t]]] \
        cpp_fetch_bloom_filters_to_device(
            datasource& source,
            std_span[const_byte_range_info] byte_ranges,
            io_submission_policy policy,
            cudaStream_t stream,
            device_async_resource_ref mr,
        ) except +libcudf_exception_handler

    pair[unique_ptr[cuda_device_buffer[uint8_t]], vector[device_span[const_uint8_t]]] \
        cpp_fetch_byte_ranges_to_device(
            datasource& source,
            std_span[const_byte_range_info] byte_ranges,
            io_submission_policy policy,
            cudaStream_t stream,
            device_async_resource_ref mr,
        ) except +libcudf_exception_handler

cdef extern from "cudf/io/parquet_io_utils.hpp" \
        namespace "cudf::io::parquet" nogil:

    unique_ptr[datasource.buffer] fetch_page_index_to_host(
        datasource& ds,
        byte_range_info page_index_bytes,
    ) except +libcudf_exception_handler
