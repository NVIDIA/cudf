/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/sizes_to_offsets_iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/prefetch.hpp>
#include <cudf/utilities/span.hpp>

#include <cub/device/device_memcpy.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/execution>
#include <cuda/stream>

#include <stdexcept>

namespace cudf {
namespace strings {
namespace detail {

/**
 * @brief Create an offsets column from already-materialized string sizes.
 *
 * This overload centralizes the common size_type input case so callers do not each
 * instantiate the same CUB scan kernels.
 *
 * @param sizes The per-string byte sizes
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations and the returned column
 * @return Offsets column and total bytes
 * @throw std::overflow_error if the output exceeds the column size limit
 */
CUDF_EXPORT std::pair<std::unique_ptr<column>, int64_t> make_offsets_child_column(
  device_span<size_type const> sizes, cuda::stream_ref stream, cudf::memory_resources mr);

template <typename Iter>
struct string_offsets_fn {
  Iter _begin;
  size_type _strings_count;
  constexpr string_offsets_fn(Iter begin, size_type strings_count)
    : _begin{begin}, _strings_count{strings_count}
  {
  }

  __device__ constexpr size_type operator()(size_type idx) const noexcept
  {
    return idx < _strings_count ? static_cast<size_type>(_begin[idx]) : size_type{0};
  };
};

/**
 * @brief Gather characters to create a strings column using the given string-index pair iterator
 *
 * @tparam IndexPairIterator iterator over type `pair<char const*,size_type>` values
 *
 * @param offsets The offsets for the output strings column
 * @param chars_size The size (in bytes) of the chars data
 * @param begin Iterator to the first string-index pair
 * @param strings_count The number of strings
 * @param stream CUDA stream used for device memory operations
 * @param mr Memory resources used for temporary allocations and the returned column
 * @return An array of chars gathered from the input string-index pair iterator
 */
template <typename IndexPairIterator>
cuda::device_buffer<char> make_chars_buffer(column_view const& offsets,
                                            int64_t chars_size,
                                            IndexPairIterator begin,
                                            size_type strings_count,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  auto chars_data =
    cuda::device_buffer<char>(stream, mr.get_output_mr(), chars_size, cuda::no_init);
  auto const d_offsets = cudf::detail::offsetalator_factory::make_input_iterator(offsets);

  auto const src_ptrs = cuda::transform_iterator(
    begin, cuda::proclaim_return_type<void*>([] __device__(auto const& index_pair) {
      // Due to a bug in cub (https://github.com/NVIDIA/cccl/issues/586),
      // we have to use `const_cast` to remove `const` qualifier from the
      // source pointer. This should be fine as long as we only read but
      // not write anything to the source.
      return reinterpret_cast<void*>(const_cast<char*>(index_pair.first));
    }));
  auto const src_sizes = cuda::transform_iterator(
    begin, cuda::proclaim_return_type<size_type>([] __device__(auto const& index_pair) {
      return index_pair.second;
    }));
  auto const dst_ptrs = cuda::transform_iterator(
    d_offsets,
    cuda::proclaim_return_type<char*>(
      [output = chars_data.data()] __device__(auto offset) { return output + offset; }));

  auto env = cuda::std::execution::env{
    cuda::std::execution::prop{cuda::get_stream_t{}, stream},
    cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, mr.get_temporary_mr()}};
  CUDF_CUDA_TRY(cub::DeviceMemcpy::Batched(src_ptrs, dst_ptrs, src_sizes, strings_count, env));

  return chars_data;
}

/**
 * @brief Create an offsets column to be a child of a compound column
 *
 * This function sets the offsets values by executing scan over the sizes in the provided
 * Iterator.
 *
 * The return also includes the total number of elements -- the last element value from the
 * scan.
 *
 * @tparam InputIterator Used as input to scan to set the offset values
 * @param begin The beginning of the input sequence
 * @param end The end of the input sequence
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations and the returned column
 * @return Offsets column and total elements
 */
template <typename InputIterator>
std::pair<std::unique_ptr<column>, int64_t> make_offsets_child_column(InputIterator begin,
                                                                      InputIterator end,
                                                                      cuda::stream_ref stream,
                                                                      cudf::memory_resources mr)
{
  auto const output_mr = mr.get_output_mr();

  auto constexpr size_type_max = static_cast<int64_t>(std::numeric_limits<size_type>::max());
  auto const lcount            = static_cast<int64_t>(std::distance(begin, end));
  // the offsets child requires lcount+1 elements which must also fit in size_type
  CUDF_EXPECTS(
    lcount < size_type_max, "Size of output exceeds the column size limit", std::overflow_error);
  auto const strings_count = static_cast<size_type>(lcount);
  auto offsets_column      = make_numeric_column(
    data_type{type_id::INT32}, strings_count + 1, mask_state::UNALLOCATED, stream, output_mr);
  auto d_offsets = offsets_column->mutable_view().template data<int32_t>();

  // The number of offsets is strings_count+1 so to build the offsets from the sizes
  // using exclusive-scan technically requires strings_count+1 input values even though
  // the final input value is never used.
  // The input iterator is wrapped here to allow the 'last value' to be safely read.
  auto input_itr =
    cudf::detail::make_counting_transform_iterator(0, string_offsets_fn{begin, strings_count});
  // Use the sizes-to-offsets iterator to compute the total number of elements
  auto const total_bytes = cudf::detail::sizes_to_offsets(
    input_itr, input_itr + strings_count + 1, d_offsets, 0, stream, mr);

  auto const threshold = cudf::strings::get_offset64_threshold();
  CUDF_EXPECTS(cudf::strings::is_large_strings_enabled() || (total_bytes < threshold),
               "Size of output exceeds the column size limit",
               std::overflow_error);
  if (total_bytes >= threshold) {
    // recompute as int64 offsets when above the threshold;
    // the total is already known so a plain scan is sufficient here
    offsets_column = make_numeric_column(
      data_type{type_id::INT64}, strings_count + 1, mask_state::UNALLOCATED, stream, output_mr);
    auto d_offsets64 = offsets_column->mutable_view().template data<int64_t>();
    // the int64 init value makes the scan accumulate in int64
    CUDF_CUDA_TRY(cub::DeviceScan::ExclusiveScan(input_itr,
                                                 d_offsets64,
                                                 cuda::std::plus<>{},
                                                 int64_t{0},
                                                 strings_count + 1,
                                                 cudf::detail::make_env(stream, mr)));
  }

  return std::pair(std::move(offsets_column), total_bytes);
}

// The size function is stored directly, avoiding a second counting iterator in
// lazily generated sizes such as gathered string lengths.
template <typename SizeFunction, typename Offset>
struct padded_string_sizes {
  SizeFunction size_at;
  size_type rows;

  __device__ Offset operator()(size_type index) const
  {
    return index == rows ? Offset{0} : static_cast<Offset>(size_at(index));
  }
};

/**
 * @brief Create a strings offsets child when the sum of the input sizes is already known.
 *
 * Avoids reading the total back from the device, allowing callers to synchronize sizes
 * for multiple columns together. The caller must provide non-negative sizes and their
 * exact sum. The output offset width and column-size limit follow the same policy as
 * the overload that computes the total.
 *
 * Keep lazily generated sizes as a callable instead of re-indexing a transform/counting
 * iterator inside it, which retains an extra index base in the scan kernel. This overload
 * constructs the scan iterator and supplies its final zero itself; `size_at` only needs
 * to accept indices in `[0, rows)`.
 *
 * @tparam SizeFunction Type of `size_at`. A `SizeFunction const&` must be callable on the device
 * with a row index.
 * @param size_at Returns the byte size for row indices in `[0, rows)`
 * @param rows Number of strings
 * @param total_bytes Sum of the input sizes
 * @param stream CUDA stream used for device operations
 * @param mr Memory resources for temporary allocations and the returned column
 * @return Offsets column
 * @throw std::overflow_error if the output exceeds the column size limit
 */
template <typename SizeFunction>
std::unique_ptr<column> make_offsets_child_column(SizeFunction size_at,
                                                  size_type rows,
                                                  int64_t total_bytes,
                                                  cuda::stream_ref stream,
                                                  cudf::memory_resources mr)
{
  CUDF_EXPECTS(rows >= 0 && rows < std::numeric_limits<size_type>::max(),
               "Size of output exceeds the column size limit",
               std::overflow_error);
  CUDF_EXPECTS(total_bytes >= 0, "Total string size must be non-negative");
  auto offsets      = create_offsets_child_column(total_bytes, rows + 1, stream, mr);
  auto fill_offsets = [&]<typename Offset>(Offset* output) {
    if (total_bytes == 0) {
      CUDF_CUDA_TRY(cudaMemsetAsync(
        output, 0, (static_cast<std::size_t>(rows) + 1) * sizeof(Offset), stream.get()));
    } else {
      auto const sizes = cudf::detail::make_counting_transform_iterator(
        0, padded_string_sizes<SizeFunction, Offset>{size_at, rows});
      CUDF_CUDA_TRY(
        cub::DeviceScan::ExclusiveSum(sizes, output, rows + 1, cudf::detail::make_env(stream, mr)));
    }
  };
  auto const view = offsets->mutable_view();
  if (view.type().id() == type_id::INT64) {
    fill_offsets(view.data<int64_t>());
  } else {
    fill_offsets(view.data<size_type>());
  }
  return offsets;
}

/**
 * @brief Kernel used by make_strings_children for calling the given functor
 *
 * @tparam SizeAndExecuteFunction Functor type to call in each thread
 *
 * @param fn Functor to call in each thread
 * @param exec_size Total number of threads to be processed by this kernel
 */
template <typename SizeAndExecuteFunction>
CUDF_KERNEL void strings_children_kernel(SizeAndExecuteFunction fn, size_type exec_size)
{
  auto tid = cudf::detail::grid_1d::global_thread_id();
  if (tid < exec_size) { fn(tid); }
}

/**
 * @brief Creates child offsets and chars data by applying the template function that
 * can be used for computing the output size of each string as well as create the output
 *
 * The `size_and_exec_fn` is expected declare an operator() function with a size_type parameter
 * and 3 member variables:
 * - `d_sizes`: output size in bytes of each output row for the 1st pass call
 * - `d_chars`: output buffer for new string data for the 2nd pass call
 * - `d_offsets`: used for addressing the specific output row data in `d_chars`
 *
 * The 1st pass call computes the output sizes and is identified by `d_chars==nullptr`.
 * Null rows should be set with an output size of 0.
 *
 * @code{.cpp}
 * struct size_and_exec_fn {
 *  size_type* d_sizes;
 *  char* d_chars;
 *  input_offsetalator d_offsets;
 *
 *   __device__ void operator()(size_type thread_idx)
 *   {
 *     // functor-specific logic to resolve out_idx from thread_idx
 *     if( !d_chars ) {
 *       d_sizes[out_idx] = output_size;
 *     } else {
 *       auto d_output = d_chars + d_offsets[out_idx];
 *       // write characters to d_output
 *     }
 *   }
 * };
 * @endcode
 *
 * @tparam SizeAndExecuteFunction Functor type with an operator() function accepting
 *         an index parameter and three member variables: `size_type* d_sizes`
 *         `char* d_chars`, and `input_offsetalator d_offsets`.
 *
 * @param size_and_exec_fn This is called twice. Once for the output size of each string
 *        and once again to fill in the memory pointed to by d_chars.
 * @param exec_size Number of threads for executing the `size_and_exec_fn` function
 * @param strings_count Number of strings
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations and the returned columns
 * @return Offsets child column and chars vector for creating a strings column
 */
template <typename SizeAndExecuteFunction>
auto make_strings_children(SizeAndExecuteFunction size_and_exec_fn,
                           size_type exec_size,
                           size_type strings_count,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
{
  // This is called twice -- once for computing sizes and once for writing chars.
  // Reducing the number of places size_and_exec_fn is inlined speeds up compile time.
  auto for_each_fn = [exec_size, stream](SizeAndExecuteFunction& size_and_exec_fn) {
    auto constexpr block_size = 256;
    auto grid                 = cudf::detail::grid_1d{exec_size, block_size};
    strings_children_kernel<<<grid.num_blocks, block_size, 0, stream.get()>>>(size_and_exec_fn,
                                                                              exec_size);
  };

  // Compute the output sizes
  auto output_sizes =
    cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  size_and_exec_fn.d_sizes = output_sizes.data();
  size_and_exec_fn.d_chars = nullptr;
  for_each_fn(size_and_exec_fn);

  // Convert the sizes to offsets
  auto [offsets_column, bytes] =
    cudf::strings::detail::make_offsets_child_column(output_sizes, stream, mr);
  size_and_exec_fn.d_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(offsets_column->view());

  // Now build the chars column
  cuda::device_buffer<char> chars(stream, mr.get_output_mr(), bytes, cuda::no_init);
  cudf::prefetch::detail::prefetch(chars.data(), chars.size(), stream);
  size_and_exec_fn.d_chars = chars.data();

  // Execute the function fn again to fill in the chars data.
  if (bytes > 0) { for_each_fn(size_and_exec_fn); }

  return std::pair(std::move(offsets_column), std::move(chars));
}

/**
 * @brief Creates child offsets and chars columns by applying the template function that
 * can be used for computing the output size of each string as well as create the output
 *
 * The `size_and_exec_fn` is expected declare an operator() function with a size_type parameter
 * and 3 member variables:
 * - `d_sizes`: output size in bytes of each output row for the 1st pass call
 * - `d_chars`: output buffer for new string data for the 2nd pass call
 * - `d_offsets`: used for addressing the specific output row data in `d_chars`
 *
 * The 1st pass call computes the output sizes and is identified by `d_chars==nullptr`.
 * Null rows should be set with an output size of 0.
 *
 * @code{.cpp}
 * struct size_and_exec_fn {
 *  size_type* d_sizes;
 *  char* d_chars;
 *  input_offsetalator d_offsets;
 *
 *   __device__ void operator()(size_type idx)
 *   {
 *     if( !d_chars ) {
 *       d_sizes[idx] = output_size;
 *     } else {
 *       auto d_output = d_chars + d_offsets[idx];
 *       // write characters to d_output
 *     }
 *   }
 * };
 * @endcode
 *
 * @tparam SizeAndExecuteFunction Functor type with an operator() function accepting
 *         an index parameter and three member variables: `size_type* d_sizes`
 *         `char* d_chars`, and `input_offsetalator d_offsets`.
 *
 * @param size_and_exec_fn This is called twice. Once for the output size of each string
 *        and once again to fill in the memory pointed to by `d_chars`.
 * @param strings_count Number of strings
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources used for temporary allocations and the returned columns
 * @return Offsets child column and chars vector for creating a strings column
 */
template <typename SizeAndExecuteFunction>
auto make_strings_children(SizeAndExecuteFunction size_and_exec_fn,
                           size_type strings_count,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
{
  return make_strings_children(size_and_exec_fn, strings_count, strings_count, stream, mr);
}

}  // namespace detail
}  // namespace strings
}  // namespace cudf
