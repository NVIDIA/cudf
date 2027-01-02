/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sort_radix.cuh"
#include "sort_radix.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_partition.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/std/utility>
#include <cuda/stream>
#include <thrust/for_each.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

namespace cudf {
namespace detail {
namespace {

struct bool_row_matches_fn {
  bool const* values;
  bool first_val;

  __device__ bool operator()(size_type row) const
  {
    return static_cast<bool>(values[row]) == first_val;
  }
};

struct reverse_suffix_fn {
  size_type* data;
  size_type const* d_start;
  size_type n;

  __device__ void operator()(size_type i) const
  {
    auto const start = *d_start;
    auto const len   = n - start;
    if (i < len / 2) { cuda::std::swap(data[start + i], data[n - 1 - i]); }
  }
};

template <typename F>
struct float_to_pair_and_seq {
  float_to_pair_fn<F> to_pair;
  __device__ cuda::std::pair<float_pair<F>, size_type> operator()(cudf::size_type idx) const
  {
    return {to_pair(idx), idx};
  }
};

/**
 * @brief Sorts fixed-width columns using faster thrust sort
 *
 * Should not be called if `input.has_nulls()==true`
 */
struct sorted_order_radix_fn {
  column_view const& input;      // keys to sort
  mutable_column_view& indices;  // output of sort
  bool ascending;                // true for ascending sort
  cuda::stream_ref stream;       // for allocation and kernel launches
  cudf::memory_resources mr;     // temporary allocations

  template <typename T>
  void radix_sort()
  {
    auto d_in = input.begin<T>();
    auto output =
      cuda::device_buffer<T>(stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    auto d_out = output.data();  // not returned
    auto seqs  = cuda::device_buffer<cudf::size_type>(
      stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    thrust::sequence(cudf::detail::exec_policy_nosync(stream, mr), seqs.begin(), seqs.end(), 0);
    auto dv_in  = seqs.data();
    auto dv_out = indices.begin<cudf::size_type>();

    auto const n       = input.size();
    auto const sv      = stream.get();
    auto const end_bit = sizeof(T) * 8;

    // cub radix sort implementation is always stable
    std::size_t tmp_bytes = 0;
    if (ascending) {
      cub::DeviceRadixSort::SortPairs(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv);
      auto tmp_stg =
        cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
      cub::DeviceRadixSort::SortPairs(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv);
    } else {
      cub::DeviceRadixSort::SortPairsDescending(
        nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv);
      auto tmp_stg =
        cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
      cub::DeviceRadixSort::SortPairsDescending(
        tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, 0, end_bit, sv);
    }
  }

  template <cuda::std::floating_point T>
  void operator()()
  {
    auto pair_in = cuda::device_buffer<float_pair<T>>(
      stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    auto d_in = pair_in.data();
    // pair_out/d_out is not returned to the caller but used as an intermediate
    auto pair_out = cuda::device_buffer<float_pair<T>>(
      stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    auto d_out = pair_out.data();
    auto vals =
      cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), indices.size(), cuda::no_init);
    auto dv_in  = vals.data();
    auto dv_out = indices.begin<cudf::size_type>();

    auto zip_out = cuda::make_zip_iterator(d_in, dv_in);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{input.size()},
                      zip_out,
                      float_to_pair_and_seq<T>{{input.begin<T>(), input.size(), ascending}});

    auto const decomposer = float_decomposer<T>{};
    auto const end_bit    = sizeof(float_pair<T>) * 8;
    auto const sv         = stream.get();
    auto const n          = input.size();
    // Sort ascending; descending direction is encoded by `float_to_pair_fn`.
    std::size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
      nullptr, tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv);
    auto tmp_stg =
      cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
    cub::DeviceRadixSort::SortPairs(
      tmp_stg.data(), tmp_bytes, d_in, d_out, dv_in, dv_out, n, decomposer, 0, end_bit, sv);
  }

  // Partition row indices in one async CUB pass and reverse the rejected suffix on-device to
  // preserve stability without host stream synchronizations or bool DeviceRadixSort kernels.
  template <typename T>
    requires(cuda::std::same_as<T, bool>)
  void operator()()
  {
    auto const n         = input.size();
    auto* dv_out         = indices.begin<size_type>();
    auto const first_val = !ascending;
    cudf::detail::device_scalar<size_type> d_num_selected{0, stream, mr.get_temporary_mr()};
    CUDF_CUDA_TRY(cub::DevicePartition::If(cuda::counting_iterator<size_type>{0},
                                           dv_out,
                                           d_num_selected.data(),
                                           n,
                                           bool_row_matches_fn{input.begin<bool>(), first_val},
                                           cudf::detail::make_env(stream, mr)));
    thrust::for_each_n(cudf::detail::exec_policy_nosync(stream, mr),
                       cuda::counting_iterator<size_type>{0},
                       n / 2,
                       reverse_suffix_fn{dv_out, d_num_selected.data(), n});
  }

  template <cudf::concepts::chrono T>
  void operator()()
  {
    using rep_type = typename T::rep;
    radix_sort<rep_type>();
  }

  template <cudf::concepts::fixed_width T>
  void operator()()
    requires(not cudf::concepts::chrono<T> and not cuda::std::floating_point<T> and
             not cuda::std::same_as<T, bool>)
  {
    radix_sort<T>();
  }

  template <typename T>
  void operator()()
  {
    CUDF_UNREACHABLE("invalid type for radix sort");
  }
};
}  // namespace

/**
 * @brief Sort indices of a single column.
 *
 * This API offers fast sorting for most primitive types.
 *
 * @param input Column to sort
 * @param indices The result of the sort
 * @param ascending Sort order
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Memory resources; only the temporary resource is used
 */
void sorted_order_radix(column_view const& input,
                        mutable_column_view& indices,
                        bool ascending,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr)
{
  cudf::type_dispatcher<dispatch_storage_type>(
    input.type(), sorted_order_radix_fn{input, indices, ascending, stream, mr});
}
}  // namespace detail
}  // namespace cudf
