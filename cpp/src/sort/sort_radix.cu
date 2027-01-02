/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "sort_radix.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/std/concepts>
#include <cuda/stream>
#include <thrust/transform.h>

namespace cudf {
namespace detail {
namespace {

struct bool_to_size_type_fn {
  __device__ size_type operator()(bool v) const { return static_cast<size_type>(v); }
};

struct fill_sorted_bool_fn {
  size_type const* d_num_true;
  size_type n;
  bool ascending;

  __device__ bool operator()(size_type idx) const
  {
    auto const num_true    = *d_num_true;
    auto const first_count = ascending ? (n - num_true) : num_true;
    return (idx < first_count) ? !ascending : ascending;
  }
};

/**
 * @brief Sorts fixed-width columns using cub radix sort
 *
 * Should not be used if `input.has_nulls()==true`
 */
struct sort_radix_fn {
  column_view const input;     // input column to sort
  mutable_column_view output;  // output sorted
  bool ascending;              // true if ascending sort
  cuda::stream_ref stream;     // stream for allocations and kernel launches
  cudf::memory_resources mr;   // temporary allocations

  template <typename T>
  void sort_radix()
  {
    auto d_in          = input.data<T>();
    auto d_out         = output.data<T>();
    auto const end_bit = sizeof(T) * 8;
    auto const sv      = stream.get();
    auto const n       = input.size();
    // cub radix sort implementation is always stable
    std::size_t tmp_bytes = 0;
    if (ascending) {
      cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, d_in, d_out, n, 0, end_bit, sv);
      auto tmp_stg =
        cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
      cub::DeviceRadixSort::SortKeys(tmp_stg.data(), tmp_bytes, d_in, d_out, n, 0, end_bit, sv);
    } else {
      cub::DeviceRadixSort::SortKeysDescending(nullptr, tmp_bytes, d_in, d_out, n, 0, end_bit, sv);
      auto tmp_stg =
        cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
      cub::DeviceRadixSort::SortKeysDescending(
        tmp_stg.data(), tmp_bytes, d_in, d_out, n, 0, end_bit, sv);
    }
  }

  template <cuda::std::floating_point T>
  void operator()()
  {
    auto pair_in = cuda::device_buffer<float_pair<T>>(
      stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    auto d_in     = pair_in.data();
    auto pair_out = cuda::device_buffer<float_pair<T>>(
      stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    auto d_out = pair_out.data();

    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{input.size()},
                      d_in,
                      float_to_pair_fn<T>{input.begin<T>(), input.size(), ascending});

    auto const decomposer = float_decomposer<T>{};
    auto const end_bit    = sizeof(float_pair<T>) * 8;
    auto const sv         = stream.get();
    auto const n          = input.size();
    // Sort ascending; descending direction is encoded by `float_to_pair_fn` and decoded below.
    std::size_t tmp_bytes = 0;
    cub::DeviceRadixSort::SortKeys(nullptr, tmp_bytes, d_in, d_out, n, decomposer, 0, end_bit, sv);
    auto tmp_stg =
      cuda::device_buffer<std::byte>(stream, mr.get_temporary_mr(), tmp_bytes, cuda::no_init);
    cub::DeviceRadixSort::SortKeys(
      tmp_stg.data(), tmp_bytes, d_in, d_out, n, decomposer, 0, end_bit, sv);

    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      d_out,
                      d_out + input.size(),
                      output.begin<T>(),
                      pair_to_float_fn<T>{ascending});
  }

  // Only boolean values matter for sort_radix: count trues asynchronously on device and write the
  // sorted output in one pass, avoiding bool DeviceRadixSort instantiations and host syncs.
  template <typename T>
    requires(cuda::std::same_as<T, bool>)
  void operator()()
  {
    auto const n = input.size();
    cudf::detail::device_scalar<size_type> d_num_true{0, stream, mr.get_temporary_mr()};
    auto const bool_counts = cuda::transform_iterator(input.begin<bool>(), bool_to_size_type_fn{});
    CUDF_CUDA_TRY(cub::DeviceReduce::Sum(
      bool_counts, d_num_true.data(), n, cudf::detail::make_env(stream, mr)));
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{n},
                      output.begin<bool>(),
                      fill_sorted_bool_fn{d_num_true.data(), n, ascending});
  }

  template <cudf::concepts::chrono T>
  void operator()()
  {
    using rep_type = typename T::rep;
    sort_radix<rep_type>();
  }

  template <cudf::concepts::fixed_width T>
  void operator()()
    requires(not cudf::concepts::chrono<T> and not cuda::std::floating_point<T> and
             not cuda::std::same_as<T, bool>)
  {
    sort_radix<T>();
  }

  template <typename T>
  void operator()()
    requires(not cudf::concepts::fixed_width<T>)
  {
    CUDF_UNREACHABLE("invalid type for faster sort");
  }
};

}  // namespace

bool is_radix_sortable(column_view const& column)
{
  return !column.has_nulls() && cudf::is_fixed_width(column.type());
}

std::unique_ptr<column> sort_radix(column_view const& input,
                                   bool ascending,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  auto result   = std::make_unique<column>(input, stream, mr);
  auto out_view = result->mutable_view();
  cudf::type_dispatcher<dispatch_storage_type>(
    input.type(), sort_radix_fn{input, out_view, ascending, stream, mr});
  return result;
}

}  // namespace detail
}  // namespace cudf
