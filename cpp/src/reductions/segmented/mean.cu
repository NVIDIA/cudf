/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compound.cuh"
#include "counts.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/reduction/detail/segmented_reduction_functions.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/transform.h>

#include <optional>

namespace cudf {
namespace reduction {
namespace detail {
namespace {

template <typename SumType, typename OutputType>
struct divide_by_count_fn {
  SumType const* sums;
  size_type const* counts;
  size_type const* offsets;

  __device__ OutputType operator()(size_type idx) const
  {
    auto const count = counts != nullptr ? counts[idx] : (offsets[idx + 1] - offsets[idx]);
    return count > 0 ? static_cast<OutputType>(sums[idx]) / static_cast<OutputType>(count)
                     : OutputType{0};
  }
};

template <typename SumType, typename OutputType>
std::unique_ptr<cudf::column> finalize_segmented_mean(std::unique_ptr<cudf::column> sums,
                                                      size_type const* counts,
                                                      size_type const* offsets,
                                                      cuda::stream_ref stream,
                                                      cudf::memory_resources mr)
{
  auto const num_segments = sums->size();
  if constexpr (std::is_same_v<SumType, OutputType>) {
    auto* data = sums->mutable_view().begin<OutputType>();
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{num_segments},
                      data,
                      divide_by_count_fn<SumType, OutputType>{data, counts, offsets});
    return sums;
  } else {
    auto const* d_sums    = sums->view().begin<SumType>();
    auto const null_count = sums->null_count();
    auto result           = make_fixed_width_column(
      data_type{type_to_id<OutputType>()}, num_segments, mask_state::UNALLOCATED, stream, mr);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr.as_temporary()),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{num_segments},
                      result->mutable_view().begin<OutputType>(),
                      divide_by_count_fn<SumType, OutputType>{d_sums, counts, offsets});
    if (sums->nullable()) {
      result->set_null_mask(cudf::detail::copy_bitmask(sums->view(), stream, mr), null_count);
    }
    return result;
  }
}

}  // namespace

// Delegate segmented_mean to `segmented_sum` + a fused cast/divide transform for all numeric
// types except INT64/UINT64, reusing `segmented/sum.cu`'s existing instantiations instead of
// compiling dedicated `op::mean` kernels for all 11 numeric types x 2 floating outputs x 2
// nullability paths. Narrower integers accumulate in int64_t inside `segmented_sum`, which
// cannot overflow for up to `size_type` max (2^31 - 1) elements. INT64 and UINT64 keep the
// floating-point `compound` path to avoid int64_t overflow and signed wrapping of uint64_t >= 2^63.
std::unique_ptr<cudf::column> segmented_mean(column_view const& col,
                                             device_span<size_type const> offsets,
                                             cudf::data_type const output_dtype,
                                             null_policy null_handling,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  CUDF_EXPECTS(cudf::is_numeric(col.type()),
               "Compound segmented reduction is not supported for non-numeric types");
  CUDF_EXPECTS(cudf::is_floating_point(output_dtype), "Unsupported output data type");

  using reducer            = compound::detail::compound_segmented_dispatcher<op::mean>;
  constexpr size_type ddof = 1;  // ddof is unused for mean
  if (col.type().id() == type_id::INT64) {
    return reducer{}.template operator()<int64_t>(
      col, offsets, output_dtype, null_handling, ddof, stream, mr);
  }
  if (col.type().id() == type_id::UINT64) {
    return reducer{}.template operator()<uint64_t>(
      col, offsets, output_dtype, null_handling, ddof, stream, mr);
  }

  // Request the native accumulator type from segmented_sum (int64_t for integers, float for
  // float->float, double otherwise) so segmented_sum avoids an intermediate cast kernel, and
  // allocate temporary intermediates in mr.as_temporary().
  auto const sum_dtype =
    cudf::is_integral(col.type()) || col.type().id() == type_id::BOOL8
      ? data_type{type_id::INT64}
      : (col.type() == output_dtype ? output_dtype : data_type{type_id::FLOAT64});
  auto const sum_mr = sum_dtype == output_dtype ? mr : mr.as_temporary();

  auto sums = cudf::reduction::detail::segmented_sum(
    col, offsets, sum_dtype, null_handling, std::nullopt, stream, sum_mr);
  if (sums->size() == 0) {
    return sum_dtype == output_dtype
             ? std::move(sums)
             : make_fixed_width_column(output_dtype, 0, mask_state::UNALLOCATED, stream, mr);
  }

  // When the input has no nulls, each segment's valid count is just offsets[i+1] - offsets[i],
  // avoiding a separate segmented_counts allocation and kernel launch.
  std::optional<cuda::device_buffer<size_type>> counts;
  size_type const* d_counts = nullptr;
  if (col.has_nulls()) {
    counts = cudf::reduction::detail::segmented_counts(
      col.null_mask(), true, offsets, null_handling, stream, mr.as_temporary());
    d_counts = counts->data();
  }

  auto const is_f64 = output_dtype.id() == type_id::FLOAT64;
  if (sum_dtype.id() == type_id::INT64) {
    return is_f64 ? finalize_segmented_mean<int64_t, double>(
                      std::move(sums), d_counts, offsets.data(), stream, mr)
                  : finalize_segmented_mean<int64_t, float>(
                      std::move(sums), d_counts, offsets.data(), stream, mr);
  }
  if (sum_dtype.id() == type_id::FLOAT64) {
    return is_f64 ? finalize_segmented_mean<double, double>(
                      std::move(sums), d_counts, offsets.data(), stream, mr)
                  : finalize_segmented_mean<double, float>(
                      std::move(sums), d_counts, offsets.data(), stream, mr);
  }
  return finalize_segmented_mean<float, float>(
    std::move(sums), d_counts, offsets.data(), stream, mr);
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
