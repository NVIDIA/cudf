/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compound.cuh"

#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/stream>

namespace cudf {
namespace reduction {
namespace detail {
namespace {

template <typename OutputType>
struct divide_scalar_by_count {
  OutputType* d_val;
  size_type valid_count;

  __device__ void operator()() const { *d_val = *d_val / static_cast<OutputType>(valid_count); }
};

}  // namespace

// Delegate mean to `sum` + a single-thread scalar division for all numeric types except
// INT64/UINT64, reusing `sum`'s existing instantiations instead of compiling dedicated
// `op::mean` kernels for all 11 numeric types x 2 floating outputs x 3 iterator forms.
// Narrower integers accumulate in int64_t inside `sum`, which cannot overflow for up to
// `size_type` max (2^31 - 1) elements (even for UINT32: (2^31 - 1) * (2^32 - 1) < INT64_MAX).
// INT64 and UINT64 keep the floating-point `compound` path to avoid int64_t overflow and
// signed wrapping of uint64_t values >= 2^63.
std::unique_ptr<cudf::scalar> mean(column_view const& col,
                                   cudf::data_type const output_dtype,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  auto const col_type =
    cudf::is_dictionary(col.type()) ? dictionary_column_view(col).keys().type() : col.type();
  CUDF_EXPECTS(cudf::is_numeric(col_type),
               "Reduction operators other than `min` and `max` are not supported for "
               "non-arithmetic types");
  CUDF_EXPECTS(cudf::is_floating_point(output_dtype), "Unsupported output data type");

  using reducer = compound::detail::element_type_dispatcher<op::mean>;
  if (col_type.id() == type_id::INT64) {
    return reducer{}.template operator()<int64_t>(col, output_dtype, 1, stream, mr);
  }
  if (col_type.id() == type_id::UINT64) {
    return reducer{}.template operator()<uint64_t>(col, output_dtype, 1, stream, mr);
  }

  auto const valid_count = col.size() - col.null_count();
  if (valid_count == 0) {
    auto result = cudf::make_fixed_width_scalar(output_dtype, stream, mr);
    result->set_valid_async(false, stream);
    return result;
  }

  auto result = cudf::reduction::detail::sum(col, output_dtype, std::nullopt, stream, mr);
  if (output_dtype.id() == type_id::FLOAT64) {
    auto* s = static_cast<numeric_scalar<double>*>(result.get());
    cudf::detail::device_single_thread(divide_scalar_by_count<double>{s->data(), valid_count},
                                       stream);
  } else {
    auto* s = static_cast<numeric_scalar<float>*>(result.get());
    cudf::detail::device_single_thread(divide_scalar_by_count<float>{s->data(), valid_count},
                                       stream);
  }
  return result;
}

}  // namespace detail
}  // namespace reduction
}  // namespace cudf
