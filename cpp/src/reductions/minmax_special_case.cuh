/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "nested_types_extrema_utils.cuh"

#include <cudf/detail/copy.hpp>
#include <cudf/detail/utilities/cast_functor.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/reduction/detail/reduction_functions.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/reduce.h>

#include <functional>
#include <optional>

namespace cudf::reduction::detail {

/**
 * @brief The columns whose MIN or MAX is not reduced with the `min` or `max` leaf: nested
 * columns, whose extremum is the row that a reduction of the row indices with the row
 * comparator selects.
 *
 * @tparam K MIN or MAX
 */
template <aggregation::Kind K>
  requires(K == aggregation::MIN or K == aggregation::MAX)
struct minmax_special_case {
  static std::unique_ptr<scalar> reduce(column_view const& col,
                                        data_type output_dtype,
                                        std::optional<std::reference_wrapper<scalar const>> init,
                                        reduce_aggregation const&,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
  {
    if (col.size() == col.null_count() or not cudf::is_nested(col.type())) { return nullptr; }
    CUDF_EXPECTS(col.type() == output_dtype,
                 "MIN and MAX require the output type to match the column type");
    CUDF_EXPECTS(!init.has_value(), "Initial value not supported for nested type reductions");

    // Reduce to the ARGMIN/ARGMAX index, then return the element at that index.
    auto const binop_generator = cudf::reduction::detail::arg_minmax_binop_generator::create<K>(
      col, stream, mr.as_temporary());
    auto const binary_op  = cudf::detail::cast_functor<size_type>(binop_generator.binop());
    auto const minmax_idx = thrust::reduce(cudf::detail::exec_policy_nosync(stream, mr),
                                           cuda::counting_iterator<cudf::size_type>{0},
                                           cuda::counting_iterator{col.size()},
                                           size_type{0},
                                           binary_op);
    return cudf::detail::get_element(col, minmax_idx, stream, mr);
  }
};

}  // namespace cudf::reduction::detail
