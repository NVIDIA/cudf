/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/gather.hpp>
#include <cudf/detail/indexalator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/detail/encode.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/stream>
#include <thrust/tabulate.h>

namespace cudf {
namespace dictionary {
namespace detail {
namespace {
struct indices_handler_fn {
  cudf::detail::input_indexalator const d_iterator;
  column_device_view const d_indices;
  size_type oob_index;  // out-of-bounds index identifies nulls
  __device__ size_type operator()(size_type idx) const
  {
    return d_indices.is_null(idx) ? oob_index : d_iterator[idx];
  }
};
}  // namespace

/**
 * @brief Decode a column from a dictionary.
 */
std::unique_ptr<column> decode(dictionary_column_view const& source,
                               cuda::stream_ref stream,
                               memory_resources mr)
{
  if (source.is_empty()) return make_empty_column(type_id::EMPTY);

  // annotated indices include the offset, size and bitmask from it's parent
  auto const indices = source.get_indices_annotated();

  // Zero-copy fast path for any index type when there are no nulls or keys are fixed-width: an
  // in-bounds garbage index at a null row is harmlessly overwritten by the copied null mask and
  // out-of-bounds indices are skipped by NULLIFY. Variable-width keys take the fallback so null
  // rows cannot gather arbitrarily large garbage strings/lists.
  std::unique_ptr<table> table_result;
  if (!source.has_nulls() || is_fixed_width(source.keys().type())) {
    auto const policy =
      source.has_nulls() ? out_of_bounds_policy::NULLIFY : out_of_bounds_policy::DONT_CHECK;
    // gather rejects maps with nulls, so drop the mask (reapplied to the output below)
    auto const gather_map =
      column_view(indices.type(), indices.size(), indices.head(), nullptr, 0, indices.offset());
    table_result = cudf::detail::gather(table_view{{source.keys()}},
                                        gather_map,
                                        policy,
                                        cudf::negative_index_policy::NOT_ALLOWED,
                                        stream,
                                        mr);
  } else {
    auto const d_indices  = column_device_view::create(indices, stream, mr.get_temporary_mr());
    auto const d_iterator = cudf::detail::indexalator_factory::make_input_iterator(indices);

    cuda::device_buffer<size_type> gather_map{
      stream, mr.get_temporary_mr(), static_cast<std::size_t>(source.size()), cuda::no_init};
    thrust::tabulate(cudf::detail::exec_policy_nosync(stream, mr),
                     gather_map.begin(),
                     gather_map.end(),
                     indices_handler_fn{d_iterator, *d_indices, source.keys().size()});

    table_result =
      cudf::detail::gather(table_view{{source.keys()}},
                           cudf::device_span<size_type const>{gather_map.data(), gather_map.size()},
                           cudf::out_of_bounds_policy::NULLIFY,
                           cudf::negative_index_policy::NOT_ALLOWED,
                           stream,
                           mr);
  }
  auto table_column  = table_result->release();
  auto output_column = std::unique_ptr<column>(std::move(table_column.front()));

  // apply any nulls to the output column
  output_column->set_null_mask(cudf::detail::copy_bitmask(source.parent(), stream, mr),
                               source.null_count());

  return output_column;
}

}  // namespace detail

std::unique_ptr<column> decode(dictionary_column_view const& source,
                               cuda::stream_ref stream,
                               memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::decode(source, stream, mr);
}

}  // namespace dictionary
}  // namespace cudf
