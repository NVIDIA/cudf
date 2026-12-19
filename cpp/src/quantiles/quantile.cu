/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "quantiles/quantiles_util.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/sorting.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/dictionary/detail/iterator.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/quantiles.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/transform.h>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace cudf {
namespace detail {
namespace {

// Unifies sorted (indices == nullptr) and indirect (indices != nullptr) lookup so each type
// instantiates half as many quantile kernels; the null check takes the same branch on every thread.
struct ordered_index_lookup {
  size_type const* indices;

  __device__ size_type operator()(size_type i) const { return indices != nullptr ? indices[i] : i; }
};

template <bool exact>
struct quantile_functor {
  size_type const* ordered_indices;
  size_type size;
  std::vector<double> const& q;
  cuda::device_buffer<double> const* q_device;
  interpolation interp;
  column_device_view const* d_input;
  cuda::stream_ref stream;
  cudf::memory_resources mr;

  template <typename T>
  std::unique_ptr<column> operator()(column_view const& input)
    requires(not cudf::concepts::arithmetic<T> and not cudf::concepts::fixed_point<T>)
  {
    CUDF_FAIL("quantile does not support non-numeric types");
  }

  template <typename T>
  std::unique_ptr<column> operator()(column_view const& input)
    requires(cudf::concepts::arithmetic<T> or cudf::concepts::fixed_point<T>)
  {
    using StorageType = cudf::device_storage_type_t<T>;
    using ExactResult = std::conditional_t<exact and not cudf::concepts::fixed_point<T>, double, T>;
    using StorageResult = cudf::device_storage_type_t<ExactResult>;

    auto const type =
      is_fixed_point(input.type()) ? input.type() : data_type{type_to_id<StorageResult>()};
    auto output = make_fixed_width_column(type, q.size(), mask_state::UNALLOCATED, stream, mr);

    if (output->size() == 0) { return output; }

    if (input.is_empty()) {
      auto mask = cudf::detail::create_null_mask(output->size(), mask_state::ALL_NULL, stream, mr);
      output->set_null_mask(std::move(mask), output->size());
      return output;
    }

    auto d_output = mutable_column_device_view::create(output->mutable_view(), stream);
    auto idx_iter = cudf::detail::make_counting_transform_iterator(
      size_type{0}, ordered_index_lookup{ordered_indices});

    if (!cudf::is_dictionary(input.type())) {
      auto sorted_data = cuda::make_permutation_iterator(input.data<StorageType>(), idx_iter);
      thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                        q_device->begin(),
                        q_device->end(),
                        d_output->template begin<StorageResult>(),
                        cuda::proclaim_return_type<StorageResult>(
                          [sorted_data, interp = interp, size = size] __device__(double q_val) {
                            return select_quantile_data<StorageResult>(
                              sorted_data, size, q_val, interp);
                          }));
    } else {
      auto sorted_data = cuda::make_permutation_iterator(
        dictionary::detail::make_dictionary_iterator<T>(*d_input), idx_iter);
      thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                        q_device->begin(),
                        q_device->end(),
                        d_output->template begin<StorageResult>(),
                        cuda::proclaim_return_type<StorageResult>(
                          [sorted_data, interp = interp, size = size] __device__(double q_val) {
                            return select_quantile_data<StorageResult>(
                              sorted_data, size, q_val, interp);
                          }));
    }

    return output;
  }
};

}  // namespace

std::unique_ptr<column> quantile(column_view const& input,
                                 std::vector<double> const& q,
                                 interpolation interp,
                                 column_view const& indices,
                                 bool exact,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  size_type const* ordered_indices = nullptr;
  size_type size                   = input.size();
  if (!indices.is_empty()) {
    CUDF_EXPECTS(indices.type() == data_type{type_to_id<size_type>()},
                 "`indices` type must be `INT32`.");
    ordered_indices = indices.begin<size_type>();
    size            = indices.size();
  }

  auto const input_type       = cudf::is_dictionary(input.type()) && !input.is_empty()
                                  ? dictionary_column_view(input).keys().type()
                                  : input.type();
  auto const need_device_work = !q.empty() && !input.is_empty() &&
                                (cudf::is_numeric(input_type) || cudf::is_fixed_point(input_type));

  // Avoid uploading `q` (and syncing the stream) on empty or unsupported-type inputs.
  std::optional<cuda::device_buffer<double>> q_device;
  if (need_device_work) {
    q_device.emplace(cudf::detail::make_device_buffer(q, stream, mr.as_temporary()));
  }

  // Non-dictionary, non-nullable inputs read `input.data()` directly without a device view;
  // otherwise build `column_device_view` once and share it between data and validity selection.
  auto const need_d_input =
    need_device_work && (cudf::is_dictionary(input.type()) || input.nullable());
  auto d_input_ptr =
    need_d_input ? column_device_view::create(input, stream, mr.as_temporary())
                 : std::unique_ptr<column_device_view, std::function<void(column_device_view*)>>{};

  auto const* q_device_ptr = q_device.has_value() ? &(*q_device) : nullptr;
  auto output =
    exact ? type_dispatcher(
              input_type,
              quantile_functor<true>{
                ordered_indices, size, q, q_device_ptr, interp, d_input_ptr.get(), stream, mr},
              input)
          : type_dispatcher(
              input_type,
              quantile_functor<false>{
                ordered_indices, size, q, q_device_ptr, interp, d_input_ptr.get(), stream, mr},
              input);

  // Validity selection does not depend on the element type; hoisting `valid_if` outside
  // `type_dispatcher` collapses 56 per-(type, exact, iterator) instantiations into 1.
  if (need_device_work && input.nullable()) {
    auto sorted_validity = cudf::detail::make_counting_transform_iterator(
      size_type{0},
      cuda::proclaim_return_type<bool>(
        [input = *d_input_ptr, lookup = ordered_index_lookup{ordered_indices}] __device__(
          size_type i) { return input.is_valid_nocheck(lookup(i)); }));

    auto [mask, null_count] = valid_if(
      q_device->begin(),
      q_device->end(),
      [sorted_validity, interp = interp, size = size] __device__(double q_val) {
        return select_quantile_validity(sorted_validity, size, q_val, interp);
      },
      stream,
      mr);

    output->set_null_mask(std::move(mask), null_count);
  }

  return output;
}

}  // namespace detail

std::unique_ptr<column> quantile(column_view const& input,
                                 std::vector<double> const& q,
                                 interpolation interp,
                                 column_view const& ordered_indices,
                                 bool exact,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::quantile(input, q, interp, ordered_indices, exact, stream, mr);
}

}  // namespace cudf
