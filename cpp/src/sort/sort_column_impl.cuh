/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "sort.hpp"
#include "sort_radix.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/indexalator.cuh>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/row_operator/common_utils.cuh>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/concepts>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/partition.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace cudf {
namespace detail {

/**
 * @brief Extracts the bytes of a string from an offset as an unsigned big-endian integer.
 *
 * Zero padding is order preserving. It can create a prefix tie between a short string and a
 * longer string containing zero bytes; comparing the tied rows resolves that case.
 */
template <typename PrefixKey>
struct string_prefix_extractor {
  static_assert(cuda::std::is_unsigned_v<PrefixKey>);
  static constexpr auto prefix_bytes  = static_cast<size_type>(sizeof(PrefixKey));
  static constexpr auto bits_per_byte = std::numeric_limits<uint8_t>::digits;

  __device__ PrefixKey operator()(size_type row, size_type offset) const
  {
    auto const string = d_column.element<string_view>(row);
    PrefixKey prefix  = 0;
    for (size_type byte = 0; byte < prefix_bytes; ++byte) {
      prefix <<= bits_per_byte;
      if (byte < string.size_bytes() - offset) {
        prefix |= static_cast<PrefixKey>(static_cast<uint8_t>(string.data()[offset + byte]));
      }
    }
    return prefix;
  }

  column_device_view const d_column;
};

/// Marks a prefix-sorted position that needs no comparison with its neighbours.
constexpr size_type no_tie = std::numeric_limits<size_type>::max();

/**
 * @brief Number of leading bytes a prefix-sorted row shares with the previous row.
 *
 * Returns `no_tie` when the two prefixes differ or the two strings are equal.
 */
template <typename PrefixKey>
struct common_prefix_with_previous {
  __device__ size_type operator()(size_type position) const
  {
    if (position == 0 or prefixes[position - 1] != prefixes[position]) { return no_tie; }
    auto const lhs = d_column.element<string_view>(rows[position - 1]);
    auto const rhs = d_column.element<string_view>(rows[position]);
    if (lhs == rhs) { return no_tie; }
    auto const size = cuda::std::min(lhs.size_bytes(), rhs.size_bytes());
    // Equal prefixes cover the first bytes.
    auto common = cuda::std::min(size, static_cast<size_type>(sizeof(PrefixKey)));
    while (common < size and lhs.data()[common] == rhs.data()[common]) {
      ++common;
    }
    return common;
  }

  column_device_view const d_column;
  PrefixKey const* prefixes;
  size_type const* rows;
};

/**
 * @brief Orders prefix-sorted positions whose prefixes tie.
 *
 * Positions with different prefixes are already in order. Positions with the same prefix belong
 * to one run and are compared after the bytes the whole run has in common: first by the cached
 * key holding the next bytes, then by length when either string ends inside that key, since the
 * zero-padded keys tie, then by the remaining bytes.
 *
 * Caching keys next to the sorted positions was inspired by Eiger
 * (https://arxiv.org/abs/2607.04489).
 */
template <typename PrefixKey>
struct tied_prefix_comparator {
  static constexpr auto key_bytes = static_cast<size_type>(sizeof(PrefixKey));

  __device__ bool operator()(size_type lhs, size_type rhs) const
  {
    if (prefixes[lhs] != prefixes[rhs]) { return lhs < rhs; }
    if (tied_keys[lhs] != tied_keys[rhs]) {
      return ascending ? tied_keys[lhs] < tied_keys[rhs] : tied_keys[lhs] > tied_keys[rhs];
    }
    auto const skip       = common_prefixes[lhs];
    auto const left       = d_column.element<string_view>(rows[lhs]);
    auto const right      = d_column.element<string_view>(rows[rhs]);
    auto const left_size  = left.size_bytes() - skip;
    auto const right_size = right.size_bytes() - skip;
    if (left_size <= key_bytes or right_size <= key_bytes) {
      return ascending ? left_size < right_size : right_size < left_size;
    }
    auto const left_suffix  = string_view{left.data() + skip + key_bytes, left_size - key_bytes};
    auto const right_suffix = string_view{right.data() + skip + key_bytes, right_size - key_bytes};
    return ascending ? left_suffix < right_suffix : right_suffix < left_suffix;
  }

  column_device_view const d_column;
  PrefixKey const* prefixes;
  size_type const* rows;
  size_type const* common_prefixes;
  PrefixKey const* tied_keys;
  bool ascending;
};

/**
 * @brief Comparator functor needed for single column sort.
 *
 * @tparam Column element type.
 */
template <typename T>
struct simple_comparator {
  __device__ bool operator()(size_type lhs, size_type rhs)
  {
    if (has_nulls) {
      bool const lhs_null{d_column.is_null(lhs)};
      bool const rhs_null{d_column.is_null(rhs)};
      if (lhs_null || rhs_null) {
        return null_compare(lhs_null, rhs_null, null_precedence) ==
               (ascending ? weak_ordering::LESS : weak_ordering::GREATER);
      }
    }

    auto const left_element  = d_column.element<T>(lhs);
    auto const right_element = d_column.element<T>(rhs);
    return relational_compare(left_element, right_element) ==
           (ascending ? weak_ordering::LESS : weak_ordering::GREATER);
  }
  column_device_view const d_column;
  bool has_nulls;
  bool ascending;
  null_order null_precedence{};
};

template <sort_method method>
struct column_sorted_order_fn {
 private:
  template <typename Comparator>
  void merge_sort(mutable_column_view& indices,
                  Comparator comp,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
  {
    auto in_keys  = cuda::counting_iterator<cudf::size_type>{0};
    auto out_keys = indices.begin<size_type>();
    auto env      = cudf::detail::make_env(stream, mr);
    if constexpr (method == sort_method::STABLE) {
      CUDF_CUDA_TRY(
        cub::DeviceMergeSort::StableSortKeysCopy(in_keys, out_keys, indices.size(), comp, env));
    } else {
      CUDF_CUDA_TRY(
        cub::DeviceMergeSort::SortKeysCopy(in_keys, out_keys, indices.size(), comp, env));
    }
  }

  template <typename PrefixKey>
  void prefix_sorted_order(column_view const& input,
                           mutable_column_view& indices,
                           bool ascending,
                           null_order null_precedence,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
  {
    auto const size    = input.size();
    auto const temp_mr = mr.get_temporary_mr();
    auto const exec    = cudf::detail::exec_policy_nosync(stream, mr);
    auto const rows    = cuda::counting_iterator<cudf::size_type>{0};
    // A non-null strings column with no chars buffer contains only empty strings. Checking the
    // buffer pointer avoids the host synchronization required to read the terminal offset.
    auto const all_values_equal =
      not input.has_nulls() and strings_column_view{input}.chars_begin(stream) == nullptr;
    if (size < 2 or input.null_count() == size or all_values_equal) {
      thrust::sequence(exec, indices.begin<size_type>(), indices.end<size_type>(), size_type{0});
      return;
    }

    auto const env         = cudf::detail::make_env(stream, mr);
    auto const keys        = column_device_view::create(input, stream, temp_mr);
    auto const num_valid   = size - input.null_count();
    auto const nulls_first = (null_precedence == null_order::BEFORE) == ascending;
    auto* const valid_out  = indices.begin<size_type>() + (nulls_first ? input.null_count() : 0);
    auto* const null_out   = indices.begin<size_type>() + (nulls_first ? 0 : num_valid);

    // Radix sort the valid rows by prefix, with the output as one of the two row buffers.
    auto prefixes     = cuda::device_buffer<PrefixKey>(stream, temp_mr, num_valid, cuda::no_init);
    auto prefixes_alt = cuda::device_buffer<PrefixKey>(stream, temp_mr, num_valid, cuda::no_init);
    auto rows_alt     = cuda::device_buffer<size_type>(stream, temp_mr, num_valid, cuda::no_init);
    thrust::stable_partition_copy(exec,
                                  rows,
                                  rows + size,
                                  cudf::detail::make_validity_iterator<true>(*keys),
                                  valid_out,
                                  null_out,
                                  cuda::std::identity{});
    thrust::transform(exec,
                      valid_out,
                      valid_out + num_valid,
                      cuda::constant_iterator<size_type>{0},
                      prefixes.begin(),
                      string_prefix_extractor<PrefixKey>{*keys});
    auto prefix_buffers = cub::DoubleBuffer<PrefixKey>{prefixes.data(), prefixes_alt.data()};
    auto row_buffers    = cub::DoubleBuffer<size_type>{valid_out, rows_alt.data()};
    auto const bits     = std::numeric_limits<PrefixKey>::digits;
    CUDF_CUDA_TRY(ascending ? cub::DeviceRadixSort::SortPairs(
                                prefix_buffers, row_buffers, num_valid, 0, bits, env)
                            : cub::DeviceRadixSort::SortPairsDescending(
                                prefix_buffers, row_buffers, num_valid, 0, bits, env));
    auto const* sorted_prefixes = prefix_buffers.Current();
    if (row_buffers.Current() != valid_out) {
      thrust::copy_n(exec, row_buffers.Current(), num_valid, valid_out);
    }

    // A run of tied prefixes that holds different strings is not ordered yet. Both scans give
    // every position of such a run the number of bytes the whole run has in common.
    auto common = cuda::device_buffer<size_type>(stream, temp_mr, num_valid, cuda::no_init);
    thrust::transform(exec,
                      rows,
                      rows + num_valid,
                      common.begin(),
                      common_prefix_with_previous<PrefixKey>{*keys, sorted_prefixes, valid_out});
    thrust::inclusive_scan_by_key(exec,
                                  sorted_prefixes,
                                  sorted_prefixes + num_valid,
                                  common.begin(),
                                  common.begin(),
                                  cuda::std::equal_to{},
                                  cuda::minimum{});
    thrust::inclusive_scan_by_key(exec,
                                  cuda::std::make_reverse_iterator(sorted_prefixes + num_valid),
                                  cuda::std::make_reverse_iterator(sorted_prefixes),
                                  cuda::std::make_reverse_iterator(common.end()),
                                  cuda::std::make_reverse_iterator(common.end()),
                                  cuda::std::equal_to{},
                                  cuda::minimum{});

    // Those rows already sit in the right range of positions, so sorting their positions by
    // comparison says which row each position takes.
    auto const num_tied = num_valid - thrust::count(exec, common.begin(), common.end(), no_tie);
    auto tied           = cuda::device_buffer<size_type>(stream, temp_mr, num_tied, cuda::no_init);
    thrust::remove_copy_if(
      exec, rows, rows + num_valid, common.begin(), tied.begin(), cuda::equal_to_value{no_tie});
    // The radix sort's spare prefix buffer caches each tied row's key after the common prefix.
    auto* const tied_keys = prefix_buffers.Alternate();
    thrust::transform(exec,
                      cuda::make_permutation_iterator(valid_out, tied.begin()),
                      cuda::make_permutation_iterator(valid_out, tied.end()),
                      cuda::make_permutation_iterator(common.begin(), tied.begin()),
                      cuda::make_permutation_iterator(tied_keys, tied.begin()),
                      string_prefix_extractor<PrefixKey>{*keys});
    CUDF_CUDA_TRY(cub::DeviceMergeSort::StableSortKeysCopy(
      tied.begin(),
      rows_alt.begin(),
      num_tied,
      tied_prefix_comparator<PrefixKey>{
        *keys, sorted_prefixes, valid_out, common.data(), tied_keys, ascending},
      env));
    // The rows are read from the output, so gather them all, into a buffer no longer needed,
    // before writing any.
    thrust::gather(exec, rows_alt.begin(), rows_alt.begin() + num_tied, valid_out, common.begin());
    thrust::scatter(exec, common.begin(), common.begin() + num_tied, tied.begin(), valid_out);
  }

 public:
  /**
   * @brief Sorts a single column with a relationally comparable type.
   *
   * This is used when a comparator is required.
   *
   * @param input Column to sort
   * @param indices Output sorted indices
   * @param ascending True if sort order is ascending
   * @param null_precedence How null rows are to be ordered
   * @param stream CUDA stream used for device memory operations and kernel launches
   */
  template <typename T>
  void sorted_order(column_view const& input,
                    mutable_column_view& indices,
                    bool ascending,
                    null_order null_precedence,
                    cuda::stream_ref stream,
                    cudf::memory_resources mr)
  {
    if constexpr (std::is_same_v<T, string_view>) {
      prefix_sorted_order<uint64_t>(input, indices, ascending, null_precedence, stream, mr);
    } else {
      auto keys = column_device_view::create(input, stream, mr.get_temporary_mr());
      auto comp = simple_comparator<T>{*keys, input.has_nulls(), ascending, null_precedence};
      merge_sort(indices, comp, stream, mr);
    }
  }

  template <cuda::std::totally_ordered T>
    requires(not cudf::concepts::dictionary<T>)
  void operator()(column_view const& input,
                  mutable_column_view& indices,
                  bool ascending,
                  null_order null_precedence,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
  {
    sorted_order<T>(input, indices, ascending, null_precedence, stream, mr);
  }

  template <typename T>
    requires(not cuda::std::totally_ordered<T> and not cudf::concepts::dictionary<T>)
  void operator()(column_view const&,
                  mutable_column_view&,
                  bool,
                  null_order,
                  cuda::stream_ref,
                  cudf::memory_resources)
  {
    CUDF_FAIL("Column type must be relationally comparable");
  }

  template <cudf::concepts::dictionary T>
  void operator()(column_view const& input,
                  mutable_column_view& indices,
                  bool ascending,
                  null_order null_precedence,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
  {
    auto const keys = dictionary_column_view(input).keys();
    // For the keys we do an arg-sort of arg-sort to get the rank and use that as a map
    // to sort the indices in rank order.
    // First, get sorted-order of just the keys (slow but expect keys.size <<< indices.size)
    auto ordered_indices = cudf::detail::sorted_order<method>(
      keys, order::ASCENDING, null_precedence, stream, mr.as_temporary());
    // Now, sort the ordered indices to get their ordered positions (very fast integer sort)
    ordered_indices = cudf::detail::sorted_order<method>(
      ordered_indices->view(), order::ASCENDING, null_precedence, stream, mr.as_temporary());
    // And use the result as a map over the dictionary indices.
    // The annotated indices include the input's offset and null mask; null rows are not
    // used to access the map since their index values are undefined (and the keys may be empty)
    auto map = ordered_indices->view().template data<size_type>();
    auto itr = cudf::detail::indexalator_factory::make_input_optional_iterator(
      dictionary_column_view(input).get_indices_annotated());
    auto mapped_indices =
      cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), input.size(), cuda::no_init);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      itr,
                      itr + input.size(),
                      mapped_indices.begin(),
                      cuda::proclaim_return_type<size_type>(
                        [map] __device__(cuda::std::optional<size_type> const& idx) -> size_type {
                          return idx.has_value() ? map[idx.value()] : size_type{0};
                        }));

    // The mapped values begin at offset 0 so the null mask of a sliced input must be copied
    // to align with them
    auto const copy_mask = input.offset() > 0 && input.has_nulls();
    auto const null_mask = copy_mask ? cudf::detail::copy_bitmask(input, stream, mr.as_temporary())
                                     : cuda::device_buffer<bitmask_type>(
                                         stream, mr.get_temporary_mr(), 0, cuda::no_init);
    auto const d_null_mask = copy_mask ? null_mask.data() : input.null_mask();

    // Finally, sort-order the dictionary indices using mapped values
    auto mapped_view = column_view(data_type{type_to_id<size_type>()},
                                   input.size(),
                                   mapped_indices.data(),
                                   d_null_mask,
                                   input.null_count());
    // these should be very fast since they are sorting integers
    if (input.has_nulls()) {
      sorted_order<size_type>(mapped_view, indices, ascending, null_precedence, stream, mr);
    } else {
      sorted_order_radix(mapped_view, indices, ascending, stream, mr);
    }
  }
};

}  // namespace detail
}  // namespace cudf
