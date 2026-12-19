/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strings/regex/regex_program_impl.hpp"
#include "strings/regex/utilities.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/extract.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/buffer>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/optional>
#include <cuda/stream>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>

namespace cudf {
namespace strings {
namespace detail {

namespace {

/**
 * @brief Finds the first match in each row
 *
 * Null rows and rows without a match return {-1, -1}.
 */
struct find_match_fn {
  column_device_view const d_strings;

  template <typename ProgDevice>
  __device__ match_pair operator()(size_type const idx,
                                   ProgDevice const d_prog,
                                   int32_t const prog_idx) const
  {
    if (d_strings.is_null(idx)) { return {-1, -1}; }
    auto const d_str = d_strings.element<string_view>(idx);
    auto const match = d_prog.find(prog_idx, d_str, d_str.begin());
    return match ? *match : match_pair{-1, -1};
  }
};

/**
 * @brief Returns the first match in each row using the Glushkov program
 *
 * The capture groups only need the general regex program within the matched range.
 * Finding that range with the Glushkov program is much faster when it supports the pattern.
 *
 * @return The match positions for each row or an empty buffer if the Glushkov program
 *         does not support the pattern
 */
cuda::device_buffer<match_pair> find_matches(regex_program const& prog,
                                             column_device_view const& d_strings,
                                             cuda::stream_ref stream,
                                             cudf::memory_resources mr)
{
  auto const size = d_strings.size();
  if (size == 0 || !regex_device_builder::glushkov_fast_path_supported(prog)) {
    return cuda::device_buffer<match_pair>(stream, mr.get_temporary_mr(), 0, cuda::no_init);
  }
  auto d_gkprog = regex_device_builder::create_gkprog_device(prog, stream, mr.as_temporary());
  auto matches =
    cuda::device_buffer<match_pair>(stream, mr.get_temporary_mr(), size, cuda::no_init);
  launch_transform_kernel(
    find_match_fn{d_strings}, *d_gkprog, matches.data(), size, stream, mr.as_temporary());
  return matches;
}

/**
 * @brief Returns the first match for the row from the precomputed matches if available
 *
 * @tparam HasMatches True if `d_matches` holds the first match for each row.
 *         This is a template parameter so the kernel without precomputed matches is
 *         the same as one that only uses the general regex program.
 */
template <bool HasMatches>
__device__ inline match_result first_match(match_pair const* d_matches,
                                           reprog_device const& d_prog,
                                           int32_t const prog_idx,
                                           string_view const d_str,
                                           size_type const idx)
{
  if constexpr (!HasMatches) {
    return d_prog.find(prog_idx, d_str, d_str.begin());
  } else {
    auto const match = d_matches[idx];
    return match.first < 0 ? match_result{} : match_result{match};
  }
}

/**
 * @brief This functor handles extracting strings by applying the compiled regex pattern
 * and creating string_index_pairs for all the substrings.
 */
template <bool HasMatches>
struct extract_fn {
  column_device_view const d_strings;
  cudf::detail::device_2dspan<string_index_pair> d_indices;
  match_pair const* d_matches;  ///< first match per row if HasMatches

  __device__ void operator()(size_type const idx,
                             reprog_device const d_prog,
                             int32_t const prog_idx) const
  {
    auto const groups = d_prog.group_counts();
    auto d_output     = d_indices[idx];

    if (d_strings.is_valid(idx)) {
      auto const d_str = d_strings.element<string_view>(idx);
      auto const match = first_match<HasMatches>(d_matches, d_prog, prog_idx, d_str, idx);
      if (match) {
        auto const itr = d_str.begin() + match->first;
        auto last_pos  = itr;
        for (auto col_idx = 0; col_idx < groups; ++col_idx) {
          auto const extracted = d_prog.extract(prog_idx, d_str, itr, match->second, col_idx);
          if (extracted) {
            auto const d_extracted = string_from_match(*extracted, d_str, last_pos);
            d_output[col_idx] = string_index_pair{d_extracted.data(), d_extracted.size_bytes()};
            last_pos += (extracted->second - last_pos.position());
          } else {
            d_output[col_idx] = string_index_pair{nullptr, 0};
          }
        }
        return;
      }
    }

    // if null row or no match found, fill the output with null entries
    thrust::fill(thrust::seq, d_output.begin(), d_output.end(), string_index_pair{nullptr, 0});
  }
};
}  // namespace

//
std::unique_ptr<table> extract(strings_column_view const& input,
                               regex_program const& prog,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  // create device object from regex_program
  auto d_prog = regex_device_builder::create_prog_device(prog, stream, mr.as_temporary());

  auto const groups = d_prog->group_counts();
  CUDF_EXPECTS(groups > 0, "Group indicators not found in regex pattern");

  auto indices = cuda::device_buffer<string_index_pair>(
    stream, mr.get_temporary_mr(), input.size() * groups, cuda::no_init);
  auto d_indices = cudf::detail::device_2dspan<string_index_pair>(indices, groups);

  auto const d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  if (!input.is_empty()) {
    auto const matches = find_matches(prog, *d_strings, stream, mr);
    if (matches.size() > 0) {
      launch_for_each_kernel(extract_fn<true>{*d_strings, d_indices, matches.data()},
                             *d_prog,
                             input.size(),
                             stream,
                             mr.as_temporary());
    } else {
      launch_for_each_kernel(extract_fn<false>{*d_strings, d_indices, nullptr},
                             *d_prog,
                             input.size(),
                             stream,
                             mr.as_temporary());
    }
  }

  // build a result column for each group
  std::vector<std::unique_ptr<column>> results(groups);
  auto make_strings_lambda = [&](size_type column_index) {
    // this iterator transposes the extract results into column order
    auto indices_itr = cuda::make_permutation_iterator(
      indices.begin(),
      cudf::detail::make_counting_transform_iterator(
        0, cuda::proclaim_return_type<size_type>([column_index, groups] __device__(size_type idx) {
          return (idx * groups) + column_index;
        })));
    return make_strings_column(indices_itr, indices_itr + input.size(), stream, mr);
  };

  std::transform(cuda::counting_iterator<size_type>{0},
                 cuda::counting_iterator<size_type>{groups},
                 results.begin(),
                 make_strings_lambda);

  return std::make_unique<table>(std::move(results));
}

namespace {
template <bool HasMatches>
struct extract_single_fn {
  column_device_view const d_strings;
  size_type group_id;
  match_pair const* d_matches;  ///< first match per row if HasMatches

  __device__ string_index_pair operator()(size_type const idx,
                                          reprog_device const d_prog,
                                          int32_t const prog_idx) const
  {
    auto result = string_index_pair{nullptr, 0};
    if (d_strings.is_valid(idx)) {
      auto const d_str = d_strings.element<string_view>(idx);
      auto const match = first_match<HasMatches>(d_matches, d_prog, prog_idx, d_str, idx);
      if (match) {
        auto const itr       = d_str.begin() + match->first;
        auto const extracted = d_prog.extract(prog_idx, d_str, itr, match->second, group_id);
        if (extracted) {
          auto const d_extracted = string_from_match(*extracted, d_str, itr);

          result = string_index_pair{d_extracted.data(), d_extracted.size_bytes()};
        }
      }
    }
    return result;
  }
};
}  // namespace

std::unique_ptr<column> extract_single(strings_column_view const& input,
                                       regex_program const& prog,
                                       size_type group,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  if (input.is_empty()) { return make_empty_column(type_id::STRING); }

  // create device object from regex_program
  auto d_prog = regex_device_builder::create_prog_device(prog, stream, mr.as_temporary());

  auto const groups = d_prog->group_counts();
  CUDF_EXPECTS(groups > 0, "capture groups not found in regex pattern", std::invalid_argument);
  CUDF_EXPECTS(group >= 0 && group < groups,
               "group parameter outside the range of capture groups found in the regex pattern",
               std::invalid_argument);

  auto indices = cuda::device_buffer<string_index_pair>(
    stream, mr.get_temporary_mr(), input.size(), cuda::no_init);

  auto const d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  auto const matches = find_matches(prog, *d_strings, stream, mr);
  if (matches.size() > 0) {
    launch_transform_kernel(extract_single_fn<true>{*d_strings, group, matches.data()},
                            *d_prog,
                            indices.data(),
                            input.size(),
                            stream,
                            mr.as_temporary());
  } else {
    launch_transform_kernel(extract_single_fn<false>{*d_strings, group, nullptr},
                            *d_prog,
                            indices.data(),
                            input.size(),
                            stream,
                            mr.as_temporary());
  }

  return cudf::make_strings_column(indices, stream, mr);
}

}  // namespace detail

// external API

std::unique_ptr<table> extract(strings_column_view const& input,
                               regex_program const& prog,
                               cuda::stream_ref stream,
                               cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::extract(input, prog, stream, mr);
}

std::unique_ptr<column> extract_single(strings_column_view const& input,
                                       regex_program const& prog,
                                       size_type group,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::extract_single(input, prog, group, stream, mr);
}
}  // namespace strings
}  // namespace cudf
