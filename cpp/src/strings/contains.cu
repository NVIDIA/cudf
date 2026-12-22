/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strings/count_matches.hpp"
#include "strings/regex/literal_set.cuh"
#include "strings/regex/regex_program_impl.hpp"
#include "strings/regex/utilities.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/detail/find.hpp>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/transform.h>

namespace cudf {
namespace strings {
namespace detail {

namespace {
/**
 * @brief This functor handles both contains_re and match_re to regex-match a pattern
 * to each string in a column.
 */
struct contains_fn {
  column_device_view const d_strings;
  bool const beginning_only;

  template <typename ProgDevice>
  __device__ bool operator()(size_type const idx, ProgDevice const prog, int32_t const thread_idx)
  {
    if (d_strings.is_null(idx)) return false;
    auto const d_str = d_strings.element<string_view>(idx);

    size_type end = beginning_only ? 1    // match only the beginning of the string;
                                   : -1;  // match anywhere in the string
    return prog.template find<positional::END_ONLY>(thread_idx, d_str, d_str.begin(), end)
      .has_value();
  }
};

/**
 * @brief Returns true if any literal of the set matches in the string (or at its beginning)
 */
struct literal_set_contains_fn {
  column_device_view const d_strings;
  literal_set_device const d_set;
  bool const beginning_only;

  __device__ bool operator()(size_type const idx) const
  {
    if (d_strings.is_null(idx)) { return false; }
    auto const d_str = d_strings.element<string_view>(idx);
    if (beginning_only) {
      return !d_str.empty() && d_set.match_at(d_str.data(), d_str.size_bytes()) > 0;
    }
    return d_set.find(d_str, 0).second > 0;
  }
};

/**
 * @brief Returns the number of non-overlapping matches of the literal set in the string
 */
struct literal_set_count_fn {
  column_device_view const d_strings;
  literal_set_device const d_set;

  __device__ size_type operator()(size_type const idx) const
  {
    if (d_strings.is_null(idx)) { return 0; }
    auto const d_str = d_strings.element<string_view>(idx);
    size_type count  = 0;
    for (auto match = d_set.find(d_str, 0); match.second > 0;
         match      = d_set.find(d_str, match.first + match.second)) {
      ++count;
    }
    return count;
  }
};

std::unique_ptr<column> contains_impl(strings_column_view const& input,
                                      regex_program const& prog,
                                      bool const beginning_only,
                                      cuda::stream_ref stream,
                                      cudf::memory_resources mr)
{
  auto results = make_numeric_column(data_type{type_id::BOOL8},
                                     input.size(),
                                     cudf::detail::copy_bitmask(input.parent(), stream, mr),
                                     input.null_count(),
                                     stream,
                                     mr);
  if (input.is_empty()) { return results; }

  auto d_results       = results->mutable_view().data<bool>();
  auto const d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  if (auto const& literals = regex_device_builder::literal_alternatives(prog); !literals.empty()) {
    auto const d_set = literal_set(literals, stream, mr);
    thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                      cuda::counting_iterator<size_type>{0},
                      cuda::counting_iterator<size_type>{input.size()},
                      d_results,
                      literal_set_contains_fn{*d_strings, d_set.view(), beginning_only});
    return results;
  }

  if (regex_device_builder::glushkov_fast_path_supported(prog)) {
    auto d_prog = regex_device_builder::create_gkprog_device(prog, stream, mr.as_temporary());
    launch_transform_kernel(contains_fn{*d_strings, beginning_only},
                            *d_prog,
                            d_results,
                            input.size(),
                            stream,
                            mr.as_temporary());
  } else {
    auto d_prog = regex_device_builder::create_prog_device(prog, stream, mr.as_temporary());
    launch_transform_kernel(contains_fn{*d_strings, beginning_only},
                            *d_prog,
                            d_results,
                            input.size(),
                            stream,
                            mr.as_temporary());
  }

  return results;
}

}  // namespace

std::unique_ptr<column> contains_re(strings_column_view const& input,
                                    regex_program const& prog,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  // check for potential fast-paths
  auto [fp, literal] = prog.get_literal_fast_path();
  switch (fp) {
    case literal_fast_path::LITERAL_ONLY: {
      auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
      return contains(input, target, stream, mr);
    }
    case literal_fast_path::STARTS_WITH: {
      auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
      return starts_with(input, target, stream, mr);
    }
    case literal_fast_path::ENDS_WITH: {
      auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
      return ends_with(input, target, stream, mr);
    }
    default: break;
  }

  return contains_impl(input, prog, false, stream, mr);
}

std::unique_ptr<column> matches_re(strings_column_view const& input,
                                   regex_program const& prog,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  auto [fp, literal] = prog.get_literal_fast_path();
  if (fp == literal_fast_path::LITERAL_ONLY or fp == literal_fast_path::STARTS_WITH) {
    auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
    return starts_with(input, target, stream, mr);
  }

  return contains_impl(input, prog, true, stream, mr);
}

std::unique_ptr<column> count_re(strings_column_view const& input,
                                 regex_program const& prog,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  auto [fp, literal] = prog.get_literal_fast_path();
  if (fp == literal_fast_path::LITERAL_ONLY) {
    auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
    return count(input, target, stream, mr);
  }

  auto const d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  auto result = [&] {
    if (auto const& literals = regex_device_builder::literal_alternatives(prog);
        !literals.empty()) {
      auto counts = make_numeric_column(
        data_type{type_to_id<size_type>()}, input.size(), mask_state::UNALLOCATED, stream, mr);
      auto const d_set = literal_set(literals, stream, mr);
      thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                        cuda::counting_iterator<size_type>{0},
                        cuda::counting_iterator<size_type>{input.size()},
                        counts->mutable_view().data<size_type>(),
                        literal_set_count_fn{*d_strings, d_set.view()});
      return counts;
    }
    return count_matches(*d_strings, prog, stream, mr);
  }();
  if (input.has_nulls()) {
    result->set_null_mask(cudf::detail::copy_bitmask(input.parent(), stream, mr),
                          input.null_count());
  }
  return result;
}

}  // namespace detail

// external APIs

std::unique_ptr<column> contains_re(strings_column_view const& input,
                                    regex_program const& prog,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::contains_re(input, prog, stream, mr);
}

std::unique_ptr<column> matches_re(strings_column_view const& input,
                                   regex_program const& prog,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::matches_re(input, prog, stream, mr);
}

std::unique_ptr<column> count_re(strings_column_view const& input,
                                 regex_program const& prog,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::count_re(input, prog, stream, mr);
}

}  // namespace strings
}  // namespace cudf
