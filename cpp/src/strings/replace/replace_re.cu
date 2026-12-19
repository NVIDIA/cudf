/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strings/regex/literal_set.cuh"
#include "strings/regex/regex_program_impl.hpp"
#include "strings/regex/utilities.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/strings/detail/replace.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/utilities.cuh>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/stream>
#include <thrust/copy.h>

namespace cudf {
namespace strings {
namespace detail {
namespace {
/**
 * @brief This functor handles replacing strings by applying the compiled regex pattern
 * and inserting the new string within the matched range of characters.
 */
struct replace_regex_fn {
  column_device_view const d_strings;
  string_view const d_repl;
  size_type const maxrepl;
  size_type* d_sizes{};
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  template <typename ProgDevice>
  __device__ void operator()(size_type const idx, ProgDevice const prog, int32_t const prog_idx)
  {
    if (d_strings.is_null(idx)) {
      if (!d_chars) { d_sizes[idx] = 0; }
      return;
    }

    auto const d_str  = d_strings.element<string_view>(idx);
    auto const nchars = d_str.length();
    auto nbytes       = d_str.size_bytes();              // number of bytes in input string
    auto mxn      = maxrepl < 0 ? nchars + 1 : maxrepl;  // max possible replaces for this string
    auto in_ptr   = d_str.data();                        // input pointer (i)
    auto out_ptr  = d_chars ? d_chars + d_offsets[idx]   // output pointer (o)
                            : nullptr;
    auto itr      = d_str.begin();
    auto last_pos = itr;

    // copy input to output replacing strings as we go
    while (mxn-- > 0 && itr.position() <= nchars) {
      auto const match = prog.find(prog_idx, d_str, itr);
      if (!match) { break; }  // no more matches

      auto const [start_pos, end_pos] = match_positions_to_bytes(*match, d_str, last_pos);
      nbytes += d_repl.size_bytes() - (end_pos - start_pos);  // add new size

      if (out_ptr) {                                                       // replace:
                                                                           // i:bbbbsssseeee
        out_ptr = copy_and_increment(out_ptr,                              //   ^
                                     in_ptr + last_pos.byte_offset(),      // o:bbbb
                                     start_pos - last_pos.byte_offset());  //       ^
        out_ptr = copy_string(out_ptr, d_repl);                            // o:bbbbrrrrrr
      }  //  out_ptr ---^
      last_pos += (match->second - last_pos.position());  // i:bbbbsssseeee
                                                          //  in_ptr --^

      itr = last_pos + (match->first == match->second);
    }

    if (out_ptr) {
      thrust::copy_n(thrust::seq,                                  // copy the remainder
                     in_ptr + last_pos.byte_offset(),              // o:bbbbrrrrrreeee
                     d_str.size_bytes() - last_pos.byte_offset(),  //             ^   ^
                     out_ptr);
    } else {
      d_sizes[idx] = nbytes;
    }
  }
};

/**
 * @brief Replaces the leftmost-first matches of a set of literals
 *
 * This is replace_regex_fn for a pattern that is only literals separated by `|`.
 */
struct replace_literal_set_fn {
  column_device_view const d_strings;
  literal_set_device const d_set;
  string_view const d_repl;
  size_type const maxrepl;
  size_type* d_sizes{};
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  __device__ void operator()(size_type const idx) const
  {
    if (d_strings.is_null(idx)) {
      if (!d_chars) { d_sizes[idx] = 0; }
      return;
    }
    auto const d_str  = d_strings.element<string_view>(idx);
    auto const in_ptr = d_str.data();
    auto out_ptr      = d_chars ? d_chars + d_offsets[idx] : nullptr;
    auto nbytes       = d_str.size_bytes();
    size_type last    = 0;  // end of the last match
    for (auto count = 0; maxrepl < 0 || count < maxrepl; ++count) {
      auto const [pos, size] = d_set.find(d_str, last);
      if (size == 0) { break; }
      nbytes += d_repl.size_bytes() - size;
      if (out_ptr) {
        out_ptr = copy_and_increment(out_ptr, in_ptr + last, pos - last);
        out_ptr = copy_string(out_ptr, d_repl);
      }
      last = pos + size;
    }
    if (out_ptr) {
      thrust::copy_n(thrust::seq, in_ptr + last, d_str.size_bytes() - last, out_ptr);
    } else {
      d_sizes[idx] = nbytes;
    }
  }
};

}  // namespace

//
std::unique_ptr<column> replace_re(strings_column_view const& input,
                                   regex_program const& prog,
                                   string_scalar const& replacement,
                                   std::optional<size_type> max_replace_count,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  if (input.is_empty()) { return make_empty_column(type_id::STRING); }

  CUDF_EXPECTS(replacement.is_valid(stream), "Parameter replacement must be valid");

  auto const maxrepl = max_replace_count.value_or(-1);

  auto [fp, literal] = prog.get_literal_fast_path();
  if (fp == literal_fast_path::LITERAL_ONLY) {
    auto const target = cudf::string_scalar(literal, true, stream, mr.as_temporary());
    return replace(input, target, replacement, maxrepl, stream, mr);
  }

  auto const d_repl    = string_view(replacement.data(), replacement.size());
  auto const d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  auto [offsets_column, chars] = [&] {
    if (auto const& literals = regex_device_builder::literal_alternatives(prog);
        !literals.empty()) {
      auto const d_set = literal_set(literals, stream, mr);
      return make_strings_children(
        replace_literal_set_fn{*d_strings, d_set.view(), d_repl, maxrepl},
        input.size(),
        stream,
        mr);
    }
    if (regex_device_builder::glushkov_fast_path_supported(prog)) {
      auto d_prog = regex_device_builder::create_gkprog_device(prog, stream, mr.as_temporary());
      return make_strings_children(
        replace_regex_fn{*d_strings, d_repl, maxrepl}, *d_prog, input.size(), stream, mr);
    } else {
      auto d_prog = regex_device_builder::create_prog_device(prog, stream, mr.as_temporary());
      return make_strings_children(
        replace_regex_fn{*d_strings, d_repl, maxrepl}, *d_prog, input.size(), stream, mr);
    }
  }();

  return make_strings_column(input.size(),
                             std::move(offsets_column),
                             std::move(chars),
                             input.null_count(),
                             cudf::detail::copy_bitmask(input.parent(), stream, mr));
}

}  // namespace detail

// external API

std::unique_ptr<column> replace_re(strings_column_view const& strings,
                                   regex_program const& prog,
                                   string_scalar const& replacement,
                                   std::optional<size_type> max_replace_count,
                                   cuda::stream_ref stream,
                                   cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::replace_re(strings, prog, replacement, max_replace_count, stream, mr);
}

}  // namespace strings
}  // namespace cudf
