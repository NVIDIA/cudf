/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strings/regex/regex_program_impl.hpp"
#include "strings/regex/utilities.cuh"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/detail/utilities/batched_memcpy.hpp>
#include <cudf/strings/detail/replace.hpp>
#include <cudf/strings/detail/utilities.cuh>
#include <cudf/strings/replace_re.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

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
  bool* d_matched{};  ///< set by the sizing pass when a row has at least one match
  char* d_chars{};
  cudf::detail::input_offsetalator d_offsets;

  template <typename ProgDevice>
  __device__ void operator()(size_type const idx, ProgDevice const prog, int32_t const prog_idx)
  {
    // the write pass skips rows without a match since they are copied separately
    if (d_chars && !d_matched[idx]) { return; }
    if (d_strings.is_null(idx)) {
      if (!d_chars) {
        d_sizes[idx]   = 0;
        d_matched[idx] = false;
      }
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
    bool matched  = false;

    // copy input to output replacing strings as we go
    while (mxn-- > 0 && itr.position() <= nchars) {
      auto const match = prog.find(prog_idx, d_str, itr);
      if (!match) { break; }  // no more matches
      matched = true;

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
      d_sizes[idx]   = nbytes;
      d_matched[idx] = matched;
    }
  }
};

/**
 * @brief Builds the offsets and chars of the replace_re output
 *
 * The regex is run once over every row to compute the output sizes. This pass also records
 * which rows have at least one match. Rows without a match are copied unchanged from the input
 * with a batched memcpy. Only the matched rows run the regex again to write their output.
 * The write pass is still launched over all rows (rather than a compacted list of the matched
 * rows) so each warp processes neighboring rows; rows without a match return immediately.
 *
 * The only temporary memory added over a two pass approach is one flag per row.
 */
template <typename ProgDevice>
std::pair<std::unique_ptr<column>, cuda::device_buffer<char>> make_replace_children(
  replace_regex_fn fn,
  ProgDevice& d_prog,
  strings_column_view const& input,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  auto const strings_count = input.size();

  auto sizes =
    cuda::device_buffer<size_type>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  auto matched =
    cuda::device_buffer<bool>(stream, mr.get_temporary_mr(), strings_count, cuda::no_init);
  fn.d_sizes   = sizes.data();
  fn.d_matched = matched.data();
  launch_for_each_kernel(fn, d_prog, strings_count, stream, mr);

  auto [offsets, char_bytes] =
    cudf::strings::detail::make_offsets_child_column(sizes.begin(), sizes.end(), stream, mr);
  auto chars = cuda::device_buffer<char>(stream, mr.get_output_mr(), char_bytes, cuda::no_init);
  if (char_bytes == 0) { return std::make_pair(std::move(offsets), std::move(chars)); }

  auto const d_out_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(offsets->view());

  // copy the rows without a match directly from the input
  auto const d_in_offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(input.offsets(), input.offset());
  auto const d_in_chars = input.chars_begin(stream);
  auto const d_matched  = matched.data();
  auto const d_out      = chars.data();
  auto const src_itr =
    cuda::transform_iterator(cuda::counting_iterator<size_type>{0},
                             cuda::proclaim_return_type<char const*>(
                               [d_in_chars, d_in_offsets] __device__(size_type idx) -> char const* {
                                 return d_in_chars + d_in_offsets[idx];
                               }));
  auto const dst_itr = cuda::transform_iterator(
    cuda::counting_iterator<size_type>{0},
    cuda::proclaim_return_type<char*>([d_out, d_out_offsets] __device__(size_type idx) -> char* {
      return d_out + d_out_offsets[idx];
    }));
  auto const size_itr = cuda::transform_iterator(
    cuda::counting_iterator<size_type>{0},
    cuda::proclaim_return_type<std::size_t>([d_matched, d_out_offsets] __device__(
                                              size_type idx) -> std::size_t {
      return d_matched[idx] ? 0
                            : static_cast<std::size_t>(d_out_offsets[idx + 1] - d_out_offsets[idx]);
    }));
  cudf::detail::batched_memcpy_async(
    src_itr, dst_itr, size_itr, strings_count, stream, mr.as_temporary());

  // run the regex again on only the matched rows to write their output
  fn.d_chars   = d_out;
  fn.d_offsets = d_out_offsets;
  launch_for_each_kernel(fn, d_prog, strings_count, stream, mr);
  return std::make_pair(std::move(offsets), std::move(chars));
}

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
  auto const fn        = replace_regex_fn{*d_strings, d_repl, maxrepl};

  auto [offsets_column, chars] = [&] {
    if (regex_device_builder::glushkov_fast_path_supported(prog)) {
      auto d_prog = regex_device_builder::create_gkprog_device(prog, stream, mr.as_temporary());
      return make_replace_children(fn, *d_prog, input, stream, mr);
    } else {
      auto d_prog = regex_device_builder::create_prog_device(prog, stream, mr.as_temporary());
      return make_replace_children(fn, *d_prog, input, stream, mr);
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
