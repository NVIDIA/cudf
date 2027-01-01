/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "strings/char_types/char_cases.h"
#include "strings/char_types/char_flags.h"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/get_value.cuh>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/strings/detail/char_tables.hpp>
#include <cudf/strings/detail/utilities.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/transform.h>

#include <cstdlib>
#include <string>

namespace cudf::strings {
namespace detail {
namespace {

void populate_string_views(strings_column_view input,
                           device_span<string_view> output,
                           cuda::stream_ref stream,
                           cudf::memory_resources mr)
{
  auto d_strings = column_device_view::create(input.parent(), stream, mr.as_temporary());

  thrust::transform(cudf::detail::exec_policy_nosync(stream, mr),
                    cuda::counting_iterator<size_type>{0},
                    cuda::counting_iterator<size_type>{input.size()},
                    output.begin(),
                    [d_strings = *d_strings] __device__(size_type idx) {
                      // placeholder for factory function that takes a span of string_views
                      auto const null_string_view = string_view{nullptr, 0};
                      if (d_strings.is_null(idx)) { return null_string_view; }
                      auto const d_str = d_strings.element<string_view>(idx);
                      // special case when the entire column is filled with empty strings:
                      // here the empty d_str may have a d_str.data() == nullptr
                      auto const empty_string_view = string_view{};
                      return d_str.empty() ? empty_string_view : d_str;
                    });
}

}  // namespace

/**
 * @copydoc create_string_vector_from_column
 */
cuda::device_buffer<string_view> create_string_vector_from_column(
  cudf::strings_column_view const input, cuda::stream_ref stream, cudf::memory_resources mr)
{
  auto strings_vector =
    cuda::device_buffer<string_view>(stream, mr.get_output_mr(), input.size(), cuda::no_init);
  populate_string_views(input, strings_vector, stream, mr);
  return strings_vector;
}

/**
 * @copydoc cudf::strings::detail::create_offsets_child_column
 */
std::unique_ptr<column> create_offsets_child_column(int64_t chars_bytes,
                                                    size_type count,
                                                    cuda::stream_ref stream,
                                                    cudf::memory_resources mr)
{
  auto const threshold = get_offset64_threshold();
  if (!is_large_strings_enabled()) {
    CUDF_EXPECTS(
      chars_bytes < threshold, "Size of output exceeds the column size limit", std::overflow_error);
  }
  return make_numeric_column(
    chars_bytes < threshold ? data_type{type_id::INT32} : data_type{type_id::INT64},
    count,
    mask_state::UNALLOCATED,
    stream,
    mr);
}

namespace {
// The device variables are created here to avoid using a singleton that may cause issues
// with RMM initialize/finalize. See PR #3159 for details on this approach.
__device__ character_flags_table_type
  character_codepoint_flags[sizeof(g_character_codepoint_flags)];
__device__ character_cases_table_type character_cases_table[sizeof(g_character_cases_table)];
__device__ special_case_mapping character_special_case_mappings[sizeof(g_special_case_mappings)];

thread_safe_per_context_cache<character_flags_table_type> d_character_codepoint_flags;
thread_safe_per_context_cache<character_cases_table_type> d_character_cases_table;
thread_safe_per_context_cache<special_case_mapping> d_special_case_mappings;

}  // namespace

/**
 * @copydoc cudf::strings::detail::get_character_flags_table
 */
character_flags_table_type const* get_character_flags_table(cuda::stream_ref stream)
{
  return d_character_codepoint_flags.find_or_initialize([&](void) {
    character_flags_table_type* table = nullptr;
    CUDF_CUDA_TRY(cudaMemcpyToSymbolAsync(character_codepoint_flags,
                                          g_character_codepoint_flags,
                                          sizeof(g_character_codepoint_flags),
                                          0,
                                          cudaMemcpyDefault,
                                          stream.get()));
    CUDF_CUDA_TRY(cudaGetSymbolAddress((void**)&table, character_codepoint_flags));
    // The copy above is asynchronous and the cached pointer is shared across
    // callers/streams; synchronize so the table is fully populated before it is
    // handed out (first-use only).
    stream.sync();
    return table;
  });
}

/**
 * @copydoc cudf::strings::detail::get_character_cases_table
 */
character_cases_table_type const* get_character_cases_table(cuda::stream_ref stream)
{
  return d_character_cases_table.find_or_initialize([&](void) {
    character_cases_table_type* table = nullptr;
    CUDF_CUDA_TRY(cudaMemcpyToSymbolAsync(character_cases_table,
                                          g_character_cases_table,
                                          sizeof(g_character_cases_table),
                                          0,
                                          cudaMemcpyDefault,
                                          stream.get()));
    CUDF_CUDA_TRY(cudaGetSymbolAddress((void**)&table, character_cases_table));
    // The copy above is asynchronous and the cached pointer is shared across
    // callers/streams; synchronize so the table is fully populated before it is
    // handed out (first-use only).
    stream.sync();
    return table;
  });
}

/**
 * @copydoc cudf::strings::detail::get_special_case_mapping_table
 */
special_case_mapping const* get_special_case_mapping_table(cuda::stream_ref stream)
{
  return d_special_case_mappings.find_or_initialize([&](void) {
    special_case_mapping* table = nullptr;
    CUDF_CUDA_TRY(cudaMemcpyToSymbolAsync(character_special_case_mappings,
                                          g_special_case_mappings,
                                          sizeof(g_special_case_mappings),
                                          0,
                                          cudaMemcpyDefault,
                                          stream.get()));
    CUDF_CUDA_TRY(cudaGetSymbolAddress((void**)&table, character_special_case_mappings));
    // The copy above is asynchronous and the cached pointer is shared across
    // callers/streams; synchronize so the table is fully populated before it is
    // handed out (first-use only).
    stream.sync();
    return table;
  });
}

int64_t get_offset64_threshold()
{
  auto const threshold = std::getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
  int64_t const rtn    = threshold != nullptr ? std::atol(threshold) : 0L;
  return (rtn > 0 && rtn < std::numeric_limits<int32_t>::max())
           ? rtn
           : std::numeric_limits<int32_t>::max();
}

bool is_large_strings_enabled()
{
  // default depends on compile-time switch but can be overridden by the environment variable
  auto const env = std::getenv("LIBCUDF_LARGE_STRINGS_ENABLED");
#ifdef CUDF_LARGE_STRINGS_DISABLED
  return env != nullptr && std::string(env) == "1";
#else
  return env == nullptr || std::string(env) == "1";
#endif
}

int64_t get_offset_value(cudf::column_view const& offsets, size_type index, cuda::stream_ref stream)
{
  auto const otid = offsets.type().id();
  CUDF_EXPECTS(otid == type_id::INT64 || otid == type_id::INT32,
               "Offsets must be of type INT32 or INT64",
               std::invalid_argument);
  return otid == type_id::INT64 ? cudf::detail::get_value<int64_t>(offsets, index, stream)
                                : cudf::detail::get_value<int32_t>(offsets, index, stream);
}

std::pair<int64_t, int64_t> get_first_and_last_offset(cudf::strings_column_view const& input,
                                                      cuda::stream_ref stream)
{
  if (input.is_empty()) { return {0L, 0L}; }
  auto const first_offset = (input.offset() == 0) ? 0
                                                  : cudf::strings::detail::get_offset_value(
                                                      input.offsets(), input.offset(), stream);
  auto const last_offset =
    cudf::strings::detail::get_offset_value(input.offsets(), input.size() + input.offset(), stream);
  return {first_offset, last_offset};
}

bool avg_bytes_below_threshold(cudf::strings_column_view const& input,
                               size_type threshold,
                               cuda::stream_ref stream)
{
  auto const non_null_count = input.size() - input.null_count();
  if (non_null_count == 0) { return true; }
  auto const [first_offset, last_offset] = get_first_and_last_offset(input, stream);
  return ((last_offset - first_offset) / non_null_count) < threshold;
}

}  // namespace detail

cuda::device_buffer<string_view> create_string_vector_from_column(
  cudf::strings_column_view const strings, cuda::stream_ref stream, cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return detail::create_string_vector_from_column(strings, stream, mr);
}

int64_t get_offset64_threshold() { return detail::get_offset64_threshold(); }
bool is_large_strings_enabled() { return detail::is_large_strings_enabled(); }

}  // namespace cudf::strings
