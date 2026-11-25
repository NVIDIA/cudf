/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/detail/char_tables.hpp>
#include <cudf/strings/detail/split.hpp>
#include <cudf/strings/detail/strings_children.cuh>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/utilities.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/utility>
#include <cuda_runtime_api.h>
#include <thrust/for_each.h>

#include <jit/cache.hpp>
#include <libregex_ir/detail/pair.cuh>
#include <libregex_ir/regex_ir.hpp>
#include <strings/experimental/regex_jit/execution.hpp>
#include <strings/experimental/regex_jit/kernel_ir.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace cudf::strings::detail::regex_jit {

struct retained_kernel {
  kernel value;
  std::uint32_t threads;
  std::size_t workspace_bytes;
};

enum class kernel_role : std::uint8_t {
  PRIMARY            = 0,
  EMIT               = 1,
  CACHE_SIZE         = 2,
  CACHE_EMIT         = 3,
  SAMPLE             = 4,
  WARP_LITERAL       = 5,
  CACHE_SIZE_STRIDED = 6,
  COUNT              = 7
};

constexpr auto kernel_slot_count = static_cast<std::size_t>(kernel_role::COUNT) * 4U;

constexpr std::size_t kernel_slot(kernel_role role, bool offset64, bool output_offset64 = false)
{
  return static_cast<std::size_t>(role) * 4U + static_cast<std::size_t>(offset64) * 2U +
         static_cast<std::size_t>(output_offset64);
}

struct execution_spec::compiled_spec {
  struct kernel_recipe {
    std::string wrapper;
    std::string name;
  };

  size_type capture_count;
  std::string matcher;
  regex_ir::operation_kind operation;
  std::size_t workspace_bytes;
  std::array<std::optional<kernel_recipe>, kernel_slot_count> recipes;
  std::array<std::once_flag, kernel_slot_count> once;
  std::array<std::optional<retained_kernel>, kernel_slot_count> kernels;
  regex_ir::executor_kind executor;
  size_type cache_values;
  bool uses_character_flags;
  std::optional<std::string> validation_error;
  std::optional<std::string> split_literal;
};

struct execution_spec_accessor {
  static retained_kernel const& kernel(execution_spec const& prog,
                                       kernel_role role,
                                       bool offset64,
                                       bool output_offset64 = false);

  static retained_kernel const& cache_size_kernel(execution_spec const& prog, bool offset64)
  {
    return kernel(prog, kernel_role::CACHE_SIZE, offset64);
  }

  static retained_kernel const& cache_emit_kernel(execution_spec const& prog,
                                                  bool offset64,
                                                  bool output_offset64 = false)
  {
    return kernel(prog, kernel_role::CACHE_EMIT, offset64, output_offset64);
  }

  static retained_kernel const& sample_kernel(execution_spec const& prog, bool offset64)
  {
    return kernel(prog, kernel_role::SAMPLE, offset64);
  }

  static bool has_warp_literal(execution_spec const& prog)
  {
    return prog._impl->recipes[kernel_slot(kernel_role::WARP_LITERAL, false)].has_value();
  }

  static regex_ir::executor_kind executor(execution_spec const& prog)
  {
    return prog._impl->executor;
  }

  static size_type cache_values(execution_spec const& prog) { return prog._impl->cache_values; }

  static std::optional<std::string> const& split_literal(execution_spec const& prog)
  {
    return prog._impl->split_literal;
  }

  static bool uses_character_flags(execution_spec const& prog)
  {
    return prog._impl->uses_character_flags;
  }

  static bool has_span_cache(execution_spec const& prog) { return prog._impl->cache_values > 0; }

  static execution_options const& options(execution_spec const& prog) { return prog.options; }

  static std::optional<std::string> const& validation_error(execution_spec const& prog)
  {
    return prog._impl->validation_error;
  }
};

namespace {

using pair_t = strings::detail::string_index_pair;
static_assert(sizeof(d_regex_ir::string_pair) == sizeof(pair_t));
static_assert(alignof(d_regex_ir::string_pair) == alignof(pair_t));
static_assert(offsetof(d_regex_ir::string_pair, first) == offsetof(pair_t, first));
static_assert(offsetof(d_regex_ir::string_pair, second) == offsetof(pair_t, second));

inline constexpr std::string_view KERNEL_ENTRY = "cudf_kernel_entry";

std::uint32_t block_size(regex_ir::operation_kind operation, regex_ir::executor_kind executor)
{
  auto literal = executor == regex_ir::executor_kind::SINGLE_BYTE_LITERAL ||
                 executor == regex_ir::executor_kind::PACKED_ASCII_LITERAL ||
                 executor == regex_ir::executor_kind::PACKED_UTF8_LITERAL;
  // Replacement compiles for the largest geometry selected at execution. Split and complex count
  // operations are divergence-limited and need smaller blocks for occupancy and scheduling.
  if (operation == regex_ir::operation_kind::REPLACE) { return 1024; }
  if (executor == regex_ir::executor_kind::POSITION_ORACLE ||
      executor == regex_ir::executor_kind::CONTEXT_DERIVATIVE ||
      executor == regex_ir::executor_kind::POINTED ||
      executor == regex_ir::executor_kind::EPSILON_FREE_NFA) {
    return 128;
  }
  // Capture frontiers diverge by row. Smaller blocks spread their work across
  // more multiprocessors and reduce delays from long-running rows.
  if (operation == regex_ir::operation_kind::EXTRACT &&
      executor == regex_ir::executor_kind::ITERATIVE_THOMPSON) {
    return 256;
  }
  auto split = operation == regex_ir::operation_kind::SPLIT;
  return split || (!literal && operation == regex_ir::operation_kind::COUNT) ? 256 : 1024;
}

std::uint32_t span_cache_weight(regex_ir::executor_kind executor, bool split_operation)
{
  std::uint32_t weight;
  switch (executor) {
    case regex_ir::executor_kind::ITERATIVE_THOMPSON: weight = 4; break;
    case regex_ir::executor_kind::ASSERTION_AWARE_DETERMINISTIC:
    case regex_ir::executor_kind::PRIORITIZED_DETERMINISTIC:
    case regex_ir::executor_kind::TAGGED_PRIORITIZED_DETERMINISTIC: weight = 2; break;
    case regex_ir::executor_kind::STREAMING_PRIORITIZED_GLUSHKOV:
      weight = split_operation ? 2 : 0;
      break;
    default: weight = 0; break;
  }
  return split_operation ? 2 * weight : weight;
}

bool has_literal_overlap(std::string_view literal)
{
  std::vector<std::size_t> prefix(literal.size());
  for (std::size_t i = 1; i < literal.size(); ++i) {
    auto length = prefix[i - 1];
    while (length && literal[i] != literal[length]) {
      length = prefix[length - 1];
    }
    if (literal[i] == literal[length]) { ++length; }
    prefix[i] = length;
  }
  return !prefix.empty() && prefix.back() != 0;
}

struct input_data {
  char const* chars;
  void const* offsets;
  bitmask_type const* validity;
  size_type row_offset;
  size_type rows;
  std::int64_t chars_bytes;
  bool offset64;
};

input_data get_input_data(strings_column_view const& input, cuda::stream_ref stream)
{
  auto offsets = input.offsets();
  CUDF_EXPECTS(offsets.type().id() == type_id::INT32 || offsets.type().id() == type_id::INT64,
               "Unsupported strings offset type");
  return input_data{input.chars_begin(stream),
                    offsets.type().id() == type_id::INT64
                      ? static_cast<void const*>(offsets.data<std::int64_t>())
                      : static_cast<void const*>(offsets.data<std::int32_t>()),
                    input.parent().null_mask(),
                    input.offset(),
                    input.size(),
                    input.chars_size(stream),
                    offsets.type().id() == type_id::INT64};
}

std::string normalize_pattern(std::string_view pattern)
{
  std::string result;
  result.reserve(pattern.size());
  for (std::size_t position = 0; position < pattern.size();) {
    if (pattern[position] != '\\' || position + 1 == pattern.size()) {
      result.push_back(pattern[position++]);
      continue;
    }

    auto escaped = pattern[position + 1];
    // Zero-prefixed octal is handled by the compiler; adapt legacy nonzero short forms.
    if (escaped <= '0' || escaped > '7') {
      result.append(pattern.substr(position, 2));
      position += 2;
      continue;
    }

    position += 1;
    std::uint32_t value = 0;
    std::size_t digits  = 0;
    while (position < pattern.size() && digits < 3 && pattern[position] >= '0' &&
           pattern[position] <= '7') {
      value = (value << 3U) | static_cast<std::uint32_t>(pattern[position] - '0');
      ++position;
      ++digits;
    }
    result += value <= 0xff ? std::format("\\x{:02X}", value) : std::format("\\u{:04X}", value);
  }
  return result;
}

regex_ir::compile_options make_compile_options(strings::regex_flags flags)
{
  regex_ir::compile_options options;
  options.case_insensitive          = strings::is_ignorecase(flags);
  options.multiline                 = strings::is_multiline(flags);
  options.dot_all                   = strings::is_dotall(flags);
  options.ascii_classes             = strings::is_ascii(flags);
  options.extended_newline          = strings::is_ext_newline(flags);
  options.find_match_end_observable = false;
  return options;
}

regex_ir::operation_kind internal_operation(operation operation)
{
  switch (operation) {
    case operation::CONTAINS: return regex_ir::operation_kind::CONTAINS;
    case operation::MATCHES: return regex_ir::operation_kind::MATCHES;
    case operation::COUNT: return regex_ir::operation_kind::COUNT;
    case operation::FIND: return regex_ir::operation_kind::FIND;
    case operation::EXTRACT:
    case operation::EXTRACT_SINGLE:
    case operation::EXTRACT_ALL_RECORD:
    case operation::FINDALL:
    case operation::REPLACE:
    case operation::REPLACE_WITH_BACKREFS: return regex_ir::operation_kind::EXTRACT;
    case operation::SPLIT:
    case operation::RSPLIT:
    case operation::SPLIT_RECORD:
    case operation::RSPLIT_RECORD: return regex_ir::operation_kind::SPLIT;
  }
  CUDF_FAIL("Invalid JIT regex operation");
}

retained_kernel compile_kernel(std::string const& matcher,
                               regex_ir::operation_kind operation,
                               regex_ir::executor_kind executor,
                               std::size_t workspace_bytes,
                               std::string wrapper,
                               std::string const& name)
{
  auto threads                = block_size(operation, executor);
  auto module                 = matcher + codegen::make_module(std::move(wrapper), workspace_bytes);
  char const* include_names[] = {"libregex_ir/regex_ir_generated.cuh"};
  char const* headers[]       = {module.c_str()};
  auto fragment               = get_kernel_fragment(
    name, "cudf/cpp/src/strings/experimental/regex_jit/jit/kernel.cu", include_names, headers, {});
  rtcx::memory_fragment fragments[] = {
    {.data = fragment->view(), .type = rtcx::binary_type::LTO_IR, .name = nullptr}};
  auto compiled   = get_lto_linked_kernel(name, {}, fragments);
  auto attributes = cudaFuncAttributes{};
  CUDF_CUDA_TRY(cudaFuncGetAttributes(&attributes, compiled.get().get()));
  auto maximum_threads = attributes.maxThreadsPerBlock;
  CUDF_EXPECTS(maximum_threads >= 32, "regex JIT kernel does not support a full warp");
  threads = std::ranges::min(threads, static_cast<std::uint32_t>(maximum_threads));
  threads -= threads % 32U;
  return {std::move(compiled), threads, workspace_bytes};
}

/** Launch with per-worker storage, bounded independently of the batch size. */
template <typename... Args>
void launch_kernel(retained_kernel const& prepared,
                   cuda::stream_ref stream,
                   std::uint32_t threads,
                   size_type workers,
                   rmm::device_async_resource_ref mr,
                   Args... args)
{
  if (workers == 0) { return; }
  if (prepared.workspace_bytes == 0) {
    auto grid       = (static_cast<std::uint32_t>(workers) + threads - 1U) / threads;
    char* workspace = nullptr;
    size_type begin = 0;
    prepared.value.launch_with(
      {grid, 1, 1}, {threads, 1, 1}, 0, stream, workspace, begin, workers, args...);
    return;
  }
  constexpr std::size_t target_bytes = 64U << 20U;
  auto capacity =
    std::ranges::min(static_cast<std::size_t>(workers),
                     std::ranges::max(std::size_t{1}, target_bytes / prepared.workspace_bytes));
  rmm::device_uvector<std::byte> workspace(capacity * prepared.workspace_bytes, stream, mr);
  for (size_type begin = 0; begin < workers;) {
    auto count =
      static_cast<size_type>(std::ranges::min(static_cast<std::size_t>(workers - begin), capacity));
    auto end  = begin + count;
    auto grid = (static_cast<std::uint32_t>(count) + threads - 1U) / threads;
    prepared.value.launch_with(
      {grid, 1, 1}, {threads, 1, 1}, 0, stream, workspace.data(), begin, end, args...);
    begin = end;
  }
}

template <typename... Args>
void launch_with_threads(retained_kernel const& prepared,
                         input_data const& input,
                         cuda::stream_ref stream,
                         std::uint32_t threads,
                         rmm::device_async_resource_ref mr,
                         Args... args)
{
  if (input.rows == 0) { return; }
  auto chars      = const_cast<char*>(input.chars);
  auto offsets    = const_cast<void*>(input.offsets);
  auto validity   = const_cast<bitmask_type*>(input.validity);
  auto row_offset = input.row_offset;
  auto rows       = input.rows;
  launch_kernel(
    prepared, stream, threads, rows, mr, chars, offsets, validity, row_offset, rows, args...);
}

template <typename... Args>
void launch(retained_kernel const& prepared,
            input_data const& input,
            cuda::stream_ref stream,
            rmm::device_async_resource_ref mr,
            Args... args)
{
  launch_with_threads(prepared, input, stream, prepared.threads, mr, args...);
}

template <typename... Args>
void launch_warp_per_row(retained_kernel const& prepared,
                         input_data const& input,
                         cuda::stream_ref stream,
                         Args... args)
{
  if (input.rows == 0) { return; }
  auto chars      = const_cast<char*>(input.chars);
  auto offsets    = const_cast<void*>(input.offsets);
  auto validity   = const_cast<bitmask_type*>(input.validity);
  auto row_offset = input.row_offset;
  auto rows       = input.rows;
  auto threads    = prepared.threads;
  auto warps      = threads / 32U;
  auto grid = static_cast<std::uint32_t>((static_cast<std::uint32_t>(rows) + warps - 1U) / warps);
  char* workspace = nullptr;
  size_type begin = 0;
  prepared.value.launch_with({grid, 1, 1},
                             {threads, 1, 1},
                             0,
                             stream,
                             workspace,
                             begin,
                             rows,
                             chars,
                             offsets,
                             validity,
                             row_offset,
                             rows,
                             args...);
}

struct span_cache_plan {
  size_type capacity{};
  size_type shift{};
  size_type rows{};

  explicit operator bool() const { return capacity > 0; }
};

span_cache_plan select_span_cache(input_data const& input,
                                  execution_spec const& prog,
                                  cuda::stream_ref stream,
                                  rmm::device_async_resource_ref mr)
{
  constexpr auto max_scratch_bytes = std::size_t{64} << 20;
  constexpr auto max_capacity      = size_type{4};
  constexpr auto minimum_rows      = size_type{131072};
  constexpr auto maximum_samples   = size_type{2048};

  if (!execution_spec_accessor::has_span_cache(prog) || input.rows == 0) { return {}; }
  auto split_operation = prog.op == operation::SPLIT || prog.op == operation::RSPLIT ||
                         prog.op == operation::SPLIT_RECORD || prog.op == operation::RSPLIT_RECORD;
  auto values          = execution_spec_accessor::cache_values(prog);
  auto bytes_per_match = static_cast<std::size_t>(values) * sizeof(std::int64_t);
  if (bytes_per_match == 0) { return {}; }
  auto const replacement =
    prog.op == operation::REPLACE || prog.op == operation::REPLACE_WITH_BACKREFS;
  auto const metadata_bytes = static_cast<std::size_t>(input.rows) *
                              (sizeof(std::uint8_t) + (replacement ? sizeof(size_type) : 0));
  if (metadata_bytes >= max_scratch_bytes) { return {}; }
  auto const available     = max_scratch_bytes - metadata_bytes;
  auto const fixed_records = split_operation ? std::size_t{1} : std::size_t{0};
  auto make_pool           = [&](size_type capacity) {
    auto const row_bytes = (static_cast<std::size_t>(capacity) + fixed_records) * bytes_per_match;
    if (row_bytes > available) { return span_cache_plan{}; }
    size_type shift  = 0;
    std::size_t rows = input.rows;
    while (rows > available / row_bytes) {
      ++shift;
      rows = (static_cast<std::size_t>(input.rows) + (std::size_t{1} << shift) - 1) >> shift;
    }
    return span_cache_plan{capacity, shift, static_cast<size_type>(rows)};
  };
  auto policy = execution_spec_accessor::options(prog).span_cache_policy;
  if (policy == span_cache_policy::OFF) { return {}; }
  if (policy == span_cache_policy::FORCE) { return make_pool(max_capacity); }
  auto capacity = max_capacity;
  if (input.rows < minimum_rows) { return {}; }

  auto executor_weight =
    span_cache_weight(execution_spec_accessor::executor(prog), split_operation);
  if (executor_weight == 0) { return {}; }
  auto known_average_bytes = static_cast<double>(input.chars_bytes) / input.rows;
  if (known_average_bytes * executor_weight < 384.0) { return {}; }

  auto samples = std::ranges::min(input.rows, maximum_samples);
  rmm::device_uvector<std::uint64_t> statistics(5, stream, mr);
  CUDF_CUDA_TRY(
    cudaMemsetAsync(statistics.data(), 0, statistics.size() * sizeof(std::uint64_t), stream.get()));
  auto& prepared  = execution_spec_accessor::sample_kernel(prog, input.offset64);
  auto chars      = const_cast<char*>(input.chars);
  auto offsets    = const_cast<void*>(input.offsets);
  auto validity   = const_cast<bitmask_type*>(input.validity);
  auto row_offset = input.row_offset;
  auto rows       = input.rows;
  auto threads    = prepared.threads;
  launch_kernel(prepared,
                stream,
                threads,
                samples,
                mr,
                chars,
                offsets,
                validity,
                row_offset,
                rows,
                samples,
                static_cast<size_type>(capacity),
                statistics.data());
  std::array<std::uint64_t, 5> host_statistics{};
  cudf::detail::cuda_memcpy(
    host_span<std::uint64_t>{host_statistics.data(), host_statistics.size()},
    device_span<std::uint64_t const>{statistics.data(), statistics.size()},
    stream);
  auto valid = host_statistics[0];
  if (valid == 0) { return {}; }
  auto average_bytes   = static_cast<double>(host_statistics[1]) / valid;
  auto average_matches = static_cast<double>(host_statistics[2]) / valid;
  auto overflow_rate   = static_cast<double>(host_statistics[3]) / valid;
  // Sampled maximum match counts size each slot. A power-of-two stripe maps
  // selected rows into a bounded pool without atomics or per-row descriptors;
  // unselected and overflowing rows use the existing recomputation path.
  capacity = static_cast<size_type>(
    std::clamp(host_statistics[4], std::uint64_t{1}, static_cast<std::uint64_t>(max_capacity)));
  auto pool = make_pool(capacity);
  if (!pool) { return {}; }
  auto const reuse_fraction = 1.0 / static_cast<double>(std::uint64_t{1} << pool.shift);
  auto beneficial =
    average_matches > 0 && average_bytes * executor_weight * reuse_fraction >= 384.0;
  auto bounded = average_matches <= std::ranges::min(static_cast<double>(capacity), 1.25);
  return beneficial && bounded && overflow_rate <= 0.01 ? pool : span_cache_plan{};
}

template <typename Offset>
struct cached_enumeration_writer {
  char const* chars;
  Offset const* input_offsets;
  size_type row_offset;
  std::int64_t const* cache;
  std::uint8_t const* overflow;
  size_type const* output_offsets;
  pair_t* output;
  size_type capacity;
  size_type cache_shift;
  size_type capture_slots;
  size_type groups;
  bool findall;

  __device__ void operator()(size_type row) const
  {
    if (overflow[row] != 0) { return; }
    auto output_begin = output_offsets[row];
    auto output_count = output_offsets[row + 1] - output_begin;
    auto matches      = findall ? output_count : output_count / groups;
    auto row_chars    = chars + input_offsets[row_offset + row];
    for (size_type match = 0; match < matches; ++match) {
      auto* captures =
        cache + (static_cast<std::size_t>(row >> cache_shift) * capacity + match) * capture_slots;
      auto selected_groups = findall ? size_type{1} : groups;
      for (size_type group = 0; group < selected_groups; ++group) {
        auto slot     = findall ? (groups == 0 ? 0 : 2) : 2 * (group + 1);
        auto begin    = captures[slot];
        auto end      = captures[slot + 1];
        auto index    = output_begin + match * selected_groups + group;
        output[index] = begin >= 0 && end >= 0
                          ? pair_t{end == begin ? reinterpret_cast<char const*>(input_offsets)
                                                : row_chars + begin,
                                   static_cast<size_type>(end - begin)}
                          : pair_t{nullptr, 0};
      }
    }
  }
};

template <typename Offset>
struct cached_split_writer {
  char const* chars;
  Offset const* input_offsets;
  size_type row_offset;
  std::int64_t const* cache;
  std::uint8_t const* overflow;
  size_type const* effective_offsets;
  size_type const* full_offsets;
  pair_t* output;
  size_type capacity;
  size_type cache_shift;
  bool reverse;

  __device__ void operator()(size_type row) const
  {
    if (overflow[row] != 0) { return; }
    auto effective_begin = effective_offsets[row];
    auto effective_count = effective_offsets[row + 1] - effective_begin;
    auto full_count      = full_offsets[row + 1] - full_offsets[row];
    auto truncated       = full_count > effective_count;
    auto row_chars       = chars + input_offsets[row_offset + row];
    auto row_size        = static_cast<std::int64_t>(input_offsets[row_offset + row + 1] -
                                              input_offsets[row_offset + row]);
    auto* row_spans      = cache + static_cast<std::size_t>(row >> cache_shift) *
                                (static_cast<std::size_t>(capacity) + 1) * 2;
    for (size_type token = 0; token < effective_count; ++token) {
      size_type source = token;
      if (reverse && truncated) {
        auto removed = full_count - effective_count;
        source       = token == 0 ? 0 : removed + token;
      }
      auto begin = row_spans[static_cast<std::size_t>(source) * 2];
      auto end   = row_spans[static_cast<std::size_t>(source) * 2 + 1];
      if (reverse && truncated && token == 0) {
        auto merged = full_count - effective_count;
        end         = row_spans[static_cast<std::size_t>(merged) * 2 + 1];
      } else if (!reverse && truncated && token + 1 == effective_count) {
        end = row_size;
      }
      output[effective_begin + token] =
        pair_t{end == begin ? reinterpret_cast<char const*>(input_offsets) : row_chars + begin,
               static_cast<size_type>(end - begin)};
    }
  }
};
}  // namespace

namespace detail {

std::unique_ptr<column> fixed_result(strings_column_view const& input,
                                     execution_spec const& prog,
                                     data_type output_type,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  auto result =
    make_numeric_column(output_type,
                        input.size(),
                        cudf::detail::copy_bitmask(input.parent(), stream, mr.get_output_mr()),
                        input.null_count(),
                        stream,
                        mr.get_output_mr());
  if (input.is_empty()) { return result; }
  auto data          = get_input_data(input, stream);
  auto non_null_rows = input.size() - input.null_count();
  auto utf8_literal =
    execution_spec_accessor::executor(prog) == regex_ir::executor_kind::PACKED_UTF8_LITERAL;
  auto average_bytes       = non_null_rows > 0 ? data.chars_bytes / non_null_rows : 0;
  auto power_of_two_stride = average_bytes >= 128 && (average_bytes & (average_bytes - 1)) == 0;
  // Power-of-two row strides give the warp literal reader naturally coalesced candidate rounds.
  auto warp_parallel =
    execution_spec_accessor::has_warp_literal(prog) && non_null_rows > 0 &&
    (utf8_literal ? average_bytes > 191 || power_of_two_stride : average_bytes > 64);
  if (warp_parallel) {
    auto& prepared =
      execution_spec_accessor::kernel(prog, kernel_role::WARP_LITERAL, data.offset64);
    launch_warp_per_row(prepared, data, stream, result->mutable_view().head<void>());
  } else {
    auto& prepared = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
    // The scalar UTF-8 contains loop is latency-bound, while the find loop needs occupancy to
    // cover a complete scan. Unicode table lookups benefit from smaller blocks than other matchers.
    auto threads = (utf8_literal && prog.op == operation::CONTAINS) || average_bytes <= 64
                     ? std::ranges::min(prepared.threads, 256U)
                     : prepared.threads;
    // Small batches need enough blocks to spread across the device, including short rows.
    constexpr auto small_batch_rows = size_type{65536};
    if (data.rows <= small_batch_rows) { threads = std::ranges::min(threads, std::uint32_t{256}); }
    auto uses_character_flags = execution_spec_accessor::uses_character_flags(prog);
    if (uses_character_flags && prog.op == operation::FIND) {
      threads = std::ranges::min(threads, 256U);
    } else if (uses_character_flags && prog.op == operation::COUNT) {
      threads = std::ranges::min(threads, 512U);
    }
    if (uses_character_flags) {
      launch_with_threads(prepared,
                          data,
                          stream,
                          threads,
                          mr.get_temporary_mr(),
                          result->mutable_view().head<void>(),
                          const_cast<strings::detail::character_flags_table_type*>(
                            strings::detail::get_character_flags_table(stream)));
    } else {
      launch_with_threads(prepared,
                          data,
                          stream,
                          threads,
                          mr.get_temporary_mr(),
                          result->mutable_view().head<void>());
    }
  }
  return result;
}

std::unique_ptr<column> make_strings(rmm::device_uvector<pair_t> const& pairs,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  return cudf::make_strings_column(
    device_span<pair_t const>{pairs.data(), pairs.size()}, stream, mr.get_output_mr());
}

std::unique_ptr<table> extract_impl(strings_column_view const& input,
                                    execution_spec const& prog,
                                    cuda::stream_ref stream,
                                    cudf::memory_resources mr)
{
  auto groups = prog.groups_count();
  CUDF_EXPECTS(groups > 0, "Group indicators not found in regex pattern");

  if (input.is_empty()) {
    std::vector<std::unique_ptr<column>> columns;
    columns.reserve(groups);
    for (size_type group = 0; group < groups; ++group) {
      columns.emplace_back(make_empty_column(type_id::STRING));
    }
    return std::make_unique<table>(std::move(columns));
  }

  auto pair_count = static_cast<std::size_t>(input.size()) * static_cast<std::size_t>(groups);
  rmm::device_uvector<pair_t> pairs(pair_count, stream, mr.get_temporary_mr());
  auto data      = get_input_data(input, stream);
  auto& prepared = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
  auto threads   = prepared.threads;
  if (execution_spec_accessor::executor(prog) == regex_ir::executor_kind::ITERATIVE_THOMPSON &&
      data.chars_bytes / data.rows <= 256) {
    threads = 128;
  } else if (execution_spec_accessor::executor(prog) ==
               regex_ir::executor_kind::TAGGED_TABLE_DETERMINISTIC &&
             data.rows <= 131072 && data.chars_bytes / data.rows <= 256) {
    // Spread short-row capture batches across more multiprocessors rather than
    // leaving them in a small number of register-heavy blocks.
    threads = std::ranges::min(threads, 256U);
  }
  launch_with_threads(prepared, data, stream, threads, mr.get_temporary_mr(), pairs.data());

  std::vector<device_span<pair_t const>> spans;
  spans.reserve(groups);
  for (size_type group = 0; group < groups; ++group) {
    spans.emplace_back(pairs.data() + static_cast<std::size_t>(group) * input.size(), input.size());
  }
  auto columns = cudf::make_strings_column_batch(spans, stream, mr.get_output_mr());
  return std::make_unique<table>(std::move(columns));
}

std::unique_ptr<column> extract_single_impl(strings_column_view const& input,
                                            execution_spec const& prog,
                                            cuda::stream_ref stream,
                                            cudf::memory_resources mr)
{
  if (input.is_empty()) { return make_empty_column(type_id::STRING); }
  auto groups = prog.groups_count();
  CUDF_EXPECTS(groups > 0, "capture groups not found in regex pattern", std::invalid_argument);

  rmm::device_uvector<pair_t> pairs(input.size(), stream, mr.get_temporary_mr());
  auto data      = get_input_data(input, stream);
  auto& prepared = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
  launch(prepared, data, stream, mr.get_temporary_mr(), pairs.data());
  return make_strings(pairs, stream, mr);
}

std::unique_ptr<column> enumerate_impl(strings_column_view const& input,
                                       execution_spec const& prog,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  auto capture_count = prog.groups_count();
  auto findall       = prog.op == operation::FINDALL;
  auto groups        = prog.captures == strings::capture_groups::EXTRACT ? capture_count : 0;
  if (findall) {
    CUDF_EXPECTS(groups <= 1, "findall does not support more than 1 capture group");
  } else {
    CUDF_EXPECTS(groups > 0, "extract_all requires group indicators in the regex pattern.");
  }
  if (input.is_empty()) { return make_empty_lists_column(data_type{type_id::STRING}); }

  auto counts     = make_numeric_column(data_type{type_id::INT32},
                                    input.size(),
                                    mask_state::UNALLOCATED,
                                    stream,
                                    mr.get_temporary_mr());
  auto validity   = make_numeric_column(data_type{type_id::BOOL8},
                                      input.size(),
                                      mask_state::UNALLOCATED,
                                      stream,
                                      mr.get_temporary_mr());
  auto data       = get_input_data(input, stream);
  auto cache_plan = select_span_cache(data, prog, stream, mr.get_temporary_mr());
  std::optional<rmm::device_uvector<std::int64_t>> cache;
  std::optional<rmm::device_uvector<std::uint8_t>> overflow;
  if (cache_plan) {
    auto values = execution_spec_accessor::cache_values(prog);
    cache.emplace(static_cast<std::size_t>(cache_plan.rows) * cache_plan.capacity * values,
                  stream,
                  mr.get_temporary_mr());
    overflow.emplace(input.size(), stream, mr.get_temporary_mr());
    CUDF_CUDA_TRY(cudaMemsetAsync(overflow->data(), 0, overflow->size(), stream.get()));
    auto& size_kernel = execution_spec_accessor::cache_size_kernel(prog, data.offset64);
    launch(size_kernel,
           data,
           stream,
           mr.get_temporary_mr(),
           counts->mutable_view().head<void>(),
           validity->mutable_view().head<void>(),
           cache->data(),
           cache_plan.capacity,
           overflow->data(),
           cache_plan.shift);
  } else {
    auto& size_kernel = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
    launch(size_kernel,
           data,
           stream,
           mr.get_temporary_mr(),
           counts->mutable_view().head<void>(),
           validity->mutable_view().head<void>());
  }

  auto [offsets, total] = cudf::detail::make_offsets_child_column(
    counts->view().begin<size_type>(), counts->view().end<size_type>(), stream, mr);
  rmm::device_uvector<pair_t> pairs(total, stream, mr.get_temporary_mr());
  if (total > 0) {
    if (cache_plan) {
      auto write_cached = [&](auto* input_offsets) {
        thrust::for_each_n(
          rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
          cuda::counting_iterator<size_type>{0},
          input.size(),
          cached_enumeration_writer<std::remove_pointer_t<decltype(input_offsets)>>{
            data.chars,
            input_offsets,
            data.row_offset,
            cache->data(),
            overflow->data(),
            offsets->view().data<size_type>(),
            pairs.data(),
            cache_plan.capacity,
            cache_plan.shift,
            execution_spec_accessor::cache_values(prog),
            groups,
            findall});
      };
      if (data.offset64) {
        write_cached(static_cast<std::int64_t const*>(data.offsets));
      } else {
        write_cached(static_cast<std::int32_t const*>(data.offsets));
      }
      auto& emit_kernel = execution_spec_accessor::cache_emit_kernel(prog, data.offset64);
      launch(emit_kernel,
             data,
             stream,
             mr.get_temporary_mr(),
             pairs.data(),
             offsets->view().data<size_type>(),
             overflow->data());
    } else {
      auto& emit_kernel = execution_spec_accessor::kernel(prog, kernel_role::EMIT, data.offset64);
      launch(emit_kernel,
             data,
             stream,
             mr.get_temporary_mr(),
             pairs.data(),
             offsets->view().data<size_type>());
    }
  }
  auto strings_output = make_strings(pairs, stream, mr);

  auto [null_mask, null_count] = [&]() -> std::pair<cuda::device_buffer<bitmask_type>, size_type> {
    if (findall) {
      return {cudf::detail::copy_bitmask(input.parent(), stream, mr.get_output_mr()),
              input.null_count()};
    }
    auto converted = cudf::bools_to_mask(validity->view(), stream, mr.get_output_mr());
    return {std::move(*converted.first), converted.second};
  }();
  return make_lists_column(
    input.size(), std::move(offsets), std::move(strings_output), null_count, std::move(null_mask));
}

using replacement_piece = codegen::replacement_piece;

std::vector<replacement_piece> literal_replacement(std::string_view replacement)
{
  return {{std::string{replacement}, std::nullopt}};
}

std::vector<replacement_piece> parse_backref_replacement(std::string_view replacement,
                                                         std::optional<size_type> group_count)
{
  CUDF_EXPECTS(!replacement.empty(), "Parameter replacement must not be empty");
  auto uses_backslash = false;
  for (std::size_t index = 0; index + 1 < replacement.size(); ++index) {
    if (replacement[index] == '\\' &&
        std::isdigit(static_cast<std::uint8_t>(replacement[index + 1])) != 0) {
      uses_backslash = true;
      break;
    }
  }

  std::vector<replacement_piece> result;
  std::string literal;
  auto flush_literal = [&] {
    if (!literal.empty()) {
      result.push_back({std::move(literal), std::nullopt});
      literal.clear();
    }
  };
  for (std::size_t position = 0; position < replacement.size();) {
    auto capture_begin = std::string_view::npos;
    auto capture_end   = std::string_view::npos;
    if (uses_backslash && replacement[position] == '\\' && position + 1 < replacement.size() &&
        std::isdigit(static_cast<std::uint8_t>(replacement[position + 1])) != 0) {
      capture_begin = position + 1;
      capture_end   = capture_begin;
      while (capture_end < replacement.size() &&
             std::isdigit(static_cast<std::uint8_t>(replacement[capture_end])) != 0) {
        ++capture_end;
      }
    } else if (!uses_backslash && replacement[position] == '$' &&
               position + 3 < replacement.size() && replacement[position + 1] == '{' &&
               std::isdigit(static_cast<std::uint8_t>(replacement[position + 2])) != 0) {
      capture_begin = position + 2;
      capture_end   = capture_begin;
      while (capture_end < replacement.size() &&
             std::isdigit(static_cast<std::uint8_t>(replacement[capture_end])) != 0) {
        ++capture_end;
      }
      if (capture_end == replacement.size() || replacement[capture_end] != '}') {
        capture_begin = std::string_view::npos;
      }
    }

    if (capture_begin == std::string_view::npos) {
      literal.push_back(replacement[position++]);
      continue;
    }

    std::uint64_t capture = 0;
    for (auto index = capture_begin; index < capture_end; ++index) {
      capture = capture * 10U + static_cast<std::uint64_t>(replacement[index] - '0');
    }
    auto max_group =
      group_count.has_value() ? std::ranges::min(*group_count, size_type{99}) : size_type{99};
    CUDF_EXPECTS(capture <= static_cast<std::uint64_t>(max_group),
                 "Group index numbers must be in the range 0 to group count");
    flush_literal();
    result.push_back({{}, static_cast<size_type>(capture)});
    position = uses_backslash ? capture_end : capture_end + 1;
  }
  flush_literal();
  return result;
}

std::unique_ptr<column> replace_impl(strings_column_view const& input,
                                     execution_spec const& prog,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  if (input.is_empty()) { return make_empty_column(type_id::STRING); }
  if (prog.pattern.empty()) {
    return std::make_unique<column>(input.parent(), stream, mr.get_output_mr());
  }
  auto sizes         = make_numeric_column(data_type{type_id::INT32},
                                   input.size(),
                                   mask_state::UNALLOCATED,
                                   stream,
                                   mr.get_temporary_mr());
  auto data          = get_input_data(input, stream);
  auto average_bytes = data.chars_bytes / data.rows;
  auto executor      = execution_spec_accessor::executor(prog);
  auto literal       = executor == regex_ir::executor_kind::SINGLE_BYTE_LITERAL ||
                 executor == regex_ir::executor_kind::PACKED_ASCII_LITERAL ||
                 executor == regex_ir::executor_kind::PACKED_UTF8_LITERAL;
  // Long complex replacements benefit from independently scheduled blocks.
  auto desired_threads = !literal && average_bytes >= 384 ? 128U : 256U;
  if (average_bytes <= 32) { desired_threads = literal ? 512U : 1024U; }
  auto launch_replace = [&](retained_kernel const& prepared, auto... args) {
    launch_with_threads(prepared,
                        data,
                        stream,
                        std::ranges::min(prepared.threads, desired_threads),
                        mr.get_temporary_mr(),
                        args...);
  };
  auto cache_plan = select_span_cache(data, prog, stream, mr.get_temporary_mr());
  std::optional<rmm::device_uvector<std::int64_t>> cache;
  std::optional<rmm::device_uvector<std::uint8_t>> overflow;
  std::optional<rmm::device_uvector<size_type>> match_counts;
  cudf::detail::device_scalar<std::int32_t> size_overflow(0, stream, mr.get_temporary_mr());
  if (cache_plan) {
    auto values = execution_spec_accessor::cache_values(prog);
    cache.emplace(static_cast<std::size_t>(cache_plan.rows) * cache_plan.capacity * values,
                  stream,
                  mr.get_temporary_mr());
    overflow.emplace(input.size(), stream, mr.get_temporary_mr());
    match_counts.emplace(input.size(), stream, mr.get_temporary_mr());
    CUDF_CUDA_TRY(cudaMemsetAsync(overflow->data(), 0, overflow->size(), stream.get()));
    auto& size_kernel = execution_spec_accessor::cache_size_kernel(prog, data.offset64);
    launch_replace(size_kernel,
                   sizes->mutable_view().head<void>(),
                   cache->data(),
                   cache_plan.capacity,
                   overflow->data(),
                   cache_plan.shift,
                   match_counts->data(),
                   size_overflow.data());
  } else {
    auto& size_kernel = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
    launch_replace(size_kernel, sizes->mutable_view().head<void>(), size_overflow.data());
  }
  CUDF_EXPECTS(size_overflow.value(stream) == 0,
               "Size of output string exceeds the column size limit",
               std::overflow_error);
  auto [offsets, total] = cudf::strings::detail::make_offsets_child_column(
    sizes->view().begin<size_type>(), sizes->view().end<size_type>(), stream, mr);
  rmm::device_buffer chars(total, stream, mr.get_output_mr());
  if (total > 0) {
    auto output_offset64 = offsets->type().id() == type_id::INT64;
    if (cache_plan) {
      auto& emit_kernel =
        execution_spec_accessor::cache_emit_kernel(prog, data.offset64, output_offset64);
      launch_replace(emit_kernel,
                     chars.data(),
                     offsets->view().head<void>(),
                     cache->data(),
                     cache_plan.capacity,
                     overflow->data(),
                     cache_plan.shift,
                     match_counts->data());
    } else {
      auto& emit_kernel =
        execution_spec_accessor::kernel(prog, kernel_role::EMIT, data.offset64, output_offset64);
      launch_replace(emit_kernel, chars.data(), offsets->view().head<void>());
    }
  }
  return make_strings_column(
    input.size(),
    std::move(offsets),
    std::move(chars),
    input.null_count(),
    cudf::detail::copy_bitmask(input.parent(), stream, mr.get_output_mr()));
}

struct split_result {
  rmm::device_uvector<pair_t> pairs;
  std::unique_ptr<column> offsets;
  size_type columns;
};

struct split_pair_reader {
  pair_t const* pairs;
  size_type const* offsets;
  size_type column_index;

  __device__ pair_t operator()(size_type row) const
  {
    auto begin = offsets[row];
    auto count = offsets[row + 1] - begin;
    return column_index < count ? pairs[begin + column_index] : pair_t{nullptr, 0};
  }
};

split_result generate_split_pairs(strings_column_view const& input,
                                  execution_spec const& prog,
                                  bool offsets_are_output,
                                  cuda::stream_ref stream,
                                  cudf::memory_resources mr)
{
  CUDF_EXPECTS(!prog.pattern.empty(), "Parameter pattern must not be empty");
  auto reverse  = prog.op == operation::RSPLIT || prog.op == operation::RSPLIT_RECORD;
  auto maxsplit = execution_spec_accessor::options(prog).maxsplit;
  auto reverse_limited =
    reverse && maxsplit > 0 && maxsplit < std::numeric_limits<size_type>::max();

  auto counts     = make_numeric_column(data_type{type_id::INT32},
                                    input.size(),
                                    mask_state::UNALLOCATED,
                                    stream,
                                    mr.get_temporary_mr());
  auto data       = get_input_data(input, stream);
  auto cache_plan = select_span_cache(data, prog, stream, mr.get_temporary_mr());
  std::optional<rmm::device_uvector<std::int64_t>> cache;
  std::optional<rmm::device_uvector<std::uint8_t>> overflow;
  if (cache_plan) {
    cache.emplace(static_cast<std::size_t>(cache_plan.rows) * (cache_plan.capacity + 1) * 2,
                  stream,
                  mr.get_temporary_mr());
    overflow.emplace(input.size(), stream, mr.get_temporary_mr());
    CUDF_CUDA_TRY(cudaMemsetAsync(overflow->data(), 0, overflow->size(), stream.get()));
    auto const role =
      cache_plan.shift == 0 ? kernel_role::CACHE_SIZE : kernel_role::CACHE_SIZE_STRIDED;
    auto& size_kernel = execution_spec_accessor::kernel(prog, role, data.offset64);
    launch(size_kernel,
           data,
           stream,
           mr.get_temporary_mr(),
           counts->mutable_view().head<void>(),
           cache->data(),
           cache_plan.capacity,
           overflow->data(),
           cache_plan.shift);
  } else {
    auto& size_kernel = execution_spec_accessor::kernel(prog, kernel_role::PRIMARY, data.offset64);
    launch(size_kernel, data, stream, mr.get_temporary_mr(), counts->mutable_view().head<void>());
  }

  auto maximum = cudf::reduce(counts->view(),
                              *make_max_aggregation<reduce_aggregation>(),
                              data_type{type_id::INT32},
                              stream,
                              mr.get_temporary_mr());
  auto columns = static_cast<numeric_scalar<size_type> const&>(*maximum).value(stream);
  if (reverse_limited) { columns = std::ranges::min(columns, maxsplit + 1); }
  columns = std::ranges::max(columns, size_type{1});

  auto effective_count =
    cuda::proclaim_return_type<size_type>([reverse_limited, maxsplit] __device__(size_type count) {
      return reverse_limited ? cuda::std::ranges::min(count, maxsplit + 1) : count;
    });
  auto effective_begin =
    cuda::transform_iterator(counts->view().begin<size_type>(), effective_count);
  auto effective_end = effective_begin + input.size();
  auto offsets_mr =
    offsets_are_output ? mr : cudf::memory_resources{mr.get_temporary_mr(), mr.get_temporary_mr()};
  auto [effective_offsets, effective_total] =
    cudf::detail::make_offsets_child_column(effective_begin, effective_end, stream, offsets_mr);

  std::unique_ptr<column> full_offsets;
  auto full_total = effective_total;
  if (reverse_limited) {
    std::tie(full_offsets, full_total) = cudf::detail::make_offsets_child_column(
      counts->view().begin<size_type>(),
      counts->view().end<size_type>(),
      stream,
      cudf::memory_resources{mr.get_temporary_mr(), mr.get_temporary_mr()});
  }

  rmm::device_uvector<pair_t> pairs(effective_total, stream, mr.get_temporary_mr());
  rmm::device_uvector<std::int64_t> spans(
    static_cast<std::size_t>(full_total) * 2, stream, mr.get_temporary_mr());
  if (effective_total > 0) {
    auto effective_data = effective_offsets->view().data<size_type>();
    auto full_data      = reverse_limited ? full_offsets->view().data<size_type>() : effective_data;
    if (cache_plan) {
      auto write_cached = [&](auto* input_offsets) {
        thrust::for_each_n(
          rmm::exec_policy_nosync(stream, mr.get_temporary_mr()),
          cuda::counting_iterator<size_type>{0},
          input.size(),
          cached_split_writer<std::remove_pointer_t<decltype(input_offsets)>>{data.chars,
                                                                              input_offsets,
                                                                              data.row_offset,
                                                                              cache->data(),
                                                                              overflow->data(),
                                                                              effective_data,
                                                                              full_data,
                                                                              pairs.data(),
                                                                              cache_plan.capacity,
                                                                              cache_plan.shift,
                                                                              reverse});
      };
      if (data.offset64) {
        write_cached(static_cast<std::int64_t const*>(data.offsets));
      } else {
        write_cached(static_cast<std::int32_t const*>(data.offsets));
      }
      auto& emit_kernel = execution_spec_accessor::cache_emit_kernel(prog, data.offset64);
      launch(emit_kernel,
             data,
             stream,
             mr.get_temporary_mr(),
             pairs.data(),
             effective_data,
             full_data,
             spans.data(),
             overflow->data());
    } else {
      auto& emit_kernel = execution_spec_accessor::kernel(prog, kernel_role::EMIT, data.offset64);
      launch(emit_kernel,
             data,
             stream,
             mr.get_temporary_mr(),
             pairs.data(),
             effective_data,
             full_data,
             spans.data());
    }
  }
  return {std::move(pairs), std::move(effective_offsets), columns};
}

std::unique_ptr<column> split_record_impl(strings_column_view const& input,
                                          execution_spec const& prog,
                                          cuda::stream_ref stream,
                                          cudf::memory_resources mr)
{
  CUDF_EXPECTS(!prog.pattern.empty(), "Parameter pattern must not be empty");
  if (auto const& literal = execution_spec_accessor::split_literal(prog); literal) {
    auto const delimiter = string_scalar(*literal, true, stream, mr.get_temporary_mr());
    auto const limit     = execution_spec_accessor::options(prog).maxsplit;
    return prog.op == operation::RSPLIT_RECORD
             ? cudf::strings::detail::rsplit_record(
                 input, delimiter, limit, stream, mr.get_output_mr())
             : cudf::strings::detail::split_record(
                 input, delimiter, limit, stream, mr.get_output_mr());
  }
  if (input.is_empty()) { return make_empty_lists_column(data_type{type_id::STRING}); }

  auto result         = generate_split_pairs(input, prog, true, stream, mr);
  auto strings_output = make_strings(result.pairs, stream, mr);
  return make_lists_column(input.size(),
                           std::move(result.offsets),
                           std::move(strings_output),
                           input.null_count(),
                           cudf::detail::copy_bitmask(input.parent(), stream, mr.get_output_mr()));
}

std::unique_ptr<table> split_table_impl(strings_column_view const& input,
                                        execution_spec const& prog,
                                        cuda::stream_ref stream,
                                        cudf::memory_resources mr)
{
  if (auto const& literal = execution_spec_accessor::split_literal(prog); literal) {
    auto const delimiter = string_scalar(*literal, true, stream, mr.get_temporary_mr());
    auto const limit     = execution_spec_accessor::options(prog).maxsplit;
    return prog.op == operation::RSPLIT
             ? cudf::strings::detail::rsplit(input, delimiter, limit, stream, mr.get_output_mr())
             : cudf::strings::detail::split(input, delimiter, limit, stream, mr.get_output_mr());
  }
  if (input.is_empty()) {
    std::vector<std::unique_ptr<column>> columns;
    columns.emplace_back(make_empty_column(type_id::STRING));
    return std::make_unique<table>(std::move(columns));
  }

  auto result       = generate_split_pairs(input, prog, false, stream, mr);
  auto offsets_data = result.offsets->view().data<size_type>();
  std::vector<std::unique_ptr<column>> columns;
  columns.reserve(result.columns);
  for (size_type index = 0; index < result.columns; ++index) {
    auto begin = cudf::detail::make_counting_transform_iterator(
      0, split_pair_reader{result.pairs.data(), offsets_data, index});
    columns.emplace_back(cudf::strings::detail::make_strings_column(
      begin, begin + input.size(), stream, mr.get_output_mr()));
  }
  return std::make_unique<table>(std::move(columns));
}
}  // namespace detail

retained_kernel const& execution_spec_accessor::kernel(execution_spec const& prog,
                                                       kernel_role role,
                                                       bool offset64,
                                                       bool output_offset64)
{
  auto& impl         = *prog._impl;
  auto const slot    = kernel_slot(role, offset64, output_offset64);
  auto const& recipe = impl.recipes[slot];
  CUDF_EXPECTS(recipe.has_value(), "Requested kernel is unavailable for this regex JIT operation");

  std::call_once(impl.once[slot], [&] {
    auto value = compile_kernel(impl.matcher,
                                impl.operation,
                                impl.executor,
                                impl.workspace_bytes,
                                recipe->wrapper,
                                recipe->name);
    if (role == kernel_role::WARP_LITERAL) { value.threads = std::min(value.threads, 256U); }
    impl.kernels[slot].emplace(std::move(value));
  });
  return *impl.kernels[slot];
}

execution_spec::execution_spec(std::string_view pattern,
                               operation operation,
                               execution_options const& program_options,
                               strings::regex_flags flags,
                               strings::capture_groups captures)
  : pattern{pattern}, op{operation}, flags{flags}, captures{captures}, options{program_options}
{
  try {
    auto compile_pattern           = normalize_pattern(pattern);
    auto compile_options           = make_compile_options(flags);
    compile_options.capture_groups = captures == strings::capture_groups::EXTRACT;
    if (operation == operation::EXTRACT_SINGLE && program_options.group.has_value()) {
      compile_options.extract_capture_group =
        static_cast<std::uint32_t>(*program_options.group + 1);
    }
    auto internal = internal_operation(operation);
    if (operation == operation::FINDALL && captures == strings::capture_groups::NON_CAPTURE) {
      internal = regex_ir::operation_kind::FIND_ALL;
    }
    auto replacement_operation =
      operation == operation::REPLACE || operation == operation::REPLACE_WITH_BACKREFS;
    CUDF_EXPECTS(operation != operation::REPLACE_WITH_BACKREFS ||
                   !program_options.max_replace_count.has_value(),
                 "max_replace_count is only supported for replace_re programs");
    auto native_replace   = replacement_operation && !program_options.max_replace_count.has_value();
    auto replacement_text = program_options.replacement.value_or("");
    if (operation == operation::REPLACE_WITH_BACKREFS) {
      CUDF_EXPECTS(program_options.replacement.has_value(),
                   "replace_with_backrefs requires a replacement in execution_options");
    }
    auto replacement      = detail::literal_replacement(replacement_text);
    auto validation_error = std::optional<std::string>{};
    if (native_replace && operation == operation::REPLACE_WITH_BACKREFS) {
      try {
        replacement = detail::parse_backref_replacement(replacement_text, std::nullopt);
      } catch (cudf::logic_error const& error) {
        validation_error = error.what();
        replacement      = detail::literal_replacement("");
        native_replace   = false;
      }
    }

    auto compiled = [&] {
      if (!native_replace) {
        return regex_ir::compile(compile_pattern, internal, std::nullopt, compile_options);
      }
      try {
        return regex_ir::compile(compile_pattern,
                                 regex_ir::operation_kind::REPLACE,
                                 codegen::encode_replacement(replacement),
                                 compile_options);
      } catch (std::invalid_argument const& error) {
        if (operation != operation::REPLACE_WITH_BACKREFS) { throw; }
        auto fallback = regex_ir::compile(compile_pattern, internal, std::nullopt, compile_options);
        validation_error = error.what();
        replacement      = detail::literal_replacement("");
        native_replace   = false;
        return fallback;
      }
    }();
    auto capture_count = static_cast<size_type>(compiled.capture_count);
    if (!native_replace && operation == operation::REPLACE_WITH_BACKREFS &&
        !validation_error.has_value()) {
      try {
        replacement = detail::parse_backref_replacement(replacement_text, capture_count);
      } catch (cudf::logic_error const& error) {
        validation_error = error.what();
        replacement      = detail::literal_replacement("");
      }
    }
    auto executor            = compiled.executor;
    auto exact_literal_bytes = std::move(compiled.exact_literal_bytes);
    auto repeated_builtin    = compiled.repeated_builtin;
    auto matcher             = std::move(compiled.cuda_source);
    using kernel_recipe      = compiled_spec::kernel_recipe;
    auto recipes             = std::array<std::optional<kernel_recipe>, kernel_slot_count>{};
    auto cache_values        = size_type{0};
    auto kernel_operation    = replacement_operation ? regex_ir::operation_kind::REPLACE : internal;

    auto const split_operation = operation == operation::SPLIT || operation == operation::RSPLIT ||
                                 operation == operation::SPLIT_RECORD ||
                                 operation == operation::RSPLIT_RECORD;
    // This metadata proves a single nonempty literal language from the parsed
    // IR, including escaped, grouped and singleton-class spellings.
    // Retain the packed JIT matcher for multibyte delimiters, whose native
    // split path can cost more than the literal matcher and span generation.
    std::optional<std::string> split_literal;
    if (split_operation && exact_literal_bytes && !exact_literal_bytes->empty() &&
        std::ranges::all_of(*exact_literal_bytes, [](unsigned char byte) {
          constexpr auto ascii_limit = 128U;
          return byte < ascii_limit;
        })) {
      split_literal = exact_literal_bytes;
    }
    // Regex rsplit keeps the last forward, nonoverlapping matches. Native
    // rsplit searches backwards, which is equivalent only for unbordered
    // delimiters ("aba" on "ababa" distinguishes the two policies).
    auto const reverse_split =
      operation == operation::RSPLIT || operation == operation::RSPLIT_RECORD;
    if (split_literal && reverse_split && has_literal_overlap(*split_literal)) {
      split_literal.reset();
    }
    auto const allow_span_cache = program_options.span_cache_policy == span_cache_policy::FORCE ||
                                  (program_options.span_cache_policy == span_cache_policy::AUTO &&
                                   span_cache_weight(executor, split_operation) != 0);

    std::array const offset_widths{false, true};
    auto add_pass = [&](kernel_role role, auto&& make_wrapper, std::string const& name) {
      for (auto offset64 : offset_widths) {
        recipes[kernel_slot(role, offset64)] = kernel_recipe{make_wrapper(offset64), name};
      }
    };
    auto add_output_offset_pass =
      [&](kernel_role role, auto&& make_wrapper, std::string const& name) {
        for (auto offset64 : offset_widths) {
          for (auto output_offset64 : offset_widths) {
            recipes[kernel_slot(role, offset64, output_offset64)] =
              kernel_recipe{make_wrapper(offset64, output_offset64), name};
          }
        }
      };
    switch (operation) {
      case operation::CONTAINS:
      case operation::MATCHES:
      case operation::COUNT:
      case operation::FIND:
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_fixed_kernel(offset64, internal, repeated_builtin, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.fixed");
        if (operation == operation::CONTAINS) {
          if (exact_literal_bytes.has_value()) {
            for (auto offset64 : offset_widths) {
              auto recipe = kernel_recipe{codegen::make_warp_literal_contains_kernel(
                                            offset64, *exact_literal_bytes, KERNEL_ENTRY),
                                          "cudf.experimental.regex.warp_literal_contains"};
              recipes[kernel_slot(kernel_role::WARP_LITERAL, offset64)] = std::move(recipe);
            }
          }
        }
        break;
      case operation::EXTRACT:
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_capture_kernel(
              offset64, (capture_count + 1) * 2, 0, capture_count, true, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.extract");
        break;
      case operation::EXTRACT_SINGLE: {
        CUDF_EXPECTS(program_options.group.has_value(),
                     "extract_single requires a group in execution_options");
        auto group = *program_options.group;
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_capture_kernel(
              offset64, (capture_count + 1) * 2, group, 1, false, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.extract_single");
        break;
      }
      case operation::EXTRACT_ALL_RECORD:
      case operation::FINDALL: {
        auto findall = operation == operation::FINDALL;
        auto groups  = captures == strings::capture_groups::EXTRACT ? capture_count : 0;
        auto slots   = (capture_count + 1) * 2;
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_enumeration_size_kernel(
              offset64, slots, findall ? 1 : groups, !findall, false, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.enumerate_size");
        add_pass(
          kernel_role::EMIT,
          [&](bool offset64) {
            return codegen::make_enumeration_emit_kernel(
              offset64, slots, groups, findall, false, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.enumerate_emit");
        if (allow_span_cache) {
          cache_values = slots;
          for (auto offset64 : offset_widths) {
            recipes[kernel_slot(kernel_role::CACHE_SIZE, offset64)] =
              kernel_recipe{codegen::make_enumeration_size_kernel(
                              offset64, slots, findall ? 1 : groups, !findall, true, KERNEL_ENTRY),
                            "cudf.experimental.regex.enumerate_cache_size"};
            recipes[kernel_slot(kernel_role::CACHE_EMIT, offset64)] =
              kernel_recipe{codegen::make_enumeration_emit_kernel(
                              offset64, slots, groups, findall, true, KERNEL_ENTRY),
                            "cudf.experimental.regex.enumerate_overflow_emit"};
            if (program_options.span_cache_policy == span_cache_policy::AUTO) {
              recipes[kernel_slot(kernel_role::SAMPLE, offset64)] = kernel_recipe{
                codegen::make_span_cache_sample_kernel(offset64, false, slots, -1, KERNEL_ENTRY),
                "cudf.experimental.regex.enumerate_sample"};
            }
          }
        }
        break;
      }
      case operation::REPLACE:
      case operation::REPLACE_WITH_BACKREFS: {
        if (native_replace) {
          add_pass(
            kernel_role::PRIMARY,
            [&](bool offset64) {
              return codegen::make_replace_kernel(offset64, false, false, KERNEL_ENTRY);
            },
            "cudf.experimental.regex.replace_size");
          add_output_offset_pass(
            kernel_role::EMIT,
            [&](bool offset64, bool output_offset64) {
              return codegen::make_replace_kernel(offset64, true, output_offset64, KERNEL_ENTRY);
            },
            "cudf.experimental.regex.replace_emit");
          break;
        }
        auto limit =
          program_options.max_replace_count.has_value() && *program_options.max_replace_count > 0
            ? *program_options.max_replace_count
          : program_options.max_replace_count == 0 ? 0
                                                   : std::numeric_limits<size_type>::max();
        auto slots = (capture_count + 1) * 2;
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_limited_replace_kernel(
              offset64, false, false, false, replacement, slots, limit, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.replace_size");
        add_output_offset_pass(
          kernel_role::EMIT,
          [&](bool offset64, bool output_offset64) {
            return codegen::make_limited_replace_kernel(
              offset64, true, output_offset64, false, replacement, slots, limit, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.replace_emit");
        if (allow_span_cache) {
          cache_values = slots;
          for (auto offset64 : offset_widths) {
            recipes[kernel_slot(kernel_role::CACHE_SIZE, offset64)] = kernel_recipe{
              codegen::make_limited_replace_kernel(
                offset64, false, false, true, replacement, slots, limit, KERNEL_ENTRY),
              "cudf.experimental.regex.replace_cache_size"};
            if (program_options.span_cache_policy == span_cache_policy::AUTO) {
              recipes[kernel_slot(kernel_role::SAMPLE, offset64)] = kernel_recipe{
                codegen::make_span_cache_sample_kernel(offset64, false, slots, limit, KERNEL_ENTRY),
                "cudf.experimental.regex.replace_sample"};
            }
            for (auto output_offset64 : offset_widths) {
              recipes[kernel_slot(kernel_role::CACHE_EMIT, offset64, output_offset64)] =
                kernel_recipe{
                  codegen::make_limited_replace_kernel(
                    offset64, true, output_offset64, true, replacement, slots, limit, KERNEL_ENTRY),
                  "cudf.experimental.regex.replace_cache_emit"};
            }
          }
        }
        break;
      }
      case operation::SPLIT:
      case operation::RSPLIT:
      case operation::SPLIT_RECORD:
      case operation::RSPLIT_RECORD: {
        if (split_literal) { break; }
        auto reverse = operation == operation::RSPLIT || operation == operation::RSPLIT_RECORD;
        add_pass(
          kernel_role::PRIMARY,
          [&](bool offset64) {
            return codegen::make_split_size_kernel(
              offset64, reverse ? -1 : program_options.maxsplit, false, false, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.split_size");
        add_pass(
          kernel_role::EMIT,
          [&](bool offset64) {
            return codegen::make_split_emit_kernel(
              offset64, reverse, program_options.maxsplit, false, KERNEL_ENTRY);
          },
          "cudf.experimental.regex.split_emit");
        if (allow_span_cache) {
          cache_values = 2;
          for (auto offset64 : offset_widths) {
            recipes[kernel_slot(kernel_role::CACHE_SIZE, offset64)] = kernel_recipe{
              codegen::make_split_size_kernel(
                offset64, reverse ? -1 : program_options.maxsplit, true, false, KERNEL_ENTRY),
              "cudf.experimental.regex.split_cache_size"};
            recipes[kernel_slot(kernel_role::CACHE_SIZE_STRIDED, offset64)] = kernel_recipe{
              codegen::make_split_size_kernel(
                offset64, reverse ? -1 : program_options.maxsplit, true, true, KERNEL_ENTRY),
              "cudf.experimental.regex.split_cache_size_strided"};
            recipes[kernel_slot(kernel_role::CACHE_EMIT, offset64)] =
              kernel_recipe{codegen::make_split_emit_kernel(
                              offset64, reverse, program_options.maxsplit, true, KERNEL_ENTRY),
                            "cudf.experimental.regex.split_overflow_emit"};
            if (program_options.span_cache_policy == span_cache_policy::AUTO) {
              recipes[kernel_slot(kernel_role::SAMPLE, offset64)] = kernel_recipe{
                codegen::make_span_cache_sample_kernel(
                  offset64, true, 2, reverse ? -1 : program_options.maxsplit, KERNEL_ENTRY),
                "cudf.experimental.regex.split_sample"};
            }
          }
        }
        break;
      }
    }
    _impl                       = std::make_unique<compiled_spec>();
    _impl->capture_count        = capture_count;
    _impl->matcher              = std::move(matcher);
    _impl->operation            = kernel_operation;
    _impl->workspace_bytes      = compiled.workspace_bytes;
    _impl->recipes              = std::move(recipes);
    _impl->executor             = executor;
    _impl->cache_values         = cache_values;
    _impl->uses_character_flags = repeated_builtin.has_value();
    _impl->validation_error     = std::move(validation_error);
    _impl->split_literal        = std::move(split_literal);
  } catch (std::invalid_argument const& error) {
    CUDF_FAIL(error.what());
  }
}

execution_spec::~execution_spec() = default;
size_type execution_spec::groups_count() const { return _impl->capture_count; }

execution_handle get_spec(std::string_view pattern,
                          operation op,
                          execution_options const& options,
                          regex_flags flags,
                          capture_groups captures)
{
  auto result = std::make_shared<execution_spec>(pattern, op, options, flags, captures);
  if (options.eager_compile) {
    for (std::size_t slot = 0; slot < kernel_slot_count; ++slot) {
      if (result->_impl->recipes[slot]) {
        static_cast<void>(execution_spec_accessor::kernel(
          *result, static_cast<kernel_role>(slot / 4), (slot & 2) != 0, (slot & 1) != 0));
      }
    }
  }
  return result;
}

std::unique_ptr<column> execute_column(strings_column_view const& input,
                                       execution_spec const& spec,
                                       cuda::stream_ref stream,
                                       cudf::memory_resources mr)
{
  switch (spec.op) {
    case operation::CONTAINS:
    case operation::MATCHES:
      return detail::fixed_result(input, spec, data_type{type_id::BOOL8}, stream, mr);
    case operation::COUNT:
    case operation::FIND:
      return detail::fixed_result(input, spec, data_type{type_id::INT32}, stream, mr);
    case operation::EXTRACT_SINGLE: {
      if (input.is_empty()) { return make_empty_column(type_id::STRING); }
      auto group = spec.options.group.value();
      CUDF_EXPECTS(group >= 0 && group < spec.groups_count(),
                   "group parameter outside the range of capture groups found in the regex pattern",
                   std::invalid_argument);
      return detail::extract_single_impl(input, spec, stream, mr);
    }
    case operation::EXTRACT_ALL_RECORD:
    case operation::FINDALL: return detail::enumerate_impl(input, spec, stream, mr);
    case operation::REPLACE_WITH_BACKREFS:
      CUDF_EXPECTS(!spec.pattern.empty(), "Parameter pattern must not be empty");
      CUDF_EXPECTS(!spec._impl->validation_error, spec._impl->validation_error.value_or(""));
      [[fallthrough]];
    case operation::REPLACE: return detail::replace_impl(input, spec, stream, mr);
    case operation::SPLIT_RECORD:
    case operation::RSPLIT_RECORD: return detail::split_record_impl(input, spec, stream, mr);
    default: CUDF_FAIL("Regex operation requires a table result");
  }
}

std::unique_ptr<table> execute_table(strings_column_view const& input,
                                     execution_spec const& spec,
                                     cuda::stream_ref stream,
                                     cudf::memory_resources mr)
{
  if (spec.op == operation::EXTRACT) { return detail::extract_impl(input, spec, stream, mr); }
  CUDF_EXPECTS(spec.op == operation::SPLIT || spec.op == operation::RSPLIT,
               "Regex operation requires a column result");
  CUDF_EXPECTS(!spec.pattern.empty(), "Parameter pattern must not be empty");
  return detail::split_table_impl(input, spec, stream, mr);
}
}  // namespace cudf::strings::detail::regex_jit
