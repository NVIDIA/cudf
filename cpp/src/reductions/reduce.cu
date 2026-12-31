/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "groupby/hash/group_keys.hpp"
#include "jit/cache.hpp"
#include "jit/error.hpp"
#include "jit/helpers.hpp"
#include "jit/kernel_reflection.hpp"
#include "jit/reflect.hpp"
#include "jit/util.hpp"
#include "reductions/jit/reduce_by_key_kernel.cuh"
#include "reductions/jit/reduce_kernel.cuh"
#include "reductions/jit/segmented_reduce_kernel.cuh"
#include "reductions/segment_chunk.hpp"
#include "reductions/segmented_reduction_schedule.cuh"
#include "runtime/context.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/layout.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/execution_env.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/errc.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/exec_policy.hpp>

#include <cub/device/device_copy.cuh>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/optional>
#include <cuda/std/tuple>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/tabulate.h>

#include <rtcx/rtcx.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace {

constexpr int32_t default_block_size    = 8 * detail::warp_size;
constexpr int32_t reduction_table_index = 0;

constexpr size_t small_state_bytes       = 64;
constexpr size_t medium_state_bytes      = 256;
constexpr size_t max_shuffle_state_bytes = 512;

constexpr int32_t single_block_rows_per_thread = 16;

// Smaller segmented blocks improve occupancy with scalar input-accessor metadata.
constexpr int32_t max_segmented_block_size = 4 * detail::warp_size;

// Largest block size used for tiled keyed reductions.
constexpr int32_t max_tile_block_size = 256;

// Each thread holds one state per group, so both limits bound register pressure.
constexpr int32_t max_groups_per_thread  = 4;
constexpr size_t max_private_state_bytes = 48;

constexpr auto state_buffer_env =
  cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};

struct reduction_launch_config {
  int32_t block_size = default_block_size;
  size_t state_bytes = 0;
  bool warp_reduce   = true;
};

void validate_reduction(reduce_udf const& udf,
                        std::span<data_type const> states,
                        std::span<data_type const> outputs,
                        bool has_filter_inputs)
{
  CUDF_EXPECTS(!has_filter_inputs || !udf.filter.empty(),
               "A filter symbol is required when filter inputs are specified",
               std::invalid_argument);
  CUDF_EXPECTS(
    !udf.init.empty() && !udf.update.empty() && !udf.merge.empty() && !udf.finalize.empty(),
    "The init, update, merge, and finalize symbols are required",
    std::invalid_argument);

  auto supported_type = [](data_type type) {
    return type.id() != type_id::EMPTY && (is_fixed_width(type) || type.id() == type_id::STRING);
  };
  CUDF_EXPECTS(std::ranges::all_of(states, supported_type),
               "JIT reduction state types must be fixed-width or strings",
               std::invalid_argument);
  CUDF_EXPECTS(std::ranges::all_of(outputs, supported_type),
               "JIT reduction output types must be fixed-width or strings",
               std::invalid_argument);
}

void perform_checks(reduce_udf const& udf,
                    std::span<reduce_input const> inputs,
                    std::span<reduce_input const> filter_inputs,
                    std::span<data_type const> states,
                    std::span<data_type const> outputs,
                    std::optional<size_type> max_segment_size = std::nullopt,
                    std::optional<size_type> rows             = std::nullopt)
{
  validate_reduction(udf, states, outputs, !filter_inputs.empty());

  for (auto args : {inputs, filter_inputs}) {
    for (auto const& input : args) {
      if (auto const* view = std::get_if<column_view>(&input)) {
        CUDF_EXPECTS(!rows || *rows == view->size(),
                     "Reduction input lengths must match",
                     std::invalid_argument);
        rows = view->size();
      }
      CUDF_EXPECTS(std::holds_alternative<column_view>(input) ||
                     std::holds_alternative<scalar_column_view>(input) ||
                     std::holds_alternative<user_data>(input) ||
                     std::holds_alternative<row_index>(input),
                   "Reduction inputs must be columns, scalars, user data, or row_index",
                   std::invalid_argument);
      auto const view = jit::as_column_view(input);
      CUDF_EXPECTS(is_fixed_width(view.type()) || is_dictionary(view.type()) ||
                     view.type().id() == type_id::STRING,
                   "JIT reduction inputs must be fixed-width, dictionary or string columns",
                   std::invalid_argument);
      if (is_dictionary(view.type())) {
        CUDF_EXPECTS(view.num_children() == 2,
                     "Dictionary inputs must contain indices and keys children",
                     std::invalid_argument);
      }
    }
  }

  if (max_segment_size.has_value()) {
    CUDF_EXPECTS(
      *max_segment_size >= 0, "Maximum segment size must be nonnegative", std::invalid_argument);
  }
}

std::vector<encoded_column_view> make_encoded_inputs(std::span<reduce_input const> values,
                                                     int64_t rows)
{
  std::vector<encoded_column_view> result;
  for (auto const& value : values) {
    result.push_back(std::visit(
      [&](auto const& value) -> encoded_column_view {
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (std::is_same_v<T, column_view>) {
          return encoded_column_view::from_column_view(value, rows, true);
        } else if constexpr (std::is_same_v<T, scalar_column_view>) {
          return encoded_column_view::from_column_view(value.as_column_view(), rows, false);
        } else if constexpr (std::is_same_v<T, user_data>) {
          return encoded_column_view::constant(value, rows);
        } else {
          return encoded_column_view::indices<size_type>(0, rows);
        }
      },
      value));
  }
  return result;
}

int64_t validate_inputs(std::span<encoded_column_view const> inputs,
                        std::span<encoded_column_view const> filter_inputs)
{
  encoded_table_view input_table{inputs};
  encoded_table_view filter_table{filter_inputs};
  CUDF_EXPECTS(
    inputs.empty() || filter_inputs.empty() || input_table.num_rows() == filter_table.num_rows(),
    "Reduction input lengths must match",
    std::invalid_argument);
  auto rows = std::max(input_table.num_rows(), filter_table.num_rows());
  CUDF_EXPECTS(rows <= std::numeric_limits<size_type>::max(),
               "JIT reduction input exceeds the cuDF row limit",
               std::overflow_error);
  for (auto columns : {inputs, filter_inputs}) {
    for (auto const& input : columns) {
      CUDF_EXPECTS(input.accessor() == encoded_column_view::accessor_type::USER_DATA ||
                     is_fixed_width(input.decoded_type()) ||
                     input.decoded_type().id() == type_id::STRING,
                   "JIT reduction inputs must be fixed-width, dictionary or string columns",
                   std::invalid_argument);
    }
  }
  return rows;
}

// Wider states use smaller blocks to limit register pressure, and the widest skip warp shuffles.
reduction_launch_config launch_config_of(detail::layout const& layout)
{
  auto block_size = layout.size <= small_state_bytes         ? default_block_size
                    : layout.size <= medium_state_bytes      ? default_block_size / 2
                    : layout.size <= max_shuffle_state_bytes ? default_block_size / 4
                                                             : detail::warp_size;
  return {.block_size  = block_size,
          .state_bytes = layout.size,
          .warp_reduce = layout.size <= max_shuffle_state_bytes};
}

struct reflection {
  struct callback {
    std::string_view target{};
    std::string_view type_macro{};
    std::vector<std::string> parameters{};
    std::string signature{};
    std::string symbol{};
  };

  struct kernel {
    std::vector<std::string> state_types{};
    detail::layout state_layout{};
    reduction_launch_config config{};
    std::string instance{};
    std::vector<struct callback> callbacks{};
    bool use_minimal = true;
    std::vector<encoded_column_view> encoded_inputs;
    std::vector<encoded_column_view> encoded_filter_inputs;
    std::vector<detail::kernel_reflection::codec_binding> bindings;
    std::vector<detail::kernel_reflection::codec_binding> filter_bindings;
  };

  struct kernel_parameters {
    kernel spec;
    std::string input_accessors;
    std::string filter_accessors;
    std::string output_accessors;
  };

  static std::vector<std::string> value_parameters(std::span<std::string const> types,
                                                   bool optional)
  {
    std::vector<std::string> result;
    for (auto const& type : types) {
      result.push_back(optional && type != "cudf::voidptr_t"
                         ? rtcx::reflect_template("cuda::std::optional", type)
                         : type);
    }
    return result;
  }

  static std::pair<std::vector<std::string>, std::string> outputs(
    std::span<data_type const> outputs, bool optional)
  {
    std::vector<std::string> output_types;
    std::vector<std::string> accessors;
    for (size_t i = 0; i < outputs.size(); ++i) {
      auto type = type_to_name(jit::physical_type_of(outputs[i]));
      output_types.push_back(type);
      accessors.push_back(rtcx::reflect_template(
        "cudf::jit::column_accessor",
        rtcx::reflect(i),
        outputs[i].id() == type_id::STRING ? rtcx::reflect_template("cudf::repr_element", type)
                                           : type,
        rtcx::reflect(false),
        rtcx::reflect(reduction_table_index)));
    }
    return {value_parameters(output_types, optional),
            rtcx::reflect_template("cudf::jit::type_list", accessors)};
  }

  static std::vector<std::string> state(std::span<data_type const> states, bool optional)
  {
    std::vector<std::string> state_types;
    for (auto type : states) {
      state_types.push_back(type_to_name(jit::physical_type_of(type)));
    }
    return value_parameters(state_types, optional);
  }

  static detail::layout state_layout(std::span<data_type const> states, bool optional)
  {
    auto layout = states.empty() ? detail::layout_of<cuda::std::tuple<>> : detail::layout{};
    for (auto type : states) {
      layout = layout.extend(type_dispatcher(jit::physical_type_of(type), [&]<typename T> {
        return optional ? detail::layout_of<cuda::std::optional<T>> : detail::layout_of<T>;
      }));
    }
    return layout.aligned();
  }

  static struct callback callback(std::string_view target,
                                  std::string_view type_macro,
                                  std::ranges::input_range auto&& first,
                                  std::span<std::string const> second,
                                  std::string_view symbol)
  {
    std::vector<std::string> parameters;
    std::ranges::copy(first, std::back_inserter(parameters));
    parameters.insert(parameters.end(), second.begin(), second.end());
    auto signature = std::format("cudf::errc({})", detail::string_join(parameters, {}, ", "));
    return {.target     = target,
            .type_macro = type_macro,
            .parameters = std::move(parameters),
            .signature  = std::move(signature),
            .symbol     = std::string{symbol}};
  }

  static kernel_parameters parameters(reduce_udf const& udf,
                                      std::pair<std::vector<std::string>, std::string> input,
                                      std::pair<std::vector<std::string>, std::string> filter_input,
                                      std::span<data_type const> states,
                                      std::span<data_type const> outputs,
                                      bool optional_values)
  {
    auto [input_types, input_accessors]   = std::move(input);
    auto [filter_types, filter_accessors] = std::move(filter_input);
    auto [output_types, output_accessors] = reflection::outputs(outputs, optional_values);
    auto state_types                      = reflection::state(states, optional_values);
    auto layout                           = reflection::state_layout(states, optional_values);
    auto pointer_type                     = [](auto const& type) { return type + "*"; };
    auto output_pointers                  = output_types | std::views::transform(pointer_type);
    auto state_pointers                   = state_types | std::views::transform(pointer_type);

    std::string const filter_outputs[]{"bool*"};

    std::vector<struct callback> callbacks{
      callback("__cudf_reduce_init", "CUDF_REDUCE_INIT_UDF_TYPE", state_pointers, {}, udf.init),
      callback("__cudf_reduce_update",
               "CUDF_REDUCE_UPDATE_UDF_TYPE",
               state_pointers,
               input_types,
               udf.update),
      callback("__cudf_reduce_merge",
               "CUDF_REDUCE_MERGE_UDF_TYPE",
               state_pointers,
               state_types,
               udf.merge),
      callback("__cudf_reduce_finalize",
               "CUDF_REDUCE_FINALIZE_UDF_TYPE",
               output_pointers,
               state_types,
               udf.finalize),
      callback("__cudf_reduce_filter",
               "CUDF_REDUCE_FILTER_UDF_TYPE",
               filter_outputs,
               filter_types,
               udf.filter.empty() ? "__cudf_all_true" : udf.filter)};

    return {.spec             = {.state_types  = std::move(state_types),
                                 .state_layout = layout,
                                 .config       = launch_config_of(layout),
                                 .callbacks    = std::move(callbacks)},
            .input_accessors  = std::move(input_accessors),
            .filter_accessors = std::move(filter_accessors),
            .output_accessors = std::move(output_accessors)};
  }

  static std::pair<std::vector<std::string>, std::string> encoded_inputs(
    std::span<encoded_column_view const> inputs,
    bool optional,
    int32_t first,
    std::vector<detail::kernel_reflection::codec_binding>& bindings)
  {
    std::vector<std::string> types;
    std::vector<std::string> accessors;
    for (int32_t i = 0; i < std::ssize(inputs); ++i) {
      auto const& input = inputs[i];
      for (auto const* descriptor : {&input.value_decoder(), &input.validity_decoder()}) {
        CUDF_EXPECTS(!descriptor->has_value() || (*descriptor)->has_tiling(1),
                     "Scalar JIT reduction requires TileDim 1 decoding",
                     std::invalid_argument);
      }
      auto index     = first + i;
      auto reflected = detail::kernel_reflection::reflect_accessor(
        input, i, detail::accessor_binding{{2 * index, 1, 1}, {2 * index + 1, 1, 1}}, true, true);
      if (reflected.binding.has_value()) { bindings.push_back(*reflected.binding); }
      accessors.push_back(
        rtcx::reflect_template("cudf::detail::indexed", rtcx::reflect(i), reflected.name));
      auto plain = input.accessor() == encoded_column_view::accessor_type::USER_DATA ||
                   input.accessor() == encoded_column_view::accessor_type::INDEXED;
      types.push_back(optional && !plain
                        ? rtcx::reflect_template("cuda::std::optional", reflected.value_type)
                        : reflected.value_type);
    }
    return {std::move(types), rtcx::reflect_template("cudf::jit::type_list", accessors)};
  }

  static kernel_parameters parameters(reduce_udf const& udf,
                                      std::span<encoded_column_view const> inputs,
                                      std::span<encoded_column_view const> filter_inputs,
                                      std::span<data_type const> states,
                                      std::span<data_type const> outputs,
                                      bool optional_values)
  {
    std::vector<detail::kernel_reflection::codec_binding> bindings;
    auto input = encoded_inputs(inputs, optional_values, 0, bindings);
    std::vector<detail::kernel_reflection::codec_binding> filter_bindings;
    auto filter = encoded_inputs(filter_inputs, optional_values, inputs.size(), filter_bindings);
    auto [spec, input_accessors, filter_accessors, output_accessors] =
      parameters(udf, std::move(input), std::move(filter), states, outputs, optional_values);
    spec.encoded_inputs.assign(inputs.begin(), inputs.end());
    spec.encoded_filter_inputs.assign(filter_inputs.begin(), filter_inputs.end());
    spec.bindings        = std::move(bindings);
    spec.filter_bindings = std::move(filter_bindings);
    return {std::move(spec),
            std::move(input_accessors),
            std::move(filter_accessors),
            std::move(output_accessors)};
  }

  static kernel reduce_kernel(reduce_udf const& udf,
                              std::span<encoded_column_view const> inputs,
                              std::span<encoded_column_view const> filter_inputs,
                              std::span<data_type const> states,
                              std::span<data_type const> outputs,
                              bool optional_values)
  {
    auto [spec, input_accessors, filter_accessors, output_accessors] =
      parameters(udf, inputs, filter_inputs, states, outputs, optional_values);
    spec.instance = rtcx::reflect_template(
      "cudf::detail::reduce_kernel",
      rtcx::reflect(optional_values),
      input_accessors,
      filter_accessors,
      output_accessors,
      rtcx::reflect(spec.config.block_size),
      rtcx::reflect(spec.config.warp_reduce),
      rtcx::reflect_template("cudf::detail::reduce_state", spec.state_types));
    return std::move(spec);
  }

  static kernel segmented_reduce_kernel(reduce_udf const& udf,
                                        std::span<encoded_column_view const> inputs,
                                        std::span<encoded_column_view const> filter_inputs,
                                        std::span<data_type const> states,
                                        std::span<data_type const> outputs,
                                        bool optional_values)
  {
    auto [spec, input_accessors, filter_accessors, output_accessors] =
      parameters(udf, inputs, filter_inputs, states, outputs, optional_values);
    spec.config.block_size = std::min(spec.config.block_size, max_segmented_block_size);
    spec.instance          = rtcx::reflect_template(
      "cudf::detail::segmented_reduce_kernel",
      rtcx::reflect(optional_values),
      input_accessors,
      filter_accessors,
      output_accessors,
      rtcx::reflect(spec.config.block_size),
      rtcx::reflect(spec.config.warp_reduce),
      rtcx::reflect_template("cudf::detail::reduce_state", spec.state_types));
    return std::move(spec);
  }

  static kernel reduce_by_key_kernel(reduce_udf const& udf,
                                     std::span<encoded_column_view const> inputs,
                                     std::span<encoded_column_view const> filter_inputs,
                                     std::span<data_type const> states,
                                     std::span<data_type const> outputs,
                                     bool optional_values,
                                     std::span<encoded_column_view const> keys,
                                     int32_t block_size,
                                     int32_t items_per_thread,
                                     int32_t lanes_per_group,
                                     int32_t groups_per_thread)
  {
    auto [spec, input_accessors, filter_accessors, output_accessors] =
      parameters(udf, inputs, filter_inputs, states, outputs, optional_values);
    spec.config.block_size = block_size;
    // CUB's block radix sort uses CUDA runtime types omitted by NVRTC's minimal prelude.
    spec.use_minimal = false;

    std::vector<std::string> key_accessors;
    for (int32_t i = 0; i < std::ssize(keys); ++i) {
      key_accessors.push_back(rtcx::reflect_template(
        "cudf::detail::indexed", rtcx::reflect(i), detail::cxx_accessor_of(keys[i])));
    }

    spec.instance =
      rtcx::reflect_template("cudf::detail::reduce_by_key_kernel",
                             rtcx::reflect(optional_values),
                             input_accessors,
                             filter_accessors,
                             output_accessors,
                             rtcx::reflect_template("cudf::jit::type_list", key_accessors),
                             rtcx::reflect(block_size),
                             rtcx::reflect(items_per_thread),
                             rtcx::reflect(lanes_per_group),
                             rtcx::reflect_template("cudf::detail::reduce_state", spec.state_types),
                             rtcx::reflect(groups_per_thread));
    return std::move(spec);
  }
};

std::pair<kernel, reduction_launch_config> get_kernel(reduce_udf const& udf,
                                                      reflection::kernel const& spec,
                                                      std::string const& path)
{
  CUDF_FUNC_RANGE();

  // The kernel depends only on physical types and fixed callback entry points. A separate adapter
  // forwards those entry points to the user symbols, so user fragments link unchanged.

  auto type_defines = detail::string_join(
    spec.callbacks,
    [](auto const& callback) {
      return std::format("#define {} {}", callback.type_macro, callback.signature);
    },
    "\n");

  auto source = std::format(
    R"CUDA(
#define CUDF_REDUCE_STATE {}
#define CUDF_REDUCE_STATE_SIZE {}
#define CUDF_REDUCE_STATE_ALIGNMENT {}
{}
#define CUDF_KERNEL_INSTANCE {}
  )CUDA",
    rtcx::reflect_template("cudf::detail::reduce_state", spec.state_types),
    spec.state_layout.size,
    spec.state_layout.alignment,
    type_defines,
    spec.instance);

  char const* const names[]{"cudf/detail/kernel_instance.cuh"};
  char const* const headers[]{source.c_str()};

  auto fragment = get_kernel_fragment(path, path, names, headers, spec.instance, spec.use_minimal);

  std::vector<udf_adapter> adapters;
  for (auto const& callback : spec.callbacks) {
    adapters.push_back({callback.symbol, callback.target, callback.parameters});
  }
  auto dispatch = get_udf_adapter(adapters);

  std::vector<rtcx::memory_fragment> fragments{
    {fragment->view(), rtcx::binary_type::LTO_IR, nullptr}};

  if (dispatch) { fragments.push_back({dispatch->view(), rtcx::binary_type::LTO_IR, nullptr}); }

  for (auto& fragment : udf.fragments) {
    fragments.push_back({fragment.data, jit::as_rtcx_binary_type(fragment.type), nullptr});
  }

  std::array binders{
    detail::kernel_reflection::get_codec_binder_fragment(spec.encoded_inputs, spec.bindings),
    detail::kernel_reflection::get_codec_binder_fragment(spec.encoded_filter_inputs,
                                                         spec.filter_bindings)};
  for (auto const& binder : binders) {
    if (binder.has_value()) {
      fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, (*binder)->view()}));
    }
  }
  for (auto const& fragment : detail::kernel_reflection::collect_fragments(
         spec.encoded_inputs, spec.encoded_filter_inputs, {})) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }

  return {get_lto_linked_kernel(path, {}, fragments), spec.config};
}

// Own all staging and device storage until output metadata has been read back.
struct scope_t {
  struct output_t {
    data_type type;
    cuda::device_buffer<std::byte> data;
    cuda::device_buffer<bitmask_type> null_mask;

    bool nullable() const { return null_mask.size() != 0; }
  };

  encoded_table_view::device_buffer input_views;
  encoded_table_view::device_buffer filter_views;
  cuda::device_buffer<__int128_t> min_keys;
  cuda::device_buffer<__int128_t> max_keys;
  cuda::device_buffer<mutable_column_device_view_core> output_views;
  std::vector<output_t> outputs;
  cuda::host_buffer<__int128_t> host_min_keys;
  cuda::host_buffer<__int128_t> host_max_keys;
  cuda::host_buffer<mutable_column_device_view_core> host_outputs;
  cuda::host_buffer<size_type> host_null_counts;
  cuda::device_buffer<size_type> null_counts;
  cuda::host_buffer<detail::packed_evaluation_status> host_status;
  cuda::device_buffer<detail::packed_evaluation_status> status;
  size_type num_rows;
  cuda::stream_ref stream;
  memory_resources mr;

  static output_t allocate_output(
    data_type type, size_type num_rows, bool nullable, cuda::stream_ref stream, memory_resources mr)
  {
    auto const is_string = type.id() == type_id::STRING;
    return {
      .type = type,
      .data = cuda::device_buffer<std::byte>(
        stream,
        is_string ? mr.get_temporary_mr() : mr.get_output_mr(),
        static_cast<size_t>(num_rows) * (is_string ? sizeof(string_view) : size_of(type)),
        cuda::no_init,
        cuda::std::execution::prop{cuda::allocation_alignment,
                                   is_string ? alignof(string_view) : align_of(type)}),
      .null_mask = create_null_mask(num_rows,
                                    nullable ? mask_state::ALL_VALID : mask_state::UNALLOCATED,
                                    stream,
                                    mr.get_output_mr())};
  }

  scope_t(std::span<encoded_column_view const> inputs,
          std::span<encoded_column_view const> filter_inputs,
          std::span<data_type const> types,
          size_type num_segments,
          bool nullable,
          cuda::stream_ref stream,
          memory_resources mr,
          std::span<__int128_t const> key_minima = {},
          std::span<__int128_t const> key_maxima = {})
    : input_views(encoded_table_view{inputs}.to_device(stream, mr.as_temporary())),
      filter_views(encoded_table_view{filter_inputs}.to_device(stream, mr.as_temporary())),
      min_keys(stream, mr.get_temporary_mr(), key_minima.size(), cuda::no_init),
      max_keys(stream, mr.get_temporary_mr(), key_maxima.size(), cuda::no_init),
      output_views(stream, mr.get_temporary_mr(), types.size(), cuda::no_init),
      host_min_keys(stream, get_pinned_memory_resource(), key_minima.size(), cuda::no_init),
      host_max_keys(stream, get_pinned_memory_resource(), key_minima.size(), cuda::no_init),
      host_outputs(stream, get_pinned_memory_resource(), output_views.size(), cuda::no_init),
      host_null_counts(
        stream, get_pinned_memory_resource(), nullable ? types.size() : 0, cuda::no_init),
      null_counts(stream, mr.get_temporary_mr(), host_null_counts.size(), cuda::no_init),
      host_status(stream, get_pinned_memory_resource(), 1, cuda::no_init),
      status(stream, mr.get_temporary_mr(), 1, cuda::no_init),
      num_rows(num_segments),
      stream(stream),
      mr(mr)
  {
    // Complete stream-ordered allocations before initializing the staging buffers on the CPU.
    detail::sync_stream(stream);

    if (!key_minima.empty()) {
      std::ranges::copy(key_minima, host_min_keys.data());
      std::ranges::copy(key_maxima, host_max_keys.data());
      detail::cuda_memcpy_async<__int128_t>(
        min_keys,
        host_span<__int128_t const>{host_min_keys.data(), key_minima.size(), true},
        stream);
      detail::cuda_memcpy_async<__int128_t>(
        max_keys,
        host_span<__int128_t const>{host_max_keys.data(), key_maxima.size(), true},
        stream);
    }
    outputs.reserve(output_views.size());

    for (auto type : types) {
      auto output = allocate_output(type, num_segments, nullable, stream, mr);
      host_outputs.data()[outputs.size()] = mutable_column_device_view::create(
        type, num_segments, output.data.data(), output.null_mask.data(), 0, nullptr, 0);
      outputs.push_back(std::move(output));
    }

    std::fill_n(host_null_counts.data(), host_null_counts.size(), size_type{0});
    detail::cuda_memcpy_async<size_type>(
      null_counts,
      host_span<size_type const>{host_null_counts.data(), host_null_counts.size(), true},
      stream);
    std::fill_n(host_status.data(), host_status.size(), detail::evaluation_status::success);
    detail::cuda_memcpy_async<detail::packed_evaluation_status>(
      status,
      host_span<detail::packed_evaluation_status const>{
        host_status.data(), host_status.size(), true},
      stream);
    detail::cuda_memcpy_async<mutable_column_device_view_core>(
      output_views,
      host_span<mutable_column_device_view_core const>{
        host_outputs.data(), host_outputs.size(), true},
      stream);
  }

  std::unique_ptr<table> finalize()
  {
    detail::cuda_memcpy_async<detail::packed_evaluation_status>(
      host_span<detail::packed_evaluation_status>{host_status.data(), host_status.size(), true},
      device_span<detail::packed_evaluation_status const>{status.data(), status.size()},
      stream);

    detail::cuda_memcpy_async<size_type>(
      host_span<size_type>{host_null_counts.data(), host_null_counts.size(), true},
      device_span<size_type const>{null_counts.data(), null_counts.size()},
      stream);

    detail::sync_stream(stream);

    detail::handle_evaluation_status(*host_status.data(), {}, "Reduction UDF evaluation");

    std::vector<std::unique_ptr<column>> columns;

    for (auto col : std::views::iota(size_t{0}, outputs.size())) {
      auto& output   = outputs[col];
      auto num_nulls = output.nullable() ? host_null_counts.data()[col] : size_type{0};
      if (output.type.id() == type_id::STRING) {
        auto* views = reinterpret_cast<string_view const*>(output.data.data());
        columns.push_back(strings::detail::make_strings_column(
          device_span<string_view const>{views, static_cast<size_t>(num_rows)},
          std::move(output.null_mask),
          num_nulls,
          stream,
          mr));
      } else {
        columns.push_back(std::make_unique<column>(
          output.type, num_rows, std::move(output.data), std::move(output.null_mask), num_nulls));
      }
    }

    return std::make_unique<table>(std::move(columns), num_rows);
  }
};

void launch_reduce(kernel_ref kernel,
                   reduction_launch_config config,
                   size_type num_rows,
                   scope_t& scope,
                   encoded_table_view::device_buffer const& inputs,
                   encoded_table_view::device_buffer const& filter_inputs)
{
  CUDF_FUNC_RANGE();

  auto stream = scope.stream;
  auto mr     = scope.mr.get_temporary_mr();

  // Small inputs use one block, which also finalizes, so no merge launch is needed. Larger grids
  // are capped at the occupancy recommendation, and the grid-stride loop covers the remaining rows.
  auto occupancy = kernel.max_occupancy_config(0, config.block_size);
  auto grid =
    num_rows <= config.block_size * single_block_rows_per_thread
      ? 1
      : std::min<int32_t>(cuda::ceil_div(num_rows, config.block_size), occupancy.min_grid_size);

  // Deallocation is stream ordered, so these buffers outlive the launches below.
  auto make_states = [&](size_t count) {
    return cuda::device_buffer<std::byte>(
      stream, mr, count * config.state_bytes, cuda::no_init, state_buffer_env);
  };
  auto partials = make_states(grid);
  auto result   = make_states(1);
  auto scratch  = make_states(config.warp_reduce ? 0 : grid * config.block_size);

  auto launch = [&](detail::reduce_phase phase,
                    bool finalize_inline,
                    int64_t rows,
                    int32_t blocks,
                    void const* source,
                    void* destination) {
    kernel.launch_with({static_cast<uint32_t>(blocks)},
                       {static_cast<uint32_t>(config.block_size)},
                       0,
                       stream,
                       phase,
                       finalize_inline,
                       rows,
                       inputs.columns().data(),
                       inputs.varying().data(),
                       filter_inputs.columns().data(),
                       filter_inputs.varying().data(),
                       scope.output_views.data(),
                       scope.null_counts.data(),
                       source,
                       destination,
                       scratch.data(),
                       scope.status.data());
  };

  launch(detail::reduce_phase::REDUCE, grid == 1, num_rows, grid, nullptr, partials.data());

  if (grid > 1) {
    launch(detail::reduce_phase::GRID_MERGE, true, grid, 1, partials.data(), result.data());
  }
}

void launch_segmented_reduce(kernel_ref kernel,
                             reduction_launch_config config,
                             device_span<size_type const> offsets,
                             device_span<size_type const> row_indices,
                             std::optional<size_type> max_segment_size,
                             scope_t& scope)
{
  CUDF_FUNC_RANGE();

  auto stream = scope.stream;
  auto mr     = scope.mr.get_temporary_mr();

  auto schedule = detail::make_grouped_rows(
    row_indices.begin(), offsets, max_segment_size, stream, scope.mr.as_temporary());

  auto segments      = static_cast<size_type>(offsets.size() - 1);
  auto direct_groups = schedule.num_direct_groups();
  auto long_groups   = schedule.num_long_groups();

  auto chunks = static_cast<size_type>(schedule.chunk_ranges.size());

  // Size the persistent grid for the compiled block size, not a different suggested block size.
  auto max_grid_dim = std::max<int32_t>(
    1, kernel.active_blocks_per_sm(config.block_size, 0) * detail::num_multiprocessors());
  auto scratch_blocks =
    config.warp_reduce ? 0 : std::min(max_grid_dim, std::max(direct_groups, chunks));

  cuda::device_buffer<std::byte> partials(
    stream, mr, static_cast<size_t>(chunks) * config.state_bytes, cuda::no_init, state_buffer_env);
  cuda::device_buffer<std::byte> scratch(
    stream,
    mr,
    static_cast<size_t>(scratch_blocks) * config.block_size * config.state_bytes,
    cuda::no_init,
    state_buffer_env);

  auto launch = [&](detail::segmented_reduce_phase phase,
                    int64_t num_items,
                    size_type const* work_offsets,
                    size_type const* scheduled_item_ids,
                    detail::segment_chunk const* chunk_ranges,
                    int32_t items_per_block) {
    auto grid_dim = std::min<int64_t>(cuda::ceil_div(num_items, items_per_block), max_grid_dim);
    kernel.launch_with({static_cast<uint32_t>(grid_dim)},
                       {static_cast<uint32_t>(config.block_size)},
                       0,
                       stream,
                       phase,
                       num_items,
                       work_offsets,
                       scheduled_item_ids,
                       chunk_ranges,
                       row_indices.data(),
                       scope.input_views.columns().data(),
                       scope.input_views.varying().data(),
                       scope.filter_views.columns().data(),
                       scope.filter_views.varying().data(),
                       scope.output_views.data(),
                       scope.null_counts.data(),
                       partials.data(),
                       scratch.data(),
                       scope.status.data());
  };

  // Find short segments by scanning offsets.
  if (schedule.warp_groups.size() < static_cast<size_t>(segments)) {
    launch(detail::segmented_reduce_phase::REDUCE_SHORT_SEGMENTS,
           segments,
           offsets.data(),
           nullptr,
           nullptr,
           config.block_size);
  }

  // Reduce each whole segment with one warp or block.
  if (direct_groups != 0) {
    auto groups_per_block = config.warp_reduce ? config.block_size / detail::warp_size : 1;
    launch(detail::segmented_reduce_phase::REDUCE_WHOLE_SEGMENTS,
           direct_groups,
           offsets.data(),
           schedule.warp_groups.data(),
           nullptr,
           groups_per_block);
  }

  // Reduce long segments in chunks, then merge and finalize.
  if (long_groups != 0) {
    auto* long_group_ids = schedule.warp_groups.data() + direct_groups;
    launch(detail::segmented_reduce_phase::REDUCE_SEGMENT_CHUNKS,
           chunks,
           nullptr,
           schedule.chunk_order.data(),
           schedule.chunk_ranges.data(),
           1);
    launch(detail::segmented_reduce_phase::FINALIZE_LONG_SEGMENTS,
           long_groups,
           schedule.group_chunks.data(),
           long_group_ids,
           nullptr,
           1);
  }
}

auto keyed_reduce_tile_shape(size_type num_rows, size_type num_groups)
{
  constexpr uint32_t max_items_per_thread = 8;

  // Short inputs use smaller tiles to give more SMs work. With enough rows for two
  // blocks per SM, larger blocks can give wider key ranges more lanes per group.
  auto rows_per_sm        = static_cast<uint32_t>(num_rows / detail::num_multiprocessors());
  auto prefer_large_block = num_groups > 2 * detail::warp_size &&
                            rows_per_sm >= 2 * max_tile_block_size * max_items_per_thread;
  auto block_size_limit = prefer_large_block ? uint32_t{max_tile_block_size} : 128u;
  auto min_block_size   = std::bit_ceil(static_cast<uint32_t>(num_groups));
  auto block_size       = static_cast<int32_t>(std::max(
    min_block_size,
    std::clamp(std::bit_floor(rows_per_sm), uint32_t{detail::warp_size}, block_size_limit)));

  // Use the largest tile that still gives about one block per SM.
  auto items_per_thread = static_cast<int32_t>(std::clamp(
    std::bit_floor(rows_per_sm / static_cast<uint32_t>(block_size)), 1u, max_items_per_thread));

  // Give each group as many lanes as fit in the block, up to a full warp.
  auto lanes_per_group = static_cast<int32_t>(std::min(
    uint32_t{detail::warp_size}, std::bit_floor(static_cast<uint32_t>(block_size / num_groups))));

  return std::tuple{block_size, items_per_thread, lanes_per_group};
}

void launch_keyed_reduce(kernel_ref kernel,
                         reduction_launch_config const& config,
                         int32_t items_per_thread,
                         size_type num_rows,
                         size_type num_groups,
                         scope_t& scope,
                         encoded_table_view::device_buffer const& keys)
{
  CUDF_FUNC_RANGE();

  auto stream = scope.stream;
  auto mr     = scope.mr.get_temporary_mr();

  auto rows_per_tile = config.block_size * items_per_thread;
  auto tiles         = detail::div_rounding_up_safe(num_rows, rows_per_tile);

  // Each tile owns one state per group. Merge launches read consecutive tile states for a group.
  auto partials =
    cuda::device_buffer<std::byte>(stream,
                                   mr,
                                   static_cast<size_t>(num_groups) * tiles * config.state_bytes,
                                   cuda::no_init,
                                   state_buffer_env);

  auto launch = [&](detail::keyed_reduce_phase phase,
                    size_type blocks,
                    size_type num_partials,
                    size_type chunks_per_group,
                    void const* source,
                    void* destination) {
    kernel.launch_with({static_cast<uint32_t>(blocks)},
                       {static_cast<uint32_t>(config.block_size)},
                       0,
                       stream,
                       phase,
                       num_rows,
                       num_groups,
                       num_partials,
                       chunks_per_group,
                       keys.columns().data(),
                       scope.min_keys.data(),
                       scope.max_keys.data(),
                       scope.input_views.columns().data(),
                       scope.input_views.varying().data(),
                       scope.filter_views.columns().data(),
                       scope.filter_views.varying().data(),
                       scope.output_views.data(),
                       scope.null_counts.data(),
                       source,
                       destination,
                       scope.status.data());
  };

  if (tiles != 0) {
    launch(detail::keyed_reduce_phase::REDUCE_TILE, tiles, 0, 0, nullptr, partials.data());
  }

  // Keep enough blocks active when a few groups have many partials to merge.
  auto chunks = detail::div_rounding_up_safe(tiles, rows_per_tile);
  if (chunks > 1) {
    auto blocks = num_groups * chunks;
    auto merged = cuda::device_buffer<std::byte>(
      stream, mr, blocks * config.state_bytes, cuda::no_init, state_buffer_env);
    launch(detail::keyed_reduce_phase::MERGE_PARTIAL_CHUNK,
           blocks,
           tiles,
           chunks,
           partials.data(),
           merged.data());
    launch(
      detail::keyed_reduce_phase::FINALIZE_GROUP, num_groups, chunks, 1, merged.data(), nullptr);
  } else {
    launch(
      detail::keyed_reduce_phase::FINALIZE_GROUP, num_groups, tiles, 1, partials.data(), nullptr);
  }
}

std::unique_ptr<table> tiled_reduce_by_key(reduce_udf const& udf,
                                           std::span<encoded_column_view const> inputs,
                                           std::span<column_view const> keys,
                                           size_type num_groups,
                                           std::span<data_type const> state_types,
                                           std::span<data_type const> types,
                                           std::span<encoded_column_view const> filter_inputs,
                                           size_t state_bytes,
                                           scope_t& scope)
{
  auto const num_rows = keys.front().size();
  std::vector<encoded_column_view> encoded_keys;
  for (auto const& key : keys) {
    encoded_keys.push_back(encoded_column_view::from_column_view(key, num_rows, true));
  }
  auto key_views =
    encoded_table_view{encoded_keys}.to_device(scope.stream, scope.mr.as_temporary());
  auto const [block_size, items_per_thread, lanes_per_group] =
    keyed_reduce_tile_shape(num_rows, num_groups);
  auto const groups_per_thread =
    num_groups <= max_groups_per_thread && state_bytes <= max_private_state_bytes
      ? static_cast<int32_t>(std::bit_ceil(static_cast<uint32_t>(num_groups)))
      : 0;
  auto const optional_values = udf.is_null_aware == null_aware::YES;
  auto const spec            = reflection::reduce_by_key_kernel(udf,
                                                     inputs,
                                                     filter_inputs,
                                                     state_types,
                                                     types,
                                                     optional_values,
                                                     encoded_keys,
                                                     block_size,
                                                     items_per_thread,
                                                     lanes_per_group,
                                                     groups_per_thread);
  auto [compiled, config] =
    get_kernel(udf, spec, "cudf/cpp/src/reductions/jit/reduce_by_key_kernel.cu");

  launch_keyed_reduce(
    compiled.get(), config, items_per_thread, num_rows, num_groups, scope, key_views);
  return scope.finalize();
}

cuda::device_buffer<size_type> encode_key_tuples(table_view const& keys,
                                                 device_span<size_type const> key_rows,
                                                 scope_t const& scope)
{
  // TODO: avoid hashing for single keys
  // TODO: for nested columns hash using other hashers?
  // TODO: can use perfect hashing up to a bitwidth of certain number of keys
  auto const stream         = scope.stream;
  auto const mr             = scope.mr.get_temporary_mr();
  auto [handles, key_views] = jit::column_views_to_device<column_device_view>(
    std::span<column_view const>{keys.begin(), keys.end()}, stream, scope.mr.as_temporary());
  cuda::device_buffer<size_type> groups(stream, mr, key_rows.size(), cuda::no_init);
  thrust::tabulate(rmm::exec_policy_nosync(stream, mr),
                   groups.begin(),
                   groups.end(),
                   [columns = device_span<column_device_view const>{key_views},
                    key_rows,
                    min_keys = scope.min_keys.data(),
                    max_keys = scope.max_keys.data()] __device__(size_type group) -> size_type {
                     auto const row     = key_rows[group];
                     __int128_t segment = 0;
                     for (size_t i = 0; i < columns.size(); ++i) {
                       auto const& column = columns[i];
                       auto const key =
                         type_dispatcher(column.type(), [&]<typename Key>() -> __int128_t {
                           if constexpr (cudf::is_integral<Key>()) {
                             return column.element<Key>(row);
                           } else {
                             return 0;
                           }
                         });
                       auto const digit = key - min_keys[i];
                       auto const radix = max_keys[i] - min_keys[i] + 1;
                       segment          = segment * radix + digit;
                     }
                     return static_cast<size_type>(segment);
                   });
  return groups;
}

// HashCSR emits only observed groups. Reorder their row ranges into the full key space.
std::pair<cuda::device_buffer<size_type>, cuda::device_buffer<size_type>> make_hash_key_range_csr(
  table_view const& keys, size_type num_groups, scope_t const& scope)
{
  auto const stream  = scope.stream;
  auto const mr      = scope.mr.as_temporary();
  auto const grouped = cudf::groupby::detail::hash::group_keys(
    keys, null_policy::INCLUDE, true, true, false, false, stream, mr);
  auto const groups              = encode_key_tuples(keys, grouped.key_indices, scope);
  auto const num_observed_groups = groups.size();
  auto const* hash_offsets       = grouped.group_offsets->data();
  auto const counts              = detail::make_counting_transform_iterator(
    size_type{0}, [hash_offsets] __device__(size_type group) -> size_type {
      return hash_offsets[group + 1] - hash_offsets[group];
    });

  auto offsets = detail::make_zeroed_device_buffer_async<size_type>(
    static_cast<size_t>(num_groups) + 1, stream, mr);
  auto const policy = rmm::exec_policy_nosync(stream, mr.get_temporary_mr());
  thrust::scatter(policy, counts, counts + num_observed_groups, groups.data(), offsets.data() + 1);
  thrust::inclusive_scan(policy, offsets.begin() + 1, offsets.end(), offsets.begin() + 1);

  cuda::device_buffer<size_type> rows(stream, mr.get_output_mr(), keys.num_rows(), cuda::no_init);
  auto const source = detail::make_counting_transform_iterator(
    size_type{0},
    [hash_offsets, hash_rows = grouped.grouped_rows->data()] __device__(
      size_type group) -> size_type const* { return hash_rows + hash_offsets[group]; });
  auto const destination = detail::make_counting_transform_iterator(
    size_type{0},
    [groups = groups.data(), offsets = offsets.data(), rows = rows.data()] __device__(
      size_type group) -> size_type* { return rows + offsets[groups[group]]; });
  CUDF_CUDA_TRY(cub::DeviceCopy::Batched(
    source, destination, counts, num_observed_groups, detail::make_env(stream, mr)));
  return {std::move(offsets), std::move(rows)};
}

std::unique_ptr<table> make_empty_reduction_result(std::span<data_type const> types)
{
  std::vector<std::unique_ptr<column>> outputs;
  for (auto type : types) {
    outputs.push_back(make_empty_column(type));
  }
  return std::make_unique<table>(std::move(outputs), 0);
}

std::unique_ptr<table> segmented_reduce_impl(reduce_udf const& udf,
                                             std::span<encoded_column_view const> inputs,
                                             device_span<size_type const> offsets,
                                             device_span<size_type const> row_indices,
                                             std::span<data_type const> state_types,
                                             std::span<data_type const> types,
                                             std::span<encoded_column_view const> filter_inputs,
                                             std::optional<size_type> max_segment_size,
                                             scope_t& scope)
{
  auto const optional_values = udf.is_null_aware == null_aware::YES;
  auto spec                  = reflection::segmented_reduce_kernel(
    udf, inputs, filter_inputs, state_types, types, optional_values);
  auto [compiled, config] =
    get_kernel(udf, spec, "cudf/cpp/src/reductions/jit/segmented_reduce_kernel.cu");
  launch_segmented_reduce(compiled.get(), config, offsets, row_indices, max_segment_size, scope);
  return scope.finalize();
}

}  // namespace

std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::span<encoded_column_view const> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> types,
                              std::span<encoded_column_view const> filter_inputs,
                              cuda::stream_ref stream,
                              memory_resources mr)
{
  CUDF_FUNC_RANGE();
  validate_reduction(udf, state_types, types, !filter_inputs.empty());
  auto rows            = validate_inputs(inputs, filter_inputs);
  auto optional_values = udf.is_null_aware == null_aware::YES;
  auto spec =
    reflection::reduce_kernel(udf, inputs, filter_inputs, state_types, types, optional_values);
  auto [compiled, config] = get_kernel(udf, spec, "cudf/cpp/src/reductions/jit/reduce_kernel.cu");
  scope_t scope(inputs, filter_inputs, types, 1, optional_values, stream, mr);
  launch_reduce(compiled.get(),
                config,
                static_cast<size_type>(rows),
                scope,
                scope.input_views,
                scope.filter_views);
  return scope.finalize();
}

std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::span<reduce_input const> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> types,
                              std::span<reduce_input const> filter_inputs,
                              cuda::stream_ref stream,
                              memory_resources mr)
{
  CUDF_FUNC_RANGE();
  perform_checks(udf, inputs, filter_inputs, state_types, types);
  auto rows =
    std::max(inputs.empty() ? size_type{0} : jit::get_projection_size(inputs),
             filter_inputs.empty() ? size_type{0} : jit::get_projection_size(filter_inputs));
  auto values  = make_encoded_inputs(inputs, rows);
  auto filters = make_encoded_inputs(filter_inputs, rows);
  return reduce(udf, values, state_types, types, filters, stream, mr);
}

std::unique_ptr<table> reduce(reduce_udf const& udf,
                              std::initializer_list<reduce_input> inputs,
                              std::span<data_type const> state_types,
                              std::span<data_type const> outputs,
                              std::span<reduce_input const> filter_inputs,
                              cuda::stream_ref stream,
                              memory_resources mr)
{
  return reduce(udf,
                std::span<reduce_input const>{inputs.begin(), inputs.size()},
                state_types,
                outputs,
                filter_inputs,
                stream,
                mr);
}

std::unique_ptr<table> segmented_reduce(reduce_udf const& udf,
                                        std::span<encoded_column_view const> inputs,
                                        device_span<size_type const> offsets,
                                        device_span<size_type const> row_indices,
                                        std::span<data_type const> state_types,
                                        std::span<data_type const> types,
                                        std::span<encoded_column_view const> filter_inputs,
                                        std::optional<size_type> max_segment_size,
                                        cuda::stream_ref stream,
                                        memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(
    !offsets.empty(), "Offsets must contain num_segments + 1 entries", std::invalid_argument);
  CUDF_EXPECTS(!row_indices.empty(), "Row indices must be nonempty", std::invalid_argument);
  auto const num_segments = offsets.size() - 1;
  CUDF_EXPECTS(num_segments <= static_cast<size_t>(std::numeric_limits<size_type>::max()),
               "Offsets must contain num_segments + 1 entries",
               std::invalid_argument);
  validate_reduction(udf, state_types, types, !filter_inputs.empty());
  validate_inputs(inputs, filter_inputs);
  CUDF_EXPECTS(!max_segment_size.has_value() || *max_segment_size >= 0,
               "Maximum segment size must be nonnegative",
               std::invalid_argument);
  if (num_segments == 0) { return make_empty_reduction_result(types); }

  auto const optional_values = udf.is_null_aware == null_aware::YES;
  scope_t scope(inputs,
                filter_inputs,
                types,
                static_cast<size_type>(num_segments),
                optional_values,
                stream,
                mr);
  return segmented_reduce_impl(
    udf, inputs, offsets, row_indices, state_types, types, filter_inputs, max_segment_size, scope);
}

std::unique_ptr<table> reduce_by_key(reduce_udf const& udf,
                                     std::span<encoded_column_view const> inputs,
                                     table_view const& keys,
                                     std::span<__int128_t const> min_keys,
                                     std::span<__int128_t const> max_keys,
                                     std::span<data_type const> state_types,
                                     std::span<data_type const> types,
                                     std::span<encoded_column_view const> filter_inputs,
                                     std::optional<size_type> max_segment_size,
                                     cuda::stream_ref stream,
                                     memory_resources mr)
{
  CUDF_FUNC_RANGE();

  auto const num_keys = static_cast<size_t>(keys.num_columns());
  CUDF_EXPECTS(num_keys > 0 && min_keys.size() == num_keys && max_keys.size() == num_keys,
               "Each key column requires a minimum and maximum",
               std::invalid_argument);

  auto const num_rows = keys.num_rows();
  validate_reduction(udf, state_types, types, !filter_inputs.empty());
  validate_inputs(inputs, filter_inputs);
  for (auto columns : {inputs, filter_inputs}) {
    CUDF_EXPECTS(columns.empty() || columns.front().size() == num_rows,
                 "Reduction input lengths must match",
                 std::invalid_argument);
  }
  CUDF_EXPECTS(!max_segment_size.has_value() || *max_segment_size >= 0,
               "Maximum segment size must be nonnegative",
               std::invalid_argument);

  size_type num_groups = 1;
  for (size_t i = 0; i < num_keys; ++i) {
    auto const& key = keys.column(i);
    CUDF_EXPECTS(is_integral(key.type()) && !key.nullable(),
                 "Segment keys must be non-nullable integer or boolean columns",
                 std::invalid_argument);
    CUDF_EXPECTS(min_keys[i] <= max_keys[i],
                 "Minimum key must be less than or equal to the maximum key",
                 std::invalid_argument);
    if (num_rows == 0) { continue; }

    auto const distance =
      static_cast<__uint128_t>(max_keys[i]) - static_cast<__uint128_t>(min_keys[i]);
    CUDF_EXPECTS(
      distance < static_cast<__uint128_t>(std::numeric_limits<size_type>::max() / num_groups),
      "Combined key range exceeds the maximum number of output rows",
      std::invalid_argument);

    num_groups *= static_cast<size_type>(distance) + 1;
  }

  if (num_rows == 0) { return make_empty_reduction_result(types); }
  auto const optional_values = udf.is_null_aware == null_aware::YES;
  auto const state_bytes     = reflection::state_layout(state_types, optional_values).size;
  auto const key_columns     = std::span<column_view const>{keys.begin(), keys.end()};
  scope_t scope(
    inputs, filter_inputs, types, num_groups, optional_values, stream, mr, min_keys, max_keys);
  if (num_groups <= max_tile_block_size && state_bytes <= small_state_bytes) {
    return tiled_reduce_by_key(
      udf, inputs, key_columns, num_groups, state_types, types, filter_inputs, state_bytes, scope);
  }

  auto [offsets, rows] = make_hash_key_range_csr(keys, num_groups, scope);
  return segmented_reduce_impl(
    udf, inputs, offsets, rows, state_types, types, filter_inputs, max_segment_size, scope);
}

std::unique_ptr<table> segmented_reduce(reduce_udf const& udf,
                                        std::span<reduce_input const> inputs,
                                        device_span<size_type const> offsets,
                                        device_span<size_type const> row_indices,
                                        std::span<data_type const> state_types,
                                        std::span<data_type const> types,
                                        std::span<reduce_input const> filter_inputs,
                                        std::optional<size_type> max_segment_size,
                                        cuda::stream_ref stream,
                                        memory_resources mr)
{
  perform_checks(udf, inputs, filter_inputs, state_types, types, max_segment_size);
  auto rows =
    std::max(inputs.empty() ? size_type{0} : jit::get_projection_size(inputs),
             filter_inputs.empty() ? size_type{0} : jit::get_projection_size(filter_inputs));
  auto values  = make_encoded_inputs(inputs, rows);
  auto filters = make_encoded_inputs(filter_inputs, rows);
  return segmented_reduce(
    udf, values, offsets, row_indices, state_types, types, filters, max_segment_size, stream, mr);
}

std::unique_ptr<table> reduce_by_key(reduce_udf const& udf,
                                     std::span<reduce_input const> inputs,
                                     table_view const& keys,
                                     std::span<__int128_t const> min_keys,
                                     std::span<__int128_t const> max_keys,
                                     std::span<data_type const> state_types,
                                     std::span<data_type const> types,
                                     std::span<reduce_input const> filter_inputs,
                                     std::optional<size_type> max_segment_size,
                                     cuda::stream_ref stream,
                                     memory_resources mr)
{
  perform_checks(udf, inputs, filter_inputs, state_types, types, max_segment_size, keys.num_rows());
  auto values  = make_encoded_inputs(inputs, keys.num_rows());
  auto filters = make_encoded_inputs(filter_inputs, keys.num_rows());
  return reduce_by_key(udf,
                       values,
                       keys,
                       min_keys,
                       max_keys,
                       state_types,
                       types,
                       filters,
                       max_segment_size,
                       stream,
                       mr);
}

std::unique_ptr<table> segmented_reduce(reduce_udf const& udf,
                                        std::initializer_list<reduce_input> inputs,
                                        device_span<size_type const> offsets,
                                        device_span<size_type const> row_indices,
                                        std::span<data_type const> state_types,
                                        std::span<data_type const> types,
                                        std::span<reduce_input const> filter_inputs,
                                        std::optional<size_type> max_segment_size,
                                        cuda::stream_ref stream,
                                        memory_resources mr)
{
  return segmented_reduce(udf,
                          std::span<reduce_input const>{inputs.begin(), inputs.size()},
                          offsets,
                          row_indices,
                          state_types,
                          types,
                          filter_inputs,
                          max_segment_size,
                          stream,
                          mr);
}

std::unique_ptr<table> reduce_by_key(reduce_udf const& udf,
                                     std::initializer_list<reduce_input> inputs,
                                     table_view const& keys,
                                     std::span<__int128_t const> min_keys,
                                     std::span<__int128_t const> max_keys,
                                     std::span<data_type const> state_types,
                                     std::span<data_type const> types,
                                     std::span<reduce_input const> filter_inputs,
                                     std::optional<size_type> max_segment_size,
                                     cuda::stream_ref stream,
                                     memory_resources mr)
{
  return reduce_by_key(udf,
                       std::span<reduce_input const>{inputs.begin(), inputs.size()},
                       keys,
                       min_keys,
                       max_keys,
                       state_types,
                       types,
                       filter_inputs,
                       max_segment_size,
                       stream,
                       mr);
}

}  // namespace cudf
