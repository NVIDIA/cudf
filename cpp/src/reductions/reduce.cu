/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/cache.hpp"
#include "jit/error.hpp"
#include "jit/helpers.hpp"
#include "jit/reflect.hpp"
#include "jit/util.hpp"
#include "reductions/jit/reduce_kernel.cuh"
#include "runtime/context.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/layout.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/errc.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/optional>
#include <cuda/std/tuple>

#include <rtcx/rtcx.hpp>

#include <algorithm>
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
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace {

enum class reduction_kind { scalar, segmented };

constexpr int32_t default_block_size    = 8 * detail::warp_size;
constexpr int32_t reduction_table_index = 0;

constexpr size_t small_state_bytes       = 64;
constexpr size_t medium_state_bytes      = 256;
constexpr size_t max_shuffle_state_bytes = 512;

constexpr int32_t single_block_rows_per_thread = 16;
constexpr int32_t segment_rows_per_thread        = 32;
constexpr int32_t max_blocks_per_segment         = 64;
constexpr size_type small_group_max_segment_size = 128;
constexpr size_t small_group_max_state_bytes     = 256;

constexpr auto state_buffer_env =
  cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};

struct reduction_launch_config {
  int32_t block_size = default_block_size;
  size_t state_bytes = 0;
  bool warp_reduce   = true;
  int32_t group_size = 0;
};

void perform_checks(reduce_udf const& udf,
                    std::span<reduce_input const> inputs,
                    std::span<reduce_input const> filter_inputs,
                    std::span<data_type const> states,
                    std::span<data_type const> outputs)
{
  CUDF_EXPECTS(filter_inputs.empty() || !udf.filter.empty(),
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

  std::optional<size_type> rows;
  for (auto args : {inputs, filter_inputs}) {
    for (auto const& input : args) {
      if (auto const* view = std::get_if<column_view>(&input)) {
        CUDF_EXPECTS(!rows || *rows == view->size(),
                     "Reduction input lengths must match",
                     std::invalid_argument);
        rows = view->size();
      }
      CUDF_EXPECTS(!std::holds_alternative<left_row_index>(input) &&
                     !std::holds_alternative<right_row_index>(input),
                   "Reduction inputs only support the current row index",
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

  static std::pair<std::vector<std::string>, std::string> inputs(
    std::span<reduce_input const> inputs, bool optional)
  {
    auto reflected =
      jit::kernel_reflection::make(optional ? null_aware::YES : null_aware::NO, inputs, {}, {});
    return {std::move(reflected.physical.parameters),
            std::move(reflected.physical.input_accessors)};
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
                                  std::string_view symbol,
                                  int32_t num_indices = 0)
  {
    std::vector<std::string> parameters(num_indices, "cudf::size_type");
    std::ranges::copy(first, std::back_inserter(parameters));
    parameters.insert(parameters.end(), second.begin(), second.end());
    auto signature = std::format("cudf::errc({})", detail::string_join(parameters, {}, ", "));
    return {.target     = target,
            .type_macro = type_macro,
            .parameters = std::move(parameters),
            .signature  = std::move(signature),
            .symbol     = std::string{symbol}};
  }

  static struct kernel kernel(reduce_udf const& udf,
                              std::span<reduce_input const> inputs,
                              std::span<reduce_input const> filter_inputs,
                              std::span<data_type const> states,
                              std::span<data_type const> outputs,
                              bool optional_values,
                              reduction_kind kind                       = reduction_kind::scalar,
                              std::optional<size_type> max_segment_size = std::nullopt)
  {
    auto segmented                        = kind != reduction_kind::scalar;
    auto [input_types, input_accessors]   = reflection::inputs(inputs, optional_values);
    auto [filter_types, filter_accessors] = reflection::inputs(filter_inputs, optional_values);
    auto [output_types, output_accessors] = reflection::outputs(outputs, optional_values);
    auto state_types                      = reflection::state(states, optional_values);
    auto layout                           = reflection::state_layout(states, optional_values);
    auto config                           = launch_config_of(layout);
    if (segmented && max_segment_size && *max_segment_size <= small_group_max_segment_size &&
        layout.size <= small_group_max_state_bytes) {
      config.group_size =
        std::bit_ceil<uint32_t>(std::clamp(*max_segment_size, 1, detail::warp_size));
    }

    auto pointer_type    = [](auto const& type) { return type + "*"; };
    auto output_pointers = output_types | std::views::transform(pointer_type);
    auto state_pointers  = state_types | std::views::transform(pointer_type);

    std::string const filter_outputs[]{"bool*"};

    std::vector<std::string> arguments{
      rtcx::reflect(optional_values),
      input_accessors,
      filter_accessors,
      output_accessors,
      rtcx::reflect(config.block_size),
      config.group_size != 0 ? rtcx::reflect(config.group_size) : rtcx::reflect(config.warp_reduce),
      rtcx::reflect_template("cudf::reduce_state", state_types)};
    auto kernel_name = kind == reduction_kind::scalar ? "cudf::reduce_kernel"
                       : config.group_size != 0       ? "cudf::small_groups_segmented_reduce_kernel"
                                                      : "cudf::segmented_reduce_kernel";
    return {
      .state_types  = state_types,
      .state_layout = layout,
      .config       = config,
      .instance     = rtcx::reflect_template(kernel_name, arguments),
      .callbacks    = {callback("__cudf_reduce_init",
                             "CUDF_REDUCE_INIT_UDF_TYPE",
                             state_pointers,
                                {},
                             udf.init,
                             segmented && udf.indexed_init ? 1 : 0),
                       callback("__cudf_reduce_update",
                             "CUDF_REDUCE_UPDATE_UDF_TYPE",
                             state_pointers,
                             input_types,
                             udf.update,
                             segmented && udf.indexed_update ? 2 : 0),
                       callback("__cudf_reduce_merge",
                             "CUDF_REDUCE_MERGE_UDF_TYPE",
                             state_pointers,
                             state_types,
                             udf.merge,
                             segmented && udf.indexed_merge ? 1 : 0),
                       callback("__cudf_reduce_finalize",
                             "CUDF_REDUCE_FINALIZE_UDF_TYPE",
                             output_pointers,
                             state_types,
                             udf.finalize,
                             segmented && udf.indexed_finalize ? 1 : 0),
                       callback("__cudf_reduce_filter",
                             "CUDF_REDUCE_FILTER_UDF_TYPE",
                             filter_outputs,
                             filter_types,
                             udf.filter.empty() ? "__cudf_all_true" : udf.filter,
                             segmented && udf.indexed_filter && !udf.filter.empty() ? 2 : 0)}};
  }
};

std::pair<kernel, reduction_launch_config> get_kernel(
  reduce_udf const& udf,
  std::span<reduce_input const> inputs,
  std::span<reduce_input const> filter_inputs,
  std::span<data_type const> state_types,
  std::span<data_type const> types,
  reduction_kind kind                       = reduction_kind::scalar,
  std::optional<size_type> max_segment_size = std::nullopt)
{
  CUDF_FUNC_RANGE();

  auto optional_values = udf.is_null_aware == null_aware::YES;

  auto spec = reflection::kernel(
    udf, inputs, filter_inputs, state_types, types, optional_values, kind, max_segment_size);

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
    rtcx::reflect_template("cudf::reduce_state", spec.state_types),
    spec.state_layout.size,
    spec.state_layout.alignment,
    type_defines,
    spec.instance);

  char const* const names[]{"cudf/detail/kernel_instance.cuh"};
  char const* const headers[]{source.c_str()};

  std::string const path{
    kind == reduction_kind::scalar ? "cudf/cpp/src/reductions/jit/reduce_kernel.cu"
    : spec.config.group_size != 0  ? "cudf/cpp/src/reductions/jit/small_groups_segmented_reduce.cu"
                                   : "cudf/cpp/src/reductions/jit/segmented_reduce_kernel.cu"};

  auto fragment = get_kernel_fragment(path, path, names, headers, spec.instance);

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

  return {get_lto_linked_kernel(path, {}, fragments), spec.config};
}

// Own all staging and device storage until output metadata has been read back.
struct scope_t {
  using handle = std::unique_ptr<column_device_view, std::function<void(column_device_view*)>>;

  struct output_t {
    data_type type;
    cuda::device_buffer<std::byte> data;
    cuda::device_buffer<bitmask_type> null_mask;

    bool nullable() const { return null_mask.size() != 0; }
  };

  std::vector<handle> handles;
  cuda::device_buffer<column_device_view_core> input_views;
  cuda::device_buffer<mutable_column_device_view_core> output_views;
  std::vector<output_t> outputs;
  cuda::host_buffer<column_device_view_core> host_inputs;
  cuda::host_buffer<mutable_column_device_view_core> host_outputs;
  cuda::host_buffer<bitmask_type> host_masks;
  cuda::host_buffer<string_view> host_strings;
  cuda::host_buffer<detail::packed_evaluation_status> host_errors;
  cuda::device_buffer<detail::packed_evaluation_status> errors;
  size_t filter_offset;
  cuda::stream_ref stream;
  memory_resources mr;

  static output_t allocate_output(data_type type,
                                  bool nullable,
                                  cuda::stream_ref stream,
                                  memory_resources mr)
  {
    auto const is_string = type.id() == type_id::STRING;
    return {
      .type = type,
      .data = cuda::device_buffer<std::byte>(
        stream,
        is_string ? mr.get_temporary_mr() : mr.get_output_mr(),
        is_string ? sizeof(string_view) : size_of(type),
        cuda::no_init,
        cuda::std::execution::prop{cuda::allocation_alignment,
                                   is_string ? alignof(string_view) : align_of(type)}),
      .null_mask = create_null_mask(1,
                                    nullable ? mask_state::UNINITIALIZED : mask_state::UNALLOCATED,
                                    stream,
                                    mr.get_output_mr())};
  }

  scope_t(std::span<reduce_input const> inputs,
          std::span<reduce_input const> filter_inputs,
          std::span<data_type const> types,
          size_type num_segments,
          bool nullable,
          cuda::stream_ref stream,
          memory_resources mr)
    : input_views(
        stream, mr.get_temporary_mr(), inputs.size() + filter_inputs.size(), cuda::no_init),
      output_views(stream, mr.get_temporary_mr(), num_segments * types.size(), cuda::no_init),
      host_inputs(stream, get_pinned_memory_resource(), input_views.size(), cuda::no_init),
      host_outputs(stream, get_pinned_memory_resource(), output_views.size(), cuda::no_init),
      host_masks(
        stream, get_pinned_memory_resource(), nullable ? output_views.size() : 0, cuda::no_init),
      host_strings(
        stream,
        get_pinned_memory_resource(),
        std::ranges::any_of(types, [](auto type) { return type.id() == type_id::STRING; })
          ? output_views.size()
          : 0,
        cuda::no_init),
      host_errors(stream, get_pinned_memory_resource(), num_segments, cuda::no_init),
      errors(stream, mr.get_temporary_mr(), num_segments, cuda::no_init),
      filter_offset(inputs.size()),
      stream(stream),
      mr(mr)
  {
    // Complete stream-ordered allocations before initializing the staging buffers on the CPU.
    detail::sync_stream(stream);

    auto append_inputs = [&](auto values, size_t offset) {
      for (auto i : std::views::iota(size_t{0}, values.size())) {
        auto device =
          column_device_view::create(jit::as_column_view(values[i]), stream, mr.get_temporary_mr());
        host_inputs.data()[offset + i] = *device;
        handles.push_back(std::move(device));
      }
    };
    append_inputs(inputs, 0);
    append_inputs(filter_inputs, filter_offset);
    outputs.reserve(output_views.size());

    for (size_type segment = 0; segment < num_segments; ++segment) {
      for (auto type : types) {
        auto output                         = allocate_output(type, nullable, stream, mr);
        host_outputs.data()[outputs.size()] = mutable_column_device_view::create(
          type, 1, output.data.data(), output.null_mask.data(), 0, nullptr, 0);
        outputs.push_back(std::move(output));
      }
    }

    std::fill_n(host_errors.data(), host_errors.size(), detail::evaluation_status::success);
    detail::cuda_memcpy_async<detail::packed_evaluation_status>(
      errors,
      host_span<detail::packed_evaluation_status const>{
        host_errors.data(), host_errors.size(), true},
      stream);
    detail::cuda_memcpy_async<column_device_view_core>(
      input_views,
      host_span<column_device_view_core const>{host_inputs.data(), host_inputs.size(), true},
      stream);
    detail::cuda_memcpy_async<mutable_column_device_view_core>(
      output_views,
      host_span<mutable_column_device_view_core const>{
        host_outputs.data(), host_outputs.size(), true},
      stream);
  }

  static std::unique_ptr<column> finalize_string(output_t& output,
                                                 string_view value,
                                                 size_type nulls,
                                                 cuda::stream_ref stream,
                                                 memory_resources mr)
  {
    auto bytes   = nulls == 0 ? value.size_bytes() : size_type{0};
    auto offsets = detail::make_device_buffer(std::vector<size_type>{0, bytes}, stream, mr);
    auto offsets_column =
      std::make_unique<column>(data_type{type_id::INT32},
                               2,
                               std::move(offsets),
                               create_null_mask(0, mask_state::UNALLOCATED, stream, mr),
                               0);
    cuda::device_buffer<char> chars(stream, mr.get_output_mr(), bytes, cuda::no_init);
    if (bytes != 0) {
      CUDF_CUDA_TRY(detail::memcpy_async(chars.data(), value.data(), bytes, stream));
    }
    return make_strings_column(
      1, std::move(offsets_column), std::move(chars), nulls, std::move(output.null_mask));
  }

  std::vector<std::unique_ptr<column>> finalize()
  {
    detail::cuda_memcpy_async<detail::packed_evaluation_status>(
      host_span<detail::packed_evaluation_status>{host_errors.data(), host_errors.size(), true},
      device_span<detail::packed_evaluation_status const>{errors.data(), errors.size()},
      stream);

    for (auto col : std::views::iota(size_t{0}, outputs.size())) {
      if (outputs[col].nullable()) {
        detail::cuda_memcpy_async<bitmask_type>(
          host_span<bitmask_type>{host_masks.data() + col, 1, true},
          device_span<bitmask_type const>{outputs[col].null_mask.data(), 1},
          stream);
      }
      if (outputs[col].type.id() == type_id::STRING) {
        detail::cuda_memcpy_async<string_view>(
          host_span<string_view>{host_strings.data() + col, 1, true},
          device_span<string_view const>{
            reinterpret_cast<string_view const*>(outputs[col].data.data()), 1},
          stream);
      }
    }

    detail::sync_stream(stream);

    auto status = *std::min_element(host_errors.data(), host_errors.data() + host_errors.size());
    detail::handle_evaluation_status(status, {}, "Reduction UDF evaluation");

    std::vector<std::unique_ptr<column>> columns;

    for (auto col : std::views::iota(size_t{0}, outputs.size())) {
      auto& output   = outputs[col];
      auto num_nulls = (output.nullable() && host_masks.data()[col] == 0) ? 1 : 0;
      if (output.type.id() == type_id::STRING) {
        columns.push_back(finalize_string(output, host_strings.data()[col], num_nulls, stream, mr));
      } else {
        columns.push_back(std::make_unique<column>(
          output.type, 1, std::move(output.data), std::move(output.null_mask), num_nulls));
      }
    }

    return columns;
  }
};

void launch_reduce(kernel_ref kernel,
                   reduction_launch_config config,
                   size_type num_rows,
                   scope_t& scope)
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

  auto launch = [&](reduce_phase phase,
                    bool finalize_inline,
                    size_type rows,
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
                       scope.input_views.data(),
                       scope.input_views.data() + scope.filter_offset,
                       scope.output_views.data(),
                       source,
                       destination,
                       scratch.data(),
                       scope.errors.data());
  };

  launch(reduce_phase::REDUCE, grid == 1, num_rows, grid, nullptr, partials.data());

  if (grid > 1) { launch(reduce_phase::GRID_MERGE, true, grid, 1, partials.data(), result.data()); }
}

void launch_segmented_reduce(kernel_ref kernel,
                             reduction_launch_config config,
                             size_type num_segments,
                             size_type const* offsets,
                             size_type max_segment_size,
                             scope_t& scope)
{
  CUDF_FUNC_RANGE();

  auto stream                = scope.stream;
  auto mr                    = scope.mr.get_temporary_mr();
  auto occupancy             = kernel.max_occupancy_config(0, config.block_size);
  auto const sms             = get_context().get_device_properties().num_multiprocessors;
  int32_t blocks_per_segment = 1;

  // Split only when one block per segment would leave some SMs without work.
  if (num_segments < sms) {
    auto const work_blocks =
      cuda::ceil_div(max_segment_size, config.block_size * segment_rows_per_thread);
    auto const occupancy_blocks = cuda::ceil_div(occupancy.min_grid_size, num_segments);
    blocks_per_segment =
      std::clamp(std::min(work_blocks, occupancy_blocks), 1, max_blocks_per_segment);
  }

  auto const tiles = static_cast<int64_t>(num_segments) * blocks_per_segment;
  auto const grid  = std::clamp<int64_t>(tiles, 1, occupancy.min_grid_size);
  auto make_states = [&](size_t count) {
    return cuda::device_buffer<std::byte>(
      stream, mr, count * config.state_bytes, cuda::no_init, state_buffer_env);
  };
  auto partials = make_states(tiles);
  auto result   = make_states(blocks_per_segment == 1 ? 0 : num_segments);
  auto scratch  = make_states(config.warp_reduce ? 0 : grid * config.block_size);

  auto launch = [&](reduce_phase phase, void const* source, void* destination) {
    bool const finalize_inline = phase == reduce_phase::GRID_MERGE || blocks_per_segment == 1;
    kernel.launch_with({static_cast<uint32_t>(grid)},
                       {static_cast<uint32_t>(config.block_size)},
                       0,
                       stream,
                       phase,
                       finalize_inline,
                       num_segments,
                       offsets,
                       scope.input_views.data(),
                       scope.input_views.data() + scope.filter_offset,
                       scope.output_views.data(),
                       blocks_per_segment,
                       source,
                       destination,
                       scratch.data(),
                       scope.errors.data());
  };

  launch(reduce_phase::REDUCE, nullptr, partials.data());
  if (blocks_per_segment > 1) { launch(reduce_phase::GRID_MERGE, partials.data(), result.data()); }
}

void launch_small_groups_segmented_reduce(kernel_ref kernel,
                                          reduction_launch_config config,
                                          size_type num_segments,
                                          size_type const* offsets,
                                          scope_t& scope)
{
  CUDF_FUNC_RANGE();

  auto occupancy              = kernel.max_occupancy_config(0, config.block_size);
  auto const groups_per_block = config.block_size / config.group_size;
  auto const blocks           = cuda::ceil_div(num_segments, groups_per_block);
  auto const grid             = std::clamp<int32_t>(blocks, 1, occupancy.min_grid_size);
  kernel.launch_with({static_cast<uint32_t>(grid)},
                     {static_cast<uint32_t>(config.block_size)},
                     0,
                     scope.stream,
                     num_segments,
                     offsets,
                     scope.input_views.data(),
                     scope.input_views.data() + scope.filter_offset,
                     scope.output_views.data(),
                     scope.errors.data());
}

}  // namespace

std::vector<std::unique_ptr<column>> reduce(reduce_udf const& udf,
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
  auto optional_values    = udf.is_null_aware == null_aware::YES;
  auto [compiled, config] = get_kernel(udf, inputs, filter_inputs, state_types, types);

  scope_t scope(inputs, filter_inputs, types, 1, optional_values, stream, mr);

  launch_reduce(compiled.get(), config, rows, scope);

  return scope.finalize();
}

std::vector<std::unique_ptr<column>> segmented_reduce(reduce_udf const& udf,
                                                      std::span<reduce_input const> inputs,
                                                      device_span<size_type const> offsets,
                                                      std::span<data_type const> state_types,
                                                      std::span<data_type const> types,
                                                      std::optional<size_type> max_segment_size,
                                                      std::span<reduce_input const> filter_inputs,
                                                      cuda::stream_ref stream,
                                                      memory_resources mr)
{
  CUDF_FUNC_RANGE();

  perform_checks(udf, inputs, filter_inputs, state_types, types);
  CUDF_EXPECTS(!offsets.empty() &&
                 offsets.size() - 1 <= static_cast<size_t>(std::numeric_limits<size_type>::max()),
               "Offsets must contain num_segments + 1 entries",
               std::invalid_argument);
  CUDF_EXPECTS(!max_segment_size || *max_segment_size >= 0,
               "Maximum segment size must be nonnegative",
               std::invalid_argument);

  auto segments = static_cast<size_type>(offsets.size() - 1);
  if (segments == 0) { return {}; }

  auto optional_values    = udf.is_null_aware == null_aware::YES;
  auto [compiled, config] = get_kernel(
    udf, inputs, filter_inputs, state_types, types, reduction_kind::segmented, max_segment_size);

  scope_t scope(inputs, filter_inputs, types, segments, optional_values, stream, mr);
  if (config.group_size != 0) {
    launch_small_groups_segmented_reduce(compiled.get(), config, segments, offsets.data(), scope);
  } else {
    launch_segmented_reduce(compiled.get(),
                            config,
                            segments,
                            offsets.data(),
                            max_segment_size.value_or(std::numeric_limits<size_type>::max()),
                            scope);
  }
  return scope.finalize();
}

}  // namespace cudf
