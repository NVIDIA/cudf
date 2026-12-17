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

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/utilities/buffer_factories.hpp>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/integer_utils.hpp>
#include <cudf/detail/utilities/layout.hpp>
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
#include <cuda/std/cstddef>
#include <cuda/std/optional>
#include <cuda/std/tuple>

#include <rtcx/rtcx.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <iterator>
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

constexpr int32_t default_block_size    = 8 * detail::warp_size;
constexpr int32_t max_block_size        = 1024;  // CUDA's maximum threads per block.
constexpr int32_t reduction_table_index = 0;

constexpr size_t small_state_bytes       = 64;
constexpr size_t medium_state_bytes      = 256;
constexpr size_t max_shuffle_state_bytes = 512;

constexpr int32_t single_block_rows_per_thread = 16;

constexpr auto state_buffer_env =
  cuda::std::execution::prop{cuda::allocation_alignment, alignof(cuda::std::max_align_t)};

struct reduction_launch_config {
  int32_t block_size = default_block_size;
  size_t state_bytes = 0;
  bool warp_reduce   = true;
};

// Import the column_view and scalar_column_view overloads so the visitor resolves them directly.
// Otherwise, either view converts back to reduce_input and recursively re-enters the visitor.
using jit::as_column_view;

column_view as_column_view(user_data const& value)
{
  return {data_type{type_id::INT8}, 0, value.ptr, nullptr, 0};
}

column_view as_column_view(reduce_input const& input)
{
  return std::visit([](auto const& value) { return as_column_view(value); }, input);
}

size_type get_projection_size(std::span<reduce_input const> inputs,
                              std::span<reduce_input const> filter_inputs)
{
  for (auto args : {inputs, filter_inputs}) {
    for (auto const& input : args) {
      if (auto const* view = std::get_if<column_view>(&input)) { return view->size(); }
    }
  }
  return 0;
}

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
      auto const view = as_column_view(input);
      if (is_dictionary(view.type())) {
        CUDF_EXPECTS(view.num_children() == 2,
                     "Dictionary inputs must contain indices and keys children",
                     std::invalid_argument);
      }
    }
  }
}

constexpr int32_t block_size_from_layout(detail::layout const& layout)
{
  // Select block size based on the layout size.
  if (layout.size <= small_state_bytes) return default_block_size;
  if (layout.size <= medium_state_bytes) return default_block_size / 2;
  if (layout.size <= max_shuffle_state_bytes) return default_block_size / 4;
  return detail::warp_size;
}

bool use_warp_reduce(detail::layout const& layout)
{
  return layout.size <= max_shuffle_state_bytes;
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
    int32_t block_size = default_block_size;
    bool warp_reduce   = true;
    std::string instance{};
    std::vector<struct callback> callbacks{};
  };

  static std::vector<std::string> value_parameters(std::span<std::string const> types,
                                                   std::span<uint8_t const> is_optional)
  {
    std::vector<std::string> result;
    for (size_t i = 0; i < types.size(); ++i) {
      auto type = types[i];
      result.push_back(is_optional[i] && type != "cudf::voidptr_t"
                         ? rtcx::reflect_template("cuda::std::optional", types[i])
                         : type);
    }
    return result;
  }

  static std::pair<std::vector<std::string>, std::string> inputs(
    std::span<reduce_input const> inputs, std::span<uint8_t const> is_optional)
  {
    std::vector<std::string> input_types;
    std::vector<std::string> accessors;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (std::holds_alternative<user_data>(inputs[i])) {
        input_types.push_back("cudf::voidptr_t");
        accessors.push_back(
          rtcx::reflect_template("cudf::jit::user_data_accessor", rtcx::reflect(i)));
        continue;
      }
      auto scalar = std::holds_alternative<scalar_column_view>(inputs[i]);
      auto input  = jit::make_input_spec(as_column_view(inputs[i]), scalar);
      input_types.push_back(jit::reflect_input_value_type(input, true));
      auto type = jit::reflect_input_element(input, true);
      accessors.push_back(rtcx::reflect_template("cudf::jit::column_accessor",
                                                 rtcx::reflect(i),
                                                 type,
                                                 rtcx::reflect(scalar),
                                                 rtcx::reflect(reduction_table_index)));
    }

    return {value_parameters(input_types, is_optional),
            rtcx::reflect_template("cudf::jit::type_list", accessors)};
  }

  static std::pair<std::vector<std::string>, std::string> outputs(
    std::span<data_type const> outputs, std::span<uint8_t const> is_optional)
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
    return {value_parameters(output_types, is_optional),
            rtcx::reflect_template("cudf::jit::type_list", accessors)};
  }

  static std::vector<std::string> state(std::span<data_type const> states,
                                        std::span<uint8_t const> is_optional)
  {
    std::vector<std::string> state_types;
    for (auto type : states) {
      state_types.push_back(type_to_name(jit::physical_type_of(type)));
    }
    return value_parameters(state_types, is_optional);
  }

  static detail::layout state_layout(std::span<data_type const> states,
                                     std::span<uint8_t const> is_optional)
  {
    auto layout = states.empty() ? detail::layout_of<cuda::std::tuple<>> : detail::layout{};
    for (size_t i = 0; i < states.size(); ++i) {
      auto field_layout = type_dispatcher(jit::physical_type_of(states[i]), [&]<typename T> {
        return is_optional[i] ? detail::layout_of<cuda::std::optional<T>> : detail::layout_of<T>;
      });
      layout            = layout.extend(field_layout);
    }
    return layout.aligned();
  }

  static struct callback callback(std::string_view target,
                                  std::string_view type_macro,
                                  bool indexed,
                                  std::ranges::input_range auto&& first,
                                  std::span<std::string const> second,
                                  std::string_view symbol)
  {
    std::vector<std::string> parameters;
    if (indexed) { parameters.push_back("cudf::size_type"); }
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
                              bool optional_values)
  {
    std::vector<uint8_t> input_is_optional(inputs.size(), optional_values);
    std::vector<uint8_t> filter_input_is_optional(filter_inputs.size(), optional_values);
    std::vector<uint8_t> state_is_optional(states.size(), optional_values);
    std::vector<uint8_t> output_is_optional(outputs.size(), optional_values);

    auto [input_types, input_accessors] = reflection::inputs(inputs, input_is_optional);
    auto [filter_types, filter_accessors] =
      reflection::inputs(filter_inputs, filter_input_is_optional);
    auto [output_types, output_accessors] = reflection::outputs(outputs, output_is_optional);
    auto state_types                      = reflection::state(states, state_is_optional);
    auto layout                           = reflection::state_layout(states, state_is_optional);
    auto block_size                       = block_size_from_layout(layout);
    auto warp_reduce                      = use_warp_reduce(layout);

    auto pointer_type    = [](auto const& type) { return type + "*"; };
    auto output_pointers = output_types | std::views::transform(pointer_type);
    auto state_pointers  = state_types | std::views::transform(pointer_type);

    std::string const filter_outputs[]{"bool*"};

    return {
      .state_types  = state_types,
      .state_layout = layout,
      .block_size   = block_size,
      .warp_reduce  = warp_reduce,
      .instance =
        rtcx::reflect_template("cudf::jit::reduce_kernel",
                               rtcx::reflect(optional_values),
                               input_accessors,
                               filter_accessors,
                               output_accessors,
                               rtcx::reflect(block_size),
                               rtcx::reflect(warp_reduce),
                               rtcx::reflect_template("cudf::jit::reduce::state", state_types)),
      .callbacks = {
        callback(
          "__cudf_reduce_init", "CUDF_REDUCE_INIT_UDF_TYPE", false, state_pointers, {}, udf.init),
        callback("__cudf_reduce_update",
                 "CUDF_REDUCE_UPDATE_UDF_TYPE",
                 udf.indexed_update,
                 state_pointers,
                 input_types,
                 udf.update),
        callback("__cudf_reduce_merge",
                 "CUDF_REDUCE_MERGE_UDF_TYPE",
                 false,
                 state_pointers,
                 state_types,
                 udf.merge),
        callback("__cudf_reduce_finalize",
                 "CUDF_REDUCE_FINALIZE_UDF_TYPE",
                 false,
                 output_pointers,
                 state_types,
                 udf.finalize),
        callback("__cudf_reduce_filter",
                 "CUDF_REDUCE_FILTER_UDF_TYPE",
                 udf.indexed_filter,
                 filter_outputs,
                 filter_types,
                 udf.filter.empty()
                   ? (udf.indexed_filter ? "__cudf_all_true_indexed" : "__cudf_all_true")
                   : udf.filter)}};
  }
};

std::optional<rtcx::blob> get_udf_adapter(std::span<struct reflection::callback const> callbacks)
{
  std::string source = R"CUDA(
#include <cudf/errc.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/types.hpp>
#include <cudf/user_data.hpp>

#include <cuda/std/optional>
#pragma nv_hdrstop

)CUDA";
  for (auto& callback : callbacks) {
    auto parameter_types = detail::string_join(callback.parameters, {}, ", ");
    auto indices         = std::views::iota(size_t{0}, callback.parameters.size());
    auto declarations    = detail::string_join(
      indices, [&](size_t i) { return std::format("{} arg{}", callback.parameters[i], i); }, ", ");
    auto arguments =
      detail::string_join(indices, [](size_t i) { return std::format("arg{}", i); }, ", ");
    source += std::format(R"CUDA(
extern "C" __device__ cudf::errc {}({});
)CUDA",
                          callback.symbol,
                          parameter_types);
    source += std::format(R"CUDA(
extern "C" __device__ cudf::errc {}({})
{{
  return ::{}({});
}}
)CUDA",
                          callback.target,
                          declarations,
                          callback.symbol,
                          arguments);
  }

  return get_user_fragment("cudf_reduce_udf_adapter.cu", source.c_str(), {}, {}, {}, true);
}

std::pair<kernel, reduction_launch_config> get_kernel(reduce_udf const& udf,
                                                      std::span<reduce_input const> inputs,
                                                      std::span<reduce_input const> filter_inputs,
                                                      std::span<data_type const> state_types,
                                                      std::span<data_type const> types)
{
  CUDF_FUNC_RANGE();

  auto optional_values = udf.is_null_aware == null_aware::YES;

  auto spec = reflection::kernel(udf, inputs, filter_inputs, state_types, types, optional_values);

  // The kernel depends only on canonical physical types and fixed callback entry points.
  // Symbol forwarding is compiled separately; user-supplied UDF fragments are linked unchanged.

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
#define CUDF_REDUCE_UPDATE_INDEXED {}
#define CUDF_REDUCE_FILTER_INDEXED {}
#define CUDF_KERNEL_INSTANCE {}
  )CUDA",
    rtcx::reflect_template("cudf::jit::reduce::state", spec.state_types),
    spec.state_layout.size,
    spec.state_layout.alignment,
    type_defines,
    udf.indexed_update,
    udf.indexed_filter,
    spec.instance);

  char const* const names[]{"cudf/detail/kernel_instance.cuh"};
  char const* const headers[]{source.c_str()};

  std::string const path{"cudf/cpp/src/reductions/jit/reduce_kernel.cu"};
  auto object   = get_kernel_fragment(path, path, names, headers, spec.instance);
  auto dispatch = get_udf_adapter(spec.callbacks);

  std::vector<rtcx::memory_fragment> fragments{
    {object->view(), rtcx::binary_type::LTO_IR, nullptr}};

  if (dispatch.has_value()) {
    fragments.push_back({dispatch.value()->view(), rtcx::binary_type::LTO_IR, nullptr});
  }

  for (auto& fragment : udf.fragments) {
    fragments.push_back({fragment.data, jit::as_rtcx_binary_type(fragment.type), nullptr});
  }

  return {get_lto_linked_kernel(path, {}, fragments),
          {spec.block_size, spec.state_layout.size, spec.warp_reduce}};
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
  cuda::device_buffer<std::byte> partials;
  cuda::device_buffer<std::byte> result;
  cuda::device_buffer<std::byte> scratch;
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
      .type      = type,
      .data      = cuda::device_buffer<std::byte>(stream,
                                             is_string ? mr.get_temporary_mr() : mr.get_output_mr(),
                                             is_string ? sizeof(string_view) : size_of(type),
                                             cuda::no_init),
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
      partials(stream, mr.get_temporary_mr(), state_buffer_env),
      result(stream, mr.get_temporary_mr(), state_buffer_env),
      scratch(stream, mr.get_temporary_mr(), state_buffer_env),
      filter_offset(inputs.size()),
      stream(stream),
      mr(mr)
  {
    // Complete stream-ordered allocations before initializing the staging buffers on the CPU.
    detail::sync_stream(stream);

    auto append_inputs = [&](auto values, size_t offset) {
      for (auto i : std::views::iota(size_t{0}, values.size())) {
        auto device =
          column_device_view::create(as_column_view(values[i]), stream, mr.get_temporary_mr());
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

  CUDF_EXPECTS(config.block_size >= detail::warp_size && config.block_size <= max_block_size &&
                 (config.block_size & (config.block_size - 1)) == 0,
               "Reduction block size must be a power of two between 32 and 1024",
               std::invalid_argument);
  CUDF_EXPECTS(
    config.state_bytes > 0, "Reduction state size must be positive", std::invalid_argument);
  CUDF_EXPECTS(num_rows >= 0, "Reduction row count must be nonnegative", std::invalid_argument);

  auto occupancy = kernel.max_occupancy_config(0, config.block_size);

  // Use a work-per-thread cutoff to keep small inputs in one block and avoid a merge launch.
  // For larger inputs, cap the grid at the occupancy recommendation; grid-stride iteration
  // covers the remaining rows while bounding partial-state storage and subsequent merge work.
  auto grid = num_rows <= config.block_size * single_block_rows_per_thread
                ? 1
                : std::min<int32_t>(detail::div_rounding_up_safe(num_rows, config.block_size),
                                    occupancy.min_grid_size);

  // Empty inputs still need one block to initialize and finalize the identity state.
  grid             = std::max(1, grid);
  auto needs_merge = grid > 1;

  scope.partials = cuda::device_buffer<std::byte>(
    stream, mr, grid * config.state_bytes, cuda::no_init, state_buffer_env);
  scope.result =
    cuda::device_buffer<std::byte>(stream, mr, config.state_bytes, cuda::no_init, state_buffer_env);
  scope.scratch = cuda::device_buffer<std::byte>(
    stream,
    mr,
    config.warp_reduce ? 0 : config.state_bytes * grid * config.block_size,
    cuda::no_init,
    state_buffer_env);

  auto launch = [&](jit::reduce::phase phase,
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
                       scope.scratch.data(),
                       scope.errors.data());
  };

  launch(jit::reduce::phase::REDUCE, !needs_merge, num_rows, grid, nullptr, scope.partials.data());

  if (needs_merge) {
    launch(
      jit::reduce::phase::GRID_MERGE, true, grid, 1, scope.partials.data(), scope.result.data());
  }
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

  auto rows               = get_projection_size(inputs, filter_inputs);
  auto optional_values    = udf.is_null_aware == null_aware::YES;
  auto [compiled, config] = get_kernel(udf, inputs, filter_inputs, state_types, types);

  scope_t scope(inputs, filter_inputs, types, 1, optional_values, stream, mr);

  launch_reduce(compiled.get(), config, rows, scope);

  return scope.finalize();
}

}  // namespace cudf
