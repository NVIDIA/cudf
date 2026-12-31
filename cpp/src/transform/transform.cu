/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "jit/cache.hpp"
#include "jit/error.hpp"
#include "jit/helpers.hpp"
#include "jit/kernel_reflection.hpp"
#include "jit/output_columns.hpp"
#include "jit/reflect.hpp"
#include "jit/row_ir.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/evaluation_status.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/transform.hpp>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/detail/utilities/vector_factories.hpp>
#include <cudf/encoded_table_view.hpp>
#include <cudf/errc.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/strings_column_factories.cuh>
#include <cudf/strings/detail/utilities.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

#include <cudf_fragments.hpp>
#include <rtcx/rtcx.hpp>

#include <algorithm>
#include <array>
#include <cctype>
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
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cudf {
namespace {

using jit::fixed_width_column;
using jit::kernel_reflection;
using jit::mutable_strings_column;
using jit::output_column;
using jit::string_views_column;

using handle =
  std::unique_ptr<mutable_column_device_view, std::function<void(mutable_column_device_view*)>>;

std::vector<encoded_column_view> make_encoded_inputs(std::span<transform_input const> inputs,
                                                     std::optional<size_type> rows)
{
  std::vector<encoded_column_view> result;
  for (auto const& input : inputs) {
    result.push_back(std::visit(
      [&](auto const& input) -> encoded_column_view {
        using T = std::remove_cvref_t<decltype(input)>;
        if constexpr (std::is_same_v<T, column_view>) {
          return encoded_column_view::from_column_view(input, rows.value_or(input.size()), true);
        } else if constexpr (std::is_same_v<T, scalar_column_view>) {
          return encoded_column_view::from_column_view(
            input.as_column_view(), rows.value_or(0), false);
        } else if constexpr (std::is_same_v<T, user_data>) {
          return encoded_column_view::constant(input, rows.value_or(0));
        } else if constexpr (std::is_same_v<T, row_index>) {
          return encoded_column_view::indices<size_type>(0, rows.value_or(0));
        } else {
          CUDF_FAIL("Transform inputs cannot reference join row indices", std::invalid_argument);
        }
      },
      input));
  }
  return result;
}

column_view schema_column(transform_input_spec const& spec)
{
  std::vector<column_view> children;
  for (auto const& child : spec.children) {
    children.push_back(schema_column(child));
  }
  return column_view{data_type{spec.type}, 0, nullptr, nullptr, 0, 0, std::move(children)};
}

std::vector<encoded_column_view> make_encoded_inputs(std::span<transform_input_spec const> inputs)
{
  std::vector<encoded_column_view> result;
  for (auto const& input : inputs) {
    if (input.is_user_data) {
      result.push_back(encoded_column_view::constant(user_data{nullptr}, 0));
    } else if (input.index.has_value()) {
      CUDF_EXPECTS(std::holds_alternative<row_index>(*input.index),
                   "Transform inputs cannot reference join row indices",
                   std::invalid_argument);
      result.push_back(encoded_column_view::indices<size_type>(0, 0));
    } else {
      result.push_back(encoded_column_view::from_column_view(schema_column(input), 0, true));
    }
  }
  return result;
}

namespace jit_transform {

struct fragment_t {
  lto_fragment fragment;
  std::string name;  ///< Identifies the kernel fragment
  rtcx::blob owner{};
};

std::string strip_whitespace(std::string_view value)
{
  std::string r;
  for (unsigned char c : value) {
    if (!std::isspace(c)) { r.push_back(c); }
  }
  return r;
}

std::optional<fragment_t> find_precompiled_fragment(std::string_view target)
{
  for (size_t i = 0; i < std::size(cudf_fragments::transform_kernel_FILE_INDEX); ++i) {
    if (target == strip_whitespace(cudf_fragments::transform_kernel_INSTANCE[i])) {
      auto file_index = cudf_fragments::transform_kernel_FILE_INDEX[i];
      return fragment_t{lto_fragment{lto_binary_type::FATBIN, cudf_fragments::get(file_index)},
                        std::string{target},
                        {}};
    }
  }
  return std::nullopt;
}

using input_spec =
  std::tuple<std::string, bool, std::optional<__uint128_t>, std::optional<__uint128_t>>;

struct reflection {
  std::vector<input_spec> inputs;
  std::string input_accessors;
  std::string output_accessors;
  std::vector<std::string> parameters;
  std::string signature;
  std::vector<detail::kernel_reflection::codec_binding> bindings;
  bool is_null_aware;
};

reflection reflect(null_aware nulls,
                   std::span<encoded_column_view const> inputs,
                   kernel_reflection const& outputs)
{
  reflection result{.output_accessors = outputs.logical.output_accessors,
                    .is_null_aware    = nulls == null_aware::YES};
  auto count = outputs.logical.outputs.size();
  result.parameters.assign(outputs.logical.parameters.begin(),
                           outputs.logical.parameters.begin() + count);
  std::vector<std::string> accessors;
  for (int32_t i = 0; i < std::ssize(inputs); ++i) {
    auto const& input = inputs[i];
    using enum encoded_column_view::accessor_type;
    CUDF_EXPECTS(input.accessor() == USER_DATA || is_fixed_width(input.decoded_type()) ||
                   input.decoded_type().id() == type_id::STRING,
                 "Transforms support fixed-width, string and user-data inputs",
                 std::invalid_argument);
    for (auto const* decoder : {&input.value_decoder(), &input.validity_decoder()}) {
      CUDF_EXPECTS(!decoder->has_value() || (*decoder)->has_tiling(1),
                   "JIT transform requires TileDim 1 decoding",
                   std::invalid_argument);
    }
    auto reflected = detail::kernel_reflection::reflect_accessor(
      input, i, detail::accessor_binding{{2 * i, 1, 1}, {2 * i + 1, 1, 1}}, true, true);
    auto hash = [](std::optional<decoder> const& value) -> std::optional<__uint128_t> {
      return value.has_value() ? std::optional{value->hash()} : std::nullopt;
    };
    result.inputs.emplace_back(reflected.name,
                               input.is_varying(),
                               hash(input.value_decoder()),
                               hash(input.validity_decoder()));
    accessors.push_back(
      rtcx::reflect_template("cudf::detail::indexed", rtcx::reflect(i), reflected.name));
    if (reflected.binding.has_value()) { result.bindings.push_back(*reflected.binding); }
    auto plain = input.accessor() == USER_DATA || input.accessor() == INDEXED;
    result.parameters.push_back(
      result.is_null_aware && !plain
        ? rtcx::reflect_template("cuda::std::optional", reflected.value_type)
        : reflected.value_type);
  }
  result.input_accessors = rtcx::reflect_template("cudf::jit::type_list", accessors);
  result.signature =
    std::format("cudf::errc({})", detail::string_join(result.parameters, {}, ", "));
  return result;
}

kernel get_kernel(transform_udf const& udf,
                  reflection const& specs,
                  std::span<encoded_column_view const> inputs)
{
  CUDF_FUNC_RANGE();

  auto name = strip_whitespace(rtcx::reflect_template("cudf::detail::transform_kernel",
                                                      rtcx::reflect(specs.is_null_aware),
                                                      specs.input_accessors,
                                                      specs.output_accessors));

  fragment_t fragment;

  if (auto precompiled = find_precompiled_fragment(name)) {
    fragment = *precompiled;
  } else {
    auto blob =
      jit::get_udf_kernel_fragment("cudf/cpp/src/transform/jit/kernel.cu", name, specs.signature);
    fragment =
      fragment_t{.fragment = lto_fragment{.type = lto_binary_type::LTO_IR, .data = blob->view()},
                 .name     = jit::kernel_fragment_name(name, specs.signature),
                 .owner    = std::move(blob)};
  }

  auto adapter = get_udf_adapter(udf.symbol, jit::transform_entry_point, specs.parameters);

  std::vector<rtcx::memory_fragment> fragments{jit::as_rtcx_fragment(fragment.fragment)};
  fragments.front().name = fragment.name.c_str();

  // Add an adapter when the UDF exports a different symbol.
  if (adapter) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, adapter->view()}));
  }

  for (auto& fragment : udf.fragments) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }

  auto binder = detail::kernel_reflection::get_codec_binder_fragment(inputs, specs.bindings);
  if (binder.has_value()) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, (*binder)->view()}));
  }
  for (auto const& fragment : detail::kernel_reflection::collect_fragments(inputs)) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }
  return get_lto_linked_kernel("cudf/cpp/src/transform/jit/kernel.cu", {}, fragments);
}

kernel get_stencil_kernel(reflection const& specs, std::span<encoded_column_view const> inputs)
{
  auto instance = rtcx::reflect_template("cudf::detail::stencil_kernel", specs.input_accessors);
  auto config   = std::format("#define CUDF_KERNEL_INSTANCE {}\n", instance);
  std::array names{"cudf/detail/kernel_instance.cuh"};
  std::array headers{config.c_str()};
  auto path     = "cudf/cpp/src/transform/jit/stencil_kernel.cu";
  auto fragment = get_kernel_fragment(path, path, names, headers, instance);
  std::vector<rtcx::memory_fragment> fragments{
    jit::as_rtcx_fragment({lto_binary_type::LTO_IR, fragment->view()})};
  auto bindings = specs.bindings;
  for (auto& binding : bindings) {
    binding.load_value = false;
  }
  auto binder = detail::kernel_reflection::get_codec_binder_fragment(inputs, bindings);
  if (binder.has_value()) {
    fragments.push_back(jit::as_rtcx_fragment({lto_binary_type::LTO_IR, (*binder)->view()}));
  }
  for (auto const& fragment : detail::kernel_reflection::collect_fragments(inputs)) {
    fragments.push_back(jit::as_rtcx_fragment(fragment));
  }
  return get_lto_linked_kernel(path, {}, fragments);
}

void launch(cudf::kernel const& kernel,
            size_type row_size,
            encoded_column_device_view const* input_cols,
            bitmask_type const* varying,
            bitmask_type const* stencil,
            mutable_column_device_view_core const* output_cols,
            detail::packed_evaluation_status* status,
            cuda::stream_ref stream)
{
  CUDF_FUNC_RANGE();
  auto const cfg = kernel.max_occupancy_config(0, 0);
  CUDF_EXPECTS(cfg.block_size % cudf::detail::warp_size == 0,
               "Expected block size to be a multiple of warp size",
               std::runtime_error);
  kernel.launch_with({cfg.min_grid_size},
                     {cfg.block_size},
                     0,
                     stream,
                     row_size,
                     input_cols,
                     varying,
                     stencil,
                     output_cols,
                     status);
}

auto to_args(std::span<encoded_column_view const> inputs,
             std::span<output_column> outputs,
             cuda::stream_ref stream,
             cudf::memory_resources mr)
{
  std::vector<handle> handles;
  auto h_args =
    detail::host_vector<mutable_column_device_view_core>({get_pinned_memory_resource(), stream});
  h_args.reserve(outputs.size());
  for (auto& out : outputs) {
    std::visit(
      [&](auto& col) {
        auto handle = col.mutable_view().to_device(stream);
        h_args.push_back(*handle);
        handles.push_back(std::move(handle));
      },
      out);
  }
  auto d_inputs  = encoded_table_view{inputs}.to_device(stream, mr);
  auto d_outputs = detail::make_device_buffer(h_args, stream, mr);
  return std::make_tuple(std::move(d_inputs), std::move(d_outputs), std::move(handles));
}

void run(kernel const& kernel,
         size_type row_size,
         std::optional<cudf::kernel> const& stencil_kernel,
         std::span<encoded_column_view const> inputs,
         std::span<output_column> outputs,
         detail::packed_evaluation_status* d_status,
         int64_t* null_count,
         cuda::stream_ref stream,
         cudf::memory_resources mr)
{
  auto [input_cols, output_cols, handles] = to_args(inputs, outputs, stream, mr.as_temporary());
  bitmask_type* stencil                   = nullptr;
  if (stencil_kernel.has_value() && row_size != 0) {
    for (auto& output : outputs) {
      auto* mask = std::visit([](auto& column) { return column.null_mask(); }, output);
      if (mask == nullptr) { continue; }
      if (stencil == nullptr) {
        stencil        = mask;
        auto const cfg = stencil_kernel->max_occupancy_config(0, 0);
        CUDF_EXPECTS(cfg.block_size % detail::warp_size == 0,
                     "Expected block size to be a multiple of warp size",
                     std::runtime_error);
        stencil_kernel->launch_with({cfg.min_grid_size},
                                    {cfg.block_size},
                                    0,
                                    stream,
                                    row_size,
                                    input_cols.columns().data(),
                                    input_cols.varying().data(),
                                    stencil,
                                    null_count);
      } else {
        CUDF_CUDA_TRY(detail::memcpy_async(
          mask, stencil, num_bitmask_words(row_size) * sizeof(bitmask_type), stream));
      }
    }
  }

  launch(kernel,
         row_size,
         input_cols.columns().data(),
         input_cols.varying().data(),
         stencil,
         output_cols.data(),
         d_status,
         stream);
}

}  // namespace jit_transform

auto get_null_transformation(null_aware is_null_aware,
                             bool any_input_nullable,
                             std::span<transform_output const> outputs)
{
  std::vector<char> output_may_be_nullable;
  for (auto& out : outputs) {
    bool may_eval_nulls = true;
    if (is_null_aware == null_aware::YES) {
      // null-aware UDFs may evaluate nulls unless the output is explicitly marked as all valid
      may_eval_nulls = out.nullability != output_nullability::ALL_VALID;
    } else {
      // null-unaware UDFs may evaluate nulls if any input is nullable unless explicitly marked as
      // not producing nulls
      may_eval_nulls = any_input_nullable && (out.nullability == output_nullability::PRESERVE);
    }

    output_may_be_nullable.push_back(may_eval_nulls);
  }

  return output_may_be_nullable;
}

void check_native_inputs(std::span<transform_input const> inputs,
                         std::optional<size_type> in_row_size)
{
  static constexpr auto is_input_value_supported = [](auto const& c) {
    return is_fixed_width(c.type()) || c.type().id() == type_id::STRING || is_dictionary(c.type());
  };
  static constexpr auto is_supported_input_type = [&](auto const& input) {
    if (std::holds_alternative<left_row_index>(input) ||
        std::holds_alternative<right_row_index>(input)) {
      return false;
    }
    auto col = jit::as_column_view(input);
    return is_input_value_supported(col) ||
           (is_dictionary(col.type()) &&
            is_input_value_supported(col.child(dictionary_keys_column_index)));
  };
  CUDF_EXPECTS(
    std::none_of(
      inputs.begin(), inputs.end(), [&](auto const& in) { return !is_supported_input_type(in); }),
    "Transforms support fixed-width, string, dictionary, user-data, or current-row index inputs",
    std::invalid_argument);

  if (!in_row_size.has_value()) {
    CUDF_EXPECTS(
      std::any_of(inputs.begin(),
                  inputs.end(),
                  [](auto const& in) { return std::holds_alternative<column_view>(in); }),
      "At least one input of a transform must be a non-scalar column if row size is not provided",
      std::invalid_argument);
  }

  auto row_size = in_row_size.has_value() ? *in_row_size : jit::get_projection_size(inputs);
  CUDF_EXPECTS(row_size >= 0, "Transform row size must be nonnegative", std::invalid_argument);
  CUDF_EXPECTS(std::none_of(inputs.begin(),
                            inputs.end(),
                            [&](auto& in) {
                              if (auto* col = std::get_if<column_view>(&in)) {
                                return col->size() != row_size;
                              }
                              return false;
                            }),
               "All transform input columns must have the same size",
               std::invalid_argument);
}

auto make_outputs(size_type row_size,
                  std::span<transform_output const> outputs,
                  std::span<char const> is_output_nullable,
                  std::vector<std::unique_ptr<column>> string_offsets,
                  cuda::stream_ref stream,
                  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  std::vector<output_column> cols;

  for (size_t i = 0; i < outputs.size(); i++) {
    auto output     = outputs[i];
    auto nullable   = is_output_nullable[i];
    auto null_state = nullable ? mask_state::UNINITIALIZED : mask_state::UNALLOCATED;
    auto null_mask  = create_null_mask(row_size, null_state, stream, mr);

    if (is_fixed_width(output.type)) {
      auto col =
        fixed_width_column::make(output.type, row_size, std::move(null_mask), 0, stream, mr);
      cols.emplace_back(std::move(col));
    } else if (output.type.id() == type_id::STRING) {
      if (string_offsets.empty() || string_offsets[i] == nullptr) {
        auto col = string_views_column::make(row_size, std::move(null_mask), 0, stream, mr);
        cols.emplace_back(std::move(col));
      } else {
        auto chars_size =
          strings::detail::get_offset_value(string_offsets[i]->view(), row_size, stream);
        auto chars = cuda::device_buffer<char>{
          stream, mr.get_output_mr(), static_cast<size_t>(chars_size), cuda::no_init};
        auto col = mutable_strings_column::make(
          row_size, std::move(chars), std::move(string_offsets[i]), std::move(null_mask), 0);
        cols.emplace_back(std::move(col));
      }
    } else {
      CUDF_UNREACHABLE("Unsupported output type for transform");
    }
  }

  return cols;
}

void update_null_counts(std::span<output_column> outputs,
                        size_type row_size,
                        std::optional<int64_t> null_count,
                        cuda::stream_ref stream)
{
  std::vector<bitmask_type const*> bitmasks;
  std::vector<int32_t> indices;

  for (size_t i = 0; i < outputs.size(); i++) {
    std::visit(
      [&](auto& c) {
        if (c.nullable()) {
          if (null_count.has_value()) {
            c.set_null_count(*null_count);
          } else {
            indices.push_back(i);
            bitmasks.push_back(c.null_mask());
          }
        }
      },
      outputs[i]);
  }

  if (bitmasks.empty()) { return; }

  auto null_counts = batch_null_count(bitmasks, 0, row_size, stream);

  for (size_t i = 0; i < bitmasks.size(); i++) {
    std::visit([&](auto& c) { c.set_null_count(null_counts[i]); }, outputs[indices[i]]);
  }
}

auto finalize_output(fixed_width_column&& c, cuda::stream_ref, cudf::memory_resources)
{
  return std::move(c._col);
}

auto finalize_output(mutable_strings_column&& c, cuda::stream_ref, cudf::memory_resources)
{
  return std::move(c._col);
}

auto finalize_output(string_views_column&& c, cuda::stream_ref stream, cudf::memory_resources mr)
{
  return strings::detail::make_strings_column(
    device_span<string_view const>{c._data.data(), static_cast<size_t>(c._size)},
    std::move(c._null_mask),
    c._null_count,
    stream,
    mr);
}

auto finalize_outputs(size_type row_size,
                      std::optional<int64_t> null_count,
                      std::vector<output_column> outputs,
                      cuda::stream_ref stream,
                      cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();

  update_null_counts(outputs, row_size, null_count, stream);

  std::vector<std::unique_ptr<column>> results;

  for (auto& out : outputs) {
    std::visit([&](auto& c) { results.push_back(finalize_output(std::move(c), stream, mr)); }, out);
  }

  return results;
}

size_type check_encoded_inputs(std::span<encoded_column_view const> inputs,
                               std::optional<size_type> requested_rows)
{
  CUDF_EXPECTS(requested_rows.has_value() || !inputs.empty(),
               "Transform needs an input or explicit row size",
               std::invalid_argument);
  auto rows = requested_rows.has_value() ? int64_t{*requested_rows} : inputs.front().size();
  CUDF_EXPECTS(rows >= 0, "Transform row size must be nonnegative", std::invalid_argument);
  CUDF_EXPECTS(rows <= std::numeric_limits<size_type>::max(),
               "Transform input exceeds the cuDF row limit",
               std::overflow_error);
  for (auto const& input : inputs) {
    CUDF_EXPECTS(input.size() == rows,
                 "All transform inputs must have the same logical size",
                 std::invalid_argument);
  }
  return static_cast<size_type>(rows);
}

bool nullable_inputs(std::span<encoded_column_view const> inputs)
{
  return std::ranges::any_of(inputs, [](auto const& input) { return input.has_nulls(); });
}

bool nullable_inputs(std::span<transform_input const> inputs)
{
  return std::ranges::any_of(
    inputs, [](auto const& input) { return jit::as_column_view(input).nullable(); });
}

struct transform_status {
  detail::packed_evaluation_status evaluation;
  int64_t null_count;
};

std::unique_ptr<table> execute_transform(kernel const& kernel,
                                         std::optional<cudf::kernel> const& stencil_kernel,
                                         null_aware is_null_aware,
                                         size_type row_size,
                                         std::span<encoded_column_view const> inputs,
                                         bool any_input_nullable,
                                         std::span<transform_output const> outputs,
                                         std::vector<std::unique_ptr<column>> string_offsets,
                                         std::span<detail::error_operator const> error_operator_map,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  auto output_may_be_nullable = get_null_transformation(is_null_aware, any_input_nullable, outputs);
  auto output_columns =
    make_outputs(row_size, outputs, output_may_be_nullable, std::move(string_offsets), stream, mr);
  detail::device_scalar<transform_status> d_status{
    transform_status{detail::evaluation_status::success, 0}, stream, mr.get_temporary_mr()};
  jit_transform::run(kernel,
                     row_size,
                     stencil_kernel,
                     inputs,
                     output_columns,
                     &d_status.data()->evaluation,
                     &d_status.data()->null_count,
                     stream,
                     mr);
  auto status = d_status.value(stream);
  detail::handle_evaluation_status(
    status.evaluation, error_operator_map, "Transform UDF evaluation");
  auto null_count =
    is_null_aware == null_aware::NO ? std::optional{status.null_count} : std::nullopt;
  auto finalized = finalize_outputs(row_size, null_count, std::move(output_columns), stream, mr);
  return std::make_unique<table>(std::move(finalized));
}

void check_outputs(std::span<transform_output const> outputs,
                   std::span<std::unique_ptr<column> const> string_offsets)
{
  CUDF_EXPECTS(string_offsets.empty() || string_offsets.size() == outputs.size(),
               "String offsets must be empty or match the output count",
               std::invalid_argument);
  for (size_t i = 0; i < outputs.size(); ++i) {
    CUDF_EXPECTS(is_fixed_width(outputs[i].type) || outputs[i].type.id() == type_id::STRING,
                 "Transforms support fixed-width or string outputs",
                 std::invalid_argument);
    CUDF_EXPECTS(string_offsets.empty() || string_offsets[i] == nullptr ||
                   outputs[i].type.id() == type_id::STRING,
                 "String offsets must only be provided for string outputs",
                 std::invalid_argument);
  }
}

std::unique_ptr<table> execute_transform(transform_udf const& udf,
                                         std::span<encoded_column_view const> inputs,
                                         std::span<transform_output const> outputs,
                                         std::vector<std::unique_ptr<column>>&& string_offsets,
                                         std::optional<size_type> row_size,
                                         bool any_input_nullable,
                                         std::span<detail::error_operator const> error_operator_map,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  CUDF_EXPECTS(!udf.symbol.empty() && !udf.fragments.empty(),
               "A transform requires an exported symbol and device modules",
               std::invalid_argument);
  auto rows = check_encoded_inputs(inputs, row_size);
  check_outputs(outputs, string_offsets);
  auto outputs_spec = kernel_reflection::make(
    udf.is_null_aware, std::span<transform_input const>{}, outputs, string_offsets);
  auto specs         = jit_transform::reflect(udf.is_null_aware, inputs, outputs_spec);
  auto kernel        = jit_transform::get_kernel(udf, specs, inputs);
  auto needs_stencil = udf.is_null_aware == null_aware::NO && any_input_nullable &&
                       std::ranges::any_of(outputs, [](auto const& output) {
                         return output.nullability == output_nullability::PRESERVE;
                       });
  auto stencil_kernel =
    needs_stencil ? std::optional{jit_transform::get_stencil_kernel(specs, inputs)} : std::nullopt;
  return execute_transform(kernel,
                           stencil_kernel,
                           udf.is_null_aware,
                           rows,
                           inputs,
                           any_input_nullable,
                           outputs,
                           std::move(string_offsets),
                           error_operator_map,
                           stream,
                           mr);
}

std::unique_ptr<table> execute_transform(transform_udf const& udf,
                                         std::span<transform_input const> inputs,
                                         std::span<transform_output const> outputs,
                                         std::vector<std::unique_ptr<column>>&& string_offsets,
                                         std::optional<size_type> row_size,
                                         std::span<detail::error_operator const> error_operator_map,
                                         cuda::stream_ref stream,
                                         cudf::memory_resources mr)
{
  check_native_inputs(inputs, row_size);
  auto rows    = row_size.has_value() ? *row_size : jit::get_projection_size(inputs);
  auto encoded = make_encoded_inputs(inputs, rows);
  return execute_transform(udf,
                           encoded,
                           outputs,
                           std::move(string_offsets),
                           rows,
                           nullable_inputs(inputs),
                           error_operator_map,
                           stream,
                           mr);
}

}  // namespace

std::unique_ptr<table> transform(transform_udf const& udf,
                                 std::span<transform_input const> inputs,
                                 std::span<transform_output const> outputs,
                                 std::vector<std::unique_ptr<column>>&& string_offsets,
                                 std::optional<size_type> row_size,
                                 cuda::stream_ref stream,
                                 cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return execute_transform(
    udf, inputs, outputs, std::move(string_offsets), row_size, {}, stream, mr);
}

std::unique_ptr<table> transform(transform_udf const& udf,
                                 std::span<encoded_column_view const> inputs,
                                 std::span<transform_output const> outputs,
                                 std::vector<std::unique_ptr<column>>&& string_offsets,
                                 std::optional<size_type> row_size,
                                 cuda::stream_ref stream,
                                 memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return execute_transform(udf,
                           inputs,
                           outputs,
                           std::move(string_offsets),
                           row_size,
                           nullable_inputs(inputs),
                           {},
                           stream,
                           mr);
}

std::unique_ptr<column> compute_column_jit(table_view const& table,
                                           ast::expression const& expr,
                                           cudf::lto_fragments fragments,
                                           cuda::stream_ref stream,
                                           cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  std::array<std::reference_wrapper<ast::expression const>, 1> expressions{expr};
  auto cols = compute_table_jit(table, expressions, fragments, stream, mr)->release();
  return std::move(cols[0]);
}

std::unique_ptr<table> compute_table_jit(
  table_view const& table,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto args     = detail::row_ir::ast_converter::compute_table(detail::row_ir::target::CUDA,
                                                           expressions,
                                                           fragments,
                                                           table,
                                                               {},
                                                           jit::transform_entry_point,
                                                           stream,
                                                           mr);
  auto compiled = get_user_fragment("cudf_row_ir.cu", args.udf.c_str(), {}, {}, {}, true);
  std::vector<lto_fragment> modules(args.lto_fragments.begin(), args.lto_fragments.end());
  modules.push_back({lto_binary_type::LTO_IR, compiled->view()});
  transform_udf udf{args.udf_expression, modules, args.is_null_aware};
  return execute_transform(udf,
                           args.inputs,
                           args.outputs,
                           std::move(args.string_offsets),
                           args.row_size,
                           args.error_operator_map,
                           stream,
                           mr);
}

struct transform_program::impl {
  void validate(jit_transform::reflection const& specs) const
  {
    CUDF_EXPECTS(input_specs_ == specs.inputs && output_accessors_ == specs.output_accessors,
                 "Transform program specifications do not match the provided inputs and outputs",
                 std::invalid_argument);
  }

  impl(transform_udf const& udf,
       jit_transform::reflection const& specs,
       std::span<encoded_column_view const> inputs)
    : input_specs_{specs.inputs},
      output_accessors_{specs.output_accessors},
      is_null_aware_{udf.is_null_aware},
      kernel_{jit_transform::get_kernel(udf, specs, inputs)},
      stencil_kernel_{udf.is_null_aware == null_aware::NO
                        ? std::optional{jit_transform::get_stencil_kernel(specs, inputs)}
                        : std::nullopt}
  {
  }

  std::unique_ptr<table> run(std::span<encoded_column_view const> inputs,
                             std::span<transform_output const> outputs,
                             std::vector<std::unique_ptr<column>> string_offsets,
                             std::optional<size_type> requested_rows,
                             bool any_input_nullable,
                             cuda::stream_ref stream,
                             memory_resources mr)
  {
    auto rows = check_encoded_inputs(inputs, requested_rows);
    check_outputs(outputs, string_offsets);
    auto outputs_spec = kernel_reflection::make(
      is_null_aware_, std::span<transform_input const>{}, outputs, string_offsets);
    validate(jit_transform::reflect(is_null_aware_, inputs, outputs_spec));
    return execute_transform(kernel_,
                             stencil_kernel_,
                             is_null_aware_,
                             rows,
                             inputs,
                             any_input_nullable,
                             outputs,
                             std::move(string_offsets),
                             ast_error_operator_map_,
                             stream,
                             mr);
  }

  std::vector<jit_transform::input_spec> input_specs_;
  std::string output_accessors_;
  null_aware is_null_aware_;
  kernel kernel_;
  std::optional<kernel> stencil_kernel_;
  std::vector<std::unique_ptr<column>> ast_scalar_columns_;
  std::optional<std::vector<std::optional<int32_t>>> ast_input_column_indices_;
  std::vector<data_type> ast_input_types_;
  std::vector<bool> ast_input_nullable_;
  std::vector<transform_output> ast_outputs_;
  std::vector<detail::error_operator> ast_error_operator_map_;
};

transform_program::transform_program(transform_udf const& udf,
                                     std::span<transform_input const> inputs,
                                     std::span<transform_output const> outputs,
                                     std::span<std::unique_ptr<column> const> string_offsets)
  : transform_program(udf, make_encoded_inputs(inputs, std::nullopt), outputs, string_offsets)
{
}

transform_program::transform_program(transform_udf const& udf,
                                     std::span<encoded_column_view const> inputs,
                                     std::span<transform_output const> outputs,
                                     std::span<std::unique_ptr<column> const> string_offsets)
{
  CUDF_EXPECTS(!udf.symbol.empty() && !udf.fragments.empty(),
               "A transform program requires an exported symbol and device modules",
               std::invalid_argument);
  check_outputs(outputs, string_offsets);
  auto outputs_spec = kernel_reflection::make(
    udf.is_null_aware, std::span<transform_input const>{}, outputs, string_offsets);
  auto specs = jit_transform::reflect(udf.is_null_aware, inputs, outputs_spec);
  impl_      = std::make_unique<impl>(udf, specs, inputs);
}

transform_program::transform_program(transform_udf const& udf,
                                     std::span<transform_input_spec const> inputs,
                                     std::span<transform_output_spec const> outputs)
{
  CUDF_EXPECTS(!udf.symbol.empty() && !udf.fragments.empty(),
               "A transform program requires an exported symbol and device modules",
               std::invalid_argument);
  auto encoded = make_encoded_inputs(inputs);
  auto output_specs =
    kernel_reflection::make(udf.is_null_aware,
                            std::vector<transform_input_spec>{},
                            std::vector<transform_output_spec>{outputs.begin(), outputs.end()});
  auto specs = jit_transform::reflect(udf.is_null_aware, encoded, output_specs);
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i].is_user_data && !inputs[i].index.has_value()) {
      std::get<1>(specs.inputs[i]) = !inputs[i].is_scalar;
    }
  }
  impl_ = std::make_unique<impl>(udf, specs, encoded);
}

transform_program::transform_program(
  table_view const& table,
  std::span<std::reference_wrapper<ast::expression const> const> expressions,
  cudf::lto_fragments fragments,
  cuda::stream_ref stream,
  cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  auto args     = detail::row_ir::ast_converter::compute_table(detail::row_ir::target::CUDA,
                                                           expressions,
                                                           fragments,
                                                           table,
                                                               {},
                                                           jit::transform_entry_point,
                                                           stream,
                                                           mr);
  auto compiled = get_user_fragment("cudf_row_ir.cu", args.udf.c_str(), {}, {}, {}, true);
  std::vector<lto_fragment> modules(args.lto_fragments.begin(), args.lto_fragments.end());
  modules.push_back({lto_binary_type::LTO_IR, compiled->view()});
  auto encoded = make_encoded_inputs(args.inputs, std::nullopt);
  auto specs   = jit_transform::reflect(
    args.is_null_aware,
    encoded,
    kernel_reflection::make(
      args.is_null_aware, std::span<transform_input const>{}, args.outputs, args.string_offsets));
  impl_ = std::make_unique<impl>(
    transform_udf{args.udf_expression, modules, args.is_null_aware}, specs, encoded);
  impl_->ast_error_operator_map_ = std::move(args.error_operator_map);
  CUDF_EXPECTS(args.inputs.size() == args.input_column_indices.size(),
               "AST transform input metadata size mismatch");
  for (auto i = std::size_t{0}; i < args.inputs.size(); ++i) {
    auto& input = args.inputs[i];
    CUDF_EXPECTS(
      args.input_column_indices[i].has_value() == std::holds_alternative<column_view>(input),
      "AST transform inputs must be table columns or scalar literals");
    auto view = jit::as_column_view(input);
    impl_->ast_input_types_.push_back(view.type());
    impl_->ast_input_nullable_.push_back(view.nullable());
    if (auto const* scalar = std::get_if<scalar_column_view>(&input)) {
      // The program must outlive non-owning scalar-column literals in the source AST.
      // TODO: Reuse converter-owned scalar columns to avoid copies while preserving input order.
      impl_->ast_scalar_columns_.push_back(
        std::make_unique<column>(scalar->as_column_view(), stream, mr));
    }
  }
  impl_->ast_input_column_indices_ = std::move(args.input_column_indices);
  impl_->ast_outputs_              = std::move(args.outputs);
}

transform_program::transform_program(transform_program&&)            = default;
transform_program& transform_program::operator=(transform_program&&) = default;
transform_program::~transform_program()                              = default;

std::unique_ptr<table> transform_program::run(std::span<transform_input const> inputs,
                                              std::span<transform_output const> outputs,
                                              std::vector<std::unique_ptr<column>>&& string_offsets,
                                              std::optional<size_type> row_size,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  check_native_inputs(inputs, row_size);
  auto rows    = row_size.has_value() ? *row_size : jit::get_projection_size(inputs);
  auto encoded = make_encoded_inputs(inputs, rows);
  return impl_->run(
    encoded, outputs, std::move(string_offsets), rows, nullable_inputs(inputs), stream, mr);
}

std::unique_ptr<table> transform_program::run(std::span<encoded_column_view const> inputs,
                                              std::span<transform_output const> outputs,
                                              std::vector<std::unique_ptr<column>>&& string_offsets,
                                              std::optional<size_type> row_size,
                                              cuda::stream_ref stream,
                                              memory_resources mr)
{
  CUDF_FUNC_RANGE();
  return impl_->run(
    inputs, outputs, std::move(string_offsets), row_size, nullable_inputs(inputs), stream, mr);
}

std::unique_ptr<table> transform_program::run(table_view const& table,
                                              cuda::stream_ref stream,
                                              cudf::memory_resources mr)
{
  CUDF_FUNC_RANGE();
  CUDF_EXPECTS(impl_->ast_input_column_indices_.has_value(),
               "Transform program was not constructed from an AST expression",
               std::invalid_argument);

  std::vector<transform_input> inputs;
  auto scalar_index = std::size_t{0};
  for (auto i = std::size_t{0}; i < impl_->ast_input_column_indices_->size(); ++i) {
    auto& column_index = (*impl_->ast_input_column_indices_)[i];
    if (column_index.has_value()) {
      auto input = table.column(*column_index);
      CUDF_EXPECTS(input.type() == impl_->ast_input_types_[i] &&
                     input.nullable() == impl_->ast_input_nullable_[i],
                   "AST transform program input schema does not match the provided table",
                   std::invalid_argument);
      inputs.emplace_back(input);
    } else {
      CUDF_EXPECTS(scalar_index < impl_->ast_scalar_columns_.size(),
                   "AST transform scalar input metadata mismatch");
      inputs.emplace_back(scalar_column_view{impl_->ast_scalar_columns_[scalar_index++]->view()});
    }
  }
  CUDF_EXPECTS(scalar_index == impl_->ast_scalar_columns_.size(),
               "AST transform scalar input metadata mismatch");
  return run(inputs, impl_->ast_outputs_, {}, table.num_rows(), stream, mr);
}

transform_program::transform_program(transform_udf const& udf,
                                     std::initializer_list<transform_input> inputs,
                                     std::span<transform_output const> outputs,
                                     std::span<std::unique_ptr<column> const> string_offsets)
  : transform_program(
      udf, std::span<transform_input const>{inputs.begin(), inputs.size()}, outputs, string_offsets)
{
}

std::unique_ptr<table> transform_program::run(std::initializer_list<transform_input> inputs,
                                              std::span<transform_output const> outputs,
                                              std::vector<std::unique_ptr<column>>&& string_offsets,
                                              std::optional<size_type> row_size,
                                              cuda::stream_ref stream,
                                              memory_resources mr)
{
  return run(std::span<transform_input const>{inputs.begin(), inputs.size()},
             outputs,
             std::move(string_offsets),
             row_size,
             stream,
             mr);
}

std::unique_ptr<table> transform(transform_udf const& udf,
                                 std::initializer_list<transform_input> inputs,
                                 std::span<transform_output const> outputs,
                                 std::vector<std::unique_ptr<column>>&& string_offsets,
                                 std::optional<size_type> row_size,
                                 cuda::stream_ref stream,
                                 memory_resources mr)
{
  return transform(udf,
                   std::span<transform_input const>{inputs.begin(), inputs.size()},
                   outputs,
                   std::move(string_offsets),
                   row_size,
                   stream,
                   mr);
}

}  // namespace cudf
