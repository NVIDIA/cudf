/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column.hpp>
#include <cudf/column/column_child_offsets.hpp>
#include <cudf/detail/utilities/strings.hpp>
#include <cudf/detail/utilities/visitor_overload.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/udf_input.hpp>
#include <cudf/utilities/concepts.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <jit/reflect.hpp>
#include <jit/util.hpp>
#include <rtcx/rtcx.hpp>

#include <format>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace cudf::jit {

namespace {

template <typename Spec>
std::vector<Spec> physical_specs(std::vector<Spec> specs)
{
  for (auto& spec : specs) {
    if (spec.type == type_id::DICTIONARY32) {
      spec.children = physical_specs(std::move(spec.children));
    } else {
      spec.type = physical_type_of(data_type{spec.type}).id();
    }
  }
  return specs;
}

// Dictionary storage tags and string output wrappers differ from the values passed to a UDF.
struct value_reflection {
  std::string element;  // `column_device_view::element<T>` T type
  std::string value;    // the value type passed to UDFs
};

value_reflection reflect_type(
  std::variant<transform_input_spec const*, transform_output_spec const*> spec)
{
  return std::visit(
    [](auto const* spec) -> value_reflection {
      using T = std::remove_cvref_t<decltype(*spec)>;
      if constexpr (std::is_same_v<T, transform_input_spec>) {
        if (spec->index.has_value()) {
          return {std::holds_alternative<segment_index>(spec->index.value()) ? "cudf::segment_index"
                                                                             : "cudf::row_index",
                  type_to_name(data_type{spec->type})};
        }
        if (spec->is_user_data) { return {"cudf::user_data", "cudf::voidptr_t"}; }
        if (spec->type == type_id::DICTIONARY32) {
          auto indices = reflect_type(&spec->children.at(dictionary_indices_column_index));
          auto keys    = reflect_type(&spec->children.at(dictionary_keys_column_index));
          return {std::format("cudf::dictionary_element<{}, {}>", indices.element, keys.element),
                  std::move(keys.value)};
        }
      } else if (spec->type == type_id::STRING) {
        if (spec->has_string_offsets) {
          return {"cudf::mutable_string_view", "cudf::mutable_string_view"};
        }
        return {"cudf::repr_element<cudf::string_view>", "cudf::string_view"};
      }
      auto const type = data_type{spec->type};
      CUDF_EXPECTS(is_fixed_width(type) || type.id() == type_id::STRING,
                   std::format("Unsupported value type for JIT UDF: {}", type_to_name(type)),
                   std::invalid_argument);
      auto name = type_to_name(type);
      return {name, name};
    },
    spec);
}

transform_input_spec make_input_spec(column_view const& column, bool is_scalar)
{
  CUDF_EXPECTS(is_fixed_width(column.type()) || is_dictionary(column.type()) ||
                 column.type().id() == type_id::STRING,
               "Column type must be fixed-width, dictionary, or string",
               std::runtime_error);

  transform_input_spec result{.type = column.type().id(), .is_scalar = is_scalar};
  if (is_dictionary(column.type())) {
    for (size_type i = 0; i < column.num_children(); ++i) {
      result.children.push_back(make_input_spec(column.child(i), false));
    }
  } else if (column.type().id() == type_id::STRING &&
             column.num_children() > strings_column_view::offsets_column_index) {
    result.children.push_back(
      make_input_spec(column.child(strings_column_view::offsets_column_index), false));
  }
  return result;
}

void validate_mapping(size_t count,
                      std::span<int32_t const> table_sources,
                      std::span<int32_t const> table_indices,
                      bool input)
{
  auto kind = input ? "Input" : "Output";
  CUDF_EXPECTS(table_sources.empty() || table_sources.size() == count,
               std::format("{} table sources size must match or be empty", kind),
               std::runtime_error);
  CUDF_EXPECTS(table_indices.empty() || table_indices.size() == count,
               std::format("{} table indices size must match or be empty", kind),
               std::runtime_error);
}

// Append the UDF parameter types while building the corresponding accessor list.
template <typename Spec>
std::string reflect_columns(std::span<Spec const> specs,
                            std::span<int32_t const> table_sources,
                            std::span<int32_t const> table_indices,
                            null_aware is_null_aware,
                            std::vector<std::string>& parameters)
{
  std::vector<std::string> types;
  for (int32_t i = 0; i < std::ssize(specs); ++i) {
    auto const& spec                   = specs[i];
    auto [element, non_optional_value] = reflect_type(&spec);
    constexpr bool is_output           = std::is_same_v<Spec, transform_output_spec>;
    constexpr bool is_input            = std::is_same_v<Spec, transform_input_spec>;

    bool is_scalar    = false;
    bool is_user_data = false;
    bool is_index     = false;
    auto table        = table_sources.empty() ? 0 : table_sources[i];

    if constexpr (is_input) {
      is_scalar    = spec.is_scalar;
      is_user_data = spec.is_user_data;
      is_index     = spec.index.has_value();
      if (is_index) {
        table = std::visit(detail::visitor_overload{[](left_row_index) { return 0; },
                                                    [](right_row_index) { return 1; },
                                                    [](row_index) { return 2; },
                                                    [](segment_index) { return 2; }},
                           spec.index.value());
      }
    }

    // User data pointers and generated indices are always non-nullable, even for null-aware
    // UDFs.
    auto parameter = is_null_aware == null_aware::YES && !is_user_data && !is_index
                       ? std::format("cuda::std::optional<{}>", non_optional_value)
                       : non_optional_value;
    if constexpr (is_output) { parameter = std::format("{} *", parameter); }

    parameters.push_back(parameter);
    types.push_back(
      rtcx::reflect_template("cudf::jit::column_accessor",
                             rtcx::reflect(table_indices.empty() ? i : table_indices[i]),
                             element,
                             rtcx::reflect(is_scalar),
                             rtcx::reflect(table)));
  }
  return rtcx::reflect_template("cudf::jit::type_list", types);
}

}  // namespace

kernel_reflection kernel_reflection::make(null_aware is_null_aware,
                                          std::vector<transform_input_spec> inputs,
                                          std::vector<transform_output_spec> outputs,
                                          std::span<int32_t const> input_table_sources,
                                          std::span<int32_t const> input_table_indices,
                                          std::span<int32_t const> output_table_sources,
                                          std::span<int32_t const> output_table_indices)
{
  validate_mapping(inputs.size(), input_table_sources, input_table_indices, true);
  validate_mapping(outputs.size(), output_table_sources, output_table_indices, false);
  kernel_reflection res{.logical = {.inputs = std::move(inputs), .outputs = std::move(outputs)},
                        .is_null_aware = is_null_aware};
  res.physical.inputs  = physical_specs(res.logical.inputs);
  res.physical.outputs = physical_specs(res.logical.outputs);

  for (auto* spec : {&res.logical, &res.physical}) {
    spec->output_accessors = reflect_columns(std::span<transform_output_spec const>{spec->outputs},
                                             output_table_sources,
                                             output_table_indices,
                                             is_null_aware,
                                             spec->parameters);
    spec->input_accessors  = reflect_columns(std::span<transform_input_spec const>{spec->inputs},
                                            input_table_sources,
                                            input_table_indices,
                                            is_null_aware,
                                            spec->parameters);
    spec->udf_signature =
      std::format("cudf::errc({})", detail::string_join(spec->parameters, {}, ", "));
  }
  return res;
}

kernel_reflection kernel_reflection::make(null_aware is_null_aware,
                                          std::span<udf_input const> inputs,
                                          std::span<transform_output const> outputs,
                                          std::span<std::unique_ptr<column> const> string_offsets,
                                          std::span<int32_t const> input_table_sources,
                                          std::span<int32_t const> input_table_indices,
                                          std::span<int32_t const> output_table_sources,
                                          std::span<int32_t const> output_table_indices)
{
  std::vector<transform_input_spec> input_specs;
  for (auto const& in : inputs) {
    input_specs.push_back(std::visit(
      [](auto const& v) -> transform_input_spec {
        using T = std::decay_t<decltype(v)>;
        if constexpr (concepts::index_input<T>) {
          return {.type = type_to_id<cudf::size_type>(), .index = v};
        } else if constexpr (concepts::user_data<T>) {
          return {.is_user_data = true};
        } else if constexpr (std::is_same_v<T, scalar_column_view>) {
          return make_input_spec(v.as_column_view(), true);
        } else {
          return make_input_spec(v, false);
        }
      },
      in));
  }
  CUDF_EXPECTS(string_offsets.empty() || string_offsets.size() == outputs.size(),
               "Number of string offsets must be empty or match the number of outputs",
               std::invalid_argument);
  std::vector<transform_output_spec> output_specs;
  for (size_t i = 0; i < outputs.size(); ++i) {
    CUDF_EXPECTS(outputs[i].type.id() == type_id::STRING || is_fixed_width(outputs[i].type),
                 "Output type must be either STRING or fixed-width",
                 std::invalid_argument);
    transform_output_spec spec{
      .type               = outputs[i].type.id(),
      .nullability        = outputs[i].nullability,
      .has_string_offsets = !string_offsets.empty() && string_offsets[i] != nullptr};
    if (spec.type == type_id::STRING && spec.has_string_offsets) {
      spec.children.push_back({.type = string_offsets[i]->type().id()});
    }
    output_specs.push_back(std::move(spec));
  }
  return make(is_null_aware,
              std::move(input_specs),
              std::move(output_specs),
              input_table_sources,
              input_table_indices,
              output_table_sources,
              output_table_indices);
}

}  // namespace cudf::jit
