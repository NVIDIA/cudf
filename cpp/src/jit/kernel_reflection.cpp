/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "kernel_reflection.hpp"

#include <cuda/std/cstdint>

#include <jit/helpers.hpp>
#include <rtcx/rtcx.hpp>

#include <array>
#include <format>
#include <set>

namespace cudf::detail {

struct component_binding {
  std::optional<decoder> descriptor;
  lto_codec_binding slot;
};

std::optional<rtcx::blob> kernel_reflection::get_codec_binder_fragment(
  std::span<encoded_column_view const> inputs, std::span<codec_binding const> bindings)
{
  std::string bindings_source;

  for (auto& binding : bindings) {
    auto& input = inputs[binding.column];
    std::array components{
      component_binding{binding.load_value ? input.value_decoder() : std::nullopt,
                        binding.accessor.value},
      component_binding{binding.load_validity ? input.validity_decoder() : std::nullopt,
                        binding.accessor.validity}};

    for (auto& [descriptor, slot] : components) {
      if (!descriptor.has_value()) { continue; }
      bindings_source += std::format("CUDF_ABI_BIND_DECODER({}, {}, {}, {})\n",
                                     slot.index,
                                     *descriptor->decode(),
                                     slot.rows_per_tile,
                                     slot.tile_dim);
    }
  }

  if (bindings_source.empty()) { return std::nullopt; }

  auto source = std::format(R"CUDA(
#include <cudf/detail/codec_abi.cuh>
#include <cudf/detail/accessors.cuh>
#pragma nv_hdrstop
{}
)CUDA",
                            bindings_source);
  return get_user_fragment("cudf_codec_bindings.cu", source.c_str(), {}, {}, {}, true);
}

std::vector<lto_fragment> kernel_reflection::collect_fragments(
  std::span<encoded_column_view const> inputs, std::span<encoder const> encoders)
{
  return collect_fragments(inputs, {}, encoders);
}

std::vector<lto_fragment> kernel_reflection::collect_fragments(
  std::span<encoded_column_view const> inputs,
  std::span<encoded_column_view const> filter_inputs,
  std::span<encoder const> encoders)
{
  std::vector<lto_fragment> result;
  std::set<__uint128_t> hashes;

  auto append = [&](auto& descriptor) {
    if (hashes.insert(descriptor.fragments_hash()).second) {
      auto group = descriptor.fragments();
      result.insert(result.end(), group.begin(), group.end());
    }
  };
  for (auto columns : {inputs, filter_inputs}) {
    for (auto& input : columns) {
      for (auto* descriptor : {&input.value_decoder(), &input.validity_decoder()}) {
        if (*descriptor) { append(**descriptor); }
      }
    }
  }
  for (auto& descriptor : encoders) {
    append(descriptor);
  }
  return result;
}

kernel_reflection::reflected_accessor kernel_reflection::reflect_accessor(
  encoded_column_view const& input,
  int32_t column,
  accessor_binding const& codecs,
  bool load_value,
  bool load_validity)
{
  std::optional<codec_binding> binding;

  if (input.accessor() == encoded_column_view::accessor_type::USER_DEFINED) {
    binding = codec_binding{.column        = column,
                            .accessor      = codecs,
                            .load_value    = load_value,
                            .load_validity = load_validity};
  }

  return reflected_accessor{
    cxx_accessor_of(input, binding ? std::optional{binding->accessor} : std::nullopt),
    cxx_name_of(input.type().value_type()),
    binding};
}

kernel_reflection kernel_reflection::reflect(std::span<encoded_column_view const> inputs,
                                             std::span<int32_t const> evaluation_columns,
                                             column_tiling_plan const& plan,
                                             bool null_aware)
{
  kernel_reflection result;
  std::vector<std::string> indexed_accessors;

  for (size_t i = 0; i < inputs.size(); ++i) {
    auto [name, value_type, binding] = reflect_accessor(
      inputs[i], static_cast<int32_t>(i), plan.codecs[i], true, plan.load_validity);
    if (binding) { result.codec_bindings.push_back(*binding); }
    indexed_accessors.push_back(
      rtcx::reflect_template("cudf::detail::indexed", std::to_string(i), name));
    result.value_types.push_back(value_type);
  }

  auto reflect_accessors = [&](std::span<int32_t const> indices) {
    std::vector<std::string> arguments;

    for (auto index : indices) {
      arguments.push_back(indexed_accessors[index]);
    }

    return rtcx::reflect_template("cudf::jit::type_list", arguments);
  };

  result.input_accessors      = rtcx::reflect_template("cudf::jit::type_list", indexed_accessors);
  result.evaluation_accessors = reflect_accessors(evaluation_columns);

  result.predicate_parameters.push_back(null_aware ? "cuda::std::optional<bool>*" : "bool*");

  for (auto index : evaluation_columns) {
    auto& type = result.value_types[index];
    result.predicate_parameters.push_back(
      null_aware && inputs[index].accessor() != encoded_column_view::accessor_type::USER_DATA
        ? std::format("cuda::std::optional<{}>", type)
        : type);
  }

  return result;
}

}  // namespace cudf::detail
